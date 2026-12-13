"""Synchronous chat provider with bounded retries, request caps, and sanitized failures."""

import hashlib
import json
import math
import os
import random
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import Field, ValidationError

from evalforge.budgets import CURRENT_BUDGET
from evalforge.models import Model, NonNegative
from evalforge.storage import write_json


class Completion(Model):
    text: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost: NonNegative | None = None
    attempts: int = Field(default=1, ge=0)


class Provider(Protocol):
    def complete(
        self, messages: list[dict[str, str]], *, json_output: bool = False
    ) -> Completion: ...


class ProviderError(RuntimeError):
    """Sanitized provider failure; never includes keys or response bodies."""


# xAI chat completions can finish a complete answer with end_turn.
COMPLETE_FINISH_REASONS = {"stop", "end_turn"}


def retry_after_seconds(value):
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                return None
            seconds = (when - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) and seconds >= 0 else None


def _token_count(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def usage_cost(usage, input_price, output_price):
    """Prefer provider-reported dollars, then a price estimate from token counts."""
    if not isinstance(usage, dict):
        return None
    reported = usage.get("cost")
    if _token_count(reported):
        return float(reported)
    if input_price is None or output_price is None:
        return None
    inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if inputs is None and _token_count(usage.get("total_tokens")):
        inputs, outputs = usage.get("total_tokens"), 0
    elif outputs is None:
        outputs = 0
    if not _token_count(inputs) or not _token_count(outputs):
        return None
    return (inputs * input_price + outputs * output_price) / 1_000_000


class ChatProvider:
    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60,
        temperature: float = 0,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        max_attempts: int = 1,
        retry_base_seconds: float = 0.5,
        retry_max_seconds: float = 10,
        max_completion_tokens: int | None = None,
        require_api_key: bool = True,
        cache_dir: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be positive and finite")
        if not 1 <= max_attempts <= 10 or retry_base_seconds < 0 or retry_max_seconds < 0:
            raise ValueError("invalid retry limits")
        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.timeout, self.temperature = timeout, temperature
        self.input_price, self.output_price = input_cost_per_million, output_cost_per_million
        self.max_attempts, self.retry_base, self.retry_max = (
            max_attempts,
            retry_base_seconds,
            retry_max_seconds,
        )
        self.max_completion_tokens, self.transport = max_completion_tokens, transport
        self.require_api_key = require_api_key
        self.cache_dir = None if cache_dir is None else Path(cache_dir)

    def complete(self, messages, *, json_output=False) -> Completion:
        cache_file = self._cache_file(messages, json_output)
        cached = self._read_cache(cache_file)
        if cached is not None:
            return cached
        key = os.environ.get(self.api_key_env)
        if not key and self.require_api_key:
            raise ProviderError(f"missing credential environment variable: {self.api_key_env}")
        budget = CURRENT_BUDGET.get()
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if json_output:
            payload["response_format"] = {"type": "json_object"}
        if self.max_completion_tokens is not None:
            payload["max_completion_tokens"] = self.max_completion_tokens
        # This bounds the whole completion including retry sleeps, not only individual attempts.
        deadline = time.monotonic() + self.timeout
        error = None
        for attempt in range(1, self.max_attempts + 1):
            remaining = deadline - time.monotonic()
            if budget:
                budget.check_deadline()
                experiment_remaining = budget.remaining_seconds()
                if experiment_remaining is not None:
                    remaining = min(remaining, experiment_remaining)
            if remaining <= 0:
                raise ProviderError("provider completion deadline exhausted")
            if budget:
                budget.reserve_request(retry=attempt > 1)
            hint = None
            retryable = False
            try:
                with httpx.Client(timeout=remaining, transport=self.transport) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers={"Authorization": f"Bearer {key}"} if key else {},
                    )
                    response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                # Classify quota/billing codes without exposing the response body.
                try:
                    detail = exc.response.json().get("error", {})
                    terminal = isinstance(detail, dict) and any(
                        isinstance(detail.get(field), str)
                        and detail.get(field)
                        in {
                            "insufficient_quota",
                            "billing_hard_limit_reached",
                            "billing_not_active",
                        }
                        for field in ("code", "type")
                    )
                except (ValueError, AttributeError):
                    terminal = False
                retryable = status in {408, 429, 500, 502, 503, 504} and not terminal
                hint = retry_after_seconds(exc.response.headers.get("Retry-After"))
                error = f"provider HTTP {status}"
            except httpx.TimeoutException:
                retryable, error = True, "provider request timed out"
                if budget:
                    budget.observe_cost(None)
            except httpx.TransportError:
                retryable, error = True, "provider transport failed"
                if budget:
                    budget.observe_cost(None)
            except httpx.HTTPError:
                error = "provider transport failed"
            else:
                completion = self._parse_completion(response, attempt, budget)
                if time.monotonic() >= deadline:
                    raise ProviderError("provider completion deadline exhausted")
                self._write_cache(cache_file, completion)
                return completion
            if not retryable or attempt == self.max_attempts:
                raise ProviderError(error) from None
            delay = (
                hint
                if hint is not None
                else random.uniform(0, min(self.retry_max, self.retry_base * 2 ** (attempt - 1)))
            )
            remaining = deadline - time.monotonic()
            if budget and budget.remaining_seconds() is not None:
                remaining = min(remaining, budget.remaining_seconds())
            # Never retry sooner than Retry-After; decline delays outside configured limits.
            if delay > self.retry_max or delay >= remaining:
                raise ProviderError(
                    f"{error}; retry delay exceeds available deadline/limit"
                ) from None
            time.sleep(delay)
        raise ProviderError(error or "provider failed")

    def _parse_completion(self, response, attempt, budget):
        accounted = False
        try:
            data = response.json()
            usage = data.get("usage") or {}
            inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
            cost = usage_cost(usage, self.input_price, self.output_price)
            # Account for usage even if the generated answer is truncated or unusable.
            usage_result = Completion(
                text="", input_tokens=inputs, output_tokens=outputs, cost=cost
            )
            if budget:
                budget.observe_cost(usage_result.cost)
                accounted = True
            choice = data["choices"][0]
            if choice.get("finish_reason") not in COMPLETE_FINISH_REASONS:
                raise ValueError("incomplete generation")
            if not isinstance(choice["message"].get("content"), str):
                raise ValueError("missing text")
            return Completion(
                text=choice["message"]["content"],
                input_tokens=inputs,
                output_tokens=outputs,
                cost=cost,
                attempts=attempt,
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            if budget and not accounted:
                # A missing/invalid usage record cannot be treated as a free call.
                budget.observe_cost(None)
            raise ProviderError("provider returned invalid or incomplete completion") from None

    def _cache_file(self, messages, json_output):
        directory = self.cache_dir
        if directory is None or directory.is_symlink():
            return None
        try:
            material = json.dumps(
                {
                    "model": self.model,
                    "base_url": self.base_url,
                    "temperature": self.temperature,
                    "max_completion_tokens": self.max_completion_tokens,
                    "json_output": json_output,
                    "messages": messages,
                },
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            return None
        path = directory / f"{hashlib.sha256(material.encode()).hexdigest()}.json"
        return None if path.is_symlink() else path

    def _read_cache(self, path):
        if path is None or not path.is_file():
            return None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            # A hit spends nothing. Token counts stay so the artifact still shows prompt size.
            return Completion(
                text=saved["text"],
                input_tokens=saved.get("input_tokens"),
                output_tokens=saved.get("output_tokens"),
                cost=0,
                attempts=0,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, ValidationError):
            return None

    def _write_cache(self, path, completion):
        if path is None:
            return
        write_json(
            path,
            {
                "text": completion.text,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "cost": completion.cost,
            },
        )


class EmbeddingProvider:
    """OpenAI-compatible /embeddings client.

    prefix_roles sends ``passage:`` and ``query:`` text, which xAI embeddings expect.
    Set it false for models that embed the raw string.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.x.ai/v1",
        api_key_env: str = "XAI_API_KEY",
        require_api_key: bool = True,
        prefix_roles: bool = True,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        timeout: float = 60,
        max_attempts: int = 1,
        retry_base_seconds: float = 0.5,
        retry_max_seconds: float = 10,
        transport: httpx.BaseTransport | None = None,
    ):
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be positive and finite")
        if not 1 <= max_attempts <= 10 or retry_base_seconds < 0 or retry_max_seconds < 0:
            raise ValueError("invalid retry limits")
        if not isinstance(prefix_roles, bool):
            raise ValueError("prefix_roles must be a boolean")
        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.require_api_key = require_api_key
        self.prefix_roles = prefix_roles
        self.timeout = timeout
        self.input_price, self.output_price = input_cost_per_million, output_cost_per_million
        self.max_attempts, self.retry_base, self.retry_max = (
            max_attempts,
            retry_base_seconds,
            retry_max_seconds,
        )
        self.transport = transport

    def embed(self, texts: list[str], *, role: str = "passage") -> list[list[float]]:
        if role not in {"passage", "query"}:
            raise ValueError("embedding role must be passage or query")
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("embedding input must be nonempty text")
        key = os.environ.get(self.api_key_env)
        if not key and self.require_api_key:
            raise ProviderError(f"missing credential environment variable: {self.api_key_env}")
        payload = {
            "model": self.model,
            "input": [f"{role}: {text}" if self.prefix_roles else text for text in texts],
            "encoding_format": "float",
        }
        budget = CURRENT_BUDGET.get()
        deadline = time.monotonic() + self.timeout
        error = None
        for attempt in range(1, self.max_attempts + 1):
            remaining = deadline - time.monotonic()
            if budget:
                budget.check_deadline()
                experiment_remaining = budget.remaining_seconds()
                if experiment_remaining is not None:
                    remaining = min(remaining, experiment_remaining)
            if remaining <= 0:
                raise ProviderError("embedding deadline exhausted")
            if budget:
                budget.reserve_request(retry=attempt > 1)
            retryable = False
            try:
                with httpx.Client(timeout=remaining, transport=self.transport) as client:
                    response = client.post(
                        f"{self.base_url}/embeddings",
                        json=payload,
                        headers={"Authorization": f"Bearer {key}"} if key else {},
                    )
                    response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code in {408, 429, 500, 502, 503, 504}
                error = f"embedding HTTP {exc.response.status_code}"
            except httpx.TimeoutException:
                retryable, error = True, "embedding request timed out"
                if budget:
                    budget.observe_cost(None)
            except httpx.HTTPError:
                retryable, error = True, "embedding transport failed"
                if budget:
                    budget.observe_cost(None)
            else:
                try:
                    vectors, cost = _parse_embeddings(
                        response, len(texts), self.input_price, self.output_price
                    )
                except ProviderError:
                    if budget:
                        budget.observe_cost(None)
                    raise
                # Unknown embedding cost blocks a dollar cap. An uncapped run keeps going.
                if budget and (cost is not None or budget.limits.max_observed_cost is not None):
                    budget.observe_cost(cost)
                return vectors
            if not retryable or attempt == self.max_attempts:
                raise ProviderError(error) from None
            delay = random.uniform(0, min(self.retry_max, self.retry_base * 2 ** (attempt - 1)))
            if delay >= deadline - time.monotonic():
                raise ProviderError(f"{error}; retry delay exceeds available deadline") from None
            time.sleep(delay)
        raise ProviderError(error or "embedding failed")


def _parse_embeddings(response, count, input_price, output_price):
    try:
        body = response.json()
        rows = body["data"]
        ordered = sorted(rows, key=lambda row: row["index"])
        vectors = [row["embedding"] for row in ordered]
        if len(vectors) != count or len({len(vector) for vector in vectors}) != 1:
            raise ValueError("shape")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for vector in vectors
            for value in vector
        ):
            raise ValueError("value")
        return (
            [[float(value) for value in vector] for vector in vectors],
            usage_cost(body.get("usage") or {}, input_price, output_price),
        )
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise ProviderError("embedding response was invalid") from None
