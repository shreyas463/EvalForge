"""Inspect retrieval locally, or ask a real model using retrieved documents."""

import argparse
import json
import sys

from evalforge.budgets import CURRENT_BUDGET, RunBudget
from evalforge.models import EvalCase, ExecutionLimits
from evalforge.providers import ChatProvider, ProviderError
from evalforge.rag import BM25Retriever, RAGTarget

LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"
LOCAL_MODEL = "llama3.2"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Document retrieval and real-model RAG demo")
    parser.add_argument("question")
    parser.add_argument("--documents", default="examples/rag/documents/baseline")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retrieve-only", action="store_true", help="show passages; no AI answer")
    parser.add_argument(
        "--local",
        action="store_true",
        help=f"use {LOCAL_BASE_URL} and {LOCAL_MODEL} without an API key",
    )
    parser.add_argument("--model", help="model ID supported by your endpoint")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    args = parser.parse_args(argv)
    base_url = args.base_url or (LOCAL_BASE_URL if args.local else "https://api.openai.com/v1")
    model = args.model or (LOCAL_MODEL if args.local else None)
    if not args.retrieve_only and not model:
        parser.error("--model is required for AI answers; use --local or --retrieve-only otherwise")
    try:
        retriever = BM25Retriever(args.documents)
        if args.retrieve_only:
            print("Retrieval only — no AI answer generated.")
            print(retriever.retrieve(args.question, top_k=args.top_k).model_dump_json(indent=2))
        else:
            provider = ChatProvider(
                model=model,
                base_url=base_url,
                api_key_env=args.api_key_env,
                require_api_key=not args.local,
                max_completion_tokens=400,
            )
            budget = RunBudget(ExecutionLimits(max_provider_requests=1, max_seconds=60))
            token = CURRENT_BUDGET.set(budget)
            try:
                result = RAGTarget(retriever, provider, top_k=args.top_k).execute(
                    EvalCase(id="interactive", input=args.question)
                )
            finally:
                CURRENT_BUDGET.reset(token)
            if args.local and result.status != "SUCCESS" and result.error:
                result.error = (
                    f"{result.error}. Start an OpenAI-compatible server at {base_url} "
                    f"with model {model}."
                )
            print(result.model_dump_json(indent=2))
            return 0 if result.status == "SUCCESS" else 3
        return 0
    except (ValueError, OSError, ProviderError) as exc:
        detail = str(exc)
        if args.local and isinstance(exc, ProviderError):
            detail = (
                f"{detail}. Start an OpenAI-compatible server at {base_url} with model {model}."
            )
        print(json.dumps({"error": detail}), file=sys.stderr)
        return 3 if isinstance(exc, (ProviderError, OSError)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
