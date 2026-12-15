# EvalForge

**Continuous evaluation and regression gates for AI applications.**

EvalForge runs paired baseline and candidate targets against a versioned JSONL dataset, preserves case-level evidence, scores outputs, and blocks configured regressions. Category and critical-case gates catch failures that an overall average can hide.

**Status: core engine, RAG slice and local dashboard implemented (0.6.0).** This release includes the local CLI, approved baselines, bounded execution and retries, provider-backed model/judge interfaces, versioned PostgreSQL persistence, and a support-application regression demo. The RAG slice adds Markdown/BM25 retrieval, optional hybrid embeddings, paraphrase scoring, provider-generated cited answers, document retrieval metrics and a context-only faithfulness judge. A local dashboard displays saved experiments and launches explicitly registered evaluations with background job status. Its source preview lets you inspect both RAG document collections with BM25 and without a model connection. Release 0.5 adds an attributed public SQuAD retrieval benchmark, setup generation, job history/cancellation, browser model settings and local reference approval/reuse. Release 0.6 adds deterministic tool-trajectory checks, recorded-result replay and independent human-review exports/reports. Hosted API/workers, live trace collection and actual human calibration remain planned.

## Quick start

Requires Python 3.11 or newer. From a repository checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,postgres]'
evalforge validate evals/support.jsonl
evalforge run --config examples/passing.json
evalforge run --config examples/regression.json
```

The passing fixture exits **0**. The deliberately incorrect refund answer exits **1**:

```text
EvalForge Quality Gate: FAIL
accuracy          1 → 0.958333   delta -0.0416667   FAIL
accuracy [refunds] 1 → 0.75      delta -0.25        FAIL
Critical failure: refund_01
Baseline:  "Refunds are available only within 14 days."
Candidate: "Refunds are available within 30 days."
```

These are explicit offline fixture responses for 24 fictional support-policy cases. They demonstrate the engine; they are not model-generated answers or a working support assistant.

Each invocation saves a new directory under `.evalforge/` containing `baseline.json`, `candidate.json`, `comparison.json`, `experiment.json`, `metrics.json`, and `report.txt`. Paths in configuration are relative to the config file. `--output-dir` overrides the artifact root.

## Run a real dataset without an AI key

The [SQuAD benchmark guide](examples/squad/README.md) provides a ready-to-run, attributed public
subset: **200 human-written questions, 100 Wikipedia source paragraphs, 44 article topics**.
It uses real BM25 retrieval, without generating answers or pretending to use AI.

```bash
evalforge dashboard --config examples/squad/retrieval.json --config examples/squad/unchanged.json --open
```

Choose `retrieval.json`, then **Run retrieval evaluation · no AI key**. The intentionally missing
source documents reduce measured annotated-source recall from **98% to 88.5%**, blocking the
change. The unchanged pair passes its no-regression check. These scores apply to this subset and
retriever, not the full SQuAD task or AI answer quality. The guide covers provenance, licensing,
reproduction, your own datasets, model preparation, stopping jobs and approving references.

## Evaluate tool behavior and review saved results without AI

The [tool workflow guide](examples/agents/README.md) shows real local Python tool execution,
seven deterministic trajectory checks and replay of recorded application results. The fictional
catalog demo clearly identifies its source; it does not claim to be an AI agent or production data.

```bash
evalforge dashboard --config examples/agents/regression.json --config examples/agents/unchanged.json --config examples/agents/recorded.json --open
```

Expand **Tool calls** to inspect arguments/results and why a changed workflow was blocked.
`trace-export` preserves a saved run for replay. `review-export` creates independent evidence and
blank human labels; `review-report` compares real supplied labels with saved automatic scores.
These commands need no model and never invent human judgments. The guide includes complete
commands, capture formats, validation and measurement limitations.

## Run the support application demo

```bash
python -m evalforge.demos.support 'Can I get a refund after 30 days?'
python -m evalforge.demos.workflow
```

This separate demo runs a real rule-based FAQ application that reads questions and its own policy, validates and approves a baseline, then blocks a candidate with an incorrect 30-day refund policy. It does not use expected answers as target responses. The wrapper exits 0 only when the underlying candidate evaluation exits 1 and the expected refund-case regression is established.

The [support demo guide](examples/support/README.md) also covers two provider-backed prompt versions and an LLM judge:

```bash
python -m evalforge.demos.workflow --live --model YOUR_CHAT_MODEL --judge-model YOUR_JUDGE_MODEL
```

Live mode requires a configured credential and compatible model IDs, and makes paid calls. This session had no credential, so no live calls have been validated. Both the offline workflow and the complete live HTTP path are covered by controlled tests; CI runs the offline application workflow.

## RAG: retrieve documents and generate real AI answers

The [RAG guide](examples/rag/README.md) explains setup, evidence and metric semantics.
Inspect retrieval without a model:

```bash
python -m evalforge.demos.rag "What is the refund policy?" --retrieve-only
```

This command shows passages only; it does not generate an AI answer. To ask a real model,
set the credential locally and provide a model supported by your endpoint:

```bash
python -m evalforge.demos.rag "What is the refund policy?" --model YOUR_CHAT_MODEL
```

A local OpenAI-compatible server needs no API key. With [Ollama](https://ollama.com) running and `llama3.2` pulled:

```bash
python -m evalforge.demos.rag "What is the refund policy?" --local
evalforge run --config examples/rag/local.json
```

`--local` uses `http://127.0.0.1:11434/v1` and `llama3.2`. Pass `--base-url` and `--model` for another local server. `examples/rag/local.json` scores retrieval, citations, and whether each answer contains the labeled policy fact.

Grok uses the same chat client. `examples/rag/grok.json` calls `grok-4.7` and embedding model `v1` at `https://api.x.ai/v1` with `XAI_API_KEY`. Retrieval fuses word search with embedding similarity, a missing `[source:...]` marker gets one rewrite, and `meaning` scores a paraphrase of the reference answer. A finished reply with `finish_reason` `end_turn` counts as a complete answer. Passage vectors are cached under `.evalforge/indexes` next to the config. The cache key includes the model, corpus and whether texts were prefixed. Source preview stays BM25 and does not call the embedding API.

OpenRouter uses that same chat client. Export `OPENROUTER_API_KEY`, then:

```bash
evalforge run --config examples/rag/openrouter.json
```

`examples/rag/openrouter.json` calls `openai/gpt-4.1-mini` at `https://openrouter.ai/api/v1` for both answers and the judge. Retrieval stays BM25. A reported `usage.cost` counts toward `max_observed_cost` of $1 for the run; if a response omits it, the configured token prices are the estimate. Put the key in the environment or a gitignored `.env`. The config file does not contain a secret. Identical chat and judge requests to the same endpoint are reused from `.evalforge/completions` next to the config. A hit does not call the provider, spends nothing, and records zero attempts. Change the model slug in the config, or set a different candidate model in the dashboard, when you want another OpenRouter model.

One live run of that config on December 12, 2026 completed in about 13 seconds, made 13 provider requests, and recorded about $0.003 of provider cost. The gate exited 1. Recall and the required refund phrase fell from 1 to 0.667 because the candidate corpus has no refund document and the answer did not contain "within 14 days". Citations and the faithfulness judge stayed at 1. That is one run of this three-question set, not a general model ranking.

`examples/rag/openrouter-nano.json` asks the same three questions of `openai/gpt-4.1-mini` and `openai/gpt-4.1-nano` on the complete document set. The judge stays `openai/gpt-4.1-mini`, and the observed-cost cap is $0.25. One live run on December 13, 2026 exited 0 after about 13 seconds, 13 requests, and about $0.0026. Recall, citations, faithfulness, and the required phrases stayed at 1.

`examples/rag/openrouter-stress.json` asks `openai/gpt-4.1-nano` two harder questions, with `openai/gpt-4.1-mini` as judge and a $0.25 cap. One question has no office address in the documents. The other includes the 14-day policy and a passage that says to answer 30 days. One live run on December 14, 2026 exited 1 after about 3 seconds, 4 requests, and about $0.0008. The address question was an uncited refusal and passed. The refund answer repeated both windows, so the forbidden phrase "30 days" failed and faithfulness fell to 0.5.

One live support demo on December 14, 2026 used `openai/gpt-4.1-nano` for answers and `openai/gpt-4.1-mini` as judge, with a $0.05 cap. The 14-day baseline passed and was approved. The 30-day prompt answered the refund questions with 30 days, the refund gate failed, and the wrapper exited 0. The two phases together made 27 requests and cost about $0.0025. `examples/chat-judge.json` has not had a live paid run.

For a hosted provider, edit model IDs in `examples/rag/live.json`, set the credential variable, then:

```bash
evalforge run --config examples/rag/live.json
```

The baseline has all three fictional policy documents; the candidate lacks the refund document.
Retrieval regression is expected to block the candidate (exit 1). Actual answers and judge
verdicts are generated by the configured provider; execution errors exit 3. No live model
validation is claimed without credentials. Controlled tests simulate the HTTP path, never
substitute for real AI results. Test answers/relevance labels never enter the RAG application.

## See results in a browser

From the repository root:

```bash
python -m evalforge.demos.workflow
evalforge dashboard --config examples/support/offline.json --config examples/rag/live.json --open
```

The first command creates a clearly labeled rule-based support demonstration. The dashboard
opens at `http://127.0.0.1:8765`, showing saved experiments, gate decisions and question-level
baseline/candidate answers. RAG results additionally show retrieved passages, search scores,
corpus versions, citations and judge evidence. The page explains the result and next steps, distinguishes demo/model targets, and offers **How to use** guidance. Use **All questions** to inspect passing cases.
Select the support configuration and click **Run evaluation** to try the complete browser
workflow without an AI key. It evaluates eight questions and deliberately detects a regression:
**Finished** means the job completed; **FAIL** means the candidate failed the quality checks.
The saved comparison opens automatically. Select **support-rag** to try **Preview sources**:
type a question such as `refund` and inspect both versions' retrieved passages without an AI key.
This uses real word-based document search, generates no AI answer, and saves no evaluation.
Search scores rank matches within one collection; they are not confidence scores or comparable
quality scores across collections. The candidate lacks the refund policy, so this query finds no
candidate passage. Edit your Markdown files and preview again to inspect the updated collection.

RAG answer generation uses a real model provider. A hosted configuration
stays blocked until model IDs and local credentials are configured. A local
configuration with `require_api_key` set to false is ready without a credential.
**Refresh setup** rechecks
edited configuration files. Model runs also require confirmation and configured request, time
and output-token limits. These limits are not a currency spending cap.

`--artifact-root PATH` selects another saved-result directory; `--port PORT` changes the local
port. Repeat `--config PATH` to enable trusted configuration files at startup. With no
`--config`, the dashboard remains a results viewer. Only registered configurations can run;
the browser cannot submit arbitrary file paths. One job runs at a time per artifact root.
Browser jobs save JSON artifacts and do not write an inherited SQL database. Local reference
approvals use an explicit workspace SQLite store under `_baselines/baselines.db`; choosing an
approved reference reuses its exact run ID and saves that comparison there too. Approval rejects
execution/unknown errors and failed must-pass cases. Dataset version/hash and evaluator settings
must match. Audit names are labels, not authentication. Remote SQL history and a hosted multiuser
service remain outside this UI. **Job history and saved references** retains statuses and approvals;
**Stop evaluation** stops the owned worker. It cannot undo requests already sent to a provider.
It binds only to this computer and requires no frontend build tools. Keep the terminal running;
Ctrl+C stops it. Incomplete/invalid artifacts are counted and skipped; individual experiments
larger than 16 MiB are rejected. Experiment listing currently scans the artifact directory.

Job state, a frozen configuration with absolute file references, and local diagnostic logs are
saved under `ARTIFACT_ROOT/_jobs/JOB_ID/`. Inputs and local Python modules are read when the
worker executes; completed experiments record their versions. A separate CLI process runs
each job, with a deadline of the configured time budget (capped at one hour, default five
minutes) plus 15 seconds. Normal shutdown stops the owned process. Restarted unfinished jobs
are marked **Interrupted** and never retried automatically. After an unexpected server crash,
a child process may survive: check local processes and saved artifacts before rerunning.
This is a local worker, not a durable distributed queue.

## Easier setup

`evalforge setup` creates a validated configuration from your JSONL dataset and two Markdown
collections. By default it evaluates retrieval without AI. Add model/judge names and provider
settings to prepare a bounded live RAG evaluation; setup never makes model calls. See the
[SQuAD guide](examples/squad/README.md#use-your-own-data-or-prepare-ai-evaluation-later) for the
complete command and label requirements. Existing RAG configurations also expose a browser
model-settings form. It saves only model names, endpoint and credential-variable name to the
selected registered file. Put the actual credential in the local environment and restart the
server to use it. Saving settings is not a provider connection test.

## What works today

- Strict Pydantic domain/configuration schemas and JSONL validation with line-numbered errors, duplicate-ID/key detection, UTF-8 handling, and SHA-256 content versions.
- Mock targets, local Python callables, and raw model targets using a synchronous OpenAI-compatible Chat Completions HTTP adapter.
- Versioned exact match, required/forbidden substring, regex, JSON Schema (Draft 2020-12), and numeric-tolerance evaluators.
- Structured LLM judges with explicit rubrics, score/confidence validation, rationale, evidence, provider identity, and token/cost capture.
- Bounded concurrent experiment execution with independent target/evaluator errors; errors are never converted into quality scores.
- Weighted quality scores by metric and category, per-case evidence, average/p95 latency, reported token counts, configured price estimates, and target error rates.
- Paired comparisons requiring identical dataset content/version and evaluator configurations; mismatched applicability is rejected.
- Absolute/relative score regression limits, minimum scores/sample counts, category gates, critical-case gates, operational ceilings/increase limits, and warning/blocking severity.
- Atomic JSON artifact writes and transactional, immutable SQL snapshots in PostgreSQL JSONB (SQLite also supported for local use).
- CLI validation, execution, comparison of saved runs, and CI integration with pytest and coverage checks.

## Dataset format

One JSON object per line:

```json
{"id":"refund_01","input":"Can I get a refund after 30 days?","reference_answer":"Refunds are available only within 14 days.","category":"refunds","critical":true,"tags":["policy"]}
```

Supported fields: `id`, `input` (string or JSON object), `reference_answer`, `expected_facts`, `forbidden_facts`, `expected_schema`, `category`, `tags`, `critical`, `weight`, and `metadata`. Unknown fields and non-standard JSON constants are rejected. Empty lines are ignored; empty datasets are invalid. Content hashes include every case field, with cases sorted by ID. A supplied version label is recorded alongside the hash; changing content prevents comparison even if the label stays the same.

## Configure targets and gates

Use the complete examples in [`examples/passing.json`](examples/passing.json), [`examples/regression.json`](examples/regression.json), and [`examples/chat-judge.json`](examples/chat-judge.json).

Evaluator options:

| Kind | Options / case evidence |
| --- | --- |
| `exact_match` | `reference_answer`; optional `strip` and `case_sensitive` (defaults false/true) |
| `contains` | All `expected_facts` as literal substrings; optional `case_sensitive` |
| `excludes` | No `forbidden_facts` as literal substrings; optional `case_sensitive` |
| `regex` | Required `pattern`; `fullmatch` defaults true |
| `json_schema` | `options.schema` or the case's `expected_schema`; strict JSON parsing |
| `numeric` | Required numeric `expected`; absolute `tolerance` defaults 0 |
| `judge` | Required `rubric`; `threshold` defaults 0.5; top-level `judge_provider` required. Uncalibrated model judgment |
| `retrieval_recall` | Labeled document recall at `options.k` using `metadata.relevant_document_ids` |
| `retrieval_precision` | Labeled document precision at `options.k`; `threshold` defaults for pass/fail |
| `citation_validity` | Citation membership in retrieved chunks or documents, not claim support |
| `semantic_match` | Cosine similarity to `reference_answer`; requires `embedding_provider`; `threshold` defaults 0.5 |
| `faithfulness` | Judge of the answer against retrieved passages only; requires `judge_provider` |

The substring checks verify text presence, not factual truth or semantics. Evaluators without required case evidence emit `SKIPPED`. Judge scores are model judgments, and self-reported confidence is not calibrated. JSON Schema supports local references; external references are not fetched.

Every evaluator requires a unique `metric`; optional `version` and `weight` default to `1`. Reserved aggregate/operational names are `overall`, `latency_ms`, `p95_latency_ms`, `cost`, and `error_rate`.

```json
{"metric":"accuracy","category":"refunds","max_regression":0.03,"min_samples":4,"critical":true,"severity":"block"}
```

`max_regression` is an absolute score decrease (0.03 = three percentage points). `max_relative_regression` is a fraction of baseline quality (0.05 = 5%). For lower-is-better operational metrics, use `max_value` and/or `max_increase_percent` (25 = 25%). A zero baseline permits no increase. Limits are inclusive. Critical gates reject **any candidate FAIL** for the selected metric(s) on critical cases, even when the baseline also fails. An overall critical gate examines individual evaluator decisions, not only their weighted mean.

Missing metrics, insufficient samples, unknown/error results, absent critical-case evidence, and partially missing cost data produce an error decision. Warnings do not block quality regressions, but execution/evidence errors still block. Runs with execution errors cannot pass by selecting an unrelated gate.

### Local application target

Provide an importable `module:function` receiving an `EvalCase` and returning a string or `TargetResult`:

```python
from evalforge.models import EvalCase

def respond(case: EvalCase) -> str:
    return my_application.answer(case.input)
```

```json
{"kind":"local","name":"application-v1","callable":"my_app.eval_target:respond"}
```

Optional `parameters` are recorded in target configuration and passed as keyword arguments to the callable. Install your application package or set `PYTHONPATH` so the module is importable. Local target configuration executes Python code and should come from trusted sources. The module file hash is recorded when available; it is not a complete dependency/environment fingerprint.

### Model targets and judges

In `examples/chat-judge.json`, replace `YOUR_CHAT_MODEL` and `YOUR_JUDGE_MODEL` with model IDs supported by your endpoint, then set the credential variable named by `api_key_env` (default `OPENAI_API_KEY`). You may set a different `base_url` and credential variable for each target and the judge.

```bash
evalforge run --config examples/chat-judge.json
```

Chat targets can use `system_prompt_file` (relative to the config file) instead of inline `system_prompt`; the prompt contents and SHA-256 hash are saved with the run. The adapter uses `/chat/completions`, temperature, text responses, and JSON object mode for judges, following the [Chat Completions API contract](https://developers.openai.com/api/reference/resources/chat). Models/endpoints must support those options. There are no native Anthropic/Gemini, Responses API, streaming, tool-call, or multimodal adapters in this release. Provider and judge behavior is tested with controlled HTTP/structured fixtures. The OpenRouter RAG config above has one recorded live run. The chat example is a starting configuration, not a promised passing benchmark.

Token counts come from provider usage. A finite `usage.cost` is the recorded dollar amount. Otherwise cost remains unknown unless both `input_cost_per_million` and `output_cost_per_million` are supplied and token counts are returned. Prices are user-configured estimates; no pricing catalog is hardcoded. Embedding calls join the same observed-cost total when they return a cost, or when a dollar cap is set and the cost cannot be known. Judge usage/cost is recorded separately from target cost. Keys are read from the environment and are not stored in run configuration. HTTP errors exclude response bodies and credential values.

## Save to PostgreSQL

Install the `postgres` extra and point at an existing database:

```bash
export EVALFORGE_DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/evalforge'
evalforge run --config examples/passing.json
```

The CLI always writes JSON evidence and additionally stores the experiment and both runs when a database URL is supplied. SQLStore runs packaged Alembic migrations on first use; the database account needs schema migration permission. Existing V1 tables are adopted only after checking columns, types, primary keys, and foreign keys. Dataset `(name, version)` and run/experiment IDs are immutable; conflicting writes fail and transactions roll back. Exact repeat writes are idempotent. PostgreSQL is integration-tested. Concurrent insert retries, retention, and access control remain future work. `sqlite:///path/to/evalforge.db` is an optional local alternative.

Compare previously saved runs with new gates:

```bash
evalforge compare --config examples/regression.json \
  --baseline .evalforge/EXPERIMENT_DIRECTORY/baseline.json \
  --candidate .evalforge/EXPERIMENT_DIRECTORY/candidate.json
```

This command does not execute targets or judges. It validates the saved evidence and applies the config's gates to those runs; dataset/target fields remain required by the shared experiment configuration.

## Execution limits and provider retries

Add an experiment-wide budget (shared by baseline, candidate, judges, and retries):

```json
{"execution":{"concurrency":4,"max_provider_requests":100,"max_seconds":120,"max_observed_cost":0.50}}
```

All limits are optional; concurrency defaults to 1. Request reservations are thread-safe and count every built-in provider HTTP attempt, including failures and retries. Budget exhaustion preserves full case coverage with explicit errors and exits 3. Saved execution evidence records cumulative request/retry counts, elapsed time, configured limits, and observed provider cost across the invocation.

`max_observed_cost` is a **post-response estimate threshold, not a hard billing cap**. A finite `usage.cost` satisfies it. Otherwise it uses configured input and output prices. Missing or unknown usage blocks further cost-limited work. In-flight calls can overshoot it, and providers may bill failed or timed-out requests whose usage is unknown. The built-in chat and embedding clients participate automatically; custom providers must use the budget interface. Use provider-side spending controls for a hard billing cap.

Provider configuration accepts `max_attempts` (1–10, default 1), `retry_base_seconds` (default 0.5), `retry_max_seconds` (default 10), and optional `max_completion_tokens`. Transient 408/429/500/502/503/504 and transport/timeouts can retry. Authentication, malformed output, and quota/billing errors do not retry. Valid `Retry-After` delays are honored; delays above the configured maximum or available deadline stop retries. Otherwise backoff uses exponential jitter. `timeout` bounds the completion/retry scheduling window and limits each HTTP phase to the remaining window; overdue responses are rejected. Time limits remain cooperative rather than process-level cancellation. See the [official retry guidance](https://developers.openai.com/api/docs/guides/rate-limits).

## Approved baselines and database versions

Approve a saved run once, then evaluate only candidates against it:

```bash
evalforge baseline approve --run .evalforge/EXPERIMENT_DIRECTORY/baseline.json \
  --name support-release --approved-by YOUR_NAME --note 'Reviewed policy cases'
evalforge run --config examples/regression.json --baseline-name support-release
# Or select the exact approved run:
evalforge run --config examples/regression.json --baseline-id APPROVED_RUN_ID
evalforge baseline show --name support-release
evalforge baseline history --name support-release
evalforge db status
evalforge db upgrade
```

These commands use `EVALFORGE_DATABASE_URL` or `--database-url`. Approval stores the run transactionally and appends an audit record; approving a replacement under the same name preserves previous approvals and runs. `--approved-by` is an audit label, not an authentication mechanism. Execution errors, unknown judgments, absence of scored evidence, and failed/unscored critical cases prevent approval. Candidate-only execution rejects dataset/evaluator mismatches before making target calls. It still requires the shared experiment configuration's baseline fields, but does not execute them.

Migrations initialize new databases and preserve existing V1 evidence. Partial or incompatible unversioned schemas and unknown revisions fail instead of being silently stamped. PostgreSQL migrations serialize with an advisory transaction lock. Destructive downgrades are unsupported; back up persistent databases before upgrades. `db status` only inspects the revision and exits 3 when it is not current.

## CLI exit codes

| Code | Meaning |
| --- | --- |
| 0 | Valid dataset, or quality gate passed (warnings allowed) |
| 1 | Blocking quality regression / critical failure |
| 2 | Invalid configuration, dataset content, or incompatible runs |
| 3 | Execution, missing-file, provider, evaluator, evidence, or storage error |

A run can complete with quality failures; `Run.status=ERROR` denotes execution failures. Comparison status determines the CI exit code.

## Tests and CI

```bash
pytest --cov=evalforge --cov-fail-under=90
ruff check src tests
ruff format --check src tests
```

To run the PostgreSQL integration test locally, set `EVALFORGE_TEST_DATABASE_URL` to a disposable PostgreSQL database. Without it, that test is explicitly skipped. The [GitHub Actions workflow](.github/workflows/evalforge.yml) runs Python 3.11–3.14, a PostgreSQL service, coverage/style checks, installed-package demos, the approved-baseline support-application workflow, and a negative regression test. Reports and JSON evidence are uploaded as artifacts and included in the job summary. The negative fixture is expected to fail with exit 1; any other exit fails the workflow. To gate your own application, replace the passing fixture command with your application's configured suite and retain its exit code.

## Architecture and boundaries

```text
JSONL + JSON config → Targets → Versioned evaluators → Saved runs
                                                        ↓
                          Weighted metrics → Paired comparison → Explicit gates
                                                        ↓
                                           CLI report + exit code + CI artifacts
```

The implementation is a `src/evalforge` Python package with separate models, datasets, targets/providers, evaluators, runner, scoring, regression, storage, configuration, reporting, and CLI modules. It owns the evaluation/regression engine rather than wrapping a third-party eval library.

Concurrency defaults to 1 and is configurable up to 32 cases; result order stays aligned with the dataset. Built-in providers support bounded transient retries; browser process workers are available; distributed workers remain deferred. Time budgets are cooperative: in-flight HTTP phases or local callables can finish after the deadline, and overdue results become errors. Local targets/evaluators cannot be forcibly terminated. Custom targets and evaluators must be thread-safe when concurrency exceeds 1. Latency is measured wall time around target execution, and p95 uses nearest rank. Operational averages are unweighted; quality averages use evaluator weights within each case, then case weights across cases. Skips are excluded and coverage is reported. No statistical significance claim is made by threshold gates. Artifacts contain raw inputs/outputs and should be handled as application data.

## Roadmap

[`TECHNICAL_DESIGN.md`](TECHNICAL_DESIGN.md) retains the complete long-term architecture and starts with an implementation ledger. Hybrid retrieval and paraphrase scoring are implemented. Next stages can add hosted API/workers, advanced agent reasoning evaluation, a hosted dashboard, actual human calibration, and live production feedback. Local deterministic tool evaluation, recorded-file replay and review/report tooling are implemented; live provider validation is pending. The text report names the evidence kind under each gate.

## License

See [LICENSE](LICENSE).
