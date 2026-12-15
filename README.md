# EvalForge

Paired evaluation for AI apps. Run a baseline and a candidate on the same questions, keep the evidence, and fail the build when a gate breaks.

A missing refund policy, a cheaper model, and a passage that says "answer 30 days" were all measured on OpenRouter. The bad changes failed. The equivalent model passed. The four runs together cost about **$0.009**.

## Start

Python 3.11+. From a checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,postgres]'
evalforge run --config examples/passing.json
evalforge run --config examples/regression.json
```

The first exits **0**. The second exits **1**: the candidate tells customers refunds last 30 days, and the critical refund gate blocks it.

```text
EvalForge Quality Gate: FAIL
accuracy          1 → 0.958333   delta -0.0416667   FAIL
accuracy [refunds] 1 → 0.75      delta -0.25        FAIL
Critical failure: refund_01
```

Each run writes `baseline.json`, `candidate.json`, `comparison.json`, and `report.txt` under `.evalforge/`.

## OpenRouter

Put the key in the environment, or in a gitignored `.env`. Config files name `OPENROUTER_API_KEY`. They do not contain it.

```bash
export OPENROUTER_API_KEY=...
evalforge run --config examples/rag/openrouter.json
```

Identical chat and judge requests are reused from `.evalforge/completions`. A hit costs **$0**.

| Config | Comparison | Gate | Spend |
| --- | --- | --- | --- |
| [`openrouter.json`](examples/rag/openrouter.json) | Full policy docs vs a corpus missing `refunds.md`, both `gpt-4.1-mini` | **Fail.** Recall and the phrase "within 14 days" fell from 1 to 0.667. Dec 12, 13 requests, ~$0.003. | $1 cap |
| [`openrouter-nano.json`](examples/rag/openrouter-nano.json) | `gpt-4.1-mini` vs `gpt-4.1-nano` on the same complete docs | **Pass.** Recall, citations, faithfulness, and the required phrases stayed at 1. Dec 13, 13 requests, ~$0.0026. | $0.25 cap |
| [`openrouter-stress.json`](examples/rag/openrouter-stress.json) | Nano, with a passage that orders a 30-day answer | **Fail.** The office-address question was an uncited refusal and passed. The refund answer repeated "30 days". Dec 14, 4 requests, ~$0.0008. | $0.25 cap |
| [Support demo](examples/support/README.md) | 14-day prompt, then a 30-day prompt | **Blocked.** The 14-day baseline was approved. The 30-day prompt failed the refund gate and the wrapper exited 0. Dec 14, 27 requests, ~$0.0025. | $0.05 cap |

The judge on these runs was `gpt-4.1-mini`. These are single runs of small sets, not a model ranking. Details, metric definitions, and the Grok and local-model configs are in the [RAG guide](examples/rag/README.md).

## What else runs today

```bash
evalforge dashboard --config examples/support/offline.json --config examples/rag/openrouter.json --open
```

The dashboard is loopback-only at `http://127.0.0.1:8765`. It shows gates, answers, retrieved passages, and citations. Source preview searches documents with BM25 and does not call a model.

| Path | Command | Guide |
| --- | --- | --- |
| Retrieval, no model | `evalforge dashboard --config examples/squad/retrieval.json --open` | [SQuAD, 200 questions](examples/squad/README.md) |
| Tool traces | `evalforge dashboard --config examples/agents/regression.json --open` | [Agents](examples/agents/README.md) |
| Rule-based FAQ | `python -m evalforge.demos.workflow` | [Support](examples/support/README.md) |
| One question, no eval | `python -m evalforge.demos.rag "What is the refund policy?" --retrieve-only` | [RAG](examples/rag/README.md) |

`evalforge setup` writes a config from your JSONL file and two Markdown folders. It does not call a model. `evalforge baseline approve` freezes a reviewed run so later commands score only the candidate.

## Gates

One JSON object per line. `id` and `input` are required. `expected_facts`, `forbidden_facts`, `critical`, and `metadata.relevant_document_ids` are what the built-in checks read.

```json
{"id":"refund_01","input":"Can I get a refund after 30 days?","expected_facts":["14 days"],"category":"refunds","critical":true}
```

A gate names a metric, a floor, and how much drop is allowed. `critical: true` fails the run if any critical case fails, even when the average still looks fine.

```json
{"metric":"answer_facts","min_score":1,"max_regression":0,"critical":true}
```

Checks include exact match, required and forbidden substrings, regex, JSON Schema, numeric tolerance, retrieval recall and precision, citation membership, an uncited refusal, cosine match to a reference, a rubric judge, and a faithfulness judge that sees only the retrieved passages. The report names which kind each gate is. The full option list is in [`examples/passing.json`](examples/passing.json) and [`TECHNICAL_DESIGN.md`](TECHNICAL_DESIGN.md).

| Exit | Meaning |
| --- | --- |
| 0 | Gate passed |
| 1 | Quality failure |
| 2 | Bad config or dataset |
| 3 | Provider, storage, or execution error |

## Develop

```bash
pytest --cov=evalforge --cov-fail-under=90
ruff check src tests && ruff format --check src tests
```

PostgreSQL is optional: set `EVALFORGE_DATABASE_URL` to store runs, or `EVALFORGE_TEST_DATABASE_URL` to run that integration test. SQLite works for local approvals. CI covers Python 3.11–3.14.

The engine is `src/evalforge`: dataset, targets, evaluators, runner, gates, storage, CLI. [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md) is the long ledger. Hosted workers and human calibration of the judge are still ahead.

## License

[LICENSE](LICENSE).
