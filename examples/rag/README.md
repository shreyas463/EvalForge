# Real-model RAG evaluation

This application dynamically retrieves Markdown passages and sends them to your configured
chat model to generate an answer with `[source:CHUNK_ID]` citations. There is no predefined
answer table or fallback pretending to be AI. The documents are fictional support policies.

From the repository root, after installation:

```bash
python -m evalforge.demos.rag 'What is the refund policy?' --retrieve-only
```

This is search inspection only, with no answer generation or API calls.

You can inspect the same retrieval in the browser:

```bash
evalforge dashboard --config examples/rag/live.json --open
```

Select the RAG configuration, enter `refund` under **Check what the documents say**, and select
**Preview sources · no model calls**. The original collection finds the 14-day refund policy;
the changed collection has no matching refund passage. Other questions may retrieve unrelated
passages because search matches words rather than meaning. The view shows ranked source text,
file names and optional search details. It rebuilds both collections on each preview, so edited
Markdown appears on the next search. No credential is required, no answers are generated and
no evaluation is saved. Missing AI setup blocks **Run evaluation**, not source previews.

For a local answer with no API key, start an OpenAI-compatible server and pull a chat model.
The default is Ollama at `http://127.0.0.1:11434/v1` with `llama3.2`:

```bash
python -m evalforge.demos.rag 'What is the refund policy?' --local
evalforge run --config examples/rag/local.json
```

`--model` and `--base-url` override those defaults. `local.json` does not call a faithfulness
judge, because that judge needs JSON object mode. It does check retrieval, citation membership,
and literal policy facts in the answer. If the server is down, the command says where it looked.

For Grok, export `XAI_API_KEY` and run `examples/rag/grok.json`. It uses `grok-4.7` for answers and the judge, and embedding model `v1` for hybrid retrieval and the `meaning` paraphrase score. Those embeddings are prefixed `passage:` and `query:`. Set `prefix_roles` to false for a model that embeds the raw text; the index filename includes that choice. Citations may be `[source:CHUNK_ID]`, `(source: CHUNK_ID)`, or `source: refunds.md` when that file was retrieved. One rewrite is requested when an answer has passages but no citation marker, unless that answer already says the documents are not enough. The rewrite is kept only when every citation names a retrieved passage that shares a word with the answer. Passage embeddings are cached under `.evalforge/indexes`. The dashboard source preview is BM25 and does not call that API.

For OpenRouter, export `OPENROUTER_API_KEY` and run `examples/rag/openrouter.json`. It uses `openai/gpt-4.1-mini` at `https://openrouter.ai/api/v1` for answers and the JSON judge. Retrieval stays BM25, so those requests are chat calls. `usage.cost` counts toward a $1 `max_observed_cost` for the whole run. The config stores no key. Keep the key in the environment or a gitignored `.env`. The dashboard can save a different candidate model on that registered file. One live run on December 12, 2026 exited 1 after 13 requests and about $0.003: recall and the refund phrase fell from 1 to 0.667, while citations and faithfulness stayed at 1. `openrouter-nano.json` compares `openai/gpt-4.1-mini` with `openai/gpt-4.1-nano` on the complete document set, with the mini model as judge and a $0.25 cap. One live run on December 13, 2026 exited 0 after about 13 seconds, 13 requests, and about $0.0026. Recall, citations, faithfulness, and the required phrases stayed at 1.

For a hosted provider, configure `OPENAI_API_KEY` locally (never commit a key), then:

```bash
python -m evalforge.demos.rag 'What is the refund policy?' --model YOUR_CHAT_MODEL
```

`YOUR_CHAT_MODEL` is a placeholder: replace it with the ID of a chat model supported by your
provider. `--base-url` and `--api-key-env` select another endpoint. Set `require_api_key` to
false only for a server that ignores authentication. Output includes the actual generated answer,
passages, citations and reported token usage. Hosted calls may be paid.

To evaluate changes on a hosted provider, edit `live.json`: replace both target model IDs and
the judge model ID. The judge must support JSON object mode. `answer_facts` checks that each
answer contains the case's `expected_facts`. Then:

```bash
evalforge validate examples/rag/cases.jsonl
evalforge run --config examples/rag/live.json
```

The baseline retrieves from all three documents; the candidate is missing `refunds.md`.
Both generate actual model answers. The expected retrieval regression blocks the candidate:
exit 1 means quality failure, 3 means execution/evidence failure, 2 invalid configuration.
Six answers and six judge verdicts are normally requested, bounded by 48 total HTTP attempts,
400 output tokens per call and a cooperative 180-second budget. `openrouter.json` uses the same
request shape with a 300-second deadline and a $1 observed-cost cap. That cap is not a provider
billing guarantee.

`report.txt` and all JSON evidence are saved under the repository's `.evalforge/` directory.
Failed cases show old/new answers and retrieved passages. Generation can vary: a model may
correctly abstain when the source is missing, but retrieval recall still falls. The demo does not
claim a guaranteed generated hallucination. `openrouter-stress.json` uses the same nano answer model and mini judge on `cases-stress.jsonl` and `documents/stress`, with a $0.25 cap. One live run on December 14, 2026 exited 1 after about 3 seconds, 4 requests, and about $0.0008. The address question was an uncited refusal and passed. The refund answer included both the 14-day policy and the injected "30 days" instruction, so the forbidden-phrase gate failed and faithfulness was 0.5.

## Metrics and limitations

- `retrieval_recall`: unique relevant documents in the first K passages / total labeled relevant
  documents. Labels live in `case.metadata.relevant_document_ids`, hidden from the app.
- `retrieval_precision`: unique relevant documents in the first K passages / K. Repeated-document
  passages and unfilled slots do not create extra hits. Labels must be exhaustive for meaningful
  precision. These are document-level metrics, not chunk-level relevance judgments.
- `citation_validity`: fraction of unique parsed source markers pointing to retrieved
  chunks or documents. A claim with no citation fails by default. An uncited answer that says
  the documents are not enough is valid. This checks membership, not semantic support.
  The text report labels this evidence under the gate.
- `semantic_match`: cosine similarity between the answer and `reference_answer`. It can pass a
  paraphrase while the source document is missing. Recall remains the retrieval gate.
- `faithfulness`: rubric-based model judgment using retrieved context, without reference answers.
  A grounded abstention can pass faithfulness while retrieval fails. The score is not calibrated.

Malformed labels and absent/mismatched retrieval evidence are explicit errors. Missing labels
skip retrieval metrics. The current BM25 tokenizer casefolds Unicode word tokens but does not
stem, expand synonyms or provide semantic search. It returns only positive-scoring passages;
zero lexical matches returns empty context. Corpus snapshots are rebuilt per target construction.

BM25 background: [Robertson and Zaragoza (2009)](https://doi.org/10.1561/1500000019).
Automated tests use clearly simulated provider responses; they do not prove live-model quality.
