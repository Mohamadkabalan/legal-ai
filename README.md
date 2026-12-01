# Lex

Compliance Q&A over the EU AI Act, the GDPR and official EDPB and Commission
guidance, where every claim cites the exact article, paragraph or point.

**Status:** under construction. [PLAN.md](PLAN.md) describes the architecture,
the evaluation methodology and the phases; this README will be completed in
Phase 13.

## Development

Requirements: Docker (with Compose), [uv](https://docs.astral.sh/uv/) and `make`.

```bash
cp .env.example .env
make up                              # Postgres + API in Docker
curl http://127.0.0.1:8000/health    # {"status":"ok","version":"0.1.0"}
```

| Command | What it does |
|---|---|
| `make dev` | Postgres in Docker, API locally with auto-reload |
| `make test` | Unit and integration tests (integration tests start Postgres via Docker) |
| `make lint` | ruff, format check, mypy `--strict` |
| `make fmt` | Format and auto-fix |
| `make down` | Stop the stack (keeps the database volume) |

Set up the git hooks once with `uv run --project backend pre-commit install`.

## Sources

The corpus is listed in [data/sources.yaml](data/sources.yaml):

- the consolidated AI Act (as amended by Regulation (EU) 2026/1744) and GDPR, for articles
  and annexes, and the acts as published in the Official Journal, for recitals (Formex XML
  from Cellar; see [ADR-0002](docs/adr/0002-sources-formex-via-cellar.md));
- five guidance documents (PDF): EDPB Opinion 28/2024 on AI models, EDPB Guidelines
  1/2024 on legitimate interest (version 2.0), and the Commission guidelines on prohibited
  AI practices, on the AI system definition and on the obligations of GPAI providers.

Each is committed in `data/snapshots/` with sha256 hashes in
`data/snapshots/manifest.json`, so ingestion runs offline and everyone parses the same
text. `data/corpus-freeze.json` records the hash of the whole corpus the evals are built
on; a test fails if the corpus changes without being frozen again.

| Command | What it does |
|---|---|
| `make fetch` | Download the sources again and report which changed (network) |
| `uv run --project backend lex parse gdpr` | Parse a snapshot and print unit counts |
| `uv run --project backend lex parse gdpr --dump --ref gdpr/art-17` | Print one unit's tree, citations and text |
| `uv run --project backend lex parse edpb-opinion-28-2024 --sample 10` | Print 10 random units with their PDF pages, for spot checks |
| `uv run --project backend lex freeze` | Record the corpus hash after a deliberate corpus change |

The documents are reused under the EU institutions' terms; see [NOTICE](NOTICE). Only the
Official Journal versions of legislation are authentic, and nothing Lex says is legal advice.

## Ingestion

```bash
make up        # the stack must be running
make ingest    # parse, chunk and embed every snapshot into Postgres
```

The first `make ingest` downloads the embedding model (`BAAI/bge-base-en-v1.5`, about
220 MB, pinned to one revision in [config/models.yaml](config/models.yaml)) into a Docker
volume, then embeds about 3,400 chunks on the CPU. On the development laptop (4 cores,
partly busy with other containers) that took about 85 minutes in total, measured in two
runs (59 minutes for the acts, 26 for the guidance documents). Later runs embed only new or
changed chunks; a run with nothing to embed takes under a minute. See [ADR-0003](docs/adr/0003-local-embeddings-and-reranker.md).

Two chunk sets are built side by side for the experiments: `structural-v1` (one chunk per
paragraph, recital or annex point, split at points and sentences when too long) and
`fixed-500-v1` (fixed-size token windows, the baseline).

## LLM providers

Claude is the default provider; OpenAI works as a second one. Set the key in `.env`
(`ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` with `LEX_LLM_PROVIDER=openai`), then check the
connection:

```bash
make up
make llm-smoke   # one structured and one streamed call; prints tokens, cost and latency
```

The model, effort, output limit and timeouts of each role (rewrite, generate, judge,
dataset) and the price of each model are in [config/models.yaml](config/models.yaml). Every
call goes through one client that enforces the deadlines, restarts a stream that broke
before any text, can serve repeated calls from a SQLite cache, and can reserve each call's
worst-case cost against a daily spend cap before making it. See
[ADR-0004](docs/adr/0004-thin-llm-provider-interface.md).

## Retrieval

Each question goes through query understanding (an LLM rewrite into a standalone question
and up to three search queries, glossary expansion, explicit references such as
"Art. 6(1)(f) GDPR"), then vector search (pgvector) and BM25 keyword search (computed from
Postgres full-text lexemes) per search query, reciprocal rank fusion, and a local
cross-encoder reranker. Chunks of explicit references come first. When a stage fails or
times out, the others carry on and the result says which stage was skipped. See
[ADR-0005](docs/adr/0005-single-postgres-for-retrieval.md).

To see what retrieval finds for a question, and how each stage ranked it:

```bash
make up && make ingest
docker compose exec api lex search "Which exceptions limit the right to erasure?"
docker compose exec api lex search --no-rewrite --regulation gdpr "When is a DPIA required?"
```

`--no-rewrite` skips the LLM call (no key needed). The first search downloads the
reranker (1.1 GB) into the models volume. To time each stage over the sample questions in
[evals/datasets/latency-queries.txt](evals/datasets/latency-queries.txt):

```bash
make search-bench ARGS=--no-rewrite
```

## Answers

Lex answers from the 8 best chunks retrieval finds, with Claude by default. The model sees
each chunk as a numbered source (`S1` to `S8`) with its citation label and version date,
and must end every sentence about the law with the sources it rests on. Citations are
checked as the answer streams: a marker that names no retrieved source never reaches the
user, an answer without any valid citation is regenerated once, and when the sources do
not support an answer Lex says so instead of answering. A question outside the AI Act and
the GDPR is refused before any search. When the best retrieved chunk scores below a
threshold calibrated on the evaluation set, Lex refuses too and shows the closest
passages; until that threshold is calibrated (it needs the golden dataset), the check is
off. See [ADR-0006](docs/adr/0006-own-citation-markers.md).

```bash
make up && make ingest
make ask Q="A customer wants us to delete everything we hold on them. Do we have to?"
docker compose exec api lex ask --conversation <id> "And what are the exceptions?"
```

`lex ask` streams the answer, then lists the sources it cited with their EUR-Lex links,
and prints the conversation's ID for follow-up questions. It needs `ANTHROPIC_API_KEY`
and costs a few cents per question.

## API

`make up` starts Postgres, the API and Phoenix. The API's OpenAPI page is at
`http://127.0.0.1:8000/docs` (or the `API_HOST_PORT` you set).

| Endpoint | What it does |
|---|---|
| `POST /query` | Answers `{"question": ..., "conversation_id"?: ..., "filters"?: {...}}` as server-sent events: `meta`, `sources`, `delta`s, then `done`; or a `refusal`, a `reset` before a regenerated answer, an `error` |
| `GET /sources/{chunk_id}` | The cited text in its article, recital or guidance paragraph, with the span to highlight, an anchored EUR-Lex link and the neighbouring chunks |
| `POST /feedback` | A thumbs up or down on an answer, with an optional comment |
| `GET /corpus` | The documents and the date of each version |
| `POST /ingest`, `GET /ingest/{run_id}` | Ingestion as a background job (`Authorization: Bearer $LEX_ADMIN_TOKEN`) |
| `GET /health`, `GET /ready` | Liveness; readiness (database migrated, corpus ingested, models loaded, LLM key set) |

```bash
curl -N http://127.0.0.1:8000/query -H 'content-type: application/json' \
  -d '{"question": "When do we need a data protection impact assessment?"}'
```

Limits, all set in `.env`: 10 questions a minute and 100 a day per client address, a
16 KB body, 1,000 characters per question, 10 questions per conversation, and a hard daily
LLM spend cap (`LEX_DAILY_SPEND_CAP_USD`, $5 by default) enforced by reserving each call's
worst case before it is made ([ADR-0008](docs/adr/0008-hard-spend-cap-by-reservation.md)).
When the cap is reached, `/query` answers 503 `budget_exhausted`. Conversations idle for 30
days are deleted with their messages and feedback.

**Traces.** Each request is one OpenTelemetry trace: the rewrite, every search, fusion,
reranking, the gate and the generation, with each LLM call's model, tokens and cost. They
go to [Arize Phoenix](https://github.com/Arize-ai/phoenix) at `http://127.0.0.1:6006`
(`PHOENIX_HOST_PORT`), and every log line carries its trace ID
([ADR-0007](docs/adr/0007-phoenix-for-traces.md)). Prompts and answers appear on the spans
only in dev (`LEX_TRACE_CONTENT`). Phoenix's first start takes a couple of minutes.

## Evaluation

Lex is measured against a golden dataset of 120 questions
([evals/datasets/golden.yaml](evals/datasets/golden.yaml)): plain lookups, questions that
need several provisions, recitals or guidance, ambiguous questions, follow-ups, and 20
questions Lex must decline. Each category is split 1/3 dev (for tuning), 2/3 test (for the
reported numbers). [docs/EVALS.md](docs/EVALS.md) describes how the dataset is built and
reviewed, and how each metric is computed.

**The dataset is generated by an LLM and must be reviewed by hand.** Until every item is
reviewed, every result computed from it is provisional. Review status, generated from the
file with `uv run --project backend lex-eval status --update README.md`:

<!-- golden-status:start -->
No dataset has been generated yet.
<!-- golden-status:end -->

| Command | What it does |
|---|---|
| `make dataset` | Generate the dataset with the LLM (billed; needs `ANTHROPIC_API_KEY`, no database) |
| `make validate-dataset` | Check it against its schema, the frozen corpus and the quotas |
| `make review` | Review it item by item: approve, edit, reject or annotate |
| `make eval-retrieval` | recall@5, recall@10 and MRR@10 with 95% intervals on the test split (needs `make up && make ingest`) |
| `make calibrate ARGS="--write config/gate.yaml"` | Calibrate the confidence gate's thresholds on the dev split |
| `make eval` | Answer the test split with the live pipeline and score it: faithfulness, citation accuracy and validity, correctness, refusal rates, injection robustness, cost and latency, plus retrieval metrics (billed; an immediate re-run comes from the cache and costs nothing) |
| `make label RUN=<run_id>` | Label 30 of the run's answers by hand, blind to the judges (resumable) |
| `make agreement RUN=<run_id>` | Compare the judges with your labels (Cohen's κ) and measure their self-consistency |
| `make experiments` | Run the pre-registered experiments and generate [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (billed) |
| `make ci-subset`, `make baseline`, `make variance` | Set up the CI regression gate: its 20 dev items, its committed baseline, its thresholds from 3 uncached runs |
| `make gate` | The CI regression gate: fail if the subset regresses against the baseline |

Reports go to `evals/reports/<run_id>/` with their provenance (git SHA, dataset and corpus
hashes, config, models, command). Faithfulness and correctness are scored by LLM judges
whose rubrics are in [evals/rubrics](evals/rubrics/); their agreement with human labels is
published only once the labelling is done. **No results are published yet:** the dataset
has not been generated.

Architecture decisions are recorded in [docs/adr](docs/adr/).

## License

[MIT](LICENSE)
