# Experiments

**Status: pre-registered, not run.** The experiments below were fixed on 2026-11-30,
before any result existed ([evals/experiments.yaml](../evals/experiments.yaml); PLAN.md,
section 8.9). They need the golden dataset, which needs an API key and the eval budget.
The results section is generated from the reports by `lex-eval experiments`; no number
in it is typed by hand.

## Design

- **One factor at a time.** Each variant is an eval config
  ([evals/configs](../evals/configs/)) that differs from `default` in one setting.
  Interactions between factors are not measured.
- **Same items.** Every variant runs on the 80 test items (67 answerable). Differences
  are variant minus baseline over the items both runs scored, with a **paired bootstrap
  95% interval** (10,000 resamples); a difference is called significant only when its
  interval excludes 0.
- **Answer-level variants** get the full answer eval (faithfulness, citation accuracy,
  correctness, refusal rates; see [EVALS.md](EVALS.md)), and each first calibrates its own
  confidence gate on the dev split, since gate thresholds hold only for the reranker,
  embedding model and chunk set they were calibrated on. **Retrieval-level variants** get
  recall@5, recall@10 and MRR@10 only, which costs no more than their cached rewrites.
- **Small n.** With 67 answerable items, small differences will not be significant; "no
  significant difference" is a legitimate result and is reported as one.

| ID | Factor | Variants (config) | Level |
|---|---|---|---|
| (a) | Chunking | `fixed-500-v1` (`chunking-fixed`), `structural-v1` without context prefixes (`chunking-noprefix`), against `structural-v1` | Answers |
| (b) | Retrieval mode | vector only (`mode-vector`, answers), keyword only (`mode-keyword`, retrieval), against hybrid RRF | Answers / retrieval |
| (c) | Reranker | none (`rerank-off`, answers), `ms-marco-MiniLM-L-12-v2` (`rerank-minilm`, retrieval), against `bge-reranker-base`; with rerank latency | Answers / retrieval |
| (d) | Cheap extras | LLM rewrite off (`rewrite-off`), reference resolver off (`refs-off`), `bge-small-en-v1.5` (`embed-bge-small`) and `snowflake-arctic-embed-m` (`embed-arctic-m`) embeddings, against `bge-base-en-v1.5` | Retrieval |

The reranker runs with its timeout lifted to 600 s in every config, so its effect on
quality is measured apart from its latency (PLAN.md, section 14, Q11); its latency is in
the table of (c).

## Running them

```bash
make up && make ingest                                    # the corpus
docker compose exec -T api lex ingest --chunk-set structural-noprefix-v1   # for (a)
docker compose exec -T api lex embed --model bge-small-en-v1.5            # for (d)
docker compose exec -T api lex embed --model snowflake-arctic-embed-m     # for (d)
make experiments                                          # every run, then the tables
```

`make experiments` (`lex-eval experiments`) records each run in
`evals/experiments/runs.json` and skips configs that already have one, so an interrupted
run resumes; `ARGS="--only rerank-off --force"` reruns one config, and
`ARGS=--doc-only` regenerates the tables. *Planning estimate:* about $11 per answer-level
config uncached (5 of them, the baseline included), and cents for the retrieval-level
ones.

## Results

<!-- experiments:start -->
No experiment has run yet: the baseline (`default`) has no run in `evals/experiments/runs.json`. Run `make experiments`.
<!-- experiments:end -->

## Analysis

Not written yet. It will be written by hand, after the runs exist: what moved the
numbers and why, with example items from the reports.
