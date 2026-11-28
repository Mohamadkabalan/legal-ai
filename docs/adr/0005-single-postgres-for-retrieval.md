# 0005. One Postgres for hybrid retrieval: pgvector, and BM25 computed from tsvector

- **Status:** accepted
- **Date:** 2026-11-27

## Context

Lex answers from about 3,400 chunks (two chunk sets over ten documents). Retrieval has to
find chunks by meaning ("can they make us delete their data" → the right to erasure), by
exact legal terms ("DPIA", "Annex III"), and by explicit reference ("Art. 6(1)(f) GDPR").
It also has to apply metadata filters (regulation, kind of text, article range), and stay
reproducible from a clean clone. The brief asked for pgvector and a tsvector "BM25-style"
keyword search.

## Decision

- **One database.** Chunks, their vectors, their full-text index and the metadata live in
  one Postgres 18 with pgvector 0.8. Each search is plain SQL (`lex/retrieval/store.py`),
  runs in its own transaction with a `statement_timeout`, and applies the same filters.
- **Vector search:** cosine distance over an HNSW index, `ef_search = 100`, with
  `hnsw.iterative_scan = relaxed_order` so that filters cannot starve the results; the
  relaxed order is sorted again.
- **Keyword search is BM25 over the tsvector lexemes**, not `ts_rank_cd`. Postgres parses
  text (the `english` configuration: stemming, stopwords) into the `tsv` column as before.
  A materialized view, `keyword_terms`, holds one row per chunk and lexeme with its term
  frequency and the chunk's length, and `keyword_stats` each chunk set's size and average
  length. A query matches any of its lexemes and is scored with BM25 (k1 = 1.2, b = 0.75;
  IDF from the chunk set). Ingestion refreshes both views `CONCURRENTLY` after every run.
- **Fusion** is reciprocal rank fusion (k = 60) in Python, per sub-query, over the vector
  list, the keyword list and the list of chunks covering explicit references.
- **Explicit references** are parsed by regex into citation labels ("Art. 6(1)(f) GDPR",
  falling back to "Art. 6(1) GDPR" and "Art. 6 GDPR"), looked up in `source_units`, and
  their chunks found through a GIN index on `chunks.refs`. Up to three are pinned at the
  head of the context.
- **Reranking** is a local cross-encoder (ADR-0003) on the top 30 fused candidates per
  sub-query, in a single worker thread, under a 3-second timeout; on timeout or error the
  fused order stands and the result says `degraded: rerank`. Pairs are scored in batches
  of 8 of similar length, because a batch is padded to its longest pair and chunk lengths
  vary threefold (structural chunks: median 134 tokens, maximum 400).

## Why BM25 instead of ts_rank_cd

Checked on the full corpus on 2026-11-27 (psql against the development database):

- `websearch_to_tsquery` requires every lexeme. A question in plain words ("A customer
  wants us to delete everything we hold on them. Do we have to, and are there
  exceptions?") matched **0** chunks.
- With any lexeme allowed, `ts_rank_cd` has no IDF: frequent words dominate. For "right
  to erasure exceptions", none of the top five chunks was in Art. 17 GDPR.
- BM25 over the same lexemes ranked Art. 17(2), 18(2) and 19 GDPR and the EDPB paragraphs
  on erasure first; for "DPIA ... data protection impact assessment" it found
  Art. 35(5) GDPR; for "systemic risk threshold floating point operations",
  Art. 51(2) AI Act and recitals 111 and 112.
- Computing term frequencies by unnesting each candidate's tsvector at query time was
  slow in a prototype, because frequent lexemes make most chunks candidates; reading them
  from the materialized view is what `keyword` measures in `lex search-bench` (PLAN.md,
  section 15).

## Alternatives considered

- **A separate search engine** (Qdrant, Elasticsearch, OpenSearch): a second store to
  deploy, back up and keep in sync, for a corpus that fits easily in Postgres.
- **ParadeDB `pg_search`** (BM25 with a Tantivy index): a custom Postgres image; still
  tracked as PLAN-3, to compare against this BM25.
- **`ts_rank_cd`, as first planned**, and AND semantics: see above.
- **A term table maintained per chunk by the ingest code**: exact, but more code than one
  `REFRESH MATERIALIZED VIEW` per run.
- **Fusion in SQL**: possible, but harder to read and to unit-test than 15 lines of Python.

## Consequences

- On the development laptop, the searches take p50 207 ms and p95 648 ms together, but
  reranking 30 candidates takes far longer than its 3-second budget with either local
  model (PLAN.md, section 15). The reranker, its candidate count and the hardware are an
  open question (PLAN.md, Q11); the timeout keeps answers coming meanwhile.

- One `REFRESH ... CONCURRENTLY` of the term views per ingest run, a few seconds for the
  corpus; searches keep reading the old views meanwhile. Between a document's commit and
  the refresh at the end of the run, keyword search sees the previous terms.
- `keyword_terms` holds 236,800 rows for the corpus: 24 MB, 35 MB with its two indexes
  (`pg_relation_size` and `pg_total_relation_size`, 2026-11-27).
- IDF is computed per chunk set, so the fixed-size and structural sets are scored
  independently, as the experiments need.
- Postgres stemming is English and British-spelled terms in the corpus differ from
  American ones ("minimisation" and "minimization" have different stems), so the glossary
  adds British forms to keyword queries.
