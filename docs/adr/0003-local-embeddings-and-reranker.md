# 0003. Local ONNX embeddings and reranker, pinned to exact revisions

- **Status:** accepted
- **Date:** 2026-11-27

## Context

The brief requires that a reviewer can run everything with one API key, and evals must be
reproducible. Embeddings are computed for every chunk at ingest and for every query.

## Decision

- Embeddings come from `BAAI/bge-base-en-v1.5` (768 dimensions, MIT) run locally with
  fastembed/onnxruntime, behind an `Embedder` protocol with a deterministic fake for tests.
- The model is pinned in `config/models.yaml` to one commit of `Qdrant/bge-base-en-v1.5-onnx-Q`
  and the model file's sha256. fastembed always fetches the latest revision, so the pinned
  files are downloaded with huggingface_hub and handed to fastembed as `specific_model_path`.
- The vector width (768) is fixed by the migration; another width needs a migration and a
  re-embed. Every chunk stores the model id with revision, and its content hash covers it.
- The reranker (Phase 5) follows the same pattern: `BAAI/bge-reranker-base` via fastembed.

## Alternatives considered

- Hosted embeddings (Voyage `voyage-law-2`, OpenAI): a second API key and per-call cost
  (tracked as PLAN-4).
- sentence-transformers with torch: adds 1–2 GB to the image.

## Consequences

- No second key; embeddings are deterministic and free to recompute.
- CPU cost is real: on the development laptop under load, 150–300 tokens/s, so a first full
  ingest takes tens of minutes. Re-ingests embed only changed chunks.
- The model (about 220 MB) is downloaded on first use into a Docker volume, not the image.
