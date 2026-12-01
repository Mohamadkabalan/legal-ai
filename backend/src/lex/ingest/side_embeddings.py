"""Embedding a chunk set with another model than the live one (``lex embed``).

The embedding sweep (PLAN.md, section 8.9, experiment (d)) compares embedding models on
the same chunks. Their vectors go to ``chunk_embeddings``, keyed by the model's name in
``config/models.yaml``; a chunk whose text, prefix or model changed is embedded again,
and the rows of deleted chunks go with them (cascade). Retrieval reads them when an eval
config sets ``retrieval.embedding_model``.
"""

import asyncio
import hashlib
from dataclasses import dataclass
from time import perf_counter

import structlog
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.db.models import Chunk, ChunkEmbedding
from lex.embeddings.base import Embedder
from lex.ingest.chunking.base import embedding_input

logger = structlog.get_logger(__name__)

BATCH = 64


@dataclass(frozen=True)
class EmbedReport:
    model: str
    chunk_set: str
    chunks: int
    embedded: int
    seconds: float


def content_hash(model_id: str, prefix: str, body: str) -> str:
    return hashlib.sha256(f"{model_id}\0{embedding_input(prefix, body)}".encode()).hexdigest()


async def embed_chunk_set(
    engine: AsyncEngine, model: str, embedder: Embedder, chunk_set: str
) -> EmbedReport:
    """Embed every chunk of ``chunk_set`` that has no current vector from ``model``."""
    started = perf_counter()
    async with engine.connect() as conn:
        chunks = (
            await conn.execute(
                select(Chunk.id, Chunk.context_prefix, Chunk.text).where(
                    Chunk.chunk_set == chunk_set
                )
            )
        ).all()
        stored = {
            row.chunk_id: row.content_hash
            for row in await conn.execute(
                select(ChunkEmbedding.chunk_id, ChunkEmbedding.content_hash)
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(ChunkEmbedding.embedding_model == model, Chunk.chunk_set == chunk_set)
            )
        }
    if not chunks:
        raise ValueError(f"chunk set {chunk_set!r} has no chunks; run lex ingest first")
    stale = [
        (row.id, row.context_prefix, row.text, digest)
        for row in chunks
        if stored.get(row.id)
        != (digest := content_hash(embedder.model_id, row.context_prefix, row.text))
    ]
    for first in range(0, len(stale), BATCH):
        batch = stale[first : first + BATCH]
        vectors = await asyncio.to_thread(
            embedder.embed_documents,
            [embedding_input(prefix, body) for _, prefix, body, _ in batch],
        )
        rows = [
            {"chunk_id": chunk_id, "embedding_model": model, "content_hash": digest,
             "embedding": vector}
            for (chunk_id, _, _, digest), vector in zip(batch, vectors, strict=True)
        ]  # fmt: skip
        statement = insert(ChunkEmbedding).values(rows)
        statement = statement.on_conflict_do_update(
            index_elements=["chunk_id", "embedding_model"],
            set_={
                "content_hash": statement.excluded.content_hash,
                "embedding": statement.excluded.embedding,
                "created_at": text("now()"),
            },
        )
        async with engine.begin() as conn:
            await conn.execute(statement)
        logger.info("embed.batch", model=model, done=first + len(batch), total=len(stale))
    return EmbedReport(model, chunk_set, len(chunks), len(stale), perf_counter() - started)
