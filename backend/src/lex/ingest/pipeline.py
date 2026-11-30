"""``lex ingest``: from snapshots to documents, units and embedded chunks in Postgres.

Each document is read from its snapshot, parsed and chunked again on every run; that
takes seconds. Only chunks whose content hash (model, context prefix and text) is new or
changed are embedded, which is the slow part, so a second run embeds nothing. Each
document is written in one transaction, and rows that did not change are not rewritten.

After the documents, the term tables of keyword search are rebuilt from the chunks.

A Postgres advisory lock allows one run at a time. A run still marked ``running`` when
the next one starts was interrupted, and is marked ``abandoned``.
"""

import asyncio
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import structlog
from sqlalchemy import ColumnElement, bindparam, delete, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from lex.db.models import EMBEDDING_DIMENSIONS, Chunk, Document, IngestionRun, SourceUnit, stable_id
from lex.embeddings.base import Embedder
from lex.ingest.chunking import CHUNK_SETS, chunker
from lex.ingest.chunking.base import ChunkDraft
from lex.ingest.document import ParsedDocument
from lex.ingest.snapshots import content_sha256, load_snapshot
from lex.ingest.sources import Source, parse_source

logger = structlog.get_logger(__name__)

LOCK_KEY = 0x6C6578_0001  # "lex", lock 1: ingestion
EMBED_BATCH = 64

# Chunk columns that can change without the content (and so the embedding) changing.
_CHUNK_METADATA = (
    "primary_ref", "refs", "unit_kind", "article_no", "path", "citation_label",
    "char_start", "char_end", "token_count",
)  # fmt: skip


class IngestBusyError(RuntimeError):
    """Another ingestion run holds the lock."""


@dataclass
class ChunkSetStats:
    chunks: int = 0
    added: int = 0
    updated: int = 0
    """Same key, new content: re-embedded."""
    unchanged: int = 0
    deleted: int = 0

    @property
    def embedded(self) -> int:
        return self.added + self.updated


@dataclass
class DocumentStats:
    slug: str
    units: int
    chunk_sets: dict[str, ChunkSetStats]
    embed_seconds: float
    seconds: float

    @property
    def embedded(self) -> int:
        return sum(stats.embedded for stats in self.chunk_sets.values())


@dataclass
class IngestReport:
    run_id: uuid.UUID
    documents: list[DocumentStats] = field(default_factory=list)
    deleted_documents: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def embedded(self) -> int:
        return sum(doc.embedded for doc in self.documents)

    def as_json(self) -> dict[str, Any]:
        return {
            "embedded": self.embedded,
            "seconds": round(self.seconds, 1),
            "deleted_documents": self.deleted_documents,
            "documents": {
                doc.slug: {
                    "units": doc.units,
                    "seconds": round(doc.seconds, 1),
                    "embed_seconds": round(doc.embed_seconds, 1),
                    "chunk_sets": {name: asdict(stats) for name, stats in doc.chunk_sets.items()},
                }
                for doc in self.documents
            },
        }


async def ingest(
    engine: AsyncEngine,
    sources: Sequence[Source],
    snapshots_dir: Path,
    embedder: Embedder,
    *,
    chunk_sets: Sequence[str] = CHUNK_SETS,
    prune: bool = False,
    trigger: str = "cli",
    run_id: uuid.UUID | None = None,
) -> IngestReport:
    """Bring the database in line with the snapshots of ``sources``.

    With ``prune``, documents whose source is not in ``sources`` are deleted. ``run_id``
    names the run in ``ingestion_runs``, for a caller that announces it before the run
    starts (``POST /ingest``).
    """
    if embedder.dimensions != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"{embedder.model_id} has {embedder.dimensions} dimensions; "
            f"the schema stores {EMBEDDING_DIMENSIONS}"
        )
    for name in chunk_sets:
        chunker(name, embedder.tokenizer)  # fail fast on an unknown chunk set
    started = perf_counter()
    async with engine.connect() as lock:
        if not await lock.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": LOCK_KEY}):
            raise IngestBusyError("another ingestion run is in progress")
        try:
            report = IngestReport(
                run_id=await _start_run(engine, chunk_sets, trigger, run_id or uuid.uuid4())
            )
            try:
                for source in sources:
                    report.documents.append(
                        await _ingest_document(engine, source, snapshots_dir, embedder, chunk_sets)
                    )
                if prune:
                    report.deleted_documents = await _prune(engine, [s.slug for s in sources])
                await _refresh_keyword_terms(engine)
            except BaseException as error:
                await _finish_run(engine, report, "failed", error=repr(error))
                raise
            report.seconds = perf_counter() - started
            await _finish_run(engine, report, "completed")
        finally:
            await lock.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": LOCK_KEY})
            await lock.commit()
    return report


async def _start_run(
    engine: AsyncEngine, chunk_sets: Sequence[str], trigger: str, run_id: uuid.UUID
) -> uuid.UUID:
    now = datetime.now(UTC)
    async with engine.begin() as conn:
        # We hold the lock, so a run still marked running was interrupted.
        await conn.execute(
            update(IngestionRun)
            .where(IngestionRun.status == "running")
            .values(status="abandoned", finished_at=now, error="interrupted before it finished")
        )
        await conn.execute(
            insert(IngestionRun).values(
                id=run_id,
                trigger=trigger,
                chunk_sets=list(chunk_sets),
                status="running",
                started_at=now,
            )
        )
    return run_id


async def _finish_run(
    engine: AsyncEngine, report: IngestReport, status: str, *, error: str | None = None
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            update(IngestionRun)
            .where(IngestionRun.id == report.run_id)
            .values(
                status=status, finished_at=datetime.now(UTC), stats=report.as_json(), error=error
            )
        )


async def _ingest_document(
    engine: AsyncEngine,
    source: Source,
    snapshots_dir: Path,
    embedder: Embedder,
    chunk_sets: Sequence[str],
) -> DocumentStats:
    started = perf_counter()
    files = await asyncio.to_thread(load_snapshot, snapshots_dir, source.slug)
    doc = await asyncio.to_thread(parse_source, source, files)
    drafts = {
        name: await asyncio.to_thread(chunker(name, embedder.tokenizer).chunk, doc)
        for name in chunk_sets
    }
    document_id = stable_id("document", source.slug)
    existing = await _existing_chunks(engine, document_id, chunk_sets)

    stale = [
        draft
        for chunk_drafts in drafts.values()
        for draft in chunk_drafts
        if existing.get(draft.key, {}).get("content_hash") != draft.content_hash(embedder.model_id)
    ]
    embed_started = perf_counter()
    vectors = await _embed(embedder, stale, source.slug)
    embed_seconds = perf_counter() - embed_started

    now = datetime.now(UTC)
    async with engine.begin() as conn:
        await _upsert_document(conn, document_id, source, doc, content_sha256(files), now)
        await _sync_units(conn, document_id, doc)
        stats = {
            name: await _sync_chunks(
                conn, document_id, name, chunk_drafts, existing, vectors, embedder.model_id, now
            )
            for name, chunk_drafts in drafts.items()
        }
    result = DocumentStats(
        source.slug, len(doc.units), stats, embed_seconds, perf_counter() - started
    )
    logger.info(
        "ingest.document",
        slug=source.slug,
        embedded=result.embedded,
        seconds=round(result.seconds, 1),
    )
    return result


async def _existing_chunks(
    engine: AsyncEngine, document_id: uuid.UUID, chunk_sets: Sequence[str]
) -> dict[str, dict[str, Any]]:
    columns = [
        Chunk.key,
        Chunk.chunk_set,
        Chunk.content_hash,
        *(getattr(Chunk, name) for name in _CHUNK_METADATA),
    ]
    async with engine.connect() as conn:
        rows = await conn.execute(
            select(*columns).where(
                Chunk.document_id == document_id, Chunk.chunk_set.in_(chunk_sets)
            )
        )
        return {row.key: dict(row._mapping) for row in rows}


async def _embed(embedder: Embedder, drafts: list[ChunkDraft], slug: str) -> dict[str, list[float]]:
    vectors: dict[str, list[float]] = {}
    for first in range(0, len(drafts), EMBED_BATCH):
        batch = drafts[first : first + EMBED_BATCH]
        embedded = await asyncio.to_thread(
            embedder.embed_documents, [draft.embedding_input for draft in batch]
        )
        vectors.update(zip((draft.key for draft in batch), embedded, strict=True))
        logger.info("ingest.embedding", slug=slug, done=len(vectors), total=len(drafts))
    return vectors


async def _upsert_document(
    conn: AsyncConnection,
    document_id: uuid.UUID,
    source: Source,
    doc: ParsedDocument,
    raw_sha256: str,
    now: datetime,
) -> None:
    values = {
        "slug": source.slug,
        "title": source.title,
        "short_title": source.short_title,
        "kind": source.kind,
        "regulation": source.regulation,
        "source_format": source.format,
        "celex": source.celex,
        "source_url": source.source_url,
        "official_url": str(source.official_url),
        "version_date": source.version_date,
        "raw_sha256": raw_sha256,
        "text": doc.text,
    }
    stmt = insert(Document).values(id=document_id, ingested_at=now, **values)
    await conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[Document.id],
            set_={**values, "ingested_at": now},
            where=_changed(Document, stmt, values),
        )
    )


async def _sync_units(conn: AsyncConnection, document_id: uuid.UUID, doc: ParsedDocument) -> None:
    rows = [
        {
            "id": stable_id("unit", unit.ref),
            "document_id": document_id,
            "parent_id": stable_id("unit", unit.parent_ref) if unit.parent_ref else None,
            "ref": unit.ref,
            "kind": unit.kind,
            "label": unit.label,
            "heading": unit.heading,
            "path": unit.path,
            "citation_label": unit.citation_label,
            "article_no": unit.article_no,
            "article_suffix": unit.article_suffix,
            "ordinal": unit.ordinal,
            "char_start": unit.char_start,
            "body_start": unit.body_start,
            "char_end": unit.char_end,
            "page": unit.page,
        }
        for unit in doc.units  # parents come before their children
    ]
    if rows:
        columns = [name for name in rows[0] if name != "id"]
        stmt = insert(SourceUnit)
        await conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[SourceUnit.id],
                set_={name: stmt.excluded[name] for name in columns},
                where=_changed(SourceUnit, stmt, columns),
            ),
            rows,
        )
    await conn.execute(
        delete(SourceUnit).where(
            SourceUnit.document_id == document_id, SourceUnit.id.not_in([row["id"] for row in rows])
        )
    )


async def _sync_chunks(
    conn: AsyncConnection,
    document_id: uuid.UUID,
    chunk_set: str,
    drafts: list[ChunkDraft],
    existing: dict[str, dict[str, Any]],
    vectors: dict[str, list[float]],
    model_id: str,
    now: datetime,
) -> ChunkSetStats:
    stats = ChunkSetStats(chunks=len(drafts))
    embedded_rows, moved_rows = [], []
    for draft in drafts:
        metadata = {name: getattr(draft, name) for name in _CHUNK_METADATA} | {
            "refs": list(draft.refs)
        }
        if draft.key in vectors:
            if draft.key in existing:
                stats.updated += 1
            else:
                stats.added += 1
            embedded_rows.append(
                {
                    "id": stable_id("chunk", draft.key),
                    "key": draft.key,
                    "chunk_set": draft.chunk_set,
                    "document_id": document_id,
                    **metadata,
                    "text": draft.text,
                    "context_prefix": draft.context_prefix,
                    "content_hash": draft.content_hash(model_id),
                    "embedding_model": model_id,
                    "embedding": vectors[draft.key],
                    "created_at": now,
                    "updated_at": now,
                }
            )
        else:
            stats.unchanged += 1
            old = existing[draft.key]
            if any(old[name] != value for name, value in metadata.items()):
                moved_rows.append(
                    {"chunk_id": stable_id("chunk", draft.key), **metadata, "updated_at": now}
                )

    if embedded_rows:
        stmt = insert(Chunk)
        replaced = [name for name in embedded_rows[0] if name not in ("id", "created_at")]
        await conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[Chunk.id], set_={name: stmt.excluded[name] for name in replaced}
            ),
            embedded_rows,
        )
    if moved_rows:  # offsets or labels changed, the content did not: no need to re-embed
        await conn.execute(update(Chunk).where(Chunk.id == bindparam("chunk_id")), moved_rows)

    current = {draft.key for draft in drafts}
    gone = [
        key for key, row in existing.items() if row["chunk_set"] == chunk_set and key not in current
    ]
    if gone:
        await conn.execute(delete(Chunk).where(Chunk.key.in_(gone)))
    stats.deleted = len(gone)
    return stats


async def _refresh_keyword_terms(engine: AsyncEngine) -> None:
    """Rebuild the term tables of keyword search (migration 0005) from the chunks.

    CONCURRENTLY keeps them readable meanwhile; this takes a few seconds for the corpus.
    """
    async with engine.begin() as conn:
        await conn.execute(text("REFRESH MATERIALIZED VIEW CONCURRENTLY keyword_terms"))
        await conn.execute(text("REFRESH MATERIALIZED VIEW CONCURRENTLY keyword_stats"))


async def _prune(engine: AsyncEngine, slugs: list[str]) -> list[str]:
    async with engine.begin() as conn:
        deleted = await conn.execute(
            delete(Document).where(Document.slug.not_in(slugs)).returning(Document.slug)
        )
        return sorted(deleted.scalars())


def _changed(table: type[Any], stmt: Any, columns: Iterable[str]) -> ColumnElement[bool]:
    """``WHERE`` clause for an upsert: only rewrite the row when a column really changed."""
    return or_(*(getattr(table, name).is_distinct_from(stmt.excluded[name]) for name in columns))
