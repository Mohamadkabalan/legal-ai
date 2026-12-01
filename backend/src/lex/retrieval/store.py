"""The searches retrieval runs in Postgres: vector, keyword (BM25) and explicit references.

Each search runs in its own transaction with a ``statement_timeout``, so a slow search
fails on its own and the retriever can fall back to the others. Filters are applied in
SQL; an unset filter is passed as NULL.

Keyword search scores BM25 (k1 = 1.2, b = 0.75) over the lexemes of the chunks' ``tsv``
(Postgres full-text parsing, the ``english`` configuration), read from the
``keyword_terms`` and ``keyword_stats`` materialized views (migration 0005). The query
matches any of its lexemes, and IDF makes rare ones count: ``ts_rank_cd`` has no IDF, and
requiring every lexeme matches nothing for a question in plain words.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from lex.db.models import EMBEDDING_DIMENSIONS
from lex.ingest.chunking.base import embedding_input
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.refs import Mention

MAX_REFS = 8
"""Most explicit references looked up per question."""


@dataclass(frozen=True)
class Hit:
    chunk_id: uuid.UUID
    score: float
    """Cosine similarity for vector search, BM25 for keyword search."""


@dataclass(frozen=True)
class RefHit:
    ref: str
    chunk_id: uuid.UUID


@dataclass(frozen=True)
class ChunkRecord:
    id: uuid.UUID
    document: str
    """The document's slug."""
    short_title: str
    version_date: date
    official_url: str
    primary_ref: str
    refs: tuple[str, ...]
    unit_kind: str
    article_no: int | None
    path: str
    citation_label: str
    char_start: int
    char_end: int
    text: str
    context_prefix: str

    @property
    def passage(self) -> str:
        """What the reranker reads: the text with its context prefix, as embedded."""
        return embedding_input(self.context_prefix, self.text)


class CorpusStore(Protocol):
    async def vector_search(self, embedding: Sequence[float], filters: Filters) -> list[Hit]: ...

    async def keyword_search(self, query: str, filters: Filters) -> list[Hit]: ...

    async def resolve(self, mentions: Sequence[Mention]) -> list[str]:
        """The refs of the units the mentions name, without repeats, at most ``MAX_REFS``."""
        ...

    async def ref_search(
        self, refs: Sequence[str], embedding: Sequence[float] | None, filters: Filters
    ) -> list[RefHit]:
        """Chunks covering each ref, closest to ``embedding`` first (in document order
        without one), grouped by ref in the order given."""
        ...

    async def fetch(self, ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, ChunkRecord]: ...


# Appended to the queries below (constant strings: values are always bound parameters).
# Column names are unqualified: each query filters a relation that has them (chunks, or
# the keyword_terms view).
_FILTERS = """
    AND (CAST(:regulations AS text[]) IS NULL OR document_id IN (
        SELECT id FROM documents WHERE regulation = ANY(CAST(:regulations AS text[]))))
    AND (CAST(:kinds AS text[]) IS NULL OR unit_kind = ANY(CAST(:kinds AS text[])))
    AND (CAST(:article_from AS int) IS NULL
         OR article_no BETWEEN CAST(:article_from AS int) AND CAST(:article_to AS int))
"""

# relaxed_order lets HNSW keep scanning until enough rows pass the filters; its results
# can be slightly out of order, so they are sorted again.
# {source} and {vector}: chunks.embedding, or another model's vectors (see _sources).
_VECTOR = (
    """
    WITH nearest AS MATERIALIZED (
        SELECT c.id, {vector} <=> CAST(:embedding AS vector) AS distance
        FROM {source}
        WHERE c.chunk_set = :chunk_set"""
    + _FILTERS
    + """
        ORDER BY distance
        LIMIT :limit
    )
    SELECT id, 1 - distance AS score FROM nearest ORDER BY distance, id
    """
)

_KEYWORD = (
    """
    WITH query AS (
        SELECT unnest(tsvector_to_array(to_tsvector('english', :query))) AS lexeme
    ),
    stats AS (SELECT chunks, avg_length FROM keyword_stats WHERE chunk_set = :chunk_set),
    idf AS (
        SELECT t.lexeme, ln(1 + (s.chunks - count(*) + 0.5) / (count(*) + 0.5)) AS idf
        FROM keyword_terms AS t JOIN query USING (lexeme) CROSS JOIN stats AS s
        WHERE t.chunk_set = :chunk_set
        GROUP BY t.lexeme, s.chunks
    )
    SELECT t.chunk_id AS id,
           sum(idf.idf * t.tf * 2.2 / (t.tf + 1.2 * (0.25 + 0.75 * t.length / s.avg_length)))
               AS score
    FROM keyword_terms AS t JOIN idf USING (lexeme) CROSS JOIN stats AS s
    WHERE t.chunk_set = :chunk_set
      AND t.lexeme = ANY(tsvector_to_array(to_tsvector('english', :query)))"""
    + _FILTERS
    + """
    GROUP BY t.chunk_id
    ORDER BY score DESC, t.chunk_id
    LIMIT :limit
    """
)

_RESOLVE = "SELECT citation_label, ref FROM source_units WHERE citation_label = ANY(:labels)"

_REFS = (
    """
    SELECT r.ref, c.id
    FROM unnest(CAST(:refs AS text[])) WITH ORDINALITY AS r(ref, position)
    CROSS JOIN LATERAL (
        SELECT c.id, {vector} <=> CAST(:embedding AS vector) AS distance, c.char_start
        FROM {source}
        WHERE c.chunk_set = :chunk_set AND c.refs @> ARRAY[r.ref]"""
    + _FILTERS
    + """
        ORDER BY distance NULLS LAST, char_start, id
        LIMIT :limit
    ) AS c
    ORDER BY r.position, c.distance NULLS LAST, c.char_start, c.id
    """
)

_FETCH = """
    SELECT c.id, d.slug AS document, d.short_title, d.version_date, d.official_url,
           c.primary_ref, c.refs, c.unit_kind, c.article_no, c.path, c.citation_label,
           c.char_start, c.char_end, c.text, c.context_prefix
    FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
    WHERE c.id = ANY(CAST(:ids AS uuid[]))
"""

_SIDE = (
    "chunks AS c {join} chunk_embeddings AS e"
    " ON e.chunk_id = c.id AND e.embedding_model = :embedding_model"
)


class PostgresCorpus:
    def __init__(self, engine: AsyncEngine, config: RetrievalConfig) -> None:
        self._engine = engine
        self._config = config
        side = config.embedding_model is not None
        # Another model's vectors have their own dimension, so the parameter is untyped.
        embedding = bindparam("embedding", type_=VECTOR() if side else VECTOR(EMBEDDING_DIMENSIONS))
        vector = "e.embedding" if side else "c.embedding"
        self._vector_sql = text(
            _VECTOR.format(
                source=_SIDE.format(join="JOIN") if side else "chunks AS c", vector=vector
            )
        ).bindparams(embedding)
        # A chunk without the other model's vector still answers its reference.
        self._refs_sql = text(
            _REFS.format(
                source=_SIDE.format(join="LEFT JOIN") if side else "chunks AS c", vector=vector
            )
        ).bindparams(embedding)

    async def vector_search(self, embedding: Sequence[float], filters: Filters) -> list[Hit]:
        async with self._engine.begin() as conn:
            await self._limit_time(conn)
            await conn.execute(
                text(
                    "SELECT set_config('hnsw.ef_search', :ef_search, true),"
                    " set_config('hnsw.iterative_scan', 'relaxed_order', true)"
                ),
                {"ef_search": str(self._config.ef_search)},
            )
            rows = await conn.execute(
                self._vector_sql, {"embedding": list(embedding), **self._params(filters)}
            )
            return [Hit(row.id, float(row.score)) for row in rows]

    async def keyword_search(self, query: str, filters: Filters) -> list[Hit]:
        async with self._engine.begin() as conn:
            await self._limit_time(conn)
            rows = await conn.execute(text(_KEYWORD), {"query": query, **self._params(filters)})
            return [Hit(row.id, float(row.score)) for row in rows]

    async def resolve(self, mentions: Sequence[Mention]) -> list[str]:
        labels = sorted({label for m in mentions for chain in m.chains for label in chain})
        if not labels:
            return []
        async with self._engine.begin() as conn:
            await self._limit_time(conn)
            rows = await conn.execute(
                text(_RESOLVE).bindparams(bindparam("labels", type_=ARRAY(Text()))),
                {"labels": labels},
            )
            ref_by_label = {row.citation_label: row.ref for row in rows}
        refs: dict[str, None] = {}
        for mention in mentions:
            for chain in mention.chains:
                found = [ref_by_label[label] for label in chain if label in ref_by_label]
                if found:
                    refs.setdefault(found[0])
        return list(refs)[:MAX_REFS]

    async def ref_search(
        self, refs: Sequence[str], embedding: Sequence[float] | None, filters: Filters
    ) -> list[RefHit]:
        async with self._engine.begin() as conn:
            await self._limit_time(conn)
            rows = await conn.execute(
                self._refs_sql,
                {
                    "refs": list(refs),
                    "embedding": list(embedding) if embedding is not None else None,
                    **self._params(filters),
                },
            )
            return [RefHit(row.ref, row.id) for row in rows]

    async def fetch(self, ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, ChunkRecord]:
        async with self._engine.begin() as conn:
            await self._limit_time(conn)
            rows = await conn.execute(text(_FETCH), {"ids": list(ids)})
            return {
                row.id: ChunkRecord(**{**row._asdict(), "refs": tuple(row.refs)}) for row in rows
            }

    async def _limit_time(self, conn: AsyncConnection) -> None:
        await conn.execute(
            text("SELECT set_config('statement_timeout', :timeout, true)"),
            {"timeout": str(self._config.statement_timeout_ms)},
        )

    def _params(self, filters: Filters) -> dict[str, Any]:
        article_from, article_to = filters.article_range or (None, None)
        return {
            "chunk_set": self._config.chunk_set,
            "embedding_model": self._config.embedding_model,
            "limit": self._config.candidates,
            "regulations": list(filters.regulations) or None,
            "kinds": list(filters.kinds) or None,
            "article_from": article_from,
            "article_to": article_to,
        }
