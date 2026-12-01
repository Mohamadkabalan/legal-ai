"""Corpus tables (documents, their units, chunks, ingestion runs) and the spend ledger.

See PLAN.md, section 4. The materialized views that keyword search reads
(``keyword_terms``, ``keyword_stats``) are defined in migration 0005 and queried in SQL
(``lex.retrieval.store``); they are not mapped here.
"""

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    Computed,
    ForeignKey,
    Index,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from lex.db.base import Base

EMBEDDING_DIMENSIONS = 768
"""Fixed by the schema. A model with another width needs a migration and a re-embed."""

LEX_NAMESPACE = uuid.UUID("5d0f8f1e-3c1a-4f4e-9a59-2f0b6f6c9e21")
"""Namespace for the deterministic (uuid5) ids of documents, units and chunks."""


def stable_id(kind: str, key: str) -> uuid.UUID:
    return uuid.uuid5(LEX_NAMESPACE, f"{kind}:{key}")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("kind IN ('regulation', 'recitals', 'guidance')", name="kind"),
        CheckConstraint("regulation IN ('ai-act', 'gdpr')", name="regulation"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(unique=True)
    title: Mapped[str]
    short_title: Mapped[str]
    kind: Mapped[str]
    regulation: Mapped[str | None]
    """``ai-act`` or ``gdpr``. Empty only for documents ingested before migration 0005,
    until the next ingest."""
    source_format: Mapped[str]
    celex: Mapped[str | None]
    source_url: Mapped[str]
    official_url: Mapped[str]
    version_date: Mapped[date]
    language: Mapped[str] = mapped_column(server_default="en")
    raw_sha256: Mapped[str]
    text: Mapped[str]
    """The canonical text; all unit and chunk offsets point into it."""
    ingested_at: Mapped[datetime]
    """When this content was last stored; unchanged on a re-ingest of the same content."""


class SourceUnit(Base):
    __tablename__ = "source_units"
    __table_args__ = (UniqueConstraint("document_id", "ref"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("source_units.id", ondelete="CASCADE")
    )
    ref: Mapped[str]
    kind: Mapped[str]
    label: Mapped[str]
    heading: Mapped[str | None]
    path: Mapped[str]
    citation_label: Mapped[str]
    article_no: Mapped[int | None]
    article_suffix: Mapped[str | None]
    ordinal: Mapped[int]
    char_start: Mapped[int]
    body_start: Mapped[int]
    char_end: Mapped[int]
    page: Mapped[int | None]
    """For PDF sources: the page the unit starts on."""


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index("ix_chunks_chunk_set_document_id", "chunk_set", "document_id"),
        Index("ix_chunks_chunk_set_article_no", "chunk_set", "article_no"),
        Index("ix_chunks_refs", "refs", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(unique=True)
    chunk_set: Mapped[str]
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    primary_ref: Mapped[str]
    refs: Mapped[list[str]] = mapped_column(ARRAY(Text()))
    unit_kind: Mapped[str]
    article_no: Mapped[int | None]
    path: Mapped[str]
    citation_label: Mapped[str]
    char_start: Mapped[int]
    char_end: Mapped[int]
    text: Mapped[str]
    context_prefix: Mapped[str]
    token_count: Mapped[int]
    content_hash: Mapped[str]
    embedding_model: Mapped[str]
    embedding: Mapped[Any] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR(),
        Computed(
            "to_tsvector('english'::regconfig, context_prefix || ' ' || text)", persisted=True
        ),
    )
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]


class ChunkEmbedding(Base):
    """A chunk embedded by another model than the live one (``lex embed``), for the
    embedding sweep. Any dimension; searched exactly, without an index."""

    __tablename__ = "chunk_embeddings"

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True
    )
    embedding_model: Mapped[str] = mapped_column(primary_key=True)
    """The key of the model in ``config/models.yaml``."""
    content_hash: Mapped[str]
    """``ChunkDraft.content_hash`` with this model's ID: a changed chunk is embedded again."""
    embedding: Mapped[Any] = mapped_column(VECTOR())
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    __table_args__ = (
        CheckConstraint("status IN ('running', 'completed', 'failed', 'abandoned')", name="status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    trigger: Mapped[str]
    chunk_sets: Mapped[list[str]] = mapped_column(ARRAY(Text()))
    status: Mapped[str]
    started_at: Mapped[datetime]
    finished_at: Mapped[datetime | None]
    stats: Mapped[dict[str, Any]] = mapped_column(server_default=text("'{}'::jsonb"))
    error: Mapped[str | None]


class LlmCall(Base):
    """The spend ledger: one row per LLM call, reserved before the call is made.

    A ``reserved`` row counts at its worst-case ``reserved_usd`` towards the day's spend;
    a settled row counts at its ``cost_usd``.
    """

    __tablename__ = "llm_calls"
    __table_args__ = (
        CheckConstraint("status IN ('reserved', 'completed', 'failed')", name="status"),
        Index("ix_llm_calls_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    request_id: Mapped[str | None]
    purpose: Mapped[str]
    """The LLM role: rewrite, generate, judge or dataset."""
    provider: Mapped[str]
    model: Mapped[str]
    """The model requested."""
    served_model: Mapped[str | None]
    """The model that answered: a fallback model if the requested one declined."""
    status: Mapped[str]
    reserved_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6))
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cache_read_tokens: Mapped[int | None]
    cache_write_tokens: Mapped[int | None]
    latency_ms: Mapped[int | None]
    error: Mapped[str | None]
    """The error code of a failed call."""
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_last_active_at", "last_active_at"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    last_active_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    """Retention deletes conversations idle for longer than the retention period."""


class ChatMessage(Base):
    """One turn: the user's question, or the assistant's answer, refusal or failure."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="role"),
        CheckConstraint(
            "refusal_code IN ('out_of_scope', 'low_confidence', 'no_support', 'provider_refusal')",
            name="refusal_code",
        ),
        Index("ix_messages_conversation_id_created_at", "conversation_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE")
    )
    role: Mapped[str]
    content: Mapped[str]
    """The question, or the validated answer text with its ``[S#]`` markers, or the
    refusal message."""
    standalone_query: Mapped[str | None]
    sub_queries: Mapped[list[str] | None] = mapped_column(ARRAY(Text()))
    retrieval: Mapped[Any] = mapped_column(JSONB(), nullable=True)
    """The context chunks with their stage scores, the gate's decision and the degraded
    stages."""
    citations: Mapped[Any] = mapped_column(JSONB(), nullable=True)
    """``[{handle, chunk_id, citation_label, cited_text_snapshot}]``: the snapshot keeps
    what was cited readable after the corpus changes."""
    refusal_code: Mapped[str | None]
    error_code: Mapped[str | None]
    model: Mapped[str | None]
    """The model that served the answer."""
    usage: Mapped[Any] = mapped_column(JSONB(), nullable=True)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))
    latency_ms: Mapped[Any] = mapped_column(JSONB(), nullable=True)
    """``{rewrite, retrieve, rerank, ttft, total}``."""
    request_id: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))


class Feedback(Base):
    """A user's rating of one answer; rating again replaces it."""

    __tablename__ = "feedback"
    __table_args__ = (
        CheckConstraint("rating IN (-1, 1)", name="rating"),
        CheckConstraint("length(comment) <= 1000", name="comment_length"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    message_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), unique=True
    )
    rating: Mapped[int] = mapped_column(SmallInteger())
    """1 (up) or -1 (down)."""
    comment: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
