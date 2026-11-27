"""Retrieval: each document's regulation, an index on chunk refs, and the term tables
that keyword search computes BM25 from.

``keyword_terms`` has one row per chunk and lexeme of its ``tsv`` (the term frequency, and
the chunk's length in lexemes); ``keyword_stats`` has each chunk set's size and average
chunk length. Ingestion refreshes both after every run.

``documents.regulation`` stays empty for documents ingested before this migration until
the next ``lex ingest``, which fills it.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("regulation", sa.Text(), nullable=True))
    op.create_check_constraint(
        op.f("ck_documents_regulation"), "documents", "regulation IN ('ai-act', 'gdpr')"
    )
    # Explicit references look up the chunks whose refs contain a unit's ref.
    op.create_index("ix_chunks_refs", "chunks", ["refs"], postgresql_using="gin")
    op.execute(
        """
        CREATE MATERIALIZED VIEW keyword_terms AS
        SELECT c.chunk_set,
               c.id AS chunk_id,
               c.document_id,
               c.unit_kind,
               c.article_no,
               t.lexeme,
               cardinality(t.positions) AS tf,
               sum(cardinality(t.positions)) OVER (PARTITION BY c.id)::int AS length
        FROM chunks AS c, unnest(c.tsv) AS t
        """
    )
    # Unique, so that it can be refreshed CONCURRENTLY, without blocking searches.
    op.execute(
        "CREATE UNIQUE INDEX ix_keyword_terms_chunk_lexeme ON keyword_terms (chunk_id, lexeme)"
    )
    op.execute(
        "CREATE INDEX ix_keyword_terms_chunk_set_lexeme ON keyword_terms (chunk_set, lexeme)"
    )
    op.execute(
        """
        CREATE MATERIALIZED VIEW keyword_stats AS
        SELECT chunk_set, count(*) AS chunks, avg(length)::float8 AS avg_length
        FROM (SELECT DISTINCT chunk_set, chunk_id, length FROM keyword_terms) AS c
        GROUP BY chunk_set
        """
    )
    op.execute("CREATE UNIQUE INDEX ix_keyword_stats_chunk_set ON keyword_stats (chunk_set)")


def downgrade() -> None:
    op.execute("DROP MATERIALIZED VIEW keyword_stats")
    op.execute("DROP MATERIALIZED VIEW keyword_terms")
    op.drop_index("ix_chunks_refs", table_name="chunks")
    op.drop_constraint(op.f("ck_documents_regulation"), "documents")
    op.drop_column("documents", "regulation")
