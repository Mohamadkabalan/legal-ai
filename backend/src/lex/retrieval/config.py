"""Retrieval settings and search filters.

The defaults are the configuration Lex runs with (PLAN.md, section 6.2); eval configs
override fields to compare variants.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lex.ingest.sources import Regulation

ChunkKind = Literal["article", "recital", "annex", "guidance"]
"""What a chunk is part of (``chunks.unit_kind``)."""

SearchMode = Literal["hybrid", "vector", "keyword"]


class Filters(BaseModel):
    """Restrictions every search applies. Empty fields restrict nothing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    regulations: tuple[Regulation, ...] = ()
    kinds: tuple[ChunkKind, ...] = ()
    article_range: tuple[int, int] | None = None
    """Inclusive. Keeps only articles numbered in the range, so recitals, annexes and
    guidance drop out."""

    @model_validator(mode="after")
    def _range_is_ordered(self) -> Self:
        if self.article_range and self.article_range[0] > self.article_range[1]:
            raise ValueError(f"article range {self.article_range} starts after it ends")
        return self


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_set: str = "structural-v1"
    embedding_model: str | None = None
    """``None``: the vectors in ``chunks.embedding``, made by the model the corpus was
    ingested with (``LEX_EMBEDDING_MODEL``). A model name: the vectors ``lex embed`` stored
    for that model in ``chunk_embeddings``, searched exactly (the embedding sweep)."""
    mode: SearchMode = "hybrid"
    rewrite: bool = True
    """Rewrite the question with the LLM (standalone question, sub-queries, scope)."""
    glossary: bool = True
    """Add glossary expansions to keyword queries."""
    resolve_refs: bool = True
    """Look up explicit references such as "Art. 6(1)(f) GDPR" and pin them first."""
    rerank: bool = True

    candidates: int = Field(default=50, gt=0)
    """Results per search, for each sub-query and for the explicit references."""
    rrf_k: int = Field(default=60, gt=0)
    rerank_top: int = Field(default=30, gt=0)
    """Fused candidates the cross-encoder scores, per sub-query."""
    context_size: int = Field(default=8, gt=0)
    """Chunks given to the LLM."""
    pinned: int = Field(default=3, ge=0)
    """Most chunks of explicit references placed first in the context."""

    ef_search: int = Field(default=100, gt=0)
    """HNSW candidate list size for vector search."""
    statement_timeout_ms: int = Field(default=2000, gt=0)
    rerank_timeout_s: float = Field(default=3.0, gt=0)
