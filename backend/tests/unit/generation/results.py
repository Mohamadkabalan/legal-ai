"""Retrieval results for generation tests."""

import uuid
from datetime import date

from lex.retrieval.config import Filters
from lex.retrieval.query import QueryPlan, Search
from lex.retrieval.retriever import Ranked, RetrievalResult
from lex.retrieval.store import ChunkRecord


def chunk(name: str, text: str = "") -> ChunkRecord:
    return ChunkRecord(
        id=uuid.uuid5(uuid.NAMESPACE_URL, name),
        document="gdpr",
        short_title="GDPR",
        version_date=date(2016, 5, 4),
        official_url="https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02016R0679",
        primary_ref=f"gdpr/{name}",
        refs=(f"gdpr/{name}",),
        unit_kind="article",
        article_no=17,
        path=f"GDPR > {name}",
        citation_label=f"Art. {name} GDPR",
        char_start=0,
        char_end=len(text) or 10,
        text=text or f"Text of {name}.",
        context_prefix=f"GDPR > {name}",
    )


def ranked(
    name: str, *, rerank: float | None = None, vector: float | None = None, text: str = ""
) -> Ranked:
    return Ranked(
        chunk=chunk(name, text),
        search=0,
        fused_score=0.03,
        rerank_score=rerank,
        vector=(1, vector) if vector is not None else None,
    )


def plan(question: str = "q", *, in_scope: bool = True) -> QueryPlan:
    return QueryPlan(
        question=question,
        standalone_question=question,
        searches=(Search(question),),
        mentions=(),
        in_scope=in_scope,
    )


def retrieval(
    *items: Ranked, in_scope: bool = True, degraded: tuple[str, ...] = ()
) -> RetrievalResult:
    return RetrievalResult(
        plan=plan(in_scope=in_scope),
        filters=Filters(),
        refs=(),
        ranked=items,
        fused=items,
        context_size=8,
        degraded=degraded,
        timings_ms={"search": 50.0, "rerank": 20.0, "total": 100.0},
    )
