"""The retrieval eval (``lex-eval retrieval``; PLAN.md, section 8.4).

Each answerable item goes through the same query planning and retrieval as a live
question; its final ranking (what the LLM is given, best first) and its fused ranking
(before reranking) are scored at the article and paragraph levels. Unanswerable items
have no expected sources and are left to the answer evals (Phase 9).
"""

from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel

from lex.evals.concurrency import map_bounded
from lex.evals.dataset import Category, GoldenItem, ReviewStatus, Split
from lex.evals.metrics import (
    LEVELS,
    METRICS,
    Estimate,
    Level,
    bootstrap_mean,
    groups_at,
    paired_difference,
    percentile,
    retrieval_scores,
)
from lex.llm.types import Message
from lex.retrieval.retriever import Ranked, RetrievalResult

Stage = Literal["final", "fused"]
STAGES: tuple[Stage, ...] = ("final", "fused")
"""``final``: the ranking retrieval returns (reranked when reranking ran); ``fused``: the
same candidates in fused order, before reranking."""

KEPT_RANKS = 10
"""Retrieved chunks kept per item in the report."""

type Scores = dict[str, float]
type StageScores = dict[Stage, dict[Level, Scores | None]]
type Search = Callable[[str, Sequence[Message]], Awaitable[RetrievalResult]]


class RetrievedChunk(BaseModel):
    rank: int
    citation_label: str
    primary_ref: str
    refs: list[str]
    pinned: bool


class RewriteCall(BaseModel):
    model: str
    cached: bool
    cost_usd: Decimal
    latency_ms: int
    """As measured when the call was made (also for a cached call)."""


class ItemResult(BaseModel):
    id: str
    category: Category
    split: Split
    review_status: ReviewStatus
    question: str
    standalone_question: str
    sub_queries: list[str]
    in_scope: bool
    degraded: list[str]
    expected_sources: list[list[str]]
    final: list[RetrievedChunk]
    fused: list[RetrievedChunk]
    scores: StageScores
    """``None`` for a level that does not apply to the item."""
    timings_ms: dict[str, float]
    rewrite: RewriteCall | None


def stage_scores(item: GoldenItem, result: RetrievalResult | None) -> StageScores:
    """Both rankings scored at both levels; ``None`` for a level that does not apply.
    Without a result (the question was refused before retrieval), every score is 0."""
    rankings: dict[Stage, tuple[Ranked, ...]] = {
        "final": result.ranked if result else (),
        "fused": result.fused if result else (),
    }
    scores: StageScores = {}
    for stage, ranked in rankings.items():
        refs = [r.chunk.refs for r in ranked]
        scores[stage] = {}
        for level in LEVELS:
            groups = groups_at(item.expected_sources, level)
            scores[stage][level] = None if groups is None else retrieval_scores(refs, groups)
    return scores


def score_item(item: GoldenItem, result: RetrievalResult) -> ItemResult:
    scores = stage_scores(item, result)
    rewrite = result.plan.rewrite
    return ItemResult(
        id=item.id,
        category=item.category,
        split=item.split,
        review_status=item.review.status,
        question=item.question,
        standalone_question=result.plan.standalone_question,
        sub_queries=[search.text for search in result.plan.searches],
        in_scope=result.plan.in_scope,
        degraded=list(result.degraded),
        expected_sources=item.expected_sources,
        final=_kept(result.ranked),
        fused=_kept(result.fused),
        scores=scores,
        timings_ms=result.timings_ms,
        rewrite=None
        if rewrite is None
        else RewriteCall(
            model=rewrite.model,
            cached=rewrite.cached,
            cost_usd=rewrite.cost_usd,
            latency_ms=rewrite.latency_ms,
        ),
    )


def _kept(ranked: Sequence[Ranked]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=rank,
            citation_label=r.chunk.citation_label,
            primary_ref=r.chunk.primary_ref,
            refs=list(r.chunk.refs),
            pinned=r.pinned,
        )
        for rank, r in enumerate(ranked[:KEPT_RANKS], start=1)
    ]


async def run_retrieval(
    items: Sequence[GoldenItem],
    search: Search,
    *,
    concurrency: int,
    on_done: Callable[[int, int], None] | None = None,
) -> list[ItemResult]:
    """Retrieve and score every answerable item, ``concurrency`` at a time, in item order."""

    async def one(item: GoldenItem) -> ItemResult:
        history = [Message(role=t.role, content=t.content) for t in item.history]
        return score_item(item, await search(item.question, history))

    answerable = [item for item in items if item.answerable]
    return await map_bounded(answerable, one, concurrency=concurrency, on_done=on_done)


# --- Aggregates --------------------------------------------------------------------------

type MetricTable = dict[Stage, dict[Level, dict[str, Estimate | None]]]


class Scored(Protocol):
    """An item with retrieval scores: a retrieval eval result, or an answer eval item."""

    @property
    def category(self) -> Category: ...

    @property
    def scores(self) -> StageScores: ...


class Aggregates(BaseModel):
    overall: MetricTable
    by_category: dict[Category, MetricTable]
    reranker_delta: dict[Level, dict[str, Estimate | None]]
    """final minus fused, paired over the same items: what reranking adds."""


def aggregate(results: Sequence[Scored]) -> Aggregates:
    categories = list(dict.fromkeys(r.category for r in results))
    return Aggregates(
        overall=_table(results),
        by_category={c: _table([r for r in results if r.category == c]) for c in categories},
        reranker_delta={
            level: {
                metric: paired_difference(*_paired(results, level, metric)) for metric in METRICS
            }
            for level in LEVELS
        },
    )


def _table(results: Sequence[Scored]) -> MetricTable:
    return {
        stage: {
            level: {
                metric: bootstrap_mean(
                    [s[metric] for r in results if (s := r.scores[stage][level]) is not None]
                )
                for metric in METRICS
            }
            for level in LEVELS
        }
        for stage in STAGES
    }


def _paired(
    results: Sequence[Scored], level: Level, metric: str
) -> tuple[list[float], list[float]]:
    final, fused = [], []
    for r in results:
        a, b = r.scores["final"][level], r.scores["fused"][level]
        if a is not None and b is not None:
            final.append(a[metric])
            fused.append(b[metric])
    return final, fused


class Latency(BaseModel):
    p50: float | None
    p95: float | None
    n: int


def latency(results: Sequence[ItemResult]) -> dict[str, Latency]:
    """Percentiles per stage, from live measurements only: a cached rewrite took no time
    in this run, so the rewrite stage counts uncached calls only."""
    stages = list(dict.fromkeys(stage for r in results for stage in r.timings_ms))
    table = {}
    for stage in stages:
        values = [
            r.timings_ms[stage]
            for r in results
            if stage in r.timings_ms and not (stage == "rewrite" and r.rewrite and r.rewrite.cached)
        ]
        table[stage] = Latency(
            p50=percentile(values, 50), p95=percentile(values, 95), n=len(values)
        )
    return table


def worst(results: Sequence[ItemResult], n: int = 10) -> list[ItemResult]:
    """Up to ``n`` items retrieval served worst (lowest article-level MRR@10, then
    recall@10), leaving out those it served perfectly."""

    def key(r: ItemResult) -> tuple[float, float, str]:
        scores = r.scores["final"]["article"] or {}
        return scores.get("mrr@10", 0.0), scores.get("recall@10", 0.0), r.id

    return [r for r in sorted(results, key=key) if key(r)[:2] != (1.0, 1.0)][:n]


def degraded_counts(results: Sequence[ItemResult]) -> dict[str, int]:
    return dict(Counter(stage for r in results for stage in r.degraded))
