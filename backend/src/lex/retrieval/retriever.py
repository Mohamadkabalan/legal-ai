"""Hybrid retrieval (PLAN.md, section 6.2): search, fuse, rerank, assemble the context.

For each sub-query, vector and keyword search run concurrently, and the chunks of
explicit references form a third ranked list. Reciprocal rank fusion merges the lists;
the cross-encoder rescores the top fused candidates against their sub-query; the lists
of the sub-queries are interleaved, after up to ``config.pinned`` chunks of explicit
references, which always come first.

Each stage can fail on its own (an error, or its timeout) without failing the search:
a failed search arm leaves the others, and a failed reranker leaves the fused order. The
result lists what was skipped in ``degraded``. Only when every vector and keyword search
fails is there nothing to return, and ``RetrievalError`` is raised.
"""

import asyncio
import math
import time
import uuid
from collections.abc import Awaitable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import structlog
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

from lex.core.telemetry import set_attributes, span
from lex.embeddings.base import Embedder
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.fusion import interleave, reciprocal_rank_fusion
from lex.retrieval.query import QueryPlan
from lex.retrieval.rerank import Reranker
from lex.retrieval.store import ChunkRecord, CorpusStore, Hit, RefHit

logger = structlog.get_logger(__name__)


class RetrievalError(RuntimeError):
    """No search could run: every vector and keyword search failed."""


@dataclass(frozen=True)
class Ranked:
    """A retrieved chunk, with what each stage said about it in the sub-query that placed
    it in the results (``search``, an index into ``QueryPlan.searches``)."""

    chunk: ChunkRecord
    search: int
    fused_score: float
    rerank_score: float | None = None
    vector: tuple[int, float] | None = None
    """Rank (from 1) and cosine similarity in vector search, if it found the chunk."""
    keyword: tuple[int, float] | None = None
    """Rank (from 1) and BM25 score in keyword search, if it found the chunk."""
    ref: str | None = None
    """The explicit reference the chunk covers, if any."""
    pinned: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    plan: QueryPlan
    filters: Filters
    """As applied, with the rewrite's regulation hint."""
    refs: tuple[str, ...]
    """The units the question's explicit references resolved to."""
    ranked: tuple[Ranked, ...]
    """Every candidate, best first."""
    fused: tuple[Ranked, ...]
    """The same candidates in fused order, before reranking."""
    context_size: int
    degraded: tuple[str, ...]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def context(self) -> tuple[Ranked, ...]:
        """The chunks given to the LLM."""
        return self.ranked[: self.context_size]


class Retriever:
    def __init__(
        self,
        store: CorpusStore,
        embedder: Embedder,
        reranker: Reranker | None,
        config: RetrievalConfig,
    ) -> None:
        if config.rerank and reranker is None:
            raise ValueError("reranking is on, but no reranker was given")
        self.config = config
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        # One batch at a time: the model already uses every core, and a batch that timed
        # out keeps running, so later batches queue behind it rather than compete with it.
        # A queued batch whose request timed out is dropped before it starts.
        self._rerank_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")

    async def retrieve(self, plan: QueryPlan, filters: Filters | None = None) -> RetrievalResult:
        kind = {SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.RETRIEVER.value}
        with span("lex.retrieve", {**kind, "lex.searches": len(plan.searches)}) as current:
            result = await self._retrieve(plan, filters)
            set_attributes(
                current,
                {
                    "lex.candidates": len(result.ranked),
                    "lex.refs": result.refs,
                    "lex.degraded": result.degraded,
                },
            )
            return result

    async def _retrieve(self, plan: QueryPlan, filters: Filters | None) -> RetrievalResult:
        started = time.perf_counter()
        run = _Run(plan, filters or Filters())
        if plan.rewrite is not None:
            run.timings["rewrite"] = plan.rewrite_ms
        if plan.regulation_hint and not run.filters.regulations:
            run.filters = run.filters.model_copy(update={"regulations": (plan.regulation_hint,)})
        if not plan.in_scope:
            return self._result(run, [], [], [], started)

        searches_started = time.perf_counter()
        async with asyncio.TaskGroup() as group:
            vector = group.create_task(_in_span("lex.retrieve.vector", self._vector(run)))
            keyword = group.create_task(_in_span("lex.retrieve.keyword", self._keyword(run)))
            resolved = group.create_task(self._resolve(run))
        vector_hits, embeddings = vector.result()
        keyword_hits = keyword.result()
        with span("lex.retrieve.refs", {"lex.refs": resolved.result()}):
            ref_hits = await self._ref_search(run, resolved.result(), embeddings)
        run.timings["search"] = _ms(searches_started)
        if all(hits is None for hits in (*vector_hits, *keyword_hits)):
            raise RetrievalError("every vector and keyword search failed")

        with span("lex.fuse"):
            fusion = self._fuse(vector_hits, keyword_hits, ref_hits)
        pinned, ref_of, fused, candidates = (
            fusion.pinned,
            fusion.ref_of,
            fusion.fused,
            fusion.candidates,
        )

        fetch_started = time.perf_counter()
        records = await self._store.fetch(list({c for chunk_ids in candidates for c in chunk_ids}))
        run.timings["fetch"] = _ms(fetch_started)

        attributes = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.RERANKER.value,
            "lex.candidates": sum(map(len, candidates)),
        }
        with span("lex.rerank", attributes) as reranking:
            rerank_scores = await self._rerank(run, candidates, records)
            set_attributes(reranking, {"lex.reranked": bool(rerank_scores)})
        # Sorting is stable, so equal scores keep the fused order.
        ordered = (
            [
                sorted(chunk_ids, key=lambda c: -scores[c])
                for chunk_ids, scores in zip(candidates, rerank_scores, strict=True)
            ]
            if rerank_scores
            else candidates
        )

        def ranked(chunk_id: uuid.UUID) -> Ranked:
            # Described by the sub-query that ranks it highest.
            search = min(range(len(ordered)), key=lambda i: _position(ordered[i], chunk_id))
            return Ranked(
                chunk=records[chunk_id],
                search=search,
                fused_score=fused[search].get(chunk_id, 0.0),
                rerank_score=rerank_scores[search][chunk_id] if rerank_scores else None,
                vector=_rank_of(vector_hits[search], chunk_id),
                keyword=_rank_of(keyword_hits[search], chunk_id),
                ref=ref_of.get(chunk_id),
                pinned=chunk_id in pinned,
            )

        final = {c: ranked(c) for c in dict.fromkeys([*pinned, *interleave(ordered)])}
        before = [final[c] for c in dict.fromkeys([*pinned, *interleave(candidates)])]
        return self._result(run, list(final.values()), before, fusion.refs, started)

    def _fuse(
        self,
        vector_hits: list[list[Hit] | None],
        keyword_hits: list[list[Hit] | None],
        ref_hits: list[RefHit],
    ) -> "_Fusion":
        """Reciprocal rank fusion per sub-query, with the explicit references pinned first."""
        ref_of: dict[uuid.UUID, str] = {}
        by_ref: dict[str, list[uuid.UUID]] = {}
        for hit in ref_hits:
            ref_of.setdefault(hit.chunk_id, hit.ref)
            by_ref.setdefault(hit.ref, []).append(hit.chunk_id)
        ref_list = interleave(list(by_ref.values()))
        pinned = ref_list[: self.config.pinned]

        fused: list[dict[uuid.UUID, float]] = []
        candidates: list[list[uuid.UUID]] = []
        for vector_list, keyword_list in zip(vector_hits, keyword_hits, strict=True):
            lists = [[hit.chunk_id for hit in hits] for hits in (vector_list, keyword_list) if hits]
            scores = dict(reciprocal_rank_fusion([*lists, ref_list], self.config.rrf_k))
            fused.append(scores)
            candidates.append(list(dict.fromkeys([*pinned, *scores]))[: self.config.rerank_top])

        return _Fusion(pinned, ref_of, list(by_ref), fused, candidates)

    async def _vector(self, run: "_Run") -> tuple[list[list[Hit] | None], list[list[float]]]:
        searches = run.plan.searches
        if self.config.mode == "keyword":
            return [None] * len(searches), []
        try:
            embeddings = await run.timed(
                "embed", asyncio.to_thread(self._embedder.embed_queries, [s.text for s in searches])
            )
        except Exception as error:  # any failure of the model degrades the arm
            run.degrade("vector", error)
            return [None] * len(searches), []
        hits = await asyncio.gather(
            *(run.attempt("vector", self._store.vector_search(e, run.filters)) for e in embeddings)
        )
        return list(hits), embeddings

    async def _keyword(self, run: "_Run") -> list[list[Hit] | None]:
        searches = run.plan.searches
        if self.config.mode == "vector":
            return [None] * len(searches)
        return list(
            await asyncio.gather(
                *(
                    run.attempt("keyword", self._store.keyword_search(s.keyword_text, run.filters))
                    for s in searches
                )
            )
        )

    async def _resolve(self, run: "_Run") -> list[str]:
        if not run.plan.mentions:
            return []
        return await run.attempt("refs", self._store.resolve(run.plan.mentions)) or []

    async def _ref_search(
        self, run: "_Run", refs: Sequence[str], embeddings: list[list[float]]
    ) -> list[RefHit]:
        if not refs:
            return []
        embedding = embeddings[0] if embeddings else None
        found = await run.attempt("refs", self._store.ref_search(refs, embedding, run.filters))
        return found or []

    async def _rerank(
        self,
        run: "_Run",
        candidates: list[list[uuid.UUID]],
        records: dict[uuid.UUID, ChunkRecord],
    ) -> list[dict[uuid.UUID, float]]:
        """Scores per sub-query, or an empty list when reranking is off or failed."""
        if not self.config.rerank or self._reranker is None:
            return []
        searches = run.plan.searches
        pairs = [
            (searches[i].text, records[c].passage)
            for i, chunk_ids in enumerate(candidates)
            for c in chunk_ids
        ]
        try:
            async with asyncio.timeout(self.config.rerank_timeout_s):
                scores = await run.timed(
                    "rerank",
                    asyncio.get_running_loop().run_in_executor(
                        self._rerank_worker, self._reranker.score, pairs
                    ),
                )
            if len(scores) != len(pairs):
                raise ValueError(f"{len(scores)} scores for {len(pairs)} pairs")
        except Exception as error:  # timeouts and model errors alike
            run.degrade("rerank", error)
            return []
        by_search: list[dict[uuid.UUID, float]] = []
        position = 0
        for chunk_ids in candidates:
            by_search.append(dict(zip(chunk_ids, scores[position:], strict=False)))
            position += len(chunk_ids)
        return by_search

    def _result(
        self,
        run: "_Run",
        ranked: list[Ranked],
        fused: list[Ranked],
        refs: list[str],
        started: float,
    ) -> RetrievalResult:
        run.timings["total"] = _ms(started) + run.timings.get("rewrite", 0.0)
        result = RetrievalResult(
            plan=run.plan,
            filters=run.filters,
            refs=tuple(refs),
            ranked=tuple(ranked),
            fused=tuple(fused),
            context_size=self.config.context_size,
            degraded=tuple(dict.fromkeys(run.degraded)),
            timings_ms={name: round(ms, 1) for name, ms in run.timings.items()},
        )
        logger.info(
            "retrieval.search",
            searches=len(run.plan.searches),
            refs=len(result.refs),
            candidates=len(result.ranked),
            in_scope=run.plan.in_scope,
            degraded=list(result.degraded),
            timings_ms=result.timings_ms,
        )
        return result


@dataclass(frozen=True)
class _Fusion:
    pinned: list[uuid.UUID]
    """Chunks of explicit references placed first."""
    ref_of: dict[uuid.UUID, str]
    """The explicit reference each such chunk covers."""
    refs: list[str]
    """The explicit references that found chunks, in order."""
    fused: list[dict[uuid.UUID, float]]
    """Fused scores per sub-query."""
    candidates: list[list[uuid.UUID]]
    """The candidates to rerank per sub-query, best first."""


class _Run:
    """What one retrieval records as it goes: filters, failures and stage timings."""

    def __init__(self, plan: QueryPlan, filters: Filters) -> None:
        self.plan = plan
        self.filters = filters
        self.degraded: list[str] = list(plan.degraded)
        self.timings: dict[str, float] = {}

    async def timed[T](self, stage: str, work: Awaitable[T]) -> T:
        """Await ``work``; a stage that runs several times records its slowest run."""
        started = time.perf_counter()
        try:
            return await work
        finally:
            self.timings[stage] = max(self.timings.get(stage, 0.0), _ms(started))

    async def attempt[T](self, stage: str, work: Awaitable[T]) -> T | None:
        """Await ``work``, or record the stage as degraded and return ``None`` if it fails."""
        try:
            return await self.timed(stage, work)
        except Exception as error:  # any failed search falls back to the others
            self.degrade(stage, error)
            return None

    def degrade(self, stage: str, error: BaseException) -> None:
        self.degraded.append(stage)
        logger.warning("retrieval.degraded", stage=stage, error=repr(error))


async def _in_span[T](name: str, work: Awaitable[T]) -> T:
    """Await ``work`` in a span; run as a task, the span nests under the caller's."""
    with span(name):
        return await work


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _position(ranked: list[uuid.UUID], chunk_id: uuid.UUID) -> float:
    return ranked.index(chunk_id) if chunk_id in ranked else math.inf


def _rank_of(hits: list[Hit] | None, chunk_id: uuid.UUID) -> tuple[int, float] | None:
    for rank, hit in enumerate(hits or (), start=1):
        if hit.chunk_id == chunk_id:
            return rank, hit.score
    return None
