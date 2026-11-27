"""The retriever's orchestration against an in-memory store: fusion, pinning, interleaving,
reranking, and every degradation path. The SQL is tested against Postgres in
tests/integration/test_retrieval.py."""

import asyncio
import time
import uuid
from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest

from lex.embeddings.fake import FakeEmbedder
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.query import QueryPlan, Search
from lex.retrieval.refs import Mention
from lex.retrieval.rerank import FakeReranker
from lex.retrieval.retriever import RetrievalError, Retriever
from lex.retrieval.store import ChunkRecord, Hit, RefHit


def record(name: str) -> ChunkRecord:
    return ChunkRecord(
        id=uuid.uuid5(uuid.NAMESPACE_URL, name),
        document="gdpr",
        short_title="GDPR",
        version_date=date(2016, 5, 4),
        official_url="https://eur-lex.europa.eu/x",
        primary_ref=f"gdpr/{name}",
        refs=(f"gdpr/{name}",),
        unit_kind="article",
        article_no=1,
        path=f"GDPR > {name}",
        citation_label=name,
        char_start=0,
        char_end=10,
        text=f"text of {name}",
        context_prefix="",
    )


CHUNKS = {name: record(name) for name in "abcdefghij"}


def ids(*names: str) -> list[uuid.UUID]:
    return [CHUNKS[name].id for name in names]


def names(items: Sequence[Any]) -> list[str]:
    return [item.chunk.citation_label for item in items]


class Store:
    """Canned results by query text; a value that is an exception is raised instead."""

    def __init__(
        self,
        vector: dict[str, Any] | None = None,
        keyword: dict[str, Any] | None = None,
        refs: dict[str, list[str]] | None = None,
    ) -> None:
        self.vector = vector or {}
        self.keyword = keyword or {}
        self.refs = refs or {}
        self.embedder = FakeEmbedder()
        self.filters: list[Filters] = []

    async def vector_search(self, embedding: Sequence[float], filters: Filters) -> list[Hit]:
        self.filters.append(filters)
        [text] = [t for t in self.vector if self.embedder.embed_queries([t])[0] == embedding]
        return self._hits(self.vector[text])

    async def keyword_search(self, query: str, filters: Filters) -> list[Hit]:
        return self._hits(self.keyword[query])

    async def resolve(self, mentions: Sequence[Mention]) -> list[str]:
        return [chain[0] for mention in mentions for chain in mention.chains]

    async def ref_search(
        self, refs: Sequence[str], embedding: Sequence[float] | None, filters: Filters
    ) -> list[RefHit]:
        return [RefHit(ref, CHUNKS[name].id) for ref in refs for name in self.refs[ref]]

    async def fetch(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, ChunkRecord]:
        by_id = {chunk.id: chunk for chunk in CHUNKS.values()}
        return {chunk_id: by_id[chunk_id] for chunk_id in chunk_ids}

    @staticmethod
    def _hits(result: Any) -> list[Hit]:
        if isinstance(result, BaseException):
            raise result
        return [Hit(CHUNKS[name].id, 1.0 - n / 100) for n, name in enumerate(result)]


class ScoreReranker:
    """Scores by a table of chunk names; anything else scores 0."""

    model_id = "table"

    def __init__(self, scores: dict[str, float], delay_s: float = 0.0) -> None:
        self.scores = scores
        self.delay_s = delay_s

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        time.sleep(self.delay_s)
        return [self.scores.get(passage.removeprefix("text of "), 0.0) for _, passage in pairs]


def plan(*queries: str, mentions: tuple[Mention, ...] = (), **fields: Any) -> QueryPlan:
    return QueryPlan(
        question=queries[0],
        standalone_question=queries[0],
        searches=tuple(Search(q) for q in queries),
        mentions=mentions,
        **fields,
    )


def retriever(store: Store, reranker: Any = None, **config: Any) -> Retriever:
    return Retriever(
        store,
        store.embedder,
        reranker,
        RetrievalConfig(**{"rerank": reranker is not None, **config}),
    )


async def test_vector_and_keyword_results_are_fused() -> None:
    store = Store(vector={"q": ["a", "b", "c"]}, keyword={"q": ["c", "d", "a"]})

    result = await retriever(store).retrieve(plan("q"))

    # a: 1/61 + 1/63; c: 1/63 + 1/61, tied, and a ranks first in the first list.
    assert names(result.ranked) == ["a", "c", "b", "d"]
    assert result.ranked == result.fused
    first = result.ranked[0]
    assert (first.vector, first.keyword) == ((1, 1.0), (3, 0.98))
    assert first.fused_score == pytest.approx(1 / 61 + 1 / 63)
    assert result.degraded == ()
    assert set(result.timings_ms) == {"embed", "vector", "keyword", "search", "fetch", "total"}


async def test_the_reranker_reorders_the_top_fused_candidates() -> None:
    store = Store(vector={"q": ["a", "b", "c", "d"]}, keyword={"q": []})
    reranker = ScoreReranker({"c": 0.9, "a": 0.5, "d": 0.5})

    result = await retriever(store, reranker, rerank_top=3, context_size=2).retrieve(plan("q"))

    # Only a, b and c are reranked; a and d tie at 0.5, and a comes first in fused order.
    assert names(result.ranked) == ["c", "a", "b"]
    assert names(result.context) == ["c", "a"]
    assert names(result.fused) == ["a", "b", "c"]
    assert [item.rerank_score for item in result.ranked] == [0.9, 0.5, 0.0]
    assert "rerank" in result.timings_ms


async def test_explicit_references_are_pinned_first_and_also_fused() -> None:
    mentions = (Mention("Art. 22 GDPR", (("ref-22",),)), Mention("Art. 9 GDPR", (("ref-9",),)))
    store = Store(
        vector={"q": ["a", "b", "c"]},
        keyword={"q": ["a", "b", "c"]},
        refs={"ref-22": ["h", "i", "c"], "ref-9": ["j"]},
    )
    reranker = ScoreReranker({"a": 0.9, "b": 0.8, "c": 0.7})

    result = await retriever(store, reranker, pinned=2).retrieve(plan("q", mentions=mentions))

    # Pinned, round robin by reference: h (Art. 22), then j (Art. 9). The rest is reranked;
    # i is in the references list, so it was fused and reranked, but scored 0.
    assert names(result.ranked) == ["h", "j", "a", "b", "c", "i"]
    assert [item.pinned for item in result.ranked] == [True, True, False, False, False, False]
    assert [item.ref for item in result.ranked] == [
        "ref-22",
        "ref-9",
        None,
        None,
        "ref-22",
        "ref-22",
    ]
    assert result.refs == ("ref-22", "ref-9")


async def test_sub_queries_are_reranked_separately_and_interleaved() -> None:
    store = Store(
        vector={"first": ["a", "b"], "second": ["c", "a", "d"]},
        keyword={"first": [], "second": []},
    )
    reranker = FakeReranker()

    result = await retriever(store, reranker).retrieve(plan("first", "second"))

    # Each candidate is scored against its own sub-query.
    assert reranker.calls == [
        [(q, f"text of {n}") for q, n in [("first", "a"), ("first", "b")]]
        + [(q, f"text of {n}") for q, n in [("second", "c"), ("second", "a"), ("second", "d")]]
    ]
    # Round robin: first's a, second's c, first's b, second's d (a is already in).
    assert names(result.ranked) == ["a", "c", "b", "d"]
    assert [item.search for item in result.ranked] == [0, 1, 0, 1]


async def test_a_failing_keyword_search_leaves_vector_results() -> None:
    store = Store(vector={"q": ["a", "b"]}, keyword={"q": TimeoutError("statement timeout")})

    result = await retriever(store).retrieve(plan("q"))

    assert names(result.ranked) == ["a", "b"]
    assert result.degraded == ("keyword",)


async def test_a_failing_embedder_leaves_keyword_results() -> None:
    class BrokenEmbedder(FakeEmbedder):
        def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("onnx failed")

    store = Store(keyword={"q": ["b", "a"]})
    broken = Retriever(store, BrokenEmbedder(), None, RetrievalConfig(rerank=False))

    result = await broken.retrieve(plan("q"))

    assert names(result.ranked) == ["b", "a"]
    assert result.degraded == ("vector",)


async def test_a_failing_reference_lookup_leaves_the_searches() -> None:
    class Unresolvable(Store):
        async def resolve(self, mentions: Sequence[Mention]) -> list[str]:
            raise ConnectionError("db down")

    store = Unresolvable(vector={"q": ["a"]}, keyword={"q": ["a"]})
    mentions = (Mention("Art. 1", (("ref",),)),)

    result = await retriever(store).retrieve(plan("q", mentions=mentions))

    assert names(result.ranked) == ["a"]
    assert result.degraded == ("refs",)


async def test_when_every_search_fails_retrieval_fails() -> None:
    store = Store(vector={"q": OSError("db down")}, keyword={"q": OSError("db down")})

    with pytest.raises(RetrievalError):
        await retriever(store).retrieve(plan("q"))


async def test_a_slow_reranker_times_out_and_the_fused_order_stands() -> None:
    store = Store(vector={"q": ["a", "b"]}, keyword={"q": []})
    slow = ScoreReranker({"b": 1.0}, delay_s=0.2)

    result = await retriever(store, slow, rerank_timeout_s=0.05).retrieve(plan("q"))

    assert names(result.ranked) == ["a", "b"]
    assert [item.rerank_score for item in result.ranked] == [None, None]
    assert result.degraded == ("rerank",)


async def test_reranking_runs_one_batch_at_a_time_and_drops_batches_that_timed_out() -> None:
    class Counting(ScoreReranker):
        calls = 0

        def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
            Counting.calls += 1
            return super().score(pairs)

    store = Store(vector={"q": ["a", "b"]}, keyword={"q": []})
    shared = retriever(store, Counting({}, delay_s=0.3), rerank_timeout_s=0.1)

    first, second = await asyncio.gather(shared.retrieve(plan("q")), shared.retrieve(plan("q")))

    # The first batch ran (and timed out); the second waited behind it and was dropped.
    assert first.degraded == second.degraded == ("rerank",)
    assert Counting.calls == 1


async def test_a_failing_reranker_leaves_the_fused_order() -> None:
    class Broken(ScoreReranker):
        def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
            return [1.0]  # fewer scores than pairs

    store = Store(vector={"q": ["a", "b"]}, keyword={"q": []})

    result = await retriever(store, Broken({})).retrieve(plan("q"))

    assert names(result.ranked) == ["a", "b"]
    assert result.degraded == ("rerank",)


async def test_degradations_of_the_plan_are_kept() -> None:
    store = Store(vector={"q": ["a"]}, keyword={"q": []})

    result = await retriever(store).retrieve(plan("q", degraded=("rewrite",)))

    assert result.degraded == ("rewrite",)


async def test_one_mode_runs_one_search() -> None:
    store = Store(vector={"q": ["a"]}, keyword={"q": ["b"]})

    vector_only = await retriever(store, mode="vector").retrieve(plan("q"))
    keyword_only = await retriever(store, mode="keyword").retrieve(plan("q"))

    assert (names(vector_only.ranked), names(keyword_only.ranked)) == (["a"], ["b"])
    assert "embed" not in keyword_only.timings_ms
    assert vector_only.degraded == keyword_only.degraded == ()


async def test_the_regulation_hint_filters_unless_the_caller_chose_regulations() -> None:
    store = Store(vector={"q": ["a"]}, keyword={"q": []})
    hinted = plan("q", regulation_hint="gdpr")

    result = await retriever(store).retrieve(hinted, Filters(kinds=("article",)))
    chosen = await retriever(store).retrieve(hinted, Filters(regulations=("ai-act",)))

    assert result.filters == Filters(regulations=("gdpr",), kinds=("article",))
    assert chosen.filters == Filters(regulations=("ai-act",))
    assert store.filters == [result.filters, chosen.filters]


async def test_an_out_of_scope_question_is_not_searched() -> None:
    store = Store()

    result = await retriever(store).retrieve(plan("q", in_scope=False))

    assert result.ranked == result.context == ()
    assert store.filters == []


def test_reranking_needs_a_reranker() -> None:
    with pytest.raises(ValueError, match="no reranker"):
        Retriever(Store(), FakeEmbedder(), None, RetrievalConfig())


def test_fake_reranker_scores_word_overlap() -> None:
    assert FakeReranker().score([("right to erasure", "The right to erasure."), ("x", "")]) == [
        1.0,
        0.0,
    ]
