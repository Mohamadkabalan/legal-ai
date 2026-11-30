"""Scoring retrieval results, aggregating them, and the reports they make."""

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from rich.console import Console

from lex.evals.dataset import GoldenItem, Review
from lex.evals.report import (
    GitState,
    RunInfo,
    build_report,
    git_state,
    make_run_id,
    print_summary,
    render_markdown,
    write_report,
)
from lex.evals.retrieval import (
    ItemResult,
    aggregate,
    latency,
    run_retrieval,
    score_item,
    worst,
)
from lex.llm.types import Attempt, Completion, Message, Usage
from lex.retrieval.config import Filters
from lex.retrieval.query import QueryPlan, Search
from lex.retrieval.retriever import Ranked, RetrievalResult
from lex.retrieval.store import ChunkRecord
from tests.unit.evals.samples import item

PAR_3 = ("gdpr/chap-iii", "gdpr/art-17", "gdpr/art-17/par-3")
PAR_1 = ("gdpr/chap-iii", "gdpr/art-17", "gdpr/art-17/par-1")
OTHER = ("gdpr/chap-ii", "gdpr/art-6", "gdpr/art-6/par-1")


def ranked(refs: tuple[str, ...]) -> Ranked:
    record = ChunkRecord(
        id=uuid.uuid4(),
        document="gdpr",
        short_title="GDPR",
        version_date=date(2016, 5, 4),
        official_url="https://eur-lex.europa.eu/x",
        primary_ref=refs[-1],
        refs=refs,
        unit_kind="article",
        article_no=1,
        path="GDPR",
        citation_label=refs[-1],
        char_start=0,
        char_end=10,
        text="text",
        context_prefix="",
    )
    return Ranked(chunk=record, search=0, fused_score=0.1)


def rewrite(cached: bool) -> Completion:
    return Completion(
        text="{}",
        model="fake-model",
        attempts=(Attempt(model="fake-model", usage=Usage()),),
        cost_usd=Decimal("0.01"),
        latency_ms=900,
        request_id=None,
        cached=cached,
    )


def result(
    final: Sequence[tuple[str, ...]],
    fused: Sequence[tuple[str, ...]],
    *,
    cached: bool | None = None,
    degraded: tuple[str, ...] = (),
    in_scope: bool = True,
) -> RetrievalResult:
    plan = QueryPlan(
        question="q",
        standalone_question="standalone q",
        searches=(Search("erasure exceptions"),),
        mentions=(),
        in_scope=in_scope,
        rewrite=None if cached is None else rewrite(cached),
    )
    return RetrievalResult(
        plan=plan,
        filters=Filters(),
        refs=(),
        ranked=tuple(ranked(r) for r in final),
        fused=tuple(ranked(r) for r in fused),
        context_size=8,
        degraded=degraded,
        timings_ms={"rewrite": 900.0, "search": 100.0, "total": 1200.0},
    )


def test_score_item_scores_both_rankings_at_both_levels() -> None:
    scored = score_item(item(), result([PAR_1, PAR_3], [OTHER, PAR_1], cached=False))

    assert scored.scores["final"]["article"] == {"recall@5": 1.0, "recall@10": 1.0, "mrr@10": 1.0}
    assert scored.scores["final"]["paragraph"] == {
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr@10": 0.5,
    }
    assert scored.scores["fused"]["article"] == {"recall@5": 1.0, "recall@10": 1.0, "mrr@10": 0.5}
    assert scored.scores["fused"]["paragraph"] == {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
    }
    assert [c.citation_label for c in scored.final] == ["gdpr/art-17/par-1", "gdpr/art-17/par-3"]
    assert scored.sub_queries == ["erasure exceptions"]
    assert scored.rewrite is not None
    assert scored.rewrite.cost_usd == Decimal("0.01")


def test_an_article_level_item_has_no_paragraph_score() -> None:
    scored = score_item(item(expected_sources=[["gdpr/art-17"]]), result([PAR_1], [PAR_1]))

    assert scored.scores["final"]["paragraph"] is None
    assert scored.rewrite is None


async def test_run_retrieval_skips_unanswerable_items_and_passes_the_history() -> None:
    items = [
        item(id="a"),
        item(id="b", category="unanswerable"),
        item(id="c", category="follow_up"),
    ]
    seen: list[tuple[str, list[Message]]] = []

    async def search(question: str, history: Sequence[Message]) -> RetrievalResult:
        seen.append((question, list(history)))
        return result([PAR_3], [PAR_3])

    results = await run_retrieval(items, search, concurrency=2)

    assert [r.id for r in results] == ["a", "c"]
    assert [len(history) for _, history in seen] == [0, 2]
    assert seen[1][1][0] == Message(
        role="user", content="Can customers ask us to delete their data?"
    )


def scored_set() -> list[GoldenItem]:
    return [item(id=f"i{n}", category="single_article" if n % 2 else "recital") for n in range(6)]


def results_of(items: list[GoldenItem]) -> list[ItemResult]:
    # Reranking moves the paragraph up for every other item.
    return [
        score_item(
            i,
            result(
                [PAR_3, OTHER] if n % 2 else [OTHER, PAR_3],
                [OTHER, PAR_3],
                cached=n < 2,
                degraded=("rerank",) if n == 5 else (),
                in_scope=n != 4,
            ),
        )
        for n, i in enumerate(items)
    ]


def test_aggregate_gives_means_per_stage_level_and_category_and_the_reranker_delta() -> None:
    aggregates = aggregate(results_of(scored_set()))

    final = aggregates.overall["final"]["paragraph"]["mrr@10"]
    fused = aggregates.overall["fused"]["paragraph"]["mrr@10"]
    assert final is not None
    assert fused is not None
    assert final.mean == pytest.approx(0.75)
    assert fused.mean == pytest.approx(0.5)
    assert final.n == 6
    delta = aggregates.reranker_delta["paragraph"]["mrr@10"]
    assert delta is not None
    assert delta.mean == pytest.approx(0.25)
    assert delta.low >= 0
    assert set(aggregates.by_category) == {"recital", "single_article"}
    by_category = aggregates.by_category["single_article"]["final"]["article"]["mrr@10"]
    assert by_category is not None
    assert by_category.mean == 1.0


def test_latency_uses_live_rewrites_only() -> None:
    stages = latency(results_of(scored_set()))

    assert stages["rewrite"].n == 4  # two of the six rewrites came from the cache
    assert stages["search"].n == 6
    assert stages["total"].p50 == 1200.0


def test_worst_lists_the_lowest_mrr_first_and_leaves_out_perfect_items() -> None:
    results = results_of(scored_set())
    results[0] = score_item(item(id="miss"), result([OTHER], [OTHER]))

    assert [r.id for r in worst(results)] == ["miss", "i2", "i4"]


def run_info(created_at: datetime) -> RunInfo:
    return RunInfo(
        run_id=make_run_id(created_at, "retrieval", "test", "default"),
        created_at=created_at,
        command="lex-eval retrieval",
        git=GitState(sha="abc123", dirty=True),
        dataset="evals/datasets/golden.yaml",
        dataset_sha256="d" * 64,
        corpus_sha256="c" * 64,
        split="test",
        config_name="default",
        config={"retrieval": {}},
        models={"embedding": "bge", "reranker": "bge-reranker-base", "rewrite": "fake-model"},
        concurrency=4,
    )


def test_the_report_records_provenance_cost_and_provisional_status(tmp_path: Path) -> None:
    created_at = datetime(2026, 11, 28, 15, 30, tzinfo=UTC)
    results = results_of(scored_set())

    report = build_report(run_info(created_at), 8, results, aggregate(results))
    directory = write_report(report, tmp_path)

    assert directory.name == "20261128T153000Z-retrieval-test-default"
    data = json.loads((directory / "report.json").read_text())
    assert data["provisional"] is True
    assert data["items_scored"] == 6
    assert data["unanswerable_skipped"] == 2
    assert data["out_of_scope"] == 1
    assert data["degraded"] == {"rerank": 1}
    assert data["cost"] == {
        "calls": 6,
        "cached_calls": 2,
        "spent_usd": "0.04",
        "uncached_usd": "0.06",
    }
    markdown = (directory / "report.md").read_text()
    assert markdown.startswith("# Retrieval eval `20261128T153000Z-retrieval-test-default`")
    assert "> **Provisional (unreviewed dataset).** 6 of the 6 items scored" in markdown
    assert "git `abc123` (with uncommitted changes)" in markdown
    assert "| final | paragraph | 6 | " in markdown
    assert "| paragraph | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.250 [" in markdown
    assert "### `i0` (recital)" in markdown
    with pytest.raises(FileExistsError):
        write_report(report, tmp_path)


def test_a_reviewed_set_is_not_provisional() -> None:
    items = [i.model_copy(update={"review": Review(status="approved")}) for i in scored_set()]
    results = results_of(items)

    report = build_report(run_info(datetime.now(UTC)), 6, results, aggregate(results))

    assert not report.provisional
    assert "Provisional" not in render_markdown(report)


def test_the_terminal_summary_names_the_report(tmp_path: Path) -> None:
    results = results_of(scored_set())
    report = build_report(run_info(datetime.now(UTC)), 6, results, aggregate(results))
    console = Console(record=True, width=160)

    print_summary(report, tmp_path, console)

    text = console.export_text()
    assert "PROVISIONAL" in text
    assert "recall@5" in text
    assert f"report: {tmp_path / 'report.md'}" in text


def test_git_state_of_this_repository() -> None:
    state = git_state(Path(__file__).parent)

    assert len(state.sha) == 40
    assert git_state(Path("/")).sha == "unknown"
