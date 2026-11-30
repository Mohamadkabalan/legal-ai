"""Answer metrics, cost, latency and the rendered report."""

from decimal import Decimal

import pytest

from lex.evals.answer_report import metrics, render_markdown, worst
from lex.evals.metrics import bootstrap_ratio
from tests.unit.evals.records import answered, llm_call, refused, report


def test_bootstrap_ratio_is_a_micro_average_with_an_interval() -> None:
    estimate = bootstrap_ratio([1, 3, 0], [2, 4, 0])

    assert estimate is not None
    assert estimate.mean == pytest.approx(4 / 6)
    assert estimate.low <= estimate.mean <= estimate.high
    assert estimate.n == 3
    assert bootstrap_ratio([0], [0]) is None
    assert bootstrap_ratio([], []) is None


def test_answer_metrics_cover_the_items_they_are_about() -> None:
    items = [
        answered("a", "CORRECT", "SUPPORTED", "SUPPORTED"),
        answered("b", "PARTIAL", "SUPPORTED", "PARTIAL", "UNSUPPORTED", markers_invalid=1),
        answered("c", "INCORRECT", "UNSUPPORTED", gold={"cited_any": False, "recall": 0.0}),
        refused("d", answerable=True),
        refused("e", answerable=False),
        refused("f", answerable=False, code="out_of_scope"),
        answered("g", category="unanswerable", answerable=False, unanswerable_kind="out_of_scope",
                 expected_sources=[], gold=None),
        answered("h", outcome="failure", failure_code="provider_timeout", answer=None,
                 faithfulness=None, correctness=None, gold=None),
    ]  # fmt: skip

    row = metrics(items)

    def mean(key: str) -> float:
        estimate = row[key]
        assert estimate is not None, key
        return estimate.mean

    # Answered and judged: a, b, c, g.
    assert mean("faithfulness") == pytest.approx((1 + 1 / 3 + 0 + 1) / 4)
    assert mean("faithfulness_lenient") == pytest.approx((1 + 1.5 / 3 + 0 + 1) / 4)
    assert mean("fully_faithful") == pytest.approx(2 / 4)
    # Pairs: a 2 of 2, b 1 of 3, c 0 of 1, g 1 of 1.
    assert mean("citation_accuracy") == pytest.approx(4 / 7)
    # Markers: 4 valid, 1 dropped.
    assert mean("citation_validity") == pytest.approx(4 / 5)
    assert mean("gold_cited") == pytest.approx(2 / 3)
    assert mean("correct") == pytest.approx(2 / 4)
    assert mean("partial") == mean("incorrect") == pytest.approx(1 / 4)
    # Refusals: unanswerable e, f refused, g answered; answerable a, b, c answered, d refused;
    # the failure h counts on neither side.
    assert mean("correct_refusal") == pytest.approx(2 / 3)
    assert mean("false_refusal") == pytest.approx(1 / 4)


def test_counts_cost_and_latency_separate_live_and_cached_calls() -> None:
    items = [
        answered("a"),
        answered("b", calls=[llm_call("0.05", cached=True), llm_call("0.05")]),
        refused("c", answerable=False, code="out_of_scope"),
    ]

    built = report(items, spent="0.12")

    assert built.counts.answered == 2
    assert built.counts.refused == {"out_of_scope": 1}
    assert built.counts.live == 2  # b had a cached call
    assert built.latency_ms["total"].n == 2  # a and c
    assert built.cost.spent_usd == Decimal("0.12")
    # 6 pipeline calls at 0.05, and 4 judge calls at 0.02.
    assert built.cost.uncached_usd == Decimal("0.38")
    assert (built.cost.calls, built.cost.cached_calls) == (10, 1)
    assert built.cost.query_usd.mean == Decimal("0.10")
    assert built.cost.judge_usd.mean == Decimal("0.04")
    assert built.provisional


def test_the_worst_items_are_incorrect_then_unfaithful() -> None:
    items = [
        answered("fine"),
        answered("partial", "PARTIAL"),
        answered("wrong", "INCORRECT"),
        answered("unfaithful", "CORRECT", "SUPPORTED", "UNSUPPORTED"),
    ]

    assert [i.id for i in worst(items)] == ["wrong", "partial", "unfaithful"]


def test_the_markdown_report_has_every_metric_and_its_provenance() -> None:
    items = [
        answered("good"),
        answered("wrong", "INCORRECT", "UNSUPPORTED"),
        refused("missed", answerable=True),
    ]

    text = render_markdown(report(items))

    assert text.startswith("# Answer eval `20261130T120000Z-eval-test-default`")
    assert "Provisional (unreviewed dataset)" in text
    for name in ("Faithfulness (strict)", "Citation accuracy", "Citation validity (raw)",
                 "Correct refusals", "False refusals", "Key-point coverage"):  # fmt: skip
        assert name in text
    assert "$0.5000 spent" in text
    assert "- `missed` (answerable): refused (low_confidence)." in text
    assert "### `wrong` (single_article): INCORRECT, faithfulness 0.00" in text
    assert "UNSUPPORTED (S1): Claim 1. (Rationale 1.)" in text
