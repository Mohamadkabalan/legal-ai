"""The CI regression gate: the subset, thresholds from the spread, and the comparison."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from lex.evals.dataset import Dataset
from lex.evals.regression import (
    METRICS,
    SUBSET_QUOTAS,
    Snapshot,
    Thresholds,
    evaluate,
    render_gate,
    select_subset,
    snapshot,
    spread,
)
from tests.unit.evals.records import answered, refused, report
from tests.unit.evals.samples import full_set


def reviewed(dataset: Dataset, *ids: str) -> Dataset:
    items = [
        i.model_copy(update={"review": i.review.model_copy(update={"status": "approved"})})
        if not ids or i.id in ids
        else i
        for i in dataset.items
    ]
    return Dataset(corpus_sha256="c" * 64, items=items)


def test_the_subset_meets_its_quotas_from_reviewed_dev_items() -> None:
    dataset = reviewed(Dataset(corpus_sha256="c" * 64, items=full_set()))

    ids = select_subset(dataset)

    assert len(ids) == sum(SUBSET_QUOTAS.values()) == 20
    by_id = {i.id: i for i in dataset.items}
    assert all(by_id[i].split == "dev" for i in ids)
    for category, quota in SUBSET_QUOTAS.items():
        assert sum(by_id[i].category == category for i in ids) == quota
    assert select_subset(dataset) == ids  # deterministic


def test_the_subset_needs_reviewed_items_unless_allowed() -> None:
    dataset = Dataset(corpus_sha256="c" * 64, items=full_set())

    with pytest.raises(ValueError, match="single_article: 0 reviewed dev items"):
        select_subset(dataset)
    assert len(select_subset(dataset, allow_unreviewed=True)) == 20
    # Reviewed items are preferred when there are enough of them.
    partly = reviewed(dataset, *[i.id for i in dataset.select("dev")][:6])
    chosen = select_subset(partly, allow_unreviewed=True)
    assert chosen[:6] == [i.id for i in partly.select("dev")][:6]


def snap(**metrics: float | None) -> Snapshot:
    values: dict[str, float | None] = {**dict.fromkeys(METRICS, 0.8), "false_refusal": 0.1}
    values.update(metrics)
    fields: dict[str, Any] = {
        "run_id": "run",
        "created_at": datetime(2026, 11, 30, tzinfo=UTC),
        "git_sha": "abc123",
        "dataset_sha256": "d",
        "subset_sha256": "s",
        "config_name": "default",
        "metrics": values,
        "n": dict.fromkeys(METRICS, 10),
        "failed": 0,
        "judge_errors": 0,
        "spent_usd": Decimal("0.5"),
        "uncached_usd": Decimal("2.5"),
    }
    return Snapshot.model_validate(fields)


LIMITS = Thresholds(max_change=dict.fromkeys(METRICS, 0.1))


def test_the_gate_passes_within_the_thresholds_and_fails_beyond() -> None:
    base = snap(false_refusal=0.1)

    assert evaluate(snap(faithfulness=0.75, false_refusal=0.2), base, LIMITS).passed
    dropped = evaluate(snap(faithfulness=0.65), base, LIMITS)
    assert not dropped.passed
    assert [r.metric for r in dropped.rows if r.status == "fail"] == ["faithfulness"]
    rose = evaluate(snap(false_refusal=0.25), base, LIMITS)
    assert [r.metric for r in rose.rows if r.status == "fail"] == ["false_refusal"]
    # An improvement never fails.
    assert evaluate(snap(correct=1.0, false_refusal=0.0), base, LIMITS).passed


def test_failures_judge_errors_and_a_stale_baseline_fail_the_gate() -> None:
    base = snap()
    failing = snap().model_copy(update={"failed": 1, "judge_errors": 2})
    stale = snap().model_copy(update={"subset_sha256": "other"})

    assert evaluate(failing, base, LIMITS).problems == [
        "1 items failed (a pipeline error fails the gate)",
        "2 items have a judge error",
    ]
    assert not evaluate(stale, base, LIMITS).passed


def test_uncalibrated_thresholds_report_without_enforcing() -> None:
    result = evaluate(snap(faithfulness=0.1), snap(), Thresholds(max_change=dict.fromkeys(METRICS)))

    assert result.passed
    assert {r.status for r in result.rows} == {"not enforced"}
    assert any("not calibrated" in w for w in result.warnings)
    text = render_gate(result)
    assert text.startswith("## Eval regression gate: passed")
    assert "| faithfulness | 0.800 | 0.100 | -0.700 | - | · not enforced |" in text
    assert "$0.5000 spent" in text


def test_thresholds_are_twice_the_spread_or_one_item() -> None:
    runs = [
        snap(faithfulness=0.70, correct=0.80),
        snap(faithfulness=0.80, correct=0.80),
        snap(faithfulness=0.90, correct=0.80),
    ]

    measured = spread(runs)

    assert measured.sigma["faithfulness"] == pytest.approx(0.1)
    assert measured.threshold["faithfulness"] == pytest.approx(0.2)  # 2 sigma
    assert measured.threshold["correct"] == pytest.approx(0.1)  # one item of 10
    assert measured.spent_usd == [Decimal("0.5")] * 3


def test_a_snapshot_takes_retrieval_and_answer_metrics_from_the_report() -> None:
    built = report(
        [
            answered("a", scores={"final": {"article": {"recall@5": 1.0, "recall@10": 1.0,
                                                        "mrr@10": 0.5}, "paragraph": None},
                                  "fused": {"article": None, "paragraph": None}}),
            refused("b", answerable=False),
        ]
    )  # fmt: skip

    taken = snapshot(built, "s")

    assert taken.metrics["recall@5"] == 1.0
    assert taken.metrics["mrr@10"] == 0.5
    assert taken.metrics["faithfulness"] == 1.0
    assert taken.metrics["correct_refusal"] == 1.0
    assert taken.n["correct_refusal"] == 1
    assert taken.spent_usd == Decimal("0.50")
