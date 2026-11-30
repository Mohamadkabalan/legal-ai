"""Choosing the gate's thresholds on the dev split, and recording them."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from lex.evals.calibrate import (
    CalibrationReport,
    GateSample,
    calibrate,
    gate_config,
    gate_sample,
    operating_point,
    render_markdown,
    write_gate_config,
)
from lex.evals.report import GitState, RunInfo
from lex.generation.gate import Thresholds, load_gate_config
from tests.unit.evals.samples import item
from tests.unit.generation.results import ranked, retrieval


def sample(
    n: int, answerable: bool, rerank: float | None, *, in_scope: bool = True, vector: float = 0.5
) -> GateSample:
    return GateSample(
        id=f"i{n}",
        category="single_article" if answerable else "unanswerable",
        answerable=answerable,
        in_scope=in_scope,
        retrieved=True,
        rerank=rerank,
        vector=vector,
    )


# 20 answerable items scoring 0.30 to 0.95, and 4 unanswerable ones scoring low.
ANSWERABLE = [sample(n, True, 0.30 + n * 0.0342) for n in range(20)]
UNANSWERABLE = [sample(100 + n, False, s) for n, s in enumerate([0.05, 0.12, 0.25, 0.32])]


def test_gate_sample_takes_the_top_scores_of_the_retrieval() -> None:
    result = retrieval(ranked("a", rerank=0.2, vector=0.8), ranked("b", rerank=0.6, vector=0.7))

    got = gate_sample(item(), result)

    assert (got.rerank, got.vector, got.in_scope, got.retrieved) == (0.6, 0.8, True, True)
    assert gate_sample(item(), retrieval(in_scope=False)).in_scope is False


def test_the_threshold_refuses_most_unanswerable_items_within_the_false_refusal_limit() -> None:
    result = calibrate([*ANSWERABLE, *UNANSWERABLE], "rerank", 0.05)

    # 5% of 20 allows one false refusal: giving up the lowest answerable item (0.30) also
    # refuses the unanswerable item at 0.32.
    assert result.feasible
    assert result.chosen.threshold == pytest.approx((0.32 + 0.3342) / 2)
    assert (result.chosen.correct_refusals, result.chosen.false_refusals) == (4, 1)


def test_a_zero_limit_keeps_every_answerable_item() -> None:
    result = calibrate([*ANSWERABLE, *UNANSWERABLE], "rerank", 0.0)

    assert result.chosen.threshold == pytest.approx((0.25 + 0.30) / 2)
    assert (result.chosen.correct_refusals, result.chosen.false_refusals) == (3, 0)


def test_ties_go_to_no_threshold() -> None:
    samples = [sample(0, True, 0.1), sample(1, True, 0.9), sample(2, False, 0.5)]

    result = calibrate(samples, "rerank", 0.0)

    assert result.chosen.threshold is None


def test_out_of_scope_refusals_count_and_can_make_any_threshold_infeasible() -> None:
    samples = [
        sample(0, True, None, in_scope=False),
        sample(1, True, 0.8),
        sample(2, False, 0.1),
    ]

    result = calibrate(samples, "rerank", 0.05)

    assert not result.feasible
    assert result.chosen.threshold is None
    assert operating_point(samples, "rerank", None).false_refusals == 1


def test_vector_calibration_reads_the_cosine() -> None:
    samples = [sample(0, True, 0.9, vector=0.7), sample(1, False, 0.9, vector=0.4)]

    result = calibrate(samples, "vector", 0.0)

    assert result.chosen.threshold == pytest.approx(0.55)
    assert result.samples_with_signal == 2


def report() -> CalibrationReport:
    samples = [*ANSWERABLE, *UNANSWERABLE]
    return CalibrationReport(
        run=RunInfo(
            run_id="20261130T120000Z-calibration-dev-default",
            created_at=datetime(2026, 11, 30, 12, tzinfo=UTC),
            command="lex-eval calibrate",
            git=GitState(sha="abc", dirty=False),
            dataset="golden.yaml",
            dataset_sha256="d",
            corpus_sha256="c",
            split="dev",
            config_name="default",
            config={},
            models={"reranker": "bge-reranker-base"},
            concurrency=4,
        ),
        provisional=True,
        max_false_refusal=0.05,
        uncalibrated=operating_point(samples, "rerank", None),
        rerank=calibrate(samples, "rerank", 0.05),
        vector=calibrate(samples, "vector", 0.05),
        samples=samples,
    )


def test_the_written_gate_config_loads_back_with_its_run(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    calibrated = report()

    write_gate_config(
        path,
        gate_config(
            calibrated,
            reranker_model="bge-reranker-base",
            embedding_model="bge-base-en-v1.5",
            chunk_set="structural-v1",
        ),
    )

    loaded = load_gate_config(path)
    assert path.read_text().startswith("# The confidence gate")
    assert loaded.calibrated_by == "20261130T120000Z-calibration-dev-default"
    assert loaded.thresholds == Thresholds(
        rerank=calibrated.rerank.chosen.threshold, vector=calibrated.vector.chosen.threshold
    )


def test_the_markdown_shows_each_operating_point() -> None:
    text = render_markdown(report())

    assert text.startswith("# Gate calibration `20261130T120000Z-calibration-dev-default`")
    assert "> **Provisional (unreviewed dataset).**" in text
    assert "| none (out of scope only) | none | 0 of 4 (0.0%) | 0 of 20 (0.0%) |" in text
    assert "| top rerank score | 0.3271 | 4 of 4 (100.0%) | 1 of 20 (5.0%) |" in text
    assert "| `i100` | unanswerable | no | yes | 0.0500 | 0.5000 |" in text
