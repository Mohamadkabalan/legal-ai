"""The confidence gate: its signal, its thresholds, and where they apply."""

from pathlib import Path

import pytest

from lex.generation.gate import GateConfig, Thresholds, decide, load_gate_config, top_score
from tests.unit.generation.results import ranked, retrieval

THRESHOLDS = Thresholds(rerank=0.2, vector=0.6)
REPO = Path(__file__).parents[4]


def test_the_top_rerank_score_is_the_signal_when_reranking_ran() -> None:
    result = retrieval(ranked("a", rerank=0.1, vector=0.9), ranked("b", rerank=0.35, vector=0.5))

    assert top_score(result) == ("rerank", 0.35)
    decision = decide(result, THRESHOLDS)
    assert decision.refusal is None
    assert (decision.signal, decision.score, decision.threshold) == ("rerank", 0.35, 0.2)


def test_a_low_top_rerank_score_is_refused_whatever_the_cosine() -> None:
    result = retrieval(ranked("a", rerank=0.15, vector=0.95))

    assert decide(result, THRESHOLDS).refusal == "low_confidence"


def test_without_reranking_the_top_cosine_is_checked_against_its_own_threshold() -> None:
    passing = retrieval(ranked("a", vector=0.55), ranked("b", vector=0.65), degraded=("rerank",))
    failing = retrieval(ranked("a", vector=0.55), degraded=("rerank",))

    assert decide(passing, THRESHOLDS).refusal is None
    assert decide(failing, THRESHOLDS) == decide(failing, THRESHOLDS)
    assert decide(failing, THRESHOLDS).refusal == "low_confidence"
    assert decide(failing, THRESHOLDS).signal == "vector"


def test_keyword_only_results_have_no_signal_and_pass() -> None:
    decision = decide(retrieval(ranked("a")), THRESHOLDS)

    assert (decision.refusal, decision.signal) == (None, None)


def test_out_of_scope_and_empty_results_are_refused() -> None:
    assert decide(retrieval(in_scope=False), THRESHOLDS).refusal == "out_of_scope"
    assert decide(retrieval(), THRESHOLDS).refusal == "low_confidence"


def test_uncalibrated_thresholds_check_nothing() -> None:
    assert decide(retrieval(ranked("a", rerank=0.001)), Thresholds()).refusal is None


def test_thresholds_apply_only_to_the_configuration_they_were_calibrated_for() -> None:
    config = GateConfig(
        reranker_model="bge-reranker-base",
        embedding_model="bge-base-en-v1.5",
        chunk_set="structural-v1",
        thresholds=THRESHOLDS,
        calibrated_by="run-1",
    )
    same = {
        "reranker_model": "bge-reranker-base",
        "embedding_model": "bge-base-en-v1.5",
        "chunk_set": "structural-v1",
    }

    assert config.thresholds_for(**same) == THRESHOLDS
    assert config.thresholds_for(**{**same, "chunk_set": "fixed-500-v1"}) == Thresholds()


def test_the_committed_gate_config_is_uncalibrated() -> None:
    config = load_gate_config(REPO / "config" / "gate.yaml")

    assert config.calibrated_by is None
    assert config.thresholds == Thresholds()


@pytest.mark.parametrize("score", [0.2, 0.25])
def test_a_score_at_or_above_the_threshold_passes(score: float) -> None:
    assert decide(retrieval(ranked("a", rerank=score)), THRESHOLDS).refusal is None
