"""The confidence gate (PLAN.md, section 6.3): refuse before generating when retrieval found
nothing close enough to the question.

The signal is the top cross-encoder score of the retrieved chunks; when reranking did not
run (switched off, failed or timed out), it is the top cosine similarity of vector search
instead, with its own threshold. With neither (keyword search only), the gate lets the
question through and the model's own sentinel remains the check.

Thresholds are calibrated on the dev split (``lex-eval calibrate``) for one reranker,
embedding model and chunk set, and recorded in ``config/gate.yaml`` with the run that
calibrated them. They apply only to the configuration they were calibrated for; an
uncalibrated threshold (``null``) checks nothing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import structlog
import yaml
from pydantic import BaseModel, ConfigDict

from lex.generation.events import RefusalCode
from lex.retrieval.retriever import RetrievalResult

logger = structlog.get_logger(__name__)

Signal = Literal["rerank", "vector"]


class Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rerank: float | None = None
    """Refuse when the top rerank score is below this."""
    vector: float | None = None
    """Refuse when, without reranking, the top cosine similarity is below this."""


class GateConfig(BaseModel):
    """``config/gate.yaml``: thresholds and the configuration they were calibrated for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reranker_model: str
    embedding_model: str
    chunk_set: str
    thresholds: Thresholds
    calibrated_by: str | None
    """The calibration run's ID, or ``None`` while the thresholds are unset."""

    def thresholds_for(
        self, *, reranker_model: str, embedding_model: str, chunk_set: str
    ) -> Thresholds:
        """The thresholds if they were calibrated for this configuration, else none."""
        if (reranker_model, embedding_model, chunk_set) == (
            self.reranker_model,
            self.embedding_model,
            self.chunk_set,
        ):
            return self.thresholds
        logger.warning(
            "gate.uncalibrated",
            calibrated_for=[self.reranker_model, self.embedding_model, self.chunk_set],
            running=[reranker_model, embedding_model, chunk_set],
        )
        return Thresholds()


def load_gate_config(path: Path) -> GateConfig:
    return GateConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))


@dataclass(frozen=True)
class GateDecision:
    refusal: RefusalCode | None
    signal: Signal | None
    """Which score was checked: ``None`` when there was none to check."""
    score: float | None
    threshold: float | None


def top_score(result: RetrievalResult) -> tuple[Signal, float] | None:
    """The gate's signal: the top rerank score if reranking ran, else the top cosine."""
    reranked = [r.rerank_score for r in result.ranked if r.rerank_score is not None]
    if reranked:
        return "rerank", max(reranked)
    cosines = [r.vector[1] for r in result.ranked if r.vector is not None]
    if cosines:
        return "vector", max(cosines)
    return None


def decide(result: RetrievalResult, thresholds: Thresholds) -> GateDecision:
    if not result.plan.in_scope:
        return GateDecision("out_of_scope", None, None, None)
    if not result.ranked:
        return GateDecision("low_confidence", None, None, None)
    top = top_score(result)
    if top is None:
        return GateDecision(None, None, None, None)
    signal, score = top
    threshold = thresholds.rerank if signal == "rerank" else thresholds.vector
    refused = threshold is not None and score < threshold
    return GateDecision("low_confidence" if refused else None, signal, score, threshold)
