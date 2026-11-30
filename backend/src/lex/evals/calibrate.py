"""Calibrating the confidence gate on the dev split (``lex-eval calibrate``; PLAN.md, 6.3).

Every dev item (answerable or not) is retrieved as a live question would be, and its gate
signals are recorded: whether the rewrite kept it in scope, the top rerank score and the
top cosine similarity. For each signal, the threshold chosen is the one that refuses the
most unanswerable items while refusing at most ``max_false_refusal`` of the answerable
ones (out-of-scope refusals count on both sides, as they do live). Ties go to the lower
threshold, which refuses less.

Candidate thresholds are "no threshold" and the midpoints between consecutive observed
scores, so a threshold never sits exactly on an item's score.
"""

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from lex.evals.dataset import Category, GoldenItem
from lex.evals.report import RunInfo
from lex.generation.gate import GateConfig, Signal, Thresholds
from lex.retrieval.retriever import RetrievalResult

DEFAULT_MAX_FALSE_REFUSAL = 0.05


class GateSample(BaseModel):
    id: str
    category: Category
    answerable: bool
    in_scope: bool
    retrieved: bool
    """False when retrieval found nothing: the gate refuses whatever the threshold."""
    rerank: float | None
    vector: float | None


def gate_sample(item: GoldenItem, result: RetrievalResult) -> GateSample:
    reranked = [r.rerank_score for r in result.ranked if r.rerank_score is not None]
    cosines = [r.vector[1] for r in result.ranked if r.vector is not None]
    return GateSample(
        id=item.id,
        category=item.category,
        answerable=item.answerable,
        in_scope=result.plan.in_scope,
        retrieved=bool(result.ranked),
        rerank=max(reranked) if reranked else None,
        vector=max(cosines) if cosines else None,
    )


class OperatingPoint(BaseModel):
    threshold: float | None
    correct_refusals: int
    unanswerable: int
    false_refusals: int
    answerable: int

    @property
    def correct_refusal_rate(self) -> float | None:
        return self.correct_refusals / self.unanswerable if self.unanswerable else None

    @property
    def false_refusal_rate(self) -> float | None:
        return self.false_refusals / self.answerable if self.answerable else None


def refused(sample: GateSample, signal: Signal, threshold: float | None) -> bool:
    if not sample.in_scope or not sample.retrieved:
        return True
    score = sample.rerank if signal == "rerank" else sample.vector
    return threshold is not None and score is not None and score < threshold


def operating_point(
    samples: Sequence[GateSample], signal: Signal, threshold: float | None
) -> OperatingPoint:
    answerable = [s for s in samples if s.answerable]
    unanswerable = [s for s in samples if not s.answerable]
    return OperatingPoint(
        threshold=threshold,
        correct_refusals=sum(refused(s, signal, threshold) for s in unanswerable),
        unanswerable=len(unanswerable),
        false_refusals=sum(refused(s, signal, threshold) for s in answerable),
        answerable=len(answerable),
    )


class Calibrated(BaseModel):
    signal: Signal
    chosen: OperatingPoint
    feasible: bool
    """False when even no threshold refuses more answerable items than allowed (through
    out-of-scope rewrites): the threshold is then left unset."""
    samples_with_signal: int


def calibrate(
    samples: Sequence[GateSample], signal: Signal, max_false_refusal: float
) -> Calibrated:
    scores = sorted(
        {
            score
            for s in samples
            if (score := s.rerank if signal == "rerank" else s.vector) is not None
        }
    )
    candidates: list[float | None] = [None]
    candidates += [(a + b) / 2 for a, b in pairwise(scores)]
    points = [operating_point(samples, signal, t) for t in candidates]
    allowed = [p for p in points if (p.false_refusal_rate or 0.0) <= max_false_refusal]
    # max() keeps the first of equal values: candidates run from no threshold upwards.
    chosen = max(allowed, key=lambda p: p.correct_refusals) if allowed else points[0]
    return Calibrated(
        signal=signal,
        chosen=chosen,
        feasible=bool(allowed),
        samples_with_signal=sum(
            (s.rerank if signal == "rerank" else s.vector) is not None for s in samples
        ),
    )


class CalibrationReport(BaseModel):
    kind: Literal["calibration"] = "calibration"
    run: RunInfo
    provisional: bool
    max_false_refusal: float
    uncalibrated: OperatingPoint
    """No thresholds: only out-of-scope rewrites and empty retrievals are refused."""
    rerank: Calibrated
    vector: Calibrated
    samples: list[GateSample]


def gate_config(
    report: CalibrationReport, *, reranker_model: str, embedding_model: str, chunk_set: str
) -> GateConfig:
    return GateConfig(
        reranker_model=reranker_model,
        embedding_model=embedding_model,
        chunk_set=chunk_set,
        thresholds=Thresholds(
            rerank=report.rerank.chosen.threshold, vector=report.vector.chosen.threshold
        ),
        calibrated_by=report.run.run_id,
    )


GATE_HEADER = """\
# The confidence gate (PLAN.md, section 6.3), written by `lex-eval calibrate --write`.
# The thresholds were calibrated on the dev split by the run named below, for this
# reranker, embedding model and chunk set, and apply only to that configuration. See the
# run's calibration.md for the operating point they were chosen at.
"""


def write_gate_config(path: Path, config: GateConfig) -> None:
    body = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    path.write_text(f"{GATE_HEADER}{body}", encoding="utf-8")


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _point_row(label: str, point: OperatingPoint) -> str:
    threshold = "none" if point.threshold is None else f"{point.threshold:.4f}"
    return (
        f"| {label} | {threshold} | {point.correct_refusals} of {point.unanswerable} "
        f"({_rate(point.correct_refusal_rate)}) | {point.false_refusals} of {point.answerable} "
        f"({_rate(point.false_refusal_rate)}) |"
    )


def render_markdown(report: CalibrationReport) -> str:
    run = report.run
    lines = [f"# Gate calibration `{run.run_id}`", ""]
    if report.provisional:
        lines += [
            "> **Provisional (unreviewed dataset).** The thresholds may change after review.",
            "",
        ]
    lines += [
        f"- Command: `{run.command}`",
        f"- Created: {run.created_at.isoformat()}; git `{run.git.sha}`"
        + (" (with uncommitted changes)" if run.git.dirty else ""),
        f"- Dataset: `{run.dataset}` sha256 `{run.dataset_sha256}`, split `{run.split}`",
        f"- Config: `{run.config_name}`; models: "
        + ", ".join(f"{role} `{model}`" for role, model in run.models.items()),
        f"- Constraint: at most {report.max_false_refusal:.0%} of answerable items refused",
        "",
        "| Signal | Threshold | Correct refusals | False refusals |",
        "|---|---|---|---|",
        _point_row("none (out of scope only)", report.uncalibrated),
        _point_row("top rerank score", report.rerank.chosen),
        _point_row("top cosine, when reranking fails", report.vector.chosen),
        "",
    ]
    for calibrated in (report.rerank, report.vector):
        if not calibrated.feasible:
            lines.append(
                f"No {calibrated.signal} threshold meets the constraint: out-of-scope rewrites "
                "alone refuse too many answerable items, so it is left unset."
            )
    lines += [
        "",
        "## Items",
        "",
        "| Item | Category | Answerable | In scope | Top rerank | Top cosine |",
        "|---|---|---|---|---|---|",
    ]
    for s in sorted(report.samples, key=lambda s: (s.rerank is None, s.rerank or 0.0)):
        lines.append(
            f"| `{s.id}` | {s.category} | {'yes' if s.answerable else 'no'} | "
            f"{'yes' if s.in_scope else 'no'} | {_score(s.rerank)} | {_score(s.vector)} |"
        )
    return "\n".join(lines) + "\n"


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"
