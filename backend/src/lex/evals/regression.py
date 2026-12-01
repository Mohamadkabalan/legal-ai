"""The CI regression gate (PLAN.md, section 8.10).

- **Subset:** 20 reviewed dev items, stratified (6 single-article, 3 multi-article,
  3 recital, 2 guidance, 4 unanswerable, 2 follow-up), listed in
  ``evals/datasets/ci_subset.txt`` (``lex-eval ci-subset``).
- **Baseline:** ``evals/baselines/ci.json``, the subset's metrics on the default config
  (``lex-eval baseline --update``); a change to it is reviewed in the PR diff.
- **Thresholds:** ``evals/gate.yaml``, the largest drop allowed per metric (the largest
  rise, for false refusals), set by ``lex-eval variance --write`` from 3 uncached runs:
  max(2 sigma, one item's worth), so the gate catches regressions rather than noise.
- **Gate:** ``lex-eval gate`` runs the subset, compares it with the baseline, writes the
  comparison (for the job summary), and fails on a regression beyond a threshold, on any
  failed item or judge error, or on a baseline built from another dataset or subset.
"""

import hashlib
import math
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict

from lex.evals.answer_report import AnswerReport
from lex.evals.dataset import Category, Dataset, GoldenItem

SUBSET = Path("evals/datasets/ci_subset.txt")
BASELINE = Path("evals/baselines/ci.json")
THRESHOLDS = Path("evals/gate.yaml")

SUBSET_QUOTAS: dict[Category, int] = {
    "single_article": 6,
    "multi_article": 3,
    "recital": 3,
    "guidance": 2,
    "unanswerable": 4,
    "follow_up": 2,
}
REVIEWED = ("approved", "edited")

Direction = Literal["drop", "rise"]
METRICS: dict[str, Direction] = {
    "recall@5": "drop",
    "mrr@10": "drop",
    "faithfulness": "drop",
    "citation_accuracy": "drop",
    "correct": "drop",
    "correct_refusal": "drop",
    "false_refusal": "rise",
}
"""Gated metrics and the direction that is a regression."""


# --- The subset --------------------------------------------------------------------------


def _spread[T](items: Sequence[T], count: int) -> list[T]:
    """``count`` items at evenly spaced positions (the middle of each of ``count`` equal
    stretches), so the pick covers the whole ordered list."""
    if count >= len(items):
        return list(items)
    return [items[math.floor((k + 0.5) * len(items) / count)] for k in range(count)]


def _order(item: GoldenItem) -> tuple[str, str]:
    stratum = item.unanswerable_kind or (item.provenance.seed_refs or [""])[0].split("/")[0]
    return stratum, item.id


def select_subset(dataset: Dataset, *, allow_unreviewed: bool = False) -> list[str]:
    """The CI subset: per category, reviewed dev items spread over their documents (or,
    for unanswerable items, over their kinds). Unreviewed items fill in only when
    allowed, and the subset then says so in its header."""
    chosen: list[str] = []
    for category, quota in SUBSET_QUOTAS.items():
        dev = sorted((i for i in dataset.select("dev") if i.category == category), key=_order)
        reviewed = [i for i in dev if i.review.status in REVIEWED]
        pool = reviewed if len(reviewed) >= quota or not allow_unreviewed else dev
        if len(pool) < quota:
            raise ValueError(
                f"{category}: {len(reviewed)} reviewed dev items, the CI subset needs {quota}"
                + ("" if allow_unreviewed else " (review more, or use --allow-unreviewed)")
            )
        chosen += [i.id for i in _spread(pool, quota)]
    return chosen


def subset_text(ids: Sequence[str], dataset: Path, dataset_sha256: str, reviewed: bool) -> str:
    header = [
        "# The CI regression subset (PLAN.md, section 8.10): 20 dev items, written by",
        f"# lex-eval ci-subset from {dataset} (sha256 {dataset_sha256}).",
    ]
    if not reviewed:
        header.append("# PROVISIONAL: some items are not reviewed yet.")
    return "\n".join([*header, *ids]) + "\n"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Snapshots of a run ------------------------------------------------------------------


class Snapshot(BaseModel):
    """The gated metrics of one subset run."""

    run_id: str
    created_at: AwareDatetime
    git_sha: str
    dataset_sha256: str
    subset_sha256: str
    config_name: str
    metrics: dict[str, float | None]
    n: dict[str, int]
    """Items behind each metric; one item's worth of a mean is 1 / n."""
    failed: int
    judge_errors: int
    spent_usd: Decimal
    uncached_usd: Decimal


def snapshot(report: AnswerReport, subset_sha256: str) -> Snapshot:
    metrics: dict[str, float | None] = {}
    n: dict[str, int] = {}
    retrieval = report.retrieval.overall["final"]["article"] if report.retrieval else {}
    for metric in METRICS:
        estimate = retrieval.get(metric) if metric in retrieval else report.metrics.get(metric)
        metrics[metric] = None if estimate is None else estimate.mean
        n[metric] = 0 if estimate is None else estimate.n
    return Snapshot(
        run_id=report.run.run_id,
        created_at=report.run.created_at,
        git_sha=report.run.git.sha,
        dataset_sha256=report.run.dataset_sha256,
        subset_sha256=subset_sha256,
        config_name=report.run.config_name,
        metrics=metrics,
        n=n,
        failed=sum(report.counts.failed.values()),
        judge_errors=report.counts.judge_errors,
        spent_usd=report.cost.spent_usd,
        uncached_usd=report.cost.uncached_usd,
    )


def load_snapshot(path: Path) -> Snapshot:
    return Snapshot.model_validate_json(path.read_text("utf-8"))


def save_snapshot(snap: Snapshot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(snap.model_dump_json(indent=2) + "\n", "utf-8")


# --- Thresholds --------------------------------------------------------------------------


class Thresholds(BaseModel):
    """``evals/gate.yaml``."""

    model_config = ConfigDict(extra="forbid")

    max_change: dict[str, float | None]
    """Per metric: the largest drop (or, for false refusals, rise) that still passes;
    ``None`` while uncalibrated: the metric is reported but not enforced."""
    calibrated_by: list[str] | None = None
    """The run IDs whose spread set the thresholds."""
    calibrated_at: datetime | None = None
    subset_sha256: str | None = None
    sigma: dict[str, float | None] | None = None


def load_thresholds(path: Path = THRESHOLDS) -> Thresholds:
    return Thresholds.model_validate(yaml.safe_load(path.read_text("utf-8")))


THRESHOLDS_HEADER = """\
# The CI regression gate's thresholds (PLAN.md, section 8.10): per metric, the largest
# drop from the baseline (for false_refusal, the largest rise) that still passes.
# Written by `lex-eval variance --write` from repeated uncached runs of the CI subset:
# max(2 sigma, one item's worth), rounded up. null: not calibrated, reported only.
"""


def save_thresholds(thresholds: Thresholds, path: Path = THRESHOLDS) -> None:
    body = yaml.safe_dump(thresholds.model_dump(mode="json"), sort_keys=False)
    path.write_text(THRESHOLDS_HEADER + body, "utf-8")


class Spread(BaseModel):
    runs: list[str]
    values: dict[str, list[float | None]]
    sigma: dict[str, float | None]
    one_item: dict[str, float | None]
    threshold: dict[str, float | None]
    spent_usd: list[Decimal]
    """What each uncached run cost: the cost of an uncached CI run."""


def spread(snapshots: Sequence[Snapshot]) -> Spread:
    """Thresholds from repeated runs: max(2 sigma, 1/n), rounded up to 3 decimals; ``None``
    for a metric without a value in every run."""
    values = {m: [s.metrics[m] for s in snapshots] for m in METRICS}
    sigma: dict[str, float | None] = {}
    one_item: dict[str, float | None] = {}
    threshold: dict[str, float | None] = {}
    for metric, observed in values.items():
        known = [v for v in observed if v is not None]
        n = min((s.n[metric] for s in snapshots), default=0)
        if len(known) < 2 or len(known) != len(observed) or n == 0:
            sigma[metric] = one_item[metric] = threshold[metric] = None
            continue
        deviation = float(np.std(known, ddof=1))
        sigma[metric], one_item[metric] = deviation, 1 / n
        threshold[metric] = math.ceil(max(2 * deviation, 1 / n) * 1000 - 1e-9) / 1000
    return Spread(
        runs=[s.run_id for s in snapshots],
        values=values,
        sigma=sigma,
        one_item=one_item,
        threshold=threshold,
        spent_usd=[s.spent_usd for s in snapshots],
    )


def render_spread(result: Spread) -> str:
    lines = [
        "# CI gate thresholds from repeated runs",
        "",
        f"Runs: {', '.join(f'`{r}`' for r in result.runs)}, each with an empty LLM cache.",
        "",
        "| Metric | Values | Standard deviation | One item | Threshold |",
        "|---|---|---|---|---|",
    ]
    for metric in METRICS:
        values = ", ".join("-" if v is None else f"{v:.3f}" for v in result.values[metric])
        lines.append(
            f"| {metric} | {values} | {_num(result.sigma[metric])} | "
            f"{_num(result.one_item[metric])} | {_num(result.threshold[metric])} |"
        )
    costs = ", ".join(f"${c:.2f}" for c in result.spent_usd)
    lines += ["", f"Measured cost of an uncached CI run: {costs}."]
    return "\n".join(lines) + "\n"


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


# --- The gate ----------------------------------------------------------------------------

Status = Literal["pass", "fail", "not enforced", "no value"]


class Row(BaseModel):
    metric: str
    baseline: float | None
    current: float | None
    change: float | None
    allowed: float | None
    status: Status


class GateResult(BaseModel):
    rows: list[Row]
    problems: list[str]
    """Reasons the gate fails besides a metric: failures, judge errors, a stale baseline."""
    warnings: list[str]
    current: Snapshot
    baseline: Snapshot

    @property
    def passed(self) -> bool:
        return not self.problems and all(r.status != "fail" for r in self.rows)


def evaluate(current: Snapshot, baseline: Snapshot, thresholds: Thresholds) -> GateResult:
    problems, warnings = [], []
    if current.dataset_sha256 != baseline.dataset_sha256:
        problems.append(
            "the baseline was built from another dataset: run lex-eval baseline --update"
        )
    if current.subset_sha256 != baseline.subset_sha256:
        problems.append(
            "the baseline was built from another CI subset: run lex-eval baseline --update"
        )
    if current.config_name != baseline.config_name:
        problems.append(
            f"the baseline ran config {baseline.config_name!r}, this run {current.config_name!r}"
        )
    if current.failed:
        problems.append(f"{current.failed} items failed (a pipeline error fails the gate)")
    if current.judge_errors:
        problems.append(f"{current.judge_errors} items have a judge error")
    if thresholds.subset_sha256 not in (None, current.subset_sha256):
        warnings.append("the thresholds were calibrated on another CI subset")
    rows = []
    for metric, direction in METRICS.items():
        before, now = baseline.metrics.get(metric), current.metrics.get(metric)
        allowed = thresholds.max_change.get(metric)
        if before is None or now is None:
            rows.append(Row(metric=metric, baseline=before, current=now, change=None,
                            allowed=allowed, status="no value"))  # fmt: skip
            continue
        change = now - before
        worse = -change if direction == "drop" else change
        if allowed is None:
            status: Status = "not enforced"
        else:
            status = "fail" if worse > allowed + 1e-9 else "pass"
        rows.append(Row(metric=metric, baseline=before, current=now, change=change,
                        allowed=allowed, status=status))  # fmt: skip
    if any(r.status == "not enforced" for r in rows):
        warnings.append(
            "some thresholds are not calibrated yet (lex-eval variance --write): those "
            "metrics are reported, not enforced"
        )
    return GateResult(
        rows=rows, problems=problems, warnings=warnings, current=current, baseline=baseline
    )


def render_gate(result: GateResult) -> str:
    verdict = "passed" if result.passed else "FAILED"
    current, baseline = result.current, result.baseline
    items = current.n.get("false_refusal", 0) + current.n.get("correct_refusal", 0)
    lines = [
        f"## Eval regression gate: {verdict}",
        "",
        f"This run `{current.run_id}` against the baseline `{baseline.run_id}` (git "
        f"`{baseline.git_sha[:12]}`), on the {items} items of the CI subset.",
        "",
        "| Metric | Baseline | This run | Change | Allowed | |",
        "|---|---|---|---|---|---|",
    ]
    marks = {"pass": "✅", "fail": "❌", "not enforced": "·", "no value": "·"}
    for row in result.rows:
        allowed = "-" if row.allowed is None else (
            f"-{row.allowed:.3f}" if METRICS[row.metric] == "drop" else f"+{row.allowed:.3f}"
        )  # fmt: skip
        change = "-" if row.change is None else f"{row.change:+.3f}"
        lines.append(
            f"| {row.metric} | {_num(row.baseline)} | {_num(row.current)} | {change} | "
            f"{allowed} | {marks[row.status]} {row.status} |"
        )
    lines += [""]
    lines += [f"- **Fails:** {p}" for p in result.problems]
    lines += [f"- Note: {w}" for w in result.warnings]
    lines += [
        f"- Cost of this run: ${current.spent_usd:.4f} spent (${current.uncached_usd:.4f} "
        "if nothing had been cached).",
    ]
    return "\n".join(lines) + "\n"
