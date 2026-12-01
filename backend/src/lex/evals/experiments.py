"""The pre-registered experiments (``lex-eval experiments``; PLAN.md, section 8.9).

``evals/experiments.yaml`` lists them, fixed before any result exists: each variant is an
eval config that differs from the baseline in one factor. Variants at the ``answers``
level get the full answer eval, with their own confidence gate calibrated on the dev
split (thresholds hold only for the configuration they were calibrated on); ``retrieval``
variants get the retrieval eval. Every run is recorded in ``evals/experiments/runs.json``
with its run ID and an equivalent command, and ``docs/EXPERIMENTS.md`` is generated from
the reports: no number in it is typed by hand.

Differences are variant minus baseline over the same items, with a paired bootstrap
interval; a difference is marked significant only when its interval excludes 0.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict

from lex.evals.answer_report import AnswerReport
from lex.evals.answers import AnswerItem
from lex.evals.metrics import Estimate, bootstrap_mean, paired_difference
from lex.evals.report import RetrievalReport
from lex.evals.retrieval import Latency

MATRIX = Path("evals/experiments.yaml")
INDEX = Path("evals/experiments/runs.json")
GATES = Path("evals/experiments/gates")
DOC = Path("docs/EXPERIMENTS.md")
START = "<!-- experiments:start -->"
END = "<!-- experiments:end -->"

Level = Literal["answers", "retrieval"]
RETRIEVAL_METRICS = ("recall@5", "recall@10", "mrr@10")
ANSWER_METRICS = (
    "faithfulness",
    "citation_accuracy",
    "correct",
    "correct_refusal",
    "false_refusal",
)
LOWER_IS_BETTER = {"false_refusal"}
NAMES = {
    "recall@5": "recall@5",
    "recall@10": "recall@10",
    "mrr@10": "MRR@10",
    "faithfulness": "Faithfulness",
    "citation_accuracy": "Citation accuracy",
    "correct": "Correct",
    "correct_refusal": "Correct refusals",
    "false_refusal": "False refusals",
}


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: str
    level: Level


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    question: str
    variants: list[Variant]


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str
    experiments: list[Experiment]

    def runs(self) -> list[Variant]:
        """The baseline (answers level) and every variant, each config once."""
        seen = {self.baseline: Variant(config=self.baseline, level="answers")}
        for experiment in self.experiments:
            for variant in experiment.variants:
                seen.setdefault(variant.config, variant)
        return list(seen.values())


def load_matrix(path: Path = MATRIX) -> Matrix:
    return Matrix.model_validate(yaml.safe_load(path.read_text("utf-8")))


class RunRecord(BaseModel):
    config: str
    level: Level
    run_id: str
    command: str
    calibration_run_id: str | None = None
    calibration_command: str | None = None
    finished_at: AwareDatetime


class Index(BaseModel):
    """What ran for each config: the reports the tables are generated from."""

    runs: dict[str, RunRecord] = {}


def load_index(path: Path = INDEX) -> Index:
    return Index.model_validate_json(path.read_text("utf-8")) if path.exists() else Index()


def save_index(index: Index, path: Path = INDEX) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(index.model_dump_json(indent=2) + "\n", "utf-8")


# --- Per-item values ---------------------------------------------------------------------

type Values = dict[str, dict[str, float]]
"""metric -> item ID -> value, for the items the metric applies to."""


def item_values(report: RetrievalReport | AnswerReport) -> Values:
    """Per-item values of every metric the report has: retrieval scores (final ranking,
    article level) for answerable items, and for an answer report the answer metrics,
    each over the items it is defined on (as in the report)."""
    values: Values = {m: {} for m in (*RETRIEVAL_METRICS, *ANSWER_METRICS)}
    for item in report.items:
        scores = item.scores["final"]["article"] if item.scores else None
        if scores:
            for metric in RETRIEVAL_METRICS:
                values[metric][item.id] = scores[metric]
    if isinstance(report, AnswerReport):
        for answer in report.items:
            _answer_values(answer, values)
    return {metric: v for metric, v in values.items() if v}


def _answer_values(item: AnswerItem, values: Values) -> None:
    if item.outcome != "failure":
        side = "false_refusal" if item.answerable else "correct_refusal"
        values[side][item.id] = float(item.outcome == "refusal")
    if item.outcome != "answer":
        return
    if item.faithfulness is not None:
        if item.faithfulness.strict is not None:
            values["faithfulness"][item.id] = item.faithfulness.strict
        if item.faithfulness.pairs:
            values["citation_accuracy"][item.id] = (
                item.faithfulness.supported_pairs / item.faithfulness.pairs
            )
    if item.correctness is not None:
        values["correct"][item.id] = float(item.correctness.verdict == "CORRECT")


class Cell(BaseModel):
    value: Estimate | None
    """The variant's mean over the items both runs scored."""
    delta: Estimate | None = None
    """Variant minus baseline, paired; ``None`` for the baseline row."""
    baseline: float | None = None

    @property
    def significant(self) -> bool:
        return self.delta is not None and (self.delta.low > 0 or self.delta.high < 0)


def compare(variant: Values, baseline: Values, metric: str, *, is_baseline: bool) -> Cell:
    mine = variant.get(metric, {})
    if is_baseline:
        return Cell(value=bootstrap_mean(list(mine.values())))
    theirs = baseline.get(metric, {})
    common = sorted(set(mine) & set(theirs))
    a = [mine[i] for i in common]
    b = [theirs[i] for i in common]
    return Cell(
        value=bootstrap_mean(a),
        delta=paired_difference(a, b) if common else None,
        baseline=sum(b) / len(b) if b else None,
    )


# --- The document ------------------------------------------------------------------------


type Loader = Callable[[str], RetrievalReport | AnswerReport]


def report_loader(reports_dir: Path) -> Loader:
    def load(run_id: str) -> RetrievalReport | AnswerReport:
        text = (reports_dir / run_id / "report.json").read_text("utf-8")
        if '"kind": "answers"' in text[:200]:
            return AnswerReport.model_validate_json(text)
        return RetrievalReport.model_validate_json(text)

    return load


def _fmt(cell: Cell, metric: str) -> str:
    if cell.value is None:
        return "-"
    text = f"{cell.value.mean:.3f}"
    if cell.delta is None:
        return text
    delta = cell.delta
    better = (delta.mean < 0) if metric in LOWER_IS_BETTER else (delta.mean > 0)
    mark = ("**" if cell.significant else "", "**" if cell.significant else "")
    arrow = " ↑" if cell.significant and better else " ↓" if cell.significant else ""
    return (
        f"{text} ({mark[0]}{delta.mean:+.3f} [{delta.low:+.3f}, {delta.high:+.3f}]{mark[1]}{arrow})"
    )


def _latency(report: RetrievalReport | AnswerReport, stage: str) -> str:
    timed: Latency | None = report.latency_ms.get(stage)
    if timed is None or timed.p50 is None or timed.p95 is None:
        return "-"
    return f"{timed.p50:,.0f} / {timed.p95:,.0f}"


def render(matrix: Matrix, index: Index, load: Loader) -> str:
    """The generated part of docs/EXPERIMENTS.md."""
    baseline_record = index.runs.get(matrix.baseline)
    if baseline_record is None:
        return (
            "No experiment has run yet: the baseline (`"
            + matrix.baseline
            + "`) has no run in `evals/experiments/runs.json`. Run `make experiments`."
        )
    baseline = load(baseline_record.run_id)
    base_values = item_values(baseline)
    lines = [
        f"Baseline: `{matrix.baseline}`, run `{baseline_record.run_id}`"
        + (" (**provisional**: unreviewed dataset)" if baseline.provisional else "")
        + ".",
        "",
        "Each cell: the variant's mean over the items both runs scored, then (Δ = variant minus "
        "baseline [95% paired bootstrap interval]). **Bold** with an arrow: the interval "
        "excludes 0 (↑ better, ↓ worse; fewer false refusals is better). Retrieval metrics "
        "are on the final ranking at the article level.",
    ]
    for experiment in matrix.experiments:
        lines += ["", f"### ({experiment.id}) {experiment.title}", "", experiment.question, ""]
        rows = [(matrix.baseline, baseline_record, True)] + [
            (v.config, index.runs.get(v.config), False) for v in experiment.variants
        ]
        lines += [
            "| Config | Run | Level | n | " + " | ".join(NAMES[m] for m in RETRIEVAL_METRICS)
            + " | Rerank p50 / p95 (ms) |",
            "|---|---|---|---|" + "---|" * (len(RETRIEVAL_METRICS) + 1),
        ]  # fmt: skip
        answer_rows = []
        for config, record, is_base in rows:
            if record is None:
                lines.append(f"| `{config}` | not run | | | " + "| " * len(RETRIEVAL_METRICS) + "|")
                continue
            report = baseline if is_base else load(record.run_id)
            values = item_values(report)
            cells = [
                compare(values, base_values, m, is_baseline=is_base) for m in RETRIEVAL_METRICS
            ]
            n = cells[0].value.n if cells[0].value else 0
            lines.append(
                f"| `{config}` | `{record.run_id}` | {record.level} | {n} | "
                + " | ".join(_fmt(c, m) for c, m in zip(cells, RETRIEVAL_METRICS, strict=True))
                + f" | {_latency(report, 'rerank')} |"
            )
            if record.level == "answers":
                answer_rows.append((config, record, values, is_base, report))
        if len(answer_rows) > 1:
            lines += [
                "",
                "| Config | " + " | ".join(NAMES[m] for m in ANSWER_METRICS) + " | Spent |",
                "|---|" + "---|" * (len(ANSWER_METRICS) + 1),
            ]
            for config, _, values, is_base, report in answer_rows:
                cells = [
                    compare(values, base_values, m, is_baseline=is_base) for m in ANSWER_METRICS
                ]
                spent = report.cost.spent_usd if isinstance(report, AnswerReport) else None
                lines.append(
                    f"| `{config}` | "
                    + " | ".join(_fmt(c, m) for c, m in zip(cells, ANSWER_METRICS, strict=True))
                    + f" | {'-' if spent is None else f'${spent:.2f}'} |"
                )
    lines += ["", "### Commands", ""]
    for config, record in index.runs.items():
        if record.calibration_command:
            lines.append(f"- `{config}` gate: `{record.calibration_command}` "
                         f"(`{record.calibration_run_id}`)")  # fmt: skip
        lines.append(f"- `{config}`: `{record.command}` (`{record.run_id}`)")
    return "\n".join(lines)


def write_doc(doc: Path, generated: str) -> None:
    text = doc.read_text("utf-8")
    start, end = text.find(START), text.find(END)
    if start < 0 or end < start:
        raise ValueError(f"{doc} has no {START} ... {END} block")
    doc.write_text(f"{text[: start + len(START)]}\n{generated}\n{text[end:]}", "utf-8")
