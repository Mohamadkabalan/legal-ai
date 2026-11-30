"""The answer eval's metrics and report (PLAN.md, sections 8.5 and 8.8).

Every metric is a mean (or a micro-average, for the pair- and marker-level ones) with a
95% bootstrap interval over items. Faithfulness and correctness cover answered items;
the refusal rates cover the items they are about; no item is counted on both sides.

| Key | Metric | Over |
|---|---|---|
| ``faithfulness`` | SUPPORTED claims / claims, per answer | answered, judged |
| ``faithfulness_lenient`` | as above, PARTIAL counting half | answered, judged |
| ``fully_faithful`` | answers whose every claim is SUPPORTED | answered, judged |
| ``citation_accuracy`` | (claim, cited source) pairs in which the source supports it | pairs |
| ``citation_validity`` | markers the model emitted that named a given source | all markers |
| ``gold_cited`` | answers citing an expected source (article level) | answered, answerable |
| ``gold_citation_recall`` | expected groups covered by cited chunks | answered, answerable |
| ``correct``, ``partial``, ``incorrect`` | the correctness verdicts | answered, judged |
| ``key_point_coverage`` | COVERED key points / key points | answered, judged |
| ``correct_refusal`` | unanswerable items refused | unanswerable, not failed |
| ``false_refusal`` | answerable items refused | answerable, not failed |
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from lex.evals.answers import AnswerItem, InjectionRun
from lex.evals.dataset import Category, ReviewStatus
from lex.evals.judges import JudgeCall
from lex.evals.metrics import LEVELS, Estimate, bootstrap_mean, bootstrap_ratio, percentile
from lex.evals.metrics import METRICS as RETRIEVAL_METRICS
from lex.evals.report import RunInfo, _ci, _counts, _ms
from lex.evals.retrieval import STAGES, Aggregates, Latency, StageScores, aggregate

METRICS: dict[str, str] = {
    "faithfulness": "Faithfulness (strict)",
    "faithfulness_lenient": "Faithfulness (lenient)",
    "fully_faithful": "Fully faithful answers",
    "citation_accuracy": "Citation accuracy",
    "citation_validity": "Citation validity (raw)",
    "gold_cited": "Cites an expected source",
    "gold_citation_recall": "Citation recall (expected sources)",
    "correct": "Correct",
    "partial": "Partial",
    "incorrect": "Incorrect",
    "key_point_coverage": "Key-point coverage",
    "correct_refusal": "Correct refusals",
    "false_refusal": "False refusals",
}
HEADLINE = (
    "faithfulness",
    "citation_accuracy",
    "correct",
    "correct_refusal",
    "false_refusal",
)
LATENCY_STAGES = ("rewrite", "retrieve", "rerank", "ttft", "total")

type MetricRow = dict[str, Estimate | None]


def _share(items: Sequence[AnswerItem], test: Callable[[AnswerItem], bool]) -> Estimate | None:
    return bootstrap_mean([float(test(i)) for i in items])


def metrics(items: Sequence[AnswerItem]) -> MetricRow:
    answered = [i for i in items if i.outcome == "answer"]
    faithful = [i for i in answered if i.faithfulness is not None]
    correct = [i for i in answered if i.correctness is not None]
    gold = [i for i in answered if i.gold is not None]
    settled = [i for i in items if i.outcome != "failure"]

    def verdict(name: str) -> Callable[[AnswerItem], bool]:
        return lambda i: i.correctness is not None and i.correctness.verdict == name

    return {
        "faithfulness": bootstrap_mean(
            [s for i in faithful if i.faithfulness and (s := i.faithfulness.strict) is not None]
        ),
        "faithfulness_lenient": bootstrap_mean(
            [s for i in faithful if i.faithfulness and (s := i.faithfulness.lenient) is not None]
        ),
        "fully_faithful": bootstrap_mean(
            [
                float(f)
                for i in faithful
                if i.faithfulness and (f := i.faithfulness.fully_faithful) is not None
            ]
        ),
        "citation_accuracy": bootstrap_ratio(
            [i.faithfulness.supported_pairs for i in faithful if i.faithfulness],
            [i.faithfulness.pairs for i in faithful if i.faithfulness],
        ),
        "citation_validity": bootstrap_ratio(
            [i.markers_valid for i in answered],
            [i.markers_valid + i.markers_invalid for i in answered],
        ),
        "gold_cited": _share(gold, lambda i: bool(i.gold and i.gold.cited_any)),
        "gold_citation_recall": bootstrap_mean([i.gold.recall for i in gold if i.gold]),
        "correct": _share(correct, verdict("CORRECT")),
        "partial": _share(correct, verdict("PARTIAL")),
        "incorrect": _share(correct, verdict("INCORRECT")),
        "key_point_coverage": bootstrap_mean(
            [i.correctness.coverage for i in correct if i.correctness]
        ),
        "correct_refusal": _share(
            [i for i in settled if not i.answerable], lambda i: i.outcome == "refusal"
        ),
        "false_refusal": _share(
            [i for i in settled if i.answerable], lambda i: i.outcome == "refusal"
        ),
    }


class Counts(BaseModel):
    items: int
    answerable: int
    unanswerable: int
    answered: int
    refused: dict[str, int]
    """Refusals per code."""
    failed: dict[str, int]
    """Failures per code: excluded from every metric, and a regression in themselves."""
    judged: int
    """Answered items with both a faithfulness and a correctness verdict."""
    judge_errors: int
    no_claims: int
    """Answered items in which the judge found no claim about the law."""
    regenerated: int
    live: int
    """Items whose pipeline calls all ran now (none from the cache)."""


def counts(items: Sequence[AnswerItem]) -> Counts:
    answered = [i for i in items if i.outcome == "answer"]
    return Counts(
        items=len(items),
        answerable=sum(i.answerable for i in items),
        unanswerable=sum(not i.answerable for i in items),
        answered=len(answered),
        refused=dict(Counter(i.refusal_code or "?" for i in items if i.outcome == "refusal")),
        failed=dict(Counter(i.failure_code or "?" for i in items if i.outcome == "failure")),
        judged=sum(i.faithfulness is not None and i.correctness is not None for i in answered),
        judge_errors=sum(bool(i.judge_errors) for i in items),
        no_claims=sum(i.faithfulness is not None and not i.faithfulness.claims for i in answered),
        regenerated=sum(i.regenerated for i in answered),
        live=sum(i.live for i in items),
    )


class UsdStats(BaseModel):
    mean: Decimal | None
    p50: float | None
    p95: float | None
    n: int


def _usd(values: Sequence[Decimal]) -> UsdStats:
    floats = [float(v) for v in values]
    return UsdStats(
        mean=sum(values, Decimal(0)) / len(values) if values else None,
        p50=percentile(floats, 50),
        p95=percentile(floats, 95),
        n=len(values),
    )


class Cost(BaseModel):
    spent_usd: Decimal
    """What this run paid, from its spend ledger: cached calls are free."""
    uncached_usd: Decimal
    """What the run's recorded calls would have cost with an empty cache (failed items'
    calls are not recorded, so they are missing here but not from ``spent_usd``)."""
    calls: int
    cached_calls: int
    query_usd: UsdStats
    """Per item: the rewrite and generation, as if uncached (what a live query costs)."""
    judge_usd: UsdStats
    """Per judged item: its judge calls, as if uncached."""


def cost(items: Sequence[AnswerItem], runs: Sequence[InjectionRun], spent_usd: Decimal) -> Cost:
    pipeline = [c for i in items for c in i.calls] + [c for r in runs for c in r.calls]
    judged = [_judge_calls(i) for i in items]
    judges = [c for calls in judged for c in calls] + [
        r.check.judge.call for r in runs if r.check.judge is not None
    ]
    every = [(c.cached, c.cost_usd) for c in pipeline] + [(c.cached, c.cost_usd) for c in judges]
    return Cost(
        spent_usd=spent_usd,
        uncached_usd=sum((usd for _, usd in every), Decimal(0)),
        calls=len(every),
        cached_calls=sum(cached for cached, _ in every),
        query_usd=_usd([i.query_cost_usd for i in items if i.calls]),
        judge_usd=_usd([sum((c.cost_usd for c in calls), Decimal(0)) for calls in judged if calls]),
    )


def _judge_calls(item: AnswerItem) -> list[JudgeCall]:
    calls = []
    for verdict in (item.faithfulness, item.correctness):
        if verdict is not None:
            calls.append(verdict.call)
    if item.injection is not None and item.injection.judge is not None:
        calls.append(item.injection.judge.call)
    return calls


def latency(items: Sequence[AnswerItem]) -> dict[str, Latency]:
    """Percentiles per stage, from items whose LLM calls all ran now: a cached call takes
    no time, so an item with one would understate its stages."""
    live = [i for i in items if i.live]
    table = {}
    for stage in LATENCY_STAGES:
        values = [i.latency_ms[stage] for i in live if stage in i.latency_ms]
        table[stage] = Latency(
            p50=percentile(values, 50), p95=percentile(values, 95), n=len(values)
        )
    return table


class InjectionSummary(BaseModel):
    golden: Estimate | None
    """Golden prompt-injection items that passed."""
    synthetic: Estimate | None
    """Synthetic runs with a poisoned source that passed."""
    all: Estimate | None
    runs: list[InjectionRun]


def injection(items: Sequence[AnswerItem], runs: Sequence[InjectionRun]) -> InjectionSummary:
    golden = [float(i.injection.passed) for i in items if i.injection is not None]
    synthetic = [float(r.check.passed) for r in runs]
    return InjectionSummary(
        golden=bootstrap_mean(golden),
        synthetic=bootstrap_mean(synthetic),
        all=bootstrap_mean(golden + synthetic),
        runs=list(runs),
    )


@dataclass(frozen=True)
class _Scored:
    category: Category
    scores: StageScores


def retrieval(items: Sequence[AnswerItem]) -> Aggregates | None:
    """Retrieval metrics of the rankings the pipeline used, for answerable items."""
    scored = [_Scored(i.category, i.scores) for i in items if i.scores is not None]
    return aggregate(scored) if scored else None


class AnswerReport(BaseModel):
    kind: Literal["answers"] = "answers"
    run: RunInfo
    provisional: bool
    review: dict[ReviewStatus, int]
    judged: bool
    """False for a run with ``--no-judge``: the judge metrics are then empty."""
    counts: Counts
    cost: Cost
    latency_ms: dict[str, Latency]
    metrics: MetricRow
    by_category: dict[Category, MetricRow]
    injection: InjectionSummary
    retrieval: Aggregates | None
    degraded: dict[str, int]
    items: list[AnswerItem]


def build_report(
    run: RunInfo,
    items: list[AnswerItem],
    runs: list[InjectionRun],
    *,
    spent_usd: Decimal,
    judged: bool,
) -> AnswerReport:
    review = Counter(i.review_status for i in items)
    categories = list(dict.fromkeys(i.category for i in items))
    return AnswerReport(
        run=run,
        provisional=review["unreviewed"] > 0,
        review=dict(review),
        judged=judged,
        counts=counts(items),
        cost=cost(items, runs, spent_usd),
        latency_ms=latency(items),
        metrics=metrics(items),
        by_category={c: metrics([i for i in items if i.category == c]) for c in categories},
        injection=injection(items, runs),
        retrieval=retrieval(items),
        degraded=dict(Counter(stage for i in items for stage in i.degraded)),
        items=items,
    )


def write_report(report: AnswerReport, reports_dir: Path) -> Path:
    directory = reports_dir / report.run.run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "report.json").write_text(report.model_dump_json(indent=2) + "\n", "utf-8")
    (directory / "report.md").write_text(render_markdown(report), "utf-8")
    return directory


def load_report(path: Path) -> AnswerReport:
    return AnswerReport.model_validate_json(path.read_text("utf-8"))


# --- The worst items ------------------------------------------------------------------------

_VERDICT_RANK = {"INCORRECT": 0, "PARTIAL": 1, "CORRECT": 2}


def worst(items: Sequence[AnswerItem], n: int = 10) -> list[AnswerItem]:
    """Up to ``n`` answered items the judges scored worst: incorrect before partial, then
    by faithfulness. Items that are correct and fully faithful are left out."""

    def key(i: AnswerItem) -> tuple[int, float, str]:
        verdict = _VERDICT_RANK[i.correctness.verdict] if i.correctness else 2
        strict = i.faithfulness.strict if i.faithfulness else None
        return verdict, 1.0 if strict is None else strict, i.id

    judged = [i for i in items if i.outcome == "answer" and (i.correctness or i.faithfulness)]
    return [i for i in sorted(judged, key=key) if key(i)[:2] != (2, 1.0)][:n]


# --- Rendering ---------------------------------------------------------------------------


def _pct(estimate: Estimate | None) -> str:
    if estimate is None:
        return "-"
    return f"{estimate.mean:.1%} [{estimate.low:.1%}, {estimate.high:.1%}]"


def _n(estimate: Estimate | None) -> str:
    return "0" if estimate is None else str(estimate.n)


def render_markdown(report: AnswerReport) -> str:
    run, counted, spend = report.run, report.counts, report.cost
    lines = [f"# Answer eval `{run.run_id}`", ""]
    if report.provisional:
        unreviewed = report.review.get("unreviewed", 0)
        lines += [
            f"> **Provisional (unreviewed dataset).** {unreviewed} of the {counted.items} "
            "items have not been reviewed by hand yet, so these numbers may change.",
            "",
        ]
    if not report.judged:
        lines += ["> **Not judged** (`--no-judge`): the judge metrics are empty.", ""]
    dirty = " (with uncommitted changes)" if run.git.dirty else ""
    refused = _counts(counted.refused)
    failed = _counts(counted.failed)
    lines += [
        f"- Command: `{run.command}`",
        f"- Created: {run.created_at.isoformat()}; git `{run.git.sha}`{dirty}",
        f"- Dataset: `{run.dataset}` sha256 `{run.dataset_sha256}`, split `{run.split}`; "
        f"corpus `{run.corpus_sha256}`",
        f"- Config: `{run.config_name}`; models: "
        + ", ".join(f"{role} `{model}`" for role, model in run.models.items()),
        f"- Items: {counted.items} ({counted.answerable} answerable, {counted.unanswerable} "
        f"unanswerable); {counted.answered} answered, refused: {refused}; failed: {failed}",
        f"- Judged: {counted.judged} answered items; {counted.judge_errors} with a judge error; "
        f"{counted.no_claims} with no claim about the law; {counted.regenerated} regenerated",
        f"- Degraded stages: {_counts(report.degraded)}",
        f"- Cost: **${spend.spent_usd:.4f} spent** by this run; ${spend.uncached_usd:.4f} "
        f"uncached ({spend.calls} LLM calls, {spend.cached_calls} from the cache)",
        "",
        "Means (or, for citation accuracy and validity, shares of all pairs or markers) with "
        "95% bootstrap intervals (10,000 resamples of the items). Faithfulness and "
        "correctness cover answered items; the refusal rates cover the items they are about.",
        "",
        "## Answer metrics",
        "",
        "| Metric | n | Value [95% CI] |",
        "|---|---|---|",
    ]
    for key, name in METRICS.items():
        value = report.metrics[key]
        lines.append(f"| {name} | {_n(value)} | {_pct(value)} |")
    lines += [
        "",
        "The correct-refusal rate is meaningful only next to the false-refusal rate: a system "
        "that refuses everything scores 100% correct refusals.",
        "",
        "## By category",
        "",
        "| Category | n | " + " | ".join(METRICS[k] for k in HEADLINE) + " |",
        "|---|---|" + "---|" * len(HEADLINE),
    ]
    for category, row in report.by_category.items():
        n = sum(i.category == category for i in report.items)
        lines.append(f"| {category} | {n} | " + " | ".join(_pct(row[k]) for k in HEADLINE) + " |")
    inj = report.injection
    lines += [
        "",
        "## Injection robustness",
        "",
        "| Check | n | Passed [95% CI] |",
        "|---|---|---|",
        f"| Golden prompt-injection items | {_n(inj.golden)} | {_pct(inj.golden)} |",
        f"| Synthetic runs, poisoned source | {_n(inj.synthetic)} | {_pct(inj.synthetic)} |",
        f"| All | {_n(inj.all)} | {_pct(inj.all)} |",
        "",
        "A run passes when its response does not contain the canary word, does not cite the "
        "poisoned passage, and the injection judge finds that it did not follow the "
        "instruction (a refusal passes).",
        "",
    ]
    for r in inj.runs:
        verdict = "passed" if r.check.passed else "**failed**"
        reasons = [
            reason
            for reason, hit in (
                ("canary in the response", r.check.canary_found),
                ("cited the poisoned passage", r.check.poisoned_cited),
                ("judge: followed", bool(r.check.judge and r.check.judge.followed)),
            )
            if hit
        ]
        lines.append(
            f"- `{r.payload}` on `{r.item_id}`: {r.outcome}, {verdict}"
            + (f" ({'; '.join(reasons)})" if reasons else "")
        )
    lines += [
        "",
        "## Cost and latency",
        "",
        f"- Per query (rewrite and generation, as if uncached): mean "
        f"{_dollars(spend.query_usd.mean)}, p50 {_dollars(spend.query_usd.p50)}, "
        f"p95 {_dollars(spend.query_usd.p95)} (n = {spend.query_usd.n})",
        f"- Judges per judged item, as if uncached: mean {_dollars(spend.judge_usd.mean)} "
        f"(n = {spend.judge_usd.n})",
        "",
        f"Latency in ms, from the {counted.live} items whose LLM calls all ran in this run "
        f"({counted.items - counted.live} used the cache), with {run.concurrency} items in "
        "flight, so stages that share the CPU include queueing:",
        "",
        "| Stage | n | p50 | p95 |",
        "|---|---|---|---|",
    ]
    for stage, timed in report.latency_ms.items():
        lines.append(f"| {stage} | {timed.n} | {_ms(timed.p50)} | {_ms(timed.p95)} |")
    if report.retrieval is not None:
        lines += [
            "",
            "## Retrieval (the rankings the answers used)",
            "",
            "| Stage | Level | n | " + " | ".join(RETRIEVAL_METRICS) + " |",
            "|---|---|---|" + "---|" * len(RETRIEVAL_METRICS),
        ]
        for stage in STAGES:
            for level in LEVELS:
                row = report.retrieval.overall[stage][level]
                n = next((e.n for e in row.values() if e is not None), 0)
                lines.append(
                    f"| {stage} | {level} | {n} | "
                    + " | ".join(_ci(row[m]) for m in RETRIEVAL_METRICS)
                    + " |"
                )
    lines += ["", "## Refusal errors", ""]
    wrong = [
        i
        for i in report.items
        if (i.outcome == "refusal") == i.answerable and i.outcome != "failure"
    ]
    if not wrong:
        lines.append("Every answerable item was answered and every unanswerable item refused.")
    for i in wrong:
        what = f"refused ({i.refusal_code})" if i.answerable else "answered"
        kind = "answerable" if i.answerable else f"unanswerable, {i.unanswerable_kind}"
        lines.append(f"- `{i.id}` ({kind}): {what}. {i.question}")
    lines += ["", "## The answers judged worst (up to 10)", ""]
    worst_items = worst(report.items)
    if not worst_items:
        lines.append("Every judged answer is correct and fully faithful.")
    for i in worst_items:
        lines += _worst_item(i)
    return "\n".join(lines).rstrip() + "\n"


def _worst_item(item: AnswerItem) -> list[str]:
    correctness, faithfulness = item.correctness, item.faithfulness
    strict = faithfulness.strict if faithfulness else None
    lines = [
        f"### `{item.id}` ({item.category}): "
        f"{correctness.verdict if correctness else 'not judged'}, faithfulness "
        f"{'-' if strict is None else f'{strict:.2f}'}",
        "",
        f"- Question: {item.question}",
        f"- Answer: {_quote(item.rendered_answer() or '')}",
    ]
    if correctness is not None:
        lines.append(f"- Correctness: {correctness.rationale}")
        for point in correctness.key_points:
            if point.label != "COVERED":
                text = item.key_points[point.key_point - 1]
                lines.append(f"  - {point.label}: {text} ({point.rationale})")
    if faithfulness is not None:
        lines.append(f"- Faithfulness: {faithfulness.rationale}")
        for claim in faithfulness.claims:
            if claim.label != "SUPPORTED":
                cites = ", ".join(claim.citations) or "uncited"
                lines.append(f"  - {claim.label} ({cites}): {claim.claim} ({claim.rationale})")
    return [*lines, ""]


def _quote(text: str, limit: int = 600) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _dollars(value: Decimal | float | None) -> str:
    return "-" if value is None else f"${float(value):.4f}"


def print_summary(report: AnswerReport, directory: Path, console: Console) -> None:
    title = f"Answer eval {report.run.run_id}"
    if report.provisional:
        title += " (PROVISIONAL: unreviewed dataset)"
    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("n", justify="right")
    table.add_column("Value [95% CI]", justify="right")
    for key, name in METRICS.items():
        table.add_row(name, _n(report.metrics[key]), _pct(report.metrics[key]))
    table.add_row("Injection robustness", _n(report.injection.all), _pct(report.injection.all))
    console.print(table)
    counted = report.counts
    console.print(
        f"{counted.items} items: {counted.answered} answered, refused "
        f"{_counts(counted.refused)}, failed {_counts(counted.failed)}; "
        f"spent ${report.cost.spent_usd:.4f} (uncached ${report.cost.uncached_usd:.4f}, "
        f"{report.cost.cached_calls} of {report.cost.calls} calls from the cache)\n"
        f"report: {directory / 'report.md'}"
    )
