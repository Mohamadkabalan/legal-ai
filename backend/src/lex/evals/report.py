"""Eval reports (``evals/reports/<run_id>/``): ``report.json`` with every item and aggregate,
``report.md`` for reading, and a table for the terminal (PLAN.md, section 8.8).

Every report carries its provenance (run ID, git SHA, dataset and corpus hashes, config,
models, the exact command), and says when it is provisional: computed from a dataset with
unreviewed items.
"""

import shutil
import subprocess
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel
from rich.console import Console
from rich.table import Table

from lex.evals.dataset import ReviewStatus, Split
from lex.evals.metrics import LEVELS, METRICS, Estimate
from lex.evals.retrieval import (
    STAGES,
    Aggregates,
    ItemResult,
    Latency,
    degraded_counts,
    latency,
    worst,
)


class GitState(BaseModel):
    sha: str
    dirty: bool
    """Uncommitted changes to tracked files, so the SHA alone does not reproduce the run."""


def git_state(repo: Path) -> GitState:
    git = shutil.which("git")
    if git is None:
        return GitState(sha="unknown", dirty=False)
    head = subprocess.run(  # noqa: S603 - fixed arguments, no user input
        [git, "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        return GitState(sha="unknown", dirty=False)
    status = subprocess.run(  # noqa: S603 - fixed arguments, no user input
        [git, "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return GitState(sha=head.stdout.strip(), dirty=bool(status.stdout.strip()))


class RunInfo(BaseModel):
    run_id: str
    created_at: AwareDatetime
    command: str
    git: GitState
    dataset: str
    dataset_sha256: str
    corpus_sha256: str
    split: Split | Literal["all"]
    config_name: str
    config: dict[str, Any]
    models: dict[str, str]
    """What ran: the embedding model, the reranker and the rewrite model."""
    concurrency: int


class Cost(BaseModel):
    calls: int
    cached_calls: int
    spent_usd: Decimal
    """What this run paid: cached calls are free."""
    uncached_usd: Decimal
    """What the run would have cost with an empty cache."""


class RetrievalReport(BaseModel):
    kind: Literal["retrieval"] = "retrieval"
    run: RunInfo
    provisional: bool
    """True when any item scored is unreviewed: the numbers may change after review."""
    review: dict[ReviewStatus, int]
    items_in_split: int
    items_scored: int
    unanswerable_skipped: int
    out_of_scope: int
    """Answerable items that the rewrite judged out of scope, so nothing was retrieved."""
    degraded: dict[str, int]
    cost: Cost
    latency_ms: dict[str, Latency]
    aggregates: Aggregates
    items: list[ItemResult]


def build_report(
    run: RunInfo, items_in_split: int, results: list[ItemResult], aggregates: Aggregates
) -> RetrievalReport:
    rewrites = [r.rewrite for r in results if r.rewrite is not None]
    review = Counter(r.review_status for r in results)
    return RetrievalReport(
        run=run,
        provisional=review["unreviewed"] > 0,
        review=dict(review),
        items_in_split=items_in_split,
        items_scored=len(results),
        unanswerable_skipped=items_in_split - len(results),
        out_of_scope=sum(not r.in_scope for r in results),
        degraded=degraded_counts(results),
        cost=Cost(
            calls=len(rewrites),
            cached_calls=sum(r.cached for r in rewrites),
            spent_usd=sum((r.cost_usd for r in rewrites if not r.cached), Decimal(0)),
            uncached_usd=sum((r.cost_usd for r in rewrites), Decimal(0)),
        ),
        latency_ms=latency(results),
        aggregates=aggregates,
        items=results,
    )


def write_report(report: RetrievalReport, reports_dir: Path) -> Path:
    directory = reports_dir / report.run.run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "report.json").write_text(report.model_dump_json(indent=2) + "\n", "utf-8")
    (directory / "report.md").write_text(render_markdown(report), "utf-8")
    return directory


def _ci(estimate: Estimate | None, signed: bool = False) -> str:
    if estimate is None:
        return "-"
    sign = "+" if signed else ""
    return f"{estimate.mean:{sign}.3f} [{estimate.low:{sign}.3f}, {estimate.high:{sign}.3f}]"


def render_markdown(report: RetrievalReport) -> str:
    run = report.run
    agg = report.aggregates
    lines = [f"# Retrieval eval `{run.run_id}`", ""]
    if report.provisional:
        unreviewed = report.review.get("unreviewed", 0)
        lines += [
            f"> **Provisional (unreviewed dataset).** {unreviewed} of the {report.items_scored} "
            "items scored have not been reviewed by hand yet, so these numbers may change.",
            "",
        ]
    dirty = " (with uncommitted changes)" if run.git.dirty else ""
    lines += [
        f"- Command: `{run.command}`",
        f"- Created: {run.created_at.isoformat()}; git `{run.git.sha}`{dirty}",
        f"- Dataset: `{run.dataset}` sha256 `{run.dataset_sha256}`, split `{run.split}`; "
        f"corpus `{run.corpus_sha256}`",
        f"- Config: `{run.config_name}`; models: "
        + ", ".join(f"{role} `{model}`" for role, model in run.models.items()),
        f"- Items: {report.items_scored} answerable scored, {report.unanswerable_skipped} "
        f"unanswerable skipped; {report.out_of_scope} judged out of scope by the rewrite",
        f"- Degraded stages: {_counts(report.degraded)}",
        f"- Cost: ${report.cost.spent_usd:.4f} spent, ${report.cost.uncached_usd:.4f} uncached "
        f"({report.cost.calls} rewrite calls, {report.cost.cached_calls} from the cache)",
        "",
        "Means with 95% bootstrap intervals (10,000 resamples). `final` is the ranking given "
        "to the LLM; `fused` is the same candidates before reranking. The article level "
        "truncates expected refs to their article, annex, recital or guidance paragraph; "
        "the paragraph level uses them as written, for items with paragraph-level refs only.",
        "",
        "## Overall",
        "",
        "| Stage | Level | n | " + " | ".join(METRICS) + " |",
        "|---|---|---|" + "---|" * len(METRICS),
    ]
    for stage in STAGES:
        for level in LEVELS:
            row = agg.overall[stage][level]
            n = next((e.n for e in row.values() if e is not None), 0)
            lines.append(
                f"| {stage} | {level} | {n} | " + " | ".join(_ci(row[m]) for m in METRICS) + " |"
            )
    lines += [
        "",
        "## What reranking adds (final minus fused, paired bootstrap)",
        "",
        "| Level | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for level in LEVELS:
        delta = agg.reranker_delta[level]
        lines.append(
            f"| {level} | " + " | ".join(_ci(delta[m], signed=True) for m in METRICS) + " |"
        )
    lines += [
        "",
        "A difference is significant only when its interval excludes 0. Items where reranking "
        "was skipped (see degraded stages) have identical final and fused rankings.",
        "",
        "## By category (final, article level)",
        "",
        "| Category | n | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for category, table in agg.by_category.items():
        row = table["final"]["article"]
        n = next((e.n for e in row.values() if e is not None), 0)
        lines.append(f"| {category} | {n} | " + " | ".join(_ci(row[m]) for m in METRICS) + " |")
    lines += [
        "",
        "## Latency (ms, live measurements)",
        "",
        "| Stage | n | p50 | p95 |",
        "|---|---|---|---|",
    ]
    for timed, value in report.latency_ms.items():
        lines.append(f"| {timed} | {value.n} | {_ms(value.p50)} | {_ms(value.p95)} |")
    lines += [
        "",
        f"Measured with {run.concurrency} items in flight, so stages that share the CPU (the "
        "embedder and the reranker) include queueing; `lex search-bench` measures latency "
        "one question at a time.",
        "",
        "## Items retrieval served worst (up to 10)",
        "",
    ]
    served_worst = worst(report.items)
    if not served_worst:
        lines.append("Every item had an expected source at rank 1 and all of them in the top 10.")
    for result in served_worst:
        scores = result.scores["final"]["article"] or {}
        expected = "; ".join(" or ".join(group) for group in result.expected_sources)
        found = ", ".join(c.citation_label for c in result.final[:5]) or "nothing"
        lines += [
            f"### `{result.id}` ({result.category}): MRR@10 {scores.get('mrr@10', 0):.2f}, "
            f"recall@10 {scores.get('recall@10', 0):.2f}",
            "",
            f"- Question: {result.question}",
            f"- Searched: {'; '.join(result.sub_queries)}",
            f"- Expected: {expected}",
            f"- Top 5: {found}",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{stage} {n}" for stage, n in counts.items()) or "none"


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def print_summary(report: RetrievalReport, directory: Path, console: Console) -> None:
    title = f"Retrieval eval {report.run.run_id}"
    if report.provisional:
        title += " (PROVISIONAL: unreviewed dataset)"
    table = Table(title=title)
    table.add_column("Stage")
    table.add_column("Level")
    for metric in METRICS:
        table.add_column(metric, justify="right")
    for stage in STAGES:
        for level in LEVELS:
            row = report.aggregates.overall[stage][level]
            table.add_row(stage, level, *(_ci(row[m]) for m in METRICS))
    console.print(table)
    console.print(
        f"{report.items_scored} items scored; degraded: {_counts(report.degraded)}; "
        f"spent ${report.cost.spent_usd:.4f} (uncached ${report.cost.uncached_usd:.4f})\n"
        f"report: {directory / 'report.md'}"
    )


def make_run_id(created_at: datetime, kind: str, split: str, config_name: str) -> str:
    return f"{created_at:%Y%m%dT%H%M%SZ}-{kind}-{split}-{config_name}"
