"""The ``lex-eval`` command line: build, check and review the golden dataset, and run evals.

Run it from the repo root (paths default to ``data/``, ``config/`` and ``evals/``).
"""

import asyncio
import getpass
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import click
import typer
import yaml
from pydantic import ValidationError
from rich.console import Console

from lex.core.logging import configure_logging
from lex.core.model_files import ModelFileError
from lex.core.models_config import load_models_config
from lex.core.settings import CliSettings, ModelSettings
from lex.embeddings.local import LocalEmbedder
from lex.evals import generate as gen
from lex.evals import runner
from lex.evals.agreement import (
    LABELS_DIR,
    SAMPLE_SIZE,
    SelfConsistency,
    build_agreement,
    judged_pairs,
    label,
    labels_path,
    load_labels,
    self_consistency,
    write_agreement,
)
from lex.evals.answer_report import AnswerReport
from lex.evals.answer_report import load_report as load_answer_report
from lex.evals.answer_report import print_summary as print_answer_summary
from lex.evals.answers import AnswerItem
from lex.evals.budget import RunBudget
from lex.evals.calibrate import (
    DEFAULT_MAX_FALSE_REFUSAL,
)
from lex.evals.corpus import Corpus, load_corpus
from lex.evals.dataset import (
    CATEGORIES,
    REVIEW_STATUSES,
    Dataset,
    StatusCounts,
    check_dataset,
    dataset_sha256,
    load_dataset,
    save_dataset,
    status_counts,
)
from lex.evals.experiments import (
    DOC,
    GATES,
    INDEX,
    MATRIX,
    RunRecord,
    load_index,
    load_matrix,
    render,
    report_loader,
    save_index,
    write_doc,
)
from lex.evals.generation_report import build_report as build_generation_report
from lex.evals.generation_report import render_markdown as render_generation_markdown
from lex.evals.judges import RUBRICS, Judges, Rubrics
from lex.evals.regression import (
    BASELINE,
    REVIEWED,
    SUBSET,
    THRESHOLDS,
    Thresholds,
    evaluate,
    file_sha256,
    load_snapshot,
    load_thresholds,
    render_gate,
    render_spread,
    save_snapshot,
    save_thresholds,
    select_subset,
    snapshot,
    spread,
    subset_text,
)
from lex.evals.report import print_summary
from lex.evals.review import review as run_review
from lex.evals.runner import EvalRun, current_command, read_subset
from lex.evals.seeds import Seed, load_pairs, plan_seeds
from lex.llm.cache import LLMCache
from lex.llm.client import LLMClient
from lex.llm.errors import LLMError
from lex.llm.factory import build_provider
from lex.retrieval.retriever import RetrievalError

app = typer.Typer(
    help="Lex evals: the golden dataset and the eval runs.",
    no_args_is_help=True,
    add_completion=False,
)

_DATASET = Path("evals/datasets/golden.yaml")
_CACHE = Path(".cache/lex/llm.sqlite")
"""The LLM response cache; publish it to let others reproduce a run exactly."""

STATUS_START = "<!-- golden-status:start -->"
STATUS_END = "<!-- golden-status:end -->"

_Dataset = Annotated[Path, typer.Option(help="The golden dataset file.")]
_Cache = Annotated[Path, typer.Option(help="LLM response cache (SQLite).")]
_MaxCost = Annotated[
    float, typer.Option(help="Stop before the run's LLM spend could pass this many USD.")
]
_Concurrency = Annotated[int, typer.Option(min=1, help="Calls or items in flight at once.")]


@app.callback()
def main(
    ctx: typer.Context,
    data_dir: Annotated[
        Path,
        typer.Option(envvar="LEX_DATA_DIR", help="Directory with sources.yaml and snapshots/."),
    ] = Path("data"),
) -> None:
    settings = CliSettings()
    configure_logging(settings.log_level, settings.log_format)
    ctx.obj = data_dir


@app.command()
def generate(
    ctx: typer.Context,
    out: _Dataset = _DATASET,
    pairs: Annotated[
        Path, typer.Option(help="Curated provision pairs for multi-article items.")
    ] = Path("evals/datasets/seeds/multi-article-pairs.yaml"),
    oversample: Annotated[
        float, typer.Option(min=1.0, help="Candidates per category, as a multiple of the quota.")
    ] = 1.25,
    seed: Annotated[int, typer.Option(help="Seed of the seed sampling.")] = 0,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    force: Annotated[
        bool, typer.Option(help="Overwrite a dataset that has reviewed items.")
    ] = False,
) -> None:
    """Generate the golden dataset with the LLM: billed, an estimated $5-15 uncached.

    Writes the dataset and, next to it, the generation report (rejections, near-duplicates,
    cost). Needs no database. Repeating a run with the same options is served from the cache.
    """
    data_dir: Path = ctx.obj
    created_at = datetime.now(UTC).replace(microsecond=0)
    with _user_errors():
        if out.exists() and not force:
            reviewed = [i for i in load_dataset(out).items if i.review.status != "unreviewed"]
            if reviewed:
                raise ValueError(
                    f"{out} has {len(reviewed)} reviewed items; regenerating would discard "
                    "the review (use --force to overwrite)"
                )
        settings = ModelSettings()
        models = load_models_config(settings.models_config)
        provider = build_provider(settings, models.llm)
        corpus = load_corpus(data_dir)
        seeds = plan_seeds(corpus, load_pairs(pairs), oversample=oversample, seed=seed)
        llm = LLMClient(
            provider,
            ledger=RunBudget(Decimal(str(max_cost_usd))),
            cache=LLMCache(cache),
        )
        typer.echo(f"{len(seeds)} generation calls for {sum(s.count for s in seeds)} candidates")
        generated = asyncio.run(_generate(seeds, corpus, llm, concurrency))
        embedder = LocalEmbedder(
            models.embedding(settings.embedding_model), settings.model_cache_dir
        )
        deduplicated = gen.deduplicate(generated.candidates, embedder)
        selected = gen.select(deduplicated.kept)
        items = gen.build_items(selected, created_at)
        save_dataset(out, Dataset(corpus_sha256=corpus.sha256, items=items))
        report = build_generation_report(
            created_at=created_at,
            command=_command(),
            corpus=corpus,
            model=provider.config.roles["dataset"].model,
            seed=seed,
            oversample=oversample,
            generated=generated,
            deduplicated=deduplicated,
            selected=selected,
            items=items,
        )
        report_md = out.parent / f"{out.stem}.generation.md"
        report_md.with_suffix(".json").write_text(report.model_dump_json(indent=2) + "\n", "utf-8")
        report_md.write_text(render_generation_markdown(report), "utf-8")
    typer.echo(
        f"{len(items)} items written to {out}; report {report_md}\n"
        f"{len(generated.rejections)} rejected, {len(deduplicated.duplicates)} near-duplicates; "
        f"spent ${report.cost_usd:.2f} (uncached ${report.cost_usd_uncached:.2f})"
    )
    if short := {c: n for c, n in report.shortfall.items() if n}:
        missing = ", ".join(f"{c} {n}" for c, n in short.items())
        typer.echo(
            f"error: quotas not met ({missing}); generate again with a larger --oversample "
            "(calls for seeds that stay the same come from the cache)",
            err=True,
        )
        raise typer.Exit(1)


async def _generate(
    seeds: Sequence[Seed], corpus: Corpus, llm: LLMClient, concurrency: int
) -> gen.Generated:
    def progress(done: int, total: int) -> None:
        typer.echo(f"  {done}/{total} calls done", err=True)

    try:
        return await gen.generate(seeds, corpus, llm, concurrency=concurrency, on_done=progress)
    finally:
        await llm.aclose()


@app.command()
def validate(ctx: typer.Context, dataset: _Dataset = _DATASET) -> None:
    """Check the dataset against its schema, the frozen corpus, the quotas and the split."""
    data_dir: Path = ctx.obj
    with _user_errors():
        loaded = load_dataset(dataset)
        problems = check_dataset(loaded, load_corpus(data_dir))
    typer.echo(_status_table(status_counts(loaded)))
    if problems:
        for problem in problems:
            typer.echo(f"error: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{dataset}: valid")


@app.command()
def status(
    dataset: _Dataset = _DATASET,
    update: Annotated[
        list[Path] | None,
        typer.Option(help="Rewrite the status block between the golden-status markers here."),
    ] = None,
) -> None:
    """Show how many items are reviewed, per category and status."""
    with _user_errors():
        counts = status_counts(load_dataset(dataset))
        table = _status_table(counts)
        for path in update or []:
            text = path.read_text("utf-8")
            start, end = text.find(STATUS_START), text.find(STATUS_END)
            if start < 0 or end < start:
                raise ValueError(f"{path} has no {STATUS_START} ... {STATUS_END} block")
            path.write_text(
                f"{text[: start + len(STATUS_START)]}\n{table}\n{text[end:]}", encoding="utf-8"
            )
    typer.echo(table)


def _status_table(counts: StatusCounts) -> str:
    """A Markdown table of items per category and review status."""
    header = "| Category | " + " | ".join(REVIEW_STATUSES) + " |"
    lines = [header, "|---|" + "---|" * len(REVIEW_STATUSES)]
    for category in CATEGORIES:
        row = counts.by_category[category]
        lines.append(f"| {category} | " + " | ".join(str(row[s]) for s in REVIEW_STATUSES) + " |")
    lines.append(
        "| **all** | " + " | ".join(f"**{counts.by_status[s]}**" for s in REVIEW_STATUSES) + " |"
    )
    unreviewed = counts.by_status["unreviewed"]
    verdict = (
        f"{unreviewed} of {counts.total} items are unreviewed: results are provisional."
        if unreviewed
        else "Every item is reviewed."
    )
    return "\n".join([*lines, "", verdict])


class _TerminalIO:
    def show(self, text: str) -> None:
        typer.echo(text)

    def ask(self, prompt: str) -> str:
        return str(typer.prompt(prompt, default="", show_default=False))

    def edit(self, text: str) -> str | None:
        return click.edit(text, extension=".yaml")


@app.command()
def review(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    reviewer: Annotated[
        str | None, typer.Option(help="Recorded with each decision (default: git user.name).")
    ] = None,
    item: Annotated[
        list[str] | None, typer.Option(help="Review this item, whatever its status.")
    ] = None,
) -> None:
    """Review unreviewed items one by one: approve, edit in $EDITOR, reject or add a note.

    The file is saved after every decision, so you can quit and resume at any time.
    """
    data_dir: Path = ctx.obj
    with _user_errors():
        corpus = load_corpus(data_dir)
        decided = run_review(dataset, corpus, reviewer or _reviewer(), _TerminalIO(), item or [])
        counts = status_counts(load_dataset(dataset))
    typer.echo(
        ", ".join(f"{n} {decision}" for decision, n in decided.items())
        + f"; {counts.by_status['unreviewed']} items left to review"
    )


def _reviewer() -> str:
    git = shutil.which("git")
    if git is not None:
        name = subprocess.run(  # noqa: S603 - fixed arguments, no user input
            [git, "config", "user.name"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if name:
            return name
    return getpass.getuser()


_Split = Annotated[Literal["test", "dev", "all"], typer.Option(help="Items to run.")]
_Config = Annotated[Path, typer.Option(help="Eval config.")]
_Reports = Annotated[Path, typer.Option(help="Where the run's report goes.")]
_Limit = Annotated[
    int | None, typer.Option(min=1, help="Only the first N items (for a quick check).")
]
_DEFAULT_CONFIG = Path("evals/configs/default.yaml")
_REPORTS = Path("evals/reports")


_Gate = Annotated[
    Path | None,
    typer.Option(help="Confidence-gate thresholds (default: config/gate.yaml, LEX_GATE_CONFIG)."),
]
_Subset = Annotated[
    Path | None, typer.Option(help="Only the item IDs listed in this file (one per line).")
]


@app.command()
def retrieval(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    split: _Split = "test",
    config: _Config = _DEFAULT_CONFIG,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
    limit: _Limit = None,
) -> None:
    """Score retrieval on the dataset: recall@5, recall@10 and MRR@10 with 95% CIs.

    Needs the database with the ingested corpus. Only the LLM rewrites are billed, and
    repeated runs take them from the cache.
    """
    with _user_errors():
        setup = EvalRun.start(ctx.obj, "retrieval", dataset, split, config, concurrency, limit)
        report, directory = runner.retrieval_eval(
            setup, max_cost_usd=max_cost_usd, cache=cache, reports_dir=reports_dir,
            on_done=_progress,
        )  # fmt: skip
    print_summary(report, directory, Console())


@app.command()
def calibrate(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    config: _Config = _DEFAULT_CONFIG,
    max_false_refusal: Annotated[
        float,
        typer.Option(min=0.0, max=1.0, help="Largest share of answerable items refused."),
    ] = DEFAULT_MAX_FALSE_REFUSAL,
    write: Annotated[
        Path | None, typer.Option(help="Write the thresholds here, e.g. config/gate.yaml.")
    ] = None,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
) -> None:
    """Calibrate the confidence gate's thresholds on the dev split (never on test).

    Retrieves every dev item, answerable or not, and picks for each signal (top rerank
    score, top cosine) the threshold that refuses the most unanswerable items while
    refusing at most --max-false-refusal of the answerable ones.
    """
    with _user_errors():
        setup = EvalRun.start(ctx.obj, "calibration", dataset, "dev", config, concurrency)
        report, directory = runner.calibration(
            setup, max_false_refusal=max_false_refusal, write=write, max_cost_usd=max_cost_usd,
            cache=cache, reports_dir=reports_dir, on_done=_progress,
        )  # fmt: skip
    rerank, vector = report.rerank.chosen, report.vector.chosen
    typer.echo(
        f"rerank threshold {_threshold(rerank.threshold)}: refuses {rerank.correct_refusals} of "
        f"{rerank.unanswerable} unanswerable and {rerank.false_refusals} of {rerank.answerable} "
        f"answerable dev items\nvector threshold {_threshold(vector.threshold)}: refuses "
        f"{vector.correct_refusals} of {vector.unanswerable} unanswerable and "
        f"{vector.false_refusals} of {vector.answerable} answerable dev items\n"
        f"report: {directory / 'calibration.md'}"
        + (f"\nthresholds written to {write}" if write else "")
        + ("\nPROVISIONAL: the dataset is not fully reviewed" if setup.provisional else "")
    )


_Judge = Annotated[
    bool, typer.Option(help="Score answers with the LLM judges (billed); off: refusals only.")
]
_Injection = Annotated[
    bool, typer.Option(help="Also run the 5 synthetic injection runs (poisoned sources).")
]
_Rubrics = Annotated[Path, typer.Option(help="The judges' rubrics.")]


@app.command()
def run(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    split: _Split = "test",
    config: _Config = _DEFAULT_CONFIG,
    judge: _Judge = True,
    injection: _Injection = True,
    rubrics: _Rubrics = RUBRICS,
    gate: _Gate = None,
    subset: _Subset = None,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
    limit: _Limit = None,
) -> None:
    """Answer every item with the live pipeline and score the answers (billed).

    Faithfulness, citation accuracy and validity, gold citations, correctness, refusal
    rates, injection robustness, cost and latency, with 95% CIs; and the retrieval
    metrics of the rankings the answers used. Needs the database with the ingested
    corpus and an API key. Calls are cached, so an immediate re-run spends nothing.
    """
    with _user_errors():
        setup = EvalRun.start(
            ctx.obj, "eval", dataset, split, config, concurrency, limit,
            subset=read_subset(subset) if subset else None,
        )  # fmt: skip
        report, directory = runner.answer_eval(
            setup, rubrics=Rubrics.load(rubrics) if judge else None, injection=injection,
            max_cost_usd=max_cost_usd, cache=cache, reports_dir=reports_dir, gate=gate,
            on_done=_progress,
        )  # fmt: skip
    print_answer_summary(report, directory, Console())


class _LabelTerminal:
    def show(self, text: str) -> None:
        typer.echo(text)

    def ask(self, prompt: str) -> str:
        return str(typer.prompt(prompt, default="", show_default=False))


_Run = Annotated[str, typer.Option("--run", help="The run ID (a directory under --reports-dir).")]
_LabelsDir = Annotated[Path, typer.Option(help="Where the labels are kept.")]


@app.command(name="label")
def label_command(
    run_id: _Run,
    reports_dir: _Reports = _REPORTS,
    labels_dir: _LabelsDir = LABELS_DIR,
    labeller: Annotated[
        str | None, typer.Option(help="Recorded with each label (default: git user.name).")
    ] = None,
    size: Annotated[int, typer.Option(min=1, help="Items in the sample.")] = SAMPLE_SIZE,
) -> None:
    """Label a sample of a run's answers by hand, blind to the judges' verdicts.

    Each label is saved as soon as it is given; run the command again to resume.
    """
    with _user_errors():
        report = load_answer_report(reports_dir / run_id / "report.json")
        path = labels_path(run_id, labels_dir)
        labelled, left = label(report, path, labeller or _reviewer(), _LabelTerminal(), size=size)
    typer.echo(f"{labelled} labelled in this session, {left} left; labels in {path}")


@app.command()
def agreement(
    run_id: _Run,
    reports_dir: _Reports = _REPORTS,
    labels_dir: _LabelsDir = LABELS_DIR,
    consistency: Annotated[
        bool,
        typer.Option(
            "--self-consistency/--no-self-consistency",
            help="Re-run both judges twice on the labelled items (billed).",
        ),
    ] = True,
    rubrics: Annotated[Path, typer.Option(help="The judges' rubrics.")] = RUBRICS,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
) -> None:
    """Compare the judges with the hand labels: agreement, Cohen's κ, confusion matrices,
    and the judges' self-consistency. Writes agreement.md next to the run's report."""
    with _user_errors():
        directory = reports_dir / run_id
        report = load_answer_report(directory / "report.json")
        path = labels_path(run_id, labels_dir)
        labels = load_labels(path)
        if not labels:
            raise ValueError(f"no labels in {path}; run lex-eval label --run {run_id} first")
        measured = None
        if consistency:
            items = [item for item, _ in judged_pairs(report, labels)]
            measured = asyncio.run(
                _self_consistency(items, Rubrics.load(rubrics), max_cost_usd, cache, concurrency)
            )
        result = build_agreement(report, labels, path, measured)
        written = write_agreement(result, directory)
    f, c = result.faithfulness.kappa, result.correctness.kappa
    typer.echo(
        f"{result.labelled} labelled items; faithfulness κ "
        f"{'undefined' if f is None else f'{f.mean:.3f}'}, correctness κ (linear-weighted) "
        f"{'undefined' if c is None else f'{c.mean:.3f}'}\nreport: {written}"
    )


async def _self_consistency(
    items: Sequence[AnswerItem],
    rubrics: Rubrics,
    max_cost_usd: float,
    cache: Path,
    concurrency: int,
) -> SelfConsistency:
    settings = ModelSettings()
    provider = build_provider(settings, load_models_config(settings.models_config).llm)
    llm = LLMClient(provider, ledger=RunBudget(Decimal(str(max_cost_usd))), cache=LLMCache(cache))
    try:
        return await self_consistency(items, Judges(llm, rubrics), concurrency=concurrency)
    finally:
        await llm.aclose()


_CONFIGS = Path("evals/configs")


@app.command()
def experiments(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    only: Annotated[
        list[str] | None, typer.Option(help="Run only these configs (repeat the option).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Run configs that already have a run.")] = False,
    doc_only: Annotated[
        bool, typer.Option(help="Only regenerate the tables from the recorded runs.")
    ] = False,
    matrix: Annotated[Path, typer.Option(help="The pre-registered experiments.")] = MATRIX,
    configs: Annotated[Path, typer.Option(help="Where the eval configs are.")] = _CONFIGS,
    index: Annotated[Path, typer.Option(help="The record of the runs.")] = INDEX,
    gates: Annotated[Path, typer.Option(help="Where each config's gate goes.")] = GATES,
    doc: Annotated[Path, typer.Option(help="The document the tables go into.")] = DOC,
    rubrics: _Rubrics = RUBRICS,
    concurrency: _Concurrency = 4,
    max_cost_usd: Annotated[
        float, typer.Option(help="The spend cap of each run (not of all runs together).")
    ] = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
) -> None:
    """Run the pre-registered experiments on the test split and generate their tables.

    Answer-level variants are billed (an estimated $11 each, uncached) and each first
    calibrates its own confidence gate on the dev split; retrieval-level variants cost
    only their rewrites. A config that already has a run is skipped (--force reruns it),
    so an interrupted run resumes. The tables in the doc are regenerated at the end.
    """
    with _user_errors():
        planned = load_matrix(matrix)
        recorded = load_index(index)
        for variant in [] if doc_only else planned.runs():
            name = variant.config
            if (only and name not in only) or (name in recorded.runs and not force):
                continue
            typer.echo(f"{name}: {variant.level}", err=True)
            recorded.runs[name] = _experiment_run(
                ctx.obj, dataset, variant.level, configs / f"{name}.yaml", gates / f"{name}.yaml",
                Rubrics.load(rubrics), concurrency, max_cost_usd, cache, reports_dir,
            )  # fmt: skip
            save_index(recorded, index)
        write_doc(doc, render(planned, recorded, report_loader(reports_dir)))
    typer.echo(f"{len(recorded.runs)} configs have a run; tables written to {doc}")


def _experiment_run(
    data_dir: Path,
    dataset: Path,
    level: str,
    config: Path,
    gate_file: Path,
    rubrics: Rubrics,
    concurrency: int,
    max_cost_usd: float,
    cache: Path,
    reports_dir: Path,
) -> RunRecord:
    if level == "retrieval":
        command = f"lex-eval retrieval --config {config}"
        setup = EvalRun.start(
            data_dir, "retrieval", dataset, "test", config, concurrency, command=command
        )
        retrieved, _ = runner.retrieval_eval(
            setup, max_cost_usd=max_cost_usd, cache=cache, reports_dir=reports_dir,
            on_done=_progress,
        )  # fmt: skip
        return RunRecord(
            config=config.stem, level="retrieval", run_id=retrieved.run.run_id,
            command=command, finished_at=datetime.now(UTC),
        )  # fmt: skip
    gate_file.parent.mkdir(parents=True, exist_ok=True)
    calibrate_command = f"lex-eval calibrate --config {config} --write {gate_file}"
    calibrating = EvalRun.start(
        data_dir, "calibration", dataset, "dev", config, concurrency, command=calibrate_command
    )
    calibrated, _ = runner.calibration(
        calibrating, max_false_refusal=DEFAULT_MAX_FALSE_REFUSAL, write=gate_file,
        max_cost_usd=max_cost_usd, cache=cache, reports_dir=reports_dir, on_done=_progress,
    )  # fmt: skip
    command = f"lex-eval run --config {config} --gate {gate_file}"
    setup = EvalRun.start(data_dir, "eval", dataset, "test", config, concurrency, command=command)
    answered, _ = runner.answer_eval(
        setup, rubrics=rubrics, injection=True, max_cost_usd=max_cost_usd, cache=cache,
        reports_dir=reports_dir, gate=gate_file, on_done=_progress,
    )  # fmt: skip
    return RunRecord(
        config=config.stem, level="answers", run_id=answered.run.run_id, command=command,
        calibration_run_id=calibrated.run.run_id, calibration_command=calibrate_command,
        finished_at=datetime.now(UTC),
    )  # fmt: skip


@app.command("ci-subset")
def ci_subset(
    dataset: _Dataset = _DATASET,
    write: Annotated[bool, typer.Option(help=f"Write the subset to {SUBSET}.")] = False,
    out: Annotated[Path, typer.Option(help="Where --write writes it.")] = SUBSET,
    allow_unreviewed: Annotated[
        bool, typer.Option(help="Fill in with unreviewed items (the subset is then provisional).")
    ] = False,
) -> None:
    """Choose the 20 dev items of the CI regression gate, stratified by category."""
    with _user_errors():
        loaded = load_dataset(dataset)
        ids = select_subset(loaded, allow_unreviewed=allow_unreviewed)
        reviewed = all(loaded.item(i).review.status in REVIEWED for i in ids)
        text = subset_text(ids, dataset, dataset_sha256(dataset), reviewed)
        if write:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, "utf-8")
    typer.echo(f"{len(ids)} items written to {out}" if write else text.rstrip())


_SubsetFile = Annotated[Path, typer.Option(help="The CI subset.")]
_Baseline = Annotated[Path, typer.Option(help="The committed baseline.")]


def _subset_run(
    data_dir: Path,
    dataset: Path,
    subset: Path,
    config: Path,
    rubrics: Path,
    concurrency: int,
    max_cost_usd: float,
    cache: Path,
    reports_dir: Path,
    command: str | None = None,
) -> tuple[AnswerReport, Path]:
    """The answer eval of the CI subset (dev items; no synthetic injection runs)."""
    setup = EvalRun.start(
        data_dir, "ci", dataset, "dev", config, concurrency, subset=read_subset(subset),
        command=command,
    )  # fmt: skip
    return runner.answer_eval(
        setup, rubrics=Rubrics.load(rubrics), injection=False, max_cost_usd=max_cost_usd,
        cache=cache, reports_dir=reports_dir, on_done=_progress,
    )  # fmt: skip


@app.command()
def baseline(
    ctx: typer.Context,
    update: Annotated[bool, typer.Option(help="Run the subset and rewrite the baseline.")] = False,
    dataset: _Dataset = _DATASET,
    subset: _SubsetFile = SUBSET,
    config: _Config = _DEFAULT_CONFIG,
    out: _Baseline = BASELINE,
    rubrics: _Rubrics = RUBRICS,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
) -> None:
    """Show the CI gate's baseline, or with --update run the CI subset and rewrite it."""
    with _user_errors():
        if update:
            report, _ = _subset_run(
                ctx.obj, dataset, subset, config, rubrics, concurrency, max_cost_usd, cache,
                reports_dir,
            )  # fmt: skip
            save_snapshot(snapshot(report, file_sha256(subset)), out)
        snap = load_snapshot(out)
    typer.echo(
        f"baseline {snap.run_id} (git {snap.git_sha[:12]}, config {snap.config_name}): "
        + ", ".join(f"{m} {'-' if v is None else f'{v:.3f}'}" for m, v in snap.metrics.items())
    )


@app.command()
def gate(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    subset: _SubsetFile = SUBSET,
    config: _Config = _DEFAULT_CONFIG,
    baseline_file: Annotated[Path, typer.Option("--baseline", help="The baseline.")] = BASELINE,
    thresholds: Annotated[Path, typer.Option(help="The gate's thresholds.")] = THRESHOLDS,
    summary: Annotated[
        Path | None,
        typer.Option(envvar="GITHUB_STEP_SUMMARY", help="Append the comparison here."),
    ] = None,
    rubrics: _Rubrics = RUBRICS,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: _Reports = _REPORTS,
) -> None:
    """Run the CI subset and fail on a regression against the baseline.

    Fails when a metric drops (false refusals: rises) by more than its threshold, when
    any item fails or has a judge error, or when the baseline is stale.
    """
    with _user_errors():
        expected = load_snapshot(baseline_file)
        limits = load_thresholds(thresholds)
        report, directory = _subset_run(
            ctx.obj, dataset, subset, config, rubrics, concurrency, max_cost_usd, cache,
            reports_dir,
        )  # fmt: skip
        result = evaluate(snapshot(report, file_sha256(subset)), expected, limits)
        text = render_gate(result)
        (directory / "gate.md").write_text(text, "utf-8")
        if summary is not None:
            with summary.open("a", encoding="utf-8") as file:
                file.write(text)
    typer.echo(text.rstrip())
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def variance(
    ctx: typer.Context,
    runs: Annotated[int, typer.Option(min=2, help="Uncached runs of the subset.")] = 3,
    write: Annotated[bool, typer.Option(help="Write the thresholds to --thresholds.")] = False,
    dataset: _Dataset = _DATASET,
    subset: _SubsetFile = SUBSET,
    config: _Config = _DEFAULT_CONFIG,
    thresholds: Annotated[Path, typer.Option(help="The gate's thresholds.")] = THRESHOLDS,
    rubrics: _Rubrics = RUBRICS,
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    reports_dir: _Reports = _REPORTS,
) -> None:
    """Measure the run-to-run spread of the CI subset and set the gate's thresholds
    (billed: each run is uncached). Threshold per metric: max(2 sigma, one item)."""
    with _user_errors():
        digest = file_sha256(subset)
        snapshots = []
        for n in range(1, runs + 1):
            with tempfile.TemporaryDirectory(prefix="lex-variance-") as empty:
                report, _ = _subset_run(
                    ctx.obj, dataset, subset, config, rubrics, concurrency, max_cost_usd,
                    Path(empty) / "llm.sqlite", reports_dir,
                    command=f"{_command()} (run {n} of {runs}, empty LLM cache)",
                )  # fmt: skip
            snapshots.append(snapshot(report, digest))
        measured = spread(snapshots)
        directory = reports_dir / f"{snapshots[0].run_id}-variance"
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "variance.json").write_text(measured.model_dump_json(indent=2) + "\n")
        (directory / "variance.md").write_text(render_spread(measured))
        if write:
            save_thresholds(
                Thresholds(
                    max_change=measured.threshold,
                    calibrated_by=measured.runs,
                    calibrated_at=datetime.now(UTC).replace(microsecond=0),
                    subset_sha256=digest,
                    sigma=measured.sigma,
                ),
                thresholds,
            )
    typer.echo(
        render_spread(measured).rstrip()
        + f"\nreport: {directory / 'variance.md'}"
        + (f"\nthresholds written to {thresholds}" if write else "")
    )


def _threshold(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _progress(done: int, total: int) -> None:
    typer.echo(f"  {done}/{total} items", err=True)


def _command() -> str:
    return current_command()


@contextmanager
def _user_errors() -> Iterator[None]:
    """Report expected failures as one line on stderr and exit 1, without a traceback."""
    try:
        yield
    except (
        LLMError,
        ModelFileError,
        RetrievalError,
        ValidationError,
        ValueError,
        KeyError,
        OSError,
        yaml.YAMLError,
    ) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        typer.echo(f"error: {message}", err=True)
        for note in getattr(error, "__notes__", []):
            typer.echo(f"  {note}", err=True)
        raise typer.Exit(1) from error
