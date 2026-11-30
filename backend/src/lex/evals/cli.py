"""The ``lex-eval`` command line: build, check and review the golden dataset, and run evals.

Run it from the repo root (paths default to ``data/``, ``config/`` and ``evals/``).
"""

import asyncio
import getpass
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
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
from lex.core.settings import CliSettings, ModelSettings, Settings
from lex.db.engine import create_engine
from lex.embeddings.local import LocalEmbedder
from lex.evals import generate as gen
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
from lex.evals.answer_report import build_report as build_answer_report
from lex.evals.answer_report import load_report as load_answer_report
from lex.evals.answer_report import print_summary as print_answer_summary
from lex.evals.answer_report import write_report as write_answer_report
from lex.evals.answers import AnswerItem, Harness, InjectionRun, run_answers
from lex.evals.budget import RunBudget
from lex.evals.calibrate import (
    DEFAULT_MAX_FALSE_REFUSAL,
    CalibrationReport,
    GateSample,
    gate_config,
    gate_sample,
    operating_point,
    write_gate_config,
)
from lex.evals.calibrate import calibrate as calibrate_signal
from lex.evals.calibrate import render_markdown as render_calibration
from lex.evals.concurrency import map_bounded
from lex.evals.config import EvalConfig, load_eval_config
from lex.evals.corpus import Corpus, frozen_sha256, load_corpus
from lex.evals.dataset import (
    CATEGORIES,
    REVIEW_STATUSES,
    Dataset,
    GoldenItem,
    StatusCounts,
    check_dataset,
    dataset_sha256,
    load_dataset,
    save_dataset,
    status_counts,
)
from lex.evals.generation_report import build_report as build_generation_report
from lex.evals.generation_report import render_markdown as render_generation_markdown
from lex.evals.judges import RUBRICS, Judges, Rubrics
from lex.evals.report import RunInfo, build_report, git_state, make_run_id, print_summary
from lex.evals.report import write_report as write_retrieval_report
from lex.evals.retrieval import ItemResult, aggregate, run_retrieval
from lex.evals.review import review as run_review
from lex.evals.seeds import Seed, load_pairs, plan_seeds
from lex.generation.gate import Thresholds, load_gate_config
from lex.llm.cache import LLMCache
from lex.llm.client import LLMClient
from lex.llm.errors import LLMError
from lex.llm.factory import build_provider
from lex.llm.types import Message
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import plan_query
from lex.retrieval.rerank import LocalReranker
from lex.retrieval.retriever import RetrievalError, RetrievalResult, Retriever
from lex.retrieval.store import PostgresCorpus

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
        setup = _EvalRun.start(ctx.obj, "retrieval", dataset, split, config, concurrency, limit)

        async def run() -> tuple[list[ItemResult], dict[str, str]]:
            async with _search(setup, max_cost_usd, cache) as (search, models):
                results = await run_retrieval(
                    setup.items, search, concurrency=concurrency, on_done=_progress
                )
            return results, models

        results, models = asyncio.run(run())
        report = build_report(setup.info(models), len(setup.items), results, aggregate(results))
        directory = write_retrieval_report(report, reports_dir)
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
        setup = _EvalRun.start(ctx.obj, "calibration", dataset, "dev", config, concurrency, None)

        async def run() -> tuple[list[GateSample], dict[str, str]]:
            async with _search(setup, max_cost_usd, cache) as (search, models):

                async def sample(item: GoldenItem) -> GateSample:
                    history = [Message(role=t.role, content=t.content) for t in item.history]
                    return gate_sample(item, await search(item.question, history))

                samples = await map_bounded(
                    setup.items, sample, concurrency=concurrency, on_done=_progress
                )
            return samples, models

        samples, models = asyncio.run(run())
        report = CalibrationReport(
            run=setup.info(models),
            provisional=setup.provisional,
            max_false_refusal=max_false_refusal,
            uncalibrated=operating_point(samples, "rerank", None),
            rerank=calibrate_signal(samples, "rerank", max_false_refusal),
            vector=calibrate_signal(samples, "vector", max_false_refusal),
            samples=samples,
        )
        directory = reports_dir / report.run.run_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "calibration.json").write_text(report.model_dump_json(indent=2) + "\n")
        (directory / "calibration.md").write_text(render_calibration(report))
        if write is not None:
            settings = setup.settings
            write_gate_config(
                write,
                gate_config(
                    report,
                    reranker_model=setup.eval_config.reranker_model or settings.reranker_model,
                    embedding_model=settings.embedding_model,
                    chunk_set=setup.eval_config.retrieval.chunk_set,
                ),
            )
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


@app.command()
def run(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    split: _Split = "test",
    config: _Config = _DEFAULT_CONFIG,
    judge: _Judge = True,
    injection: Annotated[
        bool, typer.Option(help="Also run the 5 synthetic injection runs (poisoned sources).")
    ] = True,
    rubrics: Annotated[Path, typer.Option(help="The judges' rubrics.")] = RUBRICS,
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
        setup = _EvalRun.start(ctx.obj, "eval", dataset, split, config, concurrency, limit)
        loaded_rubrics = Rubrics.load(rubrics) if judge else None

        async def go() -> tuple[
            tuple[list[AnswerItem], list[InjectionRun]], dict[str, str], Decimal
        ]:
            async with _harness(setup, max_cost_usd, cache, loaded_rubrics) as (
                harness,
                models,
                budget,
            ):
                results = await run_answers(
                    setup.items,
                    harness,
                    concurrency=concurrency,
                    synthetic=injection,
                    on_done=_progress,
                )
            return results, models, budget.spent_usd

        (items, runs), models, spent = asyncio.run(go())
        report = build_answer_report(setup.info(models), items, runs, spent_usd=spent, judged=judge)
        directory = write_answer_report(report, reports_dir)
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


def _threshold(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _progress(done: int, total: int) -> None:
    typer.echo(f"  {done}/{total} items", err=True)


@dataclass(frozen=True)
class _EvalRun:
    """What every eval run starts from: its items, config and provenance."""

    created_at: datetime
    kind: str
    dataset: Path
    split: Literal["test", "dev", "all"]
    corpus_sha256: str
    items: list[GoldenItem]
    provisional: bool
    eval_config: EvalConfig
    settings: Settings
    concurrency: int

    @classmethod
    def start(
        cls,
        data_dir: Path,
        kind: str,
        dataset: Path,
        split: Literal["test", "dev", "all"],
        config: Path,
        concurrency: int,
        limit: int | None,
    ) -> "_EvalRun":
        loaded = load_dataset(dataset)
        corpus_sha256 = frozen_sha256(data_dir)
        if loaded.corpus_sha256 != corpus_sha256:
            raise ValueError(f"{dataset} was generated from another corpus; run lex-eval validate")
        items = loaded.select(None if split == "all" else split)[:limit]
        return cls(
            created_at=datetime.now(UTC).replace(microsecond=0),
            kind=kind,
            dataset=dataset,
            split=split,
            corpus_sha256=corpus_sha256,
            items=items,
            provisional=any(item.review.status == "unreviewed" for item in items),
            eval_config=load_eval_config(config),
            settings=Settings(),
            concurrency=concurrency,
        )

    def info(self, models: dict[str, str]) -> RunInfo:
        return RunInfo(
            run_id=make_run_id(self.created_at, self.kind, self.split, self.eval_config.name),
            created_at=self.created_at,
            command=_command(),
            git=git_state(Path.cwd()),
            dataset=str(self.dataset),
            dataset_sha256=dataset_sha256(self.dataset),
            corpus_sha256=self.corpus_sha256,
            split=self.split,
            config_name=self.eval_config.name,
            config=self.eval_config.model_dump(mode="json"),
            models=models,
            concurrency=self.concurrency,
        )


type _SearchFn = Callable[[str, Sequence[Message]], Awaitable[RetrievalResult]]


@asynccontextmanager
async def _search(
    setup: _EvalRun, max_cost_usd: float, cache: Path
) -> AsyncIterator[tuple[_SearchFn, dict[str, str]]]:
    """Query planning and retrieval as a live question gets them, with the eval config;
    and the models that run."""
    settings = setup.settings
    config = setup.eval_config.retrieval
    models_config = load_models_config(settings.models_config)
    embedding = models_config.embedding(settings.embedding_model)
    reranker_name = setup.eval_config.reranker_model or settings.reranker_model
    models = {
        "embedding": f"{embedding.fastembed_model}@{embedding.revision[:12]}",
        "reranker": reranker_name if config.rerank else "off",
        "rewrite": "off",
    }
    llm = None
    if config.rewrite:
        provider = build_provider(settings, models_config.llm)
        models["rewrite"] = provider.config.roles["rewrite"].model
        llm = LLMClient(
            provider, ledger=RunBudget(Decimal(str(max_cost_usd))), cache=LLMCache(cache)
        )
    embedder = LocalEmbedder(embedding, settings.model_cache_dir)
    reranker = (
        LocalReranker(models_config.reranker(reranker_name), settings.model_cache_dir)
        if config.rerank
        else None
    )
    engine = create_engine(settings.database_url.get_secret_value())
    retriever = Retriever(PostgresCorpus(engine, config), embedder, reranker, config)
    glossary = Glossary.load()

    async def search(question: str, history: Sequence[Message]) -> RetrievalResult:
        plan = await plan_query(question, history, config=config, llm=llm, glossary=glossary)
        return await retriever.retrieve(plan)

    try:
        yield search, models
    finally:
        await engine.dispose()
        if llm is not None:
            await llm.aclose()


@asynccontextmanager
async def _harness(
    setup: _EvalRun, max_cost_usd: float, cache: Path, rubrics: Rubrics | None
) -> AsyncIterator[tuple[Harness, dict[str, str], RunBudget]]:
    """The answer pipeline as the API runs it, with the eval config; the judges; the
    models that run; and the run's spend ledger."""
    settings = setup.settings
    config = setup.eval_config.retrieval
    models_config = load_models_config(settings.models_config)
    embedding = models_config.embedding(settings.embedding_model)
    reranker_name = setup.eval_config.reranker_model or settings.reranker_model
    provider = build_provider(settings, models_config.llm)
    roles = provider.config.roles
    gate = load_gate_config(settings.gate_config)
    thresholds = gate.thresholds_for(
        reranker_model=reranker_name,
        embedding_model=settings.embedding_model,
        chunk_set=config.chunk_set,
    )
    models = {
        "embedding": f"{embedding.fastembed_model}@{embedding.revision[:12]}",
        "reranker": reranker_name if config.rerank else "off",
        "rewrite": roles["rewrite"].model if config.rewrite else "off",
        "generate": roles["generate"].model,
        "judge": roles["judge"].model if rubrics is not None else "off",
        "gate": gate.calibrated_by
        if thresholds != Thresholds() and gate.calibrated_by
        else "uncalibrated",
    }
    budget = RunBudget(Decimal(str(max_cost_usd)))
    llm = LLMClient(provider, ledger=budget, cache=LLMCache(cache))
    reranker = (
        LocalReranker(models_config.reranker(reranker_name), settings.model_cache_dir)
        if config.rerank
        else None
    )
    engine = create_engine(settings.database_url.get_secret_value())
    retriever = Retriever(
        PostgresCorpus(engine, config),
        LocalEmbedder(embedding, settings.model_cache_dir),
        reranker,
        config,
    )
    harness = Harness(
        llm=llm,
        retriever=retriever,
        glossary=Glossary.load(),
        config=config,
        thresholds=thresholds,
        judges=Judges(llm, rubrics) if rubrics is not None else None,
    )
    try:
        yield harness, models, budget
    finally:
        await engine.dispose()
        await llm.aclose()


def _command() -> str:
    return " ".join(["lex-eval", *sys.argv[1:]])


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
