"""The ``lex-eval`` command line: build, check and review the golden dataset, and run evals.

Run it from the repo root (paths default to ``data/``, ``config/`` and ``evals/``).
"""

import asyncio
import getpass
import shutil
import subprocess
import sys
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
from lex.core.settings import CliSettings, ModelSettings, Settings
from lex.db.engine import create_engine
from lex.embeddings.local import LocalEmbedder
from lex.evals import generate as gen
from lex.evals.budget import RunBudget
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
from lex.evals.report import RunInfo, build_report, git_state, make_run_id, print_summary
from lex.evals.report import write_report as write_retrieval_report
from lex.evals.retrieval import ItemResult, aggregate, run_retrieval
from lex.evals.review import review as run_review
from lex.evals.seeds import Seed, load_pairs, plan_seeds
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


@app.command()
def retrieval(
    ctx: typer.Context,
    dataset: _Dataset = _DATASET,
    split: Annotated[Literal["test", "dev", "all"], typer.Option(help="Items to run.")] = "test",
    config: Annotated[Path, typer.Option(help="Eval config.")] = Path("evals/configs/default.yaml"),
    concurrency: _Concurrency = 4,
    max_cost_usd: _MaxCost = 25.0,
    cache: _Cache = _CACHE,
    reports_dir: Annotated[Path, typer.Option(help="Where the run's report goes.")] = Path(
        "evals/reports"
    ),
    limit: Annotated[
        int | None, typer.Option(min=1, help="Only the first N items (for a quick check).")
    ] = None,
) -> None:
    """Score retrieval on the dataset: recall@5, recall@10 and MRR@10 with 95% CIs.

    Needs the database with the ingested corpus. Only the LLM rewrites are billed, and
    repeated runs take them from the cache.
    """
    data_dir: Path = ctx.obj
    created_at = datetime.now(UTC).replace(microsecond=0)
    with _user_errors():
        loaded = load_dataset(dataset)
        corpus_sha256 = frozen_sha256(data_dir)
        if loaded.corpus_sha256 != corpus_sha256:
            raise ValueError(f"{dataset} was generated from another corpus; run lex-eval validate")
        items = loaded.select(None if split == "all" else split)[:limit]
        eval_config = load_eval_config(config)
        settings = Settings()
        results, models = asyncio.run(
            _retrieve(settings, eval_config, items, concurrency, max_cost_usd, cache)
        )
        run = RunInfo(
            run_id=make_run_id(created_at, split, eval_config.name),
            created_at=created_at,
            command=_command(),
            git=git_state(Path.cwd()),
            dataset=str(dataset),
            dataset_sha256=dataset_sha256(dataset),
            corpus_sha256=corpus_sha256,
            split=split,
            config_name=eval_config.name,
            config=eval_config.model_dump(mode="json"),
            models=models,
            concurrency=concurrency,
        )
        report = build_report(run, len(items), results, aggregate(results))
        directory = write_retrieval_report(report, reports_dir)
    print_summary(report, directory, Console())


async def _retrieve(
    settings: Settings,
    eval_config: EvalConfig,
    items: list[GoldenItem],
    concurrency: int,
    max_cost_usd: float,
    cache: Path,
) -> tuple[list[ItemResult], dict[str, str]]:
    config = eval_config.retrieval
    models_config = load_models_config(settings.models_config)
    embedding = models_config.embedding(settings.embedding_model)
    reranker_name = eval_config.reranker_model or settings.reranker_model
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

    def progress(done: int, total: int) -> None:
        typer.echo(f"  {done}/{total} items", err=True)

    try:
        results = await run_retrieval(items, search, concurrency=concurrency, on_done=progress)
    finally:
        await engine.dispose()
        if llm is not None:
            await llm.aclose()
    return results, models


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
