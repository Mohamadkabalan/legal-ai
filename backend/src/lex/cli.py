"""The ``lex`` command line: corpus tools, and a check of the LLM connection."""

import asyncio
import os
import random
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, get_args

import typer
import yaml
from pydantic import BaseModel

from lex.core.logging import configure_logging
from lex.core.model_files import ModelFileError
from lex.core.models_config import ProviderName, load_models_config
from lex.core.settings import CliSettings, LLMSettings, Settings
from lex.db.engine import create_engine
from lex.embeddings.base import Embedder
from lex.embeddings.local import LocalEmbedder
from lex.generation.events import Delta, Done, Failure, Meta, Refusal, Reset, SourceRef, Sources
from lex.generation.gate import load_gate_config
from lex.generation.memory import PostgresConversationStore
from lex.generation.pipeline import AnswerPipeline
from lex.ingest.chunking import CHUNK_SETS
from lex.ingest.document import ParsedDocument, UnitKind
from lex.ingest.fetch import FetchError, FetchResult, SourceClient, fetch_sources, new_http_client
from lex.ingest.freeze import write_freeze
from lex.ingest.pipeline import IngestBusyError, IngestReport
from lex.ingest.pipeline import ingest as run_ingest
from lex.ingest.side_embeddings import EmbedReport, embed_chunk_set
from lex.ingest.snapshots import SnapshotError, load_snapshot
from lex.ingest.sources import (
    Regulation,
    Source,
    load_sources,
    parse_source,
    select_sources,
)
from lex.llm.client import LLMClient
from lex.llm.errors import LLMError
from lex.llm.factory import MissingAPIKeyError, build_provider
from lex.llm.types import Completion, LLMRequest, Message, TextDelta
from lex.llm.types import Done as StreamDone
from lex.retrieval.config import ChunkKind, Filters, RetrievalConfig, SearchMode
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import plan_query
from lex.retrieval.report import describe, latency_table
from lex.retrieval.rerank import LocalReranker
from lex.retrieval.retriever import RetrievalError, RetrievalResult, Retriever
from lex.retrieval.store import PostgresCorpus

app = typer.Typer(
    help="Lex corpus, retrieval, answer and LLM tools.", no_args_is_help=True, add_completion=False
)

_KIND_ORDER: tuple[UnitKind, ...] = (
    "chapter",
    "section",
    "article",
    "paragraph",
    "subparagraph",
    "point",
    "recital",
    "annex",
    "annex_part",
    "guidance_section",
    "guidance_paragraph",
)


class _Paths:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.sources = data_dir / "sources.yaml"
        self.snapshots = data_dir / "snapshots"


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
    ctx.obj = _Paths(data_dir)


@app.command()
def fetch(
    ctx: typer.Context,
    slugs: Annotated[
        list[str] | None, typer.Argument(help="Sources to fetch (default: all).")
    ] = None,
) -> None:
    """Download sources from Cellar into data/snapshots/ and report what changed."""
    paths: _Paths = ctx.obj
    with _user_errors():
        sources = select_sources(load_sources(paths.sources), slugs or [])
        results = asyncio.run(_fetch(sources, paths.snapshots))
    for result in results:
        typer.echo(
            f"{result.slug:36} {result.status:9} {result.files:3} files  sha256 {result.sha256}"
        )


async def _fetch(sources: list[Source], snapshots_dir: Path) -> list[FetchResult]:
    async with new_http_client() as http:
        return await fetch_sources(sources, snapshots_dir, SourceClient(http))


@app.command()
def ingest(
    ctx: typer.Context,
    slugs: Annotated[
        list[str] | None,
        typer.Argument(
            help="Sources to ingest (default: all; documents no longer listed are deleted)."
        ),
    ] = None,
    chunk_sets: Annotated[
        list[str] | None, typer.Option("--chunk-set", help="Chunk sets to build (default: all).")
    ] = None,
) -> None:
    """Load the snapshots into Postgres and embed every new or changed chunk."""
    paths: _Paths = ctx.obj
    with _user_errors():
        settings = Settings()
        sources = select_sources(load_sources(paths.sources), slugs or [])
        spec = load_models_config(settings.models_config).embedding(settings.embedding_model)
        embedder = LocalEmbedder(spec, settings.model_cache_dir)
        report = asyncio.run(
            _ingest(
                settings,
                sources,
                paths.snapshots,
                embedder,
                chunk_sets or list(CHUNK_SETS),
                not slugs,
            )
        )
    typer.echo(_ingest_table(report))


@app.command()
def embed(
    model: Annotated[
        str, typer.Option(help="An embedding model of config/models.yaml, e.g. bge-small-en-v1.5.")
    ],
    chunk_set: Annotated[str, typer.Option(help="The chunk set to embed.")] = "structural-v1",
) -> None:
    """Embed a chunk set with another model, for the embedding sweep (experiments).

    The vectors are stored beside the live ones, in chunk_embeddings; only new or changed
    chunks are embedded. Run lex ingest first.
    """
    with _user_errors():
        settings = Settings()
        if model == settings.embedding_model:
            raise ValueError(f"{model} is the live model: lex ingest already embeds with it")
        spec = load_models_config(settings.models_config).embedding(model)
        embedder = LocalEmbedder(spec, settings.model_cache_dir)
        report = asyncio.run(_embed(settings, model, embedder, chunk_set))
    typer.echo(
        f"{report.model} on {report.chunk_set}: {report.embedded} of {report.chunks} chunks "
        f"embedded in {report.seconds:.0f} s, the rest unchanged"
    )


async def _embed(settings: Settings, model: str, embedder: Embedder, chunk_set: str) -> EmbedReport:
    engine = create_engine(settings.database_url.get_secret_value())
    try:
        return await embed_chunk_set(engine, model, embedder, chunk_set)
    finally:
        await engine.dispose()


async def _ingest(
    settings: Settings,
    sources: list[Source],
    snapshots_dir: Path,
    embedder: Embedder,
    chunk_sets: list[str],
    prune: bool,
) -> IngestReport:
    engine = create_engine(settings.database_url.get_secret_value())
    try:
        return await run_ingest(
            engine, sources, snapshots_dir, embedder, chunk_sets=chunk_sets, prune=prune
        )
    finally:
        await engine.dispose()


def _ingest_table(report: IngestReport) -> str:
    header = (
        f"{'document':36} {'units':>6}  {'chunk set':14} {'chunks':>6} {'added':>6} "
        f"{'updated':>7} {'unchanged':>9} {'deleted':>7}"
    )
    lines = [header]
    for doc in report.documents:
        for i, (name, stats) in enumerate(doc.chunk_sets.items()):
            first = f"{doc.slug:36} {doc.units:6}" if i == 0 else " " * 43
            lines.append(
                f"{first}  {name:14} {stats.chunks:6} {stats.added:6} {stats.updated:7} "
                f"{stats.unchanged:9} {stats.deleted:7}"
            )
    embed_seconds = sum(doc.embed_seconds for doc in report.documents)
    lines.append(
        f"embedded={report.embedded} in {report.seconds:.1f} s "
        f"(embedding {embed_seconds:.1f} s), run {report.run_id}"
    )
    if report.deleted_documents:
        lines.append(
            f"deleted documents no longer in sources.yaml: {', '.join(report.deleted_documents)}"
        )
    return "\n".join(lines)


@app.command()
def parse(
    ctx: typer.Context,
    slug: Annotated[str, typer.Argument(help="Source to parse, e.g. gdpr.")],
    dump: Annotated[bool, typer.Option(help="Print the unit tree.")] = False,
    ref: Annotated[
        str | None, typer.Option(help="With --dump: only this unit and its text, e.g. gdpr/art-17.")
    ] = None,
    sample: Annotated[
        int, typer.Option(help="Print this many random units with their page, for spot checks.")
    ] = 0,
) -> None:
    """Parse a snapshot and print a summary, or the unit tree with --dump."""
    paths: _Paths = ctx.obj
    with _user_errors():
        [source] = select_sources(load_sources(paths.sources), [slug])
        files = load_snapshot(paths.snapshots, slug)
        doc = parse_source(source, files)
        if ref is not None:
            doc.unit(ref)  # raises KeyError for an unknown ref
    if dump:
        typer.echo(doc.outline(ref))
        if ref is not None:
            typer.echo(f"\n{doc.unit(ref).text}")
    elif sample:
        rng = random.Random(0)  # noqa: S311 - a reproducible sample for spot checks
        for unit in rng.sample(doc.units, min(sample, len(doc.units))):
            page = f"p. {unit.page}" if unit.page else "-"
            excerpt = " ".join(unit.text.split())[:160]
            typer.echo(f"{page:>7}  {unit.citation_label}\n         {excerpt}")
    else:
        typer.echo(_summary(source, doc))


@app.command()
def freeze(ctx: typer.Context) -> None:
    """Record the corpus hash in data/corpus-freeze.json; evals are built on this corpus."""
    paths: _Paths = ctx.obj
    with _user_errors():
        result = write_freeze(paths.data_dir, datetime.now(UTC).replace(microsecond=0))
    typer.echo(f"corpus sha256 {result.sha256} ({len(result.snapshots)} snapshots)")


class _Pong(BaseModel):
    word: str


_SMOKE_SYSTEM = "You check that an API connection works. Answer briefly."


@app.command("llm-smoke")
def llm_smoke(
    provider: Annotated[
        ProviderName | None, typer.Option(help="Provider to check (default: LEX_LLM_PROVIDER).")
    ] = None,
) -> None:
    """Make one structured and one streamed call with the configured models.

    Prints tokens, cost and latency. Real calls are billed; this costs about a cent.
    """
    with _user_errors():
        settings = LLMSettings() if provider is None else LLMSettings(llm_provider=provider)
        config = load_models_config(settings.models_config).llm
        llm = LLMClient(build_provider(settings, config))
        calls = asyncio.run(_smoke(llm))
    typer.echo(f"provider {llm.provider.name}")
    typer.echo(
        f"{'call':10} {'role':9} {'served by':18} {'input':>6} {'output':>6} "
        f"{'cost USD':>9} {'latency':>8} {'1st token':>9}  answer"
    )
    for call, role, completion, first_token in calls:
        usage = completion.usage
        first = f"{first_token:.1f} s" if first_token is not None else "-"
        answer = " ".join(completion.text.split())[:40]
        typer.echo(
            f"{call:10} {role:9} {completion.model:18} {usage.input_tokens:6} "
            f"{usage.output_tokens:6} {completion.cost_usd:9.6f} "
            f"{completion.latency_ms / 1000:6.1f} s {first:>9}  {answer}"
        )
    total = sum(completion.cost_usd for _, _, completion, _ in calls)
    typer.echo(f"total cost ${total:.6f}")


async def _smoke(llm: LLMClient) -> list[tuple[str, str, Completion, float | None]]:
    try:
        pong = await llm.structured(
            LLMRequest(
                role="rewrite",
                system=_SMOKE_SYSTEM,
                messages=(Message(role="user", content='Reply with the word "pong".'),),
                prompt_version="smoke-1",
            ),
            _Pong,
        )
        started = time.monotonic()
        first_token: float | None = None
        streamed: Completion | None = None
        async for event in llm.stream(
            LLMRequest(
                role="generate",
                system=_SMOKE_SYSTEM,
                messages=(Message(role="user", content="Count from 1 to 5, separated by commas."),),
                prompt_version="smoke-1",
            )
        ):
            if isinstance(event, TextDelta) and first_token is None:
                first_token = time.monotonic() - started
            elif isinstance(event, StreamDone):
                streamed = event.completion
    finally:
        await llm.aclose()
    if streamed is None:  # the client always ends a stream with Done or an error
        raise AssertionError("stream ended without a completion")
    return [
        ("structured", "rewrite", pong.completion, None),
        ("stream", "generate", streamed, first_token),
    ]


_DEFAULTS = RetrievalConfig()

_Rewrite = Annotated[
    bool, typer.Option(help="Rewrite the question with the LLM first (billed: about a cent).")
]
_Rerank = Annotated[bool, typer.Option(help="Rerank with the cross-encoder.")]
_Mode = Annotated[SearchMode, typer.Option(help="Which searches to run.")]
_ChunkSet = Annotated[str, typer.Option(help="Chunk set to search.")]


@app.command()
def search(
    question: Annotated[str, typer.Argument(help="The question, as a user would ask it.")],
    rewrite: _Rewrite = True,
    rerank: _Rerank = True,
    mode: _Mode = _DEFAULTS.mode,
    chunk_set: _ChunkSet = _DEFAULTS.chunk_set,
    regulation: Annotated[
        list[str] | None,
        typer.Option(help=f"Search only this regulation: {' or '.join(get_args(Regulation))}."),
    ] = None,
    kind: Annotated[
        list[str] | None,
        typer.Option(help=f"Search only this kind of text: {', '.join(get_args(ChunkKind))}."),
    ] = None,
    articles: Annotated[
        str | None, typer.Option(help="Search only articles in this range, e.g. 5-15.")
    ] = None,
    show: Annotated[int, typer.Option(help="Results to show.")] = _DEFAULTS.context_size,
) -> None:
    """Retrieve the sources for a question and show how each stage ranked them.

    Needs the database with an ingested corpus, and downloads the models on first use.
    """
    with _user_errors():
        config = RetrievalConfig(rewrite=rewrite, rerank=rerank, mode=mode, chunk_set=chunk_set)
        filters = Filters.model_validate(
            {
                "regulations": regulation or (),
                "kinds": kind or (),
                "article_range": _article_range(articles) if articles else None,
            }
        )
        [result] = asyncio.run(_retrieve(Settings(), config, [question], filters))
    typer.echo(describe(result, show))


@app.command("search-bench")
def search_bench(
    queries: Annotated[Path, typer.Argument(help="Questions, one per line; # starts a comment.")],
    rewrite: _Rewrite = True,
    rerank: _Rerank = True,
    mode: _Mode = _DEFAULTS.mode,
    chunk_set: _ChunkSet = _DEFAULTS.chunk_set,
    rerank_timeout: Annotated[
        float, typer.Option(help="Seconds before reranking gives up; raise it to time the model.")
    ] = _DEFAULTS.rerank_timeout_s,
    rerank_top: Annotated[
        int, typer.Option(help="Fused candidates reranked per sub-query.")
    ] = _DEFAULTS.rerank_top,
) -> None:
    """Retrieve for every question in a file, one at a time, and print stage latencies.

    A first, unmeasured search warms the models and the database up.
    """
    with _user_errors():
        lines = queries.read_text("utf-8").splitlines()
        questions = [q.strip() for q in lines if q.strip() and not q.lstrip().startswith("#")]
        if not questions:
            raise ValueError(f"{queries} has no questions")
        config = RetrievalConfig(
            rewrite=rewrite,
            rerank=rerank,
            mode=mode,
            chunk_set=chunk_set,
            rerank_timeout_s=rerank_timeout,
            rerank_top=rerank_top,
        )
        settings = Settings()
        load = os.getloadavg()[0]
        results = asyncio.run(_retrieve(settings, config, [questions[0], *questions], Filters()))
    rewriting = f"rewrite on ({settings.llm_provider})" if rewrite else "rewrite off"
    reranking = "rerank off"
    if rerank:
        reranking = (
            f"rerank top {rerank_top} with {settings.reranker_model} (timeout {rerank_timeout:g} s)"
        )
    typer.echo(
        f"{len(questions)} questions after 1 warm-up; {chunk_set}, {mode}, {rewriting}, "
        f"{reranking}\n{os.cpu_count()} CPUs, load average {load:.1f} at the start\n"
    )
    typer.echo(latency_table(results[1:]))


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question, as a user would ask it.")],
    conversation: Annotated[
        uuid.UUID | None,
        typer.Option(help="Continue this conversation (its ID is printed after each answer)."),
    ] = None,
    regulation: Annotated[
        list[str] | None,
        typer.Option(
            help=f"Answer from this regulation only: {' or '.join(get_args(Regulation))}."
        ),
    ] = None,
    rerank: _Rerank = True,
) -> None:
    """Answer a question with citations, streamed as it is written.

    Billed: one rewrite and one or two generation calls (a few cents with Claude Opus 5.5).
    Needs the database with an ingested corpus; the conversation is stored there.
    """
    with _user_errors():
        filters = Filters.model_validate({"regulations": regulation or ()})
        failed = asyncio.run(
            _ask(Settings(), RetrievalConfig(rerank=rerank), question, conversation, filters)
        )
    if failed:
        raise typer.Exit(1)


async def _ask(
    settings: Settings,
    config: RetrievalConfig,
    question: str,
    conversation_id: uuid.UUID | None,
    filters: Filters,
) -> bool:
    """Run the answer pipeline and print its events; True if it failed."""
    models = load_models_config(settings.models_config)
    llm = LLMClient(build_provider(settings, models.llm))
    embedder = LocalEmbedder(models.embedding(settings.embedding_model), settings.model_cache_dir)
    reranker = (
        LocalReranker(models.reranker(settings.reranker_model), settings.model_cache_dir)
        if config.rerank
        else None
    )
    thresholds = load_gate_config(settings.gate_config).thresholds_for(
        reranker_model=settings.reranker_model,
        embedding_model=settings.embedding_model,
        chunk_set=config.chunk_set,
    )
    engine = create_engine(settings.database_url.get_secret_value())
    pipeline = AnswerPipeline(
        llm=llm,
        retriever=Retriever(PostgresCorpus(engine, config), embedder, reranker, config),
        glossary=Glossary.load(),
        config=config,
        thresholds=thresholds,
        store=PostgresConversationStore(engine),
    )
    sources: dict[str, SourceRef] = {}
    conversation = conversation_id
    try:
        async for event in pipeline.answer(
            question, conversation_id=conversation_id, filters=filters
        ):
            match event:
                case Meta():
                    conversation = event.conversation_id
                    if event.degraded:
                        typer.echo(f"(degraded: {', '.join(event.degraded)})", err=True)
                case Sources():
                    sources = {s.handle: s for s in event.sources}
                case Delta():
                    typer.echo(event.text, nl=False)
                case Reset():
                    typer.echo("\n\n(no valid citations: the answer is regenerated)\n")
                case Refusal():
                    typer.echo(f"Not answered ({event.code}): {event.message}")
                    if event.nearest_sources:
                        typer.echo("\nClosest sources:")
                        typer.echo(_source_lines(event.nearest_sources))
                case Done():
                    if event.answer is not None:
                        cited = [sources[c.handle] for c in event.answer.citations]
                        typer.echo(f"\n\nSources:\n{_source_lines(cited)}")
                    typer.echo(f"\n{_usage_line(event)}", err=True)
                case Failure():
                    typer.echo(f"error: {event.code}: {event.message}", err=True)
                    return True
    finally:
        await engine.dispose()
        await llm.aclose()
    if conversation is not None:
        typer.echo(f'Continue with: lex ask --conversation {conversation} "..."', err=True)
    return False


def _source_lines(sources: Sequence[SourceRef]) -> str:
    return "\n".join(
        f"  [{s.handle}] {s.citation_label} ({s.document}, version of {s.version_date})\n"
        f"       {s.official_url}"
        for s in sources
    )


def _usage_line(done: Done) -> str:
    latency = done.latency_ms
    first = f", first text after {latency['ttft'] / 1000:.1f} s" if "ttft" in latency else ""
    model = f"{done.model}, " if done.model else ""
    return (
        f"{model}{done.usage.input_tokens} tokens in, {done.usage.output_tokens} out, "
        f"${done.cost_usd:.4f}, {latency['total'] / 1000:.1f} s{first}"
    )


def _article_range(text: str) -> tuple[int, int]:
    first, _, last = text.partition("-")
    try:
        return int(first), int(last or first)
    except ValueError:
        raise typer.BadParameter(f"{text!r} is not a range such as 5-15") from None


async def _retrieve(
    settings: Settings, config: RetrievalConfig, questions: list[str], filters: Filters
) -> list[RetrievalResult]:
    models = load_models_config(settings.models_config)
    llm = None
    if config.rewrite:
        try:
            llm = LLMClient(build_provider(settings, models.llm))
        except MissingAPIKeyError as error:
            error.add_note("or search without the rewrite: --no-rewrite")
            raise
    embedder = LocalEmbedder(models.embedding(settings.embedding_model), settings.model_cache_dir)
    reranker = (
        LocalReranker(models.reranker(settings.reranker_model), settings.model_cache_dir)
        if config.rerank
        else None
    )
    engine = create_engine(settings.database_url.get_secret_value())
    retriever = Retriever(PostgresCorpus(engine, config), embedder, reranker, config)
    glossary = Glossary.load()
    try:
        results = []
        for question in questions:
            plan = await plan_query(question, config=config, llm=llm, glossary=glossary)
            results.append(await retriever.retrieve(plan, filters))
        return results
    finally:
        await engine.dispose()
        if llm is not None:
            await llm.aclose()


def _summary(source: Source, doc: ParsedDocument) -> str:
    counts = Counter(unit.kind for unit in doc.units)
    lines = [
        f"{source.slug}: {source.short_title}, "
        f"{f'CELEX {source.celex}' if source.celex else source.source_url}, "
        f"version {source.version_date}",
        f"  {len(doc.text):,} characters, {len(doc.units):,} units",
    ]
    lines += [f"  {kind:13} {counts[kind]:5}" for kind in _KIND_ORDER if counts[kind]]
    return "\n".join(lines)


@contextmanager
def _user_errors() -> Iterator[None]:
    """Report expected failures as one line on stderr and exit 1, without a traceback."""
    try:
        yield
    except (
        FetchError,
        SnapshotError,
        IngestBusyError,
        ModelFileError,
        LLMError,
        RetrievalError,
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
