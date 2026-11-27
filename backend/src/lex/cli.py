"""The ``lex`` command line: corpus tools that need no database."""

import asyncio
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
import yaml

from lex.core.logging import configure_logging
from lex.core.settings import CliSettings
from lex.ingest.document import ParsedDocument, UnitKind
from lex.ingest.fetch import CellarClient, FetchError, FetchResult, fetch_sources, new_http_client
from lex.ingest.snapshots import SnapshotError, load_snapshot
from lex.ingest.sources import Source, load_sources, parse_source, select_sources

app = typer.Typer(help="Lex corpus tools.", no_args_is_help=True, add_completion=False)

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
)


class _Paths:
    def __init__(self, data_dir: Path) -> None:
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
            f"{result.slug:22} {result.status:9} {result.files:3} files  sha256 {result.sha256}"
        )


async def _fetch(sources: list[Source], snapshots_dir: Path) -> list[FetchResult]:
    async with new_http_client() as http:
        return await fetch_sources(sources, snapshots_dir, CellarClient(http))


@app.command()
def parse(
    ctx: typer.Context,
    slug: Annotated[str, typer.Argument(help="Source to parse, e.g. gdpr.")],
    dump: Annotated[bool, typer.Option(help="Print the unit tree.")] = False,
    ref: Annotated[
        str | None, typer.Option(help="With --dump: only this unit and its text, e.g. gdpr/art-17.")
    ] = None,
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
    else:
        typer.echo(_summary(source, doc))


def _summary(source: Source, doc: ParsedDocument) -> str:
    counts = Counter(unit.kind for unit in doc.units)
    lines = [
        f"{source.slug}: {source.short_title}, CELEX {source.celex}, version {source.version_date}",
        f"  {len(doc.text):,} characters, {len(doc.units):,} units",
    ]
    lines += [f"  {kind:13} {counts[kind]:5}" for kind in _KIND_ORDER if counts[kind]]
    return "\n".join(lines)


@contextmanager
def _user_errors() -> Iterator[None]:
    """Report expected failures as one line on stderr and exit 1, without a traceback."""
    try:
        yield
    except (FetchError, SnapshotError, ValueError, KeyError, OSError, yaml.YAMLError) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        typer.echo(f"error: {message}", err=True)
        for note in getattr(error, "__notes__", []):
            typer.echo(f"  {note}", err=True)
        raise typer.Exit(1) from error
