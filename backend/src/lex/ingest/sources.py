"""The source list (``data/sources.yaml``): which documents make up the corpus."""

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from lex.ingest.document import Correction, ParsedDocument
from lex.ingest.parsers.formex import parse_formex
from lex.ingest.parsers.pdf import PdfLayout, parse_pdf

CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/{celex}"

Regulation = Literal["ai-act", "gdpr"]
"""The law a document belongs to: the act itself, its recitals, or guidance on it."""


class Source(BaseModel):
    """One document of the corpus: a Formex act from Cellar, or a guidance PDF."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    kind: Literal["regulation", "recitals", "guidance"]
    """``regulation``: articles and annexes; ``recitals``: recitals only; ``guidance``: a PDF."""
    regulation: Regulation
    """Searches restricted to one regulation see only its documents."""
    format: Literal["formex", "pdf"]
    celex: str | None = Field(default=None, pattern=r"^[03]\d{4}[A-Z]\d{4}(-\d{8})?$")
    """Formex only. ``3…`` is an act as published, ``0…-YYYYMMDD`` a consolidated version."""
    url: HttpUrl | None = None
    """PDF only: where the file is downloaded from."""
    layout: PdfLayout | None = None
    """PDF only: what the parser needs to know about the document's layout."""
    title: str
    short_title: str
    """Used in citations, e.g. ``GDPR`` in ``Art. 17(3) GDPR``."""
    version_date: date
    """Consolidation date, OJ publication date, or adoption date for guidance."""
    official_url: HttpUrl
    """Where people read the document. Machines fetch ``source_url``."""
    corrections: tuple[Correction, ...] = ()
    """Official corrections that the source files do not include yet."""

    @model_validator(mode="after")
    def _fields_match_the_format(self) -> Self:
        formex = self.format == "formex"
        if formex and (self.celex is None or self.url or self.layout or self.kind == "guidance"):
            raise ValueError(
                "a formex source needs celex, no url or layout, and kind regulation or recitals"
            )
        if not formex and (
            self.celex or not self.url or not self.layout or self.kind != "guidance"
        ):
            raise ValueError("a pdf source needs url and layout, no celex, and kind guidance")
        return self

    @property
    def source_url(self) -> str:
        if self.format == "pdf":
            return str(self.url)
        return CELLAR_CELEX_URL.format(celex=self.celex)

    @property
    def pdf_name(self) -> str:
        """File name of a PDF source in its snapshot."""
        return f"{self.slug}.pdf"


class _SourceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[Source]

    @model_validator(mode="after")
    def _unique_slugs(self) -> Self:
        slugs = [source.slug for source in self.sources]
        if duplicates := sorted({slug for slug in slugs if slugs.count(slug) > 1}):
            raise ValueError(f"duplicate slugs: {', '.join(duplicates)}")
        return self


def load_sources(path: Path) -> list[Source]:
    return _SourceFile.model_validate(yaml.safe_load(path.read_text("utf-8"))).sources


def select_sources(sources: list[Source], slugs: list[str]) -> list[Source]:
    """Return the sources with these slugs, in the given order; all of them if none are given."""
    if not slugs:
        return sources
    by_slug = {source.slug: source for source in sources}
    if unknown := [slug for slug in slugs if slug not in by_slug]:
        raise KeyError(f"unknown source(s): {', '.join(unknown)}; known: {', '.join(by_slug)}")
    return [by_slug[slug] for slug in slugs]


def parse_source(source: Source, files: Mapping[str, bytes]) -> ParsedDocument:
    """Parse a source's files, applying its corrections."""
    if source.layout is not None:
        return parse_pdf(
            files[source.pdf_name],
            slug=source.slug,
            short_title=source.short_title,
            layout=source.layout,
            corrections=source.corrections,
        )
    if source.kind == "guidance":
        raise ValueError(f"{source.slug}: guidance must be a pdf source")
    return parse_formex(
        files,
        slug=source.slug,
        short_title=source.short_title,
        part=source.kind,
        corrections=source.corrections,
    )
