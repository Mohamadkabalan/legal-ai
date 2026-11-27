"""The source list (``data/sources.yaml``): which documents make up the corpus."""

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from lex.ingest.document import Correction, ParsedDocument
from lex.ingest.parsers.formex import FormexPart, parse_formex

CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/{celex}"


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    kind: FormexPart
    """``regulation`` takes the articles and annexes, ``recitals`` only the recitals."""
    format: Literal["formex"]
    celex: str = Field(pattern=r"^[03]\d{4}[A-Z]\d{4}(-\d{8})?$")
    """CELEX number. ``3…`` is an act as published, ``0…-YYYYMMDD`` a consolidated version."""
    title: str
    short_title: str
    """Used in citations, e.g. ``GDPR`` in ``Art. 17(3) GDPR``."""
    version_date: date
    official_url: HttpUrl
    """Where people read the document (EUR-Lex). Machines fetch ``source_url``."""
    corrections: tuple[Correction, ...] = ()
    """Official corrections that the source files do not include yet."""

    @property
    def source_url(self) -> str:
        return CELLAR_CELEX_URL.format(celex=self.celex)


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
    return parse_formex(
        files,
        slug=source.slug,
        short_title=source.short_title,
        part=source.kind,
        corrections=source.corrections,
    )
