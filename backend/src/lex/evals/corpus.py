"""The frozen corpus as the evals see it: every parsed unit, by ref, read from the snapshots.

Datasets are generated from and checked against exactly the corpus recorded in
``data/corpus-freeze.json``; loading refuses a corpus that differs from it.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from lex.ingest.document import ParsedDocument, Unit
from lex.ingest.freeze import current, read_freeze
from lex.ingest.snapshots import load_snapshot
from lex.ingest.sources import Source, load_sources, parse_source

ARTICLE_LEVEL_PREFIXES = ("art-", "annex-", "rec-", "para-")
"""Ref segments that name an article, an annex, a recital or a guidance paragraph: the level
article-level metrics truncate expected refs to (PLAN.md, section 8.4)."""


def article_level(ref: str) -> str:
    """``gdpr/art-17/par-3/pt-b`` -> ``gdpr/art-17``; refs above that level stay as they are.

    Guidance paragraphs are the article level of guidance; a guidance section (``sec-…``)
    is kept whole.
    """
    slug, *segments = ref.split("/")
    for i, segment in enumerate(segments):
        if segment.startswith(ARTICLE_LEVEL_PREFIXES):
            return "/".join([slug, *segments[: i + 1]])
    return ref


@dataclass(frozen=True)
class Corpus:
    sha256: str
    """The frozen corpus hash, as in ``data/corpus-freeze.json``."""
    sources: dict[str, Source]
    documents: dict[str, ParsedDocument]
    units: dict[str, Unit]
    """Every unit of every document, by ref."""

    def unit(self, ref: str) -> Unit:
        try:
            return self.units[ref]
        except KeyError:
            raise KeyError(f"no unit {ref!r} in the corpus") from None

    def document_of(self, ref: str) -> ParsedDocument:
        return self.documents[ref.split("/", 1)[0]]


def frozen_sha256(data_dir: Path) -> str:
    """The frozen corpus hash, after checking that the corpus still matches it."""
    freeze = read_freeze(data_dir)
    if current(data_dir, datetime.now(UTC)).sha256 != freeze.sha256:
        raise ValueError(
            f"the corpus differs from {data_dir}/corpus-freeze.json; evals use the frozen "
            "corpus (re-freeze with `lex freeze` only for a deliberate corpus change)"
        )
    return freeze.sha256


def load_corpus(data_dir: Path, slugs: list[str] | None = None) -> Corpus:
    """Parse the snapshots (all sources, or ``slugs``), after checking the corpus freeze."""
    sha256 = frozen_sha256(data_dir)
    sources = {s.slug: s for s in load_sources(data_dir / "sources.yaml")}
    documents = {
        slug: parse_source(source, load_snapshot(data_dir / "snapshots", slug))
        for slug, source in sources.items()
        if slugs is None or slug in slugs
    }
    units = {unit.ref: unit for doc in documents.values() for unit in doc.units}
    return Corpus(sha256, sources, documents, units)
