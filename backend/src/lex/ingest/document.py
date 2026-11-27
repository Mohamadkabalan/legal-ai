"""The parser's output: a document's canonical text and the tree of units inside it.

Every unit points into ``ParsedDocument.text`` by character offsets. Chunks, citations
and highlights all use these offsets later, so the invariants are checked whenever a
``ParsedDocument`` is built and an invalid parse cannot exist.
"""

from collections.abc import Iterator
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

UnitKind = Literal[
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
]


class Unit(BaseModel):
    """One addressable part of a document: an article, a paragraph, a point, a recital..."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: str
    """Stable address, e.g. ``gdpr/art-17/par-3/pt-b``. Unique within the corpus."""
    parent_ref: str | None
    kind: UnitKind
    label: str
    """How the unit is numbered: ``Article 17``, ``3``, ``(b)``, ``Recital 26``, ``Annex III``."""
    heading: str | None
    path: str
    """Readable location, e.g. ``GDPR > Chapter III > Section 3 > Art. 17 > para. 3``."""
    citation_label: str
    """How an answer cites the unit, e.g. ``Art. 17(3)(b) GDPR``."""
    article_no: int | None
    article_suffix: str | None
    ordinal: int
    """Position in document order (pre-order), starting at 0."""
    page: int | None = None
    """For PDF sources: the page the unit starts on, counted from 1."""
    char_start: int
    body_start: int
    """Where the text after the unit's own title and heading lines starts (``char_start``
    for units without a title). Chunks leave the title lines out of their text."""
    char_end: int
    text: str


class Correction(BaseModel):
    """An official correction (corrigendum) that the source files do not include yet.

    It replaces ``old`` with ``new`` in the text of the unit ``ref``. The old text must
    occur there exactly once, so a correction that no longer applies fails loudly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: str
    authority: str
    """Where the correction was published, e.g. ``Corrigendum, OJ L 127, 23.5.2018, p. 2``."""
    old: str
    new: str


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    text: str
    units: tuple[Unit, ...]

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        by_ref: dict[str, Unit] = {}
        for ordinal, unit in enumerate(self.units):
            where = f"{unit.ref}:"
            if unit.ref in by_ref:
                raise ValueError(f"{where} duplicate ref")
            if not unit.ref.startswith(f"{self.slug}/"):
                raise ValueError(f"{where} ref does not start with the document slug")
            if unit.ordinal != ordinal:
                raise ValueError(f"{where} ordinal {unit.ordinal}, expected {ordinal}")
            if not 0 <= unit.char_start < unit.char_end <= len(self.text):
                raise ValueError(f"{where} span [{unit.char_start}, {unit.char_end}) is invalid")
            if not unit.char_start <= unit.body_start <= unit.char_end:
                raise ValueError(f"{where} body_start {unit.body_start} is outside the span")
            if self.text[unit.char_start : unit.char_end] != unit.text:
                raise ValueError(f"{where} text does not match the document text at its span")
            if unit.parent_ref is not None:
                parent = by_ref.get(unit.parent_ref)
                if parent is None:
                    raise ValueError(f"{where} parent {unit.parent_ref} missing or later in order")
                if not parent.char_start <= unit.char_start < unit.char_end <= parent.char_end:
                    raise ValueError(f"{where} span is outside its parent {parent.ref}")
            by_ref[unit.ref] = unit
        return self

    def unit(self, ref: str) -> Unit:
        for unit in self.units:
            if unit.ref == ref:
                return unit
        raise KeyError(f"no unit {ref!r} in {self.slug}")

    def subtree(self, ref: str) -> Iterator[Unit]:
        """Yield the unit with this ref and all its descendants, in document order."""
        root = self.unit(ref)
        inside = {root.ref}
        yield root
        # Units are in pre-order, so the descendants directly follow the root.
        for unit in self.units[root.ordinal + 1 :]:
            if unit.parent_ref not in inside:
                return
            inside.add(unit.ref)
            yield unit

    def outline(self, ref: str | None = None) -> str:
        """One line per unit (all of them, or the subtree at ``ref``), indented by depth."""
        depth: dict[str, int] = {}
        lines = []
        for unit in self.subtree(ref) if ref else self.units:
            level = depth[unit.parent_ref] + 1 if unit.parent_ref in depth else 0
            depth[unit.ref] = level
            heading = f"  — {unit.heading}" if unit.heading else ""
            lines.append(f"{'  ' * level}{unit.ref}  [{unit.kind}]  {unit.citation_label}{heading}")
        return "\n".join(lines)
