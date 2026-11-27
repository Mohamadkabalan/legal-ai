"""What every chunker produces, and lookups on a document's unit tree."""

import bisect
import hashlib
from dataclasses import dataclass

from lex.ingest.document import ParsedDocument, Unit

CONTENT_KINDS = {
    "article": "article",
    "recital": "recital",
    "annex": "annex",
    "guidance_section": "guidance",
    "guidance_paragraph": "guidance",
}
"""Units that content belongs to, and the kind chunks inside them report."""
CONTENT_VALUES = frozenset(CONTENT_KINDS.values())


@dataclass(frozen=True)
class ChunkDraft:
    key: str
    """Stable identity across ingests, e.g. ``structural-v1:gdpr/art-17/par-3#0``."""
    chunk_set: str
    primary_ref: str
    refs: tuple[str, ...]
    """Every unit the chunk covers, by the overlap rule (PLAN.md, section 8.3)."""
    unit_kind: str
    article_no: int | None
    path: str
    citation_label: str
    char_start: int
    char_end: int
    text: str
    """Exactly ``document.text[char_start:char_end]``; this is what gets cited."""
    context_prefix: str
    """Where the text sits (and any lead-in sentence); embedded with the text, not cited."""
    token_count: int
    """Tokens of ``embedding_input``, without the model's special tokens."""

    @property
    def embedding_input(self) -> str:
        return embedding_input(self.context_prefix, self.text)

    def content_hash(self, model_id: str) -> str:
        """Changes when anything that affects the stored embedding changes."""
        return hashlib.sha256(f"{model_id}\0{self.embedding_input}".encode()).hexdigest()


def embedding_input(context_prefix: str, text: str) -> str:
    return f"{context_prefix}\n\n{text}" if context_prefix else text


class UnitIndex:
    """Parent, child and position lookups over a document's units."""

    def __init__(self, doc: ParsedDocument) -> None:
        self.doc = doc
        self.by_ref = {unit.ref: unit for unit in doc.units}
        self._children: dict[str | None, list[Unit]] = {}
        for unit in doc.units:
            self._children.setdefault(unit.parent_ref, []).append(unit)
        # Units are in pre-order, which is also the order of their start offsets.
        self._starts = [unit.char_start for unit in doc.units]

    def roots(self) -> list[Unit]:
        return self._children.get(None, [])

    def children(self, unit: Unit) -> list[Unit]:
        return self._children.get(unit.ref, [])

    def parent(self, unit: Unit) -> Unit | None:
        return self.by_ref[unit.parent_ref] if unit.parent_ref else None

    def ancestry(self, unit: Unit) -> list[Unit]:
        """The unit and its ancestors, outermost first."""
        chain = [unit]
        while (parent := self.parent(chain[-1])) is not None:
            chain.append(parent)
        return chain[::-1]

    def content_kind(self, unit: Unit) -> str:
        """``article``, ``recital``, ``annex`` or ``guidance``: what the unit's content is."""
        return next(
            (CONTENT_KINDS[u.kind] for u in self.ancestry(unit) if u.kind in CONTENT_KINDS),
            unit.kind,
        )

    def deepest_containing(self, start: int, end: int) -> Unit | None:
        """The deepest unit whose span contains ``[start, end)``."""
        i = bisect.bisect_right(self._starts, start) - 1
        unit = self.doc.units[i] if i >= 0 else None
        while unit is not None and not (unit.char_start <= start and end <= unit.char_end):
            unit = self.parent(unit)
        return unit

    def covered_refs(self, start: int, end: int) -> tuple[str, ...]:
        """Refs of the units that ``[start, end)`` covers.

        A span covers a unit when it lies inside the unit, or when they overlap by at least
        ``min(200, half the unit)`` characters. A fixed-size window that spills a few words
        into the next article therefore does not count as covering it.
        """
        candidates: dict[int, Unit] = {}
        unit = self.deepest_containing(start, start + 1)
        while unit is not None:
            candidates[unit.ordinal] = unit
            unit = self.parent(unit)
        first = bisect.bisect_left(self._starts, start)
        last = bisect.bisect_left(self._starts, end)
        candidates.update((u.ordinal, u) for u in self.doc.units[first:last])
        covered = []
        for ordinal in sorted(candidates):
            unit = candidates[ordinal]
            inside = unit.char_start <= start and end <= unit.char_end
            overlap = min(end, unit.char_end) - max(start, unit.char_start)
            if inside or overlap >= min(200, (unit.char_end - unit.char_start) / 2):
                covered.append(unit.ref)
        return tuple(covered)
