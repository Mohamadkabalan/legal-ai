"""The tree a parser builds, and how it becomes a ``ParsedDocument``.

A parser turns its source into nodes: units (articles, paragraphs, sections...) holding
lines of text and child nodes. ``build_document`` assigns refs, applies corrections, lays
the tree out as text (one line per block, joined by newlines) and records every unit's
span. Parsers differ only in how they read their format and how units are cited.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

from lex.ingest.document import Correction, ParsedDocument, Unit, UnitKind


class ParseError(ValueError):
    """The source does not have the structure its parser expects."""


@dataclass(eq=False)
class Node:
    kind: UnitKind | None
    """``None`` for a node that only shapes the layout, e.g. a list item in a recital."""
    lead: str = ""
    """Number printed at the start of the first line: ``1.``, ``(a)``, ``(26)``."""
    parts: list["str | Node"] = field(default_factory=list)
    label: str = ""
    heading: str | None = None
    segment: str = ""
    """This node's step in the ref, e.g. ``par-3``."""
    title_parts: int = 0
    """How many leading parts are the node's own title and heading lines."""
    page: int | None = None
    """For PDF sources: the page the unit starts on."""
    article_no: int | None = None
    article_suffix: str = ""
    index: int = 0
    """1-based position of a subparagraph in its paragraph or article."""
    ref: str = ""
    parent_ref: str | None = None
    start: int = 0
    body_start: int = 0
    end: int = 0
    text: str = ""

    @property
    def article(self) -> str:
        return f"{self.article_no}{self.article_suffix}"


Part = str | Node
Cite = Callable[[list[Node], str], str]
"""Citation label of the last node of a chain of units, given the document's short title."""

# Numbered across the whole document, so their refs start at the document. Every other
# unit is numbered inside its parent.
ROOTED_KINDS = frozenset(
    {"chapter", "article", "recital", "annex", "guidance_section", "guidance_paragraph"}
)


def build_document(
    root: Node,
    *,
    slug: str,
    short_title: str,
    cite: Cite,
    path_step: Callable[[Node], str],
    corrections: Sequence[Correction] = (),
) -> ParsedDocument:
    _assign_refs(root, slug=slug, parent_ref=None)
    for correction in corrections:
        _correct(root, correction)
    text = _layout(root, 0)
    units: list[Unit] = []

    def visit(node: Node, chain: list[Node]) -> None:
        if node.kind is not None:
            chain = [*chain, node]
            if node.start == node.end:
                raise ParseError(f"{node.ref}: empty unit")
            article = next((n for n in chain if n.kind == "article"), None)
            units.append(
                Unit(
                    ref=node.ref,
                    parent_ref=node.parent_ref,
                    kind=node.kind,
                    label=node.label,
                    heading=node.heading,
                    path=" > ".join([short_title, *(path_step(n) for n in chain)]),
                    citation_label=cite(chain, short_title),
                    article_no=article.article_no if article else None,
                    article_suffix=(article.article_suffix or None) if article else None,
                    ordinal=len(units),
                    page=node.page,
                    char_start=node.start,
                    body_start=node.body_start,
                    char_end=node.end,
                    text=node.text,
                )
            )
        for part in node.parts:
            if isinstance(part, Node):
                visit(part, chain)

    visit(root, [])
    return ParsedDocument(slug=slug, text=text, units=tuple(units))


def walk(node: Node) -> Iterator[Node]:
    yield node
    for part in node.parts:
        if isinstance(part, Node):
            yield from walk(part)


def _assign_refs(node: Node, *, slug: str, parent_ref: str | None) -> None:
    if node.kind is not None:
        rooted = node.kind in ROOTED_KINDS or parent_ref is None
        node.ref = f"{slug}/{node.segment}" if rooted else f"{parent_ref}/{node.segment}"
        node.parent_ref, parent_ref = parent_ref, node.ref
    for part in node.parts:
        if isinstance(part, Node):
            _assign_refs(part, slug=slug, parent_ref=parent_ref)


def _correct(root: Node, correction: Correction) -> None:
    target = next((node for node in walk(root) if node.ref == correction.ref), None)
    if target is None:
        raise ParseError(f"correction for {correction.ref}: no such unit")
    hits = [
        (node, i, part)
        for node in walk(target)
        for i, part in enumerate(node.parts)
        if isinstance(part, str) and correction.old in part
    ]
    occurrences = sum(part.count(correction.old) for _, _, part in hits)
    if occurrences != 1:
        raise ParseError(
            f"correction for {correction.ref}: "
            f"the old text occurs {occurrences} times, expected once"
        )
    [(node, i, part)] = hits
    node.parts[i] = part.replace(correction.old, correction.new)


def _layout(node: Node, start: int) -> str:
    """Render the node as text, recording its span and its descendants' from ``start``.

    The body starts after the node's own title lines, or at its start if it has none.
    """
    pieces: list[str] = []
    pos = start
    body_start = start if node.title_parts == 0 else None
    if node.lead:
        pieces.append(f"{node.lead} " if node.parts else node.lead)
        pos += len(pieces[-1])
    for i, part in enumerate(node.parts):
        if i:
            pieces.append("\n")
            pos += 1
        if i == node.title_parts and body_start is None:
            body_start = pos
        pieces.append(_layout(part, pos) if isinstance(part, Node) else part)
        pos += len(pieces[-1])
    node.text = "".join(pieces)
    node.start, node.body_start, node.end = start, pos if body_start is None else body_start, pos
    return node.text
