"""Parse Formex 4 XML, the Publications Office's format for EU legal acts, into a document.

Two variants are handled:

- An act as published in the Official Journal: root ``ACT``, with the recitals in the
  preamble and each annex in its own file with root ``ANNEX``.
- A consolidated text: root ``CONS.ACT``, with the annexes inline as ``CONS.ANNEX``.
  Consolidated texts contain no recitals.

Parsing has two steps. The XML becomes a tree of nodes, then the tree is laid out as
text: one line per block (heading, run of sentences, list item, table row), joined by
newlines, recording each unit's span on the way. Any element the parser does not
recognise raises ``FormexError``, so a change in the format cannot silently drop text.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from lex.ingest.document import Correction, ParsedDocument, Unit, UnitKind

FormexPart = Literal["regulation", "recitals"]
"""Which part of an act to parse: the articles and annexes, or the recitals."""


class FormexError(ValueError):
    """The XML does not have the structure this parser expects."""


# Inline elements become part of the surrounding line. Footnotes are not part of the
# canonical text, and IE marks an intentionally empty table cell.
_INLINE = frozenset({"HT", "FT", "DATE", "REF.DOC.OJ", "REF.DOC", "LINK", "QUOT.START", "QUOT.END"})
_DROPPED = frozenset({"NOTE", "IE"})
_METADATA_ROOTS = frozenset({"DOC", "PUBLICATION"})

_ORDINALS = (
    *("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"),
    *("tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth"),
    *("seventeenth", "eighteenth", "nineteenth", "twentieth"),
)

_DIVISION_TITLE = re.compile(r"(CHAPTER|SECTION)\s+([IVXLC]+|\d+)", re.IGNORECASE)
_ARTICLE_TITLE = re.compile(r"Article\s+(\d+)([a-z]*)")
_PARAGRAPH_NUMBER = re.compile(r"(\d+[a-z]*)\.")
_RECITAL_NUMBER = re.compile(r"\((\d+)\)")
_ANNEX_TITLE = re.compile(r"ANNEX\s+([IVXLC]+)", re.IGNORECASE)
_ANNEX_PART_TITLE = re.compile(r"(Section|Part)\s+([A-Z0-9]+)\b\.?\s*(?:[\u2014\u2013-]\s*)?(.*)")
_ANNEX_PART_SEGMENT = {"Section": "sec", "Part": "part"}
_POINT_LABELS = (
    re.compile(r"\((?P<seg>\d+[a-z]*|[a-z]+)\)"),  # (a) (ba) (iii) (14a)
    re.compile(r"(?P<seg>\d+(?:\.\d+)*[a-z]*)\.?"),  # 1.  3.1.  1a
    re.compile(r"(?P<seg>[a-z])\."),  # a.
)


@dataclass(eq=False)
class _Node:
    kind: UnitKind | None
    """``None`` for a node that only shapes the layout, e.g. a list item in a recital."""
    lead: str = ""
    """Number printed at the start of the first line: ``1.``, ``(a)``, ``(26)``."""
    parts: list["str | _Node"] = field(default_factory=list)
    label: str = ""
    heading: str | None = None
    segment: str = ""
    """This node's step in the ref, e.g. ``par-3``."""
    article_no: int | None = None
    article_suffix: str = ""
    index: int = 0
    """1-based position of a subparagraph in its paragraph or article."""
    ref: str = ""
    parent_ref: str | None = None
    start: int = 0
    end: int = 0
    text: str = ""

    @property
    def article(self) -> str:
        return f"{self.article_no}{self.article_suffix}"


Part = str | _Node


def parse_formex(
    files: Mapping[str, bytes],
    *,
    slug: str,
    short_title: str,
    part: FormexPart,
    corrections: Sequence[Correction] = (),
) -> ParsedDocument:
    """Parse the Formex files of one act (as unpacked from Cellar) into a document."""
    acts: list[Element] = []
    annexes: list[Element] = []
    for name, data in sorted(files.items()):  # annex files are named in page order
        root = _parse_xml(name, data)
        if root.tag in ("ACT", "CONS.ACT"):
            acts.append(root)
        elif root.tag == "ANNEX":
            annexes.append(root)
        elif root.tag not in _METADATA_ROOTS:
            raise FormexError(f"{name}: unexpected root element <{root.tag}>")
    if len(acts) != 1:
        raise FormexError(f"expected exactly one ACT or CONS.ACT file, found {len(acts)}")
    [act] = acts

    if part == "recitals":
        nodes = _recitals(act)
    else:
        enacting_terms = act.find(".//ENACTING.TERMS")
        if enacting_terms is None:
            raise FormexError("no ENACTING.TERMS found")
        inline_annexes = list(act.iter("CONS.ANNEX"))
        if inline_annexes and annexes:
            raise FormexError("annexes found both inline and in separate files")
        nodes = [_enacting_child(child) for child in enacting_terms]
        nodes += [_annex(annex) for annex in inline_annexes or annexes]
    document = _Node(kind=None, parts=list(nodes))
    _assign_refs(document, slug=slug, parent_ref=None)
    for correction in corrections:
        _correct(document, correction)
    return _build(document, slug=slug, short_title=short_title)


def _parse_xml(name: str, data: bytes) -> Element:
    try:
        return fromstring(data, forbid_dtd=True)
    except (ParseError, DefusedXmlException) as error:
        raise FormexError(f"{name}: not acceptable XML: {error}") from error


def _required(elem: Element, path: str) -> Element:
    found = elem.find(path)
    if found is None:
        raise FormexError(f"<{elem.tag}> has no {path}")
    return found


def _check_children(elem: Element, allowed: set[str], what: str) -> None:
    if unexpected := {child.tag for child in elem} - allowed:
        raise FormexError(f"{what}: unexpected {sorted(unexpected)}")


# --- Inline content -----------------------------------------------------------------


def _clean(text: str) -> str:
    return " ".join(text.split())


def _inline(elem: Element) -> str:
    match elem.tag, elem.get("TYPE"):
        case "QUOT.START" | "QUOT.END", _:
            code = elem.get("CODE")
            if code is None:
                raise FormexError(f"<{elem.tag}> without CODE")
            return chr(int(code, 16))
        case "HT", "SUP":
            return "^" + _inline_content(elem)  # 10<sup>25</sup> -> 10^25
        case "FT", "NUMBER":
            digits = _inline_content(elem)
            return f"{int(digits):,}".replace(",", " ") if digits.isdigit() else digits
    return _inline_content(elem)


def _inline_content(elem: Element) -> str:
    pieces = [elem.text or ""]
    for child in elem:
        if child.tag in _INLINE:
            pieces.append(_inline(child))
        elif child.tag not in _DROPPED:
            raise FormexError(f"unexpected <{child.tag}> inside <{elem.tag}>")
        pieces.append(child.tail or "")
    return "".join(pieces)


# --- Blocks ---------------------------------------------------------------------------


def _blocks(elem: Element, *, units: bool) -> list[Part]:
    """Lay out mixed content: runs of inline content become lines, blocks become parts.

    ``units`` says whether numbered list items become point units. Inside recitals and
    quoted amending text they do not, because they are not cited on their own.
    """
    parts: list[Part] = []
    run = [elem.text or ""]

    def flush() -> None:
        if line := _clean("".join(run)):
            parts.append(line)
        run.clear()

    for child in elem:
        if child.tag in _INLINE:
            run.append(_inline(child))
        elif child.tag not in _DROPPED:
            flush()
            parts += _block(child, units=units)
        run.append(child.tail or "")
    flush()
    return parts


def _block(elem: Element, *, units: bool) -> list[Part]:
    match elem.tag:
        case "P":
            return _blocks(elem, units=units)
        case "QUOT.S":
            return _blocks(elem, units=False)
        case "LIST":
            _check_children(elem, {"ITEM"}, "LIST")
            return [part for item in elem for child in item for part in _block(child, units=units)]
        case "NP":
            return [_numbered(elem, units=units)]
        case "GR.SEQ":
            return [_annex_part(elem)]
        case "TBL":
            return _table(elem)
        case "ALINEA" | "PARAG" if not units:  # quoted amending text
            return [_quoted_paragraph(elem)] if elem.tag == "PARAG" else _blocks(elem, units=False)
    raise FormexError(f"unexpected block <{elem.tag}>")


def _plain_lines(elem: Element | None) -> list[str]:
    """The element's content as lines of plain text, with no units inside."""
    return (
        []
        if elem is None
        else [line for part in _blocks(elem, units=False) for line in _lines(part)]
    )


def _lines(part: Part) -> list[str]:
    if isinstance(part, str):
        return [part]
    lines = [line for child in part.parts for line in _lines(child)]
    if part.lead:
        return [f"{part.lead} {lines[0]}", *lines[1:]] if lines else [part.lead]
    return lines


def _numbered(np: Element, *, units: bool) -> _Node:
    """A numbered block in a list or annex: ``NO.P``, then ``TXT`` and any ``P``s."""
    _check_children(np, {"NO.P", "TXT", "P"}, "NP")
    lead = _clean(_inline_content(_required(np, "NO.P")))
    parts = [part for child in np if child.tag != "NO.P" for part in _blocks(child, units=units)]
    point = _point_label(lead) if units else None
    if point is None:
        return _Node(kind=None, lead=lead, parts=parts)
    label, segment = point
    return _Node(kind="point", lead=lead, parts=parts, label=label, segment=f"pt-{segment}")


def _point_label(lead: str) -> tuple[str, str] | None:
    """Return a point's label and ref segment, or ``None`` for bullets and dashes."""
    for pattern in _POINT_LABELS:
        if match := pattern.fullmatch(lead):
            return (lead if lead.startswith("(") else match["seg"]), match["seg"]
    return None


def _quoted_paragraph(parag: Element) -> _Node:
    lead = _clean(_inline_content(_required(parag, "NO.PARAG")))
    body = [part for alinea in parag.iterfind("ALINEA") for part in _blocks(alinea, units=False)]
    return _Node(kind=None, lead=lead, parts=body)


def _table(tbl: Element) -> list[Part]:
    _check_children(tbl, {"CORPUS"}, "TBL")
    rows: list[Part] = []
    for row in tbl.iterfind("CORPUS/ROW"):
        cells = (" ".join(_plain_lines(cell)) for cell in row.iterfind("CELL"))
        if line := " | ".join(cell for cell in cells if cell):
            rows.append(line)
    return rows


# --- Structure ----------------------------------------------------------------------


def _enacting_child(elem: Element) -> _Node:
    match elem.tag:
        case "DIVISION":
            return _division(elem)
        case "ARTICLE":
            return _article(elem)
    raise FormexError(f"unexpected <{elem.tag}> in ENACTING.TERMS")


def _division(div: Element) -> _Node:
    title = _required(div, "TITLE")
    title_lines = _plain_lines(_required(title, "TI"))
    match = _DIVISION_TITLE.fullmatch(title_lines[0]) if title_lines else None
    if match is None:
        raise FormexError(f"unrecognised division title {title_lines!r}")
    word, number = match[1].capitalize(), match[2]
    heading_lines = _plain_lines(title.find("STI"))
    node = _Node(
        kind="chapter" if word == "Chapter" else "section",
        label=f"{word} {number}",
        heading=" ".join(heading_lines) or None,
        segment=f"{'chap' if word == 'Chapter' else 'sec'}-{number.lower()}",
        parts=[*title_lines, *heading_lines],
    )
    node.parts += [_enacting_child(child) for child in div if child.tag != "TITLE"]
    return node


def _article(art: Element) -> _Node:
    title = " ".join(_plain_lines(_required(art, "TI.ART")))
    match = _ARTICLE_TITLE.fullmatch(title)
    if match is None:
        raise FormexError(f"unrecognised article title {title!r}")
    _check_children(art, {"TI.ART", "STI.ART", "PARAG", "ALINEA"}, title)
    heading = " ".join(_plain_lines(art.find("STI.ART")))
    node = _Node(
        kind="article",
        label=title,
        heading=heading or None,
        segment=f"art-{match[1]}{match[2]}",
        article_no=int(match[1]),
        article_suffix=match[2],
        parts=[title, heading] if heading else [title],
    )
    paragraphs, alineas = art.findall("PARAG"), art.findall("ALINEA")
    if paragraphs and alineas:
        raise FormexError(f"{title}: mixes numbered and unnumbered paragraphs")
    try:
        node.parts += [_paragraph(parag) for parag in paragraphs]
        node.parts += _body(alineas, noun="paragraph")  # an article without numbered paragraphs
    except FormexError as error:
        error.add_note(f"in {title}")
        raise
    return node


def _paragraph(parag: Element) -> _Node:
    number = _clean(_inline_content(_required(parag, "NO.PARAG")))
    match = _PARAGRAPH_NUMBER.fullmatch(number)
    if match is None:
        raise FormexError(f"unrecognised paragraph number {number!r}")
    _check_children(parag, {"NO.PARAG", "ALINEA"}, f"paragraph {number}")
    return _Node(
        kind="paragraph",
        lead=number,
        label=match[1],
        segment=f"par-{match[1]}",
        parts=_body(parag.findall("ALINEA"), noun="subparagraph"),
    )


def _body(alineas: list[Element], *, noun: str) -> list[Part]:
    """Lay out a single block of text in place; several blocks become subparagraph units.

    In an article without numbered paragraphs, the Official Journal calls these blocks
    paragraphs ("Article 113, third paragraph"). Inside a numbered paragraph they are
    subparagraphs ("Article 6(1), second subparagraph").
    """
    if len(alineas) == 1:
        return _blocks(alineas[0], units=True)
    if len(alineas) > len(_ORDINALS):
        raise FormexError(f"{len(alineas)} {noun}s; at most {len(_ORDINALS)} are supported")
    return [
        _Node(
            kind="subparagraph",
            label=f"{_ORDINALS[index - 1]} {noun}",
            segment=f"sub-{index}",
            index=index,
            parts=_blocks(alinea, units=True),
        )
        for index, alinea in enumerate(alineas, start=1)
    ]


def _recitals(act: Element) -> list[_Node]:
    group = act.find("PREAMBLE/GR.CONSID")
    if group is None:
        raise FormexError("no recitals (PREAMBLE/GR.CONSID); consolidated texts have none")
    _check_children(group, {"GR.CONSID.INIT", "CONSID"}, "GR.CONSID")
    return [_recital(consid) for consid in group.iterfind("CONSID")]


def _recital(consid: Element) -> _Node:
    _check_children(consid, {"NP"}, "CONSID")
    node = _numbered(_required(consid, "NP"), units=False)
    match = _RECITAL_NUMBER.fullmatch(node.lead)
    if match is None:
        raise FormexError(f"unrecognised recital number {node.lead!r}")
    node.kind, node.label, node.segment = "recital", f"Recital {match[1]}", f"rec-{match[1]}"
    return node


def _annex(annex: Element) -> _Node:
    title = _required(annex, "TITLE")
    title_lines = _plain_lines(_required(title, "TI"))
    match = _ANNEX_TITLE.fullmatch(title_lines[0]) if title_lines else None
    if match is None:
        raise FormexError(f"unrecognised annex title {title_lines!r}")
    number = match[1].upper()
    _check_children(annex, {"BIB.INSTANCE", "TITLE", "CONTENTS"}, f"Annex {number}")
    sti_lines = _plain_lines(title.find("STI"))
    node = _Node(
        kind="annex",
        label=f"Annex {number}",
        heading=" ".join(sti_lines or title_lines[1:]) or None,
        segment=f"annex-{number.lower()}",
        parts=[*title_lines, *sti_lines],
    )
    try:
        node.parts += _blocks(_required(annex, "CONTENTS"), units=True)
    except FormexError as error:
        error.add_note(f"in Annex {number}")
        raise
    return node


def _annex_part(seq: Element) -> _Node:
    """A titled group in an annex: ``Section A ...``, or a numbered heading ``1. Introduction``."""
    title = _required(seq, "TITLE")
    ti = _required(title, "TI")
    if (np := ti.find("NP")) is not None:
        node = _numbered(np, units=True)
        node.heading = " ".join(line for part in node.parts for line in _lines(part)) or None
    else:
        lines, sti_lines = _plain_lines(ti), _plain_lines(title.find("STI"))
        match = _ANNEX_PART_TITLE.fullmatch(lines[0]) if lines else None
        if match is None:
            raise FormexError(f"unrecognised annex section title {lines!r}")
        node = _Node(
            kind="annex_part",
            label=f"{match[1]} {match[2]}",
            heading=" ".join([match[3], *lines[1:], *sti_lines]).strip() or None,
            segment=f"{_ANNEX_PART_SEGMENT[match[1]]}-{match[2].lower()}",
            parts=[*lines, *sti_lines],
        )
    node.parts += [
        part for child in seq if child.tag != "TITLE" for part in _block(child, units=True)
    ]
    return node


# --- Layout and units ---------------------------------------------------------------


def _layout(node: _Node, start: int) -> str:
    """Render the node as text, recording its span and its descendants' from ``start``."""
    pieces: list[str] = []
    pos = start
    if node.lead:
        pieces.append(f"{node.lead} " if node.parts else node.lead)
        pos += len(pieces[-1])
    for i, part in enumerate(node.parts):
        if i:
            pieces.append("\n")
            pos += 1
        pieces.append(_layout(part, pos) if isinstance(part, _Node) else part)
        pos += len(pieces[-1])
    node.text = "".join(pieces)
    node.start, node.end = start, pos
    return node.text


def _walk(node: _Node) -> Iterator[_Node]:
    yield node
    for part in node.parts:
        if isinstance(part, _Node):
            yield from _walk(part)


def _assign_refs(node: _Node, *, slug: str, parent_ref: str | None) -> None:
    # Chapters, articles, recitals and annexes are numbered across the whole act, so their
    # refs start at the document. Everything else is numbered inside its parent unit.
    if node.kind is not None:
        rooted = node.kind in ("chapter", "article", "recital", "annex") or parent_ref is None
        node.ref = f"{slug}/{node.segment}" if rooted else f"{parent_ref}/{node.segment}"
        node.parent_ref, parent_ref = parent_ref, node.ref
    for part in node.parts:
        if isinstance(part, _Node):
            _assign_refs(part, slug=slug, parent_ref=parent_ref)


def _correct(root: _Node, correction: Correction) -> None:
    target = next((node for node in _walk(root) if node.ref == correction.ref), None)
    if target is None:
        raise FormexError(f"correction for {correction.ref}: no such unit")
    hits = [
        (node, i, part)
        for node in _walk(target)
        for i, part in enumerate(node.parts)
        if isinstance(part, str) and correction.old in part
    ]
    occurrences = sum(part.count(correction.old) for _, _, part in hits)
    if occurrences != 1:
        raise FormexError(
            f"correction for {correction.ref}: "
            f"the old text occurs {occurrences} times, expected once"
        )
    [(node, i, part)] = hits
    node.parts[i] = part.replace(correction.old, correction.new)


def _build(root: _Node, *, slug: str, short_title: str) -> ParsedDocument:
    text = _layout(root, 0)
    units: list[Unit] = []

    def visit(node: _Node, chain: list[_Node]) -> None:
        if node.kind is not None:
            chain = [*chain, node]
            if node.start == node.end:
                raise FormexError(f"{node.ref}: empty unit")
            article = next((n for n in chain if n.kind == "article"), None)
            units.append(
                Unit(
                    ref=node.ref,
                    parent_ref=node.parent_ref,
                    kind=node.kind,
                    label=node.label,
                    heading=node.heading,
                    path=" > ".join([short_title, *(_path_step(n) for n in chain)]),
                    citation_label=f"{_locator(chain)} {short_title}",
                    article_no=article.article_no if article else None,
                    article_suffix=(article.article_suffix or None) if article else None,
                    ordinal=len(units),
                    char_start=node.start,
                    char_end=node.end,
                    text=node.text,
                )
            )
        for part in node.parts:
            if isinstance(part, _Node):
                visit(part, chain)

    visit(root, [])
    return ParsedDocument(slug=slug, text=text, units=tuple(units))


def _path_step(node: _Node) -> str:
    match node.kind:
        case "article":
            return f"Art. {node.article}"
        case "paragraph":
            return f"para. {node.label}"
        case "subparagraph":
            return f"subpara. {node.index}"
        case "point":
            return f"point {node.label}"
    return node.label


def _locator(nodes: list[_Node]) -> str:
    """Build the citation of the last node: ``Art. 5(1)(h)(iii)``, ``Annex III, point 1(a)``.

    The first subparagraph is left out of point citations ("Art. 6(1)(f)"), as both
    regulations cite themselves ("point (f) of Article 6(1)"). Later subparagraphs are
    named: "Art. 43(1), third subparagraph, point (a)".
    """
    target = nodes[-1]
    anchor = next((i for i, n in enumerate(nodes) if n.kind in ("article", "annex")), None)
    if anchor is None:  # a chapter, section or recital
        return ", ".join(n.label for n in nodes)
    top = nodes[anchor]
    locator = f"Art. {top.article}" if top.kind == "article" else top.label
    named = top.kind == "annex"  # annex points always read "point 1(a)"
    points: list[str] = []
    for node in nodes[anchor + 1 :]:
        if node.kind == "paragraph":
            locator += f"({node.label})"
        elif node.kind == "annex_part" or (
            node.kind == "subparagraph" and (node is target or node.index > 1)
        ):
            locator += f", {node.label}"
            named = named or node.kind == "subparagraph"
        elif node.kind == "point":
            points.append(node.label)
    if points:
        locator += (", point " if named else "") + _join_points(points, bracket_first=not named)
    return locator


def _join_points(labels: list[str], *, bracket_first: bool) -> str:
    """Join nested point labels: ``1`` + ``(a)`` gives ``1(a)``; ``3`` + ``3.1`` gives ``3.1``."""
    joined, previous = "", ""
    for label in labels:
        if previous and label.startswith(f"{previous}.") and joined.endswith(previous):
            joined = joined[: -len(previous)] + label
        elif label.startswith("("):
            joined += label
        elif joined or bracket_first:
            joined += f"({label})"
        else:
            joined = label
        previous = label
    return joined
