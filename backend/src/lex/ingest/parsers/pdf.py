"""Parse guidance PDFs (EDPB and Commission documents) into a document.

A PDF has no structure markup, so the parser reconstructs it from the layout:

- Characters are read with PDFium and grouped into lines by position.
- Footnotes are dropped: lines in smaller type below a page's last line of body text.
  Raised footnote markers in the text are dropped too, except a raised number after "10"
  (``10^25 FLOP``): that is a power of ten, unless it is the next footnote number.
- Lines repeated in the top or bottom margin of several pages (page numbers,
  "Adopted 5") are dropped.
- A numbered paragraph starts at a line that begins with the next paragraph number in
  the document's style (``12.``, ``12`` or ``(12)``), set out left of the text column.
- A section starts at a line in a heading font numbered like ``2.1``, ``II.`` or
  ``A.2.1.``, if that number can follow the previous heading; or at a heading the
  layout lists ("Executive summary").

What cannot be inferred reliably (pages, numbering style, blocks to leave out) is set
per document in ``PdfLayout``, and parsing fails unless it finds exactly the expected
number of paragraphs.
"""

import ctypes
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pydantic import BaseModel, ConfigDict, Field

from lex.ingest.document import Correction, ParsedDocument
from lex.ingest.parsers.tree import Node, ParseError, Part, build_document

ParagraphStyle = Literal["dot", "bare", "parens"]

_PARAGRAPH = {
    "dot": re.compile(r"(?P<lead>(?P<n>\d+)\.)\s+(?=\S)"),
    "bare": re.compile(r"(?P<lead>(?P<n>\d+))\s+(?=\S)"),
    "parens": re.compile(r"(?P<lead>\((?P<n>\d+)\))\s+(?=\S)"),
}
_HEADING = re.compile(r"(?P<num>[IVX]+\.|[A-Z](?:\.\d+)+\.?|\d+(?:\.\d+)*\.?)\s+(?P<title>\S.*)")
_LIST_ITEM = re.compile(  # bullets and dashes, (a), a), (iv), 1)
    r"(?:[\u2022\u25aa\u25e6\u2012\u2013\u2014-]|\(?[a-z]{1,3}\)|\(?[ivx]{1,5}\)|\d{1,2}\))\s"
)
_POWER_BASE = re.compile(r"(?<![\d.,])10$")
_MARKERS = re.compile(r"[\d,\s]+")
_FOOTNOTE_START = re.compile(r"\d+\s?[A-Za-z\u2018\u201c]")  # "1References", "4 For", not "5(1)(a)"
_ROMAN = {"I": 1, "V": 5, "X": 10}
_MARGIN_TOP = 65.0
_MARGIN_BOTTOM = 85.0


class PdfError(ParseError):
    """The PDF does not have the layout its ``PdfLayout`` describes."""


class PdfLayout(BaseModel):
    """What the parser needs to know about one document's layout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pages: str = Field(pattern=r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
    """Pages with the text, counted from 1, e.g. ``2-4,6-35``: no cover or contents."""
    paragraphs: ParagraphStyle
    """How paragraphs are numbered: ``12.`` (dot), ``12`` (bare) or ``(12)`` (parens)."""
    paragraph_count: int
    """The last paragraph number; parsing must find exactly paragraphs 1 to this."""
    headings: tuple[str, ...] = ()
    """Unnumbered headings that start a section, e.g. ``Executive summary``."""
    omit: tuple[str, ...] = ()
    """Blocks to leave out: from a line starting with this text to the next heading."""
    stop_at: str | None = None
    """The text ends before the line starting with this, e.g. the signature block."""

    def page_numbers(self) -> list[int]:
        numbers: list[int] = []
        for part in self.pages.split(","):
            first, _, last = part.partition("-")
            numbers += range(int(first), int(last or first) + 1)
        return numbers


def parse_pdf(
    data: bytes,
    *,
    slug: str,
    short_title: str,
    layout: PdfLayout,
    corrections: Sequence[Correction] = (),
) -> ParsedDocument:
    lines, body_size = _extract(data, layout)
    builder = _Builder(layout, body_size, _text_column(lines, body_size))
    for line in lines:
        builder.add(line)
    builder.close_text()
    if builder.paragraphs != layout.paragraph_count:
        raise PdfError(
            f"{slug}: found paragraphs 1 to {builder.paragraphs}, "
            f"the layout expects {layout.paragraph_count}"
        )
    return build_document(
        builder.root,
        slug=slug,
        short_title=short_title,
        cite=_cite,
        path_step=_path_step,
        corrections=corrections,
    )


# --- Reading lines ------------------------------------------------------------------


@dataclass
class _Char:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    weight: int
    space_before: bool
    generated_space: bool = False
    """The space before was inferred by PDFium rather than present in the PDF."""


@dataclass
class _Line:
    page: int
    chars: list[_Char]
    text: str = ""

    @property
    def top(self) -> float:
        return self.chars[0].top

    @property
    def x0(self) -> float:
        return self.chars[0].x0

    @property
    def size(self) -> float:
        return Counter(c.size for c in self.chars).most_common(1)[0][0]

    @property
    def heading_font(self) -> bool:
        """Bold or light, as headings are set; regular body text is neither."""
        weights = [c.weight for c in self.chars]
        return sum(w >= 600 or 0 < w <= 350 for w in weights) >= 0.8 * len(weights)


def _extract(data: bytes, layout: PdfLayout) -> tuple[list[_Line], float]:
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise PdfError(f"not a readable PDF: {error}") from error
    try:
        pages = layout.page_numbers()
        if pages[-1] > len(pdf):
            raise PdfError(f"layout names page {pages[-1]}, the PDF has {len(pdf)}")
        raw_lines: list[_Line] = []
        heights: dict[int, float] = {}
        for number in pages:
            page = pdf[number - 1]
            heights[number] = page.get_height()
            textpage = page.get_textpage()
            raw_lines += _group(number, _read_chars(textpage, heights[number]))
            textpage.close()
            page.close()
    finally:
        pdf.close()
    sizes = Counter(round(c.size * 2) / 2 for line in raw_lines for c in line.chars)
    body_size = sizes.most_common(1)[0][0]
    footnotes = _Footnotes()
    lines = []
    content = _drop_running_lines(raw_lines, heights)
    for line in _drop_footnotes(content, body_size, heights):
        line.text = _render(line, body_size, footnotes)
        if line.text:
            lines.append(line)
    return lines, body_size


def _drop_footnotes(lines: list[_Line], body_size: float, heights: dict[int, float]) -> list[_Line]:
    """Drop footnotes: lines in smaller type below a page's last line of body text, from the
    first that starts with a footnote number, and any in the footnotes' own type size.

    Size alone is not enough: tables are also set in smaller type, sometimes at the foot
    of a page, but their rows neither start with a number nor share the footnote size.
    """

    def small(line: _Line) -> bool:
        return line.size < body_size - 0.5

    lowest_body: dict[int, float] = {}
    for line in lines:
        in_margin = line.top > heights[line.page] - _MARGIN_BOTTOM
        if not small(line) and not in_margin:
            lowest_body[line.page] = max(lowest_body.get(line.page, 0.0), line.top)

    def below_body(line: _Line) -> bool:
        return small(line) and line.top > lowest_body.get(line.page, 0.0)

    footnotes_from: dict[int, float] = {}
    sizes: Counter[float] = Counter()
    for line in lines:
        if below_body(line) and _FOOTNOTE_START.match(_raw_text(line)):
            footnotes_from[line.page] = min(footnotes_from.get(line.page, line.top), line.top)
            sizes[line.size] += 1
    # A footnote continued from the previous page starts without a number, in the same type.
    footnote_size = sizes.most_common(1)[0][0] if sizes else None

    def footnote(line: _Line) -> bool:
        return below_body(line) and (
            line.size == footnote_size or line.top >= footnotes_from.get(line.page, float("inf"))
        )

    return [line for line in lines if not footnote(line)]


def _read_chars(textpage: pdfium.PdfTextPage, height: float) -> list[_Char]:
    chars: list[_Char] = []
    space = generated = False
    matrix = pdfium_c.FS_MATRIX()
    count = textpage.count_chars()
    k = 0
    while k < count:
        code = pdfium_c.FPDFText_GetUnicode(textpage.raw, k)
        index, k = k, k + 1
        if 0xD800 <= code < 0xDC00 and k < count:  # a character outside the BMP
            low = pdfium_c.FPDFText_GetUnicode(textpage.raw, k)
            code, k = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00), k + 1
        text = chr(code) if code else " "
        left, bottom, right, top = textpage.get_charbox(index)
        if text.isspace() or right <= left:
            space = True
            generated = generated or bool(pdfium_c.FPDFText_IsGenerated(textpage.raw, index))
            continue
        chars.append(
            _Char(
                text=text,
                x0=left,
                x1=right,
                top=height - top,
                bottom=height - bottom,
                size=_font_size(textpage, index, matrix),
                weight=pdfium_c.FPDFText_GetFontWeight(textpage.raw, index),
                space_before=space,
                generated_space=space and generated,
            )
        )
        space = generated = False
    return chars


def _font_size(textpage: pdfium.PdfTextPage, index: int, matrix: pdfium_c.FS_MATRIX) -> float:
    """The size the character is drawn at, in points.

    Many PDFs set a nominal font size of 1 and scale it with the text matrix, so the
    nominal size alone says nothing.
    """
    size = float(pdfium_c.FPDFText_GetFontSize(textpage.raw, index))
    if pdfium_c.FPDFText_GetMatrix(textpage.raw, index, ctypes.byref(matrix)):
        size *= (matrix.c**2 + matrix.d**2) ** 0.5
    return round(size, 1)


def _group(page: int, chars: list[_Char]) -> list[_Line]:
    """Group characters into lines: a line continues to the right at the same height.

    PDFium starts a new text line at every raised footnote marker; grouping by position
    keeps a marker on the line it belongs to. Word spaces are PDFium's: it reads them from
    the font metrics, and its line breaks inside a row count as spaces too.
    """
    lines: list[_Line] = []
    for char in chars:
        line = lines[-1] if lines else None
        if line is not None:
            last, first = line.chars[-1], line.chars[0]
            same_row = char.bottom > first.top - 1 and char.top < first.bottom + 1
            # Italic glyph boxes overlap; a line wrap jumps back far to the left.
            if same_row and char.x0 >= last.x1 - 0.5 * last.size:
                # PDFium infers spaces from glyph positions and gets letter-spaced fonts
                # wrong ("Ada ptiveness"); keep an inferred space only over a real gap.
                if char.generated_space and char.x0 - last.x1 < 0.1 * min(char.size, last.size):
                    char.space_before = False
                line.chars.append(char)
                continue
        lines.append(_Line(page=page, chars=[char]))
    return lines


@dataclass
class _Footnotes:
    expected: int = 1
    """The next footnote marker; a raised number equal to it is a marker."""


def _raw_text(line: _Line) -> str:
    return "".join(f" {c.text}" if c.space_before else c.text for c in line.chars).strip()


def _render(line: _Line, body_size: float, footnotes: _Footnotes) -> str:
    """The line's text without footnote markers, with powers of ten as ``10^n``."""
    out: list[str] = []
    chars = line.chars
    after_marker = False
    i = 0
    while i < len(chars):
        char = chars[i]
        if char.size >= body_size - 1:
            # A dropped marker leaves a gap: "2018¹," must not become "2018 ,".
            space = char.space_before and not (after_marker and char.text in ",.;:)")
            out.append(f" {char.text}" if space else char.text)
            after_marker = False
            i += 1
            continue
        j = i
        while j < len(chars) and chars[j].size < body_size - 1:
            j += 1
        run = "".join(
            f" {c.text}" if c.space_before and k else c.text for k, c in enumerate(chars[i:j])
        )
        before = "".join(out)
        if run.isdigit() and _POWER_BASE.search(before) and int(run) != footnotes.expected:
            out.append(f"^{run}")
        elif _MARKERS.fullmatch(run):
            numbers = [int(n) for n in re.findall(r"\d+", run)]
            footnotes.expected = max(numbers) + 1
            after_marker = True
        else:
            out.append(f" {run}" if char.space_before else run)  # e.g. the "st" of "1st"
        i = j
    return " ".join("".join(out).split())


def _drop_running_lines(lines: list[_Line], heights: dict[int, float]) -> list[_Line]:
    """Drop page headers and footers: margin lines whose text recurs on several pages."""

    def key(line: _Line) -> str | None:
        in_margin = line.top < _MARGIN_TOP or line.top > heights[line.page] - _MARGIN_BOTTOM
        return re.sub(r"\d+", "#", _raw_text(line)) if in_margin else None

    pages_by_key: dict[str, set[int]] = {}
    for line in lines:
        if (k := key(line)) is not None:
            pages_by_key.setdefault(k, set()).add(line.page)
    running = {k for k, pages in pages_by_key.items() if len(pages) >= 3}
    return [line for line in lines if key(line) not in running]


def _text_column(lines: list[_Line], body_size: float) -> float:
    """Where body text lines start: the most common left edge of body-size lines."""
    body = [line.x0 for line in lines if abs(line.size - body_size) < 0.6]
    column = Counter(int(x) for x in body).most_common(1)[0][0]
    near = [x for x in body if abs(x - column) <= 2]
    return sum(near) / len(near)


# --- Building the tree --------------------------------------------------------------


@dataclass
class _Section:
    level: int
    node: Node
    scheme: str


@dataclass
class _Builder:
    layout: PdfLayout
    body_size: float
    text_column: float
    root: Node = field(default_factory=lambda: Node(kind=None))
    sections: list[_Section] = field(default_factory=list)
    paragraph: Node | None = None
    paragraphs: int = 0
    lines: list[Part] | None = None
    """The parts the current block of text is collected in: a paragraph's or a section's."""
    previous: _Line | None = None
    heading_open: bool = False
    """The previous line was a heading, so a following heading line may continue it."""
    last_number: dict[str, tuple[int, ...]] = field(default_factory=dict)
    omitting: bool = False
    stopped: bool = False

    def add(self, line: _Line) -> None:
        text = line.text
        if self.stopped or (self.layout.stop_at and text.startswith(self.layout.stop_at)):
            self.stopped = True
            return
        heading = self.heading(line)
        if self.omitting and heading is None:
            return
        self.omitting = False
        started_section = False
        if any(text.startswith(start) for start in self.layout.omit):
            self.close_text()
            self.omitting = True
        elif heading is not None and line.size > self.body_size + 0.5:
            # Larger than body text: a heading, even if it reads like a paragraph number
            # ("1 Introduction" in a document whose paragraphs are numbered "1 ...").
            self.start_section(line, *heading)
            started_section = True
        elif (lead := self.paragraph_start(line)) is not None:
            self.start_paragraph(line, lead)
        elif heading is not None:
            self.start_section(line, *heading)
            started_section = True
        elif self.heading_open and self.continues_heading(line):
            section = self.sections[-1].node
            section.parts[0] = f"{section.parts[0]} {text}"
            section.heading = f"{section.heading} {text}"
            started_section = True
        else:
            self.add_text(line)
        self.heading_open = started_section
        self.previous = line

    # Paragraphs and sections.

    def paragraph_start(self, line: _Line) -> str | None:
        match = _PARAGRAPH[self.layout.paragraphs].match(line.text)
        if match is None or int(match["n"]) != self.paragraphs + 1:
            return None
        return match["lead"] if line.x0 < self.text_column - 3 else None

    def start_paragraph(self, line: _Line, lead: str) -> None:
        self.close_text()
        self.paragraphs += 1
        n = self.paragraphs
        node = Node(
            kind="guidance_paragraph", lead=lead, label=str(n), segment=f"para-{n}", page=line.page
        )
        self.parent().parts.append(node)
        self.paragraph = node
        self.lines = node.parts
        node.parts.append(line.text[len(lead) :].strip())

    def heading(self, line: _Line) -> tuple[str, str, str, int] | None:
        """``(number, title, scheme, level)`` if the line starts a section."""
        if not line.heading_font or line.size < self.body_size - 0.5:
            return None
        if any(line.text.startswith(h) for h in self.layout.headings):
            return "", line.text, "unnumbered", 1
        match = _HEADING.fullmatch(line.text)
        if match is None:
            return None
        number = match["num"].rstrip(".")
        scheme, components = _numbering(number)
        if not _can_follow(self.last_number.get(scheme), components):
            return None
        level = 1 if scheme == "roman" else len(components)
        if scheme == "arabic" and any(s.scheme == "roman" for s in self.sections):
            level += 1
        return number, match["title"], scheme, level

    def start_section(self, line: _Line, number: str, title: str, scheme: str, level: int) -> None:
        self.close_text()
        self.last_number[scheme] = _numbering(number)[1] if number else ()
        if scheme == "roman":
            self.last_number.pop("arabic", None)  # arabic numbering restarts in each part
        while self.sections and self.sections[-1].level >= level:
            self.sections.pop()
        if number:
            roman = next((s for s in self.sections if s.scheme == "roman"), None)
            full = (
                f"{roman.node.label.removeprefix('Section ')}.{number}"
                if roman and scheme == "arabic"
                else number
            )
            label, segment = f"Section {full}", f"sec-{full.lower()}"
        else:
            label, segment = (
                title,
                "sec-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40],
            )
        node = Node(
            kind="guidance_section",
            label=label,
            heading=title,
            segment=segment,
            parts=[line.text],
            title_parts=1,
            page=line.page,
        )
        self.parent().parts.append(node)
        self.sections.append(_Section(level, node, scheme))

    def continues_heading(self, line: _Line) -> bool:
        previous = self.previous
        return (
            previous is not None
            and line.heading_font
            and line.page == previous.page
            and abs(line.size - previous.size) < 0.6
            and line.top - previous.top < 2.2 * line.size
        )

    def parent(self) -> Node:
        return self.sections[-1].node if self.sections else self.root

    # Text.

    def add_text(self, line: _Line) -> None:
        previous = self.previous
        new_block = self.lines is None or (
            self.paragraph is None
            and previous is not None
            and line.page == previous.page
            and line.top - previous.top > 1.8 * line.size
        )
        if new_block and self.paragraph is None:
            self.lines = self.parent().parts
            self.lines.append(line.text)
        elif (
            self.lines is not None
            and _LIST_ITEM.match(line.text)
            and line.x0 >= self.text_column - 1
        ):
            self.lines.append(line.text)  # a list item starts its own line
        elif self.lines is not None and isinstance(last := self.lines[-1], str):
            self.lines[-1] = _join(last, line.text)
        elif self.lines is not None:
            self.lines.append(line.text)

    def close_text(self) -> None:
        self.paragraph = None
        self.lines = None


def _join(text: str, more: str) -> str:
    """Join wrapped lines; a hyphen at a line end is kept (``post-`` + ``market``)."""
    if not text or (text.endswith("-") and more[:1].islower()):
        return text + more
    return f"{text} {more}"


def _numbering(number: str) -> tuple[str, tuple[int, ...]]:
    if re.fullmatch(r"[IVX]+", number):
        return "roman", (_roman(number),)
    first, *rest = number.split(".")
    if first.isalpha():
        return "letter", (ord(first) - ord("A") + 1, *map(int, rest))
    return "arabic", (int(first), *map(int, rest))


def _roman(numeral: str) -> int:
    values = [_ROMAN[c] for c in numeral]
    return sum(-v if i + 1 < len(values) and v < values[i + 1] else v for i, v in enumerate(values))


def _can_follow(previous: tuple[int, ...] | None, number: tuple[int, ...]) -> bool:
    """Can a heading numbered ``number`` follow one numbered ``previous`` in its scheme?"""
    if not previous:
        return all(n == 1 for n in number)  # a numbering starts at 1, 1.1, A.1 ...
    if number == (*previous, 1):
        return True  # first subsection
    # The next sibling at some depth: 2.1.3 can be followed by 2.1.4, 2.2 or 3.
    return any(
        number == (*previous[: depth - 1], previous[depth - 1] + 1)
        for depth in range(1, len(previous) + 1)
    )


def _cite(chain: list[Node], short_title: str) -> str:
    node = chain[-1]
    if node.kind == "guidance_paragraph":
        return f"{short_title}, para. {node.label}"
    return f"{short_title}, {node.label[0].lower()}{node.label[1:]}"


def _path_step(node: Node) -> str:
    return f"para. {node.label}" if node.kind == "guidance_paragraph" else node.label
