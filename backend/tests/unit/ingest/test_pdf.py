"""The PDF parser: its layout rules on synthetic lines, and the committed guidance PDFs."""

import re
from pathlib import Path

import pytest

from lex.ingest.document import ParsedDocument
from lex.ingest.parsers.pdf import (
    PdfError,
    PdfLayout,
    _Builder,
    _can_follow,
    _Char,
    _drop_footnotes,
    _drop_running_lines,
    _Footnotes,
    _group,
    _join,
    _Line,
    _numbering,
    _render,
    parse_pdf,
)
from lex.ingest.parsers.tree import build_document
from lex.ingest.snapshots import load_snapshot
from lex.ingest.sources import Source, load_sources, parse_source

BODY = 11.0


def char(text: str, x0: float, *, size: float = BODY, top: float = 100, weight: int = 400) -> _Char:
    return _Char(text, x0, x0 + 5, top, top + size, size, weight, space_before=False)


def line(
    text: str,
    *,
    x0: float = 72,
    top: float = 100,
    size: float = BODY,
    bold: bool = False,
    page: int = 1,
) -> _Line:
    weight = 700 if bold else 400
    chars = [char(c, x0 + 5 * i, size=size, top=top, weight=weight) for i, c in enumerate(text)]
    return _Line(page=page, chars=chars, text=text)


def build(lines: list[_Line], layout: PdfLayout) -> ParsedDocument:
    builder = _Builder(layout, BODY, text_column=90)
    for each in lines:
        builder.add(each)
    builder.close_text()
    return build_document(
        builder.root,
        slug="doc",
        short_title="Doc",
        cite=lambda chain, title: f"{title}: {chain[-1].label}",
        path_step=lambda node: node.label,
    )


LAYOUT = PdfLayout(pages="1", paragraphs="dot", paragraph_count=2)


# --- Layout rules ----------------------------------------------------------------------


def test_page_ranges() -> None:
    assert PdfLayout(pages="2-4,6,8-9", paragraphs="dot", paragraph_count=1).page_numbers() == [
        2, 3, 4, 6, 8, 9,
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("previous", "number", "can_follow"),
    [
        (None, (1,), True),
        (None, (1, 1), True),
        (None, (2,), False),
        ((2,), (2, 1), True),  # first subsection
        ((2, 1, 3), (2, 1, 4), True),  # next sibling
        ((2, 1, 3), (2, 2), True),
        ((2, 1, 3), (3,), True),
        ((2, 1), (2, 3), False),  # skips 2.2
        ((2, 1), (4,), False),
        ((3,), (3, 2), False),
    ],
)
def test_heading_numbers_must_follow_on(
    previous: tuple[int, ...] | None, number: tuple[int, ...], can_follow: bool
) -> None:
    assert _can_follow(previous, number) is can_follow


def test_numbering_schemes() -> None:
    assert _numbering("IV") == ("roman", (4,))
    assert _numbering("A.2.1") == ("letter", (1, 2, 1))
    assert _numbering("10.4.2") == ("arabic", (10, 4, 2))


def test_joining_wrapped_lines_keeps_hyphens_of_compounds() -> None:
    assert _join("post-", "market monitoring") == "post-market monitoring"
    assert _join("general-", "purpose") == "general-purpose"
    assert _join("the AI", "Act") == "the AI Act"
    assert _join("", "text") == "text"


def test_footnote_markers_are_dropped_and_powers_of_ten_kept() -> None:
    def rendered(*pieces: tuple[str, float]) -> str:
        chars, x = [], 0.0
        for text, size in pieces:
            for c in text:
                chars.append(char(c, x, size=size))
                x += 5
        return _render(_Line(page=1, chars=chars), BODY, footnotes)

    footnotes = _Footnotes(expected=7)
    assert rendered(("in 2018", BODY), ("7", 6.5), (", the", BODY)) == "in 2018, the"
    assert footnotes.expected == 8  # the next marker
    assert rendered(("than 10", BODY), ("25", 6.5), (" FLOP", BODY)) == "than 10^25 FLOP"
    # A raised number after "10" that is the next footnote is still a marker.
    assert rendered(("Article 10", BODY), ("8", 6.5)) == "Article 10"
    assert rendered(("the 1", BODY), ("st", 6.5), (" step", BODY)) == "the 1st step"


def test_a_raised_marker_stays_on_its_line_and_a_wrap_starts_a_new_one() -> None:
    chars = [char("a", 72), char("b", 77), char("1", 83, size=6.5, top=97), char("c", 89)]
    chars += [char("d", 72, top=115)]

    lines = _group(1, chars)

    assert ["".join(c.text for c in each.chars) for each in lines] == ["ab1c", "d"]


def test_footnotes_are_dropped_but_small_tables_kept() -> None:
    page = [
        line("A body line ending the page's text.", top=500),
        line("Provision Prohibition Content", top=520, size=10),  # a table at the page foot
        line("1 See the Opinion of the Advocate General.", top=700, size=8),
        line("continued from the footnote above.", top=712, size=8),
    ]
    next_page = [
        line("the rest of a footnote from page 1.", top=690, size=8, page=2),  # no number
        line("More body text.", top=100, page=2),
    ]

    kept = _drop_footnotes([*page, *next_page], BODY, {1: 842, 2: 842})

    assert [each.text for each in kept] == [
        "A body line ending the page's text.",
        "Provision Prohibition Content",
        "More body text.",
    ]


def test_running_headers_and_footers_are_dropped() -> None:
    footers = [line(f"Adopted {n}", top=796, page=n) for n in range(1, 5)]
    body = [line("Adopted on 17 December 2024", top=400, page=1)]

    kept = _drop_running_lines([*footers, *body], dict.fromkeys(range(1, 5), 842))

    assert [each.text for each in kept] == ["Adopted on 17 December 2024"]


# --- Structure -------------------------------------------------------------------------


def test_paragraphs_sections_and_their_refs() -> None:
    doc = build(
        [
            line("1 Introduction", size=16, bold=True),
            line("1. The first paragraph", x0=45),
            line("continues here,", x0=90),
            line("(a) with a list item;", x0=95),
            line("1.1 Facts", size=13, bold=True),
            line("2. The second paragraph.", x0=45),
        ],
        LAYOUT,
    )

    assert [(u.ref, u.parent_ref) for u in doc.units] == [
        ("doc/sec-1", None),
        ("doc/para-1", "doc/sec-1"),
        ("doc/sec-1.1", "doc/sec-1"),
        ("doc/para-2", "doc/sec-1.1"),
    ]
    assert doc.unit("doc/para-1").text == (
        "1. The first paragraph continues here,\n(a) with a list item;"
    )
    assert doc.unit("doc/sec-1").heading == "Introduction"
    assert doc.unit("doc/sec-1").text.startswith("1 Introduction\n1. The first")


def test_a_number_is_a_paragraph_only_in_sequence_and_set_out_left() -> None:
    doc = build(
        [
            line("1. First.", x0=45),
            line("5. Not a paragraph: out of sequence.", x0=45),
            line("2. Not a paragraph either: at the text column.", x0=90),
            line("2. Second.", x0=45),
        ],
        LAYOUT,
    )

    assert doc.unit("doc/para-1").text == (
        "1. First. 5. Not a paragraph: out of sequence. "
        "2. Not a paragraph either: at the text column."
    )
    assert doc.unit("doc/para-2").text == "2. Second."


def test_heading_numbers_that_cannot_follow_are_body_text() -> None:
    doc = build(
        [
            line("1 Introduction", size=16, bold=True),
            line("1. Text.", x0=45),
            line("3 of the 5 conditions apply", bold=True),
            line("2. More.", x0=45),
        ],
        LAYOUT,
    )

    assert [u.ref for u in doc.units if u.kind == "guidance_section"] == ["doc/sec-1"]
    assert "3 of the 5 conditions apply" in doc.unit("doc/para-1").text


def test_a_wrapped_heading_is_one_heading() -> None:
    doc = build(
        [
            line("1.1 1st step: Pursuit of a legitimate interest", size=14, bold=True, top=100),
            line("by a third party", size=14, bold=True, top=118),
            line("1. Text.", x0=45, top=150),
            line("2. Text.", x0=45, top=170),
        ],
        PdfLayout(pages="1", paragraphs="dot", paragraph_count=2),
    )

    assert doc.units[0].heading == "1st step: Pursuit of a legitimate interest by a third party"


def test_configured_headings_omitted_blocks_and_the_end() -> None:
    layout = PdfLayout(
        pages="1",
        paragraphs="bare",
        paragraph_count=1,
        headings=("Executive summary",),
        omit=("The European Data Protection Board",),
        stop_at="For the Board",
    )
    doc = build(
        [
            line("Executive summary", bold=True),
            line("The summary."),
            line("The European Data Protection Board", size=14, bold=True),
            line("Having regard to the GDPR,"),
            line("1 Introduction", size=16, bold=True),
            line("1 The paragraph.", x0=60),
            line("For the Board"),
            line("The Chair"),
        ],
        layout,
    )

    assert [u.ref for u in doc.units] == ["doc/sec-executive-summary", "doc/sec-1", "doc/para-1"]
    assert "Having regard" not in doc.text
    assert "Chair" not in doc.text
    assert doc.unit("doc/sec-executive-summary").text == "Executive summary\nThe summary."


def test_roman_parts_contain_arabic_sections() -> None:
    doc = build(
        [
            line("I. Purpose", bold=True),
            line("1. Text.", x0=45),
            line("II. Elements", bold=True),
            line("1. Machine-based system", bold=True),
            line("2. Text.", x0=45),
        ],
        LAYOUT,
    )

    sections = [(u.ref, u.label, u.parent_ref) for u in doc.units if u.kind == "guidance_section"]
    assert sections == [
        ("doc/sec-i", "Section I", None),
        ("doc/sec-ii", "Section II", None),
        ("doc/sec-ii.1", "Section II.1", "doc/sec-ii"),
    ]


def test_the_paragraph_count_is_checked() -> None:
    pdf = Path(__file__).parents[4] / "data" / "snapshots" / "ec-guidelines-ai-system-definition"
    data = (pdf / "ec-guidelines-ai-system-definition.pdf").read_bytes()

    with pytest.raises(PdfError, match="found paragraphs 1 to 64, the layout expects 65"):
        parse_pdf(
            data,
            slug="x",
            short_title="X",
            layout=PdfLayout(pages="2-13", paragraphs="parens", paragraph_count=65),
        )
    with pytest.raises(PdfError, match="the PDF has 13"):
        parse_pdf(
            data,
            slug="x",
            short_title="X",
            layout=PdfLayout(pages="2-14", paragraphs="parens", paragraph_count=64),
        )


def test_unreadable_pdf() -> None:
    with pytest.raises(PdfError, match="not a readable PDF"):
        parse_pdf(b"%PDF-1.7 broken", slug="x", short_title="X", layout=LAYOUT)


# --- The committed guidance PDFs ----------------------------------------------------------


@pytest.fixture(scope="module")
def guidance(data_dir: Path) -> dict[str, tuple[Source, ParsedDocument]]:
    sources = [s for s in load_sources(data_dir / "sources.yaml") if s.format == "pdf"]
    return {
        s.slug: (s, parse_source(s, load_snapshot(data_dir / "snapshots", s.slug))) for s in sources
    }


def test_every_numbered_paragraph_is_found_in_order(
    guidance: dict[str, tuple[Source, ParsedDocument]],
) -> None:
    for slug, (source, doc) in guidance.items():
        assert source.layout is not None
        numbers = [int(u.label) for u in doc.units if u.kind == "guidance_paragraph"]
        assert numbers == list(range(1, source.layout.paragraph_count + 1)), slug
        pages = [u.page for u in doc.units]
        assert pages == sorted(pages), slug  # type: ignore[type-var]
        assert set(pages) <= set(source.layout.page_numbers()), slug


def test_no_page_furniture_or_footnote_markers_remain(
    guidance: dict[str, tuple[Source, ParsedDocument]],
) -> None:
    for slug, (_, doc) in guidance.items():
        lines = doc.text.splitlines()
        assert not [ln for ln in lines if re.fullmatch(r"(Adopted )?\d+( \| Adopted)?", ln)], slug
        assert not re.search(r"[a-z]\d{1,3} [a-z]", doc.text.replace("10^", "")), (
            slug
        )  # "word12 next"


def test_known_passages(guidance: dict[str, tuple[Source, ParsedDocument]]) -> None:
    def text(slug: str, ref: str) -> str:
        return guidance[slug][1].unit(f"{slug}/{ref}").text

    assert text("edpb-opinion-28-2024", "para-1").startswith(
        "1. On 4 September 2024, the Irish supervisory authority (the “IE SA” or “requesting SA”)"
    )
    assert text("ec-guidelines-prohibited-practices", "para-1").endswith(
        "(‘the AI Act’) entered into force on 1 August 2024. The AI Act lays down harmonised "
        "rules for the placing on the market, putting into service, and use of artificial "
        "intelligence (‘AI’) in the Union. Its aim is to promote innovation in and the uptake "
        "of AI, while ensuring a high level of protection of health, safety and fundamental "
        "rights in the Union, including democracy and the rule of law."
    )
    risk_classes = text("ec-guidelines-prohibited-practices", "para-2").splitlines()
    assert [ln.split(" ")[0] for ln in risk_classes[1:]] == ["(i)", "(ii)", "(iii)", "(iv)"]
    assert "greater than 10^25 floating-point operations" in " ".join(
        text("ec-guidelines-gpai-obligations", "para-5").split()
    )
    edpb_guidelines = guidance["edpb-guidelines-1-2024"][1]
    assert edpb_guidelines.unit("edpb-guidelines-1-2024/sec-2.1").heading == (
        "1st step: Pursuit of a legitimate interest by the controller or by a third party"
    )
    definition = guidance["ec-guidelines-ai-system-definition"][1]
    assert definition.unit("ec-guidelines-ai-system-definition/sec-ii.5.1").heading == (
        "AI techniques that enable inference"
    )
    assert definition.unit("ec-guidelines-ai-system-definition/para-12").citation_label == (
        "Commission Guidelines on the AI system definition, para. 12"
    )
