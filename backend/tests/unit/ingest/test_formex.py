"""Formex parsing rules, on small hand-written documents."""

import pytest

from lex.ingest.document import Correction, ParsedDocument
from lex.ingest.parsers.formex import FormexError, FormexPart, parse_formex
from lex.ingest.parsers.tree import ParseError


def parse(
    body: str,
    *,
    part: FormexPart = "regulation",
    annexes: tuple[str, ...] = (),
    corrections: tuple[Correction, ...] = (),
) -> ParsedDocument:
    """Parse an OJ act whose ENACTING.TERMS (or PREAMBLE, for recitals) is ``body``."""
    wrapper = "PREAMBLE" if part == "recitals" else "ENACTING.TERMS"
    files = {"act.xml": f"<ACT><{wrapper}>{body}</{wrapper}></ACT>".encode()}
    files |= {f"annex{i}.xml": f"<ANNEX>{xml}</ANNEX>".encode() for i, xml in enumerate(annexes)}
    return parse_formex(files, slug="reg", short_title="Reg", part=part, corrections=corrections)


def article(number: str, body: str, heading: str = "Heading") -> str:
    return f"<ARTICLE><TI.ART>Article {number}</TI.ART><STI.ART>{heading}</STI.ART>{body}</ARTICLE>"


def parag(number: str, *alineas: str) -> str:
    return f"<PARAG><NO.PARAG>{number}.</NO.PARAG>{''.join(alineas)}</PARAG>"


def alinea(content: str) -> str:
    return f"<ALINEA>{content}</ALINEA>"


def items(*labelled: tuple[str, str], list_type: str = "alpha") -> str:
    entries = "".join(
        f"<ITEM><NP><NO.P>{label}</NO.P><TXT>{text}</TXT></NP></ITEM>" for label, text in labelled
    )
    return f'<LIST TYPE="{list_type}">{entries}</LIST>'


def chapter(number: str, *articles: str) -> str:
    title = f"<TITLE><TI><P>CHAPTER {number}</P></TI><STI><P>Chapter heading</P></STI></TITLE>"
    return f"<DIVISION>{title}{''.join(articles)}</DIVISION>"


def citations(doc: ParsedDocument) -> dict[str, str]:
    return {unit.ref: unit.citation_label for unit in doc.units}


# --- Text layout ---------------------------------------------------------------------


def test_article_layout_puts_each_block_on_its_own_line() -> None:
    doc = parse(
        article(
            "1",
            parag("1", alinea("<P>It applies to:</P>" + items(("(a)", "this;"), ("(b)", "that.")))),
            heading="Scope",
        )
    )

    assert doc.text == "Article 1\nScope\n1. It applies to:\n(a) this;\n(b) that."


def test_inline_markup_is_rendered_and_footnotes_are_dropped() -> None:
    doc = parse(
        article(
            "1",
            alinea(
                'A <QUOT.START CODE="2018"/>term<QUOT.END CODE="2019"/> of '
                '<HT TYPE="ITALIC">EUR</HT> <FT TYPE="NUMBER">35000000</FT> above '
                '10<HT TYPE="SUP">25</HT><NOTE><P>A footnote.</P></NOTE>  and\n  '
                '<DATE ISO="20240101">1 January 2024</DATE>.'
            ),
        )
    )

    assert doc.unit("reg/art-1").text.splitlines()[-1] == (
        "A \u2018term\u2019 of EUR 35 000 000 above 10^25 and 1 January 2024."
    )


def test_table_rows_become_lines_and_empty_cells_are_skipped() -> None:
    table = (
        "<TBL><CORPUS>"
        '<ROW TYPE="HEADER"><CELL>Code</CELL><CELL><IE/></CELL></ROW>'
        "<ROW><CELL>A1</CELL><CELL><P>First system</P></CELL></ROW>"
        "</CORPUS></TBL>"
    )
    doc = parse(
        "", annexes=(f"<TITLE><TI><P>ANNEX I</P></TI></TITLE><CONTENTS><P>{table}</P></CONTENTS>",)
    )

    assert doc.text == "ANNEX I\nCode\nA1 | First system"


# --- Structure, refs and citations ---------------------------------------------------


def test_chapters_sections_and_articles() -> None:
    section = (
        "<DIVISION><TITLE><TI><P>SECTION 2</P></TI><STI><P>Duties</P></STI></TITLE>"
        + article("4a", alinea("Inserted."))
        + "</DIVISION>"
    )
    doc = parse(chapter("III", article("4", alinea("Text.")), section))

    assert [(u.ref, u.kind, u.parent_ref) for u in doc.units] == [
        ("reg/chap-iii", "chapter", None),
        ("reg/art-4", "article", "reg/chap-iii"),
        ("reg/chap-iii/sec-2", "section", "reg/chap-iii"),
        ("reg/art-4a", "article", "reg/chap-iii/sec-2"),
    ]
    inserted = doc.unit("reg/art-4a")
    assert (inserted.article_no, inserted.article_suffix) == (4, "a")
    assert inserted.path == "Reg > Chapter III > Section 2 > Art. 4a"
    assert citations(doc)["reg/chap-iii/sec-2"] == "Chapter III, Section 2 Reg"
    assert doc.unit("reg/chap-iii").heading == "Chapter heading"


def test_points_nest_and_cite_compactly() -> None:
    nested = (
        "<ITEM><NP><NO.P>(h)</NO.P><TXT>the use of:</TXT><P>"
        + items(("(i)", "one;"), ("(iii)", "three."), list_type="roman")
        + "</P></NP></ITEM>"
    )
    doc = parse(
        article("5", parag("1", alinea(f'<P>Prohibited:</P><LIST TYPE="alpha">{nested}</LIST>')))
    )

    assert citations(doc) == {
        "reg/art-5": "Art. 5 Reg",
        "reg/art-5/par-1": "Art. 5(1) Reg",
        "reg/art-5/par-1/pt-h": "Art. 5(1)(h) Reg",
        "reg/art-5/par-1/pt-h/pt-i": "Art. 5(1)(h)(i) Reg",
        "reg/art-5/par-1/pt-h/pt-iii": "Art. 5(1)(h)(iii) Reg",
    }
    assert doc.unit("reg/art-5/par-1/pt-h").text == "(h) the use of:\n(i) one;\n(iii) three."


def test_subparagraphs_are_units_and_later_ones_are_named_in_citations() -> None:
    doc = parse(
        article(
            "43",
            parag(
                "1",
                alinea("<P>Either:</P>" + items(("(a)", "this;"), ("(b)", "that."))),
                alinea("<P>Or:</P>" + items(("(a)", "other."))),
            ),
        )
    )

    assert citations(doc) == {
        "reg/art-43": "Art. 43 Reg",
        "reg/art-43/par-1": "Art. 43(1) Reg",
        "reg/art-43/par-1/sub-1": "Art. 43(1), first subparagraph Reg",
        "reg/art-43/par-1/sub-1/pt-a": "Art. 43(1)(a) Reg",
        "reg/art-43/par-1/sub-1/pt-b": "Art. 43(1)(b) Reg",
        "reg/art-43/par-1/sub-2": "Art. 43(1), second subparagraph Reg",
        "reg/art-43/par-1/sub-2/pt-a": "Art. 43(1), second subparagraph, point (a) Reg",
    }
    # The paragraph number belongs to the paragraph, not to its first subparagraph.
    assert doc.unit("reg/art-43/par-1/sub-1").text.startswith("Either:")


def test_unnumbered_article_paragraphs_and_definition_points() -> None:
    doc = parse(
        article(
            "4",
            alinea("<P>Definitions:</P>" + items(("(1)", "one"), ("(2)", "two"), list_type="ARAB")),
        )
        + article("113", alinea("In force.") + alinea("<P>However:</P>" + items(("(a)", "early."))))
    )

    assert citations(doc) == {
        "reg/art-4": "Art. 4 Reg",
        "reg/art-4/pt-1": "Art. 4(1) Reg",
        "reg/art-4/pt-2": "Art. 4(2) Reg",
        "reg/art-113": "Art. 113 Reg",
        "reg/art-113/sub-1": "Art. 113, first paragraph Reg",
        "reg/art-113/sub-2": "Art. 113, second paragraph Reg",
        "reg/art-113/sub-2/pt-a": "Art. 113, second paragraph, point (a) Reg",
    }


def test_annex_points_sections_and_dotted_numbering() -> None:
    contents = (
        "<CONTENTS>"
        '<GR.SEQ LEVEL="1"><TITLE><TI><P>Section A — Providers</P></TI></TITLE>'
        "<NP><NO.P>1.</NO.P><TXT>Name;</TXT></NP></GR.SEQ>"
        '<GR.SEQ LEVEL="1"><TITLE><TI>'
        "<NP><NO.P>3.</NO.P><TXT>Quality system</TXT></NP></TI></TITLE>"
        "<NP><NO.P>3.1.</NO.P><TXT>It includes:</TXT><P>" + items(("(a)", "a name;")) + "</P></NP>"
        "</GR.SEQ></CONTENTS>"
    )
    doc = parse(
        "",
        annexes=(f"<TITLE><TI><P>ANNEX VII</P></TI><STI><P>Procedure</P></STI></TITLE>{contents}",),
    )

    assert citations(doc) == {
        "reg/annex-vii": "Annex VII Reg",
        "reg/annex-vii/sec-a": "Annex VII, Section A Reg",
        "reg/annex-vii/sec-a/pt-1": "Annex VII, Section A, point 1 Reg",
        "reg/annex-vii/pt-3": "Annex VII, point 3 Reg",
        "reg/annex-vii/pt-3/pt-3.1": "Annex VII, point 3.1 Reg",
        "reg/annex-vii/pt-3/pt-3.1/pt-a": "Annex VII, point 3.1(a) Reg",
    }
    assert doc.unit("reg/annex-vii").heading == "Procedure"
    assert doc.unit("reg/annex-vii/sec-a").heading == "Providers"
    assert doc.unit("reg/annex-vii/pt-3").heading == "Quality system"


def test_dash_lists_and_quoted_amendments_are_text_not_units() -> None:
    dashes = '<LIST TYPE="DASH"><ITEM><P>terrorism,</P></ITEM><ITEM><P>murder.</P></ITEM></LIST>'
    quoted = (
        "<QUOT.S>"
        + parag("2", alinea("<P>New text:</P>" + items(("(a)", "quoted."))))
        + "</QUOT.S>"
    )
    doc = parse(
        article("1", alinea(f"<P>Offences:</P>{dashes}") + alinea(f"<P>Insert:</P>{quoted}"))
    )

    assert [u.ref for u in doc.units] == ["reg/art-1", "reg/art-1/sub-1", "reg/art-1/sub-2"]
    assert doc.unit("reg/art-1/sub-1").text == "Offences:\nterrorism,\nmurder."
    assert doc.unit("reg/art-1/sub-2").text == "Insert:\n2. New text:\n(a) quoted."


def test_recitals() -> None:
    def consid(number: int, text: str) -> str:
        return f"<CONSID><NP><NO.P>({number})</NO.P><TXT>{text}</TXT></NP></CONSID>"

    recitals = consid(1, "First.") + consid(2, "Second.")
    body = f"<GR.CONSID><GR.CONSID.INIT>Whereas:</GR.CONSID.INIT>{recitals}</GR.CONSID>"
    doc = parse(body, part="recitals")

    assert doc.text == "(1) First.\n(2) Second."
    assert [(u.ref, u.label, u.citation_label) for u in doc.units] == [
        ("reg/rec-1", "Recital 1", "Recital 1 Reg"),
        ("reg/rec-2", "Recital 2", "Recital 2 Reg"),
    ]


def test_consolidated_text_with_inline_annexes() -> None:
    act = (
        "<CONS.ACT><CONS.DOC><ENACTING.TERMS>"
        + article("1", alinea("Text."))
        + "</ENACTING.TERMS><CONS.ANNEX><TITLE><TI><P>ANNEX I</P></TI></TITLE>"
        "<CONTENTS><P>Annex text.</P></CONTENTS></CONS.ANNEX></CONS.DOC></CONS.ACT>"
    )
    doc = parse_formex(
        {"cons.xml": act.encode(), "cons.doc.xml": b"<DOC/>"},
        slug="reg",
        short_title="Reg",
        part="regulation",
    )

    assert [u.ref for u in doc.units] == ["reg/art-1", "reg/annex-i"]


# --- Corrections ---------------------------------------------------------------------


def test_correction_replaces_text_inside_its_unit() -> None:
    fix = Correction(ref="reg/art-1", authority="Corrigendum", old="teh law", new="the law")
    doc = parse(
        article("1", alinea("Apply teh law.")) + article("2", alinea("teh law")), corrections=(fix,)
    )

    assert doc.unit("reg/art-1").text.endswith("Apply the law.")
    assert doc.unit("reg/art-2").text.endswith("teh law")


@pytest.mark.parametrize(
    ("correction", "message"),
    [
        (Correction(ref="reg/art-9", authority="x", old="a", new="b"), "no such unit"),
        (Correction(ref="reg/art-1", authority="x", old="absent", new="b"), "occurs 0 times"),
        (Correction(ref="reg/art-1", authority="x", old="law", new="b"), "occurs 2 times"),
    ],
)
def test_correction_that_does_not_apply_exactly_once_fails(
    correction: Correction, message: str
) -> None:
    with pytest.raises(ParseError, match=message):
        parse(article("1", alinea("A law is a law.")), corrections=(correction,))


# --- Unexpected input ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (article("1", alinea("<WEIRD>x</WEIRD>")), "unexpected block <WEIRD>"),
        (article("1", alinea("<P>a<WEIRD/>b</P>")), "unexpected block <WEIRD>"),
        (article("1", "<SURPRISE/>"), "unexpected \\['SURPRISE'\\]"),
        (article("1", parag("1", alinea("x")) + alinea("y")), "mixes numbered and unnumbered"),
        ("<ARTICLE><TI.ART>Art. one</TI.ART></ARTICLE>", "unrecognised article title"),
        (chapter("ONE"), "unrecognised division title"),
        (
            article("1", "<PARAG><NO.PARAG>1</NO.PARAG><ALINEA>x</ALINEA></PARAG>"),
            "paragraph number",
        ),
        (
            article("1", alinea("<P><HT><P>block in inline</P></HT></P>")),
            "unexpected <P> inside <HT>",
        ),
        (article("1", parag("1", alinea("x"), alinea("<NOTE>x</NOTE>"))), "empty unit"),
    ],
)
def test_unexpected_structure_fails_loudly(body: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):  # FormexError, or empty unit
        parse(body)


def test_error_says_where_it_happened() -> None:
    with pytest.raises(FormexError) as caught:
        parse(article("7", alinea("<WEIRD/>")))

    assert caught.value.__notes__ == ["in Article 7"]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"a.xml": b"<ACT/>", "b.xml": b"<ACT/>"}, "exactly one ACT"),
        ({"a.xml": b"<SOMETHING/>"}, "unexpected root element"),
        ({"a.xml": b"<ACT><unclosed></ACT>"}, "not acceptable XML"),
        ({"a.xml": b'<!DOCTYPE x [<!ENTITY e "boom">]><ACT>&e;</ACT>'}, "not acceptable XML"),
    ],
)
def test_unacceptable_files_are_rejected(files: dict[str, bytes], message: str) -> None:
    with pytest.raises(FormexError, match=message):
        parse_formex(files, slug="reg", short_title="Reg", part="regulation")


def test_recitals_are_required_when_asked_for() -> None:
    with pytest.raises(FormexError, match="no recitals"):
        parse_formex({"a.xml": b"<CONS.ACT/>"}, slug="reg", short_title="Reg", part="recitals")
