"""Property tests: random Formex acts parse into documents whose invariants hold.

``ParsedDocument`` checks its own invariants when it is built (unique refs, every unit's
text equals the document text at its span, children inside their parents). These tests
add what the generator knows: the expected units, and that no source text is lost.
"""

import re
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import fromstring
from hypothesis import given, settings
from hypothesis import strategies as st

from lex.ingest.parsers.formex import parse_formex

ROMAN = ["I", "II", "III", "IV", "V", "VI"]
LETTERS = "abcdefgh"

plain = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=12)
separators = st.sampled_from([" ", ", ", "; ", "\u2019", " (", ") "])


@st.composite
def inline(draw: st.DrawFn) -> str:
    """Text with inline markup. It always contains some plain text, so no unit is empty."""
    pieces = [draw(plain)]
    for _ in range(draw(st.integers(0, 1))):
        text = draw(plain)
        pieces.append(
            draw(
                st.sampled_from(
                    [
                        text,
                        f'<HT TYPE="ITALIC">{text}</HT>',
                        f'<QUOT.START CODE="2018"/>{text}<QUOT.END CODE="2019"/>',
                        f'<DATE ISO="20240101">{text}</DATE>',
                        f"<NOTE><P>{text}</P></NOTE>",
                    ]
                )
            )
        )
    return "".join(piece + draw(separators) for piece in pieces)


@dataclass
class Expected:
    articles: int = 0
    paragraphs: int = 0
    subparagraphs: int = 0
    points: int = 0
    labels: dict[str, list[str]] = field(default_factory=dict)


@st.composite
def point_list(draw: st.DrawFn, expected: Expected, depth: int) -> str:
    entries = []
    for letter in LETTERS[: draw(st.integers(1, 3))]:
        nested = ""
        if depth < 1 and draw(st.booleans()):
            nested = f"<P>{draw(point_list(expected, depth + 1))}</P>"
        expected.points += 1
        entries.append(
            f"<ITEM><NP><NO.P>({letter})</NO.P><TXT>{draw(inline())}</TXT>{nested}</NP></ITEM>"
        )
    return f'<LIST TYPE="alpha">{"".join(entries)}</LIST>'


@st.composite
def alineas(draw: st.DrawFn, expected: Expected) -> str:
    count = draw(st.integers(1, 2))
    if count > 1:
        expected.subparagraphs += count
    blocks = []
    for _ in range(count):
        if draw(st.booleans()):
            blocks.append(
                f"<ALINEA><P>{draw(inline())}</P>{draw(point_list(expected, 0))}</ALINEA>"
            )
        else:
            blocks.append(f"<ALINEA>{draw(inline())}</ALINEA>")
    return "".join(blocks)


@st.composite
def acts(draw: st.DrawFn) -> tuple[bytes, Expected]:
    expected = Expected()
    chapters = []
    for roman in ROMAN[: draw(st.integers(1, 2))]:
        articles = []
        for _ in range(draw(st.integers(1, 3))):
            expected.articles += 1
            number = str(expected.articles)
            if draw(st.booleans()):
                count = draw(st.integers(1, 3))
                expected.paragraphs += count
                body = "".join(
                    f"<PARAG><NO.PARAG>{n}.</NO.PARAG>{draw(alineas(expected))}</PARAG>"
                    for n in range(1, count + 1)
                )
            else:
                body = draw(alineas(expected))
            title = f"<TI.ART>Article {number}</TI.ART><STI.ART>{draw(inline())}</STI.ART>"
            articles.append(f"<ARTICLE>{title}{body}</ARTICLE>")
        title = f"<TITLE><TI><P>CHAPTER {roman}</P></TI><STI><P>{draw(inline())}</P></STI></TITLE>"
        chapters.append(f"<DIVISION>{title}{''.join(articles)}</DIVISION>")
    xml = f"<ACT><ENACTING.TERMS>{''.join(chapters)}</ENACTING.TERMS></ACT>"
    return xml.encode(), expected


def alphanumerics(text: str) -> str:
    return re.sub(r"[\W_]", "", text)


def source_text(elem: Element) -> str:
    """The element's text, without footnotes."""
    pieces = [elem.text or ""]
    for child in elem:
        if child.tag != "NOTE":
            pieces.append(source_text(child))
        pieces.append(child.tail or "")
    return "".join(pieces)


@settings(max_examples=100, deadline=None)
@given(acts())
def test_random_acts_parse_into_valid_documents(act: tuple[bytes, Expected]) -> None:
    xml, expected = act

    doc = parse_formex({"act.xml": xml}, slug="reg", short_title="Reg", part="regulation")

    kinds = [unit.kind for unit in doc.units]
    assert kinds.count("article") == expected.articles
    assert kinds.count("paragraph") == expected.paragraphs
    assert kinds.count("subparagraph") == expected.subparagraphs
    assert kinds.count("point") == expected.points
    # Nothing is lost or duplicated: the letters and digits match the source, in order.
    assert alphanumerics(doc.text) == alphanumerics(source_text(fromstring(xml)))
    for unit in doc.units:
        lead = {"article": unit.label, "paragraph": f"{unit.label}.", "point": unit.label}.get(
            unit.kind
        )
        if lead is not None:
            assert unit.text.startswith(lead), unit.ref
        assert unit.text == unit.text.strip(), unit.ref
