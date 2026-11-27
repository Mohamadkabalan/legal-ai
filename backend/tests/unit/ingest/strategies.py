"""Hypothesis strategies for random Formex acts, shared by the parser and chunker tests."""

from dataclasses import dataclass

from hypothesis import strategies as st

ROMAN = ["I", "II", "III", "IV", "V", "VI"]
LETTERS = "abcdefgh"

plain = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=12)
# ". Then " ends a sentence, so the chunker's sentence splitting gets exercised.
separators = st.sampled_from([" ", ", ", "; ", "’", " (", ") ", ". Then "])


@st.composite
def inline(draw: st.DrawFn) -> str:
    """Text with inline markup. It always contains some plain text, so no unit is empty."""
    pieces = [draw(plain)]
    for _ in range(draw(st.integers(0, 2))):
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


@st.composite
def point_list(draw: st.DrawFn, expected: Expected, depth: int) -> str:
    entries = []
    for letter in LETTERS[: draw(st.integers(1, 3))]:
        nested = ""
        if depth < 1 and draw(st.booleans()):
            nested = f"<P>{draw(point_list(expected, depth + 1))}</P>"
        expected.points += 1
        text = draw(inline())
        entries.append(f"<ITEM><NP><NO.P>({letter})</NO.P><TXT>{text}</TXT>{nested}</NP></ITEM>")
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
    """A random act with chapters, articles, paragraphs, subparagraphs and nested points."""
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
