"""Property tests: random Formex acts parse into documents whose invariants hold.

``ParsedDocument`` checks its own invariants when it is built (unique refs, every unit's
text equals the document text at its span, children inside their parents). These tests
add what the generator knows: the expected units, and that no source text is lost.
"""

import re
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import fromstring
from hypothesis import given, settings

from lex.ingest.parsers.formex import parse_formex
from tests.unit.ingest.strategies import Expected, acts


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
