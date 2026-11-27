from typing import Any

import pytest
from pydantic import ValidationError

from lex.ingest.document import ParsedDocument, Unit

TEXT = "Article 1\n1. First.\n2. Second."


def unit(
    ref: str, start: int, end: int, *, parent: str | None = "doc/art-1", **overrides: Any
) -> Unit:
    fields: dict[str, Any] = {
        "ref": ref,
        "parent_ref": parent,
        "kind": "paragraph",
        "label": "1",
        "heading": None,
        "path": "Doc > Art. 1",
        "citation_label": "Art. 1 Doc",
        "article_no": 1,
        "article_suffix": None,
        "ordinal": 0,
        "char_start": start,
        "body_start": start,
        "char_end": end,
        "text": TEXT[start:end],
    }
    return Unit.model_validate(fields | overrides)


def document(*units: Unit) -> ParsedDocument:
    numbered = [u.model_copy(update={"ordinal": i}) for i, u in enumerate(units)]
    return ParsedDocument(slug="doc", text=TEXT, units=tuple(numbered))


ARTICLE = unit("doc/art-1", 0, len(TEXT), parent=None, kind="article", label="Article 1")
PAR_1 = unit("doc/art-1/par-1", 10, 19)
PAR_2 = unit("doc/art-1/par-2", 20, len(TEXT), label="2")


def test_valid_document() -> None:
    doc = document(ARTICLE, PAR_1, PAR_2)

    assert doc.unit("doc/art-1/par-2").text == "2. Second."
    assert [u.ref for u in doc.subtree("doc/art-1/par-1")] == ["doc/art-1/par-1"]
    assert [u.ref for u in doc.subtree("doc/art-1")] == [
        "doc/art-1",
        "doc/art-1/par-1",
        "doc/art-1/par-2",
    ]
    assert doc.outline() == (
        "doc/art-1  [article]  Art. 1 Doc\n"
        "  doc/art-1/par-1  [paragraph]  Art. 1 Doc\n"
        "  doc/art-1/par-2  [paragraph]  Art. 1 Doc"
    )


def test_unknown_ref_raises_key_error() -> None:
    with pytest.raises(KeyError, match="no unit 'doc/art-9' in doc"):
        document(ARTICLE).unit("doc/art-9")


@pytest.mark.parametrize(
    ("units", "message"),
    [
        ((ARTICLE, PAR_1, PAR_1), "duplicate ref"),
        (
            (ARTICLE.model_copy(update={"ref": "other/art-1"}),),
            "does not start with the document slug",
        ),
        ((ARTICLE, unit("doc/art-1/par-1", 10, 99)), "is invalid"),
        ((ARTICLE, unit("doc/art-1/par-1", 12, 12)), "is invalid"),
        ((ARTICLE, PAR_1.model_copy(update={"text": "1. Frist."})), "text does not match"),
        ((ARTICLE.model_copy(update={"body_start": 99}),), "body_start 99 is outside"),
        ((PAR_1, ARTICLE), "missing or later in order"),
        (
            (ARTICLE, PAR_1, unit("doc/art-1/par-1/pt-a", 20, 22, parent="doc/art-1/par-1")),
            "outside its parent",
        ),
    ],
)
def test_invalid_documents_are_rejected(units: tuple[Unit, ...], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        document(*units)


def test_ordinals_must_follow_document_order() -> None:
    with pytest.raises(ValidationError, match="ordinal 5, expected 0"):
        ParsedDocument(slug="doc", text=TEXT, units=(ARTICLE.model_copy(update={"ordinal": 5}),))
