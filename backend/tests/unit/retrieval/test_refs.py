import pytest

from lex.retrieval.refs import find_mentions


def chains(text: str) -> list[tuple[str, ...]]:
    return [chain for mention in find_mentions(text) for chain in mention.chains]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "What does Art. 6(1)(f) GDPR say?",
            [("Art. 6(1)(f) GDPR", "Art. 6(1) GDPR", "Art. 6 GDPR")],
        ),
        (
            "Is Art 5 (1) (h) AI Act relevant?",
            [("Art. 5(1)(h) AI Act", "Art. 5(1) AI Act", "Art. 5 AI Act")],
        ),
        ("GDPR Article 9(2)(a)", [("Art. 9(2)(a) GDPR", "Art. 9(2) GDPR", "Art. 9 GDPR")]),
        ("the AI Act's Article 50", [("Art. 50 AI Act",)]),
        ("Article 86 of the AI Act", [("Art. 86 AI Act",)]),
        ("Article 22 of Regulation (EU) 2016/679", [("Art. 22 GDPR",)]),
        ("Under the AI Act, what does Article 4a require?", [("Art. 4a AI Act",)]),
        ("Articles 13 to 15 GDPR", [("Art. 13 GDPR",), ("Art. 14 GDPR",), ("Art. 15 GDPR",)]),
        ("Articles 12 and 14 of the GDPR", [("Art. 12 GDPR",), ("Art. 14 GDPR",)]),
        ("Recitals 26-27 of the GDPR", [("Recital 26 GDPR",), ("Recital 27 GDPR",)]),
        ("Recital 3 of the Digital Omnibus", [("Recital 3 Digital Omnibus on AI",)]),
        (
            "Annex III, point 4(a)",
            [("Annex III, point 4(a) AI Act", "Annex III, point 4 AI Act", "Annex III AI Act")],
        ),
        ("annex i section a", [("Annex I, Section A AI Act", "Annex I AI Act")]),
    ],
)
def test_references_become_label_chains(text: str, expected: list[tuple[str, ...]]) -> None:
    assert chains(text) == expected


def test_an_unattributed_reference_takes_the_one_regulation_the_question_names() -> None:
    assert chains("Under the GDPR, what does Recital 47 say about Article 6?") == [
        ("Recital 47 GDPR",),
        ("Art. 6 GDPR",),
    ]


def test_an_ambiguous_reference_is_looked_up_in_every_regulation() -> None:
    assert chains("What does Article 22 say?") == [("Art. 22 GDPR",), ("Art. 22 AI Act",)]
    assert chains("Recital 3") == [
        ("Recital 3 GDPR",),
        ("Recital 3 AI Act",),
        ("Recital 3 Digital Omnibus on AI",),
    ]
    # Naming both regulations leaves a bare reference ambiguous.
    assert chains("Compare the GDPR and the AI Act on Article 10") == [
        ("Art. 10 GDPR",),
        ("Art. 10 AI Act",),
    ]


def test_mentions_keep_their_text_and_order() -> None:
    mentions = find_mentions("Annex III and Article 6(2) AI Act, see Recital 53 AI Act")

    assert [m.text for m in mentions] == ["Annex III", "Article 6(2) AI Act", "Recital 53 AI Act"]


@pytest.mark.parametrize(
    "text",
    [
        "state of the art 2025 models",
        "Article 1 of the Digital Omnibus",  # its articles are not in the corpus
        "Annex II GDPR",  # the GDPR has no annexes
        "an article about AI",
    ],
)
def test_no_reference(text: str) -> None:
    assert find_mentions(text) == []


def test_long_ranges_are_not_expanded() -> None:
    assert chains("Articles 1 to 99 GDPR") == [("Art. 1 GDPR",), ("Art. 99 GDPR",)]
