"""The sentence splitter, on sentences taken from the GDPR and the AI Act."""

import pytest

from lex.ingest.chunking.sentences import sentence_spans


def sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Point (f) of the first subparagraph shall not apply. Member States may adopt rules.",
            [
                "Point (f) of the first subparagraph shall not apply.",
                "Member States may adopt rules.",
            ],
        ),
        # Abbreviations do not end a sentence.
        (
            "See Art. 5(1), first subparagraph, point (h). It applies.",
            ["See Art. 5(1), first subparagraph, point (h).", "It applies."],
        ),
        (
            "Directive 2006/42/EC (OJ L 157, 9.6.2006, p. 24). The Commission shall adopt acts.",
            [
                "Directive 2006/42/EC (OJ L 157, 9.6.2006, p. 24).",
                "The Commission shall adopt acts.",
            ],
        ),
        (
            "Union law applies, e.g. Article 6 GDPR. It shall apply from 2 August 2026.",
            ["Union law applies, e.g. Article 6 GDPR.", "It shall apply from 2 August 2026."],
        ),
        # Numbers, decimals and dates are not sentence ends.
        (
            "greater than 10^25. The Commission shall adopt delegated acts.",
            ["greater than 10^25.", "The Commission shall adopt delegated acts."],
        ),
        (
            "Regulation (EU) 2016/679 of 4.5.2016 applies.",
            ["Regulation (EU) 2016/679 of 4.5.2016 applies."],
        ),
        # A paragraph number opening a line is part of the first sentence.
        (
            "1. The data subject shall have the right. It applies.",
            ["1. The data subject shall have the right.", "It applies."],
        ),
        ("3.1. The application shall include:", ["3.1. The application shall include:"]),
        # A lower-case continuation is not a new sentence.
        ("the following applies. (a) a point;", ["the following applies. (a) a point;"]),
        # Closing quotes stay with their sentence.
        ("the ‘provider’. The ‘deployer’ means.", ["the ‘provider’.", "The ‘deployer’ means."]),
        # Every line is its own sentence or more.
        (
            "The following applies:\n(a) a point;\n(b) another.",
            ["The following applies:", "(a) a point;", "(b) another."],
        ),
        ("  \n  ", []),
    ],
)
def test_sentences(text: str, expected: list[str]) -> None:
    assert sentences(text) == expected


def test_splits_only_inside_the_given_range() -> None:
    text = "Before. First sentence. Second sentence. After."

    spans = sentence_spans(text, text.index("First"), text.index(" After"))

    assert [text[s:e] for s, e in spans] == ["First sentence.", "Second sentence."]
