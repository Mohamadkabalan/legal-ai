"""A rule-based sentence splitter for EU legal text.

A sentence ends at ``.``, ``?`` or ``!`` (plus any closing quote or bracket) followed by
whitespace and a capital letter, a digit or an opening quote or bracket, unless the word
before the full stop is a known abbreviation ("Art.", "e.g.", "p. 1") or the "sentence"
would be just a number ("1. The data subject…"). A line break always ends a sentence: the
parser puts every heading, list item and subparagraph on its own line.
"""

import re

_SENTENCE_END = re.compile(r"[.!?][\u2019\u201d)\]]*(?=\s+[\u2018\u201c(\[]?[A-Z0-9])")
_LAST_WORD = re.compile(r"\S+$")
_NUMBER = re.compile(r"\(?[0-9a-z]{1,4}(?:\.[0-9]{1,3})*\)?")  # "1", "3.1", "(a)": not a sentence
ABBREVIATIONS = frozenset(
    {
        "Art.", "Arts.", "No.", "Nos.", "p.", "pp.", "para.", "paras.", "subpara.", "pt.",
        "e.g.", "i.e.", "cf.", "viz.", "vs.", "v.", "approx.", "incl.", "ibid.", "Vol.",
        "Reg.", "Dir.", "Dec.", "Ch.", "Sec.", "Fig.", "Mr.", "Mrs.", "Ms.", "Dr.", "St.",
        "Co.", "Inc.", "Ltd.", "Corp.",
    }
)  # fmt: skip


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into sentences, as spans with surrounding whitespace removed."""
    end = len(text) if end is None else end
    spans: list[tuple[int, int]] = []
    line_start = start
    while line_start < end:
        newline = text.find("\n", line_start, end)
        line_end = end if newline == -1 else newline
        sentence_start = line_start
        for match in _SENTENCE_END.finditer(text, line_start, line_end):
            word = _LAST_WORD.search(text, sentence_start, match.start() + 1)
            if word is not None and word.group() in ABBREVIATIONS:
                continue
            at_line_start = sentence_start == 0 or text[sentence_start - 1] == "\n"
            if at_line_start and _NUMBER.fullmatch(text[sentence_start : match.start()]):
                continue  # a paragraph number such as "1." opening the line
            _add(spans, text, sentence_start, match.end())
            sentence_start = match.end()
        _add(spans, text, sentence_start, line_end)
        line_start = line_end + 1
    return spans


def _add(spans: list[tuple[int, int]], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))
