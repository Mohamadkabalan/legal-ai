"""Explicit references in a question: "Art. 6(1)(f) GDPR", "Recital 71", "Annex III, point 4".

A reference becomes a chain of citation labels, most specific first, in the form the
parsers give units (``source_units.citation_label``), so ``Art. 6(1)(f) GDPR`` falls back
to ``Art. 6(1) GDPR`` and ``Art. 6 GDPR`` when the point does not exist. The store keeps
the first label of each chain that names a unit.

A reference that names no regulation takes the one the question names, if it names
exactly one; otherwise it is looked up in every regulation that has it.
"""

import re
from dataclasses import dataclass
from typing import Literal

Act = Literal["gdpr", "ai-act", "ai-omnibus"]

MAX_RANGE = 10
"""Longest range expanded, as in "Articles 13 to 15"."""

# Short titles as in data/sources.yaml: they end every citation label.
_SHORT_TITLE: dict[Act, str] = {
    "gdpr": "GDPR",
    "ai-act": "AI Act",
    "ai-omnibus": "Digital Omnibus on AI",
}
# The corpus holds the Digital Omnibus's recitals only; its articles amend the AI Act and
# are part of its consolidated text.
_HAS_ARTICLES: tuple[Act, ...] = ("gdpr", "ai-act")
_HAS_RECITALS: tuple[Act, ...] = ("gdpr", "ai-act", "ai-omnibus")

_REGULATION = r"(?:Regulation\s+)?(?:\(EU\)\s*)?(?:No\s+)?"
_ACT_NAMES: dict[Act, str] = {
    "gdpr": rf"GDPR|General\s+Data\s+Protection\s+Regulation|{_REGULATION}2016/679",
    "ai-act": rf"AI\s+Act|Artificial\s+Intelligence\s+Act|{_REGULATION}2024/1689",
    "ai-omnibus": rf"Digital\s+Omnibus(?:\s+on\s+AI)?|{_REGULATION}2026/1744",
}
_ACT = "|".join(f"(?:{names})" for names in _ACT_NAMES.values())
_ACT_PATTERNS = {act: re.compile(rf"\b(?:{names})\b", re.I) for act, names in _ACT_NAMES.items()}

_PARENS = r"(?:\s*\(\s*[0-9a-z]{1,4}\s*\))*"
# An article number, with the letter of an inserted article ("4a") and any parentheses.
_NUMBER = rf"\d{{1,3}}(?!\d)(?:[a-z](?![a-z]))?{_PARENS}"
_SEPARATOR = r"\s*(?:,|and|or|to|\u2013|-)\s*"  # \u2013: en dash
# The act named right before ("GDPR Article 22", "the AI Act's Article 5") or after
# ("Article 22 GDPR", "Article 86 of the AI Act").
_BEFORE = rf"(?:(?P<before>{_ACT})(?:['\u2019]s)?\s+)?"  # \u2019: typographic apostrophe
_AFTER = rf"(?:\s*,?\s*(?:of\s+)?(?:the\s+)?(?P<after>{_ACT})\b)?"

_ARTICLES = re.compile(
    rf"{_BEFORE}\b(?:Articles?|Arts?\.?)\s*"
    rf"(?P<items>{_NUMBER}(?:{_SEPARATOR}{_NUMBER})*){_AFTER}",
    re.I,
)
_RECITALS = re.compile(
    rf"{_BEFORE}\bRecitals?\s+(?P<items>\d{{1,3}}(?!\d)(?:{_SEPARATOR}\d{{1,3}}(?!\d))*)"
    rf"{_AFTER}",
    re.I,
)
_ANNEX = re.compile(
    rf"{_BEFORE}\bAnnex\s+(?P<annex>[IVX]{{1,5}})\b"
    rf"(?:\s*,?\s*(?:point\s+(?P<point>\d{{1,2}}(?!\d){_PARENS})"
    rf"|Section\s+(?P<section>[A-Z]|\d{{1,2}})\b))?{_AFTER}",
    re.I,
)
# One entry of an "items" group: a number with its letter and parentheses, or "to".
_ITEM = re.compile(
    r"(?P<number>\d{1,3})(?P<suffix>[a-z]?)(?P<parens>(?:\s*\([0-9a-z\s]+\))*)"
    r"|(?P<range>to|\u2013|-)",
    re.I,
)
_PAREN = re.compile(r"\(\s*([0-9a-z]+)\s*\)", re.I)


@dataclass(frozen=True)
class Mention:
    """One reference as written, and the labels it may resolve to."""

    text: str
    chains: tuple[tuple[str, ...], ...]
    """One label chain per regulation the reference may belong to, most specific first."""


def find_mentions(text: str) -> list[Mention]:
    """Every explicit reference in ``text``, in order of appearance."""
    named = tuple(act for act, pattern in _ACT_PATTERNS.items() if pattern.search(text))
    found: list[tuple[int, Mention]] = []
    for match in _ARTICLES.finditer(text):
        acts = _acts(match, named, _HAS_ARTICLES)
        chains = tuple(
            _article_chain(number, parens, act) for number, parens in _items(match) for act in acts
        )
        found.append((match.start(), Mention(match.group().strip(), chains)))
    for match in _RECITALS.finditer(text):
        acts = _acts(match, named, _HAS_RECITALS)
        chains = tuple(
            (f"Recital {number} {_SHORT_TITLE[act]}",)
            for number, _ in _items(match)
            for act in acts
        )
        found.append((match.start(), Mention(match.group().strip(), chains)))
    for match in _ANNEX.finditer(text):
        if _acts(match, named, ("ai-act",)):  # only the AI Act has annexes
            found.append((match.start(), Mention(match.group().strip(), (_annex_chain(match),))))
    return [mention for _, mention in sorted(found, key=lambda item: item[0]) if mention.chains]


def _acts(match: re.Match[str], named: tuple[Act, ...], allowed: tuple[Act, ...]) -> list[Act]:
    """The regulations a reference may belong to."""
    explicit = match.group("before") or match.group("after")
    if explicit:
        act = next(act for act, pattern in _ACT_PATTERNS.items() if pattern.fullmatch(explicit))
        return [act] if act in allowed else []
    # The Omnibus amends the AI Act, so a question about it may cite AI Act articles.
    in_text = {"ai-act" if act == "ai-omnibus" and "ai-omnibus" not in allowed else act
               for act in named}  # fmt: skip
    candidates = [act for act in allowed if act in in_text]
    return candidates if len(candidates) == 1 else list(allowed)


def _items(match: re.Match[str]) -> list[tuple[str, list[str]]]:
    """The numbers of a list such as "13, 14 and 16" or "13 to 15", with their parentheses."""
    items: list[tuple[str, list[str]]] = []
    pending_range = False
    for item in _ITEM.finditer(match.group("items")):
        if item.group("range"):
            pending_range = bool(items)
            continue
        number = int(item.group("number"))
        if pending_range and items[-1][0].isdigit() and number - int(items[-1][0]) <= MAX_RANGE:
            items += [(str(n), []) for n in range(int(items[-1][0]) + 1, number)]
        pending_range = False
        parens = [p.lower() for p in _PAREN.findall(item.group("parens"))]
        items.append((f"{number}{item.group('suffix').lower()}", parens))
    return items


def _article_chain(number: str, parens: list[str], act: Act) -> tuple[str, ...]:
    title = _SHORT_TITLE[act]
    return tuple(
        f"Art. {number}{''.join(f'({p})' for p in parens[:depth])} {title}"
        for depth in range(len(parens), -1, -1)
    )


def _annex_chain(match: re.Match[str]) -> tuple[str, ...]:
    annex = f"Annex {match.group('annex').upper()}"
    title = _SHORT_TITLE["ai-act"]
    chain: list[str] = []
    if match.group("point"):
        number, *parens = re.split(r"[\s()]+", match.group("point").strip(" )"))
        parens = [p.lower() for p in parens if p]
        chain += [
            f"{annex}, point {number}{''.join(f'({p})' for p in parens[:depth])} {title}"
            for depth in range(len(parens), -1, -1)
        ]
    elif match.group("section"):
        chain.append(f"{annex}, Section {match.group('section').upper()} {title}")
    chain.append(f"{annex} {title}")
    return tuple(chain)
