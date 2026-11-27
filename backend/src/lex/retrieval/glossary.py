"""Glossary expansion: the corpus's own wording for acronyms and everyday terms.

Keyword search matches word stems, so "DPIA" finds nothing in a GDPR that only says
"data protection impact assessment", and "minimization" misses "minimisation". The
expansions are added to keyword queries; the vector search and the reranker see the
question as asked.
"""

import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field

# -ize, -ization and -yze words in their British -ise forms, which the corpus uses. At least
# three letters before the ending keep "size" and "prize" out.
_AMERICAN = re.compile(r"\b(\w{3,}?)(iz|yz)(e|ed|es|ing|ation|ations)\b", re.IGNORECASE)


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    terms: tuple[str, ...] = Field(min_length=1)
    expansion: str


class _GlossaryFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entries: list[_Entry]


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    expansion: str


def _pattern(term: str) -> str:
    words = (re.escape(word) for word in re.split(r"[\s-]+", term.strip()))
    return r"[\s-]+".join(words)


class Glossary:
    def __init__(self, entries: list[_Entry]) -> None:
        self._rules: list[_Rule] = []
        for entry in entries:
            acronyms = [term for term in entry.terms if term.isupper()]
            words = [term for term in entry.terms if not term.isupper()]
            for group, flags in ((acronyms, 0), (words, re.IGNORECASE)):
                if group:
                    alternatives = "|".join(_pattern(term) for term in group)
                    pattern = re.compile(rf"(?<![\w-])(?:{alternatives})s?(?![\w-])", flags)
                    self._rules.append(_Rule(pattern, entry.expansion))

    @classmethod
    def load(cls, text: str | None = None) -> Self:
        """The committed glossary (``glossary.yaml`` next to this module), or ``text``."""
        if text is None:
            text = files("lex.retrieval").joinpath("glossary.yaml").read_text("utf-8")
        return cls(_GlossaryFile.model_validate(yaml.safe_load(text)).entries)

    def expansions(self, text: str) -> list[str]:
        """What to add to a keyword query for ``text``, in glossary order, without repeats."""
        found = [rule.expansion for rule in self._rules if rule.pattern.search(text)]
        found += [
            match.expand(r"\1is\3" if match[2].lower() == "iz" else r"\1ys\3")
            for match in _AMERICAN.finditer(text)
        ]
        return list(dict.fromkeys(found))
