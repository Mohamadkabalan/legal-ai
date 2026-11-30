"""Citation markers in a streamed answer, and the refusal sentinel at its start.

The model cites sources by handle: ``[S1]``, ``[S1][S4]``, or the variant ``[S1, S4]``,
which is normalised to ``[S1][S4]``. ``CitationFilter`` sits between the LLM stream and
the client:

- it holds back a marker that has started but not closed (``... the controller [S``)
  until it closes, so the client never sees half a marker;
- it drops every handle that is not one of the sources given to the model, and counts it
  as a violation, so a citation can only ever point at a retrieved chunk.

Text that only looks like the start of a marker (``[see Art. 5]``) is released as soon as
it stops matching.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

SENTINEL = "INSUFFICIENT_SOURCES:"
"""What the model starts its reply with when the sources do not support an answer."""

_MARKER = re.compile(r"\[(S\d{1,2}(?:\s*,\s*S\d{1,2})*)\]")
_PARTIAL = re.compile(r"\[(?:S\d{0,2}(?:\s*,\s*(?:S\d{0,2})?)*)?$")
_HANDLE = re.compile(r"S\d{1,2}")
MAX_HELD = 40
"""Longest text held back as a possible marker; anything longer is plain text."""

_SENTINEL_LEAD = " \t\r\n*_#>`"
"""Formatting a model may put before the sentinel (bold, a heading, a quote)."""


class CitationFilter:
    def __init__(self, handles: Iterable[str]) -> None:
        self._valid = set(handles)
        self._held = ""
        self.text = ""
        """Everything released so far: the validated answer."""
        self.cited: list[str] = []
        """Valid handles, in the order they were first cited."""
        self.violations = 0
        """Handles dropped because they are not among the sources."""

    def feed(self, delta: str) -> str:
        """Take the next piece of the stream; return what can be released now."""
        buffer = self._held + delta
        partial = _PARTIAL.search(buffer)
        if partial is not None and len(buffer) - partial.start() <= MAX_HELD:
            ready, self._held = buffer[: partial.start()], buffer[partial.start() :]
        else:
            ready, self._held = buffer, ""
        return self._release(ready)

    def flush(self) -> str:
        """Release whatever is still held, at the end of the stream."""
        held, self._held = self._held, ""
        return self._release(held)

    def _release(self, text: str) -> str:
        validated = _MARKER.sub(self._validate, text)
        self.text += validated
        return validated

    def _validate(self, marker: re.Match[str]) -> str:
        kept = []
        for handle in _HANDLE.findall(marker.group(1)):
            if handle not in self._valid:
                self.violations += 1
                continue
            kept.append(handle)
            if handle not in self.cited:
                self.cited.append(handle)
        return "".join(f"[{handle}]" for handle in kept)


def sentinel_state(start: str) -> Literal["undecided", "refusal", "answer"]:
    """Whether the start of a reply is the refusal sentinel, is not, or cannot tell yet."""
    text = start.lstrip(_SENTINEL_LEAD)
    if text.startswith(SENTINEL):
        return "refusal"
    if SENTINEL.startswith(text):
        return "undecided"
    return "answer"


def sentinel_reason(reply: str) -> str:
    """The model's reason after the sentinel, without formatting."""
    text = reply.lstrip(_SENTINEL_LEAD)
    return text.removeprefix(SENTINEL).strip(_SENTINEL_LEAD)


@dataclass(frozen=True)
class Sentence:
    text: str
    """The sentence with its markers."""
    handles: tuple[str, ...]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_LEADING_MARKERS = re.compile(r"^((?:\s*\[S\d{1,2}\])+)")
MIN_SENTENCE_WORDS = 4
"""Shorter pieces (headings, list labels) are not counted as sentences."""


def sentences(text: str) -> list[Sentence]:
    """The validated answer split into sentences (and list items), each with the handles
    it cites. Markers placed after a sentence's full stop ("... erasure. [S1]") belong to
    that sentence."""
    pieces = [p for p in _SENTENCE_END.split(text) if p.strip()]
    merged: list[str] = []
    for piece in pieces:
        lead = _LEADING_MARKERS.match(piece)
        if lead and merged:
            merged[-1] += " " + lead.group(1).strip()
            piece = piece[lead.end() :]
        if piece.strip():
            merged.append(piece.strip())
    return [Sentence(s, tuple(dict.fromkeys(_HANDLE.findall(s)))) for s in merged]


def coverage(text: str) -> float | None:
    """The share of sentences with at least one citation; ``None`` without sentences."""
    counted = [
        s for s in sentences(text) if len(_MARKER.sub("", s.text).split()) >= MIN_SENTENCE_WORDS
    ]
    if not counted:
        return None
    return sum(bool(s.handles) for s in counted) / len(counted)
