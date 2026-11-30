"""What the answer pipeline emits, in order (PLAN.md, section 6.5).

A run emits ``Meta``, then either a ``Refusal`` or ``Sources`` followed by ``Delta``
events (with a ``Reset`` before a regenerated answer, and a ``Refusal`` if generation
refuses), and ends with ``Done``, or with ``Failure`` when something broke. The API turns
these into server-sent events; the eval harness and ``lex ask`` consume them directly.
"""

import uuid
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from lex.llm.types import Completion, Usage

RefusalCode = Literal["out_of_scope", "low_confidence", "no_support", "provider_refusal"]


@dataclass(frozen=True)
class SourceRef:
    """A chunk given to the model, as the client shows it."""

    handle: str
    chunk_id: uuid.UUID
    citation_label: str
    path: str
    document: str
    kind: str
    version_date: date
    official_url: str
    snippet: str


@dataclass(frozen=True)
class Meta:
    request_id: str
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    """The assistant message this run produces."""
    standalone_query: str
    sub_queries: tuple[str, ...]
    degraded: tuple[str, ...]


@dataclass(frozen=True)
class Sources:
    sources: tuple[SourceRef, ...]


@dataclass(frozen=True)
class Delta:
    text: str
    """Validated text: any ``[S#]`` marker in it names one of the sources."""


@dataclass(frozen=True)
class Reset:
    """Discard the text streamed so far: the answer is being regenerated."""

    reason: str


@dataclass(frozen=True)
class Refusal:
    code: RefusalCode
    message: str
    nearest_sources: tuple[SourceRef, ...] = ()


@dataclass(frozen=True)
class Citation:
    handle: str
    chunk_id: uuid.UUID
    citation_label: str


@dataclass(frozen=True)
class Segment:
    """One sentence (or list item) of the answer and the chunks it cites."""

    text: str
    chunk_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True)
class Answer:
    text: str
    """The validated answer with its ``[S#]`` markers."""
    segments: tuple[Segment, ...]
    citations: tuple[Citation, ...]
    """Each cited source once, in the order first cited."""
    coverage: float | None
    """The share of sentences with at least one citation."""
    citation_violations: int
    """Markers dropped because they named no source given to the model."""
    regenerated: bool


@dataclass(frozen=True)
class Done:
    answer: Answer | None
    """``None`` when the run ended in a refusal."""
    refusal: RefusalCode | None
    usage: Usage
    cost_usd: Decimal
    latency_ms: dict[str, float] = field(default_factory=dict)
    """``rewrite``, ``retrieve``, ``rerank``, ``ttft`` (to the first delta) and ``total``,
    for the stages that ran."""
    model: str | None = None
    """The model that served the answer."""
    completions: tuple[Completion, ...] = ()
    """Every LLM call of the run (rewrite, generation, regeneration), with whether it came
    from the cache: the eval harness reports spend and live latency from them."""


@dataclass(frozen=True)
class Failure:
    """The run could not finish: the budget is exhausted, the provider or the search
    failed. ``code`` is ``budget_exhausted``, ``retrieval_failed`` or an LLM error code."""

    code: str
    message: str


type Event = Meta | Sources | Delta | Reset | Refusal | Done | Failure
