"""``POST /query``: an answer as server-sent events (PLAN.md, sections 6.5 and 7).

Checks that can fail before any work (readiness, today's budget, the conversation's
length) run as a dependency, so they return a JSON error with a status code; once the
stream has started, a failure arrives as an ``error`` event. Events, in order: ``meta``,
then ``sources`` and ``delta``s (``reset`` before a regenerated answer) or a ``refusal``,
and finally ``done``, or ``error``.
"""

import hashlib
import uuid
from collections.abc import AsyncIterable
from dataclasses import asdict
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Body, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lex.api.deps import api_error, get_services, rate_limited
from lex.api.services import Services
from lex.generation.events import (
    Delta,
    Done,
    Event,
    Failure,
    Meta,
    Refusal,
    Reset,
    SourceRef,
    Sources,
)
from lex.generation.pipeline import AnswerPipeline
from lex.ingest.sources import Regulation
from lex.retrieval.config import ChunkKind, Filters

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["answers"])

FAILURE_MESSAGES = {
    "budget_exhausted": "Lex has reached its spending limit for today. Please try again tomorrow."
}
DEFAULT_FAILURE_MESSAGE = "Lex could not finish this answer. Please try again in a moment."


class ArticleRange(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: int = Field(alias="from", ge=1)
    to: int = Field(ge=1)


class QueryFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    regulations: list[Regulation] = []
    article_range: ArticleRange | None = None
    unit_kinds: list[ChunkKind] = []

    def to_filters(self) -> Filters:
        article_range = self.article_range
        return Filters(
            regulations=tuple(self.regulations),
            kinds=tuple(self.unit_kinds),
            article_range=(article_range.from_, article_range.to) if article_range else None,
        )


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    conversation_id: uuid.UUID | None = None
    filters: QueryFilters = QueryFilters()

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("the question is empty")
        return value.strip()


_Body = Annotated[QueryRequest, Body()]


async def preflight(
    body: _Body, services: Annotated[Services, Depends(get_services)]
) -> AnswerPipeline:
    """Refuse, with a status code, what cannot start: no models or key yet, today's
    budget spent, or a conversation that already has its maximum of questions."""
    if services.answerer is None:
        raise api_error(503, "not_ready", "Lex is starting or has no LLM configured.")
    if await services.ledger.spent_today() >= services.ledger.cap_usd:
        raise api_error(503, "budget_exhausted", FAILURE_MESSAGES["budget_exhausted"])
    limit = services.settings.max_questions_per_conversation
    if (
        body.conversation_id is not None
        and await services.store.question_count(body.conversation_id) >= limit
    ):
        raise api_error(
            409,
            "conversation_full",
            f"A conversation holds at most {limit} questions; start a new one.",
        )
    return services.answerer


@router.post(
    "/query",
    response_class=EventSourceResponse,
    dependencies=[Depends(rate_limited("query"))],
)
async def query(
    body: _Body, answerer: Annotated[AnswerPipeline, Depends(preflight)]
) -> AsyncIterable[ServerSentEvent]:
    """Answer a question, streamed as server-sent events."""
    outcome: dict[str, Any] = {}
    try:
        async for event in answerer.answer(
            body.question, conversation_id=body.conversation_id, filters=body.filters.to_filters()
        ):
            outcome.update(_outcome(event))
            yield to_sse(event)
    finally:
        logger.info(
            "query.done",
            question_sha256=hashlib.sha256(body.question.encode()).hexdigest(),
            question_length=len(body.question),
            **outcome,
        )


def to_sse(event: Event) -> ServerSentEvent:
    match event:
        case Meta():
            return ServerSentEvent(event="meta", data=asdict(event))
        case Sources():
            return ServerSentEvent(event="sources", data=[_source(s) for s in event.sources])
        case Delta():
            return ServerSentEvent(event="delta", data={"text": event.text})
        case Reset():
            return ServerSentEvent(event="reset", data={"reason": event.reason})
        case Refusal():
            return ServerSentEvent(
                event="refusal",
                data={
                    "code": event.code,
                    "message": event.message,
                    "nearest_sources": [_source(s) for s in event.nearest_sources],
                },
            )
        case Done():
            answer = event.answer
            return ServerSentEvent(
                event="done",
                data={
                    "refusal": event.refusal,
                    "citations": [
                        {
                            "handle": c.handle,
                            "chunk_id": c.chunk_id,
                            "citation_label": c.citation_label,
                        }
                        for c in (answer.citations if answer else ())
                    ],
                    "coverage": answer.coverage if answer else None,
                    "citation_violations": answer.citation_violations if answer else 0,
                    "regenerated": answer.regenerated if answer else False,
                    "usage": event.usage.model_dump(),
                    "cost_usd": float(event.cost_usd),
                    "latency_ms": event.latency_ms,
                    "model": event.model,
                },
            )
        case Failure():
            message = FAILURE_MESSAGES.get(event.code, DEFAULT_FAILURE_MESSAGE)
            return ServerSentEvent(event="error", data={"code": event.code, "message": message})


def _source(source: SourceRef) -> dict[str, Any]:
    return asdict(source)


def _outcome(event: Event) -> dict[str, Any]:
    """What the access log records about the answer: never the question's text."""
    match event:
        case Meta():
            return {"conversation_id": str(event.conversation_id), "degraded": list(event.degraded)}
        case Refusal():
            return {"refusal_code": event.code}
        case Failure():
            return {"error_code": event.code}
        case Done():
            return {
                "input_tokens": event.usage.input_tokens,
                "output_tokens": event.usage.output_tokens,
                "cost_usd": float(event.cost_usd),
                "latency_ms": event.latency_ms,
                "citations": len(event.answer.citations) if event.answer else 0,
            }
    return {}
