"""Pipeline events as server-sent events."""

import json
import uuid
from datetime import date
from decimal import Decimal

from fastapi.sse import format_sse_event

from lex.api.routes.query import to_sse
from lex.generation.events import (
    Answer,
    Citation,
    Delta,
    Done,
    Failure,
    Meta,
    Refusal,
    SourceRef,
    Sources,
)
from lex.llm.types import Usage

SOURCE = SourceRef(
    handle="S1",
    chunk_id=uuid.UUID(int=1),
    citation_label="Art. 17(3) GDPR",
    path="GDPR > Art. 17",
    document="GDPR",
    kind="article",
    version_date=date(2016, 5, 4),
    official_url="https://eur-lex.europa.eu/x",
    snippet="3. Paragraphs 1 and 2 shall not apply…",
)


def wire(event: object) -> tuple[str | None, object]:
    sse = to_sse(event)  # type: ignore[arg-type]
    raw = format_sse_event(
        data_str=json.dumps(sse.model_dump(mode="json")["data"]), event=sse.event
    )
    assert raw.endswith(b"\n\n")
    return sse.event, sse.model_dump(mode="json")["data"]


def test_meta_and_sources() -> None:
    meta = Meta("r1", uuid.UUID(int=2), uuid.UUID(int=3), "standalone", ("a", "b"), ("rerank",))

    assert wire(meta) == (
        "meta",
        {
            "request_id": "r1",
            "conversation_id": str(uuid.UUID(int=2)),
            "message_id": str(uuid.UUID(int=3)),
            "standalone_query": "standalone",
            "sub_queries": ["a", "b"],
            "degraded": ["rerank"],
        },
    )
    event, data = wire(Sources((SOURCE,)))
    assert event == "sources"
    assert data == [
        {
            "handle": "S1",
            "chunk_id": str(uuid.UUID(int=1)),
            "citation_label": "Art. 17(3) GDPR",
            "path": "GDPR > Art. 17",
            "document": "GDPR",
            "kind": "article",
            "version_date": "2016-05-04",
            "official_url": "https://eur-lex.europa.eu/x",
            "snippet": "3. Paragraphs 1 and 2 shall not apply…",
        }
    ]


def test_delta_refusal_and_done() -> None:
    assert wire(Delta("Yes [S1].")) == ("delta", {"text": "Yes [S1]."})
    event, data = wire(Refusal("low_confidence", "Not close enough.", (SOURCE,)))
    assert event == "refusal"
    assert data["code"] == "low_confidence"  # type: ignore[index]
    answer = Answer(
        text="Yes [S1].",
        segments=(),
        citations=(Citation("S1", uuid.UUID(int=1), "Art. 17(3) GDPR"),),
        coverage=1.0,
        citation_violations=0,
        regenerated=False,
    )
    done = Done(
        answer, None, Usage(input_tokens=10, output_tokens=5), Decimal("0.0123"), {"total": 1.0}
    )

    event, data = wire(done)

    assert event == "done"
    assert data == {
        "refusal": None,
        "citations": [
            {"handle": "S1", "chunk_id": str(uuid.UUID(int=1)), "citation_label": "Art. 17(3) GDPR"}
        ],
        "coverage": 1.0,
        "citation_violations": 0,
        "regenerated": False,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        },
        "cost_usd": 0.0123,
        "latency_ms": {"total": 1.0},
        "model": None,
    }


def test_failures_get_a_public_message_not_the_internal_one() -> None:
    assert wire(Failure("budget_exhausted", "ledger: $5 spent")) == (
        "error",
        {
            "code": "budget_exhausted",
            "message": "Lex has reached its spending limit for today. Please try again tomorrow.",
        },
    )
    assert wire(Failure("provider_unavailable", "529 from api.anthropic.com"))[1] == {
        "code": "provider_unavailable",
        "message": "Lex could not finish this answer. Please try again in a moment.",
    }
