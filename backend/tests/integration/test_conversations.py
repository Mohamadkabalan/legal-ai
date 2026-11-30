"""The conversation store against Postgres."""

import uuid
from decimal import Decimal

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.db.models import ChatMessage, Conversation
from lex.generation.memory import AssistantTurn, PostgresConversationStore, labelled
from lex.llm.types import Message

pytestmark = pytest.mark.integration


def turn(conversation_id: uuid.UUID, content: str, **fields: object) -> AssistantTurn:
    defaults: dict[str, object] = {
        "message_id": uuid.uuid4(),
        "conversation_id": conversation_id,
        "content": content,
        "standalone_query": "q",
        "sub_queries": ["q"],
        "retrieval": {"degraded": [], "gate": None, "context": []},
        "citations": [
            {
                "handle": "S1",
                "chunk_id": str(uuid.uuid4()),
                "citation_label": "Art. 17(1) GDPR",
                "cited_text_snapshot": "1. The data subject shall have the right ...",
            }
        ],
        "refusal_code": None,
        "error_code": None,
        "model": "claude-opus-5-5",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "cost_usd": Decimal("0.001"),
        "latency_ms": {"total": 1200.0},
        "request_id": "r1",
    }
    return AssistantTurn(**{**defaults, **fields})  # type: ignore[arg-type]


async def test_history_is_the_last_exchanges_with_citations_as_labels(engine: AsyncEngine) -> None:
    store = PostgresConversationStore(engine)
    conversation = await store.start(None)
    for n in range(4):
        await store.add_question(conversation, f"question {n}")
        await store.add_answer(turn(conversation, f"answer {n} [S1]."))
    await store.add_question(conversation, "question 4")
    await store.add_answer(turn(conversation, "provider down", error_code="provider_unavailable"))

    history = await store.history(conversation, 2)

    assert history == [
        Message(role="user", content="question 3"),
        Message(role="assistant", content="answer 3 (Art. 17(1) GDPR)."),
        Message(role="user", content="question 4"),
    ]


async def test_start_creates_a_conversation_once_and_keeps_a_given_id(engine: AsyncEngine) -> None:
    store = PostgresConversationStore(engine)
    given = uuid.uuid4()

    assert await store.start(given) == given
    assert await store.start(given) == given
    assert await store.history(given, 3) == []
    async with engine.connect() as conn:
        count = await conn.scalar(select(func.count()).select_from(Conversation))
    assert count == 1


async def test_an_answer_is_stored_with_its_record(engine: AsyncEngine) -> None:
    store = PostgresConversationStore(engine)
    conversation = await store.start(None)
    stored = turn(conversation, "Yes [S1].", refusal_code=None)

    await store.add_answer(stored)

    async with engine.connect() as conn:
        row = (
            await conn.execute(select(ChatMessage).where(ChatMessage.id == stored.message_id))
        ).one()
    assert row.citations[0]["cited_text_snapshot"].startswith("1. The data subject")
    assert row.cost_usd == Decimal("0.001")
    assert row.sub_queries == ["q"]


def test_labelled_drops_markers_it_cannot_name() -> None:
    citations = [{"handle": "S1", "citation_label": "Art. 5 GDPR"}]

    assert labelled("Lawful [S1][S2].", citations) == "Lawful (Art. 5 GDPR)."
