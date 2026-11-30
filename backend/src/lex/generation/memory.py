"""Conversation memory (PLAN.md, section 6.4): the turns of a conversation, kept in Postgres.

Only the rewrite sees earlier turns: the last ``HISTORY_EXCHANGES`` exchanges, so it can
turn "and what are the exceptions?" into a standalone question. An earlier answer is shown
with its ``[S#]`` markers replaced by the citation labels they stood for, since handles
mean nothing outside their own turn. The generator never sees earlier answers.

Each assistant turn is stored with what produced it (standalone query, retrieval, gate,
citations with a snapshot of the cited text, usage, cost, latency), so an old answer can
still be shown, and audited, after the corpus changes.
"""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.db.models import ChatMessage, Conversation
from lex.llm.types import Message

HISTORY_EXCHANGES = 3
"""Question-and-answer pairs the rewrite sees."""

_MARKER = re.compile(r"\[(S\d{1,2})\]")


@dataclass(frozen=True)
class AssistantTurn:
    """An assistant message as stored: an answer, a refusal or a failure."""

    message_id: uuid.UUID
    conversation_id: uuid.UUID
    content: str
    standalone_query: str | None
    sub_queries: Sequence[str] | None
    retrieval: dict[str, Any] | None
    citations: list[dict[str, Any]] | None
    """``[{handle, chunk_id, citation_label, cited_text_snapshot}]``."""
    refusal_code: str | None
    error_code: str | None
    model: str | None
    usage: dict[str, int] | None
    cost_usd: Decimal | None
    latency_ms: dict[str, float] | None
    request_id: str | None


class ConversationStore(Protocol):
    async def start(self, conversation_id: uuid.UUID | None) -> uuid.UUID:
        """Return the conversation's ID, creating the conversation if it does not exist."""
        ...

    async def history(self, conversation_id: uuid.UUID, exchanges: int) -> list[Message]:
        """The last ``exchanges`` question-and-answer pairs, oldest first, as the rewrite
        sees them."""
        ...

    async def add_question(self, conversation_id: uuid.UUID, question: str) -> None: ...

    async def add_answer(self, turn: AssistantTurn) -> None: ...


def labelled(content: str, citations: Sequence[dict[str, Any]] | None) -> str:
    """An answer with each ``[S#]`` replaced by ``(citation label)``."""
    labels = {c["handle"]: c["citation_label"] for c in citations or ()}
    return _MARKER.sub(lambda m: f"({labels[m.group(1)]})" if m.group(1) in labels else "", content)


class PostgresConversationStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def start(self, conversation_id: uuid.UUID | None) -> uuid.UUID:
        conversation_id = conversation_id or uuid.uuid4()
        async with self._engine.begin() as conn:
            await conn.execute(
                pg_insert(Conversation)
                .values(id=conversation_id)
                .on_conflict_do_update(
                    index_elements=[Conversation.id], set_={"last_active_at": func.now()}
                )
            )
        return conversation_id

    async def history(self, conversation_id: uuid.UUID, exchanges: int) -> list[Message]:
        async with self._engine.connect() as conn:
            rows = (
                await conn.execute(
                    select(ChatMessage.role, ChatMessage.content, ChatMessage.citations)
                    .where(
                        ChatMessage.conversation_id == conversation_id,
                        ChatMessage.error_code.is_(None),
                    )
                    .order_by(ChatMessage.created_at.desc(), ChatMessage.role)
                    .limit(2 * exchanges)
                )
            ).all()
        turns = [
            Message(
                role="assistant" if row.role == "assistant" else "user",
                content=labelled(row.content, row.citations)
                if row.role == "assistant"
                else row.content,
            )
            for row in reversed(rows)
        ]
        # Start at a question, so the rewrite always sees whole exchanges.
        while turns and turns[0].role != "user":
            turns.pop(0)
        return turns

    async def question_count(self, conversation_id: uuid.UUID) -> int:
        async with self._engine.connect() as conn:
            count = await conn.scalar(
                select(func.count())
                .select_from(ChatMessage)
                .where(ChatMessage.conversation_id == conversation_id, ChatMessage.role == "user")
            )
        return int(count or 0)

    async def delete_idle(self, days: int) -> int:
        """Delete conversations idle for more than ``days`` days, with their messages and
        feedback (data minimisation, PLAN.md section 4). Returns how many were deleted."""
        async with self._engine.begin() as conn:
            result = await conn.execute(
                delete(Conversation)
                .where(Conversation.last_active_at < func.now() - timedelta(days=days))
                .returning(Conversation.id)
            )
            return len(result.all())

    async def add_question(self, conversation_id: uuid.UUID, question: str) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(ChatMessage).values(
                    id=uuid.uuid4(), conversation_id=conversation_id, role="user", content=question
                )
            )

    async def add_answer(self, turn: AssistantTurn) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(ChatMessage).values(
                    id=turn.message_id,
                    conversation_id=turn.conversation_id,
                    role="assistant",
                    content=turn.content,
                    standalone_query=turn.standalone_query,
                    sub_queries=list(turn.sub_queries) if turn.sub_queries is not None else None,
                    retrieval=turn.retrieval,
                    citations=turn.citations,
                    refusal_code=turn.refusal_code,
                    error_code=turn.error_code,
                    model=turn.model,
                    usage=turn.usage,
                    cost_usd=turn.cost_usd,
                    latency_ms=turn.latency_ms,
                    request_id=turn.request_id,
                )
            )
            await conn.execute(
                update(Conversation)
                .where(Conversation.id == turn.conversation_id)
                .values(last_active_at=func.now())
            )
