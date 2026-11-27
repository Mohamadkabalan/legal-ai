"""The spend ledger on a real Postgres: the cap holds under concurrency."""

import asyncio
import uuid
from decimal import Decimal

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.db.models import LlmCall
from lex.llm.client import LLMClient
from lex.llm.errors import BudgetExhaustedError
from lex.llm.fake import FakeLLM
from lex.llm.ledger import PostgresSpendLedger, Settlement
from lex.llm.types import LLMRequest, Message

pytestmark = pytest.mark.integration


async def reserve(ledger: PostgresSpendLedger, amount: str) -> uuid.UUID:
    return await ledger.reserve(
        request_id="req-1",
        purpose="generate",
        provider="fake",
        model="fake-model",
        amount_usd=Decimal(amount),
    )


async def test_concurrent_reservations_never_exceed_the_cap(engine: AsyncEngine) -> None:
    ledger = PostgresSpendLedger(engine, daily_cap_usd=Decimal("1.00"))

    results = await asyncio.gather(
        *(reserve(ledger, "0.03") for _ in range(50)), return_exceptions=True
    )

    granted = [r for r in results if not isinstance(r, BaseException)]
    refused = [r for r in results if isinstance(r, BudgetExhaustedError)]
    assert (len(granted), len(refused)) == (33, 17)
    async with engine.connect() as conn:
        total = await conn.scalar(select(func.sum(LlmCall.reserved_usd)))
    assert total == Decimal("0.99")


async def test_settling_replaces_the_reservation_with_the_cost(engine: AsyncEngine) -> None:
    ledger = PostgresSpendLedger(engine, daily_cap_usd=Decimal("1.00"))
    reservation = await reserve(ledger, "0.50")

    await ledger.settle(reservation, Settlement(status="completed", cost_usd=Decimal("0.1")))

    await reserve(ledger, "0.85")  # 0.10 spent + 0.85 fits
    with pytest.raises(BudgetExhaustedError, match=r"\$0\.950000 is spent or reserved"):
        await reserve(ledger, "0.10")


async def test_a_call_of_unknown_cost_keeps_its_reservation(engine: AsyncEngine) -> None:
    ledger = PostgresSpendLedger(engine, daily_cap_usd=Decimal("1.00"))
    reservation = await reserve(ledger, "0.60")

    await ledger.settle(reservation, Settlement(status="failed", cost_usd=None, error="timeout"))

    async with engine.connect() as conn:
        row = (await conn.execute(select(LlmCall.status, LlmCall.cost_usd))).one()
    assert tuple(row) == ("failed", Decimal("0.600000"))
    with pytest.raises(BudgetExhaustedError):
        await reserve(ledger, "0.50")


async def test_only_todays_spend_counts(engine: AsyncEngine) -> None:
    ledger = PostgresSpendLedger(engine, daily_cap_usd=Decimal("1.00"))
    yesterday = await reserve(ledger, "0.90")
    await ledger.settle(yesterday, Settlement(status="completed", cost_usd=Decimal("0.9")))
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE llm_calls SET created_at = now() - interval '1 day'"))

    await reserve(ledger, "0.90")


async def test_the_client_records_each_call(engine: AsyncEngine) -> None:
    ledger = PostgresSpendLedger(engine, daily_cap_usd=Decimal("1.00"))
    llm = LLMClient(FakeLLM(["Art. 35 GDPR [S1]."]), ledger=ledger)
    request = LLMRequest(
        role="generate",
        system="Answer from the sources.",
        messages=(Message(role="user", content="What is a DPIA?"),),
        prompt_version="test-1",
    )

    events = [event async for event in llm.stream(request)]

    async with engine.connect() as conn:
        row = (await conn.execute(select(LlmCall.__table__))).one()
    assert (row.purpose, row.provider, row.model, row.served_model, row.status) == (
        "generate",
        "fake",
        "fake-model",
        "fake-model",
        "completed",
    )
    assert (row.input_tokens, row.output_tokens) == (8, 4)
    assert row.cost_usd == Decimal("0.000016")  # 8 in at $1/MTok, 4 out at $2/MTok
    assert row.reserved_usd > row.cost_usd
    assert len(events) == 5
