"""The hard daily spend cap: every LLM call reserves its worst-case cost first.

``reserve`` holds a transaction-scoped advisory lock while it adds up today's spend
(UTC) and inserts the reservation, so concurrent callers are serialised and their
reservations together never exceed the cap. ``settle`` then replaces the reservation
with the actual cost. A call whose cost is unknown (a timeout, a broken stream, a
crash before settling) keeps its reservation, so the cap holds in every case.
"""

import uuid
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal
from typing import Literal, Protocol

from sqlalchemy import case, func, insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.db.models import LlmCall
from lex.llm.errors import BudgetExhaustedError
from lex.llm.types import Usage

LOCK_KEY = 0x6C6578_0002  # "lex", lock 2: the spend ledger
MICRO_USD = Decimal("0.000001")

# Today's spend: reservations at their worst case, settled calls at their cost.
_SPENT_TODAY = select(
    func.coalesce(
        func.sum(
            case((LlmCall.status == "reserved", LlmCall.reserved_usd), else_=LlmCall.cost_usd)
        ),
        0,
    )
).where(LlmCall.created_at >= func.date_trunc("day", func.now(), "UTC"))


@dataclass(frozen=True)
class Settlement:
    status: Literal["completed", "failed"]
    cost_usd: Decimal | None
    """None when the cost is unknown: the reservation stands as the cost."""
    served_model: str | None = None
    usage: Usage | None = None
    latency_ms: int | None = None
    error: str | None = None


class SpendLedger(Protocol):
    async def reserve(
        self,
        *,
        request_id: str | None,
        purpose: str,
        provider: str,
        model: str,
        amount_usd: Decimal,
    ) -> uuid.UUID:
        """Record a reservation, or raise ``BudgetExhaustedError`` if it would pass the cap."""
        ...

    async def settle(self, reservation: uuid.UUID, settlement: Settlement) -> None: ...


class PostgresSpendLedger:
    def __init__(self, engine: AsyncEngine, daily_cap_usd: Decimal) -> None:
        self._engine = engine
        self._cap = daily_cap_usd

    async def reserve(
        self,
        *,
        request_id: str | None,
        purpose: str,
        provider: str,
        model: str,
        amount_usd: Decimal,
    ) -> uuid.UUID:
        amount = amount_usd.quantize(MICRO_USD, rounding=ROUND_CEILING)
        reservation = uuid.uuid4()
        async with self._engine.begin() as conn:
            await conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": LOCK_KEY})
            spent = Decimal(await conn.scalar(_SPENT_TODAY) or 0)
            if spent + amount > self._cap:
                raise BudgetExhaustedError(
                    f"today's LLM spend is capped at ${self._cap}: ${spent} is spent or "
                    f"reserved, and this call could cost up to ${amount}"
                )
            await conn.execute(
                insert(LlmCall).values(
                    id=reservation,
                    request_id=request_id,
                    purpose=purpose,
                    provider=provider,
                    model=model,
                    status="reserved",
                    reserved_usd=amount,
                )
            )
        return reservation

    async def spent_today(self) -> Decimal:
        """Today's spend (UTC): settled calls at their cost, open reservations at theirs."""
        async with self._engine.connect() as conn:
            return Decimal(await conn.scalar(_SPENT_TODAY) or 0)

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    async def settle(self, reservation: uuid.UUID, settlement: Settlement) -> None:
        usage = settlement.usage
        cost = (
            LlmCall.reserved_usd
            if settlement.cost_usd is None
            else settlement.cost_usd.quantize(MICRO_USD, rounding=ROUND_HALF_EVEN)
        )
        async with self._engine.begin() as conn:
            await conn.execute(
                update(LlmCall)
                .where(LlmCall.id == reservation, LlmCall.status == "reserved")
                .values(
                    status=settlement.status,
                    cost_usd=cost,
                    served_model=settlement.served_model,
                    input_tokens=usage.input_tokens if usage else None,
                    output_tokens=usage.output_tokens if usage else None,
                    cache_read_tokens=usage.cache_read_tokens if usage else None,
                    cache_write_tokens=usage.cache_write_tokens if usage else None,
                    latency_ms=settlement.latency_ms,
                    error=settlement.error,
                )
            )
