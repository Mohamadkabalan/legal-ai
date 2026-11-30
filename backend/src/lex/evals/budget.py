"""The spend cap of one eval run (``--max-cost-usd``; PLAN.md, section 8.8).

An in-memory ``SpendLedger``: like the daily cap of the API, every call reserves its
worst-case cost first, so the run's spend can never pass the cap even with calls running
concurrently; a call that would pass it raises ``BudgetExhaustedError`` and the run stops.
Calls served from the LLM cache never reach the ledger.
"""

import asyncio
import uuid
from decimal import Decimal

from lex.llm.errors import BudgetExhaustedError
from lex.llm.ledger import Settlement


class RunBudget:
    def __init__(self, cap_usd: Decimal) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = Decimal(0)
        """Settled calls at their cost; failed calls of unknown cost at their reservation."""
        self._reserved: dict[uuid.UUID, Decimal] = {}
        self._lock = asyncio.Lock()

    async def reserve(
        self,
        *,
        request_id: str | None,
        purpose: str,
        provider: str,
        model: str,
        amount_usd: Decimal,
    ) -> uuid.UUID:
        async with self._lock:
            committed = self.spent_usd + sum(self._reserved.values(), Decimal(0))
            if committed + amount_usd > self.cap_usd:
                raise BudgetExhaustedError(
                    f"this run is capped at ${self.cap_usd} (--max-cost-usd): ${committed:.4f} "
                    f"is spent or reserved, and the next {purpose} call could cost up to "
                    f"${amount_usd:.4f}"
                )
            reservation = uuid.uuid4()
            self._reserved[reservation] = amount_usd
            return reservation

    async def settle(self, reservation: uuid.UUID, settlement: Settlement) -> None:
        async with self._lock:
            reserved = self._reserved.pop(reservation)
            self.spent_usd += reserved if settlement.cost_usd is None else settlement.cost_usd
