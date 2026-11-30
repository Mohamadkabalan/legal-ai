"""The run budget never lets reservations and spend together pass the cap."""

import asyncio
from decimal import Decimal

import pytest

from lex.evals.budget import RunBudget
from lex.llm.client import LLMClient
from lex.llm.errors import BudgetExhaustedError
from lex.llm.fake import FakeLLM
from lex.llm.ledger import Settlement
from lex.llm.types import LLMRequest, Message


async def reserve(budget: RunBudget, amount: str) -> object:
    return await budget.reserve(
        request_id=None, purpose="dataset", provider="fake", model="m", amount_usd=Decimal(amount)
    )


async def test_settled_calls_count_at_their_cost_and_unknown_costs_at_the_reservation() -> None:
    budget = RunBudget(Decimal(1))
    first = await reserve(budget, "0.6")
    await budget.settle(first, Settlement(status="completed", cost_usd=Decimal("0.1")))  # type: ignore[arg-type]
    second = await reserve(budget, "0.6")
    await budget.settle(second, Settlement(status="failed", cost_usd=None))  # type: ignore[arg-type]

    assert budget.spent_usd == Decimal("0.7")
    with pytest.raises(BudgetExhaustedError, match=r"capped at \$1 \(--max-cost-usd\)"):
        await reserve(budget, "0.31")


async def test_concurrent_reservations_never_pass_the_cap() -> None:
    budget = RunBudget(Decimal(1))

    outcomes = await asyncio.gather(
        *(reserve(budget, "0.3") for _ in range(10)), return_exceptions=True
    )

    assert sum(not isinstance(o, Exception) for o in outcomes) == 3


async def test_the_client_stops_before_a_call_that_could_pass_the_cap() -> None:
    llm = LLMClient(FakeLLM(["hello"]), ledger=RunBudget(Decimal("0.000001")))
    request = LLMRequest(
        role="dataset",
        system="s",
        messages=(Message(role="user", content="hi"),),
        prompt_version="t",
    )

    with pytest.raises(BudgetExhaustedError):
        async for _ in llm.stream(request):
            pass
