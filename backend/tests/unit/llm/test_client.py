"""LLMClient with the fake provider: deadlines, restarts, the cache and the spend ledger."""

import uuid
from collections.abc import AsyncGenerator
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel

from lex.llm.cache import LLMCache
from lex.llm.client import LLMClient
from lex.llm.errors import (
    BudgetExhaustedError,
    LLMTimeoutError,
    ProviderError,
    RefusalError,
)
from lex.llm.fake import FAKE_MODEL, FAKE_PRICES, FakeLLM, fake_config
from lex.llm.ledger import Settlement
from lex.llm.pricing import input_token_bound, worst_case_usd
from lex.llm.types import Attempt, Done, LLMRequest, Message, StreamEvent, TextDelta, Usage

REQUEST = LLMRequest(
    role="generate",
    system="Answer from the sources.",
    messages=(Message(role="user", content="What is a DPIA?"),),
    prompt_version="test-1",
)


class Verdict(BaseModel):
    faithful: bool


class MemoryLedger:
    """Records reservations and settlements; refuses once ``cap`` would be passed."""

    def __init__(self, cap: Decimal = Decimal(100)) -> None:
        self.cap = cap
        self.reserved: dict[uuid.UUID, Decimal] = {}
        self.settled: dict[uuid.UUID, Settlement] = {}

    async def reserve(
        self,
        *,
        request_id: str | None,
        purpose: str,
        provider: str,
        model: str,
        amount_usd: Decimal,
    ) -> uuid.UUID:
        if self.spent() + amount_usd > self.cap:
            raise BudgetExhaustedError("cap reached")
        reservation = uuid.uuid4()
        self.reserved[reservation] = amount_usd
        return reservation

    async def settle(self, reservation: uuid.UUID, settlement: Settlement) -> None:
        self.settled[reservation] = settlement

    def spent(self) -> Decimal:
        total = Decimal(0)
        for reservation, amount in self.reserved.items():
            settlement = self.settled.get(reservation)
            cost = settlement.cost_usd if settlement else None
            total += amount if cost is None else cost
        return total

    def settlements(self) -> list[Settlement]:
        return [self.settled[r] for r in self.reserved]


async def collect(events: AsyncGenerator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


async def drain(events: AsyncGenerator[StreamEvent], seen: list[StreamEvent]) -> None:
    async for event in events:
        seen.append(event)


async def test_structured_call_is_reserved_at_worst_case_then_settled_at_cost() -> None:
    ledger = MemoryLedger()
    llm = LLMClient(FakeLLM(['{"faithful": true}']), ledger=ledger)

    result = await llm.structured(REQUEST, Verdict)

    assert result.output == Verdict(faithful=True)
    schema = '{"properties": {"faithful": {"title": "Faithful", "type": "boolean"}}, '
    schema += '"required": ["faithful"], "title": "Verdict", "type": "object"}'
    bound = input_token_bound(REQUEST, schema)
    [amount] = ledger.reserved.values()
    assert amount == worst_case_usd(FAKE_PRICES, [FAKE_MODEL], bound, 1000)
    [settlement] = ledger.settlements()
    assert settlement.status == "completed"
    assert settlement.cost_usd == result.completion.cost_usd
    assert settlement.served_model == FAKE_MODEL
    assert ledger.spent() == result.completion.cost_usd


async def test_no_call_is_made_when_the_budget_is_exhausted() -> None:
    fake = FakeLLM(['{"faithful": true}'])
    llm = LLMClient(fake, ledger=MemoryLedger(cap=Decimal(0)))

    with pytest.raises(BudgetExhaustedError):
        await llm.structured(REQUEST, Verdict)

    assert fake.requests == []


async def test_a_failure_with_known_cost_settles_at_that_cost() -> None:
    attempts = (Attempt(model=FAKE_MODEL, usage=Usage(input_tokens=1_000_000)),)
    refusal = RefusalError("declined", category="cyber", attempts=attempts)
    ledger = MemoryLedger()

    with pytest.raises(RefusalError):
        await LLMClient(FakeLLM([refusal]), ledger=ledger).structured(REQUEST, Verdict)

    [settlement] = ledger.settlements()
    assert (settlement.status, settlement.error) == ("failed", "provider_refusal")
    assert settlement.cost_usd == Decimal(1)


async def test_a_timeout_keeps_the_reservation_because_its_cost_is_unknown() -> None:
    ledger = MemoryLedger()
    fake = FakeLLM(['{"faithful": true}'], config=fake_config(timeout_s=0.05), delay_s=5)

    with pytest.raises(LLMTimeoutError, match=r"longer than 0\.05 s"):
        await LLMClient(fake, ledger=ledger).structured(REQUEST, Verdict)

    [settlement] = ledger.settlements()
    assert (settlement.status, settlement.cost_usd) == ("failed", None)
    assert ledger.spent() == sum(ledger.reserved.values())


async def test_stream_yields_deltas_then_done_after_settling() -> None:
    ledger = MemoryLedger()

    events = await collect(
        LLMClient(FakeLLM(["Art. 35 GDPR [S1]."]), ledger=ledger).stream(REQUEST)
    )

    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Art. ", "35 ", "GDPR ", "[S1]."]
    done = events[-1]
    assert isinstance(done, Done)
    assert done.completion.text == "Art. 35 GDPR [S1]."
    [settlement] = ledger.settlements()
    assert settlement.status == "completed"


async def test_a_stream_that_breaks_before_any_text_is_restarted_once() -> None:
    broken = ProviderError("overloaded", status=None, attempts=None, retryable=True)
    fake = FakeLLM([broken, "Answer."])
    ledger = MemoryLedger()

    events = await collect(LLMClient(fake, ledger=ledger).stream(REQUEST))

    assert events[0] == TextDelta("Answer.")
    assert len(fake.requests) == 2
    # Each attempt has its own reservation; the broken one keeps it (cost unknown).
    first, second = ledger.settlements()
    assert (first.status, first.cost_usd) == ("failed", None)
    assert second.status == "completed"


async def test_a_second_break_is_not_restarted() -> None:
    broken = ProviderError("overloaded", status=None, attempts=None, retryable=True)
    fake = FakeLLM([broken, broken, "never"])

    with pytest.raises(ProviderError):
        await collect(LLMClient(fake).stream(REQUEST))

    assert len(fake.requests) == 2


async def test_errors_the_sdk_already_retried_are_not_restarted() -> None:
    fake = FakeLLM([ProviderError("529", status=529, attempts=()), "never"])

    with pytest.raises(ProviderError):
        await collect(LLMClient(fake).stream(REQUEST))

    assert len(fake.requests) == 1


class BreaksAfterText(FakeLLM):
    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        self.requests.append(request)
        yield TextDelta("Partial ")
        raise ProviderError("connection reset", status=None, attempts=None, retryable=True)


async def test_a_stream_that_breaks_after_text_is_not_restarted() -> None:
    fake = BreaksAfterText()
    seen: list[StreamEvent] = []

    with pytest.raises(ProviderError):
        await drain(LLMClient(fake).stream(REQUEST), seen)

    assert seen == [TextDelta("Partial ")]
    assert len(fake.requests) == 1


async def test_waiting_too_long_for_the_first_token_restarts_then_times_out() -> None:
    config = fake_config(timeout_s=5, first_token_timeout_s=0.05)
    fake = FakeLLM(["late", "late"], config=config, delay_s=5)

    with pytest.raises(LLMTimeoutError, match="waiting for the first token"):
        await collect(LLMClient(fake).stream(REQUEST))

    assert len(fake.requests) == 2


async def test_no_restart_once_the_whole_deadline_has_passed() -> None:
    fake = FakeLLM(["late", "late"], config=fake_config(timeout_s=0.05), delay_s=5)

    with pytest.raises(LLMTimeoutError):
        await collect(LLMClient(fake).stream(REQUEST))

    assert len(fake.requests) == 1


async def test_a_cache_hit_returns_the_identical_response_and_spends_nothing(
    tmp_path: Path,
) -> None:
    cache = LLMCache(tmp_path / "llm.sqlite")
    fake = FakeLLM(['{"faithful": false}', "Answer [S1]."])
    ledger = MemoryLedger()
    llm = LLMClient(fake, ledger=ledger, cache=cache)
    first = await llm.structured(REQUEST, Verdict)
    first_stream = await collect(llm.stream(REQUEST))
    reservations = len(ledger.reserved)

    again = await LLMClient(fake, ledger=ledger, cache=cache).structured(REQUEST, Verdict)
    again_stream = await collect(LLMClient(fake, ledger=ledger, cache=cache).stream(REQUEST))

    assert again.output == first.output
    assert again.completion == first.completion.model_copy(update={"cached": True})
    first_done, again_done = first_stream[-1], again_stream[-1]
    assert isinstance(first_done, Done)
    assert isinstance(again_done, Done)
    assert again_stream[0] == TextDelta("Answer [S1].")
    assert again_done.completion.text == first_done.completion.text
    assert again_done.completion.cached
    assert len(fake.requests) == 2  # no new provider calls
    assert len(ledger.reserved) == reservations  # and no new spend


async def test_a_changed_prompt_version_misses_the_cache(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "llm.sqlite")
    fake = FakeLLM(['{"faithful": true}', '{"faithful": false}'])
    llm = LLMClient(fake, cache=cache)

    await llm.structured(REQUEST, Verdict)
    changed = await llm.structured(REQUEST.model_copy(update={"prompt_version": "test-2"}), Verdict)

    assert changed.output == Verdict(faithful=False)
    assert not changed.completion.cached
