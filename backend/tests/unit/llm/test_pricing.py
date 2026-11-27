from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lex.core.models_config import ModelPrice
from lex.llm.pricing import (
    MESSAGE_OVERHEAD_TOKENS,
    PROMPT_OVERHEAD_TOKENS,
    cost_usd,
    input_token_bound,
    worst_case_usd,
)
from lex.llm.types import Attempt, LLMRequest, Message, Usage

PRICES = {
    "a": ModelPrice(
        input=Decimal(4), output=Decimal(20), cache_read=Decimal("0.2"), cache_write=Decimal(5)
    ),
    "b": ModelPrice(
        input=Decimal(5), output=Decimal(25), cache_read=Decimal("0.5"), cache_write=Decimal("6.25")
    ),
}


def test_cost_adds_every_kind_of_token_for_every_attempt() -> None:
    attempts = [
        Attempt(
            model="a",
            usage=Usage(
                input_tokens=1000, output_tokens=100, cache_read_tokens=2000, cache_write_tokens=10
            ),
        ),
        Attempt(model="b", usage=Usage(input_tokens=1000, output_tokens=200)),
    ]

    # In millionths of a dollar, model a costs 4000 + 2000 + 400 + 50 and b 5000 + 5000.
    assert cost_usd(PRICES, attempts) == Decimal("0.01645")


def test_an_unpriced_model_is_charged_at_the_dearest_price() -> None:
    attempts = [Attempt(model="new-model", usage=Usage(output_tokens=1000))]

    assert cost_usd(PRICES, attempts) == Decimal("0.025")


def test_input_bound_counts_utf8_bytes_plus_overheads() -> None:
    request = LLMRequest(
        role="generate",
        system="abc",
        messages=(Message(role="user", content="é"),),  # 2 bytes
        prompt_version="v1",
    )

    assert input_token_bound(request, schema="{}") == (
        3 + 2 + 2 + MESSAGE_OVERHEAD_TOKENS + PROMPT_OVERHEAD_TOKENS
    )


def test_worst_case_runs_the_whole_fallback_chain() -> None:
    # a: 1000 in at max(4, 5) + 100 out at 20 = 7000;
    # b: (1000 + 100) in at max(5, 6.25) + 100 out at 25 = 9375.
    assert worst_case_usd(PRICES, ["a", "b"], 1000, 100) == Decimal("0.016375")
    assert worst_case_usd(PRICES, ["a"], 1000, 100) == Decimal("0.007")


usage_within = st.builds(
    lambda total, cached, written, output: Usage(
        input_tokens=total - cached - written,
        cache_read_tokens=cached,
        cache_write_tokens=written,
        output_tokens=output,
    ),
    total=st.integers(1000, 1000),
    cached=st.integers(0, 500),
    written=st.integers(0, 500),
    output=st.integers(0, 100),
)


@given(first=usage_within, second=usage_within)
def test_worst_case_covers_any_usage_within_the_limits(first: Usage, second: Usage) -> None:
    # A fallback's prompt may include the partial answer of the declined model.
    second = second.model_copy(update={"input_tokens": second.input_tokens + 100})
    attempts = [Attempt(model="a", usage=first), Attempt(model="b", usage=second)]

    assert cost_usd(PRICES, attempts) <= worst_case_usd(PRICES, ["a", "b"], 1000, 100)


@pytest.mark.parametrize("model", ["a", "b"])
def test_worst_case_of_one_model_covers_a_call_that_uses_every_token(model: str) -> None:
    usage = Usage(input_tokens=1000, output_tokens=100)

    assert cost_usd(PRICES, [Attempt(model=model, usage=usage)]) <= worst_case_usd(
        PRICES, [model], 1000, 100
    )
