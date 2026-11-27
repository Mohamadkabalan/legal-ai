"""What an LLM call cost, and the most it can cost, from the price table in the models config."""

from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal

import structlog

from lex.core.models_config import ModelPrice
from lex.llm.types import Attempt, LLMRequest

PER_MILLION = Decimal(1_000_000)

# Room for the message framing and for the instructions the APIs add to a prompt that
# asks for structured output. Measured overheads are far smaller.
PROMPT_OVERHEAD_TOKENS = 1024
MESSAGE_OVERHEAD_TOKENS = 16

logger = structlog.get_logger(__name__)


def cost_usd(prices: Mapping[str, ModelPrice], attempts: Iterable[Attempt]) -> Decimal:
    total = Decimal(0)
    for attempt in attempts:
        price = prices.get(attempt.model)
        if price is None:
            # The API reported a model the config does not price; count the dearest price.
            logger.warning("llm.unpriced_model", model=attempt.model)
            price = max(prices.values(), key=lambda p: (p.output, p.input))
        usage = attempt.usage
        total += (
            usage.input_tokens * price.input
            + usage.output_tokens * price.output
            + usage.cache_read_tokens * price.cache_read
            + usage.cache_write_tokens * price.cache_write
        )
    return total / PER_MILLION


def input_token_bound(request: LLMRequest, schema: str | None = None) -> int:
    """An upper bound on the request's input tokens, without asking the API to count them.

    Both providers' tokenizers work on bytes, and a token covers at least one byte, so a
    text has at most as many tokens as it has UTF-8 bytes. This overestimates English
    text about fourfold, which only matters near the spend cap.
    """
    texts = [request.system, *(message.content for message in request.messages), schema or ""]
    return (
        sum(len(text.encode()) for text in texts)
        + MESSAGE_OVERHEAD_TOKENS * len(request.messages)
        + PROMPT_OVERHEAD_TOKENS
    )


def worst_case_usd(
    prices: Mapping[str, ModelPrice], models: Sequence[str], input_tokens: int, max_tokens: int
) -> Decimal:
    """The most a call can cost when every model in its fallback chain runs.

    Each model reads the whole prompt, plus what the models before it wrote (a fallback
    continues a partial answer), and writes up to ``max_tokens``. Input is priced at the
    higher of the input and cache-write rates.
    """
    total = Decimal(0)
    carried = 0
    for model in models:
        price = prices[model]
        total += (input_tokens + carried) * max(price.input, price.cache_write)
        total += max_tokens * price.output
        carried += max_tokens
    return total / PER_MILLION
