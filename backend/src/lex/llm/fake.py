"""A scripted provider for tests: no network, predictable replies, usage and cost."""

import asyncio
import re
from collections import deque
from collections.abc import AsyncGenerator, Iterable, Mapping
from decimal import Decimal

from pydantic import BaseModel

from lex.core.models_config import ROLES, ModelPrice, ProviderConfig, RoleConfig
from lex.llm.errors import LLMError
from lex.llm.pricing import cost_usd
from lex.llm.types import (
    Attempt,
    Completion,
    Done,
    LLMRequest,
    StreamEvent,
    Structured,
    TextDelta,
    Usage,
)

FAKE_MODEL = "fake-model"

type Reply = str | BaseModel | LLMError


def fake_config(
    *, max_tokens: int = 1000, timeout_s: float = 5.0, first_token_timeout_s: float | None = None
) -> ProviderConfig:
    role = RoleConfig(
        model=FAKE_MODEL,
        effort="low",
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        first_token_timeout_s=first_token_timeout_s,
    )
    return ProviderConfig(roles=dict.fromkeys(ROLES, role))


FAKE_PRICES = {
    FAKE_MODEL: ModelPrice(
        input=Decimal(1), output=Decimal(2), cache_read=Decimal("0.1"), cache_write=Decimal(1)
    )
}


class FakeLLM:
    """Answers each call with the next reply: a JSON string or model instance for
    ``structured``, text for ``stream`` (streamed word by word), or an error to raise.

    Usage counts words: the system prompt and messages in, the reply out.
    """

    name = "fake"

    def __init__(
        self,
        replies: Iterable[Reply] = (),
        *,
        config: ProviderConfig | None = None,
        prices: Mapping[str, ModelPrice] = FAKE_PRICES,
        delay_s: float = 0.0,
    ) -> None:
        self.replies = deque(replies)
        self.requests: list[LLMRequest] = []
        self.delay_s = delay_s
        """Wait this long before answering, or before the first delta of a stream."""
        self._config = config or fake_config()
        self._prices = prices

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def prices(self) -> Mapping[str, ModelPrice]:
        return self._prices

    async def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Structured[T]:
        reply = await self._next(request)
        output = reply if isinstance(reply, schema) else schema.model_validate_json(str(reply))
        return Structured(output, self._completion(request, output.model_dump_json()))

    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        text = str(await self._next(request))
        for word in re.findall(r"\S+\s*", text):
            yield TextDelta(word)
        yield Done(self._completion(request, text))

    async def aclose(self) -> None:
        pass

    async def _next(self, request: LLMRequest) -> str | BaseModel:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("FakeLLM has no reply left for this call")
        reply = self.replies.popleft()
        await asyncio.sleep(self.delay_s)
        if isinstance(reply, LLMError):
            raise reply
        return reply

    def _completion(self, request: LLMRequest, text: str) -> Completion:
        prompt = " ".join([request.system, *(m.content for m in request.messages)])
        attempts = (
            Attempt(
                model=FAKE_MODEL,
                usage=Usage(input_tokens=len(prompt.split()), output_tokens=len(text.split())),
            ),
        )
        return Completion(
            text=text,
            model=FAKE_MODEL,
            attempts=attempts,
            cost_usd=cost_usd(self._prices, attempts),
            latency_ms=round(self.delay_s * 1000),
            request_id=f"fake-{len(self.requests)}",
        )
