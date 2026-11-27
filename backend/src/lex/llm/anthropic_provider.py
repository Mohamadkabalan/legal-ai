"""Claude, through the official SDK's Messages API.

Every call goes through the beta namespace because server-side fallback (a declined
request retried on another model in the same call) is a beta. Thinking is always on
for Claude Opus 5.5; ``effort`` is the only control, and no sampling parameters are
sent (API version 2026-10-21 rejects them).
"""

import time
from collections.abc import AsyncGenerator, Mapping

import anthropic
from anthropic import AsyncAnthropic, omit, transform_schema
from anthropic.types.beta import (
    BetaAssistantMessageParam,
    BetaFallbackParam,
    BetaMessage,
    BetaMessageParam,
    BetaUserMessageParam,
)
from pydantic import BaseModel, ValidationError

from lex.core.models_config import ModelPrice, ProviderConfig, RoleConfig
from lex.llm.errors import (
    InvalidOutputError,
    LLMError,
    LLMTimeoutError,
    OutputTruncatedError,
    ProviderError,
    RefusalError,
)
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

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self, client: AsyncAnthropic, config: ProviderConfig, prices: Mapping[str, ModelPrice]
    ) -> None:
        self._client = client
        self._config = config
        self._prices = prices

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def prices(self) -> Mapping[str, ModelPrice]:
        return self._prices

    async def aclose(self) -> None:
        await self._client.close()

    async def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Structured[T]:
        role = self._config.roles[request.role]
        started = time.monotonic()
        try:
            message = await self._client.beta.messages.create(
                model=role.model,
                max_tokens=role.max_tokens,
                system=request.system,
                messages=_messages(request),
                output_config={
                    "effort": role.effort,
                    "format": {"type": "json_schema", "schema": transform_schema(schema)},
                },
                betas=self._betas(),
                fallbacks=self._fallbacks(),
                timeout=role.timeout_s,
            )
        except anthropic.APIError as error:
            raise _translate(error, opened=False) from error
        completion = self._completion(message, message._request_id, started)
        _check_stop(message, completion)
        try:
            output = schema.model_validate_json(completion.text)
        except ValidationError as error:
            raise InvalidOutputError(
                f"output does not match {schema.__name__}: {error.error_count()} errors",
                attempts=completion.attempts,
            ) from error
        return Structured(output, completion)

    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        role = self._config.roles[request.role]
        started = time.monotonic()
        opened = False
        try:
            async with self._client.beta.messages.stream(
                model=role.model,
                max_tokens=role.max_tokens,
                system=request.system,
                messages=_messages(request),
                output_config={"effort": role.effort},
                betas=self._betas(),
                fallbacks=self._fallbacks(),
                timeout=_read_timeout(role),
            ) as stream:
                opened = True
                async for event in stream:
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        yield TextDelta(event.delta.text)
                message = await stream.get_final_message()
                request_id = stream.request_id
        except anthropic.APIError as error:
            raise _translate(error, opened=opened) from error
        completion = self._completion(message, request_id, started)
        _check_stop(message, completion)
        yield Done(completion)

    def _betas(self) -> list[str] | anthropic.Omit:
        return [FALLBACK_BETA] if self._config.fallbacks else omit

    def _fallbacks(self) -> list[BetaFallbackParam] | anthropic.Omit:
        if not self._config.fallbacks:
            return omit
        fallbacks: list[BetaFallbackParam] = [{"model": model} for model in self._config.fallbacks]
        return fallbacks

    def _completion(
        self, message: BetaMessage, request_id: str | None, started: float
    ) -> Completion:
        attempts = _attempts(message)
        return Completion(
            text="".join(block.text for block in message.content if block.type == "text"),
            model=message.model,
            attempts=attempts,
            cost_usd=cost_usd(self._prices, attempts),
            latency_ms=round((time.monotonic() - started) * 1000),
            request_id=request_id,
        )


def _messages(request: LLMRequest) -> list[BetaMessageParam]:
    return [
        BetaUserMessageParam(role="user", content=m.content)
        if m.role == "user"
        else BetaAssistantMessageParam(role="assistant", content=m.content)
        for m in request.messages
    ]


def _read_timeout(role: RoleConfig) -> float:
    # For a stream, the SDK timeout bounds each wait for data, not the whole call; the
    # client enforces the deadlines.
    return role.first_token_timeout_s or role.timeout_s


def _attempts(message: BetaMessage) -> tuple[Attempt, ...]:
    usage = message.usage
    if not usage.iterations:
        return (
            Attempt(
                model=message.model,
                usage=Usage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_input_tokens or 0,
                    cache_write_tokens=usage.cache_creation_input_tokens or 0,
                ),
            ),
        )
    # With a fallback, the top-level usage covers only the model that answered; each
    # model's run is an iteration. Lex uses neither compaction nor the advisor tool, the
    # other kinds of iteration.
    return tuple(
        Attempt(
            model=item.model or message.model,
            usage=Usage(
                input_tokens=item.input_tokens,
                output_tokens=item.output_tokens,
                cache_read_tokens=item.cache_read_input_tokens,
                cache_write_tokens=item.cache_creation_input_tokens,
            ),
        )
        for item in usage.iterations
        if item.type in ("message", "fallback_message")
    )


def _check_stop(message: BetaMessage, completion: Completion) -> None:
    match message.stop_reason:
        case "end_turn" | "stop_sequence":
            return
        case "refusal":
            # Branch on the stop reason only; the details are informational and may be absent.
            details = message.stop_details
            raise RefusalError(
                f"{message.model} declined"
                + (f": {details.explanation}" if details and details.explanation else ""),
                category=details.category if details else None,
                attempts=completion.attempts,
            )
        case "max_tokens":
            raise OutputTruncatedError(
                f"output reached max_tokens on {message.model}", attempts=completion.attempts
            )
        case other:
            raise InvalidOutputError(
                f"unexpected stop reason {other!r}", attempts=completion.attempts
            )


def _translate(error: anthropic.APIError, *, opened: bool) -> LLMError:
    """Map an SDK error. Before a stream opens, the SDK has already retried; HTTP errors
    are not billed. After it opens, the cost of what ran is unknown."""
    attempts = None if opened else ()
    if isinstance(error, anthropic.APITimeoutError):
        return LLMTimeoutError(f"Anthropic API timed out: {error}", attempts=None, retryable=opened)
    if isinstance(error, anthropic.APIConnectionError):
        return ProviderError(
            f"Anthropic API unreachable: {error}", status=None, attempts=None, retryable=opened
        )
    status = error.status_code if isinstance(error, anthropic.APIStatusError) else None
    return ProviderError(
        f"Anthropic API error: {error.message}", status=status, attempts=attempts, retryable=opened
    )
