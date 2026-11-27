"""OpenAI models, through the official SDK's Responses API.

Responses are not stored at OpenAI (``store=False``): questions can contain personal
data. Only the final answer counts as text; messages a model marks as commentary are
left out.
"""

import time
from collections.abc import AsyncGenerator, Mapping

import openai
from openai import AsyncOpenAI
from openai.types.responses import EasyInputMessageParam, Response, ResponseInputParam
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


class OpenAIProvider:
    name = "openai"

    def __init__(
        self, client: AsyncOpenAI, config: ProviderConfig, prices: Mapping[str, ModelPrice]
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
            response = await self._client.responses.parse(
                model=role.model,
                instructions=request.system,
                input=_input(request),
                text_format=schema,
                reasoning={"effort": role.effort},
                max_output_tokens=role.max_tokens,
                store=False,
                timeout=role.timeout_s,
            )
        except openai.APIError as error:
            raise _translate(error, opened=False) from error
        except ValidationError as error:
            # The SDK parses while it reads the response, so its usage is lost.
            raise InvalidOutputError(
                f"output does not match {schema.__name__}: {error.error_count()} errors",
                attempts=None,
            ) from error
        completion = self._completion(response, started)
        _check_status(response, completion)
        if response.output_parsed is None:
            raise InvalidOutputError(
                "no structured output in the response", attempts=completion.attempts
            )
        return Structured(response.output_parsed, completion)

    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        role = self._config.roles[request.role]
        started = time.monotonic()
        opened = False
        response: Response | None = None
        commentary: set[str] = set()
        try:
            async with self._client.responses.stream(
                model=role.model,
                instructions=request.system,
                input=_input(request),
                reasoning={"effort": role.effort},
                max_output_tokens=role.max_tokens,
                store=False,
                timeout=_read_timeout(role),
            ) as stream:
                opened = True
                async for event in stream:
                    if event.type == "response.output_item.added":
                        if event.item.type == "message" and event.item.phase == "commentary":
                            commentary.add(event.item.id)
                    elif event.type == "response.output_text.delta":
                        if event.item_id not in commentary:
                            yield TextDelta(event.delta)
                    elif (
                        event.type == "response.completed"
                        or event.type == "response.incomplete"
                        or event.type == "response.failed"
                    ):
                        response = event.response
        except openai.APIError as error:
            raise _translate(error, opened=opened) from error
        if response is None:
            raise ProviderError(
                "OpenAI stream ended without a final response", status=None, attempts=None
            )
        completion = self._completion(response, started)
        _check_status(response, completion)
        yield Done(completion)

    def _completion(self, response: Response, started: float) -> Completion:
        attempts = (Attempt(model=response.model, usage=_usage(response)),)
        return Completion(
            text=_final_text(response),
            model=response.model,
            attempts=attempts,
            cost_usd=cost_usd(self._prices, attempts),
            latency_ms=round((time.monotonic() - started) * 1000),
            request_id=response.id,
        )


def _input(request: LLMRequest) -> ResponseInputParam:
    return [EasyInputMessageParam(role=m.role, content=m.content) for m in request.messages]


def _read_timeout(role: RoleConfig) -> float:
    # For a stream, the SDK timeout bounds each wait for data, not the whole call; the
    # client enforces the deadlines.
    return role.first_token_timeout_s or role.timeout_s


def _usage(response: Response) -> Usage:
    usage = response.usage
    if usage is None:
        return Usage()
    # OpenAI counts cache reads and writes inside input_tokens.
    cached = usage.input_tokens_details.cached_tokens
    written = usage.input_tokens_details.cache_write_tokens
    return Usage(
        input_tokens=max(usage.input_tokens - cached - written, 0),
        output_tokens=usage.output_tokens,
        cache_read_tokens=cached,
        cache_write_tokens=written,
    )


def _answer_parts(response: Response) -> list[tuple[str, str]]:
    """(type, text) of each content part of the final-answer messages."""
    parts = []
    for item in response.output:
        if item.type == "message" and item.phase != "commentary":
            for part in item.content:
                if part.type == "output_text":
                    parts.append(("text", part.text))
                elif part.type == "refusal":
                    parts.append(("refusal", part.refusal))
    return parts


def _final_text(response: Response) -> str:
    return "".join(text for kind, text in _answer_parts(response) if kind == "text")


def _check_status(response: Response, completion: Completion) -> None:
    refusals = [text for kind, text in _answer_parts(response) if kind == "refusal"]
    if refusals:
        raise RefusalError(
            f"{response.model} declined: {refusals[0]}", category=None, attempts=completion.attempts
        )
    if response.status == "completed":
        return
    reason = response.incomplete_details.reason if response.incomplete_details else None
    if reason == "max_output_tokens":
        raise OutputTruncatedError(
            f"output reached max_output_tokens on {response.model}", attempts=completion.attempts
        )
    if reason == "content_filter":
        raise RefusalError(
            f"{response.model} output was filtered",
            category="content_filter",
            attempts=completion.attempts,
        )
    detail = response.error.message if response.error else reason
    raise ProviderError(
        f"OpenAI response {response.status}: {detail}", status=None, attempts=completion.attempts
    )


def _translate(error: openai.APIError, *, opened: bool) -> LLMError:
    """Map an SDK error. Before a stream opens, the SDK has already retried; HTTP errors
    are not billed. After it opens, the cost of what ran is unknown."""
    attempts = None if opened else ()
    if isinstance(error, openai.APITimeoutError):
        return LLMTimeoutError(f"OpenAI API timed out: {error}", attempts=None, retryable=opened)
    if isinstance(error, openai.APIConnectionError):
        return ProviderError(
            f"OpenAI API unreachable: {error}", status=None, attempts=None, retryable=opened
        )
    status = error.status_code if isinstance(error, openai.APIStatusError) else None
    return ProviderError(
        f"OpenAI API error: {error.message}", status=status, attempts=attempts, retryable=opened
    )
