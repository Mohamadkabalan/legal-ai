"""``LLMClient``: how the rest of Lex calls an LLM.

Around any provider it adds, in this order:

1. the cache (optional): a hit returns the stored response and spends nothing;
2. the spend ledger (optional): each call reserves its worst-case cost first, and is
   settled with the actual cost, or keeps the reservation when the cost is unknown;
3. deadlines from the role's config: a total one, and for streams one for the first
   token of text;
4. one restart of a stream that broke after it opened but before any text arrived.
   Earlier failures were already retried by the SDK; later ones would duplicate text.

Every call logs one ``llm.call`` line with its tokens, cost and latency, and has a span
(``lex.<role>``) with OpenInference attributes; the provider SDK's own span nests under it.
A span is made current only around the awaits that reach the provider, never across a
``yield``, so a stream's span cannot leak into its consumer's context.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from typing import Any

import structlog
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode
from opentelemetry.util.types import AttributeValue
from pydantic import BaseModel

from lex.core.models_config import RoleConfig
from lex.core.telemetry import tracer
from lex.llm.base import LLMProvider
from lex.llm.cache import LLMCache, cache_key
from lex.llm.errors import LLMError, LLMTimeoutError, ProviderError
from lex.llm.ledger import Settlement, SpendLedger
from lex.llm.pricing import cost_usd, input_token_bound, worst_case_usd
from lex.llm.types import Completion, Done, LLMRequest, StreamEvent, Structured, TextDelta

logger = structlog.get_logger(__name__)


class _Meter:
    def __init__(self, span: Span) -> None:
        self.span = span
        self.completion: Completion | None = None


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        ledger: SpendLedger | None = None,
        cache: LLMCache | None = None,
        trace_content: bool = False,
    ) -> None:
        self.provider = provider
        self._ledger = ledger
        self._cache = cache
        self._trace_content = trace_content
        """Put prompts and answers on the spans (off by default: they may hold personal
        data)."""

    async def aclose(self) -> None:
        await self.provider.aclose()

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T], *, sample: int = 0
    ) -> Structured[T]:
        """One structured call. ``sample`` > 0 asks for a fresh answer to a request that
        may already be cached: it has its own cache entry, so repeating the same sample is
        still served from the cache (how judge self-consistency is measured)."""
        role = self.provider.config.roles[request.role]
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
        key = self._key("structured", request, role, schema_json, sample)
        hit = await self._cached(key, request)
        if hit is not None:
            completion, payload = hit
            return Structured(schema.model_validate(payload["output"]), completion)

        async with self._metered(request, role, schema_json) as meter:
            try:
                async with asyncio.timeout(role.timeout_s):
                    with trace.use_span(meter.span):
                        result = await self.provider.structured(request, schema)
            except TimeoutError as error:
                raise LLMTimeoutError(
                    f"{request.role} call took longer than {role.timeout_s} s", attempts=None
                ) from error
            meter.completion = result.completion
        await self._store(key, result.completion, result.output.model_dump(mode="json"))
        return result

    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        role = self.provider.config.roles[request.role]
        key = self._key("stream", request, role, None)
        hit = await self._cached(key, request)
        if hit is not None:
            completion, _ = hit
            yield TextDelta(completion.text)
            yield Done(completion)
            return

        loop = asyncio.get_running_loop()
        deadline = loop.time() + role.timeout_s
        for attempt in (1, 2):
            emitted = False
            try:
                async with self._metered(request, role, None) as meter:
                    first_token = role.first_token_timeout_s or role.timeout_s
                    first_token_by = min(deadline, loop.time() + first_token)
                    async with aclosing(self.provider.stream(request)) as events:
                        while True:
                            try:
                                async with asyncio.timeout_at(
                                    deadline if emitted else first_token_by
                                ):
                                    with trace.use_span(meter.span):
                                        event = await anext(events)
                            except StopAsyncIteration:
                                break
                            except TimeoutError as error:
                                waited = "the first token" if not emitted else "the answer"
                                raise LLMTimeoutError(
                                    f"{request.role} stream timed out waiting for {waited}",
                                    attempts=None,
                                    retryable=not emitted,
                                ) from error
                            if isinstance(event, TextDelta):
                                emitted = True
                                yield event
                            else:
                                meter.completion = event.completion
                    if meter.completion is None:
                        raise ProviderError(
                            "stream ended without a final message", status=None, attempts=None
                        )
            except LLMError as error:
                if emitted or attempt == 2 or not error.retryable or loop.time() >= deadline:
                    raise
                logger.warning("llm.stream_restart", role=request.role, error=str(error))
                continue
            await self._store(key, meter.completion, None)
            yield Done(meter.completion)
            return

    @asynccontextmanager
    async def _metered(
        self, request: LLMRequest, role: RoleConfig, schema_json: str | None
    ) -> AsyncIterator[_Meter]:
        """Reserve before the call, settle and log after it, whatever happens."""
        prices = self.provider.prices
        span = tracer.start_span(
            f"lex.{request.role}", attributes=self._request_attributes(request)
        )
        reservation = None
        if self._ledger is not None:
            models = (role.model, *self.provider.config.fallbacks)
            bound = input_token_bound(request, schema_json)
            try:
                reservation = await self._ledger.reserve(
                    request_id=structlog.contextvars.get_contextvars().get("request_id"),
                    purpose=request.role,
                    provider=self.provider.name,
                    model=role.model,
                    amount_usd=worst_case_usd(prices, models, bound, role.max_tokens),
                )
            except LLMError as error:
                span.set_attribute("error.type", error.code)
                span.set_status(StatusCode.ERROR, error.code)
                span.end()
                raise
        meter = _Meter(span)
        try:
            yield meter
        except BaseException as error:
            attempts = error.attempts if isinstance(error, LLMError) else None
            code = error.code if isinstance(error, LLMError) else type(error).__name__
            cost = None if attempts is None else cost_usd(prices, attempts)
            span.set_attribute("error.type", code)
            span.set_status(StatusCode.ERROR, code)
            span.end()
            logger.warning(
                "llm.call",
                role=request.role,
                provider=self.provider.name,
                model=role.model,
                status="failed",
                error=code,
                cost_usd=None if cost is None else float(cost),
                cost_known=cost is not None,
            )
            if reservation is not None and self._ledger is not None:
                settlement = Settlement(status="failed", cost_usd=cost, error=code)
                await asyncio.shield(self._ledger.settle(reservation, settlement))
            raise
        completion = meter.completion
        if completion is None:  # the caller sets it before leaving the block
            span.end()
            raise AssertionError("metered call finished without a completion")
        span.set_attributes(self._completion_attributes(completion))
        span.end()
        self._log(request, completion)
        if reservation is not None and self._ledger is not None:
            settlement = Settlement(
                status="completed",
                cost_usd=completion.cost_usd,
                served_model=completion.model,
                usage=completion.usage,
                latency_ms=completion.latency_ms,
            )
            await asyncio.shield(self._ledger.settle(reservation, settlement))

    def _key(
        self,
        kind: str,
        request: LLMRequest,
        role: RoleConfig,
        schema_json: str | None,
        sample: int = 0,
    ) -> str:
        parts: dict[str, Any] = {
            "kind": kind,
            "provider": self.provider.name,
            "model": role.model,
            "effort": role.effort,
            "max_tokens": role.max_tokens,
            "fallbacks": list(self.provider.config.fallbacks),
            "request": request.model_dump(mode="json"),
            "schema": schema_json,
        }
        if sample:  # left out for sample 0, so existing cache entries keep their keys
            parts["sample"] = sample
        return cache_key(**parts)

    async def _cached(
        self, key: str, request: LLMRequest
    ) -> tuple[Completion, dict[str, Any]] | None:
        if self._cache is None:
            return None
        payload = await self._cache.get(key)
        if payload is None:
            return None
        completion = Completion.model_validate(payload["completion"]).model_copy(
            update={"cached": True}
        )
        with tracer.start_as_current_span(
            f"lex.{request.role}", attributes=self._request_attributes(request)
        ) as span:
            span.set_attributes(self._completion_attributes(completion))
        self._log(request, completion)
        return completion, payload

    def _request_attributes(self, request: LLMRequest) -> dict[str, AttributeValue]:
        """OpenInference attributes of an LLM span, known before the call."""
        role = self.provider.config.roles[request.role]
        attributes: dict[str, AttributeValue] = {
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.LLM.value,
            SpanAttributes.LLM_PROVIDER: self.provider.name,
            SpanAttributes.LLM_MODEL_NAME: role.model,
            SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION: request.prompt_version,
            "lex.llm.role": request.role,
            "lex.llm.effort": role.effort,
        }
        if self._trace_content:
            attributes[SpanAttributes.INPUT_VALUE] = json.dumps(
                {"system": request.system, "messages": [m.model_dump() for m in request.messages]}
            )
            attributes[SpanAttributes.INPUT_MIME_TYPE] = "application/json"
        return attributes

    def _completion_attributes(self, completion: Completion) -> dict[str, AttributeValue]:
        """Token counts, cost and the serving model, once the call is done."""
        usage = completion.usage
        prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
        attributes: dict[str, AttributeValue] = {
            SpanAttributes.LLM_RESPONSE_MODEL_NAME: completion.model,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT: prompt,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: usage.cache_read_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: usage.cache_write_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: usage.output_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_TOTAL: prompt + usage.output_tokens,
            SpanAttributes.LLM_COST_TOTAL: float(completion.cost_usd),
            "lex.llm.cached": completion.cached,
            "lex.llm.latency_ms": completion.latency_ms,
        }
        if self._trace_content:
            attributes[SpanAttributes.OUTPUT_VALUE] = completion.text
        return attributes

    async def _store(self, key: str, completion: Completion, output: Any) -> None:
        if self._cache is not None:
            await self._cache.put(
                key, {"completion": completion.model_dump(mode="json"), "output": output}
            )

    def _log(self, request: LLMRequest, completion: Completion) -> None:
        usage = completion.usage
        logger.info(
            "llm.call",
            role=request.role,
            provider=self.provider.name,
            model=self.provider.config.roles[request.role].model,
            served_model=completion.model,
            status="completed",
            cached=completion.cached,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cost_usd=float(completion.cost_usd),
            latency_ms=completion.latency_ms,
            provider_request_id=completion.request_id,
        )
