"""The Anthropic adapter against a scripted HTTP transport: the real SDK, no network."""

from decimal import Decimal
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from pydantic import BaseModel

from lex.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from lex.llm.errors import (
    InvalidOutputError,
    LLMTimeoutError,
    OutputTruncatedError,
    ProviderError,
    RefusalError,
)
from lex.llm.types import Done, LLMRequest, Message, StreamEvent, TextDelta
from tests.unit.llm.mock_http import Script, committed_config, committed_llm_config, sse, status

REQUEST = LLMRequest(
    role="rewrite",
    system="Rewrite the question.",
    messages=(Message(role="user", content="What is a DPIA?"),),
    prompt_version="test-1",
)


class Rewrite(BaseModel):
    standalone_question: str
    in_scope: bool


def provider(script: Script, *, max_retries: int = 3, **role: Any) -> AnthropicProvider:
    client = AsyncAnthropic(
        api_key="test-key",
        max_retries=max_retries,
        http_client=DefaultAsyncHttpxClient(transport=script.transport()),
    )
    config = committed_config("anthropic", **role)
    return AnthropicProvider(client, config, committed_llm_config().prices)


def message(
    content: list[dict[str, Any]],
    *,
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    model: str = "claude-opus-5-5",
    **extra: Any,
) -> httpx2.Response:
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 1200, "output_tokens": 300},
        **extra,
    }
    return httpx2.Response(200, json=body, headers={"request-id": "req_123"})


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


ANSWER = text('{"standalone_question": "What is a DPIA under the GDPR?", "in_scope": true}')


async def test_structured_output_is_parsed_and_priced() -> None:
    script = Script([message([{"type": "thinking", "thinking": "", "signature": "s"}, ANSWER])])

    result = await provider(script).structured(REQUEST, Rewrite)

    assert result.output == Rewrite(
        standalone_question="What is a DPIA under the GDPR?", in_scope=True
    )
    completion = result.completion
    assert completion.model == "claude-opus-5-5"
    assert completion.request_id == "req_123"
    # 1,200 input tokens at $4/MTok plus 300 output tokens at $20/MTok.
    assert completion.cost_usd == Decimal("0.0108")


async def test_request_carries_effort_schema_and_fallbacks_and_no_sampling_parameters() -> None:
    script = Script([message([ANSWER])])

    await provider(script).structured(REQUEST, Rewrite)

    body = script.body()
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 4000
    assert body["system"] == "Rewrite the question."
    assert body["messages"] == [{"role": "user", "content": "What is a DPIA?"}]
    assert body["output_config"]["effort"] == "low"
    schema = body["output_config"]["format"]["schema"]
    assert schema["required"] == ["standalone_question", "in_scope"]
    assert schema["additionalProperties"] is False
    assert body["fallbacks"] == [{"model": "claude-opus-5"}]
    assert script.requests[0].headers["anthropic-beta"] == FALLBACK_BETA
    assert not {"temperature", "top_p", "top_k", "thinking"} & body.keys()


async def test_a_fallback_answer_is_priced_per_model_that_ran() -> None:
    iterations = [
        {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000,
         "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"type": "fallback_message", "model": "claude-opus-5", "input_tokens": 1000,
         "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    ]  # fmt: skip
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-5"}}  # fmt: skip
    usage = {"input_tokens": 1000, "output_tokens": 500, "iterations": iterations}
    script = Script([message([fallback, ANSWER], usage=usage, model="claude-opus-5")])

    completion = (await provider(script).structured(REQUEST, Rewrite)).completion

    assert completion.model == "claude-opus-5"
    assert [a.model for a in completion.attempts] == ["claude-opus-5-5", "claude-opus-5"]
    # 1,000 in at $4; then 1,000 in at $5 and 500 out at $25.
    assert completion.cost_usd == Decimal("0.0215")


@pytest.mark.parametrize(
    ("code", "error_type"), [(429, "rate_limit_error"), (529, "overloaded_error")]
)
async def test_rate_limits_and_overload_are_retried(code: int, error_type: str) -> None:
    script = Script([status(code, error_type), message([ANSWER])])

    result = await provider(script).structured(REQUEST, Rewrite)

    assert len(script.requests) == 2
    assert result.output.in_scope


async def test_retries_are_bounded_and_the_error_says_nothing_was_billed() -> None:
    script = Script([status(529, "overloaded_error")] * 3)

    with pytest.raises(ProviderError) as caught:
        await provider(script, max_retries=2).structured(REQUEST, Rewrite)

    assert len(script.requests) == 3
    assert (caught.value.status, caught.value.attempts) == (529, ())


async def test_a_bad_request_is_not_retried() -> None:
    script = Script([status(400, "invalid_request_error")])

    with pytest.raises(ProviderError) as caught:
        await provider(script).structured(REQUEST, Rewrite)

    assert len(script.requests) == 1
    assert caught.value.status == 400


async def test_a_timeout_is_retried_then_reported_with_unknown_cost() -> None:
    script = Script([httpx2.ReadTimeout("slow"), httpx2.ReadTimeout("slow")])

    with pytest.raises(LLMTimeoutError) as caught:
        await provider(script, max_retries=1).structured(REQUEST, Rewrite)

    assert len(script.requests) == 2
    assert caught.value.attempts is None


async def test_a_refusal_raises_with_its_category_and_cost() -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": "Declined."}
    script = Script([message([], stop_reason="refusal", stop_details=details)])

    with pytest.raises(RefusalError, match="declined: Declined") as caught:
        await provider(script).structured(REQUEST, Rewrite)

    assert caught.value.category == "cyber"
    assert caught.value.attempts is not None
    assert caught.value.attempts[0].usage.input_tokens == 1200


async def test_hitting_max_tokens_raises() -> None:
    script = Script([message([text('{"standalone_q')], stop_reason="max_tokens")])

    with pytest.raises(OutputTruncatedError):
        await provider(script).structured(REQUEST, Rewrite)


async def test_output_that_does_not_match_the_schema_raises() -> None:
    script = Script([message([text('{"standalone_question": 3}')])])

    with pytest.raises(InvalidOutputError, match="does not match Rewrite"):
        await provider(script).structured(REQUEST, Rewrite)


def stream_events(*deltas: str, stop_reason: str = "end_turn") -> list[dict[str, Any]]:
    start = {
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 7000, "output_tokens": 1},
        },
    }  # fmt: skip
    return [
        start,
        {"type": "content_block_start", "index": 0, "content_block": text("")},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": d}}
            for d in deltas
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 800},
        },
        {"type": "message_stop"},
    ]


async def collect(events: Any) -> list[StreamEvent]:
    return [event async for event in events]


async def drain(events: Any, seen: list[StreamEvent]) -> None:
    async for event in events:
        seen.append(event)


GENERATE = REQUEST.model_copy(update={"role": "generate"})


async def test_stream_yields_deltas_then_the_priced_completion() -> None:
    script = Script([sse(stream_events("Art. 35 ", "GDPR [S1]."), {"request-id": "req_9"})])

    events = await collect(provider(script).stream(GENERATE))

    assert events[:2] == [TextDelta("Art. 35 "), TextDelta("GDPR [S1].")]
    done = events[2]
    assert isinstance(done, Done)
    assert done.completion.text == "Art. 35 GDPR [S1]."
    assert done.completion.request_id == "req_9"
    # 7,000 in at $4 plus 800 out at $20.
    assert done.completion.cost_usd == Decimal("0.044")
    body = script.body()
    assert body["stream"] is True
    assert body["output_config"] == {"effort": "medium"}
    assert body["max_tokens"] == 16000


async def test_stream_opening_errors_are_retried_by_the_sdk() -> None:
    script = Script([status(529, "overloaded_error"), sse(stream_events("Hi"))])

    events = await collect(provider(script).stream(GENERATE))

    assert len(script.requests) == 2
    assert events[0] == TextDelta("Hi")


async def test_a_stream_that_breaks_after_opening_is_retryable_with_unknown_cost() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    script = Script([sse([stream_events()[0], error])])

    with pytest.raises(ProviderError) as caught:
        await collect(provider(script).stream(GENERATE))

    assert caught.value.retryable
    assert caught.value.attempts is None


async def test_a_refusal_mid_stream_raises_after_the_partial_text() -> None:
    script = Script([sse(stream_events("Partial", stop_reason="refusal"))])
    seen: list[StreamEvent] = []

    with pytest.raises(RefusalError):
        await drain(provider(script).stream(GENERATE), seen)

    assert seen == [TextDelta("Partial")]
