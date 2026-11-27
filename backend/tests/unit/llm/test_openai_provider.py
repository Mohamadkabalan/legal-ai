"""The OpenAI adapter against a scripted HTTP transport: the real SDK, no network."""

from decimal import Decimal
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import BaseModel

from lex.llm.errors import LLMTimeoutError, OutputTruncatedError, ProviderError, RefusalError
from lex.llm.openai_provider import OpenAIProvider
from lex.llm.types import Done, LLMRequest, Message, StreamEvent, TextDelta
from tests.unit.llm.mock_http import Script, committed_config, committed_llm_config, sse, status

REQUEST = LLMRequest(
    role="rewrite",
    system="Rewrite the question.",
    messages=(Message(role="user", content="What is a DPIA?"),),
    prompt_version="test-1",
)
GENERATE = REQUEST.model_copy(update={"role": "generate"})


class Rewrite(BaseModel):
    standalone_question: str
    in_scope: bool


def provider(script: Script, *, max_retries: int = 3) -> OpenAIProvider:
    client = AsyncOpenAI(
        api_key="test-key",
        max_retries=max_retries,
        http_client=DefaultAsyncHttpxClient(transport=script.transport()),
    )
    return OpenAIProvider(client, committed_config("openai"), committed_llm_config().prices)


def output_message(item_id: str, phase: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": content,
    }


def output_text(value: str) -> dict[str, Any]:
    return {"type": "output_text", "text": value, "annotations": []}


def response_body(
    answer: list[dict[str, Any]], *, status: str = "completed", **extra: Any
) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6.2-sol",
        "status": status,
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            output_message("msg_c", "commentary", [output_text("Let me check. ")]),
            output_message("msg_1", "final_answer", answer),
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "incomplete_details": None,
        "error": None,
        "usage": {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 0},
            "output_tokens": 300,
            "output_tokens_details": {"reasoning_tokens": 120},
            "total_tokens": 1300,
        },
        **extra,
    }


ANSWER = output_text('{"standalone_question": "What is a DPIA under the GDPR?", "in_scope": true}')


async def test_structured_output_is_parsed_and_priced() -> None:
    script = Script([httpx2.Response(200, json=response_body([ANSWER]))])

    result = await provider(script).structured(REQUEST, Rewrite)

    assert result.output == Rewrite(
        standalone_question="What is a DPIA under the GDPR?", in_scope=True
    )
    completion = result.completion
    assert completion.text == ANSWER["text"]  # the commentary message is left out
    assert completion.request_id == "resp_1"
    usage = completion.usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (800, 200, 300)
    # 800 in at $2, 200 cached at $0.10, 300 out at $10.
    assert completion.cost_usd == Decimal("0.00462")


async def test_request_carries_effort_and_a_strict_schema_and_is_not_stored() -> None:
    script = Script([httpx2.Response(200, json=response_body([ANSWER]))])

    await provider(script).structured(REQUEST, Rewrite)

    body = script.body()
    assert body["model"] == "gpt-6.2-sol"
    assert body["instructions"] == "Rewrite the question."
    assert body["input"] == [{"role": "user", "content": "What is a DPIA?"}]
    assert body["reasoning"] == {"effort": "low"}
    assert body["max_output_tokens"] == 4000
    assert body["store"] is False
    assert body["text"]["format"]["strict"] is True
    assert not {"temperature", "top_p"} & body.keys()


@pytest.mark.parametrize(("code", "error_type"), [(429, "rate_limit_error"), (529, "overloaded")])
async def test_rate_limits_and_overload_are_retried(code: int, error_type: str) -> None:
    script = Script([status(code, error_type), httpx2.Response(200, json=response_body([ANSWER]))])

    result = await provider(script).structured(REQUEST, Rewrite)

    assert len(script.requests) == 2
    assert result.output.in_scope


async def test_a_timeout_is_retried_then_reported_with_unknown_cost() -> None:
    script = Script([httpx2.ReadTimeout("slow"), httpx2.ReadTimeout("slow")])

    with pytest.raises(LLMTimeoutError) as caught:
        await provider(script, max_retries=1).structured(REQUEST, Rewrite)

    assert len(script.requests) == 2
    assert caught.value.attempts is None


async def test_a_refusal_raises_with_its_cost() -> None:
    refusal = {"type": "refusal", "refusal": "I can't help with that."}
    script = Script([httpx2.Response(200, json=response_body([refusal]))])

    with pytest.raises(RefusalError, match="can't help") as caught:
        await provider(script).structured(REQUEST, Rewrite)

    assert caught.value.attempts is not None


async def test_hitting_max_output_tokens_raises() -> None:
    body = response_body(
        [], status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    script = Script([httpx2.Response(200, json=body)])

    with pytest.raises(OutputTruncatedError):
        await provider(script).structured(REQUEST, Rewrite)


def stream_events(final: dict[str, Any], *deltas: str) -> list[dict[str, Any]]:
    started = {**final, "status": "in_progress", "output": [], "usage": None}
    events: list[dict[str, Any]] = [{"type": "response.created", "response": started}]
    for index, (item_id, phase, texts) in enumerate(
        [("msg_c", "commentary", ["Let me check. "]), ("msg_1", "final_answer", list(deltas))]
    ):
        item = {**output_message(item_id, phase, []), "status": "in_progress"}
        events.append({"type": "response.output_item.added", "output_index": index, "item": item})
        events.append(
            {
                "type": "response.content_part.added",
                "output_index": index,
                "item_id": item_id,
                "content_index": 0,
                "part": output_text(""),
            }
        )
        events.extend(
            {
                "type": "response.output_text.delta",
                "output_index": index,
                "item_id": item_id,
                "content_index": 0,
                "delta": text,
                "logprobs": [],
            }
            for text in texts
        )
    terminal = "response.completed" if final["status"] == "completed" else "response.failed"
    events.append({"type": terminal, "response": final})
    return [{**event, "sequence_number": n} for n, event in enumerate(events)]


async def collect(events: Any) -> list[StreamEvent]:
    return [event async for event in events]


async def test_stream_yields_only_final_answer_deltas_then_the_completion() -> None:
    final = response_body([output_text("Art. 35 GDPR [S1].")])
    script = Script([sse(stream_events(final, "Art. 35 ", "GDPR [S1]."))])

    events = await collect(provider(script).stream(GENERATE))

    assert events[:2] == [TextDelta("Art. 35 "), TextDelta("GDPR [S1].")]
    done = events[2]
    assert isinstance(done, Done)
    assert done.completion.text == "Art. 35 GDPR [S1]."
    assert done.completion.cost_usd == Decimal("0.00462")
    assert script.body()["reasoning"] == {"effort": "medium"}


async def test_a_failed_stream_raises() -> None:
    failed = response_body([], status="failed", error={"code": "server_error", "message": "boom"})
    script = Script([sse(stream_events(failed, "Par"))])

    with pytest.raises(ProviderError, match="failed: boom"):
        await collect(provider(script).stream(GENERATE))
