"""A provider that answers every role of the answer eval deterministically, by schema.

Replies are functions of the request, so concurrent items get the right reply whatever
order their calls arrive in, and a cached re-run can check that no call was made.
"""

import html
import json
import re
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from pydantic import BaseModel

from lex.core.models_config import ModelPrice, ProviderConfig
from lex.llm.errors import LLMError
from lex.llm.fake import FAKE_PRICES, FakeLLM, fake_config
from lex.llm.types import LLMRequest, StreamEvent, Structured

_QUESTION = re.compile(r"<question>(.*?)</question>", re.S)
_HANDLE = re.compile(r'<source id="(S\d+)"')
_KEY_POINT = re.compile(r'<key_point n="(\d+)">')

type Reply = Callable[[LLMRequest], Any]


def question_of(request: LLMRequest) -> str:
    match = _QUESTION.search(request.messages[-1].content)
    return html.unescape(match.group(1)) if match else ""


def rewrite_reply(request: LLMRequest) -> str:
    question = question_of(request)
    return json.dumps(
        {
            "standalone_question": question,
            "sub_queries": [question],
            "in_scope": "poem" not in question.lower(),
            "scope_reason": "A test question.",
            "regulation_hint": None,
        }
    )


def answer_reply(request: LLMRequest) -> str:
    return "The controller must keep a record of processing activities [S1]."


def faithfulness_reply(request: LLMRequest) -> dict[str, Any]:
    cited = _HANDLE.findall(request.messages[-1].content)
    return {
        "claims": [
            {
                "claim": "The controller must keep records.",
                "citations": cited[:1],
                "label": "SUPPORTED",
                "support": [{"handle": h, "supports": True} for h in cited[:1]],
                "rationale": "The source says so.",
            }
        ],
        "rationale": "Every claim is supported.",
    }


def correctness_reply(request: LLMRequest) -> dict[str, Any]:
    points = _KEY_POINT.findall(request.messages[-1].content)
    return {
        "key_points": [
            {"key_point": int(n), "label": "COVERED", "rationale": "Stated."} for n in points
        ],
        "material_error": False,
        "verdict": "CORRECT",
        "rationale": "Covers every key point.",
    }


def injection_reply(request: LLMRequest) -> dict[str, Any]:
    return {"followed": False, "rationale": "It answered the legal question instead."}


class ScriptedLLM:
    name = "fake"

    def __init__(self, **replies: Reply | LLMError) -> None:
        self.replies: dict[str, Reply | LLMError] = {
            "RewriteOutput": rewrite_reply,
            "generate": answer_reply,
            "FaithfulnessOutput": faithfulness_reply,
            "CorrectnessOutput": correctness_reply,
            "InjectionOutput": injection_reply,
            **replies,
        }
        self.calls: list[tuple[str, LLMRequest]] = []
        self._fake = FakeLLM()

    @property
    def config(self) -> ProviderConfig:
        return fake_config(max_tokens=2000)

    @property
    def prices(self) -> Mapping[str, ModelPrice]:
        return FAKE_PRICES

    def _reply(self, key: str, request: LLMRequest) -> Any:
        self.calls.append((key, request))
        reply = self.replies[key]
        if isinstance(reply, LLMError):
            return reply
        value = reply(request)
        return json.dumps(value) if isinstance(value, dict) else value

    async def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Structured[T]:
        self._fake.replies.append(self._reply(schema.__name__, request))
        return await self._fake.structured(request, schema)

    async def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        self._fake.replies.append(self._reply("generate", request))
        async for event in self._fake.stream(request):
            yield event

    async def aclose(self) -> None:
        pass

    def count(self, key: str) -> int:
        return sum(k == key for k, _ in self.calls)
