"""A stand-in dataset generator: it writes a valid item from whatever source it is shown."""

import re
from collections.abc import AsyncGenerator, Mapping

from pydantic import BaseModel

from lex.core.models_config import ModelPrice, ProviderConfig
from lex.evals.generate import Draft, DraftTurn, UnanswerableBatch, UnanswerableDraft
from lex.llm.fake import FAKE_PRICES, FakeLLM, fake_config
from lex.llm.types import LLMRequest, StreamEvent, Structured

_SOURCE_REF = re.compile(r"<source [^>]*>\n\[([^\]]+)\]")
_COUNT = re.compile(r"Write (\d+) ")


def word(ref: str) -> str:
    """One word per ref, so that questions about different refs never look alike."""
    return "q" + re.sub(r"[^a-z0-9]", "", ref)


class EchoGenerator:
    """Answers each dataset call with a draft that cites the first ref of every source
    shown (or, for unanswerable batches, the number of items asked for)."""

    name = "fake"

    def __init__(self) -> None:
        self._fake = FakeLLM()
        self.requests: list[LLMRequest] = []

    @property
    def config(self) -> ProviderConfig:
        return fake_config(max_tokens=2000)

    @property
    def prices(self) -> Mapping[str, ModelPrice]:
        return FAKE_PRICES

    async def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Structured[T]:
        self.requests.append(request)
        content = request.messages[0].content
        reply: BaseModel
        if schema is UnanswerableBatch:
            n = int(_COUNT.search(content).group(1))  # type: ignore[union-attr]
            kind = word(request.messages[0].content[:60])
            reply = UnanswerableBatch(
                items=[
                    UnanswerableDraft(
                        question=f"{kind}x{i}",
                        reference_answer="The sources do not cover this.",
                        key_points=["Declines."],
                        tags=["Out-Of-Scope"],
                    )
                    for i in range(n)
                ]
            )
        else:
            refs = _SOURCE_REF.findall(content)
            history = []
            if "two-turn conversation" in content:
                history = [
                    DraftTurn(role="user", content=f"What does {refs[0]} say?"),
                    DraftTurn(role="assistant", content="It sets a rule."),
                ]
            reply = Draft(
                history=history,
                question=" ".join(word(ref) for ref in refs),
                reference_answer=f"See {', '.join(refs)}.",
                key_points=["A point.", " "],
                expected_sources=[[ref] for ref in refs],
                tags=["gdpr"],
            )
        self._fake.replies.append(reply)
        return await self._fake.structured(request, schema)

    def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        raise NotImplementedError

    async def aclose(self) -> None:
        pass
