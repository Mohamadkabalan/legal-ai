"""The answer pipeline with a scripted LLM, canned retrieval and an in-memory store."""

import json
import uuid
from collections.abc import Sequence
from decimal import Decimal

import pytest

from lex.generation.events import (
    Delta,
    Done,
    Event,
    Failure,
    Meta,
    Refusal,
    Reset,
    Sources,
)
from lex.generation.gate import Thresholds
from lex.generation.memory import AssistantTurn
from lex.generation.pipeline import AnswerPipeline
from lex.generation.prompts import RETRY_NOTE
from lex.llm.client import LLMClient
from lex.llm.errors import BudgetExhaustedError, RefusalError
from lex.llm.fake import FakeLLM, Reply
from lex.llm.types import Message
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import QueryPlan
from lex.retrieval.retriever import RetrievalError, RetrievalResult
from tests.unit.generation.results import ranked, retrieval


def rewrite(*, in_scope: bool = True, standalone: str = "When must data be erased?") -> str:
    return json.dumps(
        {
            "standalone_question": standalone,
            "sub_queries": ["right to erasure"],
            "in_scope": in_scope,
            "scope_reason": "About the GDPR." if in_scope else "About US tax law.",
            "regulation_hint": None,
        }
    )


class CannedRetriever:
    def __init__(self, result: RetrievalResult | Exception) -> None:
        self.result = result
        self.plans: list[QueryPlan] = []

    async def retrieve(self, plan: QueryPlan, filters: Filters | None = None) -> RetrievalResult:
        self.plans.append(plan)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class MemoryStore:
    def __init__(self, history: Sequence[Message] = ()) -> None:
        self.saved_history = list(history)
        self.questions: list[str] = []
        self.answers: list[AssistantTurn] = []

    async def start(self, conversation_id: uuid.UUID | None) -> uuid.UUID:
        return conversation_id or uuid.UUID(int=7)

    async def history(self, conversation_id: uuid.UUID, exchanges: int) -> list[Message]:
        return self.saved_history

    async def add_question(self, conversation_id: uuid.UUID, question: str) -> None:
        self.questions.append(question)

    async def add_answer(self, turn: AssistantTurn) -> None:
        self.answers.append(turn)


CONTEXT = retrieval(
    ranked("17(1)", rerank=0.8, vector=0.7, text="1. The data subject shall have the right."),
    ranked("17(3)", rerank=0.6, vector=0.6, text="3. Paragraphs 1 and 2 shall not apply."),
)


def pipeline(
    replies: Sequence[Reply],
    result: RetrievalResult | Exception = CONTEXT,
    *,
    thresholds: Thresholds = Thresholds(),  # noqa: B008 - immutable
    store: MemoryStore | None = None,
) -> tuple[AnswerPipeline, FakeLLM, CannedRetriever]:
    llm = FakeLLM(replies)
    retriever = CannedRetriever(result)
    answerer = AnswerPipeline(
        llm=LLMClient(llm),
        retriever=retriever,
        glossary=Glossary([]),
        config=RetrievalConfig(),
        thresholds=thresholds,
        store=store,
    )
    return answerer, llm, retriever


async def collect(
    answerer: AnswerPipeline, question: str = "Do we have to delete data?"
) -> list[Event]:
    return [event async for event in answerer.answer(question)]


def kinds(events: list[Event]) -> list[str]:
    return [type(e).__name__ for e in events]


def streamed(events: list[Event]) -> str:
    return "".join(e.text for e in events if isinstance(e, Delta))


async def test_an_answer_streams_validated_text_and_records_its_citations() -> None:
    store = MemoryStore()
    answerer, llm, _ = pipeline(
        [rewrite(), "Yes, on request [S1]. Not for legal claims [S2][S7]. Ask us [S"],
        store=store,
    )

    events = await collect(answerer)

    assert kinds(events)[:2] == ["Meta", "Sources"]
    assert kinds(events)[-1] == "Done"
    meta = events[0]
    assert isinstance(meta, Meta)
    assert meta.standalone_query == "When must data be erased?"
    assert meta.conversation_id == uuid.UUID(int=7)
    sources = events[1]
    assert isinstance(sources, Sources)
    assert [s.handle for s in sources.sources] == ["S1", "S2"]
    assert sources.sources[0].citation_label == "Art. 17(1) GDPR"
    text = "Yes, on request [S1]. Not for legal claims [S2]. Ask us [S"
    assert streamed(events) == text
    done = events[-1]
    assert isinstance(done, Done)
    assert done.answer is not None
    assert done.refusal is None
    assert done.answer.text == text
    assert [c.citation_label for c in done.answer.citations] == [
        "Art. 17(1) GDPR",
        "Art. 17(3) GDPR",
    ]
    assert done.answer.citation_violations == 1
    assert done.answer.coverage == pytest.approx(2 / 2)  # "Ask us [S" has under four words
    assert done.answer.segments[1].chunk_ids == (sources.sources[1].chunk_id,)
    assert not done.answer.regenerated
    assert set(done.latency_ms) == {"rewrite", "retrieve", "rerank", "ttft", "total"}
    assert done.usage.input_tokens > 0
    assert done.cost_usd > Decimal(0)
    assert done.model == "fake-model"
    # The generator saw the standalone question and the sources, not the raw question.
    content = llm.requests[1].messages[0].content
    assert content.endswith("<question>When must data be erased?</question>")
    assert '<source id="S2" ref="Art. 17(3) GDPR"' in content
    assert store.questions == ["Do we have to delete data?"]
    [turn] = store.answers
    assert turn.content == text
    assert turn.citations is not None
    assert turn.citations[1]["cited_text_snapshot"] == "3. Paragraphs 1 and 2 shall not apply."
    assert turn.refusal_code is None
    assert turn.retrieval is not None
    assert turn.retrieval["context"][0]["rerank"] == 0.8


async def test_an_out_of_scope_question_is_refused_before_retrieval() -> None:
    store = MemoryStore()
    answerer, llm, retriever = pipeline([rewrite(in_scope=False)], store=store)

    events = await collect(answerer, "How is crypto taxed in Texas?")

    assert kinds(events) == ["Meta", "Refusal", "Done"]
    refusal = events[1]
    assert isinstance(refusal, Refusal)
    assert refusal.code == "out_of_scope"
    assert refusal.message.endswith("About US tax law.")
    assert refusal.nearest_sources == ()
    assert retriever.plans == []
    assert len(llm.requests) == 1
    assert store.answers[0].refusal_code == "out_of_scope"


async def test_the_gate_refuses_low_scores_and_shows_the_nearest_sources() -> None:
    answerer, llm, _ = pipeline([rewrite()], thresholds=Thresholds(rerank=0.9))

    events = await collect(answerer)

    assert kinds(events) == ["Meta", "Refusal", "Done"]
    refusal = events[1]
    assert isinstance(refusal, Refusal)
    assert refusal.code == "low_confidence"
    assert [s.handle for s in refusal.nearest_sources] == ["S1", "S2"]
    assert len(llm.requests) == 1  # no generation call


async def test_the_sentinel_becomes_a_refusal_before_anything_is_streamed() -> None:
    answerer, _, _ = pipeline([rewrite(), "INSUFFICIENT_SOURCES: The sources do not cover tax."])

    events = await collect(answerer)

    assert kinds(events) == ["Meta", "Sources", "Refusal", "Done"]
    refusal = events[2]
    assert isinstance(refusal, Refusal)
    assert refusal.code == "no_support"
    assert refusal.message.endswith("The sources do not cover tax.")
    done = events[-1]
    assert isinstance(done, Done)
    assert done.refusal == "no_support"
    assert done.answer is None


async def test_an_answer_without_citations_is_regenerated_once_after_a_reset() -> None:
    answerer, llm, _ = pipeline([rewrite(), "Yes, you must.", "Yes, on request [S1]."])

    events = await collect(answerer)

    assert kinds(events) == [
        "Meta",
        "Sources",
        "Delta",
        "Delta",
        "Delta",
        "Reset",
        *["Delta"] * 4,
        "Done",
    ]
    reset = events[5]
    assert isinstance(reset, Reset)
    assert reset.reason == "no_citations"
    assert llm.requests[2].messages[0].content.endswith(RETRY_NOTE)
    done = events[-1]
    assert isinstance(done, Done)
    assert done.answer is not None
    assert done.answer.regenerated
    assert done.answer.text == "Yes, on request [S1]."


async def test_two_answers_without_citations_end_in_a_refusal() -> None:
    answerer, _, _ = pipeline([rewrite(), "Yes.", "Still yes [S9]."])

    events = await collect(answerer)

    assert kinds(events)[-3:] == ["Delta", "Refusal", "Done"]
    refusal = events[-2]
    assert isinstance(refusal, Refusal)
    assert refusal.code == "no_support"


async def test_a_provider_refusal_and_failures_are_reported() -> None:
    declined, _, _ = pipeline([rewrite(), RefusalError("declined", category=None, attempts=())])
    events = await collect(declined)
    assert kinds(events) == ["Meta", "Sources", "Refusal", "Done"]
    refusal = events[2]
    assert isinstance(refusal, Refusal)
    assert refusal.code == "provider_refusal"

    store = MemoryStore()
    broke, _, _ = pipeline([BudgetExhaustedError("capped")], store=store)
    events = await collect(broke)
    assert kinds(events) == ["Failure"]
    failure = events[0]
    assert isinstance(failure, Failure)
    assert failure.code == "budget_exhausted"
    assert store.answers[0].error_code == "budget_exhausted"

    failing, _, _ = pipeline([rewrite()], RetrievalError("every search failed"))
    events = await collect(failing)
    assert kinds(events) == ["Failure"]
    failure = events[0]
    assert isinstance(failure, Failure)
    assert failure.code == "retrieval_failed"


async def test_the_stored_history_goes_to_the_rewrite_and_a_given_history_wins() -> None:
    earlier = [
        Message(role="user", content="Can customers ask us to delete their data?"),
        Message(role="assistant", content="Yes (Art. 17(1) GDPR)."),
    ]
    store = MemoryStore(earlier)
    answerer, llm, _ = pipeline([rewrite(), "Yes [S1]."], store=store)

    await collect(answerer, "And the exceptions?")

    rewrite_input = llm.requests[0].messages[0].content
    assert '<message role="assistant">Yes (Art. 17(1) GDPR).</message>' in rewrite_input
    assert rewrite_input.endswith("<question>And the exceptions?</question>")

    given, llm, _ = pipeline([rewrite(), "Yes [S1]."], store=MemoryStore(earlier))
    events = [e async for e in given.answer("And the exceptions?", history=[])]
    assert isinstance(events[-1], Done)
    assert "<conversation/>" in llm.requests[0].messages[0].content


async def test_without_a_store_nothing_is_recorded_and_history_is_the_callers() -> None:
    answerer, llm, _ = pipeline([rewrite(), "Yes [S1]."])
    history = [Message(role="user", content="Hi"), Message(role="assistant", content="Hello.")]

    events = [e async for e in answerer.answer("And?", history=history)]

    assert isinstance(events[-1], Done)
    assert '<message role="user">Hi</message>' in llm.requests[0].messages[0].content
