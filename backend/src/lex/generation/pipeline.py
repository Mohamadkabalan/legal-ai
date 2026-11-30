"""The answer pipeline (PLAN.md, sections 2.2 and 6.3 to 6.5): one question in, a stream of
events out. The API, ``lex ask`` and the eval harness all run this same function.

1. Load the conversation's recent turns (or take the history the caller gives) and
   record the question.
2. Rewrite and retrieve. An out-of-scope question is refused before retrieval.
3. Gate: refuse when the best retrieved chunk scores below the calibrated threshold.
4. Send the sources, then stream the answer through the citation filter. A reply that
   starts with the sentinel becomes a ``no_support`` refusal before any of it is sent.
5. An answer with no valid citation is regenerated once, after a ``Reset``; if the second
   one cites nothing either, the run ends in a ``no_support`` refusal.
6. Record the answer, refusal or failure, and finish with ``Done`` (or ``Failure``).
"""

import hashlib
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

import structlog
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Span

from lex.core.telemetry import mark_error, set_attributes, span, tracer
from lex.generation.citations import (
    CitationFilter,
    coverage,
    sentences,
    sentinel_reason,
    sentinel_state,
)
from lex.generation.events import (
    Answer,
    Citation,
    Delta,
    Done,
    Event,
    Failure,
    Meta,
    Refusal,
    RefusalCode,
    Reset,
    Segment,
    SourceRef,
    Sources,
)
from lex.generation.gate import GateDecision, Thresholds, decide
from lex.generation.memory import HISTORY_EXCHANGES, AssistantTurn, ConversationStore
from lex.generation.prompts import PromptSource, generation_request
from lex.llm.client import LLMClient
from lex.llm.errors import LLMError, RefusalError
from lex.llm.types import Completion, Message, TextDelta, Usage
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import QueryPlan, plan_query
from lex.retrieval.retriever import Ranked, RetrievalError, RetrievalResult

logger = structlog.get_logger(__name__)

SNIPPET_CHARS = 240
NEAREST_SOURCES = 3
"""Sources a refusal still shows, so the user can read the closest passages."""

REFUSAL_MESSAGES: dict[RefusalCode, str] = {
    "out_of_scope": (
        "Lex answers questions about the EU AI Act, the GDPR and the EDPB and Commission "
        "guidance on them, and this question is outside that scope."
    ),
    "low_confidence": (
        "None of the passages Lex found addresses this question closely enough to answer it "
        "reliably. The closest ones are listed below."
    ),
    "no_support": "The sources Lex found do not support an answer to this question.",
    "provider_refusal": "The model declined to answer this question.",
}


class Retrieves(Protocol):
    """What the pipeline needs from retrieval (``lex.retrieval.retriever.Retriever``)."""

    async def retrieve(
        self, plan: QueryPlan, filters: Filters | None = None
    ) -> RetrievalResult: ...


class AnswerPipeline:
    def __init__(
        self,
        *,
        llm: LLMClient,
        retriever: Retrieves,
        glossary: Glossary,
        config: RetrievalConfig,
        thresholds: Thresholds,
        store: ConversationStore | None = None,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._glossary = glossary
        self._config = config
        self._thresholds = thresholds
        self._store = store

    async def answer(
        self,
        question: str,
        *,
        conversation_id: uuid.UUID | None = None,
        history: Sequence[Message] | None = None,
        filters: Filters | None = None,
    ) -> AsyncGenerator[Event]:
        """Answer ``question``. Without a store, nothing is recorded and ``history`` (if any)
        is the conversation so far; with one, the history is loaded unless given.

        The run is one ``lex.query`` span; the question appears on it only as a hash and a
        length.
        """
        run = _Run(
            request_id=structlog.contextvars.get_contextvars().get("request_id")
            or uuid.uuid4().hex,
            conversation_id=conversation_id or uuid.uuid4(),
            span=tracer.start_span(
                "lex.query",
                attributes={
                    SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value,
                    "lex.question.sha256": hashlib.sha256(question.encode()).hexdigest(),
                    "lex.question.length": len(question),
                },
            ),
        )
        try:
            async for event in self._answer(run, question, conversation_id, history, filters):
                run.observe(event)
                yield event
        finally:
            run.span.end()

    async def _answer(
        self,
        run: "_Run",
        question: str,
        conversation_id: uuid.UUID | None,
        history: Sequence[Message] | None,
        filters: Filters | None,
    ) -> AsyncGenerator[Event]:
        if self._store is not None:
            run.conversation_id = await run.within(self._store.start(conversation_id))
            if history is None:
                history = await run.within(
                    self._store.history(run.conversation_id, HISTORY_EXCHANGES)
                )
            await run.within(self._store.add_question(run.conversation_id, question))
        run.span.set_attribute("lex.conversation_id", str(run.conversation_id))
        try:
            plan = await run.within(
                plan_query(
                    question,
                    history or (),
                    config=self._config,
                    llm=self._llm,
                    glossary=self._glossary,
                )
            )
            run.add(plan.rewrite)
            run.timings["rewrite"] = plan.rewrite_ms
            run.plan = plan
            if not plan.in_scope:
                yield run.meta(plan.degraded)
                async for event in self._refuse(run, "out_of_scope", plan.scope_reason):
                    yield event
                return
            result = await run.within(self._retriever.retrieve(plan, filters))
            run.result = result
            run.timings["retrieve"] = result.timings_ms.get("total", 0.0) - plan.rewrite_ms
            if "rerank" in result.timings_ms:
                run.timings["rerank"] = result.timings_ms["rerank"]
            yield run.meta(result.degraded)
            with trace.use_span(run.span), span("lex.gate") as gating:
                run.gate = decide(result, self._thresholds)
                set_attributes(
                    gating,
                    {
                        "lex.gate.signal": run.gate.signal,
                        "lex.gate.score": run.gate.score,
                        "lex.gate.threshold": run.gate.threshold,
                        "lex.gate.refusal": run.gate.refusal,
                    },
                )
            run.sources = tuple(_source_ref(f"S{i}", r) for i, r in enumerate(result.context, 1))
            if run.gate.refusal is not None:
                async for event in self._refuse(run, run.gate.refusal):
                    yield event
                return
            yield Sources(run.sources)
            async for event in self._generate(run, plan, result):
                yield event
        except RefusalError:
            async for event in self._refuse(run, "provider_refusal"):
                yield event
        except (LLMError, RetrievalError) as error:
            code = error.code if isinstance(error, LLMError) else "retrieval_failed"
            logger.warning("answer.failed", code=code, error=str(error))
            await self._record(run, content=str(error), error_code=code)
            yield Failure(code, str(error))

    async def _generate(
        self, run: "_Run", plan: QueryPlan, result: RetrievalResult
    ) -> AsyncGenerator[Event]:
        prompt_sources = [
            PromptSource(
                handle=ref.handle,
                citation_label=r.chunk.citation_label,
                document=r.chunk.short_title,
                kind=r.chunk.unit_kind,
                version_date=r.chunk.version_date,
                context_prefix=r.chunk.context_prefix,
                text=r.chunk.text,
            )
            for ref, r in zip(run.sources, result.context, strict=True)
        ]
        for attempt in (1, 2):
            request = generation_request(
                plan.standalone_question, prompt_sources, retry=attempt == 2
            )
            citations = CitationFilter(ref.handle for ref in run.sources)
            start = ""
            state = "undecided"
            stream = self._llm.stream(request)
            async with aclosing(stream):
                async for event in run.iterate(stream):
                    if not isinstance(event, TextDelta):
                        run.add(event.completion)
                        run.model = event.completion.model
                        continue
                    if state == "undecided":
                        start += event.text
                        state = sentinel_state(start)
                        text = citations.feed(start) if state == "answer" else ""
                    elif state == "refusal":
                        start += event.text
                        continue
                    else:
                        text = citations.feed(event.text)
                    if text:
                        yield run.delta(text)
            if state == "undecided":
                # The whole reply was empty or a fragment of the sentinel: it cites nothing,
                # so it takes the path of an answer without citations.
                state = "answer"
                if text := citations.feed(start):
                    yield run.delta(text)
            if tail := citations.flush():
                yield run.delta(tail)
            if state == "refusal":
                async for out in self._refuse(run, "no_support", sentinel_reason(start)):
                    yield out
                return
            if citations.cited:
                async for out in self._finish(run, citations, regenerated=attempt == 2):
                    yield out
                return
            run.violations += citations.violations
            if attempt == 1:
                logger.warning("answer.no_citations", violations=citations.violations)
                yield Reset("no_citations")
        async for out in self._refuse(
            run, "no_support", "The answer could not be supported with citations of the sources."
        ):
            yield out

    async def _finish(
        self, run: "_Run", citations: CitationFilter, *, regenerated: bool
    ) -> AsyncGenerator[Event]:
        by_handle = {ref.handle: ref for ref in run.sources}
        answer = Answer(
            text=citations.text,
            segments=tuple(
                Segment(s.text, tuple(by_handle[h].chunk_id for h in s.handles))
                for s in sentences(citations.text)
            ),
            citations=tuple(
                Citation(h, by_handle[h].chunk_id, by_handle[h].citation_label)
                for h in citations.cited
            ),
            coverage=coverage(citations.text),
            citation_violations=run.violations + citations.violations,
            regenerated=regenerated,
        )
        with trace.use_span(run.span), span("lex.citations.validate") as validating:
            set_attributes(
                validating,
                {
                    "lex.citations": len(answer.citations),
                    "lex.citation_violations": answer.citation_violations,
                    "lex.coverage": answer.coverage,
                    "lex.regenerated": regenerated,
                },
            )
        snapshots = {r.chunk.id: r.chunk.text for r in run.result.context} if run.result else {}
        await self._record(
            run,
            content=answer.text,
            citations=[
                {
                    "handle": c.handle,
                    "chunk_id": str(c.chunk_id),
                    "citation_label": c.citation_label,
                    "cited_text_snapshot": snapshots[c.chunk_id],
                }
                for c in answer.citations
            ],
        )
        logger.info(
            "answer.done",
            citations=len(answer.citations),
            violations=answer.citation_violations,
            coverage=answer.coverage,
            regenerated=regenerated,
        )
        yield run.done(answer, None)

    async def _refuse(
        self, run: "_Run", code: RefusalCode, reason: str | None = None
    ) -> AsyncGenerator[Event]:
        message = REFUSAL_MESSAGES[code]
        if reason:
            message = f"{message} {reason}"
        nearest = run.sources[:NEAREST_SOURCES] if code != "out_of_scope" else ()
        await self._record(run, content=message, refusal_code=code)
        logger.info("answer.refused", code=code)
        yield Refusal(code, message, nearest)
        yield run.done(None, code)

    async def _record(
        self,
        run: "_Run",
        *,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        refusal_code: RefusalCode | None = None,
        error_code: str | None = None,
    ) -> None:
        if self._store is None:
            return
        plan = run.plan
        usage = run.usage()
        await run.within(
            self._store.add_answer(
                AssistantTurn(
                    message_id=run.message_id,
                    conversation_id=run.conversation_id,
                    content=content,
                    standalone_query=plan.standalone_question if plan else None,
                    sub_queries=[s.text for s in plan.searches] if plan else None,
                    retrieval=run.retrieval_record(),
                    citations=citations,
                    refusal_code=refusal_code,
                    error_code=error_code,
                    model=run.model,
                    usage=usage.model_dump(),
                    cost_usd=run.cost(),
                    latency_ms=run.latency(),
                    request_id=run.request_id,
                )
            )
        )


def _source_ref(handle: str, ranked: Ranked) -> SourceRef:
    chunk = ranked.chunk
    snippet = " ".join(chunk.text.split())
    if len(snippet) > SNIPPET_CHARS:
        snippet = snippet[: SNIPPET_CHARS - 1].rstrip() + "…"
    return SourceRef(
        handle=handle,
        chunk_id=chunk.id,
        citation_label=chunk.citation_label,
        path=chunk.path,
        document=chunk.short_title,
        kind=chunk.unit_kind,
        version_date=chunk.version_date,
        official_url=chunk.official_url,
        snippet=snippet,
    )


@dataclass
class _Run:
    """What one answer run accumulates: its IDs, LLM calls, sources and timings."""

    request_id: str
    conversation_id: uuid.UUID
    span: Span
    """``lex.query``. Made current only around awaits, never across a ``yield``."""
    message_id: uuid.UUID = field(default_factory=uuid.uuid4)
    started: float = field(default_factory=time.perf_counter)
    completions: list[Completion] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    plan: QueryPlan | None = None
    result: RetrievalResult | None = None
    gate: GateDecision | None = None
    sources: tuple[SourceRef, ...] = ()
    model: str | None = None
    violations: int = 0

    async def within[T](self, work: Awaitable[T]) -> T:
        """Await ``work`` with the query span current, so its spans nest under it."""
        with trace.use_span(self.span):
            return await work

    async def iterate[T](self, stream: AsyncIterator[T]) -> AsyncIterator[T]:
        """The items of ``stream``, each fetched with the query span current."""
        while True:
            with trace.use_span(self.span):
                try:
                    item = await anext(stream)
                except StopAsyncIteration:
                    return
            yield item

    def observe(self, event: Event) -> None:
        """Record the run's outcome on its span."""
        attributes: dict[str, Any] = {}
        if isinstance(event, Refusal):
            attributes = {"lex.outcome": "refusal", "lex.refusal_code": event.code}
        elif isinstance(event, Failure):
            attributes = {"lex.outcome": "failure", "lex.error_code": event.code}
            mark_error(self.span, event.code)
        elif isinstance(event, Done):
            usage = event.usage
            attributes = {
                "lex.message_id": str(self.message_id),
                "lex.tokens.input": usage.input_tokens,
                "lex.tokens.output": usage.output_tokens,
                SpanAttributes.LLM_COST_TOTAL: float(event.cost_usd),
                "lex.latency.ttft_ms": event.latency_ms.get("ttft"),
            }
            if event.answer is not None:
                attributes["lex.outcome"] = "answer"
                attributes["lex.citations"] = len(event.answer.citations)
        set_attributes(self.span, attributes)

    def add(self, completion: Completion | None) -> None:
        if completion is not None:
            self.completions.append(completion)

    def meta(self, degraded: Sequence[str]) -> Meta:
        plan = self.plan
        if plan is None:  # set before any Meta is built
            raise AssertionError("meta before the query plan")
        return Meta(
            request_id=self.request_id,
            conversation_id=self.conversation_id,
            message_id=self.message_id,
            standalone_query=plan.standalone_question,
            sub_queries=tuple(s.text for s in plan.searches),
            degraded=tuple(degraded),
        )

    def delta(self, text: str) -> Delta:
        self.timings.setdefault("ttft", _ms(self.started))
        return Delta(text)

    def usage(self) -> Usage:
        return sum((c.usage for c in self.completions), Usage())

    def cost(self) -> Decimal:
        return sum((c.cost_usd for c in self.completions), Decimal(0))

    def latency(self) -> dict[str, float]:
        timings = {name: round(ms, 1) for name, ms in self.timings.items()}
        timings["total"] = round(_ms(self.started), 1)
        return timings

    def done(self, answer: Answer | None, refusal: RefusalCode | None) -> Done:
        return Done(
            answer=answer,
            refusal=refusal,
            usage=self.usage(),
            cost_usd=self.cost(),
            latency_ms=self.latency(),
            model=self.model,
            completions=tuple(self.completions),
        )

    def retrieval_record(self) -> dict[str, Any] | None:
        """The context and the gate's decision, as stored with the message."""
        if self.result is None:
            return None
        gate = self.gate
        return {
            "degraded": list(self.result.degraded),
            "gate": None
            if gate is None
            else {"signal": gate.signal, "score": gate.score, "threshold": gate.threshold},
            "context": [
                {
                    "handle": source.handle,
                    "chunk_id": str(r.chunk.id),
                    "citation_label": r.chunk.citation_label,
                    "rerank": r.rerank_score,
                    "fused": r.fused_score,
                    "vector": r.vector[1] if r.vector else None,
                    "keyword": r.keyword[1] if r.keyword else None,
                    "pinned": r.pinned,
                }
                for source, r in zip(self.sources, self.result.context, strict=True)
            ],
        }


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
