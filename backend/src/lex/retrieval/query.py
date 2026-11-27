"""Query understanding (PLAN.md, section 6.1): from a question to what retrieval searches for.

The LLM rewrite is the only step that can fail. When it does (an error or its timeout),
the question is searched as asked and the plan is marked ``degraded=("rewrite",)``. An
exhausted spend budget is not a failure to work around: it propagates.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass

import structlog

from lex.ingest.sources import Regulation
from lex.llm.client import LLMClient
from lex.llm.errors import BudgetExhaustedError, LLMError
from lex.llm.types import Completion, Message
from lex.retrieval.config import RetrievalConfig
from lex.retrieval.glossary import Glossary
from lex.retrieval.refs import Mention, find_mentions
from lex.retrieval.rewrite import RewriteOutput, rewrite

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Search:
    """One sub-query: ``text`` goes to vector search and the reranker, ``keyword_text``
    (the text plus glossary expansions) to keyword search."""

    text: str
    expansions: tuple[str, ...] = ()

    @property
    def keyword_text(self) -> str:
        return " ".join((self.text, *self.expansions))


@dataclass(frozen=True)
class QueryPlan:
    question: str
    standalone_question: str
    searches: tuple[Search, ...]
    mentions: tuple[Mention, ...]
    """Explicit references, from the question and the standalone question."""
    in_scope: bool = True
    scope_reason: str | None = None
    regulation_hint: Regulation | None = None
    rewrite: Completion | None = None
    """The rewrite call, when it ran: model, tokens, cost and latency."""
    rewrite_ms: float = 0.0
    degraded: tuple[str, ...] = ()


async def plan_query(
    question: str,
    history: Sequence[Message] = (),
    *,
    config: RetrievalConfig,
    llm: LLMClient | None,
    glossary: Glossary,
) -> QueryPlan:
    """Rewrite ``question`` (when ``config.rewrite``), expand it and find its references.

    ``llm`` may be ``None`` only when the rewrite is off.
    """
    standalone, queries = question, [question]
    output: RewriteOutput | None = None
    completion: Completion | None = None
    degraded: tuple[str, ...] = ()
    rewrite_ms = 0.0
    if config.rewrite:
        if llm is None:
            raise ValueError("the rewrite is on, but no LLM client was given")
        started = time.perf_counter()
        try:
            output, completion = await rewrite(llm, question, history)
        except BudgetExhaustedError:
            raise
        except LLMError as error:
            logger.warning("retrieval.degraded", stage="rewrite", error=error.code)
            degraded = ("rewrite",)
        else:
            standalone, queries = output.standalone_question, output.sub_queries
        rewrite_ms = (time.perf_counter() - started) * 1000
    mentions: tuple[Mention, ...] = ()
    if config.resolve_refs:
        found = find_mentions(question) + find_mentions(standalone)
        mentions = tuple({mention.chains: mention for mention in found}.values())
    return QueryPlan(
        question=question,
        standalone_question=standalone,
        searches=tuple(
            Search(query, tuple(glossary.expansions(query)) if config.glossary else ())
            for query in queries
        ),
        mentions=mentions,
        in_scope=output.in_scope if output else True,
        scope_reason=output.scope_reason if output else None,
        regulation_hint=output.regulation_hint if output else None,
        rewrite=completion,
        rewrite_ms=rewrite_ms,
        degraded=degraded,
    )
