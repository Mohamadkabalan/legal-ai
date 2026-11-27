"""Plain-text views of retrieval for the command line: one search, and stage latencies."""

import statistics
from collections import Counter
from collections.abc import Sequence

from lex.retrieval.retriever import Ranked, RetrievalResult

STAGES = ("rewrite", "embed", "vector", "keyword", "refs", "search", "fetch", "rerank", "total")
"""Stage timings in pipeline order. ``search`` is the wall time of the concurrent searches
(embed, vector, keyword, refs); ``total`` includes the rewrite."""


def describe(result: RetrievalResult, show: int) -> str:
    """The query plan, what ran, and the top ``show`` results with their scores."""
    plan = result.plan
    lines = [f"question     {plan.question}"]
    if plan.rewrite is not None:
        usage = plan.rewrite.usage
        lines += [
            f"standalone   {plan.standalone_question}",
            f"in scope     {'yes' if plan.in_scope else 'no'}: {plan.scope_reason}",
            f"rewrite      {plan.rewrite.model}, {usage.input_tokens} tokens in, "
            f"{usage.output_tokens} out, ${plan.rewrite.cost_usd:.4f}",
        ]
    for n, search in enumerate(plan.searches, start=1):
        expansions = f"  (+ {'; '.join(search.expansions)})" if search.expansions else ""
        lines.append(f"{'searches' if n == 1 else '':12} {n}. {search.text}{expansions}")
    if plan.mentions:
        mentions = ", ".join(mention.text for mention in plan.mentions)
        lines.append(f"references   {mentions} -> {', '.join(result.refs) or 'none found'}")
    filters = result.filters.model_dump(exclude_defaults=True)
    if filters:
        lines.append(f"filters      {', '.join(f'{k} {v}' for k, v in filters.items())}")
    lines.append(f"degraded     {', '.join(result.degraded) or 'none'}")
    timings = "  ".join(
        f"{stage} {result.timings_ms[stage]:.0f}" for stage in STAGES if stage in result.timings_ms
    )
    lines.append(f"timings ms   {timings}")
    if not plan.in_scope:
        return "\n".join(lines)
    header = f"{'#':>3}  {'rerank':>6}  {'fused':>6}  {'vector':>10}  {'keyword':>10}  citation"
    lines += ["", header]
    for rank, item in enumerate(result.ranked[:show], start=1):
        lines += _result_lines(rank, item, len(result.plan.searches) > 1)
    return "\n".join(lines)


def _result_lines(rank: int, item: Ranked, several_searches: bool) -> list[str]:
    rerank = f"{item.rerank_score:.3f}" if item.rerank_score is not None else "-"
    marks = [f"search {item.search + 1}"] if several_searches else []
    marks += ["pinned"] if item.pinned else []
    label = item.chunk.citation_label + (f"  [{', '.join(marks)}]" if marks else "")
    snippet = " ".join(item.chunk.text.split())
    return [
        f"{rank:3}  {rerank:>6}  {item.fused_score:6.4f}  {_rank(item.vector):>10}  "
        f"{_rank(item.keyword):>10}  {label}",
        f"{'':5}{snippet[:110]}{'…' if len(snippet) > 110 else ''}",
    ]


def _rank(found: tuple[int, float] | None) -> str:
    return f"{found[0]} ({found[1]:.2f})" if found else "-"


def latency_table(results: Sequence[RetrievalResult]) -> str:
    """p50, p95 and maximum per stage, in milliseconds, over ``results``."""
    lines = [f"{'stage':8} {'runs':>5} {'p50 ms':>8} {'p95 ms':>8} {'max ms':>8}"]
    for stage in STAGES:
        values = [r.timings_ms[stage] for r in results if stage in r.timings_ms]
        if values:
            p50, p95 = percentile(values, 50), percentile(values, 95)
            lines.append(f"{stage:8} {len(values):5} {p50:8.1f} {p95:8.1f} {max(values):8.1f}")
    degraded = Counter(stage for r in results for stage in r.degraded)
    lines.append(
        "degraded: "
        + (", ".join(f"{stage} {n}x" for stage, n in sorted(degraded.items())) or "none")
    )
    return "\n".join(lines)


def percentile(values: Sequence[float], q: int) -> float:
    """The q-th percentile, interpolated linearly between the closest ranks."""
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]
