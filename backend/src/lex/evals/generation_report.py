"""The record of a generation run: what was generated, rejected, deduplicated and kept.

``lex-eval generate`` writes it next to the dataset (``golden.generation.json`` and
``.md``), so the dedupe report and the cost are reviewed with the dataset.
"""

import statistics
from collections import Counter
from datetime import datetime
from decimal import Decimal

from pydantic import AwareDatetime, BaseModel

from lex.evals.corpus import Corpus
from lex.evals.dataset import CATEGORIES, QUOTAS, Category, GoldenItem, Split
from lex.evals.generate import (
    DUPLICATE_THRESHOLD,
    PROMPT_VERSION,
    Candidate,
    Deduplicated,
    Duplicate,
    Generated,
    category_counts,
    lexical_overlap,
    spend,
)


class RejectionRow(BaseModel):
    category: Category
    seed_refs: list[str]
    reason: str
    question: str | None


class PairRow(BaseModel):
    similarity: float
    question: str
    category: Category
    other_question: str
    other_category: Category


class GenerationReport(BaseModel):
    created_at: AwareDatetime
    command: str
    corpus_sha256: str
    prompt_version: str
    model: str
    """The dataset role's model, from the models config."""
    seed: int
    oversample: float
    duplicate_threshold: float

    calls: int
    cached_calls: int
    cost_usd: Decimal
    """Spent by this run: calls served from the cache cost nothing."""
    cost_usd_uncached: Decimal
    """What every call cost when it was first made."""
    input_tokens: int
    output_tokens: int

    quotas: dict[Category, int]
    candidates: dict[Category, int]
    rejected: dict[Category, int]
    duplicates: dict[Category, int]
    selected: dict[Category, int]
    shortfall: dict[Category, int]
    splits: dict[Category, dict[Split, int]]
    question_overlap: dict[Category, float | None]
    """Mean share of a selected question's content words found in its seed text."""

    rejections: list[RejectionRow]
    duplicate_pairs: list[PairRow]
    nearest_kept_pairs: list[PairRow]


def build_report(
    *,
    created_at: datetime,
    command: str,
    corpus: Corpus,
    model: str,
    seed: int,
    oversample: float,
    generated: Generated,
    deduplicated: Deduplicated,
    selected: dict[Category, list[Candidate]],
    items: list[GoldenItem],
) -> GenerationReport:
    spent, uncached = spend(generated.completions)
    usage = [c.usage for c in generated.completions]
    rejected = Counter(r.seed.category for r in generated.rejections)
    dropped = Counter(d.dropped.category for d in deduplicated.duplicates)
    chosen = {c: len(selected.get(c, [])) for c in CATEGORIES}
    splits: dict[Category, dict[Split, int]] = {c: {"dev": 0, "test": 0} for c in CATEGORIES}
    for item in items:
        splits[item.category][item.split] += 1
    return GenerationReport(
        created_at=created_at,
        command=command,
        corpus_sha256=corpus.sha256,
        prompt_version=PROMPT_VERSION,
        model=model,
        seed=seed,
        oversample=oversample,
        duplicate_threshold=DUPLICATE_THRESHOLD,
        calls=len(generated.completions),
        cached_calls=sum(c.cached for c in generated.completions),
        cost_usd=spent,
        cost_usd_uncached=uncached,
        input_tokens=sum(u.input_tokens for u in usage),
        output_tokens=sum(u.output_tokens for u in usage),
        quotas=dict(QUOTAS),
        candidates=category_counts(generated.candidates),
        rejected={c: rejected[c] for c in CATEGORIES},
        duplicates={c: dropped[c] for c in CATEGORIES},
        selected=chosen,
        shortfall={c: max(0, QUOTAS[c] - chosen[c]) for c in CATEGORIES},
        splits=splits,
        question_overlap={c: _overlap(corpus, selected.get(c, [])) for c in CATEGORIES},
        rejections=[
            RejectionRow(
                category=r.seed.category,
                seed_refs=list(r.seed.refs),
                reason=r.reason,
                question=r.question,
            )
            for r in generated.rejections
        ],
        duplicate_pairs=[_pair(d) for d in deduplicated.duplicates],
        nearest_kept_pairs=[_pair(d) for d in deduplicated.nearest],
    )


def _overlap(corpus: Corpus, candidates: list[Candidate]) -> float | None:
    values = [
        lexical_overlap(c.question, " ".join(corpus.unit(ref).text for ref in c.seed.refs))
        for c in candidates
        if c.seed.refs
    ]
    return round(statistics.fmean(values), 3) if values else None


def _pair(duplicate: Duplicate) -> PairRow:
    return PairRow(
        similarity=round(duplicate.similarity, 4),
        question=duplicate.dropped.question,
        category=duplicate.dropped.category,
        other_question=duplicate.kept.question,
        other_category=duplicate.kept.category,
    )


def render_markdown(report: GenerationReport) -> str:
    lines = [
        "# Golden dataset generation report",
        "",
        "Written by `lex-eval generate`; regenerated with the dataset, never edited by hand.",
        "",
        f"- Generated: {report.created_at.isoformat()} with `{report.command}`",
        f"- Corpus: `{report.corpus_sha256}`",
        f"- Model: `{report.model}`, prompt `{report.prompt_version}`, seed {report.seed}, "
        f"oversample {report.oversample:g}",
        f"- Calls: {report.calls} ({report.cached_calls} from the cache); tokens "
        f"{report.input_tokens:,} in, {report.output_tokens:,} out",
        f"- Cost: ${report.cost_usd:.2f} spent by this run; ${report.cost_usd_uncached:.2f} "
        "if no call had been cached",
        "",
        "## Per category",
        "",
        "| Category | Quota | Candidates | Rejected | Near-duplicates | Selected | Short | Dev | "
        "Test | Question/source word overlap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in CATEGORIES:
        overlap = report.question_overlap[c]
        lines.append(
            f"| {c} | {report.quotas[c]} | {report.candidates[c]} | {report.rejected[c]} | "
            f"{report.duplicates[c]} | {report.selected[c]} | {report.shortfall[c]} | "
            f"{report.splits[c]['dev']} | {report.splits[c]['test']} | "
            f"{'-' if overlap is None else f'{overlap:.2f}'} |"
        )
    lines += [
        "",
        "Candidates count items, so an unanswerable batch counts once per item. The word "
        "overlap is the mean share of a question's content words (four letters or more, "
        "stopwords excluded) that occur in its seed text; high values favour keyword "
        "search (PLAN.md, section 8.2).",
        "",
        f"## Near-duplicates dropped (cosine similarity > {report.duplicate_threshold})",
        "",
    ]
    lines += _pairs(report.duplicate_pairs) or ["None."]
    lines += [
        "",
        "## Most similar pairs kept",
        "",
        "For judging the threshold: the closest pairs that both stayed in the dataset.",
        "",
    ]
    lines += _pairs(report.nearest_kept_pairs) or ["None."]
    lines += ["", "## Rejected drafts", ""]
    if report.rejections:
        lines += ["| Category | Seed | Reason | Question |", "|---|---|---|---|"]
        lines += [
            f"| {r.category} | {', '.join(r.seed_refs) or '-'} | {_cell(r.reason)} | "
            f"{_cell(r.question or '-')} |"
            for r in report.rejections
        ]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def _pairs(rows: list[PairRow]) -> list[str]:
    if not rows:
        return []
    return [
        "| Similarity | Question | Closest question |",
        "|---|---|---|",
        *(
            f"| {row.similarity:.3f} | {_cell(row.question)} ({row.category}) | "
            f"{_cell(row.other_question)} ({row.other_category}) |"
            for row in rows
        ),
    ]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
