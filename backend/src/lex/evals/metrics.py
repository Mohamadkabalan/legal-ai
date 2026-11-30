"""Retrieval metrics and their confidence intervals (PLAN.md, sections 8.3, 8.4 and 8.1).

A chunk **covers** a unit when the unit's ref is in the chunk's ``refs``. Ingestion
computes ``refs`` with the matching rule of section 8.3 (the chunk lies inside the unit,
or they overlap by at least ``min(200, half the unit)`` characters; see
``UnitIndex.covered_refs``), so the metrics use exactly the rule the chunks were built
with. An expected group is satisfied when the chunk covers any of its refs.

Metrics are computed at two levels:

- **article**: every expected ref truncated to its article, annex, recital or guidance
  paragraph (``article_level``); identical groups after truncation count once;
- **paragraph**: the refs as written, only for items with at least one ref below the
  article level.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from lex.evals.corpus import article_level

Level = Literal["article", "paragraph"]
LEVELS: tuple[Level, ...] = ("article", "paragraph")

K_VALUES = (5, 10)
MRR_K = 10

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95

type Group = frozenset[str]
type ChunkRefs = Sequence[str]
"""The refs one retrieved chunk covers."""


def groups_at(expected: Sequence[Sequence[str]], level: Level) -> list[Group] | None:
    """The expected groups at ``level``, or ``None`` when the level does not apply."""
    if level == "paragraph":
        if all(article_level(ref) == ref for group in expected for ref in group):
            return None
        groups = [frozenset(group) for group in expected]
    else:
        groups = [frozenset(article_level(ref) for ref in group) for group in expected]
    return list(dict.fromkeys(groups))


def covers(chunk: ChunkRefs, group: Group) -> bool:
    return not group.isdisjoint(chunk)


def recall_at(ranked: Sequence[ChunkRefs], groups: Sequence[Group], k: int) -> float:
    """The share of groups that the top ``k`` chunks satisfy."""
    if not groups:
        raise ValueError("recall needs at least one expected group")
    top = ranked[:k]
    return sum(any(covers(chunk, group) for chunk in top) for group in groups) / len(groups)


def reciprocal_rank(ranked: Sequence[ChunkRefs], groups: Sequence[Group], k: int) -> float:
    """1 / the rank of the first of the top ``k`` chunks that satisfies any group, else 0."""
    for rank, chunk in enumerate(ranked[:k], start=1):
        if any(covers(chunk, group) for group in groups):
            return 1 / rank
    return 0.0


def retrieval_scores(ranked: Sequence[ChunkRefs], groups: Sequence[Group]) -> dict[str, float]:
    """recall@5, recall@10 and MRR@10 of one ranked list."""
    scores = {f"recall@{k}": recall_at(ranked, groups, k) for k in K_VALUES}
    scores[f"mrr@{MRR_K}"] = reciprocal_rank(ranked, groups, MRR_K)
    return scores


METRICS = (*(f"recall@{k}" for k in K_VALUES), f"mrr@{MRR_K}")


@dataclass(frozen=True)
class Estimate:
    """A mean with its 95% percentile-bootstrap interval."""

    mean: float
    low: float
    high: float
    n: int


def bootstrap_mean(values: Sequence[float]) -> Estimate | None:
    """The mean of ``values`` with a bootstrap CI (fixed seed, so reports reproduce)."""
    if not values:
        return None
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(data), size=(BOOTSTRAP_RESAMPLES, len(data)))
    means = data[indices].mean(axis=1)
    alpha = (1 - CONFIDENCE) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return Estimate(float(data.mean()), float(low), float(high), len(data))


def paired_difference(a: Sequence[float], b: Sequence[float]) -> Estimate | None:
    """Mean of ``a - b`` over the same items, with a paired bootstrap CI: items are
    resampled together, so the interval reflects only how the two variants differ."""
    if len(a) != len(b):
        raise ValueError(f"paired values differ in length: {len(a)} and {len(b)}")
    return bootstrap_mean([x - y for x, y in zip(a, b, strict=True)])


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q``-th percentile (0-100), linear interpolation; ``None`` without values."""
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def bootstrap_ratio(numerators: Sequence[float], denominators: Sequence[float]) -> Estimate | None:
    """``sum(numerators) / sum(denominators)`` (a micro-average, such as the share of all
    (claim, citation) pairs that are supported), with a bootstrap CI that resamples the
    items, so pairs from one answer stay together. ``n`` counts the items."""
    if len(numerators) != len(denominators):
        raise ValueError("numerators and denominators differ in length")
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    if not len(den) or den.sum() == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(den), size=(BOOTSTRAP_RESAMPLES, len(den)))
    sums, totals = num[indices].sum(axis=1), den[indices].sum(axis=1)
    ratios = sums[totals > 0] / totals[totals > 0]
    alpha = (1 - CONFIDENCE) / 2
    low, high = np.quantile(ratios, [alpha, 1 - alpha])
    return Estimate(float(num.sum() / den.sum()), float(low), float(high), len(den))
