"""Reciprocal rank fusion, and round-robin interleaving of ranked lists."""

from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[K: Hashable](
    lists: Sequence[Sequence[K]], k: int = 60
) -> list[tuple[K, float]]:
    """Fuse ranked lists: ``score(x) = sum over lists of 1 / (k + rank of x)``, ranks from 1.

    Only rank order matters, so scores on different scales (cosine similarity, BM25) fuse
    without normalisation. Equal scores are ordered by the best rank the item has in any
    list, then by the first list it appears in, so the result is fully deterministic.
    """
    scores: dict[K, float] = {}
    best: dict[K, tuple[int, int]] = {}
    for list_index, ranked in enumerate(lists):
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best[item] = min(best.get(item, (rank, list_index)), (rank, list_index))
    return sorted(scores.items(), key=lambda pair: (-pair[1], best[pair[0]]))


def interleave[K: Hashable](lists: Sequence[Sequence[K]]) -> list[K]:
    """Take the first item of each list, then the second of each, and so on; drop repeats.

    Each sub-query of a multi-part question keeps its best results near the top.
    """
    merged: dict[K, None] = {}
    for position in range(max((len(ranked) for ranked in lists), default=0)):
        for ranked in lists:
            if position < len(ranked):
                merged.setdefault(ranked[position])
    return list(merged)
