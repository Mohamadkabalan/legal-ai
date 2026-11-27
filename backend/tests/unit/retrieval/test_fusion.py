import math

import pytest

from lex.retrieval.fusion import interleave, reciprocal_rank_fusion


def test_scores_are_summed_reciprocal_ranks() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60))

    assert math.isclose(fused["a"], 1 / 61 + 1 / 62)
    assert math.isclose(fused["b"], 1 / 62)
    assert math.isclose(fused["c"], 1 / 63 + 1 / 61)


def test_items_in_several_lists_rise_above_items_in_one() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]], k=60)

    # c scores 1/63 + 1/61, just above b's 1/62 + 1/62; then a (1/61) and d (1/63).
    assert [item for item, _ in fused] == ["c", "b", "a", "d"]


def test_ties_go_to_the_best_rank_then_the_earlier_list() -> None:
    # a and x both score 1/61 + 1/63; b and y both 1/62. Every score here is a tie.
    fused = reciprocal_rank_fusion([["a", "b", "x"], ["x", "y", "a"]], k=60)

    assert [item for item, _ in fused] == ["a", "x", "b", "y"]


@pytest.mark.parametrize("k", [1, 60])
def test_a_single_list_keeps_its_order(k: int) -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]], k=k)

    assert [item for item, _ in fused] == ["a", "b", "c"]
    assert math.isclose(fused[0][1], 1 / (k + 1))


def test_no_lists_and_empty_lists_fuse_to_nothing() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_interleave_takes_turns_and_drops_repeats() -> None:
    assert interleave([["a", "b", "c"], ["d", "a"], ["e"]]) == ["a", "d", "e", "b", "c"]
    assert interleave([]) == []
