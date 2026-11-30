"""The matching rule at both levels, recall@k, MRR and the bootstrap intervals."""

import pytest

from lex.evals.corpus import article_level
from lex.evals.metrics import (
    bootstrap_mean,
    groups_at,
    paired_difference,
    percentile,
    recall_at,
    reciprocal_rank,
    retrieval_scores,
)


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("gdpr/art-17/par-3/pt-b", "gdpr/art-17"),
        ("gdpr/art-17", "gdpr/art-17"),
        ("ai-act/annex-iii/sec-a", "ai-act/annex-iii"),
        ("gdpr-recitals/rec-71", "gdpr-recitals/rec-71"),
        ("edpb-opinion-28-2024/para-45", "edpb-opinion-28-2024/para-45"),
        ("edpb-opinion-28-2024/sec-1.1", "edpb-opinion-28-2024/sec-1.1"),
        ("ai-act/chap-iii", "ai-act/chap-iii"),
    ],
)
def test_article_level_truncates_below_articles_annexes_recitals_and_guidance_paragraphs(
    ref: str, expected: str
) -> None:
    assert article_level(ref) == expected


def test_groups_at_article_level_truncate_and_merge_identical_groups() -> None:
    expected = [["gdpr/art-17"], ["gdpr/art-17/par-3"], ["gdpr/art-6/par-1", "gdpr/art-9"]]

    assert groups_at(expected, "article") == [
        frozenset({"gdpr/art-17"}),
        frozenset({"gdpr/art-6", "gdpr/art-9"}),
    ]


def test_paragraph_level_applies_only_to_items_with_refs_below_the_article() -> None:
    assert groups_at([["gdpr/art-17"], ["gdpr-recitals/rec-65"]], "paragraph") is None
    assert groups_at([["gdpr/art-17"], ["gdpr/art-17/par-3"]], "paragraph") == [
        frozenset({"gdpr/art-17"}),
        frozenset({"gdpr/art-17/par-3"}),
    ]


# A chunk is listed by the refs it covers, as ingestion computes them: a chunk inside
# Art. 17(3) covers the paragraph, the article and the chapter.
PAR_3 = ("gdpr/chap-iii", "gdpr/art-17", "gdpr/art-17/par-3")
PAR_1 = ("gdpr/chap-iii", "gdpr/art-17", "gdpr/art-17/par-1")
OTHER = ("gdpr/chap-ii", "gdpr/art-6", "gdpr/art-6/par-1")


def test_recall_counts_the_groups_the_top_k_chunks_satisfy() -> None:
    groups = [frozenset({"gdpr/art-17/par-3"}), frozenset({"gdpr/art-6/par-1"})]
    ranked = [PAR_1, PAR_3, *[("x",)] * 3, OTHER]

    assert recall_at(ranked, groups, 1) == 0.0
    assert recall_at(ranked, groups, 5) == 0.5
    assert recall_at(ranked, groups, 10) == 1.0


def test_a_group_is_satisfied_by_any_of_its_refs() -> None:
    either = [frozenset({"gdpr/art-9", "gdpr/art-6/par-1"})]

    assert recall_at([OTHER], either, 5) == 1.0


def test_recall_needs_an_expected_group() -> None:
    with pytest.raises(ValueError, match="at least one expected group"):
        recall_at([PAR_3], [], 5)


def test_reciprocal_rank_is_one_over_the_first_satisfying_rank_within_k() -> None:
    groups = [frozenset({"gdpr/art-17/par-3"})]

    assert reciprocal_rank([OTHER, OTHER, PAR_3], groups, 10) == pytest.approx(1 / 3)
    assert reciprocal_rank([OTHER, OTHER, PAR_3], groups, 2) == 0.0
    assert reciprocal_rank([], groups, 10) == 0.0


def test_article_level_counts_a_neighbouring_paragraph_and_paragraph_level_does_not() -> None:
    expected = [["gdpr/art-17/par-3"]]
    ranked = [PAR_1]

    assert retrieval_scores(ranked, groups_at(expected, "article") or []) == {
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr@10": 1.0,
    }
    assert retrieval_scores(ranked, groups_at(expected, "paragraph") or []) == {
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
    }


def test_bootstrap_interval_contains_the_mean_and_reproduces() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0]

    first = bootstrap_mean(values)
    second = bootstrap_mean(values)

    assert first == second
    assert first is not None
    assert first.mean == pytest.approx(0.6875)
    assert 0.0 <= first.low < first.mean < first.high <= 1.0
    assert first.n == 8


def test_bootstrap_of_a_constant_has_no_width_and_of_nothing_is_none() -> None:
    estimate = bootstrap_mean([0.5] * 5)

    assert estimate is not None
    assert (estimate.low, estimate.mean, estimate.high) == pytest.approx((0.5, 0.5, 0.5))
    assert bootstrap_mean([]) is None


def test_paired_difference_resamples_items_together() -> None:
    # Every item improves by exactly 0.25, so the paired interval is exactly that, although
    # the items themselves vary widely.
    before = [0.0, 0.25, 0.5, 0.75]
    after = [0.25, 0.5, 0.75, 1.0]

    delta = paired_difference(after, before)

    assert delta is not None
    assert (delta.low, delta.mean, delta.high) == pytest.approx((0.25, 0.25, 0.25))
    with pytest.raises(ValueError, match="differ in length"):
        paired_difference([1.0], [])


def test_percentile_interpolates() -> None:
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([], 50) is None
