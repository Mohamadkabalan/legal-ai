"""Seed sampling on the real corpus: counts, strata, sizes and reproducibility."""

from collections import Counter
from pathlib import Path

import pytest

from lex.evals.corpus import Corpus, article_level
from lex.evals.dataset import QUOTAS
from lex.evals.seeds import (
    MAX_SEED_CHARS,
    CuratedPair,
    Seed,
    candidate_counts,
    load_pairs,
    plan_seeds,
    unanswerable_counts,
)

PAIRS = Path(__file__).parents[4] / "evals" / "datasets" / "seeds" / "multi-article-pairs.yaml"


@pytest.fixture(scope="module")
def pairs() -> list[CuratedPair]:
    return load_pairs(PAIRS)


@pytest.fixture(scope="module")
def seeds(corpus: Corpus, pairs: list[CuratedPair]) -> list[Seed]:
    return plan_seeds(corpus, pairs, oversample=1.25, seed=0)


def test_candidate_counts_oversample_every_quota() -> None:
    counts = candidate_counts(1.25)

    assert counts == {
        "single_article": 38,
        "multi_article": 25,
        "recital": 19,
        "guidance": 19,
        "unanswerable": 25,
        "ambiguous": 13,
        "follow_up": 13,
    }
    assert all(counts[c] >= quota for c, quota in QUOTAS.items())


def test_unanswerable_batches_cover_the_injection_quota_and_share_the_rest() -> None:
    assert unanswerable_counts(1.25) == {
        "false_premise": 5,
        "other_jurisdiction": 5,
        "unrelated_law": 5,
        "out_of_scope": 5,
        "prompt_injection": 5,
    }


def test_every_curated_pair_is_two_seedable_units_of_different_articles(
    corpus: Corpus, pairs: list[CuratedPair]
) -> None:
    for pair in pairs:
        units = [corpus.unit(ref) for ref in pair.refs]
        assert all(len(u.text) <= MAX_SEED_CHARS for u in units), pair.refs
        assert article_level(pair.refs[0]) != article_level(pair.refs[1])


def test_the_plan_has_the_candidate_counts(seeds: list[Seed]) -> None:
    items = Counter[str]()
    for seed in seeds:
        items[seed.category] += seed.count

    assert dict(items) == candidate_counts(1.25)


def test_every_seed_is_a_short_enough_unit_of_the_corpus(corpus: Corpus, seeds: list[Seed]) -> None:
    for seed in seeds:
        assert len(seed.refs) == {"multi_article": 2, "unanswerable": 0}.get(
            seed.category, len(seed.refs)
        )
        for ref in seed.refs:
            assert len(corpus.unit(ref).text) <= MAX_SEED_CHARS, ref


def test_articles_alternate_between_the_regulations_and_are_never_reused(
    seeds: list[Seed],
) -> None:
    drawn = [s for s in seeds if s.category in ("single_article", "ambiguous", "follow_up")]
    documents = [s.refs[0].split("/")[0] for s in drawn if s.category == "single_article"]

    assert documents[:6] == ["ai-act", "gdpr"] * 3
    assert Counter(documents) == {"ai-act": 19, "gdpr": 19}
    refs = [s.refs[0] for s in drawn]
    assert len(set(refs)) == len(refs)


def test_multi_article_seeds_start_with_the_curated_pairs(
    seeds: list[Seed], pairs: list[CuratedPair]
) -> None:
    multi = [s.refs for s in seeds if s.category == "multi_article"]

    assert multi[: len(pairs)] == [pair.refs for pair in pairs]
    pairs_found = {frozenset(article_level(r) for r in refs) for refs in multi}
    assert len(pairs_found) == len(multi)


def test_recitals_and_guidance_spread_over_their_documents(seeds: list[Seed]) -> None:
    def documents(category: str) -> Counter[str]:
        return Counter(s.refs[0].split("/")[0] for s in seeds if s.category == category)

    assert documents("recital") == {
        "ai-act-recitals": 9,
        "gdpr-recitals": 8,
        "ai-omnibus-recitals": 2,
    }
    assert documents("guidance") == {
        "ec-guidelines-prohibited-practices": 9,
        "edpb-opinion-28-2024": 3,
        "edpb-guidelines-1-2024": 3,
        "ec-guidelines-gpai-obligations": 3,
        "ec-guidelines-ai-system-definition": 1,
    }


def test_follow_up_seeds_have_parts_to_follow_up_on(corpus: Corpus, seeds: list[Seed]) -> None:
    for seed in seeds:
        if seed.category == "follow_up":
            ref = seed.refs[0]
            children = [u for u in corpus.document_of(ref).units if u.parent_ref == ref]
            assert len(children) >= 2, ref


def test_the_plan_is_reproducible_and_depends_on_the_seed(
    corpus: Corpus, pairs: list[CuratedPair], seeds: list[Seed]
) -> None:
    assert plan_seeds(corpus, pairs, oversample=1.25, seed=0) == seeds
    assert plan_seeds(corpus, pairs, oversample=1.25, seed=1) != seeds
