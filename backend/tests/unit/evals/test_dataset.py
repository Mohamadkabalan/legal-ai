"""The golden dataset's schema, file format, split rule and checks."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from lex.evals.corpus import Corpus
from lex.evals.dataset import (
    Dataset,
    Review,
    check_dataset,
    check_quotas,
    dataset_sha256,
    dev_counts,
    dump_dataset,
    largest_remainder,
    load_dataset,
    save_dataset,
    status_counts,
)
from tests.unit.evals.samples import full_set, item


def test_a_valid_item_of_each_shape() -> None:
    assert item().active
    assert item(category="unanswerable").expected_sources == []
    assert len(item(category="follow_up").history) == 2


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"answerable": False}, "answerable must be True"),
        ({"expected_sources": []}, "every expected_sources group needs a ref"),
        ({"expected_sources": [["gdpr/art-17"], []]}, "every expected_sources group needs a ref"),
        ({"unanswerable_kind": "out_of_scope"}, "unanswerable_kind is for unanswerable items"),
        (
            {"history": [{"role": "user", "content": "Hi"}]},
            "only follow_up items have a history",
        ),
        ({"key_points": []}, "key_points"),
        ({"id": "Not A Slug"}, "id"),
    ],
)
def test_inconsistent_answerable_items_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        item(**fields)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"expected_sources": [["gdpr/art-1"]]}, "has no expected sources"),
        ({"unanswerable_kind": None}, "needs unanswerable_kind"),
        ({"answerable": True}, "answerable must be False"),
    ],
)
def test_inconsistent_unanswerable_items_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        item(category="unanswerable", **fields)


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"role": "user", "content": "First?"}],
        [{"role": "assistant", "content": "Hello."}, {"role": "user", "content": "First?"}],
    ],
)
def test_a_follow_up_history_alternates_from_user_to_assistant(
    history: list[dict[str, str]],
) -> None:
    with pytest.raises(ValidationError, match="history must alternate"):
        item(category="follow_up", history=history)


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate item ids: item-001"):
        Dataset(corpus_sha256="x", items=[item(), item()])


def test_select_excludes_rejected_items_and_filters_by_split() -> None:
    dataset = Dataset(
        corpus_sha256="x",
        items=[
            item(id="a", split="dev"),
            item(id="b"),
            item(id="c", review=Review(status="rejected")),
        ],
    )

    assert [i.id for i in dataset.select()] == ["a", "b"]
    assert [i.id for i in dataset.select("test")] == ["b"]
    assert dataset.provisional


def test_a_dataset_is_provisional_until_every_active_item_is_reviewed() -> None:
    reviewed = Dataset(
        corpus_sha256="x",
        items=[
            item(id="a", review=Review(status="approved")),
            item(id="b", review=Review(status="rejected")),
        ],
    )

    assert not reviewed.provisional


def test_largest_remainder_keeps_the_total() -> None:
    assert largest_remainder(19, {"a": 180.0, "b": 173.0, "c": 47.0}) == {"a": 9, "b": 8, "c": 2}
    assert largest_remainder(3, {"a": 1.0, "b": 1.0}) == {"a": 2, "b": 1}


def test_the_quotas_split_into_40_dev_and_80_test() -> None:
    dev = dev_counts(
        {
            "single_article": 30,
            "multi_article": 20,
            "recital": 15,
            "guidance": 15,
            "unanswerable": 20,
            "ambiguous": 10,
            "follow_up": 10,
        }
    )

    assert dev == {
        "single_article": 10,
        "multi_article": 7,
        "recital": 5,
        "guidance": 5,
        "unanswerable": 7,
        "ambiguous": 3,
        "follow_up": 3,
    }
    assert sum(dev.values()) == 40


def test_a_full_set_meets_the_quotas() -> None:
    assert check_quotas(full_set()) == []


def test_quota_check_reports_counts_injections_and_split() -> None:
    items = full_set()
    items = [i for i in items if i.id != "recital-015"]
    items[0] = items[0].model_copy(update={"split": "test"})  # single-article-001 was dev
    items = [i.model_copy(update={"unanswerable_kind": "out_of_scope"}) if i.id ==
             "unanswerable-001" else i for i in items]  # fmt: skip

    assert check_quotas(items) == [
        "recital: 14 items, the quota is 15",
        "3 prompt-injection items, expected 4",
        "single_article: 9 dev items, expected 10 of 30",
    ]


def test_check_dataset_finds_unknown_refs_and_another_corpus(corpus: Corpus) -> None:
    items = full_set()
    items[0] = items[0].model_copy(update={"expected_sources": [["gdpr/art-17/par-9"]]})
    dataset = Dataset(corpus_sha256="0" * 64, items=items)

    problems = check_dataset(dataset, corpus)

    assert problems[0].startswith("generated from corpus 000000000000, but the frozen corpus")
    assert problems[1:] == ["single-article-001: refs not in the corpus: gdpr/art-17/par-9"]
    assert check_dataset(dataset.model_copy(update={"corpus_sha256": corpus.sha256}), corpus) == [
        "single-article-001: refs not in the corpus: gdpr/art-17/par-9"
    ]


def test_save_and_load_round_trip_with_a_header(tmp_path: Path) -> None:
    dataset = Dataset(corpus_sha256="abc", items=full_set())
    path = tmp_path / "golden.yaml"

    save_dataset(path, dataset)

    text = path.read_text("utf-8")
    assert text.startswith("# The Lex golden dataset")
    assert "TO BE REVIEWED BY HAND" in text
    assert load_dataset(path) == dataset
    assert dataset_sha256(path) == dataset_sha256(path)
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind


def test_multi_line_strings_are_written_as_blocks() -> None:
    dataset = Dataset(corpus_sha256="abc", items=[item(reference_answer="One.\nTwo.")])

    assert "  reference_answer: |-\n    One.\n    Two.\n" in dump_dataset(dataset)


def test_status_counts_per_category_and_status() -> None:
    items = full_set()
    items[0] = items[0].model_copy(update={"review": Review(status="approved")})
    items[1] = items[1].model_copy(update={"review": Review(status="rejected")})

    counts = status_counts(Dataset(corpus_sha256="x", items=items))

    assert counts.total == 120
    assert counts.by_status == {"unreviewed": 118, "approved": 1, "edited": 0, "rejected": 1}
    assert counts.by_category["single_article"]["approved"] == 1
    assert counts.by_split == {"dev": 39, "test": 80}
