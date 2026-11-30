"""The review loop with scripted answers: every decision is saved as it is made."""

from collections import deque
from collections.abc import Iterable
from pathlib import Path

import pytest
import yaml

from lex.evals.corpus import Corpus
from lex.evals.dataset import Dataset, load_dataset, save_dataset
from lex.evals.review import review
from tests.unit.evals.samples import item


class ScriptedIO:
    def __init__(self, answers: Iterable[str], edits: Iterable[str | None] = ()) -> None:
        self.answers = deque(answers)
        self.edits = deque(edits)
        self.shown: list[str] = []
        self.edited: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, prompt: str) -> str:
        return self.answers.popleft()

    def edit(self, text: str) -> str | None:
        self.edited.append(text)
        return self.edits.popleft()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "golden.yaml"
    items = [item(id="a"), item(id="b"), item(id="c")]
    save_dataset(path, Dataset(corpus_sha256="x", items=items))
    return path


def statuses(path: Path) -> list[str]:
    return [i.review.status for i in load_dataset(path).items]


def test_approve_reject_and_skip_are_saved_with_the_reviewer(path: Path, corpus: Corpus) -> None:
    io = ScriptedIO(["a", "r", "duplicate of a", "s"])

    decided = review(path, corpus, "Reviewer", io)

    assert decided == {"approved": 1, "edited": 0, "rejected": 1, "skipped": 1}
    dataset = load_dataset(path)
    assert statuses(path) == ["approved", "rejected", "unreviewed"]
    assert dataset.items[0].review.reviewer == "Reviewer"
    assert dataset.items[0].review.reviewed_at is not None
    assert dataset.items[1].review.notes == "duplicate of a"


def test_the_item_is_shown_with_the_text_of_its_sources(path: Path, corpus: Corpus) -> None:
    io = ScriptedIO(["q"])

    review(path, corpus, "Reviewer", io)

    [shown] = io.shown
    assert "=== a (1 of 3) ===" in shown
    assert "1. gdpr/art-17/par-3 = Art. 17(3) GDPR" in shown
    assert "-- Art. 17(3) GDPR --" in shown
    assert "Paragraphs 1 and 2 shall not apply" in shown


def test_quitting_keeps_earlier_decisions_and_resuming_starts_at_the_next_item(
    path: Path, corpus: Corpus
) -> None:
    review(path, corpus, "Reviewer", ScriptedIO(["a", "q"]))
    io = ScriptedIO(["a", "a"])

    review(path, corpus, "Reviewer", io)

    assert "=== b (1 of 2) ===" in io.shown[0]
    assert statuses(path) == ["approved", "approved", "approved"]


def test_a_note_is_saved_and_the_item_stays_open(path: Path, corpus: Corpus) -> None:
    review(path, corpus, "Reviewer", ScriptedIO(["n", "check par. 3", "x", "q"]))

    first = load_dataset(path).items[0]
    assert first.review.status == "unreviewed"
    assert first.review.notes == "check par. 3"
    assert first.review.reviewer is None  # a note is not a decision


def test_an_edit_is_validated_against_the_corpus_and_saved(path: Path, corpus: Corpus) -> None:
    def edited(**changes: object) -> str:
        fields = item(id="a").model_dump(mode="json")
        keep = ("history", "question", "expected_sources", "reference_answer", "key_points", "tags")
        return yaml.safe_dump({**{k: fields[k] for k in keep}, **changes}, sort_keys=False)

    io = ScriptedIO(
        ["e", "y", "q"],
        edits=[
            edited(expected_sources=[["gdpr/art-17/par-99"]]),  # not in the corpus
            edited(question="Must we erase the data of a customer who asks?"),
        ],
    )

    decided = review(path, corpus, "Reviewer", io)

    assert decided["edited"] == 1
    assert "not saved: refs not in the corpus: gdpr/art-17/par-99" in io.shown
    first = load_dataset(path).items[0]
    assert first.review.status == "edited"
    assert first.question == "Must we erase the data of a customer who asks?"
    assert io.edited[0].startswith("history: []\nquestion: Do we have to delete")


def test_an_abandoned_edit_changes_nothing(path: Path, corpus: Corpus) -> None:
    io = ScriptedIO(["e", "q"], edits=[None])

    review(path, corpus, "Reviewer", io)

    assert "unchanged" in io.shown
    assert statuses(path) == ["unreviewed"] * 3


def test_named_items_are_reviewed_whatever_their_status(path: Path, corpus: Corpus) -> None:
    review(path, corpus, "Reviewer", ScriptedIO(["a", "a", "a"]))

    review(path, corpus, "Other", ScriptedIO(["r", ""]), item_ids=["b"])

    assert statuses(path) == ["approved", "rejected", "approved"]
    assert load_dataset(path).items[1].review.reviewer == "Other"
