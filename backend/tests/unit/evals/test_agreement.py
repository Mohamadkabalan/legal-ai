"""Judge validation: κ, the labelling sample, blind and resumable labelling, agreement."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from lex.evals.agreement import (
    FAITHFUL,
    build_agreement,
    cohen_kappa,
    kappa_estimate,
    label,
    labellable,
    load_labels,
    render_agreement,
    render_blind,
    sample_for_labelling,
    self_consistency,
)
from lex.evals.answers import AnswerItem
from lex.evals.judges import RUBRICS, VERDICTS, Judges, Rubrics
from lex.llm.client import LLMClient
from lex.llm.types import LLMRequest
from tests.unit.evals.records import answered, refused, report
from tests.unit.evals.scripted import ScriptedLLM

REPO = Path(__file__).parents[4]


def test_kappa_matches_a_worked_example() -> None:
    # 50 items: both yes 20, only A yes 5, only B yes 10, both no 15.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    # p_o = 0.7, p_e = 0.5 * 0.6 + 0.5 * 0.4 = 0.5.
    assert cohen_kappa(a, b, ["no", "yes"]) == pytest.approx(0.4)
    assert cohen_kappa(a, a, ["no", "yes"]) == pytest.approx(1.0)


def test_linear_weights_give_partial_credit_to_near_misses() -> None:
    a = ["INCORRECT", "PARTIAL", "CORRECT"]
    b = ["INCORRECT", "CORRECT", "PARTIAL"]

    # Observed weighted disagreement 1/3, expected 4/9.
    assert cohen_kappa(a, b, VERDICTS, weighted=True) == pytest.approx(0.25)
    assert cohen_kappa(a, b, VERDICTS) == pytest.approx(0.0)


def test_kappa_is_undefined_when_both_raters_never_vary() -> None:
    assert cohen_kappa(["yes"] * 4, ["yes"] * 4, FAITHFUL) is None
    assert kappa_estimate(["yes"] * 4, ["yes"] * 4, FAITHFUL) is None
    assert cohen_kappa([], [], FAITHFUL) is None


def test_the_kappa_interval_contains_the_point_estimate() -> None:
    a = ["yes", "no"] * 10
    b = ["yes", "no"] * 8 + ["no", "no", "yes", "yes"]

    estimate = kappa_estimate(a, b, FAITHFUL)

    assert estimate is not None
    assert estimate.low <= estimate.mean <= estimate.high
    assert estimate.n == 20


def items() -> list[AnswerItem]:
    made = []
    for n in range(12):
        verdict = ("CORRECT", "PARTIAL", "INCORRECT")[n % 3]
        claims = ("SUPPORTED",) if n % 4 else ("SUPPORTED", "UNSUPPORTED")
        category = "single_article" if n < 8 else "recital"
        made.append(answered(f"item-{n:02d}", verdict, *claims, category=category))
    return made


def test_the_sample_is_deterministic_and_takes_strata_in_turn() -> None:
    pool = items()

    sample = sample_for_labelling(pool, size=6)

    assert [i.id for i in sample] == [i.id for i in sample_for_labelling(pool, size=6)]
    assert len({i.id for i in sample}) == 6
    strata = Counter(
        (i.category, bool(i.faithfulness and i.faithfulness.fully_faithful),
         i.correctness.verdict if i.correctness else None)
        for i in sample
    )  # fmt: skip
    assert max(strata.values()) == 1  # 6 items from 6 different strata
    assert len(sample_for_labelling(pool, size=50)) == 12


def test_only_answered_judged_items_can_be_labelled() -> None:
    built = report([answered("a"), refused("b", answerable=True), answered("c", correctness=None)])

    assert [i.id for i in labellable(built)] == ["a"]


def test_the_labeller_never_sees_the_judges() -> None:
    item = answered("x", "INCORRECT", "UNSUPPORTED")

    shown = render_blind(item, "1 of 1")

    assert "[S1] Art. 30(1) GDPR" in shown
    assert "An answer [Art. 30(1) GDPR]." in shown
    assert "Each controller shall keep a record." in shown
    assert "The reference." in shown
    assert "1. Point." in shown
    for leak in ("INCORRECT", "UNSUPPORTED", "Rationale", "Judged", "Overall."):
        assert leak not in shown


class ScriptedIO:
    def __init__(self, answers: list[str]) -> None:
        self.answers: Iterator[str] = iter(answers)
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, prompt: str) -> str:
        return next(self.answers)


def test_labelling_saves_each_label_and_resumes(tmp_path: Path) -> None:
    built = report(items())
    path = tmp_path / "labels" / "run.jsonl"

    first = ScriptedIO(["y", "c", "a note", "x", "n", "p", "", "y", "q"])
    assert label(built, path, "Reviewer", first, size=4) == (2, 2)
    second = ScriptedIO(["n", "i", "", "y", "c", ""])
    assert label(built, path, "Reviewer", second, size=4) == (2, 0)

    labels = load_labels(path)
    assert len(labels) == 4
    assert len(path.read_text().splitlines()) == 4
    sample = [i.id for i in sample_for_labelling(labellable(built), 4)]
    assert [labels[i].correctness for i in sample] == ["CORRECT", "PARTIAL", "INCORRECT", "CORRECT"]
    assert labels[sample[0]].note == "a note"
    assert labels[sample[1]].note is None
    assert labels[sample[1]].faithful is False
    assert second.shown[0].startswith("=")
    assert "3 of 4" in second.shown[0]


def test_agreement_compares_labels_with_the_judges(tmp_path: Path) -> None:
    built = report(items())
    path = tmp_path / "run.jsonl"
    # Agree with the judges on every item.
    answers = []
    for item in sample_for_labelling(labellable(built), 12):
        assert item.faithfulness is not None
        assert item.correctness is not None
        answers += ["y" if item.faithfulness.fully_faithful else "n",
                    item.correctness.verdict[0].lower(), ""]  # fmt: skip
    label(built, path, "Reviewer", ScriptedIO(answers), size=12)

    result = build_agreement(built, load_labels(path), path, None)

    assert result.labelled == 12
    assert result.faithfulness.kappa is not None
    assert result.faithfulness.kappa.mean == 1.0
    assert result.correctness.kappa is not None
    assert result.correctness.kappa.mean == 1.0
    assert result.correctness.kappa_binary is not None
    assert result.passes("faithfulness")
    assert result.passes("correctness")
    assert result.correctness.confusion == [[4, 0, 0], [0, 4, 0], [0, 0, 4]]
    text = render_agreement(result)
    assert "Incomplete" in text  # 12 of the 30 a full sample has
    assert "meets the target κ ≥ 0.6" in text
    assert "Not measured" in text


async def test_self_consistency_reruns_both_judges_with_fresh_samples() -> None:
    def flip(request: LLMRequest) -> dict[str, object]:
        return {
            "key_points": [{"key_point": 1, "label": "NOT_COVERED", "rationale": "."}],
            "material_error": False,
            "verdict": "PARTIAL",
            "rationale": ".",
        }

    provider = ScriptedLLM(CorrectnessOutput=flip)
    judges = Judges(LLMClient(provider), Rubrics.load(REPO / RUBRICS))
    pool = [answered("a", "CORRECT"), answered("b", "PARTIAL")]

    measured = await self_consistency(pool, judges, concurrency=2)

    assert provider.count("FaithfulnessOutput") == provider.count("CorrectnessOutput") == 4
    assert measured.samples == 3
    assert measured.items == 2
    assert measured.faithfulness_unanimous == 1.0
    # a: CORRECT then PARTIAL twice; b: PARTIAL three times.
    assert measured.correctness_unanimous == 0.5
    assert set(measured.correctness_kappa) == {"0-1", "0-2", "1-2"}
