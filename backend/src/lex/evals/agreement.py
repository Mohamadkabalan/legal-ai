"""Validating the judges against human labels (``lex-eval label`` and ``lex-eval
agreement``; PLAN.md, section 8.7).

1. ``sample_for_labelling`` draws 30 answered, judged items of a run with a fixed seed,
   stratified by category and by the judges' verdicts: strata take turns, so rare
   verdicts (unfaithful, incorrect) are over-represented. That suits estimating κ, and
   the docs say so.
2. ``label`` shows each item **blind** (never the judges' verdicts) and records the
   labeller's verdicts in ``evals/labels/<run_id>.jsonl``, one line per item, written as
   soon as it is given; a second session skips what is labelled already.
3. ``agreement`` compares the labels with the judges: percent agreement and Cohen's κ
   with bootstrap intervals and confusion matrices; for correctness, κ is reported
   linear-weighted over the three ordered verdicts and binary (correct or not). Judge
   self-consistency re-runs both judges twice more on the labelled items, with fresh
   samples (``sample=1, 2``), and compares the three runs.
"""

import textwrap
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import AwareDatetime, BaseModel

from lex.evals.answer_report import AnswerReport
from lex.evals.answers import AnswerItem
from lex.evals.concurrency import map_bounded
from lex.evals.judges import VERDICTS, CitedText, JudgeOutputError, Judges, Verdict
from lex.evals.metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, CONFIDENCE, Estimate
from lex.llm.errors import BudgetExhaustedError, LLMError

LABELS_DIR = Path("evals/labels")
SAMPLE_SIZE = 30
SAMPLE_SEED = 0
KAPPA_TARGET = 0.6
"""Acceptance: "substantial" agreement (Landis and Koch) for each judge."""
REPEATS = (1, 2)
"""The extra judge samples of the self-consistency check."""

FAITHFUL = ("no", "yes")


# --- Sampling ------------------------------------------------------------------------------


def labellable(report: AnswerReport) -> list[AnswerItem]:
    """Answered items with both verdicts: what the labeller and the judges both judge."""
    return [
        i
        for i in report.items
        if i.outcome == "answer"
        and i.faithfulness is not None
        and i.faithfulness.fully_faithful is not None
        and i.correctness is not None
    ]


def _stratum(item: AnswerItem) -> tuple[str, bool, str]:
    faithful = bool(item.faithfulness and item.faithfulness.fully_faithful)
    verdict = item.correctness.verdict if item.correctness else ""
    return item.category, faithful, verdict


def sample_for_labelling(
    items: Sequence[AnswerItem], size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED
) -> list[AnswerItem]:
    """``size`` items: each stratum (category, judged faithful, correctness verdict) is
    shuffled with ``seed``, then strata give one item each in turn until ``size``."""
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, bool, str], list[AnswerItem]] = {}
    for item in sorted(items, key=lambda i: i.id):
        strata.setdefault(_stratum(item), []).append(item)
    queues = [
        [members[i] for i in rng.permutation(len(members))] for _, members in sorted(strata.items())
    ]
    chosen: list[AnswerItem] = []
    while len(chosen) < size and any(queues):
        for queue in queues:
            if queue and len(chosen) < size:
                chosen.append(queue.pop(0))
    return chosen


# --- Labels --------------------------------------------------------------------------------


class Label(BaseModel):
    item_id: str
    faithful: bool
    correctness: Verdict
    note: str | None = None
    labeller: str
    labelled_at: AwareDatetime


def labels_path(run_id: str, directory: Path = LABELS_DIR) -> Path:
    return directory / f"{run_id}.jsonl"


def load_labels(path: Path) -> dict[str, Label]:
    """The labels given so far; a later line for the same item replaces an earlier one."""
    if not path.exists():
        return {}
    lines = path.read_text("utf-8").splitlines()
    labels = [Label.model_validate_json(line) for line in lines if line.strip()]
    return {label.item_id: label for label in labels}


def append_label(path: Path, label: Label) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(label.model_dump_json() + "\n")
        file.flush()


class LabelIO(Protocol):
    def show(self, text: str) -> None: ...

    def ask(self, prompt: str) -> str: ...


_CORRECTNESS: dict[str, Verdict] = {"c": "CORRECT", "p": "PARTIAL", "i": "INCORRECT"}
SOURCE_WIDTH = 100


def render_blind(item: AnswerItem, position: str) -> str:
    """Everything the labeller needs and nothing the judges said."""
    rule = "=" * SOURCE_WIDTH
    lines = [rule, f"{position}   {item.id} ({item.category})", rule, ""]
    if item.history:
        lines.append("EARLIER CONVERSATION")
        lines += [f"  {t.role}: {t.content}" for t in item.history]
        lines.append("")
    lines += ["QUESTION", _wrap(item.question), "", "ANSWER", _wrap(item.rendered_answer() or "")]
    lines += ["", "CITED SOURCES"]
    for source in item.cited:
        lines += [f"  [{source.handle}] {source.citation_label}", _wrap(source.text, "    ")]
    lines += ["", "REFERENCE ANSWER", _wrap(item.reference_answer), "", "KEY POINTS"]
    lines += [f"  {n}. {point}" for n, point in enumerate(item.key_points, start=1)]
    return "\n".join(lines) + "\n"


def _wrap(text: str, indent: str = "  ") -> str:
    return "\n".join(
        textwrap.fill(paragraph, SOURCE_WIDTH, initial_indent=indent, subsequent_indent=indent)
        for paragraph in text.splitlines()
        if paragraph.strip()
    )


class _QuitError(Exception):
    pass


def _choice[T](io: LabelIO, prompt: str, options: dict[str, T]) -> T:
    while True:
        answer = io.ask(prompt).strip().lower()[:1]
        if answer == "q":
            raise _QuitError
        if answer in options:
            return options[answer]


def label(
    report: AnswerReport,
    path: Path,
    labeller: str,
    io: LabelIO,
    *,
    size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> tuple[int, int]:
    """Label the sample, skipping items labelled already. Returns (labelled now, left)."""
    sample = sample_for_labelling(labellable(report), size, seed)
    done = load_labels(path)
    queue = [item for item in sample if item.id not in done]
    labelled = 0
    for n, item in enumerate(queue, start=1):
        io.show(render_blind(item, f"{len(done) + n} of {len(sample)}"))
        try:
            faithful = _choice(
                io,
                "Is every statement about the law supported by the source it cites? [y]es [n]o "
                "[q]uit",
                {"y": True, "n": False},
            )
            correctness = _choice(
                io,
                "Correctness against the reference: [c]orrect [p]artial [i]ncorrect [q]uit",
                _CORRECTNESS,
            )
        except _QuitError:
            break
        note = io.ask("note (optional)").strip() or None
        append_label(
            path,
            Label(
                item_id=item.id,
                faithful=faithful,
                correctness=correctness,
                note=note,
                labeller=labeller,
                labelled_at=datetime.now(UTC).replace(microsecond=0),
            ),
        )
        labelled += 1
    return labelled, len(queue) - labelled


# --- Agreement statistics -------------------------------------------------------------------


def cohen_kappa(
    a: Sequence[str], b: Sequence[str], categories: Sequence[str], *, weighted: bool = False
) -> float | None:
    """Cohen's κ of two raters over ``categories``; ``weighted``: linear weights, for
    ordered categories. ``None`` when κ is undefined (both raters always chose the same
    single category)."""
    if len(a) != len(b):
        raise ValueError("the two raters labelled different numbers of items")
    if not a:
        return None
    index = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    observed = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        observed[index[x], index[y]] += 1
    observed /= len(a)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    positions = np.arange(k)
    if weighted and k > 1:
        disagreement = np.abs(positions[:, None] - positions[None, :]) / (k - 1)
    else:
        disagreement = (positions[:, None] != positions[None, :]).astype(float)
    chance = float((disagreement * expected).sum())
    if chance == 0:
        return None
    return 1 - float((disagreement * observed).sum()) / chance


def kappa_estimate(
    a: Sequence[str], b: Sequence[str], categories: Sequence[str], *, weighted: bool = False
) -> Estimate | None:
    """κ with a percentile-bootstrap interval over items (resamples where κ is undefined
    are left out). ``mean`` holds the point estimate."""
    point = cohen_kappa(a, b, categories, weighted=weighted)
    if point is None:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for indices in rng.integers(0, len(a), size=(BOOTSTRAP_RESAMPLES, len(a))):
        kappa = cohen_kappa(
            [a[i] for i in indices], [b[i] for i in indices], categories, weighted=weighted
        )
        if kappa is not None:
            values.append(kappa)
    alpha = (1 - CONFIDENCE) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return Estimate(point, float(low), float(high), len(a))


def agreement_estimate(a: Sequence[str], b: Sequence[str]) -> Estimate | None:
    if not a:
        return None
    matches = np.asarray([x == y for x, y in zip(a, b, strict=True)], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = matches[rng.integers(0, len(a), size=(BOOTSTRAP_RESAMPLES, len(a)))].mean(axis=1)
    alpha = (1 - CONFIDENCE) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return Estimate(float(matches.mean()), float(low), float(high), len(a))


def confusion(
    human: Sequence[str], judge: Sequence[str], categories: Sequence[str]
) -> list[list[int]]:
    """Rows: the human label; columns: the judge's."""
    index = {c: i for i, c in enumerate(categories)}
    matrix = [[0] * len(categories) for _ in categories]
    for h, j in zip(human, judge, strict=True):
        matrix[index[h]][index[j]] += 1
    return matrix


class Comparison(BaseModel):
    categories: list[str]
    percent_agreement: Estimate | None
    kappa: Estimate | None
    """Unweighted for faithfulness; linear-weighted for correctness."""
    kappa_binary: Estimate | None = None
    """Correctness only: CORRECT against PARTIAL or INCORRECT."""
    confusion: list[list[int]]


def compare(
    human: Sequence[str], judge: Sequence[str], categories: Sequence[str], *, ordered: bool
) -> Comparison:
    comparison = Comparison(
        categories=list(categories),
        percent_agreement=agreement_estimate(human, judge),
        kappa=kappa_estimate(human, judge, categories, weighted=ordered),
        confusion=confusion(human, judge, categories),
    )
    if ordered:
        best = categories[-1]
        binary = ("other", best)
        comparison.kappa_binary = kappa_estimate(
            [h if h == best else "other" for h in human],
            [j if j == best else "other" for j in judge],
            binary,
        )
    return comparison


class SelfConsistency(BaseModel):
    samples: int
    """Judge runs compared: the run's own verdicts and the repeats."""
    items: int
    faithfulness_kappa: dict[str, float | None]
    """Pairwise κ between runs, keyed ``"0-1"``, ``"0-2"``, ``"1-2"``."""
    faithfulness_unanimous: float | None
    """Items on which every run gave the same verdict."""
    correctness_kappa: dict[str, float | None]
    correctness_unanimous: float | None
    failed: int
    """Repeat judge calls that failed; their items are left out."""


class AgreementReport(BaseModel):
    run_id: str
    created_at: AwareDatetime
    labels: str
    labelled: int
    sample_size: int
    labellers: list[str]
    faithfulness: Comparison
    correctness: Comparison
    self_consistency: SelfConsistency | None
    kappa_target: float = KAPPA_TARGET

    def passes(self, name: Literal["faithfulness", "correctness"]) -> bool | None:
        kappa = getattr(self, name).kappa
        return None if kappa is None else kappa.mean >= KAPPA_TARGET


def _faithful(value: bool) -> str:
    return FAITHFUL[value]


def judged_pairs(report: AnswerReport, labels: dict[str, Label]) -> list[tuple[AnswerItem, Label]]:
    by_id = {item.id: item for item in labellable(report)}
    return [(by_id[i], label) for i, label in sorted(labels.items()) if i in by_id]


async def self_consistency(
    items: Sequence[AnswerItem], judges: Judges, *, concurrency: int
) -> SelfConsistency:
    """Both judges again on ``items``, once per repeat, each with a fresh sample."""

    async def again(item: AnswerItem) -> tuple[list[str], list[str]] | None:
        cited = [CitedText(c.handle, c.citation_label, c.text) for c in item.cited]
        faithful: list[str] = []
        verdicts: list[str] = []
        if item.faithfulness is None or item.correctness is None or item.answer is None:
            return None
        faithful.append(_faithful(bool(item.faithfulness.fully_faithful)))
        verdicts.append(item.correctness.verdict)
        for sample in REPEATS:
            try:
                f = await judges.faithfulness(item.question, item.answer, cited, sample=sample)
                c = await judges.correctness(
                    item.question,
                    item.history,
                    item.rendered_answer() or item.answer,
                    item.reference_answer,
                    item.key_points,
                    sample=sample,
                )
            except BudgetExhaustedError:
                raise
            except (LLMError, JudgeOutputError):
                return None
            faithful.append(_faithful(bool(f.fully_faithful)))
            verdicts.append(c.verdict)
        return faithful, verdicts

    results = await map_bounded(items, again, concurrency=concurrency)
    kept = [r for r in results if r is not None]
    runs = 1 + len(REPEATS)

    def pairwise(index: int, categories: Sequence[str], weighted: bool) -> dict[str, float | None]:
        return {
            f"{x}-{y}": cohen_kappa(
                [r[index][x] for r in kept],
                [r[index][y] for r in kept],
                categories,
                weighted=weighted,
            )
            for x, y in combinations(range(runs), 2)
        }

    def unanimous(index: int) -> float | None:
        if not kept:
            return None
        return sum(len(set(r[index])) == 1 for r in kept) / len(kept)

    return SelfConsistency(
        samples=runs,
        items=len(kept),
        faithfulness_kappa=pairwise(0, FAITHFUL, False),
        faithfulness_unanimous=unanimous(0),
        correctness_kappa=pairwise(1, VERDICTS, True),
        correctness_unanimous=unanimous(1),
        failed=len(results) - len(kept),
    )


def build_agreement(
    report: AnswerReport,
    labels: dict[str, Label],
    labels_file: Path,
    consistency: SelfConsistency | None,
    *,
    sample_size: int = SAMPLE_SIZE,
) -> AgreementReport:
    pairs = judged_pairs(report, labels)
    human_f = [_faithful(label.faithful) for _, label in pairs]
    judge_f = [_faithful(bool(i.faithfulness and i.faithfulness.fully_faithful)) for i, _ in pairs]
    human_c = [label.correctness for _, label in pairs]
    judge_c = [i.correctness.verdict if i.correctness else "INCORRECT" for i, _ in pairs]
    return AgreementReport(
        run_id=report.run.run_id,
        created_at=datetime.now(UTC).replace(microsecond=0),
        labels=str(labels_file),
        labelled=len(pairs),
        sample_size=sample_size,
        labellers=sorted({label.labeller for _, label in pairs}),
        faithfulness=compare(human_f, judge_f, FAITHFUL, ordered=False),
        correctness=compare(human_c, judge_c, VERDICTS, ordered=True),
        self_consistency=consistency,
    )


def _est(estimate: Estimate | None, percent: bool = False) -> str:
    if estimate is None:
        return "undefined"
    if percent:
        return f"{estimate.mean:.1%} [{estimate.low:.1%}, {estimate.high:.1%}]"
    return f"{estimate.mean:.3f} [{estimate.low:.3f}, {estimate.high:.3f}]"


def _matrix(comparison: Comparison) -> list[str]:
    head = "| Human \\ Judge | " + " | ".join(comparison.categories) + " |"
    lines = [head, "|---|" + "---|" * len(comparison.categories)]
    for category, row in zip(comparison.categories, comparison.confusion, strict=True):
        lines.append(f"| {category} | " + " | ".join(str(n) for n in row) + " |")
    return lines


def _verdict(passes: bool | None) -> str:
    if passes is None:
        return "κ undefined"
    return f"meets the target κ ≥ {KAPPA_TARGET}" if passes else f"**below** κ {KAPPA_TARGET}"


def render_agreement(report: AgreementReport) -> str:
    f, c = report.faithfulness, report.correctness
    lines = [f"# Judge agreement for `{report.run_id}`", ""]
    if report.labelled < report.sample_size:
        lines += [
            f"> **Incomplete:** {report.labelled} of the {report.sample_size} sampled items "
            "are labelled. Do not publish these numbers until the sample is complete.",
            "",
        ]
    lines += [
        f"- Labels: `{report.labels}` ({report.labelled} items, by "
        f"{', '.join(report.labellers) or 'nobody'})",
        f"- Computed: {report.created_at.isoformat()}",
        "- The sample is stratified by category and by the judges' verdicts, so rare "
        "verdicts are over-represented: suitable for estimating agreement, not for "
        "estimating how often the system is unfaithful or incorrect.",
        "",
        "Point estimates with 95% bootstrap intervals over the labelled items.",
        "",
        "## Faithfulness (fully faithful: yes or no)",
        "",
        f"- Agreement: {_est(f.percent_agreement, percent=True)}",
        f"- Cohen's κ: {_est(f.kappa)}: {_verdict(report.passes('faithfulness'))}",
        "",
        *_matrix(f),
        "",
        "## Correctness (correct, partial, incorrect)",
        "",
        f"- Agreement: {_est(c.percent_agreement, percent=True)}",
        f"- Cohen's κ, linear-weighted: {_est(c.kappa)}: {_verdict(report.passes('correctness'))}",
        f"- Cohen's κ, correct against not correct: {_est(c.kappa_binary)}",
        "",
        *_matrix(c),
        "",
        "## Judge self-consistency",
        "",
    ]
    sc = report.self_consistency
    if sc is None:
        lines.append("Not measured in this run (`--no-self-consistency`).")
    else:
        lines += [
            f"Each judge ran {sc.samples} times on the {sc.items} labelled items (the run's "
            f"verdict and {sc.samples - 1} fresh samples); {sc.failed} items were left out "
            "because a repeat failed.",
            "",
            "| Judge | Same verdict in every run | Pairwise κ |",
            "|---|---|---|",
            f"| Faithfulness | {_share(sc.faithfulness_unanimous)} | "
            f"{_pairs(sc.faithfulness_kappa)} |",
            f"| Correctness (linear-weighted κ) | {_share(sc.correctness_unanimous)} | "
            f"{_pairs(sc.correctness_kappa)} |",
        ]
    return "\n".join(lines).rstrip() + "\n"


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _pairs(values: dict[str, float | None]) -> str:
    return ", ".join(
        f"{key}: {'undefined' if v is None else f'{v:.3f}'}" for key, v in values.items()
    )


def write_agreement(report: AgreementReport, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "agreement.json").write_text(report.model_dump_json(indent=2) + "\n", "utf-8")
    path = directory / "agreement.md"
    path.write_text(render_agreement(report), "utf-8")
    return path
