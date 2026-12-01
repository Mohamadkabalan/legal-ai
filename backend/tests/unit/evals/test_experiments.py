"""The experiments: the pre-registered matrix, paired comparisons and generated tables."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from lex.evals.config import load_eval_config
from lex.evals.experiments import (
    END,
    START,
    Index,
    RunRecord,
    compare,
    item_values,
    load_matrix,
    render,
    write_doc,
)
from tests.unit.evals.records import answered, refused, report

REPO = Path(__file__).parents[4]


def test_the_committed_matrix_names_existing_configs_differing_in_one_factor() -> None:
    matrix = load_matrix(REPO / "evals" / "experiments.yaml")
    base = load_eval_config(REPO / "evals" / "configs" / f"{matrix.baseline}.yaml")

    runs = matrix.runs()

    assert runs[0].config == matrix.baseline
    assert runs[0].level == "answers"
    assert sum(v.level == "answers" for v in runs) == 5  # the baseline and 4 variants
    for variant in runs[1:]:
        config = load_eval_config(REPO / "evals" / "configs" / f"{variant.config}.yaml")
        assert config.name == variant.config
        changed = {
            k
            for k, v in config.retrieval.model_dump().items()
            if v != getattr(base.retrieval, k) and k != "rerank_timeout_s"
        }
        if config.reranker_model != base.reranker_model and "rerank" not in changed:
            changed.add("reranker_model")  # rerank-off names no reranker, as it runs none
        assert len(changed) == 1, (variant.config, changed)


def scores(mrr: float) -> dict[str, Any]:
    return {
        "final": {"article": {"recall@5": 1.0, "recall@10": 1.0, "mrr@10": mrr}, "paragraph": None},
        "fused": {"article": None, "paragraph": None},
    }


def test_item_values_follow_the_report_definitions() -> None:
    built = report(
        [
            answered("a", "CORRECT", "SUPPORTED", "UNSUPPORTED", scores=scores(1.0)),
            answered("b", "PARTIAL", scores=scores(0.5)),
            refused("c", answerable=True),
            refused("d", answerable=False),
            answered("e", outcome="failure", answer=None, faithfulness=None, correctness=None),
        ]
    )

    values = item_values(built)

    assert values["mrr@10"] == {"a": 1.0, "b": 0.5}
    assert values["faithfulness"] == {"a": 0.5, "b": 1.0}
    assert values["citation_accuracy"] == {"a": 0.5, "b": 1.0}
    assert values["correct"] == {"a": 1.0, "b": 0.0}
    assert values["false_refusal"] == {"a": 0.0, "b": 0.0, "c": 1.0}
    assert values["correct_refusal"] == {"d": 1.0}


def test_comparisons_are_paired_over_the_common_items() -> None:
    baseline = {"mrr@10": {"a": 1.0, "b": 0.5, "c": 0.0}}
    variant = {"mrr@10": {"a": 0.5, "b": 0.5}}

    cell = compare(variant, baseline, "mrr@10", is_baseline=False)

    assert cell.value is not None
    assert cell.value.mean == 0.5
    assert cell.value.n == 2
    assert cell.delta is not None
    assert cell.delta.mean == pytest.approx(-0.25)
    assert cell.baseline == 0.75
    assert compare(baseline, baseline, "mrr@10", is_baseline=True).delta is None


def record(config: str, run_id: str, level: str = "answers") -> RunRecord:
    return RunRecord(
        config=config,
        level=level,  # type: ignore[arg-type]
        run_id=run_id,
        command=f"lex-eval run --config evals/configs/{config}.yaml",
        finished_at=datetime(2026, 11, 30, tzinfo=UTC),
    )


def test_the_tables_trace_every_row_to_a_run() -> None:
    matrix = load_matrix(REPO / "evals" / "experiments.yaml")
    good = [answered(f"i{n}", scores=scores(1.0)) for n in range(10)]
    worse = [answered(f"i{n}", "INCORRECT", "UNSUPPORTED", scores=scores(0.0)) for n in range(10)]
    reports = {"base-run": report(good), "fixed-run": report(worse)}
    index = Index(runs={"default": record("default", "base-run"),
                        "chunking-fixed": record("chunking-fixed", "fixed-run")})  # fmt: skip

    text = render(matrix, index, reports.__getitem__)

    assert "Baseline: `default`, run `base-run` (**provisional**" in text
    assert "### (a) Chunking" in text
    assert "| `chunking-fixed` | `fixed-run` | answers | 10 |" in text
    assert "0.000 (**-1.000 [-1.000, -1.000]** ↓)" in text  # MRR fell on every item
    assert "| `chunking-noprefix` | not run |" in text
    assert "- `chunking-fixed`: `lex-eval run --config evals/configs/chunking-fixed.yaml`" in text


def test_only_the_generated_block_of_the_doc_is_replaced(tmp_path: Path) -> None:
    doc = tmp_path / "EXPERIMENTS.md"
    doc.write_text(f"# Title\n\n{START}\nold\n{END}\n\n## Analysis\n\nBy hand.\n")

    write_doc(doc, "new tables")

    assert doc.read_text() == f"# Title\n\n{START}\nnew tables\n{END}\n\n## Analysis\n\nBy hand.\n"
