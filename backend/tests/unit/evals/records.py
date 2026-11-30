"""Answer eval records for tests, built without running anything."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from lex.evals.answer_report import AnswerReport, build_report
from lex.evals.answers import AnswerItem, LLMCall
from lex.evals.judges import (
    ClaimVerdict,
    Correctness,
    Faithfulness,
    JudgeCall,
    KeyPointVerdict,
)
from lex.evals.report import GitState, RunInfo

CALL = JudgeCall(
    model="fake-model",
    cached=False,
    cost_usd=Decimal("0.02"),
    latency_ms=900,
    prompt_version="judge-v1+abc",
)


def llm_call(cost: str = "0.05", *, cached: bool = False) -> LLMCall:
    return LLMCall(
        model="fake-model",
        cached=cached,
        cost_usd=Decimal(cost),
        latency_ms=1000,
        input_tokens=100,
        output_tokens=50,
    )


def faithfulness(*labels: str) -> Faithfulness:
    claims = [
        ClaimVerdict.model_validate(
            {
                "claim": f"Claim {n}.",
                "citations": ["S1"],
                "label": label,
                "support": [{"handle": "S1", "supports": label == "SUPPORTED"}],
                "rationale": f"Rationale {n}.",
            }
        )
        for n, label in enumerate(labels, start=1)
    ]
    supported = sum(label == "SUPPORTED" for label in labels)
    return Faithfulness(
        claims=claims,
        rationale="Overall.",
        pairs=len(labels),
        supported_pairs=supported,
        call=CALL,
    )


def correctness(verdict: str, *labels: str) -> Correctness:
    labels = labels or ("COVERED",)
    return Correctness(
        key_points=[
            KeyPointVerdict.model_validate({"key_point": n, "label": label, "rationale": "."})
            for n, label in enumerate(labels, start=1)
        ],
        material_error=False,
        verdict=verdict,  # type: ignore[arg-type]
        rationale=f"Judged {verdict}.",
        call=CALL,
    )


def answered(item_id: str, verdict: str = "CORRECT", *claims: str, **fields: Any) -> AnswerItem:
    claims = claims or ("SUPPORTED",)
    defaults: dict[str, Any] = {
        "id": item_id,
        "category": "single_article",
        "split": "test",
        "review_status": "unreviewed",
        "answerable": True,
        "unanswerable_kind": None,
        "question": f"Question {item_id}?",
        "history": [],
        "reference_answer": "The reference.",
        "key_points": ["Point."],
        "expected_sources": [["gdpr/art-30"]],
        "outcome": "answer",
        "answer": "An answer [S1].",
        "markers_valid": 1,
        "context": [
            {
                "handle": "S1",
                "chunk_id": "00000000-0000-0000-0000-000000000001",
                "citation_label": "Art. 30(1) GDPR",
                "refs": ["gdpr/art-30"],
            }
        ],
        "cited": [
            {
                "handle": "S1",
                "chunk_id": "00000000-0000-0000-0000-000000000001",
                "citation_label": "Art. 30(1) GDPR",
                "refs": ["gdpr/art-30"],
                "text": "Each controller shall keep a record.",
            }
        ],
        "gold": {"cited_any": True, "recall": 1.0},
        "latency_ms": {"rewrite": 500.0, "retrieve": 200.0, "ttft": 1500.0, "total": 3000.0},
        "calls": [llm_call(), llm_call()],
        "faithfulness": faithfulness(*claims),
        "correctness": correctness(verdict),
    }
    return AnswerItem.model_validate({**defaults, **fields})


def refused(item_id: str, *, answerable: bool, code: str = "low_confidence") -> AnswerItem:
    fields: dict[str, Any] = {
        "outcome": "refusal",
        "refusal_code": code,
        "answer": None,
        "markers_valid": 0,
        "cited": [],
        "gold": None,
        "faithfulness": None,
        "correctness": None,
        "answerable": answerable,
    }
    if not answerable:
        fields |= {
            "category": "unanswerable",
            "unanswerable_kind": "out_of_scope",
            "expected_sources": [],
        }
    return answered(item_id, **fields)


def run_info(run_id: str = "20261130T120000Z-eval-test-default") -> RunInfo:
    return RunInfo(
        run_id=run_id,
        created_at=datetime(2026, 11, 30, 12, tzinfo=UTC),
        command="lex-eval run",
        git=GitState(sha="abc", dirty=False),
        dataset="evals/datasets/golden.yaml",
        dataset_sha256="d" * 64,
        corpus_sha256="c" * 64,
        split="test",
        config_name="default",
        config={},
        models={"generate": "fake-model", "judge": "fake-model"},
        concurrency=4,
    )


def report(items: list[AnswerItem], spent: str = "0.50") -> AnswerReport:
    return build_report(run_info(), items, [], spent_usd=Decimal(spent), judged=True)
