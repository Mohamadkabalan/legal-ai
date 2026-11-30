"""The judges: prompts built from the rubrics, normalised verdicts, fresh samples."""

from decimal import Decimal
from pathlib import Path

import pytest

from lex.evals.judges import (
    RUBRICS,
    CitationSupport,
    CitedText,
    ClaimVerdict,
    CorrectnessOutput,
    FaithfulnessOutput,
    JudgeCall,
    JudgeOutputError,
    Judges,
    KeyPointVerdict,
    Rubrics,
    Turn,
    normalise_correctness,
    normalise_faithfulness,
    render_citations,
)
from lex.llm.cache import LLMCache
from lex.llm.client import LLMClient
from tests.unit.evals.scripted import ScriptedLLM

REPO = Path(__file__).parents[4]
CALL = JudgeCall(
    model="m", cached=False, cost_usd=Decimal("0.01"), latency_ms=5, prompt_version="v"
)


@pytest.fixture
def rubrics() -> Rubrics:
    return Rubrics.load(REPO / RUBRICS)


def claim(
    citations: list[str], label: str = "SUPPORTED", supports: dict[str, bool] | None = None
) -> ClaimVerdict:
    supports = supports if supports is not None else dict.fromkeys(citations, True)
    return ClaimVerdict.model_validate(
        {
            "claim": "A claim.",
            "citations": citations,
            "label": label,
            "support": [{"handle": h, "supports": s} for h, s in supports.items()],
            "rationale": "Because.",
        }
    )


def test_the_prompt_version_follows_the_rubric(rubrics: Rubrics) -> None:
    edited = Rubrics({**rubrics.texts, "faithfulness": rubrics.texts["faithfulness"] + "\nMore."})

    assert rubrics.prompt_version("faithfulness").startswith("judge-faithfulness-v1+")
    assert edited.prompt_version("faithfulness") != rubrics.prompt_version("faithfulness")
    assert edited.prompt_version("correctness") == rubrics.prompt_version("correctness")


async def test_the_faithfulness_judge_sees_the_rubric_and_only_escaped_cited_sources(
    rubrics: Rubrics,
) -> None:
    provider = ScriptedLLM()
    judges = Judges(LLMClient(provider), rubrics)

    verdict = await judges.faithfulness(
        "Must we keep records?",
        "Yes [S2].",
        [CitedText("S2", "Art. 30 GDPR", "Records <b>shall</b> be kept.")],
    )

    [(_, request)] = provider.calls
    assert rubrics.texts["faithfulness"].strip() in request.system
    content = request.messages[0].content
    assert '<source id="S2" ref="Art. 30 GDPR">' in content
    assert "Records &lt;b&gt;shall&lt;/b&gt; be kept." in content
    assert 'id="S1"' not in content
    assert request.role == "judge"
    assert verdict.strict == 1.0
    assert verdict.pairs == verdict.supported_pairs == 1


def test_uncited_claims_are_unsupported_and_unknown_handles_do_not_count() -> None:
    output = FaithfulnessOutput(
        claims=[
            claim([], label="SUPPORTED"),
            claim(["S1", "S7"], supports={"S1": True, "S7": True}),
            claim(["S1", "S2"], label="PARTIAL", supports={"S1": False}),
        ],
        rationale="Mixed.",
    )

    verdict = normalise_faithfulness(output, {"S1", "S2"}, CALL)

    assert [c.label for c in verdict.claims] == ["UNSUPPORTED", "SUPPORTED", "PARTIAL"]
    assert verdict.claims[1].citations == ["S1"]
    # S2 had no support entry: it counts as not supporting.
    assert verdict.claims[2].support == [
        CitationSupport(handle="S1", supports=False),
        CitationSupport(handle="S2", supports=False),
    ]
    assert (verdict.pairs, verdict.supported_pairs) == (3, 1)
    assert verdict.strict == pytest.approx(1 / 3)
    assert verdict.lenient == pytest.approx(1.5 / 3)
    assert verdict.fully_faithful is False


def test_an_answer_without_claims_has_no_faithfulness_score() -> None:
    verdict = normalise_faithfulness(FaithfulnessOutput(claims=[], rationale="-"), set(), CALL)

    assert (verdict.strict, verdict.lenient, verdict.fully_faithful) == (None, None, None)


def test_a_correctness_verdict_must_label_every_key_point_once() -> None:
    def output(*numbers: int) -> CorrectnessOutput:
        return CorrectnessOutput(
            key_points=[
                KeyPointVerdict(key_point=n, label="COVERED", rationale=".") for n in numbers
            ],
            material_error=False,
            verdict="CORRECT",
            rationale=".",
        )

    verdict = normalise_correctness(output(2, 1), 2, CALL)
    assert [k.key_point for k in verdict.key_points] == [1, 2]
    assert verdict.coverage == 1.0
    for wrong in (output(1), output(1, 1), output(1, 3)):
        with pytest.raises(JudgeOutputError):
            normalise_correctness(wrong, 2, CALL)


async def test_the_correctness_judge_sees_the_conversation_and_numbered_key_points(
    rubrics: Rubrics,
) -> None:
    provider = ScriptedLLM()
    judges = Judges(LLMClient(provider), rubrics)

    verdict = await judges.correctness(
        "And the exceptions?",
        [Turn("user", "Can they ask for erasure?"), Turn("assistant", "Yes.")],
        "Legal claims are an exception [Art. 17(3) GDPR].",
        "Art. 17(3) lists the exceptions.",
        ["Legal obligations.", "Legal claims."],
    )

    content = provider.calls[0][1].messages[0].content
    assert '<turn role="user">Can they ask for erasure?</turn>' in content
    assert '<key_point n="2">Legal claims.</key_point>' in content
    assert "[Art. 17(3) GDPR]" in content
    assert verdict.verdict == "CORRECT"


def test_markers_are_rendered_as_citation_labels() -> None:
    assert render_citations("A [S1][S3]. B [S2].", {"S1": "Art. 5", "S2": "Rec. 4"}) == (
        "A [Art. 5][S3]. B [Rec. 4]."
    )


async def test_a_fresh_sample_has_its_own_cache_entry(rubrics: Rubrics, tmp_path: Path) -> None:
    provider = ScriptedLLM()
    judges = Judges(LLMClient(provider, cache=LLMCache(tmp_path / "llm.sqlite")), rubrics)
    cited = [CitedText("S1", "Art. 30 GDPR", "Records shall be kept.")]

    first = await judges.faithfulness("q", "a [S1].", cited)
    again = await judges.faithfulness("q", "a [S1].", cited)
    fresh = await judges.faithfulness("q", "a [S1].", cited, sample=1)
    fresh_again = await judges.faithfulness("q", "a [S1].", cited, sample=1)

    assert provider.count("FaithfulnessOutput") == 2
    assert (first.call.cached, again.call.cached) == (False, True)
    assert (fresh.call.cached, fresh_again.call.cached) == (False, True)
