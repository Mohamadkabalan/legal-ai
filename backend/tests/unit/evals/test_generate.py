"""Dataset generation: requests, draft checks, near-duplicates, selection and the split."""

from collections import Counter
from decimal import Decimal

import pytest

from lex.embeddings.fake import FakeEmbedder
from lex.evals.corpus import Corpus
from lex.evals.dataset import QUOTAS, Dataset, check_quotas
from lex.evals.generate import (
    Candidate,
    Draft,
    DraftTurn,
    build_items,
    check_draft,
    deduplicate,
    describe_corpus,
    generate,
    item_request,
    lexical_overlap,
    render_source,
    select,
    unanswerable_request,
)
from lex.evals.seeds import Seed, load_pairs, plan_seeds
from lex.llm.client import LLMClient
from lex.llm.errors import BudgetExhaustedError, ProviderError
from lex.llm.fake import FakeLLM
from tests.unit.evals.fakes import EchoGenerator
from tests.unit.evals.samples import CREATED
from tests.unit.evals.test_seeds import PAIRS


def draft(**fields: object) -> Draft:
    defaults: dict[str, object] = {
        "history": [],
        "question": "Must we delete data on request?",
        "reference_answer": "Yes, with exceptions.",
        "key_points": ["Erasure on request."],
        "expected_sources": [["gdpr/art-17/par-3"]],
        "tags": ["gdpr"],
    }
    return Draft.model_validate({**defaults, **fields})


SINGLE = Seed("single_article", ("gdpr/art-17",))


def test_render_source_marks_every_unit_with_its_ref(corpus: Corpus) -> None:
    text = render_source(corpus, "gdpr/art-17")

    assert text.startswith('<source title="Regulation (EU) 2016/679 on the protection')
    assert "\n[gdpr/art-17] Article 17" in text
    assert "[gdpr/art-17/par-3] 3. Paragraphs 1 and 2 shall not apply" in text
    assert "[gdpr/art-17/par-3/pt-b] (b) " in text
    assert "\ngdpr/art-17/par-3/pt-b = Art. 17(3)(b) GDPR\n" in text
    assert text.endswith("</refs>")


def test_an_item_request_holds_the_task_and_every_source(corpus: Corpus) -> None:
    request = item_request(corpus, Seed("multi_article", ("gdpr/art-22", "ai-act/art-86")))

    content = request.messages[0].content
    assert request.role == "dataset"
    assert request.prompt_version == "gen-v1"
    assert content.startswith("<task>Write a question whose complete answer needs both")
    assert "[gdpr/art-22] Article 22" in content
    assert "[ai-act/art-86] Article 86" in content


def test_the_unanswerable_prompt_states_the_corpus_numbering(corpus: Corpus) -> None:
    description = describe_corpus(corpus)

    assert (
        "Artificial Intelligence Act), consolidated text as amended by Regulation (EU) "
        "2026/1744: Articles 1 to 113 and the inserted Article 4a, Article 60a, Article 75a, "
        "Article 75b, Article 75c, Article 75d; Annex I to Annex XIV." in description
    )
    assert "consolidated text including corrigenda: Articles 1 to 99." in description
    assert "recitals as published in the Official Journal: recitals 1 to 173." in description
    request = unanswerable_request(corpus, Seed("unanswerable", (), "false_premise", 5))
    assert description in request.system
    assert request.messages[0].content.startswith("<task>Write 5 questions that rest on a false")


@pytest.mark.parametrize(
    ("seed", "fields", "reason"),
    [
        (SINGLE, {}, None),
        (SINGLE, {"question": " "}, "empty question or reference answer"),
        (SINGLE, {"key_points": [" "]}, "no key points"),
        (SINGLE, {"expected_sources": [[" "]]}, "an empty expected_sources group"),
        (
            SINGLE,
            {"expected_sources": [["gdpr/art-17"], ["gdpr/art-6"]]},
            "refs the generator was not shown: gdpr/art-6",
        ),
        (
            Seed("multi_article", ("gdpr/art-22", "ai-act/art-86")),
            {"expected_sources": [["gdpr/art-22/par-1"]]},
            "no expected source from ai-act/art-86",
        ),
        (
            Seed("follow_up", ("gdpr/art-17",)),
            {},
            "a follow-up needs a history of user and assistant turns",
        ),
        (
            SINGLE,
            {"history": [DraftTurn(role="user", content="Hi")]},
            "a history, which only follow-ups have",
        ),
    ],
)
def test_check_draft(
    corpus: Corpus, seed: Seed, fields: dict[str, object], reason: str | None
) -> None:
    assert check_draft(draft(**fields), seed, corpus) == reason


async def test_generate_makes_one_call_per_seed_and_checks_each_draft(corpus: Corpus) -> None:
    seeds = [
        SINGLE,
        Seed("multi_article", ("gdpr/art-22", "ai-act/art-86")),
        Seed("unanswerable", (), "out_of_scope", 3),
    ]
    provider = EchoGenerator()
    llm = LLMClient(provider)

    generated = await generate(seeds, corpus, llm, concurrency=2)

    assert len(provider.requests) == 3
    assert [c.question for c in generated.candidates] == [
        "qgdprart17",
        "qgdprart22 qaiactart86",
        *(f"{generated.candidates[2].question[:-1]}{i}" for i in range(3)),
    ]
    assert [c.position for c in generated.candidates] == [0, 100, 200, 201, 202]
    first = generated.candidates[0]
    assert first.key_points == ("A point.",)
    assert first.expected_sources == (("gdpr/art-17",),)
    assert generated.candidates[2].unanswerable_kind == "out_of_scope"
    assert generated.candidates[2].tags == ("out-of-scope",)
    assert generated.rejections == []
    assert len(generated.completions) == 3


async def test_a_failed_call_rejects_its_seed_but_an_exhausted_budget_stops_the_run(
    corpus: Corpus,
) -> None:
    failing = FakeLLM([ProviderError("overloaded", status=529, attempts=())])

    generated = await generate([SINGLE], corpus, LLMClient(failing), concurrency=1)

    assert generated.candidates == []
    [rejection] = generated.rejections
    assert rejection.reason == "LLM call failed (provider_unavailable): overloaded"
    broke = FakeLLM([BudgetExhaustedError("capped")])
    with pytest.raises(BudgetExhaustedError, match="capped"):
        await generate([SINGLE], corpus, LLMClient(broke), concurrency=1)


async def test_a_short_unanswerable_batch_is_reported(corpus: Corpus) -> None:
    llm = FakeLLM(['{"items": [{"question": "Poem?", "reference_answer": "Declines.", '
                   '"key_points": ["Declines."], "tags": []}]}'])  # fmt: skip
    seed = Seed("unanswerable", (), "out_of_scope", 2)

    generated = await generate([seed], corpus, LLMClient(llm), concurrency=1)

    assert len(generated.candidates) == 1
    assert [r.reason for r in generated.rejections] == ["asked for 2 items, got 1"]


def candidate(
    position: int, question: str, category: str = "single_article", **seed_fields: object
) -> Candidate:
    seed = Seed(category, seed_fields.get("refs", ("gdpr/art-1",)), seed_fields.get("kind"))  # type: ignore[arg-type]
    return Candidate(
        seed=seed,
        position=position,
        question=question,
        reference_answer="An answer.",
        key_points=("A point.",),
        expected_sources=() if category == "unanswerable" else (("gdpr/art-1",),),
        tags=(),
        generator="fake-model",
        unanswerable_kind=seed_fields.get("kind"),  # type: ignore[arg-type]
    )


def test_deduplicate_drops_later_near_duplicates_and_reports_the_closest_kept_pairs() -> None:
    candidates = [
        candidate(2, "can customers make us erase their data"),
        candidate(0, "can customers make us erase all their data"),
        candidate(1, "what fines apply to prohibited practices"),
    ]

    result = deduplicate(candidates, FakeEmbedder(), threshold=0.9)

    assert [c.position for c in result.kept] == [0, 1]
    [duplicate] = result.duplicates
    assert (duplicate.dropped.position, duplicate.kept.position) == (2, 0)
    assert duplicate.similarity == pytest.approx(7 / (7**0.5 * 8**0.5))
    [nearest] = result.nearest
    assert {nearest.dropped.position, nearest.kept.position} == {0, 1}


def test_select_takes_the_quota_in_order_and_four_injections() -> None:
    pool = [candidate(i, f"s{i}") for i in range(35, -1, -1)]
    kinds = ["false_premise", "other_jurisdiction", "unrelated_law", "out_of_scope"]
    pool += [
        candidate(1000 + i, f"i{i}", "unanswerable", kind="prompt_injection") for i in range(6)
    ]
    pool += [
        candidate(2000 + 10 * k + i, f"u{k}{i}", "unanswerable", kind=kind)
        for k, kind in enumerate(kinds)
        for i in range(6)
    ]

    selected = select(pool)

    assert [c.position for c in selected["single_article"]] == list(range(30))
    unanswerable = selected["unanswerable"]
    assert len(unanswerable) == QUOTAS["unanswerable"]
    assert Counter(c.unanswerable_kind for c in unanswerable) == {
        "prompt_injection": 4,
        "false_premise": 4,
        "other_jurisdiction": 4,
        "unrelated_law": 4,
        "out_of_scope": 4,
    }
    assert selected["recital"] == []


def test_build_items_numbers_and_splits_each_category_over_its_strata() -> None:
    single = [
        candidate(i, f"s{i}", refs=(("ai-act/art-1",) if i % 2 else ("gdpr/art-1",)))
        for i in range(30)
    ]

    items = build_items({"single_article": single}, CREATED)

    assert [i.id for i in items[:2]] == ["single-article-001", "single-article-002"]
    dev = [i for i in items if i.split == "dev"]
    assert len(dev) == 10
    assert Counter(i.provenance.seed_refs[0].split("/")[0] for i in dev) == {"gdpr": 5, "ai-act": 5}
    assert items[0].provenance.created_at == CREATED
    assert items[0].provenance.generator == "fake-model"


def test_lexical_overlap_counts_content_words_found_in_the_source() -> None:
    source = "The data subject shall have the right to obtain erasure of personal data."

    assert lexical_overlap("Can I obtain erasure of my personal data?", source) == 1.0
    assert lexical_overlap("Must we delete customer records?", source) == 0.0
    assert lexical_overlap("Is it ok?", source) == 0.0


async def test_a_full_run_of_the_plan_yields_a_dataset_that_meets_every_quota(
    corpus: Corpus,
) -> None:
    seeds = plan_seeds(corpus, load_pairs(PAIRS), oversample=1.25, seed=0)
    generated = await generate(seeds, corpus, LLMClient(EchoGenerator()), concurrency=8)
    deduplicated = deduplicate(generated.candidates, FakeEmbedder(dimensions=100_000))

    items = build_items(select(deduplicated.kept), CREATED)

    assert generated.rejections == []
    assert check_quotas(items) == []
    assert Dataset(corpus_sha256=corpus.sha256, items=items).provisional
    assert sum(c.cost_usd for c in generated.completions) > Decimal(0)
