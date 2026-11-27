"""Retrieval against Postgres, on the committed GDPR and AI Act snapshots.

The fake embedder (hashed bag of words) and the fake reranker (word overlap) stand in for
the ONNX models, so these tests check the SQL and the pipeline, not model quality, which
the evals measure. The corpus is ingested once for the module.
"""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from lex.db.engine import create_engine
from lex.embeddings.fake import FakeEmbedder
from lex.ingest.pipeline import ingest
from lex.ingest.sources import load_sources
from lex.retrieval.config import Filters, RetrievalConfig
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import plan_query
from lex.retrieval.refs import find_mentions
from lex.retrieval.rerank import FakeReranker
from lex.retrieval.retriever import Retriever
from lex.retrieval.store import PostgresCorpus
from tests.integration.migrate import upgrade

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="module")]

SLUGS = ("ai-act", "ai-act-recitals", "gdpr", "gdpr-recitals")
CONFIG = RetrievalConfig(rewrite=False)
EMBEDDER = FakeEmbedder()


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def corpus(postgres_server_url: str, data_dir: Path) -> AsyncIterator[AsyncEngine]:
    name = f"test_retrieval_{uuid.uuid4().hex}"
    admin = create_async_engine(postgres_server_url, isolation_level="AUTOCOMMIT")
    async with admin.connect() as conn:
        await conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(postgres_server_url).set(database=name).render_as_string(hide_password=False)
    await upgrade(url)
    engine = create_engine(url)
    sources = [s for s in load_sources(data_dir / "sources.yaml") if s.slug in SLUGS]
    await ingest(engine, sources, data_dir / "snapshots", EMBEDDER)
    yield engine
    await engine.dispose()
    async with admin.connect() as conn:
        await conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    await admin.dispose()


async def search(
    engine: AsyncEngine, question: str, filters: Filters | None = None, **config: object
) -> list[str]:
    """The primary refs of the context, best first."""
    settings = CONFIG.model_copy(update=config)
    plan = await plan_query(question, config=settings, llm=None, glossary=Glossary.load())
    retriever = Retriever(PostgresCorpus(engine, settings), EMBEDDER, FakeReranker(), settings)
    result = await retriever.retrieve(plan, filters)
    assert result.degraded == ()
    return [item.chunk.primary_ref for item in result.context]


def covers(refs: list[str], expected: str) -> bool:
    return any(ref == expected or ref.startswith(f"{expected}/") for ref in refs)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # Explicit references, pinned first.
        ("What does Art. 6(1)(f) GDPR say?", "gdpr/art-6/par-1"),
        ("Article 22 GDPR and profiling", "gdpr/art-22"),
        ("What does Recital 71 GDPR say?", "gdpr-recitals/rec-71"),
        ("Which systems are in Annex III, point 4?", "ai-act/annex-iii/pt-4"),
        # Plain questions, found by their words; the glossary turns DPIA and deepfake into
        # the corpus's wording.
        ("Which exceptions limit the right to erasure?", "gdpr/art-17"),
        ("When is a DPIA required?", "gdpr/art-35"),
        ("Is emotion recognition in the workplace prohibited?", "ai-act/art-5"),
        (
            "When is a general-purpose AI model classified as having systemic risk?",
            "ai-act/art-51",
        ),
        ("Who has to designate a data protection officer?", "gdpr/art-37"),
        ("Must a deepfake be disclosed as artificially generated?", "ai-act/art-50"),
        ("How is a personal data breach notified to the supervisory authority?", "gdpr/art-33"),
    ],
)
async def test_known_questions_retrieve_their_source(
    corpus: AsyncEngine, question: str, expected: str
) -> None:
    refs = await search(corpus, question)

    assert covers(refs, expected), refs


async def test_an_explicit_reference_comes_first(corpus: AsyncEngine) -> None:
    refs = await search(corpus, "Explain Art. 6(1)(f) GDPR")

    assert refs[0] == "gdpr/art-6/par-1"


async def test_the_regulation_filter_keeps_other_regulations_out(corpus: AsyncEngine) -> None:
    question = "What is the maximum administrative fine?"

    gdpr = await search(corpus, question, Filters(regulations=("gdpr",)))
    ai_act = await search(corpus, question, Filters(regulations=("ai-act",)))

    assert gdpr
    assert all(ref.startswith("gdpr") for ref in gdpr)
    assert ai_act
    assert all(ref.startswith("ai-act") for ref in ai_act)
    assert covers(gdpr, "gdpr/art-83")
    assert covers(ai_act, "ai-act/art-99")


async def test_kind_and_article_filters(corpus: AsyncEngine) -> None:
    recitals = await search(corpus, "profiling", Filters(kinds=("recital",)))
    articles = await search(corpus, "profiling", Filters(article_range=(20, 25)))

    assert recitals
    assert all("/rec-" in ref for ref in recitals)
    assert articles
    assert all(20 <= int(ref.split("/art-")[1].split("/")[0]) <= 25 for ref in articles)


async def test_explicit_references_respect_the_filters(corpus: AsyncEngine) -> None:
    refs = await search(corpus, "Article 22 GDPR", Filters(regulations=("ai-act",)))

    assert not any(ref.startswith("gdpr") for ref in refs)


async def test_references_resolve_to_the_most_specific_existing_unit(
    corpus: AsyncEngine,
) -> None:
    store = PostgresCorpus(corpus, CONFIG)

    refs = await store.resolve(
        find_mentions("Art. 6(1)(f) GDPR, Art. 6(1)(z) GDPR, Article 999 GDPR, Annex III")
    )

    assert refs == ["gdpr/art-6/par-1/sub-1/pt-f", "gdpr/art-6/par-1", "ai-act/annex-iii"]


async def test_keyword_search_ranks_rare_words_above_common_ones(corpus: AsyncEngine) -> None:
    store = PostgresCorpus(corpus, CONFIG)

    hits = await store.keyword_search("right to erasure", Filters())
    records = await store.fetch([hit.chunk_id for hit in hits[:3]])

    # "right" is in hundreds of chunks, "erasure" in few: every top hit has "erasure" (in
    # its text or its heading, which is indexed with it).
    assert all("erasure" in records[hit.chunk_id].passage.lower() for hit in hits[:3])
    assert hits == sorted(hits, key=lambda hit: -hit.score)
    assert await store.keyword_search("the of and", Filters()) == []  # only stopwords


async def test_ingest_fills_the_keyword_tables_and_the_regulation(corpus: AsyncEngine) -> None:
    async with corpus.connect() as conn:
        stats = (await conn.execute(text("SELECT chunk_set, chunks FROM keyword_stats"))).all()
        chunks = await conn.scalar(text("SELECT count(*) FROM chunks"))
        regulations = (
            await conn.execute(text("SELECT slug, regulation FROM documents ORDER BY slug"))
        ).all()

    assert sum(count for _, count in stats) == chunks
    assert {name for name, _ in stats} == {"structural-v1", "fixed-500-v1"}
    assert regulations == [
        ("ai-act", "ai-act"),
        ("ai-act-recitals", "ai-act"),
        ("gdpr", "gdpr"),
        ("gdpr-recitals", "gdpr"),
    ]


async def test_the_fixed_chunk_set_is_searchable_too(corpus: AsyncEngine) -> None:
    refs = await search(corpus, "right to erasure exceptions", chunk_set="fixed-500-v1")

    assert refs
