"""The API end to end against Postgres: fake models, a scripted LLM, the real spend ledger."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.encoders import jsonable_encoder
from httpx import ASGITransport, AsyncClient, Response
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.api.app import create_app
from lex.api.routes.query import FAILURE_MESSAGES, to_sse
from lex.api.services import Models, Services
from lex.core.settings import Settings
from lex.core.telemetry import configure_tracing
from lex.db.engine import create_engine
from lex.db.models import Conversation
from lex.embeddings.fake import FakeEmbedder
from lex.generation.gate import Thresholds
from lex.ingest.pipeline import ingest
from lex.ingest.sources import load_sources
from lex.llm.client import LLMClient
from lex.llm.fake import FakeLLM
from lex.llm.ledger import PostgresSpendLedger
from lex.retrieval.rerank import FakeReranker
from tests.integration.test_cli_search import SOURCES
from tests.integration.test_ingest import act, store

pytestmark = pytest.mark.integration

BACKEND = Path(__file__).parents[2]
ADMIN = "admin-token"


def rewrite(
    standalone: str = "What records must the controller keep?", in_scope: bool = True
) -> str:
    return json.dumps(
        {
            "standalone_question": standalone,
            "sub_queries": [standalone],
            "in_scope": in_scope,
            "scope_reason": "About the GDPR.",
            "regulation_hint": None,
        }
    )


@pytest.fixture(scope="module")
def spans() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    configure_tracing("lex-test").add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


class Api:
    def __init__(self, client: AsyncClient, services: Services, llm: FakeLLM, data: Path) -> None:
        self.client = client
        self.services = services
        self.llm = llm
        self.data = data

    async def ask(self, question: str, **body: Any) -> tuple[Response, list[tuple[str, Any]]]:
        response = await self.client.post("/query", json={"question": question, **body})
        events = []
        if response.headers["content-type"].startswith("text/event-stream"):
            for block in response.text.strip().split("\n\n"):
                fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
                if "event" in fields:
                    events.append((fields["event"], json.loads(fields["data"])))
        return response, events


def write_corpus(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sources.yaml").write_text(SOURCES)
    store(directory / "snapshots", {"reg": {"act.xml": act()}})


async def make_api(
    url: str, tmp_path: Path, *, ingested: bool = True, cap: Decimal = Decimal(5), **settings: Any
) -> AsyncIterator[Api]:
    write_corpus(tmp_path)
    config = Settings(
        environment="test",
        database_url=SecretStr(url),
        admin_token=SecretStr(ADMIN),
        alembic_config=BACKEND / "alembic.ini",
        data_dir=tmp_path,
        daily_spend_cap_usd=cap,
        **settings,
    )
    engine = create_engine(url)
    if ingested:
        await ingest(
            engine, load_sources(tmp_path / "sources.yaml"), tmp_path / "snapshots", FakeEmbedder()
        )
    llm = FakeLLM()
    ledger = PostgresSpendLedger(engine, cap)
    services = Services(
        settings=config,
        engine=engine,
        llm=LLMClient(llm, ledger=ledger),
        ledger=ledger,
        load_models=lambda: Models(FakeEmbedder(), FakeReranker()),
        thresholds=Thresholds(),
    )
    await services.load_models()
    app = create_app(services=services)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield Api(client, services, llm, tmp_path)
    await services.aclose()


@pytest.fixture
async def api(migrated_url: str, tmp_path: Path) -> AsyncIterator[Api]:
    async for value in make_api(migrated_url, tmp_path):
        yield value


async def test_a_query_streams_meta_sources_deltas_and_done(
    api: Api, spans: InMemorySpanExporter
) -> None:
    spans.clear()
    api.llm.replies.extend([rewrite(), "Keep records of every processing operation [S1]."])

    response, events = await api.ask("What records do we need to keep?")

    assert response.status_code == 200
    names = [name for name, _ in events]
    assert names[:2] == ["meta", "sources"]
    assert set(names[2:-1]) == {"delta"}
    assert names[-1] == "done"
    meta, sources, done = events[0][1], events[1][1], events[-1][1]
    assert meta["standalone_query"] == "What records must the controller keep?"
    assert "".join(data["text"] for name, data in events if name == "delta") == (
        "Keep records of every processing operation [S1]."
    )
    assert done["citations"] == [
        {
            "handle": "S1",
            "chunk_id": sources[0]["chunk_id"],
            "citation_label": sources[0]["citation_label"],
        }
    ]
    assert done["cost_usd"] > 0
    assert response.headers["x-request-id"] == meta["request_id"]
    # The span tree: one query span, with the stages and the LLM calls under it.
    finished = {s.name: s for s in spans.get_finished_spans()}

    def parent(name: str) -> str:
        span = finished[name]
        assert span.parent is not None, name
        return next(n for n, s in finished.items() if s.context.span_id == span.parent.span_id)

    for name in ("lex.rewrite", "lex.retrieve", "lex.gate", "lex.generate"):
        assert parent(name) == "lex.query", name
    assert parent("lex.citations.validate") == "lex.query"
    for name in ("lex.retrieve.vector", "lex.retrieve.keyword", "lex.fuse", "lex.rerank"):
        assert parent(name) == "lex.retrieve", name
    generate = finished["lex.generate"].attributes or {}
    assert generate["llm.model_name"] == "fake-model"
    assert generate["llm.token_count.completion"] == 7
    cost = generate["llm.cost.total"]
    assert isinstance(cost, float)
    assert cost > 0
    assert generate["llm.prompt_template.version"] == "generate-v1"
    assert "input.value" not in generate  # content capture is off outside dev
    assert (finished["lex.query"].attributes or {})["lex.outcome"] == "answer"


VOLATILE = {"request_id", "conversation_id", "message_id", "latency_ms"}


def stable(data: Any) -> Any:
    """Event data without the fields that differ between any two runs."""
    if isinstance(data, dict):
        return {k: stable(v) for k, v in data.items() if k not in VOLATILE}
    if isinstance(data, list):
        return [stable(v) for v in data]
    return data


async def test_the_api_and_the_in_process_pipeline_emit_equivalent_events(api: Api) -> None:
    """The eval harness calls the pipeline in process; the API streams it. Same events."""
    script = [rewrite(), "Keep records of every processing operation [S1]."]
    question = "What records do we need to keep?"
    api.llm.replies.extend(script)
    _, over_http = await api.ask(question)
    api.llm.replies.extend(script)
    answerer = api.services.answerer
    assert answerer is not None

    in_process = [to_sse(event) async for event in answerer.answer(question)]

    assert [(sse.event, stable(jsonable_encoder(sse.data))) for sse in in_process] == [
        (name, stable(data)) for name, data in over_http
    ]
    assert [name for name, _ in over_http][-1] == "done"


async def test_the_source_view_highlights_exactly_the_cited_chunk(api: Api) -> None:
    api.llm.replies.extend([rewrite(), "Keep records [S1][S2]."])
    _, events = await api.ask("What records do we need to keep?")
    sources = events[1][1]

    for source in sources:
        response = await api.client.get(f"/sources/{source['chunk_id']}")
        assert response.status_code == 200
        view = response.json()
        async with api.services.engine.connect() as conn:
            chunk_text = await conn.scalar(
                text("SELECT text FROM chunks WHERE id = :id"), {"id": source["chunk_id"]}
            )
        [highlight] = view["highlights"]
        assert view["text"][highlight["start"] : highlight["end"]] == chunk_text
        assert view["citation_label"] == source["citation_label"]
        assert view["official_url"].startswith("https://eur-lex.europa.eu/x#art_")
    assert (await api.client.get(f"/sources/{uuid.uuid4()}")).status_code == 404


async def test_neighbours_lead_through_the_document(api: Api) -> None:
    async with api.services.engine.connect() as conn:
        first = await conn.scalar(
            text(
                "SELECT id FROM chunks WHERE chunk_set = 'structural-v1'"
                " ORDER BY char_start LIMIT 1"
            )
        )

    view = (await api.client.get(f"/sources/{first}")).json()
    following = (await api.client.get(f"/sources/{view['next']['chunk_id']}")).json()

    assert view["previous"] is None
    assert following["previous"]["chunk_id"] == str(first)


async def test_oversized_input_is_refused(api: Api) -> None:
    long_question = await api.client.post("/query", json={"question": "x" * 1001})
    huge_body = await api.client.post(
        "/query",
        content=b'{"question": "' + b"x" * 20_000 + b'"}',
        headers={"content-type": "application/json"},
    )
    unknown_field = await api.client.post("/query", json={"question": "q", "debug": True})

    assert long_question.status_code == 422
    assert huge_body.status_code == 413
    assert unknown_field.status_code == 422


async def test_rate_limits_answer_429_with_retry_after(migrated_url: str, tmp_path: Path) -> None:
    async for api in make_api(migrated_url, tmp_path, query_limit_per_minute=2):
        api.llm.replies.extend([rewrite(in_scope=False)] * 2)
        statuses = [
            (await api.client.post("/query", json={"question": "q"})).status_code for _ in range(3)
        ]
        limited = await api.client.post("/query", json={"question": "q"})

        assert statuses == [200, 200, 429]
        assert limited.json()["detail"]["code"] == "rate_limited"
        assert 0 < int(limited.headers["retry-after"]) <= 60


async def test_a_spent_budget_is_refused_before_the_stream_or_inside_it(
    migrated_url: str, tmp_path: Path
) -> None:
    async for api in make_api(migrated_url, tmp_path / "a", cap=Decimal(0)):
        response, _ = await api.ask("q")
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "budget_exhausted"

    # A cap too small for one call's worst case: the stream starts, the first call is refused.
    async for api in make_api(migrated_url, tmp_path / "b", cap=Decimal("0.000001")):
        api.llm.replies.append(rewrite())
        response, events = await api.ask("q")
        assert response.status_code == 200
        assert events == [
            (
                "error",
                {"code": "budget_exhausted", "message": FAILURE_MESSAGES["budget_exhausted"]},
            )
        ]
        assert api.llm.requests == []  # nothing was sent to the provider


async def test_ready_is_false_until_the_corpus_is_ingested(
    migrated_url: str, tmp_path: Path
) -> None:
    async for api in make_api(migrated_url, tmp_path, ingested=False):
        before = await api.client.get("/ready")
        assert before.status_code == 503
        assert before.json() == {
            "ready": False,
            "checks": {
                "database": True,
                "migrations": True,
                "corpus": False,
                "models": True,
                "llm": True,
            },
        }

        started = await api.client.post(
            "/ingest", json={}, headers={"authorization": f"Bearer {ADMIN}"}
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        assert api.services.ingest_task is not None
        await api.services.ingest_task
        run = (
            await api.client.get(f"/ingest/{run_id}", headers={"authorization": f"Bearer {ADMIN}"})
        ).json()
        assert run["status"] == "completed"
        assert run["trigger"] == "api"

        after = await api.client.get("/ready")
        assert after.status_code == 200
        assert after.json()["ready"] is True


async def test_ingest_needs_the_admin_token(api: Api) -> None:
    for headers in ({}, {"authorization": "Bearer nope"}):
        assert (await api.client.post("/ingest", json={}, headers=headers)).status_code == 401
        assert (await api.client.get(f"/ingest/{uuid.uuid4()}", headers=headers)).status_code == 401


async def test_feedback_is_recorded_once_per_answer(api: Api) -> None:
    api.llm.replies.extend([rewrite(), "Keep records [S1]."])
    _, events = await api.ask("What records do we need to keep?")
    message_id = events[0][1]["message_id"]

    first = await api.client.post("/feedback", json={"message_id": message_id, "rating": "up"})
    second = await api.client.post(
        "/feedback", json={"message_id": message_id, "rating": "down", "comment": "Too short."}
    )
    unknown = await api.client.post(
        "/feedback", json={"message_id": str(uuid.uuid4()), "rating": "up"}
    )

    assert (first.status_code, second.status_code, unknown.status_code) == (204, 204, 404)
    async with api.services.engine.connect() as conn:
        rows = (await conn.execute(text("SELECT rating, comment FROM feedback"))).all()
    assert [tuple(row) for row in rows] == [(-1, "Too short.")]


async def test_a_conversation_holds_a_limited_number_of_questions(
    migrated_url: str, tmp_path: Path
) -> None:
    async for api in make_api(migrated_url, tmp_path, max_questions_per_conversation=2):
        api.llm.replies.extend([rewrite(in_scope=False)] * 2)
        _, events = await api.ask("q1")
        conversation = events[0][1]["conversation_id"]
        await api.ask("q2", conversation_id=conversation)

        full, _ = await api.ask("q3", conversation_id=conversation)

        assert full.status_code == 409
        assert full.json()["detail"]["code"] == "conversation_full"


async def test_the_corpus_lists_the_documents(api: Api) -> None:
    response = await api.client.get("/corpus")

    assert response.json() == {
        "documents": [
            {
                "slug": "reg",
                "title": "A regulation",
                "short_title": "GDPR",
                "kind": "regulation",
                "regulation": "gdpr",
                "version_date": "2024-01-01",
                "official_url": "https://eur-lex.europa.eu/x",
            }
        ]
    }


async def test_retention_deletes_idle_conversations_only(api: Api, engine: AsyncEngine) -> None:
    store_ = api.services.store
    idle, active = await store_.start(None), await store_.start(None)
    await store_.add_question(idle, "old question")
    async with api.services.engine.begin() as conn:
        await conn.execute(
            update(Conversation)
            .where(Conversation.id == idle)
            .values(last_active_at=text("now() - interval '31 days'"))
        )

    deleted = await store_.delete_idle(30)

    assert deleted == 1
    assert await store_.question_count(idle) == 0
    assert await store_.start(active) == active


async def test_the_models_load_in_the_background_after_startup(
    migrated_url: str, tmp_path: Path
) -> None:
    async for api in make_api(migrated_url, tmp_path):
        api.services.models = None
        api.services.answerer = None
        refused, _ = await api.ask("q")
        assert refused.status_code == 503
        assert refused.json()["detail"]["code"] == "not_ready"
        await asyncio.wait_for(api.services.load_models(), 10)
        assert api.services.answerer is not None
