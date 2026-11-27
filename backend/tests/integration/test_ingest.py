"""Ingestion into a real Postgres, with the fake embedder."""

import asyncio
import socket
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Row, func, make_url, select, text
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.sql import Executable

from lex.db.models import Chunk, Document, IngestionRun, SourceUnit
from lex.embeddings.fake import FakeEmbedder
from lex.ingest.pipeline import LOCK_KEY, IngestBusyError, ingest
from lex.ingest.snapshots import (
    load_snapshot,
    make_entry,
    read_manifest,
    write_manifest,
    write_snapshot,
)
from lex.ingest.sources import Source, load_sources
from tests.unit.ingest.samples import source

pytestmark = pytest.mark.integration

SENTENCE = "The controller shall keep records of every processing operation it carries out."


def act(*, second_paragraph: str = SENTENCE, with_third: bool = True) -> bytes:
    """A small act: two articles; the first has three paragraphs, each a few sentences long."""

    def parag(n: int, body: str) -> str:
        return f"<PARAG><NO.PARAG>{n}.</NO.PARAG><ALINEA>{body}</ALINEA></PARAG>"

    first = parag(1, " ".join([SENTENCE] * 3)) + parag(2, second_paragraph)
    if with_third:
        first += parag(3, " ".join([SENTENCE] * 3))
    articles = [
        f"<ARTICLE><TI.ART>Article 1</TI.ART><STI.ART>Records</STI.ART>{first}</ARTICLE>",
        "<ARTICLE><TI.ART>Article 2</TI.ART><STI.ART>Entry into force</STI.ART>"
        f"<ALINEA>{' '.join([SENTENCE] * 4)}</ALINEA></ARTICLE>",
    ]
    return f"<ACT><ENACTING.TERMS>{''.join(articles)}</ENACTING.TERMS></ACT>".encode()


def store(snapshots_dir: Path, files_by_slug: dict[str, dict[str, bytes]]) -> None:
    manifest = read_manifest(snapshots_dir)
    for slug, files in files_by_slug.items():
        write_snapshot(snapshots_dir, slug, files)
        manifest[slug] = make_entry(
            celex="32024R0001",
            source_url="https://example.test/celex",
            resolved_url="https://example.test/zip",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
            files=files,
        )
    write_manifest(snapshots_dir, manifest)


async def run(
    engine: AsyncEngine, sources: Sequence[Source], snapshots_dir: Path, embedder: FakeEmbedder
) -> dict[str, dict[str, tuple[int, int, int, int]]]:
    """Ingest and return (added, updated, unchanged, deleted) per document and chunk set."""
    report = await ingest(engine, sources, snapshots_dir, embedder)
    return {
        doc.slug: {
            name: (s.added, s.updated, s.unchanged, s.deleted) for name, s in doc.chunk_sets.items()
        }
        for doc in report.documents
    }


async def scalar(engine: AsyncEngine, statement: Executable) -> Any:
    async with engine.connect() as conn:
        return (await conn.execute(statement)).scalar_one()


async def one(engine: AsyncEngine, statement: Executable) -> Row[Any]:
    async with engine.connect() as conn:
        return (await conn.execute(statement)).one()


async def assert_offsets_match(engine: AsyncEngine) -> None:
    """Every stored chunk's text is exactly its slice of the stored document text."""
    mismatches = await scalar(
        engine,
        text(
            "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE substr(d.text, c.char_start + 1, c.char_end - c.char_start) <> c.text"
        ),
    )
    assert mismatches == 0


async def test_a_second_ingest_embeds_nothing_and_rewrites_nothing(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    embedder = FakeEmbedder()

    first = await run(engine, [source()], tmp_path, embedder)
    chunks = sum(added for added, *_ in first["reg"].values())
    last_update = await scalar(engine, select(func.max(Chunk.updated_at)))
    ingested_at = await scalar(engine, select(Document.ingested_at))
    second = await run(engine, [source()], tmp_path, embedder)

    assert chunks == len(embedder.embedded) > 0
    assert all(
        added == 0 and updated == 0 and deleted == 0
        for added, updated, _, deleted in second["reg"].values()
    )
    assert sum(unchanged for _, _, unchanged, _ in second["reg"].values()) == chunks
    assert len(embedder.embedded) == chunks  # nothing embedded the second time
    assert await scalar(engine, select(func.max(Chunk.updated_at))) == last_update
    assert await scalar(engine, select(Document.ingested_at)) == ingested_at
    assert await scalar(engine, select(func.count()).select_from(SourceUnit)) == 5
    await assert_offsets_match(engine)
    runs = await scalar(
        engine, text("SELECT array_agg(stats->>'embedded' ORDER BY started_at) FROM ingestion_runs")
    )
    assert runs == [str(chunks), "0"]


async def test_editing_one_paragraph_re_embeds_only_its_chunks(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    embedder = FakeEmbedder()
    await run(engine, [source()], tmp_path, embedder)
    embedder.embedded.clear()

    # Same number of tokens, so fixed-size windows elsewhere keep their boundaries.
    edited = SENTENCE.replace("every processing", "each processing")
    store(tmp_path, {"reg": {"act.xml": act(second_paragraph=edited)}})
    stats = await run(engine, [source()], tmp_path, embedder)

    assert stats["reg"]["structural-v1"][:2] == (0, 1)  # one chunk updated, none added
    assert stats["reg"]["structural-v1"][3] == 0
    assert stats["reg"]["fixed-500-v1"][1] >= 1
    assert all(edited in embedded for embedded in embedder.embedded)
    paragraph = await scalar(
        engine, select(Chunk.text).where(Chunk.key == "structural-v1:reg/art-1/par-2#0")
    )
    assert paragraph == f"2. {edited}"


async def test_a_longer_paragraph_moves_later_chunks_without_re_embedding_them(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    embedder = FakeEmbedder()
    await ingest(engine, [source()], tmp_path, embedder, chunk_sets=["structural-v1"])
    before = await scalar(
        engine, select(Chunk.char_start).where(Chunk.key == "structural-v1:reg/art-2#0")
    )
    embedder.embedded.clear()

    store(tmp_path, {"reg": {"act.xml": act(second_paragraph=f"{SENTENCE} {SENTENCE}")}})
    await ingest(engine, [source()], tmp_path, embedder, chunk_sets=["structural-v1"])

    after = await scalar(
        engine, select(Chunk.char_start).where(Chunk.key == "structural-v1:reg/art-2#0")
    )
    assert after == before + len(SENTENCE) + 1
    assert len(embedder.embedded) == 1  # only the edited paragraph
    await assert_offsets_match(engine)


async def test_a_removed_paragraph_loses_its_unit_and_chunk(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    await run(engine, [source()], tmp_path, FakeEmbedder())

    store(tmp_path, {"reg": {"act.xml": act(with_third=False)}})
    stats = await run(engine, [source()], tmp_path, FakeEmbedder())

    assert stats["reg"]["structural-v1"][3] == 1
    refs = await scalar(engine, select(func.array_agg(SourceUnit.ref)))
    assert "reg/art-1/par-3" not in refs
    assert "reg/art-1/par-2" in refs


async def test_prune_deletes_documents_no_longer_listed(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}, "old": {"act.xml": act()}})
    await ingest(engine, [source("reg"), source("old")], tmp_path, FakeEmbedder())

    report = await ingest(engine, [source("reg")], tmp_path, FakeEmbedder(), prune=True)

    assert report.deleted_documents == ["old"]
    assert await scalar(engine, select(func.array_agg(Document.slug))) == ["reg"]
    assert (
        await scalar(
            engine, select(func.count()).select_from(Chunk).where(Chunk.key.like("%old/%"))
        )
        == 0
    )


async def test_only_one_run_at_a_time(engine: AsyncEngine, tmp_path: Path) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    async with engine.connect() as other:
        await other.execute(text("SELECT pg_advisory_lock(:key)"), {"key": LOCK_KEY})
        with pytest.raises(IngestBusyError):
            await ingest(engine, [source()], tmp_path, FakeEmbedder())
        await other.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": LOCK_KEY})


async def test_an_interrupted_run_is_marked_abandoned(engine: AsyncEngine, tmp_path: Path) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO ingestion_runs (id, trigger, chunk_sets, status, started_at) "
                "VALUES (gen_random_uuid(), 'cli', '{}', 'running', now())"
            )
        )

    await ingest(engine, [source()], tmp_path, FakeEmbedder())

    statuses = await scalar(engine, select(func.array_agg(IngestionRun.status)))
    assert sorted(statuses) == ["abandoned", "completed"]


async def test_a_failing_run_is_recorded_and_leaves_no_partial_document(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    store(tmp_path, {"reg": {"act.xml": act()}})

    class BrokenEmbedder(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError, match="model crashed"):
        await ingest(engine, [source()], tmp_path, BrokenEmbedder())

    run_row = await one(engine, select(IngestionRun.status, IngestionRun.error))
    assert run_row.status == "failed"
    assert "model crashed" in run_row.error
    assert await scalar(engine, select(func.count()).select_from(Document)) == 0


async def test_rejects_an_embedder_with_the_wrong_width(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="384 dimensions"):
        await ingest(engine, [source()], tmp_path, FakeEmbedder(dimensions=384))


async def test_a_real_snapshot_is_searchable(engine: AsyncEngine, data_dir: Path) -> None:
    [gdpr_recitals] = [
        s for s in load_sources(data_dir / "sources.yaml") if s.slug == "gdpr-recitals"
    ]
    snapshots_dir = data_dir / "snapshots"
    await asyncio.to_thread(load_snapshot, snapshots_dir, "gdpr-recitals")  # verified first

    report = await ingest(engine, [gdpr_recitals], snapshots_dir, FakeEmbedder())

    assert report.documents[0].units == 173
    await assert_offsets_match(engine)
    top = await scalar(
        engine,
        text(
            "SELECT citation_label FROM chunks, websearch_to_tsquery('english', :query) AS q "
            "WHERE chunk_set = 'structural-v1' AND tsv @@ q "
            "ORDER BY ts_rank_cd(tsv, q) DESC LIMIT 1"
        ).bindparams(query="profiling automated decision human intervention"),
    )
    assert top == "Recital 71 GDPR"


@pytest.fixture
def no_internet(monkeypatch: pytest.MonkeyPatch, migrated_url: str) -> None:
    """Allow sockets to reach only the test database."""
    allowed = {make_url(migrated_url).host, "localhost", "127.0.0.1", "::1"}
    connect = socket.socket.connect

    def guarded(sock: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in allowed:
            raise AssertionError(f"network access during ingest: {address}")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.mark.usefixtures("no_internet")
async def test_the_whole_corpus_ingests_from_snapshots_without_network(
    engine: AsyncEngine, data_dir: Path
) -> None:
    sources = load_sources(data_dir / "sources.yaml")

    report = await ingest(engine, sources, data_dir / "snapshots", FakeEmbedder(), prune=True)

    assert [doc.slug for doc in report.documents] == [s.slug for s in sources]
    await assert_offsets_match(engine)
    pages = await scalar(
        engine,
        select(func.count())
        .select_from(SourceUnit)
        .where(SourceUnit.page.is_not(None), SourceUnit.ref.like("edpb-%")),
    )
    assert pages == 164 + 171  # every unit of both EDPB documents knows its page
    kinds = await scalar(engine, select(func.array_agg(func.distinct(Chunk.unit_kind))))
    assert sorted(kinds) == ["annex", "article", "guidance", "recital"]
