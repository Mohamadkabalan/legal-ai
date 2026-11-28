"""``lex search`` and ``lex search-bench`` end to end, with fake models."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from lex import cli
from lex.embeddings.fake import FakeEmbedder
from lex.retrieval.rerank import FakeReranker
from tests.integration.test_ingest import act, store

pytestmark = pytest.mark.integration

runner = CliRunner()

# The reference resolver knows the real acts by their short titles, so the test act is
# called GDPR.
SOURCES = """sources:
  - {slug: reg, kind: regulation, regulation: gdpr, format: formex, celex: '32024R0001',
     title: A regulation, short_title: GDPR, version_date: 2024-01-01,
     official_url: 'https://eur-lex.europa.eu/x'}
"""


@pytest.fixture
def ingested(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "sources.yaml").write_text(SOURCES)
    store(tmp_path / "snapshots", {"reg": {"act.xml": act()}})
    monkeypatch.setenv("LEX_DATABASE_URL", migrated_url)
    monkeypatch.setenv(
        "LEX_MODELS_CONFIG", str(Path(__file__).parents[3] / "config" / "models.yaml")
    )
    monkeypatch.setattr(cli, "LocalEmbedder", lambda spec, cache_dir: FakeEmbedder())
    monkeypatch.setattr(cli, "LocalReranker", lambda spec, cache_dir: FakeReranker())
    result = runner.invoke(cli.app, ["--data-dir", str(tmp_path), "ingest"])
    assert result.exit_code == 0, result.output
    return tmp_path


def test_search_shows_the_plan_timings_and_ranked_chunks(ingested: Path) -> None:
    result = runner.invoke(
        cli.app, ["search", "--no-rewrite", "--show", "2", "Article 2 GDPR entry into force"]
    )

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "question     Article 2 GDPR entry into force"
    assert lines[2] == "references   Article 2 GDPR -> reg/art-2"
    assert lines[3] == "degraded     none"
    assert lines[4].startswith("timings ms   embed ")
    assert lines[6].split() == ["#", "rerank", "fused", "vector", "keyword", "citation"]
    # The pinned reference first; two results of two lines each.
    assert lines[7].endswith("Art. 2 GDPR  [pinned]")
    assert len(lines) == 11


def test_search_bench_reports_percentiles_per_stage(ingested: Path) -> None:
    questions = ingested / "questions.txt"
    questions.write_text("# latency\nrecords of processing\n\nentry into force\n")

    result = runner.invoke(cli.app, ["search-bench", "--no-rewrite", str(questions)])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].startswith("2 questions after 1 warm-up; structural-v1, hybrid, rewrite off")
    assert lines[3].split() == ["stage", "runs", "p50", "ms", "p95", "ms", "max", "ms"]
    stages = [line.split()[0] for line in lines[4:-1]]
    assert stages == ["embed", "vector", "keyword", "search", "fetch", "rerank", "total"]
    assert all(line.split()[1] == "2" for line in lines[4:-1])
    assert lines[-1] == "degraded: none"
