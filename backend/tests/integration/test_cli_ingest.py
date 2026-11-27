"""``lex ingest`` end to end, with the fake embedder in place of the ONNX model."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from lex import cli
from lex.embeddings.fake import FakeEmbedder
from tests.integration.test_ingest import act, store

pytestmark = pytest.mark.integration

SOURCES = """sources:
  - {slug: reg, kind: regulation, regulation: gdpr, format: formex, celex: '32024R0001',
     title: A regulation, short_title: Reg, version_date: 2024-01-01,
     official_url: 'https://eur-lex.europa.eu/x'}
"""


def test_ingest_reports_what_it_embedded(
    migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sources.yaml").write_text(SOURCES)
    store(tmp_path / "snapshots", {"reg": {"act.xml": act()}})
    monkeypatch.setenv("LEX_DATABASE_URL", migrated_url)
    monkeypatch.setenv(
        "LEX_MODELS_CONFIG", str(Path(__file__).parents[3] / "config" / "models.yaml")
    )
    monkeypatch.setattr(cli, "LocalEmbedder", lambda spec, cache_dir: FakeEmbedder())
    runner = CliRunner()

    first = runner.invoke(cli.app, ["--data-dir", str(tmp_path), "ingest"])
    second = runner.invoke(
        cli.app, ["--data-dir", str(tmp_path), "ingest", "--chunk-set", "structural-v1"]
    )

    assert first.exit_code == 0, first.output
    lines = first.stdout.splitlines()
    assert lines[0].split() == [
        "document",
        "units",
        "chunk",
        "set",
        "chunks",
        "added",
        "updated",
        "unchanged",
        "deleted",
    ]
    assert lines[1].split()[:3] == ["reg", "5", "structural-v1"]
    assert lines[2].split()[0] == "fixed-500-v1"
    assert lines[3].startswith("embedded=")
    assert second.exit_code == 0, second.output
    assert second.stdout.splitlines()[-1].startswith("embedded=0 ")


def test_ingest_needs_a_database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEX_DATABASE_URL", raising=False)
    (tmp_path / "sources.yaml").write_text(SOURCES)

    result = CliRunner().invoke(cli.app, ["--data-dir", str(tmp_path), "ingest"])

    assert result.exit_code == 1
    assert "database_url" in result.stderr
