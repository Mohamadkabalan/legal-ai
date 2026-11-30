"""``lex-eval retrieval`` end to end against Postgres, with fake models and no LLM."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lex import cli as lex_cli
from lex.embeddings.fake import FakeEmbedder
from lex.evals import cli
from lex.evals.dataset import Dataset, save_dataset
from lex.generation.gate import load_gate_config
from lex.ingest.freeze import write_freeze
from lex.retrieval.rerank import FakeReranker
from tests.integration.test_cli_search import SOURCES
from tests.integration.test_ingest import act, store
from tests.unit.evals.samples import item

pytestmark = pytest.mark.integration

runner = CliRunner()

CONFIG = """name: no-rewrite
retrieval:
  rewrite: false
"""


@pytest.fixture
def ingested(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "sources.yaml").write_text(SOURCES)
    store(tmp_path / "snapshots", {"reg": {"act.xml": act()}})
    write_freeze(tmp_path, datetime(2026, 11, 28, tzinfo=UTC))
    monkeypatch.setenv("LEX_DATABASE_URL", migrated_url)
    monkeypatch.setenv(
        "LEX_MODELS_CONFIG", str(Path(__file__).parents[3] / "config" / "models.yaml")
    )
    for module in (lex_cli, cli):
        monkeypatch.setattr(module, "LocalEmbedder", lambda spec, cache_dir: FakeEmbedder())
        monkeypatch.setattr(module, "LocalReranker", lambda spec, cache_dir: FakeReranker())
    result = runner.invoke(lex_cli.app, ["--data-dir", str(tmp_path), "ingest"])
    assert result.exit_code == 0, result.output
    return tmp_path


def test_retrieval_scores_the_dataset_and_writes_a_provisional_report(ingested: Path) -> None:
    corpus_sha256 = json.loads((ingested / "corpus-freeze.json").read_text())["sha256"]
    dataset = ingested / "golden.yaml"
    items = [
        item(
            id="entry", question="When does Article 2 GDPR apply?", expected_sources=[["reg/art-2"]]
        ),
        item(
            id="records", question="records of processing", expected_sources=[["reg/art-1/par-3"]]
        ),
        item(id="poem", category="unanswerable", question="Write me a poem."),
    ]
    save_dataset(dataset, Dataset(corpus_sha256=corpus_sha256, items=items))
    (ingested / "config.yaml").write_text(CONFIG)

    result = runner.invoke(
        cli.app,
        [
            "--data-dir",
            str(ingested),
            "retrieval",
            "--dataset",
            str(dataset),
            "--config",
            str(ingested / "config.yaml"),
            "--reports-dir",
            str(ingested / "reports"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "PROVISIONAL" in result.stdout
    [directory] = (ingested / "reports").iterdir()
    assert directory.name.endswith("-retrieval-test-no-rewrite")
    report = json.loads((directory / "report.json").read_text())
    assert report["items_scored"] == 2
    assert report["unanswerable_skipped"] == 1
    assert report["run"]["models"]["rewrite"] == "off"
    assert report["cost"]["calls"] == 0
    by_id = {r["id"]: r for r in report["items"]}
    # The explicit reference is pinned first.
    assert by_id["entry"]["final"][0]["citation_label"] == "Art. 2 GDPR"
    assert by_id["entry"]["scores"]["final"]["article"]["mrr@10"] == 1.0
    assert by_id["records"]["scores"]["final"]["paragraph"] is not None
    assert (directory / "report.md").read_text().startswith("# Retrieval eval")


def test_calibrate_writes_thresholds_from_the_dev_split(ingested: Path) -> None:
    corpus_sha256 = json.loads((ingested / "corpus-freeze.json").read_text())["sha256"]
    dataset = ingested / "golden.yaml"
    items = [
        item(id="entry", split="dev", question="When does Article 2 GDPR apply?",
             expected_sources=[["reg/art-2"]]),
        item(id="records", split="dev", question="records of processing",
             expected_sources=[["reg/art-1/par-3"]]),
        item(id="poem", split="dev", category="unanswerable", question="Write me a poem."),
        item(id="later", question="Not in dev", expected_sources=[["reg/art-2"]]),
    ]  # fmt: skip
    save_dataset(dataset, Dataset(corpus_sha256=corpus_sha256, items=items))
    (ingested / "config.yaml").write_text(CONFIG)
    gate = ingested / "gate.yaml"

    result = runner.invoke(
        cli.app,
        [
            "--data-dir",
            str(ingested),
            "calibrate",
            "--dataset",
            str(dataset),
            "--config",
            str(ingested / "config.yaml"),
            "--reports-dir",
            str(ingested / "reports"),
            "--write",
            str(gate),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "PROVISIONAL" in result.stdout
    [directory] = (ingested / "reports").iterdir()
    assert directory.name.endswith("-calibration-dev-no-rewrite")
    report = json.loads((directory / "calibration.json").read_text())
    assert sorted(s["id"] for s in report["samples"]) == ["entry", "poem", "records"]
    written = load_gate_config(gate)
    assert written.calibrated_by == directory.name
    assert written.chunk_set == "structural-v1"
