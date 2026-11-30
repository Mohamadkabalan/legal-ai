"""``lex ask`` end to end: Postgres, fake models, a scripted LLM, two turns."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lex import cli
from lex.embeddings.fake import FakeEmbedder
from lex.llm.fake import FakeLLM
from lex.retrieval.rerank import FakeReranker
from tests.integration.test_cli_search import SOURCES
from tests.integration.test_ingest import act, store

pytestmark = pytest.mark.integration

runner = CliRunner()
REPO = Path(__file__).parents[3]


def rewrite(standalone: str) -> str:
    return json.dumps(
        {
            "standalone_question": standalone,
            "sub_queries": [standalone],
            "in_scope": True,
            "scope_reason": "About the GDPR.",
            "regulation_hint": None,
        }
    )


@pytest.fixture
def llm(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    (tmp_path / "sources.yaml").write_text(SOURCES)
    store(tmp_path / "snapshots", {"reg": {"act.xml": act()}})
    monkeypatch.setenv("LEX_DATABASE_URL", migrated_url)
    monkeypatch.setenv("LEX_MODELS_CONFIG", str(REPO / "config" / "models.yaml"))
    monkeypatch.setenv("LEX_GATE_CONFIG", str(REPO / "config" / "gate.yaml"))
    monkeypatch.setattr(cli, "LocalEmbedder", lambda spec, cache_dir: FakeEmbedder())
    monkeypatch.setattr(cli, "LocalReranker", lambda spec, cache_dir: FakeReranker())
    result = runner.invoke(cli.app, ["--data-dir", str(tmp_path), "ingest"])
    assert result.exit_code == 0, result.output
    fake = FakeLLM()
    monkeypatch.setattr(cli, "build_provider", lambda settings, config: fake)
    return fake


def test_ask_streams_a_cited_answer_and_a_follow_up_sees_the_conversation(llm: FakeLLM) -> None:
    llm.replies.extend(
        [
            rewrite("What records must the controller keep?"),
            "The controller must keep records of every processing operation [S1][S9].",
        ]
    )

    first = runner.invoke(cli.app, ["ask", "What records do we need to keep?"])

    assert first.exit_code == 0, first.output
    assert first.stdout.startswith(
        "The controller must keep records of every processing operation [S1].\n\nSources:\n"
        "  [S1] Art. "
    )
    assert "https://eur-lex.europa.eu/x" in first.stdout
    assert "fake-model, " in first.stderr
    conversation = first.stderr.split("--conversation ")[1].split()[0]

    llm.replies.extend([rewrite("When does the act enter into force?"), "On publication [S1]."])
    second = runner.invoke(cli.app, ["ask", "--conversation", conversation, "And when?"])

    assert second.exit_code == 0, second.output
    rewrite_input = llm.requests[2].messages[0].content
    assert '<message role="user">What records do we need to keep?</message>' in rewrite_input
    assert "every processing operation (Art. " in rewrite_input
    assert "[S1]" not in rewrite_input


def test_ask_reports_the_models_refusal(llm: FakeLLM) -> None:
    llm.replies.extend([rewrite("What is the tax rate?"), "INSUFFICIENT_SOURCES: No tax rules."])

    result = runner.invoke(cli.app, ["ask", "What is the tax rate?"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith(
        "Not answered (no_support): The sources Lex found do not support an answer to this "
        "question. No tax rules.\n\nClosest sources:\n  [S1] "
    )
