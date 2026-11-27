import shutil
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from lex import cli
from lex.ingest.fetch import new_http_client
from lex.llm.fake import FakeLLM
from tests.unit.ingest.samples import ACT_XML, zip_of
from tests.unit.llm.mock_http import MODELS_CONFIG

runner = CliRunner()


def test_parse_prints_a_summary(data_dir: Path) -> None:
    result = runner.invoke(cli.app, ["--data-dir", str(data_dir), "parse", "gdpr"])

    assert result.exit_code == 0, result.output
    assert "gdpr: GDPR, CELEX 02016R0679-20160504, version 2016-05-04" in result.stdout
    assert "  article          99" in result.stdout


def test_parse_dump_of_one_unit_prints_its_tree_and_text(data_dir: Path) -> None:
    result = runner.invoke(
        cli.app, ["--data-dir", str(data_dir), "parse", "gdpr", "--dump", "--ref", "gdpr/art-99"]
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[:3] == [
        "gdpr/art-99  [article]  Art. 99 GDPR  — Entry into force and application",
        "  gdpr/art-99/par-1  [paragraph]  Art. 99(1) GDPR",
        "  gdpr/art-99/par-2  [paragraph]  Art. 99(2) GDPR",
    ]
    assert result.stdout.endswith("2. It shall apply from 25 May 2018.\n")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["parse", "ccpa"], "error: unknown source(s): ccpa"),
        (
            ["parse", "gdpr", "--dump", "--ref", "gdpr/art-999"],
            "error: no unit 'gdpr/art-999' in gdpr",
        ),
    ],
)
def test_user_errors_exit_1_without_a_traceback(
    data_dir: Path, args: list[str], message: str
) -> None:
    result = runner.invoke(cli.app, ["--data-dir", str(data_dir), *args])

    assert result.exit_code == 1
    assert message in result.stderr
    assert "Traceback" not in result.output


def test_parse_reports_a_tampered_snapshot(data_dir: Path, tmp_path: Path) -> None:
    shutil.copytree(data_dir, tmp_path / "data")
    target = next((tmp_path / "data" / "snapshots" / "gdpr").glob("*.0001.xml"))
    target.write_bytes(target.read_bytes() + b" ")

    result = runner.invoke(cli.app, ["--data-dir", str(tmp_path / "data"), "parse", "gdpr"])

    assert result.exit_code == 1
    assert "sha256 does not match the manifest" in result.stderr


def test_fetch_downloads_into_the_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sources.yaml").write_text(
        "sources:\n"
        "  - {slug: reg, kind: regulation, regulation: gdpr, format: formex, celex: '32024R0001',\n"
        "     title: A regulation, short_title: Reg, version_date: 2024-01-01,\n"
        "     official_url: 'https://eur-lex.europa.eu/x'}\n"
    )

    def cellar(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/resource/celex/"):
            return httpx.Response(
                303, headers={"location": "http://publications.europa.eu/resource/cellar/x/zip"}
            )
        content = zip_of({"act.xml": ACT_XML})
        return httpx.Response(200, headers={"content-type": "application/zip"}, content=content)

    monkeypatch.setattr(
        cli, "new_http_client", lambda: new_http_client(httpx.MockTransport(cellar))
    )

    result = runner.invoke(cli.app, ["--data-dir", str(tmp_path), "fetch"])

    assert result.exit_code == 0, result.output
    assert result.stdout.split()[:4] == ["reg", "new", "1", "files"]
    assert (tmp_path / "snapshots" / "reg" / "act.xml").read_bytes() == ACT_XML


def test_parse_sample_prints_units_with_their_pages(data_dir: Path) -> None:
    args = [
        "--data-dir",
        str(data_dir),
        "parse",
        "ec-guidelines-ai-system-definition",
        "--sample",
        "3",
    ]

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 6  # a header line and an excerpt per unit
    assert all(line.lstrip().startswith("p. ") for line in lines[::2])
    assert result.stdout == runner.invoke(cli.app, args).stdout  # the same sample every time


def test_freeze_writes_the_corpus_hash(data_dir: Path, tmp_path: Path) -> None:
    shutil.copytree(data_dir, tmp_path / "data")

    result = runner.invoke(cli.app, ["--data-dir", str(tmp_path / "data"), "freeze"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("corpus sha256 ")
    assert (tmp_path / "data" / "corpus-freeze.json").exists()


def test_llm_smoke_prints_tokens_cost_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeLLM(['{"word": "pong"}', "1, 2, 3, 4, 5"])
    monkeypatch.setattr(cli, "build_provider", lambda settings, config: fake)
    monkeypatch.setenv("LEX_MODELS_CONFIG", str(MODELS_CONFIG))

    result = runner.invoke(cli.app, ["llm-smoke"])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "provider fake"
    assert lines[2].split()[:3] == ["structured", "rewrite", "fake-model"]
    assert lines[2].endswith('{"word":"pong"}')
    assert lines[3].split()[:3] == ["stream", "generate", "fake-model"]
    assert lines[3].endswith("1, 2, 3, 4, 5")
    assert lines[4].startswith("total cost $0.0000")
    assert [request.role for request in fake.requests] == ["rewrite", "generate"]


def test_llm_smoke_without_a_key_says_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LEX_MODELS_CONFIG", str(MODELS_CONFIG))

    result = runner.invoke(cli.app, ["llm-smoke", "--provider", "anthropic"])

    assert result.exit_code == 1
    assert "error: ANTHROPIC_API_KEY is not set; see .env.example" in result.stderr


def test_search_with_the_rewrite_but_no_key_says_how_to_go_without(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LEX_MODELS_CONFIG", str(MODELS_CONFIG))
    monkeypatch.setenv("LEX_DATABASE_URL", "postgresql+asyncpg://lex:lex@localhost:1/unused")

    result = runner.invoke(cli.app, ["search", "What is a DPIA?"])

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in result.stderr
    assert "--no-rewrite" in result.stderr


def test_search_rejects_a_bad_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEX_DATABASE_URL", "postgresql+asyncpg://lex:lex@localhost:1/unused")

    bad_range = runner.invoke(cli.app, ["search", "q", "--articles", "five"])
    bad_kind = runner.invoke(cli.app, ["search", "q", "--kind", "chapter"])

    assert bad_range.exit_code == 2
    assert "is not a range such as 5-15" in bad_range.output
    assert bad_kind.exit_code == 1
    assert "'article', 'recital', 'annex' or 'guidance'" in bad_kind.stderr
