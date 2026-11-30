"""``lex-eval`` end to end, with a scripted generator and the real corpus."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from lex.embeddings.fake import FakeEmbedder
from lex.evals import cli
from lex.evals.agreement import labellable, sample_for_labelling
from lex.evals.answer_report import write_report
from lex.evals.corpus import Corpus
from lex.evals.dataset import Dataset, Review, load_dataset, save_dataset
from tests.unit.evals.fakes import EchoGenerator
from tests.unit.evals.records import answered, report
from tests.unit.evals.samples import full_set

runner = CliRunner()

REPO = Path(__file__).parents[4]


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory, data_dir: Path, corpus: Corpus) -> Path:
    """One generation run for the module: the real corpus, a scripted generator."""
    tmp_path = tmp_path_factory.mktemp("generated")
    out = tmp_path / "golden.yaml"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPO)
        patch.setattr(cli, "load_corpus", lambda data_dir: corpus)
        patch.setattr(cli, "build_provider", lambda settings, config: EchoGenerator())
        patch.setattr(
            cli, "LocalEmbedder", lambda spec, cache_dir: FakeEmbedder(dimensions=100_000)
        )
        result = runner.invoke(
            cli.app,
            [
                "--data-dir",
                str(data_dir),
                "generate",
                "--out",
                str(out),
                "--cache",
                str(tmp_path / "llm.sqlite"),
                "--concurrency",
                "8",
            ],
        )
    assert result.exit_code == 0, result.output
    return out


def test_generate_writes_a_valid_dataset_and_its_report(
    generated: Path, data_dir: Path, corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "load_corpus", lambda data_dir: corpus)
    dataset = load_dataset(generated)
    assert len(dataset.items) == 120
    report = generated.parent / "golden.generation.md"
    assert report.read_text().startswith("# Golden dataset generation report")
    assert (generated.parent / "golden.generation.json").exists()

    result = runner.invoke(
        cli.app, ["--data-dir", str(data_dir), "validate", "--dataset", str(generated)]
    )

    assert result.exit_code == 0, result.output
    assert "| **all** | **120** | **0** | **0** | **0** |" in result.stdout
    assert "120 of 120 items are unreviewed: results are provisional." in result.stdout
    assert result.stdout.endswith(f"{generated}: valid\n")


def test_generate_refuses_to_overwrite_a_reviewed_dataset(generated: Path, data_dir: Path) -> None:
    dataset = load_dataset(generated)
    dataset.items[0].review = Review(status="approved", reviewer="r")
    save_dataset(generated, dataset)

    result = runner.invoke(
        cli.app, ["--data-dir", str(data_dir), "generate", "--out", str(generated)]
    )

    assert result.exit_code == 1
    assert "has 1 reviewed items; regenerating would discard the review" in result.stderr


def test_validate_reports_problems_and_exits_1(
    tmp_path: Path, data_dir: Path, corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "load_corpus", lambda data_dir: corpus)
    path = tmp_path / "golden.yaml"
    save_dataset(path, Dataset(corpus_sha256="0" * 64, items=full_set()[:-1]))

    result = runner.invoke(
        cli.app, ["--data-dir", str(data_dir), "validate", "--dataset", str(path)]
    )

    assert result.exit_code == 1
    assert "error: generated from corpus 000000000000" in result.stderr
    assert "error: follow_up: 9 items, the quota is 10" in result.stderr


def test_status_rewrites_the_marked_block(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    save_dataset(path, Dataset(corpus_sha256="x", items=full_set()))
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{cli.STATUS_START}\nold\n{cli.STATUS_END}\n\nAfter.\n")

    result = runner.invoke(cli.app, ["status", "--dataset", str(path), "--update", str(readme)])

    assert result.exit_code == 0, result.output
    text = readme.read_text()
    assert "\nold\n" not in text
    assert f"{cli.STATUS_START}\n| Category | unreviewed |" in text
    assert text.endswith(f"results are provisional.\n{cli.STATUS_END}\n\nAfter.\n")

    readme.write_text("no markers\n")
    failed = runner.invoke(cli.app, ["status", "--dataset", str(path), "--update", str(readme)])
    assert failed.exit_code == 1
    assert "has no <!-- golden-status:start --> ... <!-- golden-status:end --> block" in (
        failed.stderr
    )


def test_retrieval_refuses_a_dataset_from_another_corpus(tmp_path: Path, data_dir: Path) -> None:
    path = tmp_path / "golden.yaml"
    save_dataset(path, Dataset(corpus_sha256="0" * 64, items=full_set()))

    result = runner.invoke(
        cli.app, ["--data-dir", str(data_dir), "retrieval", "--dataset", str(path)]
    )

    assert result.exit_code == 1
    assert "was generated from another corpus; run lex-eval validate" in result.stderr


def test_label_then_agreement_without_self_consistency(tmp_path: Path) -> None:
    built = report([answered("a", "CORRECT"), answered("b", "INCORRECT", "UNSUPPORTED")])
    reports = tmp_path / "reports"
    write_report(built, reports)
    run_id = built.run.run_id
    common = ["--run", run_id, "--reports-dir", str(reports), "--labels-dir", str(tmp_path)]
    # Label both the way the judges did.
    keys = {"a": "y\nc\n\n", "b": "n\ni\nnote\n"}
    typed = "".join(keys[i.id] for i in sample_for_labelling(labellable(built)))

    labelled = runner.invoke(cli.app, ["label", *common, "--labeller", "Me"], input=typed)

    assert labelled.exit_code == 0, labelled.output
    assert "2 labelled in this session, 0 left" in labelled.stdout
    assert "INCORRECT" not in labelled.stdout  # blind
    agreed = runner.invoke(cli.app, ["agreement", *common, "--no-self-consistency"])
    assert agreed.exit_code == 0, agreed.output
    assert "2 labelled items; faithfulness κ 1.000" in agreed.stdout
    text = (reports / run_id / "agreement.md").read_text()
    assert "Incomplete" in text


def test_agreement_needs_labels(tmp_path: Path) -> None:
    built = report([answered("a")])
    write_report(built, tmp_path)

    result = runner.invoke(
        cli.app,
        ["agreement", "--run", built.run.run_id, "--reports-dir", str(tmp_path),
         "--labels-dir", str(tmp_path), "--no-self-consistency"],
    )  # fmt: skip

    assert result.exit_code == 1
    assert "no labels in" in result.output
