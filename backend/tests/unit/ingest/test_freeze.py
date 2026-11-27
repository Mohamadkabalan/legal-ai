import shutil
from datetime import UTC, datetime
from pathlib import Path

from lex.ingest.freeze import current, read_freeze, write_freeze

NOW = datetime(2026, 11, 27, tzinfo=UTC)


def test_the_committed_corpus_matches_its_freeze(data_dir: Path) -> None:
    frozen = read_freeze(data_dir)

    # If this fails, the corpus changed after the freeze: if that was intended, run
    # `lex freeze` and regenerate (or re-review) the eval datasets built on the old corpus.
    assert current(data_dir, frozen.frozen_at) == frozen


def test_any_change_to_sources_or_snapshots_changes_the_hash(
    data_dir: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "data"
    shutil.copytree(data_dir, copy)
    frozen = write_freeze(copy, NOW)

    with (copy / "sources.yaml").open("a") as sources:
        sources.write("# a comment\n")
    assert current(copy, NOW).sha256 != frozen.sha256
    assert read_freeze(copy) == frozen
