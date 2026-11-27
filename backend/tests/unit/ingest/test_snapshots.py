import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lex.ingest.snapshots import (
    SnapshotError,
    content_sha256,
    load_snapshot,
    make_entry,
    read_manifest,
    write_manifest,
    write_snapshot,
)

FILES = {"b.xml": b"<B/>", "a.xml": b"<A/>"}


def store(snapshots_dir: Path, files: dict[str, bytes] = FILES) -> None:
    write_snapshot(snapshots_dir, "doc", files)
    entry = make_entry(
        celex="32024R0001",
        source_url="https://example.test/celex",
        resolved_url="https://example.test/zip",
        retrieved_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        files=files,
    )
    write_manifest(snapshots_dir, {"doc": entry})


def test_content_hash_matches_the_sha256sum_listing() -> None:
    # Equivalent to `LC_ALL=C sha256sum * | sha256sum` in the snapshot directory.
    listing = "".join(f"{hashlib.sha256(FILES[n]).hexdigest()}  {n}\n" for n in ("a.xml", "b.xml"))

    assert content_sha256(FILES) == hashlib.sha256(listing.encode()).hexdigest()


def test_round_trip_and_stable_manifest(tmp_path: Path) -> None:
    store(tmp_path)

    assert load_snapshot(tmp_path, "doc") == {"a.xml": b"<A/>", "b.xml": b"<B/>"}
    raw = (tmp_path / "manifest.json").read_text()
    assert raw.endswith("}\n")
    assert list(json.loads(raw)["doc"]["files"]) == ["a.xml", "b.xml"]
    assert read_manifest(tmp_path)["doc"].retrieved_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_missing_manifest_reads_as_empty(tmp_path: Path) -> None:
    assert read_manifest(tmp_path) == {}


def test_write_snapshot_replaces_old_files(tmp_path: Path) -> None:
    write_snapshot(tmp_path, "doc", {"old.xml": b"<OLD/>"})
    write_snapshot(tmp_path, "doc", {"new.xml": b"<NEW/>"})

    assert sorted(p.name for p in (tmp_path / "doc").iterdir()) == ["new.xml"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda d: (d / "a.xml").write_bytes(b"<EDITED/>"), "sha256 does not match"),
        (lambda d: (d / "a.xml").unlink(), "differ from the manifest"),
        (lambda d: (d / "extra.xml").write_bytes(b"<X/>"), "differ from the manifest"),
    ],
)
def test_load_snapshot_refuses_files_that_do_not_match(
    tmp_path: Path, damage: Callable[[Path], object], message: str
) -> None:
    store(tmp_path)
    damage(tmp_path / "doc")

    with pytest.raises(SnapshotError, match=message):
        load_snapshot(tmp_path, "doc")


def test_load_snapshot_requires_a_manifest_entry(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="run `lex fetch doc`"):
        load_snapshot(tmp_path, "doc")


def test_committed_manifest_matches_the_committed_files(data_dir: Path) -> None:
    snapshots_dir = data_dir / "snapshots"

    for slug, entry in read_manifest(snapshots_dir).items():
        assert content_sha256(load_snapshot(snapshots_dir, slug)) == entry.sha256
