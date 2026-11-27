"""Snapshots: the source files exactly as downloaded, committed to the repo with a hash manifest.

``data/snapshots/<slug>/`` holds a document's files as unpacked from the source, and
``data/snapshots/manifest.json`` records where they came from and their sha256 hashes.
Ingestion reads only snapshots, so it works offline and gives the same result for
everyone. ``load_snapshot`` refuses files that do not match the manifest.

A snapshot's ``sha256`` covers all its files. It equals the output of
``LC_ALL=C sha256sum * | sha256sum`` run inside the snapshot directory.
"""

import hashlib
import shutil
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, TypeAdapter

MANIFEST_NAME = "manifest.json"


class SnapshotError(RuntimeError):
    """A snapshot is missing or does not match the manifest."""


class SnapshotFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    bytes: int


class SnapshotEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    celex: str | None
    """For Formex sources; ``None`` for PDFs."""
    source_url: str
    resolved_url: str
    """The Cellar URL the content was finally served from."""
    retrieved_at: AwareDatetime
    """When this content was first downloaded. Re-fetching identical content keeps it."""
    sha256: str
    files: dict[str, SnapshotFile]


Manifest = dict[str, SnapshotEntry]
_manifest_adapter = TypeAdapter(Manifest)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(files: Mapping[str, bytes]) -> str:
    listing = "".join(f"{sha256_hex(files[name])}  {name}\n" for name in sorted(files))
    return sha256_hex(listing.encode())


def make_entry(
    *,
    celex: str | None,
    source_url: str,
    resolved_url: str,
    retrieved_at: datetime,
    files: Mapping[str, bytes],
) -> SnapshotEntry:
    return SnapshotEntry(
        celex=celex,
        source_url=source_url,
        resolved_url=resolved_url,
        retrieved_at=retrieved_at,
        sha256=content_sha256(files),
        files={
            name: SnapshotFile(sha256=sha256_hex(data), bytes=len(data))
            for name, data in sorted(files.items())
        },
    )


def read_manifest(snapshots_dir: Path) -> Manifest:
    path = snapshots_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    return _manifest_adapter.validate_json(path.read_bytes())


def write_manifest(snapshots_dir: Path, manifest: Manifest) -> None:
    ordered = dict(sorted(manifest.items()))
    data = _manifest_adapter.dump_json(ordered, indent=2) + b"\n"
    _replace_file(snapshots_dir / MANIFEST_NAME, data)


def write_snapshot(snapshots_dir: Path, slug: str, files: Mapping[str, bytes]) -> None:
    """Replace the snapshot directory of ``slug`` with exactly these files."""
    target = snapshots_dir / slug
    staging = snapshots_dir / f".{slug}.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, data in files.items():
        (staging / name).write_bytes(data)
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)


def load_snapshot(snapshots_dir: Path, slug: str) -> dict[str, bytes]:
    """Read a snapshot's files after checking them against the manifest."""
    entry = read_manifest(snapshots_dir).get(slug)
    if entry is None:
        raise SnapshotError(f"{slug}: no snapshot in the manifest; run `lex fetch {slug}`")
    directory = snapshots_dir / slug
    present = {path.name for path in directory.iterdir()} if directory.is_dir() else set()
    if present != set(entry.files):
        raise SnapshotError(
            f"{slug}: files on disk {sorted(present)} "
            f"differ from the manifest {sorted(entry.files)}"
        )
    files = {name: (directory / name).read_bytes() for name in sorted(entry.files)}
    for name, data in files.items():
        if sha256_hex(data) != entry.files[name].sha256:
            raise SnapshotError(f"{slug}/{name}: sha256 does not match the manifest")
    return files


def _replace_file(path: Path, data: bytes) -> None:
    staging = path.with_name(f".{path.name}.tmp")
    staging.write_bytes(data)
    staging.replace(path)
