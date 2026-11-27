"""The corpus freeze: a recorded hash of exactly which sources and snapshots the evals use.

Eval datasets are generated from, and scored against, one fixed corpus. ``lex freeze``
writes ``data/corpus-freeze.json``; a test fails as soon as ``sources.yaml`` or any
snapshot no longer matches it, so a corpus change is always deliberate (re-freeze, then
regenerate or re-review the datasets).
"""

from datetime import datetime
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict

from lex.ingest.snapshots import read_manifest, sha256_hex

FREEZE_NAME = "corpus-freeze.json"


class CorpusFreeze(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    """Covers ``sources_sha256`` and every snapshot hash."""
    frozen_at: AwareDatetime
    sources_sha256: str
    snapshots: dict[str, str]
    """Snapshot sha256 by source slug, as in ``snapshots/manifest.json``."""


def current(data_dir: Path, frozen_at: datetime) -> CorpusFreeze:
    sources_sha256 = sha256_hex((data_dir / "sources.yaml").read_bytes())
    manifest = read_manifest(data_dir / "snapshots")
    snapshots = {slug: entry.sha256 for slug, entry in sorted(manifest.items())}
    listing = f"{sources_sha256}  sources.yaml\n" + "".join(
        f"{sha256}  {slug}\n" for slug, sha256 in snapshots.items()
    )
    return CorpusFreeze(
        sha256=sha256_hex(listing.encode()),
        frozen_at=frozen_at,
        sources_sha256=sources_sha256,
        snapshots=snapshots,
    )


def write_freeze(data_dir: Path, frozen_at: datetime) -> CorpusFreeze:
    freeze = current(data_dir, frozen_at)
    (data_dir / FREEZE_NAME).write_text(freeze.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return freeze


def read_freeze(data_dir: Path) -> CorpusFreeze:
    return CorpusFreeze.model_validate_json((data_dir / FREEZE_NAME).read_bytes())
