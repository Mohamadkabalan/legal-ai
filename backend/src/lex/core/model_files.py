"""Download the files of a pinned local model, and check the model file against its hash.

fastembed itself always downloads the latest revision of a model, so the pinned files
are fetched with huggingface_hub and fastembed loads them from that directory.
"""

import hashlib
from pathlib import Path

import structlog
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from lex.core.models_config import PinnedModel

logger = structlog.get_logger(__name__)

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
)


class ModelFileError(RuntimeError):
    """A downloaded model file does not match its pinned hash."""


def download_model(spec: PinnedModel, cache_dir: Path) -> Path:
    """Return the directory with the pinned model files, downloading them if needed."""
    patterns = [spec.model_file, *TOKENIZER_FILES]
    try:
        path = snapshot_download(
            spec.repo,
            revision=spec.revision,
            allow_patterns=patterns,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        logger.info("model.download", repo=spec.repo, revision=spec.revision)
        path = snapshot_download(
            spec.repo, revision=spec.revision, allow_patterns=patterns, cache_dir=cache_dir
        )
    model_dir = Path(path)
    digest = hashlib.sha256()
    with (model_dir / spec.model_file).open("rb") as model_file:
        for block in iter(lambda: model_file.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != spec.model_sha256:
        raise ModelFileError(
            f"{spec.repo}@{spec.revision}/{spec.model_file} has sha256 {digest.hexdigest()}, "
            f"expected {spec.model_sha256}; delete {model_dir} and retry"
        )
    return model_dir
