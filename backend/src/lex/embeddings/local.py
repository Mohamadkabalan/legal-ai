"""Local ONNX embeddings through fastembed, with the model pinned to one exact revision.

fastembed itself always downloads the latest revision of a model, so the pinned files
are fetched with huggingface_hub, the model file's sha256 is checked, and fastembed
loads them from that directory.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import structlog
from fastembed import TextEmbedding
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer as HFTokenizerImpl

from lex.core.models_config import EmbeddingModelSpec

logger = structlog.get_logger(__name__)

_TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
]


class ModelFileError(RuntimeError):
    """A downloaded model file does not match its pinned hash."""


class HFTokenizer:
    """The model's own tokenizer, without truncation, padding or special tokens."""

    def __init__(self, path: Path, max_input_tokens: int) -> None:
        self._tokenizer = HFTokenizerImpl.from_file(str(path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self.capacity = max_input_tokens - self._tokenizer.num_special_tokens_to_add(is_pair=False)

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def spans(self, text: str) -> list[tuple[int, int]]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).offsets)


def download_model(spec: EmbeddingModelSpec, cache_dir: Path) -> Path:
    """Return the directory with the pinned model files, downloading them if needed."""
    patterns = [spec.model_file, *_TOKENIZER_FILES]
    try:
        path = snapshot_download(
            spec.repo,
            revision=spec.revision,
            allow_patterns=patterns,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        logger.info("embeddings.download", repo=spec.repo, revision=spec.revision)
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


class LocalEmbedder:
    def __init__(self, spec: EmbeddingModelSpec, cache_dir: Path) -> None:
        model_dir = download_model(spec, cache_dir)
        self.model_id = f"{spec.fastembed_model}@{spec.revision[:12]}"
        self.dimensions = spec.dimensions
        self.tokenizer = HFTokenizer(model_dir / "tokenizer.json", spec.max_input_tokens)
        self._model = TextEmbedding(
            spec.fastembed_model, cache_dir=str(cache_dir), specific_model_path=str(model_dir)
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.passage_embed(list(texts), batch_size=32)
        return [[float(x) for x in vector] for vector in vectors]
