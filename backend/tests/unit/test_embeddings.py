import hashlib
import math
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from lex.core import model_files
from lex.core.model_files import ModelFileError, download_model
from lex.core.models_config import EmbeddingModelSpec, load_models_config
from lex.embeddings.fake import FakeEmbedder, WordTokenizer


def test_word_tokenizer_counts_words_and_punctuation() -> None:
    tokenizer = WordTokenizer()

    assert tokenizer.count("Art. 6(1)(f) GDPR") == 10
    assert tokenizer.spans("Art. 6") == [(0, 3), (3, 4), (5, 6)]


def test_fake_embedder_is_deterministic_normalised_and_records_texts() -> None:
    embedder = FakeEmbedder()

    first, again, other = embedder.embed_documents(["right to erasure", "right to erasure", "x"])

    assert first == again
    assert len(first) == 768
    assert math.isclose(sum(v * v for v in first), 1.0)
    assert first != other
    assert embedder.embedded == ["right to erasure", "right to erasure", "x"]
    assert embedder.embed_documents(["..."])[0][0] == 1.0  # no words: a fixed unit vector


def test_committed_models_config(data_dir: Path) -> None:
    spec = load_models_config(data_dir.parent / "config" / "models.yaml").embedding(
        "bge-base-en-v1.5"
    )

    assert (spec.dimensions, spec.max_input_tokens) == (768, 512)
    with pytest.raises(KeyError, match="unknown embedding model 'e5'"):
        load_models_config(data_dir.parent / "config" / "models.yaml").embedding("e5")


def spec_for(model: bytes) -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        repo="org/model",
        revision="0" * 40,
        model_file="model.onnx",
        model_sha256=hashlib.sha256(model).hexdigest(),
        fastembed_model="BAAI/bge-base-en-v1.5",
        dimensions=768,
        max_input_tokens=512,
    )


def test_download_uses_the_cache_first_and_checks_the_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.onnx").write_bytes(b"weights")
    calls: list[bool] = []

    def snapshot_download(repo: str, *, local_files_only: bool = False, **kwargs: object) -> str:
        calls.append(local_files_only)
        if local_files_only:
            raise LocalEntryNotFoundError("not cached")
        assert (repo, kwargs["revision"]) == ("org/model", "0" * 40)
        return str(tmp_path)

    monkeypatch.setattr(model_files, "snapshot_download", snapshot_download)

    assert download_model(spec_for(b"weights"), tmp_path) == tmp_path
    assert calls == [True, False]
    with pytest.raises(ModelFileError, match="expected"):
        download_model(spec_for(b"other weights"), tmp_path)
