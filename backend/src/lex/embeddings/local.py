"""Local ONNX embeddings through fastembed, with the model pinned to one exact revision."""

from collections.abc import Sequence
from pathlib import Path

from fastembed import TextEmbedding
from tokenizers import Tokenizer as HFTokenizerImpl

from lex.core.model_files import download_model
from lex.core.models_config import EmbeddingModelSpec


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


class LocalEmbedder:
    def __init__(self, spec: EmbeddingModelSpec, cache_dir: Path) -> None:
        model_dir = download_model(spec, cache_dir)
        self.model_id = f"{spec.fastembed_model}@{spec.revision[:12]}"
        self.dimensions = spec.dimensions
        self.tokenizer = HFTokenizer(model_dir / "tokenizer.json", spec.max_input_tokens)
        self._query_instruction = spec.query_instruction
        self._model = TextEmbedding(
            spec.fastembed_model, cache_dir=str(cache_dir), specific_model_path=str(model_dir)
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.passage_embed(list(texts), batch_size=32)
        return [[float(x) for x in vector] for vector in vectors]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        # fastembed's query_embed adds no instruction for BGE models, so it is added here.
        vectors = self._model.query_embed([self._query_instruction + text for text in texts])
        return [[float(x) for x in vector] for vector in vectors]
