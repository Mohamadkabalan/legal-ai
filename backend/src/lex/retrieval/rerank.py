"""Cross-encoder reranking: score each (query, passage) pair together.

Scoring is CPU-bound and synchronous; the retriever runs it in a worker thread, under a
timeout.
"""

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from lex.core.model_files import download_model
from lex.core.models_config import RerankerModelSpec


class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """The relevance of each (query, passage) pair, between 0 and 1."""
        ...


class LocalReranker:
    """A pinned ONNX cross-encoder through fastembed. A pair longer than the model's input
    is truncated from the longer text, which is the passage."""

    def __init__(self, spec: RerankerModelSpec, cache_dir: Path) -> None:
        model_dir = download_model(spec, cache_dir)
        self.model_id = f"{spec.fastembed_model}@{spec.revision[:12]}"
        self._model = TextCrossEncoder(
            spec.fastembed_model, cache_dir=str(cache_dir), specific_model_path=str(model_dir)
        )

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        # The models return a logit per pair; the sigmoid maps it to a probability-like score.
        logits = self._model.rerank_pairs(list(pairs), batch_size=32)
        return [1.0 / (1.0 + math.exp(-logit)) for logit in logits]


_WORD = re.compile(r"\w+")


class FakeReranker:
    """For tests: the share of the query's distinct words that occur in the passage."""

    model_id = "fake-overlap"

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.calls.append(list(pairs))
        scores = []
        for query, passage in pairs:
            words = set(_WORD.findall(query.lower()))
            found = words & set(_WORD.findall(passage.lower()))
            scores.append(len(found) / len(words) if words else 0.0)
        return scores
