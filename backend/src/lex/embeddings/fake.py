"""A deterministic stand-in for the embedding model, for tests.

Words are hashed into a normalised bag-of-words vector, so texts that share words get
similar vectors and retrieval tests stay meaningful without downloading a model.
"""

import hashlib
import math
import re
from collections.abc import Sequence

_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"\w+")


class WordTokenizer:
    """Counts each word and each punctuation mark as one token."""

    def __init__(self, capacity: int = 510) -> None:
        self.capacity = capacity

    def count(self, text: str) -> int:
        return sum(1 for _ in _TOKEN.finditer(text))

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in _TOKEN.finditer(text)]


class FakeEmbedder:
    def __init__(self, dimensions: int = 768) -> None:
        self.model_id = f"fake-hash-{dimensions}"
        self.dimensions = dimensions
        self.tokenizer = WordTokenizer()
        self.embedded: list[str] = []
        """Every text embedded so far, in order, so tests can check what was (re)embedded."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded += texts
        return [self._vector(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:  # no words: any fixed unit vector keeps cosine distances defined
            vector[0], norm = 1.0, 1.0
        return [x / norm for x in vector]
