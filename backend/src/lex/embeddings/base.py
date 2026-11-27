"""What Lex needs from an embedding model: its tokenizer, and document and query embeddings.

Embedding is CPU-bound and synchronous; async callers run it in a worker thread.
"""

from collections.abc import Sequence
from typing import Protocol


class Tokenizer(Protocol):
    capacity: int
    """The most text tokens one model input holds: the input limit minus special tokens."""

    def count(self, text: str) -> int:
        """Number of tokens in ``text``, without special tokens."""
        ...

    def spans(self, text: str) -> list[tuple[int, int]]:
        """The character span of each token in ``text``."""
        ...


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Identifies the exact model, revision included. Stored with every chunk."""
        ...

    @property
    def dimensions(self) -> int: ...

    @property
    def tokenizer(self) -> Tokenizer: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed search queries, which some models prefix with an instruction."""
        ...
