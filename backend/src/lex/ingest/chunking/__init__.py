"""Chunk sets: the ways a document is cut into retrievable chunks.

Several chunk sets coexist in the database, so experiments can compare them on the same
corpus. A chunk set's name carries a version; change the name when its output changes.
"""

from dataclasses import replace
from typing import Protocol

from lex.embeddings.base import Tokenizer
from lex.ingest.chunking.base import ChunkDraft
from lex.ingest.chunking.fixed import FixedChunker
from lex.ingest.chunking.structural import StructuralChunker
from lex.ingest.document import ParsedDocument


class Chunker(Protocol):
    name: str

    def chunk(self, doc: ParsedDocument) -> list[ChunkDraft]: ...


class NoPrefixChunker:
    """``structural-v1`` without context prefixes (headings, lead-ins): the same chunks,
    embedded, searched and shown to the model as their text alone. Experiment (a) of
    PLAN.md, section 8.9 measures what the prefixes add."""

    name = "structural-noprefix-v1"

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._structural = StructuralChunker(tokenizer)
        self._tokenizer = tokenizer

    def chunk(self, doc: ParsedDocument) -> list[ChunkDraft]:
        return [
            replace(
                draft,
                key=self.name + draft.key.removeprefix(StructuralChunker.name),
                chunk_set=self.name,
                context_prefix="",
                token_count=self._tokenizer.count(draft.text),
            )
            for draft in self._structural.chunk(doc)
        ]


CHUNK_SETS = (StructuralChunker.name, FixedChunker.name)
"""Built by every ingest."""
EXPERIMENT_CHUNK_SETS = (NoPrefixChunker.name,)
"""Built only when named (``lex ingest --chunk-set``), for experiments."""


def chunker(name: str, tokenizer: Tokenizer) -> Chunker:
    match name:
        case StructuralChunker.name:
            return StructuralChunker(tokenizer)
        case FixedChunker.name:
            return FixedChunker(tokenizer)
        case NoPrefixChunker.name:
            return NoPrefixChunker(tokenizer)
    known = ", ".join((*CHUNK_SETS, *EXPERIMENT_CHUNK_SETS))
    raise KeyError(f"unknown chunk set {name!r}; known: {known}")
