"""Chunk sets: the ways a document is cut into retrievable chunks.

Several chunk sets coexist in the database, so experiments can compare them on the same
corpus. A chunk set's name carries a version; change the name when its output changes.
"""

from typing import Protocol

from lex.embeddings.base import Tokenizer
from lex.ingest.chunking.base import ChunkDraft
from lex.ingest.chunking.fixed import FixedChunker
from lex.ingest.chunking.structural import StructuralChunker
from lex.ingest.document import ParsedDocument


class Chunker(Protocol):
    name: str

    def chunk(self, doc: ParsedDocument) -> list[ChunkDraft]: ...


CHUNK_SETS = (StructuralChunker.name, FixedChunker.name)


def chunker(name: str, tokenizer: Tokenizer) -> Chunker:
    match name:
        case StructuralChunker.name:
            return StructuralChunker(tokenizer)
        case FixedChunker.name:
            return FixedChunker(tokenizer)
    raise KeyError(f"unknown chunk set {name!r}; known: {', '.join(CHUNK_SETS)}")
