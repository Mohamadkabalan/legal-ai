"""Property tests: chunker invariants (PLAN.md, section 5.3) hold on random Formex acts.

Small token budgets force every splitting path: at points, at subparagraphs, between
sentences, and the merging of short pieces.
"""

from itertools import pairwise

from hypothesis import given, settings
from hypothesis import strategies as st

from lex.embeddings.fake import WordTokenizer
from lex.ingest.chunking.base import ChunkDraft
from lex.ingest.chunking.fixed import FixedChunker
from lex.ingest.chunking.sentences import sentence_spans
from lex.ingest.chunking.structural import StructuralChunker
from lex.ingest.document import ParsedDocument
from lex.ingest.parsers.formex import parse_formex
from tests.unit.ingest.strategies import Expected, acts

TOKENIZER = WordTokenizer(capacity=120)


def parse(act: tuple[bytes, Expected]) -> ParsedDocument:
    return parse_formex({"act.xml": act[0]}, slug="reg", short_title="Reg", part="regulation")


def check_text_and_keys(doc: ParsedDocument, chunks: list[ChunkDraft]) -> None:
    assert len({chunk.key for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.text == doc.text[chunk.char_start : chunk.char_end]
        assert chunk.text
        assert chunk.text == chunk.text.strip()


@settings(max_examples=60, deadline=None)
@given(acts(), st.integers(24, 120), st.integers(0, 12))
def test_structural_chunks(act: tuple[bytes, Expected], max_tokens: int, min_tokens: int) -> None:
    doc = parse(act)
    chunker = StructuralChunker(TOKENIZER, max_tokens=max_tokens, min_tokens=min_tokens)

    chunks = chunker.chunk(doc)

    check_text_and_keys(doc, chunks)
    # In order, without overlaps.
    for before, after in pairwise(chunks):
        assert before.char_end <= after.char_start
    # Every boundary is a unit or sentence boundary, or lies inside a sentence too long for
    # the model, which is split between words.
    boundaries = {pos for u in doc.units for pos in (u.char_start, u.body_start, u.char_end)}
    sentences = sentence_spans(doc.text)
    boundaries |= {pos for span in sentences for pos in span}
    for chunk in chunks:
        for pos in (chunk.char_start, chunk.char_end):
            if pos not in boundaries:
                [(start, end)] = [(s, e) for s, e in sentences if s < pos < e]
                assert TOKENIZER.count(doc.text[start:end]) > TOKENIZER.capacity - 40
    # Every character is in a chunk, except titles (which go into context prefixes).
    titles = [(u.char_start, u.body_start) for u in doc.units]
    covered = [False] * len(doc.text)
    for chunk in chunks:
        covered[chunk.char_start : chunk.char_end] = [True] * (chunk.char_end - chunk.char_start)
    for pos, char in enumerate(doc.text):
        in_title = any(start <= pos < end for start, end in titles)
        assert covered[pos] or char.isspace() or in_title, (pos, doc.text[pos - 20 : pos + 20])
    # Within budget, unless the chunk is one sentence too long to split, and always within
    # what the model takes.
    for chunk in chunks:
        if chunk.token_count > max_tokens:
            assert len(sentence_spans(chunk.text)) == 1, chunk.key
        assert chunk.token_count <= TOKENIZER.capacity, chunk.key
        assert chunk.token_count == TOKENIZER.count(chunk.embedding_input)
        assert chunk.primary_ref in chunk.refs  # the unit a chunk is cut from contains it


@settings(max_examples=40, deadline=None)
@given(acts(), st.integers(8, 60), st.integers(0, 7))
def test_fixed_chunks(act: tuple[bytes, Expected], window: int, overlap: int) -> None:
    doc = parse(act)
    chunker = FixedChunker(WordTokenizer(capacity=window), window=window, overlap=overlap)

    chunks = chunker.chunk(doc)

    check_text_and_keys(doc, chunks)
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(doc.text)
    for before, after in pairwise(chunks):
        assert not doc.text[before.char_end : after.char_start].strip()  # no text skipped
        assert before.char_start < after.char_start
    # Widening a window to whole words adds at most the rest of its first and last word.
    longest_word = max(TOKENIZER.count(word) for word in doc.text.split())
    for chunk in chunks:
        assert chunk.context_prefix == ""
        assert chunk.token_count <= window + 2 * (longest_word - 1)
