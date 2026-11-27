"""The fixed-size chunker (``fixed-500-v1``): the baseline that ignores structure.

Windows of ``window`` model tokens with ``overlap`` tokens shared between neighbours,
widened to whole words. With the model's special tokens a window fills about 512 tokens,
the input limit of the BGE models. Windows cut across sentences, paragraphs and
articles, and have no context prefix; that is what experiment (a) compares against.
"""

from lex.embeddings.base import Tokenizer
from lex.ingest.chunking.base import CONTENT_VALUES, ChunkDraft, UnitIndex
from lex.ingest.document import ParsedDocument

NAME = "fixed-500-v1"


class FixedChunker:
    name = NAME

    def __init__(self, tokenizer: Tokenizer, *, window: int = 500, overlap: int = 64) -> None:
        if not 0 <= overlap < window <= tokenizer.capacity:
            raise ValueError(f"need 0 <= overlap < window <= {tokenizer.capacity}")
        self.tokenizer = tokenizer
        self.window = window
        self.overlap = overlap

    def chunk(self, doc: ParsedDocument) -> list[ChunkDraft]:
        text = doc.text
        index = UnitIndex(doc)
        tokens = self.tokenizer.spans(text)
        drafts: list[ChunkDraft] = []
        first = 0
        while first < len(tokens):
            last = min(first + self.window, len(tokens)) - 1
            start, end = _word_start(text, tokens[first][0]), _word_end(text, tokens[last][1])
            unit = index.deepest_containing(start, end) or index.deepest_containing(
                start, start + 1
            )
            refs = index.covered_refs(start, end)
            # A window can span several articles; its kind is that of the first it covers.
            kinds = (index.content_kind(index.by_ref[ref]) for ref in refs)
            drafts.append(
                ChunkDraft(
                    key=f"{NAME}:{doc.slug}#{len(drafts)}",
                    chunk_set=NAME,
                    primary_ref=unit.ref if unit else doc.slug,
                    refs=refs,
                    unit_kind=next((k for k in kinds if k in CONTENT_VALUES), "document"),
                    article_no=unit.article_no if unit else None,
                    path=unit.path if unit else doc.slug,
                    citation_label=unit.citation_label if unit else doc.slug,
                    char_start=start,
                    char_end=end,
                    text=text[start:end],
                    context_prefix="",
                    token_count=self.tokenizer.count(text[start:end]),
                )
            )
            if last == len(tokens) - 1:
                break
            # Overlap, but start strictly after this window: widening to whole words could
            # otherwise give the next window the same start.
            first = last + 1 - self.overlap
            while first <= last and _word_start(text, tokens[first][0]) <= start:
                first += 1
        return drafts


def _word_start(text: str, pos: int) -> int:
    while pos > 0 and not text[pos - 1].isspace():
        pos -= 1
    return pos


def _word_end(text: str, pos: int) -> int:
    while pos < len(text) and not text[pos].isspace():
        pos += 1
    return pos
