"""The structural chunker (``structural-v1``): chunks follow the document's own units.

1. Each numbered paragraph is chunked on its own (in an act or a guidance document); so
   is each recital, and the body of each article without numbered paragraphs and of
   each annex. Text of a guidance section outside its paragraphs is chunked by sentence.
2. A unit that does not fit in ``max_tokens`` is split at its child units (points or
   subparagraphs). Its lead-in sentence ("The following AI practices shall be
   prohibited:") stays in the text of the first part and goes into the context prefix of
   the others. A part with no children is split between sentences; only a sentence too
   long for the embedding model itself is split between words.
3. Neighbouring pieces shorter than ``min_tokens`` in the same article, recital or annex
   are merged, as long as only whitespace separates them.

Titles and headings are left out of the chunk text; they go into the context prefix,
e.g. ``GDPR > Chapter III Rights of the data subject > Art. 17 Right to erasure > para. 3``.
"""

import re
from dataclasses import dataclass

import structlog

from lex.embeddings.base import Tokenizer
from lex.ingest.chunking.base import CONTENT_KINDS, ChunkDraft, UnitIndex, embedding_input
from lex.ingest.chunking.sentences import sentence_spans
from lex.ingest.document import ParsedDocument, Unit

logger = structlog.get_logger(__name__)

NAME = "structural-v1"


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    anchor: Unit
    """The unit the piece was cut from; it names and locates the chunk."""
    leads: tuple[str, ...]
    """Lead-in sentences of enclosing units whose text is not in the piece."""


class StructuralChunker:
    name = NAME

    def __init__(
        self, tokenizer: Tokenizer, *, max_tokens: int = 400, min_tokens: int = 40
    ) -> None:
        if max_tokens > tokenizer.capacity:
            raise ValueError(f"max_tokens {max_tokens} exceeds the model's {tokenizer.capacity}")
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens

    def chunk(self, doc: ParsedDocument) -> list[ChunkDraft]:
        run = _Run(doc, self)
        pieces = [piece for root in run.index.roots() for piece in run.content(root)]
        return run.drafts(run.merge_short(pieces))


class _Run:
    """The state of chunking one document."""

    def __init__(self, doc: ParsedDocument, chunker: StructuralChunker) -> None:
        self.doc = doc
        self.text = doc.text
        self.index = UnitIndex(doc)
        self.tokenizer = chunker.tokenizer
        self.max_tokens = chunker.max_tokens
        self.min_tokens = chunker.min_tokens
        self._headers: dict[str, str] = {}

    # --- Splitting ----------------------------------------------------------------

    def content(self, unit: Unit) -> list[_Piece]:
        children = self.index.children(unit)
        if unit.kind in ("chapter", "section"):
            return [piece for child in children for piece in self.content(child)]
        if unit.kind == "guidance_section":
            # Text outside numbered paragraphs (an executive summary, an introduction) is
            # chunked between sentences; paragraphs and subsections on their own.
            pieces: list[_Piece] = []
            position = unit.body_start
            for child in children:
                pieces += self.sentences(unit, (), *self.trim(position, child.char_start))
                pieces += self.content(child)
                position = child.char_end
            return pieces + self.sentences(unit, (), *self.trim(position, unit.char_end))
        if unit.kind == "article" and any(child.kind == "paragraph" for child in children):
            return [piece for child in children for piece in self.split(child, ())]
        return self.split(unit, ())

    def split(self, unit: Unit, leads: tuple[str, ...], reserve: int = 0) -> list[_Piece]:
        """Cut a unit's body into pieces that fit.

        ``reserve`` tokens are kept free in the first piece, for a number the caller puts
        in front of it.
        """
        start, end = self.trim(unit.body_start, unit.char_end)
        if start >= end:
            return []
        if self.fits(unit, leads, start, end, reserve):
            return [_Piece(start, end, unit, leads)]
        children = self.index.children(unit)
        if not children:
            return self.sentences(unit, leads, start, end, reserve)

        pieces: list[_Piece] = []
        lead_start, lead_end = self.trim(start, children[0].char_start)
        lead = self.text[lead_start:lead_end]
        # Before its first subparagraph, a paragraph has only its number ("1.").
        is_number = bool(lead) and lead.rstrip(".") == unit.label
        child_leads = (*leads, lead) if lead and not is_number else leads
        first_reserve = reserve + (self.tokenizer.count(lead) if is_number else 0)
        for i, child in enumerate(children):
            if i:
                gap = self.trim(children[i - 1].char_end, child.char_start)
                pieces += self.sentences(unit, leads, *gap)
            parts = self.split(child, child_leads, first_reserve if i == 0 else 0)
            if i == 0 and lead:
                # The lead-in opens the first part's text rather than its prefix.
                joined = _Piece(lead_start, parts[0].end, unit, leads) if parts else None
                fits = joined and self.fits(unit, leads, joined.start, joined.end, reserve)
                if joined and (fits or is_number):  # a number always stays with its text
                    parts[0] = joined
                else:
                    pieces += self.sentences(unit, leads, lead_start, lead_end, reserve)
            pieces += parts
        pieces += self.sentences(unit, leads, *self.trim(children[-1].char_end, end))
        return pieces

    def sentences(
        self, unit: Unit, leads: tuple[str, ...], start: int, end: int, reserve: int = 0
    ) -> list[_Piece]:
        """Pack whole sentences into pieces that fit.

        A sentence too long for ``max_tokens`` alone is kept whole, unless it is too long
        for the model itself; then it is split between words rather than truncated.
        """
        pieces: list[_Piece] = []
        current: tuple[int, int] | None = None
        for sentence_start, sentence_end in sentence_spans(self.text, start, end):
            room = reserve if not pieces else 0
            if current and self.fits(unit, leads, current[0], sentence_end, room):
                current = (current[0], sentence_end)
                continue
            if current:
                pieces += self.whole_or_words(unit, leads, *current, room)
            current = (sentence_start, sentence_end)
        if current:
            pieces += self.whole_or_words(unit, leads, *current, reserve if not pieces else 0)
        return pieces

    def whole_or_words(
        self, unit: Unit, leads: tuple[str, ...], start: int, end: int, reserve: int
    ) -> list[_Piece]:
        if self.fits(unit, leads, start, end, reserve, limit=self.tokenizer.capacity):
            return [_Piece(start, end, unit, leads)]
        logger.info("chunk.split_between_words", ref=unit.ref, start=start)
        pieces: list[_Piece] = []
        current: tuple[int, int] | None = None
        for word in re.finditer(r"\S+", self.text[start:end]):
            word_start, word_end = start + word.start(), start + word.end()
            room = reserve if not pieces else 0
            if current and self.fits(unit, leads, current[0], word_end, room):
                current = (current[0], word_end)
                continue
            if current:
                pieces.append(_Piece(*current, unit, leads))
            current = (word_start, word_end)
        if current:
            pieces.append(_Piece(*current, unit, leads))
        return pieces

    # --- Merging short pieces -------------------------------------------------------

    def merge_short(self, pieces: list[_Piece]) -> list[_Piece]:
        merged: list[_Piece] = []
        for piece in pieces:
            previous = merged[-1] if merged else None
            if previous and self.short(previous) and self.short(piece):
                candidate = self.join(previous, piece)
                if candidate and self.fits(
                    candidate.anchor, candidate.leads, candidate.start, candidate.end
                ):
                    merged[-1] = candidate
                    continue
            merged.append(piece)
        return merged

    def short(self, piece: _Piece) -> bool:
        return self.tokenizer.count(self.text[piece.start : piece.end]) < self.min_tokens

    def join(self, first: _Piece, second: _Piece) -> _Piece | None:
        """Join neighbouring pieces of one article, recital or annex.

        Only pieces with nothing but whitespace between them are joined.
        """
        if self.text[first.end : second.start].strip():
            return None
        chain_a, chain_b = self.index.ancestry(first.anchor), self.index.ancestry(second.anchor)
        common = [a for a, b in zip(chain_a, chain_b, strict=False) if a.ref == b.ref]
        if not any(unit.kind in CONTENT_KINDS for unit in common):
            return None
        leads = tuple(a for a, b in zip(first.leads, second.leads, strict=False) if a == b)
        return _Piece(first.start, second.end, common[-1], leads)

    # --- Output ---------------------------------------------------------------------

    def drafts(self, pieces: list[_Piece]) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        seen: dict[str, int] = {}
        for piece in pieces:
            unit = piece.anchor
            prefix = self.prefix(unit, piece.leads)
            text = self.text[piece.start : piece.end]
            n = seen[unit.ref] = seen.get(unit.ref, -1) + 1
            draft = ChunkDraft(
                key=f"{NAME}:{unit.ref}#{n}",
                chunk_set=NAME,
                primary_ref=unit.ref,
                refs=self.index.covered_refs(piece.start, piece.end),
                unit_kind=self.index.content_kind(unit),
                article_no=unit.article_no,
                path=unit.path,
                citation_label=unit.citation_label,
                char_start=piece.start,
                char_end=piece.end,
                text=text,
                context_prefix=prefix,
                token_count=self.tokenizer.count(embedding_input(prefix, text)),
            )
            if draft.token_count > self.max_tokens:
                logger.info("chunk.oversized_sentence", key=draft.key, tokens=draft.token_count)
            drafts.append(draft)
        return drafts

    def fits(
        self,
        unit: Unit,
        leads: tuple[str, ...],
        start: int,
        end: int,
        reserve: int = 0,
        *,
        limit: int | None = None,
    ) -> bool:
        text = embedding_input(self.prefix(unit, leads), self.text[start:end])
        return self.tokenizer.count(text) + reserve <= (limit or self.max_tokens)

    def prefix(self, unit: Unit, leads: tuple[str, ...]) -> str:
        return "\n".join([self.header(unit), *leads])

    def header(self, unit: Unit) -> str:
        """E.g. ``GDPR > Chapter III Rights of the data subject > Art. 17 Right to erasure``."""
        if unit.ref not in self._headers:
            steps = [unit.path.split(" > ")[0]]
            for part in self.index.ancestry(unit):
                step = part.path.rsplit(" > ", 1)[-1]
                steps.append(f"{step} {part.heading}" if part.heading else step)
            self._headers[unit.ref] = " > ".join(steps)
        return self._headers[unit.ref]

    def trim(self, start: int, end: int) -> tuple[int, int]:
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        return start, end
