"""Chunker behaviour on small hand-written documents (a word tokenizer counts tokens)."""

import pytest

from lex.embeddings.fake import WordTokenizer
from lex.ingest.chunking import CHUNK_SETS, EXPERIMENT_CHUNK_SETS, NoPrefixChunker, chunker
from lex.ingest.chunking.base import ChunkDraft, UnitIndex
from lex.ingest.chunking.fixed import FixedChunker
from lex.ingest.chunking.structural import StructuralChunker
from lex.ingest.document import ParsedDocument
from lex.ingest.parsers.formex import FormexPart, parse_formex
from lex.ingest.parsers.pdf import PdfLayout
from tests.unit.ingest.test_formex import alinea, article, chapter, items, parag
from tests.unit.ingest.test_pdf import build as build_pdf
from tests.unit.ingest.test_pdf import line as pdf_line

TOKENIZER = WordTokenizer(capacity=510)


def document(body: str, *, part: FormexPart = "regulation") -> ParsedDocument:
    wrapper = "PREAMBLE" if part == "recitals" else "ENACTING.TERMS"
    xml = f"<ACT><{wrapper}>{body}</{wrapper}></ACT>".encode()
    return parse_formex({"act.xml": xml}, slug="reg", short_title="Reg", part=part)


def structural(doc: ParsedDocument, max_tokens: int = 400, min_tokens: int = 0) -> list[ChunkDraft]:
    return StructuralChunker(TOKENIZER, max_tokens=max_tokens, min_tokens=min_tokens).chunk(doc)


def words(n: int, word: str = "word") -> str:
    return " ".join([word] * n)


def test_each_paragraph_is_a_chunk_with_headings_in_the_prefix() -> None:
    doc = document(
        chapter(
            "III",
            article(
                "17",
                parag("1", alinea("First rule.")) + parag("2", alinea("Second rule.")),
                heading="Right to erasure",
            ),
        )
    )

    chunks = structural(doc)

    assert [(c.key, c.text, c.citation_label) for c in chunks] == [
        ("structural-v1:reg/art-17/par-1#0", "1. First rule.", "Art. 17(1) Reg"),
        ("structural-v1:reg/art-17/par-2#0", "2. Second rule.", "Art. 17(2) Reg"),
    ]
    assert (
        chunks[0].context_prefix
        == "Reg > Chapter III Chapter heading > Art. 17 Right to erasure > para. 1"
    )
    assert chunks[0].embedding_input == f"{chunks[0].context_prefix}\n\n1. First rule."
    assert chunks[0].unit_kind == "article"
    assert chunks[0].article_no == 17


def test_a_long_paragraph_is_split_at_its_points_with_the_lead_in_as_context() -> None:
    points = items(
        ("(a)", words(30, "alpha")), ("(b)", words(30, "beta")), ("(c)", words(30, "gamma"))
    )
    doc = document(
        article("5", parag("1", alinea(f"<P>The following are prohibited:</P>{points}")))
    )

    chunks = structural(doc, max_tokens=60)

    assert [c.primary_ref for c in chunks] == [
        "reg/art-5/par-1",
        "reg/art-5/par-1/pt-b",
        "reg/art-5/par-1/pt-c",
    ]
    # The lead-in opens the first chunk and is context for the others.
    assert chunks[0].text.startswith("1. The following are prohibited:\n(a) alpha")
    assert chunks[1].text.startswith("(b) beta")
    assert chunks[1].context_prefix.endswith("> point (b)\n1. The following are prohibited:")
    assert all(c.token_count <= 60 for c in chunks)


def test_a_long_unit_without_children_is_split_between_sentences() -> None:
    sentence = f"{words(12).capitalize()}."
    doc = document(article("1", alinea(" ".join([sentence] * 5))))

    chunks = structural(doc, max_tokens=40)

    assert len(chunks) > 1
    assert all(c.text.endswith(".") and c.text.startswith("Word") for c in chunks)
    assert " ".join(c.text for c in chunks) == " ".join([sentence] * 5)


def test_a_sentence_too_long_to_fit_is_kept_whole() -> None:
    doc = document(article("1", alinea(f"{words(80).capitalize()}.")))

    [chunk] = structural(doc, max_tokens=40)

    assert chunk.token_count > 40
    assert chunk.text == f"{words(80).capitalize()}."


def test_a_sentence_too_long_for_the_model_is_split_between_words() -> None:
    doc = document(article("1", alinea(f"{words(300).capitalize()}.")))
    chunker = StructuralChunker(WordTokenizer(capacity=120), max_tokens=100)

    chunks = chunker.chunk(doc)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 100 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == f"{words(300).capitalize()}."


def test_short_neighbours_in_one_article_are_merged() -> None:
    doc = document(
        article("1", parag("1", alinea("Short one.")) + parag("2", alinea("Short two.")))
        + article("2", parag("1", alinea("Short three.")))
    )

    chunks = structural(doc, min_tokens=10)

    assert [(c.primary_ref, c.text, c.citation_label) for c in chunks] == [
        ("reg/art-1", "1. Short one.\n2. Short two.", "Art. 1 Reg"),
        ("reg/art-2/par-1", "1. Short three.", "Art. 2(1) Reg"),
    ]
    assert chunks[0].refs == ("reg/art-1", "reg/art-1/par-1", "reg/art-1/par-2")


def test_titles_are_never_part_of_the_chunk_text() -> None:
    doc = document(article("4", alinea("Providers shall take measures."), heading="AI literacy"))

    [chunk] = structural(doc)

    assert chunk.text == "Providers shall take measures."
    assert chunk.context_prefix == "Reg > Art. 4 AI literacy"


def test_recitals_are_chunked_one_by_one() -> None:
    consid = "<CONSID><NP><NO.P>({n})</NO.P><TXT>Recital text {n}.</TXT></NP></CONSID>"
    doc = document(
        f"<GR.CONSID>{consid.format(n=1)}{consid.format(n=2)}</GR.CONSID>", part="recitals"
    )

    chunks = structural(doc, min_tokens=40)

    assert [(c.text, c.unit_kind, c.citation_label) for c in chunks] == [
        ("(1) Recital text 1.", "recital", "Recital 1 Reg"),
        ("(2) Recital text 2.", "recital", "Recital 2 Reg"),
    ]


def test_max_tokens_must_fit_the_model() -> None:
    with pytest.raises(ValueError, match="exceeds the model"):
        StructuralChunker(WordTokenizer(capacity=100), max_tokens=400)


def test_fixed_windows_overlap_and_snap_to_whole_words() -> None:
    doc = document(article("1", alinea(words(25, "aa-bb"))))
    windows = FixedChunker(WordTokenizer(capacity=20), window=20, overlap=6).chunk(doc)

    assert [w.key for w in windows] == [f"fixed-500-v1:reg#{i}" for i in range(len(windows))]
    for window in windows:
        assert window.text == doc.text[window.char_start : window.char_end]
        assert window.text == window.text.strip()
        assert window.char_start == 0 or doc.text[window.char_start - 1].isspace()
    assert windows[0].char_start == 0
    assert windows[-1].char_end == len(doc.text)
    assert windows[1].char_start < windows[0].char_end  # they overlap


@pytest.mark.parametrize(("window", "overlap"), [(600, 64), (64, 64), (10, -1)])
def test_fixed_chunker_rejects_bad_sizes(window: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap < window"):
        FixedChunker(WordTokenizer(capacity=510), window=window, overlap=overlap)


def test_overlap_rule_for_refs() -> None:
    long_text = words(120)  # about 600 characters
    doc = document(article("1", parag("1", alinea(long_text)) + parag("2", alinea("Tiny."))))
    index = UnitIndex(doc)
    par_1, par_2 = doc.unit("reg/art-1/par-1"), doc.unit("reg/art-1/par-2")

    # Inside a unit: covered, however short.
    assert index.covered_refs(par_1.char_start + 5, par_1.char_start + 20) == (
        "reg/art-1",
        "reg/art-1/par-1",
    )
    # A few characters of spill-over into a long unit do not count; a whole short one does.
    spill = index.covered_refs(par_1.char_end - 10, par_2.char_end)
    assert "reg/art-1/par-1" not in spill
    assert "reg/art-1/par-2" in spill
    assert index.deepest_containing(par_2.char_start, par_2.char_end) == par_2


def test_chunk_sets_registry() -> None:
    assert [chunker(name, TOKENIZER).name for name in CHUNK_SETS] == list(CHUNK_SETS)
    with pytest.raises(KeyError, match="unknown chunk set"):
        chunker("semantic-v9", TOKENIZER)


def test_content_hash_covers_model_prefix_and_text() -> None:
    [chunk] = structural(document(article("1", alinea("Text."))))
    other_prefix = ChunkDraft(**{**chunk.__dict__, "context_prefix": "Other"})

    assert chunk.content_hash("model-a") != chunk.content_hash("model-b")
    assert chunk.content_hash("model-a") != other_prefix.content_hash("model-a")
    assert chunk.content_hash("model-a") == chunk.content_hash("model-a")


def test_guidance_paragraphs_and_text_outside_them_are_chunked() -> None:
    doc = build_pdf(
        [
            pdf_line("Executive summary", bold=True),
            pdf_line("The summary of the opinion."),
            pdf_line("1 Introduction", size=16, bold=True),
            pdf_line("1. The first paragraph.", x0=45),
            pdf_line("2. The second paragraph.", x0=45),
        ],
        PdfLayout(pages="1", paragraphs="dot", paragraph_count=2, headings=("Executive summary",)),
    )

    chunks = structural(doc)

    assert [(c.primary_ref, c.text, c.unit_kind) for c in chunks] == [
        ("doc/sec-executive-summary", "The summary of the opinion.", "guidance"),
        ("doc/para-1", "1. The first paragraph.", "guidance"),
        ("doc/para-2", "2. The second paragraph.", "guidance"),
    ]
    assert chunks[1].context_prefix == "Doc > Section 1 Introduction > 1"


def test_the_no_prefix_chunk_set_is_structural_without_prefixes() -> None:
    doc = document(
        chapter(
            "III",
            article("17", parag("1", alinea("First rule.")) + parag("2", alinea("Second rule."))),
        )
    )
    with_prefix = StructuralChunker(TOKENIZER).chunk(doc)

    drafts = chunker(NoPrefixChunker.name, TOKENIZER).chunk(doc)

    assert NoPrefixChunker.name in EXPERIMENT_CHUNK_SETS
    assert NoPrefixChunker.name not in CHUNK_SETS  # built only when asked for
    assert [d.key for d in drafts] == [
        d.key.replace("structural-v1:", "structural-noprefix-v1:") for d in with_prefix
    ]
    assert all(d.context_prefix == "" and d.chunk_set == NoPrefixChunker.name for d in drafts)
    assert [(d.char_start, d.char_end, d.refs) for d in drafts] == [
        (d.char_start, d.char_end, d.refs) for d in with_prefix
    ]
    assert [d.embedding_input for d in drafts] == [d.text for d in with_prefix]
    assert [d.token_count for d in drafts] == [TOKENIZER.count(d.text) for d in drafts]
