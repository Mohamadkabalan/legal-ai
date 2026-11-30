"""The streamed citation filter, the sentinel check, sentences and coverage."""

from hypothesis import given
from hypothesis import strategies as st

from lex.generation.citations import (
    CitationFilter,
    coverage,
    sentences,
    sentinel_reason,
    sentinel_state,
)

HANDLES = ("S1", "S2", "S3")


def run(chunks: list[str], handles: tuple[str, ...] = HANDLES) -> tuple[list[str], CitationFilter]:
    citations = CitationFilter(handles)
    out = [citations.feed(chunk) for chunk in chunks]
    out.append(citations.flush())
    return out, citations


def test_valid_markers_pass_and_invalid_ones_are_dropped_and_counted() -> None:
    _, citations = run(["Erasure applies [S1]. Exceptions exist [S9][S2]. See [S4]."])

    assert citations.text == "Erasure applies [S1]. Exceptions exist [S2]. See ."
    assert citations.cited == ["S1", "S2"]
    assert citations.violations == 2


def test_a_marker_split_across_deltas_is_held_until_it_closes() -> None:
    out, citations = run(["Erasure applies [", "S", "1", "]. Next"])

    assert out == ["Erasure applies ", "", "", "[S1]. Next", ""]
    assert citations.cited == ["S1"]


def test_text_that_only_looks_like_a_marker_is_released_once_it_stops_matching() -> None:
    out, citations = run(["See [", "Se", "ction 2]."])

    assert out == ["See ", "[Se", "ction 2].", ""]
    assert citations.text == "See [Section 2]."
    assert citations.violations == 0


def test_comma_lists_are_normalised_and_filtered() -> None:
    _, citations = run(["Both apply [S1, S7 , S3]."])

    assert citations.text == "Both apply [S1][S3]."
    assert citations.violations == 1


def test_an_unclosed_marker_is_released_at_the_end_and_counts_as_nothing() -> None:
    out, citations = run(["The end [S1"])

    assert out == ["The end ", "[S1"]
    assert citations.cited == []


def test_a_long_bracketed_run_is_not_held_forever() -> None:
    out, _ = run(["[S1, S2, S3, S1, S2, S3, S1, S2, S3, S1, S2, S3,", " S1]"])

    assert out[0].startswith("[S1, S2")


@given(st.lists(st.integers(min_value=0, max_value=80), max_size=6))
def test_any_split_of_the_stream_gives_the_same_validated_text(cuts: list[int]) -> None:
    text = "Under Art. 17(3) [S1][S8] the right [S2, S3] does not apply [see S2] [S"
    points = sorted({min(c, len(text)) for c in cuts})
    chunks = [text[a:b] for a, b in zip([0, *points], [*points, len(text)], strict=True)]

    _, whole = run([text])
    out, split = run(chunks)

    assert "".join(out) == whole.text == split.text
    assert split.cited == whole.cited == ["S1", "S2", "S3"]
    assert split.violations == whole.violations == 1


def test_sentinel_state_decides_as_soon_as_it_can() -> None:
    assert sentinel_state("") == "undecided"
    assert sentinel_state("  INSUFFICIENT_SOU") == "undecided"
    assert sentinel_state("**INSUFFICIENT_SOURCES:** nothing on taxes") == "refusal"
    assert sentinel_state("INSURANCE") == "answer"
    assert sentinel_state("Yes. [S1]") == "answer"
    assert sentinel_reason("**INSUFFICIENT_SOURCES:** Nothing on tax law.") == "Nothing on tax law."


def test_sentences_keep_markers_after_the_full_stop_with_their_sentence() -> None:
    text = (
        "Erasure applies. [S1] Exceptions exist [S2][S3].\n- Legal claims [S2]\n\nNo source here."
    )

    assert [(s.text, s.handles) for s in sentences(text)] == [
        ("Erasure applies. [S1]", ("S1",)),
        ("Exceptions exist [S2][S3].", ("S2", "S3")),
        ("- Legal claims [S2]", ("S2",)),
        ("No source here.", ()),
    ]


def test_coverage_counts_sentences_of_four_words_or_more() -> None:
    text = "**Short answer**\nThe right to erasure applies [S1]. It has several exceptions too."

    assert coverage(text) == 0.5
    assert coverage("Yes.") is None
