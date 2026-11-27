"""The committed snapshots parse into the documents we expect.

Golden files in ``tests/fixtures/golden/`` hold the unit tree and text of selected
articles and annexes. After an intended change, regenerate them with
``LEX_UPDATE_GOLDEN=1 uv run pytest tests/unit/ingest/test_corpus.py`` and review the diff.
"""

import os
import re
from collections import Counter
from pathlib import Path
from xml.etree.ElementTree import Element

import pytest
from defusedxml.ElementTree import fromstring

from lex.ingest.document import ParsedDocument
from lex.ingest.parsers.formex import parse_formex
from lex.ingest.snapshots import load_snapshot
from lex.ingest.sources import Source, load_sources, parse_source

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "golden"

# Expected counts. The GDPR and the OJ AI Act counts are those of the published acts.
# The consolidated AI Act adds what Regulation (EU) 2026/1744 inserts: Articles 4a, 60a
# and 75a to 75d, and Annex XIV. It deletes no article or annex.
EXPECTED_COUNTS: dict[str, dict[str, int]] = {
    "gdpr": {"chapter": 11, "section": 15, "article": 99},
    "gdpr-recitals": {"recital": 173},
    "ai-act": {"chapter": 13, "section": 16, "article": 119, "annex": 14},
    "ai-act-recitals": {"recital": 180},
    "ai-omnibus-recitals": {"recital": 47},
}
# Guidance: the last numbered paragraph of each PDF, counted by hand.
EXPECTED_COUNTS |= {
    "edpb-opinion-28-2024": {"guidance_paragraph": 136},
    "edpb-guidelines-1-2024": {"guidance_paragraph": 136},
    "ec-guidelines-prohibited-practices": {"guidance_paragraph": 433},
    "ec-guidelines-ai-system-definition": {"guidance_paragraph": 64},
    "ec-guidelines-gpai-obligations": {"guidance_paragraph": 141},
}
FORMEX_SLUGS = ["ai-act", "ai-act-recitals", "ai-omnibus-recitals", "gdpr", "gdpr-recitals"]
INSERTED_BY_OMNIBUS = {"4a", "60a", "75a", "75b", "75c", "75d"}

GOLDEN_REFS = [
    "ai-act/art-3",
    "ai-act/art-5",
    "ai-act/art-6",
    "ai-act/art-50",
    "ai-act/annex-iii",
    "gdpr/art-4",
    "gdpr/art-6",
    "gdpr/art-17",
    "gdpr/art-22",
    "edpb-opinion-28-2024/sec-1.1",
    "ec-guidelines-ai-system-definition/sec-ii.1",
    "ec-guidelines-gpai-obligations/para-5",
]


@pytest.fixture(scope="session")
def sources(data_dir: Path) -> dict[str, Source]:
    return {source.slug: source for source in load_sources(data_dir / "sources.yaml")}


@pytest.fixture(scope="session")
def snapshots(data_dir: Path, sources: dict[str, Source]) -> dict[str, dict[str, bytes]]:
    return {slug: load_snapshot(data_dir / "snapshots", slug) for slug in sources}


@pytest.fixture(scope="session")
def corpus(
    sources: dict[str, Source], snapshots: dict[str, dict[str, bytes]]
) -> dict[str, ParsedDocument]:
    return {slug: parse_source(source, snapshots[slug]) for slug, source in sources.items()}


@pytest.fixture(scope="session")
def ai_act_as_published(snapshots: dict[str, dict[str, bytes]]) -> ParsedDocument:
    """The AI Act as published in the OJ, before Regulation (EU) 2026/1744 amended it."""
    return parse_formex(
        snapshots["ai-act-recitals"], slug="ai-act-oj", short_title="AI Act", part="regulation"
    )


def counts(doc: ParsedDocument) -> Counter[str]:
    return Counter(unit.kind for unit in doc.units)


@pytest.mark.parametrize("slug", sorted(EXPECTED_COUNTS))
def test_unit_counts(corpus: dict[str, ParsedDocument], slug: str) -> None:
    found = counts(corpus[slug])

    assert {kind: found[kind] for kind in EXPECTED_COUNTS[slug]} == EXPECTED_COUNTS[slug]


def test_ai_act_as_published_has_113_articles_and_13_annexes(
    ai_act_as_published: ParsedDocument,
) -> None:
    found = counts(ai_act_as_published)

    assert (found["article"], found["annex"]) == (113, 13)


def test_consolidated_ai_act_adds_exactly_what_the_omnibus_inserts(
    corpus: dict[str, ParsedDocument], ai_act_as_published: ParsedDocument
) -> None:
    def articles(doc: ParsedDocument) -> set[str]:
        return {u.label.removeprefix("Article ") for u in doc.units if u.kind == "article"}

    def annexes(doc: ParsedDocument) -> list[str]:
        return [u.label for u in doc.units if u.kind == "annex"]

    consolidated = corpus["ai-act"]
    assert articles(consolidated) - articles(ai_act_as_published) == INSERTED_BY_OMNIBUS
    assert articles(ai_act_as_published) <= articles(consolidated)
    assert annexes(consolidated) == [*annexes(ai_act_as_published), "Annex XIV"]


@pytest.mark.parametrize("slug", FORMEX_SLUGS)
def test_numbering_is_consecutive(corpus: dict[str, ParsedDocument], slug: str) -> None:
    doc = corpus[slug]
    kind = "recital" if slug.endswith("recitals") else "article"
    numbers = [
        int(re.sub(r"\D", "", u.label))
        for u in doc.units
        if u.kind == kind and not u.article_suffix
    ]

    assert numbers == list(range(1, len(numbers) + 1))


def _source_text(elem: Element) -> str:
    pieces = [elem.text or ""]
    for child in elem:
        if child.tag not in ("NOTE", "BIB.INSTANCE", "GR.CONSID.INIT"):
            pieces.append(_source_text(child))
        pieces.append(child.tail or "")
    return "".join(pieces)


def _alphanumerics(text: str) -> str:
    return re.sub(r"[\W_]", "", text)


@pytest.mark.parametrize("slug", FORMEX_SLUGS)
def test_no_text_is_lost_or_duplicated(
    sources: dict[str, Source], snapshots: dict[str, dict[str, bytes]], slug: str
) -> None:
    source = sources[slug]
    assert source.kind != "guidance"  # this check is for Formex sources
    files = snapshots[slug]
    roots = [fromstring(data) for _, data in sorted(files.items())]
    act = next(root for root in roots if root.tag in ("ACT", "CONS.ACT"))
    if source.kind == "recitals":
        parts = [act.find("PREAMBLE/GR.CONSID")]
    else:
        parts = [act.find(".//ENACTING.TERMS"), *act.iter("CONS.ANNEX")]
        parts += [root for root in roots if root.tag == "ANNEX"]
    expected = "".join(_source_text(part) for part in parts if part is not None)

    # Parse without corrections: they change the text on purpose.
    doc = parse_formex(files, slug=slug, short_title=source.short_title, part=source.kind)

    assert _alphanumerics(doc.text) == _alphanumerics(expected)


def test_gdpr_recital_71_carries_the_2018_corrigendum(corpus: dict[str, ParsedDocument]) -> None:
    recital = corpus["gdpr-recitals"].unit("gdpr-recitals/rec-71").text

    assert "rights of the data subject, and prevent, inter alia, discriminatory effects" in recital
    assert "or processing that results in measures having such an effect." in recital
    assert "that prevents" not in recital


def test_refs_are_unique_across_the_corpus(corpus: dict[str, ParsedDocument]) -> None:
    refs = [unit.ref for doc in corpus.values() for unit in doc.units]

    assert len(refs) == len(set(refs))


@pytest.mark.parametrize("ref", GOLDEN_REFS)
def test_golden_files(corpus: dict[str, ParsedDocument], ref: str) -> None:
    doc = corpus[ref.split("/")[0]]
    actual = f"{doc.outline(ref)}\n\n{doc.unit(ref).text}\n"
    path = GOLDEN_DIR / f"{ref.replace('/', '_')}.txt"

    if os.environ.get("LEX_UPDATE_GOLDEN") == "1":
        path.write_text(actual, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == actual
