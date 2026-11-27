from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from lex.ingest.sources import load_sources, select_sources

VALID = """
sources:
  - slug: reg
    kind: regulation
    regulation: gdpr
    format: formex
    celex: "32024R0001"
    title: A regulation
    short_title: Reg
    version_date: 2024-01-01
    official_url: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R0001
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_committed_source_list(data_dir: Path) -> None:
    sources = load_sources(data_dir / "sources.yaml")

    assert [s.slug for s in sources] == [
        "ai-act",
        "ai-act-recitals",
        "ai-omnibus-recitals",
        "gdpr",
        "gdpr-recitals",
        "edpb-opinion-28-2024",
        "edpb-guidelines-1-2024",
        "ec-guidelines-prohibited-practices",
        "ec-guidelines-ai-system-definition",
        "ec-guidelines-gpai-obligations",
    ]
    pdf = next(s for s in sources if s.format == "pdf")
    assert pdf.source_url == str(pdf.url)
    assert pdf.pdf_name == "edpb-opinion-28-2024.pdf"
    assert (
        sources[0].source_url == "https://publications.europa.eu/resource/celex/02024R1689-20260727"
    )


def test_select_keeps_the_requested_order_and_rejects_unknown_slugs(data_dir: Path) -> None:
    sources = load_sources(data_dir / "sources.yaml")

    assert [s.slug for s in select_sources(sources, ["gdpr", "ai-act"])] == ["gdpr", "ai-act"]
    assert select_sources(sources, []) == sources
    with pytest.raises(KeyError, match="unknown source"):
        select_sources(sources, ["gdpr", "ccpa"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t + t.split("sources:")[1], "duplicate slugs: reg"),
        (lambda t: t.replace('"32024R0001"', '"2024/1"'), "celex"),
        (lambda t: t.replace("slug: reg", "slug: Reg One"), "slug"),
        (lambda t: t.replace("format: formex", "format: pdf"), "format"),
        (lambda t: t + "    surprise: true\n", "surprise"),
    ],
)
def test_invalid_source_lists_are_rejected(
    tmp_path: Path, change: Callable[[str], str], message: str
) -> None:
    path = write(tmp_path, change(VALID))

    with pytest.raises(ValidationError, match=message):
        load_sources(path)


PDF = """
sources:
  - slug: guide
    kind: guidance
    regulation: gdpr
    format: pdf
    url: https://www.edpb.europa.eu/guide.pdf
    title: A guide
    short_title: Guide
    version_date: 2024-01-01
    official_url: https://www.edpb.europa.eu/guide
    layout: {pages: "1-3", paragraphs: dot, paragraph_count: 10}
"""


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.replace("format: pdf", "format: formex"),
        lambda t: t.replace("kind: guidance", "kind: regulation"),
        lambda t: t.replace("    url: https://www.edpb.europa.eu/guide.pdf\n", ""),
        lambda t: t.replace("    layout:", "    celex: '32024R0001'\n    layout:"),
    ],
)
def test_pdf_and_formex_fields_cannot_be_mixed(
    tmp_path: Path, change: Callable[[str], str]
) -> None:
    load_sources(write(tmp_path, PDF))  # valid as written

    with pytest.raises(ValidationError, match="source needs"):
        load_sources(write(tmp_path, change(PDF)))
