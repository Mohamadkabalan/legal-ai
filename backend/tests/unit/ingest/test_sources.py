from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from lex.ingest.sources import load_sources, select_sources

VALID = """
sources:
  - slug: reg
    kind: regulation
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
    ]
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
