"""Small Formex packages for fetch and CLI tests."""

import io
import zipfile
from datetime import date

from pydantic import HttpUrl

from lex.ingest.sources import Source

ACT_XML = (
    b"<ACT><PREAMBLE><GR.CONSID><CONSID><NP><NO.P>(1)</NO.P><TXT>A recital.</TXT></NP></CONSID>"
    b"</GR.CONSID></PREAMBLE><ENACTING.TERMS><ARTICLE><TI.ART>Article 1</TI.ART>"
    b"<STI.ART>Subject matter</STI.ART><ALINEA>This Regulation lays down rules.</ALINEA>"
    b"</ARTICLE></ENACTING.TERMS></ACT>"
)


def zip_of(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def source(slug: str = "reg", celex: str = "32024R0001") -> Source:
    return Source(
        slug=slug,
        kind="regulation",
        regulation="gdpr",
        format="formex",
        celex=celex,
        title="A regulation",
        short_title="Reg",
        version_date=date(2024, 1, 1),
        official_url=HttpUrl(f"https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}"),
    )
