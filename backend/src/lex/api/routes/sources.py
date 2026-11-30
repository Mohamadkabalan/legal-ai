"""``GET /sources/{chunk_id}`` and ``GET /corpus``: the text behind a citation, and the
documents Lex answers from (PLAN.md, section 7).

A source is shown in its context: the smallest article, recital, annex part or guidance
unit that contains the whole chunk, with the chunk's span as a highlight relative to that
text. A fixed-size chunk that crosses unit boundaries is shown on its own.
"""

import uuid
from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text

from lex.api.deps import api_error, get_services, rate_limited
from lex.api.services import Services

router = APIRouter(tags=["sources"])

DISPLAY_KINDS = (
    "article",
    "recital",
    "annex",
    "annex_part",
    "guidance_paragraph",
    "guidance_section",
)

_CHUNK = """
    SELECT c.id, c.chunk_set, c.document_id, c.citation_label, c.path, c.unit_kind,
           c.char_start, c.char_end, d.slug, d.title, d.short_title, d.version_date,
           d.official_url, d.source_format
    FROM chunks AS c JOIN documents AS d ON d.id = c.document_id
    WHERE c.id = :id
"""

_DISPLAY_UNIT = """
    SELECT u.ref, u.kind, u.label, u.heading, u.citation_label, u.article_no,
           u.article_suffix, u.page, u.char_start, u.char_end,
           substr(d.text, u.char_start + 1, u.char_end - u.char_start) AS text
    FROM source_units AS u JOIN documents AS d ON d.id = u.document_id
    WHERE u.document_id = :document_id AND u.kind = ANY(:kinds)
      AND u.char_start <= :start AND u.char_end >= :end
    ORDER BY u.char_end - u.char_start, u.ordinal
    LIMIT 1
"""

_CHUNK_TEXT = """
    SELECT substr(d.text, :start + 1, :end - :start) FROM documents AS d WHERE d.id = :document_id
"""

_NEIGHBOUR = """
    SELECT id AS chunk_id, citation_label FROM chunks
    WHERE document_id = :document_id AND chunk_set = :chunk_set AND char_start {op} :start
    ORDER BY char_start {order}, id
    LIMIT 1
"""


class Highlight(BaseModel):
    start: int
    end: int
    """Offsets into ``text``: ``text[start:end]`` is the chunk's exact text."""


class Neighbour(BaseModel):
    chunk_id: uuid.UUID
    citation_label: str


class DocumentInfo(BaseModel):
    slug: str
    title: str
    short_title: str
    version_date: date
    official_url: str


class SourceView(BaseModel):
    chunk_id: uuid.UUID
    chunk_set: str
    citation_label: str
    path: str
    kind: str
    document: DocumentInfo
    unit_ref: str | None
    """The unit shown, or ``None`` when the chunk is shown on its own."""
    unit_label: str
    heading: str | None
    text: str
    highlights: list[Highlight]
    official_url: str
    """The document's official page, with an anchor to the unit where one is known."""
    page: int | None
    previous: Neighbour | None
    next: Neighbour | None


@router.get("/sources/{chunk_id}", dependencies=[Depends(rate_limited("sources"))])
async def source(
    chunk_id: uuid.UUID, services: Annotated[Services, Depends(get_services)]
) -> SourceView:
    """A cited chunk in its context, with the cited span to highlight."""
    async with services.engine.connect() as conn:
        chunk = (await conn.execute(text(_CHUNK), {"id": chunk_id})).one_or_none()
        if chunk is None:
            raise api_error(404, "not_found", "No source has this ID.")
        params = {
            "document_id": chunk.document_id,
            "start": chunk.char_start,
            "end": chunk.char_end,
            "chunk_set": chunk.chunk_set,
        }
        unit = (
            await conn.execute(text(_DISPLAY_UNIT), {**params, "kinds": list(DISPLAY_KINDS)})
        ).one_or_none()
        neighbours = [
            (await conn.execute(text(_NEIGHBOUR.format(op=op, order=order)), params)).one_or_none()
            for op, order in (("<", "DESC"), (">", "ASC"))
        ]
        if unit is None:
            shown = await conn.scalar(text(_CHUNK_TEXT), params)
            offset = chunk.char_start
        else:
            shown, offset = unit.text, unit.char_start
    previous, following = (
        Neighbour(chunk_id=n.chunk_id, citation_label=n.citation_label) if n else None
        for n in neighbours
    )
    return SourceView(
        chunk_id=chunk.id,
        chunk_set=chunk.chunk_set,
        citation_label=chunk.citation_label,
        path=chunk.path,
        kind=chunk.unit_kind,
        document=DocumentInfo(
            slug=chunk.slug,
            title=chunk.title,
            short_title=chunk.short_title,
            version_date=chunk.version_date,
            official_url=chunk.official_url,
        ),
        unit_ref=unit.ref if unit else None,
        unit_label=unit.citation_label if unit else chunk.citation_label,
        heading=unit.heading if unit else None,
        text=shown,
        highlights=[Highlight(start=chunk.char_start - offset, end=chunk.char_end - offset)],
        official_url=chunk.official_url + (_anchor(unit) if unit else ""),
        page=unit.page if unit else None,
        previous=previous,
        next=following,
    )


def _anchor(unit: Any) -> str:
    """An anchor into the official page: EUR-Lex's ``#art_17``, ``#rct_71``, ``#anx_III``
    for the acts, and ``#page=N`` (understood by browsers' PDF viewers) for guidance."""
    if unit.kind == "article" and unit.article_no is not None:
        return f"#art_{unit.article_no}{unit.article_suffix or ''}"
    if unit.kind == "recital":
        return f"#rct_{unit.label.split()[-1]}"
    if unit.kind in ("annex", "annex_part"):
        return f"#anx_{unit.ref.split('/')[1].removeprefix('annex-').upper()}"
    if unit.page is not None:
        return f"#page={unit.page}"
    return ""


class CorpusDocument(BaseModel):
    slug: str
    title: str
    short_title: str
    kind: str
    regulation: str | None
    version_date: date
    official_url: str


class CorpusResponse(BaseModel):
    documents: list[CorpusDocument]


@router.get("/corpus", dependencies=[Depends(rate_limited("corpus"))])
async def corpus(services: Annotated[Services, Depends(get_services)]) -> CorpusResponse:
    """The documents Lex answers from, with the date of each version."""
    async with services.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT slug, title, short_title, kind, regulation, version_date, official_url"
                " FROM documents ORDER BY regulation, kind, slug"
            )
        )
        return CorpusResponse(documents=[CorpusDocument(**row._asdict()) for row in rows])
