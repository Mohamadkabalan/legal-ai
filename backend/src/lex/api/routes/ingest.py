"""``POST /ingest`` and ``GET /ingest/{run_id}``: ingestion as a background job, for the
admin only (``LEX_ADMIN_TOKEN``)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from lex.api.deps import api_error, get_services, require_admin
from lex.api.services import Services
from lex.db.models import IngestionRun
from lex.ingest.pipeline import IngestBusyError

router = APIRouter(tags=["admin"], dependencies=[Depends(require_admin)])


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[str] = []
    """Source slugs; empty means all of them, and documents no longer listed are deleted."""
    chunk_sets: list[str] = []
    """Empty means every chunk set."""


class IngestStarted(BaseModel):
    run_id: uuid.UUID


class IngestRunView(BaseModel):
    run_id: uuid.UUID
    trigger: str
    chunk_sets: list[str]
    status: str
    started_at: datetime
    finished_at: datetime | None
    stats: dict[str, Any]
    error: str | None


@router.post("/ingest", status_code=202)
async def start_ingest(
    body: IngestRequest, services: Annotated[Services, Depends(get_services)]
) -> IngestStarted:
    """Start an ingestion run from the snapshots; poll ``GET /ingest/{run_id}``."""
    try:
        run_id = services.start_ingest(body.sources, body.chunk_sets or None)
    except IngestBusyError as error:
        raise api_error(409, "ingest_busy", str(error)) from error
    except KeyError as error:
        raise api_error(422, "unknown_source", str(error.args[0])) from error
    except RuntimeError as error:
        raise api_error(503, "not_ready", str(error)) from error
    return IngestStarted(run_id=run_id)


@router.get("/ingest/{run_id}")
async def ingest_run(
    run_id: uuid.UUID, services: Annotated[Services, Depends(get_services)]
) -> IngestRunView:
    """An ingestion run's status and, once it has finished, its statistics."""
    async with services.engine.connect() as conn:
        row = (
            await conn.execute(select(IngestionRun).where(IngestionRun.id == run_id))
        ).one_or_none()
    if row is None:
        raise api_error(404, "not_found", "No ingestion run has this ID (yet).")
    return IngestRunView(
        run_id=row.id,
        trigger=row.trigger,
        chunk_sets=row.chunk_sets,
        status=row.status,
        started_at=row.started_at,
        finished_at=row.finished_at,
        stats=row.stats,
        error=row.error,
    )
