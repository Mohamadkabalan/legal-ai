"""``/health`` (the process is up) and ``/ready`` (it can serve: database reachable and
migrated, corpus ingested, models loaded, LLM key configured)."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from lex import __version__
from lex.api.deps import get_services
from lex.api.services import Services

router = APIRouter(tags=["ops"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


@router.get("/health")
async def health() -> HealthResponse:
    """Report that the process is up. Does not touch the database."""
    return HealthResponse(status="ok", version=__version__)


class ReadyResponse(BaseModel):
    ready: bool
    checks: dict[str, bool]


@router.get("/ready", responses={503: {"model": ReadyResponse}})
async def ready(services: Annotated[Services, Depends(get_services)]) -> JSONResponse:
    """200 when every check passes, else 503 with the checks that failed."""
    checks = await services.readiness()
    body = ReadyResponse(ready=all(checks.values()), checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if body.ready else 503)
