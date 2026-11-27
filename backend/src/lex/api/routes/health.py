"""Liveness endpoint. Readiness (DB, models, corpus) arrives with ``/ready`` in Phase 8."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from lex import __version__

router = APIRouter(tags=["ops"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


@router.get("/health")
async def health() -> HealthResponse:
    """Report that the process is up. Does not touch the database."""
    return HealthResponse(status="ok", version=__version__)
