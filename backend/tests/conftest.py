from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from lex.api.app import create_app
from lex.core.settings import Settings


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """The repo's data/ directory: sources.yaml and the committed snapshots."""
    return Path(__file__).resolve().parents[2] / "data"


@pytest.fixture
def settings() -> Settings:
    """Explicit settings, so tests never depend on a developer's environment or .env."""
    return Settings(
        environment="test",
        log_level="INFO",
        log_format="json",
        database_url=SecretStr("postgresql+asyncpg://lex:lex@localhost:5432/lex_unused"),
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
