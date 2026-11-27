"""Integration fixtures: one Postgres container per session, a fresh database per test."""

import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from testcontainers.community.postgres import PostgresContainer

from lex.db.engine import create_engine
from tests.integration.migrate import upgrade

# Keep in sync with the `db` service in docker-compose.yml.
POSTGRES_IMAGE = "pgvector/pgvector:0.8.7-pg18"


@pytest.fixture(scope="session")
def postgres_server_url() -> Iterator[str]:
    with PostgresContainer(POSTGRES_IMAGE, driver="asyncpg") as container:
        yield container.get_connection_url()


@pytest.fixture
async def database_url(postgres_server_url: str) -> AsyncIterator[str]:
    """Create an empty database for one test and drop it afterwards."""
    name = f"test_{uuid.uuid4().hex}"
    admin = create_async_engine(postgres_server_url, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{name}"'))
        yield make_url(postgres_server_url).set(database=name).render_as_string(hide_password=False)
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    finally:
        await admin.dispose()


@pytest.fixture
async def migrated_url(database_url: str) -> str:
    """A database with all migrations applied."""
    await upgrade(database_url)
    return database_url


@pytest.fixture
async def engine(migrated_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(migrated_url)
    yield engine
    await engine.dispose()
