import asyncio
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[2] / "alembic.ini"
VECTOR_VERSION = "SELECT extversion FROM pg_extension WHERE extname = 'vector'"


def _alembic_config(database_url: str) -> Config:
    config = Config(ALEMBIC_INI)
    config.attributes["database_url"] = database_url
    return config


async def _scalar(database_url: str, sql: str) -> object:
    engine = create_async_engine(database_url)
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql))).scalar_one_or_none()
    finally:
        await engine.dispose()


# Alembic's env.py runs its own event loop, so migrations are called from a worker thread.


async def test_upgrade_to_head_enables_pgvector(database_url: str) -> None:
    config = _alembic_config(database_url)

    await asyncio.to_thread(command.upgrade, config, "head")

    head = ScriptDirectory.from_config(config).get_current_head()
    assert await _scalar(database_url, "SELECT version_num FROM alembic_version") == head
    version = await _scalar(database_url, VECTOR_VERSION)
    assert isinstance(version, str)
    assert version.startswith("0.8.")


async def test_migrations_round_trip(database_url: str) -> None:
    config = _alembic_config(database_url)

    await asyncio.to_thread(command.upgrade, config, "head")
    await asyncio.to_thread(command.downgrade, config, "base")
    assert await _scalar(database_url, VECTOR_VERSION) is None

    await asyncio.to_thread(command.upgrade, config, "head")
    assert await _scalar(database_url, VECTOR_VERSION) is not None
