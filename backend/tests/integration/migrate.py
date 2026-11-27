"""Run Alembic migrations from tests."""

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config

ALEMBIC_INI = Path(__file__).parents[2] / "alembic.ini"


def alembic_config(database_url: str) -> Config:
    config = Config(ALEMBIC_INI)
    config.attributes["database_url"] = database_url
    return config


async def upgrade(database_url: str) -> None:
    # Alembic's env.py runs its own event loop, so it is called from a worker thread.
    await asyncio.to_thread(command.upgrade, alembic_config(database_url), "head")
