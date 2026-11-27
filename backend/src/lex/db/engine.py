"""The async SQLAlchemy engine."""

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def create_engine(database_url: str) -> AsyncEngine:
    # pre_ping replaces connections the database closed while they sat in the pool.
    return create_async_engine(database_url, pool_pre_ping=True)
