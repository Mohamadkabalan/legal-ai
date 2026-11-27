"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from lex import __version__
from lex.api.middleware import RequestContextMiddleware
from lex.api.routes import health
from lex.core.logging import configure_logging
from lex.core.settings import Settings

logger = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. With no argument, settings are read from the environment."""
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("app.startup", environment=settings.environment, version=__version__)
        yield
        logger.info("app.shutdown")

    app = FastAPI(title="Lex", version=__version__, lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    return app
