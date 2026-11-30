"""FastAPI application factory.

``create_app()`` reads settings from the environment and builds the services at startup:
it loads the local models in the background (``/ready`` reports false until they are
loaded) and starts the retention job. Tests pass their own services (fake models, a
scripted LLM), which they load and close themselves.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from lex import __version__
from lex.api.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from lex.api.routes import feedback, health, ingest, query, sources
from lex.api.services import Services
from lex.core.logging import configure_logging
from lex.core.settings import Settings
from lex.core.telemetry import configure_tracing

logger = structlog.get_logger(__name__)

RETENTION_INTERVAL_S = 3600


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """Build the app. With no arguments, settings come from the environment and the
    services are built at startup."""
    settings = settings or (services.settings if services else Settings())
    configure_logging(settings.log_level, settings.log_format)
    configure_tracing("lex-api")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("app.startup", environment=settings.environment, version=__version__)
        # Services the caller passed in are the caller's to load and close.
        tasks: list[asyncio.Task[None]] = []
        if services is None:
            state = Services.from_settings(settings)
            app.state.services = state
            tasks = [
                asyncio.create_task(_load_models(state), name="load-models"),
                asyncio.create_task(_retention(state), name="retention"),
            ]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if services is None:
                await app.state.services.aclose()
            logger.info("app.shutdown")

    app = FastAPI(title="Lex", version=__version__, lifespan=lifespan)
    if services is not None:
        app.state.services = services
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(RequestContextMiddleware)
    for module in (health, query, sources, feedback, ingest):
        app.include_router(module.router)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health,ready")
    return app


async def _load_models(services: Services) -> None:
    try:
        await services.load_models()
    except Exception:
        logger.exception("app.models_failed")


async def _retention(services: Services) -> None:
    """Delete idle conversations now and every hour (PLAN.md, section 4)."""
    days = services.settings.retention_days
    while True:
        try:
            deleted = await services.store.delete_idle(days)
            if deleted:
                logger.info("retention.deleted", conversations=deleted, days=days)
        except Exception:
            logger.exception("retention.failed")
        await asyncio.sleep(RETENTION_INTERVAL_S)
