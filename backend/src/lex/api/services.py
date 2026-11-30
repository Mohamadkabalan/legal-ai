"""What the API's routes share: the database, the models, the LLM, the answer pipeline,
the rate limiter and the background ingestion job.

The local models take a while to load, so the app starts without them: ``load_models``
runs in a worker thread after startup, and ``/ready`` reports false until it is done.
Without an API key the app still serves sources and the corpus, but not answers.
"""

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import structlog
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from lex.api.ratelimit import RateLimiter
from lex.core.models_config import load_models_config
from lex.core.settings import Settings
from lex.db.engine import create_engine
from lex.embeddings.base import Embedder
from lex.embeddings.local import LocalEmbedder
from lex.generation.gate import Thresholds, load_gate_config
from lex.generation.memory import PostgresConversationStore
from lex.generation.pipeline import AnswerPipeline
from lex.ingest.pipeline import IngestBusyError, ingest
from lex.ingest.sources import load_sources, select_sources
from lex.llm.client import LLMClient
from lex.llm.factory import MissingAPIKeyError, build_provider
from lex.llm.ledger import PostgresSpendLedger
from lex.retrieval.config import RetrievalConfig
from lex.retrieval.glossary import Glossary
from lex.retrieval.rerank import LocalReranker, Reranker
from lex.retrieval.retriever import Retriever
from lex.retrieval.store import PostgresCorpus

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Models:
    embedder: Embedder
    reranker: Reranker | None


class Services:
    def __init__(
        self,
        *,
        settings: Settings,
        engine: AsyncEngine,
        llm: LLMClient | None,
        ledger: PostgresSpendLedger,
        load_models: Callable[[], Models],
        thresholds: Thresholds,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.llm = llm
        """``None`` without an API key: answers are unavailable."""
        self.ledger = ledger
        self.store = PostgresConversationStore(engine)
        self.limiter = RateLimiter()
        self.config = config or RetrievalConfig()
        self._load_models = load_models
        self._thresholds = thresholds
        self.models: Models | None = None
        self.answerer: AnswerPipeline | None = None
        """Built once the models are loaded, if there is an LLM."""
        self.ingest_task: asyncio.Task[None] | None = None
        self.head_revision = _head_revision(settings.alembic_config)

    @classmethod
    def from_settings(cls, settings: Settings) -> "Services":
        models = load_models_config(settings.models_config)
        engine = create_engine(settings.database_url.get_secret_value())
        ledger = PostgresSpendLedger(engine, settings.daily_spend_cap_usd)
        try:
            provider = build_provider(settings, models.llm, trace_content=settings.traces_content)
            llm: LLMClient | None = LLMClient(
                provider, ledger=ledger, trace_content=settings.traces_content
            )
        except MissingAPIKeyError as error:
            logger.warning("app.no_llm", reason=str(error))
            llm = None
        config = RetrievalConfig()

        def load() -> Models:
            return Models(
                LocalEmbedder(models.embedding(settings.embedding_model), settings.model_cache_dir),
                LocalReranker(models.reranker(settings.reranker_model), settings.model_cache_dir)
                if config.rerank
                else None,
            )

        thresholds = load_gate_config(settings.gate_config).thresholds_for(
            reranker_model=settings.reranker_model,
            embedding_model=settings.embedding_model,
            chunk_set=config.chunk_set,
        )
        return cls(
            settings=settings,
            engine=engine,
            llm=llm,
            ledger=ledger,
            load_models=load,
            thresholds=thresholds,
            config=config,
        )

    async def load_models(self) -> None:
        """Load the local models in a worker thread, then build the answer pipeline."""
        models = await asyncio.to_thread(self._load_models)
        self.models = models
        if self.llm is not None:
            retriever = Retriever(
                PostgresCorpus(self.engine, self.config),
                models.embedder,
                models.reranker,
                self.config,
            )
            self.answerer = AnswerPipeline(
                llm=self.llm,
                retriever=retriever,
                glossary=Glossary.load(),
                config=self.config,
                thresholds=self._thresholds,
                store=self.store,
            )
        logger.info("app.models_loaded", answers=self.answerer is not None)

    async def readiness(self) -> dict[str, bool]:
        """Each check ``/ready`` makes; the app is ready when all pass."""
        checks = {"database": False, "migrations": False, "corpus": False}
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                checks["database"] = True
                revision = await conn.scalar(text("SELECT version_num FROM alembic_version"))
                checks["migrations"] = (
                    self.head_revision is not None and revision == self.head_revision
                )
                checks["corpus"] = bool(
                    await conn.scalar(
                        text("SELECT EXISTS (SELECT 1 FROM chunks WHERE chunk_set = :chunk_set)"),
                        {"chunk_set": self.config.chunk_set},
                    )
                )
        except Exception as error:  # an unreachable or unmigrated database is "not ready"
            logger.warning("app.not_ready", error=repr(error))
        checks["models"] = self.models is not None
        checks["llm"] = self.llm is not None
        return checks

    def start_ingest(self, slugs: list[str], chunk_sets: list[str] | None) -> uuid.UUID:
        """Start an ingestion run in the background and return its ID."""
        if self.models is None:
            raise RuntimeError("the embedding model is not loaded yet")
        if self.ingest_task is not None and not self.ingest_task.done():
            raise IngestBusyError("an ingestion run is already in progress")
        data_dir = self.settings.data_dir
        sources = select_sources(load_sources(data_dir / "sources.yaml"), slugs)
        run_id = uuid.uuid4()
        embedder = self.models.embedder

        async def run() -> None:
            try:
                report = await ingest(
                    self.engine,
                    sources,
                    data_dir / "snapshots",
                    embedder,
                    **({"chunk_sets": chunk_sets} if chunk_sets else {}),
                    prune=not slugs,
                    trigger="api",
                    run_id=run_id,
                )
                logger.info("ingest.done", run_id=str(run_id), embedded=report.embedded)
            except Exception:
                logger.exception("ingest.failed", run_id=str(run_id))

        self.ingest_task = asyncio.create_task(run(), name=f"ingest-{run_id}")
        return run_id

    async def aclose(self) -> None:
        if self.ingest_task is not None and not self.ingest_task.done():
            self.ingest_task.cancel()
        if self.llm is not None:
            await self.llm.aclose()
        await self.engine.dispose()


def _head_revision(alembic_ini: Path) -> str | None:
    """The newest migration, which the database must be at to be ready."""
    if not alembic_ini.exists():
        logger.warning("app.no_alembic_config", path=str(alembic_ini))
        return None
    return ScriptDirectory.from_config(Config(str(alembic_ini))).get_current_head()
