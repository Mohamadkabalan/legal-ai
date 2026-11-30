"""Application settings, read from environment variables prefixed with ``LEX_``.

Secrets are never given defaults and are wrapped in ``SecretStr`` so they do not
leak into logs or reprs. See ``.env.example`` for every variable.
"""

from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lex.core.models_config import ProviderName

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LogFormat = Literal["json", "console"]


class LLMSettings(BaseSettings):
    """What the LLM layer needs, and nothing else, so ``lex llm-smoke`` runs without a database.

    The API keys use the providers' usual variable names, without the ``LEX_`` prefix.
    """

    model_config = SettingsConfigDict(
        env_prefix="LEX_", extra="ignore", frozen=True, env_ignore_empty=True
    )

    # Relative paths resolve against the working directory: the repo root locally, /app in
    # the container.
    models_config: Path = Path("config/models.yaml")

    llm_provider: ProviderName = "anthropic"
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    """SDK retries with exponential backoff on connection errors, 408, 409, 429 and 5xx."""


class ModelSettings(LLMSettings):
    """The LLM settings plus the local models, for tools that need no database, such as
    ``lex-eval generate``."""

    embedding_model: str = "bge-base-en-v1.5"
    """A key under ``embeddings`` in the models config."""
    reranker_model: str = "bge-reranker-base"
    """A key under ``rerankers`` in the models config."""
    model_cache_dir: Path = Path(".cache/models")


class Settings(ModelSettings):
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"

    database_url: SecretStr = Field(
        description="SQLAlchemy async URL, e.g. postgresql+asyncpg://user:pass@host:5432/db",
    )

    gate_config: Path = Path("config/gate.yaml")
    """The confidence gate's calibrated thresholds."""
    data_dir: Path = Path("data")
    """sources.yaml and the snapshots, for ``POST /ingest``."""
    alembic_config: Path = Path("alembic.ini")
    """Read by ``/ready`` to know the head revision the database must be at."""

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    forwarded_allow_ips: str = "127.0.0.1"
    """Proxies whose X-Forwarded-For is trusted for the client address (the rate limits'
    key): the reverse proxy only. Comma-separated addresses, as uvicorn takes them."""

    daily_spend_cap_usd: Decimal = Field(default=Decimal(5), ge=0)
    """The most the API may spend on LLM calls per UTC day, reservations included."""
    admin_token: SecretStr | None = None
    """Bearer token for ``/ingest``. Unset, no request can use it."""
    retention_days: int = Field(default=30, gt=0)
    """Conversations idle for longer are deleted, with their messages and feedback."""
    max_questions_per_conversation: int = Field(default=10, gt=0)
    max_body_bytes: int = Field(default=16_384, gt=0)

    query_limit_per_minute: int = Field(default=10, gt=0)
    query_limit_per_day: int = Field(default=100, gt=0)
    sources_limit_per_minute: int = Field(default=60, gt=0)
    feedback_limit_per_minute: int = Field(default=30, gt=0)
    corpus_limit_per_minute: int = Field(default=60, gt=0)

    trace_content: bool | None = None
    """Put prompts and answers on spans. Default: on in dev, off otherwise, because users
    may paste personal data. Where spans go is set with the standard OTEL_* variables."""

    @property
    def traces_content(self) -> bool:
        return self.environment == "dev" if self.trace_content is None else self.trace_content

    @field_validator("database_url")
    @classmethod
    def _require_asyncpg(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith("postgresql+asyncpg://"):
            msg = "LEX_DATABASE_URL must use the postgresql+asyncpg:// scheme"
            raise ValueError(msg)
        return value


class CliSettings(BaseSettings):
    """Settings for the ``lex`` command line, which needs no database to fetch or parse.

    Logs default to the console format because a person is usually reading them.
    """

    model_config = SettingsConfigDict(
        env_prefix="LEX_", extra="ignore", frozen=True, env_ignore_empty=True
    )

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"
