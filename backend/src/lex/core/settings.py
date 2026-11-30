"""Application settings, read from environment variables prefixed with ``LEX_``.

Secrets are never given defaults and are wrapped in ``SecretStr`` so they do not
leak into logs or reprs. See ``.env.example`` for every variable.
"""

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

    model_config = SettingsConfigDict(env_prefix="LEX_", extra="ignore", frozen=True)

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

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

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

    model_config = SettingsConfigDict(env_prefix="LEX_", extra="ignore", frozen=True)

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"
