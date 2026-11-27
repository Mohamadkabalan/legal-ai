"""Application settings, read from environment variables prefixed with ``LEX_``.

Secrets are never given defaults and are wrapped in ``SecretStr`` so they do not
leak into logs or reprs. See ``.env.example`` for every variable.
"""

from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LogFormat = Literal["json", "console"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEX_", extra="ignore", frozen=True)

    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"

    database_url: SecretStr = Field(
        description="SQLAlchemy async URL, e.g. postgresql+asyncpg://user:pass@host:5432/db",
    )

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
