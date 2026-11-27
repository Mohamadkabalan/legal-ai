import pytest
from pydantic import SecretStr, ValidationError

from lex.core.settings import Settings


def test_reads_lex_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEX_DATABASE_URL", "postgresql+asyncpg://u:p@db:5432/lex")
    monkeypatch.setenv("LEX_LOG_FORMAT", "console")

    settings = Settings()

    assert settings.database_url.get_secret_value() == "postgresql+asyncpg://u:p@db:5432/lex"
    assert settings.log_format == "console"


def test_database_url_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEX_DATABASE_URL", raising=False)

    with pytest.raises(ValidationError, match="database_url"):
        Settings()


def test_rejects_a_non_asyncpg_database_url() -> None:
    with pytest.raises(ValidationError, match=r"postgresql\+asyncpg"):
        Settings(database_url=SecretStr("postgresql://u:p@db:5432/lex"))


def test_database_url_does_not_leak_through_repr() -> None:
    settings = Settings(database_url=SecretStr("postgresql+asyncpg://u:hunter2@db:5432/lex"))

    assert "hunter2" not in repr(settings)
