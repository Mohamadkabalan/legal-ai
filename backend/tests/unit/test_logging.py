import json
import logging

import pytest
import structlog

from lex.core.logging import configure_logging


def test_stdlib_records_share_the_json_shape_and_context(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO", "json")

    with structlog.contextvars.bound_contextvars(request_id="ctx-1"):
        logging.getLogger("uvicorn.error").info("server %s", "started")

    line = json.loads(capsys.readouterr().err)
    assert line["event"] == "server started"
    assert line["logger"] == "uvicorn.error"
    assert line["level"] == "info"
    assert line["request_id"] == "ctx-1"


def test_level_filters_lower_severity(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", "json")

    structlog.get_logger("test").info("dropped")
    structlog.get_logger("test").warning("kept")

    lines = capsys.readouterr().err.splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["kept"]


def test_reconfiguring_does_not_duplicate_output(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    configure_logging("INFO", "json")

    structlog.get_logger("test").info("once")

    assert len(capsys.readouterr().err.splitlines()) == 1


def test_uvicorn_access_log_is_silenced() -> None:
    # Our middleware writes the access log; uvicorn emits its own only if this has handlers.
    configure_logging("INFO", "json")

    assert not logging.getLogger("uvicorn.access").hasHandlers()


def test_console_format_is_human_readable(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "console")

    structlog.get_logger("test").info("hello", answer=42)

    output = capsys.readouterr().err
    assert "hello" in output
    assert "answer" in output
    with pytest.raises(json.JSONDecodeError):
        json.loads(output)
