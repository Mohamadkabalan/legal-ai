import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
import structlog
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from httpx import AsyncClient

from lex.core.logging import configure_logging

ReadLogs = Callable[[], list[dict[str, Any]]]


@pytest.fixture
def read_logs(capsys: pytest.CaptureFixture[str]) -> ReadLogs:
    """Return a function that parses the JSON log lines written to stderr so far."""

    def read() -> list[dict[str, Any]]:
        return [json.loads(line) for line in capsys.readouterr().err.splitlines() if line]

    return read


async def test_generates_request_id_when_none_is_supplied(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


async def test_echoes_a_valid_supplied_request_id(client: AsyncClient) -> None:
    response = await client.get("/health", headers={"x-request-id": "abc-123.DEF_4"})

    assert response.headers["x-request-id"] == "abc-123.DEF_4"


@pytest.mark.parametrize("unsafe", ["has space", "semi;colon", "x" * 129, ""])
async def test_replaces_an_unsafe_supplied_request_id(client: AsyncClient, unsafe: str) -> None:
    response = await client.get("/health", headers={"x-request-id": unsafe})

    assert response.headers["x-request-id"] != unsafe
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


async def test_access_log_is_json_and_carries_request_id(
    client: AsyncClient, read_logs: ReadLogs
) -> None:
    await client.get("/no-such-route", headers={"x-request-id": "req-1"})

    [access] = [r for r in read_logs() if r["event"] == "http.request"]
    assert access["request_id"] == "req-1"
    assert access["method"] == "GET"
    assert access["path"] == "/no-such-route"
    assert access["status_code"] == 404
    assert access["level"] == "info"
    assert access["logger"] == "lex.api.middleware"
    assert isinstance(access["duration_ms"], float)
    assert access["timestamp"].endswith("Z")


async def test_health_checks_are_logged_at_debug(client: AsyncClient, read_logs: ReadLogs) -> None:
    configure_logging("DEBUG", "json")

    await client.get("/health")

    [access] = [r for r in read_logs() if r["event"] == "http.request"]
    assert access["path"] == "/health"
    assert access["level"] == "debug"


async def test_unhandled_error_becomes_json_500_with_request_id(
    app: FastAPI, client: AsyncClient, read_logs: ReadLogs
) -> None:
    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("kaboom")

    response = await client.get("/boom", headers={"x-request-id": "req-err"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error", "request_id": "req-err"}
    assert response.headers["x-request-id"] == "req-err"

    records = read_logs()
    [error] = [r for r in records if r["event"] == "http.unhandled_error"]
    assert error["request_id"] == "req-err"
    assert error["level"] == "error"
    assert error["exception"][0]["exc_type"] == "RuntimeError"
    [access] = [r for r in records if r["event"] == "http.request"]
    assert access["status_code"] == 500


async def test_error_after_streaming_started_is_logged_and_propagated(
    app: FastAPI, client: AsyncClient, read_logs: ReadLogs
) -> None:
    # Once headers are sent a 500 can no longer be returned; the error must still be logged
    # with the request ID and re-raised so the server closes the connection.
    async def chunks() -> AsyncIterator[bytes]:
        yield b"partial"
        raise RuntimeError("mid-stream failure")

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        return StreamingResponse(chunks())

    with pytest.raises(RuntimeError, match="mid-stream failure"):
        await client.get("/stream", headers={"x-request-id": "req-stream"})

    records = read_logs()
    [error] = [r for r in records if r["event"] == "http.unhandled_error"]
    assert error["request_id"] == "req-stream"
    [access] = [r for r in records if r["event"] == "http.request"]
    assert access["status_code"] == 200


async def test_lifespan_logs_startup_and_shutdown(app: FastAPI, read_logs: ReadLogs) -> None:
    async with app.router.lifespan_context(app):
        pass

    events = [r["event"] for r in read_logs()]
    assert events == ["app.startup", "app.shutdown"]


async def test_request_id_does_not_leak_into_later_log_lines(
    client: AsyncClient, read_logs: ReadLogs
) -> None:
    await client.get("/health", headers={"x-request-id": "req-2"})
    structlog.get_logger("test").info("after.request")

    [after] = [r for r in read_logs() if r["event"] == "after.request"]
    assert "request_id" not in after
