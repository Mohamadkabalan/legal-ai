"""The body size limit, the admin token and the shape of API errors, on a small app."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import Depends, FastAPI, Request
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from lex.api.deps import require_admin
from lex.api.middleware import BodySizeLimitMiddleware


class _Services:
    def __init__(self, token: str | None) -> None:
        self.settings: Any = type("S", (), {"admin_token": SecretStr(token) if token else None})


TOKEN = "secret"  # noqa: S105 - a test token


def small_app(token: str | None = TOKEN) -> FastAPI:
    app = FastAPI()
    app.state.services = _Services(token)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=64)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"bytes": len(await request.body())}

    @app.get("/admin", dependencies=[Depends(require_admin)])
    async def admin() -> dict[str, bool]:
        return {"ok": True}

    return app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=small_app()), base_url="http://t") as c:
        yield c


async def test_a_body_within_the_limit_passes(client: AsyncClient) -> None:
    response = await client.post("/echo", content=b"x" * 64)

    assert response.json() == {"bytes": 64}


async def test_a_declared_or_streamed_body_over_the_limit_gets_413(client: AsyncClient) -> None:
    declared = await client.post("/echo", content=b"x" * 65)

    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(5):
            yield b"x" * 20

    streamed = await client.post("/echo", content=chunks())

    for response in (declared, streamed):
        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "too_large"


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"authorization": "Bearer secret"}, 200),
        ({"authorization": "bearer secret"}, 200),
        ({"authorization": "Bearer wrong"}, 401),
        ({"authorization": "secret"}, 401),
        ({}, 401),
    ],
)
async def test_the_admin_token(client: AsyncClient, headers: dict[str, str], status: int) -> None:
    response = await client.get("/admin", headers=headers)

    assert response.status_code == status
    if status == 401:
        assert response.json() == {
            "detail": {"code": "unauthorized", "message": "A valid admin token is required."}
        }


async def test_without_a_configured_token_nobody_is_admin() -> None:
    app = small_app(token=None)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        response = await client.get("/admin", headers={"authorization": "Bearer "})

    assert response.status_code == 401
