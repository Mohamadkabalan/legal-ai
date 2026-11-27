"""A scripted HTTP transport for the SDK clients, and helpers to build replies."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx2

from lex.core.models_config import LLMConfig, ProviderConfig, RoleConfig, load_models_config

MODELS_CONFIG = Path(__file__).resolve().parents[4] / "config" / "models.yaml"

type Step = httpx2.Response | Exception


class Script:
    """Answers each request with the next step: a response, or an exception to raise."""

    def __init__(self, steps: Iterable[Step]) -> None:
        self.steps = list(steps)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def body(self, index: int = -1) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[index].content)
        return body

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self)


def sse(events: Iterable[dict[str, Any]], headers: dict[str, str] | None = None) -> httpx2.Response:
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(
        200, content=body.encode(), headers={"content-type": "text/event-stream", **(headers or {})}
    )


def status(code: int, error_type: str) -> httpx2.Response:
    # retry-after-ms keeps the SDK's backoff to a millisecond.
    return httpx2.Response(
        code,
        json={"type": "error", "error": {"type": error_type, "message": error_type}},
        headers={"retry-after-ms": "1"},
    )


def committed_llm_config() -> LLMConfig:
    return load_models_config(MODELS_CONFIG).llm


def committed_config(provider: str, **overrides: Any) -> ProviderConfig:
    """The committed provider config, with fields of every role replaced."""
    config = committed_llm_config()
    base = config.anthropic if provider == "anthropic" else config.openai
    roles: dict[Any, RoleConfig] = {
        name: role.model_copy(update=overrides) for name, role in base.roles.items()
    }
    return base.model_copy(update={"roles": roles})
