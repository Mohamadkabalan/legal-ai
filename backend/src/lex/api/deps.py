"""Dependencies shared by the routes: the services, errors, rate limits and the admin token.

Errors have one shape, ``{"detail": {"code": ..., "message": ...}}``, so the UI can show
a message and branch on the code.
"""

import hmac
import math
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, Request

from lex.api.ratelimit import DAY, MINUTE, Limit
from lex.api.services import Services
from lex.core.settings import Settings


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def api_error(
    status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message}, headers=headers)


LIMITS: dict[str, Callable[[Settings], list[Limit]]] = {
    "query": lambda s: [
        Limit(s.query_limit_per_minute, MINUTE),
        Limit(s.query_limit_per_day, DAY),
    ],
    "sources": lambda s: [Limit(s.sources_limit_per_minute, MINUTE)],
    "feedback": lambda s: [Limit(s.feedback_limit_per_minute, MINUTE)],
    "corpus": lambda s: [Limit(s.corpus_limit_per_minute, MINUTE)],
}


def rate_limited(scope: str) -> Callable[[Request], Awaitable[None]]:
    """A dependency that counts the request against ``scope``'s limits for its client."""

    async def check(request: Request) -> None:
        services = get_services(request)
        limits = LIMITS[scope](services.settings)
        client = request.client.host if request.client else "unknown"
        wait = services.limiter.check(scope, client, limits)
        if wait is not None:
            raise api_error(
                429,
                "rate_limited",
                f"Too many requests; the limits are {' and '.join(map(str, limits))}.",
                headers={"Retry-After": str(math.ceil(wait))},
            )

    return check


async def require_admin(request: Request) -> None:
    """``Authorization: Bearer <LEX_ADMIN_TOKEN>``. Without a configured token, nobody
    passes."""
    token = get_services(request).settings.admin_token
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if (
        token is None
        or not token.get_secret_value()
        or scheme.lower() != "bearer"
        or not hmac.compare_digest(supplied.encode(), token.get_secret_value().encode())
    ):
        raise api_error(401, "unauthorized", "A valid admin token is required.")
