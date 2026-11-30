"""Request context middleware: request IDs, access logs, last-resort error handling.

Written as plain ASGI (not Starlette's ``BaseHTTPMiddleware``) so it never buffers
streaming responses, which matters for the SSE endpoint added later.
"""

import re
import time
import uuid

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "x-request-id"

# Accept a caller-supplied ID only if it is short and log-safe; otherwise mint one.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")

# Polled every few seconds by container health checks; logged at DEBUG to keep logs readable.
_QUIET_PATHS = frozenset({"/health"})

logger = structlog.get_logger(__name__)


def _request_id_from(scope: Scope) -> str:
    supplied = Headers(scope=scope).get(REQUEST_ID_HEADER)
    if supplied is not None and _VALID_REQUEST_ID.fullmatch(supplied):
        return supplied
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Bind a request ID to the logging context and echo it in the response.

    Emits one ``http.request`` access log line per request. An unhandled exception
    is logged with its traceback and turned into a JSON 500 that carries the
    request ID, so a user-visible error can be matched to its log line.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id_from(scope)
        status_code = 500
        response_started = False
        started_at = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, request_id)
            await send(message)

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception:
                logger.exception("http.unhandled_error")
                if response_started:
                    raise
                response = JSONResponse(
                    {"detail": "Internal Server Error", "request_id": request_id},
                    status_code=500,
                )
                await response(scope, receive, send_with_request_id)
            finally:
                log = logger.debug if scope["path"] in _QUIET_PATHS else logger.info
                log(
                    "http.request",
                    method=scope["method"],
                    path=scope["path"],
                    status_code=status_code,
                    duration_ms=round((time.perf_counter() - started_at) * 1000, 2),
                )


class _BodyTooLargeError(Exception):
    pass


class BodySizeLimitMiddleware:
    """Refuse a request body over ``max_bytes`` with 413, whether its Content-Length says so
    up front or the body turns out longer while it is read."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        length = Headers(scope=scope).get("content-length")
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            await self._too_large(scope, receive, send)
            return

        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLargeError:
            if started:
                raise
            await self._too_large(scope, receive, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {
                "detail": {
                    "code": "too_large",
                    "message": f"The request body is limited to {self.max_bytes} bytes.",
                }
            },
            status_code=413,
        )
        await response(scope, receive, send)
