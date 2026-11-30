"""Per-client rate limits (PLAN.md, section 7): fixed windows, counted in memory.

Each limit counts the requests a client made in the current window (a minute, a UTC
day); a request that would exceed any of its limits is refused with 429 and a
``Retry-After`` header, and is not counted. The client is the address uvicorn reports,
which follows X-Forwarded-For only from the trusted proxy (``LEX_FORWARDED_ALLOW_IPS``).

The counts live in the process, so they assume one worker (PLAN.md, section 15); shared
storage for several instances is tracked as PLAN-8. Expired windows are dropped as new
ones begin, so memory stays proportional to the clients of the current windows.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    requests: int
    seconds: int

    def __str__(self) -> str:
        unit = {60: "minute", 86_400: "day"}.get(self.seconds, f"{self.seconds} s")
        return f"{self.requests} per {unit}"


MINUTE = 60
DAY = 86_400


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._counts: dict[tuple[str, str, int, int], int] = {}
        """(scope, client, window length, window start) -> requests counted."""
        self._swept_at = 0.0

    def check(self, scope: str, client: str, limits: Sequence[Limit]) -> float | None:
        """Count the request, or return the seconds to wait if it is over a limit."""
        now = self._clock()
        self._sweep(now)
        keys = []
        wait = 0.0
        for limit in limits:
            start = math.floor(now / limit.seconds) * limit.seconds
            key = (scope, client, limit.seconds, start)
            if self._counts.get(key, 0) >= limit.requests:
                wait = max(wait, start + limit.seconds - now)
            keys.append(key)
        if wait:
            return wait
        for key in keys:
            self._counts[key] = self._counts.get(key, 0) + 1
        return None

    def _sweep(self, now: float) -> None:
        """Drop windows that have ended, at most once a minute."""
        if now - self._swept_at < MINUTE:
            return
        self._swept_at = now
        self._counts = {key: count for key, count in self._counts.items() if key[3] + key[2] > now}
