"""Fixed-window rate limits per client."""

from lex.api.ratelimit import DAY, MINUTE, Limit, RateLimiter


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


LIMITS = [Limit(3, MINUTE), Limit(5, DAY)]


def test_requests_over_a_limit_wait_for_its_window_to_end() -> None:
    clock = Clock(1_000_040.0)  # 20 s into a minute
    limiter = RateLimiter(clock)

    assert [limiter.check("query", "1.2.3.4", LIMITS) for _ in range(3)] == [None] * 3
    assert limiter.check("query", "1.2.3.4", LIMITS) == 40.0
    assert limiter.check("query", "5.6.7.8", LIMITS) is None  # another client
    assert limiter.check("sources", "1.2.3.4", LIMITS) is None  # another scope


def test_refused_requests_are_not_counted_and_the_daily_limit_holds_across_minutes() -> None:
    clock = Clock(86_400.0 * 100)  # midnight UTC
    limiter = RateLimiter(clock)
    for _ in range(3):
        assert limiter.check("query", "c", LIMITS) is None
    assert limiter.check("query", "c", LIMITS) is not None

    clock.now += MINUTE
    assert limiter.check("query", "c", LIMITS) is None
    assert limiter.check("query", "c", LIMITS) is None
    wait = limiter.check("query", "c", LIMITS)

    assert wait == DAY - MINUTE  # the day's 5 are used: wait for midnight


def test_ended_windows_are_swept() -> None:
    clock = Clock(10_000.0)
    limiter = RateLimiter(clock)
    limiter.check("query", "c", [Limit(1, MINUTE)])

    clock.now += 2 * MINUTE
    limiter.check("query", "d", [Limit(1, MINUTE)])

    assert len(limiter._counts) == 1


def test_limits_read_as_text() -> None:
    assert str(Limit(10, MINUTE)) == "10 per minute"
    assert str(Limit(100, DAY)) == "100 per day"
