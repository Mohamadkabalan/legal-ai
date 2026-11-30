"""Bounded concurrent work: order, the bound, progress, and plain errors."""

import asyncio

import pytest

from lex.evals.concurrency import map_bounded


async def test_results_keep_item_order_and_concurrency_stays_bounded() -> None:
    running = 0
    peak = 0
    progress: list[tuple[int, int]] = []

    async def work(n: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01 * (5 - n))
        running -= 1
        return n * n

    results = await map_bounded(
        list(range(5)), work, concurrency=2, on_done=lambda d, t: progress.append((d, t))
    )

    assert results == [0, 1, 4, 9, 16]
    assert peak == 2
    assert progress == [(n, 5) for n in range(1, 6)]


async def test_the_first_failure_is_raised_as_itself() -> None:
    async def work(n: int) -> int:
        if n == 1:
            raise ValueError("item 1 failed")
        await asyncio.sleep(1)
        return n

    with pytest.raises(ValueError, match="item 1 failed"):
        await map_bounded([0, 1, 2], work, concurrency=3)
