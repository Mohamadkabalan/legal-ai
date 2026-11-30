"""Running eval work items concurrently, a bounded number at a time."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence


async def map_bounded[T, R](
    items: Sequence[T],
    work: Callable[[T], Awaitable[R]],
    *,
    concurrency: int,
    on_done: Callable[[int, int], None] | None = None,
) -> list[R]:
    """``work`` on every item, ``concurrency`` at a time; results in item order.

    ``on_done(done, total)`` is called as each item finishes. The first failure cancels
    the remaining work and is raised as itself, not wrapped in an ``ExceptionGroup``, so
    callers handle it like any other error.
    """
    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def one(item: T) -> R:
        nonlocal done
        async with semaphore:
            result = await work(item)
        done += 1
        if on_done is not None:
            on_done(done, len(items))
        return result

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(item)) for item in items]
    except ExceptionGroup as failed:
        error: BaseException = failed
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        raise error from failed
    return [task.result() for task in tasks]
