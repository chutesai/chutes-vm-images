"""Cancellation-safe execution of blocking storage work."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


async def await_storage_worker(
    function: Callable[..., T], /, *args: Any, **kwargs: Any
) -> T:
    """Drain one thread worker before propagating caller cancellation.

    ``asyncio.to_thread`` does not stop its thread when the awaiting task is cancelled. Every
    storage caller must therefore keep its logical lock, capacity reservation, and process-wide
    ownership flock until the worker has actually stopped touching the filesystem.
    """
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    cancellation: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
        except BaseException:
            # Drain the worker before re-raising the cancellation, whatever its own outcome, so no
            # filesystem mutation outlives its logical lock.
            if cancellation is None:
                raise
    if cancellation is not None:
        try:
            worker.result()
        except BaseException:
            pass
        raise cancellation
    return worker.result()
