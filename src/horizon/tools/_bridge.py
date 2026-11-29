"""Run async providers from CrewAI's synchronous tools.

CrewAI calls ``BaseTool._run`` synchronously, while the search and fetch
providers are async (``httpx.AsyncClient``). Calling ``asyncio.run`` per tool
call would create a new event loop each time, and an ``httpx`` client must stay
on the loop it first used. So every coroutine runs on one long-lived private
loop, in a daemon thread that dies with the process.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class AsyncBridge:
    """A private event loop in a daemon thread; :meth:`run` blocks for a result."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="horizon-async-bridge", daemon=True
        )
        self._thread.start()

    def run(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        """Run ``coro`` on the bridge loop and return its result (or raise its error)."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def close(self) -> None:
        """Stop the loop and join its thread. The bridge cannot be reused afterwards."""
        if self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()


_shared: AsyncBridge | None = None
_shared_lock = threading.Lock()


def shared_bridge() -> AsyncBridge:
    """The process-wide bridge.

    One loop for the whole process means a provider's HTTP client can be reused
    across runs and closed later with ``shared_bridge().run(client.aclose())``.
    """
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = AsyncBridge()
        return _shared
