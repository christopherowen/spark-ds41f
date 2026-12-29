# SPDX-License-Identifier: Apache-2.0
"""The API server gives its memory back after a long request.

To encode a text of a million tokens takes about 300 MiB for a moment, and the server keeps them:
the C library holds what a thread has freed for that thread's next text, and what does go back to
Linux may wait on the lists of single CPUs (``cpu_lists``). On a node that also runs the model this
is memory that the engine is short of, most of all while it reads that same long prompt.
"""

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

LONG_REQUEST = 256 << 10  # bytes of the body, about 80,000 tokens; what a shorter one leaves is reused
SETTLE = 0.2  # seconds until the last references to the request are gone


def give_memory_back() -> None:
    """Return the free memory of this process, and what waits on the lists of its CPUs."""
    from spark_ds41.cpu_lists import empty_cpu_lists
    from spark_ds41.worker.mem_utils import trim_host_heap

    started = time.perf_counter()
    trim_host_heap()
    if hasattr(os, "sched_getaffinity"):
        empty_cpu_lists(os.sched_getaffinity(0))
    logger.debug("Gave memory back in %.0f ms", 1e3 * (time.perf_counter() - started))


class GiveMemoryBack:
    """ASGI middleware: after a long request ``give_memory_back`` runs in a thread of its own.

    Twice for an answer that is streamed: when it starts, because the prompt is encoded then and the
    engine is about to need the memory, and when it has ended. Requests that come close together
    share one call.
    """

    def __init__(self, app) -> None:
        self.app = app
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="give-memory-back")
        self._timer: asyncio.TimerHandle | None = None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received = 0

        async def count_body():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            return message

        async def watch_start(message) -> None:
            await send(message)
            if message["type"] == "http.response.start" and received >= LONG_REQUEST:
                self._soon()

        try:
            await self.app(scope, count_body, watch_start)
        finally:
            if received >= LONG_REQUEST:
                self._soon()

    def _soon(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = asyncio.get_running_loop().call_later(SETTLE, self._now)

    def _now(self) -> None:
        self._timer = None
        self._thread.submit(self._give_back)

    @staticmethod
    def _give_back() -> None:
        try:
            give_memory_back()
        except Exception:  # never the reason that a server stops
            logger.exception("The API server could not give its memory back")
