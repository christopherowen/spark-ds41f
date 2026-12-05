"""Generic idle-engine concurrent request burst coalescing.

Controlled by ``VLLM_IDLE_BURST_COALESCE_MS`` (default ``0`` = disabled).
When enabled (> 0), concurrent requests that begin rendering while the engine
has zero unfinished requests are flushed to EngineCore together in a single
back-to-back ZMQ burst instead of waking EngineCore on the first request to
finish rendering and stranding its siblings behind a 1-request prefill step.

Single-request traffic (c=1) and busy-engine traffic bypass all buffering with
0.000 ms added latency.
"""

from __future__ import annotations

import asyncio
import os
import queue
import time
from collections.abc import Callable
from typing import Any


def idle_burst_coalesce_s() -> float:
    """Return configured idle burst coalesce cap in seconds (0.0 = disabled)."""
    raw = os.environ.get("VLLM_IDLE_BURST_COALESCE_MS", "0").strip()
    if not raw:
        return 0.0
    try:
        ms = float(raw)
    except ValueError:
        return 0.0
    return max(0.0, ms) / 1000.0


class IdleBurstCoalescer:
    """Coalesces concurrent idle-engine request submissions on AsyncMPClient."""

    def __init__(self, max_wait_s: float | None = None) -> None:
        self._max_wait_s_override = max_wait_s
        self._pending_submits: int = 0
        self._buf: list[tuple[Any, asyncio.Future[Any]]] = []
        self._flush_handle: asyncio.TimerHandle | None = None
        self._send_cb: Callable[[Any], Any] | None = None
        self._post_flush_cb: Callable[[], None] | None = None

    def max_wait_s(self) -> float:
        if self._max_wait_s_override is not None:
            return max(0.0, self._max_wait_s_override)
        return idle_burst_coalesce_s()

    def begin_render(self) -> bool:
        if self.max_wait_s() <= 0.0:
            return False
        self._pending_submits += 1
        return True

    def end_render(self, *, will_submit: bool = True) -> None:
        if will_submit:
            return
        if self._pending_submits > 0:
            self._pending_submits -= 1
        if self._pending_submits == 0 and self._buf:
            self.flush()

    def _schedule_flush(self, delay_s: float) -> None:
        loop = asyncio.get_running_loop()
        if self._flush_handle is not None:
            self._flush_handle.cancel()
        self._flush_handle = loop.call_later(delay_s, self.flush)

    def flush(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        self._pending_submits = 0
        if not self._buf:
            return
        buf = self._buf
        self._buf = []
        send_cb = self._send_cb
        post_flush_cb = self._post_flush_cb
        assert send_cb is not None
        send_futs: list[tuple[Any, asyncio.Future[Any]]] = []
        for req, done in buf:
            try:
                send_futs.append((send_cb(req), done))
            except BaseException as exc:
                if not done.done():
                    done.set_exception(exc)
        if post_flush_cb is not None:
            post_flush_cb()
        for send_aw, done in send_futs:
            if not done.done():
                done.set_result(send_aw)

    async def submit(
        self,
        request: Any,
        send_cb: Callable[[Any], Any],
        post_flush_cb: Callable[[], None] | None = None,
    ) -> bool:
        """Buffer and coalesce if part of a multi-request idle burst.

        Returns True if the request was handled (sent via burst flush), or
        False if the caller should send directly with zero overhead.
        """
        max_wait = self.max_wait_s()
        if max_wait <= 0.0 and not self._buf:
            self._pending_submits = 0
            return False
        rem = self._pending_submits
        if rem > 0:
            rem -= 1
            self._pending_submits = rem
        if rem == 0 and not self._buf:
            return False
        self._send_cb = send_cb
        self._post_flush_cb = post_flush_cb
        done: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._buf.append((request, done))
        if rem == 0:
            self.flush()
        elif len(self._buf) == 1:
            self._schedule_flush(max_wait)
        send_aw = await done
        await send_aw
        return True


def drain_idle_burst_queue(
    input_queue: queue.Queue[Any],
    handle_request: Callable[..., Any],
    admit_arrivals: Callable[[], int],
    is_running: Callable[[], bool],
    *,
    woke_from_idle: bool,
    idle_admitted: int,
    max_wait_s: float | None = None,
    quiet_gap_s: float = 0.001,
) -> None:
    """Drain burst stragglers when >= 2 ADD requests wake an idle EngineCore."""
    if not (woke_from_idle and idle_admitted >= 2 and is_running()):
        return
    cap_s = idle_burst_coalesce_s() if max_wait_s is None else max(0.0, max_wait_s)
    if cap_s <= 0.0:
        return
    deadline = time.monotonic() + min(cap_s, 0.004)
    while is_running():
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        try:
            req = input_queue.get(timeout=min(quiet_gap_s, rem))
        except queue.Empty:
            break
        handle_request(*req)
        admit_arrivals()
