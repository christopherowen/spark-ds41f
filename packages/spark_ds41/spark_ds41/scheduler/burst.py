"""Generic idle-engine concurrent request burst coalescing.

- ``COALESCE_S``: the longest a burst collects, from its first buffered request,
  before it is flushed to EngineCore.
- ``ANNOUNCED_S``: the longest an idle EngineCore waits for requests that were announced
  (``idle_burst_size``). They have been sent, so it only ends the wait for one whose client left
  at that moment.
- ``QUIET_S``: the hold after the in-flight idle renders reach zero, so concurrent
  HTTP requests still passing through request parsing/validation join the same wave
  before EngineCore wakes up.

Concurrent requests that enter rendering while the engine is idle
(or while an idle burst is still open before its first ZMQ flush) are flushed
together in one back-to-back ZMQ burst instead of waking EngineCore on the
first request and stranding its siblings behind a 1-request prefill step.

Busy-engine traffic always bypasses the coalescer with 0.000 ms added latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import time
from collections.abc import Callable
from typing import Any

COALESCE_S = 0.020
ANNOUNCED_S = 0.250
QUIET_S = 0.0004
# uvloop rounds the ordinary sub-millisecond quiet gap to the next tick.
# Give a smaller follow-up group time to catch up with the previous one.
REFILL_S = 0.002

logger = logging.getLogger(__name__)


class IdleBurstCoalescer:
    """Coalesces concurrent idle-engine request submissions on AsyncMPClient."""

    def __init__(
        self,
        max_wait_s: float = COALESCE_S,
        quiet_s: float = QUIET_S,
    ) -> None:
        self._max_wait_s = max_wait_s
        self._quiet_s = quiet_s
        self._previous_size = 0
        self._pending_submits: int = 0
        self._buf: list[tuple[Any, asyncio.Future[Any]]] = []
        self._burst_deadline: float | None = None
        self._flush_handle: asyncio.TimerHandle | None = None
        self._send_cb: Callable[[Any], Any] | None = None
        self._post_flush_cb: Callable[[], None] | None = None

    @property
    def is_open(self) -> bool:
        """True while an idle burst is still collecting before its ZMQ flush."""
        return bool(self._buf) or self._pending_submits > 0

    def begin_render(self) -> bool:
        if self._buf and self._burst_deadline is not None:
            rem_deadline = self._burst_deadline - time.monotonic()
            if rem_deadline <= 0.0:
                self.flush()
                return False
            self._pending_submits += 1
            self._schedule_flush(rem_deadline)
            return True
        self._pending_submits += 1
        return True

    def end_render(self, *, will_submit: bool = True) -> None:
        if will_submit:
            return
        if self._pending_submits > 0:
            self._pending_submits -= 1
        if self._pending_submits == 0 and self._buf:
            self._arm_quiet_or_flush()

    def _schedule_flush(self, delay_s: float) -> None:
        loop = asyncio.get_running_loop()
        if self._flush_handle is not None:
            self._flush_handle.cancel()
        self._flush_handle = loop.call_later(max(0.0, delay_s), self.flush)

    def _arm_quiet_or_flush(self) -> None:
        deadline = self._burst_deadline
        if deadline is None:
            self.flush()
            return
        rem_deadline = deadline - time.monotonic()
        if rem_deadline <= 0.0:
            self.flush()
            return
        quiet = self._quiet_s
        if len(self._buf) < self._previous_size:
            # Anchor the extension to the first submit. New arrivals can end
            # it early by completing the group, but cannot renew it.
            remaining = REFILL_S - (self._max_wait_s - rem_deadline)
            quiet = max(quiet, remaining)
        self._schedule_flush(min(quiet, rem_deadline))

    def flush(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        self._burst_deadline = None
        self._pending_submits = 0
        if not self._buf:
            return
        buf = self._buf
        self._buf = []
        send_cb = self._send_cb
        post_flush_cb = self._post_flush_cb
        assert send_cb is not None
        send_futs: list[tuple[Any, asyncio.Future[Any]]] = []
        burst_size = len(buf)
        self._previous_size = burst_size
        for req, done in buf:
            with contextlib.suppress(AttributeError, TypeError):
                req.idle_burst_size = burst_size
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
        """Buffer and coalesce if part of an idle burst.

        Returns True if the request was handled (sent via burst flush), or
        False if the caller should send directly with zero overhead.
        """
        was_tracked = self._pending_submits > 0
        if not was_tracked and not self._buf:
            return False
        rem = self._pending_submits
        if rem > 0:
            rem -= 1
            self._pending_submits = rem
        self._send_cb = send_cb
        self._post_flush_cb = post_flush_cb
        done: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        first_in_burst = not self._buf
        self._buf.append((request, done))
        if first_in_burst:
            self._burst_deadline = time.monotonic() + self._max_wait_s
        if rem == 0:
            self._arm_quiet_or_flush()
        elif first_in_burst:
            self._schedule_flush(self._max_wait_s)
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
    expected_burst_size: int = 0,
    quiet_gap_s: float = QUIET_S,
) -> None:
    """Drain burst stragglers when ADD requests wake an idle EngineCore, or come as a burst of
    known size to one that only ends finished requests.

    When ``expected_burst_size > 0`` (stamped by ``IdleBurstCoalescer.flush`` and by the
    Rust API server), returns immediately in 0.000 ms once ``idle_admitted >= expected_burst_size``
    so completed bursts (including ``c=1``) never pay a trailing timeout sleep. Until then it
    waits for the rest, however far apart they come. A step without them costs far more than
    the wait: on one Spark all eight of a group got their first token 7 to 10 s later.
    """
    if not (woke_from_idle or expected_burst_size > 1) or idle_admitted < 1 or not is_running():
        return
    start = time.monotonic()
    admitted = idle_admitted
    expected = expected_burst_size
    while is_running():
        if expected > 0 and admitted >= expected:
            break
        rem = start + (ANNOUNCED_S if expected > admitted else 0.010) - time.monotonic()
        if rem <= 0.0:
            break
        try:
            req = input_queue.get(timeout=rem if expected > admitted else min(quiet_gap_s, rem))
        except queue.Empty:
            break
        if len(req) >= 2 and getattr(req[0], "name", None) == "ADD":
            admitted += 1
            # What EngineCore.preprocess_add_request returned: the request and its wave.
            bs = req[1][0].idle_burst_size
            if bs > expected:
                expected = bs
        handle_request(*req)
        extra = admit_arrivals()
        if isinstance(extra, int) and extra > 0:
            admitted += extra
    waited = time.monotonic() - start
    if expected > 1:
        logger.info(
            "%d of %d requests that arrived together were here after %.1f ms, %d at first; "
            "the engine %s",
            admitted, expected, 1e3 * waited, idle_admitted,
            "was idle" if woke_from_idle else "still ended finished requests",
        )
