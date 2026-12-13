"""Generic idle-engine concurrent request burst coalescing.

Controlled by two runtime configuration variables (both default ``0`` = disabled):
- ``VLLM_IDLE_BURST_COALESCE_MS``: maximum coalesce window (ms) from the first
  buffered request before flushing the burst to EngineCore.
- ``VLLM_IDLE_BURST_QUIET_MS``: optional quiet-gap hold (ms) after in-flight
  idle renders reach zero, so concurrent HTTP requests still passing through
  request parsing/validation join the same wave before EngineCore wakes up.

When enabled, concurrent requests that enter rendering while the engine is idle
(or while an idle burst is still open before its first ZMQ flush) are flushed
together in one back-to-back ZMQ burst instead of waking EngineCore on the
first request and stranding its siblings behind a 1-request prefill step.

Busy-engine traffic always bypasses the coalescer with 0.000 ms added latency.
When ``VLLM_IDLE_BURST_QUIET_MS`` is 0, single-request traffic (c=1) also
bypasses buffering with 0.000 ms added latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import time
from collections.abc import Callable
from typing import Any

from spark_ds41.cluster_features import get_scheduler_features

_CONFIGURED_COALESCE_S: float | None = None
_CONFIGURED_QUIET_S: float | None = None


def _env_ms_to_s(name: str) -> float:
    raw = os.environ.get(name, "0").strip()
    if not raw:
        return 0.0
    try:
        ms = float(raw)
    except ValueError:
        return 0.0
    return max(0.0, ms) / 1000.0


def configure_from_vllm_config(vllm_config: Any) -> None:
    """Configure idle burst coalescing from ``vllm_config.additional_config``."""
    global _CONFIGURED_COALESCE_S, _CONFIGURED_QUIET_S
    sched = get_scheduler_features(vllm_config)
    _CONFIGURED_COALESCE_S = (
        max(0.0, sched.idle_burst_coalesce_ms) / 1000.0
        if sched.idle_burst_coalesce_ms is not None
        else None
    )
    _CONFIGURED_QUIET_S = (
        max(0.0, sched.idle_burst_quiet_ms) / 1000.0
        if sched.idle_burst_quiet_ms is not None
        else None
    )


def idle_burst_coalesce_s(vllm_config: Any = None) -> float:
    """Return configured idle burst coalesce cap in seconds (0.0 = disabled)."""
    if vllm_config is not None:
        sched = get_scheduler_features(vllm_config)
        if sched.idle_burst_coalesce_ms is not None:
            return max(0.0, sched.idle_burst_coalesce_ms) / 1000.0
    elif _CONFIGURED_COALESCE_S is not None:
        return _CONFIGURED_COALESCE_S
    else:
        sched = get_scheduler_features()
        if sched.idle_burst_coalesce_ms is not None:
            return max(0.0, sched.idle_burst_coalesce_ms) / 1000.0
    return _env_ms_to_s("VLLM_IDLE_BURST_COALESCE_MS")


def idle_burst_quiet_s(vllm_config: Any = None) -> float:
    """Return configured idle burst quiet-gap hold in seconds (0.0 = disabled)."""
    if vllm_config is not None:
        sched = get_scheduler_features(vllm_config)
        if sched.idle_burst_quiet_ms is not None:
            return max(0.0, sched.idle_burst_quiet_ms) / 1000.0
    elif _CONFIGURED_QUIET_S is not None:
        return _CONFIGURED_QUIET_S
    else:
        sched = get_scheduler_features()
        if sched.idle_burst_quiet_ms is not None:
            return max(0.0, sched.idle_burst_quiet_ms) / 1000.0
    return _env_ms_to_s("VLLM_IDLE_BURST_QUIET_MS")


class IdleBurstCoalescer:
    """Coalesces concurrent idle-engine request submissions on AsyncMPClient."""

    def __init__(
        self,
        max_wait_s: float | None = None,
        quiet_s: float | None = None,
    ) -> None:
        self._max_wait_s_override = max_wait_s
        self._quiet_s_override = quiet_s
        self._pending_submits: int = 0
        self._buf: list[tuple[Any, asyncio.Future[Any]]] = []
        self._burst_deadline: float | None = None
        self._flush_handle: asyncio.TimerHandle | None = None
        self._send_cb: Callable[[Any], Any] | None = None
        self._post_flush_cb: Callable[[], None] | None = None

    def max_wait_s(self) -> float:
        if self._max_wait_s_override is not None:
            return max(0.0, self._max_wait_s_override)
        return idle_burst_coalesce_s()

    def quiet_s(self) -> float:
        if self._quiet_s_override is not None:
            return max(0.0, self._quiet_s_override)
        return idle_burst_quiet_s()

    @property
    def is_open(self) -> bool:
        """True while an idle burst is still collecting before its ZMQ flush."""
        return bool(self._buf) or self._pending_submits > 0

    def begin_render(self) -> bool:
        if self.max_wait_s() <= 0.0:
            return False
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
        quiet = self.quiet_s()
        if quiet <= 0.0:
            self.flush()
            return
        deadline = self._burst_deadline
        if deadline is None:
            self.flush()
            return
        rem_deadline = deadline - time.monotonic()
        if rem_deadline <= 0.0:
            self.flush()
            return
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
        max_wait = self.max_wait_s()
        if max_wait <= 0.0 and not self._buf:
            self._pending_submits = 0
            return False
        was_tracked = self._pending_submits > 0
        if not was_tracked and not self._buf:
            return False
        rem = self._pending_submits
        if rem > 0:
            rem -= 1
            self._pending_submits = rem
        quiet = self.quiet_s()
        if rem == 0 and not self._buf and quiet <= 0.0:
            return False
        self._send_cb = send_cb
        self._post_flush_cb = post_flush_cb
        done: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        first_in_burst = not self._buf
        self._buf.append((request, done))
        if first_in_burst:
            self._burst_deadline = time.monotonic() + max_wait
        if rem == 0:
            self._arm_quiet_or_flush()
        elif first_in_burst:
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
    expected_burst_size: int = 0,
    max_wait_s: float | None = None,
    quiet_gap_s: float | None = None,
) -> None:
    """Drain burst stragglers when ADD requests wake an idle EngineCore.

    When ``expected_burst_size > 0`` (stamped by ``IdleBurstCoalescer.flush``),
    returns immediately in 0.000 ms once ``idle_admitted >= expected_burst_size``
    so completed bursts (including ``c=1``) never pay a trailing timeout sleep.
    """
    if not (woke_from_idle and idle_admitted >= 1 and is_running()):
        return
    if expected_burst_size > 0 and idle_admitted >= expected_burst_size:
        return
    cap_s = idle_burst_coalesce_s() if max_wait_s is None else max(0.0, max_wait_s)
    if cap_s <= 0.0:
        return
    env_quiet_s = idle_burst_quiet_s() if quiet_gap_s is None else max(0.0, quiet_gap_s)
    if idle_admitted < 2 and env_quiet_s <= 0.0 and expected_burst_size < 2:
        return
    gap_s = env_quiet_s if quiet_gap_s is None else max(0.0, quiet_gap_s)
    if gap_s <= 0.0 and idle_admitted < 2 and expected_burst_size < 2:
        return
    deadline = time.monotonic() + min(cap_s, 0.010)
    admitted = idle_admitted
    expected = expected_burst_size
    while is_running():
        if expected > 0 and admitted >= expected:
            break
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        try:
            req = input_queue.get(timeout=min(gap_s, rem))
        except queue.Empty:
            break
        if len(req) >= 2 and getattr(req[0], "name", None) == "ADD":
            admitted += 1
            bs = int(getattr(req[1], "idle_burst_size", 0) or 0)
            if bs > expected:
                expected = bs
        handle_request(*req)
        extra = admit_arrivals()
        if isinstance(extra, int) and extra > 0:
            admitted += extra
