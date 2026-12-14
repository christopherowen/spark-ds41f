"""Unit tests for config-driven idle-engine concurrent request burst coalescing."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from types import SimpleNamespace

from spark_ds41.scheduler.burst import (
    IdleBurstCoalescer,
    drain_idle_burst_queue,
    idle_burst_coalesce_s,
    idle_burst_quiet_s,
)


def test_idle_burst_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_IDLE_BURST_COALESCE_MS", raising=False)
    monkeypatch.delenv("VLLM_IDLE_BURST_QUIET_MS", raising=False)
    assert idle_burst_coalesce_s() == 0.0
    assert idle_burst_quiet_s() == 0.0
    coalescer = IdleBurstCoalescer()
    assert coalescer.is_open is False
    assert coalescer.begin_render() is False

    async def run():
        handled = await coalescer.submit("r0", lambda r: None)
        assert handled is False

    asyncio.run(run())


def test_async_mp_client_single_request_bypasses_burst_buffer(monkeypatch):
    from vllm.v1.engine.core_client import AsyncMPClient

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "5")
    sent: list[str] = []

    class FakeClient(AsyncMPClient):
        def __init__(self):
            self.client_index = 0

        def _send_input(self, req_type, req, engine=None):
            sent.append(req.request_id)
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        def _ensure_output_queue_task(self):
            pass

    async def run():
        cli = FakeClient()
        cli.begin_idle_burst_render()
        cli.end_idle_burst_render(will_submit=True)
        req = SimpleNamespace(request_id="r0", client_index=0, prompt_token_ids=None)
        t0 = time.monotonic()
        await cli.add_request_async(req)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert sent == ["r0"]
        assert elapsed_ms < 2.0

    asyncio.run(run())


def test_async_mp_client_coalesces_concurrent_burst_and_flushes_together(monkeypatch):
    from vllm.v1.engine.core_client import AsyncMPClient

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "5")
    send_times: list[tuple[str, float]] = []

    class FakeClient(AsyncMPClient):
        def __init__(self):
            self.client_index = 0

        def _send_input(self, req_type, req, engine=None):
            send_times.append((req.request_id, time.monotonic()))
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        def _ensure_output_queue_task(self):
            pass

    async def run():
        cli = FakeClient()
        for _ in range(4):
            cli.begin_idle_burst_render()

        async def submit(idx: int, delay_s: float):
            await asyncio.sleep(delay_s)
            cli.end_idle_burst_render(will_submit=True)
            req = SimpleNamespace(
                request_id=f"r{idx}", client_index=0, prompt_token_ids=None
            )
            await cli.add_request_async(req)

        await asyncio.gather(
            submit(0, 0.000),
            submit(1, 0.001),
            submit(2, 0.002),
            submit(3, 0.003),
        )
        assert [rid for rid, _ in send_times] == ["r0", "r1", "r2", "r3"]
        spread_ms = (send_times[-1][1] - send_times[0][1]) * 1000.0
        assert spread_ms < 0.5, f"expected back-to-back burst flush, got {spread_ms:.3f} ms"

    asyncio.run(run())


def test_async_mp_client_error_in_sibling_render_flushes_waiting_request(monkeypatch):
    from vllm.v1.engine.core_client import AsyncMPClient

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "5")
    sent: list[str] = []

    class FakeClient(AsyncMPClient):
        def __init__(self):
            self.client_index = 0

        def _send_input(self, req_type, req, engine=None):
            sent.append(req.request_id)
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        def _ensure_output_queue_task(self):
            pass

    async def run():
        cli = FakeClient()
        cli.begin_idle_burst_render()
        cli.begin_idle_burst_render()

        async def req0():
            cli.end_idle_burst_render(will_submit=True)
            req = SimpleNamespace(request_id="r0", client_index=0, prompt_token_ids=None)
            await cli.add_request_async(req)

        async def req1_fails():
            await asyncio.sleep(0.001)
            cli.end_idle_burst_render(will_submit=False)

        await asyncio.gather(req0(), req1_fails())
        assert sent == ["r0"]

    asyncio.run(run())


def test_engine_core_proc_idle_burst_drain_and_single_request_fast_path(monkeypatch):
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "5")

    class FakeProc:
        _process_input_queue = EngineCoreProc._process_input_queue
        _admit_arrivals = EngineCoreProc._admit_arrivals

        def __init__(self):
            self._deferred_inputs = []
            self.input_queue: queue.Queue = queue.Queue()
            self.aborts_queue: queue.Queue = queue.Queue()
            self.process_input_queue_block = True
            self.handled: list[str] = []

        def has_work(self):
            return bool(self.handled)

        def is_running(self):
            return True

        def _notify_idle_state_callbacks(self):
            pass

        def _report_idle(self, is_idle: bool):
            pass

        def _handle_client_request(self, req_type, payload):
            self.handled.append(payload)

    # 1) Single request wakes idle engine with zero follow-up wait.
    proc1 = FakeProc()
    proc1.input_queue.put((EngineCoreRequestType.ADD, "solo"))
    t0 = time.monotonic()
    proc1._process_input_queue()
    assert proc1.handled == ["solo"]
    assert (time.monotonic() - t0) < 0.0015

    # 2) Burst (>= 2 ADD) with explicit VLLM_IDLE_BURST_QUIET_MS drains a straggler
    #    arriving 0.4 ms later without enforcing a 1 ms floor when quiet=0.
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "1.0")
    proc2 = FakeProc()
    proc2.input_queue.put((EngineCoreRequestType.ADD, "b0"))
    proc2.input_queue.put((EngineCoreRequestType.ADD, "b1"))

    def push_straggler():
        time.sleep(0.0004)
        proc2.input_queue.put((EngineCoreRequestType.ADD, "b2"))

    th = threading.Thread(target=push_straggler)
    th.start()
    proc2._process_input_queue()
    th.join()
    assert proc2.handled == ["b0", "b1", "b2"]
    monkeypatch.delenv("VLLM_IDLE_BURST_QUIET_MS", raising=False)

    # 3) Disabled config skips drain even for >= 2 ADD requests.
    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "0")
    monkeypatch.delenv("VLLM_IDLE_BURST_QUIET_MS", raising=False)
    q3: queue.Queue = queue.Queue()
    seen: list[str] = []
    t0 = time.monotonic()
    drain_idle_burst_queue(
        q3,
        lambda _t, p: seen.append(p),
        lambda: 0,
        lambda: True,
        woke_from_idle=True,
        idle_admitted=2,
    )
    assert seen == []
    assert (time.monotonic() - t0) < 0.001

    # 4) With VLLM_IDLE_BURST_QUIET_MS > 0, waking on 1 ADD still catches
    #    a back-to-back ZMQ sibling arriving 0.3 ms later.
    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "20")
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "1.5")
    proc4 = FakeProc()
    proc4.input_queue.put((EngineCoreRequestType.ADD, "z0"))

    def push_zmq_sibling():
        time.sleep(0.0003)
        proc4.input_queue.put((EngineCoreRequestType.ADD, "z1"))
        time.sleep(0.0002)
        proc4.input_queue.put((EngineCoreRequestType.ADD, "z2"))

    th4 = threading.Thread(target=push_zmq_sibling)
    th4.start()
    proc4._process_input_queue()
    th4.join()
    assert proc4.handled == ["z0", "z1", "z2"]


def test_idle_burst_quiet_hold_catches_staggered_http_arrivals(monkeypatch):
    """Requests entering serving.py after req0 reached submit() still join via is_open."""
    from vllm.v1.engine.core_client import AsyncMPClient

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "20")
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "2.0")
    send_times: list[tuple[str, float]] = []

    class FakeClient(AsyncMPClient):
        def __init__(self):
            self.client_index = 0

        def _send_input(self, req_type, req, engine=None):
            send_times.append((req.request_id, time.monotonic()))
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        def _ensure_output_queue_task(self):
            pass

    async def run():
        cli = FakeClient()
        has_unfinished = False

        async def handle_http_req(idx: int, arrive_s: float, render_s: float):
            nonlocal has_unfinished
            await asyncio.sleep(arrive_s)
            tracked = (
                (not has_unfinished or cli.is_idle_burst_open())
                and cli.begin_idle_burst_render()
            )
            await asyncio.sleep(render_s)
            if tracked:
                cli.end_idle_burst_render(will_submit=True)
            has_unfinished = True
            req = SimpleNamespace(
                request_id=f"r{idx}", client_index=0, prompt_token_ids=None
            )
            await cli.add_request_async(req)

        # Simulate c=16 staggered arrivals 0.3 ms apart (req0 finishes rendering
        # and marks has_unfinished=True before req1..req15 even enter serving.py).
        await asyncio.gather(
            *(handle_http_req(i, i * 0.0003, 0.0002) for i in range(16))
        )
        assert [rid for rid, _ in send_times] == [f"r{i}" for i in range(16)]
        spread_ms = (send_times[-1][1] - send_times[0][1]) * 1000.0
        assert spread_ms < 0.8, f"expected single atomic flush, got {spread_ms:.3f} ms"
        assert cli.is_idle_burst_open() is False

        # Subsequent busy-engine request must bypass coalescer with ~0 ms overhead.
        send_times.clear()
        t0 = time.monotonic()
        await handle_http_req(99, 0.0, 0.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert [rid for rid, _ in send_times] == ["r99"]
        assert elapsed_ms < 0.8, f"busy-engine request waited {elapsed_ms:.3f} ms"

    asyncio.run(run())


def test_idle_burst_deadline_cap_flushes_despite_continuous_arrivals(monkeypatch):
    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "4")
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "2")
    sent: list[str] = []

    async def run():
        coalescer = IdleBurstCoalescer()

        def send_cb(req):
            sent.append(req)
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        assert coalescer.begin_render() is True
        t0 = time.monotonic()

        async def submit_one(name: str, delay_s: float):
            await asyncio.sleep(delay_s)
            if name != "r0":
                coalescer.begin_render()
            handled = await coalescer.submit(name, send_cb)
            if not handled:
                await send_cb(name)

        await asyncio.gather(
            submit_one("r0", 0.0),
            submit_one("r1", 0.001),
            submit_one("r2", 0.002),
            submit_one("r3", 0.008),
        )
        assert set(sent) == {"r0", "r1", "r2", "r3"}
        # r0..r2 must have flushed at the 4 ms cap before r3 arrived at 8 ms.
        assert sent[:3] == ["r0", "r1", "r2"]
        assert (time.monotonic() - t0) >= 0.008

    asyncio.run(run())


def test_stamped_expected_burst_size_exits_drain_without_trailing_sleep(monkeypatch):
    """Completed bursts stamped by IdleBurstCoalescer.flush exit drain_idle_burst_queue
    immediately instead of waiting for quiet_gap_s after the final frame."""
    from types import SimpleNamespace

    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "20")
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "5")
    q: queue.Queue = queue.Queue()
    seen: list[str] = []

    # 1. c=1 stamped burst (expected_burst_size=1, idle_admitted=1) exits in ~0 ms.
    t0 = time.monotonic()
    drain_idle_burst_queue(
        q,
        lambda _t, p: seen.append(p.name),
        lambda: 0,
        lambda: True,
        woke_from_idle=True,
        idle_admitted=1,
        expected_burst_size=1,
    )
    assert seen == []
    assert (time.monotonic() - t0) < 0.001

    # 2. 3-request burst where frame #2 and #3 are queued exits right after frame #3.
    add_tag = SimpleNamespace(name="ADD")
    q.put((add_tag, SimpleNamespace(name="b1", idle_burst_size=3)))
    q.put((add_tag, SimpleNamespace(name="b2", idle_burst_size=3)))
    t0 = time.monotonic()
    drain_idle_burst_queue(
        q,
        lambda _t, p: seen.append(p.name),
        lambda: 0,
        lambda: True,
        woke_from_idle=True,
        idle_admitted=1,
        expected_burst_size=3,
    )
    assert seen == ["b1", "b2"]
    assert (time.monotonic() - t0) < 0.002
