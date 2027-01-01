"""Unit tests for idle-engine concurrent request burst coalescing."""

from __future__ import annotations

import asyncio
import functools
import queue
import threading
import time
from types import SimpleNamespace

from spark_ds41.scheduler import burst
from spark_ds41.scheduler.burst import IdleBurstCoalescer, drain_idle_burst_queue


def test_no_environment_variable_turns_coalescing_off(monkeypatch):
    monkeypatch.setenv("VLLM_IDLE_BURST_COALESCE_MS", "0")
    monkeypatch.setenv("VLLM_IDLE_BURST_QUIET_MS", "0")
    coalescer = IdleBurstCoalescer()
    assert coalescer.is_open is False
    assert coalescer.begin_render() is True
    assert coalescer.is_open is True


def test_an_untracked_request_is_sent_directly():
    async def run():
        handled = await IdleBurstCoalescer().submit("r0", lambda r: None)
        assert handled is False

    asyncio.run(run())


def test_async_mp_client_single_request_waits_only_the_quiet_gap():
    from vllm.v1.engine.core_client import AsyncMPClient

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


def test_async_mp_client_coalesces_concurrent_burst_and_flushes_together():
    from vllm.v1.engine.core_client import AsyncMPClient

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


def test_async_mp_client_error_in_sibling_render_flushes_waiting_request():
    from vllm.v1.engine.core_client import AsyncMPClient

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


def test_engine_core_proc_drains_an_idle_burst(monkeypatch):
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc

    def add(name: str):  # what the receiving thread queues: the request and its wave
        return EngineCoreRequestType.ADD, (SimpleNamespace(name=name, idle_burst_size=0), 0)

    class FakeProc:
        _process_input_queue = EngineCoreProc._process_input_queue
        _admit_arrivals = EngineCoreProc._admit_arrivals

        def __init__(self):
            self._deferred_inputs = []
            self._reported_idle = False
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
            self.handled.append(payload[0].name)

    # 1) A single request waits only the quiet gap for siblings.
    proc1 = FakeProc()
    proc1.input_queue.put(add("solo"))
    t0 = time.monotonic()
    proc1._process_input_queue()
    assert proc1.handled == ["solo"]
    assert (time.monotonic() - t0) < 0.005

    # 2) A burst of two drains a straggler that arrives inside the gap. The gap is
    #    wider here than in service, so that a slow test host can't miss it.
    monkeypatch.setattr(
        burst,
        "drain_idle_burst_queue",
        functools.partial(drain_idle_burst_queue, quiet_gap_s=0.005),
    )
    proc2 = FakeProc()
    proc2.input_queue.put(add("b0"))
    proc2.input_queue.put(add("b1"))

    def push_straggler():
        time.sleep(0.0004)
        proc2.input_queue.put(add("b2"))

    th = threading.Thread(target=push_straggler)
    th.start()
    proc2._process_input_queue()
    th.join()
    assert proc2.handled == ["b0", "b1", "b2"]

    # 3) So does a single request whose siblings follow back to back.
    proc3 = FakeProc()
    proc3.input_queue.put(add("z0"))

    def push_zmq_sibling():
        time.sleep(0.0003)
        proc3.input_queue.put(add("z1"))
        time.sleep(0.0002)
        proc3.input_queue.put(add("z2"))

    th3 = threading.Thread(target=push_zmq_sibling)
    th3.start()
    proc3._process_input_queue()
    th3.join()
    assert proc3.handled == ["z0", "z1", "z2"]


def test_idle_burst_quiet_hold_catches_staggered_http_arrivals():
    """Requests entering serving.py after req0 reached submit() still join via is_open."""
    from vllm.v1.engine.core_client import AsyncMPClient

    send_times: list[tuple[str, float]] = []

    class FakeClient(AsyncMPClient):
        def __init__(self):
            self.client_index = 0
            self._idle_burst_coalescer = IdleBurstCoalescer(quiet_s=0.002)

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


def test_idle_burst_deadline_cap_flushes_despite_continuous_arrivals():
    sent: list[str] = []

    async def run():
        coalescer = IdleBurstCoalescer(max_wait_s=0.004, quiet_s=0.002)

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


def test_stamped_expected_burst_size_exits_drain_without_trailing_sleep():
    """Completed bursts stamped by IdleBurstCoalescer.flush exit drain_idle_burst_queue
    immediately instead of waiting for quiet_gap_s after the final frame."""
    from types import SimpleNamespace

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
    q.put((add_tag, (SimpleNamespace(name="b1", idle_burst_size=3), 0)))
    q.put((add_tag, (SimpleNamespace(name="b2", idle_burst_size=3), 0)))
    t0 = time.monotonic()
    drain_idle_burst_queue(
        q,
        lambda _t, p: seen.append(p[0].name),
        lambda: 0,
        lambda: True,
        woke_from_idle=True,
        idle_admitted=1,
        expected_burst_size=3,
    )
    assert seen == ["b1", "b2"]
    assert (time.monotonic() - t0) < 0.002


def test_a_burst_of_known_size_waits_for_the_rest_up_to_the_deadline():
    """One Spark with the Rust API server, 2027-01-01: one request of eight came alone to the
    first step in some groups, and all eight got their first token 8 s later."""
    from types import SimpleNamespace

    add_tag = SimpleNamespace(name="ADD")

    def drain(size: int, *gaps: float) -> tuple[list[str], float]:
        q: queue.Queue = queue.Queue()
        seen: list[str] = []

        def send():
            for k, gap in enumerate(gaps):
                time.sleep(gap)
                q.put((add_tag, (SimpleNamespace(name=f"b{k + 1}", idle_burst_size=size), 0)))

        sender = threading.Thread(target=send)
        t0 = time.monotonic()
        sender.start()
        drain_idle_burst_queue(
            q, lambda _t, p: seen.append(p[0].name), lambda: 0, lambda: True,
            woke_from_idle=True, idle_admitted=1, expected_burst_size=size,
        )
        took = time.monotonic() - t0
        sender.join()
        return seen, took

    assert drain(3, 0.002, 0.003)[0] == ["b1", "b2"]  # both gaps are longer than QUIET_S
    assert drain(3, 0.015, 0.020)[0] == ["b1", "b2"]  # the receiving thread had to wait its turn
    seen, took = drain(3, 0.001)  # one of them never comes: its client went away
    assert seen == ["b1"] and 0.009 < took < 0.05


def test_only_smaller_idle_groups_get_time_to_refill(monkeypatch):
    now = 0.0
    monkeypatch.setattr(burst, "time", SimpleNamespace(monotonic=lambda: now))

    async def run():
        nonlocal now
        client = IdleBurstCoalescer()
        delays, sent = [], []
        monkeypatch.setattr(client, "_schedule_flush", delays.append)

        def send(req):
            sent.append((req.index, req.idle_burst_size))
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(None)
            return fut

        async def submit(index):
            assert client.begin_render()
            client.end_render(will_submit=True)
            task = asyncio.create_task(client.submit(SimpleNamespace(index=index), send))
            await asyncio.sleep(0)
            return task

        # No history and consecutive solo requests have the original timing.
        for _ in range(2):
            single = await submit(0)
            assert delays[-1] == burst.QUIET_S
            client.flush()
            assert await single

        first = [await submit(i) for i in range(3)]
        assert delays[-1] == burst.QUIET_S
        client.flush()
        assert all(await asyncio.gather(*first))

        # In a refill the first two requests share one bounded extension.
        a = await submit(0)
        assert abs(delays[-1] - burst.REFILL_S) < 1e-9
        now += 0.0007
        b = await submit(1)
        assert abs(delays[-1] - (burst.REFILL_S - 0.0007)) < 1e-9
        c = await submit(2)
        assert delays[-1] == burst.QUIET_S
        d = await submit(3)
        assert delays[-1] == burst.QUIET_S
        client.flush()
        assert all(await asyncio.gather(a, b, c, d))
        assert sent[-4:] == [(i, 4) for i in range(4)]

        # A smaller group really can end. Its actual size becomes the next
        # hint, and a failed sibling cannot extend the window.
        lone = await submit(0)
        assert client.begin_render()
        now += burst.REFILL_S
        client.end_render(will_submit=False)
        assert delays[-1] == burst.QUIET_S
        client.flush()
        assert await lone and sent[-1] == (0, 1)
        single = await submit(0)
        assert delays[-1] == burst.QUIET_S
        client.flush()
        assert await single
        assert not await client.submit(SimpleNamespace(index=9), send)

    asyncio.run(run())


def test_idle_refill_respects_shorter_burst_deadline(monkeypatch):
    monkeypatch.setattr(burst, "time", SimpleNamespace(monotonic=lambda: 0.0))
    client = IdleBurstCoalescer(max_wait_s=0.001)
    client._previous_size = 2
    client._burst_deadline = 0.001
    delays = []
    monkeypatch.setattr(client, "_schedule_flush", delays.append)
    client._arm_quiet_or_flush()
    assert delays == [0.001]


    assert seen == ["b1"] and 0.9 * burst.ANNOUNCED_S < took < 2 * burst.ANNOUNCED_S
    seen, took = drain(0, 0.001)  # of unknown size: the quiet gap ends it
    assert seen == [] and took < 0.01


class _Engine:
    """The engine's own receiving and waiting, without a model."""

    def __init__(self, busy: bool):
        from vllm.v1.engine.core import EngineCore

        self.busy, self.running = busy, True
        self.mm_receiver_cache = self.request_block_hasher = self.prefix_hash_config = None
        self.vllm_config = SimpleNamespace(
            lora_config=None, watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        )
        self.receive = functools.partial(EngineCore.preprocess_add_request, self)
        self._deferred_inputs: list = []
        self.input_queue: queue.Queue = queue.Queue()
        self.aborts_queue: queue.Queue = queue.Queue()
        self.process_input_queue_block = True
        self._reported_idle = False
        self.reported: list[bool] = []
        self.handled: list[str] = []

    def has_work(self):
        return self.busy or bool(self.handled)

    def is_running(self):
        return self.running

    def _notify_idle_state_callbacks(self):
        pass

    def _report_idle(self, idle: bool):
        self._reported_idle = idle
        self.reported.append(idle)

    def _handle_client_request(self, req_type, payload):
        request, _wave = payload
        self.handled.append(request.request_id)

    def first_step_has(self, size: int) -> list[str]:
        """Three requests as the API server sends them, two of them 20 ms after the first."""
        import numpy as np
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
        from vllm.v1.engine.core import EngineCoreProc
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        def arrive(name: str):
            sent = EngineCoreRequest(
                request_id=name, prompt_token_ids=np.array([1, 2, 3], dtype=np.int32), mm_features=None,
                sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
                arrival_time=0.0, lora_request=None, cache_salt=None,
                data_parallel_rank=None, idle_burst_size=size,
            )
            came = MsgpackDecoder(EngineCoreRequest).decode(MsgpackEncoder().encode(sent))
            self.input_queue.put((EngineCoreRequestType.ADD, self.receive(came)))

        self._admit_arrivals = functools.partial(EngineCoreProc._admit_arrivals, self)
        arrive("b0")
        late = threading.Timer(0.02, lambda: [arrive("b1"), arrive("b2")])
        late.start()
        EngineCoreProc._process_input_queue(self)
        first = list(self.handled)
        late.join()
        return first


def test_the_engine_waits_for_all_requests_that_arrived_together():
    """The size went lost between the message and the queue, and the engine never waited
    (2027-01-01). So these are the engine's own classes, from the message on."""
    idle = _Engine(busy=False)
    assert idle.first_step_has(3) == ["b0", "b1", "b2"]
    assert idle.reported == [True, False]  # and it says that it works again
    assert _Engine(busy=False).first_step_has(0) == ["b0"]


def test_a_burst_waits_for_its_rest_while_finished_requests_are_still_saved():
    """Such an engine has work, so it was never idle, and it stepped with the first request."""
    assert _Engine(busy=True).first_step_has(3) == ["b0", "b1", "b2"]
    # A request to a busy engine waits for nobody.
    assert _Engine(busy=True).first_step_has(0) == ["b0"]
