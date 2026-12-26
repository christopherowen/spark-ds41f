# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import functools
from types import SimpleNamespace

import anyio
import pytest
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask, BackgroundTasks

from vllm.entrypoints.serve.utils.api_utils import load_aware_call, with_cancellation


class Request:
    def __init__(self, state=None):
        self.app = SimpleNamespace(
            state=state
            or SimpleNamespace(enable_server_load_tracking=True, server_load_metrics=0)
        )
        self.state = SimpleNamespace()
        self.messages = asyncio.Queue()
        self.listening = asyncio.Event()
        self.listener_closed = asyncio.Event()

    async def receive(self):
        self.listening.set()
        try:
            return await self.messages.get()
        finally:
            # Cleanup may require an await (e.g. an engine abort).
            await asyncio.sleep(0)
            self.listener_closed.set()


def route(func):
    return with_cancellation(load_aware_call(func))


def run_async(test):
    """Run each case in its own loop, including a strict ownership check."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        async def run():
            before = asyncio.all_tasks()
            try:
                return await test(*args, **kwargs)
            finally:
                leaked = [
                    task for task in asyncio.all_tasks() - before if not task.done()
                ]
                for task in leaked:
                    task.cancel()
                await asyncio.gather(*leaked, return_exceptions=True)
                assert not leaked, [task.get_coro().__qualname__ for task in leaked]

        return asyncio.run(run())

    return wrapper


@run_async
@pytest.mark.parametrize("tracking", [False, True])
async def test_outer_cancellation_waits_for_both_children(tracking):
    request = Request()
    request.app.state.enable_server_load_tracking = tracking
    started, closed = asyncio.Event(), asyncio.Event()

    @route
    async def handle(_, raw_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    task = asyncio.create_task(handle(None, request))
    await started.wait()
    await request.listening.wait()
    task.cancel("caller timeout")
    with pytest.raises(asyncio.CancelledError, match="caller timeout"):
        await task
    assert closed.is_set()
    assert request.listener_closed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_disconnect_waits_for_abort_before_returning():
    request = Request()
    started, abort_started, finish_abort, closed = (asyncio.Event() for _ in range(4))

    @route
    async def handle(_, raw_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            abort_started.set()
            await finish_abort.wait()
            closed.set()

    task = asyncio.create_task(handle(None, request))
    await started.wait()
    await request.messages.put({"type": "http.disconnect"})
    await abort_started.wait()
    assert not task.done()
    finish_abort.set()
    assert (await task).body == b""
    assert closed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_cancellation_scope_allows_async_cleanup():
    request = Request()
    started, closed = asyncio.Event(), asyncio.Event()

    @route
    async def handle(_, raw_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    async with anyio.create_task_group() as group:
        group.start_soon(handle, None, request)
        await started.wait()
        await request.listening.wait()
        group.cancel_scope.cancel()
    assert closed.is_set()
    assert request.listener_closed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_listener_error_propagates_and_cleans_handler():
    request = Request()
    closed = asyncio.Event()

    async def receive():
        await asyncio.sleep(0)
        raise OSError("receive failed")

    request.receive = receive

    @route
    async def handle(_, raw_request):
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    with pytest.raises(OSError, match="receive failed"):
        await handle(None, request)
    assert closed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_handler_error_preserved():
    request = Request()
    error = ValueError("invalid input")

    @route
    async def handle(_, raw_request):
        await raw_request.listening.wait()
        raise error

    with pytest.raises(ValueError) as caught:
        await handle(None, request)
    assert caught.value is error
    assert request.listener_closed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_cancelled_handler_cleanup_error_is_retrieved():
    request = Request()
    started = asyncio.Event()
    errors = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: errors.append(context))

    @route
    async def handle(_, raw_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            raise RuntimeError("abort failed")

    try:
        task = asyncio.create_task(handle(None, request))
        await started.wait()
        await request.messages.put({"type": "http.disconnect"})
        assert (await task).body == b""
        assert not errors
        assert request.app.state.server_load_metrics == 0
    finally:
        loop.set_exception_handler(previous)


@run_async
@pytest.mark.parametrize("background", ["none", "single", "multiple"])
@pytest.mark.parametrize("stream", [False, True])
async def test_response_handoff_keeps_background_and_bytes(background, stream):
    request = Request()
    calls = []

    async def record():
        calls.append("existing")

    bg = {
        "none": None,
        "single": BackgroundTask(record),
        "multiple": BackgroundTasks([BackgroundTask(record)]),
    }[background]

    async def chunks():
        yield 'data: {"text":"hello"}\n\n'
        yield "data: [DONE]\n\n"

    response = (
        StreamingResponse(chunks(), background=bg)
        if stream
        else JSONResponse({"text": "hello"}, background=bg)
    )

    @route
    async def handle(_, raw_request):
        await raw_request.listening.wait()
        # Both child tasks complete in the same event-loop turn.
        await raw_request.messages.put({"type": "http.disconnect"})
        return response

    assert await handle(None, request) is response
    assert request.listener_closed.is_set()
    assert request.app.state.server_load_metrics == 1
    if stream:
        assert [chunk async for chunk in response.body_iterator] == [
            'data: {"text":"hello"}\n\n',
            "data: [DONE]\n\n",
        ]
    else:
        assert response.body == b'{"text":"hello"}'
    await response.background()
    assert request.app.state.server_load_metrics == 0
    assert calls == ([] if background == "none" else ["existing"])


@run_async
async def test_four_long_requests_short_traffic_and_immediate_retry():
    state = SimpleNamespace(enable_server_load_tracking=True, server_load_metrics=0)
    active = set()
    starts = {i: asyncio.Event() for i in range(4)}
    requests = [Request(state) for _ in range(4)]
    # No token work is performed: these payloads exercise frontend ownership.
    payload = [[7] * (1048576 - 1024) for _ in range(4)]
    retained = {}

    @route
    async def handle(data, raw_request):
        key, prompt, block = data
        assert key not in active, "retry overlapped abandoned work"
        active.add(key)
        retained[key] = prompt
        try:
            if block:
                starts[key].set()
                await asyncio.Event().wait()
            return JSONResponse({"id": key, "tokens": len(prompt)})
        finally:
            await asyncio.sleep(0)
            active.remove(key)
            del retained[key]

    tasks = [
        asyncio.create_task(handle((i, payload[i], True), r))
        for i, r in enumerate(requests)
    ]
    await asyncio.gather(*(event.wait() for event in starts.values()))
    assert state.server_load_metrics == 4
    for i in range(16):
        response = await handle((100 + i, [1, 2], False), Request(state))
        assert response.status_code == 200
        await response.background()
    assert active == set(range(4))
    tasks[0].cancel()
    tasks[1].cancel()
    for i in (2, 3):
        await requests[i].messages.put({"type": "http.disconnect"})
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(x, asyncio.CancelledError) for x in results[:2])
    assert [r.body for r in results[2:]] == [b"", b""]
    assert not active and not retained
    assert state.server_load_metrics == 0
    for i in range(4):
        response = await handle((i, [7], False), Request(state))
        await response.background()
    assert not active and not retained
    assert state.server_load_metrics == 0


@run_async
async def test_cancel_during_response_handoff_releases_load():
    request = Request()
    cleanup_started = asyncio.Event()
    finish_cleanup = asyncio.Event()
    cleanup_closed = asyncio.Event()

    async def receive():
        request.listening.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await finish_cleanup.wait()
            cleanup_closed.set()

    request.receive = receive

    @route
    async def handle(_, raw_request):
        await raw_request.listening.wait()
        return JSONResponse({"ok": True})

    task = asyncio.create_task(handle(None, request))
    await cleanup_started.wait()
    task.cancel()
    try:
        await asyncio.sleep(0)
        assert not task.done()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleanup_closed.is_set()
        assert request.app.state.server_load_metrics == 0
    finally:
        finish_cleanup.set()
        await asyncio.gather(task, return_exceptions=True)


@run_async
@pytest.mark.parametrize("repeats", [1, 3])
async def test_repeated_cancellation_waits_for_abort(repeats):
    request = Request()
    started, abort_started, finish_abort, closed = (asyncio.Event() for _ in range(4))

    @route
    async def handle(_, raw_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            abort_started.set()
            await finish_abort.wait()
            closed.set()

    parent = asyncio.create_task(handle(None, request))
    await started.wait()
    await request.listening.wait()
    parent.cancel("first timeout")
    await abort_started.wait()
    for i in range(repeats):
        parent.cancel(f"repeat timeout {i}")
        await asyncio.sleep(0)
    try:
        await asyncio.sleep(0.01)
        assert not parent.done(), "second cancellation interrupted owned abort cleanup"
        finish_abort.set()
        with pytest.raises(asyncio.CancelledError):
            await parent
        assert closed.is_set()
        assert request.listener_closed.is_set()
        assert request.app.state.server_load_metrics == 0
    finally:
        finish_abort.set()
        await asyncio.gather(parent, return_exceptions=True)


@run_async
async def test_repeated_cancellation_during_response_handoff():
    from fastapi.responses import JSONResponse

    request = Request()
    cleanup_started, finish_cleanup, closed = (asyncio.Event() for _ in range(3))

    async def receive():
        request.listening.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await finish_cleanup.wait()
            closed.set()

    request.receive = receive

    @route
    async def handle(_, raw_request):
        await raw_request.listening.wait()
        return JSONResponse({"ok": True})

    parent = asyncio.create_task(handle(None, request))
    await cleanup_started.wait()
    try:
        for i in range(3):
            parent.cancel(f"handoff timeout {i}")
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert not parent.done()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await parent
        assert closed.is_set()
        assert request.app.state.server_load_metrics == 0
    finally:
        finish_cleanup.set()
        await asyncio.gather(parent, return_exceptions=True)


@pytest.mark.parametrize(
    "env_val, arg_val, disabled_flag, expected",
    [
        (None, None, False, 15.0),
        (None, 0, False, 15.0),
        (None, 25, False, 25.0),
        (None, -1, False, 0.0),
        (None, 15, True, 0.0),
        ("0.05", 25, False, 0.05),
        ("0", 25, False, 0.0),
        ("-5", None, False, 0.0),
        ("inf", None, False, 0.0),
        ("invalid", None, False, 0.0),
    ],
)
def test_sse_keep_alive_interval_resolution(
    monkeypatch, env_val, arg_val, disabled_flag, expected
):
    from vllm.entrypoints.serve.utils.sse_keep_alive import (
        get_sse_keep_alive_interval,
        with_sse_keep_alive,
    )

    monkeypatch.delenv("VLLM_SSE_KEEPALIVE_INTERVAL_S", raising=False)
    monkeypatch.delenv("VLLM_SSE_KEEP_ALIVE_INTERVAL", raising=False)
    if env_val is not None:
        monkeypatch.setenv("VLLM_SSE_KEEPALIVE_INTERVAL_S", env_val)

    args = SimpleNamespace(
        sse_keep_alive_interval=arg_val,
        sse_keep_alive_disabled=disabled_flag,
    )
    req = Request(SimpleNamespace(args=args))
    interval = get_sse_keep_alive_interval(req)
    assert interval == expected

    async def dummy():
        yield "data: ok\n\n"

    g = dummy()
    wrapped = with_sse_keep_alive(g, interval)
    if expected == 0.0:
        assert wrapped is g
    else:
        assert wrapped is not g
    asyncio.run(wrapped.aclose())


@run_async
async def test_sse_keep_alive_long_prefill_cadence_and_openai_parser():
    import json
    from vllm.entrypoints.serve.utils.sse_keep_alive import (
        SSE_KEEP_ALIVE_COMMENT,
        with_sse_keep_alive,
    )

    prefill_done = asyncio.Event()
    entries = 0
    heartbeats = 0

    async def simulated_chat_stream():
        nonlocal entries
        entries += 1
        await prefill_done.wait()
        # Synchronous role chunk followed immediately by first content chunk
        yield 'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n'
        yield 'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
        await asyncio.sleep(0)
        yield 'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    raw_frames = []
    async for frame in with_sse_keep_alive(simulated_chat_stream(), 0.01):
        raw_frames.append(frame)
        if frame == SSE_KEEP_ALIVE_COMMENT:
            heartbeats += 1
            if heartbeats >= 3:
                prefill_done.set()

    # The underlying generator was entered once and never cancelled during prefill
    assert entries == 1
    assert heartbeats >= 3
    assert raw_frames[:heartbeats] == [SSE_KEEP_ALIVE_COMMENT] * heartbeats

    # Standard WhatWG / OpenAI SSE parser ignores comment lines starting with ':'
    parsed_events = []
    done_received = False
    raw_stream = "".join(raw_frames)
    for block in raw_stream.split("\n\n"):
        if not block:
            continue
        data_lines = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if not data_lines:
            continue
        payload = "\n".join(data_lines)
        if payload == "[DONE]":
            done_received = True
        else:
            parsed_events.append(json.loads(payload))

    assert done_received
    assert len(parsed_events) == 3
    text = "".join(
         ev["choices"][0]["delta"].get("content", "") for ev in parsed_events
    )
    assert text == "Hello world"


@run_async
@pytest.mark.parametrize("interval", [0.0, 10.0])
async def test_streaming_disconnect_during_prefill_completes_async_abort(interval):
    from vllm.entrypoints.serve.utils.sse_keep_alive import with_sse_keep_alive

    request = Request()
    started = asyncio.Event()
    abort_entered = asyncio.Event()
    abort_completed = asyncio.Event()

    async def stream_gen():
        started.set()
        try:
            await asyncio.Event().wait()
            yield "data: never\n\n"
        finally:
            abort_entered.set()
            # Simulate multi-turn async EngineCore abort notification under
            # Starlette's cancelled AnyIO task group.
            with anyio.CancelScope(shield=True):
                await asyncio.sleep(0)
                await asyncio.sleep(0.01)
                abort_completed.set()

    @route
    async def handle(_, raw_request):
        return StreamingResponse(
            content=with_sse_keep_alive(stream_gen(), interval),
            media_type="text/event-stream",
        )

    response = await handle(None, request)
    assert request.app.state.server_load_metrics == 1

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        receive,
        send,
    )
    assert abort_entered.is_set()
    assert abort_completed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
@pytest.mark.parametrize("mode", ["keepalive_send", "chunk_send"])
async def test_streaming_disconnect_during_send_completes_abort(mode):
    from vllm.entrypoints.serve.utils.sse_keep_alive import (
        SSE_KEEP_ALIVE_COMMENT,
        with_sse_keep_alive,
    )

    request = Request()
    disconnect = asyncio.Event()
    abort_completed = asyncio.Event()

    async def stream_gen():
        try:
            if mode == "chunk_send":
                yield 'data: {"text":"first"}\n\n'
            await asyncio.Event().wait()
            yield "data: never\n\n"
        finally:
            with anyio.CancelScope(shield=True):
                await asyncio.sleep(0.01)
                abort_completed.set()

    @route
    async def handle(_, raw_request):
        interval = 0.01 if mode == "keepalive_send" else 10.0
        return StreamingResponse(
            content=with_sse_keep_alive(stream_gen(), interval),
            media_type="text/event-stream",
        )

    response = await handle(None, request)
    assert request.app.state.server_load_metrics == 1

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            target = (
                SSE_KEEP_ALIVE_COMMENT.encode()
                if mode == "keepalive_send"
                else b"first"
            )
            if target in message["body"]:
                disconnect.set()
                await asyncio.Event().wait()

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        receive,
        send,
    )
    assert abort_completed.is_set()
    assert request.app.state.server_load_metrics == 0


@run_async
async def test_streaming_repeated_cancellation_during_abort_cleanup():
    from vllm.entrypoints.serve.utils.sse_keep_alive import with_sse_keep_alive

    started = asyncio.Event()
    abort_started = asyncio.Event()
    finish_abort = asyncio.Event()
    abort_completed = asyncio.Event()

    async def stream_gen():
        started.set()
        try:
            await asyncio.Event().wait()
            yield "data: never\n\n"
        finally:
            abort_started.set()
            await finish_abort.wait()
            abort_completed.set()

    wrapped = with_sse_keep_alive(stream_gen(), 10.0)
    consumer = asyncio.create_task(anext(wrapped))
    await started.wait()
    consumer.cancel("first disconnect")
    await abort_started.wait()
    try:
        for i in range(3):
            consumer.cancel(f"repeat cancel {i}")
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert not consumer.done(), "repeated cancel interrupted stream abort cleanup"
        finish_abort.set()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert abort_completed.is_set()
    finally:
        finish_abort.set()
        await asyncio.gather(consumer, return_exceptions=True)


@run_async
@pytest.mark.parametrize("interval", [0.0, 0.01, 10.0])
async def test_async_llm_generate_streaming_disconnect_aborts_engine_core(interval):
    import time
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.entrypoints.serve.utils.sse_keep_alive import (
        SSE_KEEP_ALIVE_COMMENT,
        with_sse_keep_alive,
    )

    submitted_event = asyncio.Event()
    abort_completed = asyncio.Event()
    aborted_ids = []

    class SlowAbortCore:
        def __init__(self):
            self.resources = SimpleNamespace(engine_dead=False)

        async def add_request_async(self, req):
            submitted_event.set()

        async def abort_requests_async(self, request_ids):
            # Multi-turn ZMQ send inside Starlette's cancelled AnyIO scope
            await asyncio.sleep(0)
            await asyncio.sleep(0.01)
            aborted_ids.extend(request_ids)
            abort_completed.set()

        def shutdown(self, timeout=None):
            pass

    llm = AsyncLLM.__new__(AsyncLLM)
    llm.engine_core = SlowAbortCore()
    llm.output_processor = OutputProcessor(None, collect_stats=False)
    llm.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=None, max_num_queued_tokens=None
    )
    llm.admission_stats = None
    llm.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        parallel_config=SimpleNamespace(enable_fault_tolerance=False),
    )
    llm.log_requests = False
    llm.output_handler = None
    llm._run_output_handler = lambda: None
    llm._request_stall_warning_s = 0
    llm._log_request_timeline = False

    async def _noop_ensure_loaded(_lora_request):
        return None

    llm._dp_lora_manager = SimpleNamespace(ensure_loaded=_noop_ensure_loaded)

    def assign_request_id(req):
        req.external_req_id = req.request_id
        req.request_id = f"{req.request_id}-internal"

    llm.input_processor = SimpleNamespace(
        assign_request_id=assign_request_id,
        apply_watermarking=lambda *a, **kw: None,
        resolve_watermarking=lambda *a, **kw: None,
    )

    core_req = EngineCoreRequest(
        request_id="req-1m-prefill",
        prompt_token_ids=[1] * 1024,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=16, detokenize=False),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )

    async def sse_adapter():
        async for out in llm.generate(
            core_req, core_req.sampling_params, core_req.request_id
        ):
            yield f"data: {out.request_id}\n\n"

    request = Request()

    @route
    async def handle(_, raw_request):
        return StreamingResponse(
            content=with_sse_keep_alive(sse_adapter(), interval),
            media_type="text/event-stream",
        )

    response = await handle(None, request)
    assert request.app.state.server_load_metrics == 1

    ready_to_disconnect = asyncio.Event()

    async def receive():
        await submitted_event.wait()
        if interval == 0.01:
            await ready_to_disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if (
            interval == 0.01
            and message["type"] == "http.response.body"
            and SSE_KEEP_ALIVE_COMMENT.encode() in message["body"]
        ):
            ready_to_disconnect.set()

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        receive,
        send,
    )
    assert abort_completed.is_set()
    assert aborted_ids == ["req-1m-prefill-internal"]
    assert not llm.output_processor.request_states
    assert request.app.state.server_load_metrics == 0


@run_async
@pytest.mark.parametrize(
    "endpoint",
    ["chat_completion", "completion", "responses", "anthropic_messages"],
)
async def test_openai_and_anthropic_routers_wrap_stream_with_sse_keep_alive(
    endpoint, monkeypatch
):
    from vllm.entrypoints.anthropic.api_router import create_messages
    from vllm.entrypoints.openai.chat_completion.api_router import (
        create_chat_completion,
    )
    from vllm.entrypoints.openai.completion.api_router import create_completion
    from vllm.entrypoints.openai.responses.api_router import create_responses
    from vllm.entrypoints.serve.utils.sse_keep_alive import SSE_KEEP_ALIVE_COMMENT

    monkeypatch.setenv("VLLM_SSE_KEEPALIVE_INTERVAL_S", "0.01")

    async def slow_prefill_stream():
        await asyncio.sleep(0.025)
        if endpoint == "responses":
            yield SimpleNamespace(
                type="response.output_text.delta",
                model_dump_json=lambda **kwargs: '{"id":"tok-1"}',
            )
        else:
            yield 'data: {"id":"tok-1"}\n\n'
            yield "data: [DONE]\n\n"

    request = Request()
    request.headers = {}

    if endpoint == "chat_completion":
        request.app.state.openai_serving_chat = SimpleNamespace(
            create_chat_completion=lambda req, raw: asyncio.sleep(
                0, result=slow_prefill_stream()
            )
        )
        route_fn = create_chat_completion
    elif endpoint == "completion":
        request.app.state.openai_serving_completion = SimpleNamespace(
            create_completion=lambda req, raw: asyncio.sleep(
                0, result=slow_prefill_stream()
            )
        )
        route_fn = create_completion
    elif endpoint == "responses":
        request.app.state.openai_serving_responses = SimpleNamespace(
            create_responses=lambda req, raw: asyncio.sleep(
                0, result=slow_prefill_stream()
            )
        )
        route_fn = create_responses
    else:
        request.app.state.anthropic_serving_messages = SimpleNamespace(
            create_messages=lambda req, raw: asyncio.sleep(
                0, result=slow_prefill_stream()
            )
        )
        route_fn = create_messages

    response = await route_fn(SimpleNamespace(), request)
    assert request.app.state.server_load_metrics == 1

    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk if isinstance(chunk, str) else chunk.decode())

    await response.body_iterator.aclose()
    assert SSE_KEEP_ALIVE_COMMENT in chunks
    data_chunks = [c for c in chunks if not c.startswith(":")]
    if endpoint == "responses":
        assert data_chunks == [
            'event: response.output_text.delta\ndata: {"id":"tok-1"}\n\n'
        ]
    else:
        assert data_chunks == ['data: {"id":"tok-1"}\n\n', "data: [DONE]\n\n"]
