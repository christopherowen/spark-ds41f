"""The API server gives its memory back after a long request, and only then."""

import asyncio
import subprocess
import sys

import pytest

from spark_ds41 import api_memory

LONG = api_memory.LONG_REQUEST


@pytest.fixture
def given(monkeypatch):
    """The points in ``events`` at which memory was given back."""
    events = []
    monkeypatch.setattr(api_memory, "SETTLE", 0.02)
    monkeypatch.setattr(api_memory, "give_memory_back", lambda: events.append("given back"))
    return events


def serve(events, body, *, chunks=1, pause=0.0, fails=False, kind="http"):
    """One request of ``body`` bytes in ``chunks`` pieces, answered with a pause in the middle."""
    pieces = [{"type": "http.request", "body": b"x" * (body // chunks), "more_body": i + 1 < chunks} for i in range(chunks)]

    async def app(scope, receive, send):
        for _ in range(chunks):
            await receive()
        events.append("encoded")
        if fails:
            raise ValueError("bad request")
        await send({"type": "http.response.start", "status": 200})
        await asyncio.sleep(pause)
        await send({"type": "http.response.body", "body": b"answer"})
        events.append("answered")

    async def run():
        left, sent = iter(pieces), []

        async def receive():
            return next(left)

        async def send(message):
            sent.append(message["type"])

        middleware = api_memory.GiveMemoryBack(app)
        try:
            await middleware({"type": kind}, receive, send)
        finally:
            await asyncio.sleep(0.1)
            middleware._thread.shutdown()
        return sent

    return asyncio.run(run())


def test_a_short_request_leaves_the_memory_alone(given):
    assert serve(given, LONG - 1) == ["http.response.start", "http.response.body"]
    assert given == ["encoded", "answered"]


@pytest.mark.parametrize("chunks", [1, 8])
def test_a_long_request_gives_it_back_once_when_the_answer_is_short(given, chunks):
    assert serve(given, LONG, chunks=chunks) == ["http.response.start", "http.response.body"]
    assert given == ["encoded", "answered", "given back"]


def test_a_streamed_answer_gives_it_back_before_the_engine_reads_the_prompt_and_at_the_end(given):
    serve(given, 4 * LONG, pause=0.1)
    assert given == ["encoded", "given back", "answered", "given back"]


def test_a_refused_request_gives_it_back_too(given):
    with pytest.raises(ValueError, match="bad request"):
        serve(given, LONG, fails=True)
    assert given == ["encoded", "given back"]


def test_other_connections_pass_through(given):
    serve(given, LONG, kind="websocket")
    assert given == ["encoded", "answered"]


def test_a_failure_to_give_it_back_stays_in_the_log(given, monkeypatch, caplog):
    def fail():
        raise OSError("no such file")

    monkeypatch.setattr(api_memory, "give_memory_back", fail)
    assert serve(given, LONG) == ["http.response.start", "http.response.body"]
    assert "could not give its memory back" in caplog.text


@pytest.mark.skipif(sys.platform != "linux", reason="Linux's own number of a process's memory")
def test_what_a_thread_has_freed_goes_back_to_linux():
    """200 MiB in small pieces, freed below one that stays: the C library alone would keep them."""
    program = """
import ctypes, threading
from spark_ds41.api_memory import give_memory_back

libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]

def held():
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")) >> 10

def work():
    pieces = [libc.malloc(100_000) for _ in range(2_000)]
    last = libc.malloc(1_000)
    for piece in pieces:
        libc.memset(piece, 1, 100_000)
    for piece in pieces:
        libc.free(piece)

give_memory_back()
before = held()
thread = threading.Thread(target=work)
thread.start()
thread.join()
kept = held()
give_memory_back()
print(before, kept, held())
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    before, kept, after = map(int, done.stdout.split())
    assert kept - before > 150, "the C library kept nothing, so this test shows nothing"
    assert after - before < 40
