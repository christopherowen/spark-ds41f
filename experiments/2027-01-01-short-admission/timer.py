"""Measure idle submission and timer wakeups inside the serving image."""

import asyncio
import statistics
import time
from types import SimpleNamespace

import uvloop
from spark_ds41.scheduler.burst import IdleBurstCoalescer


async def check():
    loop = asyncio.get_running_loop()
    print(type(loop).__module__, type(loop).__qualname__)
    for us in (0, 400, 500, 600, 1000, 1500):
        delays = []
        for _ in range(100):
            ready = loop.create_future()
            start = time.perf_counter_ns()
            loop.call_later(us / 1e6, lambda: ready.set_result(time.perf_counter_ns()))
            delays.append((await ready - start) / 1000)
        print("timer", us, "median", round(statistics.median(delays), 1),
              "early", sum(delay < us for delay in delays))

    client = IdleBurstCoalescer()
    delays = []
    for _ in range(100):
        def send(request):
            delays.append((time.perf_counter_ns() - start) / 1000)
            sent = loop.create_future()
            sent.set_result(None)
            return sent

        assert client.begin_render()
        client.end_render(will_submit=True)
        start = time.perf_counter_ns()
        assert await client.submit(SimpleNamespace(), send)
    print("idle submit median", round(statistics.median(delays), 1),
          "under 400 us", sum(delay < 400 for delay in delays))


if __name__ == "__main__":
    asyncio.run(check())
    uvloop.run(check())
