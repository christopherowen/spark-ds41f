#!/usr/bin/env python3
"""One GPU: does a chained (PDL) reader see its writer's output when an event wait stands between them?

    python3 pdl_event.py            in the image, with the package on PYTHONPATH

A slow writer begins with chain() (waits, then lets the next kernel launch at once) and fills a buffer. A reader that
also begins with chain() copies it. Between the two launches there is nothing, a wait on another stream's event, or
that wait after the reader's stream was synchronised. Counts the elements the reader took before they were written.
"""
import json, sys
import torch, tilelang, tilelang.language as T
from spark_ds41.tilelang import pdl

N, SPIN = 1 << 16, 1 << 12


def writer(spin):
    @tilelang.jit
    def build():
        @T.prim_func
        def slow_writer(src: T.Tensor((N,), T.float32), out: T.Tensor((N,), T.float32)):
            with T.Kernel(N // 128, threads=128) as b:
                pdl.chain()
                i = b * 128 + T.get_thread_binding()
                x = T.alloc_local((1,), T.float32)
                x[0] = src[i]
                for _ in T.serial(spin):
                    x[0] = x[0] * 0.5 + 0.5  # 1.0 stays 1.0
                out[i] = x[0]
        return slow_writer
    return build()


@tilelang.jit
def reader():
    @T.prim_func
    def chained_reader(inp: T.Tensor((N,), T.float32), out: T.Tensor((N,), T.float32)):
        with T.Kernel(N // 128, threads=128) as b:
            pdl.chain()
            i = b * 128 + T.get_thread_binding()
            out[i] = inp[i]
    return chained_reader


write, read = writer(SPIN), reader()
main, other = torch.cuda.Stream(), torch.cuda.Stream()
ones = torch.ones(N, device="cuda"); got = {}
work = torch.ones(2048, 2048, device="cuda")


def once(between, busy):
    buf, seen = torch.zeros(N, device="cuda"), torch.zeros(N, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(other):
        for _ in range(busy):
            work @ work
        event = other.record_event()
    with torch.cuda.stream(main):
        write(ones, buf)
        if between == "wait":
            main.wait_event(event)
        elif between == "finish, wait":
            main.synchronize(); main.wait_event(event)
        read(buf, seen)
    torch.cuda.synchronize()
    return int((seen != 1).sum())


once("nothing", 0); once("wait", 0)
for busy in (0, 2):
    for between in ("nothing", "wait", "finish, wait"):
        stale = [once(between, busy) for _ in range(50)]
        got[f"{between} | other stream {'busy' if busy else 'idle'}"] = dict(runs=50, runs_stale=sum(s > 0 for s in stale), most_stale_of=[max(stale), N])
print(json.dumps(got, indent=1))
