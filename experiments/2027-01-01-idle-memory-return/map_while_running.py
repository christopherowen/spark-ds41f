#!/usr/bin/env python3
"""map_while_running.py [MIB ...]: what does a decode step lose while slots get memory? In the image, on a free node.

A stand-in for a step: 43 layers, each some GPU work of about 1 ms, a wait for it and some launches, as
with routes that come to the host. Memory of 3.3 GiB is mapped in parts of MIB, one per step: by the
thread of the steps before each step, or by another thread while the step runs."""
import os
import statistics
import sys
import threading
import time

import torch

from spark_ds41.expert_slots.cache import _MappedDeviceArray

MIB = 1 << 20
TOTAL = 3328 * MIB
# As in the engine: the thread of the steps has one CPU, and a thread that it starts begins there.
STEPS, HELPER = sorted(os.sched_getaffinity(0))[-1], sorted(os.sched_getaffinity(0))[1]
os.sched_setaffinity(0, {STEPS})
x = torch.randn(1400, 1400, device="cuda")
y = torch.randn(64, 64, device="cuda")


def step():
    began = time.perf_counter()
    for _ in range(43):
        torch.mm(x, x)
        for _ in range(12):
            y.add(1)
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - began)


for _ in range(50):
    step()
base = [step() for _ in range(60)]
print(f"a step alone: {statistics.median(base):.1f} ms, the longest {max(base):.1f}")
for part in [int(a) * MIB for a in sys.argv[1:]] or [64 * MIB, 128 * MIB, 256 * MIB, 512 * MIB, TOTAL]:
    for how in ("before the step", "beside, same CPU", "beside, own CPU"):
        array = _MappedDeviceArray(64 * MIB + TOTAL, [64 * MIB], 0)
        steps, maps = [], []
        ends = [min(64 * MIB + TOTAL, end) for end in range(64 * MIB + part, 64 * MIB + TOTAL + part, part)]

        def one(end):
            if how == "beside, own CPU":
                os.sched_setaffinity(0, {HELPER})
            torch.cuda.set_device(0)
            began = time.perf_counter()
            array.map_tail(end)
            maps.append(1e3 * (time.perf_counter() - began))

        for end in ends:
            began = time.perf_counter()
            if how != "before the step":
                thread = threading.Thread(target=one, args=(end,))
                thread.start()
                step()
                thread.join()
            else:
                one(end)
                step()
            steps.append(1e3 * (time.perf_counter() - began))
        held = torch.as_tensor(array, device="cuda")
        held.fill_(1)
        torch.cuda.synchronize()
        extra = sum(steps) - len(steps) * statistics.median(base)
        print(
            f"{len(ends):3} parts of {part // MIB:4} MiB {how:16}: a part {statistics.median(maps):6.1f} ms, a step "
            f"{statistics.median(steps):6.1f}, the longest {max(steps):6.1f}; all parts cost {extra:6.1f} ms", flush=True
        )
        del held, array
# And to free what the prompt held: memory of the buffers at once, in parts, and PyTorch's blocks.
for part in (256 * MIB, TOTAL):
    array = _MappedDeviceArray(64 * MIB + TOTAL, list(range(64 * MIB, 64 * MIB + TOTAL, part)), 0)
    array.map_to(array.size)
    times = []
    for end in reversed(array.marks[:-1]):
        began = time.perf_counter()
        array.map_to(end)
        times.append(1e3 * (time.perf_counter() - began))
    print(f"{len(times):3} parts of {part // MIB:4} MiB freed: {statistics.median(times):.1f} ms each, {sum(times):.1f} in all")
for blocks in (1, 4, 30):
    held = [torch.empty(900 * MIB // blocks, dtype=torch.uint8, device="cuda") for _ in range(blocks)]
    del held
    torch.cuda.synchronize()
    began = time.perf_counter()
    torch.cuda.empty_cache()
    print(f"PyTorch frees 900 MiB in {blocks} blocks: {1e3 * (time.perf_counter() - began):.1f} ms")
