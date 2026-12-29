"""Times the mHC entry of a prompt with three ways to leave the L2 cache, and what else pays for it.

reset  as before: every chunk marks its lines, then cudaCtxResetPersistingL2Cache
stream the change: the last whole chunk's finalize takes the marks off
none   no cache window at all

1. twenty entries and, after each, a product whose 10 MB of weights live in the L2 cache, as a layer's next kernel's do
2. what a copy on another stream waits when the entry comes after about 150 ms of queued kernels
"""

import statistics
import sys
import time

import torch

sys.path.insert(0, "/opt/spark-ds41f/candidate/spark_ds41")
from tests.kernels.test_deepseek_v41_tilelang_mhc import CONFIG, DEVICE, HIDDEN, _inputs  # noqa: E402
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: E402
from spark_ds41.tilelang import mhc as m  # noqa: E402

init_workspace_manager(torch.device(DEVICE))
device = torch.device(DEVICE)
entry = m.TileLangMHC(CONFIG)
ensure, normal = m._ensure_l2_persist_limit, m._L2_NORMAL
g = torch.Generator(device=DEVICE).manual_seed(1)
weights = torch.randn(HIDDEN, 1024, generator=g, device=DEVICE).bfloat16()


def way(name):
    m._L2_NORMAL = m._L2_PERSISTING if name == "reset" else normal  # never takes a mark off
    m._ensure_l2_persist_limit = (lambda dev: False) if name == "none" else ensure


def step(name, args, out):
    entry.post_pre(*args)
    if name == "reset":
        m._get_cudart().cudaCtxResetPersistingL2Cache()
    if out is not None:
        torch.matmul(args[0], weights, out=out)


WAYS = ("reset", "stream", "none")
with m.l2_persist_scope(device):
    print(f"{'rows':>6} {'then a product':>15} " + " ".join(f"{w:>8}" for w in WAYS) + "   ms for 20, median of 12, in turn")
    for rows in (32768, 8192, 4000, 2048, 1000, 512):
        residual, fn, scale, base, weight, incoming = _inputs(rows, seed=rows)
        x = torch.randn(rows, HIDDEN, generator=g, device=DEVICE).bfloat16()
        post = torch.rand(rows, 4, generator=g, device=DEVICE) * 2
        comb = torch.softmax(torch.randn(rows, 4, 4, generator=g, device=DEVICE), -1)
        args = (x, residual, post, comb, fn, scale, base, weight, incoming)
        product = torch.empty(rows, 1024, dtype=torch.bfloat16, device=DEVICE)
        for out in (None, product):
            took = {w: [] for w in WAYS}
            for turn in range(14):
                for name in WAYS if turn % 2 else WAYS[::-1]:
                    way(name)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(20):
                        step(name, args, out)
                    torch.cuda.synchronize()
                    if turn > 1:
                        took[name].append((time.perf_counter() - start) * 1e3)
            print(f"{rows:6} {'yes' if out is not None else 'no':>15} " + " ".join(f"{statistics.median(took[w]):8.2f}" for w in WAYS), flush=True)

    rows = 32768
    residual, fn, scale, base, weight, incoming = _inputs(rows, seed=rows)
    x = torch.randn(rows, HIDDEN, generator=g, device=DEVICE).bfloat16()
    post = torch.rand(rows, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(rows, 4, 4, generator=g, device=DEVICE), -1)
    args = (x, residual, post, comb, fn, scale, base, weight, incoming)
    busy = torch.randn(8192, 8192, device=DEVICE)
    product = torch.empty_like(busy)
    source = torch.ones(96 << 20, dtype=torch.uint8).pin_memory()
    target = torch.empty(96 << 20, dtype=torch.uint8, device=DEVICE)
    side = torch.cuda.Stream(device)
    torch.matmul(busy, busy, out=product)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(4):
        torch.matmul(busy, busy, out=product)
    torch.cuda.synchronize()
    turns = max(1, round(150 / ((time.perf_counter() - start) * 250)))
    print(f"\n{'way':>8} {'queued work done':>17} {'first copy':>11} {'last copy':>10}   ms after the last launch, 96 copies of 1 MiB")
    for name in WAYS * 3:
        way(name)
        torch.cuda.synchronize()
        for _ in range(turns):
            torch.matmul(busy, busy, out=product)
        step(name, args, None)
        end = torch.cuda.current_stream(device).record_event()
        events = []
        start = time.perf_counter()
        with torch.cuda.stream(side):
            for i in range(96):
                target[i << 20 : (i + 1) << 20].copy_(source[i << 20 : (i + 1) << 20], non_blocking=True)
                if i in (0, 95):
                    events.append(side.record_event())
        seen = {}
        while len(seen) < 3:
            for label, event in (("end", end), ("first", events[0]), ("last", events[1])):
                if label not in seen and event.query():
                    seen[label] = (time.perf_counter() - start) * 1e3
        print(f"{name:>8} {seen['end']:17.1f} {seen['first']:11.1f} {seen['last']:10.1f}", flush=True)
    way("stream")
