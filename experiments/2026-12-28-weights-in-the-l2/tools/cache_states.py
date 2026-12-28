"""usage: cache_states.py OUT.json

What the L2 of this GPU keeps, by the eviction class that loaded it, that read it and that came after it; and the engine's fused Q-A/KV projection
over the weights of 40 layers in a clean cache and in one with old prefetched lines. One GPU, no engine; run.sh starts it in the engine's image."""
import ctypes, itertools, json, statistics, sys, time

import torch
from cuda.bindings import driver as cu

import probe
from probe import FIRST, LAST, MB, NAMES, NONE, NORMAL, UNCHANGED, copy, held, prefetch, read, reset, train, write

out, t0 = {}, time.time()
torch.cuda.init()
assert probe.library.l2_ready() == 0
buffer = lambda mb: torch.zeros(int(mb * MB) // 4096 * 4096, dtype=torch.uint8, device="cuda")
other, small = buffer(96), buffer(4)
A, B, C = buffer(28), buffer(28), buffer(28)


def note(name, value):
    out[name] = value
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(f"[{time.time() - t0:6.1f}s] {name}", flush=True)


def table(name, rows):
    note(name, rows)
    for row in rows:
        print("   ", "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


def clean():
    """No evict_last line, and the cache full of ordinary lines that nobody needs."""
    reset(); read(other, NORMAL)


def limit(value=None):
    kind = cu.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
    if value is not None:
        assert cu.cuCtxSetLimit(kind, value)[0] == cu.CUresult.CUDA_SUCCESS
    return cu.cuCtxGetLimit(kind)[1]


def mean_of(rounds, measure):
    values = [measure() for _ in range(rounds)]
    return [statistics.fmean(v) for v in zip(*values)] if isinstance(values[0], tuple) else statistics.fmean(values)


note("sampler", probe.calibrate(small, other)); print("   ", out["sampler"], flush=True)
note("set-aside the driver starts with, bytes", limit()); print("   ", limit(), flush=True)

# 1. How much of a range is held after two reads in a row, by class.
rows = []
for kind, size in itertools.product((NONE, FIRST, NORMAL, LAST), (4, 9, 12, 16, 20, 24)):
    def once():
        clean(); read(A, kind, size * MB); read(A, kind, size * MB)
        return held(A, bytes=size * MB)
    rows.append({"loaded": NAMES[kind], "mb": size, "held": mean_of(3, once)})
table("held after two reads, by class and size", rows)

# 2. What is left after 96 MB of other reads.
rows = []
for how, after in itertools.product(("prefetch evict_last", "prefetch evict_normal", "prefetch evict_first", "read evict_last", "read no hint"), (NORMAL, FIRST)):
    def once():
        clean()
        kind = {"evict_last": LAST, "evict_normal": NORMAL, "evict_first": FIRST, "no hint": NONE}[how.split(" ", 1)[1]]
        (prefetch if how.startswith("prefetch") else read)(A, kind, 12 * MB)
        before = held(A, bytes=12 * MB); read(other, after)
        return before, held(A, bytes=12 * MB)
    before, left = mean_of(3, once)
    rows.append({"12 MB by": how, "then 96 MB of": NAMES[after], "held before": before, "held after": left})
table("left after other reads", rows)

# 2b. How much of a window outlasts the expert reads of a layer (17 MiB an expert, evict_first), by the window's size and the bytes read since.
rows = []
for size, stream in itertools.product((8, 12, 16, 18, 20, 22), (0, 50, 150, 300)):
    def once():
        clean(); prefetch(A, LAST, size * MB)
        for part in range(0, stream, 50):
            copy(other, FIRST, 50 * MB, start=(part // 50 % 2) * 44 * MB // 4096 * 4096)
        return held(A, bytes=size * MB)
    rows.append({"window mb": size, "expert mb read since": stream, "held": mean_of(3, once)})
table("a window beside expert reads", rows)

# 3. Does a reader release a line that was prefetched with evict_last?
rows = []
for setting in (None, 0, 12 << 20):
    default = limit()
    if setting is not None:
        limit(setting)
    readers = [("nobody", None, 0)] + [(name, f, k) for name, f in (("load", read), ("cp.async", copy)) for k in (NONE, FIRST, NORMAL, LAST, UNCHANGED)]
    for name, reader, kind in readers:
        def once():
            clean(); prefetch(A, LAST, 12 * MB)
            if reader:
                reader(A, kind, 12 * MB)
            before = held(A, bytes=12 * MB); read(other, NORMAL)
            return before, held(A, bytes=12 * MB)
        before, left = mean_of(3, once)
        rows.append({"set-aside": "as started" if setting is None else setting, "read by": name, "with": NAMES[kind] if reader else "-", "held before": before,
                     "held after 96 MB": left})
    limit(default)
table("does a reader release a prefetched line", rows)

# 4. Three windows in a row; the second was not read yet when the third is filled. Whose lines go?
rows = []
for size in (8, 10, 12):
    for reader, kind in ((None, 0), (copy, FIRST), (copy, NORMAL), (copy, NONE)):
        def once():
            clean(); prefetch(A, LAST, size * MB)
            if reader:
                reader(A, kind, size * MB)
            prefetch(B, LAST, size * MB); prefetch(C, LAST, size * MB)
            return held(A, bytes=size * MB), held(B, bytes=size * MB), held(C, bytes=size * MB)
        a, b, c = mean_of(3, once)
        rows.append({"window mb": size, "first read with": NAMES[kind] if reader else "not read", "first, done": a, "second, still needed": b, "third": c})
table("three windows", rows)

# 5. What ordinary data is left with beside old lines of the windows.
rows = []
for old, kind in itertools.product((0, 4, 8, 12, 16, 20, 24), (FIRST, NONE)):
    def once():
        clean()
        if old:
            prefetch(A, LAST, old * MB)
        for _ in range(4):
            copy(B, kind, 9.175 * MB)
        us = train(lambda: copy(B, kind, 9.175 * MB))
        return us, held(B, bytes=9.175 * MB), held(A, bytes=old * MB) if old else 0.0
    us, b, a = mean_of(3, once)
    rows.append({"old evict_last mb": old, "9.2 MB read with": NAMES[kind], "us": us, "held": b, "old held": a})
table("beside old lines", rows)

# 6. The same for a small range that is written and read again, as activations are.
rows = []
for old, size in itertools.product((0, 24), (0.25, 1, 4)):
    def once():
        clean()
        if old:
            prefetch(A, LAST, old * MB)
        write(B, NONE, size * MB)
        first = held(B, 480, size * MB); read(C, NONE, 4 * MB)
        after_4 = held(B, 480, size * MB); read(C, FIRST, 20 * MB)
        return first, after_4, held(B, 480, size * MB)
    first, after, last = mean_of(3, once)
    rows.append({"old evict_last mb": old, "written mb": size, "held": first, "after 4 MB no hint": after, "after 20 MB evict_first": last})
table("written data", rows)

# 7. The projection itself, over 40 layers whose weights lie between each other as in the engine.
from spark_ds41.tilelang.gemm import _mxfp8_gemm_decode, mxfp8_gemm_decode

SIZES = {"mhc": 24 * 20480 * 4, "wqa_wkv": 1792 * 5120, "wq_b": 327680 * 128, "wo_a": 262144 * 128, "wo_b": 327680 * 128, "gate": 384 * 7680,
         "gate_up": 184320 * 128, "down": 92160 * 128}
layers = [{name: torch.randint(0, 0x70, (n,), dtype=torch.uint8, device="cuda") for name, n in SIZES.items()} for _ in range(40)]
W = [layer["wqa_wkv"].view(1792, 5120).view(torch.float8_e4m3fn) for layer in layers]
tile = dict(block_M=16, block_N=64, block_K=256, num_stages=2, threads=128, padded_rows=True)
kernels = {"evict_first": mxfp8_gemm_decode(1792, 5120, **tile), "no hint": mxfp8_gemm_decode(1792, 5120, **tile, evict_first=False)}
x = torch.randint(0, 0x70, (64, 5120), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
sf = lambda n: torch.full((n, 40), 0x7F7F7F7F, dtype=torch.uint32, device="cuda")
sfa, sfb = sf(64), sf(56)
y = {m: torch.empty(m, 1792, dtype=torch.bfloat16, device="cuda") for m in range(1, 17)}


def project(kernel, layer, rows=5):
    kernel(x, W[layer], sfa, sfb, y[rows])


rows = []
for hint, kernel in kernels.items():
    for layer in range(40):
        def once():
            clean(); project(kernel, layer)
            fresh = train(lambda: project(kernel, layer)), held(W[layer])
            clean(); prefetch(A, LAST, 24 * MB); project(kernel, layer)
            old = train(lambda: project(kernel, layer)), held(W[layer])
            reset(); project(kernel, layer)
            return *fresh, *old, train(lambda: project(kernel, layer))
        us, share, old_us, old_share, again = mean_of(3, once)
        rows.append({"hint": hint, "layer": layer, "address": hex(W[layer].data_ptr()), "clean us": us, "clean held": share, "old lines us": old_us,
                     "old lines held": old_share, "after the reset us": again})
table("fused Q-A/KV by layer, 5 rows", rows)

rows = []
for hint, kernel in kernels.items():
    for m in range(1, 17):
        clean(); project(kernel, 0, m)
        warm = statistics.fmean(train(lambda: project(kernel, 0, m)) for _ in range(5))
        order = itertools.cycle(range(40))
        cold = statistics.fmean(train(lambda: project(kernel, next(order), m), 4000, 80) for _ in range(5))
        rows.append({"hint": hint, "rows": m, "warm us": warm, "from memory us": cold})
table("fused Q-A/KV by rows, clean cache", rows)

rows = []
for hint, kernel in kernels.items():
    def once():
        clean(); prefetch(W[0], LAST); before = held(W[0])
        project(kernel, 0); after = held(W[0]); read(other, NORMAL)
        return before, after, held(W[0])
    before, after, left = mean_of(5, once)
    rows.append({"hint": hint, "prefetched, held": before, "after the projection": after, "after 96 MB more": left})
table("does the projection release its prefetched weight", rows)
note("seconds", round(time.time() - t0, 1))
