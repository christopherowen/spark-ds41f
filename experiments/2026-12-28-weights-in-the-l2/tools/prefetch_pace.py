"""usage: prefetch_pace.py OUT.json

How much of a prefetched range arrives in the L2, by the pace and form of the requests, alone and beside other reads, what the reader gains, and what the
fill costs latency-bound kernels beside it (`walk`: chains of dependent loads). "package, N blocks" is l2_prefetch_kernel itself; the engine uses 4.
One GPU, no engine; run.sh starts it in the engine's image."""
import json, statistics, sys, time

import torch
from spark_ds41.tilelang.l2_prefetch_kernel import compile_launcher

import probe
from probe import FIRST, LAST, MB, NORMAL, copy, even, fill, held, ok, read, reset, spin, walk

out, t0 = {}, time.time()
torch.cuda.init(); assert probe.library.l2_ready() == 0
buffer = lambda mb: torch.randint(0, 255, (mb * MB // 65536 * 65536,), dtype=torch.uint8, device="cuda")
other, noise, small, A = buffer(96), buffer(96), buffer(4), buffer(28)
side, third = torch.cuda.Stream(), torch.cuda.Stream()
package = {blocks: compile_launcher(blocks, 32, 65536) for blocks in (1, 2, 4)}


def table(name, rows):
    out[name] = rows; json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(f"[{time.time() - t0:6.1f}s] {name}", flush=True)
    for row in rows:
        print("   ", "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


table("sampler", [probe.calibrate(small, other)])

# The timer that paces the engine's requests.
steps = torch.zeros(400, 2, dtype=torch.int64, device="cuda")
for _ in range(3):
    ok(probe.library.l2_timer(steps.data_ptr(), 400, probe.stream()))
s = steps.cpu()[10:].double(); d = s[1:] - s[:-1]
GHZ = float((s[-1, 1] - s[0, 1]) / (s[-1, 0] - s[0, 0]))
table("globaltimer", [{"ns a step, median": float(d[:, 0].median()), "least": float(d[:, 0].min()), "most": float(d[:, 0].max()), "cycles a step, median": float(d[:, 1].median()),
                       "cycles a ns": GHZ}])

tables = {mb: torch.tensor([A.data_ptr(), mb * MB], dtype=torch.int64, device="cuda") for mb in (12, 15, 20)}


def as_packaged(blocks): return lambda mb: package[blocks](tables[mb], torch.cuda.current_stream().cuda_stream)


def at_rate(rate, blocks=4, chunk=65536):
    return lambda mb: even(A, LAST, mb * MB, blocks=blocks, chunk=chunk, cycles=round(blocks * chunk / rate * GHZ))


def clean():
    reset(); read(other, NORMAL)


def once(prefetch, mb, wait_us, beside):
    """A window as in the engine: the fill on a side stream while the main stream is held for wait_us, or walks (a negative wait: that many loads), then the
    projection's read of the range."""
    clean(); torch.cuda.synchronize()
    start, ready, end, filled = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    main = torch.cuda.current_stream()
    start.record()
    for s in (side, third):
        s.wait_event(start)
    if beside:
        with torch.cuda.stream(third):
            copy(noise, FIRST, beside * MB)
    if prefetch:
        with torch.cuda.stream(side):
            prefetch(mb); filled.record()
    spin(round(wait_us * 1e3 * GHZ)) if wait_us > 0 else walk(noise, 16, -wait_us)
    ready.record()
    copy(A, FIRST, mb * MB); end.record(); end.synchronize(); torch.cuda.synchronize()
    return ready.elapsed_time(end) * 1e3, start.elapsed_time(filled) * 1e3 if prefetch else 0.0, start.elapsed_time(end) * 1e3


def share(prefetch, mb, beside):
    clean(); torch.cuda.synchronize()
    if beside:
        with torch.cuda.stream(third):
            copy(noise, FIRST, beside * MB)
    with torch.cuda.stream(side):
        prefetch(mb)
    torch.cuda.synchronize()
    return held(A, 1920, mb * MB)


def row(name, prefetch, mb, wait_us, beside, rounds=15):
    once(prefetch, mb, wait_us, beside)
    reads, fills, totals = zip(*(once(prefetch, mb, wait_us, beside) for _ in range(rounds)))
    return {"fill": name, "mb": mb, "wait us": wait_us, "beside mb": beside, "held": statistics.fmean(share(prefetch, mb, beside) for _ in range(5)) if prefetch else 0.0,
            "fill us": statistics.median(fills), "read us": statistics.median(reads), "both us": statistics.median(totals)}


forms = {"none": None} | {f"package, {n} blocks": as_packaged(n) for n in (4, 2, 1)}
forms |= {f"even {r} GB/s": at_rate(r) for r in (160, 180, 200, 220, 240, 260, 280, 320, 400)}
forms |= {f"even {r} GB/s, {b} blocks of {c >> 10} KiB": at_rate(r, b, c) for r in (220, 250) for b, c in ((1, 65536), (2, 65536), (8, 65536), (4, 16384), (4, 4096), (8, 16384))}
forms |= {f"landed, {b} blocks, {d} of {c >> 10} KiB": (lambda b, c, d: lambda mb: fill(A, LAST, mb * MB, blocks=b, chunk=c, depth=d))(b, c, d)
          for b, c, d in ((2, 16384, 4), (4, 16384, 2), (4, 16384, 4), (4, 32768, 4), (8, 8192, 4), (8, 16384, 4), (4, 8192, 8), (2, 32768, 4))}
table("12 MB, 60 us, alone", [row(n, f, 12, 60, 0) for n, f in forms.items()])
table("12 MB, 60 us, beside a reader of 24 MB", [row(n, f, 12, 60, 24) for n, f in forms.items()])
few = {n: f for n, f in forms.items() if n in ("none", "package, 4 blocks", "package, 2 blocks", "package, 1 blocks", "even 200 GB/s", "even 220 GB/s", "even 240 GB/s", "even 260 GB/s", "landed, 4 blocks, 4 of 16 KiB", "landed, 8 blocks, 4 of 16 KiB",
                                                 "landed, 4 blocks, 4 of 32 KiB")}
table("by the time and size of the window", [row(n, f, mb, wait, 0) for mb, wait in ((12, 20), (12, 40), (15, 40), (15, 60), (15, 80), (20, 80), (20, 110)) for n, f in few.items()])
walks = [row(n, f, mb, -loads, 0) for mb, loads in ((15, 20), (15, 100), (15, 200)) for n, f in few.items()]
for r in walks:
    r["walk of loads"] = -r.pop("wait us"); r["walk us"] = r["both us"] - r["read us"]
table("beside latency-bound kernels", walks)
