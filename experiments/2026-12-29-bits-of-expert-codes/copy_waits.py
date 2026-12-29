#!/usr/bin/env python3
"""copy_waits.py   Does a copy into GPU memory wait for a running kernel of another stream? In the image.

One stream runs a few long kernels; meanwhile a second one gets a copy from pinned memory every 70 us for each MiB, as the drive delivers them. For each copy:
the time until the CPU sees it finished, with the GPU otherwise idle and beside kernels of several lengths."""
import time
import numpy as np, torch

torch.zeros(1, device="cuda"); second = torch.cuda.Stream(); big = torch.randint(0, 255, (3 << 28,), dtype=torch.int32, device="cuda"); out = torch.zeros(64 << 20, dtype=torch.uint8, device="cuda"); src = torch.zeros(64 << 20, dtype=torch.uint8).pin_memory()
def kernels(ms, total=24.0):
    n = int(ms * 5.6e7); return lambda: [big[:n].amax() for _ in range(max(1, int(total / ms)))]
for size in (1 << 20, 4 << 20, 1 << 16):
    for ms in (0, 0.1, 0.5, 2.0, 8.0):
        rows = []
        for _ in range(3):
            torch.cuda.synchronize(); mark = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True); mark.record()
            if ms: kernels(ms)()
            end.record(); began = time.perf_counter(); open_, i = [], 0
            while time.perf_counter() - began < 0.016 or open_:
                now = time.perf_counter()
                while open_ and open_[0][1].query(): rows.append(now - open_.pop(0)[0])
                if now - began >= i * 70e-6 * max(size, 1 << 20) / (1 << 20) and now - began < 0.016:
                    with torch.cuda.stream(second): out[: size].copy_(src[: size], non_blocking=True)
                    open_.append((time.perf_counter(), second.record_event())); i += 1
        end.synchronize(); v = np.array(rows) * 1e3; print(f"copies of {size >> 10:5} KiB beside kernels of {ms:3} ms ({mark.elapsed_time(end):5.1f} ms in all): middle {np.median(v):.3f}, 90% {np.quantile(v, .9):.3f}, longest {v.max():.3f} ms, {len(v)} copies", flush=True)
