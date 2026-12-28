"""How fast 12 pieces of 1 MiB get from pinned memory to GPU memory beside a kernel that reads memory, by the number of copy streams.
In the image, on an idle node."""
import statistics as st, sys, time

import torch

MIB = 1 << 20
big = torch.ones(1 << 27, dtype=torch.int64, device="cuda")  # 1 GiB: about 5 ms to read
source = torch.zeros(64 * MIB, dtype=torch.uint8).pin_memory()
target = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
main = torch.cuda.current_stream()


def beside(streams, pieces, size, busy, every=0.0):
    """us until all pieces are copied, and how long the kernel took."""
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    if busy:
        big.sum()
    b.record()
    time.sleep(0.0003)
    t0 = time.perf_counter()
    late = []
    for i in range(pieces):
        while every and time.perf_counter() - t0 < i * every:
            pass
        with torch.cuda.stream(streams[i % len(streams)]):
            target[i * size:(i + 1) * size].copy_(source[i * size:(i + 1) * size], non_blocking=True)
    for s in streams:
        s.synchronize()
    took = (time.perf_counter() - t0) * 1e6
    torch.cuda.synchronize()
    return took, a.elapsed_time(b) * 1e3


for priority in (0, -1):
    pool = [torch.cuda.Stream(priority=priority) for _ in range(8)]
    for pieces, size in ((12, MIB), (48, MIB // 4), (1, MIB)):
        for every in (0.0, 85e-6 * size / MIB):
            if pieces == 1 and every:
                continue
            for n in (1, 2, 3, 4, 8):
                if n > pieces:
                    continue
                rows = [beside(pool[:n], pieces, size, True, every) for _ in range(30)][5:]
                alone = [beside(pool[:n], pieces, size, False, every) for _ in range(15)][3:]
                print(f"priority {priority:2d}, {pieces:2d} x {size >> 10:4d} KiB{' as from the drive' if every else ' at once          '}, {n} streams: "
                      f"{st.median(r[0] for r in rows):6.0f} us beside a kernel of {st.median(r[1] for r in rows):6.0f} us, alone {st.median(r[0] for r in alone):6.0f}")
rows = [beside(pool[:1], 0, MIB, True) for _ in range(20)][5:]
print(f"the kernel without copies {st.median(r[1] for r in rows):6.0f} us")
