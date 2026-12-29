"""Time the gather of Engram rows from page-locked write-combined memory (as now) and from ordinary
host memory, each written by the CPU just before: SCRIPT=1 unit.sh OUT.txt here/gather_rows.py"""
import ctypes, mmap, statistics, time, numpy as np, torch
from spark_ds41.engram_rows.rows import MappedHostAllocation, _tensor_at
from spark_ds41.tilelang.engram_rows import engram_rows_gather_kernel

ROWS, HEADS = 32826, 24
device = torch.device("cuda", 0)
libc = ctypes.CDLL(None, use_errno=True)


class Ordinary:
    def __init__(self, shape, huge):
        n = shape[0] * shape[1]
        self.map = mmap.mmap(-1, n + (4 << 20), mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        base = np.frombuffer(self.map, dtype=np.uint8).ctypes.data
        self.pointer = (base + (2 << 20) - 1) // (2 << 20) * (2 << 20)
        self.map.madvise(mmap.MADV_HUGEPAGE if huge else mmap.MADV_NOHUGEPAGE)
        start = time.perf_counter()
        assert libc.madvise(ctypes.c_void_p(self.pointer), ctypes.c_size_t((n + 4095) // 4096 * 4096), 23) == 0  # MADV_POPULATE_WRITE
        print(f"{'huge' if huge else 'small'} pages: {n >> 20} MiB zeroed in {(time.perf_counter() - start) * 1e3:.1f} ms")
        self.host = _tensor_at(self.pointer, shape, torch.uint8, torch.device("cpu"))
        self.device_view = _tensor_at(self.pointer, shape, torch.uint8, device)


n = ROWS * HEADS
kinds = {"page-locked": [MappedHostAllocation((n, k), torch.uint8, device, write_combined=True) for k in (256, 8)],
         "ordinary, huge": [Ordinary((n, k), True) for k in (256, 8)],
         "ordinary, small": [Ordinary((n, k), False) for k in (256, 8)]}
source = [torch.randint(0, 120, (n, 256), dtype=torch.uint8), torch.randint(120, 130, (n, 8), dtype=torch.uint8)]
ids = torch.zeros((ROWS, HEADS), dtype=torch.int64, device=device)
kernel = engram_rows_gather_kernel(n, 0, 1 << 28)
want = {}
for tokens in (1, 5, 24, 4096, 32768):
    out = torch.empty((tokens, HEADS * 256), dtype=torch.bfloat16, device=device)
    count = torch.tensor([tokens], dtype=torch.int32, device=device)
    for name, (w, s) in list(kinds.items()) * 2:
        took, wrote = [], []
        for i in range(30 if tokens > 100 else 200):
            t = time.perf_counter()
            for to, of in zip((w, s), source):
                ctypes.memmove(to.pointer, of.data_ptr(), tokens * HEADS * of.shape[1])
            wrote.append((time.perf_counter() - t) * 1e6)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); kernel(ids[:tokens], count, w.device_view.view(torch.float8_e4m3fn), s.device_view, out); b.record(); b.synchronize()
            took.append(a.elapsed_time(b) * 1e3)
        assert torch.equal(want.setdefault(tokens, out.clone()).view(torch.int16), out.view(torch.int16))
        took.sort()
        print(f"{tokens:6d} tokens, {name:15s} written in {statistics.median(wrote):8.1f} us, gathered in median {statistics.median(took):7.1f} us, p90 {took[len(took) * 9 // 10]:7.1f}, most {took[-1]:7.1f}")
