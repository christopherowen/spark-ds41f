"""Time the rotary kernel with its table in GPU memory, and in a file (locked and page-cache rows):
SCRIPT=1 unit.sh OUT.txt here/position_rows.py"""
import statistics, time, torch
from spark_ds41.direct_io.position_table import PositionTable
from spark_ds41.tilelang.rope import rope_

angle = torch.arange(1 << 20, dtype=torch.float32, device="cuda")[:, None] * torch.linspace(1, 0.01, 32, device="cuda")
values = torch.cat((angle.cos(), angle.sin()), dim=-1)
start = time.perf_counter()
table = PositionTable(values, "/cache")
print(f"table of {values.nbytes >> 20} MiB in a file in {time.perf_counter() - start:.2f} s")
start = time.perf_counter(); table.read(200_000, 240_000)
print(f"40,000 rows read ahead in {(time.perf_counter() - start) * 1e3:.1f} ms")
flush = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
for rows, heads in ((1, 64), (5, 64), (24, 64), (32768, 1)):
    x = torch.randn(rows, heads, 512, device="cuda").to(torch.bfloat16)
    for cold in (False, True):
        for name, t, first in (("GPU memory", values, 5000), ("file, locked", table.tensor, 5000), ("file, page cache", table.tensor, 200_000),
                               ("GPU memory", values, 5000), ("file, locked", table.tensor, 5000), ("file, page cache", table.tensor, 200_000)):
            took = []
            for i in range(200):
                p = torch.arange(first, first + rows, device="cuda") + (i * 8 if rows < 100 else 0)
                if cold:
                    flush.add_(1)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); rope_(x, p, t, 1, False); b.record(); b.synchronize()
                took.append(a.elapsed_time(b) * 1e3)
            took.sort()
            print(f"{rows:6d} rows x {heads:2d} heads, {'cold' if cold else 'warm'} L2, {name:17s} median {statistics.median(took):7.1f} us, p90 {took[180]:7.1f}, most {took[-1]:7.1f}")
