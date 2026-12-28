"""usage: written_lines.py OUT.json     How much of a prefetched window arrives when the L2 is full of written lines, which go back to memory as the window comes in.
One GPU, no engine; run.sh starts it."""
import importlib.util, json, statistics, sys

import torch
import spark_ds41.tilelang as package

import probe
from probe import FIRST, LAST, MB, NORMAL, copy, fill, held, read, reset, write

torch.cuda.init(); assert probe.library.l2_ready() == 0
buffer = lambda mb: torch.randint(0, 255, (mb * MB // 65536 * 65536,), dtype=torch.uint8, device="cuda")
other, small, A = buffer(96), buffer(4), buffer(28)
side = torch.cuda.Stream()


def launcher(path, blocks, name, **constants):
    spec = importlib.util.spec_from_file_location(name, path); module = sys.modules[name] = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for key, value in constants.items():
        assert hasattr(module, key), key; setattr(module, key, value)
    kernel = module.compile_launcher(blocks, 32, 65536)
    return lambda mb: kernel(torch.tensor([A.data_ptr(), mb * MB], dtype=torch.int64, device="cuda"), torch.cuda.current_stream().cuda_stream)


NOW = package.__path__[0] + "/l2_prefetch_kernel.py"
forms = {f"before, {n} blocks": launcher("/w/l2_prefetch_kernel_before.py", n, f"before{n}") for n in (4, 1)}
forms |= {f"now, {r} GB/s": launcher(NOW, 4, f"now{r}", _FILL_GB_S=r) for r in (100, 120, 140, 160, 180, 200, 220, 240)}
forms |= {"landed, 4 blocks, 4 of 16 KiB": lambda mb: fill(A, LAST, mb * MB, blocks=4, chunk=16384, depth=4)}
# What the L2 is full of before the window: ordinary lines, written lines, and both with what a layer's experts leave behind (evict_first reads).
states = {"read": lambda: read(other, NORMAL), "written": lambda: write(other), "8 MB written": lambda: (read(other, NORMAL), write(other, bytes=8 * MB)),
          "2 MB written": lambda: (read(other, NORMAL), write(other, bytes=2 * MB)), "written, then 48 MB of experts": lambda: (write(other), copy(other, FIRST, bytes=48 * MB))}
rows = [probe.calibrate(small, other)]; print(rows[0], flush=True)
for state, make in states.items():
    for name, prefetch in forms.items():
        shares, times = [], []
        for i in range(12):
            reset(); make(); torch.cuda.synchronize()
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.stream(side):
                begin.record(); prefetch(15); end.record()
            torch.cuda.synchronize(); shares.append(held(A, 1920, 15 * MB)); times.append(begin.elapsed_time(end) * 1e3)
        rows.append({"l2 full of": state, "fill": name, "held": statistics.median(shares[1:]), "least": min(shares[1:]), "fill us": statistics.median(times[1:])})
        print("  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
