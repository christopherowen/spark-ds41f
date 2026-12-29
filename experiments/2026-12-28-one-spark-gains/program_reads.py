"""Who reads the host's copies of GPU programs once they lie in a file: the process itself, or the GPU through the host's page
tables? A major fault taken by the process counts in its own statistics; one that the driver takes for the GPU counts only in the
node's. Run by file_pages.sh with the arm programs-copies:SECONDS (the seconds do not matter)."""
import resource
import time

import torch

from spark_ds41.worker.program_copies import move_programs_to_file


def node():
    with open("/proc/vmstat") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("pgmajfault "))


def own():
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


x = torch.randn(512, 512, device="cuda")
(x @ x).sum().item()
torch.sort(x).values.sum().item()
print("programs, bytes moved, less anonymous memory:", move_programs_to_file("/cache"), flush=True)
quiet = node()
time.sleep(2)
print("the node's major faults in 2 s without work:", node() - quiet, flush=True)
first = {
    "a second run": lambda: (x @ x).sum(),
    "float64 product": lambda: (x.double() @ x.double()).sum(),
    "bf16 product": lambda: (x.bfloat16() @ x.bfloat16()).sum(),
    "cumsum": lambda: x.cumsum(0).sum(),
    "topk": lambda: x.topk(9).values.sum(),
    "erfinv": lambda: x.clamp(-0.9, 0.9).erfinv().sum(),
    "convolution": lambda: torch.nn.functional.conv2d(x[None, None], x[None, None, :5, :5]).sum(),
    "median": lambda: x.median(),
}
for name, run in first.items():
    a, b, t = node(), own(), time.perf_counter()
    run().item()
    print(f"{name}: {(time.perf_counter() - t) * 1e3:.1f} ms, major faults: node {node() - a}, this process {own() - b}", flush=True)
