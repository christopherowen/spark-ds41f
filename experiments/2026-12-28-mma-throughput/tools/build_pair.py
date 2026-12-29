"""usage: build_pair.py CHECK.json CACHE OUT CONFIG...   Writes a cached kernel's source and both of its cubins (CONFIG-without, CONFIG-with) for nvdisasm."""
import glob, json, sys

import mma_pairs as pairs
from tilelang.contrib import nvcc

check, cache, out = sys.argv[1:4]
rows = {r["config"]: r["key"] for r in json.load(open(check))}
kernels, = glob.glob(f"{cache}/*/linux-aarch64/kernels")
for config in sys.argv[4:]:
    source = open(f"{kernels}/{rows[config]}/device_kernel.cu").read()
    open(f"{out}/{config}.cu", "w").write(source)
    for arm, code in (("without", source), ("with", pairs.with_directive(source))):
        cubin = nvcc.compile_cuda(code, "cubin", ["-gencode", "arch=compute_121a,code=sm_121a"], options=nvcc.default_compile_options(None), verbose=False)
        open(f"{out}/{config}-{arm}.cubin", "wb").write(bytes(cubin))
