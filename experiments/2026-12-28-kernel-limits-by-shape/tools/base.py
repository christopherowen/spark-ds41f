"""`load("indexer")`: a kernel file as it is at the base commit, beside the changed one. run.sh writes these files out to /base."""
import hashlib, importlib.util, re, subprocess, sys, tempfile
from pathlib import Path


def load(name):
    full = f"spark_ds41.tilelang.{name}_at_base"
    spec = importlib.util.spec_from_file_location(full, f"/base/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def sources(kernels):
    """Eight digits of each arm's source text, for the record. Two arms with the same text would time a kernel against itself and read as level:
    a cache that returns the wrong kernel for a key looks just like that."""
    out = {name: hashlib.sha256(kernel.kernel_source.encode()).hexdigest()[:8] for name, kernel in kernels.items()}
    if len(set(out.values())) != len(out):
        raise SystemExit(f"arms with the same source: {out}")
    return out


def fit(kernels):
    """Registers a thread, and how many blocks an SM holds by threads (2,048) and by registers (65,536, given out in eights)."""
    from tilelang.contrib import nvcc
    out = {}
    for name, kernel in kernels.items():
        source = kernel.kernel_source
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "k.cu").write_text(source)
            told = subprocess.run(["nvcc", "-cubin", "-O3", "--resource-usage", "-arch=sm_121a", *nvcc.default_compile_options(), "-o", f"{folder}/k.cubin", f"{folder}/k.cu"],
                                  capture_output=True, text=True)
        used = [int(n) for n in re.findall(r"Used (\d+) registers", told.stdout + told.stderr)]
        threads = [int(n) for n in re.findall(r"__launch_bounds__\((\d+)", source)] or [int(n) for n in re.findall(r"threads\s*=\s*(\d+)", source)]
        shared = [int(n) for n in re.findall(r"(\d+) bytes smem", told.stdout + told.stderr)]
        spilled = [int(n) for n in re.findall(r"(\d+) bytes lmem", told.stdout + told.stderr)]
        out[name] = [dict(registers=r, by_threads=2048 // t if t else 0, by_registers=65536 // (t * (-(-r // 8) * 8)) if t and r else 0, shared=m, stack=k)
                     for r, m, t, k in zip(used, shared or [0] * len(used), threads or [0] * len(used), spilled or [0] * len(used))] or told.stderr[-300:]
    return out
