"""Finds kernels that may read stale data after an early launch.

A kernel on the decode chain is launched while the one before it still writes, and waits (`cudaGridDependencySynchronize`). A `ld.global.nc` promises that
nobody writes the address during the kernel's life, so it must not read what an earlier kernel of the chain writes. The compiler emits it for every
`const T* __restrict__` parameter. `constant_reads.py CACHE [restrict]` lists cached kernels that wait and have such reads; with `restrict`, as if their inputs were marked.
"""
import re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pairs import edited, parameters
from tilelang.contrib import nvcc


def origins(ptx, source):
    """The kernel parameters behind the addresses of the `ld.global.nc`, by following 64-bit registers."""
    names = []
    for start, end in list(parameters(source))[-1:]:
        names = [re.findall(r"\w+", p)[-1] for p in source[start:end].split(",")]
    behind, grew = {}, True
    code = [re.findall(r"[%\w.]+", line.split("//")[0]) for line in ptx.splitlines() if line.strip().endswith(";")]
    for words in code:
        found = re.search(r"_param_(\d+)$", words[-1]) if words and words[0].startswith("ld.param") else None
        if found and int(found[1]) < len(names):
            behind.setdefault(words[1], set()).add(names[int(found[1])])
    while grew:
        grew = False
        for words in code:
            words = words[1:] if words and words[0].startswith("%p") else words
            if len(words) > 2 and re.match(r"(add|cvta|mov|mad|selp|shl|or)\b", words[0]) and re.search(r"64|wide", words[0]):
                new = set().union(*(behind.get(w, set()) for w in words[2:])) - behind.get(words[1], set())
                if new:
                    behind.setdefault(words[1], set()).update(new)
                    grew = True
    return sorted({n for words in code for i, w in enumerate(words) if w.startswith("ld.global.nc") for r in words[i + 2:] for n in behind.get(r, {"?"} if r.startswith("%rd") else ())})


def look(path):
    source = path.read_text()
    if "cudaGridDependencySynchronize()" not in source:
        return None
    if sys.argv[2:] == ["restrict"]:
        source = edited(source, "restrict inputs")
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "k.cu").write_text(source)
        subprocess.run(["nvcc", "--ptx", "-O3", "-gencode", "arch=compute_121a,code=sm_121a", *nvcc.default_compile_options(), "-o", f"{folder}/k.ptx", f"{folder}/k.cu"],
                       check=True, capture_output=True)
        text = Path(folder, "k.ptx").read_text()
    names = re.findall(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(", source)
    return names[-1], len(re.findall(r"\bld\.global\.nc\b", text)), len(re.findall(r"\bld(?:\.\w+)*\.global", text)), origins(text, source), path.parent.name[:12]


with ThreadPoolExecutor(14) as pool:
    rows = [row for row in pool.map(look, sorted(Path(sys.argv[1]).rglob("device_kernel.cu"))) if row]
print(len(rows), "cached kernels wait,", len({r[0] for r in rows}), "names;", sum(bool(r[1]) for r in rows), "with ld.global.nc")
seen = {}
for name, constant, reads, buffers, key in sorted(rows):
    if constant:
        seen.setdefault((name, tuple(buffers)), []).append((constant, reads, key))
for (name, buffers), found in seen.items():
    print(f"{name}: {len(found)} kernels, {found[0][0]} of {found[0][1]} reads, from {', '.join(buffers)}  ({found[0][2]})")
