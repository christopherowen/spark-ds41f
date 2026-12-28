"""Registers, spills, instructions, blocks per SM and loops of every TileLang kernel family in a cache, and what each compiler setting changes.

survey.py CACHE OUT.json [WORKERS] [NAME_PATTERN]    (inside the image, one GPU visible)

A family is a set of entry function names; its newest source stands for it. Families whose name is no longer in the package are left out. Every setting is one change to that source or to its PTX:

  none, 2, 3, 4, 6, 8   minimum blocks per SM in the launch bounds (every TileLang kernel is built with 1); `none` leaves it out
  nounroll              module-wide .pragma "nounroll"
  smem                  .pragma "enable_smem_spilling" in every entry function
  mma                   .pragma "mma_throughput" in every entry function (for reference: timed in 2026-12-28-mma-throughput)
  plain1                `#pragma unroll 1` before every loop that has no pragma
  dropall               every `#pragma unroll` taken out
  restrict              `__restrict__` on every pointer parameter (shows which kernels lack it; only right where buffers do not overlap)

Blocks per SM come from the driver (cuOccupancyMaxActiveBlocksPerMultiprocessor) with the shared memory of the kernel's launch.
"""
import collections, ctypes, glob, hashlib, importlib.util, json, os, re, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

import tilelang.contrib.nvcc as nvcc

ENTRY = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(")
MMA = re.compile(r"mma_sync|warp_gemm|mma_nv|mma_mx")
UNROLL = re.compile(r"^[ \t]*#pragma unroll[ \t]*(\S*)[ \t]*$", re.M)
MAX_DYNAMIC_SHARED = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
OPTIONS = nvcc.default_compile_options()


def run(*command, timeout=600):
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    return done.returncode, done.stdout + done.stderr


def loops(text):
    """How many loops carry an unroll pragma (without and with a count) and how many carry none."""
    out = collections.Counter()
    before = ""
    for line in text.splitlines():
        if re.match(r"\s*for\s*\(", line):
            hit = re.match(r"\s*#pragma unroll\s*(\S*)", before)
            out["none" if not hit else f"unroll {hit[1]}".strip()] += 1
        if line.strip():
            before = line
    return dict(out)


def launches(folder, source):
    """Grid, threads and dynamic shared memory of each kernel launch, from the arguments the host source packs before the call."""
    host, out, values = open(os.path.join(folder, "host_kernel.cu"), errors="replace").read(), {}, {}
    for line in host.splitlines():
        value = re.search(r"\[(\d+)\]\.v_int64\) = \(\(int64_t\)(.*)\);$", line)
        if value:
            values[int(value[1])] = value[2]
        call = re.search(r"TVMFFIFunctionCall\((\w+)_packed, \(TVMFFIAny\*\) stack_ffi_any, (\d+),", line)
        if call and call[1] in ENTRY.findall(source):
            packed = [values.get(i, "?") for i in range(int(call[2]))]
            shared = packed.pop() if packed[-1] != "1" else "0"  # the threads' second and third extents are 1
            out.setdefault(call[1], {"grid": packed[-6:-3], "shared": int(shared) if shared.isdigit() else 0})
    return out


def ptx_edit(ptx, name):
    if name == "none":
        return re.sub(r"\.minnctapersm \d+\n?", "", ptx)
    if name.isdigit():
        return re.sub(r"\.minnctapersm \d+", f".minnctapersm {name}", ptx)
    if name == "nounroll":
        return re.sub(r"(\.address_size 64\n)", r'\1.pragma "nounroll";' + "\n", ptx, count=1)
    directive = {"smem": "enable_smem_spilling", "mma": "mma_throughput"}[name]
    return re.sub(r"(\.entry[^{]*?\)[^{]*)\{", lambda m: m[1] + '{\n.pragma "%s";\n' % directive, ptx, flags=re.S)


def parameters(source):
    """(start, end) of the parameter list of every entry function."""
    for match in ENTRY.finditer(source):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        yield match.end(), end - 1


def source_edit(source, name):
    if name == "restrict":
        for start, end in reversed(list(parameters(source))):
            source = source[:start] + re.sub(r"\*(?!\s*__restrict__)", "* __restrict__", source[start:end]) + source[end:]
        return source
    if name == "dropall":
        return UNROLL.sub("", source)
    lines, before = [], ""
    for line in source.splitlines():
        if re.match(r"\s*for\s*\(", line) and "#pragma" not in before:
            lines.append("#pragma unroll 1")
        lines.append(line)
        if line.strip():
            before = line
    return "\n".join(lines) + "\n"


def sections(path):
    data = open(path, "rb").read()
    offset, = struct.unpack_from("<Q", data, 0x28)
    size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    table = [struct.unpack_from("<IIQQQQ", data, offset + i * size) for i in range(count)]
    out = {}
    for name_at, _, _, _, at, length in table:
        name_at += table[names][4]
        name = data[name_at: data.index(b"\0", name_at)].decode()
        if name.startswith(".text."):
            out[name[6:]] = data[at: at + length]
    return out


class Driver:
    def __init__(self):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.ok(self.cuda.cuInit(0))
        device, self.context = ctypes.c_int(), ctypes.c_void_p()
        self.ok(self.cuda.cuDeviceGet(ctypes.byref(device), 0))
        self.ok(self.cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self.context), device))
        self.ok(self.cuda.cuCtxSetCurrent(self.context))

    @staticmethod
    def ok(code):
        if code:
            raise RuntimeError(f"CUDA error {code}")

    def functions(self, path, shared, threads):
        """Registers, fixed shared memory, local memory and blocks per SM of each entry function."""
        module, out = ctypes.c_void_p(), {}
        self.ok(self.cuda.cuModuleLoad(ctypes.byref(module), path.encode()))
        for name in sections(path):
            function, value = ctypes.c_void_p(), ctypes.c_int()
            self.ok(self.cuda.cuModuleGetFunction(ctypes.byref(function), module, name.encode()))
            facts = {}
            for key, attribute in (("shared", 1), ("local", 3), ("registers", 4)):
                self.ok(self.cuda.cuFuncGetAttribute(ctypes.byref(value), attribute, function))
                facts[key] = value.value
            if shared.get(name):  # more than 48 KiB has to be asked for
                self.ok(self.cuda.cuFuncSetAttribute(function, MAX_DYNAMIC_SHARED, shared[name]))
            blocks = lambda size: (self.ok(self.cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(value), function, threads.get(name, 1), ctypes.c_size_t(size))), value.value)[1]
            facts["blocks"], facts["blocks_registers"] = blocks(shared.get(name) or 0), blocks(0)
            out[name] = facts
        self.ok(self.cuda.cuModuleUnload(module))
        return out


SOURCE_SETTINGS = ("plain1", "dropall", "restrict")
PTX_SETTINGS = ("none", "2", "3", "4", "6", "8", "nounroll", "smem", "mma")


def assemble(path):
    code, log = run("ptxas", "-O3", "-v", "-arch=sm_121a", "-m64", path + ".ptx", "-o", path + ".cubin")
    log = re.sub(r"\s+", " ", log)
    if code:
        return {"error": log[-500:]}
    text = sections(path + ".cubin")
    return {"sha": hashlib.sha1(b"".join(text[k] for k in sorted(text))).hexdigest()[:12],
            "instructions": {k: len(v) // 16 for k, v in text.items()},
            "spills": sum(int(x) for x in re.findall(r"(\d+) bytes spill stores", log)),
            "stack": sum(int(x) for x in re.findall(r"(\d+) bytes stack frame", log)),
            "warnings": re.findall(r"warning : .{0,160}", log)[:3]}


def compile_family(job):
    index, names, path, work = job
    source = open(path, errors="replace").read()
    base = os.path.join(work, str(index))
    to_ptx = lambda name: run("nvcc", "--ptx", "-O3", "-lineinfo", "-gencode", "arch=compute_121a,code=sm_121a", *OPTIONS,
                              "-o", name + ".ptx", name + ".cu")
    out = {"names": names, "path": path, "mma": bool(MMA.search(source)), "loops": loops(source),
           "bounds": re.findall(r"__launch_bounds__\((\d+),\s*(\d+)\)", source),
           "pointers": sum(source[a:b].count("*") for a, b in parameters(source)),
           "restrict": sum(source[a:b].count("__restrict__") for a, b in parameters(source)),
           "maxnreg": "setmaxnreg" in source, "dynamic": "buf_dyn_shmem" in source,
           "fixed_shared": len(re.findall(r"^\s*(?:static\s+)?__shared__\s", source, re.M)), "settings": {}}
    open(base + ".cu", "w").write(source)
    code, log = to_ptx(base)
    if code:
        return out | {"error": log[-500:]}
    ptx = open(base + ".ptx").read()
    out["settings"]["base"] = assemble(base)
    for name in PTX_SETTINGS:
        open(f"{base}-{name}.ptx", "w").write(ptx_edit(ptx, name))
        out["settings"][name] = assemble(f"{base}-{name}")
    for name in SOURCE_SETTINGS:
        open(f"{base}-{name}.cu", "w").write(source_edit(source, name))
        code, log = to_ptx(f"{base}-{name}")
        out["settings"][name] = {"error": log[-500:]} if code else assemble(f"{base}-{name}")
    return out


def main():
    cache, target = sys.argv[1:3]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    wanted = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
    families, began = {}, time.time()
    package = os.path.dirname(importlib.util.find_spec("spark_ds41").origin)
    known = "".join(open(p, errors="replace").read() for p in glob.glob(f"{package}/**/*.py", recursive=True))
    for path in sorted(glob.glob(f"{cache}/**/device_kernel.cu", recursive=True)):
        source = open(path, errors="replace").read()
        names = tuple(dict.fromkeys(ENTRY.findall(source)))
        if names and re.sub(r"_kernel(_\d+)?$", "", names[0]) in known and (wanted is None or any(wanted.search(n) for n in names)):
            families.setdefault(names, []).append((os.path.getmtime(path), path))
    work = tempfile.mkdtemp()
    jobs = [(i, names, max(found)[1], work) for i, (names, found) in enumerate(sorted(families.items()))]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(compile_family, jobs))
    driver = Driver()
    for (index, names, path, _), row in zip(jobs, rows):
        row["variants"] = len(families[names])
        row["launches"] = launches(os.path.dirname(path), open(path, errors="replace").read())
        threads = dict(zip(names, [int(t) for t, _ in row["bounds"]]))
        for name, facts in row["settings"].items():
            if "error" not in facts:
                file = os.path.join(work, str(index) + ("" if name == "base" else f"-{name}") + ".cubin")
                facts["functions"] = driver.functions(file, {k: v["shared"] for k, v in row["launches"].items()}, threads)
    with open(target, "w") as f:
        json.dump(rows, f, indent=1)
    print(len(rows), "families,", sum("error" not in r for r in rows), "compiled,", round(time.time() - began), "s")


main()
