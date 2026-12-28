"""Times a TileLang kernel against itself with one compiler setting changed, on the arguments of its own launches.

A pytest plugin (`-p pairs`), or `import pairs` in every process through a .pth line. PAIRS_SETTINGS names a JSON file:

    {"mhc_project_streams_kernel": ["min 3", "bounds none"], ...}     kernel entry function -> settings

At a launch of a named kernel, the plain source and each setting are built. Then, once for each case (configuration, shapes and integers of the launch):

- every byte written is compared on the same input bytes, PAIRS_COMPARE times (default 6), and
- with PAIRS_TIME=1 the plain build and each setting are timed in alternating pairs: 10 blocks of 8 pairs, cold L2 (64 MiB written first) and warm.

Settings: `min N` and `bounds none` change the launch bounds; `plain N` writes `#pragma unroll N` before every loop without a pragma; `restrict` marks
every pointer parameter, `restrict inputs` the const ones; `nounroll` puts the module-wide pragma into the PTX. {"name": ..., "replace": [[old, new], ...]} edits the source by text.
PAIRS_OUT: directory for one JSON file a process. PAIRS_GATE: a file; nothing happens until it exists. PAIRS_SHAPES: timed cases a configuration (8).
"""
import atexit, hashlib, importlib, importlib.abc, importlib.util, json, os, re, statistics, struct, sys, threading, time

OUT, GATE, TIME = os.environ.get("PAIRS_OUT"), os.environ.get("PAIRS_GATE"), os.environ.get("PAIRS_TIME") == "1"
COMPARE, SHAPES = int(os.environ.get("PAIRS_COMPARE", "6")), int(os.environ.get("PAIRS_SHAPES", "8"))
BLOCKS, PAIRS, FLUSH = 10, 8, 64 << 20
COUNTING = {"w2_l2_ticket_band_kernel"}  # hand out work through counters in memory: a second launch finds nothing left to do
WANTED = json.load(open(os.environ["PAIRS_SETTINGS"])) if "PAIRS_SETTINGS" in os.environ else {}
ENTRY = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(")
state, lock = threading.local(), threading.RLock()
builds, configs, cases, calls, makers, buffers = {}, {}, {}, {}, {}, []


def parameters(source):
    for match in ENTRY.finditer(source):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        yield match.end(), end - 1


def edited(source, setting):
    if isinstance(setting, dict):
        for old, new in setting["replace"]:
            if old not in source:
                raise ValueError(f"not in the source: {old[:80]}")
            source = source.replace(old, new)
        return source
    kind, _, value = setting.partition(" ")
    if kind == "bounds":
        return re.sub(r"__launch_bounds__\((\d+), \d+\)", r"__launch_bounds__(\1)", source)
    if kind == "min":
        return re.sub(r"__launch_bounds__\((\d+), \d+\)", rf"__launch_bounds__(\1, {value})", source)
    if kind == "restrict":  # `restrict`: every pointer; `restrict inputs`: only what the kernel does not write
        for start, end in reversed(list(parameters(source))):
            params = [p if value == "inputs" and "const" not in p.split("*")[0] else re.sub(r"\*(?!\s*__restrict__)", "* __restrict__", p)
                      for p in source[start:end].split(",")]
            source = source[:start] + ",".join(params) + source[end:]
        return source
    if kind == "plain":
        lines, before = [], ""
        for line in source.splitlines():
            if re.match(r"\s*for\s*\(", line) and "#pragma" not in before:
                lines.append(f"#pragma unroll {value}")
            lines.append(line)
            before = line if line.strip() else before
        return "\n".join(lines) + "\n"
    raise ValueError(setting)


def without_unrolling(source):
    """A cubin of `source` with .pragma "nounroll" for the whole module."""
    import subprocess, tempfile
    from tilelang.contrib import nvcc
    with tempfile.TemporaryDirectory() as folder:
        base = f"{folder}/k"
        open(base + ".cu", "w").write(source)
        subprocess.run(["nvcc", "--ptx", "-O3", "-lineinfo", "-gencode", "arch=compute_121a,code=sm_121a", *nvcc.default_compile_options(),
                        "-o", base + ".ptx", base + ".cu"], check=True, capture_output=True)
        text = open(base + ".ptx").read().replace(".address_size 64\n", '.address_size 64\n.pragma "nounroll";\n', 1)
        open(base + ".ptx", "w").write(text)
        subprocess.run(["ptxas", "-O3", "-arch=sm_121a", "-m64", base + ".ptx", "-o", base + ".cubin"], check=True, capture_output=True)
        return open(base + ".cubin", "rb").read()


def label(setting):
    return setting["name"] if isinstance(setting, dict) else setting


def machine_code(cubin):
    cubin = bytes(cubin)
    offset, = struct.unpack_from("<Q", cubin, 0x28)
    size, count, names = struct.unpack_from("<HHH", cubin, 0x3A)
    table = [struct.unpack_from("<IIQQQQ", cubin, offset + i * size) for i in range(count)]
    name = lambda row: cubin[table[names][4] + row[0]: cubin.index(b"\0", table[names][4] + row[0])]
    return b"".join(cubin[r[4]: r[4] + r[5]] for r in table if name(r).startswith(b".text"))


def function_of(kernel):
    """The kernel's IR. The engine loads kernels with an empty stub and drops the IR later: made again from the recorded call."""
    if not getattr(kernel._pairs_func, "params", None):
        implementation, args, kwargs = makers[id(kernel)]
        kernel._pairs_func = implementation.get_tir(*args, **kwargs)
    return kernel._pairs_func


def build(kernel, setting):
    from tilelang.jit.kernel import JITKernel
    state.setting, state.binary = setting, None
    try:
        made = JITKernel(func=function_of(kernel), out_idx=kernel._pairs_out_idx, execution_backend=kernel.execution_backend,
                         target=kernel.target, target_host=kernel.target_host, pass_configs=kernel.pass_configs, compile_flags=kernel.compile_flags)
        return made, machine_code(state.binary)
    finally:
        state.setting = None


def arms(kernel):
    """The plain build and one for each setting that changes the machine code, or None for a kernel that is not named."""
    if id(kernel) in builds:
        return builds[id(kernel)]
    source, entry = kernel.kernel_source, None
    names = ENTRY.findall(source)
    settings = next((WANTED[n] for n in names if n in WANTED), None)
    if settings:
        written = {re.findall(r"\w+", p)[-1] for a, b in parameters(source) for p in source[a:b].split(",") if "*" in p and "const" not in p.split("*")[0]}
        params = [str(p.name).removesuffix("_handle") for p in function_of(kernel).params]
        returned = kernel._pairs_out_idx
        returned = [i % len(params) for i in (returned if isinstance(returned, (list, tuple)) else [] if returned is None else [returned])]
        passed = [n for i, n in enumerate(params) if i not in returned]  # what the caller hands over; the rest comes back as the result
        plain, code = build(kernel, "")
        entry = {"config": hashlib.sha256(source.encode()).hexdigest()[:12], "name": names[0], "plain": plain, "arms": {},
                 "writes": [i for i, n in enumerate(passed) if n in written]}
        note = {"name": names[0], "call": calls.get(id(kernel)), "writes": sorted(written), "missing": sorted(written - set(params)), "settings": {}, "timed": 0}
        for setting in settings:
            try:
                made, other = build(kernel, setting)
                note["settings"][label(setting)] = "same machine code" if other == code else f"{len(code) // 16} to {len(other) // 16} instructions"
                if other != code:
                    entry["arms"][label(setting)] = made
            except Exception as error:
                note["settings"][label(setting)] = f"{type(error).__name__}: {str(error)[:300]}"
        configs[entry["config"]] = note
        if note["missing"] or not entry["arms"]:
            entry = None
    builds[id(kernel)] = entry
    return entry


def timed(torch, kernel, launches, cold, reset=None):
    """Microseconds a launch, over one launch for each argument list in `launches`. `reset` puts back what a kernel that counts its launches wrote.

    The 64 MiB write empties the L2 cache and keeps the GPU busy while the host queues the launches: otherwise a short kernel is timed at the
    host's launch rate. A warm sample brings its data back with one launch before the clock starts."""
    if reset:
        reset(launches)
    buffers[0].zero_()
    if not cold:
        kernel.torch_function(*launches[0])
        if reset:
            reset(launches)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for args in launches:
        kernel.torch_function(*args)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1e3 / len(launches)


def cold_copies(torch, kernel, args, reset):
    """Argument lists to launch one after another on a cold cache. A single short launch reads in steps of 1 to 2 us, so it gets up to 16 copies."""
    size = sum(a.numel() * a.element_size() for a in args if isinstance(a, torch.Tensor))
    count = min(16, int(150 / max(timed(torch, kernel, [args], True, reset), 1)) + 1, max(1, (2 << 30) // max(size, 1)))
    try:
        copies = [[a.clone() if isinstance(a, torch.Tensor) else a for a in args] for _ in range(count)] if count > 1 else [args]
        timed(torch, kernel, copies, True, reset)
        return copies
    except Exception:  # a layout that a copy does not keep
        return [args]


def middle(values):
    """Mean without the lowest and the highest value."""
    return statistics.mean(sorted(values)[1:-1])


def measure(torch, plain, other, args, restore, reset):
    if not buffers:
        buffers.append(torch.empty(FLUSH, dtype=torch.uint8, device="cuda"))
    until, out = time.time() + 0.05, {}
    while time.time() < until:  # clocks up, both builds loaded
        timed(torch, plain, [args], False, reset), timed(torch, other, [args], False, reset)
    for cold in (True, False):
        launches = (cold_copies(torch, plain, args, reset) if cold else
                    [args] * (1 if reset else max(1, min(8, int(60 / max(timed(torch, plain, [args], False), 1))))))
        blocks, samples = [], ([], [])
        for _ in range(BLOCKS):
            restore()
            block = ([], [])
            for p in range(PAIRS):
                for arm in ((0, 1) if p % 2 else (1, 0)):
                    block[arm].append(timed(torch, (plain, other)[arm], launches, cold, reset))
            blocks.append(100 * (middle(block[0]) / middle(block[1]) - 1))
            samples[0].extend(block[0]), samples[1].extend(block[1])
        out["cold" if cold else "warm"] = {"plain_us": round(middle(samples[0]), 3), "with_us": round(middle(samples[1]), 3), "launches": len(launches),
                                           "faster_pct": round(statistics.median(blocks), 2), "spread_pct": [round(min(blocks), 2), round(max(blocks), 2)]}
    return out


def on_launch(kernel, args):
    import torch
    entry = arms(kernel)
    if not entry:
        return
    shape = [list(a.shape) if isinstance(a, torch.Tensor) else a if isinstance(a, (int, bool)) else type(a).__name__ for a in args]
    case = cases.setdefault(json.dumps([entry["name"], entry["config"], shape]), {"launches": 0, "compared": 0, "differs": {}, "plain_differs": 0, "time": {}})
    case["launches"] += 1
    want_time = TIME and not case["time"] and configs[entry["config"]]["timed"] < SHAPES
    if case["compared"] >= COMPARE and not want_time:
        return
    outputs = [args[i] for i in entry["writes"] if i < len(args) and isinstance(args[i], torch.Tensor)]
    if 4 * sum(t.numel() * t.element_size() for t in outputs) > torch.cuda.mem_get_info()[0]:
        case["note"] = "not compared: too little free memory"
        return
    torch.cuda.synchronize()
    saved = [t.clone() for t in outputs]

    def restore():
        for t, copy in zip(outputs, saved):
            t.copy_(copy)

    def reset(launches):
        for launch in launches:
            for i, copy in zip([i for i in entry["writes"] if i < len(args) and isinstance(args[i], torch.Tensor)], saved):
                launch[i].copy_(copy)

    def once(which):
        restore()
        result = which.torch_function(*args)
        torch.cuda.synchronize()
        result = [t for t in (result if isinstance(result, (list, tuple)) else [result]) if isinstance(t, torch.Tensor)]
        return [t.reshape(-1).contiguous().view(torch.uint8).clone() for t in outputs + result]

    if case["compared"] < COMPARE:
        first = once(entry["plain"])
        stable = [torch.equal(a, b) for a, b in zip(first, once(entry["plain"]))]  # outputs that the plain build repeats
        case["plain_differs"] += not all(stable)
        if not all(stable):
            case["not_repeated"] = sorted({*case.get("not_repeated", []), *(i for i, same in enumerate(stable) if not same)})
        for name, other in entry["arms"].items():
            case["differs"][name] = case["differs"].get(name, 0) + (not all(torch.equal(a, b) for a, b, same in zip(first, once(other), stable) if same))
        case["compared"] += 1
    if want_time:
        configs[entry["config"]]["timed"] += 1
        for name, other in entry["arms"].items():
            case["time"][name] = measure(torch, entry["plain"], other, list(args), restore, reset if entry["name"] in COUNTING else None)
    restore()
    torch.cuda.synchronize()


def save():
    if OUT and configs:
        os.makedirs(OUT, exist_ok=True)
        path = f"{OUT}/pairs-{os.getpid()}.json"
        with lock, open(path + ".new", "w") as f:
            json.dump({"configs": configs, "cases": [{"case": json.loads(k)} | v for k, v in cases.items()]}, f, indent=1, default=str)
        os.replace(path + ".new", path)


def install():
    kernels, jit = importlib.import_module("tilelang.jit.kernel"), importlib.import_module("tilelang.jit")
    backend = importlib.import_module("tilelang.cuda.backend")
    import tvm_ffi
    compile_ = backend.tilelang_callback_cuda_compile

    def compile_cuda(code, target, pass_config=None):
        setting = getattr(state, "setting", None)
        if setting == "nounroll":
            binary = without_unrolling(code)
        else:
            binary = compile_(edited(code, setting) if setting else code, target, pass_config)
        if setting is not None:
            state.binary = bytes(binary)
        return binary

    tvm_ffi.register_global_func("tilelang_callback_cuda_compile", f=compile_cuda, override=True)
    init, launch, make, last = kernels.JITKernel.__init__, kernels.JITKernel.__call__, jit.JITImpl.__call__, [time.time()]

    def remember(self, func=None, out_idx=None, *args, **kwargs):
        self._pairs_out_idx, self._pairs_func = out_idx, func
        return init(self, func, out_idx, *args, **kwargs)

    def made(self, *args, **kwargs):
        kernel = make(self, *args, **kwargs)
        if isinstance(kernel, kernels.JITKernel) and id(kernel) not in calls:
            name = getattr(getattr(self.func, "orig_func", self.func), "__name__", "?")
            makers[id(kernel)] = self, args, dict(kwargs)
            calls[id(kernel)] = f"{name}({', '.join([*map(repr, args), *(f'{k}={v!r}' for k, v in kwargs.items())])})"[:1500]
        return kernel

    def launched(self, *args, **kwargs):
        if not kwargs and not getattr(state, "inside", False) and (GATE is None or os.path.exists(GATE)):
            import torch
            if not torch.cuda.is_current_stream_capturing():
                state.inside = True
                try:
                    with lock:
                        on_launch(self, args)
                finally:
                    state.inside = False
                if time.time() - last[0] > 5:
                    last[0] = time.time()
                    save()
        return launch(self, *args, **kwargs)

    kernels.JITKernel.__init__, kernels.JITKernel.__call__, jit.JITImpl.__call__ = remember, launched, made
    atexit.register(save)


class AfterImport(importlib.abc.MetaPathFinder):
    """Installs once a process imports TileLang itself, so the engine's other processes are left alone."""

    def find_spec(self, name, path, target=None):
        if name != "tilelang":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module
        spec.loader.exec_module = lambda module: (run(module), install())[0]
        return spec


if WANTED:
    install() if "tilelang" in sys.modules else sys.meta_path.insert(0, AfterImport())
