"""Both builds of every TileLang kernel a process launches, on that launch's own arguments.

At a kernel's first launch it is built twice from the same source: as it is, and with
`.pragma "mma_throughput";` as the first statement of each entry function. The launch then

- runs both builds on the same input bytes and compares every byte they write (first MMA_COMPARE launches of a case), and
- with MMA_TIME=1 times them in turn (once a case; warm as trains of launches, cold one by one after 64 MiB of other writes), then goes on with the plain build.

A case is a kernel configuration with the shapes and integers of one launch. Kernels whose machine code does not change are only counted.
Use as a pytest plugin (`-p mma_pairs`) or in every process through a .pth line (`import mma_pairs`).

MMA_OUT: directory of the results, one JSON file a process. MMA_GATE: a file; nothing happens until it exists (engine start-up launches kernels
on made-up inputs). MMA_COMPARE: launches compared for each case (default 12). MMA_BLOCKS, MMA_PAIRS: timing blocks and pairs a block (10, 8).
MMA_SHAPES: timed shapes for each configuration (default 8). MMA_KNOWN: output of code_check.py; kernels it found unchanged are not built again.
MMA_SERVED: a file of configurations (one a line); only these are timed. MMA_DONE: the same; these are left alone.
MMA_CALLS: a regular expression; only kernels whose maker's call matches it are timed.
MMA_FIT: blocks an SM the build with the directive must allow (launch bounds), to tell a lost block from other changes.
MMA_NULL=1: times the plain build against itself, to see what the timing alone produces.
MMA_ALL: a directory. Instead of all that, every kernel this process compiles gets the directive, with a line for each in compiled-PID.txt there.
Needs a TILELANG_CACHE_DIR of its own: the kernel cache cannot see the difference.
"""
import atexit, ctypes, hashlib, importlib.abc, importlib.util, json, math, os, re, statistics, struct, sys, threading, time

OUT = os.environ.get("MMA_OUT")
GATE = os.environ.get("MMA_GATE")
ALL = os.environ.get("MMA_ALL")
TIME = os.environ.get("MMA_TIME") == "1"
COMPARE = int(os.environ.get("MMA_COMPARE", "12"))
BLOCKS, PAIRS = int(os.environ.get("MMA_BLOCKS", "10")), int(os.environ.get("MMA_PAIRS", "8"))
SHAPES = int(os.environ.get("MMA_SHAPES", "8"))
KNOWN = {row["config"]: row.get("changed") for row in json.load(open(os.environ["MMA_KNOWN"]))} if os.environ.get("MMA_KNOWN") else {}
SERVED = set(open(os.environ["MMA_SERVED"]).read().split()) if os.environ.get("MMA_SERVED") else None
CALLS = os.environ.get("MMA_CALLS", "")
DONE = set(open(os.environ["MMA_DONE"]).read().split()) if os.environ.get("MMA_DONE") else set()
FIT = os.environ.get("MMA_FIT")
FLUSH, PAGE = 64 << 20, 2 << 20
NULL = os.environ.get("MMA_NULL") == "1"
TRAIN_US = 500  # a warm sample's launches add up to this: the timer ticks every 1.024 us

DIRECTIVE = 'asm volatile(".pragma \\"mma_throughput\\";");'
ENTRY = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)\s*\(")
state = threading.local()
lock = threading.RLock()
builds, cases, calls, configs, makers = {}, {}, {}, {}, {}
flush_buffer = None


def closing(text, start, left, right):
    depth = 1
    while depth:
        depth += {left: 1, right: -1}.get(text[start], 0)
        start += 1
    return start


def entries(source):
    """(name, parameter text, index of the body's first character) of every entry function."""
    for match in ENTRY.finditer(source):
        end = closing(source, match.end(), "(", ")")
        yield match.group(1), source[match.end(): end - 1], source.index("{", end) + 1


def with_directive(source):
    for _, _, body in reversed(list(entries(source))):
        source = source[:body] + "\n  " + DIRECTIVE + source[body:]
    return source


def has_mma(source):
    return any(re.search(r"mma(?!tic)", line) for line in source.splitlines() if not line.lstrip().startswith("#include"))


def written(source):
    """Names of the pointer parameters that are not const, over all entry functions."""
    names = set()
    for _, params, _ in entries(source):
        for param in params.split(","):
            if "*" in param and "const" not in param.split("*")[0]:
                names.add(re.findall(r"\w+", param)[-1])
    return names


def sections(cubin):
    """(name, bytes) of every section of a cubin."""
    cubin = bytes(cubin)
    offset, = struct.unpack_from("<Q", cubin, 0x28)
    size, count, names = struct.unpack_from("<HHH", cubin, 0x3A)
    header = lambda i: struct.unpack_from("<IIQQQQ", cubin, offset + i * size)
    strings = header(names)[4]
    for i in range(count):
        name_at, kind, _, _, at, length = header(i)
        yield cubin[strings + name_at: cubin.index(b"\0", strings + name_at)].decode(), b"" if kind == 8 else cubin[at: at + length]


def usage(cubin):
    """[registers, stack bytes a thread] of the largest function (attributes 0x2f and 0x11 of .nv.info). A stack means spills."""
    most = {0x2F: 0, 0x11: 0}
    for name, data in sections(cubin):
        at = 0
        while name == ".nv.info" and at + 4 <= len(data):
            form, attribute, length = struct.unpack_from("<BBH", data, at)
            at += 4
            if form == 4:
                if attribute in most and length >= 8:
                    most[attribute] = max(most[attribute], struct.unpack_from("<I", data, at + 4)[0])
                at += length
    return [most[0x2F], most[0x11]]


def text_sections(cubin):
    """The machine code of a cubin: its .text sections by name."""
    return {name: data for name, data in sections(cubin) if name.startswith(".text")}


def function_of(kernel):
    """The kernel's IR. The engine's start loads kernels with an empty stub and drops the IR later: made again from the recorded call."""
    if not getattr(kernel._mma_func, "params", None):
        implementation, args, kwargs = makers[id(kernel)]
        kernel._mma_func = implementation.get_tir(*args, **kwargs)
    return kernel._mma_func


def build(kernel, throughput):
    """A fresh build of `kernel`, and the machine code it got."""
    from tilelang.jit.kernel import JITKernel
    state.throughput, state.binary = throughput, None
    try:
        fresh = JITKernel(func=function_of(kernel), out_idx=getattr(kernel, "_mma_out_idx", None), execution_backend=kernel.execution_backend,
                          target=kernel.target, target_host=kernel.target_host, pass_configs=kernel.pass_configs,
                          compile_flags=kernel.compile_flags)
        return fresh, state.binary
    finally:
        state.throughput = None


def pair(kernel):
    """Both builds of `kernel`, or why there is none."""
    key = id(kernel)
    if key in builds:
        return builds[key]
    source = kernel.kernel_source
    entry = {"kernel": kernel, "name": next(entries(source))[0] if ENTRY.search(source) else "?", "config": hashlib.sha256(source.encode()).hexdigest()[:12], "mma": has_mma(source)}
    entry["atomics"] = bool(re.search(r"\batomic[A-Z]\w+\(", source))
    if entry["name"] == "?":
        entry["skip"] = "no entry function found"
    elif "roce" in entry["name"] or "oneshot" in entry["name"] or '"trap' in source:  # a second launch would wait for what comes once
        entry["skip"] = "waits for the host or the network"
    elif KNOWN.get(entry["config"]) is False:
        entry["skip"] = "same machine code"
    elif entry["config"] in DONE:
        entry["skip"] = "same machine code" if KNOWN.get(entry["config"]) is False else "timed before"
    else:
        try:
            t0 = time.time()
            plain, code = build(kernel, False)
            fast, fast_code = build(kernel, True)
            entry["compile_s"] = round(time.time() - t0, 1)
            if code is None or fast_code is None:
                entry["skip"] = "no binary seen"
            else:
                a, b = text_sections(code), text_sections(fast_code)
                entry["text_bytes"] = [sum(map(len, a.values())), sum(map(len, b.values()))]
                entry["registers_stack"] = [usage(code), usage(fast_code)]
                entry["skip" if a == b else "changed"] = "same machine code" if a == b else True
            names = [str(p.name).removesuffix("_handle") for p in function_of(kernel).params]
            entry.update(plain=plain, fast=fast, writes=[i for i, n in enumerate(names) if n in written(source)], params=names)
            missing = written(source) - set(names)
            if missing and "skip" not in entry:
                entry["skip"] = f"written parameters not found: {sorted(missing)}"
        except Exception as error:  # recorded; the launch goes on with the original
            entry["skip"] = f"build failed: {type(error).__name__}: {str(error)[:300]}"
    made = calls.get(key)
    configs[entry["config"]] = {k: v for k, v in entry.items() if k not in ("kernel", "plain", "fast")} | {"call": made}
    builds[key] = entry
    return entry


def launch_key(entry, args):
    import torch
    return json.dumps([entry["name"], entry["config"], [list(a.shape) if isinstance(a, torch.Tensor) else a if isinstance(a, (int, bool)) else str(type(a).__name__) for a in args]])


def same_bytes(a, b):
    import torch
    flat = lambda x: x.reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)
    return a.shape == b.shape and torch.equal(flat(a), flat(b))


def raw(t):
    """The bytes from the first to the last element of `t`, with what lies between its rows if it is strided."""
    import torch
    span = (sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1) * t.element_size()
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage(), t.storage_offset() * t.element_size(), (span,))


def mapped(start, end):
    """The parts of [start, end) with memory behind them, one per mapping: the engine maps some buffers in part and in many pieces, and
    a copy across that fails or crashes the driver."""
    cuda_driver = ctypes.CDLL("libcuda.so.1")
    base, size, at = ctypes.c_uint64(), ctypes.c_size_t(), start
    while at < end:
        if cuda_driver.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(at)) == 0:
            to = min(end, base.value + size.value)
            yield at, to
        else:
            to = min(end, at + PAGE - at % PAGE)
        at = to


def snapshot(t):
    """A copy of `t`: whole when one mapping holds it, else each mapped piece."""
    import torch
    if not t.numel():
        return t.clone()
    data, start = raw(t), t.data_ptr()
    parts = list(mapped(start, start + data.numel()))
    if parts == [(start, start + data.numel())]:
        return t.clone(memory_format=torch.contiguous_format)
    return [(a - start, b - start, data[a - start:b - start].clone()) for a, b in parts]


def restore(t, copy):
    if isinstance(copy, list):
        data = raw(t)
        for at, to, piece in copy:
            data[at:to].copy_(piece)
    else:
        t.copy_(copy)


def same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(x[:2] == y[:2] and same_bytes(x[2], y[2]) for x, y in zip(a, b))
    return same_bytes(a, b)


def tensors(result):
    import torch
    return [t for t in (result if isinstance(result, (list, tuple)) else [result]) if isinstance(t, torch.Tensor)]


def once(torch, build_, args, kwargs, saved, outputs):
    """One launch from the saved state; copies of everything it wrote."""
    for t, copy in zip(outputs, saved):
        restore(t, copy)
    result = tensors(build_.torch_function(*args, **kwargs))
    torch.cuda.synchronize()
    return [snapshot(t) for t in outputs] + result


def timed(torch, build_, args, kwargs, cold, repeats, reset=()):
    """Microseconds a launch. `reset`: (tensor, copy) pairs put back before each launch of a train, inside the time (`build_` None: only that)."""
    if cold:
        flush_buffer.zero_()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        for t, copy in reset:
            restore(t, copy)
        if build_:
            build_.torch_function(*args, **kwargs)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1e3 / repeats


def middle(values, single=False):
    """Mean without the lowest and highest eighth. A median of times on the timer's 1.024 us ticks would jump by whole ticks.
    Short single launches: mean of all within two ticks (or a tenth) of the median. Most of them read the same tick, so cutting the ends
    would throw away the few that read another, and with them the difference. Times in two groups have a median between them: then the first way."""
    if single:
        near = statistics.median(values)
        kept = [v for v in values if abs(v - near) <= max(2.1, near / 10)]
        if len(kept) > len(values) / 2:
            return statistics.fmean(kept)
    values, cut = sorted(values), len(values) // 8
    return statistics.fmean(values[cut: len(values) - cut])


def measure(torch, entry, args, kwargs, saved, outputs):
    global flush_buffer
    if flush_buffer is None:
        flush_buffer = torch.empty(FLUSH, dtype=torch.uint8, device="cuda")
    arms = (entry["plain"], entry["plain"] if NULL else entry["fast"])
    until = time.time() + 0.05  # clocks up, both builds loaded
    while time.time() < until:
        for arm in arms:
            for t, copy in zip(outputs, saved):
                restore(t, copy)
            timed(torch, arm, args, kwargs, False, 1)
    out = {}
    for cold in (False, True):
        one = timed(torch, arms[0], args, kwargs, False, 1)
        repeats = 1 if cold else max(1, min(64, math.ceil(TRAIN_US / max(one, 1))))
        # A kernel with atomics adds to what it finds, so its counters start over before every launch. In a train that is part of the time:
        # the same for both builds, and measured alone and taken off.
        # Only what a launch changes: a weight array of 1 GB among the arguments would otherwise cost 500 times the kernel.
        reset = ()
        if entry.get("atomics") and repeats > 1:
            after = once(torch, arms[0], args, kwargs, saved, outputs)
            reset = [(t, copy) for t, copy, new in zip(outputs, saved, after) if not same(copy, new)]
            del after
        extra = middle([timed(torch, None, args, kwargs, False, repeats, reset) for _ in range(32)]) if reset else 0
        single = repeats == 1 and one < 100
        pairs = PAIRS if one * repeats > TRAIN_US / 2 else 4 * PAIRS  # single short launches: only their mean resolves less than a tick
        samples, blocks = ([], []), []
        for _ in range(BLOCKS):
            for t, copy in zip(outputs, saved):
                restore(t, copy)
            block = ([], [])
            for p in range(pairs):
                for arm in ((0, 1) if p % 2 else (1, 0)):
                    if entry.get("atomics") and not reset:
                        for t, copy in zip(outputs, saved):
                            restore(t, copy)
                    block[arm].append(timed(torch, arms[arm], args, kwargs, cold, repeats, reset) - extra)
            blocks.append(middle(block[0], single) / middle(block[1], single) - 1)
            for arm in (0, 1):
                samples[arm].extend(block[arm])
        out["cold" if cold else "warm"] = {
            "without_us": round(middle(samples[0], single), 3), "with_us": round(middle(samples[1], single), 3), "reset_us": round(extra, 3),
            "faster_pct": round(100 * statistics.median(blocks), 2),
            "spread_pct": [round(100 * min(blocks), 2), round(100 * max(blocks), 2)], "repeats": repeats, "pairs": pairs}
    return out


def origin(args):
    """Where the timed launch's arguments are, and who launched it: {"addresses": [[address, bytes], ...], "layer": ..., "callers": [...]}."""
    import torch
    found = {"addresses": [[hex(a.data_ptr()), a.numel() * a.element_size()] if isinstance(a, torch.Tensor) else None for a in args], "layer": None, "callers": []}
    frame = sys._getframe(1)
    while frame is not None and len(found["callers"]) < 12:
        code = frame.f_code
        if code.co_filename != __file__:
            found["callers"].append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}")
        for holder in (frame.f_locals.get("self"), frame.f_locals.get("layer")):
            for name in ("layer_idx", "layer_id", "layer_index", "layer_name", "prefix"):
                value = getattr(holder, "__dict__", {}).get(name)
                if found["layer"] is None and isinstance(value, (int, str)):
                    found["layer"] = f"{type(holder).__name__}.{name}={value}"
        frame = frame.f_back
    return found


def on_launch(kernel, args, kwargs):
    """Compare and time this launch. The caller then launches the original build."""
    import torch
    entry = pair(kernel)
    key = launch_key(entry, args)
    case = cases.setdefault(key, {"launches": 0, "compared": 0, "differs": 0, "plain_differs": 0})
    case["launches"] += 1
    if kwargs:
        case["note"] = "called with keyword arguments, not compared"
        return
    time_it = TIME and "time" not in case and (SERVED is None or entry["config"] in SERVED) and re.search(CALLS, calls.get(id(kernel), ""))
    if "skip" in entry or (case["compared"] >= COMPARE and not time_it):
        return
    if OUT:  # names the kernel if the process dies in the next lines
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/last-{os.getpid()}.txt", "w") as f:
            f.write(key)
    numbers = [i for i in entry["writes"] if i < len(args) and isinstance(args[i], torch.Tensor)]
    outputs = [args[i] for i in numbers]
    size = sum(t.numel() * t.element_size() for t in outputs)
    with open("/proc/meminfo") as f:  # shared with the CPU: what the file cache or torch's own cache could give up counts as free
        available = next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable"))
    free = max(torch.cuda.mem_get_info()[0], available - (8 << 30)) + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if size * 4 > free:
        case["note"] = f"not compared: writes {size >> 20} MiB with {free >> 20} MiB free"
        return
    torch.cuda.synchronize()
    saved = [snapshot(t) for t in outputs]
    if case["compared"] < COMPARE:
        first = once(torch, entry["plain"], args, kwargs, saved, outputs)
        fast = once(torch, entry["fast"], args, kwargs, saved, outputs)
        where = lambda copies: [i for i, a, b in zip(numbers + ["result"] * len(copies), first, copies) if not same(a, b)]
        if found := where(fast):  # is the plain build itself repeatable on these bytes? The numbers are those of the differing arguments.
            repeated = [i for _ in range(3) for i in where(once(torch, entry["plain"], args, kwargs, saved, outputs))]
            case["plain_differs"] += bool(repeated)
            case["differs"] += 1
            case["differs_in"] = sorted(set(case.get("differs_in", [])) | set(found), key=str)
            case["plain_differs_in"] = sorted(set(case.get("plain_differs_in", [])) | set(repeated), key=str)
        case["compared"] += 1
        del first, fast
    if time_it:
        shapes = configs[entry["config"]].setdefault("timed", 0)
        if shapes < SHAPES:
            configs[entry["config"]]["timed"] += 1
            case |= origin(args)
            case["time"] = measure(torch, entry, args, kwargs, saved, outputs)
        else:
            case["time"] = None
    for t, copy in zip(outputs, saved):
        restore(t, copy)
    torch.cuda.synchronize()


def save():
    if OUT and cases:
        os.makedirs(OUT, exist_ok=True)
        path = f"{OUT}/pairs-{os.getpid()}.json"
        with lock:
            text = json.dumps({"configs": configs, "cases": [dict(json_key=json.loads(k), **v) for k, v in list(cases.items())]}, default=str)
        with open(path + ".new", "w") as f:
            f.write(text)
        os.replace(path + ".new", path)


def install():
    kernel_module = importlib.import_module("tilelang.jit.kernel")
    jit_module = importlib.import_module("tilelang.jit")
    backend = importlib.import_module("tilelang.cuda.backend")
    import tvm_ffi
    compile_ = backend.tilelang_callback_cuda_compile

    def compile_all(code, target, pass_config=None):
        with open(f"{ALL}/compiled-{os.getpid()}.txt", "a") as f:
            f.write(f"{hashlib.sha256(code.encode()).hexdigest()[:12]} {len(list(entries(code)))}\n")
        return compile_(with_directive(code), target, pass_config)

    if ALL:
        os.makedirs(ALL, exist_ok=True)
        tvm_ffi.register_global_func("tilelang_callback_cuda_compile", f=compile_all, override=True)
        return

    def compile_cuda(code, target, pass_config=None):
        throughput = getattr(state, "throughput", None)
        if throughput and FIT:
            code = re.sub(r"__launch_bounds__\((\d+), 1\)", rf"__launch_bounds__(\1, {FIT})", code)
        binary = compile_(with_directive(code) if throughput else code, target, pass_config)
        if throughput is not None:
            state.binary = bytes(binary)
        return binary

    tvm_ffi.register_global_func("tilelang_callback_cuda_compile", f=compile_cuda, override=True)

    init, launch, make = kernel_module.JITKernel.__init__, kernel_module.JITKernel.__call__, jit_module.JITImpl.__call__

    def remember(self, func=None, out_idx=None, *args, **kwargs):
        self._mma_out_idx, self._mma_func = out_idx, func
        return init(self, func, out_idx, *args, **kwargs)

    def made(self, *args, **kwargs):
        kernel = make(self, *args, **kwargs)
        if isinstance(kernel, kernel_module.JITKernel) and id(kernel) not in calls:
            name = getattr(getattr(self.func, "orig_func", self.func), "__name__", "?")
            makers[id(kernel)] = self, args, dict(kwargs)
            calls[id(kernel)] = f"{name}({', '.join([*map(repr, args), *(f'{k}={v!r}' for k, v in kwargs.items())])})"
        return kernel

    last = [time.time()]

    def launched(self, *args, **kwargs):
        if not getattr(state, "inside", False) and (GATE is None or os.path.exists(GATE)):
            import torch
            if not torch.cuda.is_current_stream_capturing():
                state.inside = True
                try:
                    with lock:
                        on_launch(self, args, kwargs)
                finally:
                    state.inside = False
                if time.time() - last[0] > 5:
                    last[0] = time.time()
                    save()
        return launch(self, *args, **kwargs)

    kernel_module.JITKernel.__init__ = remember
    kernel_module.JITKernel.__call__ = launched
    jit_module.JITImpl.__call__ = made
    atexit.register(save)


class AfterImport(importlib.abc.MetaPathFinder):
    """Installs once a process imports tilelang itself, so other processes of the engine are left alone."""

    def find_spec(self, name, path, target=None):
        if name != "tilelang":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            install()

        spec.loader.exec_module = exec_module
        return spec


if OUT or ALL:
    if "tilelang" in sys.modules:
        install()
    else:
        sys.meta_path.insert(0, AfterImport())
