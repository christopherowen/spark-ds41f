# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No kernel reads as constant memory what a kernel that may still run writes.

A chained kernel (``tilelang/pdl.py``) starts beside the kernel launched before it and
waits. A read through ``__ldg`` or a ``const T* __restrict__`` parameter is
``ld.global.nc``: a promise that nobody writes the address while the kernel runs, so
the compiler may place it before the wait, and it may return what a cache held before.
That is right for weights and wrong for a buffer the kernel before writes.

``Launches`` records the launches of TileLang kernels: for each kernel that waits, the
buffers it shares with the kernel before it on the stream, or with the last kernel of a
stream joined since. A kernel launches the next one only after its own wait, so nothing
older is still running. ``findings`` compiles those kernels to PTX and keeps the buffers
that the kernel before stores to, with whether the waiting one reads them through
``ld.global.nc``.

A torch kernel between two TileLang kernels is not seen; the check then asks for more
than it must. Memory that was given back since the kernel before was launched does not
count: whoever holds it now had something else write it.
"""

import contextlib
import importlib
import re
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.multiprocessing.reductions import StorageWeakRef

WAIT = "cudaGridDependencySynchronize()"
_ENTRY = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(")


def _closing(text: str, start: int, open_: str, close: str) -> int:
    """The index just past the bracket closing the one before ``start``."""
    depth = 1
    while depth:
        depth += {open_: 1, close: -1}.get(text[start], 0)
        start += 1
    return start


def entries(source: str):
    """``(name, pointer parameter names, parameter names, waits)`` of each kernel."""
    out = []
    for match in _ENTRY.finditer(source):
        end = _closing(source, match.end(), "(", ")")
        if source[end:].lstrip().startswith(";"):  # its declaration
            continue
        params = [p for p in source[match.end() : end - 1].split(",") if p.strip()]
        names = [re.findall(r"\w+", p)[-1] for p in params]
        pointers = [n for n, p in zip(names, params) if "*" in p]
        body = source.index("{", end) + 1
        waits = WAIT in source[body : _closing(source, body, "{", "}")]
        out.append((match[1], pointers, names, waits))
    return out


def constant_and_written(ptx: str, name: str, params: list[str]):
    """The parameters of kernel ``name`` whose addresses an ``ld.global.nc`` reads, and
    those a store or an atomic writes; ``"?"`` for an address that leads to none."""
    start = ptx.index(f".entry {name}(")
    stop = ptx.find(".entry ", start + 8)
    code, made_from, constant, written = [], {}, set(), set()
    for line in ptx[start : stop if stop > 0 else None].splitlines():
        line = re.sub(r"^\s*(@!?%p\d+)?\s*", "", line.split("//")[0])
        words = re.findall(r"[%\w.:]+", line)
        if len(words) > 1:
            code.append((words, re.search(r"\[(%rd\d+)", line)))
    for words, _ in code:
        found = re.search(r"_param_(\d+)$", words[2]) if len(words) > 2 else None
        if words[0].startswith("ld.param") and found:
            made_from[words[1]] = {params[int(found[1])]}
    grew = True
    while grew:
        grew = False
        for words, _ in code:
            if re.match(r"(add|sub|cvta|mov|mad|selp|shl|or)\.\S*(64|wide)", words[0]):
                new = set().union(*(made_from.get(w, set()) for w in words[2:]))
                new -= made_from.get(words[1], set())
                if new:
                    made_from.setdefault(words[1], set()).update(new)
                    grew = True
    for words, address in code:
        if address is None:
            continue
        if words[0].startswith("ld.global.nc"):
            constant |= made_from.get(address[1], {"?"})
        elif re.match(r"(st|atom|red)\.(?!shared|local)|cp\.\S*global\.shared", words[0]):
            written |= made_from.get(address[1], {"?"})
    return constant, written


def _extent(tensor: torch.Tensor) -> tuple[int, int]:
    """The bytes from the tensor's first to its last element."""
    last = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    start = tensor.data_ptr()
    return start, start + (last + 1) * tensor.element_size()


class Launches:
    def __init__(self):
        # stream -> the kernels that may still run: (kernel, name, {buffer: (first, last,
        # its storage)})
        self.running: dict[int, list] = {}
        self.recorded: dict[int, list] = {}  # event -> the same, when recorded
        self.kernels: dict[int, tuple] = {}  # id -> (kernel, entries)
        # ((reader, its name, input), (writer, its name, buffer)), kernels by id
        self.shared: set[tuple] = set()
        self.unnamed: set[str] = set()

    def launched(self, kernel, args: tuple, result) -> None:
        if id(kernel) not in self.kernels:
            self.kernels[id(kernel)] = kernel, entries(kernel.get_kernel_source())
        found = self.kernels[id(kernel)][1]
        stream = torch.cuda.current_stream().cuda_stream
        params = getattr(kernel.prim_func, "params", None)
        if not params:
            self.unnamed.add(found[0][0])
            self.running[stream] = []
            return
        names = [str(p.name).removesuffix("_handle") for p in params]
        returned = kernel.out_idx if len(args) < len(names) else []
        given = dict(zip((n for i, n in enumerate(names) if i not in returned), args))
        results = result if isinstance(result, (list, tuple)) else [result]
        given.update(zip((names[i] for i in returned), results))
        extents = {
            n: (*_extent(t), StorageWeakRef(t.untyped_storage()))
            for n, t in given.items()
            if isinstance(t, torch.Tensor) and t.is_cuda and t.numel()
        }
        for name, pointers, _, waits in found:  # a module's kernels, in launch order
            own = {p: extents[p] for p in pointers if p in extents}
            for writer, its_name, buffers in self.running.get(stream, []) if waits else ():
                for param, (start, end, _) in own.items():
                    for buffer, (first, last, storage) in buffers.items():
                        if start < last and first < end and not storage.expired():
                            self.shared.add(
                                ((id(kernel), name, param), (writer, its_name, buffer))
                            )
            self.running[stream] = [(id(kernel), name, own)]

    def findings(self) -> list[tuple[str, str, str, str, bool]]:
        """``(reader, input, writer, its buffer, read as constant memory)`` for every
        buffer of a waiting kernel that a kernel which may still run stores to."""

        def compiled(key):
            kernel, found = self.kernels[key]
            ptx = kernel._get_ptx(verbose=False)
            return {
                name: constant_and_written(ptx, name, names)
                for name, _, names, _ in found
            }

        used = sorted({side[0] for pair in self.shared for side in pair})
        with ThreadPoolExecutor(8) as pool:
            known = dict(zip(used, pool.map(compiled, used)))
        out = set()
        for (reader, name, param), (writer, its_name, buffer) in self.shared:
            constant, _ = known[reader][name]
            _, written = known[writer][its_name]
            if written & {buffer, "?"}:
                out.add((name, param, its_name, buffer, bool(constant & {param, "?"})))
        return sorted(out)


def problems(findings) -> list[str]:
    return [
        f"{name}: reads {param} as constant memory, but {writer}, launched just before,"
        f" writes it ({buffer})"
        for name, param, writer, buffer, constant in findings
        if constant
    ]


@contextlib.contextmanager
def recording(launches: Launches | None = None):
    """Records every launch of a TileLang kernel and every event between streams."""
    launches = launches or Launches()
    kernels = importlib.import_module("tilelang.jit.kernel").JITKernel
    event = torch.cuda.Event
    call, record, wait = kernels.__call__, event.record, event.wait

    def recorded_call(self, *args, **kwargs):
        result = call(self, *args, **kwargs)
        launches.launched(self, args, result)
        return result

    def recorded_record(self, stream=None):
        stream = stream or torch.cuda.current_stream()
        launches.recorded[id(self)] = list(launches.running.get(stream.cuda_stream, []))
        return record(self, stream)

    def recorded_wait(self, stream=None):
        stream = stream or torch.cuda.current_stream()
        launches.running.setdefault(stream.cuda_stream, []).extend(
            launches.recorded.get(id(self), [])
        )
        return wait(self, stream)

    kernels.__call__ = recorded_call
    event.record, event.wait = recorded_record, recorded_wait
    try:
        yield launches
    finally:
        kernels.__call__ = call
        event.record, event.wait = record, wait
