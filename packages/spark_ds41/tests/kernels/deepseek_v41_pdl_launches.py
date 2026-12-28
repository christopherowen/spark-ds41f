# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No kernel reads as constant memory what a kernel that may still run writes.

A chained kernel (``tilelang/pdl.py``) starts beside the kernel launched before it and
waits. A read through ``__ldg`` or a ``const T* __restrict__`` parameter is
``ld.global.nc``: a promise that nobody writes the address while the kernel runs, so
the compiler may place it before the wait, and it may return what a cache held before.
That is right for weights and wrong for a buffer the kernel before writes.

``Launches`` records the launches of TileLang kernels: for each kernel that waits, the
inputs that the kernel before it on the stream writes, or the last kernel of a stream
joined since. A kernel launches the next one only after its own wait, so nothing older
is still running. ``constant_reads`` compiles the recorded kernels to PTX and names
every such input behind an ``ld.global.nc``.

A torch kernel between two TileLang kernels is not seen; the check then asks for more
than it must.
"""

import contextlib
import importlib
import re
from concurrent.futures import ThreadPoolExecutor

import torch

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
    """``(name, [(parameter, is a pointer, is const)], waits)`` of each kernel."""
    out = []
    for match in _ENTRY.finditer(source):
        end = _closing(source, match.end(), "(", ")")
        params = [
            (re.findall(r"\w+", p)[-1], "*" in p, "const" in p.split("*")[0])
            for p in source[match.end() : end - 1].split(",")
            if p.strip()
        ]
        body = source.index("{", end) + 1
        waits = WAIT in source[body : _closing(source, body, "{", "}")]
        out.append((match[1], params, waits))
    return out


def constant_parameters(ptx: str, name: str, params: list[str]) -> set[str]:
    """The parameters of kernel ``name`` that an ``ld.global.nc`` address is made
    from; ``"?"`` for an address that leads to none."""
    start = ptx.index(f".entry {name}(")
    stop = ptx.find(".entry ", start + 8)
    code, made_from, constant = [], {}, set()
    for line in ptx[start : stop if stop > 0 else None].splitlines():
        words = re.findall(r"[%\w.]+", line.split("//")[0])
        if words and re.match(r"%p\d", words[0]):  # a predicate
            words = words[1:]
        if len(words) > 1:
            code.append(words)
    for words in code:
        found = re.search(r"_param_(\d+)$", words[2]) if len(words) > 2 else None
        if words[0].startswith("ld.param") and found:
            made_from[words[1]] = {params[int(found[1])]}
    grew = True
    while grew:
        grew = False
        for words in code:
            if re.match(r"(add|sub|cvta|mov|mad|selp|shl|or)\.\S*(64|wide)", words[0]):
                new = set().union(*(made_from.get(w, set()) for w in words[2:]))
                new -= made_from.get(words[1], set())
                if new:
                    made_from.setdefault(words[1], set()).update(new)
                    grew = True
    for words in code:
        if words[0].startswith("ld.global.nc"):
            address = [w for w in words[2:] if w.startswith("%rd")]
            constant |= set().union(*(made_from.get(w, {"?"}) for w in address))
    return constant


def _extent(tensor: torch.Tensor) -> tuple[int, int]:
    """The bytes from the tensor's first to its last element."""
    last = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    start = tensor.data_ptr()
    return start, start + (last + 1) * tensor.element_size()


class Launches:
    def __init__(self):
        # stream -> what kernels that may still run write: (kernel, buffer, extent)
        self.running: dict[int, list] = {}
        self.recorded: dict[int, list] = {}  # event -> the same, when recorded
        # kernel object -> (kernel object, entries, {(input, writer, its buffer)})
        self.shared: dict[int, tuple] = {}
        self.unnamed: set[str] = set()
        self._entries: dict[int, list] = {}

    def launched(self, kernel, args: tuple, result) -> None:
        found = self._entries.get(id(kernel))
        if found is None:
            found = self._entries[id(kernel)] = entries(kernel.get_kernel_source())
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
            n: _extent(t)
            for n, t in given.items()
            if isinstance(t, torch.Tensor) and t.is_cuda and t.numel()
        }
        for name, pointers, waits in found:  # a module's kernels, in launch order
            before = self.running.get(stream, []) if waits else []
            for param, pointer, _ in pointers:
                if not pointer or param not in extents:
                    continue
                start, end = extents[param]
                for writer, buffer, (first, last) in before:
                    if start < last and first < end:
                        self.shared.setdefault(id(kernel), (kernel, found, set()))[
                            2
                        ].add((name, param, writer, buffer))
            self.running[stream] = [
                (name, param, extents[param])
                for param, pointer, const in pointers
                if pointer and not const and param in extents
            ]

    def constant_reads(self) -> tuple[list[str], int]:
        """What is read as constant memory though it may still be written, and how
        many ``(kernel, input)`` pairs share a buffer with a kernel that may still run."""

        def check(item):
            kernel, found, shared = item
            ptx, out = kernel._get_ptx(verbose=False), []
            for name, pointers, _ in found:
                inputs = {s[1:] for s in shared if s[0] == name}
                if not inputs:
                    continue
                constant = constant_parameters(ptx, name, [p for p, _, _ in pointers])
                out += [
                    f"{name}: reads {param} as constant memory, but {writer}, launched"
                    f" just before, writes it ({buffer})"
                    for param, writer, buffer in sorted(inputs)
                    if param in constant or "?" in constant
                ]
            return out

        pairs = {s[:2] for _, _, shared in self.shared.values() for s in shared}
        with ThreadPoolExecutor(8) as pool:
            found = {line for out in pool.map(check, self.shared.values()) for line in out}
        return sorted(found), len(pairs)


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
