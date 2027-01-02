# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed MoE expert slot cache: resident experts in memory, the rest on NVMe.

On integrated-memory SM121 (GB10) all memory is the same LPDDR5x, but how it is
allocated decides what may use it. The slots are ``cudaMalloc`` memory, which the GPU's L2
caches and which gives kernels the full DRAM read rate. The CPU and the drive cannot access
it, so a read lands in a small pinned staging ring and the C reader copies each piece to its
slot.

All layers share one pool of slots, fewer than there are experts. A slot holds one
expert's tiles and fixed-stride 1-bit scale codes + bases (with per-layer CSR
exception tables kept resident in GPU memory) so every expert has an identical
4 KiB-aligned byte footprint. On a cold
expert miss, the C ``io_uring`` reader submits all ``w13`` role SQEs before ``w2``
role SQEs (role-major ordering), allowing ``gate_up_proj`` and ``moe_swiglu_cast``
to execute on the GPU while ``w2`` streams over PCIe Gen5 NVMe. Cross-layer router
lookahead applies layer L+1's router gate to layer L's hidden state to prefetch
cold experts into the pool before layer L's MoE GEMMs begin.
"""

from __future__ import annotations

import bisect
import collections
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import ctypes
from dataclasses import dataclass
import errno
import json
import logging
import math
import mmap
import os
from pathlib import Path
import queue
import random
import shutil
import struct
import threading
import time
from typing import Any
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from spark_ds41 import prompt_memory
from spark_ds41.cluster_features import LONG_CHUNK_EARLY_BYTES, LONG_CHUNK_TOKEN_BYTES, get_memory_guard_bytes
from spark_ds41.cpu_lists import cpu_list_bytes, empty_cpu_lists, on_one_cpu

from . import _native
from .copied_text import CopiedText

try:
    from spark_ds41.tilelang import expert_offload as _tilelang_offload

    _HAS_TILELANG_OFFLOAD = True
except Exception:
    _tilelang_offload = None  # type: ignore[assignment]
    _HAS_TILELANG_OFFLOAD = False

logger = logging.getLogger(__name__)

PAGE_BYTES = 4096
PACK_HEADER_BYTES = 4096
PACK_MAGIC = b"DS41EXPK"
PACK_VERSION = 2
MIN_FREE_DISK_BYTES = 8 * (1 << 30)
FIRST_FILL_BATCH = 64  # experts, about 1 GB: a request waits for one batch at most
# Experts read while nothing runs (``GlobalExpertSlotPool.read_while_idle``).
IDLE_SECONDS = 1.0  # without a step before the reads start
IDLE_BATCH = 16  # experts, about 0.3 GB: a request waits for one batch at most
IDLE_PER_LAYER = 16  # experts at most in one pause
IDLE_PROMPT_ROWS = 4096  # a longer prompt step uses nearly every expert, which tells nothing
IDLE_PROMPT_STEPS = 8  # a prompt step's weight in the shares is one in this many
IDLE_READ_SHARE = 0.5  # read an expert that at least this share of the prompt steps used
IDLE_KEEP_SHARE = 0.25  # and never in place of one that this share used

# Pair counts (``update_pair_gain``): the requests whose latest rows are kept, and the
# limits that _reader.c has under the same names.
PAIR_SEATS = 64
PAIR_PROMPT_ROWS = 256
PAIR_ROWS_BACK = 12
PAIR_HALVE_ROWS = 8192
PAIR_HALVE_USES = 4096
PAIR_TOPK_MAX = 16
# An expert that at least this share of the recent prompt steps used has no smaller weight than
# this in an answer: another text's experts go first, but the next prompt still finds most of its own.
# An answer also pushes out what only another kind of prompt uses, and holding that as well costs
# the later steps more than it saves. So what all prompts share is held firmly enough to make up for it.
PROMPT_HELD_SHARE = 0.75
PROMPT_HELD_WEIGHT = 1 / 6
# What a prompt step evicts (``_prompt_order``). The answers' first rows, this many, are taken to
# use the experts as often as the prompt's rows did. If the slots hold less than half of all
# experts, fewer rows are better: what the prompt rarely used then makes room for what this step
# still reads and for what answers use. Each use that decode counted for an expert makes it
# likelier to be needed (exp(-uses * this) that it is not): a little when the answers that used it
# have ended, much while answers run beside the prompt or between its parts.
ANSWER_ROWS = 60
ANSWER_ROWS_FEW_SLOTS = 8
NEED_PER_USE = 0.002
NEED_PER_USE_ANSWERING = 0.8

# Bytes of missing experts a decode layer asks the drive for before it launches the experts it
# has. Starting a read takes the CPU 0.2 ms an expert, and the drive needs 0.6 ms for this
# much: the wait for the rest, after the launch, starts them in time.
READS_BEFORE_LAUNCH_BYTES = 8 * 1024 * 1024
# A guess for the next layer is worth reading from this chance on that the layer needs it. A
# wrong one costs drive time that nothing else would have used, if it is sent after the needed
# reads; how many go out is limited by how many still wait for the drive.
GUESS_LEAST_CHANCE = 0.2
MAX_BG_INFLIGHT = 64  # guesses asked for and not landed: only a bound, the drive is the limit

# Copied text (``copied_text``): a longer step than this is followed, and the weight that
# keeps a named expert in its slot.
COPY_ROWS = 8
COPY_KEEP = 64.0
# A missing one is read ahead if it is right with this chance, and with so much more for each
# that waits for the drive already. A read into time that the drive would stand still costs
# little when it is wrong. Behind others there is no such time left, and it costs all of its
# 1.4 ms, more than the 1.1 ms that a layer waits less for one that is right.
COPY_LEAST = 0.35
COPY_LEAST_WAITING = 0.1
DEFAULT_PIN_ALIGN = 65536
# Tile staging of the reader, in pieces of 1 MiB (PIECE_BYTES in _reader.c). The reader's
# queue limits keep at most about 135 MiB of reads in flight; the rest covers copies.
STAGING_PIECE_BYTES = 1 << 20
MAX_STAGING_PIECES = 192

_TYPESTR = {
    torch.uint8: "|u1",
    torch.int8: "|i1",
    torch.uint16: "<u2",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.float16: "<f2",
    torch.bfloat16: "<u2",
    torch.float32: "<f4",
}


def _make_combine_route_pos(
    topk_ids: torch.Tensor,
    valid_ids: torch.Tensor,
    arange_routes: torch.Tensor,
    plan,
    num_experts: int,
) -> torch.Tensor:
    """Build ``combine_route_pos`` matching ``plan``'s reduction order (ascending
    expert ID when ``sort_descending`` is False, else slot order) so multi-pass
    offload merges are 0-ULP bit-identical to single-pass ``ref_plan.run``."""
    rows, topk = topk_ids.shape
    dispatch = plan._dispatch_for(rows, topk_ids.dtype)
    if getattr(dispatch, "sort_descending", True):
        return torch.where(valid_ids, arange_routes.view(rows, topk), -1)
    sort_key = torch.where(valid_ids, topk_ids, num_experts)
    order_k = torch.argsort(sort_key, dim=-1, stable=True)
    sorted_valid = torch.gather(valid_ids, 1, order_k)
    row_base = (
        torch.arange(rows, device=topk_ids.device, dtype=torch.int32).unsqueeze(1)
        * topk
    )
    return torch.where(sorted_valid, row_base + order_k.to(torch.int32), -1)


def _fill_combine_pos_np(
    out_flat: np.ndarray,
    topk_2d: np.ndarray,
    arange_flat: np.ndarray,
    plan,
    num_experts: int,
    dtype: torch.dtype,
) -> None:
    """Host-pinned equivalent of ``_make_combine_route_pos`` for zero-copy decode."""
    rows, topk = topk_2d.shape
    n_elem = rows * topk
    dispatch = plan._dispatch_for(rows, dtype)
    if getattr(dispatch, "sort_descending", True):
        flat = topk_2d.reshape(-1)
        out_flat[:n_elem] = np.where(flat >= 0, arange_flat[:n_elem], -1)
        return
    valid = topk_2d >= 0
    sort_key = np.where(valid, topk_2d, num_experts)
    order_k = np.argsort(sort_key, axis=-1, kind="stable")
    sorted_valid = np.take_along_axis(valid, order_k, axis=-1)
    row_base = (np.arange(rows, dtype=np.int32)[:, None]) * topk
    out_flat[:n_elem] = np.where(
        sorted_valid, row_base + order_k.astype(np.int32, copy=False), -1
    ).reshape(-1)


def _scatter_valid_routes_bf16(
    y: torch.Tensor,
    route_pos: torch.Tensor,
    y_all: torch.Tensor,
    hidden: int,
) -> None:
    """Scatter valid per-route BF16 rows from ``y`` into ``y_all`` using pure
    TileLang ``copy_valid_routes`` without GPU->CPU syncs or temp allocations."""
    n_elem = int(route_pos.numel())
    if n_elem <= 0:
        return
    if _HAS_TILELANG_OFFLOAD and y.is_cuda:
        _tilelang_offload.copy_valid_routes(y, route_pos, y_all, hidden)
        return
    flat_pos = route_pos.reshape(-1)
    dst_idx = torch.nonzero(flat_pos >= 0, as_tuple=False).squeeze(1)
    n_hit = int(dst_idx.numel())
    for off in range(0, n_hit, 2048):
        sub_dst = dst_idx[off : off + 2048]
        sub_src = flat_pos.index_select(0, sub_dst)
        y_all.index_copy_(0, sub_dst, y.index_select(0, sub_src))


def prefill_scratch_bytes(plan, rows: int, topk: int) -> int:
    """Scratch of a prompt step: the plan's, then one BF16 row per route, so that a layer
    computed in several waves adds each row's routes in the order of its top-k."""
    from spark_ds41.tilelang.moe import workspace_bytes

    return _align_up(workspace_bytes(plan.workspace_specs(rows)), 256) + (
        rows * topk * int(plan.hidden) * torch.bfloat16.itemsize
    )


def _split_prefill_workspace(
    plan,
    rows: int,
    topk: int,
    idx_dtype: torch.dtype,
    workspace: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Carve ``(plan_ws, stage_view)`` out of ``workspace`` when sized with
    trailing per-route BF16 staging space: ``(num_strips, rows * topk, strip_cols)``
    on column-stripped calls, or ``(rows * topk, hidden)`` on unstripped calls."""
    if workspace is None:
        return None, None
    from spark_ds41.tilelang.moe import workspace_bytes

    plan_nbytes = workspace_bytes(plan.workspace_specs(rows, idx_dtype))
    aligned_off = (plan_nbytes + 255) // 256 * 256
    total_ws_bytes = workspace.numel() * workspace.element_size()
    y_all_bytes = rows * topk * plan.hidden * torch.bfloat16.itemsize
    if total_ws_bytes >= aligned_off + y_all_bytes:
        ws_u8 = workspace.view(-1).view(torch.uint8)
        plan_ws = ws_u8[:plan_nbytes]
        y_flat = ws_u8[aligned_off : aligned_off + y_all_bytes].view(torch.bfloat16)
        if plan._uses_column_strips(rows):
            return plan_ws, y_flat.view(plan.num_strips, rows * topk, plan.strip_cols)
        return plan_ws, y_flat.view(rows * topk, plan.hidden)
    return workspace, None


def _align_up(value: int, align: int = PAGE_BYTES) -> int:
    return ((value + align - 1) // align) * align


class _ZeroCopyCudaArray:
    """``__cuda_array_interface__`` wrapper keeping the ``pin_memory`` owner alive."""

    def __init__(self, host_tensor: torch.Tensor, owner: object = None) -> None:
        if not host_tensor.is_contiguous():
            raise ValueError("as_cuda_zero_copy requires a contiguous host tensor")
        if host_tensor.dtype not in _TYPESTR:
            raise TypeError(f"unsupported dtype for zero-copy wrapper: {host_tensor.dtype}")
        self._host_tensor = host_tensor
        self._owner = owner
        itemsize = host_tensor.element_size()
        self.__cuda_array_interface__ = {
            "shape": tuple(host_tensor.shape),
            "strides": tuple(s * itemsize for s in host_tensor.stride()),
            "typestr": _TYPESTR[host_tensor.dtype],
            "data": (host_tensor.data_ptr(), False),
            "version": 3,
        }


def as_cuda_zero_copy(
    host_tensor: torch.Tensor,
    device: torch.device | str | None = None,
    *,
    owner: object = None,
) -> torch.Tensor:
    """Wrap a contiguous ``pin_memory`` host tensor as a zero-copy CUDA tensor."""
    target_device = torch.device("cuda" if device is None else device)
    raw_u8 = host_tensor.view(torch.uint8)
    wrapper = _ZeroCopyCudaArray(raw_u8, owner=(host_tensor, owner))
    cuda_u8 = torch.as_tensor(wrapper, device=target_device)
    return cuda_u8.view(host_tensor.dtype).view(host_tensor.shape)


_CUDART_LOCK = threading.Lock()
_CUDART_LIB: object | None = None
_CUDART_PROBED = False


def _get_cudart():
    """Return a configured ``libcudart`` handle with ``cudaHostAlloc`` / ``cudaFreeHost``."""
    global _CUDART_LIB, _CUDART_PROBED
    if _CUDART_PROBED:
        return _CUDART_LIB
    with _CUDART_LOCK:
        if _CUDART_PROBED:
            return _CUDART_LIB
        lib = None
        for candidate in (
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so",
        ):
            try:
                handle = ctypes.CDLL(candidate)
                handle.cudaHostAlloc.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_size_t,
                    ctypes.c_uint,
                ]
                handle.cudaHostAlloc.restype = ctypes.c_int
                handle.cudaFreeHost.argtypes = [ctypes.c_void_p]
                handle.cudaFreeHost.restype = ctypes.c_int
                handle.cudaMalloc.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_size_t,
                ]
                handle.cudaMalloc.restype = ctypes.c_int
                handle.cudaFree.argtypes = [ctypes.c_void_p]
                handle.cudaFree.restype = ctypes.c_int
                lib = handle
                break
            except (OSError, AttributeError):
                continue
        _CUDART_LIB = lib
        _CUDART_PROBED = True
        return lib


class _CudaHostAllocation:
    """Exact-size ``cudaHostAlloc`` buffer freed idempotently with ``cudaFreeHost``."""

    def __init__(self, nbytes: int) -> None:
        cudart = _get_cudart()
        if cudart is None:
            raise RuntimeError("libcudart is unavailable for cudaHostAlloc")
        ptr = ctypes.c_void_p()
        err = cudart.cudaHostAlloc(ctypes.byref(ptr), int(nbytes), 0)
        if err != 0 or not ptr.value:
            raise RuntimeError(
                f"cudaHostAlloc({nbytes} bytes) failed with CUDA error {err}"
            )
        self._cudart = cudart
        self._ptr: int = int(ptr.value)
        self.nbytes = int(nbytes)

    def free(self) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            try:
                self._cudart.cudaFreeHost(ctypes.c_void_p(ptr))
            except Exception:  # noqa: BLE001
                pass

    def __del__(self) -> None:
        self.free()


def alloc_pinned_aligned(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.uint8,
    *,
    align: int = DEFAULT_PIN_ALIGN,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate an ``align``-byte-aligned ``pin_memory`` tensor and its zero-copy
    CUDA view ``(host_tensor, cuda_tensor)`` sharing the same physical address."""
    numel = 1
    for dim in shape:
        numel *= dim
    nbytes = numel * dtype.itemsize
    cudart = _get_cudart() if torch.cuda.is_available() else None
    if cudart is not None:
        # Allocate exact-size pinned memory directly via cudaHostAlloc to bypass
        # PyTorch CachingHostAllocator power-of-two size rounding.
        target_device = torch.device("cuda" if device is None else device)
        torch.cuda.init()
        with torch.cuda.device(target_device):
            alloc = _CudaHostAllocation(max(1, nbytes + align))
        offset = (align - (alloc._ptr % align)) % align
        aligned_nbytes = max(1, nbytes)
        c_buf = (ctypes.c_uint8 * aligned_nbytes).from_address(alloc._ptr + offset)
        np_arr = np.ctypeslib.as_array(c_buf)
        raw = torch.from_numpy(np_arr)
        raw_storage = raw.untyped_storage()
        weakref.finalize(raw_storage, alloc.free)
        host_u8 = raw[:nbytes]
        host_tensor = host_u8.view(dtype).view(shape)
        owner = (alloc, c_buf, np_arr, raw_storage)
        cuda_tensor = as_cuda_zero_copy(host_tensor, device=target_device, owner=owner)
        weakref.finalize(cuda_tensor.untyped_storage(), lambda _o=owner: None)
        return host_tensor, cuda_tensor

    raw = torch.empty(nbytes + align, dtype=torch.uint8, pin_memory=True)
    ptr = raw.data_ptr()
    offset = (align - (ptr % align)) % align
    host_u8 = raw[offset : offset + nbytes]
    host_tensor = host_u8.view(dtype).view(shape)
    cuda_tensor = as_cuda_zero_copy(host_tensor, device=device, owner=raw)
    return host_tensor, cuda_tensor


class _CudaDeviceArray:
    """Exact-size ``cudaMalloc`` buffer, freed with the last tensor that views it."""

    def __init__(self, nbytes: int, align: int) -> None:
        cudart = _get_cudart()
        if cudart is None:
            raise RuntimeError("libcudart is unavailable for cudaMalloc")
        ptr = ctypes.c_void_p()
        err = cudart.cudaMalloc(ctypes.byref(ptr), nbytes + align)
        if err != 0 or not ptr.value:
            raise RuntimeError(f"cudaMalloc({nbytes} bytes) failed with CUDA error {err}")
        self._cudart = cudart
        self._ptr = int(ptr.value)
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (_align_up(self._ptr, align), False),
            "version": 3,
        }

    def __del__(self) -> None:
        ptr, self._ptr = getattr(self, "_ptr", 0), 0
        if ptr:
            with contextlib.suppress(Exception):
                self._cudart.cudaFree(ctypes.c_void_p(ptr))


def alloc_device_aligned(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.uint8,
    *,
    align: int = DEFAULT_PIN_ALIGN,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Allocate an ``align``-byte-aligned tensor with ``cudaMalloc``, outside PyTorch's
    caching allocator so its size rounding and pool limits do not apply."""
    target_device = torch.device("cuda" if device is None else device)
    torch.cuda.init()
    nbytes = math.prod(shape) * dtype.itemsize
    with torch.cuda.device(target_device):
        raw = torch.as_tensor(_CudaDeviceArray(max(1, nbytes), align), device=target_device)
    return raw[:nbytes].view(dtype).view(shape)


def _api_server_pid() -> int:
    """The Python API server is the process that started this one. The Rust one is another child of
    that process, which holds 1 GiB until both are up and then gives it back (``supervise``)."""
    parent = os.getppid()
    with contextlib.suppress(OSError):
        for thread in os.listdir(f"/proc/{parent}/task"):
            with open(f"/proc/{parent}/task/{thread}/children") as children:
                for pid in children.read().split():
                    with contextlib.suppress(OSError), open(f"/proc/{pid}/comm") as name:
                        if name.read().strip() == "vllm-rs":
                            return int(pid)
    return parent


def _processes_memory() -> int:
    """The memory of this process and of the API server, without shared pages."""
    kib = 0
    for pid in ("self", _api_server_pid()):
        with contextlib.suppress(OSError), open(f"/proc/{pid}/status") as lines:
            kib += sum(int(line.split()[1]) for line in lines if line.startswith("RssAnon"))
    return kib << 10


def _mem_available_bytes() -> int:
    with open("/proc/meminfo") as meminfo:
        return next(
            int(line.split()[1]) * 1024 for line in meminfo if line.startswith("MemAvailable:")
        )


class _CUmemProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_types", ctypes.c_int),
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("security", ctypes.c_void_p),
        ("compression", ctypes.c_ubyte),
        ("rdma", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccess(ctypes.Structure):
    _fields_ = [
        ("location_type", ctypes.c_int), ("location_id", ctypes.c_int), ("flags", ctypes.c_int)
    ]


MAP_GRANULE = 2 << 20


class _MappedDeviceArray(prompt_memory.MovableEnd):
    """GPU memory at one address that may end at each of ``marks`` or hold all ``nbytes``."""

    def __init__(self, nbytes: int, marks: Sequence[int], device_id: int) -> None:
        self._cuda = ctypes.CDLL("libcuda.so.1")
        self.nbytes = int(nbytes)
        self._set_marks(marks, _align_up(max(1, nbytes), MAP_GRANULE), MAP_GRANULE)
        self._chunk_marks = frozenset(self.marks)
        self.device_id = int(device_id)
        self._handles: dict[int, tuple[ctypes.c_uint64, int]] = {}
        self._base = ctypes.c_uint64()
        self._call(
            "cuMemAddressReserve", ctypes.byref(self._base), ctypes.c_size_t(self.size),
            ctypes.c_size_t(MAP_GRANULE), ctypes.c_uint64(0), ctypes.c_uint64(0),
        )
        self._map(0, self.end)
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (int(self._base.value), False),
            "version": 3,
        }

    def _call(self, name: str, *args: Any) -> None:
        err = getattr(self._cuda, name)(*args)
        if err != 0:
            raise RuntimeError(f"{name} failed with CUDA error {err}")

    def _map(self, start: int, nbytes: int) -> None:
        if nbytes <= 0 or start in self._handles:
            return
        prop = _CUmemProp(type=1, location_type=1, location_id=self.device_id)
        access = _CUmemAccess(1, self.device_id, 3)
        handle, size = ctypes.c_uint64(), ctypes.c_size_t(nbytes)
        address = ctypes.c_uint64(self._base.value + start)
        self._call(
            "cuMemCreate", ctypes.byref(handle), size, ctypes.byref(prop), ctypes.c_uint64(0)
        )
        try:
            self._call(
                "cuMemMap", address, size, ctypes.c_size_t(0), handle, ctypes.c_uint64(0)
            )
        except RuntimeError:
            self._cuda.cuMemRelease(handle)
            raise
        self._handles[start] = (handle, nbytes)
        self._call("cuMemSetAccess", address, size, ctypes.byref(access), ctypes.c_size_t(1))

    def _unmap(self, start: int, nbytes: int = 0) -> None:
        if start in self._handles:
            handle, nbytes = self._handles.pop(start)
            address = ctypes.c_uint64(self._base.value + start)
            self._call("cuMemUnmap", address, ctypes.c_size_t(nbytes))
            self._call("cuMemRelease", handle)

    def missing_bytes(self, nbytes: int) -> int:
        """Slots beyond the usual chunk may return in smaller parts as memory permits."""
        return max(0, min(self.size, _align_up(nbytes, MAP_GRANULE)) - self.end)

    def map_tail(self, nbytes: int | None = None) -> None:
        """Keep exact breakpoints for partial returns and for lending one small step."""
        target = self.end + self.missing_bytes(self.size if nbytes is None else nbytes)
        if target > self.end:
            if target not in self.marks:
                bisect.insort(self.marks, target)
            self.map_to(target)

    def unmap_tail(self, nbytes: int = 0) -> None:
        """Keep the original chunk boundaries, dropping obsolete partial returns."""
        target = max(self.body, _align_up(nbytes, MAP_GRANULE))
        if target < self.end:
            self.map_to(target)
            self.marks = [m for m in self.marks if m <= self.end or m in self._chunk_marks]

    def grow_body(self, nbytes: int) -> None:
        """Keep the first ``nbytes`` from now on. Only the body may have memory."""
        nbytes = min(self.size, _align_up(nbytes, MAP_GRANULE))
        if nbytes > self.body:
            if self.end != self.body:
                raise RuntimeError("the body grows only while the tail is unmapped")
            self._map(self.body, nbytes - self.body)
            self.marks = [nbytes, *(mark for mark in self.marks if mark > nbytes)]
            self.end = nbytes

    def __del__(self) -> None:
        # Kernels may still use the memory of a buffer that is dropped, and unlike PyTorch's own
        # memory it goes at once.
        with contextlib.suppress(Exception):
            if self._handles:
                torch.cuda.synchronize(self.device_id)
        with contextlib.suppress(Exception):
            for start in list(self._handles):
                self._unmap(start)
            if self._base.value:
                self._cuda.cuMemAddressFree(self._base, ctypes.c_size_t(self.size))
                self._base.value = 0


@dataclass(frozen=True)
class ExpertPackMeta:
    """Byte geometry of one layer's 4 KiB-aligned role-major expert pack file."""

    num_experts: int
    hidden: int
    intermediate: int
    block_N: int
    n_blocks_13: int
    k_full_13: int
    k_blocks_13: int
    tail_13: int
    n_blocks_2: int
    k_full_2: int
    k_blocks_2: int
    tail_2: int

    w13_tiles_slot_bytes: int
    w13_codes_slot_bytes: int
    w13_tails_slot_bytes: int
    w13_base_slot_bytes: int
    w13_meta_aligned_bytes: int

    w2_tiles_slot_bytes: int
    w2_codes_slot_bytes: int
    w2_tails_slot_bytes: int
    w2_base_slot_bytes: int
    w2_meta_aligned_bytes: int
    narrow_codes: bool = True

    @property
    def w13_role_bytes(self) -> int:
        return self.w13_tiles_slot_bytes + self.w13_meta_aligned_bytes

    @property
    def w2_role_bytes(self) -> int:
        return self.w2_tiles_slot_bytes + self.w2_meta_aligned_bytes

    @property
    def expert_stride(self) -> int:
        return self.w13_role_bytes + self.w2_role_bytes

    @classmethod
    def from_plan(cls, plan) -> ExpertPackMeta:
        num_experts = plan.num_experts
        hidden = plan.hidden
        inter = plan.intermediate
        block_N = plan.block_N
        narrow_codes = bool(getattr(plan, "narrow_codes", True))
        block_K = 128

        n_blocks_13 = (2 * inter) // block_N
        k_full_13, tail_13 = divmod(hidden, block_K)
        k_blocks_13 = k_full_13 + (1 if tail_13 else 0)

        n_blocks_2 = hidden // block_N
        k_full_2, tail_2 = divmod(inter, block_K)
        k_blocks_2 = k_full_2 + (1 if tail_2 else 0)

        w13_tiles_slot_bytes = n_blocks_13 * k_full_13 * block_N * (block_K // 2)
        w13_codes_slot_bytes = (
            n_blocks_13 * k_blocks_13 * (block_N // 2)
            if narrow_codes
            else n_blocks_13 * k_blocks_13 * block_N * 2
        )
        w13_tails_slot_bytes = (
            n_blocks_13 * block_N * (tail_13 // 2) if tail_13 else 0
        )
        w13_base_slot_bytes = 2 * inter
        w13_meta_aligned_bytes = _align_up(
            w13_codes_slot_bytes + w13_tails_slot_bytes + w13_base_slot_bytes,
            PAGE_BYTES,
        )

        w2_tiles_slot_bytes = n_blocks_2 * k_full_2 * block_N * (block_K // 2)
        w2_codes_slot_bytes = (
            n_blocks_2 * k_blocks_2 * (block_N // 2)
            if narrow_codes
            else n_blocks_2 * k_blocks_2 * block_N * 2
        )
        w2_tails_slot_bytes = (
            n_blocks_2 * block_N * (tail_2 // 2) if tail_2 else 0
        )
        w2_base_slot_bytes = hidden
        w2_meta_aligned_bytes = _align_up(
            w2_codes_slot_bytes + w2_tails_slot_bytes + w2_base_slot_bytes,
            PAGE_BYTES,
        )

        return cls(
            num_experts=num_experts,
            hidden=hidden,
            intermediate=inter,
            block_N=block_N,
            n_blocks_13=n_blocks_13,
            k_full_13=k_full_13,
            k_blocks_13=k_blocks_13,
            tail_13=tail_13,
            n_blocks_2=n_blocks_2,
            k_full_2=k_full_2,
            k_blocks_2=k_blocks_2,
            tail_2=tail_2,
            w13_tiles_slot_bytes=w13_tiles_slot_bytes,
            w13_codes_slot_bytes=w13_codes_slot_bytes,
            w13_tails_slot_bytes=w13_tails_slot_bytes,
            w13_base_slot_bytes=w13_base_slot_bytes,
            w13_meta_aligned_bytes=w13_meta_aligned_bytes,
            w2_tiles_slot_bytes=w2_tiles_slot_bytes,
            w2_codes_slot_bytes=w2_codes_slot_bytes,
            w2_tails_slot_bytes=w2_tails_slot_bytes,
            w2_base_slot_bytes=w2_base_slot_bytes,
            w2_meta_aligned_bytes=w2_meta_aligned_bytes,
            narrow_codes=narrow_codes,
        )


def _to_host(x: torch.Tensor) -> torch.Tensor:
    """``x`` in CPU memory. A GPU copy into memory that no one has touched yet takes about
    8 ms per MiB on GB10, into touched memory 0.02 ms, so the CPU writes it first."""
    out = torch.zeros(x.shape, dtype=x.dtype)
    return out.copy_(x.detach())


def pack_expert_chunk_bytes(
    meta: ExpertPackMeta,
    gate_up_prepared: tuple[torch.Tensor | None, ...],
    down_prepared: tuple[torch.Tensor | None, ...],
    *,
    num_chunk_experts: int | None = None,
) -> bytes:
    """Serialize ``K`` prepared experts into a contiguous ``K * meta.expert_stride``
    4 KiB-aligned role-major byte slab without a per-expert Python file loop."""
    t13, tail13, codes13, _, _, base13 = gate_up_prepared
    t2, tail2, codes2, _, _, base2 = down_prepared
    K = int(meta.num_experts if num_chunk_experts is None else num_chunk_experts)
    if K <= 0:
        return b""

    t13_np = _to_host(t13).view(torch.uint8).reshape(K, meta.w13_tiles_slot_bytes).numpy()
    c13_np = _to_host(codes13).view(torch.uint8).reshape(K, meta.w13_codes_slot_bytes).numpy()
    b13_np = _to_host(base13).view(torch.uint8).reshape(K, meta.w13_base_slot_bytes).numpy()
    tail13_np = (
        _to_host(tail13).view(torch.uint8).reshape(K, meta.w13_tails_slot_bytes).numpy()
        if tail13 is not None and meta.w13_tails_slot_bytes > 0
        else None
    )

    t2_np = _to_host(t2).view(torch.uint8).reshape(K, meta.w2_tiles_slot_bytes).numpy()
    c2_np = _to_host(codes2).view(torch.uint8).reshape(K, meta.w2_codes_slot_bytes).numpy()
    b2_np = _to_host(base2).view(torch.uint8).reshape(K, meta.w2_base_slot_bytes).numpy()
    tail2_np = (
        _to_host(tail2).view(torch.uint8).reshape(K, meta.w2_tails_slot_bytes).numpy()
        if tail2 is not None and meta.w2_tails_slot_bytes > 0
        else None
    )

    out = np.zeros((K, meta.expert_stride), dtype=np.uint8)
    off = 0
    out[:, off : off + meta.w13_tiles_slot_bytes] = t13_np
    off += meta.w13_tiles_slot_bytes
    m13 = off
    out[:, m13 : m13 + meta.w13_codes_slot_bytes] = c13_np
    m13 += meta.w13_codes_slot_bytes
    if tail13_np is not None:
        out[:, m13 : m13 + meta.w13_tails_slot_bytes] = tail13_np
        m13 += meta.w13_tails_slot_bytes
    out[:, m13 : m13 + meta.w13_base_slot_bytes] = b13_np
    off += meta.w13_meta_aligned_bytes

    out[:, off : off + meta.w2_tiles_slot_bytes] = t2_np
    off += meta.w2_tiles_slot_bytes
    m2 = off
    out[:, m2 : m2 + meta.w2_codes_slot_bytes] = c2_np
    m2 += meta.w2_codes_slot_bytes
    if tail2_np is not None:
        out[:, m2 : m2 + meta.w2_tails_slot_bytes] = tail2_np
        m2 += meta.w2_tails_slot_bytes
    out[:, m2 : m2 + meta.w2_base_slot_bytes] = b2_np
    return out.tobytes()


class _CSRChunkAccumulator:
    """Concatenate per-chunk 1-bit CSR exception tables into one full-layer CSR."""

    def __init__(self) -> None:
        self._p13: list[torch.Tensor] = []
        self._d13: list[torch.Tensor] = []
        self._off13: int = 0
        self._p2: list[torch.Tensor] = []
        self._d2: list[torch.Tensor] = []
        self._off2: int = 0

    def add_chunk(
        self,
        gu_prepared: tuple[torch.Tensor | None, ...],
        dn_prepared: tuple[torch.Tensor | None, ...],
    ) -> None:
        ep13, ed13 = gu_prepared[3], gu_prepared[4]
        ep2, ed2 = dn_prepared[3], dn_prepared[4]
        if ep13 is not None:
            p13 = ep13.detach().cpu().to(torch.int32)
            self._p13.append(p13[:-1] + self._off13)
            if ed13 is not None and ed13.numel() > 0:
                d13 = ed13.detach().cpu().view(torch.uint32).contiguous()
                self._d13.append(d13)
                self._off13 += int(d13.numel())
        if ep2 is not None:
            p2 = ep2.detach().cpu().to(torch.int32)
            self._p2.append(p2[:-1] + self._off2)
            if ed2 is not None and ed2.numel() > 0:
                d2 = ed2.detach().cpu().view(torch.uint32).contiguous()
                self._d2.append(d2)
                self._off2 += int(d2.numel())

    def finalize(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w13_ptr = torch.cat(
            [*self._p13, torch.tensor([self._off13], dtype=torch.int32)]
        ).contiguous()
        w13_dat = (
            torch.cat(self._d13).contiguous()
            if self._d13
            else torch.empty((0,), dtype=torch.uint32)
        )
        w2_ptr = torch.cat(
            [*self._p2, torch.tensor([self._off2], dtype=torch.int32)]
        ).contiguous()
        w2_dat = (
            torch.cat(self._d2).contiguous()
            if self._d2
            else torch.empty((0,), dtype=torch.uint32)
        )
        return w13_ptr, w13_dat, w2_ptr, w2_dat


def _csr_to_device(
    csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p13, d13, p2, d2 = csr_tensors
    dev = torch.device(device)
    p13_d = p13.detach().to(device=dev, dtype=torch.int32).contiguous()
    d13_d = (
        d13.detach().view(torch.uint32).to(device=dev).contiguous()
        if d13.numel() > 0
        else torch.zeros((1,), dtype=torch.uint32, device=dev)
    )
    p2_d = p2.detach().to(device=dev, dtype=torch.int32).contiguous()
    d2_d = (
        d2.detach().view(torch.uint32).to(device=dev).contiguous()
        if d2.numel() > 0
        else torch.zeros((1,), dtype=torch.uint32, device=dev)
    )
    return p13_d, d13_d, p2_d, d2_d


def _serialize_csr_trailer(
    meta: ExpertPackMeta,
    csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[bytes, dict[str, int]]:
    p13, d13, p2, d2 = csr_tensors
    p13_b = p13.detach().cpu().to(torch.int32).contiguous().numpy().tobytes()
    d13_b = (
        d13.detach().cpu().view(torch.uint32).contiguous().numpy().tobytes()
        if d13.numel() > 0
        else b""
    )
    p2_b = p2.detach().cpu().to(torch.int32).contiguous().numpy().tobytes()
    d2_b = (
        d2.detach().cpu().view(torch.uint32).contiguous().numpy().tobytes()
        if d2.numel() > 0
        else b""
    )
    raw = p13_b + d13_b + p2_b + d2_b
    padded_len = _align_up(max(PAGE_BYTES, len(raw)), PAGE_BYTES)
    padded = raw + (b"\x00" * (padded_len - len(raw)))
    csr_info = {
        "csr_offset": int(PACK_HEADER_BYTES + meta.num_experts * meta.expert_stride),
        "csr_bytes": int(padded_len),
        "w13_exc_ptr_elems": int(p13.numel()),
        "w13_exc_data_elems": int(d13.numel()),
        "w2_exc_ptr_elems": int(p2.numel()),
        "w2_exc_data_elems": int(d2.numel()),
    }
    return padded, csr_info


def load_layer_csr_from_pack(
    path: Path | str,
    meta: ExpertPackMeta,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load the per-layer resident 1-bit CSR exception tables from a v2 pack file."""
    ok, reason, info = read_and_validate_pack_header(path, meta)
    if not ok:
        raise RuntimeError(f"Cannot load CSR from {path}: {reason}")
    csr_offset = int(info["csr_offset"])
    n_p13 = int(info["w13_exc_ptr_elems"])
    n_d13 = int(info["w13_exc_data_elems"])
    n_p2 = int(info["w2_exc_ptr_elems"])
    n_d2 = int(info["w2_exc_data_elems"])
    raw_bytes = 4 * (n_p13 + n_d13 + n_p2 + n_d2)
    with open(path, "rb") as f:
        try:
            f.seek(csr_offset)
            blob = f.read(raw_bytes)
        finally:
            _fadvise_dontneed_fd(f.fileno())
    if len(blob) != raw_bytes:
        raise RuntimeError(
            f"Truncated CSR trailer in {path}: read {len(blob)} != {raw_bytes}"
        )
    off = 0
    b_p13 = 4 * n_p13
    p13 = torch.from_numpy(
        np.frombuffer(blob, dtype=np.int32, count=n_p13, offset=off).copy()
    )
    off += b_p13
    b_d13 = 4 * n_d13
    d13 = (
        torch.from_numpy(
            np.frombuffer(blob, dtype=np.uint32, count=n_d13, offset=off).copy()
        )
        if n_d13 > 0
        else torch.empty((0,), dtype=torch.uint32)
    )
    off += b_d13
    b_p2 = 4 * n_p2
    p2 = torch.from_numpy(
        np.frombuffer(blob, dtype=np.int32, count=n_p2, offset=off).copy()
    )
    off += b_p2
    d2 = (
        torch.from_numpy(
            np.frombuffer(blob, dtype=np.uint32, count=n_d2, offset=off).copy()
        )
        if n_d2 > 0
        else torch.empty((0,), dtype=torch.uint32)
    )
    return _csr_to_device((p13, d13, p2, d2), device)


def _count_routes(topk_np: np.ndarray, num_experts: int) -> np.ndarray:
    """How many routes name each expert. The first entry counts those that name none."""
    routes = np.maximum(topk_np.reshape(-1), -1).astype(np.intp) + 1
    return np.bincount(routes, minlength=num_experts + 1)


def _topk_valid_distinct(topk_np: np.ndarray | None) -> bool:
    """Whether every route names an expert, and no row the same one twice."""
    if topk_np is None or topk_np.ndim != 2 or topk_np.size == 0:
        return False
    if int(topk_np.min()) < 0:
        return False
    # Whole columns against each other: sorting each short row takes ten times as long.
    columns = np.ascontiguousarray(topk_np.T)
    return not any(
        bool((columns[i] == columns[j]).any())
        for j in range(1, len(columns))
        for i in range(j)
    )


def build_pack_header(
    meta: ExpertPackMeta,
    checkpoint_key: str = "",
    *,
    csr_info: dict[str, int] | None = None,
) -> bytes:
    """Build a 4 KiB-aligned header page describing ``meta`` and ``checkpoint_key``."""
    payload: dict[str, object] = {
        "magic": PACK_MAGIC.decode("ascii"),
        "version": PACK_VERSION,
        "format": (
            "role_major_w13_w2_1bit_csr_4k"
            if meta.narrow_codes
            else "role_major_w13_w2_4k"
        ),
        "narrow_codes": bool(meta.narrow_codes),
        "checkpoint_key": str(checkpoint_key),
        "num_experts": int(meta.num_experts),
        "hidden": int(meta.hidden),
        "intermediate": int(meta.intermediate),
        "block_N": int(meta.block_N),
        "expert_stride": int(meta.expert_stride),
        "w13_role_bytes": int(meta.w13_role_bytes),
        "w2_role_bytes": int(meta.w2_role_bytes),
        "w13_tiles_slot_bytes": int(meta.w13_tiles_slot_bytes),
        "w13_codes_slot_bytes": int(meta.w13_codes_slot_bytes),
        "w13_tails_slot_bytes": int(meta.w13_tails_slot_bytes),
        "w13_base_slot_bytes": int(meta.w13_base_slot_bytes),
        "w13_meta_aligned_bytes": int(meta.w13_meta_aligned_bytes),
        "w2_tiles_slot_bytes": int(meta.w2_tiles_slot_bytes),
        "w2_codes_slot_bytes": int(meta.w2_codes_slot_bytes),
        "w2_tails_slot_bytes": int(meta.w2_tails_slot_bytes),
        "w2_base_slot_bytes": int(meta.w2_base_slot_bytes),
        "w2_meta_aligned_bytes": int(meta.w2_meta_aligned_bytes),
    }
    if csr_info is not None:
        for k, v in csr_info.items():
            payload[k] = int(v)
    raw_json = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if 16 + len(raw_json) > PACK_HEADER_BYTES:
        raise ValueError(f"pack header JSON ({len(raw_json)} B) exceeds {PACK_HEADER_BYTES} B")
    buf = bytearray(PACK_HEADER_BYTES)
    buf[0:8] = PACK_MAGIC
    struct.pack_into("<II", buf, 8, PACK_VERSION, len(raw_json))
    buf[16 : 16 + len(raw_json)] = raw_json
    return bytes(buf)


def read_and_validate_pack_header(
    path: Path | str,
    meta: ExpertPackMeta,
    checkpoint_key: str = "",
) -> tuple[bool, str, dict]:
    """Validate the 4 KiB header and file size of a cached layer expert file."""
    target = Path(path)
    try:
        st = target.stat()
    except OSError as exc:
        return False, f"stat failed: {exc}", {}
    base_size = PACK_HEADER_BYTES + meta.num_experts * meta.expert_stride
    if st.st_size < base_size:
        return (
            False,
            f"file size {st.st_size} < expected minimum {base_size}",
            {},
        )
    try:
        with open(target, "rb") as f:
            hdr = f.read(PACK_HEADER_BYTES)
    except OSError as exc:
        return False, f"header read failed: {exc}", {}
    if len(hdr) != PACK_HEADER_BYTES or hdr[:8] != PACK_MAGIC:
        return False, "invalid header magic", {}
    version, json_len = struct.unpack_from("<II", hdr, 8)
    if version != PACK_VERSION:
        return False, f"unsupported pack version {version} != {PACK_VERSION}", {}
    if json_len == 0 or 16 + json_len > PACK_HEADER_BYTES:
        return False, f"invalid header json_len {json_len}", {}
    try:
        info = json.loads(hdr[16 : 16 + json_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"corrupt header JSON: {exc}", {}
    if bool(info.get("narrow_codes", False)) != bool(meta.narrow_codes):
        return (
            False,
            f"header narrow_codes={info.get('narrow_codes')} != expected {meta.narrow_codes}",
            info,
        )
    if checkpoint_key and info.get("checkpoint_key", "") != str(checkpoint_key):
        return (
            False,
            f"checkpoint_key mismatch ({info.get('checkpoint_key')!r} != {checkpoint_key!r})",
            info,
        )
    checks = (
        ("num_experts", meta.num_experts),
        ("hidden", meta.hidden),
        ("intermediate", meta.intermediate),
        ("block_N", meta.block_N),
        ("expert_stride", meta.expert_stride),
        ("w13_role_bytes", meta.w13_role_bytes),
        ("w2_role_bytes", meta.w2_role_bytes),
        ("w13_codes_slot_bytes", meta.w13_codes_slot_bytes),
        ("w2_codes_slot_bytes", meta.w2_codes_slot_bytes),
    )
    for key, expected_val in checks:
        if int(info.get(key, -1)) != int(expected_val):
            return (
                False,
                f"header {key}={info.get(key)} != expected {expected_val}",
                info,
            )
    if meta.narrow_codes:
        exp_p13 = meta.num_experts * meta.n_blocks_13 * meta.k_blocks_13 + 1
        exp_p2 = meta.num_experts * meta.n_blocks_2 * meta.k_blocks_2 + 1
        if (
            int(info.get("csr_offset", -1)) != base_size
            or int(info.get("w13_exc_ptr_elems", -1)) != exp_p13
            or int(info.get("w2_exc_ptr_elems", -1)) != exp_p2
        ):
            return False, "invalid CSR header metadata", info
        n_d13 = int(info.get("w13_exc_data_elems", -1))
        n_d2 = int(info.get("w2_exc_data_elems", -1))
        if n_d13 < 0 or n_d2 < 0:
            return False, "negative CSR data length", info
        raw_csr_bytes = 4 * (exp_p13 + n_d13 + exp_p2 + n_d2)
        exp_csr_bytes = _align_up(max(PAGE_BYTES, raw_csr_bytes), PAGE_BYTES)
        if int(info.get("csr_bytes", -1)) != exp_csr_bytes:
            return (
                False,
                f"header csr_bytes={info.get('csr_bytes')} != expected {exp_csr_bytes}",
                info,
            )
        expected_size = base_size + exp_csr_bytes
    else:
        expected_size = base_size
    if st.st_size != expected_size:
        return (
            False,
            f"file size {st.st_size} != expected {expected_size}",
            info,
        )
    return True, "ok", info


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_stale_tmp_files(directory: Path | str) -> int:
    """Remove any stale ``*.tmp.<pid>`` staging files left behind by dead processes
    and return the number of files removed."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return 0
    removed = 0
    for candidate in sorted(dir_path.iterdir()):
        name = candidate.name
        if ".tmp." not in name:
            continue
        suffix = name.rsplit(".tmp.", 1)[-1]
        try:
            pid = int(suffix)
        except ValueError:
            continue
        if pid != os.getpid() and not _is_pid_alive(pid):
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def write_layer_expert_file(
    path: Path | str,
    meta: ExpertPackMeta,
    records: bytes | memoryview | Sequence[bytes | memoryview],
    *,
    checkpoint_key: str = "",
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
    free_bytes_override: int | None = None,
    use_o_direct: bool = True,
    csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    csr_provider: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> Path | None:
    """Write a 4 KiB-header + 4 KiB-aligned expert pack file into a PID-scoped
    staging path (``<name>.tmp.<pid>``) using ``O_DIRECT`` (with buffered +
    ``fsync`` fallback) after checking the ``min_free_bytes`` (8 GiB) disk
    space safety floor, then atomically publish via ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    expected_body = meta.num_experts * meta.expert_stride
    eager_csr_bytes: bytes | None = None
    eager_csr_info: dict[str, int] | None = None
    if csr_tensors is not None:
        eager_csr_bytes, eager_csr_info = _serialize_csr_trailer(meta, csr_tensors)
    total_write_bytes = (
        PACK_HEADER_BYTES
        + expected_body
        + (len(eager_csr_bytes) if eager_csr_bytes is not None else 0)
    )
    free_bytes = (
        int(free_bytes_override)
        if free_bytes_override is not None
        else int(shutil.disk_usage(target.parent).free)
    )
    if free_bytes < int(min_free_bytes) or (free_bytes - total_write_bytes) < int(min_free_bytes):
        logger.warning(
            "Skipping expert pack write for %s: free disk space %.2f GiB would fall below %.2f GiB safety floor",
            target,
            free_bytes / (1024**3),
            int(min_free_bytes) / (1024**3),
        )
        return None

    if isinstance(records, (bytes, bytearray, memoryview)):
        eager_chunks: list[memoryview] | None = [memoryview(records)]
    elif isinstance(records, (list, tuple)):
        eager_chunks = [memoryview(c) for c in records]
    else:
        eager_chunks = None

    if eager_chunks is not None:
        actual_body = sum(len(c) for c in eager_chunks)
        if actual_body != expected_body:
            raise ValueError(
                f"records byte length {actual_body} != expected {expected_body}"
            )
        for c in eager_chunks:
            if len(c) % PAGE_BYTES != 0:
                raise ValueError(
                    f"chunk length {len(c)} is not a multiple of {PAGE_BYTES} B"
                )
        max_chunk = max([PACK_HEADER_BYTES, *[len(c) for c in eager_chunks]])
        bounce_cap = _align_up(min(max_chunk, 16 * 1024 * 1024), PAGE_BYTES)
        chunk_stream: Iterable[bytes | bytearray | memoryview] = eager_chunks
    else:
        bounce_cap = 16 * 1024 * 1024
        chunk_stream = records

    header = build_pack_header(
        meta, checkpoint_key=checkpoint_key, csr_info=eager_csr_info
    )
    tmp_path = target.parent / f"{target.name}.tmp.{os.getpid()}"

    mm = mmap.mmap(-1, bounce_cap)
    mm_view = memoryview(mm)

    fd = -1
    used_odirect = False
    o_direct_flag = getattr(os, "O_DIRECT", 0) if use_o_direct else 0
    try:
        if o_direct_flag:
            try:
                fd = os.open(
                    str(tmp_path),
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | o_direct_flag | os.O_CLOEXEC,
                    0o644,
                )
                used_odirect = True
            except OSError:
                fd = -1
                used_odirect = False
        if fd < 0:
            fd = os.open(
                str(tmp_path),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC,
                0o644,
            )

        def _write_all_aligned(payload: memoryview) -> None:
            nonlocal fd, used_odirect
            pos = 0
            total = len(payload)
            while pos < total:
                step = min(bounce_cap, total - pos)
                mm_view[:step] = payload[pos : pos + step]
                try:
                    n = os.write(fd, mm_view[:step])
                except OSError as exc:
                    if used_odirect and exc.errno == errno.EINVAL and pos == 0:
                        os.close(fd)
                        fd = os.open(
                            str(tmp_path),
                            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC,
                            0o644,
                        )
                        used_odirect = False
                        continue
                    raise
                if n <= 0:
                    raise OSError(f"short write to {tmp_path}")
                pos += n

        _write_all_aligned(memoryview(header))
        streamed_body = 0
        for raw_chunk in chunk_stream:
            mv = memoryview(raw_chunk)
            clen = len(mv)
            if clen % PAGE_BYTES != 0:
                mv.release()
                raise ValueError(
                    f"chunk length {clen} is not a multiple of {PAGE_BYTES} B"
                )
            if clen > 0:
                _write_all_aligned(mv)
                streamed_body += clen
            mv.release()
            del raw_chunk
        if streamed_body != expected_body:
            raise ValueError(
                f"records byte length {streamed_body} != expected {expected_body}"
            )
        if eager_csr_bytes is not None:
            _write_all_aligned(memoryview(eager_csr_bytes))
        elif csr_provider is not None:
            csr_t = csr_provider()
            csr_blob, csr_info = _serialize_csr_trailer(meta, csr_t)
            _write_all_aligned(memoryview(csr_blob))
            final_header = build_pack_header(
                meta, checkpoint_key=checkpoint_key, csr_info=csr_info
            )
            os.lseek(fd, 0, os.SEEK_SET)
            _write_all_aligned(memoryview(final_header))
        if not used_odirect:
            os.fsync(fd)
            posix_fadvise = getattr(os, "posix_fadvise", None)
            fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
            if posix_fadvise is not None and fadv_dontneed is not None:
                with contextlib.suppress(OSError):
                    posix_fadvise(fd, 0, 0, fadv_dontneed)
        os.close(fd)
        fd = -1
        os.replace(tmp_path, target)
        return target
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        del mm_view
        mm.close()


def select_spot_check_experts(
    num_experts: int,
    seed: int | None = None,
) -> list[int]:
    """Select 4 experts for byte-for-byte cached-start spot verification:
    expert ``0`` (first), expert ``1`` (first + 1), expert ``E - 1`` (last),
    and ``1`` pseudo-randomly sampled expert in ``2 .. E - 2``."""
    if num_experts <= 0:
        return []
    if num_experts <= 4:
        return list(range(num_experts))
    rng = random.Random(seed)
    sampled = rng.randint(2, num_experts - 2)
    return [0, 1, sampled, num_experts - 1]


def verify_spot_experts(
    pack_path: Path | str,
    meta: ExpertPackMeta,
    plan,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    checkpoint_key: str = "",
    expected_checkpoint_key: str | None = None,
    spot_seed: int | None = None,
    rng_seed: int | None = None,
    experts: Sequence[int] | None = None,
) -> tuple[bool, str, list[int]]:
    """Validate the 4 KiB header of ``pack_path`` and compare 4 spot-checked
    experts (``0``, ``1``, ``sampled``, ``E - 1``) byte-for-byte against fresh
    post-load preparation from the raw checkpoint weights. With ``experts`` the
    weights hold those experts only, in that order, and all of them are compared."""
    target = Path(pack_path)
    ckpt_key = (
        checkpoint_key
        if expected_checkpoint_key is None
        else expected_checkpoint_key
    )
    seed = spot_seed if rng_seed is None else rng_seed
    ok_hdr, reason, hdr_info = read_and_validate_pack_header(
        target, meta, checkpoint_key=ckpt_key
    )
    if not ok_hdr:
        return False, reason, []

    if experts is None:
        spot_ids = select_spot_check_experts(meta.num_experts, seed=seed)
        rows = spot_ids
    else:
        spot_ids = [int(e) for e in experts]
        rows = list(range(len(spot_ids)))
    if not spot_ids:
        return True, "ok", []

    target_dev = getattr(w13, "device", torch.device("cpu"))
    if target_dev.type == "cpu" and torch.cuda.is_available():
        target_dev = torch.device("cuda")
    idx = torch.tensor(rows, dtype=torch.long, device=w13.device)
    w13_sub = w13.index_select(0, idx).to(target_dev)
    s13_sub = w13_scale.index_select(0, idx).to(target_dev)
    w2_sub = w2.index_select(0, idx).to(target_dev)
    s2_sub = w2_scale.index_select(0, idx).to(target_dev)

    g13_sub = plan.prepare_weight(w13_sub, s13_sub)
    g2_sub = plan.prepare_weight(w2_sub, s2_sub)
    expected_blob = pack_expert_chunk_bytes(
        meta,
        g13_sub,
        g2_sub,
        num_chunk_experts=len(spot_ids),
    )
    sub_csr = (
        (
            g13_sub[3].detach().cpu().to(torch.int32).numpy(),
            g13_sub[4].detach().cpu().view(torch.uint32).numpy(),
            g2_sub[3].detach().cpu().to(torch.int32).numpy(),
            g2_sub[4].detach().cpu().view(torch.uint32).numpy(),
        )
        if meta.narrow_codes
        else None
    )
    del w13_sub, s13_sub, w2_sub, s2_sub, g13_sub, g2_sub

    stride = meta.expert_stride
    try:
        with open(target, "rb") as f:
            try:
                for k, exp_id in enumerate(spot_ids):
                    f.seek(PACK_HEADER_BYTES + exp_id * stride)
                    on_disk = f.read(stride)
                    expected_slice = expected_blob[k * stride : (k + 1) * stride]
                    if len(on_disk) != stride or on_disk != expected_slice:
                        return (
                            False,
                            f"spot check byte mismatch at expert {exp_id}",
                            spot_ids,
                        )
                if sub_csr is not None:
                    ep13_sub, ed13_sub, ep2_sub, ed2_sub = sub_csr
                    csr_off = int(hdr_info["csr_offset"])
                    n_p13 = int(hdr_info["w13_exc_ptr_elems"])
                    n_d13 = int(hdr_info["w13_exc_data_elems"])
                    n_p2 = int(hdr_info["w2_exc_ptr_elems"])
                    off_p13 = csr_off
                    off_d13 = off_p13 + 4 * n_p13
                    off_p2 = off_d13 + 4 * n_d13
                    off_d2 = off_p2 + 4 * n_p2
                    t13_per = meta.n_blocks_13 * meta.k_blocks_13
                    t2_per = meta.n_blocks_2 * meta.k_blocks_2
                    for k, exp_id in enumerate(spot_ids):
                        for label, off_p, off_d, t_per, ep_s, ed_s in (
                            ("w13", off_p13, off_d13, t13_per, ep13_sub, ed13_sub),
                            ("w2", off_p2, off_d2, t2_per, ep2_sub, ed2_sub),
                        ):
                            f.seek(off_p + 4 * (exp_id * t_per))
                            p_disk = np.frombuffer(
                                f.read(4 * (t_per + 1)), dtype=np.int32
                            )
                            p_exp = ep_s[k * t_per : (k + 1) * t_per + 1]
                            if (
                                p_disk.size != t_per + 1
                                or not np.array_equal(p_disk - p_disk[0], p_exp - p_exp[0])
                            ):
                                return (
                                    False,
                                    f"spot check CSR ptr mismatch ({label}) at expert {exp_id}",
                                    spot_ids,
                                )
                            cnt = int(p_disk[-1] - p_disk[0])
                            if cnt > 0:
                                f.seek(off_d + 4 * int(p_disk[0]))
                                d_disk = np.frombuffer(f.read(4 * cnt), dtype=np.uint32)
                                d_exp = ed_s[int(p_exp[0]) : int(p_exp[-1])]
                                if d_disk.size != cnt or not np.array_equal(d_disk, d_exp):
                                    return (
                                        False,
                                        f"spot check CSR data mismatch ({label}) at expert {exp_id}",
                                        spot_ids,
                                    )
            finally:
                _fadvise_dontneed_fd(f.fileno())
    except OSError as exc:
        return False, f"spot check read failed: {exc}", spot_ids

    return True, "ok", spot_ids


def _fadvise_dontneed_fd(fd: int) -> bool:
    posix_fadvise = getattr(os, "posix_fadvise", None)
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or fadv_dontneed is None or fd < 0:
        return False
    try:
        posix_fadvise(fd, 0, 0, fadv_dontneed)
        return True
    except OSError:
        return False


def drop_checkpoint_page_cache(
    paths: Iterable[Path | str] | None = None,
    *,
    include_mapped_safetensors: bool = True,
) -> tuple[int, int]:
    """Evict clean checkpoint shard / pack file pages from Linux page cache
    before large ``GlobalExpertSlotPool`` allocations.

    Uses ``posix_fadvise(POSIX_FADV_DONTNEED)`` on file descriptors and
    ``madvise(MADV_DONTNEED)`` strictly on read-only file-backed
    ``.safetensors`` mappings (never anonymous or writable mappings).
    Returns ``(fadvise_count, madvise_count)``.
    """
    import ctypes

    fadv_paths: set[str] = set()
    if paths is not None:
        for p in paths:
            if p:
                fadv_paths.add(str(p))

    madv_ranges: list[tuple[int, int]] = []
    if include_mapped_safetensors:
        maps_path = Path("/proc/self/maps")
        if maps_path.is_file():
            with contextlib.suppress(OSError):
                for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    addr_range, perms, _off, _dev, inode_s, pathname = parts
                    pathname = pathname.strip()
                    if not pathname.endswith(".safetensors"):
                        continue
                    # Only ever advise clean read-only file-backed mappings!
                    if inode_s == "0" or not perms.startswith("r--"):
                        continue
                    if os.path.isfile(pathname):
                        fadv_paths.add(pathname)
                    try:
                        lo_s, hi_s = addr_range.split("-", 1)
                        lo = int(lo_s, 16)
                        hi = int(hi_s, 16)
                        if hi > lo:
                            madv_ranges.append((lo, hi - lo))
                    except ValueError:
                        continue

    madv_count = 0
    if madv_ranges:
        with contextlib.suppress(OSError, AttributeError):
            libc = ctypes.CDLL(None, use_errno=True)
            madvise_fn = libc.madvise
            madvise_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            madvise_fn.restype = ctypes.c_int
            MADV_DONTNEED = 4
            for addr, length in madv_ranges:
                if madvise_fn(ctypes.c_void_p(addr), ctypes.c_size_t(length), MADV_DONTNEED) == 0:
                    madv_count += 1

    fadv_count = 0
    for fpath in sorted(fadv_paths):
        fd = -1
        try:
            fd = os.open(fpath, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            if _fadvise_dontneed_fd(fd):
                fadv_count += 1
        except OSError:
            pass
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
    return fadv_count, madv_count


def pack_layer_experts(
    path: Path | str,
    meta: ExpertPackMeta,
    gate_up_prepared: tuple[torch.Tensor | None, ...],
    down_prepared: tuple[torch.Tensor | None, ...],
) -> Path:
    """Write a 4 KiB-aligned role-major expert pack file for ``meta.num_experts``
    experts from prepared weights (1-bit + CSR trailer when ``meta.narrow_codes``
    is True, or legacy headerless 4-bit when False)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = pack_expert_chunk_bytes(
        meta,
        gate_up_prepared,
        down_prepared,
        num_chunk_experts=meta.num_experts,
    )
    if meta.narrow_codes:
        assert (
            gate_up_prepared[3] is not None
            and gate_up_prepared[4] is not None
            and down_prepared[3] is not None
            and down_prepared[4] is not None
        ), "narrow_codes=True requires 1-bit CSR (exc_ptr, exc_data) tensors"
        write_layer_expert_file(
            target,
            meta,
            blob,
            min_free_bytes=0,
            use_o_direct=False,
            csr_tensors=(
                gate_up_prepared[3],
                gate_up_prepared[4],
                down_prepared[3],
                down_prepared[4],
            ),
        )
        return target
    with open(target, "wb") as f:
        f.write(blob)
        f.flush()
    return target




def _to_1d_float64(values: torch.Tensor | np.ndarray | Sequence[float]) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().to(torch.float64).reshape(-1).numpy().copy()
    return np.asarray(values, dtype=np.float64).reshape(-1).copy()


def _zscore(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    std = float(np.std(arr))
    if std <= 1e-12:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / std


def rank_experts_by_router_bias(
    e_score_correction_bias: torch.Tensor | np.ndarray | Sequence[float],
    gate_weight: torch.Tensor | None = None,
    hotlist_counts: torch.Tensor | np.ndarray | Sequence[float] | None = None,
) -> list[int]:
    """Rank experts ``0 .. E - 1`` from hottest to coldest using checkpoint router
    bias (``e_score_correction_bias``), optional router ``gate_weight`` row L2
    norms, and optional empirical ``hotlist_counts``."""
    bias = _to_1d_float64(e_score_correction_bias)
    num_experts = int(bias.size)
    if num_experts == 0:
        return []

    prior = _zscore(bias)
    if gate_weight is not None:
        gw = gate_weight.detach().cpu().to(torch.float64)
        if gw.ndim == 2 and gw.shape[0] == num_experts:
            row_norms = torch.linalg.vector_norm(gw, dim=-1).numpy()
            prior = prior + 0.25 * _zscore(row_norms)

    if hotlist_counts is not None:
        counts = _to_1d_float64(hotlist_counts)
        if counts.size != num_experts:
            raise ValueError(
                f"hotlist_counts length {counts.size} != num_experts {num_experts}"
            )
        log_counts = np.log1p(np.maximum(counts, 0.0))
        if float(np.max(log_counts)) > 0.0:
            prior = prior + 2.0 * _zscore(log_counts)

    return [
        idx
        for idx, _ in sorted(
            enumerate(prior.tolist()),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def plan_layer_slot_budgets(
    layer_biases: Sequence[torch.Tensor | np.ndarray | Sequence[float]],
    total_slot_budget: int,
    min_slots_per_layer: int = 64,
    max_slots_per_layer: int = 384,
    *,
    temperature: float | None = None,
) -> list[int]:
    """Distribute ``total_slot_budget`` across MoE layers proportionally to each
    layer's routing Shannon entropy."""
    num_layers = len(layer_biases)
    if num_layers == 0:
        return []
    if min_slots_per_layer < 1 or min_slots_per_layer > max_slots_per_layer:
        raise ValueError(
            f"invalid slot bounds: min={min_slots_per_layer}, max={max_slots_per_layer}"
        )

    arrays = [_to_1d_float64(b) for b in layer_biases]
    stds = [float(np.std(a)) for a in arrays if a.size > 0]
    median_std = float(np.median(stds)) if stds else 0.0
    temp = (
        float(temperature)
        if temperature is not None
        else (0.05 if 0.0 < median_std < 0.25 else 1.0)
    )
    if temp <= 0.0:
        raise ValueError(f"temperature must be positive, got {temp}")

    weights: list[float] = []
    for arr in arrays:
        if arr.size <= 1:
            weights.append(1.0)
            continue
        centered = (arr - float(np.mean(arr))) / temp
        shifted = centered - float(np.max(centered))
        exps = np.exp(shifted)
        probs = exps / float(np.sum(exps))
        entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-30))))
        weights.append(max(1e-6, entropy))

    min_total = num_layers * min_slots_per_layer
    max_total = num_layers * max_slots_per_layer
    target_total = max(min_total, min(max_total, int(total_slot_budget)))

    alloc = [float(min_slots_per_layer) for _ in range(num_layers)]
    remaining = float(target_total - min_total)
    active = {i for i in range(num_layers) if alloc[i] < max_slots_per_layer}

    while remaining > 1e-9 and active:
        w_sum = sum(weights[i] for i in active)
        if w_sum <= 0.0:
            share = remaining / len(active)
            for i in list(active):
                add = min(float(max_slots_per_layer) - alloc[i], share)
                alloc[i] += add
                remaining -= add
                if alloc[i] >= max_slots_per_layer - 1e-9:
                    active.remove(i)
            continue

        capped_any = False
        for i in list(active):
            ideal_add = remaining * (weights[i] / w_sum)
            if alloc[i] + ideal_add >= max_slots_per_layer - 1e-9:
                used = float(max_slots_per_layer) - alloc[i]
                alloc[i] = float(max_slots_per_layer)
                remaining -= used
                active.remove(i)
                capped_any = True
        if not capped_any:
            for i in active:
                alloc[i] += remaining * (weights[i] / w_sum)
            remaining = 0.0
            break

    floors = [
        max(min_slots_per_layer, min(max_slots_per_layer, int(math.floor(x + 1e-9))))
        for x in alloc
    ]
    deficit = target_total - sum(floors)
    if deficit > 0:
        order = sorted(
            range(num_layers),
            key=lambda i: (-(alloc[i] - floors[i]), -weights[i], i),
        )
        for i in order:
            if deficit <= 0:
                break
            if floors[i] < max_slots_per_layer:
                floors[i] += 1
                deficit -= 1
    elif deficit < 0:
        order = sorted(
            range(num_layers),
            key=lambda i: ((alloc[i] - floors[i]), weights[i], -i),
        )
        for i in order:
            if deficit >= 0:
                break
            if floors[i] > min_slots_per_layer:
                floors[i] -= 1
                deficit += 1

    return [int(slots) for slots in floors]


class RouterLookaheadPredictor:
    """Cross-layer router lookahead using layer L+1's gate weights on layer L's state.

    What that gets wrong is partly the same from step to step, so ``shift`` corrects the
    guessed logits of each expert: when layer L+1 has routed the same rows itself, it moves
    by ``SHIFT_RATE`` of the way to the mean difference (``learn_captured_gpu``). ``raw``
    keeps the guessed logits until then. One layer guesses at a time, so all predictors of
    a model can share it.
    """

    SHIFT_RATE = 0.3

    def __init__(
        self,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor | None = None,
        *,
        top_k: int = 6,
        max_rows: int = 128,
        raw: torch.Tensor | None = None,
    ) -> None:
        self.gate_weight = gate_weight
        self.raw = raw
        self.shift: torch.Tensor | None = None
        self._raw_rows = 0
        self.bias = e_score_correction_bias
        self.top_k = int(top_k)
        num_e = int(gate_weight.shape[0])
        # Capture runner-up ranks K..capture_k-1 alongside top-K without triggering
        # any un-declared TileLang JIT specialization (k=8 is pre-warmed with k=6).
        if _HAS_TILELANG_OFFLOAD and gate_weight.is_cuda and 1 <= num_e <= 1024:
            if self.top_k <= 6 and num_e >= 8:
                self._capture_k = 8
            else:
                self._capture_k = min(self.top_k, num_e)
        else:
            self._capture_k = min(2 * self.top_k, num_e)
        self.max_rows = max(1, int(max_rows))
        self._bias_f32: torch.Tensor | None = None
        self._bias_f32_1d: torch.Tensor | None = None
        self._pinned_topk_host: torch.Tensor | None = None
        self._pinned_topk_gpu: torch.Tensor | None = None
        self._pinned_topk_np: np.ndarray | None = None
        self._pinned_score_host: torch.Tensor | None = None
        self._pinned_score_gpu: torch.Tensor | None = None
        self._ready_event: torch.cuda.Event | None = None
        if self.gate_weight.is_cuda and torch.cuda.is_available():
            self._ensure_async_buffers()

    def _ensure_async_buffers(self) -> None:
        if self._pinned_topk_gpu is not None:
            return
        w = self.gate_weight
        if self.bias is not None:
            b1d = self.bias.detach().to(device=w.device, dtype=torch.float32).contiguous()
            self._bias_f32_1d = b1d
            self._bias_f32 = b1d.unsqueeze(0)
        self._pinned_topk_host, self._pinned_topk_gpu = alloc_pinned_aligned(
            (self.max_rows, self._capture_k),
            torch.int32,
            device=w.device,
        )
        self._pinned_topk_np = self._pinned_topk_host.numpy()
        self._pinned_score_host, self._pinned_score_gpu = alloc_pinned_aligned(
            (self.max_rows, self._capture_k),
            torch.float32,
            device=w.device,
        )
        num_e = int(w.shape[0])
        self.shift = torch.zeros(num_e, dtype=torch.float32, device=w.device)
        if self.raw is None:
            self.raw = torch.zeros(
                (self.max_rows, num_e), dtype=torch.float32, device=w.device
            )
        self._ready_event = torch.cuda.Event()
        if (
            _HAS_TILELANG_OFFLOAD
            and w.is_cuda
            and 1 <= self._capture_k <= 8
            and 1 <= int(w.shape[0]) <= 1024
        ):
            from spark_ds41.tilelang import prepare as _tl_prepare

            if not _tl_prepare.is_frozen():
                dummy_logits = torch.zeros(
                    (1, int(w.shape[0])), dtype=w.dtype, device=w.device
                )
                _tilelang_offload.router_lookahead_topk(
                    dummy_logits,
                    self._bias_f32_1d,
                    self.shift,
                    self.raw,
                    self._pinned_topk_gpu,
                    self._pinned_score_gpu,
                    self._capture_k,
                )

    @torch.no_grad()
    def enqueue_captured_gpu(
        self, hidden_states: torch.Tensor, *, max_pred_rows: int = 128
    ) -> int:
        """Enqueue fused GPU router lookahead into pinned memory without event record
        (CUDA-graph capture safe and zero-event-sync when paired with stream sync)."""
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        rows = min(int(x.shape[0]), max(1, int(max_pred_rows)), self.max_rows)
        if rows <= 0 or not self.gate_weight.is_cuda:
            return 0
        self._ensure_async_buffers()
        assert self._pinned_topk_gpu is not None
        x_sub = x[:rows]
        w = self.gate_weight
        x_in = x_sub if x_sub.dtype == w.dtype else x_sub.to(w.dtype)
        logits = F.linear(x_in, w)
        num_e = int(w.shape[0])
        if _HAS_TILELANG_OFFLOAD and 1 <= self._capture_k <= 8 and 1 <= num_e <= 1024:
            _tilelang_offload.router_lookahead_topk(
                logits,
                self._bias_f32_1d,
                self.shift,
                self.raw,
                self._pinned_topk_gpu,
                self._pinned_score_gpu,
                self._capture_k,
            )
        else:
            logits_f = logits.float()
            self.raw[:rows].copy_(logits_f)
            logits_f = logits_f + self.shift
            scores = torch.sqrt(
                torch.where(logits_f > 20.0, logits_f, F.softplus(logits_f))
            )
            if self._bias_f32 is not None:
                scores = scores + self._bias_f32
            top, topk_ids = torch.topk(
                scores, k=self._capture_k, dim=-1, largest=True, sorted=True
            )
            self._pinned_topk_gpu[:rows].copy_(topk_ids, non_blocking=True)
            self._pinned_score_gpu[:rows].copy_(top, non_blocking=True)
        self._raw_rows = rows
        return rows

    def take_guessed_rows(self) -> int:
        """The rows of the last guess, once: the layer it was for is about to route."""
        rows, self._raw_rows = self._raw_rows, 0
        return rows

    @torch.no_grad()
    def learn_captured_gpu(
        self, partials: torch.Tensor, routes: torch.Tensor, guessed_rows: int
    ) -> None:
        """Correct the next guess for this layer by what the last one got wrong: called
        when the layer has routed, with its router's split-K partials and its routes
        (CUDA-graph capture safe). The guess was for the first ``guessed_rows`` rows."""
        count = min(int(guessed_rows), int(routes.shape[0]))
        if count <= 0 or self.shift is None or not _HAS_TILELANG_OFFLOAD:
            return
        _tilelang_offload.router_guess_shift(
            partials, self.raw, routes, self.shift, count, self.SHIFT_RATE
        )

    def pinned_guess(self) -> tuple[int, int, int]:
        """Where the last guess lies once the stream has been waited for: the addresses of
        the experts and of their scores, and the columns of both."""
        assert self._pinned_topk_host is not None and self._pinned_score_host is not None
        return (
            int(self._pinned_topk_host.data_ptr()),
            int(self._pinned_score_host.data_ptr()),
            self._capture_k,
        )

    def collect_pre_synced_runner_ups_cpu(
        self,
        live_rows: int,
        *,
        max_pred_rows: int = 128,
        live_row_mask: int | None = None,
    ) -> list[int]:
        """Return unique runner-up expert IDs (ranks K..capture_k-1) from pinned memory."""
        if self._capture_k <= self.top_k or self._pinned_topk_np is None:
            return []
        rows = min(int(live_rows), max(1, int(max_pred_rows)), self.max_rows)
        if rows <= 0:
            return []
        if live_row_mask is not None:
            row_indices = [
                r for r in range(rows) if r >= 128 or ((live_row_mask >> r) & 1)
            ]
            if not row_indices:
                return []
            sub = self._pinned_topk_np[row_indices, self.top_k : self._capture_k]
        else:
            sub = self._pinned_topk_np[:rows, self.top_k : self._capture_k]
        seen: set[int] = set()
        out: list[int] = []
        for ei in sub.reshape(-1).tolist():
            if ei >= 0 and ei not in seen:
                seen.add(ei)
                out.append(int(ei))
        return out

    def collect_pre_synced_ranked_with_col_cpu(
        self,
        live_rows: int,
        *,
        max_pred_rows: int = 128,
        max_rank_cols: int | None = None,
        live_row_mask: int | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray | None]:
        """Read pinned lookahead top-k after stream sync (zero cudaEventSynchronize)."""
        rows = min(int(live_rows), max(1, int(max_pred_rows)), self.max_rows)
        if rows <= 0 or self._pinned_topk_np is None:
            return [], None
        arr = self._pinned_topk_np[:rows, : self.top_k]
        cols = int(arr.shape[1])
        if max_rank_cols is not None:
            cols = min(cols, max(0, int(max_rank_cols)))
        if cols <= 0:
            return [], None
        if live_row_mask is not None:
            row_indices = [
                r for r in range(rows) if r >= 128 or ((live_row_mask >> r) & 1)
            ]
            if not row_indices:
                return [], None
        else:
            row_indices = list(range(rows))
        ranked: list[tuple[int, int]] = []
        seen: set[int] = set()
        for col in range(cols):
            for row in row_indices:
                ei = int(arr[row, col])
                if ei >= 0 and ei not in seen:
                    seen.add(ei)
                    ranked.append((ei, col))
        if live_row_mask is not None and len(row_indices) < rows:
            grid = np.full((rows, cols), -1, dtype=arr.dtype)
            grid[row_indices] = arr[row_indices, :cols]
        else:
            grid = arr[:, :cols].copy()
        return ranked, grid

    @torch.no_grad()
    def enqueue_ranked_experts_gpu(self, hidden_states: torch.Tensor) -> int:
        """Enqueue fused GPU router lookahead into pinned memory and record event."""
        rows = self.enqueue_captured_gpu(
            hidden_states, max_pred_rows=self.max_rows
        )
        if rows <= 0 or self._ready_event is None:
            return 0
        self._ready_event.record()
        return rows

    def collect_ranked_with_col_cpu(
        self,
        rows: int,
        *,
        max_rank_cols: int | None = None,
        live_row_mask: int | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray | None]:
        """Wait for the lookahead event and return ``([(expert, col)], grid)``."""
        if rows <= 0 or self._ready_event is None or self._pinned_topk_np is None:
            return [], None
        self._ready_event.synchronize()
        return self.collect_pre_synced_ranked_with_col_cpu(
            rows,
            max_pred_rows=self.max_rows,
            max_rank_cols=max_rank_cols,
            live_row_mask=live_row_mask,
        )

    def collect_ranked_experts_cpu(
        self, rows: int, *, max_rank_cols: int | None = None
    ) -> list[int]:
        """Wait only for the lookahead event and interleave predictions by rank."""
        ranked, _ = self.collect_ranked_with_col_cpu(
            rows, max_rank_cols=max_rank_cols
        )
        return [ei for ei, _ in ranked]

    @torch.no_grad()
    def predict_topk_gpu(
        self, hidden_states: torch.Tensor, *, sorted_topk: bool = False
    ) -> torch.Tensor | None:
        """Predict [rows, top_k] int32 expert IDs on GPU without FP32 weight cast or D2H sync."""
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x.shape[0] == 0 or x.shape[0] > self.max_rows:
            return None
        w = self.gate_weight
        logits = F.linear(x.to(w.dtype), w).float()
        scores = torch.sqrt(
            torch.where(logits > 20.0, logits, F.softplus(logits))
        )
        if self.bias is not None:
            if self._bias_f32 is None:
                self._bias_f32 = self.bias.float().unsqueeze(0)
            scores = scores + self._bias_f32
        _, topk_ids = torch.topk(
            scores, k=self.top_k, dim=-1, largest=True, sorted=sorted_topk
        )
        return topk_ids.to(torch.int32)

    @torch.no_grad()
    def predict_ranked_experts(
        self, hidden_states: torch.Tensor, *, max_rank_cols: int | None = None
    ) -> list[int]:
        """Predict unique routed expert IDs interleaved by router rank across rows."""
        if self.gate_weight.is_cuda and torch.cuda.is_available():
            rows = self.enqueue_ranked_experts_gpu(hidden_states)
            return self.collect_ranked_experts_cpu(rows, max_rank_cols=max_rank_cols)
        tk = self.predict_topk_gpu(hidden_states, sorted_topk=True)
        if tk is None:
            return []
        arr = tk.cpu().numpy()
        rows, cols = arr.shape
        if max_rank_cols is not None:
            cols = min(cols, max(0, int(max_rank_cols)))
        ranked: list[int] = []
        seen: set[int] = set()
        for col in range(cols):
            for row in range(rows):
                ei = int(arr[row, col])
                if ei >= 0 and ei not in seen:
                    seen.add(ei)
                    ranked.append(ei)
        return ranked

    @torch.no_grad()
    def predict_experts(self, hidden_states: torch.Tensor) -> list[int]:
        """Predict unique routed expert IDs for the next layer on decode/verify steps."""
        if getattr(self, "_fast_lookahead", False):
            tk = self.predict_topk_gpu(hidden_states)
            if tk is None:
                return []
            return [int(e) for e in np.unique(tk.cpu().numpy()) if e >= 0]
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x.shape[0] == 0 or x.shape[0] > self.max_rows:
            return []
        logits = F.linear(x.float(), self.gate_weight.float())
        scores = torch.sqrt(
            torch.where(logits > 20.0, logits, F.softplus(logits))
        )
        if self.bias is not None:
            scores = scores + self.bias.float().unsqueeze(0)
        _, topk_ids = torch.topk(scores, k=self.top_k, dim=-1, largest=True, sorted=False)
        return [int(e) for e in torch.unique(topk_ids).cpu().tolist() if e >= 0]


class ExpertDiskCache:
    """Startup disk-cache coordinator with a single background ``O_DIRECT`` layer-file
    writer thread on Boot 1 and 4-expert byte-for-byte spot verification on Boot 2+."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        min_free_bytes: int = MIN_FREE_DISK_BYTES,
        chunk_experts: int = 64,
        use_o_direct: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_free_bytes = int(min_free_bytes)
        self.chunk_experts = max(1, int(chunk_experts))
        self.use_o_direct = bool(use_o_direct)

        self._queue: queue.Queue[
            tuple[
                Path,
                ExpertPackMeta,
                list[bytes | bytearray | memoryview],
                str,
                int,
                bool,
                threading.Event,
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
            ]
            | None
        ] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False

        self.background_writes_queued: int = 0
        self.background_writes_completed: int = 0
        self.background_writes_skipped_low_disk: int = 0
        self.background_write_errors: int = 0
        self.cached_starts: int = 0
        self.spot_checks_passed: int = 0
        self.spot_checks_failed: int = 0
        self.rebuilds: int = 0
        self.stale_tmp_cleaned: int = cleanup_stale_tmp_files(self.cache_dir)
        self.prepared_experts_total: int = 0

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._closed = False
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="ds41-expert-disk-writer",
                daemon=True,
            )
            self._thread.start()

    def _worker_loop(self) -> None:
        with contextlib.suppress(Exception):
            from spark_ds41.worker.cpu_affinity import (
                pin_current_thread_for_worker_helper,
            )

            pin_current_thread_for_worker_helper("ds41-expert-disk-writer")
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            (
                pack_path,
                meta,
                chunks,
                checkpoint_key,
                min_free_bytes,
                use_o_direct,
                done_event,
                csr_tensors,
            ) = item
            try:
                wrote = write_layer_expert_file(
                    pack_path,
                    meta,
                    chunks,
                    checkpoint_key=checkpoint_key,
                    min_free_bytes=min_free_bytes,
                    use_o_direct=use_o_direct,
                    csr_tensors=csr_tensors,
                )
                with self._lock:
                    if wrote:
                        self.background_writes_completed += 1
                    else:
                        self.background_writes_skipped_low_disk += 1
            except Exception as exc:
                with self._lock:
                    self.background_write_errors += 1
                logger.warning(
                    "Background expert pack write failed for %s: %s",
                    pack_path,
                    exc,
                )
            finally:
                chunks.clear()
                done_event.set()
                self._queue.task_done()

    def enqueue_write(
        self,
        pack_path: Path | str,
        meta: ExpertPackMeta,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        checkpoint_key: str = "",
        min_free_bytes: int | None = None,
        use_o_direct: bool | None = None,
        csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> threading.Event:
        """Enqueue a layer's prepared expert chunks onto the single background
        ``O_DIRECT`` writer thread and return an Event signaled when published."""
        self._ensure_worker()
        done_event = threading.Event()
        with self._lock:
            self.background_writes_queued += 1
        self._queue.put(
            (
                Path(pack_path),
                meta,
                list(chunks),
                checkpoint_key,
                self.min_free_bytes if min_free_bytes is None else int(min_free_bytes),
                self.use_o_direct if use_o_direct is None else bool(use_o_direct),
                done_event,
                csr_tensors,
            )
        )
        return done_event

    def loading_done(self, timeout: float | None = None) -> dict[str, int]:
        """Wait for the background writer queue to drain and clean up any stale
        ``.tmp.<dead_pid>`` files in ``cache_dir``."""
        if self._thread is not None and self._thread.is_alive():
            if timeout is None:
                self._queue.join()
            else:
                deadline = time.monotonic() + float(timeout)
                while self._queue.unfinished_tasks > 0:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "Timed out waiting for ExpertDiskCache writer queue to drain"
                        )
                    time.sleep(min(0.01, remaining))
        with self._lock:
            self.stale_tmp_cleaned += cleanup_stale_tmp_files(self.cache_dir)
        return self.stats()

    def close(self) -> None:
        self.loading_done()
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and not self._closed:
                self._closed = True
                self._queue.put(None)
                thread = self._thread
            else:
                thread = None
        if thread is not None:
            thread.join(timeout=5.0)

    def build_or_load_pooled_layer(
        self,
        pool: GlobalExpertSlotPool,
        layer_name: str,
        meta: ExpertPackMeta,
        plan,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        initial_experts: Iterable[int] | None = None,
        initial_slot_count: int = 0,
        nowait_decode: bool = False,
        checkpoint_key: str = "",
        spot_check_seed: int | None = None,
        background_write: bool = True,
        checked_experts: Sequence[int] | None = None,
    ) -> PooledLayerSlotView:
        """The layer's view of the pool, from its prepared file or, without a good
        one, from the weights. ``checked_experts`` are those a start has compared
        with the checkpoint already (``adopt_prepared_layers``): the file is used
        as it is and the weights, which were not read, are not touched."""
        pack_path = (
            Path(layer_name)
            if Path(layer_name).is_absolute()
            else (self.cache_dir / f"{layer_name}.bin")
        )
        with self._lock:
            self.stale_tmp_cleaned += cleanup_stale_tmp_files(pack_path.parent)

        init_list = list(initial_experts or ())
        if initial_slot_count > 0:
            init_list = init_list[:initial_slot_count]

        if checked_experts is not None or pack_path.exists():
            if checked_experts is not None:
                ok, reason, spot_ids = True, "ok", list(checked_experts)
            else:
                ok, reason, spot_ids = verify_spot_experts(
                    pack_path,
                    meta,
                    plan,
                    w13_weight,
                    w13_scale,
                    w2_weight,
                    w2_scale,
                    expected_checkpoint_key=checkpoint_key,
                    rng_seed=spot_check_seed,
                )
            if ok:
                with self._lock:
                    self.cached_starts += 1
                    self.spot_checks_passed += 1
                    self.prepared_experts_total += len(spot_ids)
                view = pool.register_layer(
                    meta=meta,
                    pack_path=pack_path,
                    nowait_decode=nowait_decode,
                    open_file_now=True,
                )
                if init_list:
                    if pool._allocated:
                        view.preload_experts_from_disk(init_list)
                    else:
                        view._deferred_preload_experts = list(init_list)
                return view

            with self._lock:
                self.spot_checks_failed += 1
                self.rebuilds += 1
                self.prepared_experts_total += len(spot_ids)
            logger.warning(
                "Cached expert file %s failed spot verification (%s); rebuilding all %d experts.",
                pack_path,
                reason,
                meta.num_experts,
            )
            background_write = False

        if (
            background_write
            and pool._allocated
            and self._thread is not None
            and self._thread.is_alive()
        ):
            self._queue.join()

        done_event = threading.Event()
        view = pool.register_layer(
            meta=meta,
            pack_path=pack_path,
            nowait_decode=nowait_decode,
            open_file_now=False,
            disk_ready_event=done_event,
        )
        if pool._allocated:
            view.reserve_initial_slots(init_list)
        elif init_list:
            view._deferred_preload_experts = list(init_list)

        E = meta.num_experts
        prep_dev = pool.device
        # When GlobalExpertSlotPool has already claimed UMA RAM (e.g. 91 GiB on
        # TP1) or is deferring allocation across a 40-layer load, stream small
        # 16-expert (~292 MiB) chunks directly to O_DIRECT disk instead of
        # buffering a 6.85 GiB list[bytes] alongside the 4.5 GiB raw tensors.
        stream_direct = (
            not background_write or pool._allocated or pool.defer_allocation
        )
        step = (
            min(self.chunk_experts, 16)
            if (pool._allocated or pool.defer_allocation)
            else self.chunk_experts
        )

        csr_acc = _CSRChunkAccumulator() if meta.narrow_codes else None
        csr_box: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = [None]

        def _iter_prepared_chunks():
            for start in range(0, E, step):
                end = min(E, start + step)
                count = end - start
                gu_chunk = plan.prepare_weight(
                    w13_weight[start:end].to(prep_dev),
                    w13_scale[start:end].to(prep_dev),
                )
                dn_chunk = plan.prepare_weight(
                    w2_weight[start:end].to(prep_dev),
                    w2_scale[start:end].to(prep_dev),
                )
                if csr_acc is not None:
                    csr_acc.add_chunk(gu_chunk, dn_chunk)
                with self._lock:
                    self.prepared_experts_total += count
                chunk_buf = pack_expert_chunk_bytes(
                    meta,
                    gu_chunk,
                    dn_chunk,
                    num_chunk_experts=count,
                )
                del gu_chunk, dn_chunk
                if pool._allocated:
                    view.populate_reserved_from_chunk_bytes(chunk_buf, start, count)
                yield chunk_buf
                del chunk_buf

        def _finalize_csr():
            if csr_box[0] is None and csr_acc is not None:
                csr_box[0] = csr_acc.finalize()
            return csr_box[0]

        if not stream_direct:
            chunks = [bytes(c) for c in _iter_prepared_chunks()]
            csr_t = _finalize_csr()
            if csr_t is not None:
                view.set_csr_tensors(csr_t)
            bg_event = self.enqueue_write(
                pack_path,
                meta,
                chunks,
                checkpoint_key=checkpoint_key,
                csr_tensors=csr_t,
            )
            view._disk_ready_event = bg_event
        else:
            if self._thread is not None and self._thread.is_alive():
                self._queue.join()
            wrote = write_layer_expert_file(
                pack_path,
                meta,
                _iter_prepared_chunks(),
                checkpoint_key=checkpoint_key,
                min_free_bytes=self.min_free_bytes,
                use_o_direct=self.use_o_direct,
                csr_provider=_finalize_csr if csr_acc is not None else None,
            )
            csr_t = _finalize_csr()
            if csr_t is not None:
                view.set_csr_tensors(csr_t)
            with self._lock:
                if wrote:
                    self.background_writes_completed += 1
                else:
                    self.background_writes_skipped_low_disk += 1
            done_event.set()
            if wrote and pack_path.exists():
                if pool._allocated:
                    view._ensure_file_registered()
                else:
                    view._deferred_open_file = True
        return view

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "background_writes_queued": self.background_writes_queued,
                "background_writes_completed": self.background_writes_completed,
                "background_writes_skipped_low_disk": self.background_writes_skipped_low_disk,
                "background_write_errors": self.background_write_errors,
                "cached_starts": self.cached_starts,
                "spot_checks_passed": self.spot_checks_passed,
                "spot_checks_failed": self.spot_checks_failed,
                "rebuilds": self.rebuilds,
                "stale_tmp_cleaned": self.stale_tmp_cleaned,
                "prepared_experts_total": self.prepared_experts_total,
            }


# So many of a prompt's next layer's missing experts are read while the GPU computes its
# attention, at most. In 180 ms, the attention of 32K tokens, the drive reads about 125.
READ_AHEAD_EXPERTS = 128
# A prompt's first chunk of so many rows uses 9 of 10 missing experts, whichever they are. In a
# smaller or a later one an expert is read ahead when the chunks before say that its chance is
# this or more: where the slots hold all that a prompt uses, only the rest is missing by then.
READ_AHEAD_ANY_ROWS = 8192
READ_AHEAD_MIN_CHANCE = 0.6
# In a chunk of ``SPLIT_MIN_ROWS`` and more, a layer that misses more than ``WAIT_FOR_EXPERTS``
# starts with the experts it has. One read takes 0.9 ms until the first kernel can use it.
SPLIT_MIN_ROWS = 16384
WAIT_FOR_EXPERTS = 8


def _wave_limit(wave, rows, resident, planned, pool, view_id):
    """Split a large continuation when another full layer can use the spare slots."""
    if rows < SPLIT_MIN_ROWS or not resident:
        return wave
    if planned or (
        rows > 32768 and pool.later_chunk and view_id + 1 < pool.whole_layers
    ):
        return min(wave, WAIT_FOR_EXPERTS)
    return wave


# With this many missing experts or fewer, the kernels of the others start before the reads.
KERNELS_BEFORE_READS = 64
# A prompt gets a plan if at least this much of it follows the chunk: fewer tokens use too
# few of a layer's experts to pay for reading the later layers' again.
PLAN_MIN_TOKENS_LEFT = 4096
# Prompt steps of this many rows or more borrow their scratch from the slots, with
# ``prefill_scratch_in_slots``.
BORROW_MIN_ROWS = 1024
# Such a step below ``prompt_memory.BODY_ROWS`` takes 0.5 to 0.8 GiB for its hidden states. The
# last of the ``prefill_memory_slots`` lend it this much.
STEP_MEMORY = 900 << 20
# The memory of slots can go only from where a part of it ends. Below what the next such step takes,
# this many parts of this many slots end, for the time when not all slots have memory again.
STEP_PARTS = 8
STEP_PART_SLOTS = 8
# ``prefill_memory_slots`` get their memory back after this many small steps without a prompt
# under way, or in the next idle time: as many of them as leave ``memory_beside_slots`` available.
# The others look again that many steps later, and stop the GPU for it once this many more fit.
MEMORY_BACK_STEPS = 4
MEMORY_BACK_RETRY_STEPS = 16
MEMORY_BACK_MIN_SLOTS = 8
# They get it in parts of this size beside the steps, by another thread. On two Sparks the
# 3.3 GiB take 78 ms, and the answer stood still for them at its fourth token until 2027-01-01.
# In parts beside the steps they cost 10 ms in all (2027-01-01-idle-memory-return).
BACK_PART_BYTES = 256 << 20
# As many parts go beside a step as take this share of the time of the last one. One Spark lends
# 9 GiB: with one part a step its slots were short of memory for 37 steps, and a short prompt
# that came meanwhile got its first token 40 to 120 ms later.
BACK_SHARE_OF_STEP = 0.6
# What takes memory while the slots have theirs, without asking them for it:
# - PyTorch keeps blocks of prompt steps below ``BORROW_MIN_ROWS``: 0.34 GiB after steps of ten
#   lengths, 0.61 after 25.
SHORT_PROMPTS_KEEP = 620 << 20
# - The API server counts the tokens of a text as long as the context: 466 MiB for a second. It
#   keeps 260 of them after the first time, and the next count takes 230 to 320 more.
COUNT_TAKES = 480 << 20
# - The rest: both processes grow between two long prompts, and pages wait on the CPUs' lists.
MEMORY_MARGIN = 440 << 20
# Without ``prefill_memory_slots``: PyTorch's unused blocks go back only if they are this much.
CACHE_WORTH_RETURNING = 64 << 20
# And an image takes this much while the vision tower is in memory: 2.97 GiB on each of two Sparks.
IMAGE_MEMORY = 3 << 30
# And what the first requests take for good, until both processes have grown by as much: the
# engine 110 MiB of its own, the driver 290 for the programs that they load, and both processes
# some to get ready. Only the processes' own memory tells when it has happened.
PROCESSES_GROW = 440 << 20


def memory_beside_slots(guard_bytes: int) -> int:
    """What the slots leave available, so that nothing above brings the memory to the host's
    guard, which stops the engine below ``guard_bytes``."""
    return guard_bytes + SHORT_PROMPTS_KEEP + COUNT_TAKES + MEMORY_MARGIN


# The test of PyTorch's allocator settings (experiments/2027-01-02-engine-settings): a client writes
# control.json, and the next step applies it and answers with what the allocator holds.
_CONTROL = "/cache/engine-settings/control.json"
_control: dict[str, Any] = {"seen": 0, "cap": None, "capped": False}


def _settings_tick(rows: int) -> None:
    try:
        seen = os.stat(_CONTROL).st_mtime_ns
    except OSError:
        return
    if seen != _control["seen"]:
        _control["seen"] = seen
        with open(_CONTROL) as source:
            _settings_apply(json.load(source))
    if _control["cap"] is not None:
        capped = rows < BORROW_MIN_ROWS  # a longer step takes what it takes
        if capped != _control["capped"]:
            _control["capped"] = capped
            _settings_limit(_control["cap"] if capped else None)


def _settings_limit(nbytes: int | None) -> None:
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(1.0 if nbytes is None else min(1.0, nbytes / total))


def _settings_apply(ask: dict[str, Any]) -> None:
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    answer = {
        "allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved(),
        "driver_allocs": stats["num_device_alloc"], "driver_frees": stats["num_device_free"],
        "retries": stats["num_alloc_retries"], "available": _mem_available_bytes(),
    }
    if ask.get("dump"):
        snapshot = torch.cuda.memory._snapshot()
        trace = [
            (e["action"], e["addr"], e["size"], e["stream"], e.get("time_us", 0))
            for e in snapshot["device_traces"][0]
        ]
        with open(_CONTROL + ".trace", "w") as out:
            json.dump({"before": _control.get("blocks"), "trace": trace}, out)
        torch.cuda.memory._record_memory_history(None)
    if ask.get("empty"):
        torch.cuda.empty_cache()
    if "conf" in ask:
        torch._C._accelerator_setAllocatorSettings(ask["conf"])
        answer["conf"] = torch._C._accelerator_getAllocatorSettings()
        _control["capped"] = False
        _settings_limit(None)
        cap = ask.get("cap_mib")
        _control["cap"] = None if cap is None else torch.cuda.memory_allocated() + (cap << 20)
    if ask.get("trace"):
        _control["blocks"] = [
            (s["address"], s["total_size"], s["stream"], str(s.get("segment_pool_id")),
             [(b["address"], b["size"], b["state"]) for b in s["blocks"]])
            for s in torch.cuda.memory._snapshot()["segments"]
        ]
        torch.cuda.memory._record_memory_history("all", context=None, max_entries=4_000_000)
    torch.cuda.reset_peak_memory_stats()
    answer.update(after_allocated=torch.cuda.memory_allocated(), after_reserved=torch.cuda.memory_reserved())
    with open(f"{_CONTROL}.{ask['n']}", "w") as out:
        json.dump(answer, out)


class GlobalExpertSlotPool:
    """Shared MoE expert slot pool across all target (and optional DSpark draft) layers
    on unified-memory SM121 (GB10)."""

    _active_pool: GlobalExpertSlotPool | None = None
    # From ``finalize_allocation`` until the start's own steps are over (``resume_first_fill``).
    starting = False
    _processes_grow_to = 0  # bytes
    # The slots that get memory next: for each part the slots where it has to be able to end.
    _parts_back: Sequence[Sequence[int]] = ()
    _part: tuple[Future | None, Sequence[int]] | None = None  # under way, or given before the step
    _part_thread: ThreadPoolExecutor | None = None
    _part_seconds = 0.010  # what a part took last, and how long the last small step ran
    _small_step_seconds = 0.0
    _step_is_small = False
    _freed_on: int | None = None  # the CPU on whose list waits what was freed for them
    # [layer, expert] weight on the use count when a decode step picks victims, or
    # ``None`` to go by the use count alone. See ``update_pair_gain``.
    pair_gain: np.ndarray | None = None
    # The step's requests: where each one's rows end, and its seat in every layer's
    # ``pair_past``. ``None`` before the first step: all rows are one request's.
    pair_ends: np.ndarray | None = None
    pair_seats: np.ndarray | None = None
    # Where copied text comes from and which experts it used there.
    copied: CopiedText | None = None
    _copying = False
    # [layer, expert] uses per chunk of a long prompt. See ``plan_prefill``.
    prefill_use: np.ndarray
    prefill_layers: int = 0
    # Whether the step has a prompt's rows. See ``start_prompt``.
    runs_prompt: bool = False
    _ahead_view: int = -1
    # The prompt that ran last, where its first chunk began, and whether this one is a later one.
    _chunk_of: tuple[str | None, int] = (None, 0)
    later_chunk: bool = False

    @classmethod
    def get_active_pool(cls) -> GlobalExpertSlotPool | None:
        return cls._active_pool

    @classmethod
    def set_active_pool(cls, pool: GlobalExpertSlotPool | None) -> None:
        cls._active_pool = pool

    @classmethod
    def has_active_demand_io(cls) -> bool:
        """Return True while routed-expert NVMe demand reads or multi-wave cold
        prefill passes are active on the shared pool."""
        pool = cls._active_pool
        if pool is None:
            return False
        return bool(pool._w2_pending or pool._prefill_demand_depth > 0)

    def __init__(
        self,
        meta_template: ExpertPackMeta,
        *,
        total_slots: int,
        half_life_steps: float = 32.0,
        prefill_protect_rows: int = 24,
        device: torch.device | str | None = None,
        disk_cache: ExpertDiskCache | None = None,
        cache_dir: Path | None = None,
        model_tag: str = "",
        revision: str = "",
        tp_size: int = 1,
        tp_rank: int = 0,
        allocate_on_init: bool = True,
        defer_allocation: bool = False,
        meta_staging_slots: int = 64,
        lookahead_cap: int = 2,
        lru_window_frac: float = 0.5,
        pair_eviction: bool = False,
        prefill_scratch_in_slots: bool = False,
        prefill_memory_slots: int = 0,
        long_chunk_memory_slots: int = 0,
        chunk_row_marks: Sequence[int] = (),
    ) -> None:
        if total_slots <= 0:
            raise ValueError(f"total_slots ({total_slots}) must be >= 1")
        # The last ``lent_slots`` slots hold a long prompt's scratch. See ``borrow_scratch``.
        self.prefill_scratch_in_slots = bool(prefill_scratch_in_slots)
        self.lent_slots: int = 0
        self.meta = meta_template
        self.total_slots = int(total_slots)
        # The last ``memory_slots`` slots have memory only between long prompts, which need it
        # for their other buffers. Where steps can be longer than a usual chunk, the longest
        # needs that of the last ``long_chunk_memory_slots``, and one between them a share by its
        # rows (``ChunkSizes.row_marks``). The slots before ``mapped_slots`` have memory now. See
        # ``prepare_memory``.
        self.memory_slots = int(prefill_memory_slots)
        self._chunk_row_marks = tuple(int(rows) for rows in chunk_row_marks)
        longer = len(self._chunk_row_marks) - 1
        self.long_chunk_memory_slots = (
            int(long_chunk_memory_slots) if longer > 0 else self.memory_slots
        )
        more = self.long_chunk_memory_slots - self.memory_slots
        self._memory_slots_by_mark = [
            self.memory_slots + -(-more * i // longer) for i in range(longer + 1)
        ] if longer > 0 else [self.memory_slots]
        # What a usual chunk leaves to the slots if a long one follows, whose Engram rows are
        # read meanwhile.
        self._memory_slots_before_long = self.memory_slots + -(
            -more * LONG_CHUNK_EARLY_BYTES // LONG_CHUNK_TOKEN_BYTES
        )
        if not 0 <= self.memory_slots <= self.total_slots // 2:
            raise ValueError(
                f"prefill_memory_slots ({prefill_memory_slots}) can be at most half of the "
                f"{total_slots} slots"
            )
        if not self.memory_slots <= self.long_chunk_memory_slots <= self.total_slots // 2 or (
            longer > 0 and self.memory_slots == 0
        ):
            raise ValueError(
                f"long_chunk_memory_slots ({long_chunk_memory_slots}) must be no less than "
                f"prefill_memory_slots ({prefill_memory_slots}), which must not be 0, and at most "
                f"half of the {total_slots} slots"
            )
        self.mapped_slots = self.total_slots - self.long_chunk_memory_slots
        self.memory_to_leave = memory_beside_slots(get_memory_guard_bytes())
        self._mapped_arrays: list[_MappedDeviceArray] = []
        self._spare_buffer_rows = False  # the buffers still have a long chunk's rows
        self._small_steps: int = 0
        self._prompt_open = False  # the last step left a prompt unfinished
        self._memory_was_short = False  # at the last try, since the last prompt
        # The slots that have memory after each part of the mapping, and whether the last part is
        # with a step. See ``_lend_to_step``.
        self._slot_parts: list[int] = [self.mapped_slots]
        self._lent_to_step = False
        # See ``_watch_cache``.
        self.guard_bytes = get_memory_guard_bytes()
        self._cached = False
        self._cache_step: tuple[int, int] | None = None
        self._cache_need = self._cache_rows = 0
        # See ``watch_prompt_cache``.
        self._prompt_rows = self._peak_rows = self._prompt_used = self._prompt_reserved = 0
        self._prompt_peaks: dict[int, int] = {}
        self.half_life_steps = float(half_life_steps)
        self._decay = (
            float(0.5 ** (1.0 / self.half_life_steps))
            if self.half_life_steps > 0.0
            else 1.0
        )
        self.prefill_protect_rows = int(prefill_protect_rows)
        self.device = torch.device("cuda" if device is None else device)
        if (
            self.device.type == "cuda"
            and self.device.index is None
            and torch.cuda.is_available()
        ):
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.disk_cache = disk_cache
        self.cache_dir = cache_dir
        self.model_tag = model_tag
        self.revision = revision
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self._requested_meta_staging_slots = max(1, int(meta_staging_slots))

        S = self.total_slots
        self._allocated = False
        self._tile_staging_host: torch.Tensor | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._reader = None
        self._mod = None
        # Reads the first experts beside everything else. See ``_start_first_fill``.
        self._first_fill: threading.Thread | None = None
        self._first_fill_stop = threading.Event()
        self._first_fill_error: BaseException | None = None
        self._first_fill_reads: list[tuple[int, int, int]] = []  # (layer, expert, slot)
        self._first_fill_done = 0  # of them, from the front
        self._first_fill_rest: list[tuple[int, int]] = []  # (layer, expert) of a paused fill
        # Reads while nothing runs. See ``read_while_idle``.
        self._fill_lock = threading.RLock()  # who uses the slots: a step, or the idle thread
        self._steps_running = 0
        self._last_step = 0.0
        self._idle_thread: threading.Thread | None = None
        self._idle_stop = threading.Event()
        self._idle_filling = False
        self._idle_reads_failed = False
        self.idle_reads = 0
        self.counts_prompt = False  # this step's rows are all of prompts
        self.views: list[PooledLayerSlotView] = []
        self.slot_owner_layer = np.full(S, -1, dtype=np.int32)
        self.slot_owner_expert = np.full(S, -1, dtype=np.int32)
        self.slot_score = np.zeros(S, dtype=np.float32)
        self.slot_last_call = np.zeros(S, dtype=np.int64)
        self.slot_alloc_tick = np.zeros(S, dtype=np.int64)
        self.slot_probationary = np.zeros(S, dtype=np.bool_)
        self.layer_slot_count = np.zeros(128, dtype=np.int32)
        self.layer_min_floor = np.zeros(128, dtype=np.int32)
        self._nowait_view_mask = np.zeros(128, dtype=np.bool_)
        pair_width = _align_up(meta_template.num_experts, 16)
        if pair_eviction and pair_width <= 1024:  # the limit of update_pair_gain in C
            self.pair_gain = np.ones(
                (self.layer_slot_count.size, pair_width), dtype=np.float32
            )
        self._pair_seat_of: dict[str, int] = {}  # by request, the latest used last
        # Long prompts (plan_prefill): how often each layer's experts were used per chunk,
        # and the layers that the prompt's remaining chunks run (0: no plan).
        self.prefill_use = np.zeros(
            (self.layer_slot_count.size, meta_template.num_experts), dtype=np.float32
        )
        self.prefill_layers: int = 0
        # The share of the recent prompt steps that used each expert, before the correction
        # for how few steps a layer has seen (``prompt_shares``).
        self._prompt_use = np.zeros(
            (self.layer_slot_count.size, meta_template.num_experts), dtype=np.float32
        )
        self._prompt_steps = np.zeros(self.layer_slot_count.size, dtype=np.int64)
        self._prompt_held: dict[int, np.ndarray] = {}  # by layer: PROMPT_HELD_SHARE
        # A step of prompts (``start_prompt``): the chance that a layer's expert is needed again,
        # and how many routes of a prompt's row name it, over the recent ones. Before a layer
        # has seen any, as if each row named 8 at random.
        self._prompt_step: object = None
        self._prompt_ends: list[np.ndarray] = []  # where each request's rows end
        self._need_per_use = NEED_PER_USE
        self._prompt_need = np.zeros_like(self._prompt_use)
        self._prompt_rate = np.full_like(self._prompt_use, 8 / meta_template.num_experts)
        self._plan_request: str | None = None
        self._plan_decode_steps: int = -1
        self._next_view: int = 0
        self._ahead_view: int = -1
        self.whole_layers: int = 0  # how many of the first layers run every row of a prompt
        self.ahead_reads: int = 0
        self._free_slots: list[int] = list(range(self.mapped_slots - 1, -1, -1))
        self.bg_inflight_map: dict[tuple[int, int], int] = {}
        self.bg_slot_to_key: dict[int, tuple[int, int]] = {}
        self._bg_prev_owner: dict[int, tuple[int, int, float, int]] = {}
        self.bg_demand_set: set[tuple[int, int]] = set()
        _prior_la = np.array(
            [0.96, 0.90, 0.80, 0.68, 0.55, 0.40, 0.30, 0.22], dtype=np.float64
        )
        self._la_col_tot = np.full((4, 8), 32.0, dtype=np.float64)
        self._la_col_hits = 32.0 * np.broadcast_to(_prior_la, (4, 8)).copy()
        self._guess = None  # how likely a guess is needed: see _guess.h
        self._la_turnover_steps: int = max(16, int(S // 64))
        self.call_counter: int = 1
        self._decay_counter: int = 0
        self._w2_pending: bool = False
        self._prefill_demand_depth: int = 0
        self._y_all_decode_buf: torch.Tensor | None = None
        self.lookahead_cap: int = max(1, int(lookahead_cap))
        self.lru_window_frac: float = float(lru_window_frac)
        self.max_score: float = 32.0
        self.has_nowait_views: bool = False
        self._pending_nowait_live_rows: int = 0
        self._n_target_views: int = 0
        self.fast_host_route: bool = True
        self.priority_io: bool = True
        self._log_timing_steps: int = 256
        self.decode_steps: int = 0
        self.host_sync_ns: int = 0
        self.host_route_evict_ns: int = 0
        self.host_to_launch_ns: int = 0  # part of it: until a layer's first experts start
        self._last_timing_snap: dict[str, int] | None = None
        self._deferred_nowait_queue: collections.deque[tuple[int, int]] = (
            collections.deque()
        )
        self._deferred_nowait_set: set[tuple[int, int]] = set()
        self._topk_stage_i32_host: torch.Tensor | None = None
        self._topk_stage_i32_gpu: torch.Tensor | None = None
        self._topk_stage_i64_host: torch.Tensor | None = None
        self._topk_stage_i64_gpu: torch.Tensor | None = None
        self.defer_allocation: bool = bool(defer_allocation) and not bool(
            allocate_on_init
        )
        self._on_allocated_callbacks: list[Callable[[], None]] = []
        if allocate_on_init:
            self._ensure_allocated()

    def add_on_allocated_callback(self, cb: Callable[[], None]) -> None:
        if self._allocated:
            cb()
        else:
            self._on_allocated_callbacks.append(cb)

    def finalize_allocation(self) -> None:
        """Allocate the deferred slots and staging, bind waiting layer
        parameters, register pack files with ``io_uring``, and start reading each
        registered view's initial hotlist experts (``_start_first_fill``)."""
        self.defer_allocation = False
        if not self._allocated:
            self.starting = True
            if self.device.type == "cuda" and torch.cuda.is_available():
                import gc

                gc.collect()
                torch.cuda.empty_cache()
            self._ensure_allocated()
        for v in self.views:
            if v.meta.narrow_codes and v.w13_exc_ptr is None and v.pack_path.exists():
                v._ensure_csr_loaded()
        if self._on_allocated_callbacks:
            cbs = list(self._on_allocated_callbacks)
            self._on_allocated_callbacks.clear()
            for cb in cbs:
                cb()
        waiting: list[tuple[PooledLayerSlotView, set[int], list[int]]] = []
        for v in self.views:
            if v._deferred_open_file and v.pack_path.exists():
                v._deferred_open_file = False
                v._ensure_file_registered()
            if v._deferred_preload_experts:
                init_exps = v._deferred_preload_experts
                v._deferred_preload_experts = None
                v._ensure_file_registered()
                waiting.append((v, v.resident_experts(), init_exps))
                v.reserve_initial_slots(init_exps)
        # Go by the slots as they are once every layer has its own: a later layer may have
        # taken one from an earlier layer. Each layer's most used experts come first, so
        # that a fill cut short leaves every layer with its best ones.
        reads = []
        for v, before, init_exps in waiting:
            left = dict(v.expert_slot_pairs(before))
            ranked = [e for e in dict.fromkeys(int(e) for e in init_exps) if e in left]
            reads += [(rank, v.view_id, e, left[e]) for rank, e in enumerate(ranked)]
        self._start_first_fill([read[1:] for read in sorted(reads)], FIRST_FILL_BATCH)

    def _start_first_fill(self, reads: list[tuple[int, int, int]], batch: int) -> None:
        """Read ``(layer, expert, slot)`` in this order, in a thread of its own, ``batch``
        experts at a time.

        The slots belong to their experts already, but no step may use the slots until
        ``pause_first_fill`` has ended the thread and taken the experts it had not read out
        of theirs. The thread opens a reader of its own, because a ring takes reads only
        from the thread that made it. Both readers use the same staging, so whatever reads
        experts or uses the staging pauses the fill first.
        """
        if not reads:
            return
        self._first_fill_reads = reads
        self._first_fill_done = 0
        self._first_fill_stop.clear()
        self._first_fill = threading.Thread(
            target=self._run_first_fill, args=(batch,), name="expert-first-fill", daemon=True
        )
        self._first_fill.start()

    def _run_first_fill(self, size: int) -> None:
        reads, start = self._first_fill_reads, time.perf_counter()
        try:
            if self.device.type == "cuda":
                torch.cuda.set_device(
                    0 if self.device.index is None else self.device.index
                )  # of this thread
            reader = self._open_reader()
            try:
                files = {
                    vid: int(
                        self._mod.register_pool_file(
                            reader, str(self.views[vid].pack_path), self.views[vid].num_experts
                        )
                    )
                    for vid in sorted({vid for vid, _, _ in reads})
                }
                for first in range(0, len(reads), size):
                    if self._first_fill_stop.is_set():
                        break
                    batch = sorted(reads[first : first + size])
                    self._read_experts(reader, [(files[vid], e, slot) for vid, e, slot in batch])
                    self._first_fill_done = first + len(batch)
                    for vid, _, _ in batch:
                        self.views[vid].slots_filled_from_disk += 1
            finally:
                self._mod.close_reader(reader)  # waits for the copies
        except BaseException as error:  # noqa: BLE001 - raised by pause_first_fill
            self._first_fill_error = error
            return
        logger.info(
            "Read %d of %d experts in %.1f s %s",
            self._first_fill_done, len(reads), time.perf_counter() - start,
            "while nothing ran" if self._idle_filling else "beside the start",
        )

    def pause_first_fill(self) -> None:
        """End the fill, and free the slots of the experts it had not read.

        Called by everything that uses the slots or the staging. A step then reads the
        experts it needs, which may be others, into the free slots.
        """
        first_fill = getattr(self, "_first_fill", None)
        if first_fill is not None:
            self._first_fill_stop.set()
            first_fill.join()
            self._first_fill = None
            for vid, expert, slot in self._first_fill_reads[self._first_fill_done :]:
                self._clear_owner(slot)
                self.slot_score[slot] = 0.0
                if slot < self.mapped_slots:
                    self._free_slots.append(slot)
                if not self._idle_filling:
                    self._first_fill_rest.append((vid, expert))
            self._first_fill_reads = []
            if self._idle_filling:
                self._idle_filling = False
                self.idle_reads += self._first_fill_done
                if self._first_fill_error is not None:
                    # Nobody asked for these experts, and the slots of the failed batch are
                    # empty again: a step reads what it needs itself, and reports the drive.
                    logger.warning(
                        "No more experts are read while nothing runs: %r", self._first_fill_error
                    )
                    self._first_fill_error = None
                    self._idle_reads_failed = True
        first_fill_error = getattr(self, "_first_fill_error", None)
        if first_fill_error is not None:
            raise RuntimeError("reading the first experts failed") from first_fill_error

    def resume_first_fill(self) -> None:
        """Go on with a fill that the start's own steps paused, now that the start is over.

        The first request ends it for good: its experts are the better guess from then on.
        """
        if self.starting:
            self.starting = False
            self._processes_grow_to = _processes_memory() + PROCESSES_GROW
        first_fill = getattr(self, "_first_fill", None)
        if first_fill is not None and first_fill.is_alive():
            return  # nothing paused it
        self.pause_first_fill()
        rest = [
            (vid, expert)
            for vid, expert in self._first_fill_rest
            if self.views[vid].expert_to_slot_np[expert] < 0
        ][: len(self._free_slots)]
        self._first_fill_rest = []
        by_layer: dict[int, list[int]] = {}
        for vid, expert in rest:
            by_layer.setdefault(vid, []).append(expert)
        for vid, experts in by_layer.items():
            self.allocate_slots(
                vid,
                experts,
                is_prefill=False,
                probationary=False,
                init_preload=True,
                tick=self.step_tick(is_prefill=True),
            )
        self._start_first_fill(
            [(vid, e, int(self.views[vid].expert_to_slot_np[e])) for vid, e in rest],
            FIRST_FILL_BATCH,
        )

    @contextlib.contextmanager
    def step(self):
        """Around everything that runs the model: ends the reads of an idle time, and keeps
        new ones from starting."""
        with self._fill_lock:
            self._steps_running += 1
            if self._idle_filling:
                self.pause_first_fill()
        began = time.monotonic()
        try:
            yield
        finally:
            with self._fill_lock:
                self._steps_running -= 1
                self._last_step = time.monotonic()
                if self._step_is_small:
                    self._small_step_seconds = self._last_step - began

    def count_prompt_experts(self, view_id: int, ids: np.ndarray) -> None:
        """Count the experts that a prompt step's routes (``ids``) name in the layer."""
        row = self._prompt_use[view_id]
        used = np.zeros(row.size, dtype=np.float32)
        used[ids[ids >= 0]] = 1.0
        row += (used - row) / IDLE_PROMPT_STEPS
        self._prompt_steps[view_id] += 1
        if self.pair_gain is not None:
            shares = self.prompt_shares(view_id, least=2)
            self._prompt_held[view_id] = np.flatnonzero(shares >= PROMPT_HELD_SHARE)

    def prompt_shares(self, view_id: int, least: int = IDLE_PROMPT_STEPS // 2) -> np.ndarray:
        """The share of the recent prompt steps that used each expert of the layer. All zero
        until there were ``least`` steps."""
        row, steps = self._prompt_use[view_id], int(self._prompt_steps[view_id])
        if steps < least:
            return np.zeros_like(row)
        return row / (1.0 - (1.0 - 1.0 / IDLE_PROMPT_STEPS) ** steps)

    def read_while_idle(self) -> None:
        """From now on, read the experts that most prompts use whenever no step has run for
        a while, and see that enough memory stays available.

        A new chat's prompt needs them first, and the last answers have pushed them out.
        """
        if self._idle_thread is None and self._reader is not None:
            self._last_step = time.monotonic()
            self._idle_thread = threading.Thread(
                target=self._watch_idle, name="expert-idle-reads", daemon=True
            )
            self._idle_thread.start()

    def _watch_idle(self) -> None:
        try:
            self._work_in_idle_times()
        except Exception:
            # The engine goes on without: a step reads what it needs itself.
            logger.exception("Nothing more is done while no step runs: the thread has ended")

    def _work_in_idle_times(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.set_device(0 if self.device.index is None else self.device.index)
        returned_after = 0.0  # the last step before the idle time in which slots got memory
        filled_after = 0.0  # and before the one that has had its reads
        more = False
        # Between two parts the lock is free, and a request waits for one part at most.
        while not self._idle_stop.wait(0.002 if more else IDLE_SECONDS / 4):
            more = False
            with self._fill_lock:
                last = self._last_step
                if (
                    self._steps_running == 0
                    and self.memory_slots > 0
                    and time.monotonic() - last >= IDLE_SECONDS / 4
                ):
                    self._watch_cache()  # other processes take memory at any time
                    if last != returned_after:
                        more = self._return_memory_while_idle()
                        if more:
                            continue
                        returned_after = last
                if (
                    self._steps_running == 0
                    and not self._idle_reads_failed
                    and self._first_fill is None
                    and last != filled_after
                    and time.monotonic() - last >= IDLE_SECONDS
                ):
                    filled_after = last
                    try:
                        reads = self._plan_idle_reads()
                    except Exception:
                        logger.exception("No more experts are read while nothing runs")
                        self._idle_reads_failed = True
                        continue
                    if reads:
                        self._idle_filling = True
                        self._start_first_fill(reads, IDLE_BATCH)

    def _return_memory_while_idle(self) -> bool:
        """What the slots lent to the last prompt or to its images comes back before the reads,
        which fill them: one part. Is there another? Between two steps of a prompt the buffers
        can hold rows for the next one: then it stays."""
        self._finish_part()
        if self.starting or self._prompt_open or not 0 < self.mapped_slots < self.total_slots:
            return False
        if not self._parts_back:
            if self._small_steps == 0:
                prompt_memory.trim()
            self._small_steps = MEMORY_BACK_STEPS
            self._take_memory_back(self.total_slots)
        self._start_part(beside=False)
        self._finish_part()
        return bool(self._parts_back)

    def _plan_idle_reads(self) -> list[tuple[int, int, int]]:
        """Give slots to the experts that most prompts use and that have none.

        Returns ``(layer, expert, slot)``, the most used first. The slots come from the
        experts that decode misses least, but never from one that prompts use often.
        """
        reader = self._mod.stats(self._reader)
        if self.bg_inflight_map or any(
            int(reader[key]) for key in ("pending_w13", "pending_w2", "pending_bg", "bg_queue_active")
        ):
            return []  # both readers would use the same staging
        wanted: list[tuple[float, int, int]] = []
        kept = np.zeros(self.total_slots, dtype=bool)
        for view in self.views:
            if view.nowait_decode:
                continue
            vid = view.view_id
            shares = self.prompt_shares(vid)[: view.num_experts]
            slots = view.expert_to_slot_np[: view.num_experts]
            kept[slots[(slots >= 0) & (shares >= IDLE_KEEP_SHARE)]] = True
            cold = np.flatnonzero((slots < 0) & (shares >= IDLE_READ_SHARE))
            cold = cold[np.argsort(-shares[cold], kind="stable")][:IDLE_PER_LAYER]
            wanted += [(-float(shares[e]), vid, int(e)) for e in cold]
        if not wanted:
            return []
        torch.cuda.synchronize(self.device)  # the last step's kernels may still read slots
        by_layer: dict[int, list[int]] = {}
        for _, vid, expert in wanted:
            by_layer.setdefault(vid, []).append(expert)
        for vid, experts in by_layer.items():
            _, slots = self.allocate_slots(
                vid,
                experts,
                protected_slots=np.flatnonzero(kept),
                is_prefill=False,
                probationary=False,
                init_preload=True,
                stream_synced=True,
                tick=self.call_counter,
            )
            self.slot_last_call[slots] = self.call_counter  # not the next prompt's first victims
            kept[slots] = True
        slot_of = {vid: self.views[vid].expert_to_slot_np for vid in by_layer}
        return [
            (vid, expert, int(slot_of[vid][expert]))
            for _, vid, expert in sorted(wanted)
            if slot_of[vid][expert] >= 0
        ]

    def _read_experts(self, reader: Any, reads: list[tuple[int, int, int]]) -> None:
        """Read ``(file, expert, slot)`` and wait until the slots have them."""
        for start in range(0, len(reads), 128):
            sub = np.asarray(reads[start : start + 128], dtype=np.int32)
            self._mod.submit_pool_reads(
                reader, sub[:, 0].tobytes(), sub[:, 1].tobytes(), sub[:, 2].tobytes(), False
            )
            self._mod.wait_role(reader, self._mod.ROLE_ALL, self._consumer_stream())

    def estimated_allocation_bytes(self) -> int:
        """Return the slot and staging bytes ``_ensure_allocated`` will claim."""
        S = self.total_slots
        m = self.meta
        slot_bytes = (
            m.w13_tiles_slot_bytes
            + m.w13_codes_slot_bytes
            + (m.w13_tails_slot_bytes if m.tail_13 > 0 else 0)
            + m.w13_base_slot_bytes
            + m.w2_tiles_slot_bytes
            + m.w2_codes_slot_bytes
            + (m.w2_tails_slot_bytes if m.tail_2 > 0 else 0)
            + m.w2_base_slot_bytes
        )
        meta_stride = m.w13_meta_aligned_bytes + m.w2_meta_aligned_bytes
        meta_slots = max(1, min(S, self._requested_meta_staging_slots))
        meta_bytes = _align_up(max(PAGE_BYTES, meta_slots * meta_stride), PAGE_BYTES)
        tile_staging_bytes = self._staging_pieces() * STAGING_PIECE_BYTES
        return int(self.mapped_slots * slot_bytes + meta_bytes + tile_staging_bytes)

    def _staging_pieces(self) -> int:
        """Pieces of tile staging: enough for every slot at once in a small pool."""
        per_slot = sum(
            -(-nbytes // STAGING_PIECE_BYTES)
            for nbytes in (self.meta.w13_tiles_slot_bytes, self.meta.w2_tiles_slot_bytes)
        )
        return min(MAX_STAGING_PIECES, max(1, self.total_slots * per_slot))

    def _ensure_allocated(self) -> None:
        if self._allocated:
            return
        with contextlib.suppress(Exception):
            from spark_ds41.direct_io.direct_loader import release_held_buddy_sponges

            release_held_buddy_sponges(self.device)
        S = self.total_slots
        block_K = 128
        m = self.meta
        # Each role's slots in the order of its pack record.
        self._slot_writes: dict[str, list[torch.Tensor]] = {"w13": [], "w2": []}

        def slots(role: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if self.memory_slots > 0:
                nbytes = math.prod(shape) * dtype.itemsize
                array = _MappedDeviceArray(
                    nbytes,
                    [
                        nbytes // S * (S - away)
                        for away in (*self._memory_slots_by_mark, self._memory_slots_before_long)
                    ],
                    self.device.index or 0,
                )
                self._mapped_arrays.append(array)
                raw = torch.as_tensor(array, device=self.device)
                held = raw.view(dtype).view(shape)
            else:
                held = alloc_device_aligned(shape, dtype, device=self.device)
            self._slot_writes[role].append(held)
            return held

        self.w13_tiles = slots(
            "w13",
            (S * m.n_blocks_13 * m.k_full_13, m.block_N, block_K // 2),
            torch.int8,
        )
        self.w13_codes = slots(
            "w13",
            (
                S * m.n_blocks_13 * m.k_blocks_13,
                m.block_N // 2 if m.narrow_codes else m.block_N,
            ),
            torch.uint8 if m.narrow_codes else torch.uint16,
        )
        if m.tail_13 > 0:
            self.w13_tails = slots(
                "w13",
                (S * m.n_blocks_13, m.block_N, m.tail_13 // 2),
                torch.uint8,
            )
        else:
            self.w13_tails = None
        self.w13_base = slots(
            "w13",
            (S, 2 * m.intermediate),
            torch.uint8,
        )

        self.w2_tiles = slots(
            "w2",
            (S * m.n_blocks_2 * m.k_full_2, m.block_N, block_K // 2),
            torch.int8,
        )
        self.w2_codes = slots(
            "w2",
            (
                S * m.n_blocks_2 * m.k_blocks_2,
                m.block_N // 2 if m.narrow_codes else m.block_N,
            ),
            torch.uint8 if m.narrow_codes else torch.uint16,
        )
        if m.tail_2 > 0:
            self.w2_tails = slots(
                "w2",
                (S * m.n_blocks_2, m.block_N, m.tail_2 // 2),
                torch.uint8,
            )
        else:
            self.w2_tails = None
        self.w2_base = slots(
            "w2",
            (S, m.hidden),
            torch.uint8,
        )

        meta_stride = m.w13_meta_aligned_bytes + m.w2_meta_aligned_bytes
        meta_slots = max(1, min(S, self._requested_meta_staging_slots))
        meta_bytes = _align_up(max(PAGE_BYTES, meta_slots * meta_stride), PAGE_BYTES)
        self._meta_staging_slots = meta_slots
        self._meta_staging_host, _ = alloc_pinned_aligned(
            (meta_bytes,), torch.uint8, device=self.device
        )
        self._tile_staging_host, _ = alloc_pinned_aligned(
            (self._staging_pieces() * STAGING_PIECE_BYTES,), torch.uint8, device=self.device
        )
        self._copy_stream = torch.cuda.Stream(self.device)
        self._slot_ready_t = torch.ones((S,), dtype=torch.uint8)
        self.slot_ready_np = self._slot_ready_t.numpy()
        self.slot_ready_np[self.mapped_slots :] = 0  # never a victim

        self._arange_routes_gpu = torch.arange(
            8192 * 8, dtype=torch.int32, device=self.device
        )
        self._y_all_decode_buf = torch.empty(
            (64 * 16, m.hidden), dtype=torch.bfloat16, device=self.device
        )
        self._topk_stage_i32_host, self._topk_stage_i32_gpu = alloc_pinned_aligned(
            (64 * 16,), torch.int32, device=self.device
        )
        self._topk_stage_i64_host, self._topk_stage_i64_gpu = alloc_pinned_aligned(
            (64 * 16,), torch.int64, device=self.device
        )
        if _HAS_TILELANG_OFFLOAD and self.device.type == "cuda":
            from spark_ds41.tilelang import prepare as _tl_prepare

            if not _tl_prepare.is_frozen():
                self._y_all_decode_buf[:1].zero_()
                _tilelang_offload.copy_valid_routes(
                    self._y_all_decode_buf[:1],
                    self._arange_routes_gpu[:1],
                    self._y_all_decode_buf[:1],
                    m.hidden,
                )

        self._mod = _native.load()
        self._reader = self._open_reader()
        self._allocated = True

    def _open_reader(self) -> Any:
        """A reader into the slots, for the calling thread."""
        m = self.meta
        return self._mod.open_pool_reader(
            self.total_slots,
            self.w13_tiles.data_ptr(),
            m.w13_tiles_slot_bytes,
            self.w13_codes.data_ptr(),
            m.w13_codes_slot_bytes,
            self.w13_tails.data_ptr() if self.w13_tails is not None else 0,
            m.w13_tails_slot_bytes,
            self.w13_base.data_ptr(),
            m.w13_base_slot_bytes,
            m.w13_meta_aligned_bytes,
            self.w2_tiles.data_ptr(),
            m.w2_tiles_slot_bytes,
            self.w2_codes.data_ptr(),
            m.w2_codes_slot_bytes,
            self.w2_tails.data_ptr() if self.w2_tails is not None else 0,
            m.w2_tails_slot_bytes,
            self.w2_base.data_ptr(),
            m.w2_base_slot_bytes,
            m.w2_meta_aligned_bytes,
            self._meta_staging_host.data_ptr(),
            self._slot_ready_t.data_ptr(),
            self._meta_staging_slots,
            self._tile_staging_host.data_ptr(),
            self._staging_pieces(),
            int(self._copy_stream.cuda_stream),
        )

    @property
    def weights(self) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
        return (
            (
                self.w13_tiles,
                self.w13_tails,
                self.w13_codes,
                None,
                None,
                self.w13_base,
            ),
            (
                self.w2_tiles,
                self.w2_tails,
                self.w2_codes,
                None,
                None,
                self.w2_base,
            ),
        )

    def arange_routes(self, count: int) -> torch.Tensor:
        if count > self._arange_routes_gpu.numel():
            self._arange_routes_gpu = torch.arange(
                max(count, self._arange_routes_gpu.numel() * 2),
                dtype=torch.int32,
                device=self.device,
            )
        return self._arange_routes_gpu[:count]

    def _grow_layer_arrays(self, needed_views: int) -> None:
        if needed_views <= self.layer_slot_count.size:
            return
        new_cap = max(needed_views, self.layer_slot_count.size * 2)
        for attr, dt in (
            ("layer_slot_count", np.int32),
            ("layer_min_floor", np.int32),
            ("_nowait_view_mask", np.bool_),
        ):
            old = getattr(self, attr)
            arr = np.zeros(new_cap, dtype=dt)
            arr[: old.size] = old
            setattr(self, attr, arr)
        if self.pair_gain is not None:
            gain = np.ones((new_cap, self.pair_gain.shape[1]), dtype=np.float32)
            gain[: self.pair_gain.shape[0]] = self.pair_gain
            self.pair_gain = gain
        use = np.zeros((new_cap, self.prefill_use.shape[1]), dtype=np.float32)
        use[: self.prefill_use.shape[0]] = self.prefill_use
        self.prefill_use = use
        for attr in ("_prompt_use", "_prompt_steps", "_prompt_need", "_prompt_rate"):
            old = getattr(self, attr)
            arr = np.zeros((new_cap, *old.shape[1:]), dtype=old.dtype)
            arr[: old.shape[0]] = old
            setattr(self, attr, arr)

    def _clear_owner(self, slot: int) -> None:
        old_vid = int(self.slot_owner_layer[slot])
        old_exp = int(self.slot_owner_expert[slot])
        if old_vid >= 0:
            self.layer_slot_count[old_vid] = max(
                0, int(self.layer_slot_count[old_vid]) - 1
            )
            if old_exp >= 0:
                self.views[old_vid].expert_to_slot_np[old_exp] = -1
        self.slot_owner_layer[slot] = -1
        self.slot_owner_expert[slot] = -1

    def _set_owner(self, slot: int, vid: int, exp: int) -> None:
        self._clear_owner(slot)
        if vid >= 0 and exp >= 0:
            self.slot_owner_layer[slot] = vid
            self.slot_owner_expert[slot] = exp
            self.layer_slot_count[vid] += 1
            self.views[vid].expert_to_slot_np[exp] = slot

    def register_layer(
        self,
        *,
        meta: ExpertPackMeta,
        pack_path: Path,
        nowait_decode: bool = False,
        open_file_now: bool = True,
        disk_ready_event: threading.Event | None = None,
    ) -> PooledLayerSlotView:
        if not self.defer_allocation:
            self._ensure_allocated()
        vid = len(self.views)
        self._grow_layer_arrays(vid + 1)
        self._nowait_view_mask[vid] = bool(nowait_decode)
        if nowait_decode:
            self.has_nowait_views = True
        else:
            self._n_target_views += 1
        view = PooledLayerSlotView(
            pool=self,
            view_id=vid,
            meta=meta,
            pack_path=pack_path,
            nowait_decode=nowait_decode,
            disk_ready_event=disk_ready_event,
        )
        self.views.append(view)
        # Recompute default target min floors so small unit-test pools scale cleanly.
        n_views = len(self.views)
        default_target_floor = min(48, max(1, self.total_slots // max(2, 2 * n_views)))
        for v in self.views:
            if not v.nowait_decode and v._explicit_min_floor is None:
                self.layer_min_floor[v.view_id] = default_target_floor
        if open_file_now:
            if self._allocated and pack_path.exists():
                view._ensure_file_registered()
            else:
                view._deferred_open_file = True
        return view

    def step_tick(
        self, *, is_prefill: bool = False, is_nowait: bool = False
    ) -> int:
        self.call_counter += 1
        if not is_prefill and not is_nowait:
            self._decay_counter += 1
            n_target = (
                self._n_target_views
                if self._n_target_views > 0
                else max(1, sum(1 for v in self.views if not v.nowait_decode))
            )
            if self._decay_counter >= n_target:
                self._decay_counter = 0
                self.decode_steps += 1
                if (self.decode_steps % self._la_turnover_steps) == 0:
                    # Decay empirical lookahead table every pool turnover so
                    # precision tracks current + previous turnover (Item 25.2).
                    self._la_col_tot = np.maximum(8.0, self._la_col_tot * 0.5)
                    self._la_col_hits = np.minimum(
                        self._la_col_tot, np.maximum(0.5, self._la_col_hits * 0.5)
                    )
                if self._decay < 1.0:
                    for v in self.views:
                        if not v.nowait_decode:
                            np.maximum(
                                v.expert_scores * self._decay,
                                v.hotlist_prior,
                                out=v.expert_scores,
                            )
                            res_exps = np.flatnonzero(v.expert_to_slot_np >= 0)
                            if res_exps.size > 0:
                                res_slots = v.expert_to_slot_np[res_exps]
                                mask_unprob = ~self.slot_probationary[res_slots]
                                if np.any(mask_unprob):
                                    s_upd = res_slots[mask_unprob]
                                    e_upd = res_exps[mask_unprob]
                                    self.slot_score[s_upd] = v.expert_scores[e_upd]
                if (
                    self._log_timing_steps > 0
                    and (self.decode_steps % self._log_timing_steps) == 0
                ):
                    self._maybe_log_timing_step()
        return self.call_counter

    def timing_summary(self) -> dict[str, int | float]:
        rstats = (
            dict(self._mod.stats(self._reader))
            if self._reader is not None and self._mod is not None
            else {}
        )
        hits = sum(int(v.hits) for v in self.views if not v.nowait_decode)
        misses = sum(int(v.misses) for v in self.views if not v.nowait_decode)
        la_hits = sum(int(v.lookahead_hits) for v in self.views if not v.nowait_decode)
        la_sub = sum(
            int(v.lookahead_submitted) for v in self.views if not v.nowait_decode
        )
        judged, needed, expected = (
            self._mod.guess_stats(self._guess) if self._guess is not None else (0, 0, 0.0)
        )
        return {
            "guess_judged": int(judged),
            "guess_needed": int(needed),
            "guess_expected": int(expected),
            "decode_steps": int(self.decode_steps),
            "host_sync_ns": int(self.host_sync_ns),
            "host_route_evict_ns": int(self.host_route_evict_ns),
            "host_to_launch_ns": int(self.host_to_launch_ns),
            "w13_wait_ns": int(rstats.get("w13_wait_ns", 0)),
            "w13_wait_bg_busy_ns": int(rstats.get("w13_wait_bg_busy_ns", 0)),
            "w13_wait_bg_idle_ns": int(rstats.get("w13_wait_bg_idle_ns", 0)),
            "w13_waits_bg_busy": int(rstats.get("w13_waits_bg_busy", 0)),
            "w13_waits_bg_idle": int(rstats.get("w13_waits_bg_idle", 0)),
            "w2_wait_ns": int(rstats.get("w2_wait_ns", 0)),
            "total_bytes_read": int(rstats.get("total_bytes_read", 0)),
            "bg_bytes_read": int(rstats.get("bg_bytes_read", 0)),
            "bg_promoted": int(rstats.get("bg_promoted", 0)),
            "bg_cancelled_unstarted": int(rstats.get("bg_cancelled_unstarted", 0)),
            "bg_aborted_partial": int(rstats.get("bg_aborted_partial", 0)),
            "hits": hits,
            "misses": misses,
            "lookahead_hits": la_hits,
            "lookahead_submitted": la_sub,
            "draft_hits": sum(int(v.hits) for v in self.views if v.nowait_decode),
            "draft_misses": sum(int(v.misses) for v in self.views if v.nowait_decode),
        }

    @staticmethod
    def _la_row_bucket(rows_count: int) -> int:
        if rows_count <= 1:
            return 0
        if rows_count <= 3:
            return 1
        if rows_count <= 8:
            return 2
        return 3

    def la_emp_prob(self, rows_count: int, col: int) -> float:
        b = self._la_row_bucket(rows_count)
        c = min(7, max(0, int(col)))
        return float(self._la_col_hits[b, c] / max(1.0, self._la_col_tot[b, c]))

    def record_la_outcomes(
        self,
        rows_count: int,
        pred_grid: np.ndarray,
        actual_experts: set[int],
        *,
        live_row_mask: int | None = None,
    ) -> None:
        b = self._la_row_bucket(rows_count)
        n_r, n_c = pred_grid.shape
        lim_c = min(8, int(n_c))
        for c in range(lim_c):
            for r_i in range(n_r):
                if (
                    live_row_mask is not None
                    and r_i < 128
                    and not ((live_row_mask >> r_i) & 1)
                ):
                    continue
                ei = int(pred_grid[r_i, c])
                if ei >= 0:
                    self._la_col_tot[b, c] += 1.0
                    if ei in actual_experts:
                        self._la_col_hits[b, c] += 1.0

    def guess_model(self):
        """The model of how likely a guessed expert is needed, one for all layers."""
        if self._guess is None:
            self._guess = self._mod.open_guess(len(self.views))
        return self._guess

    def scaled_lookahead_budget(
        self, live_rows: int, *, behind_demand: bool
    ) -> tuple[int, int]:
        """Scale per-layer lookahead submission cap and max bg inflight with
        ``live_rows`` across c=1..c=16 batches without regressing c=1 demand."""
        base = int(self.lookahead_cap)
        if base <= 0:
            return 0, 0
        rows = max(1, int(live_rows))
        if rows <= 4:
            cap = min(2, base) if behind_demand else min(3, base)
            max_inf = 4 if behind_demand else 6
        elif rows <= 12:
            cap = min(2, base) if behind_demand else min(4, max(base, 3))
            max_inf = 5 if behind_demand else 8
        elif rows <= 32:
            cap = min(3, max(base, 2)) if behind_demand else min(6, max(base * 2, 4))
            max_inf = 6 if behind_demand else 10
        else:
            cap = min(4, max(base, 3)) if behind_demand else min(8, max(base * 2, 6))
            max_inf = 8 if behind_demand else 12
        return cap, max_inf

    def record_runner_up_heat(
        self,
        view_id: int,
        runner_up_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        credit: float = 0.25,
    ) -> int:
        """Give a small decaying shadow heat credit to router runner-up experts
        (ranks K..2K-1) without loading them from disk or touching ``slot_last_call``."""
        if credit <= 0.0 or not (0 <= int(view_id) < len(self.views)):
            return 0
        v = self.views[int(view_id)]
        if isinstance(runner_up_ids, torch.Tensor):
            raw = runner_up_ids.detach().to("cpu").numpy().reshape(-1)
            uniq = np.unique(raw[(raw >= 0) & (raw < v.num_experts)])
            exps = uniq.tolist()
        elif isinstance(runner_up_ids, np.ndarray):
            raw = runner_up_ids.reshape(-1)
            uniq = np.unique(raw[(raw >= 0) & (raw < v.num_experts)])
            exps = uniq.tolist()
        else:
            seen: set[int] = set()
            exps = []
            for e in runner_up_ids:
                ei = int(e)
                if 0 <= ei < v.num_experts and ei not in seen:
                    seen.add(ei)
                    exps.append(ei)
        if not exps:
            return 0
        credited = 0
        max_sc = float(self.max_score)
        c_val = float(credit)
        for ei in exps:
            ns = min(max_sc, float(v.expert_scores[ei]) + c_val)
            v.expert_scores[ei] = ns
            slot = int(v.expert_to_slot_np[ei])
            if slot >= 0 and int(self.slot_owner_layer[slot]) == v.view_id:
                if ns > float(self.slot_score[slot]):
                    self.slot_score[slot] = ns
            credited += 1
        return credited

    def _maybe_log_timing_step(self) -> None:
        cur = self.timing_summary()
        prev = self._last_timing_snap
        self._last_timing_snap = {k: int(v) for k, v in cur.items()}
        if prev is None:
            ds = max(1, int(cur["decode_steps"]))
            d = {k: int(cur[k]) for k in cur}
        else:
            ds = max(1, int(cur["decode_steps"]) - int(prev["decode_steps"]))
            d = {k: int(cur[k]) - int(prev.get(k, 0)) for k in cur}
        tot_routes = max(1, d["hits"] + d["misses"])
        logger.info(
            "[expert_pool_timing] steps=%d (+%d) sync=%.2f ms/step "
            "host_route_evict=%.2f ms/step w13_wait=%.2f ms/step "
            "(bg_busy=%.2f [%d] bg_idle=%.2f [%d]) w2_wait=%.2f ms/step "
            "hit_rate=%.1f%% misses=%.2f/step la_hits=%.2f/%.2f/step "
            "draft_misses=%.2f/%.2f/step MiB=%.1f/step bg_MiB=%.1f/step prom=%d cancel=%d/%d "
            "guesses: %d experts, %d needed, %d expected; "
            "routes to first launch=%.2f ms/step",
            int(cur["decode_steps"]),
            ds,
            d["host_sync_ns"] / (ds * 1e6),
            d["host_route_evict_ns"] / (ds * 1e6),
            d["w13_wait_ns"] / (ds * 1e6),
            d["w13_wait_bg_busy_ns"] / (ds * 1e6),
            d["w13_waits_bg_busy"],
            d["w13_wait_bg_idle_ns"] / (ds * 1e6),
            d["w13_waits_bg_idle"],
            d["w2_wait_ns"] / (ds * 1e6),
            100.0 * d["hits"] / tot_routes,
            d["misses"] / ds,
            d["lookahead_hits"] / ds,
            d["lookahead_submitted"] / ds,
            d["draft_misses"] / ds,
            (d["draft_hits"] + d["draft_misses"]) / ds,
            d["total_bytes_read"] / (ds * 1048576.0),
            d["bg_bytes_read"] / (ds * 1048576.0),
            d["bg_promoted"],
            d["bg_cancelled_unstarted"],
            d["bg_aborted_partial"],
            d["guess_judged"],
            d["guess_needed"],
            d["guess_expected"],
            d["host_to_launch_ns"] / (ds * 1e6),
        )

    def enqueue_deferred_nowait(
        self, view_id: int, experts: Sequence[int], *, max_per_layer: int = 6
    ) -> int:
        v = self.views[view_id]
        queued = 0
        for e in experts:
            ei = int(e)
            if not (0 <= ei < v.num_experts):
                continue
            if int(v.expert_to_slot_np[ei]) >= 0:
                continue
            key = (view_id, ei)
            if key in self.bg_inflight_map or key in self._deferred_nowait_set:
                continue
            while len(self._deferred_nowait_queue) >= 32:
                old_key = self._deferred_nowait_queue.popleft()
                self._deferred_nowait_set.discard(old_key)
            self._deferred_nowait_queue.append(key)
            self._deferred_nowait_set.add(key)
            queued += 1
            if queued >= max_per_layer:
                break
        return queued

    def drain_deferred_nowait_if_idle(
        self,
        *,
        max_inflight: int = 2,
        protected_slots: set[int] | None = None,
        stream_synced: bool = True,
    ) -> int:
        if (
            self._reader is None
            or self._w2_pending
            or not self._deferred_nowait_queue
        ):
            return 0
        self.poll_completed_bg()
        budget = max_inflight - len(self.bg_inflight_map)
        if budget <= 0:
            return 0
        submitted = 0
        by_view: dict[int, list[int]] = {}
        while self._deferred_nowait_queue and sum(len(x) for x in by_view.values()) < budget:
            vid, ei = self._deferred_nowait_queue.popleft()
            self._deferred_nowait_set.discard((vid, ei))
            v = self.views[vid]
            if int(v.expert_to_slot_np[ei]) >= 0 or (vid, ei) in self.bg_inflight_map:
                continue
            by_view.setdefault(vid, []).append(ei)
        if (
            not stream_synced
            and by_view
            and not self._free_slots
            and torch.cuda.is_available()
        ):
            torch.cuda.current_stream(self.device).synchronize()
            stream_synced = True
        for vid, exps in by_view.items():
            rem_b = max_inflight - len(self.bg_inflight_map)
            if rem_b <= 0:
                for leftover in exps:
                    k = (vid, leftover)
                    if k not in self._deferred_nowait_set:
                        self._deferred_nowait_queue.appendleft(k)
                        self._deferred_nowait_set.add(k)
                continue
            n_sub = self.views[vid].prefetch_async(
                exps[:rem_b],
                max_prefetch=rem_b,
                protected_slots=protected_slots,
                allow_behind_demand=True,
                max_bg_inflight=max_inflight,
                stream_synced=stream_synced,
                demand_nowait=True,
            )
            submitted += n_sub
        return submitted

    def notify_nowait_graph_replay(self, live_rows: int) -> None:
        if live_rows > 0 and self.has_nowait_views:
            self._pending_nowait_live_rows = int(live_rows)

    def drain_captured_nowait_views(
        self, *, stream_synced: bool, tick: int
    ) -> int:
        live_rows = self._pending_nowait_live_rows
        if live_rows <= 0:
            return 0
        self._pending_nowait_live_rows = 0
        self.poll_completed_bg()
        submitted = 0
        for v in self.views:
            if not v.nowait_decode or v._captured_topk <= 0 or v._captured_topk_np is None:
                continue
            n_el = min(v._captured_topk_np.size, live_rows * v._captured_topk)
            if n_el <= 0:
                continue
            flat = v._captured_topk_np[:n_el]
            valid = flat[(flat >= 0) & (flat < v.num_experts)]
            if valid.size == 0:
                continue
            uniq_d = np.unique(valid)
            slots_d = v.expert_to_slot_np[uniq_d]
            hit_mask = slots_d >= 0
            hit_exps = uniq_d[hit_mask]
            miss_exps = uniq_d[~hit_mask]
            if hit_exps.size > 0:
                hit_slots = slots_d[hit_mask]
                for s in hit_slots:
                    if self.slot_probationary[s]:
                        self.slot_probationary[s] = False
                self.touch_hits(
                    v.view_id,
                    hit_exps.astype(np.intp),
                    hit_slots.astype(np.intp),
                    is_prefill=False,
                    tick=tick,
                )
                v.hits += int(hit_exps.size)
            if miss_exps.size > 0:
                v.misses += int(miss_exps.size)
                if self.priority_io:
                    self.enqueue_deferred_nowait(
                        v.view_id, miss_exps.tolist(), max_per_layer=6
                    )
                else:
                    submitted += v.prefetch_async(
                        miss_exps.tolist(),
                        max_prefetch=6,
                        allow_behind_demand=True,
                        max_bg_inflight=18,
                        stream_synced=stream_synced,
                        demand_nowait=True,
                    )
        return submitted

    def _land_ready_bg_slots(self) -> int:
        if not self.bg_inflight_map:
            return 0
        landed = 0
        for key in list(self.bg_inflight_map):
            slot = self.bg_inflight_map[key]
            if self.slot_ready_np[slot] != 0:
                # The draft graph reads a mapped host table. A copy fence
                # enqueued after replay cannot protect that replay from a
                # new host entry. Drain the draft slots at the existing
                # synchronized route boundary, before the next proposal.
                if self._pending_nowait_live_rows and self.views[key[0]].nowait_decode:
                    continue
                del self.bg_inflight_map[key]
                self.bg_slot_to_key.pop(slot, None)
                self._bg_prev_owner.pop(slot, None)
                was_demand = key in self.bg_demand_set
                if was_demand:
                    self.bg_demand_set.discard(key)
                vid, exp = key
                self._set_owner(slot, vid, exp)
                if was_demand:
                    self.slot_probationary[slot] = False
                    self.slot_last_call[slot] = self.call_counter
                    self.slot_alloc_tick[slot] = self.call_counter
                    v = self.views[vid]
                    v.expert_scores[exp] = min(
                        self.max_score, float(v.expert_scores[exp]) + 1.0
                    )
                    self.slot_score[slot] = float(v.expert_scores[exp])
                landed += 1
        return landed

    def poll_completed_bg(self, *, send: bool = True) -> int:
        """Land the background reads that have arrived; with ``send``, start queued ones."""
        if self._reader is None:
            return 0
        self._mod.drain_ready_cqes(self._reader, self._consumer_stream(), send)
        return self._land_ready_bg_slots()

    def pump_dspark_window(
        self,
        *,
        low_bg_cap_bytes: int = 16 * 1024 * 1024,
        drain_deferred: bool = True,
        max_inflight: int = 6,
    ) -> int:
        """Reap completed background reads and pump queued DSpark promotions
        during the 6-10 ms DSpark draft window when target demand I/O is idle."""
        if (
            not self.has_nowait_views
            or self._reader is None
            or self._mod is None
            or self._w2_pending
        ):
            return 0
        landed = self.poll_completed_bg()
        if drain_deferred and self._deferred_nowait_queue:
            self.drain_deferred_nowait_if_idle(
                max_inflight=max_inflight,
                protected_slots=None,
                stream_synced=False,
            )
        if hasattr(self._mod, "pump_dspark_window"):
            self._mod.pump_dspark_window(
                self._reader, int(low_bg_cap_bytes), self._consumer_stream()
            )
            landed += self._land_ready_bg_slots()
        else:
            landed += self.poll_completed_bg()
        return landed

    def plan_prefill(
        self, request: str | None, layers: int, tokens_left: int, *, alone: bool
    ) -> None:
        """Tell the pool what a step of a prompt runs, before its forward.

        ``layers`` is how many of the first layers this chunk runs, and every chunk after it
        but the last, which runs them all; 0 for any other step. ``tokens_left`` is how much
        of the prompt follows the chunk. While a plan is on, the slots serve those layers
        alone: the others' experts are not needed before the last chunk. Taking their slots
        costs reads there, so a plan starts only if enough of the prompt follows and nobody
        decodes, and ends when somebody does.
        """
        quiet = alone or self._plan_decode_steps == self.decode_steps
        self._plan_decode_steps = self.decode_steps
        views = self._n_target_views
        going_on = self.prefill_layers > 0 and request == self._plan_request
        if quiet and 0 < layers < views and (
            going_on or tokens_left >= PLAN_MIN_TOKENS_LEFT
        ):
            self.prefill_layers, self._plan_request = int(layers), request
        else:
            self.prefill_layers, self._plan_request = 0, None

    def start_chunk(self, request: str, start: int) -> None:
        """Tell the pool whose rows a prompt step runs, and from which token of the prompt on."""
        if request != self._chunk_of[0]:
            self._chunk_of = request, start
        self.later_chunk = start > self._chunk_of[1]

    def count_prefill_use(self, view_id: int, routes: np.ndarray) -> None:
        """Count a chunk's routes (``routes``, how many name each expert) for the layer."""
        row = self.prefill_use[view_id]
        row *= 0.5
        used = routes[: row.size]
        row[: used.size] += 0.5 * used

    def start_prompt(
        self,
        step: object,
        rows: np.ndarray,
        later: int,
        later_rows: np.ndarray,
        *,
        answering: bool,
    ) -> None:
        """A step with a prompt's rows among its own starts. Each request runs ``rows``, and
        ``later_rows`` of them from layer ``later`` on. ``step`` names it: a step that paused
        between two layers goes on under the same name, and its layers so far have run.
        ``answering``: other requests are being answered meanwhile, in this step or between."""
        self.runs_prompt = True
        self._need_per_use = NEED_PER_USE_ANSWERING if answering else NEED_PER_USE
        self._prompt_ends = [np.cumsum(rows), np.cumsum(later_rows)]
        if step == self._prompt_step:
            return
        self._prompt_step = step
        layer_rows = np.full((len(self._prompt_need), 1), rows.sum(), dtype=np.float32)
        layer_rows[later:] = later_rows.sum()
        self._prompt_need[:] = 1.0 - np.exp(-self._prompt_rate * layer_rows)

    def count_prompt_rows(self, view_id: int, ids: np.ndarray, routes: np.ndarray) -> None:
        """Note what a layer of the step ran: ``ids``, [rows, top-k], -1 for no expert, and
        ``routes``, how many of them name each expert. The GPU waits meanwhile."""
        rows, width = len(ids), self._prompt_need.shape[1]
        if rows == 0:
            return
        uses = routes[:width]
        # Other rows than announced: whose they are is not known.
        ends = next((e for e in self._prompt_ends if e[-1] == rows), np.array([rows]))
        if ends.size == 1:
            share = uses / rows
        else:
            share, start = np.zeros(width), 0
            for end in ends.tolist():
                if end > start:
                    named = ids[start:end]
                    count = np.bincount(named[named >= 0], minlength=width)[:width]
                    # Each request alike: an answer's few rows count as much as a long prompt's.
                    share += count / ((end - start) * ends.size)
                start = end
        self._prompt_rate[view_id] += (uses / rows - self._prompt_rate[view_id]) / IDLE_PROMPT_STEPS
        few = 2 * self.total_slots < self._n_target_views * width
        ahead = ANSWER_ROWS_FEW_SLOTS if few else ANSWER_ROWS
        self._prompt_need[view_id] = 1.0 - np.exp(-ahead * share)

    def _prompt_order(self, cand: np.ndarray, layer: int) -> np.ndarray:
        """The order in which slots ``cand`` lose their experts while ``layer`` of a prompt step
        without a plan reads its own, lowest first.

        Free and probationary slots go first. An expert of a layer that is still to come costs a
        read if this step uses it, one of a layer that has run if the answer's first rows do,
        and either one if an answer that runs meanwhile uses it: the likeliest of these stay.
        The layer's own experts stay, as do the drafter's and those of a layer that has no more
        than its least number.
        """
        owner, expert = self.slot_owner_layer[cand], self.slot_owner_expert[cand]
        order = np.full(cand.size, 9.0)
        known = (owner >= 0) & (owner < self._n_target_views)
        own = owner[known]
        chance = self._prompt_need[own, expert[known]].astype(np.float64)
        need = 1.0 - (1.0 - chance) * np.exp(-self._need_per_use * self.slot_score[cand[known]])
        need += 5.0 * ((own == layer) & (chance > 0))
        need += 3.0 * (self.layer_slot_count[own] <= self.layer_min_floor[own])
        order[known] = need
        order[self.slot_probationary[cand]] = -4.0
        order[owner < 0] = -5.0
        return order

    def _next_use_victims(
        self, count: int, protected: Iterable[int], layer: int = 0
    ) -> list[int] | None:
        """The ``count`` slots whose experts a prompt misses least while ``layer`` runs: by
        ``_prompt_order`` or, with a plan, as follows.

        Free and probationary slots go first, then the experts of layers the plan does not
        run, the least used in decode first, then the experts least likely to be used by the
        next chunk. Experts that it almost surely uses are alike. Of those the layers that have
        run and hold more than their share give theirs first, the fullest layer before the
        others: then every layer misses about as many, and the drive reads them while the layer
        before computes. After them go the experts whose layer comes last. The drafter's experts
        stay. None if the slots do not suffice.
        """
        ready = self.slot_ready_np != 0
        ready[np.fromiter(protected, dtype=np.intp)] = False
        cand = np.flatnonzero(ready)
        if cand.size < count:
            return None
        planned = self.prefill_layers > 0
        order = self._next_use_order(cand) if planned else self._prompt_order(cand, layer)
        if count < cand.size:
            cand = cand[np.argpartition(order, count - 1)[:count]]
        return cand.tolist()

    def _next_use_order(self, cand: np.ndarray) -> np.ndarray:
        """The order in which slots ``cand`` lose their experts, lowest first: see
        ``_next_use_victims``. Without a plan, the least used in decode first."""
        n = self.prefill_layers
        owner, expert = self.slot_owner_layer[cand], self.slot_owner_expert[cand]
        order = np.full(cand.size, 9.0)
        if n > 0:
            planned = (owner >= 0) & (owner < n)
            own, exp = owner[planned], expert[planned]
            chance = 1.0 - np.exp(-self.prefill_use[own, exp].astype(np.float64))
            first = ((own - self._next_view) % n) / (64.0 * n)
            level = self._fill_levels(own, chance)
            over = level * n > int(self.layer_slot_count[:n].sum())
            if self._next_view > 0:
                over &= own < self._next_view
            first[over] = 1.0 / 64.0 + level[over] / (128.0 * self.prefill_use.shape[1])
            order[planned] = np.floor(chance * 32.0) / 32.0 - first
        later = (owner >= n) & (owner < self._n_target_views)
        order[later] = -3.0 + self.slot_score[cand[later]] / (self.max_score + 1.0)
        order[self.slot_probationary[cand]] = -4.0
        order[owner < 0] = -5.0
        return order

    def _fill_levels(self, layer: np.ndarray, chance: np.ndarray) -> np.ndarray:
        """For experts in slots, how many their layer holds once the less likely ones of
        ``layer`` are gone."""
        by_layer = np.lexsort((chance, layer))
        before = np.bincount(layer, minlength=self.layer_slot_count.size).cumsum()
        rank = np.empty(layer.size, dtype=np.int64)
        rank[by_layer] = np.arange(layer.size)
        rank -= np.concatenate(([0], before[:-1]))[layer]
        return self.layer_slot_count[layer] - rank

    def lends_scratch(self, rows: int) -> bool:
        return self.prefill_scratch_in_slots and rows >= BORROW_MIN_ROWS

    def borrow_scratch(self, nbytes: int) -> torch.Tensor:
        """``nbytes`` of scratch for a large prompt step, in the memory of the last slots.

        Those slots hold no experts until ``return_scratch``. Call either one only when the
        GPU has finished the steps before: kernels may still read an expert, or the scratch.
        """
        self.pause_first_fill()
        slot_bytes = self.meta.w13_tiles_slot_bytes
        need = -(-int(nbytes) // slot_bytes)
        if need > self.lent_slots:
            self._lend_slots(need)
        start = (self.mapped_slots - need) * slot_bytes
        return self.w13_tiles.view(-1).view(torch.uint8)[start : start + int(nbytes)]

    def _lend_slots(self, need: int) -> None:
        """Empty the last ``need`` slots."""
        if need > self.total_slots // 2:
            raise RuntimeError(
                f"a prompt step's scratch takes {need} of {self.total_slots} expert slots"
            )
        self._empty_slots(self.mapped_slots - need, self.mapped_slots - self.lent_slots)
        self.lent_slots = need

    def _empty_slots(self, first: int, end: int) -> None:
        """Take the experts out of slots ``first`` to ``end`` (exclusive), the last ones that
        may hold any. The slots are then neither free nor a victim."""
        self.wait_all_pending()
        # Cancelling an in-flight guess removes it from bg_inflight_map. Its
        # slot remains busy until the last native completion. Both the tail and
        # possible move destinations must be safe. Ignore previously lent or
        # unmapped slots at and above end, whose ready bits stay clear by design.
        for slot in np.flatnonzero(self.slot_ready_np[:end] == 0).tolist():
            if not self.slot_ready_np[slot]:  # an earlier wait can reap several
                self.wait_slot_ready(slot)
        self.poll_completed_bg()
        # The experts there that are worth more than the least valuable ones elsewhere take
        # their slots.
        order = self._next_use_order(np.arange(end))
        losers = np.zeros(end, dtype=np.bool_)
        losers[np.argpartition(order, end - first - 1)[: end - first]] = True
        moving = np.flatnonzero(~losers[first:] & (self.slot_owner_layer[first:end] >= 0)) + first
        into = np.flatnonzero(losers[:first])
        into = into[np.argsort(order[into], kind="stable")][: moving.size]
        memory = [
            held.view(torch.uint8).view(self.total_slots, -1)
            for role in ("w13", "w2")
            for held in self._slot_writes[role]
        ]
        for src, dst in zip(moving.tolist(), into.tolist()):
            for flat in memory:
                flat[dst].copy_(flat[src], non_blocking=True)
            layer, expert = int(self.slot_owner_layer[src]), int(self.slot_owner_expert[src])
            self._bg_prev_owner.pop(dst, None)
            self._clear_owner(src)
            self._set_owner(dst, layer, expert)
            for state in (
                self.slot_score, self.slot_last_call, self.slot_alloc_tick, self.slot_probationary
            ):
                state[dst] = state[src]
        if moving.size and self._copy_stream is not None:
            # The next expert read may get one of these slots, and its copy runs on another
            # stream: without this it could land first, and the move would then overwrite it.
            moved = torch.cuda.Event()
            moved.record(torch.cuda.current_stream(self.device))
            self._copy_stream.wait_event(moved)
        for slot in range(first, end):
            self._bg_prev_owner.pop(slot, None)
            self._clear_owner(slot)
        self.slot_probationary[first:end] = False
        self.slot_ready_np[first:end] = 0  # never a victim
        taken = set(into.tolist())
        self._free_slots = [s for s in self._free_slots if s < first and s not in taken]

    def return_scratch(self) -> None:
        """Give the slots lent to ``borrow_scratch`` back to the experts, empty."""
        self._open_slots(self.mapped_slots - self.lent_slots, self.mapped_slots)
        self.lent_slots = 0

    def _open_slots(self, first: int, end: int) -> None:
        self.slot_ready_np[first:end] = 1
        self._free_slots[:0] = range(end - 1, first - 1, -1)

    def prepare_memory(
        self,
        rows: int,
        *,
        prompt_under_way: bool,
        prompt: bool = False,
        paused_rows: int = 0,
        long_chunk_next: bool = False,
    ) -> None:
        """Before a step of ``rows`` tokens: move the memory of the last slots to where the
        step needs it. ``paused_rows`` tokens of another step wait between two layers; a long
        chunk that waits holds a fraction of its memory, and leaves enough for a usual one.
        With ``long_chunk_next`` the Engram rows of a long chunk are read during this one.

        A large prompt step needs it for the buffers of ``prompt_memory`` and for its hidden
        states, which PyTorch allocates once the slots have freed it. A usual chunk takes part
        of what a longer one takes. The slots get it back beside the small steps that follow, or
        in the next idle time.

        The start's own steps (``starting``) leave the last slots without memory: the captures and
        the API server still take 0.9 GiB after them, and until the server is ready the host's
        guard stops the engine at a higher limit.
        """
        _settings_tick(rows)
        if self.memory_slots == 0 or not self._allocated:
            return
        self._prompt_open = prompt_under_way
        self._step_is_small = not prompt and rows < BORROW_MIN_ROWS
        self.pause_first_fill()
        self._finish_part()
        if rows >= BORROW_MIN_ROWS:
            self._parts_back = ()  # this step needs the memory, and the return starts anew
        # Steps of ``BORROW_MIN_ROWS`` and more get their memory from the slots, below.
        small_prompt = prompt and rows < BORROW_MIN_ROWS
        self._watch_cache(rows if small_prompt else 0)
        beside_slots = self._lent_to_step or (
            self.mapped_slots > self.total_slots - self.memory_slots
        )
        if rows >= prompt_memory.BODY_ROWS:
            self._small_steps = 0
            self._memory_was_short = False
            if self.starting:
                return
            rows = max(rows, paused_rows)
            away = self._memory_slots_for(rows)
            if long_chunk_next:
                away = max(away, self._memory_slots_before_long)
            mapped = self.total_slots - away
            # The decoder can return slots while the buffers still cover the
            # whole long chunk. Even a step that borrows more slots can need
            # fewer rows. _take_memory_back already trims them on the way back.
            if self._spare_buffer_rows and self.mapped_slots >= mapped:
                prompt_memory.unmap_tails(rows)
            if self.mapped_slots > mapped:
                self._release_memory(mapped, rows)
            else:
                if self.mapped_slots < mapped:
                    self._take_memory_back(mapped, rows)
                # The slots may have lent this much already, to images or to a shorter step.
                # Then the buffers have none of it yet.
                with on_one_cpu():
                    prompt_memory.map_tails(rows)
                self._lent_to_step = False
            self._spare_buffer_rows = False
            self.watch_prompt_cache(rows, prompt=True)
            return
        if rows >= BORROW_MIN_ROWS and (beside_slots or self.mapped_slots < self.total_slots):
            self._small_steps = 0
            self._memory_was_short = False
            # What PyTorch cached for steps of other sizes would add up beside the slots. If all
            # that lend are still without memory after a longer prompt, its blocks are enough.
            torch.cuda.empty_cache()
            if beside_slots and not self._lent_to_step:
                self._lend_to_step()
            return
        if self.mapped_slots < self.total_slots and not (prompt_under_way or self.starting):
            self._small_steps += 1
            if self._small_steps == 1:
                prompt_memory.trim()
            if self._small_steps >= MEMORY_BACK_STEPS:
                if not self._parts_back:
                    self._take_memory_back(self.total_slots)
                self._start_part()
                if self._part is None and self.mapped_slots < self.total_slots:
                    self._small_steps = MEMORY_BACK_STEPS - MEMORY_BACK_RETRY_STEPS
        if small_prompt:
            self._cache_step = rows, torch.cuda.memory_reserved(self.device)

    def _watch_cache(self, rows: int = 0) -> None:
        """Before a step, of ``rows`` prompt tokens or of none, and now and then while none runs:
        is too little memory available to keep what PyTorch holds of earlier prompt steps?

        PyTorch keeps every block it once got. A prompt step of another length fits few of them
        and gets its own beside them, up to about 0.6 GiB in all for steps of fewer than
        ``BORROW_MIN_ROWS``. That is worth keeping while there is enough. The limit is what the guard
        keeps, plus ``COUNT_TAKES`` and ``MEMORY_MARGIN``, plus the most that one such step has taken
        from the driver so far, twice that for a step with more rows than any before. Then neither the
        next step nor a process that takes memory during it meets the guard.
        """
        if self._cache_step is not None:
            step_rows, reserved = self._cache_step
            self._cache_step, self._cached = None, True
            taken = torch.cuda.memory_reserved(self.device) - reserved
            self._cache_need = max(self._cache_need, taken)
            self._cache_rows = max(self._cache_rows, step_rows)
        if not self._cached:
            return
        need = self._cache_need * (2 if rows > self._cache_rows else 1)
        limit = self.guard_bytes + COUNT_TAKES + MEMORY_MARGIN + need
        available = _mem_available_bytes()
        if available < limit:
            self._cached = False  # until the next prompt step there is nothing more to give
            self._give_cache_back(available, limit)

    def watch_prompt_cache(self, rows: int, prompt: bool) -> None:
        """Before a step of ``rows`` tokens, a long one where slots lend memory: PyTorch gives back
        what it keeps of earlier prompt steps if this step could otherwise bring the host's
        memory near the guard.

        Every length of a chunk leaves blocks of its own. On two Sparks they came to more than
        2 GiB after some long prompts side by side, and the guard stopped the engine in the next
        prompt. A step as long as the last one finds its blocks, so the chunks of a long prompt
        keep them. Any other may take as much as such a step has taken at most.
        """
        if not self._allocated:
            return
        if prompt:
            self._note_prompt_peak()
            need = 0 if rows == self._prompt_rows else self._prompt_memory_need(rows)
            self._make_room(need)
            self._cached = True
            self._prompt_rows = self._peak_rows = rows
            torch.cuda.reset_peak_memory_stats(self.device)
            self._prompt_used = torch.cuda.memory_allocated(self.device)
            self._prompt_reserved = torch.cuda.memory_reserved(self.device)
        elif self._cached and self._make_room(0):
            self._cached = False  # until the next prompt step there is nothing more to give
            self._prompt_rows = 0

    def before_images(self) -> None:
        """The vision tower and its buffers take ``IMAGE_MEMORY`` beside what PyTorch keeps."""
        if not self._allocated:
            return
        self._note_prompt_peak()
        if self.memory_slots == 0:
            self._make_room(IMAGE_MEMORY)
            return
        self.pause_first_fill()
        self._finish_part()
        limit = self.guard_bytes + COUNT_TAKES + MEMORY_MARGIN + IMAGE_MEMORY
        if self.starting or _mem_available_bytes() >= limit:
            return
        self._cached, self._cache_step = False, None
        with on_one_cpu():
            torch.cuda.empty_cache()
        if self._small_steps > 0 and self.mapped_slots < self.total_slots:
            # The buffers of a prompt that is over still have the memory of these slots.
            prompt_memory.unmap_tails()
        # The slots lend the rest, as to a prompt step, and get it back as after one.
        if _mem_available_bytes() < limit and self.mapped_slots > self.total_slots - self.memory_slots:
            self._small_steps = 0
            self._memory_was_short = False
            self._lend_to_step(IMAGE_MEMORY)

    def after_images(self) -> None:
        """Their memory is free again, and PyTorch's other unused blocks went with it."""
        self._prompt_rows = 0

    def _note_prompt_peak(self) -> None:
        """What the last prompt step took at most, by the size of the step. The free blocks do not
        fit all its sizes, so PyTorch gets more from the driver than the step has in use: 2.9
        instead of 1.75 GiB for 16,384 rows on two Sparks."""
        if self._peak_rows:
            band = self._peak_rows.bit_length()
            taken = max(
                torch.cuda.max_memory_allocated(self.device) - self._prompt_used,
                torch.cuda.max_memory_reserved(self.device) - self._prompt_reserved,
            )
            self._prompt_peaks[band] = max(self._prompt_peaks.get(band, 0), taken)
            self._peak_rows = 0

    def _make_room(self, need: int) -> bool:
        """Is less available than the guard, other processes and ``need`` bytes may take? Then
        PyTorch gives its unused blocks back."""
        limit = self.guard_bytes + COUNT_TAKES + MEMORY_MARGIN + need
        available = _mem_available_bytes()
        if available >= limit:
            return False
        unused = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        if unused >= CACHE_WORTH_RETURNING:
            self._give_cache_back(available, limit)
        return True

    def _prompt_memory_need(self, rows: int) -> int:
        """The most that a prompt step of about ``rows`` tokens has taken, or a longer one.
        If all were shorter, that of the longest, in proportion."""
        band = rows.bit_length()
        peaks = self._prompt_peaks
        longer = [b for b in peaks if b >= band]
        if longer:
            return peaks[min(longer)]
        longest = max(peaks, default=None)
        return 0 if longest is None else peaks[longest] << (band - longest)

    def _give_cache_back(self, available: int, limit: int) -> None:
        """Free what PyTorch keeps without using it. The slots' memory is not PyTorch's."""
        started = time.perf_counter()
        torch.cuda.synchronize(self.device)  # a launched step may still use the blocks
        reserved = torch.cuda.memory_reserved(self.device)
        with on_one_cpu():
            torch.cuda.empty_cache()
        now = _mem_available_bytes()
        if 0 < limit - now <= cpu_list_bytes():
            # The guard does not count what waits on the CPUs' lists: some 50 ms.
            empty_cpu_lists()
            now = _mem_available_bytes()
        logger.info(
            "PyTorch's cache gave %.0f MiB back in %.1f ms: %.2f GiB were available, less than "
            "%.2f, and %.2f are now",
            (reserved - torch.cuda.memory_reserved(self.device)) / (1 << 20),
            1e3 * (time.perf_counter() - started),
            available / (1 << 30), limit / (1 << 30), now / (1 << 30),
        )

    def _memory_slots_for(self, rows: int) -> int:
        """How many slots give their memory to a prompt step of ``rows`` tokens."""
        marks = self._chunk_row_marks
        longer = next((i for i, mark in enumerate(marks) if rows <= mark), len(marks) - 1)
        return self._memory_slots_by_mark[max(0, longer)]

    def end_long_chunk(self, rows: int) -> None:
        """In the middle of a step of ``rows`` tokens, when only a few of them go on: the
        hidden states of a long chunk are gone, so the slots get back what a usual chunk
        leaves them. The layers to come then need not evict as many experts. The buffers keep
        their rows until the step is over."""
        mapped = self.total_slots - self.memory_slots
        if self.starting or self._memory_slots_for(rows) == self.memory_slots or not 0 < self.mapped_slots < mapped:
            return
        torch.cuda.synchronize(self.device)
        if self.lent_slots > 0:
            self.return_scratch()
        with on_one_cpu():
            torch.cuda.empty_cache()
            for array in self._mapped_arrays:
                array.map_to(array.nbytes // self.total_slots * mapped)
        self._open_slots(self.mapped_slots, mapped)
        self.mapped_slots = mapped
        self._slot_parts.append(mapped)
        self._spare_buffer_rows = True

    def _release_memory(self, mapped: int, rows: int) -> None:
        """Give a prompt buffers through its row mark, keeping the slots below the cut."""
        if self.mapped_slots < self.total_slots:
            torch.cuda.empty_cache()
        self._unmap_slots(mapped, map_after=lambda: prompt_memory.map_tails(rows))
        self._lent_to_step = False
        self._prompt_rows = 0

    def _lend_to_step(self, nbytes: int = STEP_MEMORY) -> None:
        """Free ``nbytes`` of the last slots, for what PyTorch takes during one step."""
        keep = self.mapped_slots - self._step_slots(nbytes)
        self._unmap_slots(max((p for p in self._slot_parts if p <= keep), default=self._slot_parts[0]))
        self._lent_to_step = True

    def _step_slots(self, nbytes: int = STEP_MEMORY) -> int:
        slot_bytes = sum(array.nbytes for array in self._mapped_arrays) // self.total_slots
        return -(-nbytes // slot_bytes)

    def _unmap_slots(self, keep: int, *, map_after: Callable[[], None] | None = None) -> None:
        """Free the memory of the slots from ``keep`` on, where a part of the mapping ends."""
        self._finish_part()
        self._parts_back = ()
        torch.cuda.synchronize(self.device)  # no kernel may read the slots, or their scratch
        if self.lent_slots > 0:
            self.return_scratch()
        if keep < self.mapped_slots:
            self._empty_slots(keep, self.mapped_slots)
            torch.cuda.synchronize(self.device)
        self.mapped_slots = keep
        self._slot_parts = [p for p in self._slot_parts if p < keep] + [keep]
        with on_one_cpu():
            for array in self._mapped_arrays:
                array.unmap_tail(array.nbytes // self.total_slots * keep)
            if map_after is not None:
                map_after()

    def _slots_that_fit(self, cpu: int | None, wanted: int | None = None) -> int:
        """How many slots can have memory while ``memory_to_leave`` stays available, also after
        the processes have grown. The thread that takes it is on ``cpu``, or anywhere. With
        ``wanted``, more than that many make no difference."""
        wanted = self.total_slots if wanted is None else wanted
        arrays = self._mapped_arrays
        leave = self.memory_to_leave + max(0, self._processes_grow_to - _processes_memory())

        def need(slots: int) -> int:
            return sum(a.missing_bytes(a.nbytes // self.total_slots * slots) for a in arrays)

        def fit(more: int = 0) -> int:
            # What was just freed waits for this CPU, and the slots take it first.
            room = (
                _mem_available_bytes()
                + (0 if cpu is None else cpu_list_bytes(cpu))
                + prompt_memory.mapped_tail_bytes()
                - leave
            )
            slots = range(self.mapped_slots + 1, self.total_slots + 1)
            return self.mapped_slots + bisect.bisect_right(slots, room + more, key=need)

        slots = fit()
        if slots < wanted:
            # What waits on the other CPUs' lists has to come back to the shared free memory
            # before it helps, or before the memory guard counts it: some 50 ms, so only if
            # it decides.
            enough = min(wanted, self.mapped_slots + MEMORY_BACK_MIN_SLOTS)
            others = cpu_list_bytes() - (0 if cpu is None else cpu_list_bytes(cpu))
            if fit(others) >= max(slots + 1, enough):
                empty_cpu_lists()
                slots = fit()
        return slots

    def _take_memory_back(self, mapped: int, rows: int = 0) -> bool:
        """Return to the next prompt boundary. Or, after a prompt, free what it held and plan the
        return of as many slots as fit: ``_start_part`` gives them the memory. Is any to come?"""
        self._finish_part()
        self._parts_back = ()
        missing = self.total_slots - self.mapped_slots
        if mapped == self.total_slots and self._memory_was_short:
            with on_one_cpu() as cpu:
                more = self._slots_that_fit(cpu) - self.mapped_slots
            if more < min(missing, MEMORY_BACK_MIN_SLOTS):
                return False
        torch.cuda.synchronize(self.device)
        if self.lent_slots > 0:
            self.return_scratch()
        with on_one_cpu() as cpu:
            self._freed_on = cpu
            prompt_memory.back_workspaces()
            torch.cuda.empty_cache()
            self._cached, self._cache_step = False, None
            self._prompt_rows = 0
            if mapped < self.total_slots:
                # The next chunk still uses its own buffers. Only give back the extra rows.
                prompt_memory.unmap_tails(rows)
                for array in self._mapped_arrays:
                    array.map_to(array.nbytes // self.total_slots * mapped)
                self._slot_parts.append(mapped)
                self._open_slots(self.mapped_slots, mapped)
                self.mapped_slots = mapped
                self._lent_to_step = False
                return True
            slots = self._slots_that_fit(cpu)
            if slots < self.total_slots:
                logger.warning(
                    "%d of %d expert slots stay without memory: %.2f GiB is available, %.2f of it "
                    "on this CPU's list (%.2f more waits on the lists of other CPUs)",
                    self.total_slots - slots, missing,
                    (_mem_available_bytes() + cpu_list_bytes(cpu)) / (1 << 30),
                    cpu_list_bytes(cpu) / (1 << 30),
                    (cpu_list_bytes() - cpu_list_bytes(cpu)) / (1 << 30),
                )
            self._memory_was_short = slots < self.total_slots
            if slots == self.mapped_slots:
                return False
            prompt_memory.unmap_tails(rows)
            self._spare_buffer_rows = False
            self._lent_to_step = False
        self._parts_back = self._plan_parts(slots)
        return True

    def _plan_parts(self, slots: int) -> list[list[int]]:
        """Parts of ``BACK_PART_BYTES`` up to slot ``slots``, each with the slots where the memory
        has to be able to end again: the last ones apart, for a step or an image."""
        last = slots - self._step_slots()
        small = range(last - STEP_PARTS * STEP_PART_SLOTS, last, STEP_PART_SLOTS)
        images = min(slots - self._step_slots(IMAGE_MEMORY), small[0])
        most = max(1, self._step_slots(BACK_PART_BYTES))
        begin, part = self.mapped_slots, []
        parts: list[list[int]] = []
        for end in (images, *small, last, slots):
            if end <= begin:
                continue
            while end - begin > most:
                if not part:
                    part = [begin + most]
                begin = part[-1]
                parts.append(part)
                part = []
            part.append(end)
        return [*parts, part] if part else parts

    def _start_part(self, beside: bool = True) -> None:
        """Give the next slots their memory, if it is still there. ``beside`` a step another thread
        does it, as many parts as the step has time for, and ``_finish_part`` opens the slots before
        the next one. But only a thread on the CPU that freed the memory gets what waits on that
        CPU's list. So while there is some, this one gives one part before the step."""
        if not self._parts_back or self._part is not None:
            return
        listed = self._freed_on is not None and cpu_list_bytes(self._freed_on) >= BACK_PART_BYTES // 2
        if listed or not beside:
            with on_one_cpu(self._freed_on) as cpu:
                self._give_parts(1, False, cpu)
            if not beside:
                return
            self._finish_part()
        if self._parts_back:
            time_for = BACK_SHARE_OF_STEP * self._small_step_seconds / self._part_seconds
            self._give_parts(max(1, int(time_for)), True, None)

    def _give_parts(self, count: int, beside: bool, cpu: int | None) -> None:
        ends = [end for part in self._parts_back[:count] for end in part]
        self._parts_back = self._parts_back[count:]
        fits = self._slots_that_fit(cpu, wanted=ends[-1])
        if fits < ends[-1]:
            self._parts_back, self._memory_was_short = (), True
            ends = [end for end in ends if end <= fits]
            if not ends:
                return

        def give() -> None:
            began = time.monotonic()
            for end in ends:
                for array in self._mapped_arrays:
                    array.map_tail(array.nbytes // self.total_slots * end)
            parts = (ends[-1] - self.mapped_slots) / self._step_slots(BACK_PART_BYTES)
            if beside and parts >= 1:  # a smaller one says little about the next
                self._part_seconds = max(0.001, (time.monotonic() - began) / parts)

        if beside:
            if self._part_thread is None:
                self._part_thread = ThreadPoolExecutor(
                    1, thread_name_prefix="expert-slot-memory", initializer=self._place_part_thread
                )
            self._part = self._part_thread.submit(give), ends
        else:
            give()
            self._part = None, ends

    def _place_part_thread(self) -> None:
        """Off the one CPU of the thread that runs the steps, which a new thread starts on: there
        every step would wait for the whole part."""
        from spark_ds41.worker.cpu_affinity import pin_current_thread_for_worker_helper

        pin_current_thread_for_worker_helper("expert-slot-memory")
        torch.cuda.set_device(0 if self.device.index is None else self.device.index)

    def _finish_part(self) -> None:
        """Open the slots that got their memory beside the last step."""
        if self._part is None:
            return
        (given, ends), self._part = self._part, None
        if given is not None:
            try:
                given.result()
            except BaseException:
                self._parts_back = ()
                raise
        self._slot_parts += ends
        self._open_slots(self.mapped_slots, ends[-1])
        self.mapped_slots = ends[-1]

    def read_ahead(
        self,
        view: PooledLayerSlotView,
        rows: int,
        *,
        budget: int,
        protected_slots: set[int] | None = None,
    ) -> int:
        """Start reading up to ``budget`` experts that ``view``, the layer that runs next, misses
        and will probably use for a chunk of ``rows``.

        Called when the drive has read all that the layer before misses. ``protected_slots`` are
        those its running kernels still read. The likeliest experts come first, each one whole.
        ``read_ahead_until`` goes on with the reads, and ``claim_read_ahead`` takes over what is
        still on its way when the layer knows its routes.
        """
        if self._reader is None or self._w2_pending or budget <= 0:
            return 0
        use = self.prefill_use[view.view_id, : view.num_experts]
        missing = view.expert_to_slot_np < 0
        if self.later_chunk or rows < READ_AHEAD_ANY_ROWS:
            missing &= use >= -np.log(1.0 - READ_AHEAD_MIN_CHANCE)
        cold = np.flatnonzero(missing)
        cold = cold[np.lexsort((-view.expert_scores[cold], -use[cold]))]
        wanted = [int(e) for e in cold if (view.view_id, int(e)) not in self.bg_inflight_map]
        wanted = wanted[:budget]
        if not wanted:
            return 0
        file_idx = view._ensure_file_registered()
        experts, slots = self.allocate_slots(
            view.view_id,
            wanted,
            protected_slots=protected_slots,
            is_prefill=True,
            probationary=True,
            stream_synced=True,
            tick=self.call_counter,
        )
        if not experts:
            return 0
        for expert, slot in zip(experts, slots):
            self.bg_inflight_map[(view.view_id, expert)] = slot
            self.bg_slot_to_key[slot] = (view.view_id, expert)
        rank = {expert: i for i, expert in enumerate(wanted)}
        self._mod.enqueue_pool_bg_reads(
            self._reader,
            np.full(len(experts), file_idx, dtype=np.int32).tobytes(),
            np.asarray(experts, dtype=np.int32).tobytes(),
            np.asarray(slots, dtype=np.int32).tobytes(),
            np.full(len(experts), self.call_counter, dtype=np.int64).tobytes(),
            np.asarray([-rank[e] for e in experts], dtype=np.float32).tobytes(),
            self._mod.BG_TIER_AHEAD,
        )
        self._ahead_view = view.view_id
        self.ahead_reads += len(experts)
        return len(experts)

    def read_ahead_until(self, tensor: torch.Tensor) -> None:
        """Go on with ``read_ahead``'s reads until the GPU has computed ``tensor``."""
        if self._ahead_view >= 0 and tensor.is_cuda:
            self.mark_stream()
            self._mod.read_until_mark(self._reader)

    def finish_read_ahead(self, view_id: int = -1) -> None:
        """Drop what was to be read ahead and has not started, unless it is for ``view_id``."""
        if self._ahead_view >= 0 and self._ahead_view != view_id:
            self._drop_queued_ahead()

    def _drop_queued_ahead(self) -> None:
        view, self._ahead_view = self.views[self._ahead_view], -1
        self.ahead_reads -= self.cancel_stale_bg_for_view(view.file_idx, self.call_counter)

    def claim_read_ahead(
        self, view: PooledLayerSlotView, experts: np.ndarray, tick: int
    ) -> tuple[list[int], list[int]]:
        """The experts among ``experts`` that ``read_ahead`` has not finished for ``view``, and
        their slots. From now on they are read like the layer's own misses, before those: the
        caller waits for them with ``wait_role``. The others that have not started are dropped.
        """
        if self._ahead_view != view.view_id:
            return [], []
        coming = [int(e) for e in experts if (view.view_id, int(e)) in self.bg_inflight_map]
        slots = []
        for expert in coming:
            slot = self.bg_inflight_map.pop((view.view_id, expert))
            self.bg_slot_to_key.pop(slot, None)
            self._bg_prev_owner.pop(slot, None)
            self._set_owner(slot, view.view_id, expert)
            self.slot_probationary[slot] = False
            self.slot_last_call[slot] = tick
            view.expert_scores[expert] = max(0.20, float(view.expert_scores[expert]) + 0.05)
            self.slot_score[slot] = float(view.expert_scores[expert])
            slots.append(slot)
        if slots:
            self._mod.submit_pool_reads(
                self._reader, b"", b"", b"", False, np.asarray(slots, dtype=np.int32).tobytes()
            )
            self._w2_pending = True
        self._drop_queued_ahead()
        return coming, slots

    def prefetch_next_target_hotlist_for_prefill(
        self,
        cur_view_id: int,
        *,
        rows: int = 0,
        protected_slots: set[int] | None = None,
    ) -> int:
        """Pre-stage top cold topic/hotlist experts for the next target MoE view
        during long-context prefill attention/indexer compute using ONLY free or
        already-probationary overflow slots (zero eviction of active decode/tail slots).
        With a plan for the prompt, read ahead by the plan instead. A chunk of many ``rows``
        reads ahead as much as those slots hold."""
        if self.prefill_layers > 0:
            return self.read_ahead(
                self.views[self._next_view], rows,
                budget=READ_AHEAD_EXPERTS, protected_slots=protected_slots,
            )
        if self._reader is None or self._mod is None or self._w2_pending:
            return 0
        next_v: PooledLayerSlotView | None = None
        for vid in range(int(cur_view_id) + 1, len(self.views)):
            cand_v = self.views[vid]
            if not cand_v.nowait_decode:
                next_v = cand_v
                break
        if next_v is None:
            return 0
        if rows >= READ_AHEAD_ANY_ROWS and next_v.view_id < self.whole_layers:
            # The experts of the waves before are done with, and first in line to go.
            spare = self.slot_probationary | (self.slot_owner_layer < 0)
            spare &= self.slot_ready_np != 0
            if protected_slots:
                spare[np.fromiter(protected_slots, dtype=np.intp)] = False
            return self.read_ahead(
                next_v, rows,
                budget=min(READ_AHEAD_EXPERTS, int(spare.sum())),
                protected_slots=protected_slots,
            )
        max_cap = min(16, max(4, int(self.lookahead_cap) * 4))
        rem_inf = max_cap - len(self.bg_inflight_map)
        if rem_inf <= 0:
            return 0
        # Count strictly zero-cost victim slots (free or probationary overflow).
        prob_mask = (
            self.slot_probationary
            & (self.slot_ready_np != 0)
            & (self.slot_owner_layer != int(cur_view_id))
        )
        if protected_slots:
            prob_mask = prob_mask.copy()
            prob_mask[np.asarray(list(protected_slots), dtype=np.intp)] = False
        cheap_budget = len(self._free_slots) + int(np.count_nonzero(prob_mask))
        budget = min(max_cap, rem_inf, cheap_budget)
        if budget <= 0:
            return 0
        cold_mask = (next_v.expert_to_slot_np < 0) & (next_v.expert_scores > 0.0)
        cold_idx = np.flatnonzero(cold_mask)
        if cold_idx.size == 0:
            return 0
        scores = next_v.expert_scores[cold_idx]
        if cold_idx.size > budget * 2:
            top_part = np.argpartition(-scores, budget * 2 - 1)[: budget * 2]
            cand_exps = cold_idx[top_part]
            order = np.argsort(-next_v.expert_scores[cand_exps], kind="stable")
            ranked_exps = cand_exps[order].tolist()
        else:
            order = np.argsort(-scores, kind="stable")
            ranked_exps = cold_idx[order].tolist()
        chosen_exps = [
            int(ei)
            for ei in ranked_exps
            if (next_v.view_id, int(ei)) not in self.bg_inflight_map
        ][:budget]
        if not chosen_exps:
            return 0
        return next_v.prefetch_async(
            chosen_exps,
            max_prefetch=len(chosen_exps),
            exclude_view_id=int(cur_view_id),
            protected_slots=protected_slots,
            allow_behind_demand=False,
            max_bg_inflight=max_cap,
            stream_synced=True,
            target_step=self.call_counter + 1,
            bg_tier=int(getattr(self._mod, "BG_TIER_PRED", 0)),
        )

    def cancel_stale_bg_for_view(
        self, file_idx: int, max_target_step: int
    ) -> int:
        if (
            self._reader is None
            or file_idx < 0
            or not self.bg_inflight_map
            or not hasattr(self._mod, "cancel_stale_bg")
        ):
            return 0
        unstarted_b, started_rdy_b, started_inf_b = self._mod.cancel_stale_bg(
            self._reader, int(file_idx), int(max_target_step)
        )
        cancelled = 0
        if unstarted_b:
            for s in np.frombuffer(unstarted_b, dtype=np.int32).tolist():
                key = self.bg_slot_to_key.pop(s, None)
                if key is not None:
                    self.bg_inflight_map.pop(key, None)
                    self.bg_demand_set.discard(key)
                prev = self._bg_prev_owner.pop(s, None)
                restored = False
                if prev is not None:
                    old_vid, old_exp, old_score, old_lc = prev
                    if (
                        0 <= old_vid < len(self.views)
                        and 0 <= old_exp < self.views[old_vid].num_experts
                        and int(self.views[old_vid].expert_to_slot_np[old_exp]) < 0
                    ):
                        self._set_owner(s, old_vid, old_exp)
                        self.slot_probationary[s] = False
                        self.slot_score[s] = float(old_score)
                        self.slot_last_call[s] = int(old_lc)
                        restored = True
                if not restored:
                    self._clear_owner(s)
                    self.slot_probationary[s] = False
                    self.slot_score[s] = 0.0
                    self.slot_last_call[s] = 0
                cancelled += 1
        for raw_b in (started_rdy_b, started_inf_b):
            if raw_b:
                for s in np.frombuffer(raw_b, dtype=np.int32).tolist():
                    key = self.bg_slot_to_key.pop(s, None)
                    if key is not None:
                        self.bg_inflight_map.pop(key, None)
                        self.bg_demand_set.discard(key)
                    self._bg_prev_owner.pop(s, None)
                    self._clear_owner(s)
                    self.slot_probationary[s] = False
                    self.slot_score[s] = 0.0
                    self.slot_last_call[s] = 0
                    cancelled += 1
        return cancelled

    def _consumer_stream(self) -> int:
        """The stream that reads the slots next: the reader orders it after its copies."""
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def mark_stream(self) -> None:
        """Mark what the current stream holds, for ``wait_stream(marked=True)``: what it gets
        later, such as a wait for experts that have landed, is not waited for."""
        if self._reader is not None:
            stream = torch.cuda.current_stream(self.device)
            self._mod.mark_stream(self._reader, int(stream.cuda_stream))

    def wait_stream(self, *, marked: bool = False) -> None:
        """Wait until the GPU has run what the current stream holds, or held at
        ``mark_stream``; the drive goes on."""
        stream = torch.cuda.current_stream(self.device)
        if self._reader is None:
            stream.synchronize()
        else:
            self._mod.wait_stream(self._reader, int(stream.cuda_stream), marked)

    def wait_role(self, role: int) -> None:
        self._mod.wait_role(self._reader, role, self._consumer_stream())

    def wait_slot_ready(self, slot: int) -> None:
        self._mod.wait_slot_ready(self._reader, int(slot), self._consumer_stream())

    def sync_copies(self) -> None:
        """Wait on the CPU for the copies to the slots, so their staging can be reused."""
        if self._reader is not None:
            self._mod.sync_copies(self._reader)

    def wait_all_pending(self) -> None:
        if self._reader is None:
            return
        self.pause_first_fill()
        if self._w2_pending:
            self.wait_role(self._mod.ROLE_ALL)
            self._w2_pending = False
        self.poll_completed_bg()

    def has_no_pending_demand(self) -> bool:
        if self._reader is None or self._w2_pending:
            return False
        self.poll_completed_bg()
        return len(self.bg_inflight_map) < 4

    def touch_hits(
        self,
        view_id: int,
        exps: np.ndarray,
        slots: np.ndarray,
        *,
        is_prefill: bool,
        tick: int,
    ) -> None:
        if slots.size == 0:
            return
        v = self.views[view_id]
        self.slot_last_call[slots] = tick
        if not is_prefill:
            v.expert_scores[exps] = np.minimum(
                v.expert_scores[exps] + 1.0, self.max_score
            )
            self.slot_score[slots] = v.expert_scores[exps]
        else:
            v.expert_scores[exps] += 0.05
            self.slot_score[slots] = np.maximum(
                self.slot_score[slots], v.expert_scores[exps]
            )

    def note_copy_sources(self, slots, lengths, chosen, slot_of) -> None:
        """After the drafter: see ``CopiedText.note_sources``."""
        if self.pair_gain is None or not self._n_target_views:
            return
        if self.copied is None:
            self.copied = CopiedText(self._n_target_views)
        self.copied.note_sources(slots, lengths, chosen, slot_of)

    def hold_copied_text(self, view_id: int, *, weigh: bool = True) -> None:
        """Hold on to the experts that the copied rows of this step and the next will use.
        After ``update_pair_gain``, before the eviction. A step that runs as a prompt
        (``weigh`` false) does not go by the weights and does not set them anew: raised in
        every such step, they would grow without end."""
        text = self.copied
        if text is None or view_id >= text.layers:
            return
        if view_id == 0:
            self._copying = text.find_copies(COPY_ROWS)
            for layer in range(text.layers) if self._copying and weigh else ():
                if layer:
                    self.pair_gain[layer][text.named(layer, 0)[0]] *= COPY_KEEP
                text.want(layer, 0, self.views[layer].expert_to_slot_np, COPY_LEAST)
        if self._copying and weigh:
            self.pair_gain[view_id][text.named(view_id, 1)[0]] *= COPY_KEEP
            text.want(view_id, 1, self.views[view_id].expert_to_slot_np, COPY_LEAST)

    def keep_copied_text(self, view_id: int, ids: np.ndarray) -> None:
        """Keep a layer's routes, and count which of its names were right."""
        text = self.copied
        if text is None or view_id >= text.layers:
            return
        if self._copying:
            text.learn(view_id, ids)
        text.keep(view_id, ids)

    def read_copied_ahead(self, view_id: int, tick: int, protected_slots: set[int] | None) -> None:
        """Ask for missing experts of the copied rows: this step's layers after ``view_id``
        first, then the next step's layers up to it. The drive takes them after the guesses
        for the next layer, which are needed sooner. The more of them wait, the surer
        another one has to be."""
        text = self.copied
        if not self._copying or not text.wanted:
            return
        left = []
        for i, (at, names) in enumerate(text.wanted):
            waiting = len(self.bg_demand_set)
            if COPY_LEAST + COPY_LEAST_WAITING * waiting >= 1.0:
                left += text.wanted[i:]
                break
            if at <= view_id:
                continue
            step, layer = divmod(at, text.layers)
            view = self.views[layer]
            names = [
                (e, chance)
                for e, chance in names
                if view.expert_to_slot_np[e] < 0 and (layer, e) not in self.bg_inflight_map
            ]
            sure = 0
            for _, chance in names:  # the likeliest first
                if chance < COPY_LEAST + COPY_LEAST_WAITING * (waiting + sure):
                    break
                sure += 1
            if sure < len(names):
                left.append((at, names[sure:]))
            if sure:
                view.prefetch_async(
                    (),
                    ranked_with_probs=names[:sure],
                    max_prefetch=sure,
                    exclude_view_id=view_id,
                    protected_slots=protected_slots,
                    allow_behind_demand=True,
                    max_bg_inflight=MAX_BG_INFLIGHT,
                    stream_synced=True,
                    demand_nowait=True,
                    target_step=tick + at - view_id,
                    bg_tier=int(getattr(self._mod, "BG_TIER_PRED", 0)),
                )
                if step:
                    text.read_for_next_step(layer, [e for e, _ in names[:sure]])
        text.wanted = left

    def set_step_requests(self, req_ids: Sequence[str], rows: np.ndarray) -> None:
        """Name the requests of the coming step in the order of their rows, for the pair
        counts. ``rows`` is each one's number of rows as the CPU knows it: a batch whose
        drafts the GPU hands out may end a request a row or two earlier or later, which
        made no difference to the misses in a replay. No requests: the step's rows are
        not counted, as in the warm-up."""
        if self.pair_gain is None:
            return
        seat_of = self._pair_seat_of
        if not any(req_id in seat_of for req_id in req_ids):
            self.pair_gain.fill(1.0)  # the weights of texts that have ended
        seats = np.empty(len(req_ids), dtype=np.int32)
        for i, req_id in enumerate(req_ids):
            seat = seat_of.pop(req_id, None)
            if seat is None:
                if len(seat_of) < PAIR_SEATS:
                    seat = min(set(range(PAIR_SEATS)) - set(seat_of.values()))
                else:
                    seat = seat_of.pop(next(iter(seat_of)))
                for v in self.views:
                    if v.pair_past is not None:
                        v.pair_past[seat] = -1
            seat_of[req_id] = seats[i] = seat
        self.pair_seats = seats
        self.pair_ends = np.cumsum(rows, dtype=np.int32)

    def update_pair_gain(
        self,
        view_id: int,
        ids: np.ndarray,
        *,
        weigh: bool = True,
        count: bool = True,
        weighed: bool = False,
    ) -> None:
        """Weigh a layer's experts by how often they were used together with the
        experts ``ids`` ([rows, top-k], -1 for a dead row) of this decode step, then
        count the step's rows.

        The victim choice multiplies an expert's use count by this weight. An expert
        of another text then goes before one that is as warm and usually runs
        together with the current experts. Each row is counted with the rows shortly
        before it in its request, whatever the step's size, and a step's requests are
        weighed one by one. Rows of rejected drafts count too: the same text routed
        them. A prompt step only counts (``weigh`` false), at most the last
        PAIR_PROMPT_ROWS rows of each request: its victims are chosen by another rule,
        but the answer that follows is of the same text.

        Counting takes longer than weighing, and the layer's own victims do not need it.
        A layer that has to choose them weighs first and counts (``count``) when its reads and
        kernels are under way; the counts are its own, and it is weighed again only in the next
        step, by the same thread. ``weighed`` says that the weights are this step's already: they
        stay as they are, also where the copied text has raised them since."""
        if self.pair_gain is None:
            return
        v = self.views[view_id]
        width = int(self.pair_gain.shape[1])
        n_rows, topk = ids.shape
        if v.num_experts > width or topk > PAIR_TOPK_MAX:
            return
        if v.pair_counts is None:
            v.pair_counts = np.zeros((width, width), dtype=np.uint16)
            v.pair_uses = np.zeros(width, dtype=np.int32)
            v.pair_past = np.full((PAIR_SEATS, PAIR_ROWS_BACK, topk), -1, dtype=np.int16)
            v.pair_ptrs = tuple(
                int(a.ctypes.data) for a in (v.pair_counts, v.pair_uses, v.pair_past)
            )
        if self.pair_ends is None:
            ends, seats = np.array([n_rows], np.int32), np.zeros(1, np.int32)
        else:
            if n_rows < self.pair_ends[-1:].sum() and self.pair_ends.size > 1:
                # A layer that runs some of the prompts' rows: whose is not known.
                if not weighed:
                    self.pair_gain[view_id].fill(1.0)  # no old weights
                return
            # Rows past the last request's are padding.
            ends, seats = np.minimum(self.pair_ends, n_rows), self.pair_seats
        gain = self.pair_gain[view_id]
        if self.fast_host_route and self._mod is not None:
            dtype = np.int64 if ids.dtype == np.int64 else np.int32
            ids = np.ascontiguousarray(ids, dtype=dtype)
            v.pair_steps = self._mod.update_pair_gain(
                int(ids.ctypes.data),
                n_rows,
                topk,
                1 if ids.dtype == np.int64 else 0,
                int(ends.ctypes.data),
                int(seats.ctypes.data),
                int(ends.size),
                PAIR_SEATS,
                int(v.num_experts),
                width,
                *v.pair_ptrs,
                int(gain.ctypes.data),
                int(v.pair_steps),
                weigh,
                count,
            )
            if weigh:
                self._hold_prompt_experts(view_id)
            return
        # The same arithmetic as update_pair_gain in _reader.c, which explains it.
        f32 = np.float32
        ids = np.where((ids >= 0) & (ids < v.num_experts), ids, -1)
        lift = f32(16 * (v.pair_steps + 1)) / (v.pair_uses + 1).astype(f32)
        total, weighed, start = np.zeros(width, dtype=f32), 0, 0
        for end in ends if weigh else ():
            cur = np.unique(ids[start:end])
            cur, start = cur[cur >= 0], end
            if cur.size == 0:
                continue
            weighed += 1
            seen = v.pair_counts[cur].astype(f32) * lift + f32(128)
            chance = f32(16 * (PAIR_ROWS_BACK + 1))
            expected = v.pair_uses[cur].astype(f32) * chance + f32(128)
            diff = seen.view(np.int32) - expected.view(np.int32)[:, None]
            share = 12 * 1024 // max(cur.size, 12)
            log2_gain = (diff >> 10).sum(axis=0, dtype=np.int64) * share >> 12
            log2_gain = np.clip(log2_gain, -20 * 8192, 20 * 8192)
            total += (0x3F800000 + log2_gain * 1024).astype(np.int32).view(f32)
        if weigh:
            if weighed == 0:
                return
            gain[:] = total * (f32(1) / f32(weighed))
            self._hold_prompt_experts(view_id)
        start = 0
        for end, seat in zip(ends, seats) if count else ():
            for row in ids[start if weigh else max(start, end - PAIR_PROMPT_ROWS) : end]:
                cur = row[row >= 0]
                cur = cur[np.sort(np.unique(cur, return_index=True)[1])]
                if cur.size == 0:
                    continue
                past = v.pair_past[seat]
                v.pair_counts[np.ix_(cur, cur)] += 1
                for before in past:
                    v.pair_counts[np.ix_(before[before >= 0], cur)] += 1
                v.pair_uses[cur] += 1
                past[:-1] = past[1:].copy()
                past[-1] = -1
                past[-1, : cur.size] = cur
                v.pair_steps += 1
                if v.pair_steps >= PAIR_HALVE_ROWS or v.pair_uses[cur].max() >= PAIR_HALVE_USES:
                    v.pair_steps //= 2
                    v.pair_uses //= 2
                    v.pair_counts //= 2
            start = end

    def _hold_prompt_experts(self, view_id: int) -> None:
        held = self._prompt_held.get(view_id)
        if held is not None:
            gain = self.pair_gain[view_id]
            gain[held] = np.maximum(gain[held], np.float32(PROMPT_HELD_WEIGHT))

    def _pair_args(self, is_prefill: bool) -> tuple[int, ...]:
        """The last arguments of ``pool_select_victims``. Taken anew for every call,
        because the table moves when the pool grows."""
        if self.pair_gain is None or is_prefill:
            return ()
        return (
            int(self.slot_owner_expert.ctypes.data),
            int(self.pair_gain.ctypes.data),
            int(self.pair_gain.shape[1]),
        )

    def touch_slots(self, slots: np.ndarray, *, is_prefill: bool, tick: int) -> None:
        if slots.size == 0:
            return
        self.slot_last_call[slots] = tick
        if not is_prefill:
            self.slot_score[slots] += 1.0
        else:
            zero_mask = self.slot_score[slots] <= 0.0
            if np.any(zero_mask):
                self.slot_score[slots[zero_mask]] = 0.20

    def allocate_slots(
        self,
        view_id: int,
        experts: Sequence[int],
        *,
        protected_slots: set[int] | np.ndarray | None = None,
        exclude_view_id: int = -1,
        is_prefill: bool = False,
        probationary: bool = False,
        init_preload: bool = False,
        stream_synced: bool = False,
        tick: int,
        candidate_probs: dict[int, float] | None = None,
        prefill_init_score: float = 0.20,
    ) -> tuple[list[int], list[int]]:
        k = len(experts)
        if k == 0:
            return [], []
        if getattr(self, "_first_fill", None) is not None:
            self.pause_first_fill()

        exps_sorted = sorted(int(e) for e in experts)
        chosen: list[int] = []
        picked_victims: list[int] = []
        while self._free_slots and len(chosen) < k:
            chosen.append(self._free_slots.pop())

        rem = k - len(chosen)
        if rem > 0:
            if not stream_synced and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
            if is_prefill and (self.prefill_layers > 0 or self.runs_prompt):
                held = () if protected_slots is None else protected_slots
                planned = self._next_use_victims(rem, [*held, *chosen], view_id)
                if planned is not None:
                    picked_victims, rem = planned, 0
            if (
                rem > 0
                and self.fast_host_route
                and self._reader is not None
                and self._mod is not None
                and hasattr(self._mod, "pool_select_victims")
                and rem <= 128
            ):
                if not isinstance(protected_slots, np.ndarray):
                    protected_slots = np.asarray([*(protected_slots or ())], dtype=np.int32)
                prot_bytes = protected_slots.astype(np.int32, copy=False).tobytes()
                if chosen:
                    prot_bytes += np.asarray(chosen, dtype=np.int32).tobytes()
                n_target = (
                    self._n_target_views
                    if self._n_target_views > 0
                    else max(1, sum(1 for vw in self.views if not vw.nowait_decode))
                )
                picked_bytes = self._mod.pool_select_victims(
                    self._reader,
                    int(rem),
                    int(exclude_view_id),
                    prot_bytes,
                    1 if is_prefill else 0,
                    int(n_target),
                    int(tick),
                    float(self.lru_window_frac),
                    int(self.slot_owner_layer.ctypes.data),
                    int(self.slot_score.ctypes.data),
                    int(self.slot_last_call.ctypes.data),
                    int(self.slot_probationary.ctypes.data),
                    int(self.layer_slot_count.ctypes.data),
                    int(self.layer_min_floor.ctypes.data),
                    int(self.layer_slot_count.size),
                    int(view_id),
                    float(self.max_score),
                    *self._pair_args(is_prefill),
                )
                if (len(picked_bytes) // 4) < rem and self.bg_inflight_map:
                    for _, bg_slot in list(self.bg_inflight_map.items()):
                        self.wait_slot_ready(bg_slot)
                    self.poll_completed_bg()
                    picked_bytes = self._mod.pool_select_victims(
                        self._reader,
                        int(rem),
                        int(exclude_view_id),
                        prot_bytes,
                        1 if is_prefill else 0,
                        int(n_target),
                        int(tick),
                        float(self.lru_window_frac),
                        int(self.slot_owner_layer.ctypes.data),
                        int(self.slot_score.ctypes.data),
                        int(self.slot_last_call.ctypes.data),
                        int(self.slot_probationary.ctypes.data),
                        int(self.layer_slot_count.ctypes.data),
                        int(self.layer_min_floor.ctypes.data),
                        int(self.layer_slot_count.size),
                        int(view_id),
                        float(self.max_score),
                        *self._pair_args(is_prefill),
                    )
                if picked_bytes:
                    picked_victims.extend(
                        np.frombuffer(picked_bytes, dtype=np.int32).tolist()
                    )
                rem = 0
        if rem > 0:
            eligible = self.slot_ready_np != 0
            if exclude_view_id >= 0:
                eligible = eligible & (self.slot_owner_layer != exclude_view_id)
            else:
                eligible = eligible.copy()
            if protected_slots is not None and len(protected_slots) > 0:
                prot_arr = np.asarray(list(protected_slots), dtype=np.intp)
                eligible[prot_arr] = False
            if chosen:
                eligible[np.asarray(chosen, dtype=np.intp)] = False

            cand_idx = np.flatnonzero(eligible)
            if cand_idx.size < rem:
                for _, bg_slot in list(self.bg_inflight_map.items()):
                    self.wait_slot_ready(bg_slot)
                self.poll_completed_bg()
                eligible = self.slot_ready_np != 0
                if exclude_view_id >= 0:
                    eligible = eligible & (self.slot_owner_layer != exclude_view_id)
                else:
                    eligible = eligible.copy()
                if protected_slots is not None and len(protected_slots) > 0:
                    eligible[np.asarray(list(protected_slots), dtype=np.intp)] = False
                if chosen:
                    eligible[np.asarray(chosen, dtype=np.intp)] = False
                cand_idx = np.flatnonzero(eligible)

            take = min(rem, int(cand_idx.size))
            if take > 0:
                owners = self.slot_owner_layer[cand_idx]
                safe_owners = np.maximum(owners, 0)
                below_floor = (owners >= 0) & (
                    self.layer_slot_count[safe_owners]
                    <= self.layer_min_floor[safe_owners]
                )
                n_target_ev = (
                    self._n_target_views
                    if self._n_target_views > 0
                    else max(1, sum(1 for vw in self.views if not vw.nowait_decode))
                )
                ms_ev = max(1.0, float(self.max_score))
                s_vals = np.maximum(self.slot_score[cand_idx].astype(np.float64), 0.0)
                if self.pair_gain is not None and not is_prefill:
                    exps_ev = self.slot_owner_expert[cand_idx]
                    known = (owners >= 0) & (exps_ev >= 0)
                    known &= exps_ev < self.pair_gain.shape[1]
                    s_vals[known] = (s_vals[known] + 0.05) * self.pair_gain[
                        owners[known], exps_ev[known]
                    ].astype(np.float64) - 0.05
                p_vals = np.minimum((s_vals + 0.05) / (ms_ev + 0.05), 1.0)
                if n_target_ev > 1 and 0 <= int(view_id) < n_target_ev:
                    in_tgt = (owners >= 0) & (owners < n_target_ev)
                    raw_d = (owners.astype(np.int64) - int(view_id)) % n_target_ev
                    circ_d = np.where(raw_d <= 0, raw_d + n_target_ev, raw_d)
                    d_norm = np.where(in_tgt, circ_d / float(n_target_ev), 0.5)
                else:
                    d_norm = 0.5
                base_prio = (
                    100.0 / (d_norm + (1.0 / p_vals))
                    + self.slot_last_call[cand_idx].astype(np.float64) * 1e-12
                )
                if (
                    not is_prefill
                    and 0.0 < self.lru_window_frac < 1.0
                    and cand_idx.size > max(take * 2, 16)
                ):
                    pool_mask = (~self.slot_probationary[cand_idx]) & (~below_floor)
                    n_pool = int(np.count_nonzero(pool_mask))
                    if n_pool > take:
                        win_sz = max(take, int(n_pool * self.lru_window_frac))
                        if win_sz < n_pool:
                            lc_pool = self.slot_last_call[cand_idx[pool_mask]]
                            lc_cut = int(
                                np.partition(lc_pool, win_sz - 1)[win_sz - 1]
                            )
                            in_mru = self.slot_last_call[cand_idx] > lc_cut
                            base_prio = np.where(in_mru, base_prio + 1e3, base_prio)
                if is_prefill:
                    n_target = max(
                        1, sum(1 for vw in self.views if not vw.nowait_decode)
                    )
                    in_current_prefill = (
                        self.slot_last_call[cand_idx] > 0
                    ) & ((tick - self.slot_last_call[cand_idx]) < n_target)
                    base_prio = np.where(
                        in_current_prefill,
                        base_prio + 2e3,
                        np.where(
                            self.slot_score[cand_idx] >= 1.0,
                            base_prio + 1e3,
                            base_prio,
                        ),
                    )
                base_prio = np.where(below_floor, base_prio + 1e4, base_prio)
                prio = np.where(
                    owners < 0,
                    -2e6 + cand_idx * 1e-9,
                    np.where(
                        self.slot_probationary[cand_idx],
                        -1e6 + self.slot_last_call[cand_idx] * 1e-9,
                        base_prio,
                    ),
                )
                if take < cand_idx.size:
                    part = np.argpartition(prio, take - 1)[:take]
                    picked = cand_idx[part]
                else:
                    picked = cand_idx
                picked_victims.extend(picked.tolist())

        if probationary and candidate_probs is not None and picked_victims:
            # Expected-use admission check (Item 25.3): pair highest-prob
            # candidates against weakest victims and reject evictions where
            # P_pred <= P_victim + read_cost.
            exps_by_prob = sorted(
                (int(e) for e in experts),
                key=lambda e: (-float(candidate_probs.get(e, 0.0)), e),
            )
            n_free = len(chosen)
            admitted_exps = list(exps_by_prob[:n_free])
            rem_cands = exps_by_prob[n_free:]
            hl_denom = max(8.0, float(self.half_life_steps))

            def _v_cost(s_id: int) -> float:
                ow = int(self.slot_owner_layer[s_id])
                if ow < 0 or bool(self.slot_probationary[s_id]):
                    return -1.0
                return min(0.65, float(self.slot_score[s_id]) / hl_denom)

            victims_ord = sorted(picked_victims, key=_v_cost)
            for exp_c, s_v in zip(rem_cands, victims_ord):
                vc = _v_cost(s_v)
                if vc < 0.0 or float(candidate_probs.get(exp_c, 0.0)) > vc + 0.08:
                    admitted_exps.append(exp_c)
                    if probationary:
                        self._bg_prev_owner[s_v] = (
                            int(self.slot_owner_layer[s_v]),
                            int(self.slot_owner_expert[s_v]),
                            float(self.slot_score[s_v]),
                            int(self.slot_last_call[s_v]),
                        )
                    self._clear_owner(s_v)
                    chosen.append(s_v)
            if not admitted_exps or not chosen:
                return [], []
            exps_sorted = sorted(admitted_exps)
            chosen.sort()
            exps_final = exps_sorted[: len(chosen)]
        else:
            for s_v in picked_victims:
                if probationary:
                    self._bg_prev_owner[s_v] = (
                        int(self.slot_owner_layer[s_v]),
                        int(self.slot_owner_expert[s_v]),
                        float(self.slot_score[s_v]),
                        int(self.slot_last_call[s_v]),
                    )
                else:
                    self._bg_prev_owner.pop(s_v, None)
                self._clear_owner(s_v)
                chosen.append(s_v)
            chosen.sort()
            exps_final = exps_sorted[: len(chosen)]

        v = self.views[view_id]
        for exp, s in zip(exps_final, chosen):
            # The reader marks a completed guess ready before the next host poll
            # publishes its owner. Both selectors may reuse that slot in between.
            # Retire the old claim so a later poll cannot relabel the new weights.
            if self.bg_inflight_map and s in self.bg_slot_to_key:
                old_key = self.bg_slot_to_key[s]
                if not self.slot_ready_np[s] or self.bg_inflight_map.get(old_key) != s:
                    raise RuntimeError(f"Cannot reuse pending expert slot {s}")
                del self.bg_slot_to_key[s]
                del self.bg_inflight_map[old_key]
                self.bg_demand_set.discard(old_key)
                self._bg_prev_owner.pop(s, None)
            self.slot_probationary[s] = probationary
            if probationary:
                self.slot_last_call[s] = 0
                self.slot_score[s] = 0.0
                self.slot_alloc_tick[s] = 0
                self._clear_owner(s)
            else:
                self._bg_prev_owner.pop(s, None)
                self._set_owner(s, view_id, exp)
                if init_preload:
                    self.slot_last_call[s] = 0
                    self.slot_alloc_tick[s] = 0
                    self.slot_score[s] = float(v.expert_scores[exp])
                elif is_prefill:
                    self.slot_last_call[s] = tick
                    self.slot_alloc_tick[s] = 0
                    if float(v.expert_scores[exp]) < prefill_init_score:
                        v.expert_scores[exp] = prefill_init_score
                    else:
                        v.expert_scores[exp] += 0.05
                    self.slot_score[s] = float(v.expert_scores[exp])
                else:
                    self.slot_last_call[s] = tick
                    self.slot_alloc_tick[s] = tick
                    v.expert_scores[exp] = min(
                        self.max_score, float(v.expert_scores[exp]) + 1.0
                    )
                    self.slot_score[s] = float(v.expert_scores[exp])
        return exps_final, chosen

    def close(self) -> None:
        if getattr(self, "_idle_thread", None) is not None:
            self._idle_stop.set()
            self._idle_thread.join()
            self._idle_thread = None
        if self._part_thread is not None:
            self._part_thread.shutdown()
            self._part = self._part_thread = None
        if getattr(self, "_first_fill", None) is not None:
            self._first_fill_stop.set()
            self._first_fill.join()  # it writes the slots and uses the staging
            self._first_fill = None
        if getattr(self, "_reader", None) is not None:
            self._mod.close_reader(self._reader)
            self._reader = None
        self._meta_staging_host = None
        self._tile_staging_host = None
        if GlobalExpertSlotPool._active_pool is self:
            GlobalExpertSlotPool._active_pool = None


class PooledLayerSlotView:
    """Per-layer adapter backed by a shared ``GlobalExpertSlotPool``."""

    def __init__(
        self,
        *,
        pool: GlobalExpertSlotPool,
        view_id: int,
        meta: ExpertPackMeta,
        pack_path: Path,
        nowait_decode: bool = False,
        disk_ready_event: threading.Event | None = None,
    ) -> None:
        self.pool = pool
        self.view_id = int(view_id)
        self.meta = meta
        self.pack_path = Path(pack_path)
        self.num_experts = int(meta.num_experts)
        self.num_slots = int(pool.total_slots)
        self.device = pool.device
        self.nowait_decode = bool(nowait_decode)
        self._disk_ready_event = disk_ready_event
        self.file_idx: int = -1
        self._deferred_open_file: bool = False
        self._deferred_preload_experts: list[int] | None = None
        self.w13_exc_ptr: torch.Tensor | None = None
        self.w13_exc_data: torch.Tensor | None = None
        self.w2_exc_ptr: torch.Tensor | None = None
        self.w2_exc_data: torch.Tensor | None = None

        self.expert_to_slot_host, self.expert_to_slot_gpu = alloc_pinned_aligned(
            (self.num_experts,),
            torch.int32,
            device=self.device,
        )
        self.expert_to_slot_np = self.expert_to_slot_host.numpy()
        self.expert_to_slot_np.fill(-1)
        self.expert_scores = np.zeros((self.num_experts,), dtype=np.float32)
        self.hotlist_prior = np.zeros((self.num_experts,), dtype=np.float32)
        self._explicit_min_floor: int | None = None
        # Which experts of this layer are used together (``pool.update_pair_gain``).
        self.pair_counts: np.ndarray | None = None
        self.pair_uses: np.ndarray | None = None
        self.pair_past: np.ndarray | None = None
        self.pair_ptrs: tuple[int, ...] = ()  # the addresses of these three
        self.pair_steps: int = 0

        self._prefill_masks_host, self._prefill_masks_gpu = alloc_pinned_aligned(
            (2, self.num_experts),
            torch.bool,
            device=self.device,
        )
        self._batch_mask_host = self._prefill_masks_host[0]
        self._batch_mask_gpu = self._prefill_masks_gpu[0]
        self._prefill_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        max_fast_elems = 64 * 16
        self._fast_decode_cap = max_fast_elems
        self._arange_pos_np = np.arange(max_fast_elems, dtype=np.int32)
        self._hit_i32_host, self._hit_i32_gpu = alloc_pinned_aligned(
            (max_fast_elems,), torch.int32, device=self.device
        )
        self._miss_i32_host, self._miss_i32_gpu = alloc_pinned_aligned(
            (max_fast_elems,), torch.int32, device=self.device
        )
        self._hit_i64_host, self._hit_i64_gpu = alloc_pinned_aligned(
            (max_fast_elems,), torch.int64, device=self.device
        )
        self._miss_i64_host, self._miss_i64_gpu = alloc_pinned_aligned(
            (max_fast_elems,), torch.int64, device=self.device
        )
        self._combine_pos_host, self._combine_pos_gpu = alloc_pinned_aligned(
            (max_fast_elems,), torch.int32, device=self.device
        )
        self._hit_i32_np = self._hit_i32_host.numpy()
        self._miss_i32_np = self._miss_i32_host.numpy()
        self._hit_i64_np = self._hit_i64_host.numpy()
        self._miss_i64_np = self._miss_i64_host.numpy()
        self._combine_pos_np = self._combine_pos_host.numpy()

        self._captured_topk: int = 0
        self._last_la_grid: tuple[int, np.ndarray] | None = None
        if self.nowait_decode:
            self._captured_topk_host, self._captured_topk_gpu = alloc_pinned_aligned(
                (1024,), torch.int32, device=self.device
            )
            self._captured_topk_np: np.ndarray | None = self._captured_topk_host.numpy()
            self._captured_topk_np.fill(-1)
        else:
            self._captured_topk_host = None
            self._captured_topk_gpu = None
            self._captured_topk_np = None

        self.hits: int = 0
        self.misses: int = 0
        self.lookahead_submitted: int = 0
        self.lookahead_hits: int = 0
        self.lookahead_evictable: int = 0
        self.prefill_windows: int = 0
        self.slots_filled_from_disk: int = 0
        self.slots_populated_in_ram: int = 0

    @property
    def w13_tiles(self):
        return self.pool.w13_tiles

    @property
    def w13_codes(self):
        return self.pool.w13_codes

    @property
    def w13_tails(self):
        return self.pool.w13_tails

    @property
    def w13_base(self):
        return self.pool.w13_base

    @property
    def w2_tiles(self):
        return self.pool.w2_tiles

    @property
    def w2_codes(self):
        return self.pool.w2_codes

    @property
    def w2_tails(self):
        return self.pool.w2_tails

    @property
    def w2_base(self):
        return self.pool.w2_base

    def set_csr_tensors(
        self,
        csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        p13, d13, p2, d2 = _csr_to_device(csr_tensors, self.device)
        self.w13_exc_ptr = p13
        self.w13_exc_data = d13
        self.w2_exc_ptr = p2
        self.w2_exc_data = d2

    def _ensure_csr_loaded(self) -> None:
        if self.meta.narrow_codes and self.w13_exc_ptr is None:
            if self._disk_ready_event is not None:
                self._disk_ready_event.wait()
            self.set_csr_tensors(
                load_layer_csr_from_pack(self.pack_path, self.meta, self.device)
            )

    @property
    def weights(self):
        if self.meta.narrow_codes:
            self._ensure_csr_loaded()
            return (
                (
                    self.pool.w13_tiles,
                    self.pool.w13_tails,
                    self.pool.w13_codes,
                    self.w13_exc_ptr,
                    self.w13_exc_data,
                    self.pool.w13_base,
                ),
                (
                    self.pool.w2_tiles,
                    self.pool.w2_tails,
                    self.pool.w2_codes,
                    self.w2_exc_ptr,
                    self.w2_exc_data,
                    self.pool.w2_base,
                ),
            )
        return self.pool.weights

    def stage_topk_pre_sync_gpu(self, topk_ids: torch.Tensor) -> bool:
        """Stage ``topk_ids`` into pinned device-mapped memory inside a CUDA graph
        segment before the eager break so zero eager D2H copy kernel is needed."""
        p = self.pool
        if (
            not p.fast_host_route
            or self.nowait_decode
            or not topk_ids.is_cuda
            or topk_ids.dtype not in (torch.int32, torch.int64)
        ):
            return False
        rows, topk = topk_ids.shape
        n_elem = int(rows * topk)
        if rows > p.prefill_protect_rows or n_elem <= 0 or n_elem > self._fast_decode_cap:
            return False
        stage_gpu = (
            p._topk_stage_i64_gpu
            if topk_ids.dtype == torch.int64
            else p._topk_stage_i32_gpu
        )
        if stage_gpu is None:
            return False
        stage_gpu[:n_elem].copy_(topk_ids.reshape(-1), non_blocking=True)
        return True

    def _ensure_file_registered(self) -> int:
        if not self.pool._allocated:
            self.pool.finalize_allocation()
        if self.file_idx >= 0:
            return self.file_idx
        if self._disk_ready_event is not None:
            self._disk_ready_event.wait()
        if not self.pack_path.exists():
            raise RuntimeError(f"expert pack file {self.pack_path} does not exist")
        self.file_idx = int(
            self.pool._mod.register_pool_file(
                self.pool._reader, str(self.pack_path), self.num_experts
            )
        )
        if self.meta.narrow_codes and self.w13_exc_ptr is None:
            self.set_csr_tensors(
                load_layer_csr_from_pack(self.pack_path, self.meta, self.device)
            )
        return self.file_idx

    def reserve_initial_slots(self, initial_experts: Sequence[int]) -> None:
        uniq: list[int] = []
        seen: set[int] = set()
        for e in initial_experts:
            ei = int(e)
            if 0 <= ei < self.num_experts and ei not in seen:
                seen.add(ei)
                uniq.append(ei)
        if not uniq:
            return
        rank_map = {exp: idx for idx, exp in enumerate(uniq)}
        base_hi = 0.35 if self.nowait_decode else 0.09
        base_lo = 0.05 if self.nowait_decode else 0.01
        denom = max(1, len(uniq))
        for exp, idx in rank_map.items():
            frac = 1.0 - idx / denom
            self.expert_scores[exp] = base_lo + (base_hi - base_lo) * frac
            self.hotlist_prior[exp] = 0.0
        if self.nowait_decode:
            self._explicit_min_floor = min(
                len(uniq), 64, max(1, self.pool.total_slots // 6)
            )
            self.pool.layer_min_floor[self.view_id] = self._explicit_min_floor
        already_slots = [
            int(self.expert_to_slot_np[exp])
            for exp in uniq
            if int(self.expert_to_slot_np[exp]) >= 0
        ]
        for exp in uniq:
            s_prev = int(self.expert_to_slot_np[exp])
            if s_prev >= 0:
                self.pool.slot_score[s_prev] = float(self.expert_scores[exp])
        to_alloc = [exp for exp in uniq if int(self.expert_to_slot_np[exp]) < 0]
        if not to_alloc:
            return
        tick = self.pool.step_tick(is_prefill=True)
        self.pool.allocate_slots(
            self.view_id,
            to_alloc,
            protected_slots=set(already_slots),
            is_prefill=False,
            probationary=False,
            init_preload=True,
            tick=tick,
        )

    def populate_reserved_from_chunk_bytes(
        self,
        chunk_bytes: bytes | bytearray | memoryview,
        chunk_start_expert: int,
        chunk_count: int,
    ) -> int:
        m = self.meta
        p = self.pool
        records = np.frombuffer(chunk_bytes, dtype=np.uint8)
        # A record is each role's tiles, then its metadata: codes, tails, bases.
        parts = []
        for start, role in ((0, "w13"), (m.w13_role_bytes, "w2")):
            for slots in p._slot_writes[role]:
                flat = slots.view(torch.uint8).view(p.total_slots, -1)
                parts.append((start, start + flat.shape[1], flat))
                start += flat.shape[1]

        populated = 0
        for e_local in range(chunk_count):
            exp = chunk_start_expert + e_local
            if not (0 <= exp < self.num_experts):
                continue
            slot = int(self.expert_to_slot_np[exp])
            if slot < 0:
                continue
            offset = e_local * m.expert_stride
            for start, stop, flat in parts:
                # np.array copies: Torch wants a writable source, and these are bytes.
                part = np.array(records[offset + start : offset + stop])
                flat[slot].copy_(torch.from_numpy(part))
            populated += 1
        self.slots_populated_in_ram += populated
        return populated

    def resident_experts(self) -> set[int]:
        return set(np.flatnonzero(self.expert_to_slot_np >= 0).tolist())

    def expert_slot_pairs(self, without: set[int]) -> list[tuple[int, int]]:
        """``(expert, slot)`` of the layer's experts that have a slot, but ``without``."""
        return [
            (expert, int(self.expert_to_slot_np[expert]))
            for expert in sorted(self.resident_experts() - without)
        ]

    def preload_experts_from_disk(self, initial_experts: Sequence[int]) -> int:
        self.pool.pause_first_fill()
        before = self.resident_experts()
        self.reserve_initial_slots(initial_experts)
        file_idx = self._ensure_file_registered()
        pairs = self.expert_slot_pairs(before)
        if pairs:
            self.pool._read_experts(self.pool._reader, [(file_idx, *pair) for pair in pairs])
            self.slots_filled_from_disk += len(pairs)
        return len(pairs)

    def reader_stats(self) -> dict:
        if self.view_id == 0 and self.pool._reader is not None:
            stats = dict(self.pool._mod.stats(self.pool._reader))
        else:
            stats = {
                "total_bytes_read": 0,
                "w13_bytes_read": 0,
                "w2_bytes_read": 0,
                "bg_bytes_read": 0,
                "w13_wait_ns": 0,
                "w13_wait_bg_busy_ns": 0,
                "w13_wait_bg_idle_ns": 0,
                "w13_waits_bg_busy": 0,
                "w13_waits_bg_idle": 0,
                "w2_wait_ns": 0,
                "submissions": 0,
                "experts_loaded": 0,
            }
        stats.update(
            {
                "bytes_read": int(stats.get("total_bytes_read", 0)),
                "host_sync_ns": int(
                    self.pool.host_sync_ns if self.view_id == 0 else 0
                ),
                "host_route_evict_ns": int(
                    self.pool.host_route_evict_ns if self.view_id == 0 else 0
                ),
                "hits": self.hits,
                "misses": self.misses,
                "lookahead_submitted": self.lookahead_submitted,
                "lookahead_hits": self.lookahead_hits,
                "lookahead_evictable": self.lookahead_evictable,
                "prefill_windows": self.prefill_windows,
                "slots_filled_from_disk": self.slots_filled_from_disk,
                "slots_populated_in_ram": self.slots_populated_in_ram,
            }
        )
        return stats

    def prefetch_async(
        self,
        predicted_experts: Iterable[int],
        *,
        max_prefetch: int | None = None,
        exclude_view_id: int = -1,
        protected_slots: set[int] | None = None,
        allow_behind_demand: bool = False,
        max_bg_inflight: int = 8,
        stream_synced: bool = False,
        demand_nowait: bool = False,
        ranked_with_probs: Sequence[tuple[int, float]] | None = None,
        target_step: int | None = None,
        bg_tier: int | None = None,
    ) -> int:
        p = self.pool
        p.poll_completed_bg()
        if allow_behind_demand:
            if p._reader is None or len(p.bg_inflight_map) >= max_bg_inflight:
                return 0
        elif not p.has_no_pending_demand():
            return 0
        max_cap = 12 if demand_nowait else 8
        cap = 4 if max_prefetch is None else min(int(max_prefetch), max_cap)
        rem_inflight = max(0, max_bg_inflight - len(p.bg_inflight_map))
        cap = min(cap, rem_inflight)
        if cap <= 0:
            return 0

        cold: list[int] = []
        cand_probs: dict[int, float] | None = (
            {} if ranked_with_probs is not None else None
        )
        seen: set[int] = set()
        if ranked_with_probs is not None:
            for e, pr in ranked_with_probs:
                ei = int(e)
                if (
                    0 <= ei < self.num_experts
                    and ei not in seen
                    and int(self.expert_to_slot_np[ei]) < 0
                    and (self.view_id, ei) not in p.bg_inflight_map
                ):
                    seen.add(ei)
                    cold.append(ei)
                    assert cand_probs is not None
                    cand_probs[ei] = float(pr)
                    if len(cold) >= cap:
                        break
        else:
            for e in predicted_experts:
                ei = int(e)
                if (
                    0 <= ei < self.num_experts
                    and ei not in seen
                    and int(self.expert_to_slot_np[ei]) < 0
                    and (self.view_id, ei) not in p.bg_inflight_map
                ):
                    seen.add(ei)
                    cold.append(ei)
                    if len(cold) >= cap:
                        break
        if not cold:
            return 0
        fidx = self._ensure_file_registered()
        tick = p.call_counter
        exps, slots = p.allocate_slots(
            self.view_id,
            cold,
            protected_slots=protected_slots,
            exclude_view_id=exclude_view_id,
            is_prefill=False,
            probationary=True,
            stream_synced=stream_synced,
            tick=tick,
            candidate_probs=cand_probs,
        )
        if not exps:
            return 0
        for exp, s in zip(exps, slots):
            p.bg_inflight_map[(self.view_id, exp)] = s
            p.bg_slot_to_key[s] = (self.view_id, exp)
            if demand_nowait:
                p.bg_demand_set.add((self.view_id, exp))
        f_arr = np.full(len(exps), fidx, dtype=np.int32)
        e_arr = np.asarray(exps, dtype=np.int32)
        s_arr = np.asarray(slots, dtype=np.int32)
        if hasattr(p._mod, "enqueue_pool_bg_reads"):
            eff_tier = (
                int(bg_tier)
                if bg_tier is not None
                else (
                    int(getattr(p._mod, "BG_TIER_LOW", 1))
                    if demand_nowait
                    else int(getattr(p._mod, "BG_TIER_PRED", 0))
                )
            )
            eff_step = (
                int(target_step)
                if target_step is not None
                else (tick + 40 if demand_nowait else tick + 1)
            )
            default_prob = 0.10 if demand_nowait else 0.75
            prob_list = [
                float(cand_probs.get(exp, default_prob))
                if cand_probs is not None
                else default_prob
                for exp in exps
            ]
            step_arr = np.full(len(exps), eff_step, dtype=np.int64)
            prob_arr = np.asarray(prob_list, dtype=np.float32)
            p._mod.enqueue_pool_bg_reads(
                p._reader,
                f_arr.tobytes(),
                e_arr.tobytes(),
                s_arr.tobytes(),
                step_arr.tobytes(),
                prob_arr.tobytes(),
                eff_tier,
            )
        else:
            p._mod.submit_pool_reads(
                p._reader, f_arr.tobytes(), e_arr.tobytes(), s_arr.tobytes(), True
            )
        self.lookahead_submitted += len(exps)
        return len(exps)

    def _ensure_demand_active(
        self,
        active_experts: Sequence[int],
        *,
        is_prefill: bool,
        stream_synced: bool = False,
        tick: int,
        before_wait_w13: Callable[[], None] | None = None,
        prefill_init_score: float = 0.20,
    ) -> Callable[[], None] | None:
        p = self.pool
        if p._w2_pending:
            p.wait_role(p._mod.ROLE_ALL)
            p._w2_pending = False
        p.poll_completed_bg()

        hit_exps: list[int] = []
        hit_slots: list[int] = []
        bg_wait_slots: list[tuple[int, int]] = []
        raw_misses: list[int] = []
        for exp in active_experts:
            ei = int(exp)
            slot = int(self.expert_to_slot_np[ei])
            if slot >= 0:
                if p.slot_probationary[slot]:
                    p.slot_probationary[slot] = False
                    self.lookahead_hits += 1
                hit_exps.append(ei)
                hit_slots.append(slot)
                self.hits += 1
                continue
            bg_key = (self.view_id, ei)
            if bg_key in p.bg_inflight_map:
                bg_slot = p.bg_inflight_map.pop(bg_key)
                p.bg_slot_to_key.pop(bg_slot, None)
                p._bg_prev_owner.pop(bg_slot, None)
                p.bg_demand_set.discard(bg_key)
                bg_wait_slots.append((ei, bg_slot))
                self.lookahead_hits += 1
                self.hits += 1
                continue
            self.misses += 1
            raw_misses.append(ei)

        if hit_slots:
            p.touch_hits(
                self.view_id,
                np.asarray(hit_exps, dtype=np.intp),
                np.asarray(hit_slots, dtype=np.intp),
                is_prefill=is_prefill,
                tick=tick,
            )

        if not raw_misses and not bg_wait_slots:
            if not is_prefill and self.file_idx >= 0:
                p.cancel_stale_bg_for_view(self.file_idx, tick)
            return None

        prom_bytes = b""
        if bg_wait_slots:
            bg_exps: list[int] = []
            bg_s_list: list[int] = []
            for ei, bg_slot in bg_wait_slots:
                p._set_owner(bg_slot, self.view_id, ei)
                p.slot_probationary[bg_slot] = False
                p.slot_alloc_tick[bg_slot] = tick
                bg_exps.append(ei)
                bg_s_list.append(bg_slot)
            p.touch_hits(
                self.view_id,
                np.asarray(bg_exps, dtype=np.intp),
                np.asarray(bg_s_list, dtype=np.intp),
                is_prefill=is_prefill,
                tick=tick,
            )
            prom_bytes = np.asarray(bg_s_list, dtype=np.int32).tobytes()

        if raw_misses:
            fidx = self._ensure_file_registered()
            protected = set(hit_slots) | {s for _, s in bg_wait_slots}
            miss_exps, miss_slots = p.allocate_slots(
                self.view_id,
                raw_misses,
                protected_slots=protected,
                is_prefill=is_prefill,
                probationary=False,
                stream_synced=stream_synced,
                tick=tick,
                prefill_init_score=prefill_init_score,
            )
            if len(miss_exps) < len(raw_misses):
                raise RuntimeError(
                    f"GlobalExpertSlotPool had only {len(miss_exps)}/{len(raw_misses)} slots available"
                )
            f_arr = np.full(len(miss_exps), fidx, dtype=np.int32)
            e_arr = np.asarray(miss_exps, dtype=np.int32)
            s_arr = np.asarray(miss_slots, dtype=np.int32)
            p._mod.submit_pool_reads(
                p._reader,
                f_arr.tobytes(),
                e_arr.tobytes(),
                s_arr.tobytes(),
                False,
                prom_bytes,
            )
            p._w2_pending = True
        elif prom_bytes:
            self._ensure_file_registered()
            p._mod.submit_pool_reads(
                p._reader, b"", b"", b"", False, prom_bytes
            )
            p._w2_pending = True

        if not is_prefill and self.file_idx >= 0:
            p.cancel_stale_bg_for_view(self.file_idx, tick)

        if before_wait_w13 is not None:
            before_wait_w13()

        p.wait_role(p._mod.ROLE_W13)

        def _wait_w2() -> None:
            if p._w2_pending:
                p.wait_role(p._mod.ROLE_W2)
                p._w2_pending = False
                p.poll_completed_bg()

        return _wait_w2

    def _submit_pre_synced_lookahead(
        self,
        next_lookahead,
        *,
        live_rows: int,
        pre_staged_la_rows: int,
        tick: int,
        protected_slots: set[int] | None = None,
        live_row_mask: int | None = None,
    ) -> int:
        p = self.pool
        p.read_copied_ahead(self.view_id, tick, protected_slots)
        if (
            next_lookahead is None
            or pre_staged_la_rows <= 0
            or live_rows <= 0
            or p.lookahead_cap <= 0
        ):
            return 0
        predictor, next_view = next_lookahead
        max_pred = min(
            128,
            max(
                24,
                int(p.prefill_protect_rows),
                int(getattr(predictor, "max_rows", 24)),
            ),
        )
        n_pred_rows = min(int(live_rows), int(pre_staged_la_rows), max_pred)
        if n_pred_rows <= 0:
            return 0
        if live_row_mask is not None:
            n_live = sum(
                1 for r in range(n_pred_rows) if r >= 128 or ((live_row_mask >> r) & 1)
            )
            if n_live <= 0:
                return 0
        else:
            n_live = n_pred_rows
        runner_ups = predictor.collect_pre_synced_runner_ups_cpu(
            n_pred_rows, max_pred_rows=max_pred, live_row_mask=live_row_mask
        )
        if runner_ups:
            next_view.record_runner_up_shadow_heat(runner_ups)
        experts_ptr, scores_ptr, columns = predictor.pinned_guess()
        all_rows = (1 << 128) - 1
        live = all_rows if live_row_mask is None else int(live_row_mask) & all_rows
        experts, chances = p._mod.guess_experts(
            p.guess_model(),
            next_view.view_id,
            int(tick),
            experts_ptr,
            scores_ptr,
            n_pred_rows,
            columns,
            int(predictor.top_k),
            live & ((1 << 64) - 1),
            live >> 64,
            int(next_view.expert_to_slot_host.data_ptr()),
            int(next_view.num_experts),
            GUESS_LEAST_CHANCE,
        )
        # Only so many guesses wait for the drive: what limits a layer is what the drive
        # can still read before the next one runs, and later guesses are better ones.
        most, _ = p.scaled_lookahead_budget(n_live, behind_demand=True)
        # Named experts of copied text do not take their places.
        room = most - max(0, int(p._mod.guesses_waiting(p._reader)) - len(p.bg_demand_set))
        if not experts or room <= 0:
            return 0
        return next_view.prefetch_async(
            (),
            max_prefetch=room,
            exclude_view_id=self.view_id,
            protected_slots=protected_slots,
            allow_behind_demand=True,
            max_bg_inflight=MAX_BG_INFLIGHT,
            stream_synced=True,
            ranked_with_probs=list(
                zip(
                    np.frombuffer(experts, dtype=np.int32).tolist(),
                    np.frombuffer(chances, dtype=np.float32).tolist(),
                )
            ),
            target_step=tick + 1,
            bg_tier=int(getattr(p._mod, "BG_TIER_PRED", 0)),
        )

    def _enqueue_coordinated_lookahead_gpu(
        self,
        topk_np: np.ndarray | None,
        next_lookahead,
        lookahead_hidden: torch.Tensor | None,
        *,
        live_rows_hint: int | None = None,
        live_row_mask: int | None = None,
    ):
        if next_lookahead is None or lookahead_hidden is None:
            return None
        predictor, next_view = next_lookahead
        max_pred = min(
            128,
            max(
                24,
                int(self.pool.prefill_protect_rows),
                int(getattr(predictor, "max_rows", 24)),
            ),
        )
        if live_rows_hint is not None:
            if live_rows_hint <= 0:
                return None
            n_pred_rows = min(max_pred, int(live_rows_hint))
        else:
            if topk_np is None:
                return None
            live_mask = (topk_np >= 0).any(axis=-1)
            if not live_mask.any():
                return None
            live_idx = np.flatnonzero(live_mask)
            n_pred_rows = min(max_pred, int(live_idx[-1]) + 1)
            if live_row_mask is None:
                live_row_mask = 0
                for r_idx in live_idx.tolist():
                    if 0 <= r_idx < 128:
                        live_row_mask |= 1 << r_idx
        h_sub = lookahead_hidden[:n_pred_rows]
        enqueue_fn = getattr(predictor, "enqueue_ranked_experts_gpu", None)
        if callable(enqueue_fn) and getattr(predictor, "gate_weight", None) is not None and predictor.gate_weight.is_cuda:
            queued_rows = int(enqueue_fn(h_sub))
            if queued_rows <= 0:
                return None
            return ("async", predictor, next_view, queued_rows, live_row_mask)
        return ("sync", predictor, next_view, h_sub, live_row_mask)

    def _finish_coordinated_lookahead_cpu(
        self,
        ticket,
        *,
        cap: int,
        allow_behind_demand: bool,
        max_rank_cols: int | None = None,
        max_bg_inflight: int = 6,
    ) -> int:
        if ticket is None or cap <= 0:
            return 0
        p = self.pool
        if len(ticket) == 5:
            mode, predictor, next_view, payload, live_row_mask = ticket
        else:
            mode, predictor, next_view, payload = ticket
            live_row_mask = None
        if mode == "async" and hasattr(predictor, "collect_ranked_with_col_cpu"):
            n_rows = int(payload)
            if live_row_mask is not None:
                n_live = sum(
                    1 for r in range(n_rows) if r >= 128 or ((live_row_mask >> r) & 1)
                )
                if n_live <= 0:
                    return 0
            else:
                n_live = n_rows
            ranked_cols, grid = predictor.collect_ranked_with_col_cpu(
                n_rows, max_rank_cols=max_rank_cols, live_row_mask=live_row_mask
            )
            ru_fn = getattr(predictor, "collect_pre_synced_runner_ups_cpu", None)
            if callable(ru_fn):
                max_pred = min(
                    128,
                    max(
                        24,
                        int(p.prefill_protect_rows),
                        int(getattr(predictor, "max_rows", 24)),
                    ),
                )
                runner_ups = ru_fn(
                    n_rows, max_pred_rows=max_pred, live_row_mask=live_row_mask
                )
                if runner_ups:
                    next_view.record_runner_up_shadow_heat(runner_ups)
            if grid is not None:
                next_view._last_la_grid = (n_live, grid)
            min_prob = 0.72 if allow_behind_demand else 0.56
            ranked_probs = [
                (ei, p.la_emp_prob(n_live, col))
                for ei, col in ranked_cols
                if p.la_emp_prob(n_live, col) >= min_prob
            ]
            if not ranked_probs:
                return 0
            return next_view.prefetch_async(
                (),
                max_prefetch=cap,
                exclude_view_id=self.view_id,
                allow_behind_demand=True,
                max_bg_inflight=max_bg_inflight,
                stream_synced=True,
                ranked_with_probs=ranked_probs,
                target_step=p.call_counter + 1,
                bg_tier=int(getattr(p._mod, "BG_TIER_PRED", 0)),
            )
        if mode == "async":
            preds = predictor.collect_ranked_experts_cpu(
                int(payload), max_rank_cols=max_rank_cols
            )
        else:
            preds = (
                predictor.predict_ranked_experts(payload, max_rank_cols=max_rank_cols)
                if hasattr(predictor, "predict_ranked_experts")
                else predictor.predict_experts(payload)
            )
        if preds:
            return next_view.prefetch_async(
                preds,
                max_prefetch=cap,
                exclude_view_id=self.view_id,
                allow_behind_demand=allow_behind_demand,
                max_bg_inflight=max_bg_inflight,
                stream_synced=True,
            )
        return 0

    def record_runner_up_shadow_heat(
        self,
        runner_up_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        credit: float = 0.25,
    ) -> int:
        """Credit runner-up experts (router ranks K..2K-1) without loading from
        disk or updating ``slot_last_call``."""
        return self.pool.record_runner_up_heat(
            self.view_id, runner_up_ids, credit=credit
        )

    def run(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None = None,
        shared=None,
        *,
        next_lookahead=None,
        lookahead_hidden: torch.Tensor | None = None,
        pre_staged_topk: bool = False,
        pre_staged_la_rows: int = 0,
        runner_up_ids: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        allow_banded: bool = False,
        direct_roce=None,
    ):
        if not self.pool._allocated:
            self.pool.finalize_allocation()
        if (
            getattr(self.pool, "_first_fill", None) is not None
            or getattr(self.pool, "_first_fill_error", None) is not None
        ):
            self.pool.pause_first_fill()
        if torch.cuda.is_current_stream_capturing():
            if not self.nowait_decode:
                raise RuntimeError(
                    "Demand-paged PooledLayerSlotView cannot be captured in a CUDA graph"
                )
            if self._captured_topk_gpu is not None:
                n_cap = min(int(topk_ids.numel()), int(self._captured_topk_gpu.numel()))
                if n_cap > 0:
                    self._captured_topk_gpu[:n_cap].copy_(
                        topk_ids.reshape(-1)[:n_cap], non_blocking=True
                    )
                    self._captured_topk = int(topk_ids.shape[-1])
            return plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        p = self.pool
        rows, topk = topk_ids.shape
        n_elem = rows * topk
        is_prefill = rows > p.prefill_protect_rows
        tick = p.step_tick(is_prefill=is_prefill, is_nowait=self.nowait_decode)
        if not self.nowait_decode:
            p.finish_read_ahead(self.view_id if is_prefill else -1)
        if runner_up_ids is not None and not is_prefill and not self.nowait_decode:
            self.record_runner_up_shadow_heat(runner_up_ids)

        if (
            p.fast_host_route
            and not is_prefill
            and not self.nowait_decode
            and 0 < n_elem <= self._fast_decode_cap
            and self.num_experts <= 1024
            and topk_ids.dtype in (torch.int32, torch.int64)
            and p._mod is not None
            and hasattr(p._mod, "decode_split_routes")
            and p._topk_stage_i32_host is not None
            and p._topk_stage_i64_host is not None
        ):
            return self._run_resident_first_decode_fast(
                plan,
                x,
                topk_ids,
                topk_weights,
                out,
                workspace,
                shared,
                tick,
                next_lookahead=next_lookahead,
                lookahead_hidden=lookahead_hidden,
                pre_staged_topk=pre_staged_topk,
                pre_staged_la_rows=pre_staged_la_rows,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        t_sync0 = time.perf_counter_ns()
        p.read_ahead_until(topk_ids)
        topk_np = topk_ids.detach().cpu().numpy()
        if not is_prefill and not self.nowait_decode:
            p.host_sync_ns += time.perf_counter_ns() - t_sync0
        t_host0 = time.perf_counter_ns()
        routes = _count_routes(topk_np, self.num_experts)[1:]
        uniq = np.flatnonzero(routes).astype(topk_np.dtype)
        if p.counts_prompt and not self.nowait_decode:
            p.count_prompt_experts(self.view_id, uniq)
        if is_prefill and not self.nowait_decode and p.lends_scratch(rows):
            workspace = p.borrow_scratch(prefill_scratch_bytes(plan, rows, topk))
        elif p.lent_slots > 0:
            p.return_scratch()
        if not self.nowait_decode and p._pending_nowait_live_rows > 0:
            p.drain_captured_nowait_views(stream_synced=True, tick=tick)
        if uniq.size == 0:
            return plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        # Non-blocking draft-head path: never block on NVMe for draft proposals;
        # moe_dispatch_v41 natively sets RoutePos = -1 for any ExpertToSlot[e] < 0,
        # and when eager we also opportunistically queue cold experts in bg.
        if self.nowait_decode and not is_prefill:
            p.poll_completed_bg()
            slots = self.expert_to_slot_np[uniq]
            hit_mask = slots >= 0
            hit_exps = uniq[hit_mask]
            miss_exps = uniq[~hit_mask]
            if hit_exps.size > 0:
                hit_slots = slots[hit_mask]
                for s in hit_slots:
                    if p.slot_probationary[s]:
                        p.slot_probationary[s] = False
                p.touch_hits(
                    self.view_id,
                    hit_exps.astype(np.intp),
                    hit_slots.astype(np.intp),
                    is_prefill=False,
                    tick=tick,
                )
                self.hits += int(hit_exps.size)
            if miss_exps.size > 0:
                self.misses += int(miss_exps.size)
                if p.priority_io:
                    p.enqueue_deferred_nowait(
                        self.view_id, miss_exps.tolist(), max_per_layer=6
                    )
                    p.drain_deferred_nowait_if_idle(
                        max_inflight=2,
                        protected_slots=(
                            set(slots[hit_mask].tolist())
                            if hit_exps.size > 0
                            else None
                        ),
                        stream_synced=True,
                    )
                else:
                    self.prefetch_async(
                        miss_exps.tolist(),
                        max_prefetch=6,
                        allow_behind_demand=True,
                        max_bg_inflight=18,
                        stream_synced=True,
                        demand_nowait=True,
                    )
            return plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        if is_prefill:
            if not self.nowait_decode:
                if p.runs_prompt:
                    p.count_prompt_rows(self.view_id, topk_np, routes)
                p.hold_copied_text(self.view_id, weigh=False)
                p.keep_copied_text(self.view_id, topk_np)
            result = self._run_prefill(
                plan,
                x,
                topk_ids,
                topk_weights,
                uniq,
                out,
                workspace,
                shared,
                tick,
                topk_np=topk_np,
                routes=routes,
                allow_banded=allow_banded,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            if not self.nowait_decode:
                # Behind the layer's last kernels: the victims do not need it.
                p.update_pair_gain(self.view_id, topk_np, weigh=False)
            return result
        p.update_pair_gain(self.view_id, topk_np)
        p.hold_copied_text(self.view_id)
        p.keep_copied_text(self.view_id, topk_np)
        return self._run_resident_first_decode(
            plan,
            x,
            topk_ids,
            topk_np,
            topk_weights,
            uniq,
            out,
            workspace,
            shared,
            tick,
            t_host0=t_host0,
            next_lookahead=next_lookahead,
            lookahead_hidden=lookahead_hidden,
            direct_roce=direct_roce,
        )

    def _run_prefill(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        uniq: np.ndarray,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None,
        shared,
        tick: int,
        *,
        topk_np: np.ndarray | None = None,
        routes: np.ndarray | None = None,
        allow_banded: bool = False,
        direct_roce=None,
    ):
        p = self.pool
        p.wait_all_pending()
        open_slots = p.mapped_slots - p.lent_slots
        planned = p.prefill_layers > 0 and self.view_id < p.prefill_layers
        if planned:
            p._next_view = (self.view_id + 1) % p.prefill_layers
        if routes is not None and topk_ids.shape[0] >= 1024 and not self.nowait_decode:
            p.count_prefill_use(self.view_id, routes)
        if p.bg_inflight_map and p._reader is not None and p._ahead_view != self.view_id:
            waited_bg = False
            for ei in uniq.tolist():
                bg_s = p.bg_inflight_map.get((self.view_id, int(ei)))
                if bg_s is not None:
                    p.wait_slot_ready(bg_s)
                    self.lookahead_hits += 1
                    waited_bg = True
            if waited_bg:
                p.poll_completed_bg()
        rows, topk = topk_ids.shape
        # Identify experts routed by the last ~64 prompt tokens (ordered from the
        # final prompt token backwards so decode-adjacent tokens have top priority).
        tail_exps_ordered: list[int] = []
        if (
            not planned  # more of the prompt follows, not decode
            and topk_np is not None
            and topk_np.ndim == 2
            and topk_np.shape[0] > 0
        ):
            tail_rows = min(int(topk_np.shape[0]), 64)
            seen_tail: set[int] = set()
            for r_idx in range(int(topk_np.shape[0]) - 1, int(topk_np.shape[0]) - 1 - tail_rows, -1):
                for raw_e in topk_np[r_idx].tolist():
                    ei = int(raw_e)
                    if 0 <= ei < self.num_experts and ei not in seen_tail:
                        seen_tail.add(ei)
                        tail_exps_ordered.append(ei)

        def _promote_tail_experts(limit: int | None = None) -> None:
            if not tail_exps_ordered:
                return
            targets = tail_exps_ordered if limit is None else tail_exps_ordered[: max(0, int(limit))]
            for te in targets:
                ts = int(self.expert_to_slot_np[te])
                if ts >= 0 and int(p.slot_owner_layer[ts]) == self.view_id:
                    p.slot_probationary[ts] = False
                    p.slot_last_call[ts] = tick
                    if float(self.expert_scores[te]) < 1.0:
                        self.expert_scores[te] = 1.0
                    if float(p.slot_score[ts]) < 1.0:
                        p.slot_score[ts] = max(1.0, float(self.expert_scores[te]))

        slots = self.expert_to_slot_np[uniq]
        resident_exps = uniq[slots >= 0]
        cold_exps = uniq[slots < 0]
        if planned:  # what was read ahead and is used stays like any other expert
            p.slot_probationary[slots[slots >= 0]] = False
        plan_ws, ws_stage = _split_prefill_workspace(
            plan, rows, topk, topk_ids.dtype, workspace
        )

        def _run_single_wave_prefill(wait_w2_cb):
            if (
                out is None
                and allow_banded
                and getattr(plan, "can_run_banded", lambda *_: False)(rows)
                and _topk_valid_distinct(topk_np)
            ):
                bands = plan._default_bands
                run_band = plan.run_banded(
                    x,
                    topk_ids,
                    topk_weights,
                    self.weights,
                    workspace=plan_ws,
                    bands=bands,
                    expert_to_slot=self.expert_to_slot_gpu,
                    wait_w2=wait_w2_cb,
                    shared=shared,
                )

                def _banded_combine(start, stop, rows_out):
                    raise RuntimeError(
                        "banded deferred combine must run through project_exchange_banded"
                    )

                _banded_combine._sp_banded_run = run_band
                _banded_combine._sp_banded_count = bands
                return _banded_combine
            if (
                out is not None
                and direct_roce is None
                and out.dtype == torch.bfloat16
                and getattr(plan, "can_run_l2_ticket_direct", lambda *_: False)(rows)
                and _topk_valid_distinct(topk_np)
            ):
                return plan.run_l2_ticket_direct(
                    x,
                    topk_ids,
                    topk_weights,
                    self.weights,
                    out,
                    workspace=plan_ws,
                    shared=shared,
                    expert_to_slot=self.expert_to_slot_gpu,
                    wait_w2=wait_w2_cb,
                )
            return plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=plan_ws,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=wait_w2_cb,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        if cold_exps.size == 0:
            p.finish_read_ahead()  # for this layer: what it does not use
            p.touch_hits(
                self.view_id,
                resident_exps.astype(np.intp),
                slots.astype(np.intp),
                is_prefill=True,
                tick=tick,
            )
            _promote_tail_experts()
            self.hits += int(resident_exps.size)
            res0 = _run_single_wave_prefill(None)
            if rows >= 1024 and not self.nowait_decode:
                p.prefetch_next_target_hotlist_for_prefill(
                    self.view_id,
                    rows=rows,
                    protected_slots=set(int(s) for s in slots.tolist() if int(s) >= 0),
                )
            return res0

        n_target = (
            p.prefill_layers
            if planned
            else max(1, sum(1 for v in p.views if not v.nowait_decode))
        )
        nowait_reserved = sum(
            int(p.layer_min_floor[v.view_id]) for v in p.views if v.nowait_decode
        )
        fair_share = (
            max(1, open_slots // max(1, len(p.views)))
            if self.nowait_decode
            else max(16, (open_slots - nowait_reserved) // n_target)
        )
        prefill_wave = max(
            1,
            min(
                96,
                open_slots,
                max(1, fair_share // 2),
            ),
        )

        p._prefill_demand_depth += 1
        if p._mod is not None and hasattr(p._mod, "set_prefill_demand_depth"):
            p._mod.set_prefill_demand_depth(int(p._prefill_demand_depth))
        try:
            # Launching a layer in two parts costs less than a wait for more than a few experts.
            at_once = _wave_limit(
                prefill_wave, rows, resident_exps.size, planned, p, self.view_id
            )
            if int(cold_exps.size) <= at_once and int(uniq.size) <= open_slots:
                init_score = 0.50 if rows <= 128 else 0.20

                def _launch_shared_before_w13() -> None:
                    nonlocal shared
                    if callable(shared):
                        shared = shared()

                wait_w2 = self._ensure_demand_active(
                    uniq.tolist(),
                    is_prefill=True,
                    stream_synced=True,
                    tick=tick,
                    before_wait_w13=_launch_shared_before_w13,
                    prefill_init_score=init_score,
                )
                p.finish_read_ahead()  # for this layer: what it does not use
                _promote_tail_experts()
                if wait_w2 is not None and rows >= 1024 and not self.nowait_decode:
                    active_prot = {
                        int(self.expert_to_slot_np[int(e)])
                        for e in uniq.tolist()
                        if int(self.expert_to_slot_np[int(e)]) >= 0
                    }
                    sw_done = [False]

                    def _wait_w2_and_hotlist() -> None:
                        if sw_done[0]:
                            return
                        sw_done[0] = True
                        wait_w2()
                        p.prefetch_next_target_hotlist_for_prefill(
                            self.view_id,
                            rows=rows,
                            protected_slots=active_prot,
                        )

                    return _run_single_wave_prefill(_wait_w2_and_hotlist)
                return _run_single_wave_prefill(wait_w2)

            coming, coming_slots = p.claim_read_ahead(self, cold_exps, tick)
            safe_ids = topk_ids.clamp(min=0)
            valid_ids = topk_ids >= 0
            use_stripped = plan._uses_column_strips(rows)
            # Materialize combine_route_pos upfront before routed GEMM passes so
            # moe_combine_v41's pre-PDL-barrier preamble never overlaps torch.where.
            combine_route_pos = _make_combine_route_pos(
                topk_ids,
                valid_ids,
                p.arange_routes(rows * topk),
                plan,
                self.num_experts,
            )
            y_strips = None
            y_all = None
            if use_stripped:
                y_strips = (
                    ws_stage
                    if ws_stage is not None
                    else torch.empty(
                        (plan.num_strips, rows * topk, plan.strip_cols),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
            else:
                y_all = (
                    ws_stage
                    if ws_stage is not None
                    else torch.empty(
                        (rows * topk, plan.hidden),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
            if (
                self._prefill_events is None
                and self.device.type == "cuda"
                and torch.cuda.is_available()
            ):
                self._prefill_events = (torch.cuda.Event(), torch.cuda.Event())
            last_dispatch = None
            last_layout = None
            retain_cap = min(
                open_slots, max(fair_share, min(208, int(fair_share * 1.25)))
            )
            # Bound tail-64 retention strictly within retain_cap (favoring the most
            # recent prompt tokens) so streaming all experts of one layer never
            # starves other layers of their fair-share decode working set.
            tail_keep_budget = min(
                len(tail_exps_ordered), max(0, retain_cap - int(resident_exps.size))
            )
            tail_keep_set: set[int] = set(
                tail_exps_ordered[: min(len(tail_exps_ordered), retain_cap)]
            )
            if tail_exps_ordered and cold_exps.size > 0:
                cold_set = {int(e) for e in cold_exps.tolist()}
                tail_cold = [e for e in tail_exps_ordered if e in cold_set][
                    : max(prefill_wave, tail_keep_budget)
                ]
                tail_cold_set = set(tail_cold)
                non_tail_cold = [
                    int(e) for e in cold_exps.tolist() if int(e) not in tail_cold_set
                ]
                if tail_cold:
                    cold_exps = np.asarray(
                        non_tail_cold + list(reversed(tail_cold)), dtype=cold_exps.dtype
                    )

            if planned:
                # The likeliest to be used again last: a later wave takes the slots of the
                # least likely, so what is read first is what goes first.
                use = p.prefill_use[self.view_id, cold_exps]
                cold_exps = cold_exps[np.argsort(use, kind="stable")]

            if coming:  # they are the first wave, whatever else is in it
                self.hits += len(coming)
                self.lookahead_hits += len(coming)
                rest = cold_exps[~np.isin(cold_exps, coming)]
                cold_exps = np.concatenate([np.asarray(coming, dtype=cold_exps.dtype), rest])

            total_cold = int(cold_exps.size)

            def _tail_protected_slots() -> set[int]:
                if not tail_keep_set:
                    return set()
                max_prot = max(0, retain_cap - prefill_wave)
                if max_prot <= 0:
                    return set()
                prot: set[int] = set()
                for te in tail_exps_ordered:
                    if te not in tail_keep_set:
                        continue
                    ts = int(self.expert_to_slot_np[te])
                    if ts >= 0 and int(p.slot_owner_layer[ts]) == self.view_id:
                        prot.add(ts)
                        if len(prot) >= max_prot:
                            break
                return prot

            def _demote_excess_wave_slots(
                wave_slots: list[int], prior_active: int, *, is_final_wave: bool = False
            ) -> None:
                if planned:
                    return
                keep = max(0, retain_cap - prior_active)
                if is_final_wave and tail_keep_set:
                    tail_kept = 0
                    tail_budget_final = min(
                        len(wave_slots), max(keep, min(prefill_wave, retain_cap))
                    )
                    for s in wave_slots:
                        ow_e = int(p.slot_owner_expert[s])
                        if ow_e in tail_keep_set and tail_kept < tail_budget_final:
                            p.slot_probationary[s] = False
                            p.slot_last_call[s] = tick
                            if float(self.expert_scores[ow_e]) < 1.0:
                                self.expert_scores[ow_e] = 1.0
                            p.slot_score[s] = max(1.0, float(self.expert_scores[ow_e]))
                            tail_kept += 1
                        else:
                            p.slot_probationary[s] = True
                            p.slot_score[s] = 0.0
                    return
                if len(wave_slots) > keep:
                    for s in wave_slots[keep:]:
                        p.slot_probationary[s] = True
                        p.slot_score[s] = 0.0

            ping = 0
            prev_gpu_event: torch.cuda.Event | None = None
            prefetched_next: tuple[np.ndarray, list[int]] | None = None
            if coming:
                prefetched_next = (cold_exps[: len(coming)], coming_slots)

            if resident_exps.size > 0:
                hit_slots = slots[slots >= 0]
                self.prefill_windows += 1
                p.touch_hits(
                    self.view_id,
                    resident_exps.astype(np.intp),
                    hit_slots.astype(np.intp),
                    is_prefill=True,
                    tick=tick,
                )
                self.hits += int(resident_exps.size)

                def _read_first_wave() -> None:
                    nonlocal prefetched_next
                    avail_unprotected = max(0, open_slots - int(resident_exps.size))
                    wave0_len = min(prefill_wave, total_cold, avail_unprotected)
                    if wave0_len > len(coming):
                        batch0 = cold_exps[len(coming) : wave0_len]
                        fidx = self._ensure_file_registered()
                        alloc0_exps, wave0_slots = p.allocate_slots(
                            self.view_id,
                            batch0.tolist(),
                            protected_slots={*hit_slots.tolist(), *coming_slots},
                            is_prefill=True,
                            probationary=False,
                            stream_synced=True,
                            tick=tick,
                        )
                        if len(alloc0_exps) < batch0.size:
                            raise RuntimeError(
                                f"GlobalExpertSlotPool had only {len(alloc0_exps)}/{batch0.size} slots available"
                            )
                        self.misses += len(alloc0_exps)
                        f_arr0 = np.full(len(alloc0_exps), fidx, dtype=np.int32)
                        e_arr0 = np.asarray(alloc0_exps, dtype=np.int32)
                        s_arr0 = np.asarray(wave0_slots, dtype=np.int32)
                        p._mod.submit_pool_reads(
                            p._reader,
                            f_arr0.tobytes(),
                            e_arr0.tobytes(),
                            s_arr0.tobytes(),
                            False,
                        )
                        p._w2_pending = True
                        prefetched_next = (cold_exps[:wave0_len], [*coming_slots, *wave0_slots])

                # The GPU waits for this launch, and the drive for these reads, unless it is
                # still at what was read ahead. It is done before the kernels if it has few.
                kernels_first = bool(coming) or total_cold <= KERNELS_BEFORE_READS
                if not kernels_first:
                    _read_first_wave()
                mask_np = self._prefill_masks_host[ping].numpy()
                mask_np[:] = False
                mask_np[resident_exps] = True
                masked_ids = torch.where(
                    valid_ids & self._prefill_masks_gpu[ping][safe_ids], topk_ids, -1
                )
                if use_stripped:
                    assert y_strips is not None
                    last_dispatch, last_layout = plan.run_stripped_scatter(
                        x,
                        masked_ids,
                        topk_weights,
                        self.weights,
                        y_strips,
                        _scatter_valid_routes_bf16,
                        workspace=plan_ws,
                        expert_to_slot=self.expert_to_slot_gpu,
                        wait_w2=None,
                    )
                else:
                    last_dispatch, last_layout, y = plan.run_routed(
                        x,
                        masked_ids,
                        topk_weights,
                        self.weights,
                        workspace=plan_ws,
                        expert_to_slot=self.expert_to_slot_gpu,
                        wait_w2=None,
                    )
                    _scatter_valid_routes_bf16(
                        y, last_layout["route_pos"], y_all, plan.hidden
                    )
                if callable(shared):
                    shared = shared()
                if kernels_first:
                    _read_first_wave()
                if self._prefill_events is not None:
                    ev0 = self._prefill_events[ping]
                    ev0.record()
                    prev_gpu_event = ev0
                elif self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.current_stream(self.device).synchronize()
                ping ^= 1

            batch_start = 0
            while batch_start < total_cold:
                if prefetched_next is not None:
                    batch_arr, cur_wave_slots = prefetched_next
                    prefetched_next = None
                    step_len = int(batch_arr.size)
                    self.prefill_windows += 1
                    p.wait_role(p._mod.ROLE_W13)
                else:
                    if prev_gpu_event is not None:
                        prev_gpu_event.synchronize()
                        prev_gpu_event = None
                    step_len = min(prefill_wave, total_cold - batch_start)
                    batch_arr = cold_exps[batch_start : batch_start + step_len]
                    self.prefill_windows += 1
                    fidx = self._ensure_file_registered()
                    tail_prot = _tail_protected_slots()
                    if len(tail_prot) + step_len > open_slots:
                        tail_prot = set()
                    alloc_exps, cur_wave_slots = p.allocate_slots(
                        self.view_id,
                        batch_arr.tolist(),
                        protected_slots=tail_prot if tail_prot else None,
                        is_prefill=True,
                        probationary=False,
                        stream_synced=True,
                        tick=tick,
                    )
                    if len(alloc_exps) < step_len:
                        raise RuntimeError(
                            f"GlobalExpertSlotPool had only {len(alloc_exps)}/{step_len} slots available"
                        )
                    self.misses += len(alloc_exps)
                    f_arr = np.full(len(alloc_exps), fidx, dtype=np.int32)
                    e_arr = np.asarray(alloc_exps, dtype=np.int32)
                    s_arr = np.asarray(cur_wave_slots, dtype=np.int32)
                    p._mod.submit_pool_reads(
                        p._reader,
                        f_arr.tobytes(),
                        e_arr.tobytes(),
                        s_arr.tobytes(),
                        False,
                    )
                    p._w2_pending = True
                    p.wait_role(p._mod.ROLE_W13)

                next_start = batch_start + step_len
                next_prefetched_box: list[tuple[np.ndarray, list[int]] | None] = [None]
                wait_done = [False]
                prev_ev_box: list[torch.cuda.Event | None] = [prev_gpu_event]

                def _wait_w2_and_prefetch_next() -> None:
                    if wait_done[0]:
                        return
                    wait_done[0] = True
                    if p._w2_pending:
                        p.wait_role(p._mod.ROLE_W2)
                        p._w2_pending = False
                        p.poll_completed_bg()
                    if next_start < total_cold:
                        if prev_ev_box[0] is not None:
                            prev_ev_box[0].synchronize()
                            prev_ev_box[0] = None
                        prot_next = set(cur_wave_slots)
                        avail_for_next = max(0, open_slots - len(prot_next))
                        next_len = min(
                            prefill_wave, total_cold - next_start, avail_for_next
                        )
                        if next_len > 0:
                            tail_p = _tail_protected_slots()
                            if (
                                tail_p
                                and len(prot_next | tail_p) + next_len <= open_slots
                            ):
                                prot_next = prot_next | tail_p
                            next_batch = cold_exps[next_start : next_start + next_len]
                            fidx_n = self._ensure_file_registered()
                            alloc_next_exps, next_wave_slots = p.allocate_slots(
                                self.view_id,
                                next_batch.tolist(),
                                protected_slots=prot_next,
                                is_prefill=True,
                                probationary=False,
                                stream_synced=True,
                                tick=tick,
                            )
                            if len(alloc_next_exps) < next_len:
                                raise RuntimeError(
                                    f"GlobalExpertSlotPool had only {len(alloc_next_exps)}/{next_len} slots available"
                                )
                            self.misses += len(alloc_next_exps)
                            f_arr_n = np.full(
                                len(alloc_next_exps), fidx_n, dtype=np.int32
                            )
                            e_arr_n = np.asarray(alloc_next_exps, dtype=np.int32)
                            s_arr_n = np.asarray(next_wave_slots, dtype=np.int32)
                            p._mod.submit_pool_reads(
                                p._reader,
                                f_arr_n.tobytes(),
                                e_arr_n.tobytes(),
                                s_arr_n.tobytes(),
                                False,
                            )
                            p._w2_pending = True
                            next_prefetched_box[0] = (next_batch, next_wave_slots)
                    elif not self.nowait_decode:
                        if prev_ev_box[0] is not None:
                            prev_ev_box[0].synchronize()
                            prev_ev_box[0] = None
                        p.prefetch_next_target_hotlist_for_prefill(
                            self.view_id,
                            rows=rows,
                            protected_slots=set(cur_wave_slots),
                        )

                mask_np = self._prefill_masks_host[ping].numpy()
                mask_np[:] = False
                mask_np[batch_arr] = True
                masked_ids = torch.where(
                    valid_ids & self._prefill_masks_gpu[ping][safe_ids], topk_ids, -1
                )
                if use_stripped:
                    assert y_strips is not None
                    last_dispatch, last_layout = plan.run_stripped_scatter(
                        x,
                        masked_ids,
                        topk_weights,
                        self.weights,
                        y_strips,
                        _scatter_valid_routes_bf16,
                        workspace=plan_ws,
                        expert_to_slot=self.expert_to_slot_gpu,
                        wait_w2=_wait_w2_and_prefetch_next,
                    )
                else:
                    last_dispatch, last_layout, y = plan.run_routed(
                        x,
                        masked_ids,
                        topk_weights,
                        self.weights,
                        workspace=plan_ws,
                        expert_to_slot=self.expert_to_slot_gpu,
                        wait_w2=_wait_w2_and_prefetch_next,
                    )
                    _scatter_valid_routes_bf16(
                        y, last_layout["route_pos"], y_all, plan.hidden
                    )
                _wait_w2_and_prefetch_next()
                is_final_wave = next_start >= total_cold
                _demote_excess_wave_slots(
                    cur_wave_slots,
                    int(resident_exps.size) + batch_start,
                    is_final_wave=is_final_wave,
                )
                prefetched_next = next_prefetched_box[0]
                if self._prefill_events is not None:
                    cur_ev = self._prefill_events[ping]
                    cur_ev.record()
                    prev_gpu_event = cur_ev
                else:
                    prev_gpu_event = None
                    if (
                        next_start < total_cold
                        and self.device.type == "cuda"
                        and torch.cuda.is_available()
                    ):
                        torch.cuda.current_stream(self.device).synchronize()
                ping ^= 1
                batch_start = next_start

            _promote_tail_experts(limit=retain_cap)
            assert last_dispatch is not None and last_layout is not None
            if callable(shared):
                shared = shared()
            if out is not None and shared is not None:
                from spark_ds41.model.kernels import wait_shared_rows

                wait_shared_rows()
            combine_layout = {
                "route_pos": combine_route_pos,
                "layout_weights": last_layout["layout_weights"],
            }
            if use_stripped:
                assert y_strips is not None
                assert direct_roce is None, (
                    "multi-strip combine cannot ring direct_roce num_strips times"
                )
                if out is not None:
                    for strip_idx in range(plan.num_strips):
                        last_dispatch.combine(
                            y_strips[strip_idx],
                            combine_layout,
                            out,
                            shared=shared,
                            col_offset=strip_idx * plan.strip_cols,
                        )
                    return out

                def combine_stripped(
                    start: int, stop: int, rows_out: torch.Tensor
                ) -> None:
                    for strip_idx in range(plan.num_strips):
                        last_dispatch.combine(
                            y_strips[strip_idx],
                            combine_layout,
                            rows_out,
                            shared=shared,
                            start=start,
                            stop=stop,
                            col_offset=strip_idx * plan.strip_cols,
                        )

                return combine_stripped
            if out is not None:
                return last_dispatch.combine(
                    y_all,
                    combine_layout,
                    out,
                    shared=shared,
                    **(
                        {"direct_roce": direct_roce}
                        if direct_roce is not None
                        else {}
                    ),
                )

            def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
                last_dispatch.combine(
                    y_all,
                    combine_layout,
                    rows_out,
                    shared=shared,
                    start=start,
                    stop=stop,
                )

            return combine
        finally:
            p._prefill_demand_depth = max(0, p._prefill_demand_depth - 1)
            if p._mod is not None and hasattr(p._mod, "set_prefill_demand_depth"):
                p._mod.set_prefill_demand_depth(int(p._prefill_demand_depth))

    def _start_first_read(self, miss_bytes: bytes) -> None:
        """Send the first read of a decode layer. The drive sets the pace of a layer with a
        missing expert, so this comes before the choice of the slots."""
        p = self.pool
        fidx = self._ensure_file_registered()
        for e in np.frombuffer(miss_bytes, dtype=np.int32).tolist():
            if (self.view_id, e) not in p.bg_inflight_map:
                p._mod.start_first_half(p._reader, fidx, e)
                return

    def _read_missing(
        self, miss_bytes: bytes, hit_bytes: bytes, tick: int
    ) -> tuple[list[int], set[int]]:
        """Choose slots for a decode layer's missing experts and read them.

        ``hit_bytes`` names the slots of the experts in memory, which stay. Returns the
        experts that no guess had asked for, and the slots of all missing experts.
        """
        p = self.pool
        experts = np.frombuffer(miss_bytes, dtype=np.int32).tolist()
        coming: list[int] = []  # slots of the guesses that are still on their way
        if p.bg_inflight_map:
            unasked: list[int] = []
            for e in experts:
                key = (self.view_id, e)
                slot = p.bg_inflight_map.pop(key, None)
                if slot is None:
                    unasked.append(e)
                    continue
                p.bg_slot_to_key.pop(slot, None)
                p._bg_prev_owner.pop(slot, None)
                p.bg_demand_set.discard(key)
                p._set_owner(slot, self.view_id, e)
                p.slot_probationary[slot] = False
                p.slot_alloc_tick[slot] = tick
                self.expert_scores[e] = min(
                    p.max_score, float(self.expert_scores[e]) + 1.0
                )
                p.slot_score[slot] = float(self.expert_scores[e])
                p.slot_last_call[slot] = tick
                coming.append(slot)
            experts = unasked
        fidx = self._ensure_file_registered()
        promoted = np.asarray(coming, dtype=np.int32).tobytes()
        slots: list[int] = []
        if experts:
            wanted = len(experts)
            experts, slots = p.allocate_slots(
                self.view_id,
                experts,
                protected_slots=np.frombuffer(hit_bytes + promoted, dtype=np.int32),
                is_prefill=False,
                probationary=False,
                stream_synced=True,
                tick=tick,
            )
            if len(experts) < wanted:
                raise RuntimeError(
                    f"GlobalExpertSlotPool had only {len(experts)}/{wanted} slots available"
                )
        p._mod.submit_pool_reads(
            p._reader,
            np.full(len(slots), fidx, dtype=np.int32).tobytes(),
            np.asarray(experts, dtype=np.int32).tobytes(),
            np.asarray(slots, dtype=np.int32).tobytes(),
            False,
            promoted,
            READS_BEFORE_LAUNCH_BYTES,
        )
        p._w2_pending = True
        self.misses += len(experts)
        self.hits += len(coming)
        self.lookahead_hits += len(coming)
        return experts, {*slots, *coming}

    def _run_resident_first_decode_fast(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None,
        shared,
        tick: int,
        *,
        next_lookahead=None,
        lookahead_hidden: torch.Tensor | None = None,
        pre_staged_topk: bool = False,
        pre_staged_la_rows: int = 0,
        direct_roce=None,
    ):
        p = self.pool
        rows, topk = topk_ids.shape
        n_elem = rows * topk
        is_i64 = topk_ids.dtype == torch.int64

        t_sync0 = time.perf_counter_ns()
        if is_i64:
            stage_host = p._topk_stage_i64_host
            stage_gpu = p._topk_stage_i64_gpu
            hit_host = self._hit_i64_host
            miss_host = self._miss_i64_host
        else:
            stage_host = p._topk_stage_i32_host
            stage_gpu = p._topk_stage_i32_gpu
            hit_host = self._hit_i32_host
            miss_host = self._miss_i32_host
        assert stage_host is not None and stage_gpu is not None
        if topk_ids.is_cuda:
            if not pre_staged_topk:
                stage_gpu[:n_elem].copy_(topk_ids.reshape(-1), non_blocking=True)
                if (
                    pre_staged_la_rows <= 0
                    and next_lookahead is not None
                    and lookahead_hidden is not None
                    and p.lookahead_cap > 0
                ):
                    enq_cap = getattr(next_lookahead[0], "enqueue_captured_gpu", None)
                    if callable(enq_cap):
                        la_max_rows = max(24, int(p.prefill_protect_rows))
                        pre_staged_la_rows = int(
                            enq_cap(lookahead_hidden, max_pred_rows=la_max_rows)
                        )
            p.mark_stream()
            if getattr(shared, "_is_deferred_shared_fn", False):
                # It does not need the routes. Behind the mark, so the host does not wait for
                # it: the GPU computes it while the host reads the routes. Ahead of the
                # copies of guesses, which the stream may have to wait for.
                shared = shared()
        else:
            stage_host[:n_elem].copy_(topk_ids.reshape(-1))
        if not p._w2_pending:
            # While the GPU computes the routes, do what does not need them. The wait sends
            # the guesses that are still queued, as long as they are in time.
            p.poll_completed_bg(send=False)
        if topk_ids.is_cuda:
            p.wait_stream(marked=True)
        p.host_sync_ns += time.perf_counter_ns() - t_sync0
        if p.lent_slots > 0:
            p.return_scratch()

        t_host0 = time.perf_counter_ns()
        io_wait_ns = 0

        def first_launch() -> None:
            p.host_to_launch_ns += time.perf_counter_ns() - t_host0 - io_wait_ns

        if p._pending_nowait_live_rows > 0:
            p.drain_captured_nowait_views(stream_synced=True, tick=tick)

        if p._w2_pending:
            tw0 = time.perf_counter_ns()
            p.wait_role(p._mod.ROLE_ALL)
            io_wait_ns += time.perf_counter_ns() - tw0
            p._w2_pending = False
        # What has arrived counts as resident. Nothing is sent before the layer has asked for
        # its own experts: a queued guess may be one of them, or outdated by these routes.
        p.poll_completed_bg(send=False)

        split_res = p._mod.decode_split_routes(
            int(stage_host.data_ptr()),
            int(n_elem),
            1 if is_i64 else 0,
            int(self.num_experts),
            int(self.expert_to_slot_host.data_ptr()),
            int(hit_host.data_ptr()),
            int(miss_host.data_ptr()),
            int(self._combine_pos_host.data_ptr()),
            int(p.slot_probationary.ctypes.data),
            int(p.slot_last_call.ctypes.data),
            int(p.slot_score.ctypes.data),
            int(self.expert_scores.ctypes.data),
            int(tick),
            float(p.max_score),
            int(topk),
            int(p.total_slots),
        )
        if len(split_res) >= 8:
            (
                n_hits,
                n_misses,
                la_promoted,
                max_live_row,
                miss_bytes,
                hit_bytes,
                live_row_lo,
                live_row_hi,
            ) = split_res[:8]
            live_row_mask = (int(live_row_hi) << 64) | int(live_row_lo)
        elif len(split_res) == 7:
            (
                n_hits,
                n_misses,
                la_promoted,
                max_live_row,
                miss_bytes,
                hit_bytes,
                live_row_lo,
            ) = split_res
            live_row_mask = int(live_row_lo)
        else:
            (
                n_hits,
                n_misses,
                la_promoted,
                max_live_row,
                miss_bytes,
                hit_bytes,
            ) = split_res
            live_row_mask = (1 << min(128, max(0, int(max_live_row)))) - 1
        if n_misses > 0:
            self._start_first_read(miss_bytes)
            if p.pair_gain is not None:
                ids = stage_host.numpy()[:n_elem].reshape(rows, topk)
                p.update_pair_gain(self.view_id, ids, count=False)
                p.hold_copied_text(self.view_id)
            raw_misses, miss_slots = self._read_missing(miss_bytes, hit_bytes, tick)

        def count_routes() -> None:
            """What the choice of the slots does not need. Runs when the layer's first
            read and first kernels are on their way, before the next layer's guesses."""
            routes = stage_host.numpy()[:n_elem]
            if p.pair_gain is not None:
                # Without a miss nothing was weighed yet: only later layers' victims need it.
                p.update_pair_gain(
                    self.view_id,
                    routes.reshape(rows, topk),
                    weigh=n_misses == 0,
                    weighed=n_misses > 0,
                )
                if n_misses == 0:
                    p.hold_copied_text(self.view_id)
            if p.counts_prompt:
                p.count_prompt_experts(self.view_id, routes)
            p.keep_copied_text(self.view_id, routes.reshape(rows, topk))
            self.hits += int(n_hits)
            self.lookahead_hits += int(la_promoted)
            if p._guess is not None:
                p._mod.learn_guess(
                    p._guess,
                    self.view_id,
                    int(tick),
                    int(stage_host.data_ptr()),
                    1 if is_i64 else 0,
                    rows,
                    topk,
                )
            if self._last_la_grid is not None:
                la_r, la_g = self._last_la_grid
                self._last_la_grid = None
                if max_live_row > 0:
                    actual_set = {v for v in routes[: max_live_row * topk].tolist() if v >= 0}
                    p.record_la_outcomes(
                        la_r, la_g, actual_set, live_row_mask=int(live_row_mask)
                    )

        if n_hits == 0 and n_misses == 0:
            count_routes()
            if self.file_idx >= 0:
                p.cancel_stale_bg_for_view(self.file_idx, tick)
            if p.priority_io:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=None,
                    stream_synced=True,
                )
            p.host_route_evict_ns += max(
                0, (time.perf_counter_ns() - t_host0) - io_wait_ns
            )
            first_launch()
            return plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        if n_misses == 0:
            if self.file_idx >= 0:
                p.cancel_stale_bg_for_view(self.file_idx, tick)
            hit_prot = set(np.frombuffer(hit_bytes, dtype=np.int32).tolist())
            la_sub = 0
            la_ticket = None
            looks_ahead = next_lookahead is not None and p.lookahead_cap > 0
            if looks_ahead and pre_staged_la_rows <= 0:
                la_ticket = self._enqueue_coordinated_lookahead_gpu(
                    None,
                    next_lookahead,
                    lookahead_hidden,
                    live_rows_hint=max_live_row,
                    live_row_mask=int(live_row_mask),
                )
            first_launch()
            res = plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            count_routes()
            if looks_ahead and pre_staged_la_rows > 0:
                # After the launch, because starting reads takes time. The kernels under way
                # read only slots that are protected here.
                la_sub = self._submit_pre_synced_lookahead(
                    next_lookahead,
                    live_rows=max_live_row,
                    pre_staged_la_rows=pre_staged_la_rows,
                    tick=tick,
                    protected_slots=hit_prot,
                    live_row_mask=int(live_row_mask),
                )
            if la_ticket is not None:
                _la_cap, _la_inf = p.scaled_lookahead_budget(
                    max_live_row, behind_demand=False
                )
                la_sub = self._finish_coordinated_lookahead_cpu(
                    la_ticket,
                    cap=_la_cap if p.priority_io else p.lookahead_cap,
                    allow_behind_demand=False,
                    max_bg_inflight=_la_inf,
                )
            if la_sub == 0:
                p.poll_completed_bg()  # starts the background reads that are still queued
            if p.priority_io and la_sub == 0:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=hit_prot,
                    stream_synced=True,
                )
            p.host_route_evict_ns += max(
                0, (time.perf_counter_ns() - t_host0) - io_wait_ns
            )
            return res

        if n_hits == 0:
            if self.file_idx >= 0:
                p.cancel_stale_bg_for_view(self.file_idx, tick)

            la_ticket = None
            if (
                next_lookahead is not None
                and p.lookahead_cap > 0
                and pre_staged_la_rows <= 0
            ):
                la_ticket = self._enqueue_coordinated_lookahead_gpu(
                    None,
                    next_lookahead,
                    lookahead_hidden,
                    live_rows_hint=max_live_row,
                    live_row_mask=int(live_row_mask),
                )
            if callable(shared):
                shared = shared()

            count_routes()
            if next_lookahead is not None and p.lookahead_cap > 0:
                if pre_staged_la_rows > 0:
                    self._submit_pre_synced_lookahead(
                        next_lookahead,
                        live_rows=max_live_row,
                        pre_staged_la_rows=pre_staged_la_rows,
                        tick=tick,
                        protected_slots=miss_slots,
                        live_row_mask=int(live_row_mask),
                    )
                elif la_ticket is not None:
                    _la_cap, _la_inf = p.scaled_lookahead_budget(
                        max_live_row, behind_demand=True
                    )
                    self._finish_coordinated_lookahead_cpu(
                        la_ticket,
                        cap=_la_cap,
                        allow_behind_demand=bool(raw_misses),
                        max_bg_inflight=_la_inf,
                    )

            wait_w2_0: Callable[[], None] | None = None
            if p._w2_pending:
                tw0 = time.perf_counter_ns()
                p.wait_role(p._mod.ROLE_W13)
                io_wait_ns += time.perf_counter_ns() - tw0

                def _wait_w2_only() -> None:
                    if p._w2_pending:
                        p.wait_role(p._mod.ROLE_W2)
                        p._w2_pending = False

                wait_w2_0 = _wait_w2_only

            p.host_route_evict_ns += max(
                0, (time.perf_counter_ns() - t_host0) - io_wait_ns
            )
            res = plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=wait_w2_0,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            p.poll_completed_bg()  # starts the background reads that are still queued
            if p.priority_io and next_lookahead is None and not p._w2_pending:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=miss_slots,
                    stream_synced=True,
                )
            return res

        if is_i64:
            hit_ids = self._hit_i64_gpu[:n_elem].view(rows, topk)
            miss_ids = self._miss_i64_gpu[:n_elem].view(rows, topk)
        else:
            hit_ids = self._hit_i32_gpu[:n_elem].view(rows, topk)
            miss_ids = self._miss_i32_gpu[:n_elem].view(rows, topk)
        if not getattr(plan._dispatch_for(rows, topk_ids.dtype), "sort_descending", True):
            _fill_combine_pos_np(
                self._combine_pos_np,
                stage_host.numpy()[:n_elem].reshape(rows, topk),
                self._arange_pos_np,
                plan,
                self.num_experts,
                topk_ids.dtype,
            )
        combine_route_pos = self._combine_pos_gpu[:n_elem].view(rows, topk)

        if self.file_idx >= 0:
            p.cancel_stale_bg_for_view(self.file_idx, tick)

        la_ticket = None
        if (
            next_lookahead is not None
            and p.lookahead_cap > 0
            and pre_staged_la_rows <= 0
        ):
            la_ticket = self._enqueue_coordinated_lookahead_gpu(
                None,
                next_lookahead,
                lookahead_hidden,
                live_rows_hint=max_live_row,
                live_row_mask=int(live_row_mask),
            )

        use_tilelang_routes = (
            _HAS_TILELANG_OFFLOAD
            and out is not None
            and p._y_all_decode_buf is not None
            and n_elem <= p._y_all_decode_buf.shape[0]
            and plan.hidden == p._y_all_decode_buf.shape[1]
        )

        first_launch()
        _, layout0, y0 = plan.run_routed(
            x,
            hit_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=None,
        )
        if use_tilelang_routes:
            y_all = p._y_all_decode_buf[:n_elem]
            _tilelang_offload.copy_valid_routes(
                y0,
                layout0["route_pos"],
                y_all,
                plan.hidden,
            )
        else:
            safe_src0 = layout0["route_pos"].reshape(-1).clamp(min=0).to(torch.long)
            y_all = y0.index_select(0, safe_src0)
        if callable(shared):
            shared = shared()

        count_routes()
        prot_all = miss_slots.union(np.frombuffer(hit_bytes, dtype=np.int32).tolist())
        if next_lookahead is not None and p.lookahead_cap > 0:
            if pre_staged_la_rows > 0:
                self._submit_pre_synced_lookahead(
                    next_lookahead,
                    live_rows=max_live_row,
                    pre_staged_la_rows=pre_staged_la_rows,
                    tick=tick,
                    protected_slots=prot_all,
                    live_row_mask=int(live_row_mask),
                )
            elif la_ticket is not None:
                self._finish_coordinated_lookahead_cpu(
                    la_ticket,
                    cap=min(2, p.lookahead_cap),
                    allow_behind_demand=bool(raw_misses),
                    max_bg_inflight=4,
                )

        wait_w2: Callable[[], None] | None = None
        if p._w2_pending:
            tw0 = time.perf_counter_ns()
            p.wait_role(p._mod.ROLE_W13)
            io_wait_ns += time.perf_counter_ns() - tw0

            def _wait_w2() -> None:
                if p._w2_pending:
                    p.wait_role(p._mod.ROLE_W2)
                    p._w2_pending = False

            wait_w2 = _wait_w2

        p.host_route_evict_ns += max(
            0, (time.perf_counter_ns() - t_host0) - io_wait_ns
        )

        dispatch1, layout1, y1 = plan.run_routed(
            x,
            miss_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=wait_w2,
        )
        if use_tilelang_routes:
            _tilelang_offload.copy_valid_routes(
                y1,
                layout1["route_pos"],
                y_all,
                plan.hidden,
            )
        else:
            flat_pos1 = layout1["route_pos"].reshape(-1)
            safe_src1 = flat_pos1.clamp(min=0).to(torch.long)
            y_all = torch.where(
                (flat_pos1 >= 0).unsqueeze(1), y1.index_select(0, safe_src1), y_all
            )

        combine_layout = {
            "route_pos": combine_route_pos,
            "layout_weights": layout1["layout_weights"],
        }
        if out is not None:
            res = dispatch1.combine(
                y_all,
                combine_layout,
                out,
                shared=shared,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            p.poll_completed_bg()  # starts the background reads that are still queued
            if p.priority_io and next_lookahead is None and not p._w2_pending:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=prot_all,
                    stream_synced=True,
                )
            return res

        def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
            dispatch1.combine(
                y_all, combine_layout, rows_out, shared=shared, start=start, stop=stop
            )

        return combine

    def _run_resident_first_decode(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_np: np.ndarray,
        topk_weights: torch.Tensor,
        uniq: np.ndarray,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None,
        shared,
        tick: int,
        *,
        t_host0: int | None = None,
        next_lookahead=None,
        lookahead_hidden: torch.Tensor | None = None,
        direct_roce=None,
    ):
        p = self.pool
        if t_host0 is None:
            t_host0 = time.perf_counter_ns()
        io_wait_ns = 0
        if p._w2_pending:
            tw0 = time.perf_counter_ns()
            p.wait_role(p._mod.ROLE_ALL)
            io_wait_ns += time.perf_counter_ns() - tw0
            p._w2_pending = False
        p.poll_completed_bg()

        rows, topk = topk_ids.shape
        slots = self.expert_to_slot_np[uniq]
        hit_mask = slots >= 0
        hit_exps = uniq[hit_mask]
        miss_exps = uniq[~hit_mask]

        if hit_exps.size == 0 or miss_exps.size == 0:
            la_ticket = (
                self._enqueue_coordinated_lookahead_gpu(
                    topk_np, next_lookahead, lookahead_hidden
                )
                if next_lookahead is not None and p.lookahead_cap > 0
                else None
            )
            if miss_exps.size == 0:
                wait_w2 = self._ensure_demand_active(
                    uniq.tolist(), is_prefill=False, stream_synced=True, tick=tick
                )
                res = plan.run(
                    x,
                    topk_ids,
                    topk_weights,
                    self.weights,
                    out,
                    workspace=workspace,
                    shared=shared,
                    expert_to_slot=self.expert_to_slot_gpu,
                    wait_w2=wait_w2,
                    **({"direct_roce": direct_roce} if direct_roce is not None else {}),
                )
                la_sub = 0
                if la_ticket is not None:
                    la_sub = self._finish_coordinated_lookahead_cpu(
                        la_ticket,
                        cap=(
                            min(3, p.lookahead_cap)
                            if p.priority_io
                            else p.lookahead_cap
                        ),
                        allow_behind_demand=False,
                        max_bg_inflight=3 if p.priority_io else 6,
                    )
                if p.priority_io and la_sub == 0:
                    p.drain_deferred_nowait_if_idle(
                        max_inflight=2,
                        protected_slots=set(slots[hit_mask].tolist()),
                        stream_synced=True,
                    )
                p.host_route_evict_ns += max(
                    0, (time.perf_counter_ns() - t_host0) - io_wait_ns
                )
                return res

            shared_box = [shared]

            def _launch_shared_before_wait() -> None:
                if callable(shared_box[0]):
                    shared_box[0] = shared_box[0]()

            tw_before = int(
                dict(p._mod.stats(p._reader)).get("w13_wait_ns", 0)
                if p._reader is not None
                else 0
            )
            wait_w2 = self._ensure_demand_active(
                uniq.tolist(),
                is_prefill=False,
                stream_synced=True,
                tick=tick,
                before_wait_w13=_launch_shared_before_wait,
            )
            tw_after = int(
                dict(p._mod.stats(p._reader)).get("w13_wait_ns", 0)
                if p._reader is not None
                else 0
            )
            io_wait_ns += max(0, tw_after - tw_before)
            shared = shared_box[0]
            if la_ticket is not None:
                if p.priority_io:
                    if miss_exps.size <= 1:
                        self._finish_coordinated_lookahead_cpu(
                            la_ticket,
                            cap=min(1, p.lookahead_cap),
                            allow_behind_demand=True,
                            max_bg_inflight=2,
                        )
                else:
                    la_cap = (
                        min(2, p.lookahead_cap)
                        if miss_exps.size <= 1
                        else min(1, p.lookahead_cap)
                    )
                    self._finish_coordinated_lookahead_cpu(
                        la_ticket,
                        cap=la_cap,
                        allow_behind_demand=True,
                        max_bg_inflight=6,
                    )
            p.host_route_evict_ns += max(
                0, (time.perf_counter_ns() - t_host0) - io_wait_ns
            )
            res = plan.run(
                x,
                topk_ids,
                topk_weights,
                self.weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=wait_w2,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            if p.priority_io and next_lookahead is None and not p._w2_pending:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots={
                        int(self.expert_to_slot_np[int(e)])
                        for e in uniq.tolist()
                        if int(self.expert_to_slot_np[int(e)]) >= 0
                    },
                    stream_synced=True,
                )
            return res

        n_elem = rows * topk
        if n_elem <= self._fast_decode_cap and topk_ids.dtype in (
            torch.int32,
            torch.int64,
        ):
            flat_np = topk_np.reshape(-1)
            valid_np = flat_np >= 0
            safe_np = np.where(valid_np, flat_np, 0)
            is_hit_np = valid_np & (self.expert_to_slot_np[safe_np] >= 0)
            if topk_ids.dtype == torch.int32:
                self._hit_i32_np[:n_elem] = np.where(is_hit_np, flat_np, -1)
                self._miss_i32_np[:n_elem] = np.where(
                    valid_np & (~is_hit_np), flat_np, -1
                )
                hit_ids = self._hit_i32_gpu[:n_elem].view(rows, topk)
                miss_ids = self._miss_i32_gpu[:n_elem].view(rows, topk)
            else:
                self._hit_i64_np[:n_elem] = np.where(is_hit_np, flat_np, -1)
                self._miss_i64_np[:n_elem] = np.where(
                    valid_np & (~is_hit_np), flat_np, -1
                )
                hit_ids = self._hit_i64_gpu[:n_elem].view(rows, topk)
                miss_ids = self._miss_i64_gpu[:n_elem].view(rows, topk)
            _fill_combine_pos_np(
                self._combine_pos_np,
                topk_np,
                self._arange_pos_np,
                plan,
                self.num_experts,
                topk_ids.dtype,
            )
            combine_route_pos = self._combine_pos_gpu[:n_elem].view(rows, topk)
        else:
            mask_np = self._batch_mask_host.numpy()
            mask_np[:] = False
            mask_np[hit_exps] = True
            safe_ids = topk_ids.clamp(min=0)
            valid_ids = topk_ids >= 0
            is_hit = valid_ids & self._batch_mask_gpu[safe_ids]
            hit_ids = torch.where(is_hit, topk_ids, -1)
            miss_ids = torch.where(valid_ids & (~is_hit), topk_ids, -1)
            combine_route_pos = _make_combine_route_pos(
                topk_ids,
                valid_ids,
                p.arange_routes(n_elem),
                plan,
                self.num_experts,
            )

        hit_slots = slots[hit_mask]
        for s in hit_slots:
            if p.slot_probationary[s]:
                p.slot_probationary[s] = False
                self.lookahead_hits += 1
        p.touch_hits(
            self.view_id,
            hit_exps.astype(np.intp),
            hit_slots.astype(np.intp),
            is_prefill=False,
            tick=tick,
        )
        self.hits += int(hit_exps.size)

        # Resolve any misses that already have background DMA in flight vs raw misses.
        raw_misses: list[int] = []
        bg_wait_slots: list[tuple[int, int]] = []
        for ei in miss_exps.tolist():
            bg_key = (self.view_id, int(ei))
            if bg_key in p.bg_inflight_map:
                bg_slot = p.bg_inflight_map.pop(bg_key)
                p.bg_slot_to_key.pop(bg_slot, None)
                p._bg_prev_owner.pop(bg_slot, None)
                # The next layer's lookahead excludes this view. Reserve the
                # slot now so a completion during the hit pass cannot make it a
                # victim. The miss pass still waits for the read before use.
                p._set_owner(bg_slot, self.view_id, int(ei))
                bg_wait_slots.append((int(ei), bg_slot))
                p.bg_demand_set.discard(bg_key)
                self.lookahead_hits += 1
                self.hits += 1
            else:
                self.misses += 1
                raw_misses.append(int(ei))

        miss_slots_allocated: list[int] = []
        if raw_misses:
            fidx = self._ensure_file_registered()
            protected = set(hit_slots.tolist()) | {s for _, s in bg_wait_slots}
            alloc_exps, miss_slots_allocated = p.allocate_slots(
                self.view_id,
                raw_misses,
                protected_slots=protected,
                is_prefill=False,
                probationary=False,
                stream_synced=True,
                tick=tick,
            )
            if len(alloc_exps) < len(raw_misses):
                raise RuntimeError(
                    f"GlobalExpertSlotPool had only {len(alloc_exps)}/{len(raw_misses)} slots available"
                )
            f_arr = np.full(len(alloc_exps), fidx, dtype=np.int32)
            e_arr = np.asarray(alloc_exps, dtype=np.int32)
            s_arr = np.asarray(miss_slots_allocated, dtype=np.int32)
            p._mod.submit_pool_reads(
                p._reader, f_arr.tobytes(), e_arr.tobytes(), s_arr.tobytes(), False
            )
            p._w2_pending = True

        la_ticket = (
            self._enqueue_coordinated_lookahead_gpu(
                topk_np, next_lookahead, lookahead_hidden
            )
            if next_lookahead is not None and p.lookahead_cap > 0
            else None
        )

        use_tilelang_routes = (
            _HAS_TILELANG_OFFLOAD
            and out is not None
            and p._y_all_decode_buf is not None
            and n_elem <= p._y_all_decode_buf.shape[0]
            and plan.hidden == p._y_all_decode_buf.shape[1]
        )

        # Pass 0: launch resident hit experts + shared asynchronously right behind
        # the 12-us lookahead kernel while NVMe transfers w13 for raw_misses.
        _, layout0, y0 = plan.run_routed(
            x,
            hit_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=None,
        )
        if use_tilelang_routes:
            y_all = p._y_all_decode_buf[:n_elem]
            _tilelang_offload.copy_valid_routes(
                y0,
                layout0["route_pos"],
                y_all,
                plan.hidden,
            )
        else:
            safe_src0 = layout0["route_pos"].reshape(-1).clamp(min=0).to(torch.long)
            y_all = y0.index_select(0, safe_src0)
        if callable(shared):
            shared = shared()

        if la_ticket is not None:
            if not raw_misses:
                self._finish_coordinated_lookahead_cpu(
                    la_ticket,
                    cap=(
                        min(3, p.lookahead_cap)
                        if p.priority_io
                        else p.lookahead_cap
                    ),
                    allow_behind_demand=False,
                    max_bg_inflight=3 if p.priority_io else 6,
                )
            elif p.priority_io:
                if len(raw_misses) == 1:
                    self._finish_coordinated_lookahead_cpu(
                        la_ticket,
                        cap=min(1, p.lookahead_cap),
                        allow_behind_demand=True,
                        max_bg_inflight=2,
                    )
            else:
                la_cap = (
                    min(2, p.lookahead_cap)
                    if len(raw_misses) <= 1
                    else min(1, p.lookahead_cap)
                )
                self._finish_coordinated_lookahead_cpu(
                    la_ticket,
                    cap=la_cap,
                    allow_behind_demand=True,
                    max_bg_inflight=6,
                )

        for ei, bg_slot in bg_wait_slots:
            tw0 = time.perf_counter_ns()
            p.wait_slot_ready(bg_slot)
            io_wait_ns += time.perf_counter_ns() - tw0
            p.slot_probationary[bg_slot] = False
            p.slot_alloc_tick[bg_slot] = tick
            self.expert_scores[ei] = min(
                p.max_score, float(self.expert_scores[ei]) + 1.0
            )
            p.slot_score[bg_slot] = float(self.expert_scores[ei])
            p.slot_last_call[bg_slot] = tick

        wait_w2: Callable[[], None] | None = None
        if p._w2_pending:
            tw0 = time.perf_counter_ns()
            p.wait_role(p._mod.ROLE_W13)
            io_wait_ns += time.perf_counter_ns() - tw0

            def _wait_w2() -> None:
                if p._w2_pending:
                    p.wait_role(p._mod.ROLE_W2)
                    p._w2_pending = False
                    p.poll_completed_bg()

            wait_w2 = _wait_w2

        p.host_route_evict_ns += max(
            0, (time.perf_counter_ns() - t_host0) - io_wait_ns
        )

        dispatch1, layout1, y1 = plan.run_routed(
            x,
            miss_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=wait_w2,
        )
        if use_tilelang_routes:
            _tilelang_offload.copy_valid_routes(
                y1,
                layout1["route_pos"],
                y_all,
                plan.hidden,
            )
        else:
            flat_pos1 = layout1["route_pos"].reshape(-1)
            safe_src1 = flat_pos1.clamp(min=0).to(torch.long)
            y_all = torch.where(
                (flat_pos1 >= 0).unsqueeze(1), y1.index_select(0, safe_src1), y_all
            )

        combine_layout = {
            "route_pos": combine_route_pos,
            "layout_weights": layout1["layout_weights"],
        }
        if out is not None:
            res = dispatch1.combine(
                y_all,
                combine_layout,
                out,
                shared=shared,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
            if p.priority_io and next_lookahead is None and not p._w2_pending:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=set(hit_slots.tolist())
                    | set(miss_slots_allocated)
                    | {s for _, s in bg_wait_slots},
                    stream_synced=True,
                )
            return res

        def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
            dispatch1.combine(
                y_all, combine_layout, rows_out, shared=shared, start=start, stop=stop
            )

        return combine

    def close(self) -> None:
        pass
