# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy ``pin_memory`` + ``io_uring`` (``READ_FIXED``) routed MoE expert slot cache.

On integrated-memory SM121 (GB10), ``torch.empty(..., pin_memory=True)`` allocates
page-locked LPDDR5x memory via ``cudaHostAlloc`` that is simultaneously:

1. Registrable with Linux ``io_uring_register_buffers`` for zero-copy ``O_DIRECT``
   ``IORING_OP_READ_FIXED`` NVMe DMA; and
2. Addressable directly by SM121 hardware TMA (``CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B``)
   and ``cp.async`` inside ``grouped_fp8_fp4_gemm`` when wrapped zero-copy via
   ``__cuda_array_interface__``.

Each layer's ``num_slots < num_experts`` physical slots (e.g. 288 of 384 routed
experts at TP2: 240 static hot slots + 48 dynamic slots) hold fixed-stride 1-bit
scale codes + bases (with per-layer CSR exception tables kept resident in GPU
memory) so every expert has an identical 4 KiB-aligned byte footprint. On a cold
expert miss, the C ``io_uring`` reader submits all ``w13`` role SQEs before ``w2``
role SQEs (role-major ordering), allowing ``gate_up_proj`` and ``moe_swiglu_cast``
to execute on the GPU while ``w2`` streams over PCIe Gen5 NVMe. Cross-layer router
lookahead applies layer L+1's router gate to layer L's hidden state to prefetch
cold experts into layer L+1's dynamic slots before layer L's MoE GEMMs begin.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Sequence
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
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from . import _native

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
DEFAULT_PIN_ALIGN = 65536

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

    t13_np = t13.detach().cpu().view(torch.uint8).reshape(K, meta.w13_tiles_slot_bytes).numpy()
    c13_np = codes13.detach().cpu().view(torch.uint8).reshape(K, meta.w13_codes_slot_bytes).numpy()
    b13_np = base13.detach().cpu().view(torch.uint8).reshape(K, meta.w13_base_slot_bytes).numpy()
    tail13_np = (
        tail13.detach().cpu().view(torch.uint8).reshape(K, meta.w13_tails_slot_bytes).numpy()
        if tail13 is not None and meta.w13_tails_slot_bytes > 0
        else None
    )

    t2_np = t2.detach().cpu().view(torch.uint8).reshape(K, meta.w2_tiles_slot_bytes).numpy()
    c2_np = codes2.detach().cpu().view(torch.uint8).reshape(K, meta.w2_codes_slot_bytes).numpy()
    b2_np = base2.detach().cpu().view(torch.uint8).reshape(K, meta.w2_base_slot_bytes).numpy()
    tail2_np = (
        tail2.detach().cpu().view(torch.uint8).reshape(K, meta.w2_tails_slot_bytes).numpy()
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


def _topk_valid_distinct(topk_np: np.ndarray | None) -> bool:
    if topk_np is None or topk_np.ndim != 2 or topk_np.size == 0:
        return False
    if bool((topk_np < 0).any()):
        return False
    if topk_np.shape[1] <= 1:
        return True
    s = np.sort(topk_np, axis=1)
    return bool((s[:, 1:] > s[:, :-1]).all())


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
) -> tuple[bool, str, list[int]]:
    """Validate the 4 KiB header of ``pack_path`` and compare 4 spot-checked
    experts (``0``, ``1``, ``sampled``, ``E - 1``) byte-for-byte against fresh
    post-load preparation from the raw checkpoint weights."""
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

    spot_ids = select_spot_check_experts(meta.num_experts, seed=seed)
    if not spot_ids:
        return True, "ok", []

    target_dev = getattr(w13, "device", torch.device("cpu"))
    if target_dev.type == "cpu" and torch.cuda.is_available():
        target_dev = torch.device("cuda")
    idx = torch.tensor(spot_ids, dtype=torch.long, device=w13.device)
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
    before large host-pinned ``GlobalExpertSlotPool`` allocations.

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
    dynamic_slots_per_layer: int = 48,
    *,
    temperature: float | None = None,
) -> list[tuple[int, int]]:
    """Distribute ``total_slot_budget`` across MoE layers proportionally to each
    layer's routing Shannon entropy, returning ``[(num_slots_l, static_slots_l), ...]``."""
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

    result: list[tuple[int, int]] = []
    for slots in floors:
        dyn = min(max(0, int(dynamic_slots_per_layer)), slots)
        static = max(0, slots - dyn)
        result.append((int(slots), int(static)))
    return result


def _read_proc_memavailable_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (ValueError, OSError, AttributeError):
        pass
    return 120 * (1 << 30)


def compute_uma_slot_budget(
    num_layers: int = 40,
    expert_bytes: int = 9_134_080,
    non_routed_bytes: int = 0,
    kv_reserve_bytes: int = 0,
    system_reserve_bytes: int = 8 * (1 << 30),
    available_bytes: int | None = None,
    *,
    min_slots: int = 64,
    max_slots: int = 384,
) -> int:
    """Compute a safe per-layer resident MoE slot budget from Linux ``MemAvailable``
    on integrated-memory (UMA) hosts after subtracting system, KV, and non-routed
    weight reserves."""
    if num_layers <= 0 or expert_bytes <= 0:
        raise ValueError(
            f"num_layers ({num_layers}) and expert_bytes ({expert_bytes}) must be positive"
        )
    avail = (
        int(available_bytes)
        if available_bytes is not None
        else _read_proc_memavailable_bytes()
    )
    usable = max(
        0,
        avail - int(system_reserve_bytes) - int(kv_reserve_bytes) - int(non_routed_bytes),
    )
    per_layer_bytes = usable // int(num_layers)
    raw_slots = per_layer_bytes // int(expert_bytes)
    return int(max(min_slots, min(max_slots, raw_slots)))


class CountDecayLFU:
    """Decayed-frequency (``count_decay``) slot replacement with cold-prefill protection.

    Slots ``0 .. static_slots - 1`` are permanently pinned. Dynamic slots
    ``static_slots .. num_slots - 1`` track exponentially decayed access scores
    (``half_life_steps``) and last-used step timestamps. During cold prefill
    sweeps (``is_prefill=True``), decode-hot dynamic slots (``score >= hot_threshold``)
    are protected from eviction whenever a cold dynamic slot is available, and
    one-off prefill touches do not decay or over-inflate decode scores.
    """

    def __init__(
        self,
        num_experts: int,
        num_slots: int,
        static_slots: int,
        *,
        initial_experts: Iterable[int] | None = None,
        half_life_steps: float = 64.0,
        hot_threshold: float = 1.5,
    ) -> None:
        if not (0 <= static_slots <= num_slots <= num_experts):
            raise ValueError(
                f"invalid slot counts: static={static_slots}, slots={num_slots}, experts={num_experts}"
            )
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.static_slots = static_slots
        self.dynamic_slots = num_slots - static_slots
        self.half_life_steps = float(half_life_steps)
        self.decay_factor = (
            0.5 ** (1.0 / self.half_life_steps) if self.half_life_steps > 0 else 1.0
        )
        self.hot_threshold = float(hot_threshold)

        order = (
            list(initial_experts)
            if initial_experts is not None
            else list(range(num_slots))
        )
        if len(order) != num_slots or len(set(order)) != num_slots:
            raise ValueError("initial_experts must contain num_slots unique expert IDs")

        self.expert_to_slot = np.full((num_experts,), -1, dtype=np.int32)
        self.slot_to_expert = np.full((num_slots,), -1, dtype=np.int32)
        self.scores = np.zeros((num_experts,), dtype=np.float32)
        self.last_used = np.zeros((num_slots,), dtype=np.int64)
        self.probationary = np.zeros((num_slots,), dtype=bool)
        self.step = 0

        hot_prior_cutoff = (
            num_slots // 2 if static_slots == 0 and num_slots > 1 else 0
        )
        for slot, exp in enumerate(order):
            self.expert_to_slot[exp] = slot
            self.slot_to_expert[slot] = exp
            if slot < static_slots:
                self.scores[exp] = 10.0
            elif slot < hot_prior_cutoff:
                self.scores[exp] = max(2.0, self.hot_threshold + 0.5)
            else:
                self.scores[exp] = 1.0

    def record_step(
        self,
        active_experts: Iterable[int],
        *,
        is_prefill: bool = False,
    ) -> None:
        self.step += 1
        if not is_prefill:
            self.scores *= self.decay_factor
        bump = 0.05 if is_prefill else 1.0
        for exp in active_experts:
            if 0 <= exp < self.num_experts:
                self.scores[exp] += bump
                slot = int(self.expert_to_slot[exp])
                if slot >= 0:
                    self.probationary[slot] = False
                    self.last_used[slot] = self.step

    def promote_probationary(self, expert_id: int) -> bool:
        """Promote an unread lookahead slot to a normal resident slot when demanded."""
        if 0 <= expert_id < self.num_experts:
            slot = int(self.expert_to_slot[expert_id])
            if slot >= self.static_slots and bool(self.probationary[slot]):
                self.probationary[slot] = False
                self.last_used[slot] = self.step
                return True
        return False

    def clear_probation(self) -> int:
        """Clear temporary lookahead protection on any unpromoted probationary slots,
        leaving their score at 0.0 and last_used at 0 so they are evicted first."""
        if self.dynamic_slots <= 0:
            return 0
        dyn_prob = self.probationary[self.static_slots : self.num_slots]
        count = int(np.count_nonzero(dyn_prob))
        if count > 0:
            dyn_prob[:] = False
        return count

    def _candidate_dynamic_slots(
        self,
        protected_experts: set[int],
        *,
        is_prefill: bool = False,
    ) -> list[tuple[int, float, int, int]]:
        candidates: list[tuple[int, float, int, int]] = []
        for slot in range(self.static_slots, self.num_slots):
            if bool(self.probationary[slot]):
                continue
            occ = int(self.slot_to_expert[slot])
            if occ in protected_experts:
                continue
            score = float(self.scores[occ]) if occ >= 0 else -1.0
            hot_flag = 1 if (is_prefill and score >= self.hot_threshold) else 0
            candidates.append((hot_flag, score, int(self.last_used[slot]), slot))
        candidates.sort()
        return candidates

    def _bind_slot(
        self,
        victim_slot: int,
        new_expert: int,
        *,
        is_prefill: bool,
        probationary: bool,
    ) -> None:
        old_expert = int(self.slot_to_expert[victim_slot])
        if old_expert >= 0:
            self.expert_to_slot[old_expert] = -1
        self.expert_to_slot[new_expert] = victim_slot
        self.slot_to_expert[victim_slot] = new_expert
        if probationary:
            self.probationary[victim_slot] = True
            self.scores[new_expert] = 0.0
            self.last_used[victim_slot] = 0
        else:
            self.probationary[victim_slot] = False
            self.last_used[victim_slot] = self.step
            if self.scores[new_expert] <= 0.0:
                self.scores[new_expert] = 0.25 if is_prefill else 1.0

    def allocate_dynamic_slot(
        self,
        new_expert: int,
        protected_experts: set[int],
        *,
        is_prefill: bool = False,
        probationary: bool = False,
    ) -> int:
        """Select a victim dynamic slot ``s in [static_slots, num_slots - 1]`` for
        ``new_expert`` without evicting any expert in ``protected_experts``."""
        existing = int(self.expert_to_slot[new_expert])
        if existing >= 0:
            return existing
        if self.dynamic_slots <= 0:
            raise RuntimeError(
                f"expert {new_expert} missed but dynamic_slots == 0"
            )

        candidates = self._candidate_dynamic_slots(
            protected_experts, is_prefill=is_prefill
        )
        if not candidates:
            raise RuntimeError(
                f"no unpinned dynamic slot available for expert {new_expert} "
                f"(protected={len(protected_experts)}, dynamic_slots={self.dynamic_slots})"
            )

        victim_slot = candidates[0][3]
        self._bind_slot(
            victim_slot,
            new_expert,
            is_prefill=is_prefill,
            probationary=probationary,
        )
        return victim_slot

    def allocate_dynamic_slots_lba(
        self,
        miss_experts: Iterable[int],
        protected_experts: set[int],
        *,
        is_prefill: bool = False,
        probationary: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Allocate dynamic slots for multiple missed experts by sorting both the
        missed expert IDs (ascending LBA file offset) and the chosen victim dynamic
        slots (ascending buffer address) before binding ``e_k -> s_k``."""
        sorted_experts = sorted(
            {
                int(e)
                for e in miss_experts
                if 0 <= int(e) < self.num_experts
                and int(self.expert_to_slot[int(e)]) < 0
            }
        )
        if not sorted_experts:
            return [], []
        if self.dynamic_slots <= 0:
            raise RuntimeError(
                f"{len(sorted_experts)} experts missed but dynamic_slots == 0"
            )

        candidates = self._candidate_dynamic_slots(
            protected_experts | set(sorted_experts),
            is_prefill=is_prefill,
        )
        needed = len(sorted_experts)
        if len(candidates) < needed:
            raise RuntimeError(
                f"need {needed} dynamic slots but only {len(candidates)} available "
                f"(protected={len(protected_experts)}, dynamic_slots={self.dynamic_slots})"
            )

        sorted_slots = sorted(c[3] for c in candidates[:needed])
        for exp, slot in zip(sorted_experts, sorted_slots):
            self._bind_slot(
                slot,
                exp,
                is_prefill=is_prefill,
                probationary=probationary,
            )
        return sorted_experts, sorted_slots


class RouterLookaheadPredictor:
    """Cross-layer router lookahead using layer L+1's gate weights on layer L's state."""

    def __init__(
        self,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor | None = None,
        *,
        top_k: int = 6,
        max_rows: int = 128,
    ) -> None:
        self.gate_weight = gate_weight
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
                    self._pinned_topk_gpu,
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
                self._pinned_topk_gpu,
                self._capture_k,
            )
        else:
            logits_f = logits.float()
            scores = torch.sqrt(
                torch.where(logits_f > 20.0, logits_f, F.softplus(logits_f))
            )
            if self._bias_f32 is not None:
                scores = scores + self._bias_f32
            _, topk_ids = torch.topk(
                scores, k=self._capture_k, dim=-1, largest=True, sorted=True
            )
            self._pinned_topk_gpu[:rows].copy_(topk_ids, non_blocking=True)
        return rows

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


class ExpertSlotCache:
    """Zero-copy ``pin_memory`` + ``io_uring`` (``READ_FIXED``) slot cache for one MoE layer."""

    def __init__(
        self,
        meta: ExpertPackMeta,
        pack_path: Path | str,
        *,
        num_slots: int,
        static_slots: int,
        initial_experts: Iterable[int] | None = None,
        router_bias: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        gate_weight: torch.Tensor | None = None,
        hotlist_counts: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        half_life_steps: float = 64.0,
        prefill_protect_rows: int = 24,
        device: torch.device | str | None = None,
        populate_on_init: bool = True,
        static_only_on_init: bool = False,
        disk_ready_event: threading.Event | None = None,
    ) -> None:
        self.meta = meta
        self.pack_path = Path(pack_path)
        self.num_experts = meta.num_experts
        self.num_slots = num_slots
        self.static_slots = static_slots
        self.dynamic_slots = num_slots - static_slots
        self.prefill_protect_rows = prefill_protect_rows
        self._fast_lookahead = False
        self.device = torch.device("cuda" if device is None else device)
        self._disk_ready_event = disk_ready_event

        if initial_experts is None and (
            router_bias is not None or hotlist_counts is not None
        ):
            bias_input = (
                router_bias
                if router_bias is not None
                else np.zeros((meta.num_experts,), dtype=np.float32)
            )
            ranked = rank_experts_by_router_bias(
                bias_input,
                gate_weight=gate_weight,
                hotlist_counts=hotlist_counts,
            )
            initial_experts = ranked[:num_slots]

        self.lfu = CountDecayLFU(
            meta.num_experts,
            num_slots,
            static_slots,
            initial_experts=initial_experts,
            half_life_steps=half_life_steps,
        )

        S = num_slots
        with contextlib.suppress(Exception):
            from spark_ds41.direct_io.direct_loader import release_held_buddy_sponges

            release_held_buddy_sponges(self.device)
        with contextlib.suppress(Exception):
            pack_paths = [
                v.pack_path for v in self.views if getattr(v, "pack_path", None) is not None
            ]
            drop_checkpoint_page_cache(pack_paths, include_mapped_safetensors=True)
        self.w13_tiles_host, self.w13_tiles = alloc_pinned_aligned(
            (S * meta.n_blocks_13 * meta.k_full_13, meta.block_N, 64),
            torch.int8,
            device=self.device,
        )
        self.w13_codes_host, self.w13_codes = alloc_pinned_aligned(
            (
                S * meta.n_blocks_13 * meta.k_blocks_13,
                meta.block_N // 2 if meta.narrow_codes else meta.block_N,
            ),
            torch.uint8 if meta.narrow_codes else torch.uint16,
            device=self.device,
        )
        if meta.w13_tails_slot_bytes > 0:
            self.w13_tails_host, self.w13_tails = alloc_pinned_aligned(
                (S * meta.n_blocks_13, meta.block_N, meta.tail_13 // 2),
                torch.uint8,
                device=self.device,
            )
        else:
            self.w13_tails_host, self.w13_tails = None, None
        self.w13_base_host, self.w13_base = alloc_pinned_aligned(
            (S, 2 * meta.intermediate),
            torch.uint8,
            device=self.device,
        )

        self.w2_tiles_host, self.w2_tiles = alloc_pinned_aligned(
            (S * meta.n_blocks_2 * meta.k_full_2, meta.block_N, 64),
            torch.int8,
            device=self.device,
        )
        self.w2_codes_host, self.w2_codes = alloc_pinned_aligned(
            (
                S * meta.n_blocks_2 * meta.k_blocks_2,
                meta.block_N // 2 if meta.narrow_codes else meta.block_N,
            ),
            torch.uint8 if meta.narrow_codes else torch.uint16,
            device=self.device,
        )
        self.w13_exc_ptr: torch.Tensor | None = None
        self.w13_exc_data: torch.Tensor | None = None
        self.w2_exc_ptr: torch.Tensor | None = None
        self.w2_exc_data: torch.Tensor | None = None
        if meta.w2_tails_slot_bytes > 0:
            self.w2_tails_host, self.w2_tails = alloc_pinned_aligned(
                (S * meta.n_blocks_2, meta.block_N, meta.tail_2 // 2),
                torch.uint8,
                device=self.device,
            )
        else:
            self.w2_tails_host, self.w2_tails = None, None
        self.w2_base_host, self.w2_base = alloc_pinned_aligned(
            (S, meta.hidden),
            torch.uint8,
            device=self.device,
        )

        self.expert_to_slot_host, self.expert_to_slot_gpu = alloc_pinned_aligned(
            (meta.num_experts,),
            torch.int32,
            device=self.device,
        )
        self._batch_mask_host, self._batch_mask_gpu = alloc_pinned_aligned(
            (meta.num_experts,),
            torch.bool,
            device=self.device,
        )
        self._expert_centric_prefill = True
        self._resident_first_decode = True

        meta_stride = meta.w13_meta_aligned_bytes + meta.w2_meta_aligned_bytes
        meta_staging_bytes = max(1, self.dynamic_slots * meta_stride)
        self._meta_staging_host, _ = alloc_pinned_aligned(
            (meta_staging_bytes,),
            torch.uint8,
            device=self.device,
        )
        self._arange_routes_gpu = (
            torch.arange(8192 * 8, dtype=torch.int32, device=self.device)
            if self.device.type == "cuda"
            else None
        )

        self._mod = _native.load()
        self._reader = None
        self._in_flight_lookahead: set[int] = set()
        self._w2_pending: bool = False
        self.hits: int = 0
        self.misses: int = 0
        self.lookahead_submitted: int = 0
        self.lookahead_hits: int = 0
        self.lookahead_evictable: int = 0
        self.prefill_windows: int = 0
        self.slots_filled_from_disk: int = 0
        self.slots_populated_in_ram: int = 0

        if populate_on_init:
            self.fill_from_disk_cache(
                self.pack_path,
                static_only=static_only_on_init,
            )
        else:
            self._sync_slot_map()

    def set_csr_tensors(
        self,
        csr_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        p13, d13, p2, d2 = _csr_to_device(csr_tensors, self.device)
        self.w13_exc_ptr = p13
        self.w13_exc_data = d13
        self.w2_exc_ptr = p2
        self.w2_exc_data = d2

    def populate_slots_from_chunk_bytes(
        self,
        chunk_bytes: bytes | bytearray | memoryview,
        chunk_start_expert: int,
        chunk_count: int,
    ) -> int:
        """Populate any initial resident slots whose expert ID lies in
        ``[chunk_start_expert, chunk_start_expert + chunk_count)`` directly from
        a packed chunk buffer in RAM (zero disk I/O during Boot 1 build)."""
        m = self.meta
        mv = memoryview(chunk_bytes)
        o_w13_codes = m.w13_tiles_slot_bytes
        o_w13_meta = o_w13_codes + m.w13_codes_slot_bytes
        o_w2_base_off = m.w13_role_bytes
        o_w2_codes = o_w2_base_off + m.w2_tiles_slot_bytes
        o_w2_meta = o_w2_codes + m.w2_codes_slot_bytes

        w13_tiles_u8 = self.w13_tiles_host.view(torch.uint8).reshape(-1).numpy()
        w13_codes_u8 = self.w13_codes_host.view(torch.uint8).reshape(-1).numpy()
        w13_tails_u8 = (
            self.w13_tails_host.view(torch.uint8).reshape(-1).numpy()
            if self.w13_tails_host is not None
            else None
        )
        w13_base_u8 = self.w13_base_host.view(torch.uint8).reshape(-1).numpy()

        w2_tiles_u8 = self.w2_tiles_host.view(torch.uint8).reshape(-1).numpy()
        w2_codes_u8 = self.w2_codes_host.view(torch.uint8).reshape(-1).numpy()
        w2_tails_u8 = (
            self.w2_tails_host.view(torch.uint8).reshape(-1).numpy()
            if self.w2_tails_host is not None
            else None
        )
        w2_base_u8 = self.w2_base_host.view(torch.uint8).reshape(-1).numpy()

        populated = 0
        for e_local in range(chunk_count):
            exp = chunk_start_expert + e_local
            if not (0 <= exp < self.num_experts):
                continue
            slot = int(self.lfu.expert_to_slot[exp])
            if slot < 0:
                continue
            rec = mv[e_local * m.expert_stride : (e_local + 1) * m.expert_stride]

            s_t13 = slot * m.w13_tiles_slot_bytes
            w13_tiles_u8[s_t13 : s_t13 + m.w13_tiles_slot_bytes] = np.frombuffer(
                rec[0 : m.w13_tiles_slot_bytes], dtype=np.uint8
            )
            s_c13 = slot * m.w13_codes_slot_bytes
            w13_codes_u8[s_c13 : s_c13 + m.w13_codes_slot_bytes] = np.frombuffer(
                rec[o_w13_codes : o_w13_codes + m.w13_codes_slot_bytes], dtype=np.uint8
            )
            if w13_tails_u8 is not None and m.w13_tails_slot_bytes > 0:
                s_tl13 = slot * m.w13_tails_slot_bytes
                w13_tails_u8[s_tl13 : s_tl13 + m.w13_tails_slot_bytes] = np.frombuffer(
                    rec[o_w13_meta : o_w13_meta + m.w13_tails_slot_bytes],
                    dtype=np.uint8,
                )
            s_b13 = slot * m.w13_base_slot_bytes
            w13_base_u8[s_b13 : s_b13 + m.w13_base_slot_bytes] = np.frombuffer(
                rec[
                    o_w13_meta + m.w13_tails_slot_bytes : o_w13_meta
                    + m.w13_tails_slot_bytes
                    + m.w13_base_slot_bytes
                ],
                dtype=np.uint8,
            )

            s_t2 = slot * m.w2_tiles_slot_bytes
            w2_tiles_u8[s_t2 : s_t2 + m.w2_tiles_slot_bytes] = np.frombuffer(
                rec[o_w2_base_off : o_w2_base_off + m.w2_tiles_slot_bytes],
                dtype=np.uint8,
            )
            s_c2 = slot * m.w2_codes_slot_bytes
            w2_codes_u8[s_c2 : s_c2 + m.w2_codes_slot_bytes] = np.frombuffer(
                rec[o_w2_codes : o_w2_codes + m.w2_codes_slot_bytes], dtype=np.uint8
            )
            if w2_tails_u8 is not None and m.w2_tails_slot_bytes > 0:
                s_tl2 = slot * m.w2_tails_slot_bytes
                w2_tails_u8[s_tl2 : s_tl2 + m.w2_tails_slot_bytes] = np.frombuffer(
                    rec[o_w2_meta : o_w2_meta + m.w2_tails_slot_bytes], dtype=np.uint8
                )
            s_b2 = slot * m.w2_base_slot_bytes
            w2_base_u8[s_b2 : s_b2 + m.w2_base_slot_bytes] = np.frombuffer(
                rec[
                    o_w2_meta + m.w2_tails_slot_bytes : o_w2_meta
                    + m.w2_tails_slot_bytes
                    + m.w2_base_slot_bytes
                ],
                dtype=np.uint8,
            )
            populated += 1

        self.slots_populated_in_ram += populated
        self._sync_slot_map()
        return populated

    def fill_from_disk_cache(
        self,
        pack_path: Path | str | None = None,
        *,
        static_only: bool = False,
    ) -> int:
        """Read initial resident slots directly from ``pack_path`` via ``O_DIRECT`` +
        ``io_uring`` (``READ_FIXED``) in LBA-sorted order. When ``static_only=True``,
        only the ``static_slots`` router-bias-ranked static slots are read upfront and
        dynamic slots start empty for demand/lookahead streaming."""
        if pack_path is not None:
            self.pack_path = Path(pack_path)
        if self._disk_ready_event is not None:
            self._disk_ready_event.wait()

        if self._reader is not None:
            self._mod.close_reader(self._reader)
            self._reader = None

        if static_only and self.dynamic_slots > 0:
            for slot in range(self.static_slots, self.num_slots):
                old_exp = int(self.lfu.slot_to_expert[slot])
                if old_exp >= 0:
                    self.lfu.expert_to_slot[old_exp] = -1
                    self.lfu.scores[old_exp] = 0.0
                self.lfu.slot_to_expert[slot] = -1
                self.lfu.last_used[slot] = 0
                self.lfu.probationary[slot] = False
            fill_count = self.static_slots
        else:
            fill_count = self.num_slots

        if fill_count > 0:
            meta_stride = (
                self.meta.w13_meta_aligned_bytes + self.meta.w2_meta_aligned_bytes
            )
            init_meta_host, _ = alloc_pinned_aligned(
                (max(1, fill_count * meta_stride),),
                torch.uint8,
                device=self.device,
            )
            init_reader = self._open_native_reader(
                static_slots=0,
                dynamic_slots=fill_count,
                meta_staging_ptr=init_meta_host.data_ptr(),
            )
            try:
                pairs = sorted(
                    (
                        (int(self.lfu.slot_to_expert[slot]), int(slot))
                        for slot in range(fill_count)
                        if int(self.lfu.slot_to_expert[slot]) >= 0
                    ),
                    key=lambda item: item[0],
                )
                init_experts = np.asarray([p[0] for p in pairs], dtype=np.int32)
                init_slots = np.asarray([p[1] for p in pairs], dtype=np.int32)
                for start in range(0, len(pairs), 128):
                    end = min(len(pairs), start + 128)
                    self._mod.submit_reads(
                        init_reader,
                        init_experts[start:end].tobytes(),
                        init_slots[start:end].tobytes(),
                    )
                    self._mod.wait_role(init_reader, self._mod.ROLE_ALL)
                self.slots_filled_from_disk += len(pairs)
            finally:
                self._mod.close_reader(init_reader)
                del init_meta_host

        self._reader = self._open_native_reader(
            static_slots=self.static_slots,
            dynamic_slots=self.dynamic_slots,
        )
        if self.meta.narrow_codes and self.w13_exc_ptr is None:
            self.set_csr_tensors(
                load_layer_csr_from_pack(self.pack_path, self.meta, self.device)
            )
        self._sync_slot_map()
        return fill_count

    def _ensure_reader_open(self) -> None:
        if self._reader is not None:
            return
        if self._disk_ready_event is not None:
            self._disk_ready_event.wait()
        if not self.pack_path.exists():
            raise RuntimeError(
                f"expert pack file {self.pack_path} is not available for cold-miss streaming"
            )
        self._reader = self._open_native_reader(
            static_slots=self.static_slots,
            dynamic_slots=self.dynamic_slots,
        )

    def _open_native_reader(
        self,
        *,
        static_slots: int,
        dynamic_slots: int,
        meta_staging_ptr: int | None = None,
    ):
        m = self.meta
        if meta_staging_ptr is None:
            meta_staging_ptr = self._meta_staging_host.data_ptr()
        return self._mod.open_reader(
            str(self.pack_path),
            m.num_experts,
            static_slots,
            dynamic_slots,
            self.w13_tiles_host.data_ptr() + static_slots * m.w13_tiles_slot_bytes,
            m.w13_tiles_slot_bytes,
            self.w13_codes_host.data_ptr() + static_slots * m.w13_codes_slot_bytes,
            m.w13_codes_slot_bytes,
            (
                self.w13_tails_host.data_ptr() + static_slots * m.w13_tails_slot_bytes
                if self.w13_tails_host is not None
                else 0
            ),
            m.w13_tails_slot_bytes,
            self.w13_base_host.data_ptr() + static_slots * m.w13_base_slot_bytes,
            m.w13_base_slot_bytes,
            m.w13_meta_aligned_bytes,
            self.w2_tiles_host.data_ptr() + static_slots * m.w2_tiles_slot_bytes,
            m.w2_tiles_slot_bytes,
            self.w2_codes_host.data_ptr() + static_slots * m.w2_codes_slot_bytes,
            m.w2_codes_slot_bytes,
            (
                self.w2_tails_host.data_ptr() + static_slots * m.w2_tails_slot_bytes
                if self.w2_tails_host is not None
                else 0
            ),
            m.w2_tails_slot_bytes,
            self.w2_base_host.data_ptr() + static_slots * m.w2_base_slot_bytes,
            m.w2_base_slot_bytes,
            m.w2_meta_aligned_bytes,
            meta_staging_ptr,
        )

    def _arange_routes(self, count: int) -> torch.Tensor:
        if self._arange_routes_gpu is None or count > self._arange_routes_gpu.numel():
            self._arange_routes_gpu = torch.arange(
                max(count, 8192 * 8), dtype=torch.int32, device=self.device
            )
        return self._arange_routes_gpu[:count]

    def _sync_slot_map(self) -> None:
        self.expert_to_slot_host.numpy()[:] = self.lfu.expert_to_slot

    @property
    def weights(self) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
        """Prepared weight tuple ``(gate_up, down)`` for ``MoeExpertsV41Plan.run``."""
        if self.meta.narrow_codes:
            return (
                (
                    self.w13_tiles,
                    self.w13_tails,
                    self.w13_codes,
                    self.w13_exc_ptr,
                    self.w13_exc_data,
                    self.w13_base,
                ),
                (
                    self.w2_tiles,
                    self.w2_tails,
                    self.w2_codes,
                    self.w2_exc_ptr,
                    self.w2_exc_data,
                    self.w2_base,
                ),
            )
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

    def reader_stats(self) -> dict:
        if self._reader is None and self.pack_path.exists():
            try:
                self._ensure_reader_open()
            except RuntimeError:
                pass
        stats = (
            dict(self._mod.stats(self._reader))
            if self._reader is not None
            else {"total_bytes_read": 0}
        )
        stats.update(
            {
                "bytes_read": int(stats.get("total_bytes_read", 0)),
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

    def close(self) -> None:
        if getattr(self, "_reader", None) is not None:
            self._mod.close_reader(self._reader)
            self._reader = None

    def prefetch_async(
        self,
        predicted_experts: Iterable[int],
        *,
        max_prefetch: int | None = None,
    ) -> int:
        """Issue non-blocking LBA-sorted role-major ``io_uring`` reads for predicted
        cold experts into probationary dynamic slots (``score = 0.0`` until demanded)."""
        if self.dynamic_slots <= 0:
            return 0
        self._ensure_reader_open()
        if self._w2_pending:
            self._mod.wait_role(self._reader, self._mod.ROLE_ALL)
            self._w2_pending = False
            self.lookahead_evictable += self.lfu.clear_probation()
            self._in_flight_lookahead.clear()

        unique_pred: list[int] = []
        seen: set[int] = set()
        for e in predicted_experts:
            ei = int(e)
            if 0 <= ei < self.num_experts and ei not in seen:
                seen.add(ei)
                unique_pred.append(ei)

        cap = (
            self.dynamic_slots
            if max_prefetch is None
            else min(max_prefetch, self.dynamic_slots)
        )
        cold_candidates: list[int] = []
        protected = set(unique_pred) | self._in_flight_lookahead
        avail_candidates = self.lfu._candidate_dynamic_slots(
            protected, is_prefill=False
        )
        max_alloc = min(cap, len(avail_candidates))
        for exp in unique_pred:
            if int(self.lfu.expert_to_slot[exp]) >= 0:
                continue
            if len(cold_candidates) >= max_alloc:
                break
            cold_candidates.append(exp)

        if not cold_candidates:
            return 0

        miss_experts, miss_slots = self.lfu.allocate_dynamic_slots_lba(
            cold_candidates,
            protected,
            is_prefill=False,
            probationary=True,
        )
        if miss_experts:
            for exp in miss_experts:
                self._in_flight_lookahead.add(exp)
            miss_dyn_slots = [slot - self.static_slots for slot in miss_slots]
            exp_arr = np.asarray(miss_experts, dtype=np.int32)
            slot_arr = np.asarray(miss_dyn_slots, dtype=np.int32)
            self._mod.submit_reads(self._reader, exp_arr.tobytes(), slot_arr.tobytes())
            self._w2_pending = True
            self._sync_slot_map()
            self.lookahead_submitted += len(miss_experts)

        return len(miss_experts)

    def ensure_active(
        self,
        active_experts: Iterable[int],
        *,
        is_prefill: bool = False,
    ) -> Callable[[], None] | None:
        """Ensure all ``active_experts`` are mapped to slots, promote demanded
        lookahead slots while demoting unused lookahead slots to evictable
        ``score = 0.0``, submit LBA-sorted demand misses, wait for ``ROLE_W13``,
        and return a ``wait_w2`` callback that waits for ``ROLE_W2`` before ``down_proj``."""
        unique_active: list[int] = []
        seen: set[int] = set()
        for e in active_experts:
            ei = int(e)
            if 0 <= ei < self.num_experts and ei not in seen:
                seen.add(ei)
                unique_active.append(ei)

        raw_misses: list[int] = []
        for exp in unique_active:
            slot = int(self.lfu.expert_to_slot[exp])
            if exp in self._in_flight_lookahead or (
                slot >= self.static_slots and bool(self.lfu.probationary[slot])
            ):
                self.lfu.promote_probationary(exp)
                self._in_flight_lookahead.discard(exp)
                self.lookahead_hits += 1
                self.hits += 1
            elif slot >= 0:
                self.hits += 1
            else:
                self.misses += 1
                raw_misses.append(exp)

        # Protect any unhit in-flight lookahead slots while their NVMe DMA is
        # still pending so demand misses can submit immediately without waiting
        # for wait_role(ROLE_ALL). Only drain early if free dynamic slots are
        # insufficient for raw_misses; clear remaining probation once w2 finishes.
        protected = set(unique_active)
        if self._w2_pending and self._in_flight_lookahead:
            protected |= self._in_flight_lookahead
        else:
            unhit_probation = self.lfu.clear_probation()
            if unhit_probation > 0:
                self.lookahead_evictable += unhit_probation
            self._in_flight_lookahead.clear()

        miss_experts: list[int] = []
        miss_slots: list[int] = []
        if raw_misses:
            self._ensure_reader_open()
            avail = self.lfu._candidate_dynamic_slots(
                protected, is_prefill=is_prefill
            )
            if len(avail) < len(raw_misses) and self._w2_pending:
                self._mod.wait_role(self._reader, self._mod.ROLE_ALL)
                self._w2_pending = False
                unhit_probation = self.lfu.clear_probation()
                if unhit_probation > 0:
                    self.lookahead_evictable += unhit_probation
                self._in_flight_lookahead.clear()
                protected = set(unique_active)
            miss_experts, miss_slots = self.lfu.allocate_dynamic_slots_lba(
                raw_misses,
                protected,
                is_prefill=is_prefill,
                probationary=False,
            )

        self.lfu.record_step(unique_active, is_prefill=is_prefill)

        if miss_experts:
            miss_dyn_slots = [slot - self.static_slots for slot in miss_slots]
            exp_arr = np.asarray(miss_experts, dtype=np.int32)
            slot_arr = np.asarray(miss_dyn_slots, dtype=np.int32)
            self._mod.submit_reads(self._reader, exp_arr.tobytes(), slot_arr.tobytes())
            self._w2_pending = True
            self._sync_slot_map()

        if self._w2_pending:
            self._ensure_reader_open()
            self._mod.wait_role(self._reader, self._mod.ROLE_W13)

            def wait_w2() -> None:
                if self._w2_pending:
                    self._mod.wait_role(self._reader, self._mod.ROLE_W2)
                    self._w2_pending = False
                    unhit = self.lfu.clear_probation()
                    if unhit > 0:
                        self.lookahead_evictable += unhit
                    self._in_flight_lookahead.clear()

            return wait_w2
        return None

    def _partition_windows(self, topk_ids_np: np.ndarray) -> list[tuple[int, int, list[int]]]:
        """Partition ``[rows, topk]`` into maximal contiguous token windows ``(start, stop)``
        where each window requires at most ``dynamic_slots`` non-static experts."""
        rows = topk_ids_np.shape[0]
        if rows == 0:
            return []
        uniq = np.unique(topk_ids_np)
        if uniq.size > 0 and (uniq[0] < 0 or uniq[-1] >= self.num_experts):
            uniq = uniq[(uniq >= 0) & (uniq < self.num_experts)]
        if uniq.size == 0:
            return [(0, rows, [])]
        slots = self.lfu.expert_to_slot[uniq]
        if int(np.count_nonzero((slots < 0) | (slots >= self.static_slots))) <= self.dynamic_slots:
            return [(0, rows, uniq.tolist())]
        static_set = {
            int(self.lfu.slot_to_expert[s]) for s in range(self.static_slots)
        }
        windows: list[tuple[int, int, list[int]]] = []
        start = 0
        while start < rows:
            active_all: list[int] = []
            active_set: set[int] = set()
            non_static: set[int] = set()
            stop = start
            while stop < rows:
                row_exps = [int(e) for e in topk_ids_np[stop] if e >= 0]
                new_non_static = non_static | {
                    e for e in row_exps if e not in static_set
                }
                if len(new_non_static) > self.dynamic_slots and stop > start:
                    break
                if len(new_non_static) > self.dynamic_slots and stop == start:
                    raise RuntimeError(
                        f"single row {stop} requires {len(new_non_static)} non-static "
                        f"experts, exceeding dynamic_slots={self.dynamic_slots}"
                    )
                non_static = new_non_static
                for e in row_exps:
                    if e not in active_set:
                        active_set.add(e)
                        active_all.append(e)
                stop += 1
            windows.append((start, stop, active_all))
            start = stop
        return windows

    def _run_expert_centric_prefill(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        uniq: np.ndarray,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None,
        shared,
        direct_roce=None,
    ):
        """Single-pass LBA-sorted expert-outer prefill streaming.

        Pass 0 runs all currently resident experts (static + warm dynamic)
        across all rows with zero NVMe I/O. Remaining cold experts are swept
        once in ascending LBA batches of ``dynamic_slots``, using role-major
        ``w13``/``w2`` overlap and FP32 cross-batch accumulation with ``shared``
        folded once before the final cast.
        """
        rows, topk = topk_ids.shape

        if self._w2_pending:
            self._ensure_reader_open()
            self._mod.wait_role(self._reader, self._mod.ROLE_ALL)
            self._w2_pending = False
        unhit_probation = self.lfu.clear_probation()
        if unhit_probation > 0:
            self.lookahead_evictable += unhit_probation
        self._in_flight_lookahead.clear()

        slots = self.lfu.expert_to_slot[uniq]
        resident_exps = uniq[slots >= 0]
        cold_exps = uniq[slots < 0]

        safe_ids = topk_ids.clamp(min=0)
        valid_ids = topk_ids >= 0
        use_stripped = plan._uses_column_strips(rows)
        plan_ws, ws_stage = _split_prefill_workspace(
            plan, rows, topk, topk_ids.dtype, workspace
        )
        # Materialize combine_route_pos upfront so it finishes well before
        # moe_combine_v41's pre-PDL-barrier preamble reads RoutePos.
        combine_route_pos = _make_combine_route_pos(
            topk_ids,
            valid_ids,
            self._arange_routes(rows * topk),
            plan,
            self.num_experts,
        )
        # Stage per-route BF16 down-projection outputs in (token, k) order so
        # the final TileLang combine reduces routes in exact k=0..topk-1 order,
        # strictly 0-ULP bit-identical to ref_plan.run regardless of cache
        # residency or wave split.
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
                    (rows * topk, plan.hidden), dtype=torch.bfloat16, device=self.device
                )
            )
        mask_np = self._batch_mask_host.numpy()
        last_dispatch = None
        last_layout = None

        if resident_exps.size > 0:
            self.prefill_windows += 1
            self.hits += int(resident_exps.size)
            mask_np[:] = False
            mask_np[resident_exps] = True
            masked_ids = torch.where(
                valid_ids & self._batch_mask_gpu[safe_ids], topk_ids, -1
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
            if cold_exps.size > 0:
                torch.cuda.current_stream(self.device).synchronize()

        batch_size = max(1, self.dynamic_slots)
        if self.static_slots == 0 and self.dynamic_slots > 48:
            # Keep the hotter half of dynamic slots protected from cold prefill
            # sweeps when static_slots == 0 (all-dynamic LFU cache).
            batch_size = max(48, self.dynamic_slots // 2)
        total_cold = int(cold_exps.size)
        for batch_start in range(0, total_cold, batch_size):
            batch_arr = cold_exps[batch_start : batch_start + batch_size]
            batch_list = batch_arr.tolist()
            self.prefill_windows += 1
            wait_w2 = self.ensure_active(batch_list, is_prefill=True)
            mask_np[:] = False
            mask_np[batch_arr] = True
            masked_ids = torch.where(
                valid_ids & self._batch_mask_gpu[safe_ids], topk_ids, -1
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
                    wait_w2=wait_w2,
                )
            else:
                last_dispatch, last_layout, y = plan.run_routed(
                    x,
                    masked_ids,
                    topk_weights,
                    self.weights,
                    workspace=plan_ws,
                    expert_to_slot=self.expert_to_slot_gpu,
                    wait_w2=wait_w2,
                )
                _scatter_valid_routes_bf16(
                    y, last_layout["route_pos"], y_all, plan.hidden
                )
            if wait_w2 is not None:
                wait_w2()
            if batch_start + batch_size < total_cold:
                torch.cuda.current_stream(self.device).synchronize()

        assert last_dispatch is not None and last_layout is not None
        if callable(shared):
            shared = shared()
        combine_layout = {
            "route_pos": combine_route_pos,
            "layout_weights": last_layout["layout_weights"],
        }
        if use_stripped:
            assert y_strips is not None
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
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
            last_dispatch.combine(
                y_all, combine_layout, rows_out, shared=shared, start=start, stop=stop
            )

        return combine

    def _run_resident_first_decode(
        self,
        plan,
        x,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        uniq: np.ndarray,
        out: torch.Tensor | None,
        workspace: torch.Tensor | None,
        shared,
        direct_roce=None,
    ):
        """Overlap resident hit experts and ``shared`` on the GPU with ``w13``
        NVMe DMA for cold/in-flight misses, with zero D2H synchronizations and
        bit-identical ``k=0..topk-1`` combine order."""
        rows, topk = topk_ids.shape
        slots = self.lfu.expert_to_slot[uniq]
        in_flight = self._in_flight_lookahead
        hit_exps = np.array(
            [
                int(e)
                for e, s in zip(uniq, slots)
                if s >= 0 and int(e) not in in_flight
            ],
            dtype=np.int32,
        )
        miss_or_la = np.array(
            [
                int(e)
                for e, s in zip(uniq, slots)
                if s < 0 or int(e) in in_flight
            ],
            dtype=np.int32,
        )
        if hit_exps.size == 0 or miss_or_la.size == 0:
            wait_w2 = self.ensure_active(uniq.tolist(), is_prefill=False)
            return plan.run(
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

        # Write _batch_mask_host once (safe: topk_ids.cpu() already synced GPU).
        mask_np = self._batch_mask_host.numpy()
        mask_np[:] = False
        mask_np[hit_exps] = True
        safe_ids = topk_ids.clamp(min=0)
        valid_ids = topk_ids >= 0
        is_hit = valid_ids & self._batch_mask_gpu[safe_ids]
        hit_ids = torch.where(is_hit, topk_ids, -1)
        miss_ids = torch.where(valid_ids & (~is_hit), topk_ids, -1)
        # Materialize combine_route_pos upfront before Pass 0 / Pass 1 so it is
        # ready before moe_combine_v41's pre-PDL-barrier RoutePos read.
        combine_route_pos = _make_combine_route_pos(
            topk_ids,
            valid_ids,
            self._arange_routes(rows * topk),
            plan,
            self.num_experts,
        )

        uniq_list = uniq.tolist()
        raw_misses: list[int] = []
        for exp in uniq_list:
            slot = int(self.lfu.expert_to_slot[exp])
            if exp in self._in_flight_lookahead or (
                slot >= self.static_slots and bool(self.lfu.probationary[slot])
            ):
                self.lfu.promote_probationary(exp)
                self._in_flight_lookahead.discard(exp)
                self.lookahead_hits += 1
                self.hits += 1
            elif slot >= 0:
                self.hits += 1
            else:
                self.misses += 1
                raw_misses.append(exp)

        protected = set(uniq_list)
        if self._w2_pending and self._in_flight_lookahead:
            protected |= self._in_flight_lookahead
        else:
            unhit_probation = self.lfu.clear_probation()
            if unhit_probation > 0:
                self.lookahead_evictable += unhit_probation
            self._in_flight_lookahead.clear()

        miss_experts: list[int] = []
        miss_slots: list[int] = []
        if raw_misses:
            self._ensure_reader_open()
            avail = self.lfu._candidate_dynamic_slots(protected, is_prefill=False)
            if len(avail) < len(raw_misses) and self._w2_pending:
                self._mod.wait_role(self._reader, self._mod.ROLE_ALL)
                self._w2_pending = False
                unhit_probation = self.lfu.clear_probation()
                if unhit_probation > 0:
                    self.lookahead_evictable += unhit_probation
                self._in_flight_lookahead.clear()
                protected = set(uniq_list)
            miss_experts, miss_slots = self.lfu.allocate_dynamic_slots_lba(
                raw_misses,
                protected,
                is_prefill=False,
                probationary=False,
            )

        self.lfu.record_step(uniq_list, is_prefill=False)

        if miss_experts:
            miss_dyn_slots = [slot - self.static_slots for slot in miss_slots]
            exp_arr = np.asarray(miss_experts, dtype=np.int32)
            slot_arr = np.asarray(miss_dyn_slots, dtype=np.int32)
            self._mod.submit_reads(self._reader, exp_arr.tobytes(), slot_arr.tobytes())
            self._w2_pending = True
            self._sync_slot_map()

        # Pass 0: launch resident hit experts + shared asynchronously while NVMe
        # transfers w13 for the cold misses. y_all is allocated off workspace so
        # Pass 1 can safely reuse workspace without overwriting Pass 0 results.
        _, layout0, y0 = plan.run_routed(
            x,
            hit_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=None,
        )
        safe_src0 = layout0["route_pos"].reshape(-1).clamp(min=0).to(torch.long)
        y_all = y0.index_select(0, safe_src0)
        if callable(shared):
            shared = shared()

        wait_w2: Callable[[], None] | None = None
        if self._w2_pending:
            self._ensure_reader_open()
            self._mod.wait_role(self._reader, self._mod.ROLE_W13)

            def _wait_w2() -> None:
                if self._w2_pending:
                    self._mod.wait_role(self._reader, self._mod.ROLE_W2)
                    self._w2_pending = False
                    unhit = self.lfu.clear_probation()
                    if unhit > 0:
                        self.lookahead_evictable += unhit
                    self._in_flight_lookahead.clear()

            wait_w2 = _wait_w2

        # Pass 1: run missed experts and merge into y_all without CPU syncs.
        dispatch1, layout1, y1 = plan.run_routed(
            x,
            miss_ids,
            topk_weights,
            self.weights,
            workspace=workspace,
            expert_to_slot=self.expert_to_slot_gpu,
            wait_w2=wait_w2,
        )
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
            return dispatch1.combine(
                y_all,
                combine_layout,
                out,
                shared=shared,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )

        def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
            dispatch1.combine(
                y_all, combine_layout, rows_out, shared=shared, start=start, stop=stop
            )

        return combine

    def _submit_next_lookahead(
        self,
        topk_ids_np: np.ndarray,
        next_lookahead: tuple[RouterLookaheadPredictor, ExpertSlotCache] | None,
        lookahead_hidden: torch.Tensor | None,
    ) -> None:
        if next_lookahead is None or lookahead_hidden is None:
            return
        predictor, next_cache = next_lookahead
        live_mask = (topk_ids_np >= 0).any(axis=-1)
        if not live_mask.any():
            return
        if getattr(self, "_fast_lookahead", False):
            p_gpu = predictor.predict_topk_gpu(lookahead_hidden)
            if p_gpu is not None and p_gpu.shape[0] == topk_ids_np.shape[0]:
                pred_slice = p_gpu.cpu().numpy()[live_mask]
                if pred_slice.size > 0:
                    p_uniq = np.unique(pred_slice[pred_slice >= 0])
                    if p_uniq.size > 0:
                        next_cache.prefetch_async(p_uniq.tolist())
                return
        if not live_mask.all():
            live_idx = torch.as_tensor(
                np.flatnonzero(live_mask),
                dtype=torch.long,
                device=lookahead_hidden.device,
            )
            lookahead_input = lookahead_hidden.reshape(
                -1, lookahead_hidden.shape[-1]
            ).index_select(0, live_idx)
        else:
            lookahead_input = lookahead_hidden
        pred_experts = predictor.predict_experts(lookahead_input)
        if pred_experts:
            next_cache.prefetch_async(pred_experts)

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
        next_lookahead: tuple[RouterLookaheadPredictor, ExpertSlotCache] | None = None,
        lookahead_hidden: torch.Tensor | None = None,
        allow_banded: bool = False,
        direct_roce=None,
    ):
        """Run ``plan`` using this layer's zero-copy slot buffers, role-major
        ``w13``/``w2`` overlap, resident-first hit/miss overlap, and optional
        post-layer cross-layer router lookahead."""
        from spark_ds41.tilelang.linear import slice_mxfp8

        if torch.cuda.is_current_stream_capturing():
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

        rows = topk_ids.shape[0]
        is_prefill = rows > self.prefill_protect_rows
        topk_ids_np = topk_ids.detach().cpu().numpy()

        num_experts = getattr(self, "num_experts", None)
        if num_experts is not None and getattr(self, "lfu", None) is not None:
            uniq = np.unique(topk_ids_np)
            if uniq.size > 0 and (uniq[0] < 0 or uniq[-1] >= num_experts):
                uniq = uniq[(uniq >= 0) & (uniq < num_experts)]
            if uniq.size == 0:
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
                if not is_prefill:
                    self._submit_next_lookahead(
                        topk_ids_np, next_lookahead, lookahead_hidden
                    )
                return res
            slots = self.lfu.expert_to_slot[uniq]
            non_static_count = int(
                np.count_nonzero((slots < 0) | (slots >= self.static_slots))
            )
            if non_static_count <= self.dynamic_slots:
                if not is_prefill and getattr(self, "_resident_first_decode", False):
                    res = self._run_resident_first_decode(
                        plan,
                        x,
                        topk_ids,
                        topk_weights,
                        uniq,
                        out,
                        workspace,
                        shared,
                        direct_roce=direct_roce,
                    )
                else:
                    wait_w2 = self.ensure_active(uniq.tolist(), is_prefill=is_prefill)
                    if (
                        is_prefill
                        and out is not None
                        and direct_roce is None
                        and out.dtype == torch.bfloat16
                        and getattr(plan, "can_run_l2_ticket_direct", lambda *_: False)(
                            rows
                        )
                        and _topk_valid_distinct(topk_ids_np)
                    ):
                        res = plan.run_l2_ticket_direct(
                            x,
                            topk_ids,
                            topk_weights,
                            self.weights,
                            out,
                            workspace=workspace,
                            shared=shared,
                            expert_to_slot=self.expert_to_slot_gpu,
                            wait_w2=wait_w2,
                        )
                    elif (
                        is_prefill
                        and allow_banded
                        and out is None
                        and getattr(plan, "can_run_banded", lambda *_: False)(rows)
                        and _topk_valid_distinct(topk_ids_np)
                    ):
                        res = plan.run_banded(
                            x,
                            topk_ids,
                            topk_weights,
                            self.weights,
                            workspace=workspace,
                            shared=shared,
                            expert_to_slot=self.expert_to_slot_gpu,
                            wait_w2=wait_w2,
                        )
                    else:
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
                            **(
                                {"direct_roce": direct_roce}
                                if direct_roce is not None
                                else {}
                            ),
                        )
                if not is_prefill:
                    self._submit_next_lookahead(
                        topk_ids_np, next_lookahead, lookahead_hidden
                    )
                return res
            if getattr(self, "_expert_centric_prefill", False):
                return self._run_expert_centric_prefill(
                    plan,
                    x,
                    topk_ids,
                    topk_weights,
                    uniq,
                    out,
                    workspace,
                    shared,
                    direct_roce=direct_roce,
                )

        windows = self._partition_windows(topk_ids_np)
        if len(windows) <= 1:
            active_experts = windows[0][2] if windows else []
            wait_w2 = self.ensure_active(active_experts, is_prefill=is_prefill)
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
            if not is_prefill:
                self._submit_next_lookahead(
                    topk_ids_np, next_lookahead, lookahead_hidden
                )
            return res

        # Multi-window prefill when a large batch touches > dynamic_slots cold experts.
        if callable(shared):
            shared = shared()
        if out is not None:
            for start, stop, active_experts in windows:
                self.prefill_windows += 1
                wait_w2 = self.ensure_active(active_experts, is_prefill=True)
                x_slice = slice_mxfp8(x, start, stop)
                shared_slice = None if shared is None else shared[start:stop]
                plan.run(
                    x_slice,
                    topk_ids[start:stop],
                    topk_weights[start:stop],
                    self.weights,
                    out[start:stop],
                    workspace=None,
                    shared=shared_slice,
                    expert_to_slot=self.expert_to_slot_gpu,
                    wait_w2=wait_w2,
                )
                if wait_w2 is not None:
                    wait_w2()
                torch.cuda.current_stream(self.device).synchronize()
            return out

        temp_out = torch.empty(
            (rows, plan.hidden),
            dtype=torch.bfloat16 if shared is not None else plan.out_dtype,
            device=self.device,
        )
        for start, stop, active_experts in windows:
            self.prefill_windows += 1
            wait_w2 = self.ensure_active(active_experts, is_prefill=True)
            x_slice = slice_mxfp8(x, start, stop)
            shared_slice = None if shared is None else shared[start:stop]
            plan.run(
                x_slice,
                topk_ids[start:stop],
                topk_weights[start:stop],
                self.weights,
                temp_out[start:stop],
                workspace=None,
                shared=shared_slice,
                expert_to_slot=self.expert_to_slot_gpu,
                wait_w2=wait_w2,
            )
            if wait_w2 is not None:
                wait_w2()
            torch.cuda.current_stream(self.device).synchronize()

        def combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
            rows_out.copy_(temp_out[start:stop])

        return combine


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

    def _build_layer_chunked(
        self,
        pack_path: Path,
        meta: ExpertPackMeta,
        plan,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        num_slots: int,
        static_slots: int,
        initial_experts: Iterable[int] | None,
        router_bias: torch.Tensor | np.ndarray | Sequence[float] | None,
        gate_weight: torch.Tensor | None,
        hotlist_counts: torch.Tensor | np.ndarray | Sequence[float] | None,
        half_life_steps: float,
        prefill_protect_rows: int,
        device: torch.device | str | None,
        checkpoint_key: str,
        background_write: bool,
    ) -> ExpertSlotCache:
        done_event = threading.Event()
        cache = ExpertSlotCache(
            meta,
            pack_path,
            num_slots=num_slots,
            static_slots=static_slots,
            initial_experts=initial_experts,
            router_bias=router_bias,
            gate_weight=gate_weight,
            hotlist_counts=hotlist_counts,
            half_life_steps=half_life_steps,
            prefill_protect_rows=prefill_protect_rows,
            device=device,
            populate_on_init=False,
            disk_ready_event=done_event,
        )

        chunks: list[bytes] = []
        csr_acc = _CSRChunkAccumulator() if meta.narrow_codes else None
        E = meta.num_experts
        step = self.chunk_experts
        prep_dev = cache.device
        for start in range(0, E, step):
            end = min(E, start + step)
            count = end - start
            gu_chunk = plan.prepare_weight(
                w13_weight[start:end].to(prep_dev), w13_scale[start:end].to(prep_dev)
            )
            dn_chunk = plan.prepare_weight(
                w2_weight[start:end].to(prep_dev), w2_scale[start:end].to(prep_dev)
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
            cache.populate_slots_from_chunk_bytes(chunk_buf, start, count)
            chunks.append(bytes(chunk_buf))
            del gu_chunk, dn_chunk

        csr_tensors = csr_acc.finalize() if csr_acc is not None else None
        if csr_tensors is not None:
            cache.set_csr_tensors(csr_tensors)

        if background_write:
            bg_event = self.enqueue_write(
                pack_path,
                meta,
                chunks,
                checkpoint_key=checkpoint_key,
                csr_tensors=csr_tensors,
            )
            cache._disk_ready_event = bg_event
        else:
            wrote = write_layer_expert_file(
                pack_path,
                meta,
                chunks,
                checkpoint_key=checkpoint_key,
                min_free_bytes=self.min_free_bytes,
                use_o_direct=self.use_o_direct,
                csr_tensors=csr_tensors,
            )
            with self._lock:
                if wrote:
                    self.background_writes_completed += 1
                else:
                    self.background_writes_skipped_low_disk += 1
            done_event.set()
            if wrote and pack_path.exists():
                cache._ensure_reader_open()
        return cache

    def build_or_load_layer(
        self,
        layer_name: str,
        meta: ExpertPackMeta,
        plan,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        num_slots: int,
        static_slots: int,
        initial_experts: Iterable[int] | None = None,
        router_bias: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        gate_weight: torch.Tensor | None = None,
        hotlist_counts: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        half_life_steps: float = 64.0,
        prefill_protect_rows: int = 24,
        device: torch.device | str | None = None,
        checkpoint_key: str = "",
        spot_check_seed: int | None = None,
        static_only_on_cached_start: bool = False,
        background_write: bool = True,
    ) -> ExpertSlotCache:
        """Build or load one MoE layer's ``ExpertSlotCache``:
        - Boot 1 (file missing): prepare in small chunks without a full-layer
          staging tensor, populate resident slots directly in RAM, and enqueue
          an atomic background ``O_DIRECT`` write.
        - Boot 2+ (file present): run the 4-expert byte-for-byte spot check
          (``[0, 1, sampled, E - 1]``); on pass, skip preparing the remaining
          ``E - 4`` experts and fill resident slots directly from NVMe; on any
          mismatch, log a warning and transparently rebuild the layer file."""
        pack_path = (
            Path(layer_name)
            if Path(layer_name).is_absolute()
            else (self.cache_dir / f"{layer_name}.bin")
        )
        with self._lock:
            self.stale_tmp_cleaned += cleanup_stale_tmp_files(pack_path.parent)

        if pack_path.exists():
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
                return ExpertSlotCache(
                    meta,
                    pack_path,
                    num_slots=num_slots,
                    static_slots=static_slots,
                    initial_experts=initial_experts,
                    router_bias=router_bias,
                    gate_weight=gate_weight,
                    hotlist_counts=hotlist_counts,
                    half_life_steps=half_life_steps,
                    prefill_protect_rows=prefill_protect_rows,
                    device=device,
                    populate_on_init=True,
                    static_only_on_init=static_only_on_cached_start,
                )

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
            return self._build_layer_chunked(
                pack_path,
                meta,
                plan,
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
                num_slots=num_slots,
                static_slots=static_slots,
                initial_experts=initial_experts,
                router_bias=router_bias,
                gate_weight=gate_weight,
                hotlist_counts=hotlist_counts,
                half_life_steps=half_life_steps,
                prefill_protect_rows=prefill_protect_rows,
                device=device,
                checkpoint_key=checkpoint_key,
                background_write=False,
            )

        return self._build_layer_chunked(
            pack_path,
            meta,
            plan,
            w13_weight,
            w13_scale,
            w2_weight,
            w2_scale,
            num_slots=num_slots,
            static_slots=static_slots,
            initial_experts=initial_experts,
            router_bias=router_bias,
            gate_weight=gate_weight,
            hotlist_counts=hotlist_counts,
            half_life_steps=half_life_steps,
            prefill_protect_rows=prefill_protect_rows,
            device=device,
            checkpoint_key=checkpoint_key,
            background_write=background_write,
        )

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
    ) -> PooledLayerSlotView:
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

        if pack_path.exists():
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


class GlobalExpertSlotPool:
    """Shared zero-copy pinned MoE expert slot pool across all target (and optional
    DSpark draft) layers on unified-memory SM121 (GB10)."""

    _active_pool: GlobalExpertSlotPool | None = None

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
        lookahead_cap: int | None = None,
        lru_window_frac: float | None = None,
    ) -> None:
        if total_slots <= 0:
            raise ValueError(f"total_slots ({total_slots}) must be >= 1")
        self.meta = meta_template
        self.total_slots = int(total_slots)
        self.half_life_steps = float(half_life_steps)
        self._decay = (
            float(0.5 ** (1.0 / self.half_life_steps))
            if self.half_life_steps > 0.0
            else 1.0
        )
        self.prefill_protect_rows = int(prefill_protect_rows)
        self.device = torch.device("cuda" if device is None else device)
        self.disk_cache = disk_cache
        self.cache_dir = cache_dir
        self.model_tag = model_tag
        self.revision = revision
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self._requested_meta_staging_slots = max(1, int(meta_staging_slots))

        S = self.total_slots
        self._allocated = False
        self._reader = None
        self._mod = None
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
        self._free_slots: list[int] = list(range(S - 1, -1, -1))
        self.bg_inflight_map: dict[tuple[int, int], int] = {}
        self.bg_slot_to_key: dict[int, tuple[int, int]] = {}
        self._bg_prev_owner: dict[int, tuple[int, int, float, int]] = {}
        self.bg_demand_set: set[tuple[int, int]] = set()
        _prior_la = np.array(
            [0.96, 0.90, 0.80, 0.68, 0.55, 0.40, 0.30, 0.22], dtype=np.float64
        )
        self._la_col_tot = np.full((4, 8), 32.0, dtype=np.float64)
        self._la_col_hits = 32.0 * np.broadcast_to(_prior_la, (4, 8)).copy()
        # Per-step pre-mutation heat journal for rejected-draft rollback (rows > 1).
        self._step_heat_journal: dict[int, tuple[np.ndarray, dict[int, tuple[float, int, int, bool]]]] = {}
        self._pending_rb_host: torch.Tensor | None = None
        self._pending_rb_event: torch.cuda.Event | None = None
        self._pending_rb_spans: list[tuple[int, int]] | None = None
        self._la_turnover_steps: int = max(16, int(S // 64))
        self.call_counter: int = 1
        self._decay_counter: int = 0
        self._w2_pending: bool = False
        self._prefill_demand_depth: int = 0
        self._y_all_decode_buf: torch.Tensor | None = None
        from spark_ds41.cluster_features import get_expert_offload_config

        eo = get_expert_offload_config()
        self.lookahead_cap: int = max(
            1, int(eo.lookahead_cap if lookahead_cap is None else lookahead_cap)
        )
        self.lru_window_frac: float = float(
            eo.lru_window_frac if lru_window_frac is None else lru_window_frac
        )
        self.max_score: float = 32.0
        self.has_nowait_views: bool = False
        self._pending_nowait_live_rows: int = 0
        self._n_target_views: int = 0
        self.fast_host_route: bool = True
        self.priority_io: bool = True
        self._log_timing_steps: int = 0
        self.decode_steps: int = 0
        self.host_sync_ns: int = 0
        self.host_route_evict_ns: int = 0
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
        """Allocate deferred host-pinned pool buffers, bind waiting layer
        parameters, register pack files with ``io_uring``, and preload each
        registered view's initial hotlist experts."""
        self.defer_allocation = False
        if not self._allocated:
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
        for v in self.views:
            if v._deferred_open_file and v.pack_path.exists():
                v._deferred_open_file = False
                v._ensure_file_registered()
            if v._deferred_preload_experts:
                init_exps = v._deferred_preload_experts
                v._deferred_preload_experts = None
                v.preload_experts_from_disk(init_exps)

    def estimated_allocation_bytes(self) -> int:
        """Return total host-pinned + staging bytes ``_ensure_allocated`` will claim."""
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
        return int(S * slot_bytes + meta_bytes)

    def _ensure_allocated(self) -> None:
        if self._allocated:
            return
        with contextlib.suppress(Exception):
            from spark_ds41.direct_io.direct_loader import release_held_buddy_sponges

            release_held_buddy_sponges(self.device)
        S = self.total_slots
        block_K = 128
        m = self.meta

        self.w13_tiles_host, self.w13_tiles = alloc_pinned_aligned(
            (S * m.n_blocks_13 * m.k_full_13, m.block_N, block_K // 2),
            torch.int8,
            device=self.device,
        )
        self.w13_codes_host, self.w13_codes = alloc_pinned_aligned(
            (
                S * m.n_blocks_13 * m.k_blocks_13,
                m.block_N // 2 if m.narrow_codes else m.block_N,
            ),
            torch.uint8 if m.narrow_codes else torch.uint16,
            device=self.device,
        )
        if m.tail_13 > 0:
            self.w13_tails_host, self.w13_tails = alloc_pinned_aligned(
                (S * m.n_blocks_13, m.block_N, m.tail_13 // 2),
                torch.uint8,
                device=self.device,
            )
        else:
            self.w13_tails_host, self.w13_tails = None, None
        self.w13_base_host, self.w13_base = alloc_pinned_aligned(
            (S, 2 * m.intermediate),
            torch.uint8,
            device=self.device,
        )

        self.w2_tiles_host, self.w2_tiles = alloc_pinned_aligned(
            (S * m.n_blocks_2 * m.k_full_2, m.block_N, block_K // 2),
            torch.int8,
            device=self.device,
        )
        self.w2_codes_host, self.w2_codes = alloc_pinned_aligned(
            (
                S * m.n_blocks_2 * m.k_blocks_2,
                m.block_N // 2 if m.narrow_codes else m.block_N,
            ),
            torch.uint8 if m.narrow_codes else torch.uint16,
            device=self.device,
        )
        if m.tail_2 > 0:
            self.w2_tails_host, self.w2_tails = alloc_pinned_aligned(
                (S * m.n_blocks_2, m.block_N, m.tail_2 // 2),
                torch.uint8,
                device=self.device,
            )
        else:
            self.w2_tails_host, self.w2_tails = None, None
        self.w2_base_host, self.w2_base = alloc_pinned_aligned(
            (S, m.hidden),
            torch.uint8,
            device=self.device,
        )

        meta_stride = m.w13_meta_aligned_bytes + m.w2_meta_aligned_bytes
        meta_slots = max(1, min(S, self._requested_meta_staging_slots))
        meta_bytes = _align_up(max(PAGE_BYTES, meta_slots * meta_stride), PAGE_BYTES)
        self._meta_staging_slots = meta_slots
        self._meta_staging_mmap = mmap.mmap(-1, meta_bytes)
        self._meta_staging_host = torch.frombuffer(
            self._meta_staging_mmap, dtype=torch.uint8
        )
        self._slot_ready_t = torch.ones((S,), dtype=torch.uint8)
        self.slot_ready_np = self._slot_ready_t.numpy()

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
        self._reader = self._mod.open_pool_reader(
            S,
            self.w13_tiles_host.data_ptr(),
            m.w13_tiles_slot_bytes,
            self.w13_codes_host.data_ptr(),
            m.w13_codes_slot_bytes,
            self.w13_tails_host.data_ptr() if self.w13_tails_host is not None else 0,
            m.w13_tails_slot_bytes,
            self.w13_base_host.data_ptr(),
            m.w13_base_slot_bytes,
            m.w13_meta_aligned_bytes,
            self.w2_tiles_host.data_ptr(),
            m.w2_tiles_slot_bytes,
            self.w2_codes_host.data_ptr(),
            m.w2_codes_slot_bytes,
            self.w2_tails_host.data_ptr() if self.w2_tails_host is not None else 0,
            m.w2_tails_slot_bytes,
            self.w2_base_host.data_ptr(),
            m.w2_base_slot_bytes,
            m.w2_meta_aligned_bytes,
            self._meta_staging_host.data_ptr(),
            self._slot_ready_t.data_ptr(),
            self._meta_staging_slots,
        )
        self._allocated = True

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
        return {
            "decode_steps": int(self.decode_steps),
            "host_sync_ns": int(self.host_sync_ns),
            "host_route_evict_ns": int(self.host_route_evict_ns),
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

    def has_pending_step_heat_journal(self) -> bool:
        return bool(self._step_heat_journal)

    def schedule_rejected_draft_rollback_gpu(
        self,
        num_rejected: torch.Tensor | None,
        input_batch: Any,
    ) -> None:
        """Asynchronously stage per-request ``num_rejected`` from speculative
        verification without stalling the GPU stream. Applied automatically before
        the next target step's first eviction or layer-0 journal reset."""
        if num_rejected is None or not self._step_heat_journal:
            return
        num_reqs = int(getattr(input_batch, "num_reqs", 0))
        if num_reqs <= 0:
            return
        q_starts = getattr(input_batch, "query_start_loc_np", None)
        q_lens = getattr(input_batch, "num_scheduled_tokens", None)
        spans: list[tuple[int, int]] = []
        if q_starts is not None and q_lens is not None:
            for i in range(num_reqs):
                qs = int(q_starts[i])
                ql = int(q_lens[i])
                spans.append((qs, qs + ql))
        elif q_starts is not None and len(q_starts) > num_reqs:
            for i in range(num_reqs):
                spans.append((int(q_starts[i]), int(q_starts[i + 1])))
        else:
            return
        if not num_rejected.is_cuda or not torch.cuda.is_available():
            nr_np = num_rejected[:num_reqs].detach().cpu().numpy()
            self._apply_rejected_counts_spans(nr_np, spans)
            return
        if self._pending_rb_host is None or self._pending_rb_host.numel() < num_reqs:
            cap = max(64, num_reqs)
            self._pending_rb_host = torch.empty((cap,), dtype=torch.int32, pin_memory=True)
            self._pending_rb_event = torch.cuda.Event()
        self._pending_rb_host[:num_reqs].copy_(
            num_rejected[:num_reqs].to(torch.int32), non_blocking=True
        )
        assert self._pending_rb_event is not None
        self._pending_rb_event.record(torch.cuda.current_stream(num_rejected.device))
        self._pending_rb_spans = spans

    def _apply_rejected_counts_spans(
        self, nr_np: np.ndarray, spans: list[tuple[int, int]]
    ) -> int:
        if not self._step_heat_journal or not spans:
            self._step_heat_journal.clear()
            return 0
        max_end = max(end for _, end in spans)
        if max_end <= 0:
            self._step_heat_journal.clear()
            return 0
        any_rej = False
        mask = np.ones((max_end,), dtype=np.bool_)
        for i, (qs, qe) in enumerate(spans):
            if i >= nr_np.size:
                break
            rej = int(nr_np[i])
            if rej > 0 and qe > qs:
                rej_start = max(qs + 1, qe - rej)
                if rej_start < qe:
                    mask[rej_start:qe] = False
                    any_rej = True
        if not any_rej:
            self._step_heat_journal.clear()
            return 0
        return self.rollback_rejected_draft_heat(accepted_row_mask=mask)

    def apply_pending_rejected_draft_rollback(self) -> int:
        """Complete any asynchronously scheduled rejected-draft rollback."""
        spans = self._pending_rb_spans
        if spans is None:
            return 0
        self._pending_rb_spans = None
        if self._pending_rb_event is not None:
            self._pending_rb_event.synchronize()
        if self._pending_rb_host is None or not self._step_heat_journal:
            return 0
        nr_np = self._pending_rb_host[: len(spans)].numpy()
        return self._apply_rejected_counts_spans(nr_np, spans)

    def _record_step_heat_snapshot(
        self,
        view_id: int,
        row_topk: np.ndarray,
    ) -> None:
        """Record pre-mutation score/MRU state for experts routed in a multi-row
        decode step so rejected draft positions can be rolled back after verify."""
        if self._pending_rb_spans is not None:
            self.apply_pending_rejected_draft_rollback()
        if row_topk.ndim != 2 or row_topk.shape[0] <= 1:
            return
        if view_id == 0:
            self._step_heat_journal.clear()
        v = self.views[view_id]
        flat = row_topk.reshape(-1)
        valid = flat[(flat >= 0) & (flat < v.num_experts)]
        if valid.size == 0:
            return
        uniq = np.unique(valid)
        pre_state: dict[int, tuple[float, int, int, bool]] = {}
        for e in uniq.tolist():
            ei = int(e)
            slot = int(v.expert_to_slot_np[ei])
            if slot >= 0:
                pre_state[ei] = (
                    float(v.expert_scores[ei]),
                    slot,
                    int(self.slot_last_call[slot]),
                    bool(self.slot_probationary[slot]),
                )
            else:
                pre_state[ei] = (float(v.expert_scores[ei]), -1, 0, True)
        self._step_heat_journal[view_id] = (row_topk.copy(), pre_state)

    def rollback_rejected_draft_heat(
        self,
        *,
        accepted_row_mask: Sequence[bool] | np.ndarray | None = None,
        num_accepted: int | None = None,
        total_rows: int | None = None,
    ) -> int:
        """Revert frequency and MRU heat credit on experts routed exclusively by
        rejected draft positions in the most recent multi-row decode step.

        Cold misses loaded solely for rejected draft positions are demoted to
        probationary so they can be reclaimed immediately on the next miss.
        Returns the number of ``(layer, expert)`` entries rolled back.
        """
        if not self._step_heat_journal:
            return 0
        mask_arr: np.ndarray | None = None
        if accepted_row_mask is not None:
            mask_arr = np.asarray(accepted_row_mask, dtype=np.bool_).reshape(-1)
        elif num_accepted is not None:
            n_acc = max(0, int(num_accepted))
            if total_rows is not None:
                n_tot = max(0, int(total_rows))
            else:
                n_tot = max(int(rt.shape[0]) for rt, _ in self._step_heat_journal.values())
            mask_arr = np.zeros((n_tot,), dtype=np.bool_)
            # Row 0 is the verified input token plus ``num_accepted`` accepted drafts.
            keep_rows = min(n_tot, 1 + n_acc)
            if keep_rows > 0:
                mask_arr[:keep_rows] = True
        else:
            self._step_heat_journal.clear()
            return 0

        rolled_back = 0
        for vid, (row_topk, pre_state) in self._step_heat_journal.items():
            if not (0 <= vid < len(self.views)):
                continue
            v = self.views[vid]
            n_r = int(row_topk.shape[0])
            row_mask = mask_arr[:n_r]
            if row_mask.size < n_r:
                padded = np.ones((n_r,), dtype=np.bool_)
                padded[: row_mask.size] = row_mask
                row_mask = padded
            if bool(np.all(row_mask)):
                continue
            acc_flat = row_topk[row_mask].reshape(-1)
            rej_flat = row_topk[~row_mask].reshape(-1)
            acc_set = {int(e) for e in acc_flat.tolist() if 0 <= int(e) < v.num_experts}
            rej_only = {
                int(e) for e in rej_flat.tolist() if 0 <= int(e) < v.num_experts
            } - acc_set
            for ei in rej_only:
                snap = pre_state.get(ei)
                if snap is None:
                    continue
                prev_score, prev_slot, prev_lc, prev_prob = snap
                v.expert_scores[ei] = max(0.0, float(prev_score))
                cur_slot = int(v.expert_to_slot_np[ei])
                if (
                    cur_slot >= 0
                    and int(self.slot_owner_layer[cur_slot]) == vid
                    and int(self.slot_owner_expert[cur_slot]) == ei
                ):
                    self.slot_score[cur_slot] = float(v.expert_scores[ei])
                    if prev_slot < 0:
                        # Cold-loaded strictly for a rejected draft row: demote immediately.
                        self.slot_last_call[cur_slot] = 0
                        self.slot_probationary[cur_slot] = True
                    else:
                        self.slot_last_call[cur_slot] = int(prev_lc)
                        self.slot_probationary[cur_slot] = bool(prev_prob)
                rolled_back += 1
        self._step_heat_journal.clear()
        return rolled_back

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
        logger.warning(
            "[expert_pool_timing] steps=%d (+%d) sync=%.2f ms/step "
            "host_route_evict=%.2f ms/step w13_wait=%.2f ms/step "
            "(bg_busy=%.2f [%d] bg_idle=%.2f [%d]) w2_wait=%.2f ms/step "
            "hit_rate=%.1f%% misses=%.2f/step la_hits=%.2f/step bg_MiB=%.1f/step "
            "prom=%d cancel=%d/%d",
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
            d["bg_bytes_read"] / (ds * 1048576.0),
            d["bg_promoted"],
            d["bg_cancelled_unstarted"],
            d["bg_aborted_partial"],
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

    def poll_completed_bg(self) -> int:
        if self._reader is None:
            return 0
        self._mod.drain_ready_cqes(self._reader)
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
            self._mod.pump_dspark_window(self._reader, int(low_bg_cap_bytes))
            landed += self._land_ready_bg_slots()
        else:
            landed += self.poll_completed_bg()
        return landed

    def prefetch_next_target_hotlist_for_prefill(
        self,
        cur_view_id: int,
        *,
        protected_slots: set[int] | None = None,
    ) -> int:
        """Pre-stage top cold topic/hotlist experts for the next target MoE view
        during long-context prefill attention/indexer compute using ONLY free or
        already-probationary overflow slots (zero eviction of active decode/tail slots)."""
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

    def wait_all_pending(self) -> None:
        if self._reader is None:
            return
        if self._w2_pending:
            self._mod.wait_role(self._reader, self._mod.ROLE_ALL)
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
            np.minimum(
                v.expert_scores[exps] + 1.0, self.max_score, out=v.expert_scores[exps]
            )
            self.slot_score[slots] = v.expert_scores[exps]
        else:
            v.expert_scores[exps] += 0.05
            self.slot_score[slots] = np.maximum(
                self.slot_score[slots], v.expert_scores[exps]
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

        if self._pending_rb_spans is not None and not is_prefill:
            self.apply_pending_rejected_draft_rollback()
        exps_sorted = sorted(int(e) for e in experts)
        chosen: list[int] = []
        picked_victims: list[int] = []
        while self._free_slots and len(chosen) < k:
            chosen.append(self._free_slots.pop())

        rem = k - len(chosen)
        if rem > 0:
            if not stream_synced and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
            if (
                self.fast_host_route
                and self._reader is not None
                and self._mod is not None
                and hasattr(self._mod, "pool_select_victims")
                and rem <= 128
            ):
                prot_list: list[int] = []
                if protected_slots is not None and len(protected_slots) > 0:
                    prot_list.extend(int(x) for x in protected_slots)
                if chosen:
                    prot_list.extend(chosen)
                prot_bytes = (
                    np.asarray(prot_list, dtype=np.int32).tobytes()
                    if prot_list
                    else b""
                )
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
                )
                if (len(picked_bytes) // 4) < rem and self.bg_inflight_map:
                    for _, bg_slot in list(self.bg_inflight_map.items()):
                        self._mod.wait_slot_ready(self._reader, bg_slot)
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
                    self._mod.wait_slot_ready(self._reader, bg_slot)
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
        if getattr(self, "_reader", None) is not None:
            self._mod.close_reader(self._reader)
            self._reader = None
        self._meta_staging_host = None
        mm = getattr(self, "_meta_staging_mmap", None)
        if mm is not None:
            self._meta_staging_mmap = None
            mm.close()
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
        self.static_slots = 0
        self.dynamic_slots = int(pool.total_slots)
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
        mv = memoryview(chunk_bytes)
        o_w13_codes = m.w13_tiles_slot_bytes
        o_w13_meta = o_w13_codes + m.w13_codes_slot_bytes
        o_w2_base_off = m.w13_role_bytes
        o_w2_codes = o_w2_base_off + m.w2_tiles_slot_bytes
        o_w2_meta = o_w2_codes + m.w2_codes_slot_bytes

        p = self.pool
        w13_tiles_u8 = p.w13_tiles_host.view(torch.uint8).reshape(-1).numpy()
        w13_codes_u8 = p.w13_codes_host.view(torch.uint8).reshape(-1).numpy()
        w13_tails_u8 = (
            p.w13_tails_host.view(torch.uint8).reshape(-1).numpy()
            if p.w13_tails_host is not None
            else None
        )
        w13_base_u8 = p.w13_base_host.view(torch.uint8).reshape(-1).numpy()
        w2_tiles_u8 = p.w2_tiles_host.view(torch.uint8).reshape(-1).numpy()
        w2_codes_u8 = p.w2_codes_host.view(torch.uint8).reshape(-1).numpy()
        w2_tails_u8 = (
            p.w2_tails_host.view(torch.uint8).reshape(-1).numpy()
            if p.w2_tails_host is not None
            else None
        )
        w2_base_u8 = p.w2_base_host.view(torch.uint8).reshape(-1).numpy()

        populated = 0
        for e_local in range(chunk_count):
            exp = chunk_start_expert + e_local
            if not (0 <= exp < self.num_experts):
                continue
            slot = int(self.expert_to_slot_np[exp])
            if slot < 0:
                continue
            rec = mv[e_local * m.expert_stride : (e_local + 1) * m.expert_stride]
            s_t13 = slot * m.w13_tiles_slot_bytes
            w13_tiles_u8[s_t13 : s_t13 + m.w13_tiles_slot_bytes] = np.frombuffer(
                rec[0 : m.w13_tiles_slot_bytes], dtype=np.uint8
            )
            s_c13 = slot * m.w13_codes_slot_bytes
            w13_codes_u8[s_c13 : s_c13 + m.w13_codes_slot_bytes] = np.frombuffer(
                rec[o_w13_codes : o_w13_codes + m.w13_codes_slot_bytes], dtype=np.uint8
            )
            if w13_tails_u8 is not None and m.w13_tails_slot_bytes > 0:
                s_tl13 = slot * m.w13_tails_slot_bytes
                w13_tails_u8[s_tl13 : s_tl13 + m.w13_tails_slot_bytes] = np.frombuffer(
                    rec[o_w13_meta : o_w13_meta + m.w13_tails_slot_bytes], dtype=np.uint8
                )
            s_b13 = slot * m.w13_base_slot_bytes
            w13_base_u8[s_b13 : s_b13 + m.w13_base_slot_bytes] = np.frombuffer(
                rec[
                    o_w13_meta + m.w13_tails_slot_bytes : o_w13_meta
                    + m.w13_tails_slot_bytes
                    + m.w13_base_slot_bytes
                ],
                dtype=np.uint8,
            )
            s_t2 = slot * m.w2_tiles_slot_bytes
            w2_tiles_u8[s_t2 : s_t2 + m.w2_tiles_slot_bytes] = np.frombuffer(
                rec[o_w2_base_off : o_w2_base_off + m.w2_tiles_slot_bytes], dtype=np.uint8
            )
            s_c2 = slot * m.w2_codes_slot_bytes
            w2_codes_u8[s_c2 : s_c2 + m.w2_codes_slot_bytes] = np.frombuffer(
                rec[o_w2_codes : o_w2_codes + m.w2_codes_slot_bytes], dtype=np.uint8
            )
            if w2_tails_u8 is not None and m.w2_tails_slot_bytes > 0:
                s_tl2 = slot * m.w2_tails_slot_bytes
                w2_tails_u8[s_tl2 : s_tl2 + m.w2_tails_slot_bytes] = np.frombuffer(
                    rec[o_w2_meta : o_w2_meta + m.w2_tails_slot_bytes], dtype=np.uint8
                )
            s_b2 = slot * m.w2_base_slot_bytes
            w2_base_u8[s_b2 : s_b2 + m.w2_base_slot_bytes] = np.frombuffer(
                rec[
                    o_w2_meta + m.w2_tails_slot_bytes : o_w2_meta
                    + m.w2_tails_slot_bytes
                    + m.w2_base_slot_bytes
                ],
                dtype=np.uint8,
            )
            populated += 1
        self.slots_populated_in_ram += populated
        return populated

    def preload_experts_from_disk(self, initial_experts: Sequence[int]) -> int:
        prev_resident = {
            exp
            for exp in range(self.num_experts)
            if int(self.expert_to_slot_np[exp]) >= 0
        }
        self.reserve_initial_slots(initial_experts)
        fidx = self._ensure_file_registered()
        pairs = sorted(
            (exp, int(self.expert_to_slot_np[exp]))
            for exp in range(self.num_experts)
            if int(self.expert_to_slot_np[exp]) >= 0 and exp not in prev_resident
        )
        if not pairs:
            return 0
        p = self.pool
        for start in range(0, len(pairs), 128):
            sub = pairs[start : start + 128]
            f_arr = np.full(len(sub), fidx, dtype=np.int32)
            e_arr = np.asarray([x[0] for x in sub], dtype=np.int32)
            s_arr = np.asarray([x[1] for x in sub], dtype=np.int32)
            p._mod.submit_pool_reads(
                p._reader, f_arr.tobytes(), e_arr.tobytes(), s_arr.tobytes(), False
            )
            p._mod.wait_role(p._reader, p._mod.ROLE_ALL)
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
            p._mod.wait_role(p._reader, p._mod.ROLE_ALL)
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

        p._mod.wait_role(p._reader, p._mod.ROLE_W13)

        def _wait_w2() -> None:
            if p._w2_pending:
                p._mod.wait_role(p._reader, p._mod.ROLE_W2)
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
        behind_demand: bool,
        protected_slots: set[int] | None = None,
        live_row_mask: int | None = None,
    ) -> int:
        p = self.pool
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
        ranked_cols, grid = predictor.collect_pre_synced_ranked_with_col_cpu(
            n_pred_rows, max_pred_rows=max_pred, live_row_mask=live_row_mask
        )
        ru_fn = getattr(predictor, "collect_pre_synced_runner_ups_cpu", None)
        if callable(ru_fn):
            runner_ups = ru_fn(
                n_pred_rows, max_pred_rows=max_pred, live_row_mask=live_row_mask
            )
            if runner_ups:
                next_view.record_runner_up_shadow_heat(runner_ups)
        if grid is not None:
            next_view._last_la_grid = (n_live, grid)
        if not ranked_cols:
            return 0
        min_prob = 0.72 if behind_demand else 0.56
        cap, max_inf = p.scaled_lookahead_budget(
            n_live, behind_demand=behind_demand
        )
        ranked_probs: list[tuple[int, float]] = []
        for ei, col in ranked_cols:
            pr = p.la_emp_prob(n_live, col)
            if pr >= min_prob:
                ranked_probs.append((ei, pr))
        if not ranked_probs:
            return 0
        return next_view.prefetch_async(
            (),
            max_prefetch=cap,
            exclude_view_id=self.view_id,
            protected_slots=protected_slots,
            allow_behind_demand=True,
            max_bg_inflight=max_inf,
            stream_synced=True,
            ranked_with_probs=ranked_probs,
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
        topk_np = topk_ids.detach().cpu().numpy()
        if not is_prefill and not self.nowait_decode:
            p.host_sync_ns += time.perf_counter_ns() - t_sync0
        t_host0 = time.perf_counter_ns()
        if not self.nowait_decode and p._pending_nowait_live_rows > 0:
            p.drain_captured_nowait_views(stream_synced=True, tick=tick)
        valid_flat = topk_np[topk_np >= 0]
        if valid_flat.size == 0:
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
        uniq = np.unique(valid_flat)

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
            return self._run_prefill(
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
                allow_banded=allow_banded,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
        if rows > 1 and not self.nowait_decode:
            p._record_step_heat_snapshot(self.view_id, topk_np)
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
        allow_banded: bool = False,
        direct_roce=None,
    ):
        p = self.pool
        p.wait_all_pending()
        if p.bg_inflight_map and p._reader is not None:
            waited_bg = False
            for ei in uniq.tolist():
                bg_s = p.bg_inflight_map.get((self.view_id, int(ei)))
                if bg_s is not None:
                    p._mod.wait_slot_ready(p._reader, int(bg_s))
                    self.lookahead_hits += 1
                    waited_bg = True
            if waited_bg:
                p.poll_completed_bg()
        rows, topk = topk_ids.shape
        # Identify experts routed by the last ~64 prompt tokens (ordered from the
        # final prompt token backwards so decode-adjacent tokens have top priority).
        tail_exps_ordered: list[int] = []
        if topk_np is not None and topk_np.ndim == 2 and topk_np.shape[0] > 0:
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
                    protected_slots=set(int(s) for s in slots.tolist() if int(s) >= 0),
                )
            return res0

        n_target = max(1, sum(1 for v in p.views if not v.nowait_decode))
        nowait_reserved = sum(
            int(p.layer_min_floor[v.view_id]) for v in p.views if v.nowait_decode
        )
        fair_share = (
            max(1, p.total_slots // max(1, len(p.views)))
            if self.nowait_decode
            else max(16, (p.total_slots - nowait_reserved) // n_target)
        )
        prefill_wave = max(
            1,
            min(
                96,
                p.total_slots,
                max(1, fair_share // 2),
            ),
        )

        p._prefill_demand_depth += 1
        if p._mod is not None and hasattr(p._mod, "set_prefill_demand_depth"):
            p._mod.set_prefill_demand_depth(int(p._prefill_demand_depth))
        try:
            if (
                int(cold_exps.size) <= prefill_wave
                and int(uniq.size) <= p.total_slots
            ):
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
                            protected_slots=active_prot,
                        )

                    return _run_single_wave_prefill(_wait_w2_and_hotlist)
                return _run_single_wave_prefill(wait_w2)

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
                p.total_slots, max(fair_share, min(208, int(fair_share * 1.25)))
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

                avail_unprotected = max(0, p.total_slots - int(resident_exps.size))
                wave0_len = min(prefill_wave, total_cold, avail_unprotected)
                if wave0_len > 0:
                    batch0 = cold_exps[:wave0_len]
                    fidx = self._ensure_file_registered()
                    alloc0_exps, wave0_slots = p.allocate_slots(
                        self.view_id,
                        batch0.tolist(),
                        protected_slots=set(hit_slots.tolist()),
                        is_prefill=True,
                        probationary=False,
                        stream_synced=True,
                        tick=tick,
                    )
                    if len(alloc0_exps) < wave0_len:
                        raise RuntimeError(
                            f"GlobalExpertSlotPool had only {len(alloc0_exps)}/{wave0_len} slots available"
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
                    prefetched_next = (batch0, wave0_slots)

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
                    p._mod.wait_role(p._reader, p._mod.ROLE_W13)
                else:
                    if prev_gpu_event is not None:
                        prev_gpu_event.synchronize()
                        prev_gpu_event = None
                    step_len = min(prefill_wave, total_cold - batch_start)
                    batch_arr = cold_exps[batch_start : batch_start + step_len]
                    self.prefill_windows += 1
                    fidx = self._ensure_file_registered()
                    tail_prot = _tail_protected_slots()
                    if len(tail_prot) + step_len > p.total_slots:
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
                    p._mod.wait_role(p._reader, p._mod.ROLE_W13)

                next_start = batch_start + step_len
                next_prefetched_box: list[tuple[np.ndarray, list[int]] | None] = [None]
                wait_done = [False]
                prev_ev_box: list[torch.cuda.Event | None] = [prev_gpu_event]

                def _wait_w2_and_prefetch_next() -> None:
                    if wait_done[0]:
                        return
                    wait_done[0] = True
                    if p._w2_pending:
                        p._mod.wait_role(p._reader, p._mod.ROLE_W2)
                        p._w2_pending = False
                        p.poll_completed_bg()
                    if next_start < total_cold:
                        if prev_ev_box[0] is not None:
                            prev_ev_box[0].synchronize()
                            prev_ev_box[0] = None
                        prot_next = set(cur_wave_slots)
                        avail_for_next = max(0, p.total_slots - len(prot_next))
                        next_len = min(
                            prefill_wave, total_cold - next_start, avail_for_next
                        )
                        if next_len > 0:
                            tail_p = _tail_protected_slots()
                            if (
                                tail_p
                                and len(prot_next | tail_p) + next_len <= p.total_slots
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
            torch.cuda.current_stream(self.device).synchronize()
        else:
            stage_host[:n_elem].copy_(topk_ids.reshape(-1))
        p.host_sync_ns += time.perf_counter_ns() - t_sync0

        t_host0 = time.perf_counter_ns()
        io_wait_ns = 0

        if p._pending_nowait_live_rows > 0:
            p.drain_captured_nowait_views(stream_synced=True, tick=tick)

        if p._w2_pending:
            tw0 = time.perf_counter_ns()
            p._mod.wait_role(p._reader, p._mod.ROLE_ALL)
            io_wait_ns += time.perf_counter_ns() - tw0
            p._w2_pending = False
        p.poll_completed_bg()
        if rows > 1:
            p._record_step_heat_snapshot(
                self.view_id, stage_host.numpy()[:n_elem].reshape(rows, topk)
            )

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
        self.hits += int(n_hits)
        self.lookahead_hits += int(la_promoted)

        if self._last_la_grid is not None:
            la_r, la_g = self._last_la_grid
            self._last_la_grid = None
            if max_live_row > 0:
                st_np = stage_host.numpy()[: max_live_row * topk]
                actual_set = {int(v) for v in st_np.tolist() if v >= 0}
                p.record_la_outcomes(
                    la_r, la_g, actual_set, live_row_mask=int(live_row_mask)
                )

        if n_hits == 0 and n_misses == 0:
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
            if next_lookahead is not None and p.lookahead_cap > 0:
                if pre_staged_la_rows > 0:
                    la_sub = self._submit_pre_synced_lookahead(
                        next_lookahead,
                        live_rows=max_live_row,
                        pre_staged_la_rows=pre_staged_la_rows,
                        tick=tick,
                        behind_demand=False,
                        protected_slots=hit_prot,
                        live_row_mask=int(live_row_mask),
                    )
                else:
                    la_ticket = self._enqueue_coordinated_lookahead_gpu(
                        None,
                        next_lookahead,
                        lookahead_hidden,
                        live_rows_hint=max_live_row,
                        live_row_mask=int(live_row_mask),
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
                wait_w2=None,
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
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

        miss_list = np.frombuffer(miss_bytes, dtype=np.int32).tolist()

        if n_hits == 0:
            raw_misses_0: list[int] = []
            bg_wait_0: list[tuple[int, int]] = []
            for ei in miss_list:
                bg_key = (self.view_id, int(ei))
                if bg_key in p.bg_inflight_map:
                    bg_slot = p.bg_inflight_map.pop(bg_key)
                    p.bg_slot_to_key.pop(bg_slot, None)
                    p._bg_prev_owner.pop(bg_slot, None)
                    p.bg_demand_set.discard(bg_key)
                    bg_wait_0.append((int(ei), bg_slot))
                    self.lookahead_hits += 1
                    self.hits += 1
                else:
                    self.misses += 1
                    raw_misses_0.append(int(ei))

            prom_bytes_0 = b""
            if bg_wait_0:
                for ei, bg_slot in bg_wait_0:
                    p._set_owner(bg_slot, self.view_id, ei)
                    p.slot_probationary[bg_slot] = False
                    p.slot_alloc_tick[bg_slot] = tick
                    self.expert_scores[ei] = min(
                        p.max_score, float(self.expert_scores[ei]) + 1.0
                    )
                    p.slot_score[bg_slot] = float(self.expert_scores[ei])
                    p.slot_last_call[bg_slot] = tick
                prom_bytes_0 = np.asarray(
                    [s for _, s in bg_wait_0], dtype=np.int32
                ).tobytes()

            miss_slots0: list[int] = []
            if raw_misses_0:
                fidx = self._ensure_file_registered()
                protected0 = {s for _, s in bg_wait_0}
                alloc_exps0, miss_slots0 = p.allocate_slots(
                    self.view_id,
                    raw_misses_0,
                    protected_slots=protected0,
                    is_prefill=False,
                    probationary=False,
                    stream_synced=True,
                    tick=tick,
                )
                if len(alloc_exps0) < len(raw_misses_0):
                    raise RuntimeError(
                        f"GlobalExpertSlotPool had only {len(alloc_exps0)}/{len(raw_misses_0)} slots available"
                    )
                f_arr0 = np.full(len(alloc_exps0), fidx, dtype=np.int32)
                e_arr0 = np.asarray(alloc_exps0, dtype=np.int32)
                s_arr0 = np.asarray(miss_slots0, dtype=np.int32)
                p._mod.submit_pool_reads(
                    p._reader,
                    f_arr0.tobytes(),
                    e_arr0.tobytes(),
                    s_arr0.tobytes(),
                    False,
                    prom_bytes_0,
                )
                p._w2_pending = True
            elif prom_bytes_0:
                self._ensure_file_registered()
                p._mod.submit_pool_reads(
                    p._reader, b"", b"", b"", False, prom_bytes_0
                )
                p._w2_pending = True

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

            prot_all0 = set(miss_slots0) | {s for _, s in bg_wait_0}
            if next_lookahead is not None and p.lookahead_cap > 0:
                if pre_staged_la_rows > 0:
                    self._submit_pre_synced_lookahead(
                        next_lookahead,
                        live_rows=max_live_row,
                        pre_staged_la_rows=pre_staged_la_rows,
                        tick=tick,
                        behind_demand=bool(raw_misses_0 or prom_bytes_0),
                        protected_slots=prot_all0,
                        live_row_mask=int(live_row_mask),
                    )
                elif la_ticket is not None:
                    _la_cap, _la_inf = p.scaled_lookahead_budget(
                        max_live_row, behind_demand=bool(raw_misses_0 or prom_bytes_0)
                    )
                    self._finish_coordinated_lookahead_cpu(
                        la_ticket,
                        cap=_la_cap,
                        allow_behind_demand=bool(raw_misses_0),
                        max_bg_inflight=_la_inf,
                    )

            wait_w2_0: Callable[[], None] | None = None
            if p._w2_pending:
                tw0 = time.perf_counter_ns()
                p._mod.wait_role(p._reader, p._mod.ROLE_W13)
                io_wait_ns += time.perf_counter_ns() - tw0

                def _wait_w2_only() -> None:
                    if p._w2_pending:
                        p._mod.wait_role(p._reader, p._mod.ROLE_W2)
                        p._w2_pending = False
                        p.poll_completed_bg()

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
            if p.priority_io and next_lookahead is None and not p._w2_pending:
                p.drain_deferred_nowait_if_idle(
                    max_inflight=2,
                    protected_slots=prot_all0,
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

        hit_slots_list = np.frombuffer(hit_bytes, dtype=np.int32).tolist()
        raw_misses: list[int] = []
        bg_wait_slots: list[tuple[int, int]] = []
        for ei in miss_list:
            bg_key = (self.view_id, int(ei))
            if bg_key in p.bg_inflight_map:
                bg_slot = p.bg_inflight_map.pop(bg_key)
                p.bg_slot_to_key.pop(bg_slot, None)
                p._bg_prev_owner.pop(bg_slot, None)
                p.bg_demand_set.discard(bg_key)
                bg_wait_slots.append((int(ei), bg_slot))
                self.lookahead_hits += 1
                self.hits += 1
            else:
                self.misses += 1
                raw_misses.append(int(ei))

        prom_bytes = b""
        if bg_wait_slots:
            for ei, bg_slot in bg_wait_slots:
                p._set_owner(bg_slot, self.view_id, ei)
                p.slot_probationary[bg_slot] = False
                p.slot_alloc_tick[bg_slot] = tick
                self.expert_scores[ei] = min(
                    p.max_score, float(self.expert_scores[ei]) + 1.0
                )
                p.slot_score[bg_slot] = float(self.expert_scores[ei])
                p.slot_last_call[bg_slot] = tick
            prom_bytes = np.asarray(
                [s for _, s in bg_wait_slots], dtype=np.int32
            ).tobytes()

        miss_slots_allocated: list[int] = []
        if raw_misses:
            fidx = self._ensure_file_registered()
            protected = set(hit_slots_list) | {s for _, s in bg_wait_slots}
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

        prot_all = (
            set(hit_slots_list)
            | set(miss_slots_allocated)
            | {s for _, s in bg_wait_slots}
        )
        if next_lookahead is not None and p.lookahead_cap > 0:
            if pre_staged_la_rows > 0:
                self._submit_pre_synced_lookahead(
                    next_lookahead,
                    live_rows=max_live_row,
                    pre_staged_la_rows=pre_staged_la_rows,
                    tick=tick,
                    behind_demand=bool(raw_misses or prom_bytes),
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
            p._mod.wait_role(p._reader, p._mod.ROLE_W13)
            io_wait_ns += time.perf_counter_ns() - tw0

            def _wait_w2() -> None:
                if p._w2_pending:
                    p._mod.wait_role(p._reader, p._mod.ROLE_W2)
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
            p._mod.wait_role(p._reader, p._mod.ROLE_ALL)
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
                bg_wait_slots.append((int(ei), p.bg_inflight_map.pop(bg_key)))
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
            p._mod.wait_slot_ready(p._reader, bg_slot)
            io_wait_ns += time.perf_counter_ns() - tw0
            p._set_owner(bg_slot, self.view_id, ei)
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
            p._mod.wait_role(p._reader, p._mod.ROLE_W13)
            io_wait_ns += time.perf_counter_ns() - tw0

            def _wait_w2() -> None:
                if p._w2_pending:
                    p._mod.wait_role(p._reader, p._mod.ROLE_W2)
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
