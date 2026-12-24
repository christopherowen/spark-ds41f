# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure TileLang kernels for DeepSeek-V4.1 row-masked LoRA execution.

Every kernel uses a fixed, batch-size-independent reduction tree (``BLOCK_M = 16``
and static ``SPLIT_K`` derived solely from ``(k, r_total)``), early-exits 16-row
tiles whose ``lora_rows`` marks are all zero, sanitizes unmarked/out-of-bounds/
non-finite rows to ``0.0`` before ``T.gemm`` so no corrupt or padding row can
leak ``NaN`` across a Tensor Core tile, and writes outputs only on rows with
``lora_rows[row] != 0``.
"""

# No `from __future__ import annotations`: TileLang inspects prim_func
# annotations eagerly to resolve symbolic shapes.
from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import prepare

BLOCK_M = 16
_BF16_MAX = 3.3895313892515355e38

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
}

_DTYPES: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}


def _kernel(factory: Any, *key: Any) -> Any:
    k = _KERNELS.get((id(factory), key))
    if k is None:
        k = _KERNELS[(id(factory), key)] = factory(*key)
    return k


def _pick_block_k(k_per_split: int, *, mxfp8: bool = False) -> int:
    candidates = (64, 32) if mxfp8 else (64, 32, 16)
    for bk in candidates:
        if k_per_split % bk == 0:
            return bk
    raise ValueError(
        f"k_per_split={k_per_split} must be divisible by {candidates[-1]}"
    )


def _pick_block_col(cols: int) -> int:
    for bc in (64, 32, 16):
        if cols % bc == 0:
            return bc
    raise ValueError(f"column dimension {cols} must be a multiple of 16")


def _pick_threads(block_a: int, block_b: int) -> int:
    if block_a >= 32 and block_b >= 32:
        return 128
    return 32


def select_split_k(k: int, r_total: int = 64, *, mxfp8: bool = False) -> int:
    """Fixed batch-invariant ``SPLIT_K`` derived solely from static ``(k, r_total)``."""
    del r_total
    min_bk = 32 if mxfp8 else 16
    if k % min_bk != 0:
        raise ValueError(f"LoRA K={k} must be divisible by {min_bk}")
    pref_bk = 64 if k % 64 == 0 else (32 if k % 32 == 0 else 16)
    target = 8 if k >= 4096 else (4 if k >= 1280 else 1)
    for sk in (8, 4, 2, 1):
        if sk <= target and (k % (sk * pref_bk) == 0):
            return sk
    for sk in (8, 4, 2, 1):
        if sk <= target and (k % (sk * min_bk) == 0):
            return sk
    return 1


_LORA_PART_BUFFERS: dict[torch.device, torch.Tensor] = {}


def _pack_1d_in(t: torch.Tensor) -> torch.Tensor:
    n = int(t.shape[0])
    if n == 0 or t.stride(0) == 1:
        return t
    if n == 1:
        return t.as_strided((1,), (1,), t.storage_offset())
    tc = t.contiguous()
    return tc if tc.stride(0) == 1 else tc.as_strided((n,), (1,), tc.storage_offset())


def _pack_1d_inout(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    n = int(t.shape[0])
    if n == 0 or t.stride(0) == 1:
        return t, False
    if n == 1:
        return t.as_strided((1,), (1,), t.storage_offset()), False
    tc = t.contiguous()
    if tc.stride(0) != 1:
        tc = tc.as_strided((n,), (1,), tc.storage_offset())
    return tc, True


def _pack_2d_in(t: torch.Tensor) -> torch.Tensor:
    m, n = int(t.shape[0]), int(t.shape[1])
    if m == 0 or (t.stride(1) == 1 and t.stride(0) == n):
        return t
    if m == 1 and t.stride(1) == 1:
        return t.as_strided((1, n), (n, 1), t.storage_offset())
    tc = t.contiguous()
    return (
        tc
        if (tc.stride(1) == 1 and tc.stride(0) == n)
        else tc.as_strided((m, n), (n, 1), tc.storage_offset())
    )


def _pack_2d_inout(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    m, n = int(t.shape[0]), int(t.shape[1])
    if m == 0 or (t.stride(1) == 1 and t.stride(0) == n):
        return t, False
    if m == 1 and t.stride(1) == 1:
        return t.as_strided((1, n), (n, 1), t.storage_offset()), False
    tc = t.contiguous()
    if tc.stride(1) != 1 or tc.stride(0) != n:
        tc = tc.as_strided((m, n), (n, 1), tc.storage_offset())
    return tc, True


def _pack_3d(t: torch.Tensor) -> torch.Tensor:
    d0, d1, d2 = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    s0, s1 = d1 * d2, d2
    if d0 == 0 or (t.stride(2) == 1 and t.stride(1) == s1 and t.stride(0) == s0):
        return t
    if d0 == 1 and t.stride(2) == 1 and (d1 <= 1 or t.stride(1) == s1):
        return t.as_strided((d0, d1, d2), (s0, s1, 1), t.storage_offset())
    tc = t.contiguous()
    if tc.stride(2) != 1 or tc.stride(1) != s1 or tc.stride(0) != s0:
        tc = tc.as_strided((d0, d1, d2), (s0, s1, 1), tc.storage_offset())
    return tc


def _normalize_cuda_device(
    device: torch.device | str | None = None,
) -> torch.device | None:
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return dev
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        return torch.device("cuda", idx)
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized():
            mgr_dev = torch.device(current_workspace_manager()._device)
            if mgr_dev.type == "cuda":
                idx = (
                    torch.cuda.current_device()
                    if mgr_dev.index is None
                    else mgr_dev.index
                )
                return torch.device("cuda", idx)
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


def required_workspace_bytes(
    max_num_tokens: int,
    max_rank: int = 128,
    max_split_k: int = 8,
) -> int:
    """Bytes required in the dedicated per-device ``_LORA_PART_BUFFERS`` for ``Part``."""
    return int(max_num_tokens) * int(max_split_k) * int(max_rank) * 4


def _acquire_part_buffer(
    rows: int,
    split_k: int,
    r_total: int,
    device: torch.device,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    needed_elems = rows * split_k * r_total
    needed_bytes = needed_elems * 4
    if workspace is not None:
        buf = getattr(workspace, "buffer", None)
        if isinstance(workspace, torch.Tensor):
            raw_u8 = workspace.view(torch.uint8).reshape(-1)
            if raw_u8.device == device and raw_u8.numel() >= needed_bytes:
                return _pack_3d(
                    raw_u8[:needed_bytes]
                    .view(torch.float32)
                    .view(rows, split_k, r_total)
                )
        elif hasattr(workspace, "get_tensors"):
            views = workspace.get_tensors([((rows, split_k, r_total), torch.float32)])
            return _pack_3d(views[0])
        elif isinstance(buf, torch.Tensor):
            raw_u8 = buf.view(torch.uint8).reshape(-1)
            if raw_u8.device == device and raw_u8.numel() >= needed_bytes:
                return _pack_3d(
                    raw_u8[:needed_bytes]
                    .view(torch.float32)
                    .view(rows, split_k, r_total)
                )
    if device.type == "cuda":
        dev = _normalize_cuda_device(device)
        assert dev is not None
        cur = _LORA_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < needed_bytes:
            cur = torch.empty((needed_bytes,), dtype=torch.uint8, device=dev)
            _LORA_PART_BUFFERS[dev] = cur
        return _pack_3d(
            cur[:needed_bytes].view(torch.float32).view(rows, split_k, r_total)
        )
    return _pack_3d(
        torch.empty((rows, split_k, r_total), dtype=torch.float32, device=device)
    )


def reserve_lora_workspace(
    max_num_tokens: int,
    max_rank: int = 128,
    max_split_k: int = 8,
    device: torch.device | str | None = None,
) -> int:
    """Pre-allocate the dedicated disjoint per-device ``Part`` buffer before KV/memory
    profiling so ``lora_mxfp8_add_inplace`` never aliases live ``(xq, sf)`` views
    inside ``current_preallocated_workspace()``."""
    req_bytes = required_workspace_bytes(
        max_num_tokens, max_rank=max_rank, max_split_k=max_split_k
    )
    if req_bytes <= 0:
        return 0
    dev = _normalize_cuda_device(device)
    if dev is not None and dev.type == "cuda":
        cur = _LORA_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < req_bytes:
            _LORA_PART_BUFFERS[dev] = torch.empty(
                (req_bytes,), dtype=torch.uint8, device=dev
            )
    return req_bytes


_MXFP8_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

__device__ __forceinline__ float ds41_mxfp8_to_f32_clean(
    unsigned char raw,
    unsigned char scale_u8) {
  if (scale_u8 == 0xFFu || (raw & 0x7Fu) == 0x7Fu) {
    return 0.0f;
  }
  __nv_fp8_e4m3 v;
  *reinterpret_cast<unsigned char*>(&v) = raw;
  unsigned int s_bits = (scale_u8 == 0u)
      ? 0x00400000u
      : (static_cast<unsigned int>(scale_u8) << 23);
  float prod = static_cast<float>(v) * __uint_as_float(s_bits);
  if (!isfinite(prod)) {
    return 0.0f;
  }
  const float kBf16Max = 3.3895313892515355e38f;
  if (prod > kBf16Max) prod = kBf16Max;
  if (prod < -kBf16Max) prod = -kBf16Max;
  return prod;
}
"""


@tilelang.jit(pass_configs=_PASS)
def lora_down_bf16_kernel(k: int, r_total: int, split_k: int):
    if k % split_k != 0:
        raise ValueError(f"k={k} must be divisible by split_k={split_k}")
    k_per_split = k // split_k
    block_K = _pick_block_k(k_per_split, mxfp8=False)
    block_R = _pick_block_col(r_total)
    threads = _pick_threads(block_K, block_R)
    k_blocks = k_per_split // block_K
    r_tiles = r_total // block_R
    M = T.dynamic("M")

    @T.prim_func
    def lora_down_bf16(
        X: T.Tensor((M, k), T.bfloat16),
        A: T.Tensor((k, r_total), T.bfloat16),
        lora_rows: T.Tensor((M,), T.int32),
        Part: T.Tensor((M, split_k, r_total), T.float32),
    ):
        with T.Kernel(
            r_tiles, split_k, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_r, pid_sk, pid_m):
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if lora_rows[m0 + i] != 0:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            r0 = pid_r * block_R
            k_base = pid_sk * k_per_split
            X_shared = T.alloc_shared((BLOCK_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_K, block_R), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_R), T.float32)
            acc = T.alloc_fragment((BLOCK_M, block_R), T.float32)
            T.clear(acc)

            for ko in T.serial(k_blocks):
                k0 = k_base + ko * block_K
                for idx in T.serial((BLOCK_M * block_K) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_K
                    ci = flat % block_K
                    row = m0 + ri
                    if row < M:
                        if lora_rows[row] != 0:
                            val = X[row, k0 + ci]
                            vf = T.Cast(T.float32, val)
                            X_shared[ri, ci] = T.if_then_else(
                                T.isfinite(vf), val, T.bfloat16(0)
                            )
                        else:
                            X_shared[ri, ci] = T.bfloat16(0)
                    else:
                        X_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_K * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    a_val = A[k0 + ri, r0 + ci]
                    af = T.Cast(T.float32, a_val)
                    A_shared[ri, ci] = T.if_then_else(
                        T.isfinite(af), a_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(X_shared, A_shared, acc)
                T.sync_threads()

            T.copy(acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_R) // threads):
                flat = idx * threads + tx
                ri = flat // block_R
                ci = flat % block_R
                row = m0 + ri
                if row < M:
                    Part[row, pid_sk, r0 + ci] = Out_shared[ri, ci]

    return lora_down_bf16


@tilelang.jit(pass_configs=_PASS)
def lora_down_mxfp8_kernel(k: int, r_total: int, split_k: int):
    if k % 32 != 0 or k % split_k != 0:
        raise ValueError(
            f"MXFP8 k={k} must be divisible by 32 and split_k={split_k}"
        )
    k_per_split = k // split_k
    block_K = _pick_block_k(k_per_split, mxfp8=True)
    block_R = _pick_block_col(r_total)
    threads = _pick_threads(block_K, block_R)
    k_blocks = k_per_split // block_K
    r_tiles = r_total // block_R
    n_scale_blocks = k // 32
    M = T.dynamic("M")
    xq_stride = T.dynamic("xq_stride", "int64")
    scale_stride = T.dynamic("scale_stride", "int64")

    @T.prim_func
    def lora_down_mxfp8(
        Xq: T.StridedTensor((M, k), (xq_stride, 1), T.uint8),
        Xs: T.StridedTensor((M, n_scale_blocks), (scale_stride, 1), T.uint8),
        A: T.Tensor((k, r_total), T.bfloat16),
        lora_rows: T.Tensor((M,), T.int32),
        Part: T.Tensor((M, split_k, r_total), T.float32),
    ):
        with T.Kernel(
            r_tiles, split_k, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_r, pid_sk, pid_m):
            T.import_source(_MXFP8_HEADER)
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if lora_rows[m0 + i] != 0:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            r0 = pid_r * block_R
            k_base = pid_sk * k_per_split
            X_shared = T.alloc_shared((BLOCK_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_K, block_R), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_R), T.float32)
            acc = T.alloc_fragment((BLOCK_M, block_R), T.float32)
            T.clear(acc)

            for ko in T.serial(k_blocks):
                k0 = k_base + ko * block_K
                for idx in T.serial((BLOCK_M * block_K) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_K
                    ci = flat % block_K
                    row = m0 + ri
                    col = k0 + ci
                    if row < M:
                        if lora_rows[row] != 0:
                            X_shared[ri, ci] = T.Cast(
                                T.bfloat16,
                                T.call_extern(
                                    "float32",
                                    "ds41_mxfp8_to_f32_clean",
                                    Xq[row, col],
                                    Xs[row, col // 32],
                                ),
                            )
                        else:
                            X_shared[ri, ci] = T.bfloat16(0)
                    else:
                        X_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_K * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    a_val = A[k0 + ri, r0 + ci]
                    af = T.Cast(T.float32, a_val)
                    A_shared[ri, ci] = T.if_then_else(
                        T.isfinite(af), a_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(X_shared, A_shared, acc)
                T.sync_threads()

            T.copy(acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_R) // threads):
                flat = idx * threads + tx
                ri = flat // block_R
                ci = flat % block_R
                row = m0 + ri
                if row < M:
                    Part[row, pid_sk, r0 + ci] = Out_shared[ri, ci]

    return lora_down_mxfp8


@tilelang.jit(pass_configs=_PASS)
def lora_up_add_kernel(r_total: int, n: int, split_k: int):
    block_R = _pick_block_col(r_total)
    block_N = _pick_block_col(n)
    threads = _pick_threads(block_R, block_N)
    r_steps = r_total // block_R
    n_tiles = n // block_N
    M = T.dynamic("M")

    @T.prim_func
    def lora_up_add(
        Part: T.Tensor((M, split_k, r_total), T.float32),
        B: T.Tensor((r_total, n), T.bfloat16),
        lora_rows: T.Tensor((M,), T.int32),
        Out: T.Tensor((M, n), T.bfloat16),
    ):
        with T.Kernel(
            n_tiles, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_n, pid_m):
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if lora_rows[m0 + i] != 0:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            n0 = pid_n * block_N
            A_red_shared = T.alloc_shared((BLOCK_M, block_R), T.bfloat16)
            B_shared = T.alloc_shared((block_R, block_N), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_N), T.float32)
            out_acc = T.alloc_fragment((BLOCK_M, block_N), T.float32)
            T.clear(out_acc)

            for ro in T.serial(r_steps):
                r0 = ro * block_R
                for idx in T.serial((BLOCK_M * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    row = m0 + ri
                    if row < M:
                        if lora_rows[row] != 0:
                            s_acc = T.alloc_var(T.float32, init=0.0)
                            for sk in T.serial(split_k):
                                p_val = Part[row, sk, r0 + ci]
                                s_acc = s_acc + T.if_then_else(
                                    T.isfinite(p_val), p_val, T.float32(0.0)
                                )
                            s_clamped = T.max(
                                T.min(s_acc, T.float32(_BF16_MAX)),
                                T.float32(-_BF16_MAX),
                            )
                            A_red_shared[ri, ci] = T.Cast(T.bfloat16, s_clamped)
                        else:
                            A_red_shared[ri, ci] = T.bfloat16(0)
                    else:
                        A_red_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_R * block_N) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_N
                    ci = flat % block_N
                    b_val = B[r0 + ri, n0 + ci]
                    bf = T.Cast(T.float32, b_val)
                    B_shared[ri, ci] = T.if_then_else(
                        T.isfinite(bf), b_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(A_red_shared, B_shared, out_acc)
                T.sync_threads()

            T.copy(out_acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_N) // threads):
                flat = idx * threads + tx
                ri = flat // block_N
                ci = flat % block_N
                row = m0 + ri
                if row < M:
                    if lora_rows[row] != 0:
                        cur = T.Cast(T.float32, Out[row, n0 + ci])
                        dl = Out_shared[ri, ci]
                        dl_clean = T.if_then_else(
                            T.isfinite(dl), dl, T.float32(0.0)
                        )
                        Out[row, n0 + ci] = T.Cast(T.bfloat16, cur + dl_clean)

    return lora_up_add


@tilelang.jit(pass_configs=_PASS)
def lora_row_select_kernel(dtype: str, width: int, select_marked: bool = True):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(width, threads), 1)

    @T.prim_func
    def row_select(
        src: T.Tensor((rows, width), dtype),
        lora_rows: T.Tensor((rows,), T.int32),
        dst: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            if select_marked:
                if lora_rows[row] == 0:
                    T.thread_return()
            else:
                if lora_rows[row] != 0:
                    T.thread_return()
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < width:
                    dst[row, c] = src[row, c]

    return row_select


# ---------------------------------------------------------------------------
# Exact fixed-order CPU tile emulator (solely for non-GPU unit tests on CPU;
# zero matrix-multiply calls, identical BLOCK_M=16 & SPLIT_K reduction tree).
# ---------------------------------------------------------------------------


def _cpu_decode_mxfp8_to_bf16(
    xq_u8: torch.Tensor, xs_u8: torch.Tensor
) -> torch.Tensor:
    rows, k = xq_u8.shape
    del rows
    n_blk = k // 32
    raw = xq_u8.to(torch.int32)
    sc = xs_u8[:, :n_blk].to(torch.int32).repeat_interleave(32, dim=1)
    bad = (sc == 0xFF) | ((raw & 0x7F) == 0x7F)

    sign = torch.where((raw & 0x80) != 0, -1.0, 1.0)
    exp = (raw >> 3) & 0x0F
    mant = (raw & 0x07).to(torch.float32)
    val = torch.where(
        exp == 0,
        sign * (mant * (2.0**-9)),
        sign * (1.0 + mant * 0.125) * torch.pow(2.0, (exp - 7).to(torch.float32)),
    )
    sc_clamped = torch.clamp(sc, 0, 254)
    s_f32 = torch.where(
        sc_clamped == 0,
        torch.full_like(val, 2.0**-127),
        torch.pow(2.0, (sc_clamped - 127).to(torch.float32)),
    )
    prod = torch.where(bad, torch.zeros_like(val), val * s_f32)
    prod = torch.where(torch.isfinite(prod), prod, torch.zeros_like(prod))
    prod = torch.clamp(prod, -_BF16_MAX, _BF16_MAX)
    return prod.to(torch.bfloat16)


def _cpu_lora_down(
    x_bf16: torch.Tensor,
    a_bf16: torch.Tensor,
    lora_rows: torch.Tensor,
    part_f32: torch.Tensor,
    split_k: int,
    block_k: int,
) -> None:
    m, k = x_bf16.shape
    k_per_split = k // split_k
    k_blocks = k_per_split // block_k
    a_f = a_bf16.to(torch.float32)
    a_clean = torch.where(torch.isfinite(a_f), a_f, torch.zeros_like(a_f))
    for m0 in range(0, m, BLOCK_M):
        m1 = min(m0 + BLOCK_M, m)
        tile_marks = lora_rows[m0:m1]
        if not bool((tile_marks != 0).any().item()):
            continue
        row_mask = (tile_marks != 0).unsqueeze(1)
        x_tile = x_bf16[m0:m1].to(torch.float32)
        x_tile = torch.where(
            row_mask & torch.isfinite(x_tile), x_tile, torch.zeros_like(x_tile)
        )
        for sk in range(split_k):
            k_base = sk * k_per_split
            acc = torch.zeros((m1 - m0, a_bf16.shape[1]), dtype=torch.float32)
            for ko in range(k_blocks):
                k0 = k_base + ko * block_k
                k1 = k0 + block_k
                acc = acc + (
                    x_tile[:, k0:k1, None] * a_clean[None, k0:k1, :]
                ).sum(dim=1)
            part_f32[m0:m1, sk, :] = acc


def _cpu_lora_up_reduce(
    part_f32: torch.Tensor,
    b_bf16: torch.Tensor,
    lora_rows: torch.Tensor,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    m, split_k, r_total = part_f32.shape
    block_r = _pick_block_col(r_total)
    r_steps = r_total // block_r
    b_f = b_bf16.to(torch.float32)
    b_clean = torch.where(torch.isfinite(b_f), b_f, torch.zeros_like(b_f))
    delta = torch.zeros((m, b_bf16.shape[1]), dtype=torch.float32)
    active_tiles: list[tuple[int, int]] = []
    for m0 in range(0, m, BLOCK_M):
        m1 = min(m0 + BLOCK_M, m)
        tile_marks = lora_rows[m0:m1]
        if not bool((tile_marks != 0).any().item()):
            continue
        active_tiles.append((m0, m1))
        row_mask = (tile_marks != 0).unsqueeze(1)
        s_acc = torch.zeros((m1 - m0, r_total), dtype=torch.float32)
        for sk in range(split_k):
            pv = part_f32[m0:m1, sk, :]
            pv = torch.where(
                row_mask & torch.isfinite(pv), pv, torch.zeros_like(pv)
            )
            s_acc = s_acc + pv
        s_clamped = torch.clamp(s_acc, -_BF16_MAX, _BF16_MAX)
        a_red = torch.where(
            row_mask,
            s_clamped.to(torch.bfloat16),
            torch.zeros_like(s_clamped, dtype=torch.bfloat16),
        ).to(torch.float32)
        out_acc = torch.zeros((m1 - m0, b_bf16.shape[1]), dtype=torch.float32)
        for ro in range(r_steps):
            r0 = ro * block_r
            r1 = r0 + block_r
            out_acc = out_acc + (
                a_red[:, r0:r1, None] * b_clean[None, r0:r1, :]
            ).sum(dim=1)
        delta[m0:m1] = out_acc
    return delta, active_tiles


# ---------------------------------------------------------------------------
# Public dispatch & pre-declaration helpers
# ---------------------------------------------------------------------------


def lora_bf16_add_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
    *,
    split_k: int | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``out[r] += bf16(x[r] @ a) @ b`` on ``lora_rows[r] != 0`` rows."""
    m, k = x.shape
    if m == 0:
        return out
    r_total, n = b.shape
    if a.shape != (k, r_total) or out.shape != (m, n):
        raise ValueError(
            f"LoRA BF16 shape mismatch: x={tuple(x.shape)} a={tuple(a.shape)} "
            f"b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if lora_rows.shape[0] < m:
        raise ValueError(f"lora_rows length {lora_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(lora_rows[:m])
    sk = select_split_k(k, r_total, mxfp8=False) if split_k is None else int(split_k)
    x_c = _pack_2d_in(x)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, x.device, workspace)
    if x.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(lora_down_bf16_kernel, k, r_total, sk)(x_c, a_c, rows_m, part)
        _kernel(lora_up_add_kernel, r_total, n, sk)(part, b_c, rows_m, out_c)
        if out_copied:
            out.copy_(out_c)
        return out

    bk = _pick_block_k(k // sk, mxfp8=False)
    _cpu_lora_down(x_c, a_c, rows_m, part, sk, bk)
    delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m)
    for m0, m1 in active_tiles:
        for r in range(m0, m1):
            if int(rows_m[r].item()) != 0:
                dl = delta[r]
                dl = torch.where(torch.isfinite(dl), dl, torch.zeros_like(dl))
                out[r] = (out[r].to(torch.float32) + dl).to(out.dtype)
    return out


def lora_bf16_down_reduce(
    x: torch.Tensor,
    a: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    split_k: int | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the BF16-reduced down-projection ``mid[r] = bf16(sum_sk(Part[r, sk]))``
    on marked rows (zeros elsewhere), matching ``lora_bf16_add_inplace`` to 0 ULP."""
    m, k = x.shape
    r_total = int(a.shape[1])
    if a.shape != (k, r_total):
        raise ValueError(
            f"LoRA BF16 down-reduce shape mismatch: x={tuple(x.shape)} a={tuple(a.shape)}"
        )
    if out is None:
        out = torch.zeros((m, r_total), dtype=torch.bfloat16, device=x.device)
    elif out.shape != (m, r_total) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"LoRA BF16 down-reduce out mismatch: expected ({m}, {r_total}) bf16, "
            f"got {tuple(out.shape)} {out.dtype}"
        )
    if m == 0:
        return out
    if lora_rows.shape[0] < m:
        raise ValueError(f"lora_rows length {lora_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(lora_rows[:m])
    sk = select_split_k(k, r_total, mxfp8=False) if split_k is None else int(split_k)
    x_c = _pack_2d_in(x)
    a_c = _pack_2d_in(a)
    part = _acquire_part_buffer(m, sk, r_total, x.device, workspace)
    if x.is_cuda:
        _kernel(lora_down_bf16_kernel, k, r_total, sk)(x_c, a_c, rows_m, part)
    else:
        bk = _pick_block_k(k // sk, mxfp8=False)
        _cpu_lora_down(x_c, a_c, rows_m, part, sk, bk)
    # Match lora_up_add_kernel's exact serial split_k FP32 accumulation, non-finite
    # zeroing, BF16_MAX clamp, and BF16 cast per marked row (zeros on unmarked rows).
    row_mask = (rows_m != 0).unsqueeze(1)
    s_acc = torch.zeros((m, r_total), dtype=torch.float32, device=x.device)
    for sk_i in range(sk):
        pv = part[:, sk_i, :]
        pv = torch.where(row_mask & torch.isfinite(pv), pv, torch.zeros_like(pv))
        s_acc = s_acc + pv
    s_clamped = torch.clamp(s_acc, -_BF16_MAX, _BF16_MAX)
    mid = torch.where(
        row_mask,
        s_clamped.to(torch.bfloat16),
        torch.zeros((m, r_total), dtype=torch.bfloat16, device=x.device),
    )
    out.copy_(mid)
    return out


def lora_up_bf16_add_inplace(
    mid: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Apply the up-projection ``out[r] += mid[r] @ b`` on marked rows where ``mid``
    is a BF16 down-projected tensor from ``lora_bf16_down_reduce``."""
    m, r_total = mid.shape
    if m == 0:
        return out
    n = int(b.shape[1])
    if b.shape != (r_total, n) or out.shape != (m, n):
        raise ValueError(
            f"LoRA BF16 up-add shape mismatch: mid={tuple(mid.shape)} "
            f"b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if lora_rows.shape[0] < m:
        raise ValueError(f"lora_rows length {lora_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(lora_rows[:m])
    b_c = _pack_2d_in(b)
    # Every finite BF16 value converts losslessly to FP32 and back in lora_up_add.
    part = _pack_2d_in(mid).to(torch.float32).unsqueeze(1).contiguous()
    if mid.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(lora_up_add_kernel, r_total, n, 1)(part, b_c, rows_m, out_c)
        if out_copied:
            out.copy_(out_c)
        return out
    delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m)
    for m0, m1 in active_tiles:
        for r in range(m0, m1):
            if int(rows_m[r].item()) != 0:
                dl = delta[r]
                dl = torch.where(torch.isfinite(dl), dl, torch.zeros_like(dl))
                out[r] = (out[r].to(torch.float32) + dl).to(out.dtype)
    return out


def lora_mxfp8_add_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
    *,
    split_k: int | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``out[r] += bf16(dequant(values[r], scales[r]) @ a) @ b`` on marked rows."""
    m = int(rows)
    if m == 0:
        return out
    k = int(values.shape[1])
    r_total, n = b.shape
    if a.shape != (k, r_total) or out.shape != (m, n):
        raise ValueError(
            f"LoRA MXFP8 shape mismatch: values={tuple(values.shape)} rows={m} "
            f"a={tuple(a.shape)} b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if lora_rows.shape[0] < m:
        raise ValueError(f"lora_rows length {lora_rows.shape[0]} < rows={m}")
    rows_m = _pack_1d_in(lora_rows[:m])
    sk = select_split_k(k, r_total, mxfp8=True) if split_k is None else int(split_k)
    xq_u8 = values.view(torch.uint8)[:m]
    if xq_u8.stride(-1) != 1:
        xq_u8 = _pack_2d_in(xq_u8)
    xs_u8 = scales.view(torch.uint8)[:m, : k // 32]
    if xs_u8.stride(-1) != 1:
        xs_u8 = _pack_2d_in(xs_u8)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, values.device, workspace)
    if values.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(lora_down_mxfp8_kernel, k, r_total, sk)(
            xq_u8, xs_u8, a_c, rows_m, part
        )
        _kernel(lora_up_add_kernel, r_total, n, sk)(part, b_c, rows_m, out_c)
        if out_copied:
            out.copy_(out_c)
        return out

    x_bf16 = _cpu_decode_mxfp8_to_bf16(xq_u8.contiguous(), xs_u8.contiguous())
    bk = _pick_block_k(k // sk, mxfp8=True)
    _cpu_lora_down(x_bf16, a_c, rows_m, part, sk, bk)
    delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m)
    for m0, m1 in active_tiles:
        for r in range(m0, m1):
            if int(rows_m[r].item()) != 0:
                dl = delta[r]
                dl = torch.where(torch.isfinite(dl), dl, torch.zeros_like(dl))
                out[r] = (out[r].to(torch.float32) + dl).to(out.dtype)
    return out


def lora_row_select_bf16(
    base: torch.Tensor,
    lora_out: torch.Tensor,
    lora_rows: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select ``lora_out[r]`` where ``lora_rows[r] != 0`` and ``base[r]`` otherwise.

    Unmarked rows keep ``base``'s exact bits with zero arithmetic touched.
    """
    if base.shape != lora_out.shape or base.dtype != lora_out.dtype:
        raise ValueError(
            f"row_select mismatch: {tuple(base.shape)} {base.dtype} vs "
            f"{tuple(lora_out.shape)} {lora_out.dtype}"
        )
    m = base.shape[0]
    if out is None:
        out = base.clone()
    elif out.data_ptr() != base.data_ptr():
        out.copy_(base)
    if m == 0:
        return out
    if lora_rows.shape[0] < m:
        raise ValueError(f"lora_rows length {lora_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(lora_rows[:m])
    width = int(base[0].numel())
    other_2d = _pack_2d_in(lora_out.reshape(m, width))
    if base.is_cuda:
        dt = _DTYPES[base.dtype]
        try:
            out_view = out.view(m, width)
        except RuntimeError:
            out_c = _pack_2d_in(out.reshape(m, width)).clone()
            _kernel(lora_row_select_kernel, dt, width, True)(
                other_2d, rows_m, out_c
            )
            out.copy_(out_c.view(out.shape))
        else:
            out_c, out_copied = _pack_2d_inout(out_view)
            _kernel(lora_row_select_kernel, dt, width, True)(
                other_2d, rows_m, out_c
            )
            if out_copied:
                out_view.copy_(out_c)
        return out
    out_2d = out.reshape(m, width)
    for r in range(m):
        if int(rows_m[r].item()) != 0:
            out_2d[r].copy_(other_2d[r])
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(out.shape))
    return out


def build_lora_kernel_calls(
    *,
    bf16_lora_shapes: set[tuple[int, int, int]],
    mxfp8_lora_shapes: set[tuple[int, int, int]],
    row_select_widths: set[int] | None = None,
    bf16_down_shapes: set[tuple[int, int]] | None = None,
    up_only_shapes: set[tuple[int, int]] | None = None,
) -> list[prepare.TileLangCall]:
    """Build all ``prepare.TileLangCall``s needed by the LoRA runtime on this rank."""
    calls: list[prepare.TileLangCall] = []
    down_bf16_keys: set[tuple[int, int, int]] = set()
    up_shapes: set[tuple[int, int, int]] = set()

    for k, r_total, n in sorted(bf16_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=False)
        down_bf16_keys.add((k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    if bf16_down_shapes:
        for k, r_total in sorted(bf16_down_shapes):
            sk = select_split_k(k, r_total, mxfp8=False)
            down_bf16_keys.add((k, r_total, sk))

    for k, r_total, sk in sorted(down_bf16_keys):
        calls.append(prepare.call(lora_down_bf16_kernel, k, r_total, sk))

    for k, r_total, n in sorted(mxfp8_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=True)
        calls.append(prepare.call(lora_down_mxfp8_kernel, k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    if up_only_shapes:
        for r_total, n in sorted(up_only_shapes):
            up_shapes.add((r_total, n, 1))

    for r_total, n, sk in sorted(up_shapes):
        calls.append(prepare.call(lora_up_add_kernel, r_total, n, sk))

    if row_select_widths:
        for width in sorted(row_select_widths):
            calls.append(
                prepare.call(lora_row_select_kernel, "bfloat16", int(width), True)
            )

    return calls


def declare_lora_kernels(
    *,
    bf16_lora_shapes: set[tuple[int, int, int]],
    mxfp8_lora_shapes: set[tuple[int, int, int]],
    row_select_widths: set[int] | None = None,
    bf16_down_shapes: set[tuple[int, int]] | None = None,
    up_only_shapes: set[tuple[int, int]] | None = None,
) -> None:
    """Register every live static TileLang LoRA kernel key with ``prepare.declare``."""
    call_list = build_lora_kernel_calls(
        bf16_lora_shapes=bf16_lora_shapes,
        mxfp8_lora_shapes=mxfp8_lora_shapes,
        row_select_widths=row_select_widths,
        bf16_down_shapes=bf16_down_shapes,
        up_only_shapes=up_only_shapes,
    )
    if not call_list:
        return

    def bind() -> None:
        for fn, args, _ in call_list:
            _kernel(fn, *args)

    prepare.declare(lambda: call_list, bind=bind)


__all__ = [
    "BLOCK_M",
    "build_lora_kernel_calls",
    "declare_lora_kernels",
    "lora_bf16_add_inplace",
    "lora_bf16_down_reduce",
    "lora_down_bf16_kernel",
    "lora_down_mxfp8_kernel",
    "lora_mxfp8_add_inplace",
    "lora_row_select_bf16",
    "lora_row_select_kernel",
    "lora_up_add_kernel",
    "lora_up_bf16_add_inplace",
    "required_workspace_bytes",
    "reserve_lora_workspace",
    "select_split_k",
]
