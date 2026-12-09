# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure TileLang kernels for DeepSeek-V4.1 recurrent-depth loop execution.

Every kernel uses a fixed, batch-size-independent reduction tree (``BLOCK_M = 16``
and static ``SPLIT_K`` derived solely from ``(k, r_total)``), early-exits 16-row
tiles whose ``loop_rows`` marks are all zero, sanitizes unmarked/out-of-bounds/
non-finite rows to ``0.0`` before ``T.gemm`` so no corrupt or padding row can
leak ``NaN`` across a Tensor Core tile, and writes outputs only on rows with
``loop_rows[row] != 0``.
"""

# No `from __future__ import annotations`: TileLang inspects prim_func
# annotations eagerly to resolve symbolic shapes.
from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import prepare

BLOCK_M = 16
ENTRY_EPS = 1.0e-6
LOOP_CD_MAX_GAIN = 4.0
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

_SLOT_DTYPES: dict[torch.dtype, str] = {
    torch.int32: "int32",
    torch.int64: "int64",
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


def select_entry_split_k(hidden: int, r_total: int = 128, *, anchor_only: bool = False) -> int:
    """Matched ``SPLIT_K`` for ``WorkspaceEntry`` so ``2-Pass`` (``k = 2 * hidden``)
    and ``1-Pass Anchor-Only`` (``k = hidden``) share identical K-split boundaries."""
    pair_sk = select_split_k(2 * hidden, r_total, mxfp8=False)
    pref_bk = 64 if hidden % 64 == 0 else (32 if hidden % 32 == 0 else 16)
    if pair_sk >= 2 and (pair_sk % 2 == 0) and (hidden % ((pair_sk // 2) * pref_bk) == 0):
        anc_sk = pair_sk // 2
    else:
        anc_sk = 1
        pair_sk = 2 if (2 * hidden) % (2 * pref_bk) == 0 else 1
    return anc_sk if anchor_only else pair_sk


_LOOP_PART_BUFFERS: dict[torch.device, torch.Tensor] = {}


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


def _normalize_cuda_device(device: torch.device | str | None = None) -> torch.device | None:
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
                idx = torch.cuda.current_device() if mgr_dev.index is None else mgr_dev.index
                return torch.device("cuda", idx)
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


def required_workspace_bytes(
    max_num_tokens: int,
    max_r: int = 128,
    max_split_k: int = 8,
) -> int:
    """Bytes required in the dedicated per-device ``_LOOP_PART_BUFFERS`` for ``Part``."""
    return int(max_num_tokens) * int(max_split_k) * int(max_r) * 4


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
                    raw_u8[:needed_bytes].view(torch.float32).view(rows, split_k, r_total)
                )
        elif hasattr(workspace, "get_tensors"):
            views = workspace.get_tensors([((rows, split_k, r_total), torch.float32)])
            return _pack_3d(views[0])
        elif isinstance(buf, torch.Tensor):
            raw_u8 = buf.view(torch.uint8).reshape(-1)
            if raw_u8.device == device and raw_u8.numel() >= needed_bytes:
                return _pack_3d(
                    raw_u8[:needed_bytes].view(torch.float32).view(rows, split_k, r_total)
                )
    if device.type == "cuda":
        dev = _normalize_cuda_device(device)
        assert dev is not None
        cur = _LOOP_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < needed_bytes:
            cur = torch.empty((needed_bytes,), dtype=torch.uint8, device=dev)
            _LOOP_PART_BUFFERS[dev] = cur
        return _pack_3d(
            cur[:needed_bytes].view(torch.float32).view(rows, split_k, r_total)
        )
    return _pack_3d(torch.empty((rows, split_k, r_total), dtype=torch.float32, device=device))


def reserve_loop_workspace(
    max_num_tokens: int,
    max_r: int = 128,
    max_split_k: int = 8,
    *,
    device: torch.device | str | None = None,
) -> int:
    """Pre-allocate the dedicated disjoint per-device ``Part`` buffer before KV/memory
    profiling so ``loop_lora_mxfp8_add_inplace`` never aliases live ``(xq, sf)``
    views inside ``current_preallocated_workspace()``."""
    req_bytes = required_workspace_bytes(max_num_tokens, max_r=max_r, max_split_k=max_split_k)
    if req_bytes <= 0:
        return 0
    dev = _normalize_cuda_device(device)
    if dev is not None and dev.type == "cuda":
        cur = _LOOP_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < req_bytes:
            _LOOP_PART_BUFFERS[dev] = torch.empty((req_bytes,), dtype=torch.uint8, device=dev)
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
def loop_lora_down_bf16_kernel(k: int, r_total: int, split_k: int):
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
        loop_rows: T.Tensor((M,), T.int32),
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
                    if loop_rows[m0 + i] != 0:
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
                        if loop_rows[row] != 0:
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
def loop_lora_down_mxfp8_kernel(k: int, r_total: int, split_k: int):
    if k % 32 != 0 or k % split_k != 0:
        raise ValueError(f"MXFP8 k={k} must be divisible by 32 and split_k={split_k}")
    k_per_split = k // split_k
    block_K = _pick_block_k(k_per_split, mxfp8=True)
    block_R = _pick_block_col(r_total)
    threads = _pick_threads(block_K, block_R)
    k_blocks = k_per_split // block_K
    r_tiles = r_total // block_R
    n_scale_blocks = k // 32
    M = T.dynamic("M")
    scale_stride = T.dynamic("scale_stride", "int64")

    @T.prim_func
    def lora_down_mxfp8(
        Xq: T.Tensor((M, k), T.uint8),
        Xs: T.StridedTensor((M, n_scale_blocks), (scale_stride, 1), T.uint8),
        A: T.Tensor((k, r_total), T.bfloat16),
        loop_rows: T.Tensor((M,), T.int32),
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
                    if loop_rows[m0 + i] != 0:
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
                        if loop_rows[row] != 0:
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
def loop_lora_up_add_kernel(r_total: int, n: int, split_k: int):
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
        loop_rows: T.Tensor((M,), T.int32),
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
                    if loop_rows[m0 + i] != 0:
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
                        if loop_rows[row] != 0:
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
                    if loop_rows[row] != 0:
                        cur = T.Cast(T.float32, Out[row, n0 + ci])
                        dl = Out_shared[ri, ci]
                        dl_clean = T.if_then_else(T.isfinite(dl), dl, T.float32(0.0))
                        Out[row, n0 + ci] = T.Cast(T.bfloat16, cur + dl_clean)

    return lora_up_add


@T.macro
def _block_reduce_max_f32(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = T.max(smem[tx], smem[tx + stride])
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@T.macro
def _block_reduce_sum_f32(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = smem[tx] + smem[tx + stride]
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@tilelang.jit(pass_configs=_PASS)
def loop_entry_norm_anchor_kernel(hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def entry_norm_anchor(
        anchor: T.Tensor((rows, hidden), T.bfloat16),
        loop_rows: T.Tensor((rows,), T.int32),
        norm_a: T.Tensor((rows, hidden), T.bfloat16),
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            if loop_rows[row] == 0:
                T.thread_return()
            smem = T.alloc_shared((threads,), T.float32)
            af = T.alloc_local((per_thread,), T.float32)
            max_a = T.alloc_var(T.float32, init=0.0)
            bad_a = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    raw_a = T.Cast(T.float32, anchor[row, c])
                    fin_a = T.isfinite(raw_a)
                    bad_a = T.if_then_else(fin_a, bad_a, T.float32(1.0))
                    clean_a = T.if_then_else(fin_a, raw_a, T.float32(0.0))
                    af[i] = clean_a
                    max_a = T.max(max_a, T.abs(clean_a))
                else:
                    af[i] = T.float32(0.0)

            peak_a = _block_reduce_max_f32(max_a, smem, tx, threads)
            any_bad = _block_reduce_max_f32(bad_a, smem, tx, threads)

            if (any_bad > T.float32(0.0)) or (peak_a <= T.float32(0.0)):
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        norm_a[row, c] = T.bfloat16(0)
            else:
                sum_u2 = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        ua = af[i] / peak_a
                        sum_u2 = sum_u2 + ua * ua
                mean_u2 = _block_reduce_sum_f32(sum_u2, smem, tx, threads) * inv_d
                rms_u = T.alloc_var(T.float32)
                if peak_a >= T.float32(1.0):
                    inv_p = T.float32(1.0) / peak_a
                    rms_u = T.sqrt(mean_u2 + (eps * inv_p) * inv_p)
                else:
                    rms_u = T.sqrt(peak_a * peak_a * mean_u2 + eps) / peak_a
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        na_v = (af[i] / peak_a) / rms_u
                        na_c = T.if_then_else(T.isfinite(na_v), na_v, T.float32(0.0))
                        norm_a[row, c] = T.Cast(T.bfloat16, na_c)

    return entry_norm_anchor


@tilelang.jit(pass_configs=_PASS)
def loop_entry_norm_pair_kernel(hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def entry_norm_pair(
        anchor: T.Tensor((rows, hidden), T.bfloat16),
        state: T.Tensor((rows, hidden), T.bfloat16),
        tanh_gs: T.Tensor((hidden,), T.float32),
        loop_rows: T.Tensor((rows,), T.int32),
        pair: T.Tensor((rows, 2 * hidden), T.bfloat16),
        interp: T.Tensor((rows, hidden), T.float32),
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            if loop_rows[row] == 0:
                T.thread_return()
            smem = T.alloc_shared((threads,), T.float32)
            af = T.alloc_local((per_thread,), T.float32)
            sf = T.alloc_local((per_thread,), T.float32)
            ns_loc = T.alloc_local((per_thread,), T.float32)

            max_a = T.alloc_var(T.float32, init=0.0)
            max_s = T.alloc_var(T.float32, init=0.0)
            bad_a = T.alloc_var(T.float32, init=0.0)
            bad_s = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    raw_a = T.Cast(T.float32, anchor[row, c])
                    raw_s = T.Cast(T.float32, state[row, c])
                    fin_a = T.isfinite(raw_a)
                    fin_s = T.isfinite(raw_s)
                    bad_a = T.if_then_else(fin_a, bad_a, T.float32(1.0))
                    bad_s = T.if_then_else(fin_s, bad_s, T.float32(1.0))
                    ca = T.if_then_else(fin_a, raw_a, T.float32(0.0))
                    cs = T.if_then_else(fin_s, raw_s, T.float32(0.0))
                    af[i] = ca
                    sf[i] = cs
                    max_a = T.max(max_a, T.abs(ca))
                    max_s = T.max(max_s, T.abs(cs))
                else:
                    af[i] = T.float32(0.0)
                    sf[i] = T.float32(0.0)

            peak_a = _block_reduce_max_f32(max_a, smem, tx, threads)
            any_bad_a = _block_reduce_max_f32(bad_a, smem, tx, threads)
            peak_s = _block_reduce_max_f32(max_s, smem, tx, threads)
            any_bad_s = _block_reduce_max_f32(bad_s, smem, tx, threads)

            rms_a = T.alloc_var(T.float32, init=T.sqrt(eps))
            if (any_bad_a > T.float32(0.0)) or (peak_a <= T.float32(0.0)):
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        pair[row, hidden + c] = T.bfloat16(0)
            else:
                sum_ua2 = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        ua = af[i] / peak_a
                        sum_ua2 = sum_ua2 + ua * ua
                mean_ua2 = _block_reduce_sum_f32(sum_ua2, smem, tx, threads) * inv_d
                rms_ua = T.alloc_var(T.float32)
                if peak_a >= T.float32(1.0):
                    inv_pa = T.float32(1.0) / peak_a
                    rms_ua = T.sqrt(mean_ua2 + (eps * inv_pa) * inv_pa)
                    rms_a = peak_a * rms_ua
                else:
                    rms_a = T.sqrt(peak_a * peak_a * mean_ua2 + eps)
                    rms_ua = rms_a / peak_a
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        na_v = (af[i] / peak_a) / rms_ua
                        na_c = T.if_then_else(T.isfinite(na_v), na_v, T.float32(0.0))
                        pair[row, hidden + c] = T.Cast(T.bfloat16, na_c)

            if (any_bad_s > T.float32(0.0)) or (peak_s <= T.float32(0.0)):
                for i in T.unroll(per_thread):
                    ns_loc[i] = T.float32(0.0)
                    c = i * threads + tx
                    if c < hidden:
                        pair[row, c] = T.bfloat16(0)
            else:
                sum_us2 = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        us = sf[i] / peak_s
                        sum_us2 = sum_us2 + us * us
                mean_us2 = _block_reduce_sum_f32(sum_us2, smem, tx, threads) * inv_d
                rms_us = T.alloc_var(T.float32)
                if peak_s >= T.float32(1.0):
                    inv_ps = T.float32(1.0) / peak_s
                    rms_us = T.sqrt(mean_us2 + (eps * inv_ps) * inv_ps)
                else:
                    rms_us = T.sqrt(peak_s * peak_s * mean_us2 + eps) / peak_s
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        ns_v = (sf[i] / peak_s) / rms_us
                        ns_c = T.if_then_else(T.isfinite(ns_v), ns_v, T.float32(0.0))
                        ns_loc[i] = ns_c
                        pair[row, c] = T.Cast(T.bfloat16, ns_c)
                    else:
                        ns_loc[i] = T.float32(0.0)

            sum_ns2 = T.alloc_var(T.float32, init=0.0)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    sum_ns2 = sum_ns2 + ns_loc[i] * ns_loc[i]
            rms_ns = T.sqrt(
                _block_reduce_sum_f32(sum_ns2, smem, tx, threads) * inv_d + eps
            )
            s_scale = rms_a / rms_ns
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    t_g = tanh_gs[c]
                    if t_g == T.float32(0.0):
                        interp[row, c] = af[i]
                    else:
                        s_hat_raw = ns_loc[i] * s_scale
                        s_hat = T.if_then_else(
                            T.isfinite(s_hat_raw), s_hat_raw, af[i]
                        )
                        diff = s_hat - af[i]
                        val_i = T.if_then_else(
                            T.isfinite(diff),
                            af[i] + t_g * diff,
                            (T.float32(1.0) - t_g) * af[i] + t_g * s_hat,
                        )
                        interp[row, c] = T.if_then_else(
                            T.isfinite(val_i), val_i, af[i]
                        )

    return entry_norm_pair


@tilelang.jit(pass_configs=_PASS)
def loop_entry_up_combine_kernel(
    r_total: int,
    hidden: int,
    split_k: int,
    anchor_only: bool,
):
    block_R = _pick_block_col(r_total)
    block_N = _pick_block_col(hidden)
    threads = _pick_threads(block_R, block_N)
    r_steps = r_total // block_R
    n_tiles = hidden // block_N
    M = T.dynamic("M")
    base_dtype = T.bfloat16 if anchor_only else T.float32

    @T.prim_func
    def entry_up_combine(
        Part: T.Tensor((M, split_k, r_total), T.float32),
        B: T.Tensor((r_total, hidden), T.bfloat16),
        base_in: T.Tensor((M, hidden), base_dtype),
        gm: T.Tensor((hidden,), T.float32),
        loop_rows: T.Tensor((M,), T.int32),
        Out: T.Tensor((M, hidden), T.bfloat16),
    ):
        with T.Kernel(
            n_tiles, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_n, pid_m):
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if loop_rows[m0 + i] != 0:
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
                        if loop_rows[row] != 0:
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
                col = n0 + ci
                if row < M:
                    if loop_rows[row] != 0:
                        raw_base = T.Cast(T.float32, base_in[row, col])
                        clean_base = T.if_then_else(
                            T.isfinite(raw_base), raw_base, T.float32(0.0)
                        )
                        dl = Out_shared[ri, ci]
                        clean_dl = T.if_then_else(
                            T.isfinite(dl), dl, T.float32(0.0)
                        )
                        res = clean_base + gm[col] * clean_dl
                        res_fin = T.if_then_else(
                            T.isfinite(res), res, clean_base
                        )
                        res_clamped = T.max(
                            T.min(res_fin, T.float32(_BF16_MAX)),
                            T.float32(-_BF16_MAX),
                        )
                        Out[row, col] = T.Cast(T.bfloat16, res_clamped)

    return entry_up_combine


@tilelang.jit(pass_configs=_PASS)
def loop_cd_kernel(dtype: str, hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def loop_cd_fn(
        final_t: T.Tensor((rows, hidden), dtype),
        ref_t: T.Tensor((rows, hidden), dtype),
        loop_rows: T.Tensor((rows,), T.int32),
        out: T.Tensor((rows, hidden), dtype),
        omega: T.float32,
        max_gain: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            if loop_rows[row] == 0:
                T.thread_return()
            smem = T.alloc_shared((threads,), T.float32)
            mf = T.alloc_local((per_thread,), T.float32)
            rf = T.alloc_local((per_thread,), T.float32)
            max_mr = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    mv_raw = T.Cast(T.float32, final_t[row, c])
                    rv_raw = T.Cast(T.float32, ref_t[row, c])
                    mv = T.if_then_else(T.isfinite(mv_raw), mv_raw, T.float32(0.0))
                    rv = T.if_then_else(T.isfinite(rv_raw), rv_raw, T.float32(0.0))
                    mf[i] = mv
                    rf[i] = rv
                    max_mr = T.max(max_mr, T.max(T.abs(mv), T.abs(rv)))
                else:
                    mf[i] = T.float32(0.0)
                    rf[i] = T.float32(0.0)

            peak = _block_reduce_max_f32(max_mr, smem, tx, threads)
            scale = T.if_then_else(peak > T.float32(1.0), peak, T.float32(1.0))
            inv_sc = T.float32(1.0) / scale
            eps_sc = (eps * inv_sc) * inv_sc

            sum_m2 = T.alloc_var(T.float32, init=0.0)
            sum_p2 = T.alloc_var(T.float32, init=0.0)
            pushed_s = T.alloc_local((per_thread,), T.float32)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    ms = mf[i] * inv_sc
                    rs = rf[i] * inv_sc
                    ps = ms + omega * (ms - rs)
                    pushed_s[i] = ps
                    sum_m2 = sum_m2 + ms * ms
                    sum_p2 = sum_p2 + ps * ps
                else:
                    pushed_s[i] = T.float32(0.0)

            rms_ms = T.sqrt(
                _block_reduce_sum_f32(sum_m2, smem, tx, threads) * inv_d + eps_sc
            )
            rms_ps = T.max(
                T.sqrt(
                    _block_reduce_sum_f32(sum_p2, smem, tx, threads) * inv_d + eps_sc
                ),
                T.float32(1.0e-12),
            )
            gain = T.min(rms_ms / rms_ps, max_gain)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    res = (pushed_s[i] * gain) * scale
                    res_fin = T.if_then_else(T.isfinite(res), res, mf[i])
                    res_clamped = T.max(
                        T.min(res_fin, T.float32(_BF16_MAX)),
                        T.float32(-_BF16_MAX),
                    )
                    out[row, c] = T.Cast(dtype, res_clamped)

    return loop_cd_fn


@tilelang.jit(pass_configs=_PASS)
def loop_row_select_kernel(dtype: str, width: int, select_marked: bool = True):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(width, threads), 1)

    @T.prim_func
    def row_select(
        src: T.Tensor((rows, width), dtype),
        loop_rows: T.Tensor((rows,), T.int32),
        dst: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            if select_marked:
                if loop_rows[row] == 0:
                    T.thread_return()
            else:
                if loop_rows[row] != 0:
                    T.thread_return()
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < width:
                    dst[row, c] = src[row, c]

    return row_select


@tilelang.jit(pass_configs=_PASS)
def loop_mask_slots_kernel(slot_dtype: str):
    total_slots = T.dynamic("total_slots")
    mark_rows = T.dynamic("mark_rows")
    threads = 128

    @T.prim_func
    def mask_slots(
        slots: T.Tensor((total_slots,), slot_dtype),
        loop_rows: T.Tensor((mark_rows,), T.int32),
        out_slots: T.Tensor((total_slots,), slot_dtype),
    ):
        with T.Kernel(T.ceildiv(total_slots, threads), threads=threads) as bx:
            t = bx * threads + T.get_thread_binding()
            if t < total_slots:
                if t < mark_rows:
                    out_slots[t] = T.if_then_else(
                        loop_rows[t] != 0,
                        slots[t],
                        T.Cast(slot_dtype, -1),
                    )
                else:
                    out_slots[t] = T.Cast(slot_dtype, -1)

    return mask_slots


# ---------------------------------------------------------------------------
# Exact fixed-order CPU tile emulator (solely for non-GPU unit tests on CPU;
# zero matrix-multiply calls, identical BLOCK_M=16 & SPLIT_K reduction tree).
# ---------------------------------------------------------------------------


def _cpu_decode_mxfp8_to_bf16(
    xq_u8: torch.Tensor, xs_u8: torch.Tensor
) -> torch.Tensor:
    rows, k = xq_u8.shape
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
    loop_rows: torch.Tensor,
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
        tile_marks = loop_rows[m0:m1]
        if not bool((tile_marks != 0).any().item()):
            continue
        row_mask = (tile_marks != 0).unsqueeze(1)
        x_tile = x_bf16[m0:m1].to(torch.float32)
        x_tile = torch.where(
            row_mask & torch.isfinite(x_tile), x_tile, torch.zeros_like(x_tile)
        )
        for sk in range(split_k):
            k_base = sk * k_per_split
            acc = torch.zeros(
                (m1 - m0, a_bf16.shape[1]), dtype=torch.float32
            )
            for ko in range(k_blocks):
                k0 = k_base + ko * block_k
                k1 = k0 + block_k
                # Elementwise outer-product sum over block_k (zero blas calls).
                acc = acc + (
                    x_tile[:, k0:k1, None] * a_clean[None, k0:k1, :]
                ).sum(dim=1)
            part_f32[m0:m1, sk, :] = acc


def _cpu_lora_up_reduce(
    part_f32: torch.Tensor,
    b_bf16: torch.Tensor,
    loop_rows: torch.Tensor,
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
        tile_marks = loop_rows[m0:m1]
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


def _cpu_amax_rms_norm(
    x_bf16: torch.Tensor, eps: float = ENTRY_EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x_bf16.to(torch.float32)
    fin = torch.isfinite(xf)
    any_bad = (~fin).any(dim=-1, keepdim=True)
    clean = torch.where(fin, xf, torch.zeros_like(xf))
    peak = clean.abs().amax(dim=-1, keepdim=True)
    zero_or_bad = any_bad | (peak <= 0.0)
    safe_peak = torch.where(zero_or_bad, torch.ones_like(peak), peak)
    u = clean / safe_peak
    mean_u2 = (u * u).mean(dim=-1, keepdim=True)
    inv_p = 1.0 / safe_peak
    rms_u = torch.where(
        safe_peak >= 1.0,
        torch.sqrt(mean_u2 + (eps * inv_p) * inv_p),
        torch.sqrt(safe_peak * safe_peak * mean_u2 + eps) / safe_peak,
    )
    rms_x = torch.where(
        zero_or_bad,
        torch.full_like(peak, eps**0.5),
        safe_peak * rms_u,
    )
    nx = torch.where(zero_or_bad, torch.zeros_like(clean), u / rms_u)
    nx = torch.where(torch.isfinite(nx), nx, torch.zeros_like(nx))
    return nx, rms_x


# ---------------------------------------------------------------------------
# Public dispatch & pre-declaration helpers
# ---------------------------------------------------------------------------


def loop_lora_bf16_add_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor,
    out: torch.Tensor,
    *,
    split_k: int | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``out[r] += bf16(x[r] @ a) @ b`` on ``loop_rows[r] != 0`` rows."""
    m, k = x.shape
    if m == 0:
        return out
    r_total, n = b.shape
    if a.shape != (k, r_total) or out.shape != (m, n):
        raise ValueError(
            f"LoRA BF16 shape mismatch: x={tuple(x.shape)} a={tuple(a.shape)} "
            f"b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if loop_rows.shape[0] < m:
        raise ValueError(
            f"loop_rows length {loop_rows.shape[0]} < M={m}"
        )
    rows_m = _pack_1d_in(loop_rows[:m])
    sk = select_split_k(k, r_total, mxfp8=False) if split_k is None else int(split_k)
    x_c = _pack_2d_in(x)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, x.device, workspace)
    if x.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(loop_lora_down_bf16_kernel, k, r_total, sk)(x_c, a_c, rows_m, part)
        _kernel(loop_lora_up_add_kernel, r_total, n, sk)(part, b_c, rows_m, out_c)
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


def loop_lora_mxfp8_add_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor,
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
    if loop_rows.shape[0] < m:
        raise ValueError(f"loop_rows length {loop_rows.shape[0]} < rows={m}")
    rows_m = _pack_1d_in(loop_rows[:m])
    sk = select_split_k(k, r_total, mxfp8=True) if split_k is None else int(split_k)
    xq_u8 = _pack_2d_in(values.view(torch.uint8)[:m])
    xs_u8 = scales.view(torch.uint8)[:m, : k // 32]
    if xs_u8.stride(-1) != 1:
        xs_u8 = _pack_2d_in(xs_u8)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, values.device, workspace)
    if values.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(loop_lora_down_mxfp8_kernel, k, r_total, sk)(
            xq_u8, xs_u8, a_c, rows_m, part
        )
        _kernel(loop_lora_up_add_kernel, r_total, n, sk)(part, b_c, rows_m, out_c)
        if out_copied:
            out.copy_(out_c)
        return out

    x_bf16 = _cpu_decode_mxfp8_to_bf16(xq_u8, xs_u8.contiguous())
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


def loop_entry_apply(
    anchor: torch.Tensor,
    state: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    loop_rows: torch.Tensor,
    *,
    anchor_only: bool = False,
    out: torch.Tensor | None = None,
    eps: float = ENTRY_EPS,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-masked ``WorkspaceEntry`` across ``hc_mult`` streams in pure TileLang.

    Rows with ``loop_rows[r] == 0`` are never written in ``out`` (when ``out`` is
    omitted, ``state`` is cloned and only ``loop_rows[r] != 0`` rows are updated,
    leaving unmarked rows 0-ULP identical to ``state``).
    """
    if anchor.ndim != 3 or state.shape != anchor.shape:
        raise ValueError(
            f"WorkspaceEntry expects [M, hc, D] anchor/state, got {tuple(anchor.shape)} vs {tuple(state.shape)}"
        )
    m, hc, hidden = anchor.shape
    if out is None:
        out = state.clone()
    if m == 0:
        return out
    if loop_rows.shape[0] < m:
        raise ValueError(f"loop_rows length {loop_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(loop_rows[:m])
    r_total = int(b_bf16.shape[0])
    if b_bf16.shape != (r_total, hidden):
        raise ValueError(f"WorkspaceEntry B expected {(r_total, hidden)}, got {tuple(b_bf16.shape)}")
    a_use = _pack_2d_in(
        a_bf16[hidden:, :]
        if (anchor_only and a_bf16.shape[0] == 2 * hidden)
        else a_bf16
    )
    expected_k = hidden if anchor_only else 2 * hidden
    if a_use.shape != (expected_k, r_total):
        raise ValueError(
            f"WorkspaceEntry A expected {(expected_k, r_total)}, got {tuple(a_use.shape)}"
        )
    sk = select_entry_split_k(hidden, r_total, anchor_only=anchor_only)
    b_c = _pack_2d_in(b_bf16)
    part = _acquire_part_buffer(m, sk, r_total, anchor.device, workspace)

    if anchor.is_cuda:
        norm_buf = _pack_2d_in(
            torch.empty((m, expected_k), dtype=torch.bfloat16, device=anchor.device)
        )
        interp_buf = (
            None
            if anchor_only
            else _pack_2d_in(
                torch.empty((m, hidden), dtype=torch.float32, device=anchor.device)
            )
        )
        down_k = _kernel(loop_lora_down_bf16_kernel, expected_k, r_total, sk)
        up_comb_k = _kernel(
            loop_entry_up_combine_kernel, r_total, hidden, sk, anchor_only
        )
        norm_anc_k = (
            _kernel(loop_entry_norm_anchor_kernel, hidden) if anchor_only else None
        )
        norm_pair_k = (
            None if anchor_only else _kernel(loop_entry_norm_pair_kernel, hidden)
        )
        for c in range(hc):
            anc_c = _pack_2d_in(anchor[:, c, :])
            out_c, out_copied = _pack_2d_inout(out[:, c, :])
            gm_c = _pack_1d_in(gm[c])
            if anchor_only:
                assert norm_anc_k is not None
                norm_anc_k(anc_c, rows_m, norm_buf, float(eps))
                down_k(norm_buf, a_use, rows_m, part)
                up_comb_k(part, b_c, anc_c, gm_c, rows_m, out_c)
            else:
                assert norm_pair_k is not None and interp_buf is not None
                st_c = _pack_2d_in(state[:, c, :])
                tgs_c = _pack_1d_in(tanh_gs[c])
                norm_pair_k(
                    anc_c, st_c, tgs_c, rows_m, norm_buf, interp_buf, float(eps)
                )
                down_k(norm_buf, a_use, rows_m, part)
                up_comb_k(part, b_c, interp_buf, gm_c, rows_m, out_c)
            if out_copied:
                out[:, c, :].copy_(out_c)
        return out

    bk = _pick_block_k(expected_k // sk, mxfp8=False)
    for c in range(hc):
        anc_c = anchor[:, c, :].contiguous()
        st_c = state[:, c, :].contiguous()
        gm_c = gm[c].to(torch.float32)
        tgs_c = tanh_gs[c].to(torch.float32)
        na_f32, rms_a = _cpu_amax_rms_norm(anc_c, eps=float(eps))
        af_clean = torch.where(
            torch.isfinite(anc_c.to(torch.float32)),
            anc_c.to(torch.float32),
            torch.zeros((m, hidden), dtype=torch.float32),
        )
        if anchor_only:
            norm_in = na_f32.to(torch.bfloat16)
            base_c = af_clean
        else:
            ns_f32, _ = _cpu_amax_rms_norm(st_c, eps=float(eps))
            rms_ns = torch.sqrt((ns_f32 * ns_f32).mean(dim=-1, keepdim=True) + float(eps))
            s_scale = rms_a / rms_ns
            s_hat_raw = ns_f32 * s_scale
            s_hat = torch.where(torch.isfinite(s_hat_raw), s_hat_raw, af_clean)
            diff = s_hat - af_clean
            interp_val = torch.where(
                torch.isfinite(diff),
                af_clean + tgs_c.unsqueeze(0) * diff,
                (1.0 - tgs_c.unsqueeze(0)) * af_clean + tgs_c.unsqueeze(0) * s_hat,
            )
            base_c = torch.where(
                (tgs_c.unsqueeze(0) == 0.0) | (~torch.isfinite(interp_val)),
                af_clean,
                interp_val,
            )
            norm_in = torch.cat(
                (ns_f32.to(torch.bfloat16), na_f32.to(torch.bfloat16)), dim=-1
            )
        _cpu_lora_down(norm_in, a_use, rows_m, part, sk, bk)
        delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m)
        for m0, m1 in active_tiles:
            for r in range(m0, m1):
                if int(rows_m[r].item()) != 0:
                    dl = torch.where(
                        torch.isfinite(delta[r]),
                        delta[r],
                        torch.zeros_like(delta[r]),
                    )
                    res = base_c[r] + gm_c * dl
                    res = torch.where(torch.isfinite(res), res, base_c[r])
                    res = torch.clamp(res, -_BF16_MAX, _BF16_MAX)
                    out[r, c, :] = res.to(out.dtype)
    return out


def loop_cd_apply(
    final: torch.Tensor,
    ref: torch.Tensor,
    loop_rows: torch.Tensor,
    omega: float,
    *,
    max_gain: float = LOOP_CD_MAX_GAIN,
    eps: float = ENTRY_EPS,
) -> torch.Tensor:
    """Row-masked LoopCD-Hidden contrastive extrapolation."""
    if omega == 0.0 or final.numel() == 0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {tuple(final.shape)} != ref shape {tuple(ref.shape)}")
    orig_shape = final.shape
    m = orig_shape[0]
    if loop_rows.shape[0] < m:
        raise ValueError(f"loop_rows length {loop_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(loop_rows[:m])
    if orig_shape == (m, orig_shape[-1]):
        out = final.clone(memory_format=torch.contiguous_format)
        hidden = orig_shape[-1]
        if final.is_cuda:
            dt = _DTYPES[final.dtype]
            out_c, out_copied = _pack_2d_inout(out)
            _kernel(loop_cd_kernel, dt, hidden)(
                _pack_2d_in(final),
                _pack_2d_in(ref),
                rows_m,
                out_c,
                float(omega),
                float(max_gain),
                float(eps),
            )
            if out_copied:
                out.copy_(out_c)
            return out
        return _cpu_loop_cd_2d(final, ref, rows_m, omega, max_gain, eps)

    if final.ndim == 3:
        _, hc, hidden = orig_shape
        out = final.clone(memory_format=torch.contiguous_format)
        for c in range(hc):
            fc = _pack_2d_in(final[:, c, :])
            rc = _pack_2d_in(ref[:, c, :])
            if final.is_cuda:
                dt = _DTYPES[final.dtype]
                oc, oc_copied = _pack_2d_inout(out[:, c, :])
                _kernel(loop_cd_kernel, dt, hidden)(
                    fc, rc, rows_m, oc, float(omega), float(max_gain), float(eps)
                )
                if oc_copied:
                    out[:, c, :].copy_(oc)
            else:
                out[:, c, :] = _cpu_loop_cd_2d(fc, rc, rows_m, omega, max_gain, eps)
        return out
    raise ValueError(f"Unsupported loop_cd rank {final.ndim}")


def _cpu_loop_cd_2d(
    final_2d: torch.Tensor,
    ref_2d: torch.Tensor,
    rows_m: torch.Tensor,
    omega: float,
    max_gain: float,
    eps: float,
) -> torch.Tensor:
    out = final_2d.clone()
    mf = final_2d.to(torch.float32)
    rf = ref_2d.to(torch.float32)
    mf = torch.where(torch.isfinite(mf), mf, torch.zeros_like(mf))
    rf = torch.where(torch.isfinite(rf), rf, torch.zeros_like(rf))
    peak = torch.maximum(
        mf.abs().amax(dim=-1, keepdim=True),
        rf.abs().amax(dim=-1, keepdim=True),
    )
    scale = torch.where(peak > 1.0, peak, torch.ones_like(peak))
    inv_sc = 1.0 / scale
    eps_sc = (float(eps) * inv_sc) * inv_sc
    ms = mf * inv_sc
    rs = rf * inv_sc
    ps = ms + float(omega) * (ms - rs)
    rms_ms = torch.sqrt((ms * ms).mean(dim=-1, keepdim=True) + eps_sc)
    rms_ps = torch.clamp(
        torch.sqrt((ps * ps).mean(dim=-1, keepdim=True) + eps_sc), min=1.0e-12
    )
    gain = torch.clamp(rms_ms / rms_ps, max=float(max_gain))
    res = (ps * gain) * scale
    res = torch.where(torch.isfinite(res), res, mf)
    res = torch.clamp(res, -_BF16_MAX, _BF16_MAX).to(final_2d.dtype)
    for r in range(final_2d.shape[0]):
        if int(rows_m[r].item()) != 0:
            out[r] = res[r]
    return out


def loop_row_select_bf16(
    base: torch.Tensor,
    loop_out: torch.Tensor,
    loop_rows: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select ``loop_out[r]`` where ``loop_rows[r] != 0`` and ``base[r]`` otherwise.

    Unmarked rows keep ``base``'s exact bits with zero arithmetic touched.
    """
    return _row_select_dispatch(base, loop_out, loop_rows, select_marked=True, out=out)


def loop_restore_unmarked_rows_inplace(
    curr: torch.Tensor,
    pass0: torch.Tensor,
    loop_rows: torch.Tensor,
) -> torch.Tensor:
    """Restore ``curr[r] = pass0[r]`` in place on unmarked rows (``loop_rows[r] == 0``)."""
    return _row_select_dispatch(
        curr, pass0, loop_rows, select_marked=False, out=curr
    )


def _row_select_dispatch(
    base: torch.Tensor,
    other: torch.Tensor,
    loop_rows: torch.Tensor,
    *,
    select_marked: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if base.shape != other.shape or base.dtype != other.dtype:
        raise ValueError(
            f"row_select mismatch: {tuple(base.shape)} {base.dtype} vs {tuple(other.shape)} {other.dtype}"
        )
    m = base.shape[0]
    if out is None:
        out = base.clone()
    elif out.data_ptr() != base.data_ptr():
        out.copy_(base)
    if m == 0:
        return out
    if loop_rows.shape[0] < m:
        raise ValueError(f"loop_rows length {loop_rows.shape[0]} < M={m}")
    rows_m = _pack_1d_in(loop_rows[:m])
    width = int(base[0].numel())
    other_2d = _pack_2d_in(other.reshape(m, width))
    if base.is_cuda:
        dt = _DTYPES[base.dtype]
        try:
            out_view = out.view(m, width)
        except RuntimeError:
            out_c = _pack_2d_in(out.reshape(m, width)).clone()
            _kernel(loop_row_select_kernel, dt, width, select_marked)(
                other_2d, rows_m, out_c
            )
            out.copy_(out_c.view(out.shape))
        else:
            out_c, out_copied = _pack_2d_inout(out_view)
            _kernel(loop_row_select_kernel, dt, width, select_marked)(
                other_2d, rows_m, out_c
            )
            if out_copied:
                out_view.copy_(out_c)
        return out
    out_2d = out.reshape(m, width)
    for r in range(m):
        marked = int(rows_m[r].item()) != 0
        if marked == select_marked:
            out_2d[r].copy_(other_2d[r])
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(out.shape))
    return out


def loop_mask_slots(
    slot_mapping: torch.Tensor,
    loop_rows: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``slot_mapping`` with ``-1`` (``PAD_SLOT_ID``) wherever ``loop_rows[t] == 0``."""
    total = int(slot_mapping.shape[0])
    if out is None:
        out = torch.empty_like(slot_mapping)
    if total == 0:
        return out
    m = min(total, int(loop_rows.shape[0]))
    rows_m = _pack_1d_in(loop_rows[:m])
    slots_c = _pack_1d_in(slot_mapping)
    if slot_mapping.is_cuda:
        dt = _SLOT_DTYPES[slot_mapping.dtype]
        out_c, out_copied = _pack_1d_inout(out)
        _kernel(loop_mask_slots_kernel, dt)(slots_c, rows_m, out_c)
        if out_copied:
            out.copy_(out_c)
        return out
    out.fill_(-1)
    if m > 0:
        mask = rows_m != 0
        out[:m] = torch.where(mask, slots_c[:m], torch.full_like(slots_c[:m], -1))
    return out


def build_loop_kernel_calls(
    *,
    bf16_lora_shapes: set[tuple[int, int, int]],
    mxfp8_lora_shapes: set[tuple[int, int, int]],
    hidden_size: int,
    hc_mult: int,
    entry_rank: int,
    anchor_only: bool,
    enable_cd: bool = False,
    enable_2pass: bool = False,
    enable_dspark_select: bool = True,
) -> list[prepare.TileLangCall]:
    """Build all ``prepare.TileLangCall``s needed by the loop runtime on this rank."""
    calls: list[prepare.TileLangCall] = []
    up_shapes: set[tuple[int, int, int]] = set()

    for k, r_total, n in sorted(bf16_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=False)
        calls.append(prepare.call(loop_lora_down_bf16_kernel, k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    for k, r_total, n in sorted(mxfp8_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=True)
        calls.append(prepare.call(loop_lora_down_mxfp8_kernel, k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    for r_total, n, sk in sorted(up_shapes):
        calls.append(prepare.call(loop_lora_up_add_kernel, r_total, n, sk))

    entry_k = hidden_size if anchor_only else 2 * hidden_size
    entry_sk = select_entry_split_k(hidden_size, entry_rank, anchor_only=anchor_only)
    if anchor_only:
        calls.append(prepare.call(loop_entry_norm_anchor_kernel, hidden_size))
    else:
        calls.append(prepare.call(loop_entry_norm_pair_kernel, hidden_size))
    calls.append(
        prepare.call(loop_lora_down_bf16_kernel, entry_k, entry_rank, entry_sk)
    )
    calls.append(
        prepare.call(
            loop_entry_up_combine_kernel,
            entry_rank,
            hidden_size,
            entry_sk,
            anchor_only,
        )
    )

    if enable_cd:
        calls.append(prepare.call(loop_cd_kernel, "bfloat16", hidden_size))

    if enable_2pass:
        calls.append(
            prepare.call(loop_row_select_kernel, "bfloat16", hc_mult * hidden_size, False)
        )
        calls.append(
            prepare.call(loop_row_select_kernel, "float32", hc_mult, False)
        )
        calls.append(prepare.call(loop_mask_slots_kernel, "int32"))
        calls.append(prepare.call(loop_mask_slots_kernel, "int64"))

    if enable_dspark_select:
        calls.append(
            prepare.call(loop_row_select_kernel, "bfloat16", hidden_size, True)
        )

    return calls


def declare_loop_kernels(
    *,
    bf16_lora_shapes: set[tuple[int, int, int]],
    mxfp8_lora_shapes: set[tuple[int, int, int]],
    hidden_size: int = 5120,
    hc_mult: int = 4,
    entry_rank: int = 128,
    anchor_only: bool = False,
    enable_cd: bool = False,
    enable_2pass: bool = False,
    enable_dspark_select: bool = True,
) -> None:
    """Register every static TileLang kernel key with ``prepare.declare``."""
    call_list = build_loop_kernel_calls(
        bf16_lora_shapes=bf16_lora_shapes,
        mxfp8_lora_shapes=mxfp8_lora_shapes,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        anchor_only=anchor_only,
        enable_cd=enable_cd,
        enable_2pass=enable_2pass,
        enable_dspark_select=enable_dspark_select,
    )

    def bind() -> None:
        for fn, args, _ in call_list:
            _kernel(fn, *args)

    prepare.declare(lambda: call_list, bind=bind)


__all__ = [
    "BLOCK_M",
    "ENTRY_EPS",
    "LOOP_CD_MAX_GAIN",
    "build_loop_kernel_calls",
    "declare_loop_kernels",
    "loop_cd_apply",
    "loop_cd_kernel",
    "loop_entry_apply",
    "loop_entry_norm_anchor_kernel",
    "loop_entry_norm_pair_kernel",
    "loop_entry_up_combine_kernel",
    "loop_lora_bf16_add_inplace",
    "loop_lora_down_bf16_kernel",
    "loop_lora_down_mxfp8_kernel",
    "loop_lora_mxfp8_add_inplace",
    "loop_lora_up_add_kernel",
    "loop_mask_slots",
    "loop_mask_slots_kernel",
    "loop_restore_unmarked_rows_inplace",
    "loop_row_select_bf16",
    "loop_row_select_kernel",
    "required_workspace_bytes",
    "select_entry_split_k",
    "select_split_k",
]
