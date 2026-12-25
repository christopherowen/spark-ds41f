# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 lagged mHC in TileLang (``--linear-backend tilelang``).

V4.1's hyper-connections keep four residual streams. Each sublayer's ``pre``
projects the flattened streams through ``fn`` (RMS-normalized), splits the 24
mixes into a pre-mix (sigmoid), a post-mix (2 * sigmoid) and a 4 x 4
combination (softmax, then Sinkhorn), and feeds the sublayer the streams
collapsed with the *incoming* pre-mix, RMS-normalized with the norm weight.
The new pre-mix is returned for the next sublayer (the lag). ``post`` folds a
sublayer's output back into the streams.

A standalone ``post`` (where no sublayer entry follows to fuse it: Engram
layers, GLP steering, the last layer) and the stream collapse (the head's input,
the drafter's auxiliary states) are TileLang kernels with DeepSeek's reference
arithmetic to the bit:

- ``post_streams``: ``bf16(post[n] * x + sum_m comb[m, n] * streams[m])``;
- ``collapse_streams``: ``bf16(sum_m mix[m] * streams[m])``.

A sublayer's entry needs more: DeepSeek moved the projection GEMM to DeepGEMM,
which does not run on SM120/SM121, the entry applies the lagged pre-mix rather
than the one it has just computed, and in prefill the four streams are large
enough that reading them once matters. Two TileLang kernels make each entry:

- ``project_streams``: per hidden block, the previous sublayer's ``post``
  (writing the updated streams), the projection's split partials on TF32
  tensor cores at FP32 precision (fn split into exact TF32 parts) with the
  streams' sum of squares, and
  the streams collapsed with the incoming pre-mix in BF16, with its sum of
  squares. Each thread folds and accumulates one token's columns in
  registers; the GEMM reads the folded streams from shared memory. The split
  is fixed and every token tile accumulates in the same order, so a token's
  results do not depend on the batch.
- ``finalize``: per token, the fused reduce, RMS, mix split and Sinkhorn
  (DeepSeek's reference arithmetic), emitting the new pre-mix, beside the
  collapse's RMSNorm with the sublayer's weight, which it also writes as the
  MXFP8 input of the sublayer's block-32 projections (``linear.MXFP8Rows``,
  ``per_token_cast``'s bytes): the entry returns it, and the projections that read
  the sublayer input (attention's fused Q-A/KV, the shared expert's gate/up, the
  routed experts) no longer cast it themselves.
"""

import contextlib
import ctypes
import threading
from functools import cache

import tilelang
import tilelang.language as T
import torch
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.distributed import get_tensor_model_parallel_world_size
from spark_ds41.model import sp_prefill
from spark_ds41.tilelang import pdl, prepare
from spark_ds41.tilelang.collectives import (
    MAX_RANK_ORDER_WORLD,
    RankOrderParts,
)
from spark_ds41.tilelang.roce_direct import (
    DIRECT_ROCE_MAX_ROWS,
    TILE_COLS,
    DirectRocePending,
    DirectRoceSpec,
    bind_two_step,
    direct_spec_from_handle,
    one_step_spec,
    oneshot_wait_reduce_bf16_kernel,
    render_direct_source,
    roce_block_reduce_kernel,
    roce_read_seq,
    roce_wait_only_kernel,
    staged_row_cols,
    tp_direct_handle,
    two_step_spec,
)
from spark_ds41.tilelang.gemm import cast_block_mxfp8, scale_words
from spark_ds41.tilelang.linear import (
    MXFP8Rows,
    cast_mxfp8,
    empty_mxfp8,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    retain_cuda_graph_capture_resource,
)

logger = init_logger(__name__)

MULT = 4  # residual streams
MIXES = (2 + MULT) * MULT  # pre, post and combination mixes
BLOCK_H = 128  # hidden columns per projection split, fixed for batch invariance
BLOCK_M = 16  # token tile of project_streams; larger tiles measured slower
VEC = 8  # BF16 elements per vector access
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
}
_PREFILL_CHUNK_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}
_PREFILL_CHUNK_MIN_ROWS = 128
_PREFILL_READ_AHEAD_TILES = 3  # row tiles; about 96 of 40-column-tile CTAs run at once
_PREFILL_PROJECT_CHUNK_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: False,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}
_L2_CHUNK_ROWS = 512
_L2_PERSIST_LIMIT_BYTES = 12 * 1024 * 1024


class _AccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _StreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _AccessPolicyWindow),
        ("pad", ctypes.c_byte * 64),
    ]


_CUDART = None
_CUDART_TRIED = False
_L2_PERSIST_SUPPORTED: dict[int, bool] = {}
_L2_PERSIST_PREV_LIMIT: dict[int, int] = {}
_L2_PERSIST_SCOPE_DEPTH: dict[int, int] = {}
_L2_CHUNK_SLABS: dict[tuple[int, int, int], tuple[torch.Tensor, int]] = {}


def _get_cudart():
    global _CUDART, _CUDART_TRIED
    if not _CUDART_TRIED:
        _CUDART_TRIED = True
        with contextlib.suppress(OSError):
            _CUDART = ctypes.CDLL("libcudart.so")
    return _CUDART


_MHC_CP_ASYNC_EF_HEADER = r"""
#ifndef VLLM_DS41_MHC_CP_ASYNC_EF_H_
#define VLLM_DS41_MHC_CP_ASYNC_EF_H_
namespace tl {
__device__ __forceinline__ unsigned long long dsv41_mhc_ef_policy() {
  unsigned long long p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void dsv41_mhc_cp16_ef(
    void* smem_addr, const void* global_ptr) {
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  unsigned long long p = dsv41_mhc_ef_policy();
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(global_ptr), "l"(p));
}
__device__ __forceinline__ void dsv41_mhc_prefetch_l2(const void* global_ptr) {
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(global_ptr));
}
}  // namespace tl
#endif
"""

_MHC_FUSED_NORM_HEADER = r"""
#ifndef DSV41_MHC_FUSED_NORM_H_
#define DSV41_MHC_FUSED_NORM_H_
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ void tl_mhc_grid_barrier_seq(
    uint32_t* __restrict__ ctrl, uint32_t expected) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t gen = atomicAdd(&ctrl[0], 1u);
    uint32_t cur_epoch = gen / expected;
    uint32_t next_epoch = cur_epoch + 1u;
    if ((gen % expected) + 1u == expected) {
      asm volatile("st.release.gpu.global.u32 [%0], %1;"
                   :: "l"(&ctrl[1]), "r"(next_epoch) : "memory");
    } else {
      uint32_t v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(v) : "l"(&ctrl[1]) : "memory");
      } while (static_cast<int32_t>(v - next_epoch) < 0);
    }
    __threadfence();
  }
  __syncthreads();
}

__device__ __forceinline__ __nv_fp8x2_storage_t dsv41_mhc_cvt_bf16x2_to_e4m3x2(
    __nv_bfloat162 x) {
  const unsigned int u = *reinterpret_cast<const unsigned int*>(&x);
#if (__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)
  __nv_fp8x2_storage_t tmp;
  asm("{cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;}\n" : "=h"(tmp) : "r"(u));
  return tmp;
#else
  const float2 f2 = make_float2(
      __uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
  return __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
#endif
}

__device__ __forceinline__ unsigned char vllm_cast_block_mxfp8_16(
    const void* src_bf16_ptr,
    void* dst_fp8_ptr) {
  const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(src_bf16_ptr);
  const __nv_bfloat162 a0 = __hmax2(__habs2(bf2[0]), __habs2(bf2[1]));
  const __nv_bfloat162 a1 = __hmax2(__habs2(bf2[2]), __habs2(bf2[3]));
  const __nv_bfloat162 a2 = __hmax2(__habs2(bf2[4]), __habs2(bf2[5]));
  const __nv_bfloat162 a3 = __hmax2(__habs2(bf2[6]), __habs2(bf2[7]));
  const __nv_bfloat162 amax2 = __hmax2(__hmax2(a0, a1), __hmax2(a2, a3));
  float amax = __bfloat162float(__hmax(amax2.x, amax2.y));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

  const float scale_inv = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  const unsigned int bits = __float_as_uint(scale_inv);
  const unsigned int ue8m0_byte = ((bits - 1u) >> 23) + 1u;
  const unsigned int inv_bf16_bits = (254u - ue8m0_byte) << 7;
  const unsigned int inv_bf16x2_bits = inv_bf16_bits | (inv_bf16_bits << 16);
  const __nv_bfloat162 inv_bf2 =
      *reinterpret_cast<const __nv_bfloat162*>(&inv_bf16x2_bits);

  const __nv_fp8x2_storage_t p0 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[0], inv_bf2));
  const __nv_fp8x2_storage_t p1 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[1], inv_bf2));
  const __nv_fp8x2_storage_t p2 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[2], inv_bf2));
  const __nv_fp8x2_storage_t p3 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[3], inv_bf2));
  const __nv_fp8x2_storage_t p4 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[4], inv_bf2));
  const __nv_fp8x2_storage_t p5 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[5], inv_bf2));
  const __nv_fp8x2_storage_t p6 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[6], inv_bf2));
  const __nv_fp8x2_storage_t p7 =
      dsv41_mhc_cvt_bf16x2_to_e4m3x2(__hmul2(bf2[7], inv_bf2));
  *reinterpret_cast<uint4*>(dst_fp8_ptr) = make_uint4(
      (unsigned int)p0 | ((unsigned int)p1 << 16),
      (unsigned int)p2 | ((unsigned int)p3 << 16),
      (unsigned int)p4 | ((unsigned int)p5 << 16),
      (unsigned int)p6 | ((unsigned int)p7 << 16));
  return (unsigned char)ue8m0_byte;
}
#endif
"""


def _l2_persist_supported(dev_idx: int) -> bool:
    supported = _L2_PERSIST_SUPPORTED.get(dev_idx)
    if supported is not None:
        return supported
    rt = _get_cudart()
    if rt is None:
        _L2_PERSIST_SUPPORTED[dev_idx] = False
        return False
    max_persist = ctypes.c_int(0)
    # cudaDevAttrMaxPersistingL2CacheSize = 108
    ok = (
        rt.cudaDeviceGetAttribute(
            ctypes.byref(max_persist), ctypes.c_int(108), ctypes.c_int(dev_idx)
        )
        == 0
        and max_persist.value >= _L2_PERSIST_LIMIT_BYTES
    )
    _L2_PERSIST_SUPPORTED[dev_idx] = ok
    return ok


def _ensure_l2_persist_limit(dev_idx: int) -> bool:
    """Ensure persisting L2 cache carve-out is at least ``_L2_PERSIST_LIMIT_BYTES``
    for prefill mHC chunks, saving the previous limit so ``_restore_l2_persist_limit``
    restores it cleanly when prefill exits."""
    if dev_idx in _L2_PERSIST_PREV_LIMIT:
        return True
    if not _l2_persist_supported(dev_idx):
        return False
    rt = _get_cudart()
    if rt is None:
        return False
    # cudaLimitPersistingL2CacheSize = 6
    prev = ctypes.c_size_t(0)
    if rt.cudaDeviceGetLimit(ctypes.byref(prev), ctypes.c_int(6)) != 0:
        return False
    prev_bytes = int(prev.value)
    if prev_bytes < _L2_PERSIST_LIMIT_BYTES:
        if (
            rt.cudaDeviceSetLimit(
                ctypes.c_int(6), ctypes.c_size_t(_L2_PERSIST_LIMIT_BYTES)
            )
            != 0
        ):
            return False
        _L2_PERSIST_PREV_LIMIT[dev_idx] = prev_bytes
    else:
        # Caller (e.g. l2_prefetch) already holds >= 12 MiB; do not shrink it.
        _L2_PERSIST_PREV_LIMIT[dev_idx] = -1
    return True


def _restore_l2_persist_limit(dev_idx: int) -> None:
    """Reset persisting L2 lines and restore the previous persisting L2 limit."""
    prev_bytes = _L2_PERSIST_PREV_LIMIT.pop(dev_idx, None)
    if prev_bytes is None:
        return
    rt = _get_cudart()
    if rt is None:
        return
    rt.cudaCtxResetPersistingL2Cache()
    if prev_bytes >= 0:
        rt.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(prev_bytes))


def l2_persist_scope_active(dev_idx: int) -> bool:
    """Return whether a multi-layer prefill persisting-L2 scope is active."""
    return _L2_PERSIST_SCOPE_DEPTH.get(dev_idx, 0) > 0


def ensure_l2_persist_limit(dev_idx: int) -> int:
    """Ensure the shared persisting-L2 carve-out is active and return its cap."""
    return _L2_PERSIST_LIMIT_BYTES if _ensure_l2_persist_limit(dev_idx) else 0


@contextlib.contextmanager
def l2_persist_scope(device: torch.device | int | None = None):
    """Hold the shared 12 MiB prefill persisting-L2 limit across a full
    multi-layer prefill forward pass and restore the previous limit once on exit."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        yield
        return
    if isinstance(device, int):
        dev_idx = device
    elif isinstance(device, torch.device):
        dev_idx = _normalize_device(device).index or 0
    else:
        dev_idx = torch.cuda.current_device()
    prev_depth = _L2_PERSIST_SCOPE_DEPTH.get(dev_idx, 0)
    _L2_PERSIST_SCOPE_DEPTH[dev_idx] = prev_depth + 1
    if prev_depth == 0:
        _ensure_l2_persist_limit(dev_idx)
    try:
        yield
    finally:
        depth = _L2_PERSIST_SCOPE_DEPTH.get(dev_idx, 1) - 1
        if depth <= 0:
            _L2_PERSIST_SCOPE_DEPTH.pop(dev_idx, None)
            _restore_l2_persist_limit(dev_idx)
        else:
            _L2_PERSIST_SCOPE_DEPTH[dev_idx] = depth


def _set_l2_persist_window(
    stream_ptr: int, ptr: int, nbytes: int, enable: bool
) -> None:
    rt = _get_cudart()
    if rt is None:
        return
    val = _StreamAttrValue()
    if enable:
        val.accessPolicyWindow.base_ptr = ptr
        val.accessPolicyWindow.num_bytes = nbytes
        val.accessPolicyWindow.hitRatio = 1.0
        val.accessPolicyWindow.hitProp = 2  # cudaAccessPropertyPersisting
        val.accessPolicyWindow.missProp = 1  # cudaAccessPropertyNormal
    else:
        val.accessPolicyWindow.base_ptr = 0
        val.accessPolicyWindow.num_bytes = 0
        val.accessPolicyWindow.hitRatio = 0.0
        val.accessPolicyWindow.hitProp = 0
        val.accessPolicyWindow.missProp = 0
    rt.cudaStreamSetAttribute(
        ctypes.c_void_p(stream_ptr), ctypes.c_int(1), ctypes.byref(val)
    )


def _l2_chunk_buffers(
    device: torch.device, hidden: int, mc: int, chunks: int = 1
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a single contiguous scratch slab and aligned views
    ``(slab, slab_bytes, P, S, C, Q)`` for an ``mc``-row prefill mHC chunk."""
    dev_idx = _normalize_device(device).index or 0
    splits = hidden // BLOCK_H
    cap_rows = _L2_CHUNK_ROWS * chunks
    key = (dev_idx, hidden, chunks)
    c_bytes = cap_rows * hidden * 2
    p_bytes = cap_rows * splits * MIXES * 4
    s_bytes = cap_rows * splits * 4
    q_bytes = cap_rows * splits * 4
    align = lambda n: (n + 255) & ~255
    o_c = 0
    o_p = align(o_c + c_bytes)
    o_s = align(o_p + p_bytes)
    o_q = align(o_s + s_bytes)
    total = align(o_q + q_bytes)
    entry = _L2_CHUNK_SLABS.get(key)
    if entry is None:
        slab = torch.empty((total,), dtype=torch.uint8, device=device)
        _L2_CHUNK_SLABS[key] = (slab, total)
    else:
        slab, total = entry
    C = slab[o_c : o_c + mc * hidden * 2].view(torch.bfloat16).view(mc, hidden)
    P = (
        slab[o_p : o_p + mc * splits * MIXES * 4]
        .view(torch.float32)
        .view(mc, splits, MIXES)
    )
    S = slab[o_s : o_s + mc * splits * 4].view(torch.float32).view(mc, splits)
    Q = slab[o_q : o_q + mc * splits * 4].view(torch.float32).view(mc, splits)
    return slab, total, P, S, C, Q


@tilelang.jit(pass_configs=_PREFILL_PROJECT_CHUNK_PASS_CONFIGS)
def project_streams_chunk(
    hidden_size: int,
    world: int = 1,
    block_M: int = 16,
    block_H: int = BLOCK_H,
    bands: int = 1,
    mode: str = "post_pre",
    read_ahead: int = _PREFILL_READ_AHEAD_TILES,
):
    """Chunked ``post_pre`` / ``pre`` / ``broadcast`` mHC stream projection writing
    coalesced ``(M_c, splits, ...)`` transposed partials into an L2-persisting
    scratch slab (0 spills, 0-ULP).

    Each CTA also starts moving the operands of the CTA ``read_ahead`` row tiles
    later into L2 (0 turns this off). It names only rows that the call reads
    anyway, so the results do not depend on it."""
    assert hidden_size % block_H == 0
    assert mode in ("post_pre", "pre", "broadcast")
    assert 1 <= world <= MAX_RANK_ORDER_WORLD
    splits = hidden_size // block_H
    assert bands >= 1 and splits % bands == 0
    band_splits = splits // bands
    band_H = hidden_size // bands
    K = hidden_size if mode == "broadcast" else MULT * hidden_size
    N = 32
    LANES = 8
    COLS = block_H // LANES
    threads = block_M * LANES
    H = hidden_size
    M_full, M_c = T.dynamic("M_full, M_c")
    x_shape = (bands, world, M_full, band_H) if bands > 1 else (world, M_full, H)

    @T.macro
    def load_split_3(Fn, k0, F_shared, F_mid, F_low):
        for i, j in T.Parallel(MIXES, block_H):
            f = Fn[i, k0 + j]
            high = T.reinterpret(T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32)
            rest = f - high
            middle = T.reinterpret(
                T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
            )
            F_shared[i, j] = high
            F_mid[i, j] = middle
            F_low[i, j] = rest - middle

    @T.macro
    def _chunk_body(X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, m_off, sp, by):
        pdl.chain()
        h0 = sp * block_H
        A_shared = T.alloc_shared((block_M, block_H), T.float32)
        F_shared = T.alloc_shared((N, block_H), T.float32)
        F_mid = T.alloc_shared((N, block_H), T.float32)
        F_low = T.alloc_shared((N, block_H), T.float32)
        C_local = T.alloc_fragment((block_M, N), T.float32)
        xv = T.alloc_local((COLS,), T.bfloat16)
        rv = T.alloc_local((MULT * COLS,), T.bfloat16)
        nv = T.alloc_local((COLS,), T.bfloat16)
        av = T.alloc_local((COLS,), T.float32)
        sq = T.alloc_local((COLS,), T.float32)
        col = T.alloc_local((COLS,), T.float32)
        coef = T.alloc_local((2 * MULT + MULT * MULT,), T.float32)
        red = T.alloc_local((1,), T.float32)
        tx = T.get_thread_binding()
        row = tx // LANES
        c0 = (tx % LANES) * COLS
        local_tok = by * block_M + row
        global_tok = m_off + local_tok
        src = T.min(global_tok, M_full - 1)
        T.clear(C_local)
        if read_ahead > 0:
            T.import_source(_MHC_CP_ASYNC_EF_HEADER)
            if global_tok + read_ahead * block_M < M_full:
                ahead = global_tok + read_ahead * block_M
                if mode != "broadcast":
                    for m in T.unroll(MULT):
                        T.call_extern(
                            "handle",
                            "tl::dsv41_mhc_prefetch_l2",
                            T.address_of(R[ahead, m * H + h0 + c0]),
                        )
                if mode != "pre":
                    for r in T.unroll(world):
                        if bands > 1:
                            T.call_extern(
                                "handle",
                                "tl::dsv41_mhc_prefetch_l2",
                                T.address_of(
                                    X[
                                        sp // band_splits,
                                        r,
                                        ahead,
                                        (sp % band_splits) * block_H + c0,
                                    ]
                                ),
                            )
                        else:
                            T.call_extern(
                                "handle",
                                "tl::dsv41_mhc_prefetch_l2",
                                T.address_of(X[r, ahead, h0 + c0]),
                            )
        for i, j in T.Parallel(N - MIXES, block_H):
            F_shared[MIXES + i, j] = 0.0
            F_mid[MIXES + i, j] = 0.0
            F_low[MIXES + i, j] = 0.0
        for k in T.unroll(MULT):
            coef[k] = pre_in[src, k]
        if mode == "post_pre":
            for k in T.unroll(MULT):
                coef[MULT + k] = post[src, k]
            for k in T.unroll(MULT * MULT):
                coef[2 * MULT + k] = comb[src, k // MULT, k % MULT]
        if mode != "broadcast":
            for m in T.unroll(MULT):
                for v in T.vectorized(COLS):
                    rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
        if mode != "pre":
            if world == 1:
                for v in T.vectorized(COLS):
                    xv[v] = X[0, src, h0 + c0 + v]
            elif bands > 1:
                band = sp // band_splits
                bh0 = (sp % band_splits) * block_H
                for r in T.unroll(world):
                    for v in T.vectorized(COLS):
                        xv[v] = X[band, r, src, bh0 + c0 + v]
                    for v in T.unroll(COLS):
                        if r == 0:
                            av[v] = T.Cast(T.float32, xv[v])
                        else:
                            av[v] = av[v] + T.Cast(T.float32, xv[v])
                for v in T.unroll(COLS):
                    xv[v] = T.Cast(T.bfloat16, av[v])
            else:
                for r in T.unroll(world):
                    for v in T.vectorized(COLS):
                        xv[v] = X[r, src, h0 + c0 + v]
                    for v in T.unroll(COLS):
                        if r == 0:
                            av[v] = T.Cast(T.float32, xv[v])
                        else:
                            av[v] = av[v] + T.Cast(T.float32, xv[v])
                for v in T.unroll(COLS):
                    xv[v] = T.Cast(T.bfloat16, av[v])
        for v in T.unroll(COLS):
            sq[v] = 0.0
            col[v] = 0.0
        if mode == "broadcast":
            load_split_3(Fn, h0, F_shared, F_mid, F_low)
            for v in T.unroll(COLS):
                av[v] = T.Cast(T.float32, xv[v])
                sq[v] = av[v] * av[v]
            for v4 in T.unroll(COLS // 4):
                for j in T.vectorized(4):
                    A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
            for n in T.unroll(MULT):
                if local_tok < M_c and global_tok < M_full:
                    for v in T.vectorized(COLS):
                        R_out[global_tok, n * H + h0 + c0 + v] = xv[v]
                for v in T.unroll(COLS):
                    col[v] += coef[n] * av[v]
            T.sync_threads()
            T.gemm(A_shared, F_shared, C_local, transpose_B=True)
            T.gemm(A_shared, F_mid, C_local, transpose_B=True)
            T.gemm(A_shared, F_low, C_local, transpose_B=True)
            T.sync_threads()
        else:
            for n in T.unroll(MULT):
                load_split_3(Fn, n * H + h0, F_shared, F_mid, F_low)
                if mode == "post_pre":
                    for v in T.unroll(COLS):
                        av[v] = coef[2 * MULT + n] * T.Cast(T.float32, rv[v])
                        av[v] = T.fma(coef[MULT + n], T.Cast(T.float32, xv[v]), av[v])
                        for m in T.unroll(1, MULT):
                            av[v] = T.fma(
                                coef[2 * MULT + m * MULT + n],
                                T.Cast(T.float32, rv[m * COLS + v]),
                                av[v],
                            )
                        nv[v] = T.Cast(T.bfloat16, av[v])
                    if local_tok < M_c and global_tok < M_full:
                        for v in T.vectorized(COLS):
                            R_out[global_tok, n * H + h0 + c0 + v] = nv[v]
                else:
                    for v in T.unroll(COLS):
                        nv[v] = rv[n * COLS + v]
                for v in T.unroll(COLS):
                    av[v] = T.Cast(T.float32, nv[v])
                    sq[v] += av[v] * av[v]
                    col[v] += coef[n] * av[v]
                for v4 in T.unroll(COLS // 4):
                    for j in T.vectorized(4):
                        A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
                T.sync_threads()
                T.gemm(A_shared, F_shared, C_local, transpose_B=True)
                T.gemm(A_shared, F_mid, C_local, transpose_B=True)
                T.gemm(A_shared, F_low, C_local, transpose_B=True)
                T.sync_threads()
        for v in T.unroll(COLS):
            nv[v] = T.Cast(T.bfloat16, col[v])
        if local_tok < M_c and global_tok < M_full:
            for v in T.vectorized(COLS):
                C[local_tok, h0 + c0 + v] = nv[v]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and local_tok < M_c and global_tok < M_full:
            Q[local_tok, sp] = red[0]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += sq[v]
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and local_tok < M_c and global_tok < M_full:
            S[local_tok, sp] = red[0]
        for i, j in T.Parallel(block_M, MIXES):
            if by * block_M + i < M_c and m_off + by * block_M + i < M_full:
                P[by * block_M + i, sp, j] = C_local[i, j]

    if bands > 1:

        @T.prim_func
        def mhc_project_streams_chunk(
            X: T.Tensor(x_shape, T.bfloat16),
            R: T.Tensor((M_full, MULT * H), T.bfloat16),
            post: T.Tensor((M_full, MULT), T.float32),
            comb: T.Tensor((M_full, MULT, MULT), T.float32),
            pre_in: T.Tensor((M_full, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M_full, MULT * H), T.bfloat16),
            P: T.Tensor((M_c, splits, MIXES), T.float32),
            S: T.Tensor((M_c, splits), T.float32),
            C: T.Tensor((M_c, H), T.bfloat16),
            Q: T.Tensor((M_c, splits), T.float32),
            m_off: T.int32,
            band_start: T.int32,
            band_count: T.int32,
        ):
            with T.Kernel(
                band_count * band_splits, T.ceildiv(M_c, block_M), threads=threads
            ) as (sp_local, by):
                sp = band_start * band_splits + sp_local
                _chunk_body(
                    X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, m_off, sp, by
                )

        return mhc_project_streams_chunk

    @T.prim_func
    def mhc_project_streams_chunk(
        X: T.Tensor(x_shape, T.bfloat16),
        R: T.Tensor((M_full, MULT * H), T.bfloat16),
        post: T.Tensor((M_full, MULT), T.float32),
        comb: T.Tensor((M_full, MULT, MULT), T.float32),
        pre_in: T.Tensor((M_full, MULT), T.float32),
        Fn: T.Tensor((MIXES, K), T.float32),
        R_out: T.Tensor((M_full, MULT * H), T.bfloat16),
        P: T.Tensor((M_c, splits, MIXES), T.float32),
        S: T.Tensor((M_c, splits), T.float32),
        C: T.Tensor((M_c, H), T.bfloat16),
        Q: T.Tensor((M_c, splits), T.float32),
        m_off: T.int32,
    ):
        with T.Kernel(splits, T.ceildiv(M_c, block_M), threads=threads) as (sp, by):
            _chunk_body(X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, m_off, sp, by)

    return mhc_project_streams_chunk


@tilelang.jit(pass_configs=_PREFILL_CHUNK_PASS_CONFIGS)
def finalize_prefill(
    hidden_size: int,
    rms_group_size: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    write_bf16: bool = True,
    post_mult: float = 2.0,
    block_H: int = BLOCK_H,
    threads: int = 160,
):
    """Zero-barrier 160-thread prefill finalize reading coalesced ``(M, splits, ...)``
    partials from L2-persisting scratch and skipping BF16 ``y`` writes when
    ``write_bf16=False`` (93 regs, 0 spills, 0-ULP bit-exact)."""
    assert hidden_size % VEC == 0
    splits = hidden_size // block_H
    chunks = hidden_size // VEC
    workers = threads - 32
    steps = (chunks + workers - 1) // workers
    assert chunks % 32 == 0 and workers % 32 == 0
    sf_width = 4 * scale_words(hidden_size)
    M, Mq = T.dynamic("M, Mq")

    @T.prim_func
    def mhc_finalize_prefill(
        P: T.Tensor((M, splits, MIXES), T.float32),
        S: T.Tensor((M, splits), T.float32),
        C: T.Tensor((M, hidden_size), T.bfloat16),
        Q: T.Tensor((M, splits), T.float32),
        scale: T.Tensor((3,), T.float32),
        base: T.Tensor((MIXES,), T.float32),
        weight: T.Tensor((hidden_size,), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_out: T.Tensor((M, MULT), T.float32),
        y: T.Tensor((M, hidden_size), T.bfloat16),
        yq: T.Tensor((Mq, hidden_size), T.float8_e4m3fn),
        ysf: T.Tensor((Mq, sf_width), T.uint8),
    ):
        with T.Kernel(M, threads=threads) as pid:
            tx = T.get_thread_binding()
            xv = T.alloc_local((VEC,), T.bfloat16)
            wv = T.alloc_local((steps * VEC,), T.bfloat16)
            xq = T.alloc_local((VEC,), T.float8_e4m3fn)
            total = T.alloc_local((1,), T.float32)
            s_val = T.alloc_local((1,), T.float32)
            b_val = T.alloc_local((1,), T.float32)
            q_buf = T.alloc_local((splits,), T.float32)

            pdl.chain()

            if tx < 24:
                mix_idx = T.if_then_else(tx < 16, tx + 2 * MULT, tx - 16)
                scale_idx = T.if_then_else(tx < 16, 2, (tx - 16) // MULT)
                s_val[0] = scale[scale_idx]
                b_val[0] = base[mix_idx]
            elif tx >= 32:
                worker = tx - 32
                for step in T.unroll(steps):
                    chunk = step * workers + worker
                    if chunk < chunks:
                        for v in T.vectorized(VEC):
                            wv[step * VEC + v] = weight[chunk * VEC + v]

            if tx < 32:
                rms_l = T.alloc_local((1,), T.float32)
                p_acc = T.alloc_local((1,), T.float32)
                cm_l = T.alloc_local((1,), T.float32)
                rmax_l = T.alloc_local((1,), T.float32)
                rsum_l = T.alloc_local((1,), T.float32)
                csum_l = T.alloc_local((1,), T.float32)
                s_buf = T.alloc_local((splits,), T.float32)
                p_buf = T.alloc_local((splits,), T.float32)
                rms_l[0] = 0.0
                p_acc[0] = 0.0
                cm_l[0] = 0.0
                for i_split in T.unroll(splits):
                    s_buf[i_split] = S[pid, i_split]
                    if tx < 24:
                        mix_idx = T.if_then_else(tx < 16, tx + 2 * MULT, tx - 16)
                        p_buf[i_split] = P[pid, i_split, mix_idx]
                for i_split in T.unroll(splits):
                    rms_l[0] += s_buf[i_split]
                    if tx < 24:
                        p_acc[0] += p_buf[i_split]
                rms_l[0] = T.rsqrt(rms_l[0] / rms_group_size + rms_eps)
                if tx < 16:
                    cm_l[0] = p_acc[0] * rms_l[0] * s_val[0] + b_val[0]
                elif tx < 20:
                    pre_out[pid, tx - 16] = (
                        T.sigmoid(p_acc[0] * rms_l[0] * s_val[0] + b_val[0]) + hc_eps
                    )
                elif tx < 24:
                    post[pid, tx - 20] = (
                        T.sigmoid(p_acc[0] * rms_l[0] * s_val[0] + b_val[0])
                        * post_mult
                    )
                rmax_l[0] = cm_l[0]
                rmax_l[0] = T.max(rmax_l[0], T.shfl_xor(rmax_l[0], 2))
                rmax_l[0] = T.max(rmax_l[0], T.shfl_xor(rmax_l[0], 1))
                cm_l[0] = T.exp(cm_l[0] - rmax_l[0])
                rsum_l[0] = cm_l[0]
                rsum_l[0] += T.shfl_xor(rsum_l[0], 2)
                rsum_l[0] += T.shfl_xor(rsum_l[0], 1)
                cm_l[0] = cm_l[0] / rsum_l[0] + hc_eps
                csum_l[0] = cm_l[0]
                csum_l[0] += T.shfl_xor(csum_l[0], 8)
                csum_l[0] += T.shfl_xor(csum_l[0], 4)
                cm_l[0] = cm_l[0] / (csum_l[0] + hc_eps)
                for _ in T.unroll(sinkhorn_repeat - 1):
                    rsum_l[0] = cm_l[0]
                    rsum_l[0] += T.shfl_xor(rsum_l[0], 2)
                    rsum_l[0] += T.shfl_xor(rsum_l[0], 1)
                    cm_l[0] = cm_l[0] / (rsum_l[0] + hc_eps)
                    csum_l[0] = cm_l[0]
                    csum_l[0] += T.shfl_xor(csum_l[0], 8)
                    csum_l[0] += T.shfl_xor(csum_l[0], 4)
                    cm_l[0] = cm_l[0] / (csum_l[0] + hc_eps)
                if tx < 16:
                    comb[pid, tx // MULT, tx % MULT] = cm_l[0]
            else:
                worker = tx - 32
                for i_split in T.unroll(splits):
                    q_buf[i_split] = Q[pid, i_split]
                total[0] = 0.0
                for i_split in T.unroll(splits):
                    total[0] += q_buf[i_split]
                total[0] = T.rsqrt(total[0] / hidden_size + norm_eps)
                for step in T.unroll(steps):
                    chunk = step * workers + worker
                    if chunk < chunks:
                        for v in T.vectorized(VEC):
                            xv[v] = C[pid, chunk * VEC + v]
                        for v in T.unroll(VEC):
                            xv[v] = T.Cast(
                                T.bfloat16,
                                T.Cast(T.float32, xv[v])
                                * total[0]
                                * T.Cast(T.float32, wv[step * VEC + v]),
                            )
                        if write_bf16:
                            for v in T.vectorized(VEC):
                                y[pid, chunk * VEC + v] = xv[v]
                        cast_block_mxfp8(xv, xq, VEC, yq, ysf, pid, chunk * VEC)

    return mhc_finalize_prefill


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def project_streams(
    hidden_size: int,
    mode: str,
    block_M: int = 16,
    block_H: int = BLOCK_H,
    world: int = 1,
    with_aux: bool = False,
    with_addend: bool = False,
    bands: int = 1,
):
    """The streams' projection partials and their collapse, for one hidden block.

    ``mode`` is the sublayer's entry: ``"post_pre"`` first folds the previous
    sublayer's output into the streams (``post``) and writes them, ``"pre"``
    reads streams already updated, and ``"broadcast"`` expands an embedding to
    four copies (the first layer, whose ``fn`` is the stream blocks summed).
    ``X`` is ``(world, M, H)``: with ``world`` > 1 (``"post_pre"`` only) the
    previous output arrives as the ranks' unreduced partials, which each thread
    adds in FP32 in rank order and rounds once, as the rank-order reduce-scatter
    does, so the output has the same bits as that sum read back. With
    ``with_aux=True`` (``"post_pre"`` only), each thread also accumulates the
    unweighted mean (``0.25``) of the four updated streams and writes ``Aux``
    (``[M, H]`` BF16), matching ``post_collapse_streams`` to the bit.

    Each CTA owns ``block_H`` hidden columns of every stream, a K split of the
    projection, for ``block_M`` tokens. Each thread owns one token's
    ``block_H / 8`` contiguous columns: it loads them for every stream into
    registers, folds the previous output in, writes the updated streams, and
    keeps its share of the streams' sum of squares ``S`` and of the collapse
    with the incoming pre-mix. The projection ``P = streams @ fn^T`` runs on
    TF32 tensor cores at FP32 precision, one stream at a time: the streams are
    BF16 (exact in TF32) and each FP32 ``fn`` value is split exactly into three
    TF32-representable parts, so every product is exact and the three GEMMs
    accumulate in FP32, as DeepSeek's reference computes the mixes. The
    collapse is rounded to BF16, with its sum of squares ``Q``.
    """
    assert hidden_size % block_H == 0 and mode in ("pre", "post_pre", "broadcast")
    assert 1 <= world <= MAX_RANK_ORDER_WORLD and (world == 1 or mode == "post_pre")
    assert not with_aux or mode == "post_pre"
    assert not with_addend or mode == "post_pre"
    assert bands >= 1 and (bands == 1 or (mode == "post_pre" and world > 1))
    splits = hidden_size // block_H
    assert splits % bands == 0
    band_splits = splits // bands
    band_H = hidden_size // bands
    streams = 1 if mode == "broadcast" else MULT
    K = streams * hidden_size
    N = 32  # the 24 mixes, padded
    LANES = 8  # threads per token: adjacent lanes of one warp
    COLS = block_H // LANES  # contiguous columns per thread
    threads = block_M * LANES
    H = hidden_size
    M = T.dynamic("M")
    x_shape = (bands, world, M, band_H) if bands > 1 else (world, M, H)
    chunks_per_row = block_H // 4
    total_fn_chunks = MIXES * chunks_per_row
    use_fn_pipe = (
        mode != "broadcast"
        and block_M == 16
        and block_H % 4 == 0
        and total_fn_chunks % threads == 0
    )
    fn_chunks_per_thread = total_fn_chunks // threads

    @T.macro
    def issue_fn_async(Fn, Fn_stage, k0, stage_idx, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            T.call_extern(
                "handle",
                "tl::dsv41_mhc_cp16_ef",
                T.address_of(Fn_stage[stage_idx, i, j4]),
                T.address_of(Fn[i, k0 + j4]),
            )
        T.ptx_commit_group()

    @T.macro
    def split_fn_stage(Fn_stage, stage_idx, F_shared, F_mid, F_low, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            for v in T.unroll(4):
                f = Fn_stage[stage_idx, i, j4 + v]
                high = T.reinterpret(
                    T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32
                )
                rest = f - high
                middle = T.reinterpret(
                    T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
                )
                F_shared[i, j4 + v] = high
                F_mid[i, j4 + v] = middle
                F_low[i, j4 + v] = rest - middle

    @T.macro
    def load_split_tf32(Fn, k0, F_shared, F_mid, F_low):
        # fn = high + middle + low, each exact in TF32 (11 significant bits): the
        # high part keeps fn's top 11 bits, the middle the next 11, the low the rest.
        # Each value goes from global memory through registers into the three tiles
        # in one pass.
        for i, j in T.Parallel(MIXES, block_H):
            f = Fn[i, k0 + j]
            high = T.reinterpret(T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32)
            rest = f - high
            middle = T.reinterpret(
                T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
            )
            F_shared[i, j] = high
            F_mid[i, j] = middle
            F_low[i, j] = rest - middle

    @T.macro
    def _project_body(
        X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, Aux, Addend, sp, by
    ):
        pdl.chain()
        if use_fn_pipe:
            T.import_source(_MHC_CP_ASYNC_EF_HEADER)
        h0 = sp * block_H
        A_shared = T.alloc_shared((block_M, block_H), T.float32)
        F_shared = T.alloc_shared((N, block_H), T.float32)
        F_mid = T.alloc_shared((N, block_H), T.float32)
        F_low = T.alloc_shared((N, block_H), T.float32)
        if use_fn_pipe:
            Fn_stage = T.alloc_shared((2, MIXES, block_H), T.float32)
        C_local = T.alloc_fragment((block_M, N), T.float32)
        xv = T.alloc_local((COLS,), T.bfloat16)
        shv = T.alloc_local((COLS,), T.bfloat16)
        xp = T.alloc_local((world * COLS,), T.bfloat16)
        rv = T.alloc_local((MULT * COLS,), T.bfloat16)
        nv = T.alloc_local((COLS,), T.bfloat16)
        av = T.alloc_local((COLS,), T.float32)
        sq = T.alloc_local((COLS,), T.float32)
        col = T.alloc_local((COLS,), T.float32)
        aux_col = T.alloc_local((COLS,), T.float32)
        coef = T.alloc_local((2 * MULT + MULT * MULT,), T.float32)
        red = T.alloc_local((1,), T.float32)
        tx = T.get_thread_binding()
        row = tx // LANES
        c0 = (tx % LANES) * COLS
        token = by * block_M + row
        src = T.min(token, M - 1)
        if use_fn_pipe:
            issue_fn_async(Fn, Fn_stage, h0, 0, tx)
        T.clear(C_local)
        # The padding mixes stay zero; each stream's copy fills the rest.
        for i, j in T.Parallel(N - MIXES, block_H):
            F_shared[MIXES + i, j] = 0.0
            F_mid[MIXES + i, j] = 0.0
            F_low[MIXES + i, j] = 0.0
        # This thread's token: its mixes, then its columns of x and the streams.
        for k in T.unroll(MULT):
            coef[k] = pre_in[src, k]
        if mode == "post_pre":
            for k in T.unroll(MULT):
                coef[MULT + k] = post[src, k]
            for k in T.unroll(MULT * MULT):
                coef[2 * MULT + k] = comb[src, k // MULT, k % MULT]
        if mode != "broadcast":
            for m in T.unroll(MULT):
                for v in T.vectorized(COLS):
                    rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
        if mode != "pre" and world == 1:
            for v in T.vectorized(COLS):
                xv[v] = X[0, src, h0 + c0 + v]
        if world > 1:
            # The first part as is (signed zeros survive), then the others.
            if bands > 1:
                band = sp // band_splits
                bh0 = (sp % band_splits) * block_H
                for r in T.unroll(world):
                    for v in T.vectorized(COLS):
                        xp[r * COLS + v] = X[band, r, src, bh0 + c0 + v]
            else:
                for r in T.unroll(world):
                    for v in T.vectorized(COLS):
                        xp[r * COLS + v] = X[r, src, h0 + c0 + v]
            for r in T.unroll(world):
                for v in T.unroll(COLS):
                    if r == 0:
                        av[v] = T.Cast(T.float32, xp[v])
                    else:
                        av[v] = av[v] + T.Cast(T.float32, xp[r * COLS + v])
            for v in T.unroll(COLS):
                xv[v] = T.Cast(T.bfloat16, av[v])
        if with_addend:
            for v in T.vectorized(COLS):
                shv[v] = Addend[src, h0 + c0 + v]
            for v in T.unroll(COLS):
                xv[v] = T.Cast(
                    T.bfloat16,
                    T.Cast(T.float32, xv[v]) + T.Cast(T.float32, shv[v]),
                )
        for v in T.unroll(COLS):
            sq[v] = 0.0
            col[v] = 0.0
            if with_aux:
                aux_col[v] = 0.0

        if mode == "broadcast":
            # Four copies of the embedding; fn already sums the blocks.
            load_split_tf32(Fn, h0, F_shared, F_mid, F_low)
            for v in T.unroll(COLS):
                av[v] = T.Cast(T.float32, xv[v])
                sq[v] = av[v] * av[v]
            for v4 in T.unroll(COLS // 4):
                for j in T.vectorized(4):
                    A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
            for n in T.unroll(MULT):
                if token < M:
                    for v in T.vectorized(COLS):
                        R_out[token, n * H + h0 + c0 + v] = xv[v]
                for v in T.unroll(COLS):
                    col[v] += coef[n] * av[v]
            T.sync_threads()
            T.gemm(A_shared, F_shared, C_local, transpose_B=True)
            T.gemm(A_shared, F_mid, C_local, transpose_B=True)
            T.gemm(A_shared, F_low, C_local, transpose_B=True)
        else:
            for n in T.unroll(MULT):
                if use_fn_pipe:
                    if n + 1 < MULT:
                        issue_fn_async(
                            Fn, Fn_stage, (n + 1) * H + h0, (n + 1) & 1, tx
                        )
                        T.ptx_wait_group(1)
                    else:
                        T.ptx_wait_group(0)
                    split_fn_stage(Fn_stage, n & 1, F_shared, F_mid, F_low, tx)
                else:
                    load_split_tf32(Fn, n * H + h0, F_shared, F_mid, F_low)
                if mode == "post_pre":
                    # post[n] * x + sum_m comb[m, n] * streams[m] in FP32, with
                    # post_streams' instruction sequence.
                    for v in T.unroll(COLS):
                        av[v] = coef[2 * MULT + n] * T.Cast(T.float32, rv[v])
                        av[v] = T.fma(
                            coef[MULT + n], T.Cast(T.float32, xv[v]), av[v]
                        )
                        for m in T.unroll(1, MULT):
                            av[v] = T.fma(
                                coef[2 * MULT + m * MULT + n],
                                T.Cast(T.float32, rv[m * COLS + v]),
                                av[v],
                            )
                        nv[v] = T.Cast(T.bfloat16, av[v])
                    if token < M:
                        for v in T.vectorized(COLS):
                            R_out[token, n * H + h0 + c0 + v] = nv[v]
                else:
                    for v in T.unroll(COLS):
                        nv[v] = rv[n * COLS + v]
                for v in T.unroll(COLS):
                    av[v] = T.Cast(T.float32, nv[v])
                    sq[v] += av[v] * av[v]
                    col[v] += coef[n] * av[v]
                    if with_aux:
                        aux_col[v] = T.fma(T.float32(0.25), av[v], aux_col[v])
                for v4 in T.unroll(COLS // 4):
                    for j in T.vectorized(4):
                        A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
                T.sync_threads()
                T.gemm(A_shared, F_shared, C_local, transpose_B=True)
                T.gemm(A_shared, F_mid, C_local, transpose_B=True)
                T.gemm(A_shared, F_low, C_local, transpose_B=True)
                if n + 1 < MULT:
                    T.sync_threads()

        if with_aux:
            for v in T.unroll(COLS):
                nv[v] = T.Cast(T.bfloat16, aux_col[v])
            if token < M:
                for v in T.vectorized(COLS):
                    Aux[token, h0 + c0 + v] = nv[v]

        # The collapse in BF16 and its sum of squares, then the streams'.
        for v in T.unroll(COLS):
            nv[v] = T.Cast(T.bfloat16, col[v])
        if token < M:
            for v in T.vectorized(COLS):
                C[token, h0 + c0 + v] = nv[v]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and token < M:
            Q[sp, token] = red[0]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += sq[v]
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and token < M:
            S[sp, token, 0] = red[0]
        for i, j in T.Parallel(block_M, MIXES):
            if by * block_M + i < M:
                P[sp, by * block_M + i, 0, j] = C_local[i, j]

    if bands > 1:
        if not with_aux and not with_addend:

            @T.prim_func
            def mhc_project_streams(
                X: T.Tensor(x_shape, T.bfloat16),
                R: T.Tensor((M, MULT * H), T.bfloat16),
                post: T.Tensor((M, MULT), T.float32),
                comb: T.Tensor((M, MULT, MULT), T.float32),
                pre_in: T.Tensor((M, MULT), T.float32),
                Fn: T.Tensor((MIXES, K), T.float32),
                R_out: T.Tensor((M, MULT * H), T.bfloat16),
                P: T.Tensor((splits, M, 1, MIXES), T.float32),
                S: T.Tensor((splits, M, 1), T.float32),
                C: T.Tensor((M, H), T.bfloat16),
                Q: T.Tensor((splits, M), T.float32),
                band_start: T.int32,
                band_count: T.int32,
            ):
                with T.Kernel(
                    band_count * band_splits, T.ceildiv(M, block_M), threads=threads
                ) as (sp_local, by):
                    sp = band_start * band_splits + sp_local
                    _project_body(
                        X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, C, C, sp, by
                    )

            return mhc_project_streams

        if with_aux and not with_addend:

            @T.prim_func
            def mhc_project_streams(
                X: T.Tensor(x_shape, T.bfloat16),
                R: T.Tensor((M, MULT * H), T.bfloat16),
                post: T.Tensor((M, MULT), T.float32),
                comb: T.Tensor((M, MULT, MULT), T.float32),
                pre_in: T.Tensor((M, MULT), T.float32),
                Fn: T.Tensor((MIXES, K), T.float32),
                R_out: T.Tensor((M, MULT * H), T.bfloat16),
                P: T.Tensor((splits, M, 1, MIXES), T.float32),
                S: T.Tensor((splits, M, 1), T.float32),
                C: T.Tensor((M, H), T.bfloat16),
                Q: T.Tensor((splits, M), T.float32),
                Aux: T.Tensor((M, H), T.bfloat16),
                band_start: T.int32,
                band_count: T.int32,
            ):
                with T.Kernel(
                    band_count * band_splits, T.ceildiv(M, block_M), threads=threads
                ) as (sp_local, by):
                    sp = band_start * band_splits + sp_local
                    _project_body(
                        X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, Aux, C, sp, by
                    )

            return mhc_project_streams

        if not with_aux and with_addend:

            @T.prim_func
            def mhc_project_streams(
                X: T.Tensor(x_shape, T.bfloat16),
                R: T.Tensor((M, MULT * H), T.bfloat16),
                post: T.Tensor((M, MULT), T.float32),
                comb: T.Tensor((M, MULT, MULT), T.float32),
                pre_in: T.Tensor((M, MULT), T.float32),
                Fn: T.Tensor((MIXES, K), T.float32),
                R_out: T.Tensor((M, MULT * H), T.bfloat16),
                P: T.Tensor((splits, M, 1, MIXES), T.float32),
                S: T.Tensor((splits, M, 1), T.float32),
                C: T.Tensor((M, H), T.bfloat16),
                Q: T.Tensor((splits, M), T.float32),
                Addend: T.Tensor((M, H), T.bfloat16),
                band_start: T.int32,
                band_count: T.int32,
            ):
                with T.Kernel(
                    band_count * band_splits, T.ceildiv(M, block_M), threads=threads
                ) as (sp_local, by):
                    sp = band_start * band_splits + sp_local
                    _project_body(
                        X,
                        R,
                        post,
                        comb,
                        pre_in,
                        Fn,
                        R_out,
                        P,
                        S,
                        C,
                        Q,
                        C,
                        Addend,
                        sp,
                        by,
                    )

            return mhc_project_streams

        @T.prim_func
        def mhc_project_streams(
            X: T.Tensor(x_shape, T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            C: T.Tensor((M, H), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
            Aux: T.Tensor((M, H), T.bfloat16),
            Addend: T.Tensor((M, H), T.bfloat16),
            band_start: T.int32,
            band_count: T.int32,
        ):
            with T.Kernel(
                band_count * band_splits, T.ceildiv(M, block_M), threads=threads
            ) as (sp_local, by):
                sp = band_start * band_splits + sp_local
                _project_body(
                    X,
                    R,
                    post,
                    comb,
                    pre_in,
                    Fn,
                    R_out,
                    P,
                    S,
                    C,
                    Q,
                    Aux,
                    Addend,
                    sp,
                    by,
                )

        return mhc_project_streams

    if not with_aux and not with_addend:

        @T.prim_func
        def mhc_project_streams(
            X: T.Tensor(x_shape, T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            C: T.Tensor((M, H), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
        ):
            with T.Kernel(splits, T.ceildiv(M, block_M), threads=threads) as (sp, by):
                _project_body(
                    X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, C, C, sp, by
                )

        return mhc_project_streams

    if with_aux and not with_addend:

        @T.prim_func
        def mhc_project_streams(
            X: T.Tensor(x_shape, T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            C: T.Tensor((M, H), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
            Aux: T.Tensor((M, H), T.bfloat16),
        ):
            with T.Kernel(splits, T.ceildiv(M, block_M), threads=threads) as (sp, by):
                _project_body(
                    X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, Aux, C, sp, by
                )

        return mhc_project_streams

    if not with_aux and with_addend:

        @T.prim_func
        def mhc_project_streams(
            X: T.Tensor(x_shape, T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            C: T.Tensor((M, H), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
            Addend: T.Tensor((M, H), T.bfloat16),
        ):
            with T.Kernel(splits, T.ceildiv(M, block_M), threads=threads) as (sp, by):
                _project_body(
                    X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, C, Addend, sp, by
                )

        return mhc_project_streams

    @T.prim_func
    def mhc_project_streams(
        X: T.Tensor(x_shape, T.bfloat16),
        R: T.Tensor((M, MULT * H), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_in: T.Tensor((M, MULT), T.float32),
        Fn: T.Tensor((MIXES, K), T.float32),
        R_out: T.Tensor((M, MULT * H), T.bfloat16),
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        C: T.Tensor((M, H), T.bfloat16),
        Q: T.Tensor((splits, M), T.float32),
        Aux: T.Tensor((M, H), T.bfloat16),
        Addend: T.Tensor((M, H), T.bfloat16),
    ):
        with T.Kernel(splits, T.ceildiv(M, block_M), threads=threads) as (sp, by):
            _project_body(
                X, R, post, comb, pre_in, Fn, R_out, P, S, C, Q, Aux, Addend, sp, by
            )

    return mhc_project_streams


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def project_streams_fused_norm(
    hidden_size: int,
    mode: str,
    norm_eps: float,
    write_bf16: bool = False,
    block_M: int = 16,
    block_H: int = BLOCK_H,
):
    """Fused ``project_streams`` + ``finalize_norm`` + MXFP8 cast for small
    decode batches (``1 <= M <= block_M``) using a cooperative monotonic
    grid barrier across the ``hidden_size // block_H`` co-resident CTAs.

    Eliminates the ``C`` BF16 round-trip and standalone ``mhc_finalize_norm``
    launch while producing bit-identical ``R_out, P, S, (y,) yq, ysf``.
    """
    assert hidden_size % block_H == 0 and mode in ("post_pre", "pre")
    splits = hidden_size // block_H
    K = MULT * hidden_size
    N = 32
    LANES = 8
    COLS = block_H // LANES
    assert COLS == 16
    threads = block_M * LANES
    H = hidden_size
    sf_width = 4 * scale_words(hidden_size)
    g_iters = (splits + LANES - 1) // LANES
    chunks_per_row = block_H // 4
    total_fn_chunks = MIXES * chunks_per_row
    use_fn_pipe = (
        block_M == 16
        and block_H % 4 == 0
        and total_fn_chunks % threads == 0
    )
    fn_chunks_per_thread = total_fn_chunks // threads if use_fn_pipe else 0
    combined_header = (
        _MHC_CP_ASYNC_EF_HEADER + "\n" + _MHC_FUSED_NORM_HEADER
        if use_fn_pipe
        else _MHC_FUSED_NORM_HEADER
    )
    M, Mq = T.dynamic("M, Mq")

    @T.macro
    def issue_fn_async(Fn, Fn_stage, k0, stage_idx, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            T.call_extern(
                "handle",
                "tl::dsv41_mhc_cp16_ef",
                T.address_of(Fn_stage[stage_idx, i, j4]),
                T.address_of(Fn[i, k0 + j4]),
            )
        T.ptx_commit_group()

    @T.macro
    def split_fn_stage(Fn_stage, stage_idx, F_shared, F_mid, F_low, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            for v in T.unroll(4):
                f = Fn_stage[stage_idx, i, j4 + v]
                high = T.reinterpret(
                    T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32
                )
                rest = f - high
                middle = T.reinterpret(
                    T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
                )
                F_shared[i, j4 + v] = high
                F_mid[i, j4 + v] = middle
                F_low[i, j4 + v] = rest - middle

    @T.macro
    def load_split_tf32(Fn, k0, F_shared, F_mid, F_low):
        for i, j in T.Parallel(MIXES, block_H):
            f = Fn[i, k0 + j]
            high = T.reinterpret(T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32)
            rest = f - high
            middle = T.reinterpret(
                T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
            )
            F_shared[i, j] = high
            F_mid[i, j] = middle
            F_low[i, j] = rest - middle

    @T.macro
    def _fused_body(X, R, post, comb, pre_in, Fn, weight, R_out, P, S, Q, y, yq, ysf, ctrl, sp):
        pdl.chain()
        T.import_source(combined_header)
        h0 = sp * block_H
        A_shared = T.alloc_shared((block_M, block_H), T.float32)
        F_shared = T.alloc_shared((N, block_H), T.float32)
        F_mid = T.alloc_shared((N, block_H), T.float32)
        F_low = T.alloc_shared((N, block_H), T.float32)
        if use_fn_pipe:
            Fn_stage = T.alloc_shared((2, MIXES, block_H), T.float32)
        q_sh = T.alloc_shared((block_M, splits), T.float32)
        rms_sh = T.alloc_shared((block_M,), T.float32)
        C_local = T.alloc_fragment((block_M, N), T.float32)
        xv = T.alloc_local((COLS,), T.bfloat16)
        rv = T.alloc_local((MULT * COLS,), T.bfloat16)
        nv = T.alloc_local((COLS,), T.bfloat16)
        wv = T.alloc_local((COLS,), T.bfloat16)
        av = T.alloc_local((COLS,), T.float32)
        sq = T.alloc_local((COLS,), T.float32)
        col = T.alloc_local((COLS,), T.float32)
        coef = T.alloc_local((2 * MULT + MULT * MULT,), T.float32)
        red = T.alloc_local((1,), T.float32)
        xq = T.alloc_local((COLS,), T.float8_e4m3fn)
        tx = T.get_thread_binding()
        row = tx // LANES
        lane = tx % LANES
        c0 = lane * COLS
        src = T.min(row, M - 1)
        if use_fn_pipe:
            issue_fn_async(Fn, Fn_stage, h0, 0, tx)
        T.clear(C_local)
        for i, j in T.Parallel(N - MIXES, block_H):
            F_shared[MIXES + i, j] = 0.0
            F_mid[MIXES + i, j] = 0.0
            F_low[MIXES + i, j] = 0.0
        for k in T.unroll(MULT):
            coef[k] = pre_in[src, k]
        if mode == "post_pre":
            for k in T.unroll(MULT):
                coef[MULT + k] = post[src, k]
            for k in T.unroll(MULT * MULT):
                coef[2 * MULT + k] = comb[src, k // MULT, k % MULT]
        for m in T.unroll(MULT):
            for v in T.vectorized(COLS):
                rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
        if mode == "post_pre":
            for v in T.vectorized(COLS):
                xv[v] = X[0, src, h0 + c0 + v]
        for v in T.vectorized(COLS):
            wv[v] = weight[h0 + c0 + v]
        for v in T.unroll(COLS):
            sq[v] = 0.0
            col[v] = 0.0
        for n in T.unroll(MULT):
            if use_fn_pipe:
                if n + 1 < MULT:
                    issue_fn_async(Fn, Fn_stage, (n + 1) * H + h0, (n + 1) & 1, tx)
                    T.ptx_wait_group(1)
                else:
                    T.ptx_wait_group(0)
                split_fn_stage(Fn_stage, n & 1, F_shared, F_mid, F_low, tx)
            else:
                load_split_tf32(Fn, n * H + h0, F_shared, F_mid, F_low)
            if mode == "post_pre":
                for v in T.unroll(COLS):
                    av[v] = coef[2 * MULT + n] * T.Cast(T.float32, rv[v])
                    av[v] = T.fma(coef[MULT + n], T.Cast(T.float32, xv[v]), av[v])
                    for m in T.unroll(1, MULT):
                        av[v] = T.fma(
                            coef[2 * MULT + m * MULT + n],
                            T.Cast(T.float32, rv[m * COLS + v]),
                            av[v],
                        )
                    nv[v] = T.Cast(T.bfloat16, av[v])
                if row < M:
                    for v in T.vectorized(COLS):
                        R_out[row, n * H + h0 + c0 + v] = nv[v]
            else:
                for v in T.unroll(COLS):
                    nv[v] = rv[n * COLS + v]
            for v in T.unroll(COLS):
                av[v] = T.Cast(T.float32, nv[v])
                sq[v] += av[v] * av[v]
                col[v] += coef[n] * av[v]
            for v4 in T.unroll(COLS // 4):
                for j in T.vectorized(4):
                    A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
            T.sync_threads()
            T.gemm(A_shared, F_shared, C_local, transpose_B=True)
            T.gemm(A_shared, F_mid, C_local, transpose_B=True)
            T.gemm(A_shared, F_low, C_local, transpose_B=True)
            T.sync_threads()
        for v in T.unroll(COLS):
            nv[v] = T.Cast(T.bfloat16, col[v])
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if lane == 0 and row < M:
            Q[sp, row] = red[0]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += sq[v]
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if lane == 0 and row < M:
            S[sp, row, 0] = red[0]
        for i, j in T.Parallel(block_M, MIXES):
            if i < M:
                P[sp, i, 0, j] = C_local[i, j]
        T.call_extern(
            "handle",
            "tl_mhc_grid_barrier_seq",
            T.address_of(ctrl[0]),
            T.uint32(splits),
        )
        for g in T.unroll(g_iters):
            s_i = g * LANES + lane
            if row < M and s_i < splits:
                q_sh[row, s_i] = Q[s_i, row]
        T.sync_threads()
        if lane == 0:
            if row < M:
                t_sum = T.alloc_var(T.float32, init=0.0)
                for s_i in T.unroll(splits):
                    t_sum += q_sh[row, s_i]
                rms_sh[row] = T.rsqrt(t_sum / H + norm_eps)
            else:
                rms_sh[row] = 0.0
        T.sync_threads()
        inv_r = rms_sh[row]
        for v in T.unroll(COLS):
            nv[v] = T.Cast(
                T.bfloat16,
                T.Cast(T.float32, nv[v]) * inv_r * T.Cast(T.float32, wv[v]),
            )
        if write_bf16:
            if row < M:
                for v in T.vectorized(COLS):
                    y[row, h0 + c0 + v] = nv[v]
        ue8m0 = T.alloc_var(
            T.uint8,
            init=T.call_extern(
                T.uint8,
                "vllm_cast_block_mxfp8_16",
                T.address_of(nv[0]),
                T.address_of(xq[0]),
            ),
        )
        if row < M:
            for v in T.vectorized(COLS):
                yq[row, h0 + c0 + v] = xq[v]
            if (lane & 1) == 0:
                ysf[row, (h0 + c0) // 32] = ue8m0

    if write_bf16:

        @T.prim_func
        def mhc_project_streams_fused_norm(
            X: T.Tensor((1, M, H), T.bfloat16),
            R: T.Tensor((M, K), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            weight: T.Tensor((H,), T.bfloat16),
            R_out: T.Tensor((M, K), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            Q: T.Tensor((splits, M), T.float32),
            y: T.Tensor((M, H), T.bfloat16),
            yq: T.Tensor((Mq, H), T.float8_e4m3fn),
            ysf: T.Tensor((Mq, sf_width), T.uint8),
            ctrl: T.Tensor((2,), T.uint32),
        ):
            with T.Kernel(splits, 1, threads=threads) as (sp, _):
                _fused_body(
                    X, R, post, comb, pre_in, Fn, weight, R_out, P, S, Q, y, yq, ysf, ctrl, sp
                )

        return mhc_project_streams_fused_norm

    @T.prim_func
    def mhc_project_streams_fused_norm(
        X: T.Tensor((1, M, H), T.bfloat16),
        R: T.Tensor((M, K), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_in: T.Tensor((M, MULT), T.float32),
        Fn: T.Tensor((MIXES, K), T.float32),
        weight: T.Tensor((H,), T.bfloat16),
        R_out: T.Tensor((M, K), T.bfloat16),
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        Q: T.Tensor((splits, M), T.float32),
        yq: T.Tensor((Mq, H), T.float8_e4m3fn),
        ysf: T.Tensor((Mq, sf_width), T.uint8),
        ctrl: T.Tensor((2,), T.uint32),
    ):
        with T.Kernel(splits, 1, threads=threads) as (sp, _):
            _fused_body(
                X, R, post, comb, pre_in, Fn, weight, R_out, P, S, Q, R_out, yq, ysf, ctrl, sp
            )

    return mhc_project_streams_fused_norm


@tilelang.jit(pass_configs=_PREFILL_CHUNK_PASS_CONFIGS)
def project_streams_roce(
    hidden_size: int,
    direct_roce_spec: DirectRoceSpec,
    block_M: int = 16,
    block_H: int = BLOCK_H,
    with_aux: bool = False,
    skip_wait: bool = False,
):
    """Fused Stage B ``post_pre`` stream projection consuming SparkNet's pinned
    ``send[slot]`` + ``recv[peer, slot]`` directly behind ``roce_wait_peers_anygrid``.

    Overlaps ``Fn`` ``cp.async`` (streams 0 and 1), ``Fn`` stream-0 TF32 split,
    ``coef`` loads, and all 4 ``R`` stream loads completely behind RDMA flight,
    reduces self + peers in exact FP32 rank order ``0..world-1`` with a single
    BF16 round (0-ULP vs ``oneshot_allreduce`` + ``project_streams``), runs the
    exact same post/collapse/TF32-GEMM body, and advances ``counters[0]`` via
    ``roce_tail_anygrid``. After a two-step all-reduce the rows are reduced already,
    one block of columns in each rank's slot, and a CTA copies its 128 columns.
    """
    assert hidden_size % block_H == 0
    assert 2 <= direct_roce_spec.world <= MAX_RANK_ORDER_WORLD
    splits = hidden_size // block_H
    K = MULT * hidden_size
    N = 32
    LANES = 8
    COLS = block_H // LANES
    assert COLS % 8 == 0
    two_step = direct_roce_spec.part_tiles > 0
    assert not two_step or (
        block_H == TILE_COLS and splits == direct_roce_spec.row_tiles
    )
    flag_cols = staged_row_cols(direct_roce_spec, hidden_size)
    threads = block_M * LANES
    H = hidden_size
    M, n_counters = T.dynamic("M, n_counters")
    chunks_per_row = block_H // 4
    total_fn_chunks = MIXES * chunks_per_row
    use_fn_pipe = (
        block_M == 16
        and block_H % 4 == 0
        and total_fn_chunks % threads == 0
    )
    fn_chunks_per_thread = total_fn_chunks // threads if use_fn_pipe else 0
    roce_header = render_direct_source(direct_roce_spec)
    combined_header = (
        _MHC_CP_ASYNC_EF_HEADER + "\n" + roce_header if use_fn_pipe else roce_header
    )

    @T.macro
    def issue_fn_async(Fn, Fn_stage, k0, stage_idx, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            T.call_extern(
                "handle",
                "tl::dsv41_mhc_cp16_ef",
                T.address_of(Fn_stage[stage_idx, i, j4]),
                T.address_of(Fn[i, k0 + j4]),
            )
        T.ptx_commit_group()

    @T.macro
    def split_fn_stage(Fn_stage, stage_idx, F_shared, F_mid, F_low, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            for v in T.unroll(4):
                f = Fn_stage[stage_idx, i, j4 + v]
                high = T.reinterpret(
                    T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32
                )
                rest = f - high
                middle = T.reinterpret(
                    T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
                )
                F_shared[i, j4 + v] = high
                F_mid[i, j4 + v] = middle
                F_low[i, j4 + v] = rest - middle

    @T.macro
    def load_split_tf32(Fn, k0, F_shared, F_mid, F_low):
        for i, j in T.Parallel(MIXES, block_H):
            f = Fn[i, k0 + j]
            high = T.reinterpret(T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32)
            rest = f - high
            middle = T.reinterpret(
                T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
            )
            F_shared[i, j] = high
            F_mid[i, j] = middle
            F_low[i, j] = rest - middle

    @T.macro
    def _roce_project_body(
        R,
        post,
        comb,
        pre_in,
        Fn,
        R_out,
        P,
        S,
        C,
        Q,
        Aux,
        counters,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_index,
        rung_index,
        arrival_index,
        poller_index,
        sp,
        by,
        m_tiles,
    ):
        T.import_source(combined_header)
        pdl.wait()
        h0 = sp * block_H
        A_shared = T.alloc_shared((block_M, block_H), T.float32)
        F_shared = T.alloc_shared((N, block_H), T.float32)
        F_mid = T.alloc_shared((N, block_H), T.float32)
        F_low = T.alloc_shared((N, block_H), T.float32)
        if use_fn_pipe:
            Fn_stage = T.alloc_shared((2, MIXES, block_H), T.float32)
        s_leader = T.alloc_shared((1,), T.uint32)
        C_local = T.alloc_fragment((block_M, N), T.float32)
        xv = T.alloc_local((COLS,), T.bfloat16)
        rv = T.alloc_local((MULT * COLS,), T.bfloat16)
        nv = T.alloc_local((COLS,), T.bfloat16)
        av = T.alloc_local((COLS,), T.float32)
        sq = T.alloc_local((COLS,), T.float32)
        col = T.alloc_local((COLS,), T.float32)
        aux_col = T.alloc_local((COLS,), T.float32)
        coef = T.alloc_local((2 * MULT + MULT * MULT,), T.float32)
        red = T.alloc_local((1,), T.float32)
        tx = T.get_thread_binding()
        row = tx // LANES
        c0 = (tx % LANES) * COLS
        token = by * block_M + row
        src = T.min(token, M - 1)
        seq = roce_read_seq(counters)

        # 1. Overlap Fn (streams 0+1 cp.async, streams 2+3 L2 prefetch), coef,
        #    and all 4 R streams behind RDMA flight!
        if use_fn_pipe:
            issue_fn_async(Fn, Fn_stage, h0, 0, tx)
            issue_fn_async(Fn, Fn_stage, H + h0, 1, tx)
            if block_H % 32 == 0:
                lines_per_row = block_H // 32
                total_lines = MIXES * lines_per_row
                if tx < total_lines:
                    pi = tx // lines_per_row
                    pj = (tx % lines_per_row) * 32
                    T.call_extern(
                        "handle",
                        "tl::dsv41_mhc_prefetch_l2",
                        T.address_of(Fn[pi, 2 * H + h0 + pj]),
                    )
                    T.call_extern(
                        "handle",
                        "tl::dsv41_mhc_prefetch_l2",
                        T.address_of(Fn[pi, 3 * H + h0 + pj]),
                    )
        T.clear(C_local)
        for i, j in T.Parallel(N - MIXES, block_H):
            F_shared[MIXES + i, j] = 0.0
            F_mid[MIXES + i, j] = 0.0
            F_low[MIXES + i, j] = 0.0
        for k in T.unroll(MULT):
            coef[k] = pre_in[src, k]
        for k in T.unroll(MULT):
            coef[MULT + k] = post[src, k]
        for k in T.unroll(MULT * MULT):
            coef[2 * MULT + k] = comb[src, k // MULT, k % MULT]
        for m in T.unroll(MULT):
            for v in T.vectorized(COLS):
                rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
        if use_fn_pipe:
            T.ptx_wait_group(1)
            split_fn_stage(Fn_stage, 0, F_shared, F_mid, F_low, tx)
        else:
            load_split_tf32(Fn, h0, F_shared, F_mid, F_low)

        # 2. Wait for all peers' RDMA flags (first scheduled CTA polls flags),
        #    unless a preceding 1-CTA roce_wait_only kernel already waited.
        total_ctas = splits * m_tiles
        if not skip_wait:
            T.call_extern(
                "roce_wait_peers_anygrid",
                tx,
                T.address_of(s_leader[0]),
                T.address_of(counters[poller_index]),
                T.cast(total_ctas, T.uint32),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(flag_off, T.int64),
                    dtype="handle",
                ),
                seq,
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(ctrl_off, T.int64),
                    dtype="handle",
                ),
                T.address_of(counters[rung_index]),
                T.address_of(counters[arrival_index]),
                T.cast(M * flag_cols * 2, T.uint32),
                dtype="handle",
            )
            T.sync_threads()
        pdl.trigger()

        # 3. Coalesced 8-lane warp-shuffle reduce for valid rows (block_H == 128,
        #    COLS == 16): zero smem, zero __syncthreads(), zero padded-row sys loads.
        if two_step:
            T.call_extern(
                "tl_roce_shared_pair_shfl8",
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(send_off, T.int64),
                    dtype="handle",
                ),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(recv_off, T.int64),
                    dtype="handle",
                ),
                T.cast(slot_bytes, T.int64),
                seq,
                T.address_of(xv[0]),
                src,
                sp,
                tx % LANES,
                T.if_then_else(token < M, 1, 0),
                dtype="handle",
            )
        elif COLS == 16 and LANES == 8:
            T.call_extern(
                "roce_reduce_pair_bf16_shfl8",
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(send_off, T.int64),
                    dtype="handle",
                ),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(recv_off, T.int64),
                    dtype="handle",
                ),
                T.cast(slot_bytes, T.int64),
                seq,
                T.address_of(xv[0]),
                (T.cast(src, T.int64) * H + T.cast(h0, T.int64)) * 2,
                tx % LANES,
                T.if_then_else(token < M, 1, 0),
                dtype="handle",
            )
        else:
            if token < M:
                for p in T.unroll(COLS // 8):
                    T.call_extern(
                        "roce_reduce_pack_bf16_to_ptr",
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(send_off, T.int64),
                            dtype="handle",
                        ),
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(recv_off, T.int64),
                            dtype="handle",
                        ),
                        T.cast(slot_bytes, T.int64),
                        seq,
                        T.address_of(xv[p * 8]),
                        (
                            T.cast(src, T.int64) * H
                            + T.cast(h0 + c0 + p * 8, T.int64)
                        )
                        * 2,
                        dtype="handle",
                    )
            else:
                for v in T.unroll(COLS):
                    xv[v] = T.bfloat16(0.0)

        for v in T.unroll(COLS):
            sq[v] = 0.0
            col[v] = 0.0
            if with_aux:
                aux_col[v] = 0.0

        # 4. Exact post + R_out + collapse + TF32 projection GEMMs.
        for n in T.unroll(MULT):
            if n > 0:
                if use_fn_pipe:
                    if n + 1 < MULT:
                        issue_fn_async(
                            Fn, Fn_stage, (n + 1) * H + h0, (n + 1) & 1, tx
                        )
                        T.ptx_wait_group(1)
                    else:
                        T.ptx_wait_group(0)
                    split_fn_stage(Fn_stage, n & 1, F_shared, F_mid, F_low, tx)
                else:
                    load_split_tf32(Fn, n * H + h0, F_shared, F_mid, F_low)
            for v in T.unroll(COLS):
                av[v] = coef[2 * MULT + n] * T.Cast(T.float32, rv[v])
                av[v] = T.fma(coef[MULT + n], T.Cast(T.float32, xv[v]), av[v])
                for m in T.unroll(1, MULT):
                    av[v] = T.fma(
                        coef[2 * MULT + m * MULT + n],
                        T.Cast(T.float32, rv[m * COLS + v]),
                        av[v],
                    )
                nv[v] = T.Cast(T.bfloat16, av[v])
            if token < M:
                for v in T.vectorized(COLS):
                    R_out[token, n * H + h0 + c0 + v] = nv[v]
            for v in T.unroll(COLS):
                av[v] = T.Cast(T.float32, nv[v])
                sq[v] += av[v] * av[v]
                col[v] += coef[n] * av[v]
                if with_aux:
                    aux_col[v] = T.fma(T.float32(0.25), av[v], aux_col[v])
            for v4 in T.unroll(COLS // 4):
                for j in T.vectorized(4):
                    A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
            T.sync_threads()
            if n == 0 and tx == 0:
                T.call_extern(
                    "roce_tail_anygrid",
                    T.address_of(counters[tail_index]),
                    T.cast(total_ctas, T.uint32),
                    T.address_of(counters[0]),
                    seq,
                    dtype=T.uint32,
                )
            T.gemm(A_shared, F_shared, C_local, transpose_B=True)
            T.gemm(A_shared, F_mid, C_local, transpose_B=True)
            T.gemm(A_shared, F_low, C_local, transpose_B=True)
            if n + 1 < MULT:
                T.sync_threads()

        if with_aux:
            for v in T.unroll(COLS):
                nv[v] = T.Cast(T.bfloat16, aux_col[v])
            if token < M:
                for v in T.vectorized(COLS):
                    Aux[token, h0 + c0 + v] = nv[v]

        for v in T.unroll(COLS):
            nv[v] = T.Cast(T.bfloat16, col[v])
        if token < M:
            for v in T.vectorized(COLS):
                C[token, h0 + c0 + v] = nv[v]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and token < M:
            Q[sp, token] = red[0]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += sq[v]
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if tx % LANES == 0 and token < M:
            S[sp, token, 0] = red[0]
        for i, j in T.Parallel(block_M, MIXES):
            if by * block_M + i < M:
                P[sp, by * block_M + i, 0, j] = C_local[i, j]

    if with_aux:

        @T.prim_func
        def mhc_project_streams_roce(
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            C: T.Tensor((M, H), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
            Aux: T.Tensor((M, H), T.bfloat16),
            counters: T.Tensor((n_counters,), T.int32),
            region_base: T.int64,
            recv_off: T.int32,
            flag_off: T.int32,
            send_off: T.int32,
            ctrl_off: T.int32,
            slot_bytes: T.int32,
            tail_index: T.int32,
            rung_index: T.int32,
            arrival_index: T.int32,
            poller_index: T.int32,
        ):
            m_tiles = T.ceildiv(M, block_M)
            with T.Kernel(splits, m_tiles, threads=threads) as (sp, by):
                _roce_project_body(
                    R,
                    post,
                    comb,
                    pre_in,
                    Fn,
                    R_out,
                    P,
                    S,
                    C,
                    Q,
                    Aux,
                    counters,
                    region_base,
                    recv_off,
                    flag_off,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    tail_index,
                    rung_index,
                    arrival_index,
                    poller_index,
                    sp,
                    by,
                    m_tiles,
                )

        return mhc_project_streams_roce

    @T.prim_func
    def mhc_project_streams_roce(
        R: T.Tensor((M, MULT * H), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_in: T.Tensor((M, MULT), T.float32),
        Fn: T.Tensor((MIXES, K), T.float32),
        R_out: T.Tensor((M, MULT * H), T.bfloat16),
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        C: T.Tensor((M, H), T.bfloat16),
        Q: T.Tensor((splits, M), T.float32),
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        recv_off: T.int32,
        flag_off: T.int32,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        tail_index: T.int32,
        rung_index: T.int32,
        arrival_index: T.int32,
        poller_index: T.int32,
    ):
        m_tiles = T.ceildiv(M, block_M)
        with T.Kernel(splits, m_tiles, threads=threads) as (sp, by):
            _roce_project_body(
                R,
                post,
                comb,
                pre_in,
                Fn,
                R_out,
                P,
                S,
                C,
                Q,
                C,
                counters,
                region_base,
                recv_off,
                flag_off,
                send_off,
                ctrl_off,
                slot_bytes,
                tail_index,
                rung_index,
                arrival_index,
                poller_index,
                sp,
                by,
                m_tiles,
            )

    return mhc_project_streams_roce


@tilelang.jit(pass_configs=_PREFILL_CHUNK_PASS_CONFIGS)
def project_streams_fused_norm_roce(
    hidden_size: int,
    direct_roce_spec: DirectRoceSpec,
    norm_eps: float,
    write_bf16: bool = False,
    skip_wait: bool = False,
    block_M: int = 16,
    block_H: int = BLOCK_H,
):
    """Fused Stage B ``post_pre`` + SparkNet RDMA reduce + ``finalize_norm`` +
    MXFP8 cast for small decode batches (``1 <= M <= block_M``).

    Eliminates standalone ``oneshot_allreduce``, the ``C`` BF16 round-trip, and
    standalone ``mhc_finalize_norm`` in a single 40-CTA cooperative pass while
    matching ``oneshot_allreduce`` + ``project_streams`` + ``finalize_norm``
    bit-for-bit (0-ULP). When ``skip_wait=True`` (ring4), a preceding 1-CTA
    ``roce_wait_only`` kernel waits for peer flags while leaving 47/48 SMs free
    for L2 prefetch and async Sinkhorn, then PDL-triggers this kernel.
    """
    assert hidden_size % block_H == 0
    assert 2 <= direct_roce_spec.world <= MAX_RANK_ORDER_WORLD
    splits = hidden_size // block_H
    K = MULT * hidden_size
    N = 32
    LANES = 8
    COLS = block_H // LANES
    assert COLS == 16
    threads = block_M * LANES
    H = hidden_size
    sf_width = 4 * scale_words(hidden_size)
    g_iters = (splits + LANES - 1) // LANES
    chunks_per_row = block_H // 4
    total_fn_chunks = MIXES * chunks_per_row
    use_fn_pipe = (
        block_M == 16
        and block_H % 4 == 0
        and total_fn_chunks % threads == 0
    )
    fn_chunks_per_thread = total_fn_chunks // threads if use_fn_pipe else 0
    roce_header = render_direct_source(direct_roce_spec)
    combined_header = (
        _MHC_CP_ASYNC_EF_HEADER + "\n" + _MHC_FUSED_NORM_HEADER + "\n" + roce_header
        if use_fn_pipe
        else _MHC_FUSED_NORM_HEADER + "\n" + roce_header
    )
    M, Mq, n_counters = T.dynamic("M, Mq, n_counters")

    @T.macro
    def issue_fn_async(Fn, Fn_stage, k0, stage_idx, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            T.call_extern(
                "handle",
                "tl::dsv41_mhc_cp16_ef",
                T.address_of(Fn_stage[stage_idx, i, j4]),
                T.address_of(Fn[i, k0 + j4]),
            )
        T.ptx_commit_group()

    @T.macro
    def split_fn_stage(Fn_stage, stage_idx, F_shared, F_mid, F_low, tx):
        for c in T.unroll(fn_chunks_per_thread):
            ch = c * threads + tx
            i = ch // chunks_per_row
            j4 = (ch % chunks_per_row) * 4
            for v in T.unroll(4):
                f = Fn_stage[stage_idx, i, j4 + v]
                high = T.reinterpret(
                    T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32
                )
                rest = f - high
                middle = T.reinterpret(
                    T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
                )
                F_shared[i, j4 + v] = high
                F_mid[i, j4 + v] = middle
                F_low[i, j4 + v] = rest - middle

    @T.macro
    def load_split_tf32(Fn, k0, F_shared, F_mid, F_low):
        for i, j in T.Parallel(MIXES, block_H):
            f = Fn[i, k0 + j]
            high = T.reinterpret(T.reinterpret(f, T.uint32) & 0xFFFFE000, T.float32)
            rest = f - high
            middle = T.reinterpret(
                T.reinterpret(rest, T.uint32) & 0xFFFFE000, T.float32
            )
            F_shared[i, j] = high
            F_mid[i, j] = middle
            F_low[i, j] = rest - middle

    @T.macro
    def _fused_roce_body(
        R,
        post,
        comb,
        pre_in,
        Fn,
        weight,
        R_out,
        P,
        S,
        Q,
        y,
        yq,
        ysf,
        ctrl,
        counters,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        tail_index,
        rung_index,
        arrival_index,
        poller_index,
        sp,
    ):
        T.import_source(combined_header)
        pdl.wait()
        h0 = sp * block_H
        A_shared = T.alloc_shared((block_M, block_H), T.float32)
        F_shared = T.alloc_shared((N, block_H), T.float32)
        F_mid = T.alloc_shared((N, block_H), T.float32)
        F_low = T.alloc_shared((N, block_H), T.float32)
        if use_fn_pipe:
            Fn_stage = T.alloc_shared((2, MIXES, block_H), T.float32)
        q_sh = T.alloc_shared((block_M, splits), T.float32)
        rms_sh = T.alloc_shared((block_M,), T.float32)
        s_leader = T.alloc_shared((1,), T.uint32)
        C_local = T.alloc_fragment((block_M, N), T.float32)
        xv = T.alloc_local((COLS,), T.bfloat16)
        rv = T.alloc_local((MULT * COLS,), T.bfloat16)
        nv = T.alloc_local((COLS,), T.bfloat16)
        wv = T.alloc_local((COLS,), T.bfloat16)
        av = T.alloc_local((COLS,), T.float32)
        sq = T.alloc_local((COLS,), T.float32)
        col = T.alloc_local((COLS,), T.float32)
        coef = T.alloc_local((2 * MULT + MULT * MULT,), T.float32)
        red = T.alloc_local((1,), T.float32)
        xq = T.alloc_local((COLS,), T.float8_e4m3fn)
        tx = T.get_thread_binding()
        row = tx // LANES
        lane = tx % LANES
        c0 = lane * COLS
        src = T.min(row, M - 1)
        seq = roce_read_seq(counters)

        # 1. Overlap Fn, coef, R, and norm weight loads behind RDMA flight.
        if use_fn_pipe:
            issue_fn_async(Fn, Fn_stage, h0, 0, tx)
            issue_fn_async(Fn, Fn_stage, H + h0, 1, tx)
            if block_H % 32 == 0:
                lines_per_row = block_H // 32
                total_lines = MIXES * lines_per_row
                if tx < total_lines:
                    pi = tx // lines_per_row
                    pj = (tx % lines_per_row) * 32
                    T.call_extern(
                        "handle",
                        "tl::dsv41_mhc_prefetch_l2",
                        T.address_of(Fn[pi, 2 * H + h0 + pj]),
                    )
                    T.call_extern(
                        "handle",
                        "tl::dsv41_mhc_prefetch_l2",
                        T.address_of(Fn[pi, 3 * H + h0 + pj]),
                    )
        T.clear(C_local)
        for i, j in T.Parallel(N - MIXES, block_H):
            F_shared[MIXES + i, j] = 0.0
            F_mid[MIXES + i, j] = 0.0
            F_low[MIXES + i, j] = 0.0
        for k in T.unroll(MULT):
            coef[k] = pre_in[src, k]
        for k in T.unroll(MULT):
            coef[MULT + k] = post[src, k]
        for k in T.unroll(MULT * MULT):
            coef[2 * MULT + k] = comb[src, k // MULT, k % MULT]
        for m in T.unroll(MULT):
            for v in T.vectorized(COLS):
                rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
        for v in T.vectorized(COLS):
            wv[v] = weight[h0 + c0 + v]
        if use_fn_pipe:
            T.ptx_wait_group(1)
            split_fn_stage(Fn_stage, 0, F_shared, F_mid, F_low, tx)
        else:
            load_split_tf32(Fn, h0, F_shared, F_mid, F_low)

        # 2. Wait for peer RDMA flags (unless 1-CTA roce_wait_only ran first).
        if not skip_wait:
            T.call_extern(
                "roce_wait_peers_anygrid",
                tx,
                T.address_of(s_leader[0]),
                T.address_of(counters[poller_index]),
                T.cast(splits, T.uint32),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(flag_off, T.int64),
                    dtype="handle",
                ),
                seq,
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(ctrl_off, T.int64),
                    dtype="handle",
                ),
                T.address_of(counters[rung_index]),
                T.address_of(counters[arrival_index]),
                T.cast(M * H * 2, T.uint32),
                dtype="handle",
            )
            T.sync_threads()

        # 3. Coalesced 8-lane warp-shuffle rank-order BF16 reduce.
        T.call_extern(
            "roce_reduce_pair_bf16_shfl8",
            T.call_extern(
                "roce_ptr",
                region_base + T.cast(send_off, T.int64),
                dtype="handle",
            ),
            T.call_extern(
                "roce_ptr",
                region_base + T.cast(recv_off, T.int64),
                dtype="handle",
            ),
            T.cast(slot_bytes, T.int64),
            seq,
            T.address_of(xv[0]),
            (T.cast(src, T.int64) * H + T.cast(h0, T.int64)) * 2,
            lane,
            T.if_then_else(row < M, 1, 0),
            dtype="handle",
        )

        for v in T.unroll(COLS):
            sq[v] = 0.0
            col[v] = 0.0

        # 4. Exact post + R_out + collapse + TF32 projection GEMMs.
        for n in T.unroll(MULT):
            if n > 0:
                if use_fn_pipe:
                    if n + 1 < MULT:
                        issue_fn_async(
                            Fn, Fn_stage, (n + 1) * H + h0, (n + 1) & 1, tx
                        )
                        T.ptx_wait_group(1)
                    else:
                        T.ptx_wait_group(0)
                    split_fn_stage(Fn_stage, n & 1, F_shared, F_mid, F_low, tx)
                else:
                    load_split_tf32(Fn, n * H + h0, F_shared, F_mid, F_low)
            for v in T.unroll(COLS):
                av[v] = coef[2 * MULT + n] * T.Cast(T.float32, rv[v])
                av[v] = T.fma(coef[MULT + n], T.Cast(T.float32, xv[v]), av[v])
                for m in T.unroll(1, MULT):
                    av[v] = T.fma(
                        coef[2 * MULT + m * MULT + n],
                        T.Cast(T.float32, rv[m * COLS + v]),
                        av[v],
                    )
                nv[v] = T.Cast(T.bfloat16, av[v])
            if row < M:
                for v in T.vectorized(COLS):
                    R_out[row, n * H + h0 + c0 + v] = nv[v]
            for v in T.unroll(COLS):
                av[v] = T.Cast(T.float32, nv[v])
                sq[v] += av[v] * av[v]
                col[v] += coef[n] * av[v]
            for v4 in T.unroll(COLS // 4):
                for j in T.vectorized(4):
                    A_shared[row, c0 + v4 * 4 + j] = av[v4 * 4 + j]
            T.sync_threads()
            if n == 0 and tx == 0:
                T.call_extern(
                    "roce_tail_anygrid",
                    T.address_of(counters[tail_index]),
                    T.cast(splits, T.uint32),
                    T.address_of(counters[0]),
                    seq,
                    dtype=T.uint32,
                )
            T.gemm(A_shared, F_shared, C_local, transpose_B=True)
            T.gemm(A_shared, F_mid, C_local, transpose_B=True)
            T.gemm(A_shared, F_low, C_local, transpose_B=True)
            T.sync_threads()

        # 5. Store Q, S, P; cooperative grid barrier; inline RMSNorm + MXFP8.
        for v in T.unroll(COLS):
            nv[v] = T.Cast(T.bfloat16, col[v])
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += T.Cast(T.float32, nv[v]) * T.Cast(T.float32, nv[v])
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if lane == 0 and row < M:
            Q[sp, row] = red[0]
        red[0] = 0.0
        for v in T.unroll(COLS):
            red[0] += sq[v]
        red[0] += T.shfl_xor(red[0], 4)
        red[0] += T.shfl_xor(red[0], 2)
        red[0] += T.shfl_xor(red[0], 1)
        if lane == 0 and row < M:
            S[sp, row, 0] = red[0]
        for i, j in T.Parallel(block_M, MIXES):
            if i < M:
                P[sp, i, 0, j] = C_local[i, j]
        T.call_extern(
            "handle",
            "tl_mhc_grid_barrier_seq",
            T.address_of(ctrl[0]),
            T.uint32(splits),
        )
        pdl.trigger()
        for g in T.unroll(g_iters):
            s_i = g * LANES + lane
            if row < M and s_i < splits:
                q_sh[row, s_i] = Q[s_i, row]
        T.sync_threads()
        if lane == 0:
            if row < M:
                t_sum = T.alloc_var(T.float32, init=0.0)
                for s_i in T.unroll(splits):
                    t_sum += q_sh[row, s_i]
                rms_sh[row] = T.rsqrt(t_sum / H + norm_eps)
            else:
                rms_sh[row] = 0.0
        T.sync_threads()
        inv_r = rms_sh[row]
        for v in T.unroll(COLS):
            nv[v] = T.Cast(
                T.bfloat16,
                T.Cast(T.float32, nv[v]) * inv_r * T.Cast(T.float32, wv[v]),
            )
        if write_bf16:
            if row < M:
                for v in T.vectorized(COLS):
                    y[row, h0 + c0 + v] = nv[v]
        ue8m0 = T.alloc_var(
            T.uint8,
            init=T.call_extern(
                T.uint8,
                "vllm_cast_block_mxfp8_16",
                T.address_of(nv[0]),
                T.address_of(xq[0]),
            ),
        )
        if row < M:
            for v in T.vectorized(COLS):
                yq[row, h0 + c0 + v] = xq[v]
            if (lane & 1) == 0:
                ysf[row, (h0 + c0) // 32] = ue8m0

    if write_bf16:

        @T.prim_func
        def mhc_project_streams_fused_norm_roce(
            R: T.Tensor((M, K), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            pre_in: T.Tensor((M, MULT), T.float32),
            Fn: T.Tensor((MIXES, K), T.float32),
            weight: T.Tensor((H,), T.bfloat16),
            R_out: T.Tensor((M, K), T.bfloat16),
            P: T.Tensor((splits, M, 1, MIXES), T.float32),
            S: T.Tensor((splits, M, 1), T.float32),
            Q: T.Tensor((splits, M), T.float32),
            y: T.Tensor((M, H), T.bfloat16),
            yq: T.Tensor((Mq, H), T.float8_e4m3fn),
            ysf: T.Tensor((Mq, sf_width), T.uint8),
            ctrl: T.Tensor((2,), T.uint32),
            counters: T.Tensor((n_counters,), T.int32),
            region_base: T.int64,
            recv_off: T.int32,
            flag_off: T.int32,
            send_off: T.int32,
            ctrl_off: T.int32,
            slot_bytes: T.int32,
            tail_index: T.int32,
            rung_index: T.int32,
            arrival_index: T.int32,
            poller_index: T.int32,
        ):
            with T.Kernel(splits, 1, threads=threads) as (sp, _):
                _fused_roce_body(
                    R,
                    post,
                    comb,
                    pre_in,
                    Fn,
                    weight,
                    R_out,
                    P,
                    S,
                    Q,
                    y,
                    yq,
                    ysf,
                    ctrl,
                    counters,
                    region_base,
                    recv_off,
                    flag_off,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    tail_index,
                    rung_index,
                    arrival_index,
                    poller_index,
                    sp,
                )

        return mhc_project_streams_fused_norm_roce

    @T.prim_func
    def mhc_project_streams_fused_norm_roce(
        R: T.Tensor((M, K), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_in: T.Tensor((M, MULT), T.float32),
        Fn: T.Tensor((MIXES, K), T.float32),
        weight: T.Tensor((H,), T.bfloat16),
        R_out: T.Tensor((M, K), T.bfloat16),
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        Q: T.Tensor((splits, M), T.float32),
        yq: T.Tensor((Mq, H), T.float8_e4m3fn),
        ysf: T.Tensor((Mq, sf_width), T.uint8),
        ctrl: T.Tensor((2,), T.uint32),
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        recv_off: T.int32,
        flag_off: T.int32,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        tail_index: T.int32,
        rung_index: T.int32,
        arrival_index: T.int32,
        poller_index: T.int32,
    ):
        with T.Kernel(splits, 1, threads=threads) as (sp, _):
            _fused_roce_body(
                R,
                post,
                comb,
                pre_in,
                Fn,
                weight,
                R_out,
                P,
                S,
                Q,
                R_out,
                yq,
                ysf,
                ctrl,
                counters,
                region_base,
                recv_off,
                flag_off,
                send_off,
                ctrl_off,
                slot_bytes,
                tail_index,
                rung_index,
                arrival_index,
                poller_index,
                sp,
            )

    return mhc_project_streams_fused_norm_roce


@T.macro
def _sinkhorn_warp(
    P,
    S,
    s_val,
    b_val,
    post,
    comb,
    pre_out,
    pid,
    tx,
    splits: int,
    rms_group_size: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_repeat: int,
    post_mult: float,
):
    """Warp-0 partial reduction of P/S followed by exact Sinkhorn iterations."""
    rms_l = T.alloc_local((1,), T.float32)
    p_acc = T.alloc_local((1,), T.float32)
    cm_l = T.alloc_local((1,), T.float32)
    rmax_l = T.alloc_local((1,), T.float32)
    rsum_l = T.alloc_local((1,), T.float32)
    csum_l = T.alloc_local((1,), T.float32)
    s_buf = T.alloc_local((splits,), T.float32)
    p_buf = T.alloc_local((splits,), T.float32)

    rms_l[0] = 0.0
    p_acc[0] = 0.0
    cm_l[0] = 0.0
    for i_split in T.unroll(splits):
        s_buf[i_split] = S[i_split, pid, 0]
        if tx < 24:
            mix_idx = T.if_then_else(tx < 16, tx + 2 * MULT, tx - 16)
            p_buf[i_split] = P[i_split, pid, 0, mix_idx]
    for i_split in T.unroll(splits):
        rms_l[0] += s_buf[i_split]
        if tx < 24:
            p_acc[0] += p_buf[i_split]
    rms_l[0] = T.rsqrt(rms_l[0] / rms_group_size + rms_eps)

    if tx < 16:
        cm_l[0] = p_acc[0] * rms_l[0] * s_val[0] + b_val[0]
    elif tx < 20:
        pre_out[pid, tx - 16] = (
            T.sigmoid(p_acc[0] * rms_l[0] * s_val[0] + b_val[0]) + hc_eps
        )
    elif tx < 24:
        post[pid, tx - 20] = (
            T.sigmoid(p_acc[0] * rms_l[0] * s_val[0] + b_val[0]) * post_mult
        )

    rmax_l[0] = cm_l[0]
    rmax_l[0] = T.max(rmax_l[0], T.shfl_xor(rmax_l[0], 2))
    rmax_l[0] = T.max(rmax_l[0], T.shfl_xor(rmax_l[0], 1))
    cm_l[0] = T.exp(cm_l[0] - rmax_l[0])
    rsum_l[0] = cm_l[0]
    rsum_l[0] += T.shfl_xor(rsum_l[0], 2)
    rsum_l[0] += T.shfl_xor(rsum_l[0], 1)
    cm_l[0] = cm_l[0] / rsum_l[0] + hc_eps
    csum_l[0] = cm_l[0]
    csum_l[0] += T.shfl_xor(csum_l[0], 8)
    csum_l[0] += T.shfl_xor(csum_l[0], 4)
    cm_l[0] = cm_l[0] / (csum_l[0] + hc_eps)
    for _ in T.unroll(sinkhorn_repeat - 1):
        rsum_l[0] = cm_l[0]
        rsum_l[0] += T.shfl_xor(rsum_l[0], 2)
        rsum_l[0] += T.shfl_xor(rsum_l[0], 1)
        cm_l[0] = cm_l[0] / (rsum_l[0] + hc_eps)
        csum_l[0] = cm_l[0]
        csum_l[0] += T.shfl_xor(csum_l[0], 8)
        csum_l[0] += T.shfl_xor(csum_l[0], 4)
        cm_l[0] = cm_l[0] / (csum_l[0] + hc_eps)
    if tx < 16:
        comb[pid, tx // MULT, tx % MULT] = cm_l[0]


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def finalize(
    hidden_size: int,
    rms_group_size: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    post_mult: float = 2.0,
    block_H: int = BLOCK_H,
    threads: int = 128,
):
    """One token per CTA: warp 0 turns the projection partials into the new
    pre-mix, the post-mix and the Sinkhorn combination (DeepSeek's reference
    arithmetic); the other warps RMS-normalize the collapse into ``y``
    and write its MXFP8 cast for the sublayer's projections, ``per_token_cast``'s
    bytes: E4M3 ``yq`` and a UE8M0 byte per 32 columns in ``ysf``.

    A worker holds eight adjacent columns of ``y``, so four adjacent lanes hold a
    32-column block; two lane shuffles give them the block's amax. ``yq`` and ``ysf``
    may have more rows than ``y`` (the projections' whole decode tiles); those rows
    are not written."""
    assert hidden_size % VEC == 0
    splits = hidden_size // block_H
    chunks = hidden_size // VEC
    workers = threads - 32
    steps = (chunks + workers - 1) // workers
    # Every warp's lanes take part in a step or none do, so the shuffles of a step's
    # blocks are warp-uniform; a block's four lanes sit in one warp.
    assert chunks % 32 == 0 and workers % 32 == 0
    sf_width = 4 * scale_words(hidden_size)
    M, Mq = T.dynamic("M, Mq")

    @T.prim_func
    def mhc_finalize(
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        C: T.Tensor((M, hidden_size), T.bfloat16),
        Q: T.Tensor((splits, M), T.float32),
        scale: T.Tensor((3,), T.float32),
        base: T.Tensor((MIXES,), T.float32),
        weight: T.Tensor((hidden_size,), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_out: T.Tensor((M, MULT), T.float32),
        y: T.Tensor((M, hidden_size), T.bfloat16),
        yq: T.Tensor((Mq, hidden_size), T.float8_e4m3fn),
        ysf: T.Tensor((Mq, sf_width), T.uint8),
    ):
        with T.Kernel(M, threads=threads) as pid:
            tx = T.get_thread_binding()
            xv = T.alloc_local((VEC,), T.bfloat16)
            wv = T.alloc_local((steps * VEC,), T.bfloat16)
            xq = T.alloc_local((VEC,), T.float8_e4m3fn)
            total = T.alloc_local((1,), T.float32)
            s_val = T.alloc_local((1,), T.float32)
            b_val = T.alloc_local((1,), T.float32)
            q_buf = T.alloc_local((splits,), T.float32)

            if tx < 24:
                mix_idx = T.if_then_else(tx < 16, tx + 2 * MULT, tx - 16)
                scale_idx = T.if_then_else(tx < 16, 2, (tx - 16) // MULT)
                s_val[0] = scale[scale_idx]
                b_val[0] = base[mix_idx]
            elif tx >= 32:
                worker = tx - 32
                for step in T.unroll(steps):
                    chunk = step * workers + worker
                    if chunk < chunks:
                        for v in T.vectorized(VEC):
                            wv[step * VEC + v] = weight[chunk * VEC + v]

            pdl.chain()

            if tx < 32:
                _sinkhorn_warp(
                    P, S, s_val, b_val, post, comb, pre_out, pid, tx,
                    splits, rms_group_size, rms_eps, hc_eps, sinkhorn_repeat, post_mult,
                )
            else:
                # Reduce Q first so C elements stream in one step without holding yv[steps*VEC].
                worker = tx - 32
                for i_split in T.unroll(splits):
                    q_buf[i_split] = Q[i_split, pid]
                total[0] = 0.0
                for i_split in T.unroll(splits):
                    total[0] += q_buf[i_split]
                total[0] = T.rsqrt(total[0] / hidden_size + norm_eps)
                for step in T.unroll(steps):
                    chunk = step * workers + worker
                    if chunk < chunks:
                        for v in T.vectorized(VEC):
                            xv[v] = C[pid, chunk * VEC + v]
                        for v in T.unroll(VEC):
                            xv[v] = T.Cast(
                                T.bfloat16,
                                T.Cast(T.float32, xv[v])
                                * total[0]
                                * T.Cast(T.float32, wv[step * VEC + v]),
                            )
                        for v in T.vectorized(VEC):
                            y[pid, chunk * VEC + v] = xv[v]
                        cast_block_mxfp8(
                            xv, xq, VEC, yq, ysf, pid, chunk * VEC
                        )

    return mhc_finalize


def _norm_ctas(hidden_size: int) -> int:
    """Number of CTAs per token for ``finalize_norm`` (5 covers 5120 in 1 step/thread)."""
    chunks = hidden_size // VEC
    return 5 if chunks % 5 == 0 and (chunks // 5) % 4 == 0 else 1


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def finalize_norm(
    hidden_size: int,
    norm_eps: float,
    block_H: int = BLOCK_H,
    k_ctas: int = 5,
    threads: int = 128,
    write_bf16: bool = True,
):
    """Critical-path RMSNorm + MXFP8 cast of ``C`` using ``Q`` partials only.

    Keeping ``pdl.chain()`` strictly first avoids any early parameter load while
    splitting ``C`` across ``k_ctas`` parallel CTAs per token (1 step/thread at
    hidden_size=5120). With ``write_bf16=False``, omits the BF16 ``y`` store
    when downstream consumers read only MXFP8 ``(yq, ysf)``."""
    assert hidden_size % VEC == 0
    splits = hidden_size // block_H
    chunks = hidden_size // VEC
    assert chunks % k_ctas == 0
    chunks_per_cta = chunks // k_ctas
    assert chunks_per_cta % 32 == 0 or (chunks_per_cta % 4 == 0 and threads % 4 == 0)
    steps = (chunks_per_cta + threads - 1) // threads
    sf_width = 4 * scale_words(hidden_size)
    q_loads = (splits + threads - 1) // threads
    M, Mq = T.dynamic("M, Mq")

    if write_bf16:

        @T.prim_func
        def mhc_finalize_norm(
            C: T.Tensor((M, hidden_size), T.bfloat16),
            Q: T.Tensor((splits, M), T.float32),
            weight: T.Tensor((hidden_size,), T.bfloat16),
            y: T.Tensor((M, hidden_size), T.bfloat16),
            yq: T.Tensor((Mq, hidden_size), T.float8_e4m3fn),
            ysf: T.Tensor((Mq, sf_width), T.uint8),
        ):
            with T.Kernel(M, k_ctas, threads=threads) as (pid, k_bx):
                pdl.chain()
                tx = T.get_thread_binding()
                chunk_base = k_bx * chunks_per_cta
                xv = T.alloc_local((steps * VEC,), T.bfloat16)
                wv = T.alloc_local((steps * VEC,), T.bfloat16)
                xq = T.alloc_local((VEC,), T.float8_e4m3fn)
                total = T.alloc_local((1,), T.float32)
                q_sh = T.alloc_shared((splits,), T.float32)
                rms_sh = T.alloc_shared((1,), T.float32)

                for step in T.unroll(steps):
                    c_rel = step * threads + tx
                    if c_rel < chunks_per_cta:
                        chunk = chunk_base + c_rel
                        for v in T.vectorized(VEC):
                            wv[step * VEC + v] = weight[chunk * VEC + v]
                        for v in T.vectorized(VEC):
                            xv[step * VEC + v] = C[pid, chunk * VEC + v]
                for g in T.unroll(q_loads):
                    sp = g * threads + tx
                    if sp < splits:
                        q_sh[sp] = Q[sp, pid]
                T.sync_threads()
                if tx == 0:
                    t_sum = T.alloc_var(T.float32, init=0.0)
                    for i_split in T.unroll(splits):
                        t_sum += q_sh[i_split]
                    rms_sh[0] = T.rsqrt(t_sum / hidden_size + norm_eps)
                T.sync_threads()
                total[0] = rms_sh[0]
                for step in T.unroll(steps):
                    c_rel = step * threads + tx
                    if c_rel < chunks_per_cta:
                        chunk = chunk_base + c_rel
                        for v in T.unroll(VEC):
                            xv[step * VEC + v] = T.Cast(
                                T.bfloat16,
                                T.Cast(T.float32, xv[step * VEC + v])
                                * total[0]
                                * T.Cast(T.float32, wv[step * VEC + v]),
                            )
                        for v in T.vectorized(VEC):
                            y[pid, chunk * VEC + v] = xv[step * VEC + v]
                        cast_block_mxfp8(
                            xv[step * VEC : (step + 1) * VEC] if steps > 1 else xv,
                            xq,
                            VEC,
                            yq,
                            ysf,
                            pid,
                            chunk * VEC,
                        )

        return mhc_finalize_norm

    @T.prim_func
    def mhc_finalize_norm(
        C: T.Tensor((M, hidden_size), T.bfloat16),
        Q: T.Tensor((splits, M), T.float32),
        weight: T.Tensor((hidden_size,), T.bfloat16),
        yq: T.Tensor((Mq, hidden_size), T.float8_e4m3fn),
        ysf: T.Tensor((Mq, sf_width), T.uint8),
    ):
        with T.Kernel(M, k_ctas, threads=threads) as (pid, k_bx):
            pdl.chain()
            tx = T.get_thread_binding()
            chunk_base = k_bx * chunks_per_cta
            xv = T.alloc_local((steps * VEC,), T.bfloat16)
            wv = T.alloc_local((steps * VEC,), T.bfloat16)
            xq = T.alloc_local((VEC,), T.float8_e4m3fn)
            total = T.alloc_local((1,), T.float32)
            q_sh = T.alloc_shared((splits,), T.float32)
            rms_sh = T.alloc_shared((1,), T.float32)

            for step in T.unroll(steps):
                c_rel = step * threads + tx
                if c_rel < chunks_per_cta:
                    chunk = chunk_base + c_rel
                    for v in T.vectorized(VEC):
                        wv[step * VEC + v] = weight[chunk * VEC + v]
                    for v in T.vectorized(VEC):
                        xv[step * VEC + v] = C[pid, chunk * VEC + v]
            for g in T.unroll(q_loads):
                sp = g * threads + tx
                if sp < splits:
                    q_sh[sp] = Q[sp, pid]
            T.sync_threads()
            if tx == 0:
                t_sum = T.alloc_var(T.float32, init=0.0)
                for i_split in T.unroll(splits):
                    t_sum += q_sh[i_split]
                rms_sh[0] = T.rsqrt(t_sum / hidden_size + norm_eps)
            T.sync_threads()
            total[0] = rms_sh[0]
            for step in T.unroll(steps):
                c_rel = step * threads + tx
                if c_rel < chunks_per_cta:
                    chunk = chunk_base + c_rel
                    for v in T.unroll(VEC):
                        xv[step * VEC + v] = T.Cast(
                            T.bfloat16,
                            T.Cast(T.float32, xv[step * VEC + v])
                            * total[0]
                            * T.Cast(T.float32, wv[step * VEC + v]),
                        )
                    cast_block_mxfp8(
                        xv[step * VEC : (step + 1) * VEC] if steps > 1 else xv,
                        xq,
                        VEC,
                        yq,
                        ysf,
                        pid,
                        chunk * VEC,
                    )

    return mhc_finalize_norm


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def finalize_sinkhorn(
    hidden_size: int,
    rms_group_size: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_repeat: int,
    post_mult: float = 2.0,
    block_H: int = BLOCK_H,
):
    """Off-critical-path Sinkhorn + mix-split kernel for ``post, comb, pre_out``."""
    splits = hidden_size // block_H
    M = T.dynamic("M")

    @T.prim_func
    def mhc_finalize_sinkhorn(
        P: T.Tensor((splits, M, 1, MIXES), T.float32),
        S: T.Tensor((splits, M, 1), T.float32),
        scale: T.Tensor((3,), T.float32),
        base: T.Tensor((MIXES,), T.float32),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        pre_out: T.Tensor((M, MULT), T.float32),
    ):
        with T.Kernel(M, threads=32) as pid:
            pdl.chain()
            tx = T.get_thread_binding()
            s_val = T.alloc_local((1,), T.float32)
            b_val = T.alloc_local((1,), T.float32)
            if tx < 24:
                mix_idx = T.if_then_else(tx < 16, tx + 2 * MULT, tx - 16)
                scale_idx = T.if_then_else(tx < 16, 2, (tx - 16) // MULT)
                s_val[0] = scale[scale_idx]
                b_val[0] = base[mix_idx]
            _sinkhorn_warp(
                P, S, s_val, b_val, post, comb, pre_out, pid, tx,
                splits, rms_group_size, rms_eps, hc_eps, sinkhorn_repeat, post_mult,
            )

    return mhc_finalize_sinkhorn


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def post_streams(hidden_size: int, threads: int = 128, world: int = 1):
    """A sublayer's output ``x`` folded into the streams, DeepSeek's reference mHC
    post to the bit: ``out[n] = bf16(post[n] * x + sum_m comb[m, n] * residual[m])``.

    Per element, as the compiled reference computes it: the first stream's
    product ``comb[0, n] * residual[0]`` rounded to FP32, ``post[n] * x`` added to
    it by a fused multiply-add, then streams 1 to 3 likewise, in order, and one
    rounding to BF16. That is how nvcc contracts the reference expression
    ``post * x + comb[0] * residual[0] + ...``: of the first addition's two
    products it fuses the left one, so the first stream's product is the one
    rounded (PTX ``mul.f32``, then four ``fma.rn.f32``). Here the ``T.fma`` calls
    fix that sequence: the rounded product's only use is an FMA's addend, which
    nothing can contract. The fused ``post_pre`` entry computes the same sequence.

    Each thread owns eight contiguous columns of one token: it loads them from
    ``x`` and every stream (16-byte loads) and its token's mixes before any
    arithmetic, so a token costs one memory round trip. The grid is flat, a
    token's column blocks adjacent, so any token count launches. No element reads
    another, so a token's result does not depend on the batch.
    """
    assert hidden_size % (threads * VEC) == 0
    assert world >= 1
    blocks = hidden_size // (threads * VEC)
    M = T.dynamic("M")

    if world == 1:

        @T.prim_func
        def mhc_post(
            x: T.Tensor((M, hidden_size), T.bfloat16),
            residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            out: T.Tensor((M, MULT, hidden_size), T.bfloat16),
        ):
            with T.Kernel(M * blocks, threads=threads) as pid:
                pdl.chain()
                token = pid // blocks
                col = (pid % blocks * threads + T.get_thread_binding()) * VEC
                xv = T.alloc_local((VEC,), T.bfloat16)
                rv = T.alloc_local((MULT * VEC,), T.bfloat16)
                ov = T.alloc_local((MULT * VEC,), T.bfloat16)
                pm = T.alloc_local((MULT,), T.float32)
                cm = T.alloc_local((MULT * MULT,), T.float32)
                acc = T.alloc_var(T.float32)
                for n in T.vectorized(MULT):
                    pm[n] = post[token, n]
                for m in T.unroll(MULT):
                    for n in T.vectorized(MULT):
                        cm[m * MULT + n] = comb[token, m, n]
                for m in T.unroll(MULT):
                    for v in T.vectorized(VEC):
                        rv[m * VEC + v] = residual[token, m, col + v]
                for v in T.vectorized(VEC):
                    xv[v] = x[token, col + v]
                for n in T.unroll(MULT):
                    for v in T.unroll(VEC):
                        acc = cm[n] * T.Cast(T.float32, rv[v])
                        acc = T.fma(pm[n], T.Cast(T.float32, xv[v]), acc)
                        for m in T.unroll(1, MULT):
                            acc = T.fma(
                                cm[m * MULT + n],
                                T.Cast(T.float32, rv[m * VEC + v]),
                                acc,
                            )
                        ov[n * VEC + v] = T.Cast(T.bfloat16, acc)
                for n in T.unroll(MULT):
                    for v in T.vectorized(VEC):
                        out[token, n, col + v] = ov[n * VEC + v]

        return mhc_post

    x_stride0 = T.dynamic("x_stride0")

    @T.prim_func
    def mhc_post(
        X: T.StridedTensor((world, M, hidden_size), (x_stride0, hidden_size, 1), T.bfloat16),
        residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        out: T.Tensor((M, MULT, hidden_size), T.bfloat16),
    ):
        with T.Kernel(M * blocks, threads=threads) as pid:
            pdl.chain()
            token = pid // blocks
            col = (pid % blocks * threads + T.get_thread_binding()) * VEC
            xv = T.alloc_local((VEC,), T.bfloat16)
            xp = T.alloc_local((world * VEC,), T.bfloat16)
            av = T.alloc_local((VEC,), T.float32)
            rv = T.alloc_local((MULT * VEC,), T.bfloat16)
            ov = T.alloc_local((MULT * VEC,), T.bfloat16)
            pm = T.alloc_local((MULT,), T.float32)
            cm = T.alloc_local((MULT * MULT,), T.float32)
            acc = T.alloc_var(T.float32)
            for n in T.vectorized(MULT):
                pm[n] = post[token, n]
            for m in T.unroll(MULT):
                for n in T.vectorized(MULT):
                    cm[m * MULT + n] = comb[token, m, n]
            for m in T.unroll(MULT):
                for v in T.vectorized(VEC):
                    rv[m * VEC + v] = residual[token, m, col + v]
            for r in T.unroll(world):
                for v in T.vectorized(VEC):
                    xp[r * VEC + v] = X[r, token, col + v]
            for r in T.unroll(world):
                for v in T.unroll(VEC):
                    if r == 0:
                        av[v] = T.Cast(T.float32, xp[v])
                    else:
                        av[v] = av[v] + T.Cast(T.float32, xp[r * VEC + v])
            for v in T.unroll(VEC):
                xv[v] = T.Cast(T.bfloat16, av[v])
            for n in T.unroll(MULT):
                for v in T.unroll(VEC):
                    acc = cm[n] * T.Cast(T.float32, rv[v])
                    acc = T.fma(pm[n], T.Cast(T.float32, xv[v]), acc)
                    for m in T.unroll(1, MULT):
                        acc = T.fma(
                            cm[m * MULT + n], T.Cast(T.float32, rv[m * VEC + v]), acc
                        )
                    ov[n * VEC + v] = T.Cast(T.bfloat16, acc)
            for n in T.unroll(MULT):
                for v in T.vectorized(VEC):
                    out[token, n, col + v] = ov[n * VEC + v]

    return mhc_post


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def post_collapse_streams(hidden_size: int, threads: int = 128, world: int = 1):
    """The standalone ``post`` followed by the stream ``collapse`` in one launch:
    each stream is updated and rounded to BF16 with ``post_streams``' exact FMA
    sequence, then collapsed with ``mix`` and rounded to BF16 with
    ``collapse_streams``' exact FMA sequence, without allocating, writing or reading
    the ``[M, MULT, hidden_size]`` intermediate stream tensor."""
    assert hidden_size % (threads * VEC) == 0
    assert world >= 1
    blocks = hidden_size // (threads * VEC)
    M = T.dynamic("M")

    if world == 1:

        @T.prim_func
        def mhc_post_collapse(
            x: T.Tensor((M, hidden_size), T.bfloat16),
            residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            mix: T.Tensor((M, MULT), T.float32),
            out: T.Tensor((M, hidden_size), T.bfloat16),
        ):
            with T.Kernel(M * blocks, threads=threads) as pid:
                pdl.chain()
                token = pid // blocks
                col = (pid % blocks * threads + T.get_thread_binding()) * VEC
                xv = T.alloc_local((VEC,), T.bfloat16)
                rv = T.alloc_local((MULT * VEC,), T.bfloat16)
                sv = T.alloc_local((MULT * VEC,), T.bfloat16)
                ov = T.alloc_local((VEC,), T.bfloat16)
                pm = T.alloc_local((MULT,), T.float32)
                cm = T.alloc_local((MULT * MULT,), T.float32)
                mv = T.alloc_local((MULT,), T.float32)
                acc = T.alloc_var(T.float32)
                for n in T.vectorized(MULT):
                    pm[n] = post[token, n]
                for m in T.unroll(MULT):
                    for n in T.vectorized(MULT):
                        cm[m * MULT + n] = comb[token, m, n]
                for m in T.vectorized(MULT):
                    mv[m] = mix[token, m]
                for v in T.vectorized(VEC):
                    xv[v] = x[token, col + v]
                for m in T.unroll(MULT):
                    for v in T.vectorized(VEC):
                        rv[m * VEC + v] = residual[token, m, col + v]
                for n in T.unroll(MULT):
                    for v in T.unroll(VEC):
                        acc = cm[n] * T.Cast(T.float32, rv[v])
                        acc = T.fma(pm[n], T.Cast(T.float32, xv[v]), acc)
                        for m in T.unroll(1, MULT):
                            acc = T.fma(
                                cm[m * MULT + n],
                                T.Cast(T.float32, rv[m * VEC + v]),
                                acc,
                            )
                        sv[n * VEC + v] = T.Cast(T.bfloat16, acc)
                for v in T.unroll(VEC):
                    acc = T.float32(0)
                    for m in T.unroll(MULT):
                        acc = T.fma(mv[m], T.Cast(T.float32, sv[m * VEC + v]), acc)
                    ov[v] = T.Cast(T.bfloat16, acc)
                for v in T.vectorized(VEC):
                    out[token, col + v] = ov[v]

        return mhc_post_collapse

    @T.prim_func
    def mhc_post_collapse(
        X: T.Tensor((world, M, hidden_size), T.bfloat16),
        residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        mix: T.Tensor((M, MULT), T.float32),
        out: T.Tensor((M, hidden_size), T.bfloat16),
    ):
        with T.Kernel(M * blocks, threads=threads) as pid:
            pdl.chain()
            token = pid // blocks
            col = (pid % blocks * threads + T.get_thread_binding()) * VEC
            xv = T.alloc_local((VEC,), T.bfloat16)
            xp = T.alloc_local((world * VEC,), T.bfloat16)
            av = T.alloc_local((VEC,), T.float32)
            rv = T.alloc_local((MULT * VEC,), T.bfloat16)
            sv = T.alloc_local((MULT * VEC,), T.bfloat16)
            ov = T.alloc_local((VEC,), T.bfloat16)
            pm = T.alloc_local((MULT,), T.float32)
            cm = T.alloc_local((MULT * MULT,), T.float32)
            mv = T.alloc_local((MULT,), T.float32)
            acc = T.alloc_var(T.float32)
            for n in T.vectorized(MULT):
                pm[n] = post[token, n]
            for m in T.unroll(MULT):
                for n in T.vectorized(MULT):
                    cm[m * MULT + n] = comb[token, m, n]
            for m in T.vectorized(MULT):
                mv[m] = mix[token, m]
            for m in T.unroll(MULT):
                for v in T.vectorized(VEC):
                    rv[m * VEC + v] = residual[token, m, col + v]
            for r in T.unroll(world):
                for v in T.vectorized(VEC):
                    xp[r * VEC + v] = X[r, token, col + v]
            for r in T.unroll(world):
                for v in T.unroll(VEC):
                    if r == 0:
                        av[v] = T.Cast(T.float32, xp[v])
                    else:
                        av[v] = av[v] + T.Cast(T.float32, xp[r * VEC + v])
            for v in T.unroll(VEC):
                xv[v] = T.Cast(T.bfloat16, av[v])
            for n in T.unroll(MULT):
                for v in T.unroll(VEC):
                    acc = cm[n] * T.Cast(T.float32, rv[v])
                    acc = T.fma(pm[n], T.Cast(T.float32, xv[v]), acc)
                    for m in T.unroll(1, MULT):
                        acc = T.fma(
                            cm[m * MULT + n], T.Cast(T.float32, rv[m * VEC + v]), acc
                        )
                    sv[n * VEC + v] = T.Cast(T.bfloat16, acc)
            for v in T.unroll(VEC):
                acc = T.float32(0)
                for m in T.unroll(MULT):
                    acc = T.fma(mv[m], T.Cast(T.float32, sv[m * VEC + v]), acc)
                ov[v] = T.Cast(T.bfloat16, acc)
            for v in T.vectorized(VEC):
                out[token, col + v] = ov[v]

    return mhc_post_collapse


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def post_collapse_norm_streams(
    hidden_size: int,
    eps: float,
    threads: int = 128,
    world: int = 1,
    column: int = -1,
):
    """The final decoder layer's ``post``, stream ``collapse`` (with optional sink
    detector ``column`` extraction), and output ``RMSNorm`` in one 1-CTA-per-token
    launch, matching ``norm(post_collapse(...))`` and ``collapse(..., column=column)``
    to the bit without materializing the ``[M, MULT, hidden_size]`` stream buffer or
    the pre-norm ``[M, hidden_size]`` collapse tensor."""
    assert hidden_size % (threads * VEC) == 0
    assert threads == 128 and world >= 1 and column < hidden_size
    steps = hidden_size // (threads * VEC)
    warps = threads // 32
    column_vi = (column // VEC) // threads if column >= 0 else -1
    column_thread = (column // VEC) % threads if column >= 0 else -1
    column_element = column % VEC if column >= 0 else 0
    M = T.dynamic("M")

    @T.macro
    def _post_collapse_norm_row(
        X, residual, post, comb, mix, weight, out, columns, token
    ):
        pdl.chain()
        tx = T.get_thread_binding()
        xv = T.alloc_local((VEC,), T.bfloat16)
        xp = T.alloc_local((world * VEC,), T.bfloat16)
        av = T.alloc_local((VEC,), T.float32)
        rv = T.alloc_local((MULT * VEC,), T.bfloat16)
        sv = T.alloc_local((MULT * VEC,), T.bfloat16)
        cv = T.alloc_local((steps * VEC,), T.bfloat16)
        wv = T.alloc_local((steps * VEC,), T.bfloat16)
        ov = T.alloc_local((VEC,), T.bfloat16)
        pm = T.alloc_local((MULT,), T.float32)
        cm = T.alloc_local((MULT * MULT,), T.float32)
        mv = T.alloc_local((MULT,), T.float32)
        sum_local = T.alloc_local((2,), T.float32)
        sum_val = T.alloc_local((1,), T.float32)
        rstd = T.alloc_local((1,), T.float32)
        sum_shared = T.alloc_shared((warps,), T.float32)
        acc = T.alloc_var(T.float32)

        for n in T.vectorized(MULT):
            pm[n] = post[token, n]
        for m in T.unroll(MULT):
            for n in T.vectorized(MULT):
                cm[m * MULT + n] = comb[token, m, n]
        for m in T.vectorized(MULT):
            mv[m] = mix[token, m]
        for vi in T.unroll(steps):
            col = (vi * threads + tx) * VEC
            for v in T.vectorized(VEC):
                wv[vi * VEC + v] = weight[col + v]

        sum_local[0] = T.float32(0)
        sum_local[1] = T.float32(0)
        for vi in T.unroll(steps):
            col = (vi * threads + tx) * VEC
            for m in T.unroll(MULT):
                for v in T.vectorized(VEC):
                    rv[m * VEC + v] = residual[token, m, col + v]
            if world == 1:
                for v in T.vectorized(VEC):
                    xv[v] = X[0, token, col + v]
            else:
                for r in T.unroll(world):
                    for v in T.vectorized(VEC):
                        xp[r * VEC + v] = X[r, token, col + v]
                for r in T.unroll(world):
                    for v in T.unroll(VEC):
                        if r == 0:
                            av[v] = T.Cast(T.float32, xp[v])
                        else:
                            av[v] = av[v] + T.Cast(T.float32, xp[r * VEC + v])
                for v in T.unroll(VEC):
                    xv[v] = T.Cast(T.bfloat16, av[v])
            for n in T.unroll(MULT):
                for v in T.unroll(VEC):
                    acc = cm[n] * T.Cast(T.float32, rv[v])
                    acc = T.fma(pm[n], T.Cast(T.float32, xv[v]), acc)
                    for m in T.unroll(1, MULT):
                        acc = T.fma(
                            cm[m * MULT + n], T.Cast(T.float32, rv[m * VEC + v]), acc
                        )
                    sv[n * VEC + v] = T.Cast(T.bfloat16, acc)
            if column >= 0:
                if (vi == column_vi) & (tx == column_thread):
                    for m in T.unroll(MULT):
                        columns[token, m] = T.Cast(
                            T.float32, sv[m * VEC + column_element]
                        )
            for v in T.unroll(VEC):
                acc = T.float32(0)
                for m in T.unroll(MULT):
                    acc = T.fma(mv[m], T.Cast(T.float32, sv[m * VEC + v]), acc)
                cv[vi * VEC + v] = T.Cast(T.bfloat16, acc)
            for v in T.unroll(VEC):
                sum_local[v % 2] += T.Cast(
                    T.float32, cv[vi * VEC + v]
                ) * T.Cast(T.float32, cv[vi * VEC + v])

        sum_val[0] = sum_local[0] + sum_local[1]
        sum_val[0] += T.shfl_xor(sum_val[0], 16)
        sum_val[0] += T.shfl_xor(sum_val[0], 8)
        sum_val[0] += T.shfl_xor(sum_val[0], 4)
        sum_val[0] += T.shfl_xor(sum_val[0], 2)
        sum_val[0] += T.shfl_xor(sum_val[0], 1)
        if tx % 32 == 0:
            sum_shared[tx // 32] = sum_val[0]
        T.sync_threads()
        rstd[0] = T.rsqrt(
            (((sum_shared[0] + sum_shared[1]) + sum_shared[2]) + sum_shared[3])
            / hidden_size
            + eps
        )
        for vi in T.unroll(steps):
            col = (vi * threads + tx) * VEC
            for v in T.unroll(VEC):
                ov[v] = T.Cast(
                    T.bfloat16,
                    T.Cast(T.float32, cv[vi * VEC + v])
                    * rstd[0]
                    * T.Cast(T.float32, wv[vi * VEC + v]),
                )
            for v in T.vectorized(VEC):
                out[token, col + v] = ov[v]

    if column < 0:

        @T.prim_func
        def mhc_post_collapse_norm(
            X: T.Tensor((world, M, hidden_size), T.bfloat16),
            residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            mix: T.Tensor((M, MULT), T.float32),
            weight: T.Tensor((hidden_size,), T.bfloat16),
            out: T.Tensor((M, hidden_size), T.bfloat16),
        ):
            with T.Kernel(M, threads=threads) as pid:
                _post_collapse_norm_row(
                    X, residual, post, comb, mix, weight, out, post, pid
                )

        return mhc_post_collapse_norm

    @T.prim_func
    def mhc_post_collapse_norm(
        X: T.Tensor((world, M, hidden_size), T.bfloat16),
        residual: T.Tensor((M, MULT, hidden_size), T.bfloat16),
        post: T.Tensor((M, MULT), T.float32),
        comb: T.Tensor((M, MULT, MULT), T.float32),
        mix: T.Tensor((M, MULT), T.float32),
        weight: T.Tensor((hidden_size,), T.bfloat16),
        out: T.Tensor((M, hidden_size), T.bfloat16),
        columns: T.Tensor((M, MULT), T.float32),
    ):
        with T.Kernel(M, threads=threads) as pid:
            _post_collapse_norm_row(
                X, residual, post, comb, mix, weight, out, columns, pid
            )

    return mhc_post_collapse_norm


# Shared memory each collapse block holds without using it, which caps residency at
# four blocks an SM. On GB10 the long-prefill collapse reads the four streams faster
# with fewer blocks resident; decode is not limited by residency (round 4a of the
# TileLang completion experiment).
_COLLAPSE_RESERVE = 24 * 1024


@T.macro
def _collapse_rows(state, mix, out, sv, token, col, tx, reserve):
    """One thread's ``VEC`` columns of a token: the streams' weighted sum, as
    ``collapse_streams`` describes it. Leaves the streams' values in ``sv``."""
    ov = T.alloc_local((VEC,), T.bfloat16)
    mv = T.alloc_local((MULT,), T.float32)
    acc = T.alloc_var(T.float32)
    if tx == 0:
        reserve[0] = T.float32(0)
    for m in T.vectorized(MULT):
        mv[m] = mix[token, m]
    for m in T.unroll(MULT):
        for v in T.vectorized(VEC):
            sv[m * VEC + v] = state[token, m, col + v]
    for v in T.unroll(VEC):
        acc = T.float32(0)
        for m in T.unroll(MULT):
            acc = T.fma(mv[m], T.Cast(T.float32, sv[m * VEC + v]), acc)
        ov[v] = T.Cast(T.bfloat16, acc)
    for v in T.vectorized(VEC):
        out[token, col + v] = ov[v]


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def collapse_streams(hidden_size: int, threads: int = 128, column: int = -1):
    """The streams' weighted sum, DeepSeek's reference mHC collapse to the bit:
    ``out = bf16(sum_m mix[m] * state[m])``.

    Per element, as the compiled reference computes it: from a positive
    zero, each stream's term added by one fused multiply-add, streams in order,
    and one rounding to BF16. Starting from zero rather than the first product
    matters only in sign: four negative-zero products sum to positive zero, as
    the reference's do. The thread mapping is ``post_streams``'; each block holds
    ``_COLLAPSE_RESERVE`` bytes of shared memory.

    With ``column`` (the sink detector's), the thread that reads it also writes
    each stream's value there, as FP32, to ``columns`` ([tokens, MULT]): the
    forward's last collapse hands the detector its column in the same launch.
    """
    assert hidden_size % (threads * VEC) == 0
    assert column < hidden_size
    blocks = hidden_size // (threads * VEC)
    M = T.dynamic("M")

    if column < 0:

        @T.prim_func
        def mhc_collapse(
            state: T.Tensor((M, MULT, hidden_size), T.bfloat16),
            mix: T.Tensor((M, MULT), T.float32),
            out: T.Tensor((M, hidden_size), T.bfloat16),
        ):
            with T.Kernel(M * blocks, threads=threads) as pid:
                pdl.chain()
                tx = T.get_thread_binding()
                sv = T.alloc_local((MULT * VEC,), T.bfloat16)
                # Held, not used: the one write keeps the allocation, and with it
                # the cap.
                reserve = T.alloc_shared((_COLLAPSE_RESERVE // 4,), T.float32)
                _collapse_rows(
                    state,
                    mix,
                    out,
                    sv,
                    pid // blocks,
                    (pid % blocks * threads + tx) * VEC,
                    tx,
                    reserve,
                )

        return mhc_collapse

    # The block, thread and vector element that read ``column``.
    column_block = column // (threads * VEC)
    column_thread = column % (threads * VEC) // VEC
    column_element = column % VEC

    @T.prim_func
    def mhc_collapse_column(
        state: T.Tensor((M, MULT, hidden_size), T.bfloat16),
        mix: T.Tensor((M, MULT), T.float32),
        out: T.Tensor((M, hidden_size), T.bfloat16),
        columns: T.Tensor((M, MULT), T.float32),
    ):
        with T.Kernel(M * blocks, threads=threads) as pid:
            pdl.chain()
            tx = T.get_thread_binding()
            sv = T.alloc_local((MULT * VEC,), T.bfloat16)
            reserve = T.alloc_shared((_COLLAPSE_RESERVE // 4,), T.float32)
            _collapse_rows(
                state,
                mix,
                out,
                sv,
                pid // blocks,
                (pid % blocks * threads + tx) * VEC,
                tx,
                reserve,
            )
            if (pid % blocks == column_block) & (tx == column_thread):
                for m in T.unroll(MULT):
                    columns[pid // blocks, m] = T.Cast(
                        T.float32, sv[m * VEC + column_element]
                    )

    return mhc_collapse_column


def _project_call(
    hidden: int,
    mode: str,
    world: int,
    with_aux: bool = False,
    with_addend: bool = False,
    bands: int = 1,
) -> prepare.TileLangCall:
    """The ``project_streams`` call of a sublayer entry."""
    kwargs: dict = {"block_M": BLOCK_M, "world": world}
    if with_aux:
        kwargs["with_aux"] = True
    if with_addend:
        kwargs["with_addend"] = True
    if bands > 1:
        kwargs["bands"] = bands
    return prepare.call(project_streams, hidden, mode, **kwargs)


def _finalize_call(
    hidden: int, k: int, rms_eps: float, hc_eps: float, iterations: int
) -> prepare.TileLangCall:
    """The ``finalize`` call of a sublayer entry projecting ``k`` stream columns."""
    return prepare.call(finalize, hidden, k, rms_eps, hc_eps, iterations, rms_eps)



def _post_call(hidden: int, world: int = 1) -> prepare.TileLangCall:
    """The standalone ``post``'s call."""
    if world == 1:
        return prepare.call(post_streams, hidden)
    return prepare.call(post_streams, hidden, world=world)


def _post_collapse_call(hidden: int, world: int = 1) -> prepare.TileLangCall:
    """The fused ``post_collapse``'s call."""
    if world == 1:
        return prepare.call(post_collapse_streams, hidden)
    return prepare.call(post_collapse_streams, hidden, world=world)


def _post_collapse_norm_call(
    hidden: int, eps: float, world: int = 1, column: int = -1
) -> prepare.TileLangCall:
    """The fused ``post_collapse_norm``'s call."""
    kwargs = {}
    if world != 1:
        kwargs["world"] = world
    if column >= 0:
        kwargs["column"] = column
    return prepare.call(post_collapse_norm_streams, hidden, eps, **kwargs)


def _collapse_call(hidden: int, column: int = -1) -> prepare.TileLangCall:
    """The stream collapse's call, and with ``column`` its variant that also writes
    that column of every stream."""
    if column < 0:
        return prepare.call(collapse_streams, hidden)
    return prepare.call(collapse_streams, hidden, column=column)


def _make(call: prepare.TileLangCall):
    function, args, kwargs = call
    return function(*args, **kwargs)


@cache
def _project(
    hidden: int,
    mode: str,
    world: int,
    with_aux: bool = False,
    with_addend: bool = False,
    bands: int = 1,
):
    return _make(_project_call(hidden, mode, world, with_aux, with_addend, bands))


def _roce_wait_reduce_call(direct_roce_spec: DirectRoceSpec) -> prepare.TileLangCall:
    return prepare.call(oneshot_wait_reduce_bf16_kernel, direct_roce_spec)


def _roce_block_reduce_call(direct_roce_spec: DirectRoceSpec) -> prepare.TileLangCall:
    return prepare.call(
        roce_block_reduce_kernel, direct_roce_spec, skip_wait=direct_roce_spec.ring4
    )


def _roce_wait_only_call(direct_roce_spec: DirectRoceSpec) -> prepare.TileLangCall:
    return prepare.call(roce_wait_only_kernel, direct_roce_spec)


@cache
def _roce_wait_only(direct_roce_spec: DirectRoceSpec):
    return _make(_roce_wait_only_call(direct_roce_spec))


def _project_roce_call(
    hidden: int,
    direct_roce_spec: DirectRoceSpec,
    with_aux: bool = False,
    skip_wait: bool = False,
) -> prepare.TileLangCall:
    kwargs: dict = {"block_M": BLOCK_M}
    if with_aux:
        kwargs["with_aux"] = True
    if skip_wait:
        kwargs["skip_wait"] = True
    return prepare.call(project_streams_roce, hidden, direct_roce_spec, **kwargs)


@cache
def _project_roce(
    hidden: int,
    direct_roce_spec: DirectRoceSpec,
    with_aux: bool = False,
    skip_wait: bool = False,
):
    return _make(_project_roce_call(hidden, direct_roce_spec, with_aux, skip_wait))


def _project_fused_norm_roce_call(
    hidden: int,
    direct_roce_spec: DirectRoceSpec,
    rms_eps: float,
    write_bf16: bool = False,
    skip_wait: bool = False,
) -> prepare.TileLangCall:
    return prepare.call(
        project_streams_fused_norm_roce,
        hidden,
        direct_roce_spec,
        rms_eps,
        write_bf16=write_bf16,
        skip_wait=skip_wait,
    )


@cache
def _project_fused_norm_roce(
    hidden: int,
    direct_roce_spec: DirectRoceSpec,
    rms_eps: float,
    write_bf16: bool = False,
    skip_wait: bool = False,
):
    return _make(
        _project_fused_norm_roce_call(
            hidden, direct_roce_spec, rms_eps, write_bf16, skip_wait
        )
    )


def _project_fused_norm_call(
    hidden: int, mode: str, rms_eps: float, write_bf16: bool = False
) -> prepare.TileLangCall:
    return prepare.call(
        project_streams_fused_norm,
        hidden,
        mode,
        rms_eps,
        write_bf16=write_bf16,
    )


@cache
def _project_fused_norm(
    hidden: int, mode: str, rms_eps: float, write_bf16: bool = False
):
    return _make(_project_fused_norm_call(hidden, mode, rms_eps, write_bf16))


_FUSED_NORM_CTRL: dict[torch.device, torch.Tensor] = {}
_DEVICE_SM_COUNTS: dict[torch.device, int] = {}


def _device_sm_count(device: torch.device) -> int:
    dev = _normalize_device(device)
    cnt = _DEVICE_SM_COUNTS.get(dev)
    if cnt is None:
        cnt = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        _DEVICE_SM_COUNTS[dev] = cnt
    return cnt


def _fused_norm_ctrl(device: torch.device) -> torch.Tensor:
    dev = _normalize_device(device)
    ctrl = _FUSED_NORM_CTRL.get(dev)
    if ctrl is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "mHC fused-norm barrier control buffer must be pre-allocated before capture"
            )
        ctrl = torch.zeros((2,), dtype=torch.uint32, device=dev)
        _FUSED_NORM_CTRL[dev] = ctrl
    return ctrl


def _finalize_norm_call(
    hidden: int, rms_eps: float, write_bf16: bool = True
) -> prepare.TileLangCall:
    """The critical-path ``finalize_norm`` call."""
    if write_bf16:
        return prepare.call(finalize_norm, hidden, rms_eps, k_ctas=_norm_ctas(hidden))
    return prepare.call(
        finalize_norm, hidden, rms_eps, k_ctas=_norm_ctas(hidden), write_bf16=False
    )


def _finalize_sinkhorn_call(
    hidden: int, k: int, rms_eps: float, hc_eps: float, iterations: int
) -> prepare.TileLangCall:
    """The off-critical-path ``finalize_sinkhorn`` call."""
    return prepare.call(finalize_sinkhorn, hidden, k, rms_eps, hc_eps, iterations)


@cache
def _finalize(hidden: int, k: int, rms_eps: float, hc_eps: float, iterations: int):
    return _make(_finalize_call(hidden, k, rms_eps, hc_eps, iterations))


@cache
def _finalize_norm(hidden: int, rms_eps: float, write_bf16: bool = True):
    return _make(_finalize_norm_call(hidden, rms_eps, write_bf16))


@cache
def _finalize_sinkhorn(
    hidden: int, k: int, rms_eps: float, hc_eps: float, iterations: int
):
    return _make(_finalize_sinkhorn_call(hidden, k, rms_eps, hc_eps, iterations))


def _project_chunk_call(
    hidden: int, world: int, bands: int = 1, mode: str = "post_pre"
) -> prepare.TileLangCall:
    kw: dict = {"world": world}
    if bands > 1:
        kw["bands"] = bands
    if mode != "post_pre":
        kw["mode"] = mode
    return prepare.call(project_streams_chunk, hidden, **kw)


def _finalize_prefill_call(
    hidden: int,
    k: int,
    rms_eps: float,
    hc_eps: float,
    iterations: int,
    write_bf16: bool = True,
) -> prepare.TileLangCall:
    return prepare.call(
        finalize_prefill,
        hidden,
        k,
        rms_eps,
        hc_eps,
        iterations,
        rms_eps,
        write_bf16=write_bf16,
    )


@cache
def _project_chunk(hidden: int, world: int, bands: int = 1, mode: str = "post_pre"):
    return _make(_project_chunk_call(hidden, world, bands, mode))


@cache
def _finalize_prefill(
    hidden: int,
    k: int,
    rms_eps: float,
    hc_eps: float,
    iterations: int,
    write_bf16: bool = True,
):
    return _make(
        _finalize_prefill_call(hidden, k, rms_eps, hc_eps, iterations, write_bf16)
    )


_ASYNC_SINKHORN_MAX_ROWS = 128
_SINKHORN_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_SINKHORN_FORK_EVENTS: dict[torch.device, torch.cuda.Event] = {}
_SINKHORN_DONE_EVENTS: dict[torch.device, torch.cuda.Event] = {}
_SINKHORN_PENDING: dict[torch.device, bool] = {}
_SINKHORN_SCRATCH: dict[torch.device, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
_SP_LOCAL_SHARED_USED = False


def enable_addend_warmups() -> None:
    """Opt into precompiling ``with_addend=True`` mHC kernels when a layer
    enables local SP shared-expert addends."""
    global _SP_LOCAL_SHARED_USED
    _SP_LOCAL_SHARED_USED = True
_sinkhorn_state = threading.local()


def _normalize_device(device: torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _sinkhorn_stream(device: torch.device) -> torch.cuda.Stream:
    device = _normalize_device(device)
    stream = _SINKHORN_STREAMS.get(device)
    if stream is None:
        from vllm.utils.torch_utils import aux_stream

        shared = aux_stream()
        if shared is not None and _normalize_device(shared.device) == device:
            stream = shared
        else:
            try:
                _, high_priority = torch.cuda.Stream.priority_range()
                stream = torch.cuda.Stream(device=device, priority=high_priority)
            except Exception:
                stream = torch.cuda.Stream(device=device)
        _SINKHORN_STREAMS[device] = stream
    return stream


def _sinkhorn_scratch(splits: int, tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    device = _normalize_device(device)
    by_splits = _SINKHORN_SCRATCH.setdefault(device, {})
    pair = by_splits.get(splits)
    need_p = splits * tokens * MIXES
    need_s = splits * tokens
    if pair is None or pair[0].numel() < need_p or pair[1].numel() < need_s:
        cap = max(tokens, _ASYNC_SINKHORN_MAX_ROWS)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"mHC async Sinkhorn buffers for {tokens} rows must be pre-allocated before capture"
            )
        pair = (
            torch.empty((splits * cap * MIXES,), dtype=torch.float32, device=device),
            torch.empty((splits * cap,), dtype=torch.float32, device=device),
        )
        by_splits[splits] = pair
    return (
        pair[0][:need_p].view(splits, tokens, 1, MIXES),
        pair[1][:need_s].view(splits, tokens, 1),
    )


def _async_sinkhorn_active() -> bool:
    return getattr(_sinkhorn_state, "depth", 0) > 0


def _sinkhorn_events(
    device: torch.device,
) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    device = _normalize_device(device)
    fork_ev = _SINKHORN_FORK_EVENTS.get(device)
    done_ev = _SINKHORN_DONE_EVENTS.get(device)
    if fork_ev is None or done_ev is None:
        with torch.cuda.device(device):
            fork_ev = torch.cuda.Event()
            done_ev = torch.cuda.Event()
        _SINKHORN_FORK_EVENTS[device] = fork_ev
        _SINKHORN_DONE_EVENTS[device] = done_ev
    return fork_ev, done_ev


@contextlib.contextmanager
def async_sinkhorn(enabled: bool = True):
    """Run Sinkhorn on a dedicated side stream across enclosed mHC entry calls."""
    if enabled:
        try:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

            if BreakableCUDAGraphCapture.current() is not None:
                enabled = False
        except Exception:  # noqa: BLE001
            pass
    if not enabled:
        yield
        return
    _sinkhorn_state.depth = getattr(_sinkhorn_state, "depth", 0) + 1
    try:
        yield
    finally:
        _sinkhorn_state.depth -= 1
        if _sinkhorn_state.depth == 0:
            for dev, pending in list(_SINKHORN_PENDING.items()):
                if pending:
                    wait_sinkhorn(dev)


def wait_sinkhorn(device: torch.device | None = None) -> None:
    """Join any pending async Sinkhorn launch onto the current CUDA stream."""
    if device is None and not torch.cuda.is_available():
        return
    device = _normalize_device(device)
    if not _SINKHORN_PENDING.get(device, False):
        return
    done_ev = _SINKHORN_DONE_EVENTS.get(device)
    if done_ev is not None:
        torch.cuda.current_stream(device).wait_event(done_ev)
    _SINKHORN_PENDING[device] = False



@cache
def _post(hidden: int, world: int = 1):
    return _make(_post_call(hidden, world))


@cache
def _post_collapse(hidden: int, world: int = 1):
    return _make(_post_collapse_call(hidden, world))


@cache
def _post_collapse_norm(hidden: int, eps: float, world: int = 1, column: int = -1):
    return _make(_post_collapse_norm_call(hidden, eps, world, column))


@cache
def _collapse(hidden: int, column: int = -1):
    return _make(_collapse_call(hidden, column))


def _mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm: torch.Tensor,
    pre: torch.Tensor,
    residual_out: torch.Tensor | None,
    y: torch.Tensor,
    y_q: torch.Tensor,
    y_sf: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_out: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    iterations: int,
    previous_output: torch.Tensor | None = None,
    previous_post: torch.Tensor | None = None,
    previous_comb: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    write_bf16: bool = True,
    previous_addend: torch.Tensor | None = None,
    ready_bands: int = 0,
    finish_tail=None,
    roce_pending: DirectRocePending | None = None,
) -> None:
    tokens, hidden = int(residual.shape[0]), int(residual.shape[-1])
    if tokens == 0:
        return
    if residual.is_cuda:
        wait_sinkhorn(residual.device)
    streams = MULT * hidden
    world = 1
    bands = 1
    with_aux = aux_out is not None
    with_addend = previous_addend is not None
    # Unused operands of a mode take a buffer of the right shape; none is read.
    if roce_pending is not None:
        mode, x, k = "post_pre", None, streams
        source, updated = residual.view(tokens, streams), residual_out
        mix_post, mix_comb = previous_post, previous_comb
    elif previous_output is not None:
        # (T, H), (world, T, H), or column-banded (bands, world, T, H // bands).
        if previous_output.ndim == 4:
            bands = int(previous_output.shape[0])
            world = int(previous_output.shape[1])
        elif previous_output.ndim == 3:
            world = int(previous_output.shape[0])
        mode, x, k = "post_pre", previous_output, streams
        source, updated = residual.view(tokens, streams), residual_out
        mix_post, mix_comb = previous_post, previous_comb
    elif residual.ndim == 2:
        mode, x, k = "broadcast", residual, hidden
        source, updated = residual_out.view(tokens, streams), residual_out
        mix_post, mix_comb = pre, comb
    else:
        mode, x, k = "pre", y, streams
        source = residual.view(tokens, streams)
        updated, mix_post, mix_comb = source, pre, comb
    splits = hidden // BLOCK_H
    if (
        tokens >= _PREFILL_CHUNK_MIN_ROWS
        and mode in ("post_pre", "pre", "broadcast")
        and roce_pending is None
        and not with_aux
        and not with_addend
        and residual.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and (bands == 1 or splits % bands == 0)
    ):
        x_in = x if x.ndim in (3, 4) else x.unsqueeze(0)
        r_out_2d = updated.view(tokens, streams)
        proj_c = _project_chunk(hidden, world, bands, mode)
        fin_c = _finalize_prefill(
            hidden, k, rms_eps, hc_eps, iterations, bool(write_bf16)
        )
        dev = residual.device
        dev_idx = _normalize_device(dev).index or 0
        use_l2 = tokens >= _L2_CHUNK_ROWS and _ensure_l2_persist_limit(dev_idx)
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        tail_done = False
        start_off = 0
        l2_enabled = False
        try:
            if (
                bands > 1
                and finish_tail is not None
                and 0 < ready_bands < bands
                and tokens > _L2_CHUNK_ROWS
            ):
                # Overlap 4 chunks (2,048 rows x ready_bands) behind the final
                # band's RDMA exchange (~1.26 ms on TP4 18K chunks) so the
                # 9-band projection completely hides band-10 arrival without
                # pinning the overlap slab in L2; steady-state chunks below
                # keep the 1-chunk L2 persist window.
                ov_rows = min(4 * _L2_CHUNK_ROWS, tokens)
                _, _, P_ov, S_ov, C_ov, Q_ov = _l2_chunk_buffers(
                    dev, hidden, ov_rows, chunks=4
                )
                proj_c(
                    x_in,
                    source,
                    mix_post,
                    mix_comb,
                    pre,
                    fn,
                    r_out_2d,
                    P_ov,
                    S_ov,
                    C_ov,
                    Q_ov,
                    0,
                    0,
                    int(ready_bands),
                )
                finish_tail()
                tail_done = True
                proj_c(
                    x_in,
                    source,
                    mix_post,
                    mix_comb,
                    pre,
                    fn,
                    r_out_2d,
                    P_ov,
                    S_ov,
                    C_ov,
                    Q_ov,
                    0,
                    int(ready_bands),
                    int(bands - ready_bands),
                )
                fin_c(
                    P_ov,
                    S_ov,
                    C_ov,
                    Q_ov,
                    scale,
                    base,
                    norm,
                    post[:ov_rows],
                    comb[:ov_rows],
                    pre_out[:ov_rows],
                    y[:ov_rows],
                    y_q[:ov_rows],
                    y_sf[:ov_rows],
                )
                start_off = ov_rows
            if start_off < tokens:
                slab, slab_bytes, P_full, S_full, C_full, Q_full = _l2_chunk_buffers(
                    dev, hidden, _L2_CHUNK_ROWS
                )
                if use_l2:
                    _set_l2_persist_window(
                        stream_ptr, slab.data_ptr(), slab_bytes, True
                    )
                    l2_enabled = True
                for m_off in range(start_off, tokens, _L2_CHUNK_ROWS):
                    mc = min(_L2_CHUNK_ROWS, tokens - m_off)
                    P_c = P_full[:mc]
                    S_c = S_full[:mc]
                    C_c = C_full[:mc]
                    Q_c = Q_full[:mc]
                    if bands > 1:
                        if (
                            not tail_done
                            and finish_tail is not None
                            and 0 < ready_bands < bands
                        ):
                            proj_c(
                                x_in,
                                source,
                                mix_post,
                                mix_comb,
                                pre,
                                fn,
                                r_out_2d,
                                P_c,
                                S_c,
                                C_c,
                                Q_c,
                                int(m_off),
                                0,
                                int(ready_bands),
                            )
                            finish_tail()
                            tail_done = True
                            proj_c(
                                x_in,
                                source,
                                mix_post,
                                mix_comb,
                                pre,
                                fn,
                                r_out_2d,
                                P_c,
                                S_c,
                                C_c,
                                Q_c,
                                int(m_off),
                                int(ready_bands),
                                int(bands - ready_bands),
                            )
                        else:
                            if not tail_done and finish_tail is not None:
                                finish_tail()
                                tail_done = True
                            proj_c(
                                x_in,
                                source,
                                mix_post,
                                mix_comb,
                                pre,
                                fn,
                                r_out_2d,
                                P_c,
                                S_c,
                                C_c,
                                Q_c,
                                int(m_off),
                                0,
                                int(bands),
                            )
                    else:
                        if not tail_done and finish_tail is not None:
                            finish_tail()
                            tail_done = True
                        proj_c(
                            x_in,
                            source,
                            mix_post,
                            mix_comb,
                            pre,
                            fn,
                            r_out_2d,
                            P_c,
                            S_c,
                            C_c,
                            Q_c,
                            int(m_off),
                        )
                    fin_c(
                        P_c,
                        S_c,
                        C_c,
                        Q_c,
                        scale,
                        base,
                        norm,
                        post[m_off : m_off + mc],
                        comb[m_off : m_off + mc],
                        pre_out[m_off : m_off + mc],
                        y[m_off : m_off + mc],
                        y_q[m_off : m_off + mc],
                        y_sf[m_off : m_off + mc],
                    )
        finally:
            if l2_enabled:
                _set_l2_persist_window(stream_ptr, 0, 0, False)
            if use_l2:
                if _L2_PERSIST_SCOPE_DEPTH.get(dev_idx, 0) == 0:
                    _restore_l2_persist_limit(dev_idx)
                else:
                    rt = _get_cudart()
                    if rt is not None:
                        rt.cudaCtxResetPersistingL2Cache()
        return
    use_async = (
        _async_sinkhorn_active()
        and residual.is_cuda
        and tokens <= _ASYNC_SINKHORN_MAX_ROWS
    )
    use_fused_norm_roce = (
        use_async
        and roce_pending is not None
        and not with_aux
        and not with_addend
        and tokens <= BLOCK_M
        and hidden % BLOCK_H == 0
        and splits <= _device_sm_count(residual.device)
    )
    if use_fused_norm_roce:
        P, S = _sinkhorn_scratch(splits, tokens, residual.device)
        retain_cuda_graph_capture_resource((P, S))
        (Q,) = current_workspace_manager().get_simultaneous(
            ((splits, tokens), torch.float32),
        )
        retain_cuda_graph_capture_resource((Q,))
        ctrl = _fused_norm_ctrl(residual.device)
        retain_cuda_graph_capture_resource((ctrl,))
        h = roce_pending.handle
        spec = direct_spec_from_handle(h)
        r_out_2d = updated.view(tokens, streams)
        if spec.ring4:
            _roce_wait_only(spec)(
                h.counters,
                int(h.region_base),
                int(tokens * hidden * 2),
                int(h.flag_off),
                int(h.ctrl_off),
                int(h.rung_idx),
                int(h.arrival_idx),
                int(h.poller_idx),
            )
        kfr = _project_fused_norm_roce(
            hidden, spec, rms_eps, write_bf16, spec.ring4
        )
        if write_bf16:
            kfr(
                source,
                mix_post,
                mix_comb,
                pre,
                fn,
                norm,
                r_out_2d,
                P,
                S,
                Q,
                y,
                y_q,
                y_sf,
                ctrl,
                h.counters,
                int(h.region_base),
                int(h.recv_off),
                int(h.flag_off),
                int(h.send_off),
                int(h.ctrl_off),
                int(h.slot_bytes),
                int(h.tail_idx),
                int(h.rung_idx),
                int(h.arrival_idx),
                int(h.poller_idx),
            )
        else:
            kfr(
                source,
                mix_post,
                mix_comb,
                pre,
                fn,
                norm,
                r_out_2d,
                P,
                S,
                Q,
                y_q,
                y_sf,
                ctrl,
                h.counters,
                int(h.region_base),
                int(h.recv_off),
                int(h.flag_off),
                int(h.send_off),
                int(h.ctrl_off),
                int(h.slot_bytes),
                int(h.tail_idx),
                int(h.rung_idx),
                int(h.arrival_idx),
                int(h.poller_idx),
            )
        if roce_pending.comm is not None and hasattr(
            roce_pending.comm, "finish_direct_op"
        ):
            roce_pending.comm.finish_direct_op()
        if not torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "[mhc] async Sinkhorn split active (max_rows=%d)",
                _ASYNC_SINKHORN_MAX_ROWS,
            )
        sh_stream = _sinkhorn_stream(residual.device)
        cur_stream = torch.cuda.current_stream(residual.device)
        fork_ev, done_ev = _sinkhorn_events(residual.device)
        fork_ev.record(cur_stream)
        sh_stream.wait_event(fork_ev)
        for tensor in (P, S, post, comb, pre_out):
            tensor.record_stream(sh_stream)
        with torch.cuda.stream(sh_stream):
            _finalize_sinkhorn(hidden, k, rms_eps, hc_eps, iterations)(
                P, S, scale, base, post, comb, pre_out
            )
            done_ev.record(sh_stream)
        _SINKHORN_PENDING[_normalize_device(residual.device)] = True
        return
    use_fused_norm = (
        use_async
        and roce_pending is None
        and world == 1
        and bands == 1
        and not with_aux
        and not with_addend
        and mode in ("post_pre", "pre")
        and tokens <= BLOCK_M
        and hidden % BLOCK_H == 0
        and splits <= _device_sm_count(residual.device)
    )
    if use_fused_norm:
        if use_async:
            P, S = _sinkhorn_scratch(splits, tokens, residual.device)
            retain_cuda_graph_capture_resource((P, S))
            (Q,) = current_workspace_manager().get_simultaneous(
                ((splits, tokens), torch.float32),
            )
            retain_cuda_graph_capture_resource((Q,))
        else:
            P, S, Q = current_workspace_manager().get_simultaneous(
                ((splits, tokens, 1, MIXES), torch.float32),
                ((splits, tokens, 1), torch.float32),
                ((splits, tokens), torch.float32),
            )
            retain_cuda_graph_capture_resource((P, S, Q))
        ctrl = _fused_norm_ctrl(residual.device)
        retain_cuda_graph_capture_resource((ctrl,))
        x_in = x if x.ndim in (3, 4) else x.unsqueeze(0)
        r_out_2d = updated.view(tokens, streams)
        if finish_tail is not None:
            finish_tail()
        kf = _project_fused_norm(hidden, mode, rms_eps, write_bf16)
        if write_bf16:
            kf(
                x_in,
                source,
                mix_post,
                mix_comb,
                pre,
                fn,
                norm,
                r_out_2d,
                P,
                S,
                Q,
                y,
                y_q,
                y_sf,
                ctrl,
            )
        else:
            kf(
                x_in,
                source,
                mix_post,
                mix_comb,
                pre,
                fn,
                norm,
                r_out_2d,
                P,
                S,
                Q,
                y_q,
                y_sf,
                ctrl,
            )
        if use_async:
            if not torch.cuda.is_current_stream_capturing():
                logger.info_once(
                    "[mhc] async Sinkhorn split active (max_rows=%d)",
                    _ASYNC_SINKHORN_MAX_ROWS,
                )
            sh_stream = _sinkhorn_stream(residual.device)
            cur_stream = torch.cuda.current_stream(residual.device)
            fork_ev, done_ev = _sinkhorn_events(residual.device)
            fork_ev.record(cur_stream)
            sh_stream.wait_event(fork_ev)
            for tensor in (P, S, post, comb, pre_out):
                tensor.record_stream(sh_stream)
            with torch.cuda.stream(sh_stream):
                _finalize_sinkhorn(hidden, k, rms_eps, hc_eps, iterations)(
                    P, S, scale, base, post, comb, pre_out
                )
                done_ev.record(sh_stream)
            _SINKHORN_PENDING[_normalize_device(residual.device)] = True
        else:
            _finalize_sinkhorn(hidden, k, rms_eps, hc_eps, iterations)(
                P, S, scale, base, post, comb, pre_out
            )
        return
    if use_async:
        P, S = _sinkhorn_scratch(splits, tokens, residual.device)
        retain_cuda_graph_capture_resource((P, S))
        scratch = current_workspace_manager().get_simultaneous(
            ((tokens, hidden), torch.bfloat16),
            ((splits, tokens), torch.float32),
        )
        retain_cuda_graph_capture_resource(scratch)
        C, Q = scratch
    else:
        scratch = current_workspace_manager().get_simultaneous(
            ((splits, tokens, 1, MIXES), torch.float32),
            ((splits, tokens, 1), torch.float32),
            ((tokens, hidden), torch.bfloat16),
            ((splits, tokens), torch.float32),
        )
        retain_cuda_graph_capture_resource(scratch)
        P, S, C, Q = scratch
    if roce_pending is not None:
        h = roce_pending.handle
        spec = direct_spec_from_handle(h)
        r_out_2d = updated.view(tokens, streams)
        extra_aux = (aux_out.view(tokens, hidden),) if with_aux else ()
        if spec.ring4:
            _roce_wait_only(one_step_spec(spec))(
                h.counters,
                int(h.region_base),
                int(roce_pending.flag_bytes),
                int(h.flag_off),
                int(h.ctrl_off),
                int(h.rung_idx),
                int(h.arrival_idx),
                int(h.poller_idx),
            )
        _project_roce(hidden, spec, with_aux, spec.ring4)(
            source,
            mix_post,
            mix_comb,
            pre,
            fn,
            r_out_2d,
            P,
            S,
            C,
            Q,
            *extra_aux,
            h.counters,
            int(h.region_base),
            int(h.recv_off),
            int(h.flag_off),
            int(h.send_off),
            int(h.ctrl_off),
            int(h.slot_bytes),
            int(h.tail_idx),
            int(h.rung_idx),
            int(h.arrival_idx),
            int(h.poller_idx),
        )
        if roce_pending.comm is not None and hasattr(
            roce_pending.comm, "finish_direct_op"
        ):
            roce_pending.comm.finish_direct_op()
    else:
        extra_args: list[torch.Tensor] = []
        if with_aux:
            extra_args.append(aux_out.view(tokens, hidden))
        if with_addend:
            extra_args.append(previous_addend.view(tokens, hidden))
        proj = _project(hidden, mode, world, with_aux, with_addend, bands)
        x_in = x if x.ndim in (3, 4) else x.unsqueeze(0)
        r_out_2d = updated.view(tokens, streams)
        if bands > 1:
            if finish_tail is not None and 0 < ready_bands < bands:
                # Overlap the first ready_bands of mHC projection with the final
                # band's in-flight DirectMesh RDMA exchange, then await the tail
                # band and finish its splits (bit-exact with a single launch).
                proj(
                    x_in,
                    source,
                    mix_post,
                    mix_comb,
                    pre,
                    fn,
                    r_out_2d,
                    P,
                    S,
                    C,
                    Q,
                    *extra_args,
                    0,
                    int(ready_bands),
                )
                finish_tail()
                proj(
                    x_in,
                    source,
                    mix_post,
                    mix_comb,
                    pre,
                    fn,
                    r_out_2d,
                    P,
                    S,
                    C,
                    Q,
                    *extra_args,
                    int(ready_bands),
                    int(bands - ready_bands),
                )
            else:
                if finish_tail is not None:
                    finish_tail()
                proj(
                    x_in,
                    source,
                    mix_post,
                    mix_comb,
                    pre,
                    fn,
                    r_out_2d,
                    P,
                    S,
                    C,
                    Q,
                    *extra_args,
                    0,
                    int(bands),
                )
        else:
            if finish_tail is not None:
                finish_tail()
            proj(
                x_in,
                source,
                mix_post,
                mix_comb,
                pre,
                fn,
                r_out_2d,
                P,
                S,
                C,
                Q,
                *extra_args,
            )
    if use_async:
        if not torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "[mhc] async Sinkhorn split active (max_rows=%d)",
                _ASYNC_SINKHORN_MAX_ROWS,
            )
        sh_stream = _sinkhorn_stream(residual.device)
        cur_stream = torch.cuda.current_stream(residual.device)
        fork_ev, done_ev = _sinkhorn_events(residual.device)
        fork_ev.record(cur_stream)
        sh_stream.wait_event(fork_ev)
        for tensor in (P, S, post, comb, pre_out):
            tensor.record_stream(sh_stream)
        with torch.cuda.stream(sh_stream):
            _finalize_sinkhorn(hidden, k, rms_eps, hc_eps, iterations)(
                P, S, scale, base, post, comb, pre_out
            )
            done_ev.record(sh_stream)
        _SINKHORN_PENDING[_normalize_device(residual.device)] = True
        if write_bf16:
            _finalize_norm(hidden, rms_eps)(C, Q, norm, y, y_q, y_sf)
        else:
            _finalize_norm(hidden, rms_eps, False)(C, Q, norm, y_q, y_sf)
    elif not write_bf16:
        _finalize_sinkhorn(hidden, k, rms_eps, hc_eps, iterations)(
            P, S, scale, base, post, comb, pre_out
        )
        _finalize_norm(hidden, rms_eps, False)(C, Q, norm, y_q, y_sf)
    else:
        _finalize(hidden, k, rms_eps, hc_eps, iterations)(
            P, S, C, Q, scale, base, norm, post, comb, pre_out, y, y_q, y_sf
        )


def _mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: torch.Tensor,
) -> None:
    tokens, hidden = int(residual.shape[0]), int(residual.shape[-1])
    if tokens == 0:
        return
    if residual.is_cuda:
        wait_sinkhorn(residual.device)
    world = int(x.shape[0]) if x.ndim == 3 else 1
    _post(hidden, world)(
        (
            x
            if x.shape == (world, tokens, hidden)
            else x.view(world, tokens, hidden)
        )
        if world > 1
        else x.view(tokens, hidden),
        residual.view(tokens, MULT, hidden),
        post.view(tokens, MULT),
        comb.view(tokens, MULT, MULT),
        out.view(tokens, MULT, hidden),
    )


def _mhc_post_collapse(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    mix: torch.Tensor,
    out: torch.Tensor,
) -> None:
    tokens, hidden = int(residual.shape[0]), int(residual.shape[-1])
    if tokens == 0:
        return
    if residual.is_cuda:
        wait_sinkhorn(residual.device)
    world = int(x.shape[0]) if x.ndim == 3 else 1
    _post_collapse(hidden, world)(
        x.view(world, tokens, hidden) if world > 1 else x.view(tokens, hidden),
        residual.view(tokens, MULT, hidden),
        post.view(tokens, MULT),
        comb.view(tokens, MULT, MULT),
        mix.view(tokens, MULT),
        out.view(tokens, hidden),
    )


def _mhc_post_collapse_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    columns: torch.Tensor | None = None,
    column: int = -1,
) -> None:
    tokens, hidden = int(residual.shape[0]), int(residual.shape[-1])
    if tokens == 0:
        return
    if residual.is_cuda:
        wait_sinkhorn(residual.device)
    world = int(x.shape[0]) if x.ndim == 3 else 1
    x_in = x.view(world, tokens, hidden) if world > 1 else x.view(1, tokens, hidden)
    col_arg = column if columns is not None else -1
    extra = (columns.view(tokens, MULT),) if columns is not None else ()
    _post_collapse_norm(hidden, eps, world, col_arg)(
        x_in,
        residual.view(tokens, MULT, hidden),
        post.view(tokens, MULT),
        comb.view(tokens, MULT, MULT),
        mix.view(tokens, MULT),
        weight.view(hidden),
        out.view(tokens, hidden),
        *extra,
    )


def _mhc_collapse(state: torch.Tensor, mix: torch.Tensor, out: torch.Tensor) -> None:
    tokens, hidden = int(state.shape[0]), int(state.shape[-1])
    if tokens == 0:
        return
    if state.is_cuda:
        wait_sinkhorn(state.device)
    _collapse(hidden)(
        state.view(tokens, MULT, hidden),
        mix.view(tokens, MULT),
        out.view(tokens, hidden),
    )


def _mhc_collapse_column(
    state: torch.Tensor,
    mix: torch.Tensor,
    out: torch.Tensor,
    columns: torch.Tensor,
    column: int,
) -> None:
    tokens, hidden = int(state.shape[0]), int(state.shape[-1])
    if tokens == 0:
        return
    if state.is_cuda:
        wait_sinkhorn(state.device)
    _collapse(hidden, column)(
        state.view(tokens, MULT, hidden),
        mix.view(tokens, MULT),
        out.view(tokens, hidden),
        columns.view(tokens, MULT),
    )


# Every layer's constant mixes, by device: (first sublayer's pre-mix, the collapse's
# mean), and every earlier, shorter pair (a captured graph may still read one).
_MIXES: dict[torch.device, list[tuple[torch.Tensor, torch.Tensor]]] = {}


def _constant_mixes(
    tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tokens`` rows of the first sublayer's pre-mix (stream 0 alone) and of the
    collapse's mean, slices of buffers every layer shares. torch would otherwise fill
    them inside every forward (five kernels a target step: the first layer's zeros and
    fill, and the three auxiliary collapses' fills). The layers build them for the
    batch limit before CUDA graph capture (``declare_kernels``' bind); a longer batch
    outside capture (a kernel test) grows them."""
    built = _MIXES.setdefault(device, [])
    if not built or built[-1][0].shape[0] < tokens:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"mHC constant mixes of {tokens} rows must be built before capture"
            )
        first = torch.zeros((tokens, MULT), dtype=torch.float32, device=device)
        first[:, 0] = 1
        mean = torch.full((tokens, MULT), 0.25, dtype=torch.float32, device=device)
        built.append((first, mean))
    first, mean = built[-1]
    return first[:tokens], mean[:tokens]


class TileLangMHC(nn.Module):
    """V4.1 lagged mHC for a decoder layer: pre, post_pre, post and collapse."""

    supports_fused_aux = True
    supports_async_sinkhorn = True
    supports_direct_roce = True

    def __init__(self, config):
        super().__init__()
        if config.hc_mult != MULT:
            raise ValueError("V4.1 mHC requires four streams")
        self.hidden_size = config.hidden_size
        self.rms_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.iterations = config.hc_sinkhorn_iters

    @staticmethod
    def _post_worlds() -> tuple[int, ...]:
        """The world sizes that ``post``, ``post_collapse`` and ``post_collapse_norm``
        can launch."""
        if sp_prefill.unreduced_enabled():
            tp_world = get_tensor_model_parallel_world_size()
            if tp_world > 1:
                return (1, tp_world)
        return (1,)

    def _entries(self) -> list[tuple[str, int]]:
        """The (mode, world) of every sublayer entry this layer can launch."""
        entries = [(mode, 1) for mode in ("pre", "post_pre", "broadcast")]
        if sp_prefill.unreduced_enabled():
            # Sequence-parallel steps hand post_pre the ranks' unreduced parts.
            entries.append(("post_pre", get_tensor_model_parallel_world_size()))
        return entries

    def declare_kernels(self) -> None:
        """Declare every sublayer entry's kernels, the standalone post and the stream
        collapse, so that no forward (or CUDA graph capture) compiles."""
        hidden = self.hidden_size
        entries = self._entries()
        post_worlds = self._post_worlds()
        # The broadcast entry projects one stream; the others all four.
        widths = (hidden, MULT * hidden)
        mix = (self.rms_eps, self.hc_eps, self.iterations)
        direct_handle = tp_direct_handle()
        roce_spec = (
            direct_spec_from_handle(direct_handle)
            if direct_handle is not None
            else None
        )
        block_spec = two_step_spec(direct_handle, hidden)

        def calls() -> list[prepare.TileLangCall]:
            add_opts = (False, True) if _SP_LOCAL_SHARED_USED else (False,)
            return [
                *(_project_call(hidden, mode, world) for mode, world in entries),
                *(
                    [
                        _roce_wait_reduce_call(roce_spec),
                        *(
                            [_roce_wait_only_call(roce_spec)]
                            if roce_spec.ring4
                            else []
                        ),
                        _project_roce_call(hidden, roce_spec, False, roce_spec.ring4),
                        _project_roce_call(hidden, roce_spec, True, roce_spec.ring4),
                        *(
                            [
                                _project_fused_norm_roce_call(
                                    hidden,
                                    roce_spec,
                                    self.rms_eps,
                                    write_bf16=wb,
                                    skip_wait=roce_spec.ring4,
                                )
                                for wb in (True, False)
                            ]
                            if hidden % BLOCK_H == 0 and (hidden // BLOCK_H) <= 48
                            else []
                        ),
                    ]
                    if roce_spec is not None
                    else []
                ),
                *(
                    [
                        _roce_wait_reduce_call(block_spec),
                        _roce_block_reduce_call(block_spec),
                        *(
                            _project_roce_call(
                                hidden, block_spec, with_aux, block_spec.ring4
                            )
                            for with_aux in (False, True)
                        ),
                    ]
                    if block_spec is not None
                    else []
                ),
                *(
                    _project_call(hidden, mode, world, with_aux=True)
                    for mode, world in entries
                    if mode == "post_pre"
                ),
                *(
                    _project_call(hidden, mode, world, with_addend=True)
                    for mode, world in entries
                    if _SP_LOCAL_SHARED_USED and mode == "post_pre" and world >= 4
                ),
                *(
                    _project_call(hidden, mode, world, with_aux=True, with_addend=True)
                    for mode, world in entries
                    if _SP_LOCAL_SHARED_USED and mode == "post_pre" and world >= 4
                ),
                *(
                    _project_call(
                        hidden,
                        mode,
                        world,
                        with_aux=aux,
                        with_addend=add,
                        bands=(
                            10
                            if hidden % (10 * 256) == 0
                            else (5 if hidden % (5 * 256) == 0 else 4)
                        ),
                    )
                    for mode, world in entries
                    if mode == "post_pre"
                    and world >= 2
                    and (hidden // BLOCK_H)
                    % (
                        10
                        if hidden % (10 * 256) == 0
                        else (5 if hidden % (5 * 256) == 0 else 4)
                    )
                    == 0
                    for aux in (False, True)
                    for add in add_opts
                ),
                *(_finalize_call(hidden, k, *mix) for k in widths),
                *(
                    _project_chunk_call(hidden, world, mode=mode)
                    for mode, world in entries
                    if mode in ("post_pre", "pre", "broadcast")
                ),
                *(
                    _project_chunk_call(
                        hidden,
                        world,
                        bands=(
                            10
                            if hidden % (10 * 256) == 0
                            else (5 if hidden % (5 * 256) == 0 else 4)
                        ),
                    )
                    for mode, world in entries
                    if mode == "post_pre"
                    and world >= 2
                    and (hidden // BLOCK_H)
                    % (
                        10
                        if hidden % (10 * 256) == 0
                        else (5 if hidden % (5 * 256) == 0 else 4)
                    )
                    == 0
                ),
                *(
                    _finalize_prefill_call(hidden, k, *mix, write_bf16=wb)
                    for k in widths
                    for wb in (True, False)
                ),
                _finalize_norm_call(hidden, self.rms_eps),
                _finalize_norm_call(hidden, self.rms_eps, write_bf16=False),
                *(
                    _project_fused_norm_call(hidden, mode, self.rms_eps, write_bf16=wb)
                    for mode in ("post_pre", "pre")
                    for wb in (True, False)
                    if hidden % BLOCK_H == 0
                    and (hidden // BLOCK_H) <= 48
                ),
                *(_finalize_sinkhorn_call(hidden, k, *mix) for k in widths),
                *(_post_call(hidden, w) for w in post_worlds),
                _collapse_call(hidden),
                *(_post_collapse_call(hidden, w) for w in post_worlds),
                *(
                    _post_collapse_norm_call(hidden, self.rms_eps, w)
                    for w in post_worlds
                ),
            ]

        def bind() -> None:
            # The forward's cached kernels, as its lookups name them.
            device = torch.device("cuda", torch.cuda.current_device())
            if roce_spec is not None:
                if roce_spec.ring4:
                    _roce_wait_only(roce_spec)
                _project_roce(hidden, roce_spec, False, roce_spec.ring4)
                _project_roce(hidden, roce_spec, True, roce_spec.ring4)
                if block_spec is not None:
                    bind_two_step(block_spec)
                    _project_roce(hidden, block_spec, False, block_spec.ring4)
                    _project_roce(hidden, block_spec, True, block_spec.ring4)
                if hidden % BLOCK_H == 0 and (hidden // BLOCK_H) <= _device_sm_count(
                    device
                ):
                    for wb in (True, False):
                        _project_fused_norm_roce(
                            hidden,
                            roce_spec,
                            self.rms_eps,
                            wb,
                            roce_spec.ring4,
                        )
                    _fused_norm_ctrl(device)
            add_opts = (False, True) if _SP_LOCAL_SHARED_USED else (False,)
            for mode, world in entries:
                _project(hidden, mode, world)
                if mode in ("post_pre", "pre", "broadcast"):
                    _project_chunk(hidden, world, 1, mode)
                if mode == "post_pre":
                    _project(hidden, mode, world, True)
                    if _SP_LOCAL_SHARED_USED and world >= 4:
                        _project(hidden, mode, world, False, True)
                        _project(hidden, mode, world, True, True)
                    band_count = (
                        10
                        if hidden % (10 * 256) == 0
                        else (5 if hidden % (5 * 256) == 0 else 4)
                    )
                    if world >= 2 and (hidden // BLOCK_H) % band_count == 0:
                        _project_chunk(hidden, world, band_count)
                        for aux in (False, True):
                            for add in add_opts:
                                _project(hidden, mode, world, aux, add, band_count)
            for k in widths:
                _finalize(hidden, k, *mix)
                _finalize_sinkhorn(hidden, k, *mix)
                _finalize_prefill(hidden, k, *mix, True)
                _finalize_prefill(hidden, k, *mix, False)
            _finalize_norm(hidden, self.rms_eps)
            _finalize_norm(hidden, self.rms_eps, False)
            if hidden % BLOCK_H == 0 and (hidden // BLOCK_H) <= _device_sm_count(device):
                for mode in ("post_pre", "pre"):
                    for wb in (True, False):
                        _project_fused_norm(hidden, mode, self.rms_eps, wb)
                _fused_norm_ctrl(device)
            for w in post_worlds:
                _post(hidden, w)
                _post_collapse(hidden, w)
                _post_collapse_norm(hidden, self.rms_eps, w)
            _collapse(hidden)
            # The constant mixes, before any graph captures.
            _constant_mixes(
                get_current_vllm_config().scheduler_config.max_num_batched_tokens,
                device,
            )
            _sinkhorn_stream(device)
            _sinkhorn_events(device)
            _sinkhorn_scratch(hidden // BLOCK_H, _ASYNC_SINKHORN_MAX_ROWS, device)

        prepare.declare(calls, bind=bind)

    def pre(
        self,
        residual,
        fn,
        scale,
        base,
        norm,
        pre,
        *,
        previous_output=None,
        previous_post=None,
        previous_comb=None,
        aux_out: torch.Tensor | None = None,
        write_bf16: bool = True,
        out_buffers: tuple | None = None,
    ):
        """A sublayer entry: ``(streams, post-mix, combination, y, new pre-mix,
        y_mxfp8)``. ``y`` is the sublayer's normalized input and ``y_mxfp8`` its MXFP8
        cast (``linear.MXFP8Rows``), which the sublayer's block-32 projections read.
        With ``write_bf16=False``, the async-Sinkhorn norm skips writing BF16 ``y``
        while preserving ``y``'s address on ``y_mxfp8`` for ``provided_mxfp8``."""
        tokens, device = int(residual.shape[0]), residual.device
        previous_addend = None
        ready_bands = 0
        finish_tail = None
        roce_pending = None
        if isinstance(previous_output, DirectRocePending):
            if tokens <= DIRECT_ROCE_MAX_ROWS and residual.ndim == 3:
                roce_pending = previous_output
                previous_output = None
            else:
                previous_output = previous_output.materialize()
        elif isinstance(previous_output, RankOrderParts):
            # Added inside the projection kernel, in rank order.
            previous_addend = previous_output.addend
            ready_bands = previous_output.ready_bands
            finish_tail = previous_output.finish_tail
            previous_output = previous_output.packed
        if pre is None:
            pre = _constant_mixes(tokens, device)[0]
        unchanged = (
            previous_output is None and roce_pending is None and residual.ndim == 3
        )
        if out_buffers is not None:
            residual_out, post, comb, y, pre_out, y_mxfp8 = out_buffers
        else:
            residual_out = (
                None
                if unchanged
                else torch.empty(
                    (tokens, MULT, self.hidden_size), dtype=residual.dtype, device=device
                )
            )
            y = torch.empty(
                (tokens, self.hidden_size), dtype=residual.dtype, device=device
            )
            y_mxfp8 = empty_mxfp8(y)
            post = torch.empty((tokens, MULT), dtype=torch.float32, device=device)
            comb = torch.empty((tokens, MULT, MULT), dtype=torch.float32, device=device)
            pre_out = torch.empty((tokens, MULT), dtype=torch.float32, device=device)
        _mhc_pre(
            residual,
            fn,
            scale,
            base,
            norm,
            pre,
            residual_out,
            y,
            y_mxfp8.values,
            y_mxfp8.scales,
            post,
            comb,
            pre_out,
            self.rms_eps,
            self.hc_eps,
            self.iterations,
            previous_output,
            previous_post,
            previous_comb,
            aux_out,
            write_bf16=write_bf16,
            previous_addend=previous_addend,
            ready_bands=ready_bands,
            finish_tail=finish_tail,
            roce_pending=roce_pending,
        )
        return residual if unchanged else residual_out, post, comb, y, pre_out, y_mxfp8

    def post_pre(
        self,
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        norm,
        pre,
        *,
        aux_out: torch.Tensor | None = None,
        write_bf16: bool = True,
        out_buffers: tuple | None = None,
    ):
        return self.pre(
            residual,
            fn,
            scale,
            base,
            norm,
            pre,
            previous_output=x,
            previous_post=post,
            previous_comb=comb,
            aux_out=aux_out,
            write_bf16=write_bf16,
            out_buffers=out_buffers,
        )

    def post(self, x, residual, post, comb):
        if isinstance(x, DirectRocePending):
            x = x.materialize()
        if isinstance(x, RankOrderParts):
            x.finish()
            x = (
                x.sum()
                if x.addend is not None or x.packed.ndim != 3
                else x.packed
            )
        out = torch.empty_like(residual)
        _mhc_post(x, residual, post, comb, out)
        return out

    def post_collapse(
        self,
        x,
        residual,
        post,
        comb,
        pre: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The standalone ``post`` followed by ``collapse`` with ``pre`` (or the
        streams' mean when ``pre`` is None), into ``out`` when given, in one launch
        without materializing the ``[tokens, MULT, hidden]`` stream buffer."""
        if isinstance(x, DirectRocePending):
            x = x.materialize()
        if isinstance(x, RankOrderParts):
            x.finish()
            x = (
                x.sum()
                if x.addend is not None or x.packed.ndim != 3
                else x.packed
            )
        tokens, device = int(residual.shape[0]), residual.device
        if pre is None:
            pre = _constant_mixes(tokens, device)[1]
        if out is None:
            out = torch.empty(
                (tokens, self.hidden_size),
                dtype=residual.dtype,
                device=device,
            )
        _mhc_post_collapse(x, residual, post, comb, pre, out)
        return out

    def post_collapse_norm(
        self,
        x,
        residual,
        post,
        comb,
        pre: torch.Tensor | None,
        weight: torch.Tensor,
        eps: float | None = None,
        *,
        columns: torch.Tensor | None = None,
        column: int = -1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The standalone ``post`` followed by ``collapse`` (with optional sink
        detector ``column`` extraction) and ``RMSNorm`` with ``weight`` in one launch."""
        if isinstance(x, DirectRocePending):
            x = x.materialize()
        if isinstance(x, RankOrderParts):
            x.finish()
            x = (
                x.sum()
                if x.addend is not None or x.packed.ndim != 3
                else x.packed
            )
        tokens, device = int(residual.shape[0]), residual.device
        if pre is None:
            pre = _constant_mixes(tokens, device)[1]
        if out is None:
            out = torch.empty(
                (tokens, self.hidden_size),
                dtype=residual.dtype,
                device=device,
            )
        norm_eps = self.rms_eps if eps is None else eps
        _mhc_post_collapse_norm(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            norm_eps,
            out,
            columns=columns,
            column=column,
        )
        return out

    @staticmethod
    def cast_rows(rows: torch.Tensor) -> MXFP8Rows:
        """The MXFP8 cast of rows regrouped from an entry's ``y`` (a CED boundary's
        compact rows, prefill SP's gathered rows), for the projections that read it."""
        return cast_mxfp8(rows)

    def collapse(
        self,
        state: torch.Tensor,
        pre: torch.Tensor | None = None,
        columns: torch.Tensor | None = None,
        column: int = -1,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The streams' weighted sum with ``pre``, or their mean, into ``out``
        (contiguous [tokens, hidden]) when given; with ``columns`` ([tokens, MULT]
        FP32), also each stream's ``column``, in the same launch."""
        if pre is None:
            pre = _constant_mixes(int(state.shape[0]), state.device)[1]
        if out is None:
            out = torch.empty(
                (state.shape[0], state.shape[-1]),
                dtype=state.dtype,
                device=state.device,
            )
        if columns is None:
            _mhc_collapse(state, pre, out)
        else:
            _mhc_collapse_column(state, pre, out, columns, column)
        return out

    @classmethod
    def collapse_column_calls(
        cls, hidden: int, column: int, rms_eps: float | None = None
    ) -> list:
        """The declared calls of ``collapse`` and ``post_collapse_norm`` with
        ``columns`` for ``column``."""
        calls = [_collapse_call(hidden, column)]
        if rms_eps is not None:
            calls.extend(
                _post_collapse_norm_call(hidden, rms_eps, w, column)
                for w in cls._post_worlds()
            )
        return calls


__all__ = [
    "TileLangMHC",
    "async_sinkhorn",
    "wait_sinkhorn",
    "collapse_streams",
    "finalize",
    "post_collapse_norm_streams",
    "post_collapse_streams",
    "post_streams",
    "project_streams",
]
