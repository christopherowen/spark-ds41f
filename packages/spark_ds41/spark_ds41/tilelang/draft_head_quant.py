# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafter MXFP4 LM head and per-row 1x32 MXFP8 Markov projection for SM121.

This module provides load-time quantization and SM121 block-scaled MMA kernels
used exclusively by the DSpark drafter when ``SPARK_DS41F_DRAFT_HEAD4=1`` or
``SPARK_DS41F_DRAFT_MARKOV8=1`` are enabled:

- ``quantize_bf16_to_mxfp4_mse_kernel`` / ``quantize_packed_bf16_to_mxfp4_mse_kernel``:
  Chunked (2048 rows/chunk, <20 MB peak scratch) load-time MSE-optimal
  ``{e0, e0 - 1}`` MXFP4 quantizer writing directly into TMA tile-major
  ``[n_blocks * k_full, 64, 64]`` packed E2M1 tiles and ``[N, K // 128]``
  uint32 UE8M0 scale words. NEVER mutates ``target_model.lm_head``.
- ``mxfp4_draft_lm_head_kernel``:
  SM121 ``T.mma_gemm_blockscaled`` (``mxf8f6f4``) with ``block_N = 64``
  (required since DeepSeek-V4.1 TP4 ``V_local = 32320 = 505 * 64`` is NOT
  divisible by 128), ``block_M in {16, 32, 64}``, ``block_K = 128``, and
  TMA weight loads using ``eviction_policy="evict_first"``.
- ``DraftMarkovMXFP8`` / ``mxfp8_markov_gemm_kernel``:
  Load-time 1x32 per-row UE8M0 MXFP8 quantization for ``markov_w2`` (8.53 MB
  per TP4 rank, L2-resident across sequential Markov steps) and SM121
  block-scaled MXFP8 GEMM with per-row ``SFB[row, word]``.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations eagerly.
import os
from typing import Any

import tilelang
import tilelang.language as T
import torch
from torch import nn

from . import pdl, prepare
from .gemm import SF_BLOCK, SF_WORD_K, scale_words

DRAFT_HEAD4_BLOCK_N = 64
DRAFT_HEAD4_BLOCK_K = 128
DRAFT_HEAD4_ROW_TILES = (16, 32, 64)
DRAFT_MARKOV8_BLOCK_N = 64
DRAFT_MARKOV8_BLOCK_K = 128
DRAFT_MARKOV8_ROW_TILES = (16, 32)
QUANT_CHUNK_ROWS = 2048


def is_draft_head4_enabled() -> bool:
    """Whether the drafter MXFP4 LM head is enabled (default off)."""
    return os.environ.get("SPARK_DS41F_DRAFT_HEAD4", "0").strip() == "1"


def is_draft_markov8_enabled() -> bool:
    """Whether the drafter 1x32 MXFP8 Markov W2 projection is enabled (default off)."""
    return os.environ.get("SPARK_DS41F_DRAFT_MARKOV8", "0").strip() == "1"


def draft_head4_row_tile(rows: int) -> int:
    """Smallest token tile in {16, 32, 64} covering ``rows`` (64 beyond)."""
    for bm in DRAFT_HEAD4_ROW_TILES:
        if rows <= bm:
            return bm
    return DRAFT_HEAD4_ROW_TILES[-1]


def draft_markov8_row_tile(rows: int) -> int:
    """Smallest token tile in {16, 32} covering ``rows`` (32 beyond)."""
    for bm in DRAFT_MARKOV8_ROW_TILES:
        if rows <= bm:
            return bm
    return DRAFT_MARKOV8_ROW_TILES[-1]


_MXFP4_MSE_HEADER = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint8_t dsv41_dhq_e2m1x2(float v0, float v1) {
  unsigned int packed;
  asm("{\n"
      ".reg .b8 b;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
      "cvt.u32.u8 %0, b;\n"
      "}"
      : "=r"(packed)
      : "f"(v0), "f"(v1));
  return (uint8_t)packed;
}

__device__ __forceinline__ float dsv41_dhq_e2m1_dequant(uint8_t nib) {
  const int sign = (nib >> 3) & 1;
  const int mag = nib & 7;
  constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float val = kLut[mag];
  return sign ? -val : val;
}

__device__ __forceinline__ float dsv41_dhq_warp_max(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float dsv41_dhq_warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

template <int BLOCK_N, bool TILED, bool NAIVE_E0>
__device__ __forceinline__ void dsv41_dhq_quant_128_group(
    float x,
    int row_abs,
    int kb,
    int k_full,
    int tx,
    uint8_t* __restrict__ out_q,
    uint32_t* __restrict__ out_sf_words,
    uint8_t* __restrict__ s_exp) {
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const float xf = isfinite(x) ? x : 0.0f;
  const float amax = dsv41_dhq_warp_max(fabsf(xf));

  // Standard max-fit UE8M0 exponent e0: 6 * 2^(e0 - 127) >= amax.
  const float v = fmaxf(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f);
  const uint32_t bits = __float_as_uint(v);
  int e0 = (int)((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
  if (e0 < 1) e0 = 1;
  if (e0 > 253) e0 = 253;

  int e_best = e0;
  if constexpr (!NAIVE_E0) {
    const int e1 = (e0 > 1) ? (e0 - 1) : 1;
    const float s0 = __uint_as_float((uint32_t)e0 << 23);
    const float inv0 = __uint_as_float((uint32_t)(254 - e0) << 23);
    const uint8_t q0 = dsv41_dhq_e2m1x2(xf * inv0, 0.0f) & 0xFu;
    const float d0 = xf - dsv41_dhq_e2m1_dequant(q0) * s0;
    const float mse0 = dsv41_dhq_warp_sum(d0 * d0);

    const float s1 = __uint_as_float((uint32_t)e1 << 23);
    const float inv1 = __uint_as_float((uint32_t)(254 - e1) << 23);
    const uint8_t q1 = dsv41_dhq_e2m1x2(xf * inv1, 0.0f) & 0xFu;
    const float d1 = xf - dsv41_dhq_e2m1_dequant(q1) * s1;
    const float mse1 = dsv41_dhq_warp_sum(d1 * d1);

    if (mse1 < mse0) {
      e_best = e1;
    }
  }

  const float inv_best = __uint_as_float((uint32_t)(254 - e_best) << 23);
  const float sx = xf * inv_best;
  const float sx_odd = __shfl_down_sync(0xffffffffu, sx, 1);
  if ((lane & 1) == 0) {
    const uint8_t packed = dsv41_dhq_e2m1x2(sx, sx_odd);
    const int byte_col = warp_id * 16 + (lane >> 1);
    if constexpr (TILED) {
      const long long tile_idx = (long long)(row_abs / BLOCK_N) * k_full + kb;
      const int row_in_tile = row_abs % BLOCK_N;
      out_q[(tile_idx * BLOCK_N + row_in_tile) * 64LL + byte_col] = packed;
    } else {
      out_q[(long long)row_abs * ((long long)k_full * 64LL) + (long long)kb * 64LL + byte_col] = packed;
    }
  }
  if (lane == 0) {
    s_exp[warp_id] = (uint8_t)e_best;
  }
  __syncthreads();
  if (tx == 0) {
    out_sf_words[(long long)row_abs * k_full + kb] =
        (uint32_t)s_exp[0] |
        ((uint32_t)s_exp[1] << 8) |
        ((uint32_t)s_exp[2] << 16) |
        ((uint32_t)s_exp[3] << 24);
  }
}

template <int K, int BLOCK_N, bool TILED, bool NAIVE_E0>
__device__ __forceinline__ void dsv41_dhq_quant_bf16_row(
    const void* __restrict__ w_ptr,
    uint8_t* __restrict__ out_q,
    uint32_t* __restrict__ out_sf_words,
    int local_row,
    int row_offset,
    int kb,
    int tx,
    uint8_t* __restrict__ s_exp) {
  constexpr int K_FULL = K / 128;
  const __nv_bfloat16* row_ptr =
      reinterpret_cast<const __nv_bfloat16*>(w_ptr) + (long long)local_row * K;
  const float x = __bfloat162float(row_ptr[kb * 128 + tx]);
  dsv41_dhq_quant_128_group<BLOCK_N, TILED, NAIVE_E0>(
      x, row_offset + local_row, kb, K_FULL, tx, out_q, out_sf_words, s_exp);
}

template <int K, int BLOCK_N, bool TILED, bool NAIVE_E0>
__device__ __forceinline__ void dsv41_dhq_quant_packed_bf16_row(
    const uint8_t* __restrict__ values,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    uint8_t* __restrict__ out_q,
    uint32_t* __restrict__ out_sf_words,
    int local_row,
    int row_offset,
    int kb,
    int base,
    int tx,
    uint16_t* __restrict__ s_bits,
    uint8_t* __restrict__ s_exp) {
  constexpr int K_FULL = K / 128;
  constexpr int ROW_BYTES = K + K / 2;
  const int row_abs = row_offset + local_row;
  const uint8_t* row_vals = values + (long long)row_abs * ROW_BYTES;
  const uint8_t* codes_ptr = row_vals + K;
  const int half_idx = tx & 63;
  const bool hi_half = tx >= 64;
  const uint8_t cbyte = codes_ptr[kb * 64 + half_idx];
  const int code = hi_half ? ((int)cbyte >> 4) : ((int)cbyte & 0xF);
  const int low = (int)row_vals[kb * 128 + tx];
  const int exp = (code == 0) ? 0 : (code + base - 1);
  s_bits[tx] = (uint16_t)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  __syncthreads();

  const int exc_lo = row_offsets[row_abs];
  const int exc_hi = row_offsets[row_abs + 1];
  const int col_lo = kb * 128;
  const int col_hi = col_lo + 128;
  for (int e = exc_lo + tx; e < exc_hi; e += 128) {
    const int entry = exception_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    if (col >= col_lo && col < col_hi) {
      s_bits[col - col_lo] = (uint16_t)(entry & 0xFFFF);
    }
  }
  __syncthreads();

  const float x = __bfloat162float(__ushort_as_bfloat16(s_bits[tx]));
  dsv41_dhq_quant_128_group<BLOCK_N, TILED, NAIVE_E0>(
      x, row_abs, kb, K_FULL, tx, out_q, out_sf_words, s_exp);
}

template <int K>
__device__ __forceinline__ void dsv41_dhq_unpack_packed_bf16_row(
    const uint8_t* __restrict__ values,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    void* __restrict__ out_bf16_ptr,
    int local_row,
    int row_offset,
    int base,
    int tx) {
  constexpr int ROW_BYTES = K + K / 2;
  const int row_abs = row_offset + local_row;
  const uint8_t* row_vals = values + (long long)row_abs * ROW_BYTES;
  const uint8_t* codes_ptr = row_vals + K;
  uint16_t* dst =
      reinterpret_cast<uint16_t*>(out_bf16_ptr) + (long long)local_row * K;
  const int half_idx = tx & 63;
  const bool hi_half = tx >= 64;
  for (int g = 0; g < K / 128; ++g) {
    const uint8_t cbyte = codes_ptr[g * 64 + half_idx];
    const int code = hi_half ? ((int)cbyte >> 4) : ((int)cbyte & 0xF);
    const int low = (int)row_vals[g * 128 + tx];
    const int exp = (code == 0) ? 0 : (code + base - 1);
    dst[g * 128 + tx] = (uint16_t)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  }
  __syncthreads();
  const int exc_lo = row_offsets[row_abs];
  const int exc_hi = row_offsets[row_abs + 1];
  for (int e = exc_lo + tx; e < exc_hi; e += 128) {
    const int entry = exception_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    if (col < K) {
      dst[col] = (uint16_t)(entry & 0xFFFF);
    }
  }
}
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def quantize_bf16_to_mxfp4_mse_kernel(
    K: int,
    block_N: int = DRAFT_HEAD4_BLOCK_N,
    *,
    tiled: bool = True,
    naive_e0: bool = False,
):
    """Quantize BF16 rows ``[M_chunk, K]`` to MSE-optimal ``{e0, e0-1}`` MXFP4."""
    assert K > 0 and K % 128 == 0
    k_full = K // 128
    M_chunk = T.dynamic("M_chunk")
    N_total = T.dynamic("N_total")
    out_q_len = T.dynamic("out_q_len")
    tiled_flag = "true" if tiled else "false"
    naive_flag = "true" if naive_e0 else "false"

    @T.prim_func
    def quantize_bf16_mxfp4(
        W: T.Tensor((M_chunk, K), T.bfloat16),
        out_q: T.Tensor((out_q_len,), T.uint8),
        out_sf_words: T.Tensor((N_total, k_full), T.uint32),
        row_offset: T.int32,
    ):
        with T.Kernel(k_full, M_chunk, threads=128) as (kb, local_row):
            T.import_source(_MXFP4_MSE_HEADER)
            s_exp = T.alloc_shared((4,), T.uint8)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"dsv41_dhq_quant_bf16_row<{K}, {block_N}, {tiled_flag}, {naive_flag}>",
                T.address_of(W[0, 0]),
                T.address_of(out_q[0]),
                T.address_of(out_sf_words[0, 0]),
                local_row,
                row_offset,
                kb,
                tx,
                T.address_of(s_exp[0]),
            )

    return quantize_bf16_mxfp4


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def quantize_packed_bf16_to_mxfp4_mse_kernel(
    K: int,
    block_N: int = DRAFT_HEAD4_BLOCK_N,
    *,
    tiled: bool = True,
    naive_e0: bool = False,
):
    """Quantize 12-bit packed BF16 rows directly to MSE-optimal ``{e0, e0-1}`` MXFP4
    with zero intermediate BF16 scratch."""
    assert K > 0 and K % 128 == 0
    k_full = K // 128
    row_bytes = K + K // 2
    M_chunk = T.dynamic("M_chunk")
    N_total = T.dynamic("N_total")
    E = T.dynamic("E")
    out_q_len = T.dynamic("out_q_len")
    tiled_flag = "true" if tiled else "false"
    naive_flag = "true" if naive_e0 else "false"

    @T.prim_func
    def quantize_packed_bf16_mxfp4(
        values: T.Tensor((N_total, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N_total + 1,), T.int32),
        out_q: T.Tensor((out_q_len,), T.uint8),
        out_sf_words: T.Tensor((N_total, k_full), T.uint32),
        exponent_base: T.int32,
        row_offset: T.int32,
        chunk_rows: T.int32,
    ):
        with T.Kernel(k_full, chunk_rows, threads=128) as (kb, local_row):
            T.import_source(_MXFP4_MSE_HEADER)
            s_bits = T.alloc_shared((128,), T.uint16)
            s_exp = T.alloc_shared((4,), T.uint8)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"dsv41_dhq_quant_packed_bf16_row<{K}, {block_N}, {tiled_flag}, {naive_flag}>",
                T.address_of(values[0, 0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(out_q[0]),
                T.address_of(out_sf_words[0, 0]),
                local_row,
                row_offset,
                kb,
                exponent_base,
                tx,
                T.address_of(s_bits[0]),
                T.address_of(s_exp[0]),
            )

    return quantize_packed_bf16_mxfp4


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def unpack_packed_bf16_chunk_kernel(K: int):
    """Unpack ``M_chunk`` rows from a 12-bit packed BF16 weight into BF16."""
    assert K > 0 and K % 128 == 0
    row_bytes = K + K // 2
    N_total = T.dynamic("N_total")
    M_chunk = T.dynamic("M_chunk")
    E = T.dynamic("E")

    @T.prim_func
    def unpack_packed_bf16_chunk(
        values: T.Tensor((N_total, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N_total + 1,), T.int32),
        out_bf16: T.Tensor((M_chunk, K), T.bfloat16),
        exponent_base: T.int32,
        row_offset: T.int32,
    ):
        with T.Kernel(M_chunk, threads=128) as (local_row,):
            T.import_source(_MXFP4_MSE_HEADER)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"dsv41_dhq_unpack_packed_bf16_row<{K}>",
                T.address_of(values[0, 0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(out_bf16[0, 0]),
                local_row,
                row_offset,
                exponent_base,
                tx,
            )

    return unpack_packed_bf16_chunk


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def mxfp4_draft_lm_head_kernel(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = DRAFT_HEAD4_BLOCK_N,
    block_K: int = DRAFT_HEAD4_BLOCK_K,
    num_stages: int = 3,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    eviction_policy: str | None = "evict_first",
):
    """SM121 ``mxf8f6f4`` block-scaled GEMM for the MXFP4 drafter LM head:
    ``C[M, N] = (A * SFA) @ (B * SFB)^T``.

    Uses ``block_N = 64`` (DeepSeek-V4.1 TP4 ``V_local = 32320 = 505 * 64``) and
    TMA ``eviction_policy="evict_first"`` so streamed LM-head weights do not
    evict the L2-resident Markov table or drafter KV cache.
    """
    assert block_K == 128 and K % block_K == 0
    assert N % block_N == 0 and block_N % 32 == 0
    assert block_M in (16, 32, 64)
    assert threads >= 32 and threads % 32 == 0
    n_blocks = N // block_N
    k_full = K // block_K
    stages = min(num_stages, max(k_full, 2))
    assert stages >= 2
    sf_words = scale_words(K)
    row_segments = block_K // 16  # 8 x 16B cp.async segments per A row
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    sfb_copies = tilelang.cdiv(block_N, threads)
    b_shape = (n_blocks * k_full, block_N, block_K)
    M = T.dynamic("M")

    @T.macro
    def load_k_tile(A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared, loaded, bx, by, tx, ko, s):
        tile = bx * k_full + ko
        T.tma_copy(
            B[tile : tile + 1, 0:block_N, 0:block_K],
            B_shared[s : s + 1, :, :],
            barrier=loaded[s],
            eviction_policy=eviction_policy,
        )
        if tx < 32:
            T.barrier_arrive(loaded[s])
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments:
                r = e // row_segments
                seg = e % row_segments
                m_idx = T.min(by * block_M + r, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(A_shared[s, r, seg * 16], "w", 16),
                    T.access_ptr(A[m_idx, ko * block_K + seg * 16], "r", 16),
                    16,
                )
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                m_idx = T.min(by * block_M + i, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[m_idx, ko], "r", 1),
                    1,
                )
        for c in T.unroll(sfb_copies):
            j = c * threads + tx
            if j < block_N:
                T.ptx_cp_async(
                    T.access_ptr(SFB_shared[s, j, 0], "w", 1),
                    T.access_ptr(SFB[bx * block_N + j, ko], "r", 1),
                    1,
                )
        T.ptx_commit_group()

    @T.macro
    def k_step(
        A,
        SFA,
        B,
        SFB,
        A_shared,
        B_shared,
        SFA_shared,
        SFB_shared,
        loaded,
        bx,
        by,
        tx,
        C_local,
        ko,
        s,
        phase,
        nxt_s,
        do_load,
        max_ko,
    ):
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_full:
                load_k_tile(
                    A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, nxt, nxt_s,
                )
            elif nxt < k_full:
                load_k_tile(
                    A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, nxt, nxt_s,
                )
        T.barrier_wait(loaded[s], phase)
        if do_load:
            if max_nxt < k_full:
                T.ptx_wait_group(stages - 1)
            elif nxt < k_full:
                T.ptx_wait_group(stages - 1)
            else:
                T.ptx_wait_group(k_full - 1 - max_ko)
        else:
            T.ptx_wait_group(k_full - 1 - max_ko)
        T.sync_threads()
        T.mma_gemm_blockscaled(
            A_shared[s, :, :],
            B_shared[s, :, :],
            C_local,
            SFA_shared[s, :, :],
            SFB_shared[s, :, :],
            transpose_B=True,
            k_start=0,
            sf_a_granularity_k=SF_BLOCK,
            sf_b_granularity_k=SF_BLOCK,
        )

    @T.prim_func
    def mxfp4_draft_lm_head(
        A: T.Tensor((M, K), T.float8_e4m3fn),
        SFA: T.Tensor((M, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB: T.Tensor((N, sf_words), T.uint32),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(n_blocks, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K), T.float4_e2m1_unpacked
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                T.clear(C_local)
                for p in T.unroll(stages - 1):
                    if p < k_full:
                        load_k_tile(
                            A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                            loaded, bx, by, tx, p, p,
                        )
                period = 2 * stages
                full_groups = k_full // period
                rem = k_full % period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            max_ko = (full_groups - 1) * period + ko_inner
                            k_step(
                                A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                                loaded, bx, by, tx, C_local, ko,
                                ko_inner % stages, ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                        loaded, bx, by, tx, C_local, ko,
                        ko % stages, (ko // stages) % 2,
                        (ko + stages - 1) % stages, ko + stages - 1 < k_full, ko,
                    )
                for i, j in T.Parallel(block_M, block_N):
                    m_out = by * block_M + i
                    if m_out < M:
                        C[m_out, bx * block_N + j] = T.cast(C_local[i, j], out_dtype)

    return mxfp4_draft_lm_head


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def mxfp8_markov_gemm_kernel(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = DRAFT_MARKOV8_BLOCK_N,
    block_K: int = DRAFT_MARKOV8_BLOCK_K,
    num_stages: int = 2,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-row 1x32 UE8M0 MXFP8 GEMM for DSpark ``markov_w2`` (L2-resident).

    Unlike dense 32x32 block-scale ``mxfp8_gemm``, ``SFB`` has one packed UE8M0
    word per output row per 128 K columns (``[N, K // 128]`` uint32).
    """
    assert K % block_K == 0 and block_K % 64 == 0
    assert N % block_N == 0
    k_blocks = K // block_K
    stages = min(num_stages, max(k_blocks, 1))
    sf_words = scale_words(K)
    block_words = tilelang.cdiv(block_K + block_K % SF_WORD_K, SF_WORD_K)
    M = T.dynamic("M")

    @T.prim_func
    def mxfp8_markov_gemm(
        A: T.Tensor((M, K), T.float8_e4m3fn),
        B: T.Tensor((N, K), T.float8_e4m3fn),
        SFA: T.Tensor((M, sf_words), T.uint32),
        SFB: T.Tensor((N, sf_words), T.uint32),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            A_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((block_N, block_K), T.float8_e4m3fn)
            SFA_shared = T.alloc_shared((block_M, block_words), T.uint32)
            SFB_shared = T.alloc_shared((block_N, block_words), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for ko in (
                T.serial(k_blocks)
                if stages <= 1
                else T.Pipelined(k_blocks, num_stages=stages)
            ):
                for i, k in T.Parallel(block_M, block_K):
                    A_shared[i, k] = A[
                        T.min(by * block_M + i, M - 1), ko * block_K + k
                    ]
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                word0 = ko * block_K // SF_WORD_K
                for i, w in T.Parallel(block_M, block_words):
                    SFA_shared[i, w] = SFA[
                        T.min(by * block_M + i, M - 1),
                        T.min(word0 + w, sf_words - 1),
                    ]
                for j, w in T.Parallel(block_N, block_words):
                    SFB_shared[j, w] = SFB[
                        T.min(bx * block_N + j, N - 1),
                        T.min(word0 + w, sf_words - 1),
                    ]
                T.mma_gemm_blockscaled(
                    A_shared,
                    B_shared,
                    C_local,
                    SFA_shared,
                    SFB_shared,
                    transpose_B=True,
                    k_start=ko * block_K % SF_WORD_K,
                    sf_a_granularity_k=SF_BLOCK,
                    sf_b_granularity_k=SF_BLOCK,
                )
            for i, j in T.Parallel(block_M, block_N):
                m_out = by * block_M + i
                if m_out < M:
                    C[m_out, bx * block_N + j] = T.cast(C_local[i, j], out_dtype)

    return mxfp8_markov_gemm


def quantize_bf16_to_mxfp4_mse(
    weight: torch.Tensor,
    *,
    block_N: int = DRAFT_HEAD4_BLOCK_N,
    tiled: bool = True,
    naive_e0: bool = False,
    chunk_rows: int = QUANT_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16 CUDA tensor ``[N, K]`` to MSE-optimal ``{e0, e0-1}``
    MXFP4 in ``chunk_rows``-row chunks (0 extra full-weight scratch).

    Returns ``(q_packed, sf_words)`` where:
    - When ``tiled=True``: ``q_packed`` has shape ``(N // block_N * (K // 128), block_N, 64)``
      dtype ``torch.int8`` (TMA tile-major layout for ``mxfp4_draft_lm_head_kernel``).
    - When ``tiled=False``: ``q_packed`` has shape ``(N, K // 2)`` dtype ``torch.uint8``.
    - ``sf_words`` has shape ``(N, K // 128)`` dtype ``torch.uint32``.
    """
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError(
            f"Expected 2D CUDA bfloat16 weight, got {tuple(weight.shape)} {weight.dtype}"
        )
    n, k = map(int, weight.shape)
    if k % 128 != 0 or (tiled and n % block_N != 0):
        raise ValueError(
            f"Expected K%128==0 and N%{block_N}==0 (when tiled), got {(n, k)}"
        )
    device = weight.device
    k_full = k // 128
    out_q_flat = torch.empty(n * (k // 2), dtype=torch.uint8, device=device)
    out_sf_words = torch.empty((n, k_full), dtype=torch.uint32, device=device)
    kernel = quantize_bf16_to_mxfp4_mse_kernel(
        k, block_N=block_N, tiled=tiled, naive_e0=naive_e0
    )
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        chunk = weight[start:end]
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        kernel(chunk, out_q_flat, out_sf_words, start)
    if tiled:
        n_blocks = n // block_N
        q_out = out_q_flat.view(torch.int8).view(n_blocks * k_full, block_N, 64)
    else:
        q_out = out_q_flat.view(n, k // 2)
    return q_out, out_sf_words


def quantize_layer_to_mxfp4_mse(
    layer: nn.Module,
    *,
    block_N: int = DRAFT_HEAD4_BLOCK_N,
    chunk_rows: int = QUANT_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Quantize a target ``ParallelLMHead`` (packed 12-bit BF16 OR plain BF16)
    into TMA-tiled MSE-optimal MXFP4 without EVER mutating ``layer``.

    Returns ``(q_tiles_int8, sf_words_u32, N, K)``.
    """
    if hasattr(layer, "packed_bf16_exponent_base"):
        values = layer.weight
        n = int(values.shape[0])
        k = int(layer.packed_bf16_in_features)
        if k % 128 != 0 or n % block_N != 0:
            raise ValueError(
                f"Packed LM head shape {(n, k)} must satisfy N%{block_N}==0 and K%128==0"
            )
        device = values.device
        k_full = k // 128
        n_blocks = n // block_N
        out_q_flat = torch.empty(n * (k // 2), dtype=torch.uint8, device=device)
        out_sf_words = torch.empty((n, k_full), dtype=torch.uint32, device=device)
        kernel = quantize_packed_bf16_to_mxfp4_mse_kernel(
            k, block_N=block_N, tiled=True, naive_e0=False
        )
        exc_entries = layer.weight_exception_entries
        row_offsets = layer.weight_row_offsets
        base = int(layer.packed_bf16_exponent_base)
        for start in range(0, n, chunk_rows):
            count = min(chunk_rows, n - start)
            kernel(
                values,
                exc_entries,
                row_offsets,
                out_q_flat,
                out_sf_words,
                base,
                start,
                count,
            )
        q_tiles = out_q_flat.view(torch.int8).view(n_blocks * k_full, block_N, 64)
        return q_tiles, out_sf_words, n, k

    weight = layer.weight
    if weight.dtype != torch.bfloat16:
        raise TypeError(
            f"Unsupported draft LM head weight dtype {weight.dtype} for MXFP4"
        )
    q_tiles, out_sf_words = quantize_bf16_to_mxfp4_mse(
        weight, block_N=block_N, tiled=True, naive_e0=False, chunk_rows=chunk_rows
    )
    return q_tiles, out_sf_words, int(weight.shape[0]), int(weight.shape[1])


def quantize_layer_to_mxfp8_row(
    layer: nn.Module,
    *,
    chunk_rows: int = QUANT_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Quantize ``markov_w2`` (packed 12-bit BF16 OR plain BF16) to 1x32 per-row
    UE8M0 MXFP8 in ``chunk_rows``-row chunks without mutating ``layer``.

    Returns ``(w_fp8 [N, K], sf_words [N, K // 128] uint32, N, K)``.
    """
    if hasattr(layer, "packed_bf16_exponent_base"):
        values = layer.weight
        n = int(values.shape[0])
        k = int(layer.packed_bf16_in_features)
        device = values.device
        sf_w = scale_words(k)
        w_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
        sf_bytes = torch.empty((n, 4 * sf_w), dtype=torch.uint8, device=device)
        chunk_buf = torch.empty(
            (min(chunk_rows, n), k), dtype=torch.bfloat16, device=device
        )
        unpack_k = unpack_packed_bf16_chunk_kernel(k)
        exc_entries = layer.weight_exception_entries
        row_offsets = layer.weight_row_offsets
        base = int(layer.packed_bf16_exponent_base)
        for start in range(0, n, chunk_rows):
            count = min(chunk_rows, n - start)
            sub = chunk_buf[:count]
            unpack_k(values, exc_entries, row_offsets, sub, base, start)
            pdl.per_token_cast(
                sub,
                "e4m3",
                SF_BLOCK,
                round_sf=True,
                use_packed_ue8m0=True,
                out=(w_fp8[start : start + count], sf_bytes[start : start + count]),
            )
        del chunk_buf
        return w_fp8, sf_bytes.view(torch.uint32), n, k

    weight = layer.weight
    if weight.dtype != torch.bfloat16:
        raise TypeError(
            f"Unsupported Markov W2 weight dtype {weight.dtype} for MXFP8"
        )
    n, k = map(int, weight.shape)
    device = weight.device
    sf_w = scale_words(k)
    w_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
    sf_bytes = torch.empty((n, 4 * sf_w), dtype=torch.uint8, device=device)
    for start in range(0, n, chunk_rows):
        count = min(chunk_rows, n - start)
        sub = weight[start : start + count]
        if not sub.is_contiguous():
            sub = sub.contiguous()
        pdl.per_token_cast(
            sub,
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(w_fp8[start : start + count], sf_bytes[start : start + count]),
        )
    return w_fp8, sf_bytes.view(torch.uint32), n, k


class DraftLMHeadMXFP4:
    """Drafter-owned MXFP4 copy of the LM head attached to ``draft_model._draft_lm_head_mxfp4``."""

    def __init__(
        self,
        q_tiles: torch.Tensor,
        sf_words: torch.Tensor,
        n: int,
        k: int,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        max_rows: int = 128,
        block_N: int = DRAFT_HEAD4_BLOCK_N,
    ) -> None:
        self.q_tiles = q_tiles
        self.sf_words = sf_words
        self.n = int(n)
        self.k = int(k)
        self.out_dtype = out_dtype
        self.block_N = int(block_N)
        self.device = q_tiles.device
        self._max_rows = max(int(max_rows), 16)
        self._kernels: dict[int, Any] = {}
        self._act_q: torch.Tensor | None = None
        self._act_sf: torch.Tensor | None = None
        self._out_buf: torch.Tensor | None = None
        # Pre-allocate fixed scratch buffers up front for CUDA-graph safety.
        self._ensure_scratch(self._max_rows)

    @property
    def out_features(self) -> int:
        return self.n

    @property
    def in_features(self) -> int:
        return self.k

    def nbytes(self) -> int:
        return int(self.q_tiles.numel() * self.q_tiles.element_size()) + int(
            self.sf_words.numel() * self.sf_words.element_size()
        )

    def __call__(
        self, x: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.project(x, out=out)

    @classmethod
    def from_bf16_weight(
        cls,
        weight: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        max_rows: int = 128,
        chunk_rows: int = QUANT_CHUNK_ROWS,
    ) -> "DraftLMHeadMXFP4":
        q_tiles, sf_words = quantize_bf16_to_mxfp4_mse(
            weight,
            block_N=DRAFT_HEAD4_BLOCK_N,
            tiled=True,
            naive_e0=False,
            chunk_rows=chunk_rows,
        )
        return cls(
            q_tiles,
            sf_words,
            int(weight.shape[0]),
            int(weight.shape[1]),
            out_dtype=out_dtype,
            max_rows=max_rows,
            block_N=DRAFT_HEAD4_BLOCK_N,
        )

    @classmethod
    def from_lm_head(
        cls,
        lm_head: nn.Module,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        max_rows: int = 128,
        chunk_rows: int = QUANT_CHUNK_ROWS,
    ) -> "DraftLMHeadMXFP4":
        q_tiles, sf_words, n, k = quantize_layer_to_mxfp4_mse(
            lm_head, block_N=DRAFT_HEAD4_BLOCK_N, chunk_rows=chunk_rows
        )
        return cls(
            q_tiles,
            sf_words,
            n,
            k,
            out_dtype=out_dtype,
            max_rows=max_rows,
            block_N=DRAFT_HEAD4_BLOCK_N,
        )

    def declare_kernels(self) -> None:
        from .linear import _warm_casts

        tl_out = T.bfloat16 if self.out_dtype == torch.bfloat16 else T.float32
        calls = [
            prepare.call(
                mxfp4_draft_lm_head_kernel,
                self.n,
                self.k,
                block_M=bm,
                block_N=self.block_N,
                block_K=DRAFT_HEAD4_BLOCK_K,
                out_dtype=tl_out,
                eviction_policy="evict_first",
            )
            for bm in DRAFT_HEAD4_ROW_TILES
        ]

        def bind() -> None:
            for bm, entry in zip(DRAFT_HEAD4_ROW_TILES, calls):
                self._kernels[bm] = prepare.launch(entry)

        k = self.k
        prepare.declare(
            lambda: calls,
            bind=bind,
            warm=lambda: _warm_casts(k),
        )

    def _get_kernel(self, bm: int) -> Any:
        kern = self._kernels.get(bm)
        if kern is None:
            tl_out = T.bfloat16 if self.out_dtype == torch.bfloat16 else T.float32
            kern = mxfp4_draft_lm_head_kernel(
                self.n,
                self.k,
                block_M=bm,
                block_N=self.block_N,
                block_K=DRAFT_HEAD4_BLOCK_K,
                out_dtype=tl_out,
                eviction_policy="evict_first",
            )
            self._kernels[bm] = kern
        return kern

    def _ensure_scratch(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cap = max(rows, self._max_rows)
        sf_w = scale_words(self.k)
        if self._act_q is None or self._act_q.shape[0] < rows:
            self._act_q = torch.empty(
                (cap, self.k), dtype=torch.float8_e4m3fn, device=self.device
            )
            self._act_sf = torch.empty(
                (cap, 4 * sf_w), dtype=torch.uint8, device=self.device
            )
            self._out_buf = torch.empty(
                (cap, self.n), dtype=self.out_dtype, device=self.device
            )
        assert self._act_sf is not None and self._out_buf is not None
        return self._act_q[:rows], self._act_sf[:rows], self._out_buf[:rows]

    def project(
        self, x: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Project ``x[M, K]`` BF16 through the MXFP4 draft head -> ``[M, N]``."""
        if not x.is_contiguous():
            x = x.contiguous()
        rows = int(x.shape[0])
        act_q, act_sf, out_scratch = self._ensure_scratch(rows)
        dst = out if out is not None else out_scratch
        if rows == 0:
            return dst
        pdl.per_token_cast(
            x,
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(act_q, act_sf),
        )
        bm = draft_head4_row_tile(rows)
        self._get_kernel(bm)(
            act_q,
            act_sf.view(torch.uint32),
            self.q_tiles,
            self.sf_words,
            dst,
        )
        return dst


class DraftMarkovMXFP8:
    """Drafter-owned 1x32 per-row UE8M0 MXFP8 copy of ``markov_w2`` (L2-resident)."""

    def __init__(
        self,
        w_fp8: torch.Tensor,
        sf_words: torch.Tensor,
        n: int,
        k: int,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        max_rows: int = 32,
        block_N: int = DRAFT_MARKOV8_BLOCK_N,
    ) -> None:
        self.w_fp8 = w_fp8
        self.sf_words = sf_words
        self.n = int(n)
        self.k = int(k)
        self.out_dtype = out_dtype
        self.block_N = int(block_N)
        self.device = w_fp8.device
        self._max_rows = max(int(max_rows), 16)
        self._kernels: dict[int, Any] = {}
        self._act_q: torch.Tensor | None = None
        self._act_sf: torch.Tensor | None = None
        self._out_buf: torch.Tensor | None = None
        # Pre-allocate fixed scratch buffers up front for CUDA-graph safety.
        self._ensure_scratch(self._max_rows)

    @property
    def out_features(self) -> int:
        return self.n

    @property
    def in_features(self) -> int:
        return self.k

    def nbytes(self) -> int:
        return int(self.w_fp8.numel() * self.w_fp8.element_size()) + int(
            self.sf_words.numel() * self.sf_words.element_size()
        )

    def __call__(
        self, x: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.project(x, out=out)

    @classmethod
    def from_markov_w2(
        cls,
        markov_w2: nn.Module | torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        max_rows: int = 32,
        chunk_rows: int = QUANT_CHUNK_ROWS,
    ) -> "DraftMarkovMXFP8":
        if isinstance(markov_w2, torch.Tensor):
            dummy = nn.Module()
            dummy.register_buffer("weight", markov_w2)
            markov_w2 = dummy
        w_fp8, sf_words, n, k = quantize_layer_to_mxfp8_row(
            markov_w2, chunk_rows=chunk_rows
        )
        return cls(
            w_fp8,
            sf_words,
            n,
            k,
            out_dtype=out_dtype,
            max_rows=max_rows,
            block_N=DRAFT_MARKOV8_BLOCK_N,
        )

    def declare_kernels(self) -> None:
        from .linear import _warm_casts

        tl_out = T.bfloat16 if self.out_dtype == torch.bfloat16 else T.float32
        bk = DRAFT_MARKOV8_BLOCK_K if self.k % DRAFT_MARKOV8_BLOCK_K == 0 else 64
        calls = [
            prepare.call(
                mxfp8_markov_gemm_kernel,
                self.n,
                self.k,
                block_M=bm,
                block_N=self.block_N,
                block_K=bk,
                out_dtype=tl_out,
            )
            for bm in DRAFT_MARKOV8_ROW_TILES
        ]

        def bind() -> None:
            for bm, entry in zip(DRAFT_MARKOV8_ROW_TILES, calls):
                self._kernels[bm] = prepare.launch(entry)

        k = self.k
        prepare.declare(
            lambda: calls,
            bind=bind,
            warm=lambda: _warm_casts(k),
        )

    def _get_kernel(self, bm: int) -> Any:
        kern = self._kernels.get(bm)
        if kern is None:
            tl_out = T.bfloat16 if self.out_dtype == torch.bfloat16 else T.float32
            bk = DRAFT_MARKOV8_BLOCK_K if self.k % DRAFT_MARKOV8_BLOCK_K == 0 else 64
            kern = mxfp8_markov_gemm_kernel(
                self.n,
                self.k,
                block_M=bm,
                block_N=self.block_N,
                block_K=bk,
                out_dtype=tl_out,
            )
            self._kernels[bm] = kern
        return kern

    def _ensure_scratch(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cap = max(rows, self._max_rows)
        sf_w = scale_words(self.k)
        if self._act_q is None or self._act_q.shape[0] < rows:
            self._act_q = torch.empty(
                (cap, self.k), dtype=torch.float8_e4m3fn, device=self.device
            )
            self._act_sf = torch.empty(
                (cap, 4 * sf_w), dtype=torch.uint8, device=self.device
            )
            self._out_buf = torch.empty(
                (cap, self.n), dtype=self.out_dtype, device=self.device
            )
        assert self._act_sf is not None and self._out_buf is not None
        return self._act_q[:rows], self._act_sf[:rows], self._out_buf[:rows]

    def project(
        self, x: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Project ``x[M, R]`` BF16 through the 1x32 MXFP8 Markov head -> ``[M, N]``."""
        if not x.is_contiguous():
            x = x.contiguous()
        rows = int(x.shape[0])
        act_q, act_sf, out_scratch = self._ensure_scratch(rows)
        dst = out if out is not None else out_scratch
        if rows == 0:
            return dst
        pdl.per_token_cast(
            x,
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(act_q, act_sf),
        )
        bm = draft_markov8_row_tile(rows)
        self._get_kernel(bm)(
            act_q,
            self.w_fp8,
            act_sf.view(torch.uint32),
            self.sf_words,
            dst,
        )
        return dst


__all__ = [
    "DRAFT_HEAD4_BLOCK_K",
    "DRAFT_HEAD4_BLOCK_N",
    "DRAFT_HEAD4_ROW_TILES",
    "DRAFT_MARKOV8_BLOCK_K",
    "DRAFT_MARKOV8_BLOCK_N",
    "DRAFT_MARKOV8_ROW_TILES",
    "QUANT_CHUNK_ROWS",
    "DraftLMHeadMXFP4",
    "DraftMarkovMXFP8",
    "draft_head4_row_tile",
    "draft_markov8_row_tile",
    "is_draft_head4_enabled",
    "is_draft_markov8_enabled",
    "mxfp4_draft_lm_head_kernel",
    "mxfp8_markov_gemm_kernel",
    "quantize_bf16_to_mxfp4_mse",
    "quantize_bf16_to_mxfp4_mse_kernel",
    "quantize_layer_to_mxfp4_mse",
    "quantize_layer_to_mxfp8_row",
    "quantize_packed_bf16_to_mxfp4_mse_kernel",
    "unpack_packed_bf16_chunk_kernel",
]
