# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang vocabulary heads: the exact 12-bit packed BF16 head and BF16 heads.

The packed row layout stores ``K`` sign-and-mantissa bytes, then ``K / 2``
code bytes. Byte ``j`` of a 128-column group's 64 code bytes holds the 4-bit
exponent code of column ``j`` in its low nibble and of column ``j + 64`` in its
high nibble; code 0 is exponent 0 and code ``c`` is ``base + c - 1``. The rare
values outside that window sit in the packed bytes as +0, and their exact BF16
bits in a per-row exception list (``row_offsets`` indexes it by row; each
entry is the value's bits in the low half and its column in the high half).

Each output is its row's 128-column groups in order, then its exceptions in
list order. Neither depends on the token count or the tile, so a token's
logits are the same bits in any batch.

Plain BF16 heads (DS4.1's 256-wide DSpark Markov projection) run TileLang's
BF16 GEMM with the same token tiles. Every head declares one kernel per token
tile; its owner declares it when the worker prepares kernels, after loading.
"""

from dataclasses import dataclass
import functools
from math import prod

import tilelang
import tilelang.language as T
import torch
from torch import nn

from vllm.utils.math_utils import round_up
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
    retain_cuda_graph_capture_resource,
)

from . import pdl, prepare
from .gemm import bf16_gemm, bf16_gemm_decode


# At 64 rows the greedy 8-bit first pass takes 0.81 ms. Reading the full head takes about 1 ms
# at any width, and at 96 rows the first pass is nearly there.
_CERT_MAX_ROWS = 64


def is_cert_sampled_enabled() -> bool:
    """Whether ``CERT=2`` Cauchy-Schwarz ``W_q`` screening for Coupled Gumbel-Max is
    enabled (lossless 0-ULP engine default)."""
    return True


def cert_max_rows() -> int:
    """Maximum verification rows routed through ``CERT=2`` coupled screening."""
    return _CERT_MAX_ROWS

GROUP = 128  # columns per code group
HALF = GROUP // 2  # one code byte holds a column of each half
WINDOW = 15  # exponents encoded per tensor (codes 1..15; code 0 is exponent 0)
VEC = 16  # columns of each half one thread decodes at a time
_PACK_BLOCK_ROWS = 1_024
# From row 3 * _PACK_BLOCK_ROWS onward, row r's 1.5*K-byte output end is at or
# before row (r - _PACK_BLOCK_ROWS)'s 2*K-byte input start, so packing directly
# into the in-place output view cannot overlap unread input rows.
_PACK_SAFE_DIRECT_ROW = 3 * _PACK_BLOCK_ROWS
# Token tiles: one decode row in a 16-row tile reads the weights once, like 64;
# 65-128 verification rows read the packed weight shard once in a 128-row tile.
ROW_TILES = (16, 32, 64, 128)
SHARED_MEMORY = 101_376  # dynamic shared memory per block on SM120 / SM121
# dspark.greedy._BLOCK: greedy_markov_shard_pair keeps one partial per part of
# this many shard columns, so the runner-up of its top-2 pairs is the best
# maximum of the row's other parts. Vocabulary tiles divide it.
GREEDY_PART = 2048




@dataclass(frozen=True)
class PackedBf16Weight:
    """A packed ``[out_features, in_features]`` BF16 weight."""

    values: torch.Tensor
    exponent_base: int
    exception_rows: torch.Tensor
    exception_entries: torch.Tensor
    row_offsets: torch.Tensor
    exceptions: int

    @property
    def out_features(self) -> int:
        return int(self.values.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.values.shape[1]) * 2 // 3


_PACK_HEADER = r"""
#include <cuda_bf16.h>
#include <math.h>
template <int GROUP>
__device__ __forceinline__ void vllm_packed_bf16_histogram(
    const unsigned short* __restrict__ weight,
    int* __restrict__ histogram,
    int row, int K, int tx,
    int* __restrict__ s_hist) {
  s_hist[tx] = 0;
  s_hist[tx + GROUP] = 0;
  __syncthreads();
  const unsigned short* row_ptr = weight + (long long)row * K;
  for (int col = tx; col < K; col += GROUP) {
    const int exp = ((int)row_ptr[col] >> 7) & 0xFF;
    atomicAdd(&s_hist[exp], 1);
  }
  __syncthreads();
  const int c0 = s_hist[tx];
  const int c1 = s_hist[tx + GROUP];
  if (c0 != 0) atomicAdd(&histogram[tx], c0);
  if (c1 != 0) atomicAdd(&histogram[tx + GROUP], c1);
}

template <int GROUP, int WINDOW>
__device__ __forceinline__ void vllm_packed_bf16_exception_count(
    const unsigned short* __restrict__ weight,
    int* __restrict__ counts,
    int row, int K, int base, int tx,
    int* __restrict__ s_count) {
  if (tx == 0) s_count[0] = 0;
  __syncthreads();
  const unsigned short* row_ptr = weight + (long long)row * K;
  int local_count = 0;
  for (int col = tx; col < K; col += GROUP) {
    const int exp = ((int)row_ptr[col] >> 7) & 0xFF;
    if (exp != 0 && (exp < base || exp >= base + WINDOW)) {
      local_count += 1;
    }
  }
  if (local_count != 0) atomicAdd(&s_count[0], local_count);
  __syncthreads();
  if (tx == 0) counts[row] = s_count[0];
}

template <int GROUP, int WINDOW>
__device__ __forceinline__ void vllm_packed_bf16_pack_row(
    const unsigned short* __restrict__ weight,
    unsigned char* __restrict__ values,
    const int* __restrict__ offsets,
    int* __restrict__ rows,
    int* __restrict__ entries,
    int* __restrict__ mismatches,
    int prog_row, int row_start, int K, int base, int tx,
    int* __restrict__ s_warp_counts) {
  constexpr int HALF = GROUP / 2;
  const int row_index = row_start + prog_row;
  const unsigned short* source = weight + (long long)row_index * K;
  unsigned char* out = values + (long long)prog_row * (K + K / 2);
  int written = offsets[row_index];
  int bad = 0;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const unsigned int lane_mask = (1u << lane) - 1u;
  for (int group = 0; group < K / GROUP; ++group) {
    const int column = group * GROUP;
    const int col_a = column + tx;
    const int bits_a = (int)source[col_a] & 0xFFFF;
    const int exp_a = (bits_a >> 7) & 0xFF;
    const bool out_a = (exp_a != 0) && (exp_a < base || exp_a >= base + WINDOW);
    const int code_a = (exp_a != 0 && !out_a) ? (exp_a - base + 1) : 0;
    const int low_a = out_a ? 0 : (((bits_a >> 8) & 0x80) | (bits_a & 0x7F));
    const int dec_a = ((low_a & 0x80) << 8) |
                      (((code_a == 0) ? 0 : (code_a + base - 1)) << 7) |
                      (low_a & 0x7F);
    if (!out_a && dec_a != bits_a) bad += 1;
    const unsigned int mask_a = __ballot_sync(0xffffffffu, out_a);
    if (lane == 0) s_warp_counts[warp_id] = __popc(mask_a);
    __syncthreads();
    const int pos_a = written + (warp_id ? s_warp_counts[0] : 0) +
                      __popc(mask_a & lane_mask);
    if (out_a) {
      rows[pos_a] = row_index;
      entries[pos_a] = (col_a << 16) | bits_a;
    }
    written += s_warp_counts[0] + s_warp_counts[1];
    __syncthreads();

    const int col_b = column + HALF + tx;
    const int bits_b = (int)source[col_b] & 0xFFFF;
    const int exp_b = (bits_b >> 7) & 0xFF;
    const bool out_b = (exp_b != 0) && (exp_b < base || exp_b >= base + WINDOW);
    const int code_b = (exp_b != 0 && !out_b) ? (exp_b - base + 1) : 0;
    const int low_b = out_b ? 0 : (((bits_b >> 8) & 0x80) | (bits_b & 0x7F));
    const int dec_b = ((low_b & 0x80) << 8) |
                      (((code_b == 0) ? 0 : (code_b + base - 1)) << 7) |
                      (low_b & 0x7F);
    if (!out_b && dec_b != bits_b) bad += 1;
    const unsigned int mask_b = __ballot_sync(0xffffffffu, out_b);
    if (lane == 0) s_warp_counts[warp_id] = __popc(mask_b);
    __syncthreads();
    const int pos_b = written + (warp_id ? s_warp_counts[0] : 0) +
                      __popc(mask_b & lane_mask);
    if (out_b) {
      rows[pos_b] = row_index;
      entries[pos_b] = (col_b << 16) | bits_b;
    }
    written += s_warp_counts[0] + s_warp_counts[1];
    __syncthreads();

    out[col_a] = (unsigned char)low_a;
    out[col_b] = (unsigned char)low_b;
    out[K + group * HALF + tx] = (unsigned char)(code_a | (code_b << 4));
  }
  if (tx == 0 && written != offsets[row_index + 1]) bad += 1;
  if (bad != 0) atomicAdd(mismatches, bad);
}

__device__ __forceinline__ float vllm_block_reduce_max4(
    float val, int tx, float* __restrict__ s_red) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  const int warp = tx >> 5;
  const int lane = tx & 31;
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  float out = s_red[0];
  out = fmaxf(out, s_red[1]);
  out = fmaxf(out, s_red[2]);
  out = fmaxf(out, s_red[3]);
  __syncthreads();
  return out;
}

__device__ __forceinline__ float vllm_block_reduce_sum4(
    float val, int tx, float* __restrict__ s_red) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  const int warp = tx >> 5;
  const int lane = tx & 31;
  if (lane == 0) s_red[warp] = val;
  __syncthreads();
  const float out = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
  __syncthreads();
  return out;
}

template <int K, int GROUP>
__device__ __forceinline__ float vllm_screen_eval_cand_rv(
    const unsigned short* __restrict__ s_bits,
    float cand_scale,
    int tx,
    float* __restrict__ s_red) {
  float sum_sq = 0.0f;
  for (int col = tx; col < K; col += GROUP) {
    const float wf = __bfloat162float(__ushort_as_bfloat16(s_bits[col]));
    const float wfin = isfinite(wf) ? wf : 0.0f;
    const float scaled = (fabsf(wfin) / cand_scale) * 128.0f;
    float r = rintf(scaled);
    if (r < 0.0f) r = 0.0f;
    if (r > 127.0f) r = 127.0f;
    const float q_signed = (wfin < 0.0f) ? -r : r;
    const float q_bf16 = __bfloat162float(__float2bfloat16_rn(q_signed * (1.0f / 128.0f)));
    const float w_hat = q_bf16 * cand_scale;
    const float diff = wf - w_hat;
    sum_sq += diff * diff;
  }
  const float total_sq = vllm_block_reduce_sum4(sum_sq, tx, s_red);
  return sqrtf(total_sq);
}

template <int K, int GROUP>
__device__ __forceinline__ void vllm_packed_bf16_build_screen_row(
    const unsigned char* __restrict__ values,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    unsigned char* __restrict__ w_q,
    float* __restrict__ row_scale,
    float* __restrict__ row_bound,
    float* __restrict__ row_mma_tol,
    int row,
    int base,
    int tx,
    unsigned short* __restrict__ s_bits,
    float* __restrict__ s_red,
    int* __restrict__ s_flag) {
  constexpr int HALF = GROUP / 2;
  const unsigned char* row_vals = values + (long long)row * (K + K / 2);
  const unsigned char* codes_ptr = row_vals + K;
  const int half_idx = tx & (HALF - 1);
  const bool hi_half = tx >= HALF;

  float local_in_amax = 0.0f;
  for (int group = 0; group < K / GROUP; ++group) {
    const int col = group * GROUP + tx;
    const unsigned char cbyte = codes_ptr[group * HALF + half_idx];
    const int code = hi_half ? ((int)cbyte >> 4) : ((int)cbyte & 0xF);
    const int low = (int)row_vals[col];
    const int exp = (code == 0) ? 0 : (code + base - 1);
    const unsigned short b = (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
    s_bits[col] = b;
    const float v = __bfloat162float(__ushort_as_bfloat16(b));
    local_in_amax = fmaxf(local_in_amax, fabsf(v));
  }
  const float in_amax = fmaxf(vllm_block_reduce_max4(local_in_amax, tx, s_red), 1e-12f);
  if (tx == 0) s_flag[0] = 0;
  __syncthreads();

  const int exc_lo = row_offsets[row];
  const int exc_hi = row_offsets[row + 1];
  for (int e = exc_lo + tx; e < exc_hi; e += GROUP) {
    const int entry = exception_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    s_bits[col] = (unsigned short)(entry & 0xFFFF);
  }
  __syncthreads();

  float local_full_amax = 0.0f;
  float local_norm_sq = 0.0f;
  int local_nonfinite = 0;
  for (int col = tx; col < K; col += GROUP) {
    const float v = __bfloat162float(__ushort_as_bfloat16(s_bits[col]));
    if (!isfinite(v)) local_nonfinite = 1;
    local_full_amax = fmaxf(local_full_amax, fabsf(v));
    local_norm_sq += v * v;
  }
  if (local_nonfinite) atomicOr(&s_flag[0], 1);
  const float full_amax = fmaxf(vllm_block_reduce_max4(local_full_amax, tx, s_red), 1e-12f);
  const float norm_sq = vllm_block_reduce_sum4(local_norm_sq, tx, s_red);
  const float w_norm = sqrtf(norm_sq);
  const bool finite_row = (s_flag[0] == 0);
  const bool extreme_mask = (full_amax > 8.0f * in_amax) || !finite_row;
  const float use_amax = extreme_mask ? in_amax : full_amax;
  const float scale_div = 127.0f / 128.0f;
  const float base_scale = use_amax / scale_div;

  float best_scale = base_scale;
  float best_r_v = vllm_screen_eval_cand_rv<K, GROUP>(s_bits, base_scale, tx, s_red);
  constexpr float kAlphas[13] = {
      0.96f, 0.93f, 0.89f, 0.85f, 0.80f, 0.74f, 0.68f,
      0.62f, 0.55f, 0.48f, 0.40f, 0.32f, 0.25f,
  };
  for (int i = 0; i < 13; ++i) {
    const float cand_scale = base_scale * kAlphas[i];
    const float cand_rv = vllm_screen_eval_cand_rv<K, GROUP>(s_bits, cand_scale, tx, s_red);
    if (cand_rv < best_r_v) {
      best_r_v = cand_rv;
      best_scale = cand_scale;
    }
  }
  if (extreme_mask && finite_row) {
    const float full_base = full_amax / scale_div;
    constexpr float kFAlphas[4] = {1.0f, 0.75f, 0.50f, 0.30f};
    for (int i = 0; i < 4; ++i) {
      const float cand_scale = full_base * kFAlphas[i];
      const float cand_rv = vllm_screen_eval_cand_rv<K, GROUP>(s_bits, cand_scale, tx, s_red);
      if (cand_rv < best_r_v) {
        best_r_v = cand_rv;
        best_scale = cand_scale;
      }
    }
  }

  unsigned char* wq_row = w_q + (long long)row * K;
  for (int col = tx; col < K; col += GROUP) {
    const float wf = __bfloat162float(__ushort_as_bfloat16(s_bits[col]));
    const float wfin = isfinite(wf) ? wf : 0.0f;
    const unsigned char sign = (wfin < 0.0f) ? 1u : 0u;
    float r = rintf((fabsf(wfin) / best_scale) * 128.0f);
    if (r < 0.0f) r = 0.0f;
    if (r > 127.0f) r = 127.0f;
    wq_row[col] = (unsigned char)((sign << 7) | (unsigned char)((int)r));
  }
  if (tx == 0) {
    row_scale[row] = best_scale;
    const float r_bound = best_r_v * 1.0005f + w_norm * 5e-4f + 1e-7f;
    row_bound[row] = isfinite(r_bound) ? r_bound : __int_as_float(0x7f800000);
    row_mma_tol[row] = w_norm * 5e-4f + 1e-6f;
  }
}

// One row of the two halves: codes n in 0..15 for (2n - 15) / 32 of a scale, first of the weights, then of what they leave
// over. Each scale is the one of least residual norm among kHalvesClips of the largest value.
template <int K, int GROUP>
__device__ __forceinline__ float vllm_halves_residual(
    const float* __restrict__ s_vals, float scale, int tx, float* __restrict__ s_red) {
  float sum_sq = 0.0f;
  for (int col = tx; col < K; col += GROUP) {
    float n = rintf((s_vals[col] / scale * 32.0f + 15.0f) * 0.5f);
    n = fminf(fmaxf(n, 0.0f), 15.0f);
    const float diff = s_vals[col] - (2.0f * n - 15.0f) * (1.0f / 32.0f) * scale;
    sum_sq += diff * diff;
  }
  return sqrtf(vllm_block_reduce_sum4(sum_sq, tx, s_red));
}

template <int K, int GROUP>
__device__ __forceinline__ void vllm_halves_encode(
    float* __restrict__ s_vals, unsigned char* __restrict__ s_codes, unsigned char* __restrict__ out,
    int tx, float* __restrict__ s_red, float& scale, float& residual) {
  constexpr float kClips[16] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.45f, 0.4f, 0.35f, 0.3f, 0.25f, 0.2f, 0.17f, 0.14f, 0.12f, 0.1f};
  float amax = 0.0f;
  for (int col = tx; col < K; col += GROUP) amax = fmaxf(amax, fabsf(s_vals[col]));
  amax = fmaxf(vllm_block_reduce_max4(amax, tx, s_red), 1e-20f);
  residual = CUDART_INF_F;
  scale = amax * (32.0f / 15.0f);
  for (int i = 0; i < 16; ++i) {
    const float cand = amax * kClips[i] * (32.0f / 15.0f);
    const float r = vllm_halves_residual<K, GROUP>(s_vals, cand, tx, s_red);
    if (r < residual) { residual = r; scale = cand; }
  }
  for (int col = tx; col < K; col += GROUP) {
    float n = rintf((s_vals[col] / scale * 32.0f + 15.0f) * 0.5f);
    n = fminf(fmaxf(n, 0.0f), 15.0f);
    s_codes[col] = (unsigned char)(int)n;
    s_vals[col] -= (2.0f * n - 15.0f) * (1.0f / 32.0f) * scale;
  }
  __syncthreads();
  constexpr int HALF = GROUP / 2;
  if (tx < HALF) {
    for (int g = 0; g < K / GROUP; ++g) {
      out[g * HALF + tx] = s_codes[g * GROUP + tx] | (unsigned char)(s_codes[g * GROUP + HALF + tx] << 4);
    }
  }
  __syncthreads();
}

// Both halves of a row with their certified bounds: |x . w - x . hi| <= |x| * bound, and drop less once lo is added. A row
// with an infinity or a NaN keeps an infinite bound, so it is always read in full.
template <int K, int GROUP>
__device__ __forceinline__ void vllm_packed_bf16_build_halves_row(
    const unsigned char* __restrict__ values,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    unsigned char* __restrict__ w_hi,
    unsigned char* __restrict__ w_lo,
    float* __restrict__ scale_hi,
    float* __restrict__ scale_lo,
    float* __restrict__ row_bound,
    float* __restrict__ row_drop,
    float* __restrict__ row_mma_tol,
    int row,
    int base,
    int tx,
    float* __restrict__ s_vals,
    unsigned char* __restrict__ s_codes,
    float* __restrict__ s_red,
    int* __restrict__ s_flag) {
  constexpr int HALF = GROUP / 2;
  const unsigned char* row_vals = values + (long long)row * (K + K / 2);
  const bool hi_half = tx >= HALF;
  if (tx == 0) s_flag[0] = 0;
  __syncthreads();
  for (int g = 0; g < K / GROUP; ++g) {
    const int col = g * GROUP + tx;
    const int cbyte = row_vals[K + g * HALF + (tx & (HALF - 1))];
    const int code = hi_half ? (cbyte >> 4) : (cbyte & 0xF);
    const int low = row_vals[col];
    const int exp = (code == 0) ? 0 : (code + base - 1);
    s_vals[col] = __bfloat162float(__ushort_as_bfloat16(
        (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F))));
  }
  __syncthreads();
  for (int e = row_offsets[row] + tx; e < row_offsets[row + 1]; e += GROUP) {
    const int entry = exception_entries[e];
    const float v = __bfloat162float(__ushort_as_bfloat16((unsigned short)(entry & 0xFFFF)));
    if (!isfinite(v)) atomicOr(&s_flag[0], 1);
    s_vals[(entry >> 16) & 0xFFFF] = isfinite(v) ? v : 0.0f;
  }
  __syncthreads();
  float norm_sq = 0.0f;
  for (int col = tx; col < K; col += GROUP) norm_sq += s_vals[col] * s_vals[col];
  const float norm = sqrtf(vllm_block_reduce_sum4(norm_sq, tx, s_red));
  float s_h, s_l, r_h, r_l;
  vllm_halves_encode<K, GROUP>(s_vals, s_codes, w_hi + (long long)row * (K / 2), tx, s_red, s_h, r_h);
  vllm_halves_encode<K, GROUP>(s_vals, s_codes, w_lo + (long long)row * (K / 2), tx, s_red, s_l, r_l);
  if (tx == 0) {
    const float slack = norm * 5e-4f + 1e-7f;
    const float one = r_h * 1.0005f + slack;
    const float two = r_l * 1.0005f + slack;
    const bool finite_row = s_flag[0] == 0 && isfinite(one);
    scale_hi[row] = s_h;
    scale_lo[row] = s_l;
    row_bound[row] = finite_row ? one : __int_as_float(0x7f800000);
    row_drop[row] = finite_row ? fmaxf(one - two, 0.0f) * 0.99999f : 0.0f;
    row_mma_tol[row] = norm * 5e-4f + 1e-6f;
  }
}
"""


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_histogram(K: int):
    """Per-tensor 256-bin exponent histogram over ``weight[M, K]``."""
    assert K > 0 and K % GROUP == 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_packed_histogram(
        weight: T.Tensor((M, K), T.uint16),
        histogram: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_hist = T.alloc_shared((256,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_histogram<{GROUP}>",
                T.address_of(weight[0, 0]),
                T.address_of(histogram[0]),
                row,
                K,
                tx,
                T.address_of(s_hist[0]),
            )

    return vocab_packed_histogram


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_exception_count(K: int):
    """Per-row count of nonzero exponents outside ``base..base + WINDOW - 1``."""
    assert K > 0 and K % GROUP == 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_packed_exception_count(
        weight: T.Tensor((M, K), T.uint16),
        counts: T.Tensor((M,), T.int32),
        base: T.int32,
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_count = T.alloc_shared((1,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_exception_count<{GROUP}, {WINDOW}>",
                T.address_of(weight[0, 0]),
                T.address_of(counts[0]),
                row,
                K,
                base,
                tx,
                T.address_of(s_count[0]),
            )

    return vocab_packed_exception_count


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_pack_rows(K: int):
    """Pack rows ``row_start .. row_start + M - 1`` of ``weight[N, K]`` into ``values[M, K + K // 2]``."""
    assert K > 0 and K % GROUP == 0
    row_bytes = K + K // 2
    N = T.dynamic("N")
    M = T.dynamic("M")
    O = T.dynamic("O")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_pack_rows(
        weight: T.Tensor((N, K), T.uint16),
        values: T.Tensor((M, row_bytes), T.uint8),
        offsets: T.Tensor((O,), T.int32),
        rows: T.Tensor((E,), T.int32),
        entries: T.Tensor((E,), T.int32),
        mismatches: T.Tensor((1,), T.int32),
        base: T.int32,
        row_start: T.int32,
    ):
        with T.Kernel(M, threads=HALF) as (prog_row,):
            T.import_source(_PACK_HEADER)
            s_warp_counts = T.alloc_shared((2,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_pack_row<{GROUP}, {WINDOW}>",
                T.address_of(weight[0, 0]),
                T.address_of(values[0, 0]),
                T.address_of(offsets[0]),
                T.address_of(rows[0]),
                T.address_of(entries[0]),
                T.address_of(mismatches[0]),
                prog_row,
                row_start,
                K,
                base,
                tx,
                T.address_of(s_warp_counts[0]),
            )

    return vocab_packed_pack_rows


_MAX_FAST_SCREEN_K = 16_384


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_build_screen_weights(K: int):
    """Build 8-bit sign-magnitude screening weights and certified bounds in one pass."""
    assert K > 0 and K % GROUP == 0 and K <= _MAX_FAST_SCREEN_K
    row_bytes = K + K // 2
    M = T.dynamic("M")
    O = T.dynamic("O")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_build_screen(
        values: T.Tensor((M, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((O,), T.int32),
        w_q: T.Tensor((M, K), T.uint8),
        row_scale: T.Tensor((M,), T.float32),
        row_bound: T.Tensor((M,), T.float32),
        row_mma_tol: T.Tensor((M,), T.float32),
        base: T.int32,
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_bits = T.alloc_shared((K,), T.uint16)
            s_red = T.alloc_shared((4,), T.float32)
            s_flag = T.alloc_shared((1,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_build_screen_row<{K}, {GROUP}>",
                T.address_of(values[0, 0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(w_q[0, 0]),
                T.address_of(row_scale[0]),
                T.address_of(row_bound[0]),
                T.address_of(row_mma_tol[0]),
                row,
                base,
                tx,
                T.address_of(s_bits[0]),
                T.address_of(s_red[0]),
                T.address_of(s_flag[0]),
            )

    return vocab_packed_build_screen


@functools.lru_cache(maxsize=None)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_bf16_build_halves(K: int):
    """Build the two 4-bit halves of the screening copy and their certified bounds in one pass."""
    assert K > 0 and K % GROUP == 0 and K <= _MAX_FAST_SCREEN_K
    row_bytes = K + K // 2
    M = T.dynamic("M")
    O = T.dynamic("O")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_build_halves(
        values: T.Tensor((M, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((O,), T.int32),
        w_hi: T.Tensor((M, K // 2), T.uint8),
        w_lo: T.Tensor((M, K // 2), T.uint8),
        scale_hi: T.Tensor((M,), T.float32),
        scale_lo: T.Tensor((M,), T.float32),
        row_bound: T.Tensor((M,), T.float32),
        row_drop: T.Tensor((M,), T.float32),
        row_mma_tol: T.Tensor((M,), T.float32),
        base: T.int32,
    ):
        with T.Kernel(M, threads=GROUP) as (row,):
            T.import_source(_PACK_HEADER)
            s_vals = T.alloc_shared((K,), T.float32)
            s_codes = T.alloc_shared((K,), T.uint8)
            s_red = T.alloc_shared((4,), T.float32)
            s_flag = T.alloc_shared((1,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_packed_bf16_build_halves_row<{K}, {GROUP}>",
                T.address_of(values[0, 0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(w_hi[0, 0]),
                T.address_of(w_lo[0, 0]),
                T.address_of(scale_hi[0]),
                T.address_of(scale_lo[0]),
                T.address_of(row_bound[0]),
                T.address_of(row_drop[0]),
                T.address_of(row_mma_tol[0]),
                row,
                base,
                tx,
                T.address_of(s_vals[0]),
                T.address_of(s_codes[0]),
                T.address_of(s_red[0]),
                T.address_of(s_flag[0]),
            )

    return vocab_packed_build_halves


def _prepare_pack_kernels(K: int, *, include_screen: bool = False) -> None:
    """Warm-index load pack_bf16 (and optional screen-build) kernels before first call."""
    fns = [
        packed_bf16_histogram,
        packed_bf16_exception_count,
        packed_bf16_pack_rows,
    ]
    if include_screen and K <= _MAX_FAST_SCREEN_K:
        fns.append(packed_bf16_build_screen_weights)
    pending = []
    for fn in fns:
        impl = getattr(fn, "__wrapped__", fn)
        try:
            key = impl.func.parse_args(K)[0]
            if impl._get_prepared_kernel(key) is not None:
                continue
        except Exception:
            pass
        pending.append((impl, (K,), {}))
    if pending:
        prepare._prepare_with_warm_index(pending)


def _check_pack_weight(weight: torch.Tensor) -> None:
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise TypeError("packing needs a 2-D torch.bfloat16 weight")
    if not weight.is_cuda or not weight.is_contiguous():
        raise ValueError("packing needs a contiguous CUDA weight")
    if weight.shape[0] == 0 or weight.shape[1] == 0 or weight.shape[1] % GROUP:
        raise ValueError(
            f"packing needs rows and K divisible by {GROUP}, got {tuple(weight.shape)}"
        )


def pack_bf16_weight(
    weight: torch.Tensor,
    *,
    in_place: bool = False,
) -> PackedBf16Weight:
    """Pack ``weight`` into exact 12-bit storage using TileLang; raise if any value
    would not round-trip.

    ``in_place=True`` writes the packed rows into the first three quarters of
    ``weight``'s own storage, staging only the first 3,072 rows where input and
    output byte ranges overlap and writing the remaining rows directly.
    """
    _check_pack_weight(weight)
    out_features, in_features = map(int, weight.shape)
    _prepare_pack_kernels(in_features, include_screen=True)
    width = in_features + in_features // 2
    device = weight.device
    bits = weight.view(torch.uint16)
    histogram = torch.zeros(256, dtype=torch.int32, device=device)
    packed_bf16_histogram(in_features)(bits, histogram)
    hist = histogram.to(torch.int64).cpu()
    hist[0] = 0
    windows = hist.unfold(0, WINDOW, 1).sum(1)
    windows[0] = -1
    base = int(windows.argmax())
    row_offsets = torch.zeros(out_features + 1, dtype=torch.int32, device=device)
    packed_bf16_exception_count(in_features)(bits, row_offsets[1:], base)
    row_offsets[1:] = torch.cumsum(row_offsets[1:], 0, dtype=torch.int32)
    exceptions = int(row_offsets[-1])
    rows = torch.zeros(max(exceptions, 1), dtype=torch.int32, device=device)
    entries = torch.zeros_like(rows)
    mismatches = torch.zeros(1, dtype=torch.int32, device=device)
    pack_kernel = packed_bf16_pack_rows(in_features)
    if in_place:
        values = (
            weight.view(torch.uint8)
            .view(-1)[: out_features * width]
            .view(out_features, width)
        )
        staged_limit = min(out_features, _PACK_SAFE_DIRECT_ROW)
        staging = torch.empty(
            (min(_PACK_BLOCK_ROWS, staged_limit), width),
            dtype=torch.uint8,
            device=device,
        )
        for start in range(0, staged_limit, _PACK_BLOCK_ROWS):
            count = min(_PACK_BLOCK_ROWS, staged_limit - start)
            pack_kernel(
                bits,
                staging[:count],
                row_offsets,
                rows,
                entries,
                mismatches,
                base,
                start,
            )
            values[start : start + count].copy_(staging[:count])
        del staging
        start = staged_limit
        while start < out_features:
            # Output bytes [1.5*K*start, 1.5*K*end) are strictly below unread input
            # bytes [2*K*start, 2*K*out_features) iff 3*end <= 4*start.
            end = min(out_features, (4 * start) // 3)
            pack_kernel(
                bits,
                values[start:end],
                row_offsets,
                rows,
                entries,
                mismatches,
                base,
                start,
            )
            start = end
    else:
        values = torch.empty((out_features, width), dtype=torch.uint8, device=device)
        pack_kernel(
            bits,
            values,
            row_offsets,
            rows,
            entries,
            mismatches,
            base,
            0,
        )
    if int(mismatches) != 0:
        raise ValueError(
            f"packed BF16 weight does not round-trip ({int(mismatches)} mismatches)"
        )
    return PackedBf16Weight(values, base, rows, entries, row_offsets, exceptions)


def unpack_bf16_weight(packed: PackedBf16Weight) -> torch.Tensor:
    """The exact BF16 weight that ``packed`` stores (for tests and inspection)."""
    count, width = packed.values.shape
    k = width * 2 // 3
    low = packed.values[:, :k].to(torch.int32)
    codes = packed.values[:, k:].to(torch.int32).view(count, k // GROUP, 1, GROUP // 2)
    code = torch.cat((codes & 0xF, codes >> 4), dim=2).reshape(count, k)
    exponent = torch.where(code == 0, 0, code + packed.exponent_base - 1)
    bits = ((low & 0x80) << 8) | (exponent << 7) | (low & 0x7F)
    if packed.exceptions:
        entries = packed.exception_entries[: packed.exceptions]
        bits[
            packed.exception_rows[: packed.exceptions].long(),
            (entries >> 16).long(),
        ] = entries & 0xFFFF
    return bits.to(torch.int16).view(torch.bfloat16)


pack = pack_bf16_weight
unpack = unpack_bf16_weight


def shared_memory_bytes(
    block_M: int,
    block_N: int,
    num_stages: int,
    step_groups: int = 1,
    act_stages: int | None = None,
) -> int:
    """One buffer per pipeline stage of the activations and the packed bytes
    and codes, and one of the decoded weights, for ``step_groups`` groups per
    step. ``act_stages`` overrides the activation buffer count when smaller
    than ``num_stages``."""
    a_stages = num_stages if act_stages is None else act_stages
    act = a_stages * (block_M * GROUP * 2)
    packed = num_stages * (block_N * (GROUP + HALF))
    decoded = block_N * GROUP * 2
    return step_groups * (act + packed + decoded)


# Vocabulary tile, threads, groups per step and pipeline depth for each token
# tile, measured on GB10 for DS4.1's TP4 and TP3 vocabulary shards (K = 5,120).
TILE_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=2, num_stages=4),
    32: dict(block_N=16, threads=128, step_groups=2, num_stages=4),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=4),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=2),
}

SCREEN_TILE_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=4, num_stages=3, act_stages=1),
    32: dict(block_N=32, threads=128, step_groups=2, num_stages=4, act_stages=2),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=4),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=2),
}


# The first pass over the upper halves of a whole head (first_half_partials), and the second over
# the lower halves of the columns that are left (second_half_columns).
FIRST_HALF_CONFIGS = {
    16: dict(block_N=32, threads=128, step_groups=4, num_stages=3, act_stages=1),
    32: dict(block_N=32, threads=128, step_groups=2, num_stages=4, act_stages=2),
    64: dict(block_N=32, threads=256, step_groups=1, num_stages=4),
    128: dict(block_N=32, threads=256, step_groups=1, num_stages=2),
}
SECOND_HALF_CONFIGS = {
    16: dict(block_N=8, threads=32, step_groups=2, grid_x=384),
    32: dict(block_N=32, threads=128, step_groups=1, grid_x=192),
    64: dict(block_N=32, threads=256, step_groups=1, grid_x=192),
    128: dict(block_N=32, threads=256, step_groups=1, grid_x=192),
}


# BF16 heads: vocabulary tile and K block for each token tile (K = 256).
BF16_HEAD_CONFIGS = {
    16: dict(block_N=64, block_K=256),
    32: dict(block_N=64, block_K=256),
    64: dict(block_N=64, block_K=128),
    128: dict(block_N=64, block_K=128),
}


def tile_config(block_M: int, k: int) -> dict:
    """The token tile's configuration; one group per step when two do not divide K."""
    if k <= 2 * GROUP:
        return dict(block_N=32, threads=128, step_groups=1, num_stages=1)
    config = dict(TILE_CONFIGS[block_M])
    if k % (GROUP * config["step_groups"]):
        config["step_groups"] = 1
    if k // (GROUP * config["step_groups"]) < config["num_stages"]:
        config["num_stages"] = max(1, k // (GROUP * config["step_groups"]))
        if config.get("act_stages") is not None:
            config["act_stages"] = min(config["act_stages"], config["num_stages"])
    return config


def screen_tile_config(block_M: int, k: int, configs: dict = SCREEN_TILE_CONFIGS) -> dict:
    """The token tile's configuration for 8-bit vocabulary screening, or the first of two halves."""
    if k <= 2 * GROUP:
        return dict(block_N=32, threads=128, step_groups=1, num_stages=1)
    config = dict(configs[block_M])
    while config["step_groups"] > 1 and k % (GROUP * config["step_groups"]):
        config["step_groups"] //= 2
    if k // (GROUP * config["step_groups"]) < config["num_stages"]:
        config["num_stages"] = max(1, k // (GROUP * config["step_groups"]))
        if config.get("act_stages") is not None:
            config["act_stages"] = min(config["act_stages"], config["num_stages"])
    return config


def row_tile(rows: int) -> int:
    """The smallest token tile that holds ``rows`` (128 beyond that)."""
    for block_M in ROW_TILES:
        if rows <= block_M:
            return block_M
    return ROW_TILES[-1]


def _decode(low, code, base_minus_one):
    """The BF16 value of a sign-and-mantissa byte and its exponent code."""
    low = T.Cast(T.int32, low)
    code = T.Cast(T.int32, code)
    exponent = T.if_then_else(code == 0, 0, code + base_minus_one)
    bits = ((low & 0x80) << 8) | (exponent << 7) | (low & 0x7F)
    return T.reinterpret(T.Cast(T.uint16, bits), T.bfloat16)




_SINGLE_TILE_EVICT_MIN_ELEMS = 16 * 1024 * 1024

_EVICT_FIRST_16B_HEADER = r"""
#ifndef VLLM_DS41_CP_ASYNC_EVICT_FIRST_H_
#define VLLM_DS41_CP_ASYNC_EVICT_FIRST_H_
namespace tl {
__device__ __forceinline__ unsigned long long dsv41_vocab_ef_policy() {
  unsigned long long p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
template <int N_BYTES>
__device__ __forceinline__ void dsv41_cp_async_evict_first(
    void const* const smem_addr,
    void const* global_ptr) {
  if constexpr (N_BYTES == 16) {
    unsigned int addr = smem_ptr_to_uint(smem_addr);
    unsigned long long p = dsv41_vocab_ef_policy();
    asm volatile(
#if TL_ENABLE_L2_PREFETCH
        "cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;\n"
#else
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
#endif
        :: "r"(addr), "l"(global_ptr), "l"(p));
  } else {
    cp_async_gs<N_BYTES>(smem_addr, global_ptr);
  }
}

template <int N_BYTES>
__device__ __forceinline__ void dsv41_cp_async_evict_first(
    bfloat16_t const* const smem_addr,
    bfloat16_t const* global_ptr) {
  cp_async_gs<N_BYTES>(smem_addr, global_ptr);
}
}  // namespace tl
#define cp_async_gs dsv41_cp_async_evict_first
#endif
"""

_GREEDY_HEADER = r"""
#include <math_constants.h>

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_vocab_decode_vec16(
    const void* __restrict__ low_a_ptr,
    const void* __restrict__ low_b_ptr,
    const void* __restrict__ codes_ptr,
    void* __restrict__ out_a_ptr,
    void* __restrict__ out_b_ptr) {
  const uint4 low_a4 = *reinterpret_cast<const uint4*>(low_a_ptr);
  const uint4 low_b4 = *reinterpret_cast<const uint4*>(low_b_ptr);
  const uint4 codes4 = *reinterpret_cast<const uint4*>(codes_ptr);
  const unsigned int* la = reinterpret_cast<const unsigned int*>(&low_a4);
  const unsigned int* lb = reinterpret_cast<const unsigned int*>(&low_b4);
  const unsigned int* cd = reinterpret_cast<const unsigned int*>(&codes4);
  unsigned int* oa = reinterpret_cast<unsigned int*>(out_a_ptr);
  unsigned int* ob = reinterpret_cast<unsigned int*>(out_b_ptr);
  constexpr unsigned int BASE_SCALAR = (unsigned int)(BASE_MINUS_ONE & 0xFFFF);

  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const unsigned int c_word = cd[w];
    const unsigned int la_word = la[w];
    const unsigned int lb_word = lb[w];

    const unsigned int c01 = __byte_perm(c_word, 0u, 0x4140u);
    const unsigned int c23 = __byte_perm(c_word, 0u, 0x4342u);

    const unsigned int ca01 = c01 & 0x000F000Fu;
    const unsigned int cb01 = (c01 >> 4) & 0x000F000Fu;
    const unsigned int ca23 = c23 & 0x000F000Fu;
    const unsigned int cb23 = (c23 >> 4) & 0x000F000Fu;

    const unsigned int nza01 = ((ca01 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nzb01 = ((cb01 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nza23 = ((ca23 + 0x000F000Fu) >> 4) & 0x00010001u;
    const unsigned int nzb23 = ((cb23 + 0x000F000Fu) >> 4) & 0x00010001u;

    const unsigned int expa01 = (ca01 + nza01 * BASE_SCALAR) << 7;
    const unsigned int expb01 = (cb01 + nzb01 * BASE_SCALAR) << 7;
    const unsigned int expa23 = (ca23 + nza23 * BASE_SCALAR) << 7;
    const unsigned int expb23 = (cb23 + nzb23 * BASE_SCALAR) << 7;

    const unsigned int la01 = __byte_perm(la_word, 0u, 0x1100u);
    const unsigned int la23 = __byte_perm(la_word, 0u, 0x3322u);
    const unsigned int lb01 = __byte_perm(lb_word, 0u, 0x1100u);
    const unsigned int lb23 = __byte_perm(lb_word, 0u, 0x3322u);

    oa[2 * w + 0] = (la01 & 0x807F807Fu) | expa01;
    oa[2 * w + 1] = (la23 & 0x807F807Fu) | expa23;
    ob[2 * w + 0] = (lb01 & 0x807F807Fu) | expb01;
    ob[2 * w + 1] = (lb23 & 0x807F807Fu) | expb23;
  }
}

template <int BM, int BN, int THREADS, int N_ROWS, int K_COLS>
__device__ __forceinline__ void vllm_vocab_apply_row_exceptions(
    float* __restrict__ c_frag,
    const void* __restrict__ a_ptr,
    const int* __restrict__ exception_rows,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    int by, int bx, int M, int num_exceptions, int tx) {
  (void)exception_rows;
  if (num_exceptions <= 0) return;
  const uint16_t* __restrict__ A = reinterpret_cast<const uint16_t*>(a_ptr);
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
    const int col0 = base_col + n_tile * 8;
    const int col1 = col0 + 1;
    const int s0 = (col0 < N_ROWS) ? __ldg(&row_offsets[col0]) : 0;
    const int e0 = (col0 < N_ROWS) ? __ldg(&row_offsets[col0 + 1]) : 0;
    const int e1 = (col1 < N_ROWS) ? __ldg(&row_offsets[col1 + 1]) : e0;
    for (int idx = s0; idx < e0; ++idx) {
      const unsigned int entry = (unsigned int)__ldg(&exception_entries[idx]);
      const int k_col = (int)(entry >> 16);
      const unsigned int v_bits = (entry & 0xFFFFu) << 16;
      const float val = __uint_as_float(v_bits);
      #pragma unroll
      for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
          const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
          const int tok = (by * BM + r < M) ? (by * BM + r) : (M - 1);
          const unsigned int a_bits = ((unsigned int)A[(long long)tok * K_COLS + k_col]) << 16;
          const float a_val = __uint_as_float(a_bits);
          const int frag_idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
          c_frag[frag_idx] += val * a_val;
        }
      }
    }
    for (int idx = e0; idx < e1; ++idx) {
      const unsigned int entry = (unsigned int)__ldg(&exception_entries[idx]);
      const int k_col = (int)(entry >> 16);
      const unsigned int v_bits = (entry & 0xFFFFu) << 16;
      const float val = __uint_as_float(v_bits);
      #pragma unroll
      for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
          const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
          const int tok = (by * BM + r < M) ? (by * BM + r) : (M - 1);
          const unsigned int a_bits = ((unsigned int)A[(long long)tok * K_COLS + k_col]) << 16;
          const float a_val = __uint_as_float(a_bits);
          const int frag_idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2 + 1;
          c_frag[frag_idx] += val * a_val;
        }
      }
    }
  }
}
#define vllm_vocab_apply_row_exceptions_clocal(BM, BN, THREADS, N_ROWS, K_COLS, A_ptr, exc_rows, exc_entries, row_offs, by, bx, M, E, tx) \
  vllm_vocab_apply_row_exceptions<BM, BN, THREADS, N_ROWS, K_COLS>(C_local, A_ptr, exc_rows, exc_entries, row_offs, by, bx, M, E, tx)

__device__ __forceinline__ int vllm_vocab_first_argmax_keep(
    float av, int ai, float bv, int bi) {
  const bool a_nan = av != av;
  const bool b_nan = bv != bv;
  return (a_nan & (!b_nan | (ai < bi))) |
         (!a_nan & !b_nan & ((av > bv) | ((av == bv) & (ai < bi))));
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void vllm_vocab_tile_argmax(
    const float* __restrict__ c_frag,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int by, int bx, int M, int vocab, int num_tiles, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int col0 = base_col + n_tile * 8;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (col0 < vocab) {
          const float v0 = c_frag[idx0];
          if (vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
            best_v = v0;
            best_i = col0;
          }
        }
        const int col1 = col0 + 1;
        if (col1 < vocab) {
          const float v1 = c_frag[idx0 + 1];
          if (vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
            best_v = v1;
            best_i = col1;
          }
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (WARPS_N == 1) {
        const int row = by * BM + r;
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
      }
    }
  }
}

__device__ __forceinline__ void vllm_vocab_partials_top2_reduce(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ smem_v2,
    int* __restrict__ smem_i2,
    int* __restrict__ smem_win_bx,
    int row,
    int num_tiles,
    int rescore_BN,
    int rescore_tiles,
    int tx) {
  const int base = row * num_tiles;
  float b1_v = -CUDART_INF_F;
  int b1_i = 2147483647;
  float b2_v = -CUDART_INF_F;
  int b2_i = 2147483647;
  for (int t = tx; t < num_tiles; t += 128) {
    const float v = partial_vals[base + t];
    const int idx = partial_idxs[base + t];
    if (vllm_vocab_first_argmax_keep(v, idx, b1_v, b1_i)) {
      b2_v = b1_v;
      b2_i = b1_i;
      b1_v = v;
      b1_i = idx;
    } else if (vllm_vocab_first_argmax_keep(v, idx, b2_v, b2_i)) {
      b2_v = v;
      b2_i = idx;
    }
  }
  const int lane = tx & 31;
  const int warp = tx >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o1_v = __shfl_xor_sync(0xffffffffu, b1_v, off);
    const int o1_i = __shfl_xor_sync(0xffffffffu, b1_i, off);
    const float o2_v = __shfl_xor_sync(0xffffffffu, b2_v, off);
    const int o2_i = __shfl_xor_sync(0xffffffffu, b2_i, off);
    if (vllm_vocab_first_argmax_keep(o1_v, o1_i, b1_v, b1_i)) {
      const float old_v = b1_v;
      const int old_i = b1_i;
      b1_v = o1_v;
      b1_i = o1_i;
      if (vllm_vocab_first_argmax_keep(old_v, old_i, o2_v, o2_i)) {
        b2_v = old_v;
        b2_i = old_i;
      } else {
        b2_v = o2_v;
        b2_i = o2_i;
      }
    } else if (vllm_vocab_first_argmax_keep(o1_v, o1_i, b2_v, b2_i)) {
      b2_v = o1_v;
      b2_i = o1_i;
    }
  }
  if (lane == 0) {
    smem_v[warp] = b1_v;
    smem_i[warp] = b1_i;
    smem_v2[warp] = b2_v;
    smem_i2[warp] = b2_i;
  }
  __syncthreads();
  if (tx == 0) {
    float g1_v = smem_v[0];
    int g1_i = smem_i[0];
    float g2_v = smem_v2[0];
    int g2_i = smem_i2[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float w1_v = smem_v[w];
      const int w1_i = smem_i[w];
      const float w2_v = smem_v2[w];
      const int w2_i = smem_i2[w];
      if (vllm_vocab_first_argmax_keep(w1_v, w1_i, g1_v, g1_i)) {
        const float old_v = g1_v;
        const int old_i = g1_i;
        g1_v = w1_v;
        g1_i = w1_i;
        if (vllm_vocab_first_argmax_keep(old_v, old_i, w2_v, w2_i)) {
          g2_v = old_v;
          g2_i = old_i;
        } else {
          g2_v = w2_v;
          g2_i = w2_i;
        }
      } else if (vllm_vocab_first_argmax_keep(w1_v, w1_i, g2_v, g2_i)) {
        g2_v = w1_v;
        g2_i = w1_i;
      }
    }
    smem_v[0] = g1_v;
    smem_i[0] = g1_i;
    smem_v2[0] = g2_v;
    smem_i2[0] = g2_i;
    int win_bx = (g1_i >= 0 && g1_i < 2147483647) ? (g1_i / rescore_BN) : 0;
    if (win_bx >= rescore_tiles) win_bx = rescore_tiles - 1;
    smem_win_bx[0] = win_bx;
  }
  __syncthreads();
}

template <int BN>
__device__ __forceinline__ void vllm_vocab_tile_second_from_clocal(
    const float* __restrict__ c_frag,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ smem_v2,
    int* __restrict__ smem_i2,
    float* __restrict__ pairs,
    int row,
    int win_bx,
    int vocab,
    int vocab_start,
    long long pair_stride,
    int tx) {
  constexpr int WARPS_N = 4;
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int best_i = smem_i[0];
  float sec_v = -CUDART_INF_F;
  int sec_i = 2147483647;
  if (lane_row == 0) {
    const int base_col = win_bx * BN + warp_id * (MMA_N * 8) + lane_col;
    #pragma unroll
    for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
      const int col0 = base_col + n_tile * 8;
      const int idx0 = n_tile * 4;
      if (col0 < vocab && col0 != best_i) {
        const float v0 = c_frag[idx0];
        if (vllm_vocab_first_argmax_keep(v0, col0, sec_v, sec_i)) {
          sec_v = v0;
          sec_i = col0;
        }
      }
      const int col1 = col0 + 1;
      if (col1 < vocab && col1 != best_i) {
        const float v1 = c_frag[idx0 + 1];
        if (vllm_vocab_first_argmax_keep(v1, col1, sec_v, sec_i)) {
          sec_v = v1;
          sec_i = col1;
        }
      }
    }
  }
  #pragma unroll
  for (int off = 2; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, sec_v, off);
    const int oi = __shfl_xor_sync(0xffffffffu, sec_i, off);
    if (lane_row == 0 && vllm_vocab_first_argmax_keep(ov, oi, sec_v, sec_i)) {
      sec_v = ov;
      sec_i = oi;
    }
  }
  __syncthreads();
  if (lane == 0) {
    smem_v[4 + warp_id] = sec_v;
    smem_i[4 + warp_id] = sec_i;
  }
  __syncthreads();
  if (tx == 0) {
    const float g1_v = smem_v[0];
    const int g1_i = smem_i[0];
    float g2_v = smem_v2[0];
    int g2_i = smem_i2[0];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wv = smem_v[4 + w];
      const int wi = smem_i[4 + w];
      if (wi < 2147483647 && vllm_vocab_first_argmax_keep(wv, wi, g2_v, g2_i)) {
        g2_v = wv;
        g2_i = wi;
      }
    }
    const long long out_off = (long long)row * pair_stride;
    pairs[out_off] = g1_v;
    pairs[out_off + 1] = (g1_i < 2147483647) ? (float)(vocab_start + g1_i) : (float)(1 << 30);
    pairs[out_off + 2] = (g2_i < 2147483647) ? g2_v : -CUDART_INF_F;
    pairs[out_off + 3] = (g2_i < 2147483647) ? (float)(vocab_start + g2_i) : (float)(1 << 30);
  }
}

#define vllm_vocab_tile_second_clocal(BN, smem_v, smem_i, smem_v2, smem_i2, pairs, row, win_bx, vocab, vocab_start, pair_stride, tx) \
  vllm_vocab_tile_second_from_clocal<BN>(C_local, smem_v, smem_i, smem_v2, smem_i2, pairs, row, win_bx, vocab, vocab_start, pair_stride, tx)

#define vllm_vocab_tile_argmax_clocal(BM, BN, THREADS, smem_v, smem_i, pvals, pidxs, by, bx, M, vocab, num_tiles, tx) \
  vllm_vocab_tile_argmax<BM, BN, THREADS>(C_local, smem_v, smem_i, pvals, pidxs, by, bx, M, vocab, num_tiles, tx)

template <int THREADS, int PAIR_WIDTH>
__device__ __forceinline__ void vllm_vocab_finish_argmax(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ pairs,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i) {
  float best_v = -CUDART_INF_F;
  int best_i = 2147483647;
  const int base = row * num_tiles;
  for (int t = tx; t < num_tiles; t += THREADS) {
    const float v = partial_vals[base + t];
    const int idx = partial_idxs[base + t];
    if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
    if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    smem_v[warp_id] = best_v;
    smem_i[warp_id] = best_i;
  }
  __syncthreads();
  if (warp_id == 0) {
    best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
    best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
    #pragma unroll
    for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      pairs[row * PAIR_WIDTH + 0] = best_v;
      pairs[row * PAIR_WIDTH + 1] = (float)(best_i + vocab_start);
    }
  }
}

// The block's first maximum of ``count`` (value, shard index) partials outside
// the PART-column part ``skip_part`` (-1: none), in every thread.
template <int THREADS, int PART>
__device__ __forceinline__ void vllm_vocab_block_first_argmax(
    const float* __restrict__ vals,
    const int* __restrict__ idxs,
    int count, int skip_part, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i,
    float& out_v, int& out_i) {
  float best_v = -CUDART_INF_F;
  int best_i = 2147483647;
  for (int t = tx; t < count; t += THREADS) {
    const float v = vals[t];
    const int idx = idxs[t];
    if (idx / PART != skip_part &&
        vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
    if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    smem_v[warp_id] = best_v;
    smem_i[warp_id] = best_i;
  }
  __syncthreads();
  best_v = smem_v[0];
  best_i = smem_i[0];
  #pragma unroll
  for (int w = 1; w < WARPS; ++w) {
    if (vllm_vocab_first_argmax_keep(smem_v[w], smem_i[w], best_v, best_i)) {
      best_v = smem_v[w];
      best_i = smem_i[w];
    }
  }
  __syncthreads();
  out_v = best_v;
  out_i = best_i;
}

// vllm_vocab_finish_argmax and the row's runner-up as
// dspark.greedy.greedy_markov_shard_pair(top2=True) reports it: the first
// maximum of the tiles outside the pair's PART-column part, into columns 2 and
// 3 (index 2**30 when the shard has no other part).
template <int THREADS, int PAIR_WIDTH, int PART>
__device__ __forceinline__ void vllm_vocab_finish_argmax_top2(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ pairs,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i) {
  const int base = row * num_tiles;
  float best_v, second_v;
  int best_i, second_i;
  vllm_vocab_block_first_argmax<THREADS, PART>(
      partial_vals + base, partial_idxs + base, num_tiles, -1, tx, smem_v, smem_i,
      best_v, best_i);
  vllm_vocab_block_first_argmax<THREADS, PART>(
      partial_vals + base, partial_idxs + base, num_tiles, best_i / PART, tx,
      smem_v, smem_i, second_v, second_i);
  if (tx == 0) {
    pairs[row * PAIR_WIDTH + 0] = best_v;
    pairs[row * PAIR_WIDTH + 1] = (float)(best_i + vocab_start);
    pairs[row * PAIR_WIDTH + 2] = second_v;
    pairs[row * PAIR_WIDTH + 3] = second_i < 2147483647
                                      ? (float)(second_i + vocab_start)
                                      : (float)(1 << 30);
  }
}

#include <cuda_bf16.h>

template <int THREADS, int PAIR_WIDTH, bool TOP2_PAIRS = false>
__device__ __forceinline__ void vllm_vocab_finish_active_argmax(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    const float* __restrict__ refined_vals,
    const int* __restrict__ active_cols,
    const int* __restrict__ active_count,
    int block_N, int N, int top_k,
    float* __restrict__ pairs,
    float* __restrict__ row_topk,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i,
    int* __restrict__ smem_chosen) {
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  if (top_k <= 1) {
    int cnt = active_count[0];
    if (cnt <= 0) cnt = 1;
    const int active_tiles = (cnt + block_N - 1) / block_N;
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    const int base = row * num_tiles;
    for (int t = tx; t < active_tiles; t += THREADS) {
      const float v = partial_vals[base + t];
      const int idx = partial_idxs[base + t];
      if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        pairs[row * PAIR_WIDTH + 0] = best_v;
        pairs[row * PAIR_WIDTH + 1] = (float)((long long)best_i + (long long)vocab_start);
        if constexpr (PAIR_WIDTH >= 4) {
          pairs[row * PAIR_WIDTH + 2] = -CUDART_INF_F;
          pairs[row * PAIR_WIDTH + 3] = (float)(1 << 30);
        }
      }
    }
    return;
  }

  const int cnt = active_count[0];
  const int k_sel = (top_k > 16) ? 16 : top_k;
  const size_t val_base = (size_t)row * N;
  const size_t topk_base = (size_t)row * (2 * top_k);
  for (int r = 0; r < k_sel; ++r) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    for (int s = tx; s < cnt; s += THREADS) {
      const int col = active_cols[s];
      bool already = false;
      for (int q = 0; q < r; ++q) {
        if (col == smem_chosen[q]) {
          already = true;
          break;
        }
      }
      if (!already) {
        const float v = refined_vals[val_base + s];
        if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
          best_v = v;
          best_i = col;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_chosen[r] = best_i;
        if (r == 0) {
          pairs[row * PAIR_WIDTH + 0] = best_v;
          pairs[row * PAIR_WIDTH + 1] = (float)((long long)best_i + (long long)vocab_start);
        } else if (TOP2_PAIRS && r == 1) {
          pairs[row * PAIR_WIDTH + 2] = (best_v != best_v) ? -CUDART_INF_F : best_v;
          pairs[row * PAIR_WIDTH + 3] = (best_i < 2147483647)
                                            ? (float)((long long)best_i + (long long)vocab_start)
                                            : (float)(1 << 30);
        }
        if constexpr (!TOP2_PAIRS) {
          row_topk[topk_base + r] = (r == 0) ? best_v : ((best_v != best_v) ? -CUDART_INF_F : best_v);
          row_topk[topk_base + top_k + r] = (float)((long long)best_i + (long long)vocab_start);
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void vllm_vocab_decode_q8_vec16(
    const void* __restrict__ low_a_ptr,
    const void* __restrict__ low_b_ptr,
    void* __restrict__ out_a_ptr,
    void* __restrict__ out_b_ptr) {
  const uint4 low_a4 = *reinterpret_cast<const uint4*>(low_a_ptr);
  const uint4 low_b4 = *reinterpret_cast<const uint4*>(low_b_ptr);
  const unsigned int* la = reinterpret_cast<const unsigned int*>(&low_a4);
  const unsigned int* lb = reinterpret_cast<const unsigned int*>(&low_b4);
  __nv_bfloat162* oa = reinterpret_cast<__nv_bfloat162*>(out_a_ptr);
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(out_b_ptr);

  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const unsigned int la_word = la[w];
    const unsigned int lb_word = lb[w];

    const unsigned int la01 = __byte_perm(la_word, 0u, 0x4140u);
    const unsigned int la23 = __byte_perm(la_word, 0u, 0x4342u);
    const unsigned int lb01 = __byte_perm(lb_word, 0u, 0x4140u);
    const unsigned int lb23 = __byte_perm(lb_word, 0u, 0x4342u);

    const unsigned int sa01 = ((la01 & 0x00800080u) << 8) | 0x3F803F80u;
    const unsigned int sa23 = ((la23 & 0x00800080u) << 8) | 0x3F803F80u;
    const unsigned int sb01 = ((lb01 & 0x00800080u) << 8) | 0x3F803F80u;
    const unsigned int sb23 = ((lb23 & 0x00800080u) << 8) | 0x3F803F80u;

    const unsigned int va01 = sa01 | (la01 & 0x007F007Fu);
    const unsigned int va23 = sa23 | (la23 & 0x007F007Fu);
    const unsigned int vb01 = sb01 | (lb01 & 0x007F007Fu);
    const unsigned int vb23 = sb23 | (lb23 & 0x007F007Fu);

    oa[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&va01),
                            *reinterpret_cast<const __nv_bfloat162*>(&sa01));
    oa[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&va23),
                            *reinterpret_cast<const __nv_bfloat162*>(&sa23));
    ob[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&vb01),
                            *reinterpret_cast<const __nv_bfloat162*>(&sb01));
    ob[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&vb23),
                            *reinterpret_cast<const __nv_bfloat162*>(&sb23));
  }
}

template <int THREADS, int K>
__device__ __forceinline__ void vllm_vocab_compute_x_norm(
    const void* __restrict__ A_ptr,
    float* __restrict__ x_norm,
    int* __restrict__ active_count,
    int* __restrict__ default_cut_cols,
    int row, int tx, float* __restrict__ smem) {
  if (row == 0 && tx == 0) {
    active_count[0] = 0;
  }
  if (tx == 0) {
    default_cut_cols[row] = -1;
  }
  float sum_sq = 0.0f;
  const __nv_bfloat162* A2 = reinterpret_cast<const __nv_bfloat162*>(
      reinterpret_cast<const __nv_bfloat16*>(A_ptr) + (size_t)row * K);
  for (int k2 = tx; k2 < K / 2; k2 += THREADS) {
    const float2 f2 = __bfloat1622float2(A2[k2]);
    sum_sq = fmaf(f2.x, f2.x, sum_sq);
    sum_sq = fmaf(f2.y, f2.y, sum_sq);
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
  }
  if (lane == 0) smem[warp_id] = sum_sq;
  __syncthreads();
  if (warp_id == 0) {
    sum_sq = (lane < WARPS) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    if (lane == 0) {
      x_norm[row] = sqrtf(sum_sq) * 1.0001f + 1e-12f;
    }
  }
}

template <int BM, int BN, int THREADS, int OUT_BF16>
__device__ __forceinline__ void vllm_vocab_screen_tile_epilogue(
    const float* __restrict__ c_frag,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_bound,
    const float* __restrict__ x_norm,
    const int* __restrict__ cut_cols,
    float* __restrict__ u_buf,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ smem_u,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    float* __restrict__ tile_max_u,
    int by, int bx, int M, int N, int vocab, int num_tiles, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      const int row = by * BM + r;
      const float xn = (row < M) ? x_norm[row] : 0.0f;
      const int cut_col = (row < M) ? cut_cols[row] : -1;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      float max_u = -CUDART_INF_F;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int col0 = base_col + n_tile * 8;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (row < M && col0 < vocab) {
          float u0 = -CUDART_INF_F;
          if (col0 != cut_col) {
            const float v0 = c_frag[idx0] * row_scale[col0];
            const float rb0 = row_bound[col0];
            u0 = v0 + xn * rb0;
            if (OUT_BF16 && rb0 < CUDART_INF_F) {
              u0 = __bfloat162float(__float2bfloat16_rn(u0));
            }
            if (rb0 < CUDART_INF_F && vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
              best_v = v0;
              best_i = col0;
            }
          }
          u_buf[(size_t)row * N + col0] = u0;
          if (!(u0 < max_u)) max_u = u0;
        }
        const int col1 = col0 + 1;
        if (row < M && col1 < vocab) {
          float u1 = -CUDART_INF_F;
          if (col1 != cut_col) {
            const float v1 = c_frag[idx0 + 1] * row_scale[col1];
            const float rb1 = row_bound[col1];
            u1 = v1 + xn * rb1;
            if (OUT_BF16 && rb1 < CUDART_INF_F) {
              u1 = __bfloat162float(__float2bfloat16_rn(u1));
            }
            if (rb1 < CUDART_INF_F && vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
              best_v = v1;
              best_i = col1;
            }
          }
          u_buf[(size_t)row * N + col1] = u1;
          if (!(u1 < max_u)) max_u = u1;
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        const float ou = __shfl_xor_sync(0xffffffffu, max_u, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
        if (!(ou < max_u)) max_u = ou;
      }
      if (WARPS_N == 1) {
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
          tile_max_u[slot] = max_u;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
          smem_u[r * WARPS_N + warp_n] = max_u;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        float max_u = smem_u[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          const float u = smem_u[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
          if (!(u < max_u)) max_u = u;
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
        tile_max_u[slot] = max_u;
      }
    }
  }
}
#define vllm_vocab_screen_epilogue_clocal(BM, BN, THREADS, OUT_BF16, rscale, rbound, xnorm, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, num_tiles, tx) \
  vllm_vocab_screen_tile_epilogue<BM, BN, THREADS, OUT_BF16>(C_local, rscale, rbound, xnorm, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, num_tiles, tx)

template <int BM, int BN, int THREADS, int OUT_BF16>
__device__ __forceinline__ void vllm_vocab_markov_screen_tile_epilogue(
    const float* __restrict__ c_frag,
    const float* __restrict__ u_base,
    const float* __restrict__ row_bound,
    const float* __restrict__ x_norm,
    float* __restrict__ bias_buf,
    float* __restrict__ u_buf,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ smem_u,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    float* __restrict__ tile_max_u,
    int* __restrict__ active_count,
    int* __restrict__ cut_cols,
    int by, int bx, int M, int N, int vocab, int num_tiles, int tx) {
  if (bx == 0 && by == 0 && tx == 0) {
    active_count[0] = 0;
  }
  if (bx == 0 && (by * BM + tx) < M) {
    cut_cols[by * BM + tx] = -1;
  }
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      const int row = by * BM + r;
      const float xn = (row < M) ? x_norm[row] : 0.0f;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      float max_u = -CUDART_INF_F;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int col0 = base_col + n_tile * 8;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (row < M && col0 < vocab) {
          const float bias0 = c_frag[idx0];
          const float ub0 = u_base[(size_t)row * N + col0];
          const float rb0 = row_bound[col0];
          bias_buf[(size_t)row * N + col0] = bias0;
          float u0;
          if (ub0 != ub0 || bias0 != bias0 || !(rb0 < CUDART_INF_F) || !(ub0 < CUDART_INF_F)) {
            u0 = CUDART_INF_F;
          } else {
            u0 = __fadd_ru(ub0, bias0);
            if (OUT_BF16) {
              u0 += (fabsf(ub0) + fabsf(u0)) * (1.0f / 256.0f) + 1e-5f;
            }
            const float v0 = (ub0 - xn * rb0) + bias0;
            if (vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
              best_v = v0;
              best_i = col0;
            }
          }
          u_buf[(size_t)row * N + col0] = u0;
          if (!(u0 < max_u)) max_u = u0;
        }
        const int col1 = col0 + 1;
        if (row < M && col1 < vocab) {
          const float bias1 = c_frag[idx0 + 1];
          const float ub1 = u_base[(size_t)row * N + col1];
          const float rb1 = row_bound[col1];
          bias_buf[(size_t)row * N + col1] = bias1;
          float u1;
          if (ub1 != ub1 || bias1 != bias1 || !(rb1 < CUDART_INF_F) || !(ub1 < CUDART_INF_F)) {
            u1 = CUDART_INF_F;
          } else {
            u1 = __fadd_ru(ub1, bias1);
            if (OUT_BF16) {
              u1 += (fabsf(ub1) + fabsf(u1)) * (1.0f / 256.0f) + 1e-5f;
            }
            const float v1 = (ub1 - xn * rb1) + bias1;
            if (vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
              best_v = v1;
              best_i = col1;
            }
          }
          u_buf[(size_t)row * N + col1] = u1;
          if (!(u1 < max_u)) max_u = u1;
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        const float ou = __shfl_xor_sync(0xffffffffu, max_u, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
        if (!(ou < max_u)) max_u = ou;
      }
      if (WARPS_N == 1) {
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
          tile_max_u[slot] = max_u;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
          smem_u[r * WARPS_N + warp_n] = max_u;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        float max_u = smem_u[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          const float u = smem_u[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
          if (!(u < max_u)) max_u = u;
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
        tile_max_u[slot] = max_u;
      }
    }
  }
}
#define vllm_vocab_markov_screen_epilogue_clocal(BM, BN, THREADS, OUT_BF16, ubase, rbound, xnorm, bbuf, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, actcnt, ccols, by, bx, M, N, vocab, num_tiles, tx) \
  vllm_vocab_markov_screen_tile_epilogue<BM, BN, THREADS, OUT_BF16>(C_local, ubase, rbound, xnorm, bbuf, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, actcnt, ccols, by, bx, M, N, vocab, num_tiles, tx)

template <int THREADS, int K, int BASE_MINUS_ONE, int OUT_BF16, int BN, bool HAS_BIAS = false>
__device__ __forceinline__ void vllm_vocab_row_thresholds(
    const void* __restrict__ A_ptr,
    const unsigned char* __restrict__ W,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    const float* __restrict__ x_norm,
    const float* __restrict__ row_mma_tol,
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ tile_max_u,
    float* __restrict__ u_buf,
    float* __restrict__ row_thresh,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    int* __restrict__ smem_chosen,
    int m, int N, int vocab, int num_tiles, int E, int top_k, int tx,
    const float* __restrict__ bias_buf = nullptr) {
  constexpr int WARPS = THREADS >> 5;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  if (top_k > 16) {
    if (tx == 0) row_thresh[m] = -CUDART_INF_F;
    return;
  }
  const int n_sel = (top_k < 1) ? 1 : top_k;
  float min_t_val = -CUDART_INF_F;
  const int base = m * num_tiles;
  constexpr int ROW_BYTES = K + K / 2;
  constexpr int GROUPS = K / 128;
  constexpr int TOTAL_SLICES = GROUPS * 4;
  const __nv_bfloat16* a_row = reinterpret_cast<const __nv_bfloat16*>(A_ptr) + (size_t)m * K;

  for (int k_idx = 0; k_idx < n_sel; ++k_idx) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    for (int t = tx; t < num_tiles; t += THREADS) {
      const int idx = partial_idxs[base + t];
      bool already = false;
      for (int q = 0; q < k_idx; ++q) {
        if (idx == smem_chosen[q]) {
          already = true;
          break;
        }
      }
      if (!already) {
        const float v = partial_vals[base + t];
        if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
          best_v = v;
          best_i = idx;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_chosen[k_idx] = best_i;
      }
    }
    __syncthreads();
    const int v_hat = smem_chosen[k_idx];
    if (v_hat < 0 || v_hat >= vocab) {
      if (tx == 0) min_t_val = -CUDART_INF_F;
      break;
    }

    const unsigned char* w_row = W + (size_t)v_hat * ROW_BYTES;
    float dot = 0.0f;
    for (int s_idx = tx; s_idx < TOTAL_SLICES; s_idx += THREADS) {
      const int g = s_idx >> 2;
      const int c = (s_idx & 3) * 16;
      alignas(16) __nv_bfloat16 out_a[16];
      alignas(16) __nv_bfloat16 out_b[16];
      vllm_vocab_decode_vec16<BASE_MINUS_ONE>(
          w_row + g * 128 + c,
          w_row + g * 128 + 64 + c,
          w_row + K + g * 64 + c,
          out_a,
          out_b);
      const __nv_bfloat162* a_va = reinterpret_cast<const __nv_bfloat162*>(a_row + g * 128 + c);
      const __nv_bfloat162* a_vb = reinterpret_cast<const __nv_bfloat162*>(a_row + g * 128 + 64 + c);
      const __nv_bfloat162* w_va = reinterpret_cast<const __nv_bfloat162*>(out_a);
      const __nv_bfloat162* w_vb = reinterpret_cast<const __nv_bfloat162*>(out_b);
      #pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float2 af_a = __bfloat1622float2(a_va[v]);
        const float2 wf_a = __bfloat1622float2(w_va[v]);
        dot = fmaf(af_a.x, wf_a.x, dot);
        dot = fmaf(af_a.y, wf_a.y, dot);
        const float2 af_b = __bfloat1622float2(a_vb[v]);
        const float2 wf_b = __bfloat1622float2(w_vb[v]);
        dot = fmaf(af_b.x, wf_b.x, dot);
        dot = fmaf(af_b.y, wf_b.y, dot);
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    }
    if (lane == 0) {
      smem_v[warp_id] = dot;
    }
    __syncthreads();
    if (warp_id == 0) {
      dot = (lane < WARPS) ? smem_v[lane] : 0.0f;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
      }
      if (lane == 0) {
        if (E > 0) {
          const int start = row_offsets[v_hat];
          const int end = row_offsets[v_hat + 1];
          for (int index = start; index < end; ++index) {
            const int entry = exception_entries[index];
            const unsigned short bits = (unsigned short)(entry & 0xFFFF);
            const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
            const int exc_col = entry >> 16;
            dot += val * __bfloat162float(a_row[exc_col]);
          }
        }
        float tol = x_norm[m] * row_mma_tol[v_hat];
        float t_val = dot - tol;
        if constexpr (HAS_BIAS) {
          const float bias_val = bias_buf[(size_t)m * N + v_hat];
          if (OUT_BF16) {
            t_val = __bfloat162float(__float2bfloat16_rn(t_val)) - fabsf(t_val) * (1.0f / 128.0f) - 1e-5f;
          }
          t_val += bias_val;
          if (OUT_BF16) {
            t_val = t_val - fabsf(t_val) * (1.0f / 128.0f) - 1e-5f;
          } else {
            t_val = t_val - fabsf(t_val) * 2e-7f - 1e-6f;
          }
        } else if (OUT_BF16) {
          t_val = t_val - fabsf(t_val) * (1.0f / 128.0f) - 1e-5f;
        }
        if (t_val != t_val) {
          t_val = -CUDART_INF_F;
        }
        min_t_val = (k_idx == 0) ? t_val : fminf(min_t_val, t_val);
        u_buf[(size_t)m * N + v_hat] = CUDART_INF_F;
        tile_max_u[m * num_tiles + (v_hat / BN)] = CUDART_INF_F;
      }
    }
    __syncthreads();
  }
  if (tx == 0) {
    row_thresh[m] = min_t_val;
  }
}

template <int GRID_BLOCKS, int THREADS, int BN, int MAX_ROWS>
__device__ __forceinline__ void vllm_vocab_compact_tiles(
    const float* __restrict__ row_thresh,
    const float* __restrict__ tile_max_u,
    const float* __restrict__ u_buf,
    int* __restrict__ active_cols,
    int* __restrict__ active_count,
    float* __restrict__ T_smem,
    int M, int N, int vocab, int num_tiles, int block_idx, int tx) {
  // M counts all verification rows, including drafts. The shared cache
  // is optional. Every thread in the block takes the same branch.
  const float* thresholds = row_thresh;
  if (M <= MAX_ROWS) {
    for (int m = tx; m < M; m += THREADS) {
      T_smem[m] = row_thresh[m];
    }
    __syncthreads();
    thresholds = T_smem;
  }

  constexpr int WARPS_PER_BLOCK = THREADS >> 5;
  constexpr int TOTAL_WARPS = GRID_BLOCKS * WARPS_PER_BLOCK;
  const int global_warp = block_idx * WARPS_PER_BLOCK + (tx >> 5);
  const int lane = tx & 31;

  for (int bx = global_warp; bx < num_tiles; bx += TOTAL_WARPS) {
    bool tile_alive = false;
    for (int m = lane; m < M; m += 32) {
      const float tu = tile_max_u[m * num_tiles + bx];
      const float tm = thresholds[m];
      if (!(tu < tm)) {
        tile_alive = true;
      }
    }
    if (__any_sync(0xffffffffu, tile_alive)) {
      const int col = bx * BN + lane;
      bool col_alive = false;
      if (lane < BN && col < vocab) {
        for (int m = 0; m < M; ++m) {
          const float u = u_buf[(size_t)m * N + col];
          const float tm = thresholds[m];
          if (!(u < tm)) {
            col_alive = true;
            break;
          }
        }
      }
      const unsigned int mask = __ballot_sync(0xffffffffu, col_alive);
      if (mask != 0u) {
        int base_idx = 0;
        if (lane == 0) {
          base_idx = atomicAdd(&active_count[0], __popc(mask));
        }
        base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
        if (col_alive) {
          const int offset = __popc(mask & ((1u << lane) - 1u));
          active_cols[base_idx + offset] = col;
        }
      }
    }
  }
}

template <int BM, int BN, int THREADS, int K, int OUT_BF16, bool HAS_BIAS = false>
__device__ __forceinline__ void vllm_vocab_refine_tile_argmax(
    const float* __restrict__ c_frag,
    const void* __restrict__ A_ptr,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    const int* __restrict__ cols_shared,
    const int* __restrict__ cut_cols,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ refined_vals,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int by, int bx, int M, int N, int num_active, int num_tiles, int E, int tx,
    const float* __restrict__ bias_buf = nullptr) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int local_base_col = warp_n * (MMA_N * 8) + lane_col;
  const __nv_bfloat16* A_bf16 = reinterpret_cast<const __nv_bfloat16*>(A_ptr);

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      const int row = by * BM + r;
      const int cut_col = (row < M) ? cut_cols[row] : -1;
      const int token = (row < M) ? row : (M - 1);
      const __nv_bfloat16* a_row = A_bf16 + (size_t)token * K;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int j0 = local_base_col + n_tile * 8;
        const int slot0 = bx * BN + j0;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (row < M && slot0 < num_active) {
          const int col0 = cols_shared[j0];
          float v0;
          if (col0 == cut_col) {
            v0 = -CUDART_INF_F;
          } else {
            v0 = c_frag[idx0];
            if (E > 0) {
              const int start = row_offsets[col0];
              const int end = row_offsets[col0 + 1];
              for (int index = start; index < end; ++index) {
                const int entry = exception_entries[index];
                const unsigned short bits = (unsigned short)(entry & 0xFFFF);
                const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                const int exc_col = entry >> 16;
                v0 += val * __bfloat162float(a_row[exc_col]);
              }
            }
            if (OUT_BF16) {
              v0 = __bfloat162float(__float2bfloat16_rn(v0));
            }
            if constexpr (HAS_BIAS) {
              v0 += bias_buf[(size_t)row * N + col0];
              if (OUT_BF16) {
                v0 = __bfloat162float(__float2bfloat16_rn(v0));
              }
            }
          }
          refined_vals[(size_t)row * N + slot0] = v0;
          if (vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
            best_v = v0;
            best_i = col0;
          }
        }
        const int j1 = j0 + 1;
        const int slot1 = slot0 + 1;
        if (row < M && slot1 < num_active) {
          const int col1 = cols_shared[j1];
          float v1;
          if (col1 == cut_col) {
            v1 = -CUDART_INF_F;
          } else {
            v1 = c_frag[idx0 + 1];
            if (E > 0) {
              const int start = row_offsets[col1];
              const int end = row_offsets[col1 + 1];
              for (int index = start; index < end; ++index) {
                const int entry = exception_entries[index];
                const unsigned short bits = (unsigned short)(entry & 0xFFFF);
                const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                const int exc_col = entry >> 16;
                v1 += val * __bfloat162float(a_row[exc_col]);
              }
            }
            if (OUT_BF16) {
              v1 = __bfloat162float(__float2bfloat16_rn(v1));
            }
            if constexpr (HAS_BIAS) {
              v1 += bias_buf[(size_t)row * N + col1];
              if (OUT_BF16) {
                v1 = __bfloat162float(__float2bfloat16_rn(v1));
              }
            }
          }
          refined_vals[(size_t)row * N + slot1] = v1;
          if (vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
            best_v = v1;
            best_i = col1;
          }
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (WARPS_N == 1) {
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
      }
    }
  }
}
#define vllm_vocab_refine_tile_argmax_clocal(BM, BN, THREADS, K, OUT_BF16, A_ptr, exc_entries, row_offs, cols_sh, cutcols, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, num_active, num_tiles, E, tx) \
  vllm_vocab_refine_tile_argmax<BM, BN, THREADS, K, OUT_BF16>(C_local, A_ptr, exc_entries, row_offs, cols_sh, cutcols, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, num_active, num_tiles, E, tx)
#define vllm_vocab_markov_refine_tile_argmax_clocal(BM, BN, THREADS, K, OUT_BF16, A_ptr, exc_entries, row_offs, cols_sh, cutcols, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, num_active, num_tiles, E, tx, bbuf) \
  vllm_vocab_refine_tile_argmax<BM, BN, THREADS, K, OUT_BF16, true>(C_local, A_ptr, exc_entries, row_offs, cols_sh, cutcols, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, num_active, num_tiles, E, tx, bbuf)
"""


@tilelang.jit
def packed_vocab_projection(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """``C[M, N] = A @ W^T`` for BF16 ``A[M, K]`` and the packed ``W``, accumulated
    in FP32 and written as ``out_dtype`` (FP32 keeps the reference head's logits).

    Each pipeline step loads ``step_groups`` consecutive groups: longer
    contiguous runs of each row's bytes and codes.
    """
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * step_groups * slices
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_projection(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        C: T.Tensor((M, N), out_dtype),
    ):
        # Token tiles vary fastest: both tiles of a 96-row step read a vocabulary
        # block's packed weights back to back, the second from L2, instead of the
        # whole shard twice from DRAM. Each block computes the same as before.
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            T.import_source(
                _GREEDY_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            # The copies run num_stages - 1 steps ahead; decoding and the GEMM
            # share the last stage, so the decoded weights need one buffer.
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                # Each item is 16 columns of a group's low half and the same
                # 16 of its high half, which share 16 code bytes.
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            # Out-of-window values, added after the dot product in list order.
            # Only the exception's own row changes; the others are selected
            # unchanged, so no other output gains a +0.0 (which would turn a
            # -0.0 into +0.0).
            T.call_extern(
                "handle",
                "vllm_vocab_apply_row_exceptions_clocal",
                block_M,
                block_N,
                threads,
                N,
                K,
                T.address_of(A[0, 0]),
                T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                by,
                bx,
                M,
                E,
                tx,
            )
            T.copy(C_local, C[by * block_M, bx * block_N])

    return vocab_packed_projection


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_vocab_markov_greedy_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 64,
    num_stages: int = 1,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``Base + A @ W^T`` for BF16 Markov
    embeddings ``A[M, K]``, 12-bit packed weights ``W``, and strided base logits
    ``Base[M, N]``, reduced in each CTA's epilogue without materializing the
    ``[M, N]`` Markov bias tensor."""
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")
    base_stride = T.dynamic("base_stride", "int64")

    @T.prim_func
    def vocab_packed_markov_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_apply_row_exceptions_clocal",
                block_M,
                block_N,
                threads,
                N,
                K,
                T.address_of(A[0, 0]),
                T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                by,
                bx,
                M,
                E,
                tx,
            )
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(block_M, block_N):
                row = T.min(by * block_M + i, M - 1)
                col = T.min(bx * block_N + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_packed_markov_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def bf16_vocab_markov_greedy_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 256,
    num_stages: int = 2,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """Per-tile ``(max, shard index)`` of ``Base + A @ B^T`` for BF16 Markov
    embeddings ``A[M, K]``, BF16 weights ``B[N, K]``, and strided base logits
    ``Base[M, N]``, reduced in each CTA's epilogue without materializing the
    ``[M, N]`` Markov bias tensor."""
    k_blocks = tilelang.cdiv(K, block_K)
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    base_stride = T.dynamic("base_stride", "int64")

    @T.prim_func
    def vocab_bf16_markov_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N, K), T.bfloat16),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            B_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            tx = T.get_thread_binding()
            T.clear(C_local)
            for ko in (
                T.serial(k_blocks)
                if num_stages <= 1
                else T.Pipelined(k_blocks, num_stages=num_stages)
            ):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(block_M, block_N):
                row = T.min(by * block_M + i, M - 1)
                col = T.min(bx * block_N + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_argmax_clocal",
                        block_M,
                        block_N,
                        threads,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                by,
                bx,
                M,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_bf16_markov_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def packed_vocab_markov_screen_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 1,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Markov bias projection combined with pre-screened ``U_base[M, N]`` upper
    bounds to emit exact ``bias_buf``, certified Markov upper bounds ``u_buf``,
    tile max upper bounds, and candidate argmax partials."""
    assert K % (GROUP * step_groups) == 0
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_markov_screen_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        U_base: T.Tensor((M, N), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        bias_buf: T.Tensor((M, N), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        vocab: T.int32,
        reverse: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx_raw, by):
            pdl.chain()
            bx = T.if_then_else(reverse != 0, num_tiles - 1 - bx_raw, bx_raw)
            T.import_source(
                _GREEDY_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W[bx * block_N, s * STEP], low_shared)
                T.copy(W[bx * block_N, K + s * (STEP // 2)], code_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_apply_row_exceptions_clocal",
                block_M,
                block_N,
                threads,
                N,
                K,
                T.address_of(A[0, 0]),
                T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                by,
                bx,
                M,
                E,
                tx,
            )
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_markov_screen_epilogue_clocal",
                block_M,
                block_N,
                threads,
                out_bf16,
                T.address_of(U_base[0, 0]),
                T.address_of(row_bound[0]),
                T.address_of(x_norm[0]),
                T.address_of(bias_buf[0, 0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_u[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(tile_max_u[0, 0]),
                T.address_of(active_count[0]),
                T.address_of(cut_cols[0]),
                by,
                bx,
                M,
                N,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_packed_markov_screen_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def bf16_vocab_markov_screen_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 32,
    block_K: int = 256,
    num_stages: int = 1,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """BF16 Markov screen counterpart of ``packed_vocab_markov_screen_partials``."""
    k_blocks = tilelang.cdiv(K, block_K)
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    out_bf16 = 1 if out_dtype != T.float32 else 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_bf16_markov_screen_partials(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N, K), T.bfloat16),
        U_base: T.Tensor((M, N), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        bias_buf: T.Tensor((M, N), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        vocab: T.int32,
        reverse: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx_raw, by):
            pdl.chain()
            bx = T.if_then_else(reverse != 0, num_tiles - 1 - bx_raw, bx_raw)
            T.import_source(
                _GREEDY_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            B_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            tx = T.get_thread_binding()
            T.clear(C_local)
            for ko in (
                T.serial(k_blocks)
                if num_stages <= 1
                else T.Pipelined(k_blocks, num_stages=num_stages)
            ):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_markov_screen_epilogue_clocal",
                block_M,
                block_N,
                threads,
                out_bf16,
                T.address_of(U_base[0, 0]),
                T.address_of(row_bound[0]),
                T.address_of(x_norm[0]),
                T.address_of(bias_buf[0, 0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_u[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(tile_max_u[0, 0]),
                T.address_of(active_count[0]),
                T.address_of(cut_cols[0]),
                by,
                bx,
                M,
                N,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_bf16_markov_screen_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_vocab_greedy_pairs(
    num_tiles: int,
    pair_width: int = 4,
    threads: int = 256,
    top2: bool = False,
):
    """Reduce per-tile ``(max, shard index)`` partials into each row's ``(max, global
    index)`` pair in the first two columns of ``pairs[M, pair_width]``; with
    ``top2``, also the runner-up ``greedy_markov_shard_pair(top2=True)`` reports
    (the best maximum of the row's other ``GREEDY_PART``-column parts) in columns
    2 and 3."""
    assert not top2 or pair_width >= 4
    warps = threads // 32
    finish = (
        f"vllm_vocab_finish_argmax_top2<{threads}, {pair_width}, {GREEDY_PART}>"
        if top2
        else f"vllm_vocab_finish_argmax<{threads}, {pair_width}>"
    )
    M = T.dynamic("M")

    @T.prim_func
    def vocab_greedy_finish(
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        pairs: T.Tensor((M, pair_width), T.float32),
        vocab_start: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                finish,
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(pairs[0, 0]),
                row,
                num_tiles,
                vocab_start,
                tx,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
            )

    return vocab_greedy_finish


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_packed_markov_top2_exact(
    N: int,
    K: int,
    exponent_base: int,
    num_tiles: int,
    block_N: int,
    step_groups: int = 1,
    out_dtype: T.dtype = T.bfloat16,
):
    """Exact full-vocabulary top-2 finish for packed BF16 Markov heads.

    Reduces ``[M, num_tiles]`` partials to find the global winner and best
    other-tile runner-up, then rescores only the single winning ``rescore_BN``
    tile using the exact same ``T.gemm`` and exception accumulation as
    ``packed_vocab_markov_greedy_partials``, guaranteeing bit-exact
    full-vocabulary top-2 in both ``bfloat16`` and ``float32``.
    """
    rescore_BN = max(block_N, 32)
    rescore_tiles = (N + rescore_BN - 1) // rescore_BN
    assert K % (GROUP * step_groups) == 0
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = rescore_BN * step_groups * slices
    threads = 128
    M = T.dynamic("M")
    E = T.dynamic("E")
    base_stride = T.dynamic("base_stride", "int64")
    pair_width = T.dynamic("pair_width")
    pair_stride = T.dynamic("pair_stride", "int64")

    @T.prim_func
    def finish_packed_markov_top2_exact_kernel(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        pairs: T.StridedTensor((M, pair_width), (pair_stride, 1), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(M, threads=threads) as row:
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((16, STEP), T.bfloat16)
            low_shared = T.alloc_shared((rescore_BN, STEP), T.uint8)
            code_shared = T.alloc_shared((rescore_BN, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((rescore_BN, STEP), T.bfloat16)
            smem_v = T.alloc_shared((8,), T.float32)
            smem_i = T.alloc_shared((8,), T.int32)
            smem_v2 = T.alloc_shared((4,), T.float32)
            smem_i2 = T.alloc_shared((4,), T.int32)
            smem_win_bx = T.alloc_shared((1,), T.int32)
            C_local = T.alloc_fragment((16, rescore_BN), T.float32)
            C_round = T.alloc_fragment((16, rescore_BN), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()

            T.call_extern(
                "handle",
                "vllm_vocab_partials_top2_reduce",
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_v2[0]),
                T.address_of(smem_i2[0]),
                T.address_of(smem_win_bx[0]),
                row,
                num_tiles,
                rescore_BN,
                rescore_tiles,
                tx,
            )
            win_bx = smem_win_bx[0]
            T.clear(C_local)
            for s in T.serial(steps):
                for i, k in T.Parallel(16, STEP):
                    A_shared[i, k] = A[row, s * STEP + k]
                for j, k in T.Parallel(rescore_BN, STEP):
                    col = T.min(win_bx * rescore_BN + j, N - 1)
                    low_shared[j, k] = W[col, s * STEP + k]
                for j, k in T.Parallel(rescore_BN, STEP // 2):
                    col = T.min(win_bx * rescore_BN + j, N - 1)
                    code_shared[j, k] = W[col, K + s * (STEP // 2) + k]
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        rem = item % (step_groups * slices)
                        g = rem // slices
                        c = (rem % slices) * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_shared[j, g * HALF + c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_apply_row_exceptions_clocal",
                16,
                rescore_BN,
                threads,
                N,
                K,
                T.address_of(A[row, 0]),
                T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                0,
                win_bx,
                1,
                E,
                tx,
            )
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(16, rescore_BN):
                col = T.min(win_bx * rescore_BN + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_second_clocal",
                rescore_BN,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_v2[0]),
                T.address_of(smem_i2[0]),
                T.address_of(pairs[0, 0]),
                row,
                win_bx,
                vocab,
                vocab_start,
                pair_stride,
                tx,
            )

    return finish_packed_markov_top2_exact_kernel


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_bf16_markov_top2_exact(
    N: int,
    K: int,
    num_tiles: int,
    block_N: int,
    block_K: int = 256,
    out_dtype: T.dtype = T.bfloat16,
):
    """Exact full-vocabulary top-2 finish for BF16 Markov heads.

    Uses the exact same ``T.gemm`` over the single winning ``rescore_BN`` tile
    as ``bf16_vocab_markov_greedy_partials``, guaranteeing bit-exact
    full-vocabulary top-2 in both ``bfloat16`` and ``float32``.
    """
    rescore_BN = max(block_N, 32)
    rescore_tiles = (N + rescore_BN - 1) // rescore_BN
    k_blocks = tilelang.cdiv(K, block_K)
    threads = 128
    M = T.dynamic("M")
    base_stride = T.dynamic("base_stride", "int64")
    pair_width = T.dynamic("pair_width")
    pair_stride = T.dynamic("pair_stride", "int64")

    @T.prim_func
    def finish_bf16_markov_top2_exact_kernel(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N, K), T.bfloat16),
        Base: T.StridedTensor((M, N), (base_stride, 1), out_dtype),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        pairs: T.StridedTensor((M, pair_width), (pair_stride, 1), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(M, threads=threads) as row:
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((16, block_K), T.bfloat16)
            B_shared = T.alloc_shared((rescore_BN, block_K), T.bfloat16)
            smem_v = T.alloc_shared((8,), T.float32)
            smem_i = T.alloc_shared((8,), T.int32)
            smem_v2 = T.alloc_shared((4,), T.float32)
            smem_i2 = T.alloc_shared((4,), T.int32)
            smem_win_bx = T.alloc_shared((1,), T.int32)
            C_local = T.alloc_fragment((16, rescore_BN), T.float32)
            C_round = T.alloc_fragment((16, rescore_BN), out_dtype)
            tx = T.get_thread_binding()

            T.call_extern(
                "handle",
                "vllm_vocab_partials_top2_reduce",
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_v2[0]),
                T.address_of(smem_i2[0]),
                T.address_of(smem_win_bx[0]),
                row,
                num_tiles,
                rescore_BN,
                rescore_tiles,
                tx,
            )
            win_bx = smem_win_bx[0]
            T.clear(C_local)
            for ko in T.serial(k_blocks):
                for i, k in T.Parallel(16, block_K):
                    kk = ko * block_K + k
                    A_shared[i, k] = T.if_then_else(
                        kk < K, A[row, T.min(kk, K - 1)], T.Cast(T.bfloat16, 0)
                    )
                for j, k in T.Parallel(rescore_BN, block_K):
                    col = T.min(win_bx * rescore_BN + j, N - 1)
                    kk = ko * block_K + k
                    B_shared[j, k] = T.if_then_else(
                        kk < K, B[col, T.min(kk, K - 1)], T.Cast(T.bfloat16, 0)
                    )
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            for i, j in T.Parallel(16, rescore_BN):
                col = T.min(win_bx * rescore_BN + j, N - 1)
                C_local[i, j] = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
            if out_dtype != T.float32:
                T.copy(C_local, C_round)
                T.copy(C_round, C_local)
            T.call_extern(
                "handle",
                "vllm_vocab_tile_second_clocal",
                rescore_BN,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_v2[0]),
                T.address_of(smem_i2[0]),
                T.address_of(pairs[0, 0]),
                row,
                win_bx,
                vocab,
                vocab_start,
                pair_stride,
                tx,
            )

    return finish_bf16_markov_top2_exact_kernel








@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def x_norm_kernel(K: int, threads: int = 256):
    warps = threads // 32
    M = T.dynamic("M")

    @T.prim_func
    def vocab_x_norm(
        A: T.Tensor((M, K), T.bfloat16),
        x_norm: T.Tensor((M,), T.float32),
        active_count: T.Tensor((1,), T.int32),
        default_cut_cols: T.Tensor((M,), T.int32),
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            smem = T.alloc_shared((warps,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_compute_x_norm<{threads}, {K}>",
                T.address_of(A[0, 0]),
                T.address_of(x_norm[0]),
                T.address_of(active_count[0]),
                T.address_of(default_cut_cols[0]),
                row,
                tx,
                T.address_of(smem[0]),
            )

    return vocab_x_norm


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def screen_vocab_greedy_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 4,
    threads: int = 128,
    step_groups: int = 2,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_screen_greedy_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_q: T.Tensor((N, K), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        vocab: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(
                _GREEDY_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((block_N, STEP), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_q[bx * block_N, s * STEP], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = q_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = q_shared[j, g * GROUP + HALF + c + v]
                        T.call_extern(
                            "handle",
                            "vllm_vocab_decode_q8_vec16",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_screen_epilogue_clocal",
                block_M,
                block_N,
                threads,
                1 if out_dtype != T.float32 else 0,
                T.address_of(row_scale[0]),
                T.address_of(row_bound[0]),
                T.address_of(x_norm[0]),
                T.address_of(cut_cols[0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_u[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(tile_max_u[0, 0]),
                by,
                bx,
                M,
                N,
                vocab,
                num_tiles,
                tx,
            )

    return vocab_screen_greedy_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def row_thresholds_kernel(
    N: int,
    K: int,
    exponent_base: int,
    block_N: int = 32,
    threads: int = 256,
    out_dtype: T.dtype = T.bfloat16,
    *,
    has_bias: bool = False,
):
    row_bytes = K + K // 2
    num_tiles = (N + block_N - 1) // block_N
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    warps = threads // 32
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.macro
    def _body(A, W, exception_entries, row_offsets, x_norm, row_mma_tol, partial_vals, partial_idxs, tile_max_u, u_buf, row_thresh, vocab, top_k, bias_buf=None):
        with T.Kernel(M, threads=threads) as (m,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            smem_chosen = T.alloc_shared((16,), T.int32)
            tx = T.get_thread_binding()
            if has_bias:
                T.call_extern(
                    "handle",
                    f"vllm_vocab_row_thresholds<{threads}, {K}, {base_minus_one}, {out_bf16}, {block_N}, true>",
                    T.address_of(A[0, 0]),
                    T.address_of(W[0, 0]),
                    T.address_of(exception_entries[0]),
                    T.address_of(row_offsets[0]),
                    T.address_of(x_norm[0]),
                    T.address_of(row_mma_tol[0]),
                    T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]),
                    T.address_of(tile_max_u[0, 0]),
                    T.address_of(u_buf[0, 0]),
                    T.address_of(row_thresh[0]),
                    T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]),
                    T.address_of(smem_chosen[0]),
                    m,
                    N,
                    vocab,
                    num_tiles,
                    E,
                    top_k,
                    tx,
                    T.address_of(bias_buf[0, 0]),
                )
            else:
                T.call_extern(
                    "handle",
                    f"vllm_vocab_row_thresholds<{threads}, {K}, {base_minus_one}, {out_bf16}, {block_N}>",
                    T.address_of(A[0, 0]),
                    T.address_of(W[0, 0]),
                    T.address_of(exception_entries[0]),
                    T.address_of(row_offsets[0]),
                    T.address_of(x_norm[0]),
                    T.address_of(row_mma_tol[0]),
                    T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]),
                    T.address_of(tile_max_u[0, 0]),
                    T.address_of(u_buf[0, 0]),
                    T.address_of(row_thresh[0]),
                    T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]),
                    T.address_of(smem_chosen[0]),
                    m,
                    N,
                    vocab,
                    num_tiles,
                    E,
                    top_k,
                    tx,
                )

    if has_bias:
        @T.prim_func
        def vocab_markov_row_thresholds(
            A: T.Tensor((M, K), T.bfloat16),
            W: T.Tensor((N, row_bytes), T.uint8),
            exception_entries: T.Tensor((E,), T.int32),
            row_offsets: T.Tensor((N + 1,), T.int32),
            x_norm: T.Tensor((M,), T.float32),
            row_mma_tol: T.Tensor((N,), T.float32),
            partial_vals: T.Tensor((M, num_tiles), T.float32),
            partial_idxs: T.Tensor((M, num_tiles), T.int32),
            tile_max_u: T.Tensor((M, num_tiles), T.float32),
            u_buf: T.Tensor((M, N), T.float32),
            bias_buf: T.Tensor((M, N), T.float32),
            row_thresh: T.Tensor((M,), T.float32),
            vocab: T.int32,
            top_k: T.int32,
        ):
            _body(A, W, exception_entries, row_offsets, x_norm, row_mma_tol, partial_vals, partial_idxs, tile_max_u, u_buf, row_thresh, vocab, top_k, bias_buf)

        return vocab_markov_row_thresholds

    @T.prim_func
    def vocab_row_thresholds(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        x_norm: T.Tensor((M,), T.float32),
        row_mma_tol: T.Tensor((N,), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        row_thresh: T.Tensor((M,), T.float32),
        vocab: T.int32,
        top_k: T.int32,
    ):
        _body(A, W, exception_entries, row_offsets, x_norm, row_mma_tol, partial_vals, partial_idxs, tile_max_u, u_buf, row_thresh, vocab, top_k)

    return vocab_row_thresholds


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def compact_tiles_kernel(
    N: int,
    block_N: int = 32,
    grid_blocks: int = 64,
    threads: int = 256,
    max_rows: int = 256,
):
    num_tiles = (N + block_N - 1) // block_N
    M = T.dynamic("M")

    @T.prim_func
    def vocab_compact_tiles(
        row_thresh: T.Tensor((M,), T.float32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        vocab: T.int32,
    ):
        with T.Kernel(grid_blocks, threads=threads) as (block_idx,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            T_smem = T.alloc_shared((max_rows,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_compact_tiles<{grid_blocks}, {threads}, {block_N}, {max_rows}>",
                T.address_of(row_thresh[0]),
                T.address_of(tile_max_u[0, 0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(active_cols[0]),
                T.address_of(active_count[0]),
                T.address_of(T_smem[0]),
                M,
                N,
                vocab,
                num_tiles,
                block_idx,
                tx,
            )

    return vocab_compact_tiles


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def refine_vocab_greedy_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 32,
    threads: int = 128,
    step_groups: int = 2,
    out_dtype: T.dtype = T.bfloat16,
    *,
    has_bias: bool = False,
    grid_x: int = 0,
):
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    launch_x = min(grid_x, num_tiles) if grid_x > 0 else num_tiles
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.macro
    def _body(A, W, exception_entries, row_offsets, active_cols, active_count, cut_cols, refined_vals, partial_vals, partial_idxs, bias_buf=None):
        with T.Kernel(
            launch_x, T.ceildiv(M, block_M), threads=threads
        ) as (bx_grid, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            cols_shared = T.alloc_shared((block_N,), T.int32)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            num_active = T.alloc_var(T.int32, init=T.max(active_count[0], 1))
            active_tiles = T.ceildiv(num_active, block_N)
            rem_tiles = T.max(active_tiles - bx_grid, 0)
            iters = T.ceildiv(rem_tiles, launch_x) if grid_x > 0 else 1
            for tile_it in T.serial(iters):
                bx = bx_grid + tile_it * launch_x if grid_x > 0 else bx_grid
                if grid_x > 0 or bx * block_N < num_active:
                    for j_init in T.serial(T.ceildiv(block_N, threads)):
                        j_idx = j_init * threads + tx
                        if j_idx < block_N:
                            slot = T.min(bx * block_N + j_idx, num_active - 1)
                            cols_shared[j_idx] = T.if_then_else(
                                active_count[0] > 0, active_cols[slot], 0
                            )
                    T.clear(C_local)
                    if steps % 2 == 0 and items == 2 * threads:
                        low_a0_e = T.alloc_local((VEC,), T.uint8)
                        low_b0_e = T.alloc_local((VEC,), T.uint8)
                        codes0_e = T.alloc_local((VEC,), T.uint8)
                        low_a1_e = T.alloc_local((VEC,), T.uint8)
                        low_b1_e = T.alloc_local((VEC,), T.uint8)
                        codes1_e = T.alloc_local((VEC,), T.uint8)
                        low_a0_o = T.alloc_local((VEC,), T.uint8)
                        low_b0_o = T.alloc_local((VEC,), T.uint8)
                        codes0_o = T.alloc_local((VEC,), T.uint8)
                        low_a1_o = T.alloc_local((VEC,), T.uint8)
                        low_b1_o = T.alloc_local((VEC,), T.uint8)
                        codes1_o = T.alloc_local((VEC,), T.uint8)
                        T.sync_threads()
                        it0 = tx
                        j0 = it0 // (step_groups * slices)
                        g0 = it0 // slices % step_groups
                        c0 = it0 % slices * VEC
                        r0 = cols_shared[j0]
                        it1 = threads + tx
                        j1 = it1 // (step_groups * slices)
                        g1 = it1 // slices % step_groups
                        c1 = it1 % slices * VEC
                        r1 = cols_shared[j1]
                        for v in T.vectorized(VEC):
                            low_a0_e[v] = W[r0, g0 * GROUP + c0 + v]
                        for v in T.vectorized(VEC):
                            low_b0_e[v] = W[r0, g0 * GROUP + HALF + c0 + v]
                        for v in T.vectorized(VEC):
                            codes0_e[v] = W[r0, K + g0 * HALF + c0 + v]
                        for v in T.vectorized(VEC):
                            low_a1_e[v] = W[r1, g1 * GROUP + c1 + v]
                        for v in T.vectorized(VEC):
                            low_b1_e[v] = W[r1, g1 * GROUP + HALF + c1 + v]
                        for v in T.vectorized(VEC):
                            codes1_e[v] = W[r1, K + g1 * HALF + c1 + v]
                        for s2 in T.serial(steps // 2):
                            s_e = s2 * 2
                            s_o = s_e + 1
                            T.copy(A[by * block_M, s_e * STEP], A_shared)
                            ns_o = s_o * STEP
                            nsk_o = K + s_o * (STEP // 2)
                            for v in T.vectorized(VEC):
                                low_a0_o[v] = W[r0, ns_o + g0 * GROUP + c0 + v]
                            for v in T.vectorized(VEC):
                                low_b0_o[v] = W[r0, ns_o + g0 * GROUP + HALF + c0 + v]
                            for v in T.vectorized(VEC):
                                codes0_o[v] = W[r0, nsk_o + g0 * HALF + c0 + v]
                            for v in T.vectorized(VEC):
                                low_a1_o[v] = W[r1, ns_o + g1 * GROUP + c1 + v]
                            for v in T.vectorized(VEC):
                                low_b1_o[v] = W[r1, ns_o + g1 * GROUP + HALF + c1 + v]
                            for v in T.vectorized(VEC):
                                codes1_o[v] = W[r1, nsk_o + g1 * HALF + c1 + v]
                            T.call_extern(
                                "handle",
                                f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                T.address_of(low_a0_e[0]),
                                T.address_of(low_b0_e[0]),
                                T.address_of(codes0_e[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j0, g0 * GROUP + c0 + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j0, g0 * GROUP + HALF + c0 + v] = out_b[v]
                            T.call_extern(
                                "handle",
                                f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                T.address_of(low_a1_e[0]),
                                T.address_of(low_b1_e[0]),
                                T.address_of(codes1_e[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j1, g1 * GROUP + c1 + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j1, g1 * GROUP + HALF + c1 + v] = out_b[v]
                            T.sync_threads()
                            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                            T.sync_threads()
                            T.copy(A[by * block_M, s_o * STEP], A_shared)
                            if s_o + 1 < steps:
                                ns_e = (s_o + 1) * STEP
                                nsk_e = K + (s_o + 1) * (STEP // 2)
                                for v in T.vectorized(VEC):
                                    low_a0_e[v] = W[r0, ns_e + g0 * GROUP + c0 + v]
                                for v in T.vectorized(VEC):
                                    low_b0_e[v] = W[r0, ns_e + g0 * GROUP + HALF + c0 + v]
                                for v in T.vectorized(VEC):
                                    codes0_e[v] = W[r0, nsk_e + g0 * HALF + c0 + v]
                                for v in T.vectorized(VEC):
                                    low_a1_e[v] = W[r1, ns_e + g1 * GROUP + c1 + v]
                                for v in T.vectorized(VEC):
                                    low_b1_e[v] = W[r1, ns_e + g1 * GROUP + HALF + c1 + v]
                                for v in T.vectorized(VEC):
                                    codes1_e[v] = W[r1, nsk_e + g1 * HALF + c1 + v]
                            T.call_extern(
                                "handle",
                                f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                T.address_of(low_a0_o[0]),
                                T.address_of(low_b0_o[0]),
                                T.address_of(codes0_o[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j0, g0 * GROUP + c0 + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j0, g0 * GROUP + HALF + c0 + v] = out_b[v]
                            T.call_extern(
                                "handle",
                                f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                T.address_of(low_a1_o[0]),
                                T.address_of(low_b1_o[0]),
                                T.address_of(codes1_o[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j1, g1 * GROUP + c1 + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j1, g1 * GROUP + HALF + c1 + v] = out_b[v]
                            T.sync_threads()
                            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                            T.sync_threads()
                    else:
                        for s in T.serial(steps):
                            T.copy(A[by * block_M, s * STEP], A_shared)
                            for step in T.serial(T.ceildiv(items, threads)):
                                item = step * threads + tx
                                if items % threads == 0 or item < items:
                                    j = item // (step_groups * slices)
                                    g = item // slices % step_groups
                                    c = item % slices * VEC
                                    w_row = cols_shared[j]
                                    for v in T.vectorized(VEC):
                                        low_a[v] = W[w_row, s * STEP + g * GROUP + c + v]
                                    for v in T.vectorized(VEC):
                                        low_b[v] = W[w_row, s * STEP + g * GROUP + HALF + c + v]
                                    for v in T.vectorized(VEC):
                                        codes[v] = W[
                                            w_row, K + s * (STEP // 2) + g * HALF + c + v
                                        ]
                                    T.call_extern(
                                        "handle",
                                        f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                        T.address_of(low_a[0]),
                                        T.address_of(low_b[0]),
                                        T.address_of(codes[0]),
                                        T.address_of(out_a[0]),
                                        T.address_of(out_b[0]),
                                    )
                                    for v in T.vectorized(VEC):
                                        B_shared[j, g * GROUP + c + v] = out_a[v]
                                    for v in T.vectorized(VEC):
                                        B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                    if has_bias:
                        T.call_extern(
                            "handle",
                            "vllm_vocab_markov_refine_tile_argmax_clocal",
                            block_M,
                            block_N,
                            threads,
                            K,
                            out_bf16,
                            T.address_of(A[0, 0]),
                            T.address_of(exception_entries[0]),
                            T.address_of(row_offsets[0]),
                            T.address_of(cols_shared[0]),
                            T.address_of(cut_cols[0]),
                            T.address_of(smem_v[0]),
                            T.address_of(smem_i[0]),
                            T.address_of(refined_vals[0, 0]),
                            T.address_of(partial_vals[0, 0]),
                            T.address_of(partial_idxs[0, 0]),
                            by,
                            bx,
                            M,
                            N,
                            num_active,
                            num_tiles,
                            E,
                            tx,
                            T.address_of(bias_buf[0, 0]),
                        )
                    else:
                        T.call_extern(
                            "handle",
                            "vllm_vocab_refine_tile_argmax_clocal",
                            block_M,
                            block_N,
                            threads,
                            K,
                            out_bf16,
                            T.address_of(A[0, 0]),
                            T.address_of(exception_entries[0]),
                            T.address_of(row_offsets[0]),
                            T.address_of(cols_shared[0]),
                            T.address_of(cut_cols[0]),
                            T.address_of(smem_v[0]),
                            T.address_of(smem_i[0]),
                            T.address_of(refined_vals[0, 0]),
                            T.address_of(partial_vals[0, 0]),
                            T.address_of(partial_idxs[0, 0]),
                            by,
                            bx,
                            M,
                            N,
                            num_active,
                            num_tiles,
                            E,
                            tx,
                        )
                    if grid_x > 0:
                        T.sync_threads()

    if has_bias:
        @T.prim_func
        def vocab_packed_markov_refine_partials(
            A: T.Tensor((M, K), T.bfloat16),
            W: T.Tensor((N, row_bytes), T.uint8),
            exception_entries: T.Tensor((E,), T.int32),
            row_offsets: T.Tensor((N + 1,), T.int32),
            active_cols: T.Tensor((N,), T.int32),
            active_count: T.Tensor((1,), T.int32),
            cut_cols: T.Tensor((M,), T.int32),
            bias_buf: T.Tensor((M, N), T.float32),
            refined_vals: T.Tensor((M, N), T.float32),
            partial_vals: T.Tensor((M, num_tiles), T.float32),
            partial_idxs: T.Tensor((M, num_tiles), T.int32),
        ):
            _body(A, W, exception_entries, row_offsets, active_cols, active_count, cut_cols, refined_vals, partial_vals, partial_idxs, bias_buf)

        return vocab_packed_markov_refine_partials

    @T.prim_func
    def vocab_packed_refine_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        refined_vals: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
    ):
        _body(A, W, exception_entries, row_offsets, active_cols, active_count, cut_cols, refined_vals, partial_vals, partial_idxs)

    return vocab_packed_refine_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_active_vocab_greedy_pairs(
    N: int,
    num_tiles: int,
    block_N: int = 32,
    pair_width: int = 4,
    threads: int = 256,
    *,
    top2_pairs: bool = False,
):
    assert not top2_pairs or pair_width >= 4
    warps = threads // 32
    top2_flag = "true" if top2_pairs else "false"
    M = T.dynamic("M")
    topk_elems = T.dynamic("topk_elems")

    @T.prim_func
    def vocab_active_greedy_finish(
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        refined_vals: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        pairs: T.Tensor((M, pair_width), T.float32),
        row_topk: T.Tensor((topk_elems,), T.float32),
        vocab_start: T.int32,
        top_k: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            smem_chosen = T.alloc_shared((16,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_finish_active_argmax<{threads}, {pair_width}, {top2_flag}>",
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(refined_vals[0, 0]),
                T.address_of(active_cols[0]),
                T.address_of(active_count[0]),
                block_N,
                N,
                top_k,
                T.address_of(pairs[0, 0]),
                T.address_of(row_topk[0]),
                row,
                num_tiles,
                vocab_start,
                tx,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_chosen[0]),
            )

    return vocab_active_greedy_finish


_WIDE_GREEDY_MIN_ROWS = 128

_LOGITS_GREEDY_HEADER = (
    _GREEDY_HEADER
    + r"""
__device__ __forceinline__ void vllm_vocab_insert_top4(
    float v, int col,
    float& b0, int& i0, float& b1, int& i1,
    float& b2, int& i2, float& b3, int& i3) {
  if (!vllm_vocab_first_argmax_keep(v, col, b3, i3)) {
    return;
  }
  if (vllm_vocab_first_argmax_keep(v, col, b1, i1)) {
    b3 = b2; i3 = i2;
    b2 = b1; i2 = i1;
    if (vllm_vocab_first_argmax_keep(v, col, b0, i0)) {
      b1 = b0; i1 = i0;
      b0 = v; i0 = col;
    } else {
      b1 = v; i1 = col;
    }
  } else if (vllm_vocab_first_argmax_keep(v, col, b2, i2)) {
    b3 = b2; i3 = i2;
    b2 = v; i2 = col;
  } else {
    b3 = v; i3 = col;
  }
}

template <int THREADS, bool IS_BF16>
__device__ __forceinline__ void vllm_vocab_logits_greedy_pairs_row(
    const void* __restrict__ logits_ptr,
    const int* __restrict__ cut_cols,
    float* __restrict__ pairs,
    float* __restrict__ row_topk,
    int row, int N, int vocab, int vocab_start, int pair_width,
    int has_cut, int top_k, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i,
    int* __restrict__ smem_chosen) {
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  const int cut_col = has_cut ? cut_cols[row] : -1;
  const int k_sel = (top_k <= 1) ? 1 : ((top_k > 16) ? 16 : top_k);
  const size_t topk_base = (size_t)row * (2 * top_k);

  if (k_sel == 1) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    if constexpr (IS_BF16) {
      const __nv_bfloat16* __restrict__ row_ptr =
          reinterpret_cast<const __nv_bfloat16*>(logits_ptr) + (size_t)row * N;
      const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
      const int vec_end = aligned ? (vocab & ~7) : 0;
      const uint4* __restrict__ row_v = reinterpret_cast<const uint4*>(row_ptr);
      const int num_vec = vec_end >> 3;
      for (int vi = tx; vi < num_vec; vi += THREADS) {
        const uint4 pack = row_v[vi];
        const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&pack);
        const int base_c = vi << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = base_c + j;
          const float v = (col == cut_col) ? -CUDART_INF_F : __bfloat162float(vals[j]);
          if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
            best_v = v;
            best_i = col;
          }
        }
      }
      for (int col = vec_end + tx; col < vocab; col += THREADS) {
        const float v = (col == cut_col) ? -CUDART_INF_F : __bfloat162float(row_ptr[col]);
        if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
          best_v = v;
          best_i = col;
        }
      }
    } else {
      const float* __restrict__ row_ptr =
          reinterpret_cast<const float*>(logits_ptr) + (size_t)row * N;
      const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
      const int vec_end = aligned ? (vocab & ~3) : 0;
      const float4* __restrict__ row_v = reinterpret_cast<const float4*>(row_ptr);
      const int num_vec = vec_end >> 2;
      for (int vi = tx; vi < num_vec; vi += THREADS) {
        const float4 pack = row_v[vi];
        const float vals[4] = {pack.x, pack.y, pack.z, pack.w};
        const int base_c = vi << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = base_c + j;
          const float v = (col == cut_col) ? -CUDART_INF_F : vals[j];
          if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
            best_v = v;
            best_i = col;
          }
        }
      }
      for (int col = vec_end + tx; col < vocab; col += THREADS) {
        const float v = (col == cut_col) ? -CUDART_INF_F : row_ptr[col];
        if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
          best_v = v;
          best_i = col;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        pairs[(size_t)row * pair_width + 0] = best_v;
        pairs[(size_t)row * pair_width + 1] =
            (float)((long long)best_i + (long long)vocab_start);
        for (int pw = 2; pw < pair_width; ++pw) {
          pairs[(size_t)row * pair_width + pw] = 0.0f;
        }
      }
    }
    return;
  }

  if (k_sel <= 4) {
    float b0 = -CUDART_INF_F, b1 = -CUDART_INF_F, b2 = -CUDART_INF_F, b3 = -CUDART_INF_F;
    int i0 = 2147483647, i1 = 2147483647, i2 = 2147483647, i3 = 2147483647;
    if constexpr (IS_BF16) {
      const __nv_bfloat16* __restrict__ row_ptr =
          reinterpret_cast<const __nv_bfloat16*>(logits_ptr) + (size_t)row * N;
      const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
      const int vec_end = aligned ? (vocab & ~7) : 0;
      const uint4* __restrict__ row_v = reinterpret_cast<const uint4*>(row_ptr);
      const int num_vec = vec_end >> 3;
      for (int vi = tx; vi < num_vec; vi += THREADS) {
        const uint4 pack = row_v[vi];
        const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&pack);
        const int base_c = vi << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = base_c + j;
          const float v = (col == cut_col) ? -CUDART_INF_F : __bfloat162float(vals[j]);
          vllm_vocab_insert_top4(v, col, b0, i0, b1, i1, b2, i2, b3, i3);
        }
      }
      for (int col = vec_end + tx; col < vocab; col += THREADS) {
        const float v = (col == cut_col) ? -CUDART_INF_F : __bfloat162float(row_ptr[col]);
        vllm_vocab_insert_top4(v, col, b0, i0, b1, i1, b2, i2, b3, i3);
      }
    } else {
      const float* __restrict__ row_ptr =
          reinterpret_cast<const float*>(logits_ptr) + (size_t)row * N;
      const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
      const int vec_end = aligned ? (vocab & ~3) : 0;
      const float4* __restrict__ row_v = reinterpret_cast<const float4*>(row_ptr);
      const int num_vec = vec_end >> 2;
      for (int vi = tx; vi < num_vec; vi += THREADS) {
        const float4 pack = row_v[vi];
        const int base_c = vi << 2;
        vllm_vocab_insert_top4((base_c + 0 == cut_col) ? -CUDART_INF_F : pack.x, base_c + 0, b0, i0, b1, i1, b2, i2, b3, i3);
        vllm_vocab_insert_top4((base_c + 1 == cut_col) ? -CUDART_INF_F : pack.y, base_c + 1, b0, i0, b1, i1, b2, i2, b3, i3);
        vllm_vocab_insert_top4((base_c + 2 == cut_col) ? -CUDART_INF_F : pack.z, base_c + 2, b0, i0, b1, i1, b2, i2, b3, i3);
        vllm_vocab_insert_top4((base_c + 3 == cut_col) ? -CUDART_INF_F : pack.w, base_c + 3, b0, i0, b1, i1, b2, i2, b3, i3);
      }
      for (int col = vec_end + tx; col < vocab; col += THREADS) {
        const float v = (col == cut_col) ? -CUDART_INF_F : row_ptr[col];
        vllm_vocab_insert_top4(v, col, b0, i0, b1, i1, b2, i2, b3, i3);
      }
    }
    int cur = 0;
    for (int r = 0; r < k_sel; ++r) {
      float best_v = (cur == 0) ? b0 : ((cur == 1) ? b1 : ((cur == 2) ? b2 : ((cur == 3) ? b3 : -CUDART_INF_F)));
      int best_i = (cur == 0) ? i0 : ((cur == 1) ? i1 : ((cur == 2) ? i2 : ((cur == 3) ? i3 : 2147483647)));
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_v[warp_id] = best_v;
        smem_i[warp_id] = best_i;
      }
      __syncthreads();
      if (warp_id == 0) {
        best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
        best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
        #pragma unroll
        for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
          const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
          if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
          }
        }
        if (lane == 0) {
          smem_chosen[r] = best_i;
          if (r == 0) {
            pairs[(size_t)row * pair_width + 0] = best_v;
            pairs[(size_t)row * pair_width + 1] =
                (float)((long long)best_i + (long long)vocab_start);
            for (int pw = 2; pw < pair_width; ++pw) {
              pairs[(size_t)row * pair_width + pw] = 0.0f;
            }
          }
          row_topk[topk_base + r] =
              (r == 0) ? best_v : ((best_v != best_v) ? -CUDART_INF_F : best_v);
          row_topk[topk_base + top_k + r] =
              (float)((long long)best_i + (long long)vocab_start);
        }
      }
      __syncthreads();
      const int cur_i = (cur == 0) ? i0 : ((cur == 1) ? i1 : ((cur == 2) ? i2 : ((cur == 3) ? i3 : 2147483647)));
      if (cur < k_sel && cur_i == smem_chosen[r]) {
        ++cur;
      }
    }
    return;
  }

  for (int r = 0; r < k_sel; ++r) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    if constexpr (IS_BF16) {
      const __nv_bfloat16* __restrict__ row_ptr =
          reinterpret_cast<const __nv_bfloat16*>(logits_ptr) + (size_t)row * N;
      for (int col = tx; col < vocab; col += THREADS) {
        bool already = false;
        for (int q = 0; q < r; ++q) {
          if (col == smem_chosen[q]) {
            already = true;
            break;
          }
        }
        if (!already) {
          const float v = (col == cut_col) ? -CUDART_INF_F : __bfloat162float(row_ptr[col]);
          if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
            best_v = v;
            best_i = col;
          }
        }
      }
    } else {
      const float* __restrict__ row_ptr =
          reinterpret_cast<const float*>(logits_ptr) + (size_t)row * N;
      for (int col = tx; col < vocab; col += THREADS) {
        bool already = false;
        for (int q = 0; q < r; ++q) {
          if (col == smem_chosen[q]) {
            already = true;
            break;
          }
        }
        if (!already) {
          const float v = (col == cut_col) ? -CUDART_INF_F : row_ptr[col];
          if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
            best_v = v;
            best_i = col;
          }
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_chosen[r] = best_i;
        if (r == 0) {
          pairs[(size_t)row * pair_width + 0] = best_v;
          pairs[(size_t)row * pair_width + 1] =
              (float)((long long)best_i + (long long)vocab_start);
          for (int pw = 2; pw < pair_width; ++pw) {
            pairs[(size_t)row * pair_width + pw] = 0.0f;
          }
        }
        row_topk[topk_base + r] =
            (r == 0) ? best_v : ((best_v != best_v) ? -CUDART_INF_F : best_v);
        row_topk[topk_base + top_k + r] =
            (float)((long long)best_i + (long long)vocab_start);
      }
    }
    if (r + 1 < k_sel) {
      __syncthreads();
    }
  }
}
"""
)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def logits_greedy_pairs_kernel(
    N: int,
    out_dtype: T.dtype = T.bfloat16,
    threads: int = 256,
):
    """Single-pass vectorized row argmax / top-k reduction over materialized
    ``logits[M, N]`` matching ``finish_active_vocab_greedy_pairs`` bit-for-bit."""
    warps = threads // 32
    is_bf16 = "true" if out_dtype != T.float32 else "false"
    M = T.dynamic("M")
    pair_width = T.dynamic("pair_width")
    cut_len = T.dynamic("cut_len")
    topk_elems = T.dynamic("topk_elems")

    @T.prim_func
    def vocab_logits_greedy_pairs(
        logits: T.Tensor((M, N), out_dtype),
        cut_cols: T.Tensor((cut_len,), T.int32),
        pairs: T.Tensor((M, pair_width), T.float32),
        row_topk: T.Tensor((topk_elems,), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
        has_cut: T.int32,
        top_k: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(_LOGITS_GREEDY_HEADER)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            smem_chosen = T.alloc_shared((16,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_logits_greedy_pairs_row<{threads}, {is_bf16}>",
                T.address_of(logits[0, 0]),
                T.address_of(cut_cols[0]),
                T.address_of(pairs[0, 0]),
                T.address_of(row_topk[0]),
                row,
                N,
                vocab,
                vocab_start,
                pair_width,
                has_cut,
                top_k,
                tx,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_chosen[0]),
            )

    return vocab_logits_greedy_pairs


def build_screen_weights(
    packed: PackedBf16Weight,
    *,
    wq_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the 8-bit sign-magnitude screening table and certified Cauchy-Schwarz
    residual bounds in 1,024-row blocks."""
    count, width = packed.values.shape
    k = width * 2 // 3
    device = packed.values.device
    W_q = (
        wq_out
        if wq_out is not None
        else torch.empty((count, k), dtype=torch.uint8, device=device)
    )
    row_scale = torch.empty((count,), dtype=torch.float32, device=device)
    row_bound = torch.empty((count,), dtype=torch.float32, device=device)
    row_mma_tol = torch.empty((count,), dtype=torch.float32, device=device)
    if k <= _MAX_FAST_SCREEN_K and packed.values.is_cuda:
        _prepare_pack_kernels(k, include_screen=True)
        exc_entries = (
            packed.exception_entries[: packed.exceptions]
            if packed.exceptions > 0
            else (
                packed.exception_entries[:1]
                if packed.exception_entries.numel() > 0
                else torch.zeros(1, dtype=torch.int32, device=device)
            )
        )
        packed_bf16_build_screen_weights(k)(
            packed.values.contiguous(),
            exc_entries.contiguous(),
            packed.row_offsets.contiguous(),
            W_q,
            row_scale,
            row_bound,
            row_mma_tol,
            int(packed.exponent_base),
        )
        return W_q, row_scale, row_bound, row_mma_tol
    offsets_cpu = packed.row_offsets.cpu().tolist()
    entries = packed.exception_entries[: packed.exceptions]
    exc_rows_all = packed.exception_rows[: packed.exceptions]
    for start in range(0, count, _PACK_BLOCK_ROWS):
        end = min(start + _PACK_BLOCK_ROWS, count)
        m = end - start
        vals = packed.values[start:end]
        low = vals[:, :k].to(torch.int32)
        codes = vals[:, k:].to(torch.int32).view(m, k // GROUP, 1, GROUP // 2)
        code = torch.cat((codes & 0xF, codes >> 4), dim=2).reshape(m, k)
        exponent = torch.where(code == 0, 0, code + packed.exponent_base - 1)
        bits = ((low & 0x80) << 8) | (exponent << 7) | (low & 0x7F)
        w_in_f = bits.to(torch.int16).view(torch.bfloat16).float()
        in_amax = w_in_f.abs().amax(dim=1).clamp(min=1e-12)
        exc_lo = offsets_cpu[start]
        exc_hi = offsets_cpu[end]
        if exc_hi > exc_lo:
            sub_entries = entries[exc_lo:exc_hi]
            sub_rows = (exc_rows_all[exc_lo:exc_hi] - start).long()
            sub_cols = (sub_entries >> 16).long()
            bits[sub_rows, sub_cols] = sub_entries & 0xFFFF
        w_full_f = bits.to(torch.int16).view(torch.bfloat16).float()
        full_amax = w_full_f.abs().amax(dim=1).clamp(min=1e-12)
        finite_row = torch.isfinite(full_amax)
        extreme_mask = (full_amax > 8.0 * in_amax) | ~finite_row
        use_amax = torch.where(extreme_mask, in_amax, full_amax)
        base_scale = use_amax / (127.0 / 128.0)
        # Preserve sign and clamp finite extreme outliers rather than zeroing them.
        w_finite = torch.where(torch.isfinite(w_full_f), w_full_f, w_in_f)
        sign = (w_finite < 0).to(torch.uint8)
        abs_target = w_finite.abs()

        def _eval_scale(
            cand_scale: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            scaled = (abs_target / cand_scale.unsqueeze(1)) * 128.0
            u7 = torch.clamp(torch.round(scaled), 0, 127).to(torch.uint8)
            q_signed = torch.where(sign == 1, -u7.float(), u7.float())
            w_hat = (q_signed / 128.0).bfloat16().float() * cand_scale.unsqueeze(1)
            cand_r_v = torch.linalg.vector_norm(w_full_f - w_hat, dim=1)
            return cand_scale, u7, cand_r_v

        r_scale, best_u7, r_v = _eval_scale(base_scale)
        for alpha in (
            0.96,
            0.93,
            0.89,
            0.85,
            0.80,
            0.74,
            0.68,
            0.62,
            0.55,
            0.48,
            0.40,
            0.32,
            0.25,
        ):
            cand_scale, u7, cand_r_v = _eval_scale(base_scale * alpha)
            better = cand_r_v < r_v
            if better.any():
                r_scale = torch.where(better, cand_scale, r_scale)
                best_u7 = torch.where(better.unsqueeze(1), u7, best_u7)
                r_v = torch.where(better, cand_r_v, r_v)
        extreme_finite = extreme_mask & finite_row
        if extreme_finite.any():
            full_base = torch.where(extreme_finite, full_amax, in_amax) / (127.0 / 128.0)
            for f_alpha in (1.0, 0.75, 0.50, 0.30):
                cand_scale, u7, cand_r_v = _eval_scale(full_base * f_alpha)
                better = extreme_finite & (cand_r_v < r_v)
                if better.any():
                    r_scale = torch.where(better, cand_scale, r_scale)
                    best_u7 = torch.where(better.unsqueeze(1), u7, best_u7)
                    r_v = torch.where(better, cand_r_v, r_v)
        W_q[start:end] = (sign << 7) | best_u7
        w_norm = torch.linalg.vector_norm(w_full_f, dim=1)
        r_bound = r_v * 1.0005 + w_norm * 5e-4 + 1e-7
        r_bound = torch.where(
            ~torch.isfinite(r_bound),
            torch.full_like(r_bound, float("inf")),
            r_bound,
        )
        r_tol = w_norm * 5e-4 + 1e-6
        row_scale[start:end] = r_scale
        row_bound[start:end] = r_bound
        row_mma_tol[start:end] = r_tol
    return W_q, row_scale, row_bound, row_mma_tol


def _packed_weight(layer: nn.Module) -> PackedBf16Weight:
    exceptions = getattr(layer, "packed_bf16_exceptions", None)
    if exceptions is None:
        exceptions = int(layer.weight_row_offsets[-1].item())
    return PackedBf16Weight(
        layer.weight,
        layer.packed_bf16_exponent_base,
        layer.weight_exception_rows,
        layer.weight_exception_entries,
        layer.weight_row_offsets,
        exceptions,
    )


def _ensure_screen_weights(
    layer: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    screen = getattr(layer, "_tilelang_vocab_screen", None)
    if screen is not None and screen[0].device == layer.weight.device:
        return screen
    carveout_wq = getattr(layer, "_carveout_screen_wq", None)
    if carveout_wq is not None and carveout_wq.device != layer.weight.device:
        carveout_wq = None
    screen = build_screen_weights(_packed_weight(layer), wq_out=carveout_wq)
    layer._tilelang_vocab_screen = screen
    return screen


@dataclass(frozen=True)
class HeadHalves:
    """The screening copy of a whole head as two tables of 4 bits a weight (``_HALVES_HEADER``)."""

    hi: torch.Tensor
    lo: torch.Tensor
    scale_hi: torch.Tensor
    scale_lo: torch.Tensor
    row_bound: torch.Tensor
    row_drop: torch.Tensor
    row_mma_tol: torch.Tensor


def build_halves(packed: PackedBf16Weight, *, out: torch.Tensor | None = None) -> HeadHalves:
    """Build both halves and their certified bounds; ``out`` ([N, K] bytes) holds the two tables."""
    count, width = packed.values.shape
    k = width * 2 // 3
    device = packed.values.device
    if out is None:
        out = torch.empty((count, k), dtype=torch.uint8, device=device)
    hi, lo = out.view(2, count, k // 2)
    per_row = [torch.empty((count,), dtype=torch.float32, device=device) for _ in range(5)]
    entries = packed.exception_entries[: max(packed.exceptions, 1)]
    if entries.numel() == 0:
        entries = torch.zeros(1, dtype=torch.int32, device=device)
    packed_bf16_build_halves(k)(
        packed.values.contiguous(),
        entries.contiguous(),
        packed.row_offsets.contiguous(),
        hi,
        lo,
        *per_row,
        int(packed.exponent_base),
    )
    return HeadHalves(hi, lo, *per_row)


def reads_halves(layer: nn.Module) -> bool:
    """Whether the head's screening copy is two halves: one rank holds the whole head and
    writes FP32 logits (``worker/packed_bf16.py`` decides it when the head is packed)."""
    return getattr(layer, "tilelang_head_halves", False)


def _ensure_halves(layer: nn.Module) -> HeadHalves:
    halves = getattr(layer, "_tilelang_vocab_halves", None)
    if halves is not None and halves.hi.device == layer.weight.device:
        return halves
    out = getattr(layer, "_carveout_screen_wq", None)
    if out is not None and out.device != layer.weight.device:
        out = None
    halves = build_halves(_packed_weight(layer), out=out)
    layer._tilelang_vocab_halves = halves
    return halves


def _halves_buffers(
    layer: nn.Module, rows: int, n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The second pass's columns and their count, and a greedy step's temperatures and seeds (all 0)."""
    scratch = getattr(layer, "_tilelang_vocab_halves_scratch", None)
    if scratch is None or scratch[0].device != device or scratch[2].numel() < rows:
        cap = max(rows, ROW_TILES[-1])
        scratch = (
            torch.empty(n, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(cap, dtype=torch.float32, device=device),
            torch.zeros(cap, dtype=torch.uint32, device=device),
        )
        layer._tilelang_vocab_halves_scratch = scratch
    retain_cuda_graph_capture_resource(scratch)
    return scratch[0], scratch[1], scratch[2][:rows], scratch[3][:rows]


_OUT = {torch.bfloat16: T.bfloat16, torch.float32: T.float32}


def _head_row_tiles(layer: nn.Module) -> tuple[int, ...]:
    """The token tiles a head can launch: up to ``tilelang_max_rows`` when set."""
    max_rows = getattr(layer, "tilelang_max_rows", None)
    return tuple(
        block_M
        for i, block_M in enumerate(ROW_TILES)
        if i == 0 or max_rows is None or max_rows > ROW_TILES[i - 1]
    )


def _packed_head_wide_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """Single-read 256-row and 384-row TMA packed BF16 projection kernels for
    wide verification/prefill batches (``M > 128``, ``K >= 512``)."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    max_rows = getattr(layer, "tilelang_max_rows", None)
    if k < 512 or k % GROUP != 0 or (max_rows is not None and max_rows <= 128):
        return {}
    base = layer.packed_bf16_exponent_base
    tl_out = _OUT[out_dtype]
    return {
        256: prepare.call(
            packed_vocab_projection_tma_pp,
            n,
            k,
            base,
            num_sub=4,
            block_N=64,
            stages_w=3,
            threads=256,
            out_dtype=tl_out,
            evict_first_w=True,
        ),
        384: prepare.call(
            packed_vocab_projection_tma_pp,
            n,
            k,
            base,
            num_sub=6,
            block_N=64,
            stages_w=3,
            threads=512,
            out_dtype=tl_out,
            evict_first_w=True,
        ),
    }


def _packed_head_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A packed head's projection for every token tile in ``ROW_TILES``.

    For ``K >= 512``, ``block_M = 128`` uses the 2-CTA/SM half-N TMA kernel
    (strictly 0-ULP bit-identical to ``packed_vocab_projection``).
    """
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    base = layer.packed_bf16_exponent_base
    tl_out = _OUT[out_dtype]
    use_tma_large = k >= 512 and k % GROUP == 0
    kernels: dict[int, object] = {}
    for block_M in _head_row_tiles(layer):
        if use_tma_large and block_M == 128:
            kernels[128] = prepare.call(
                packed_vocab_projection_tma_hn,
                n,
                k,
                base,
                block_M=64,
                block_N=64,
                stages_w=2,
                threads=128,
                out_dtype=tl_out,
                evict_first_w=True,
            )
        else:
            kernels[block_M] = prepare.call(
                packed_vocab_projection,
                n,
                k,
                base,
                block_M=block_M,
                out_dtype=tl_out,
                **tile_config(block_M, k),
            )
    return kernels


def _refine_tile_config(n: int, k: int, block_M: int, fallback: dict) -> tuple[int, int, int]:
    """Use 1-warp (block_N=8, threads=32, step_groups=2) for 16-row decode tiles
    with register ping-pong when K fits evenly, multiplying active-SM parallelism."""
    if (
        block_M == 16
        and n >= 1024
        and k % (GROUP * 2) == 0
        and (k // (GROUP * 2)) % 2 == 0
    ):
        return 8, 32, 2
    return 32, fallback["threads"], fallback["step_groups"]


def _packed_head_greedy_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A packed head's certified two-pass greedy-pair screening, compaction,
    refinement and reduction for every token tile, as calls."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    bn = 32
    num_tiles = (n + bn - 1) // bn
    xnorm = prepare.call(x_norm_kernel, k)
    thresh = prepare.call(
        row_thresholds_kernel,
        n,
        k,
        layer.packed_bf16_exponent_base,
        block_N=bn,
        out_dtype=_OUT[out_dtype],
    )
    compact = prepare.call(compact_tiles_kernel, n, block_N=bn)
    screens = {}
    seconds = {}
    refines = {}
    finishes = {}
    refine_num_tiles_map = {}
    for block_M in _head_row_tiles(layer):
        config = screen_tile_config(block_M, k)
        r_bn, r_th, r_sg = _refine_tile_config(n, k, block_M, config)
        r_grid_x = 40 if (r_bn == 8 and n >= 1024) else 0
        r_nt = (n + r_bn - 1) // r_bn
        if reads_halves(layer):
            screens[block_M] = prepare.call(
                first_half_partials,
                n,
                k,
                block_M=block_M,
                **screen_tile_config(block_M, k, FIRST_HALF_CONFIGS),
            )
            seconds[block_M] = prepare.call(
                second_half_columns, n, k, block_M=block_M, **SECOND_HALF_CONFIGS[block_M]
            )
        else:
            screens[block_M] = prepare.call(
                screen_vocab_greedy_partials,
                n,
                k,
                block_M=block_M,
                out_dtype=_OUT[out_dtype],
                **config,
            )
        refines[block_M] = prepare.call(
            refine_vocab_greedy_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=block_M,
            block_N=r_bn,
            threads=r_th,
            step_groups=r_sg,
            out_dtype=_OUT[out_dtype],
            grid_x=r_grid_x,
        )
        if r_nt not in finishes:
            finishes[r_nt] = prepare.call(
                finish_active_vocab_greedy_pairs, n, r_nt, block_N=r_bn
            )
        refine_num_tiles_map[block_M] = r_nt
    return {
        "xnorm": xnorm,
        "thresh": thresh,
        "compact": compact,
        "finishes": finishes,
        "screens": screens,
        "seconds": seconds,
        "refines": refines,
        "num_tiles": num_tiles,
        "refine_num_tiles_map": refine_num_tiles_map,
    }






def _bf16_head_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A BF16 head's projection for every token tile, as calls."""
    n, k = map(int, layer.weight.shape)
    kernels = {}
    for block_M in _head_row_tiles(layer):
        config = dict(BF16_HEAD_CONFIGS[block_M])
        if k % config["block_K"]:
            config["block_K"] = 64
        single_k_block = k <= config["block_K"]
        kernels[block_M] = prepare.call(
            bf16_gemm_decode if single_k_block else bf16_gemm,
            n,
            k,
            block_M=block_M,
            num_stages=1 if single_k_block else 2,
            out_dtype=_OUT[out_dtype],
            **config,
        )
    return kernels


def _packed_head_markov_greedy_kernels(
    layer: nn.Module, out_dtype: torch.dtype
) -> dict:
    """A packed Markov head's fused Markov-bias projection, base-logit addition and
    per-tile greedy reduction for every token tile, as calls."""
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    partials = {}
    finishes = {}
    tiles = {}
    for block_M in _head_row_tiles(layer):
        config = tile_config(block_M, k)
        assert GREEDY_PART % config["block_N"] == 0
        tiles[block_M] = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            packed_vocab_markov_greedy_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=block_M,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        num_tiles = tiles[block_M]
        finishes.setdefault(
            (num_tiles, False), prepare.call(finish_vocab_greedy_pairs, num_tiles)
        )
        finishes.setdefault(
            (num_tiles, True),
            prepare.call(
                finish_packed_markov_top2_exact,
                n,
                k,
                layer.packed_bf16_exponent_base,
                num_tiles,
                config["block_N"],
                step_groups=config["step_groups"],
                out_dtype=_OUT[out_dtype],
            ),
        )
    scr_cfg = tile_config(16, k)
    scr_cfg["block_N"] = 32
    scr_cfg["threads"] = 128
    scr_ntiles = (n + 31) // 32
    screen_call = (
        *prepare.call(
            packed_vocab_markov_screen_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=16,
            out_dtype=_OUT[out_dtype],
            **scr_cfg,
        ),
        scr_ntiles,
    )
    return {"partials": partials, "finishes": finishes, "tiles": tiles, "screen": screen_call}


def _bf16_head_greedy_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    """A BF16 head's fused Markov-bias projection, base-logit addition and
    per-tile greedy reduction for every token tile, as calls."""
    n, k = map(int, layer.weight.shape)
    partials = {}
    finishes = {}
    tiles = {}
    for block_M in _head_row_tiles(layer):
        config = dict(BF16_HEAD_CONFIGS[block_M])
        if k % config["block_K"]:
            config["block_K"] = 64
        stages = 1 if k <= config["block_K"] else 2
        assert GREEDY_PART % config["block_N"] == 0
        tiles[block_M] = (n + config["block_N"] - 1) // config["block_N"]
        partials[block_M] = prepare.call(
            bf16_vocab_markov_greedy_partials,
            n,
            k,
            block_M=block_M,
            num_stages=stages,
            out_dtype=_OUT[out_dtype],
            **config,
        )
        num_tiles = tiles[block_M]
        finishes.setdefault(
            (num_tiles, False), prepare.call(finish_vocab_greedy_pairs, num_tiles)
        )
        finishes.setdefault(
            (num_tiles, True),
            prepare.call(
                finish_bf16_markov_top2_exact,
                n,
                k,
                num_tiles,
                config["block_N"],
                block_K=config["block_K"],
                out_dtype=_OUT[out_dtype],
            ),
        )
    scr_cfg = dict(BF16_HEAD_CONFIGS[16])
    scr_cfg["block_N"] = 32
    if k % scr_cfg["block_K"]:
        scr_cfg["block_K"] = 64
    scr_stages = 1 if k <= scr_cfg["block_K"] else 2
    scr_ntiles = (n + 31) // 32
    screen_call = (
        *prepare.call(
            bf16_vocab_markov_screen_partials,
            n,
            k,
            block_M=16,
            num_stages=scr_stages,
            out_dtype=_OUT[out_dtype],
            **scr_cfg,
        ),
        scr_ntiles,
    )
    return {"partials": partials, "finishes": finishes, "tiles": tiles, "screen": screen_call}


def _declare_markov_greedy(layer: nn.Module, kernels: dict) -> None:
    """Declare a Markov head's fused greedy calls, bound as
    ``layer.tilelang_vocab_markov_greedy[block_M]`` = (partials, pair finish,
    top-2 finish, tiles)."""
    partials = kernels["partials"]
    finishes = kernels["finishes"]
    tiles = kernels["tiles"]

    def bind() -> None:
        compiled = {
            key: function(*args, **kwargs)
            for key, (function, args, kwargs) in finishes.items()
        }
        layer.tilelang_vocab_markov_greedy = {
            block_M: (
                function(*args, **kwargs),
                compiled[tiles[block_M], False],
                compiled[tiles[block_M], True],
                tiles[block_M],
            )
            for block_M, (function, args, kwargs) in partials.items()
        }

    screen_call = kernels.get("screen")

    def bind_all() -> None:
        bind()
        if screen_call is not None and not getattr(
            layer, "_tilelang_drafter_accel_declared", False
        ):
            scr_fn, scr_args, scr_kw, num_screen_tiles = screen_call
            layer.tilelang_vocab_markov_screen = {
                16: (scr_fn(*scr_args, **scr_kw), num_screen_tiles)
            }

    def calls() -> list[prepare.TileLangCall]:
        out = list(partials.values()) + list(finishes.values())
        if screen_call is not None and not getattr(
            layer, "_tilelang_drafter_accel_declared", False
        ):
            out.append(screen_call[:3])
        return out

    prepare.declare(calls, bind=bind_all)


def _declare_head(
    layer: nn.Module,
    kernels: dict,
    out_dtype: torch.dtype,
    *,
    wide_kernels: dict | None = None,
) -> None:
    layer.tilelang_vocab_dtype = out_dtype

    def bind() -> None:
        layer.tilelang_vocab = {
            block_M: function(*args, **kwargs)
            for block_M, (function, args, kwargs) in kernels.items()
        }
        if wide_kernels:
            layer.tilelang_vocab_wide = {
                block_M: function(*args, **kwargs)
                for block_M, (function, args, kwargs) in wide_kernels.items()
            }

    all_calls = list(kernels.values()) + (
        list(wide_kernels.values()) if wide_kernels else []
    )
    prepare.declare(lambda: all_calls, bind=bind)


def prepare_packed_head(
    layer: nn.Module, out_dtype: torch.dtype = torch.bfloat16
) -> None:
    """Declare a packed head's projection and certified two-pass greedy pairs for
    every token tile, writing ``out_dtype`` logits (BF16, or FP32 as DeepSeek's
    reference head computes them). The head must be packed: the kernels depend on
    its exponent base."""
    if reads_halves(layer):
        if out_dtype != torch.float32:
            raise ValueError("the two halves of the screening copy need FP32 logits")
        _ensure_halves(layer)
    else:
        _ensure_screen_weights(layer)
    wide_kernels = _packed_head_wide_kernels(layer, out_dtype)
    _declare_head(
        layer,
        _packed_head_kernels(layer, out_dtype),
        out_dtype,
        wide_kernels=wide_kernels,
    )
    logits_greedy_call = (
        prepare.call(
            logits_greedy_pairs_kernel,
            int(layer.weight.shape[0]),
            _OUT[out_dtype],
        )
        if wide_kernels and not getattr(layer, "tilelang_markov_head", False)
        else None
    )
    greedy = _packed_head_greedy_kernels(layer, out_dtype)
    xnorm_call = greedy["xnorm"]
    thresh_call = greedy["thresh"]
    compact_call = greedy["compact"]
    finishes = greedy["finishes"]
    screens = greedy["screens"]
    seconds = greedy["seconds"]
    refines = greedy["refines"]
    num_tiles = greedy["num_tiles"]
    refine_num_tiles_map = greedy["refine_num_tiles_map"]

    def bind_greedy() -> None:
        xnorm_fn, xnorm_args, xnorm_kw = xnorm_call
        thresh_fn, thresh_args, thresh_kw = thresh_call
        compact_fn, compact_args, compact_kw = compact_call
        compiled_xnorm = xnorm_fn(*xnorm_args, **xnorm_kw)
        compiled_thresh = thresh_fn(*thresh_args, **thresh_kw)
        compiled_compact = compact_fn(*compact_args, **compact_kw)
        compiled_finishes = {
            r_nt: f_call[0](*f_call[1], **f_call[2])
            for r_nt, f_call in finishes.items()
        }
        layer.tilelang_vocab_greedy = {
            block_M: (
                compiled_xnorm,
                scr_fn(*scr_args, **scr_kw),
                compiled_thresh,
                compiled_compact,
                refines[block_M][0](*refines[block_M][1], **refines[block_M][2]),
                compiled_finishes[refine_num_tiles_map[block_M]],
                num_tiles,
            )
            for block_M, (scr_fn, scr_args, scr_kw) in screens.items()
        }
        layer._tilelang_vocab_refine_num_tiles = dict(refine_num_tiles_map)
        layer._tilelang_vocab_second = {
            block_M: function(*args, **kwargs)
            for block_M, (function, args, kwargs) in seconds.items()
        }
        if logits_greedy_call is not None:
            lg_fn, lg_args, lg_kw = logits_greedy_call
            layer.tilelang_vocab_logits_greedy = lg_fn(*lg_args, **lg_kw)

    prepare.declare(
        lambda: [xnorm_call, thresh_call, compact_call]
        + list(finishes.values())
        + list(screens.values())
        + list(seconds.values())
        + list(refines.values())
        + ([logits_greedy_call] if logits_greedy_call is not None else []),
        bind=bind_greedy,
    )
    if getattr(layer, "tilelang_markov_head", False):
        _declare_markov_greedy(
            layer, _packed_head_markov_greedy_kernels(layer, out_dtype)
        )
    else:
        n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
        cfg16 = screen_tile_config(16, k)
        r_bn16, r_th16, r_sg16 = _refine_tile_config(n, k, 16, cfg16)
        r_grid_x16 = 40 if (r_bn16 == 8 and n >= 1024) else 0
        r_nt16 = (n + r_bn16 - 1) // r_bn16
        m_thresh_call = prepare.call(
            row_thresholds_kernel,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_N=32,
            out_dtype=_OUT[out_dtype],
            has_bias=True,
        )
        m_refine_call = prepare.call(
            refine_vocab_greedy_partials,
            n,
            k,
            layer.packed_bf16_exponent_base,
            block_M=16,
            block_N=r_bn16,
            threads=r_th16,
            step_groups=r_sg16,
            out_dtype=_OUT[out_dtype],
            has_bias=True,
            grid_x=r_grid_x16,
        )
        m_finish_top2_call = prepare.call(
            finish_active_vocab_greedy_pairs,
            n,
            r_nt16,
            block_N=r_bn16,
            top2_pairs=True,
        )

        def markov_refine_calls() -> list[prepare.TileLangCall]:
            if getattr(layer, "_tilelang_drafter_accel_declared", False):
                return []
            return [m_thresh_call, m_refine_call, m_finish_top2_call]

        def bind_markov_refine() -> None:
            if getattr(layer, "_tilelang_drafter_accel_declared", False):
                return
            layer.tilelang_vocab_markov_refine = (
                m_thresh_call[0](*m_thresh_call[1], **m_thresh_call[2]),
                m_refine_call[0](*m_refine_call[1], **m_refine_call[2]),
                m_finish_top2_call[0](*m_finish_top2_call[1], **m_finish_top2_call[2]),
            )
            if layer.weight.is_cuda:
                _vocab_screen_base_buffers(
                    layer, 16, n, greedy["num_tiles"], layer.weight.device
                )
                _vocab_markov_bias_buf(layer, 16, n, layer.weight.device)

        prepare.declare(markov_refine_calls, bind=bind_markov_refine)
    if is_cert_sampled_enabled() and not getattr(layer, "tilelang_markov_head", False):
        _declare_coupled_screen(layer, out_dtype)




def prepare_bf16_head(
    layer: nn.Module, out_dtype: torch.dtype = torch.bfloat16
) -> None:
    """Declare a BF16 head's projection for every token tile, writing
    ``out_dtype``, and a Markov head's fused Markov greedy pairs."""
    _declare_head(layer, _bf16_head_kernels(layer, out_dtype), out_dtype)
    if getattr(layer, "tilelang_markov_head", False):
        _declare_markov_greedy(layer, _bf16_head_greedy_kernels(layer, out_dtype))


def project_head(
    layer: nn.Module, x: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Logits of ``x[rows, K]`` through a prepared head, in its prepared dtype."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    if out is None:
        out = torch.empty(
            (rows, layer.weight.shape[0]),
            dtype=getattr(layer, "tilelang_vocab_dtype", torch.bfloat16),
            device=x.device,
        )
    wide = getattr(layer, "tilelang_vocab_wide", None)
    if rows > 128 and wide and 256 in wide and 384 in wide:
        if rows <= 256:
            kernel = wide[256]
        elif (rows + 383) // 384 < (rows + 255) // 256:
            kernel = wide[384]
        else:
            kernel = wide[256]
    else:
        kernel = layer.tilelang_vocab[row_tile(rows)]
    if hasattr(layer, "packed_bf16_exponent_base"):
        kernel(
            x,
            layer.weight,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            out,
        )
    else:
        kernel(x, layer.weight, out)
    return out


def _vocab_greedy_buffers(
    layer: nn.Module,
    rows: int,
    num_tiles: int,
    pair_width: int,
    device: torch.device,
    *,
    scratch_pairs: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    val_shape = (rows, num_tiles)
    pair_shape = (rows, pair_width)
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        (val_shape, torch.float32),
        (val_shape, torch.int32),
    ]
    if out is None and scratch_pairs:
        specs.append((pair_shape, torch.float32))
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        required_bytes = sum(round_up(prod(s) * d.itemsize, 256) for s, d in specs)
        if (
            manager._device.type == device.type
            and manager._device.index in (None, device.index)
            and (not manager.is_locked() or manager.available_bytes() >= required_bytes)
        ):
            buffers = manager.get_simultaneous(*specs)
            if out is not None:
                return buffers[0], buffers[1], out
            if scratch_pairs:
                return buffers[0], buffers[1], buffers[2]
            pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
            return buffers[0], buffers[1], pairs
    part_elems = rows * num_tiles
    pair_elems = rows * pair_width
    scratch = getattr(layer, "_tilelang_vocab_greedy_scratch", None)
    if (
        scratch is None
        or scratch[0].device != device
        or scratch[0].numel() < part_elems
        or scratch[2].numel() < pair_elems
    ):
        cap_parts = max(part_elems, scratch[0].numel() if scratch is not None else 0)
        cap_pairs = max(pair_elems, scratch[2].numel() if scratch is not None else 0)
        scratch = (
            torch.empty(cap_parts, dtype=torch.float32, device=device),
            torch.empty(cap_parts, dtype=torch.int32, device=device),
            torch.empty(cap_pairs, dtype=torch.float32, device=device),
        )
        layer._tilelang_vocab_greedy_scratch = scratch
    retain_cuda_graph_capture_resource(scratch)
    partial_vals = scratch[0][:part_elems].view(rows, num_tiles)
    partial_idxs = scratch[1][:part_elems].view(rows, num_tiles)
    if out is not None:
        pairs = out
    elif scratch_pairs:
        pairs = scratch[2][:pair_elems].view(rows, pair_width)
    else:
        pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
    return partial_vals, partial_idxs, pairs


def _vocab_screen_buffers(
    layer: nn.Module,
    rows: int,
    n: int,
    num_tiles: int,
    pair_width: int,
    device: torch.device,
    *,
    scratch_pairs: bool = False,
    refine_num_tiles: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if refine_num_tiles is None:
        refine_num_tiles = num_tiles
    val_shape = (rows, num_tiles)
    ref_shape = (rows, refine_num_tiles)
    pair_shape = (rows, pair_width)
    u_shape = (rows, n)
    r_shape = (rows,)
    col_shape = (n,)
    cnt_shape = (1,)
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        (val_shape, torch.float32),
        (val_shape, torch.int32),
        (val_shape, torch.float32),
        (u_shape, torch.float32),
        (r_shape, torch.float32),
        (r_shape, torch.float32),
        (col_shape, torch.int32),
        (cnt_shape, torch.int32),
        (r_shape, torch.int32),
    ]
    if refine_num_tiles != num_tiles:
        specs.extend([(ref_shape, torch.float32), (ref_shape, torch.int32)])
    if scratch_pairs:
        specs.append((pair_shape, torch.float32))
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        required_bytes = sum(round_up(prod(s) * d.itemsize, 256) for s, d in specs)
        if (
            manager._device.type == device.type
            and manager._device.index in (None, device.index)
            and (not manager.is_locked() or manager.available_bytes() >= required_bytes)
        ):
            buffers = manager.get_simultaneous(*specs)
            pairs = (
                buffers[-1]
                if scratch_pairs
                else torch.empty(pair_shape, dtype=torch.float32, device=device)
            )
            ref_pv = buffers[9] if refine_num_tiles != num_tiles else buffers[0]
            ref_pi = buffers[10] if refine_num_tiles != num_tiles else buffers[1]
            return (
                buffers[0],
                buffers[1],
                pairs,
                buffers[2],
                buffers[3],
                buffers[4],
                buffers[5],
                buffers[6],
                buffers[7],
                buffers[8],
                ref_pv,
                ref_pi,
            )
    part_elems = rows * num_tiles
    pair_elems = rows * pair_width
    u_elems = rows * n
    scratch = getattr(layer, "_tilelang_vocab_greedy_scratch", None)
    if (
        scratch is None
        or len(scratch) < 10
        or scratch[0].device != device
        or scratch[0].numel() < part_elems
        or scratch[2].numel() < pair_elems
        or scratch[4].numel() < u_elems
        or scratch[5].numel() < rows
        or scratch[7].numel() < n
    ):
        cap_parts = max(part_elems, scratch[0].numel() if scratch is not None else 0)
        cap_pairs = max(pair_elems, scratch[2].numel() if scratch is not None else 0)
        cap_u = max(
            u_elems,
            scratch[4].numel() if scratch is not None and len(scratch) >= 9 else 0,
        )
        cap_r = max(
            rows,
            scratch[5].numel() if scratch is not None and len(scratch) >= 9 else 0,
        )
        cap_n = max(
            n,
            scratch[7].numel() if scratch is not None and len(scratch) >= 9 else 0,
        )
        scratch = (
            torch.empty(cap_parts, dtype=torch.float32, device=device),
            torch.empty(cap_parts, dtype=torch.int32, device=device),
            torch.empty(cap_pairs, dtype=torch.float32, device=device),
            torch.empty(cap_parts, dtype=torch.float32, device=device),
            torch.empty(cap_u, dtype=torch.float32, device=device),
            torch.empty(cap_r, dtype=torch.float32, device=device),
            torch.empty(cap_r, dtype=torch.float32, device=device),
            torch.empty(cap_n, dtype=torch.int32, device=device),
            torch.empty(1, dtype=torch.int32, device=device),
            torch.empty(cap_r, dtype=torch.int32, device=device),
        )
        layer._tilelang_vocab_greedy_scratch = scratch
    partial_vals = scratch[0][:part_elems].view(rows, num_tiles)
    partial_idxs = scratch[1][:part_elems].view(rows, num_tiles)
    pairs = (
        scratch[2][:pair_elems].view(rows, pair_width)
        if scratch_pairs
        else torch.empty(pair_shape, dtype=torch.float32, device=device)
    )
    tile_max_u = scratch[3][:part_elems].view(rows, num_tiles)
    u_buf = scratch[4][:u_elems].view(rows, n)
    x_norm = scratch[5][:rows]
    row_thresh = scratch[6][:rows]
    active_cols = scratch[7][:n]
    active_count = scratch[8]
    default_cut_cols = scratch[9][:rows]
    if refine_num_tiles == num_tiles:
        ref_partial_vals, ref_partial_idxs = partial_vals, partial_idxs
    else:
        ref_elems = rows * refine_num_tiles
        r_scratch = getattr(layer, "_tilelang_vocab_refine_scratch", None)
        if (
            r_scratch is None
            or r_scratch[0].device != device
            or r_scratch[0].numel() < ref_elems
        ):
            cap_ref = max(ref_elems, r_scratch[0].numel() if r_scratch is not None else 0)
            r_scratch = (
                torch.empty(cap_ref, dtype=torch.float32, device=device),
                torch.empty(cap_ref, dtype=torch.int32, device=device),
            )
            layer._tilelang_vocab_refine_scratch = r_scratch
        ref_partial_vals = r_scratch[0][:ref_elems].view(rows, refine_num_tiles)
        ref_partial_idxs = r_scratch[1][:ref_elems].view(rows, refine_num_tiles)
    return (
        partial_vals,
        partial_idxs,
        pairs,
        tile_max_u,
        u_buf,
        x_norm,
        row_thresh,
        active_cols,
        active_count,
        default_cut_cols,
        ref_partial_vals,
        ref_partial_idxs,
    )


def _vocab_wide_greedy_buffers(
    layer: nn.Module,
    rows: int,
    n: int,
    out_dtype: torch.dtype,
    pair_width: int,
    device: torch.device,
    *,
    scratch_pairs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_shape = (rows, n)
    pair_shape = (rows, pair_width)
    dummy_cut = getattr(layer, "_tilelang_vocab_dummy_cut", None)
    if dummy_cut is None or dummy_cut.device != device:
        dummy_cut = torch.full((1,), -1, dtype=torch.int32, device=device)
        layer._tilelang_vocab_dummy_cut = dummy_cut
    retain_cuda_graph_capture_resource(dummy_cut)

    specs: list[tuple[tuple[int, ...], torch.dtype]] = [(logits_shape, out_dtype)]
    if scratch_pairs:
        specs.append((pair_shape, torch.float32))
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        required_bytes = sum(round_up(prod(s) * d.itemsize, 256) for s, d in specs)
        if (
            manager._device.type == device.type
            and manager._device.index in (None, device.index)
            and (not manager.is_locked() or manager.available_bytes() >= required_bytes)
        ):
            buffers = manager.get_simultaneous(*specs)
            pairs = (
                buffers[1]
                if scratch_pairs
                else torch.empty(pair_shape, dtype=torch.float32, device=device)
            )
            return buffers[0], pairs, dummy_cut

    logit_elems = rows * n
    pair_elems = rows * pair_width
    scratch = getattr(layer, "_tilelang_vocab_wide_greedy_scratch", None)
    if (
        scratch is None
        or scratch[0].device != device
        or scratch[0].dtype != out_dtype
        or scratch[0].numel() < logit_elems
        or scratch[1].numel() < pair_elems
    ):
        cap_logits = max(
            logit_elems,
            scratch[0].numel()
            if scratch is not None and scratch[0].dtype == out_dtype
            else 0,
        )
        cap_pairs = max(pair_elems, scratch[1].numel() if scratch is not None else 0)
        scratch = (
            torch.empty(cap_logits, dtype=out_dtype, device=device),
            torch.empty(cap_pairs, dtype=torch.float32, device=device),
        )
        layer._tilelang_vocab_wide_greedy_scratch = scratch
    retain_cuda_graph_capture_resource(scratch)
    logits = scratch[0][:logit_elems].view(logits_shape)
    pairs = (
        scratch[1][:pair_elems].view(pair_shape)
        if scratch_pairs
        else torch.empty(pair_shape, dtype=torch.float32, device=device)
    )
    return logits, pairs, dummy_cut


def project_head_greedy_pairs(
    layer: nn.Module,
    x: torch.Tensor,
    vocab: int | None = None,
    vocab_start: int = 0,
    pair_width: int = 4,
    *,
    scratch_pairs: bool = False,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Each row's ``(max, global index)`` pair of ``x[rows, K]`` through a prepared
    packed head over its ``vocab`` real columns starting at ``vocab_start``, written
    into the first two columns of ``[rows, pair_width]`` FP32. For wide batches
    (``rows >= _WIDE_GREEDY_MIN_ROWS``) on heads with TMA single-read wide kernels,
    projects with ``project_head`` and reduces in one vectorized pass (0-ULP
    bit-identical). When ``top_k > 1``, also returns ``[rows, 2 * top_k]`` FP32
    per-row top candidates (``values`` then ``global_indices``)."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    if top_k < 1 or top_k > 16:
        raise ValueError(f"top_k must be in [1, 16], got {top_k}")
    logits_greedy_kernel = getattr(layer, "tilelang_vocab_logits_greedy", None)
    if (
        rows >= _WIDE_GREEDY_MIN_ROWS
        and logits_greedy_kernel is not None
        and getattr(layer, "tilelang_vocab_wide", None)
    ):
        out_dtype = getattr(layer, "tilelang_vocab_dtype", torch.bfloat16)
        logits_buf, pairs, dummy_cut = _vocab_wide_greedy_buffers(
            layer,
            rows,
            n,
            out_dtype,
            pair_width,
            x.device,
            scratch_pairs=scratch_pairs,
        )
        project_head(layer, x, out=logits_buf)
        if cut_cols is None:
            cut_tensor = dummy_cut
            has_cut = 0
        else:
            cut_tensor = cut_cols if cut_cols.is_contiguous() else cut_cols.contiguous()
            has_cut = 1
        row_topk = (
            torch.empty((rows, 2 * top_k), dtype=torch.float32, device=x.device)
            if top_k > 1
            else None
        )
        logits_greedy_kernel(
            logits_buf,
            cut_tensor,
            pairs,
            row_topk.view(-1) if row_topk is not None else pairs.view(-1),
            vocab,
            vocab_start,
            has_cut,
            top_k,
        )
        if row_topk is not None:
            return pairs, row_topk
        return pairs
    rt = row_tile(rows)
    (
        xnorm_kernel,
        screen_kernel,
        thresh_kernel,
        compact_kernel,
        refine_kernel,
        finish_kernel,
        num_tiles,
    ) = layer.tilelang_vocab_greedy[rt]
    halves = _ensure_halves(layer) if reads_halves(layer) else None
    if halves is None:
        W_q, row_scale, row_bound, row_mma_tol = _ensure_screen_weights(layer)
    else:
        row_mma_tol = halves.row_mma_tol
    refine_num_tiles = getattr(layer, "_tilelang_vocab_refine_num_tiles", {}).get(
        rt, num_tiles
    )
    (
        partial_vals,
        partial_idxs,
        pairs,
        tile_max_u,
        u_buf,
        x_norm,
        row_thresh,
        active_cols,
        active_count,
        default_cut_cols,
        ref_partial_vals,
        ref_partial_idxs,
    ) = _vocab_screen_buffers(
        layer,
        rows,
        n,
        num_tiles,
        pair_width,
        x.device,
        scratch_pairs=scratch_pairs,
        refine_num_tiles=refine_num_tiles,
    )
    if cut_cols is None:
        cut_tensor = default_cut_cols
    else:
        cut_tensor = cut_cols if cut_cols.is_contiguous() else cut_cols.contiguous()
    if top_k > 1:
        rtk_key = (int(rows), int(top_k), str(x.device))
        rtk_cache = getattr(layer, "_vocab_row_topk_cache", None)
        if rtk_cache is None:
            rtk_cache = {}
            layer._vocab_row_topk_cache = rtk_cache
        row_topk = rtk_cache.get(rtk_key)
        if row_topk is None:
            row_topk = torch.zeros((rows, 2 * top_k), dtype=torch.float32, device=x.device)
            rtk_cache[rtk_key] = row_topk
    else:
        row_topk = None
    xnorm_kernel(x, x_norm, active_count, default_cut_cols)
    if halves is None:
        screen_kernel(
            x,
            W_q,
            row_scale,
            row_bound,
            x_norm,
            cut_tensor,
            partial_vals,
            partial_idxs,
            tile_max_u,
            u_buf,
            vocab,
        )
    else:
        next_cols, next_count, row_temp, row_word_seed = _halves_buffers(
            layer, rows, n, x.device
        )
        screen_kernel(
            x,
            halves.hi,
            halves.scale_hi,
            halves.row_bound,
            x_norm,
            row_temp,
            row_word_seed,
            cut_tensor,
            partial_vals,
            partial_idxs,
            tile_max_u,
            u_buf,
            next_count,
            vocab,
            vocab_start,
        )
    thresh_kernel(
        x,
        layer.weight,
        layer.weight_exception_entries,
        layer.weight_row_offsets,
        x_norm,
        row_mma_tol,
        partial_vals,
        partial_idxs,
        tile_max_u,
        u_buf,
        row_thresh,
        vocab,
        top_k,
    )
    compact_kernel(
        row_thresh,
        tile_max_u,
        u_buf,
        active_cols,
        active_count,
        vocab,
    )
    if halves is not None:
        layer._tilelang_vocab_second[rt](
            x,
            halves.lo,
            halves.scale_lo,
            halves.row_drop,
            x_norm,
            row_temp,
            row_thresh,
            u_buf,
            active_cols,
            active_count,
            next_cols,
            next_count,
        )
        active_cols, active_count = next_cols, next_count
    refine_kernel(
        x,
        layer.weight,
        layer.weight_exception_entries,
        layer.weight_row_offsets,
        active_cols,
        active_count,
        cut_tensor,
        u_buf,
        ref_partial_vals,
        ref_partial_idxs,
    )
    finish_kernel(
        ref_partial_vals,
        ref_partial_idxs,
        u_buf,
        active_cols,
        active_count,
        pairs,
        row_topk.view(-1) if row_topk is not None else pairs.view(-1),
        vocab_start,
        top_k,
    )
    if row_topk is not None:
        return pairs, row_topk
    return pairs


def project_head_markov_greedy_pairs(
    layer: nn.Module,
    x: torch.Tensor,
    base_logits: torch.Tensor,
    vocab: int | None = None,
    vocab_start: int = 0,
    pair_width: int = 4,
    out: torch.Tensor | None = None,
    *,
    top2: bool = False,
    reverse: bool = False,
) -> torch.Tensor:
    """Each row's ``(max, global index)`` pair of ``base_logits + x @ W^T``
    through a prepared Markov head over its ``vocab`` real columns starting
    at ``vocab_start``, written into the first two columns of ``[rows, pair_width]``
    FP32 without materializing the Markov bias tensor: the pairs
    ``greedy_markov_shard_pair`` writes from the materialized bias, to the bit
    (with ``top2``, its runner-up in columns 2 and 3 too)."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    partials_kernel, finish_kernel, finish_top2_kernel, num_tiles = (
        layer.tilelang_vocab_markov_greedy[row_tile(rows)]
    )
    partial_vals, partial_idxs, pairs = _vocab_greedy_buffers(
        layer,
        rows,
        num_tiles,
        pair_width,
        x.device,
        out=out,
    )
    if hasattr(layer, "packed_bf16_exponent_base"):
        partials_kernel(
            x,
            layer.weight,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            base_logits,
            partial_vals,
            partial_idxs,
            vocab,
        )
    else:
        partials_kernel(
            x,
            layer.weight,
            base_logits,
            partial_vals,
            partial_idxs,
            vocab,
        )
    if top2:
        if hasattr(layer, "packed_bf16_exponent_base"):
            finish_top2_kernel(
                x,
                layer.weight,
                layer.weight_exception_rows,
                layer.weight_exception_entries,
                layer.weight_row_offsets,
                base_logits,
                partial_vals,
                partial_idxs,
                pairs,
                vocab,
                vocab_start,
            )
        else:
            finish_top2_kernel(
                x,
                layer.weight,
                base_logits,
                partial_vals,
                partial_idxs,
                pairs,
                vocab,
                vocab_start,
            )
    else:
        finish_kernel(partial_vals, partial_idxs, pairs, vocab_start)
    return pairs



def _vocab_screen_base_buffers(
    layer: nn.Module,
    rows: int,
    n: int,
    num_tiles: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Persistent screen-base scratch kept separate from per-step refinement
    buffers so upper bounds stay intact across sequential Markov steps."""
    cap = max(rows, 16)
    scratch = getattr(layer, "_tilelang_screen_base_scratch", None)
    if (
        scratch is None
        or scratch[0].device != device
        or scratch[0].shape[0] < cap
        or scratch[0].shape[1] != n
        or scratch[2].shape[1] != num_tiles
    ):
        scratch = (
            torch.empty((cap, n), dtype=torch.float32, device=device),
            torch.empty((cap,), dtype=torch.float32, device=device),
            torch.empty((cap, num_tiles), dtype=torch.float32, device=device),
            torch.empty((cap, num_tiles), dtype=torch.int32, device=device),
            torch.empty((cap, num_tiles), dtype=torch.float32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((cap,), dtype=torch.int32, device=device),
        )
        layer._tilelang_screen_base_scratch = scratch
    retain_cuda_graph_capture_resource(scratch)
    return (
        scratch[0][:rows],
        scratch[1][:rows],
        scratch[2][:rows],
        scratch[3][:rows],
        scratch[4][:rows],
        scratch[5],
        scratch[6][:rows],
    )


def screen_head_base(
    layer: nn.Module,
    x: torch.Tensor,
    vocab: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run only the 8-bit base-head screen on ``x[rows, K]``, returning
    certified upper bounds ``u_base[rows, n]`` and activation norms ``x_norm[rows]``."""
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    xnorm_kernel, screen_kernel, _, _, _, _, num_tiles = layer.tilelang_vocab_greedy[
        row_tile(rows)
    ]
    W_q, row_scale, row_bound, _row_mma_tol = _ensure_screen_weights(layer)
    u_buf, x_norm, partial_vals, partial_idxs, tile_max_u, active_count, cut_cols = (
        _vocab_screen_base_buffers(layer, rows, n, num_tiles, x.device)
    )
    xnorm_kernel(x, x_norm, active_count, cut_cols)
    screen_kernel(
        x,
        W_q,
        row_scale,
        row_bound,
        x_norm,
        cut_cols,
        partial_vals,
        partial_idxs,
        tile_max_u,
        u_buf,
        vocab,
    )
    return u_buf, x_norm


def _vocab_markov_bias_buf(
    layer: nn.Module,
    rows: int,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    cap = max(rows, 16)
    buf = getattr(layer, "_tilelang_vocab_markov_bias_scratch", None)
    if (
        buf is None
        or buf.device != device
        or buf.shape[0] < cap
        or buf.shape[1] != n
    ):
        buf = torch.empty((cap, n), dtype=torch.float32, device=device)
        layer._tilelang_vocab_markov_bias_scratch = buf
    retain_cuda_graph_capture_resource(buf)
    return buf[:rows]


def project_head_screened_markov_greedy_pairs(
    head_layer: nn.Module,
    markov_layer: nn.Module,
    x_step: torch.Tensor,
    u_base_step: torch.Tensor,
    x_norm_step: torch.Tensor,
    markov_embed: torch.Tensor,
    vocab: int | None = None,
    vocab_start: int = 0,
    pair_width: int = 4,
    out: torch.Tensor | None = None,
    *,
    top2: bool = False,
    reverse: bool = False,
) -> torch.Tensor:
    """Exact ``(max, global index)`` (and runner-up in columns 2 and 3 with
    ``top2``) of ``x_step @ W_head^T + markov_embed @ W_markov^T`` using the
    certified 8-bit base upper bounds ``u_base_step`` and exact 12-bit refinement."""
    if not x_step.is_contiguous():
        x_step = x_step.contiguous()
    if not u_base_step.is_contiguous():
        u_base_step = u_base_step.contiguous()
    if not x_norm_step.is_contiguous():
        x_norm_step = x_norm_step.contiguous()
    if not markov_embed.is_contiguous():
        markov_embed = markov_embed.contiguous()
    rows = x_step.shape[0]
    if rows > 16:
        raise ValueError(f"Screened Markov greedy supports at most 16 rows, got {rows}")
    n = int(head_layer.weight.shape[0])
    if vocab is None:
        vocab = n
    _, _, _, compact_kernel, _, finish_top1_kernel, num_tiles = (
        head_layer.tilelang_vocab_greedy[16]
    )
    thresh_bias_kernel, refine_bias_kernel, finish_top2_kernel = (
        head_layer.tilelang_vocab_markov_refine
    )
    markov_screen_kernel, markov_tiles = markov_layer.tilelang_vocab_markov_screen[16]
    assert markov_tiles == num_tiles, (markov_tiles, num_tiles)
    _W_q, _row_scale, row_bound, row_mma_tol = _ensure_screen_weights(head_layer)
    refine_num_tiles = getattr(
        head_layer, "_tilelang_vocab_refine_num_tiles", {}
    ).get(16, num_tiles)
    (
        partial_vals,
        partial_idxs,
        pairs,
        tile_max_u,
        u_buf,
        _scratch_x_norm,
        row_thresh,
        active_cols,
        active_count,
        cut_cols,
        ref_partial_vals,
        ref_partial_idxs,
    ) = _vocab_screen_buffers(
        head_layer,
        rows,
        n,
        num_tiles,
        pair_width,
        x_step.device,
        scratch_pairs=out is not None,
        refine_num_tiles=refine_num_tiles,
    )
    if out is not None:
        pairs = out
    bias_buf = _vocab_markov_bias_buf(head_layer, rows, n, x_step.device)
    if hasattr(markov_layer, "packed_bf16_exponent_base"):
        markov_screen_kernel(
            markov_embed,
            markov_layer.weight,
            markov_layer.weight_exception_rows,
            markov_layer.weight_exception_entries,
            markov_layer.weight_row_offsets,
            u_base_step,
            row_bound,
            x_norm_step,
            bias_buf,
            u_buf,
            partial_vals,
            partial_idxs,
            tile_max_u,
            active_count,
            cut_cols,
            vocab,
            1 if reverse else 0,
        )
    else:
        markov_screen_kernel(
            markov_embed,
            markov_layer.weight,
            u_base_step,
            row_bound,
            x_norm_step,
            bias_buf,
            u_buf,
            partial_vals,
            partial_idxs,
            tile_max_u,
            active_count,
            cut_cols,
            vocab,
            1 if reverse else 0,
        )
    top_k = 2 if top2 else 1
    thresh_bias_kernel(
        x_step,
        head_layer.weight,
        head_layer.weight_exception_entries,
        head_layer.weight_row_offsets,
        x_norm_step,
        row_mma_tol,
        partial_vals,
        partial_idxs,
        tile_max_u,
        u_buf,
        bias_buf,
        row_thresh,
        vocab,
        top_k,
    )
    compact_kernel(
        row_thresh,
        tile_max_u,
        u_buf,
        active_cols,
        active_count,
        vocab,
    )
    refine_bias_kernel(
        x_step,
        head_layer.weight,
        head_layer.weight_exception_entries,
        head_layer.weight_row_offsets,
        active_cols,
        active_count,
        cut_cols,
        bias_buf,
        u_buf,
        ref_partial_vals,
        ref_partial_idxs,
    )
    finish_kernel = finish_top2_kernel if top2 else finish_top1_kernel
    row_topk_arg = pairs.view(-1)
    finish_kernel(
        ref_partial_vals,
        ref_partial_idxs,
        u_buf,
        active_cols,
        active_count,
        pairs,
        row_topk_arg,
        vocab_start,
        top_k,
    )
    return pairs


# ---------------------------------------------------------------------------
# Track 3: Single-Read 128/256/384-Row TMA Packed BF16 LM Head (Strictly 0-ULP)
# ---------------------------------------------------------------------------
_TMA_PACKED_EXC_HEADER = (
    _GREEDY_HEADER
    + r"""
template <int BM, int BN, int THREADS, int WARPS_M_ARG, int N_ROWS, int K_COLS>
__device__ __forceinline__ void vllm_vocab_apply_row_exceptions_w(
    float* __restrict__ c_frag,
    const void* __restrict__ a_ptr,
    const int* __restrict__ exception_rows,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    int row_base, int col_base, int M, int num_exceptions, int tx) {
  (void)exception_rows;
  if (num_exceptions <= 0) return;
  const uint16_t* __restrict__ A = reinterpret_cast<const uint16_t*>(a_ptr);
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = WARPS_M_ARG;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = warp_id % WARPS_M;
  const int warp_n = warp_id / WARPS_M;
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = col_base + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
    const int col0 = base_col + n_tile * 8;
    const int col1 = col0 + 1;
    const int s0 = (col0 < N_ROWS) ? __ldg(&row_offsets[col0]) : 0;
    const int e0 = (col0 < N_ROWS) ? __ldg(&row_offsets[col0 + 1]) : 0;
    const int e1 = (col1 < N_ROWS) ? __ldg(&row_offsets[col1 + 1]) : e0;
    for (int idx = s0; idx < e0; ++idx) {
      const unsigned int entry = (unsigned int)__ldg(&exception_entries[idx]);
      const int k_col = (int)(entry >> 16);
      const unsigned int v_bits = (entry & 0xFFFFu) << 16;
      const float val = __uint_as_float(v_bits);
      #pragma unroll
      for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
          const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
          const int tok = (row_base + r < M) ? (row_base + r) : (M - 1);
          const unsigned int a_bits = ((unsigned int)A[(long long)tok * K_COLS + k_col]) << 16;
          const float a_val = __uint_as_float(a_bits);
          const int frag_idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
          c_frag[frag_idx] += val * a_val;
        }
      }
    }
    for (int idx = e0; idx < e1; ++idx) {
      const unsigned int entry = (unsigned int)__ldg(&exception_entries[idx]);
      const int k_col = (int)(entry >> 16);
      const unsigned int v_bits = (entry & 0xFFFFu) << 16;
      const float val = __uint_as_float(v_bits);
      #pragma unroll
      for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
          const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
          const int tok = (row_base + r < M) ? (row_base + r) : (M - 1);
          const unsigned int a_bits = ((unsigned int)A[(long long)tok * K_COLS + k_col]) << 16;
          const float a_val = __uint_as_float(a_bits);
          const int frag_idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2 + 1;
          c_frag[frag_idx] += val * a_val;
        }
      }
    }
  }
}
"""
    + "\n".join(
        f"#define vllm_vocab_tma_exc_c{k}(BM, BN, TH, WM, NR, KC, A, er, ee, ro, rb, cb, M, E, tx) "
        f"vllm_vocab_apply_row_exceptions_w<BM, BN, TH, WM, NR, KC>(C_{k}, A, er, ee, ro, rb, cb, M, E, tx)"
        for k in range(6)
    )
)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }
)
def packed_vocab_projection_tma_pp(
    N: int,
    K: int,
    exponent_base: int,
    num_sub: int = 4,
    block_N: int = 64,
    stages_w: int = 3,
    threads: int = 256,
    out_dtype: T.dtype = T.bfloat16,
    evict_first_w: bool = True,
):
    """Single-read 256-row (4x64) / 384-row (6x64) TMA packed BF16 projection.

    Uses 2-buffer ping-pong TMA activation loads (32 KiB) + 3-stage ``evict_first``
    TMA packed-weight ring buffer (36 KiB) + decoded BF16 tile (16 KiB) = 84 KiB SMEM
    (<= 99 KiB on GB10), 0 register spills, and strictly 0-ULP bit-identical outputs
    to ``packed_vocab_projection``.
    """
    assert num_sub in (4, 6)
    assert K % GROUP == 0
    sub_M = 64
    block_M = sub_M * num_sub
    steps = K // GROUP
    stages_w = min(stages_w, steps)
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = block_N * slices
    warps_m = 4 if threads == 512 else 2
    ev_pol = "evict_first" if evict_first_w else "evict_normal"
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_projection_tma_pp(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            pdl.chain()
            T.import_source(_TMA_PACKED_EXC_HEADER)
            A_sh = T.alloc_shared((2, sub_M, GROUP), T.bfloat16)
            low_sh = T.alloc_shared((stages_w, block_N, GROUP), T.uint8)
            code_sh = T.alloc_shared((stages_w, block_N, HALF), T.uint8)
            B_sh = T.alloc_shared((block_N, GROUP), T.bfloat16)
            C_0 = T.alloc_fragment((sub_M, block_N), T.float32)
            C_1 = T.alloc_fragment((sub_M, block_N), T.float32)
            C_2 = T.alloc_fragment((sub_M, block_N), T.float32)
            C_3 = T.alloc_fragment((sub_M, block_N), T.float32)
            C_4 = T.alloc_fragment(
                (sub_M, block_N) if num_sub >= 6 else (1, 1), T.float32
            )
            C_5 = T.alloc_fragment(
                (sub_M, block_N) if num_sub >= 6 else (1, 1), T.float32
            )
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            w_bar = T.alloc_barrier([32] * stages_w)
            a_bar = T.alloc_barrier([32, 32])
            tx = T.get_thread_binding()
            T.clear(C_0)
            T.clear(C_1)
            T.clear(C_2)
            T.clear(C_3)
            if num_sub >= 6:
                T.clear(C_4)
                T.clear(C_5)

            for p in T.unroll(stages_w - 1):
                T.tma_copy(
                    W[bx * block_N : (bx + 1) * block_N, p * GROUP : (p + 1) * GROUP],
                    low_sh[p, :, :],
                    barrier=w_bar[p],
                    eviction_policy=ev_pol,
                )
                T.tma_copy(
                    W[
                        bx * block_N : (bx + 1) * block_N,
                        K + p * HALF : K + (p + 1) * HALF,
                    ],
                    code_sh[p, :, :],
                    barrier=w_bar[p],
                    eviction_policy=ev_pol,
                )
                if tx < 32:
                    T.barrier_arrive(w_bar[p])

            half_sub = num_sub // 2
            for s in T.serial(steps):
                ws = s % stages_w
                w_phase = (s // stages_w) & 1
                T.tma_copy(
                    A[
                        by * block_M : by * block_M + sub_M,
                        s * GROUP : (s + 1) * GROUP,
                    ],
                    A_sh[0, :, :],
                    barrier=a_bar[0],
                )
                if tx < 32:
                    T.barrier_arrive(a_bar[0])
                nxt = s + stages_w - 1
                if nxt < steps:
                    nws = nxt % stages_w
                    T.tma_copy(
                        W[
                            bx * block_N : (bx + 1) * block_N,
                            nxt * GROUP : (nxt + 1) * GROUP,
                        ],
                        low_sh[nws, :, :],
                        barrier=w_bar[nws],
                        eviction_policy=ev_pol,
                    )
                    T.tma_copy(
                        W[
                            bx * block_N : (bx + 1) * block_N,
                            K + nxt * HALF : K + (nxt + 1) * HALF,
                        ],
                        code_sh[nws, :, :],
                        barrier=w_bar[nws],
                        eviction_policy=ev_pol,
                    )
                    if tx < 32:
                        T.barrier_arrive(w_bar[nws])

                T.barrier_wait(w_bar[ws], w_phase)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // slices
                        c = (item % slices) * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_sh[ws, j, c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_sh[ws, j, HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_sh[ws, j, c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_sh[j, c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_sh[j, HALF + c + v] = out_b[v]

                p0 = (s * half_sub + 0) & 1
                T.tma_copy(
                    A[
                        by * block_M + sub_M : by * block_M + 2 * sub_M,
                        s * GROUP : (s + 1) * GROUP,
                    ],
                    A_sh[1, :, :],
                    barrier=a_bar[1],
                )
                if tx < 32:
                    T.barrier_arrive(a_bar[1])
                T.barrier_wait(a_bar[0], p0)
                T.sync_threads()
                T.gemm(A_sh[0, :, :], B_sh, C_0, transpose_B=True)
                T.sync_threads()

                T.tma_copy(
                    A[
                        by * block_M + 2 * sub_M : by * block_M + 3 * sub_M,
                        s * GROUP : (s + 1) * GROUP,
                    ],
                    A_sh[0, :, :],
                    barrier=a_bar[0],
                )
                if tx < 32:
                    T.barrier_arrive(a_bar[0])
                T.barrier_wait(a_bar[1], p0)
                T.sync_threads()
                if by * block_M + sub_M < M:
                    T.gemm(A_sh[1, :, :], B_sh, C_1, transpose_B=True)
                T.sync_threads()

                p1 = (s * half_sub + 1) & 1
                T.tma_copy(
                    A[
                        by * block_M + 3 * sub_M : by * block_M + 4 * sub_M,
                        s * GROUP : (s + 1) * GROUP,
                    ],
                    A_sh[1, :, :],
                    barrier=a_bar[1],
                )
                if tx < 32:
                    T.barrier_arrive(a_bar[1])
                T.barrier_wait(a_bar[0], p1)
                T.sync_threads()
                if by * block_M + 2 * sub_M < M:
                    T.gemm(A_sh[0, :, :], B_sh, C_2, transpose_B=True)
                T.sync_threads()

                if num_sub == 4:
                    T.barrier_wait(a_bar[1], p1)
                    T.sync_threads()
                    if by * block_M + 3 * sub_M < M:
                        T.gemm(A_sh[1, :, :], B_sh, C_3, transpose_B=True)
                    T.sync_threads()
                else:
                    T.tma_copy(
                        A[
                            by * block_M + 4 * sub_M : by * block_M + 5 * sub_M,
                            s * GROUP : (s + 1) * GROUP,
                        ],
                        A_sh[0, :, :],
                        barrier=a_bar[0],
                    )
                    if tx < 32:
                        T.barrier_arrive(a_bar[0])
                    T.barrier_wait(a_bar[1], p1)
                    T.sync_threads()
                    if by * block_M + 3 * sub_M < M:
                        T.gemm(A_sh[1, :, :], B_sh, C_3, transpose_B=True)
                    T.sync_threads()

                    p2 = (s * half_sub + 2) & 1
                    T.tma_copy(
                        A[
                            by * block_M + 5 * sub_M : by * block_M + 6 * sub_M,
                            s * GROUP : (s + 1) * GROUP,
                        ],
                        A_sh[1, :, :],
                        barrier=a_bar[1],
                    )
                    if tx < 32:
                        T.barrier_arrive(a_bar[1])
                    T.barrier_wait(a_bar[0], p2)
                    T.sync_threads()
                    if by * block_M + 4 * sub_M < M:
                        T.gemm(A_sh[0, :, :], B_sh, C_4, transpose_B=True)
                    T.sync_threads()

                    T.barrier_wait(a_bar[1], p2)
                    T.sync_threads()
                    if by * block_M + 5 * sub_M < M:
                        T.gemm(A_sh[1, :, :], B_sh, C_5, transpose_B=True)
                    T.sync_threads()

            T.call_extern(
                "handle",
                "vllm_vocab_tma_exc_c0",
                sub_M, block_N, threads, warps_m, N, K,
                T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                by * block_M, bx * block_N, M, E, tx,
            )
            T.copy(C_0, C[by * block_M, bx * block_N])
            if by * block_M + sub_M < M:
                T.call_extern(
                    "handle",
                    "vllm_vocab_tma_exc_c1",
                    sub_M, block_N, threads, warps_m, N, K,
                    T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                    T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                    by * block_M + sub_M, bx * block_N, M, E, tx,
                )
                T.copy(C_1, C[by * block_M + sub_M, bx * block_N])
            if by * block_M + 2 * sub_M < M:
                T.call_extern(
                    "handle",
                    "vllm_vocab_tma_exc_c2",
                    sub_M, block_N, threads, warps_m, N, K,
                    T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                    T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                    by * block_M + 2 * sub_M, bx * block_N, M, E, tx,
                )
                T.copy(C_2, C[by * block_M + 2 * sub_M, bx * block_N])
            if by * block_M + 3 * sub_M < M:
                T.call_extern(
                    "handle",
                    "vllm_vocab_tma_exc_c3",
                    sub_M, block_N, threads, warps_m, N, K,
                    T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                    T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                    by * block_M + 3 * sub_M, bx * block_N, M, E, tx,
                )
                T.copy(C_3, C[by * block_M + 3 * sub_M, bx * block_N])
            if num_sub >= 6:
                if by * block_M + 4 * sub_M < M:
                    T.call_extern(
                        "handle",
                        "vllm_vocab_tma_exc_c4",
                        sub_M, block_N, threads, warps_m, N, K,
                        T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                        T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                        by * block_M + 4 * sub_M, bx * block_N, M, E, tx,
                    )
                    T.copy(C_4, C[by * block_M + 4 * sub_M, bx * block_N])
                if by * block_M + 5 * sub_M < M:
                    T.call_extern(
                        "handle",
                        "vllm_vocab_tma_exc_c5",
                        sub_M, block_N, threads, warps_m, N, K,
                        T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                        T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                        by * block_M + 5 * sub_M, bx * block_N, M, E, tx,
                    )
                    T.copy(C_5, C[by * block_M + 5 * sub_M, bx * block_N])

    return vocab_packed_projection_tma_pp


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }
)
def packed_vocab_projection_tma_hn(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 64,
    block_N: int = 64,
    stages_w: int = 2,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    evict_first_w: bool = True,
):
    """2-CTA/SM (48 KiB SMEM) half-N TMA packed BF16 projection for M=65..128.

    Strictly 0-ULP bit-identical to ``packed_vocab_projection``, 0 spills.
    """
    assert K % GROUP == 0
    half_N = block_N // 2
    steps = K // GROUP
    stages_w = min(stages_w, steps)
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    slices = HALF // VEC
    items = half_N * slices
    warps_m = 4 if threads == 512 else 2
    ev_pol = "evict_first" if evict_first_w else "evict_normal"
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_projection_tma_hn(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=threads
        ) as (by, bx):
            pdl.chain()
            T.import_source(_TMA_PACKED_EXC_HEADER)
            A_sh = T.alloc_shared((block_M, GROUP), T.bfloat16)
            low_sh = T.alloc_shared((stages_w, block_N, GROUP), T.uint8)
            code_sh = T.alloc_shared((stages_w, block_N, HALF), T.uint8)
            B_sh = T.alloc_shared((half_N, GROUP), T.bfloat16)
            C_0 = T.alloc_fragment((block_M, half_N), T.float32)
            C_1 = T.alloc_fragment((block_M, half_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            w_bar = T.alloc_barrier([32] * stages_w)
            a_bar = T.alloc_barrier([32])
            tx = T.get_thread_binding()
            T.clear(C_0)
            T.clear(C_1)

            for p in T.unroll(stages_w - 1):
                T.tma_copy(
                    W[bx * block_N : (bx + 1) * block_N, p * GROUP : (p + 1) * GROUP],
                    low_sh[p, :, :],
                    barrier=w_bar[p],
                    eviction_policy=ev_pol,
                )
                T.tma_copy(
                    W[
                        bx * block_N : (bx + 1) * block_N,
                        K + p * HALF : K + (p + 1) * HALF,
                    ],
                    code_sh[p, :, :],
                    barrier=w_bar[p],
                    eviction_policy=ev_pol,
                )
                if tx < 32:
                    T.barrier_arrive(w_bar[p])

            for s in T.serial(steps):
                ws = s % stages_w
                w_phase = (s // stages_w) & 1
                a_phase = s & 1
                T.tma_copy(
                    A[by * block_M : (by + 1) * block_M, s * GROUP : (s + 1) * GROUP],
                    A_sh,
                    barrier=a_bar[0],
                )
                if tx < 32:
                    T.barrier_arrive(a_bar[0])
                nxt = s + stages_w - 1
                if nxt < steps:
                    nws = nxt % stages_w
                    T.tma_copy(
                        W[
                            bx * block_N : (bx + 1) * block_N,
                            nxt * GROUP : (nxt + 1) * GROUP,
                        ],
                        low_sh[nws, :, :],
                        barrier=w_bar[nws],
                        eviction_policy=ev_pol,
                    )
                    T.tma_copy(
                        W[
                            bx * block_N : (bx + 1) * block_N,
                            K + nxt * HALF : K + (nxt + 1) * HALF,
                        ],
                        code_sh[nws, :, :],
                        barrier=w_bar[nws],
                        eviction_policy=ev_pol,
                    )
                    if tx < 32:
                        T.barrier_arrive(w_bar[nws])

                T.barrier_wait(w_bar[ws], w_phase)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // slices
                        c = (item % slices) * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_sh[ws, j, c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_sh[ws, j, HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_sh[ws, j, c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_sh[j, c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_sh[j, HALF + c + v] = out_b[v]
                T.barrier_wait(a_bar[0], a_phase)
                T.sync_threads()
                T.gemm(A_sh, B_sh, C_0, transpose_B=True)
                T.sync_threads()
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // slices
                        c = (item % slices) * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = low_sh[ws, half_N + j, c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = low_sh[ws, half_N + j, HALF + c + v]
                        for v in T.vectorized(VEC):
                            codes[v] = code_sh[ws, half_N + j, c + v]
                        T.call_extern(
                            "handle",
                            f"vllm_vocab_decode_vec16<{base_minus_one}>",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(codes[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_sh[j, c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_sh[j, HALF + c + v] = out_b[v]
                T.sync_threads()
                T.gemm(A_sh, B_sh, C_1, transpose_B=True)
                T.sync_threads()

            T.call_extern(
                "handle",
                "vllm_vocab_tma_exc_c0",
                block_M, half_N, threads, warps_m, N, K,
                T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                by * block_M, bx * block_N, M, E, tx,
            )
            T.copy(C_0, C[by * block_M, bx * block_N])
            if bx * block_N + half_N < N:
                T.call_extern(
                    "handle",
                    "vllm_vocab_tma_exc_c1",
                    block_M, half_N, threads, warps_m, N, K,
                    T.address_of(A[0, 0]), T.address_of(exception_rows[0]),
                    T.address_of(exception_entries[0]), T.address_of(row_offsets[0]),
                    by * block_M, bx * block_N + half_N, M, E, tx,
                )
                T.copy(C_1, C[by * block_M, bx * block_N + half_N])

    return vocab_packed_projection_tma_hn


# ---------------------------------------------------------------------------
# Track 2: Drafter-Only Accelerated MXFP4 LM Head + MXFP8 Markov W2
#          + Dual-Exact Top-16 Packed-BF16 Rescore (0-ULP Target Preserved!)
# ---------------------------------------------------------------------------
_DRAFTER_SF_BLOCK = 32

_DRAFTER_PACKED_TO_MX_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

template <int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_decode_12b(unsigned char low, int code) {
  const int exp = (code == 0) ? 0 : (code + BASE_MINUS_ONE);
  const unsigned short bits =
      (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  __nv_bfloat16 bf;
  *reinterpret_cast<unsigned short*>(&bf) = bits;
  return __bfloat162float(bf);
}

__device__ __forceinline__ int vllm_drafter_ue8m0_ceil(float scale_f) {
  if (!(scale_f > 0.0f)) return 0;
  unsigned int bits = __float_as_uint(scale_f);
  int e = (int)((bits >> 23) & 0xFF);
  if ((bits & 0x7FFFFFu) != 0u) e += 1;
  if (e < 1) e = 1;
  if (e > 254) e = 254;
  return e;
}

__device__ __forceinline__ uint8_t vllm_drafter_float_to_e2m1(float x) {
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  float ax = fabsf(x);
  uint8_t code;
  if (ax <= 0.25f) code = 0u;
  else if (ax < 0.75f) code = 1u;
  else if (ax <= 1.25f) code = 2u;
  else if (ax < 1.75f) code = 3u;
  else if (ax <= 2.5f) code = 4u;
  else if (ax < 3.5f) code = 5u;
  else if (ax <= 5.0f) code = 6u;
  else code = 7u;
  return sign | code;
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_drafter_packed_bf16_to_mxfp4_row(
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    unsigned char* __restrict__ W_q,
    unsigned char* __restrict__ W_sf,
    int row, int N, int K, int tx,
    float* __restrict__ s_row) {
  const int row_bytes = K + (K >> 1);
  if (row >= N) {
    for (int i = tx; i < (K >> 1); i += 128) W_q[(long long)row * (K >> 1) + i] = 0;
    for (int i = tx; i < (K >> 5); i += 128) W_sf[(long long)row * (K >> 5) + i] = 127;
    return;
  }
  const unsigned char* src = W_packed + (long long)row * row_bytes;
  const int num_groups = K >> 7;
  for (int g = 0; g < num_groups; ++g) {
    if (tx < 64) {
      const int col_a = g * 128 + tx;
      const int col_b = col_a + 64;
      const unsigned char code = src[K + g * 64 + tx];
      s_row[col_a] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_a], code & 0xF);
      s_row[col_b] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_b], (code >> 4) & 0xF);
    }
  }
  __syncthreads();
  const int start = row_offsets[row];
  const int end = row_offsets[row + 1];
  for (int e = start + tx; e < end; e += 128) {
    const int entry = exc_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    __nv_bfloat16 bf;
    *reinterpret_cast<unsigned short*>(&bf) = bits;
    s_row[col] = __bfloat162float(bf);
  }
  __syncthreads();
  const int num_blocks = K >> 5;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  unsigned char* q_out = W_q + (long long)row * (K >> 1);
  unsigned char* sf_out = W_sf + (long long)row * num_blocks;
  for (int b = warp; b < num_blocks; b += 4) {
    const float v = s_row[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    int exp_u8 = vllm_drafter_ue8m0_ceil(amax / 6.0f);
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    uint8_t q4 = vllm_drafter_float_to_e2m1(v * inv_scale);
    uint8_t q4_hi = __shfl_down_sync(0xffffffffu, q4, 1);
    if ((lane & 1) == 0) {
      q_out[b * 16 + (lane >> 1)] = (uint8_t)(q4 | (q4_hi << 4));
    }
    if (lane == 0) {
      sf_out[b] = (uint8_t)exp_u8;
    }
  }
}

template <int BASE_MINUS_ONE>
__device__ __forceinline__ void vllm_drafter_packed_bf16_to_mxfp8_row(
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    void* __restrict__ W_q_raw,
    unsigned char* __restrict__ W_sf,
    int row, int N, int K, int tx,
    float* __restrict__ s_row) {
  __nv_fp8_e4m3* __restrict__ W_q = reinterpret_cast<__nv_fp8_e4m3*>(W_q_raw);
  const int row_bytes = K + (K >> 1);
  if (row >= N) {
    for (int i = tx; i < K; i += 128) W_q[(long long)row * K + i] = __nv_fp8_e4m3(0.0f);
    for (int i = tx; i < (K >> 5); i += 128) W_sf[(long long)row * (K >> 5) + i] = 127;
    return;
  }
  const unsigned char* src = W_packed + (long long)row * row_bytes;
  const int num_groups = K >> 7;
  for (int g = 0; g < num_groups; ++g) {
    if (tx < 64) {
      const int col_a = g * 128 + tx;
      const int col_b = col_a + 64;
      const unsigned char code = src[K + g * 64 + tx];
      s_row[col_a] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_a], code & 0xF);
      s_row[col_b] = vllm_drafter_decode_12b<BASE_MINUS_ONE>(src[col_b], (code >> 4) & 0xF);
    }
  }
  __syncthreads();
  const int start = row_offsets[row];
  const int end = row_offsets[row + 1];
  for (int e = start + tx; e < end; e += 128) {
    const int entry = exc_entries[e];
    const int col = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    __nv_bfloat16 bf;
    *reinterpret_cast<unsigned short*>(&bf) = bits;
    s_row[col] = __bfloat162float(bf);
  }
  __syncthreads();
  const int num_blocks = K >> 5;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  __nv_fp8_e4m3* q_out = W_q + (long long)row * K;
  unsigned char* sf_out = W_sf + (long long)row * num_blocks;
  for (int b = warp; b < num_blocks; b += 4) {
    const float v = s_row[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    int exp_u8 = vllm_drafter_ue8m0_ceil(amax / 448.0f);
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    q_out[b * 32 + lane] = __nv_fp8_e4m3(v * inv_scale);
    if (lane == 0) {
      sf_out[b] = (uint8_t)exp_u8;
    }
  }
}
"""

_DRAFTER_IN_CTA_CAST_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

template <int BM, int K, int THREADS>
__device__ __forceinline__ void vllm_drafter_cast_bf16_to_mxfp8_lin(
    const void* __restrict__ A_gmem_raw,
    void* __restrict__ A_lin_raw,
    unsigned int* __restrict__ A_sf_sh,
    int row_start, int M, int tx) {
  const __nv_bfloat16* __restrict__ A_gmem = reinterpret_cast<const __nv_bfloat16*>(A_gmem_raw);
  __nv_fp8_e4m3* __restrict__ A_lin = reinterpret_cast<__nv_fp8_e4m3*>(A_lin_raw);
  constexpr int NB = K / 32;
  constexpr int TOTAL_BLOCKS = BM * NB;
  constexpr int WARPS = THREADS / 32;
  unsigned char* sf_bytes = reinterpret_cast<unsigned char*>(A_sf_sh);
  const int warp = tx >> 5;
  const int lane = tx & 31;
  for (int blk = warp; blk < TOTAL_BLOCKS; blk += WARPS) {
    const int r_loc = blk / NB;
    const int b = blk % NB;
    const int r_glb = row_start + r_loc;
    float v = 0.0f;
    if (r_glb < M) {
      v = __bfloat162float(A_gmem[(long long)r_glb * K + b * 32 + lane]);
    }
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale_f = amax / 448.0f;
    int exp_u8 = 0;
    if (scale_f > 0.0f) {
      unsigned int bits = __float_as_uint(scale_f);
      int e = (int)((bits >> 23) & 0xFF);
      if ((bits & 0x7FFFFFu) != 0u) e += 1;
      if (e < 1) e = 1;
      if (e > 254) e = 254;
      exp_u8 = e;
    }
    float inv_scale = (exp_u8 == 0) ? 0.0f : __uint_as_float((unsigned int)(254 - exp_u8) << 23);
    A_lin[r_loc * K + b * 32 + lane] = __nv_fp8_e4m3(v * inv_scale);
    if (lane == 0) {
      sf_bytes[r_loc * NB + b] = (unsigned char)exp_u8;
    }
  }
}
"""

_DRAFTER_DUAL_EXACT_RESCORE_HEADER = r"""
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

template <int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_dec12_rescore(unsigned char low, int code) {
  const int exp = (code != 0) ? (code + BASE_MINUS_ONE) : 0;
  const unsigned short bits =
      (unsigned short)(((low & 0x80) << 8) | (exp << 7) | (low & 0x7F));
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

template <int K, int BASE_MINUS_ONE>
__device__ __forceinline__ float vllm_drafter_warp_dot_12b(
    const __nv_bfloat16* __restrict__ vec,
    const unsigned char* __restrict__ W_packed,
    const int* __restrict__ exc_entries,
    const int* __restrict__ row_offsets,
    int col, int lane) {
  const long long row_bytes = (long long)K + (K >> 1);
  const unsigned char* w_ptr = W_packed + (long long)col * row_bytes;
  const unsigned char* c_ptr = w_ptr + K;
  float acc = 0.0f;
  const int num_groups = K >> 7;
  #pragma unroll 4
  for (int g = 0; g < num_groups; ++g) {
    const int base_a = g * 128 + lane * 2;
    const int base_b = base_a + 64;
    const int c_off = g * 64 + lane * 2;
    const uint16_t la = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + base_a));
    const uint16_t lb = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + base_b));
    const uint16_t cd = __ldg(reinterpret_cast<const uint16_t*>(c_ptr + c_off));
    const __nv_bfloat162 xa = __ldg(reinterpret_cast<const __nv_bfloat162*>(vec + base_a));
    const __nv_bfloat162 xb = __ldg(reinterpret_cast<const __nv_bfloat162*>(vec + base_b));
    const float2 xaf = __bfloat1622float2(xa);
    const float2 xbf = __bfloat1622float2(xb);
    const unsigned char cd0 = (unsigned char)(cd & 0xFF);
    const unsigned char cd1 = (unsigned char)((cd >> 8) & 0xFF);
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)(la & 0xFF), cd0 & 0xF) * xaf.x;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)((la >> 8) & 0xFF), cd1 & 0xF) * xaf.y;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)(lb & 0xFF), (cd0 >> 4) & 0xF) * xbf.x;
    acc += vllm_drafter_dec12_rescore<BASE_MINUS_ONE>((unsigned char)((lb >> 8) & 0xFF), (cd1 >> 4) & 0xF) * xbf.y;
  }
  const int start = __ldg(row_offsets + col);
  const int end = __ldg(row_offsets + col + 1);
  for (int e = start + lane; e < end; e += 32) {
    const int entry = __ldg(exc_entries + e);
    const int ecol = (entry >> 16) & 0xFFFF;
    const unsigned short bits = (unsigned short)(entry & 0xFFFF);
    acc += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits))
         * __bfloat162float(__ldg(vec + ecol));
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

template <int TOPK>
__device__ __forceinline__ void vllm_drafter_select_top16(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int* __restrict__ cand_idx_out,
    int row, int S, int tx,
    float* __restrict__ s_pool_v,
    int* __restrict__ s_pool_i) {
  constexpr int WARPS = TOPK;
  constexpr int THREADS = WARPS * 32;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const long long p_off = (long long)row * S;
  if (S <= 2 * WARPS) {
    if (tx < 2 * WARPS) {
      const int ci = (tx < S) ? part_idx[p_off + tx] : -1;
      const bool valid = (ci >= 0 && ci < 2147483647);
      s_pool_v[tx] = valid ? part_val[p_off + tx] : -INFINITY;
      s_pool_i[tx] = valid ? ci : -1;
    }
  } else {
    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = -1, i2 = -1;
    for (int idx = warp + lane * WARPS; idx < S; idx += THREADS) {
      const float v = __ldg(part_val + p_off + idx);
      const int ci = __ldg(part_idx + p_off + idx);
      if (ci >= 0 && ci < 2147483647) {
        if (v > v1 || (v == v1 && (i1 < 0 || ci < i1))) {
          v2 = v1; i2 = i1; v1 = v; i1 = ci;
        } else if (v > v2 || (v == v2 && (i2 < 0 || ci < i2))) {
          v2 = v; i2 = ci;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov1 = __shfl_down_sync(0xffffffffu, v1, off);
      int   oi1 = __shfl_down_sync(0xffffffffu, i1, off);
      float ov2 = __shfl_down_sync(0xffffffffu, v2, off);
      int   oi2 = __shfl_down_sync(0xffffffffu, i2, off);
      if (oi1 >= 0) {
        if (ov1 > v1 || (ov1 == v1 && (i1 < 0 || oi1 < i1))) {
          v2 = v1; i2 = i1; v1 = ov1; i1 = oi1;
        } else if (ov1 > v2 || (ov1 == v2 && (i2 < 0 || oi1 < i2))) {
          v2 = ov1; i2 = oi1;
        }
      }
      if (oi2 >= 0) {
        if (ov2 > v2 || (ov2 == v2 && (i2 < 0 || oi2 < i2))) {
          v2 = ov2; i2 = oi2;
        }
      }
    }
    if (lane == 0) {
      s_pool_v[warp * 2] = v1;
      s_pool_i[warp * 2] = i1;
      s_pool_v[warp * 2 + 1] = v2;
      s_pool_i[warp * 2 + 1] = i2;
    }
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int POOL = 2 * WARPS;
    float my_v = (lane < POOL) ? s_pool_v[lane] : -INFINITY;
    int   my_i = (lane < POOL) ? s_pool_i[lane] : -1;
    for (int k = 0; k < TOPK; ++k) {
      float bv = my_v; int bi = my_i; int bl = lane;
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
        int   ol = __shfl_xor_sync(0xffffffffu, bl, off);
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
          bv = ov; bi = oi; bl = ol;
        }
      }
      if (lane == bl) { my_v = -INFINITY; my_i = -1; }
      if (lane == 0) cand_idx_out[(long long)row * TOPK + k] = bi;
    }
  }
}

template <int K_LM, int K_MW, int TOPK, int BASE_LM_M1, int BASE_MW_M1, bool ROUND_BF16>
__device__ __forceinline__ void vllm_drafter_rescore_1cand(
    const void* __restrict__ X_step_raw, long long x_stride,
    const void* __restrict__ M_emb_raw,
    const unsigned char* __restrict__ W_lm,
    const int* __restrict__ exc_lm,
    const int* __restrict__ off_lm,
    const unsigned char* __restrict__ W_mw,
    const int* __restrict__ exc_mw,
    const int* __restrict__ off_mw,
    const int* __restrict__ cand_idx_buf,
    float* __restrict__ exact_score_buf,
    const int* __restrict__ idx_map, int64_t idx_stride,
    const int64_t* __restrict__ sample_pos, int64_t pos_stride,
    const float* __restrict__ temperature,
    const int64_t* __restrict__ seeds,
    int vocab_start,
    int row, int k, int lane) {
  const int col = __ldg(cand_idx_buf + (long long)row * TOPK + k);
  float total = -INFINITY;
  if (col >= 0) {
    const __nv_bfloat16* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(X_step_raw) + (long long)row * x_stride;
    const __nv_bfloat16* m_ptr =
        reinterpret_cast<const __nv_bfloat16*>(M_emb_raw) + (long long)row * K_MW;
    float s_lm = vllm_drafter_warp_dot_12b<K_LM, BASE_LM_M1>(x_ptr, W_lm, exc_lm, off_lm, col, lane);
    float s_mw = vllm_drafter_warp_dot_12b<K_MW, BASE_MW_M1>(m_ptr, W_mw, exc_mw, off_mw, col, lane);
    if (lane == 0) {
      if (ROUND_BF16) {
        s_lm = __bfloat162float(__float2bfloat16(s_lm));
        s_mw = __bfloat162float(__float2bfloat16(s_mw));
        total = __bfloat162float(__float2bfloat16(s_lm + s_mw));
      } else {
        total = s_lm + s_mw;
      }
      const int st = __ldg(idx_map + (long long)row * idx_stride);
      if (st >= 0) {
        const float t_val = __ldg(temperature + st);
        if (t_val != 0.0f) {
          const long long sd = __ldg(seeds + st);
          const long long p = __ldg(sample_pos + (long long)row * pos_stride) - 1LL;
          const unsigned int wseed = vllm_randint64(sd, p);
          total = vllm_drafter_apply_gumbel(total, t_val, wseed, vocab_start + col);
        }
      }
    }
  }
  if (lane == 0) exact_score_buf[(long long)row * TOPK + k] = total;
}

template <int TOPK>
__device__ __forceinline__ void vllm_drafter_pick_top2(
    const int* __restrict__ cand_idx_buf,
    const float* __restrict__ exact_score_buf,
    float* __restrict__ pairs,
    int row, int vocab_start, long long pair_stride, int write_top2, int lane) {
  const long long base = (long long)row * TOPK;
  const int ci = (lane < TOPK) ? cand_idx_buf[base + lane] : -1;
  float v = (lane < TOPK && ci >= 0) ? exact_score_buf[base + lane] : -INFINITY;
  int   i = (lane < TOPK && ci >= 0) ? ci : -1;
  float b1v = v; int b1i = i; int b1l = lane;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, b1v, off);
    int   oi = __shfl_xor_sync(0xffffffffu, b1i, off);
    int   ol = __shfl_xor_sync(0xffffffffu, b1l, off);
    if (ov > b1v || (ov == b1v && oi >= 0 && (b1i < 0 || oi < b1i))) {
      b1v = ov; b1i = oi; b1l = ol;
    }
  }
  if (lane == b1l) { v = -INFINITY; i = -1; }
  float b2v = v; int b2i = i;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, b2v, off);
    int   oi = __shfl_xor_sync(0xffffffffu, b2i, off);
    if (ov > b2v || (ov == b2v && oi >= 0 && (b2i < 0 || oi < b2i))) {
      b2v = ov; b2i = oi;
    }
  }
  if (lane == 0) {
    float* out_row = pairs + (long long)row * pair_stride;
    out_row[0] = b1v;
    out_row[1] = (b1i >= 0) ? (float)(vocab_start + b1i) : (float)(1 << 30);
    if (write_top2 != 0) {
      out_row[2] = b2v;
      out_row[3] = (b2i >= 0) ? (float)(vocab_start + b2i) : (float)(1 << 30);
    }
  }
}
"""

@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def packed_bf16_to_mxfp4_kernel(N: int, N_pad: int, K: int, exponent_base: int):
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_bf16_to_mxfp4(
        W_packed: T.Tensor((N, row_bytes), T.uint8),
        exc_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        W_q: T.Tensor((N_pad, K // 2), T.uint8),
        W_sf: T.Tensor((N_pad, K // _DRAFTER_SF_BLOCK), T.uint8),
    ):
        with T.Kernel(N_pad, threads=128) as row:
            T.import_source(_DRAFTER_PACKED_TO_MX_HEADER)
            s_row = T.alloc_shared((K,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_packed_bf16_to_mxfp4_row<{base_minus_one}>",
                T.address_of(W_packed[0, 0]),
                T.address_of(exc_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(W_q[0, 0]),
                T.address_of(W_sf[0, 0]),
                row, N, K, tx,
                T.address_of(s_row[0]),
            )

    return vocab_packed_bf16_to_mxfp4


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def packed_bf16_to_mxfp8_kernel(N: int, N_pad: int, K: int, exponent_base: int):
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    E = T.dynamic("E")

    @T.prim_func
    def vocab_packed_bf16_to_mxfp8(
        W_packed: T.Tensor((N, row_bytes), T.uint8),
        exc_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        W_q: T.Tensor((N_pad, K), T.float8_e4m3fn),
        W_sf: T.Tensor((N_pad, K // _DRAFTER_SF_BLOCK), T.uint8),
    ):
        with T.Kernel(N_pad, threads=128) as row:
            T.import_source(_DRAFTER_PACKED_TO_MX_HEADER)
            s_row = T.alloc_shared((K,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_packed_bf16_to_mxfp8_row<{base_minus_one}>",
                T.address_of(W_packed[0, 0]),
                T.address_of(exc_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(W_q[0, 0]),
                T.address_of(W_sf[0, 0]),
                row, N, K, tx,
                T.address_of(s_row[0]),
            )

    return vocab_packed_bf16_to_mxfp8


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def drafter_mxfp4_lm_head_kernel(
    N_pad: int,
    K: int,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 128,
    stages: int = 4,
    threads: int = 128,
):
    assert N_pad % block_N == 0 and K % block_K == 0 and block_K == 128 and block_N % 4 == 0
    k_blocks = K // block_K
    stages = min(stages, k_blocks)
    sf_words = K // 128
    num_tiles = N_pad // block_N
    a_segments = block_M * (block_K // 16)
    a_copies = (a_segments + threads - 1) // threads
    sfa_copies = (block_M + threads - 1) // threads
    sfb_vec4 = block_N // 4
    sfb_copies = (sfb_vec4 + threads - 1) // threads
    M = T.dynamic("M")
    N_out = T.dynamic("N_out")

    @T.macro
    def load_stage(A, SFA, B, SFB, A_sh, B_sh, SFA_sh, SFB_sh, loaded, bx, by, tx, ko, s):
        T.tma_copy(
            B[bx * block_N : (bx + 1) * block_N, ko * block_K : (ko + 1) * block_K],
            B_sh[s, :, :],
            barrier=loaded[s],
            eviction_policy="evict_first",
        )
        if tx < 32:
            T.barrier_arrive(loaded[s])
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments:
                r = e // (block_K // 16)
                g = e % (block_K // 16)
                T.ptx_cp_async(
                    T.access_ptr(A_sh[s, r, g * 16], "w", 16),
                    T.access_ptr(
                        A[T.min(by * block_M + r, M - 1), ko * block_K + g * 16],
                        "r",
                        16,
                    ),
                    16,
                )
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                T.ptx_cp_async(
                    T.access_ptr(SFA_sh[s, i, 0], "w", 1),
                    T.access_ptr(SFA[T.min(by * block_M + i, M - 1), ko], "r", 1),
                    1,
                )
        for c in T.unroll(sfb_copies):
            v = c * threads + tx
            if v < sfb_vec4:
                T.ptx_cp_async(
                    T.access_ptr(SFB_sh[s, v * 4, 0], "w", 4),
                    T.access_ptr(SFB[bx, ko, v * 4], "r", 4),
                    4,
                )
        T.ptx_commit_group()

    @T.prim_func
    def vocab_drafter_mxfp4_lm_head(
        A: T.Tensor((M, K), T.float8_e4m3fn),
        SFA: T.Tensor((M, sf_words), T.uint32),
        B: T.Tensor((N_pad, K), T.float4_e2m1fn),
        SFB: T.Tensor((num_tiles, sf_words, block_N), T.uint32),
        C: T.Tensor((M, N_out), T.bfloat16),
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            tx = T.get_thread_binding()
            A_sh = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_sh = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1_unpacked)
            SFA_sh = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_sh = T.alloc_shared((stages, block_N, 1), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            loaded = T.alloc_barrier([32] * stages)
            T.clear(C_local)

            prefill = stages - 1 if stages < k_blocks else k_blocks
            for ko in T.unroll(prefill):
                load_stage(
                    A, SFA, B, SFB, A_sh, B_sh, SFA_sh, SFB_sh, loaded, bx, by, tx, ko, ko
                )

            for ko in T.serial(k_blocks):
                s = ko % stages
                phase = (ko // stages) & 1
                nxt = ko + stages - 1
                if stages < k_blocks and nxt < k_blocks:
                    load_stage(
                        A, SFA, B, SFB, A_sh, B_sh, SFA_sh, SFB_sh, loaded,
                        bx, by, tx, nxt, nxt % stages,
                    )
                    T.barrier_wait(loaded[s], phase)
                    T.ptx_wait_group(stages - 1)
                else:
                    T.barrier_wait(loaded[s], phase)
                    T.ptx_wait_group(0)
                T.sync_threads()
                T.mma_gemm_blockscaled(
                    A_sh[s, :, :], B_sh[s, :, :], C_local,
                    SFA_sh[s, :, :], SFB_sh[s, :, :],
                    transpose_B=True, k_start=0,
                    sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                    sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                )
                T.sync_threads()

            for i, j in T.Parallel(block_M, block_N):
                r = by * block_M + i
                c = bx * block_N + j
                if r < M and c < N_out:
                    C[r, c] = T.Cast(T.bfloat16, C_local[i, j])

    return vocab_drafter_mxfp4_lm_head


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def drafter_mxfp4_lm_head_pp256_kernel(
    N_pad: int,
    K: int,
    block_N: int = 64,
    block_K: int = 128,
    threads: int = 256,
):
    assert N_pad % block_N == 0 and K % block_K == 0 and block_K == 128 and block_N % 4 == 0
    sub_M = 64
    block_M = 256
    k_blocks = K // block_K
    sf_words = K // 128
    num_tiles = N_pad // block_N
    a_segments = sub_M * (block_K // 16)
    a_copies = (a_segments + threads - 1) // threads
    sfb_vec4 = block_N // 4
    M = T.dynamic("M")
    N_out = T.dynamic("N_out")

    @T.macro
    def load_a(A, SFA, A_sh, SFA_sh, row0, ko, buf, tx):
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments:
                r = e // (block_K // 16)
                g = e % (block_K // 16)
                T.ptx_cp_async(
                    T.access_ptr(A_sh[buf, r, g * 16], "w", 16),
                    T.access_ptr(A[T.min(row0 + r, M - 1), ko * block_K + g * 16], "r", 16),
                    16,
                )
        if tx < sub_M:
            T.ptx_cp_async(
                T.access_ptr(SFA_sh[buf, tx, 0], "w", 1),
                T.access_ptr(SFA[T.min(row0 + tx, M - 1), ko], "r", 1),
                1,
            )
        T.ptx_commit_group()

    @T.prim_func
    def vocab_drafter_mxfp4_lm_pp256(
        A: T.Tensor((M, K), T.float8_e4m3fn),
        SFA: T.Tensor((M, sf_words), T.uint32),
        B: T.Tensor((N_pad, K), T.float4_e2m1fn),
        SFB: T.Tensor((num_tiles, sf_words, block_N), T.uint32),
        C: T.Tensor((M, N_out), T.bfloat16),
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            tx = T.get_thread_binding()
            A_sh = T.alloc_shared((2, sub_M, block_K), T.float8_e4m3fn)
            B_sh = T.alloc_shared((2, block_N, block_K), T.float4_e2m1_unpacked)
            SFA_sh = T.alloc_shared((2, sub_M, 1), T.uint32)
            SFB_sh = T.alloc_shared((2, block_N, 1), T.uint32)
            C0 = T.alloc_fragment((sub_M, block_N), T.float32)
            C1 = T.alloc_fragment((sub_M, block_N), T.float32)
            C2 = T.alloc_fragment((sub_M, block_N), T.float32)
            C3 = T.alloc_fragment((sub_M, block_N), T.float32)
            loaded = T.alloc_barrier([32, 32])
            T.clear(C0)
            T.clear(C1)
            T.clear(C2)
            T.clear(C3)

            base_r = by * block_M
            T.tma_copy(
                B[bx * block_N : (bx + 1) * block_N, 0:block_K],
                B_sh[0, :, :],
                barrier=loaded[0],
                eviction_policy="evict_first",
            )
            if tx < 32:
                T.barrier_arrive(loaded[0])
            if tx < sfb_vec4:
                T.ptx_cp_async(
                    T.access_ptr(SFB_sh[0, tx * 4, 0], "w", 4),
                    T.access_ptr(SFB[bx, 0, tx * 4], "r", 4),
                    4,
                )
            T.ptx_commit_group()
            load_a(A, SFA, A_sh, SFA_sh, base_r, 0, 0, tx)

            for ko in T.serial(k_blocks):
                bs = ko & 1
                bphase = (ko >> 1) & 1
                nbs = bs ^ 1
                if ko + 1 < k_blocks:
                    T.tma_copy(
                        B[
                            bx * block_N : (bx + 1) * block_N,
                            (ko + 1) * block_K : (ko + 2) * block_K,
                        ],
                        B_sh[nbs, :, :],
                        barrier=loaded[nbs],
                        eviction_policy="evict_first",
                    )
                    if tx < 32:
                        T.barrier_arrive(loaded[nbs])
                    if tx < sfb_vec4:
                        T.ptx_cp_async(
                            T.access_ptr(SFB_sh[nbs, tx * 4, 0], "w", 4),
                            T.access_ptr(SFB[bx, ko + 1, tx * 4], "r", 4),
                            4,
                        )
                    T.ptx_commit_group()
                    T.barrier_wait(loaded[bs], bphase)
                    T.ptx_wait_group(1)
                else:
                    T.barrier_wait(loaded[bs], bphase)
                    T.ptx_wait_group(0)
                T.sync_threads()

                load_a(A, SFA, A_sh, SFA_sh, base_r + sub_M, ko, 1, tx)
                T.mma_gemm_blockscaled(
                    A_sh[0, :, :], B_sh[bs, :, :], C0,
                    SFA_sh[0, :, :], SFB_sh[bs, :, :],
                    transpose_B=True, k_start=0,
                    sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                    sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                )
                T.ptx_wait_group(0)
                T.sync_threads()

                load_a(A, SFA, A_sh, SFA_sh, base_r + 2 * sub_M, ko, 0, tx)
                T.mma_gemm_blockscaled(
                    A_sh[1, :, :], B_sh[bs, :, :], C1,
                    SFA_sh[1, :, :], SFB_sh[bs, :, :],
                    transpose_B=True, k_start=0,
                    sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                    sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                )
                T.ptx_wait_group(0)
                T.sync_threads()

                load_a(A, SFA, A_sh, SFA_sh, base_r + 3 * sub_M, ko, 1, tx)
                T.mma_gemm_blockscaled(
                    A_sh[0, :, :], B_sh[bs, :, :], C2,
                    SFA_sh[0, :, :], SFB_sh[bs, :, :],
                    transpose_B=True, k_start=0,
                    sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                    sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                )
                T.ptx_wait_group(0)
                T.sync_threads()

                if ko + 1 < k_blocks:
                    load_a(A, SFA, A_sh, SFA_sh, base_r, ko + 1, 0, tx)
                T.mma_gemm_blockscaled(
                    A_sh[1, :, :], B_sh[bs, :, :], C3,
                    SFA_sh[1, :, :], SFB_sh[bs, :, :],
                    transpose_B=True, k_start=0,
                    sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                    sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                )
                T.sync_threads()

            for i, j in T.Parallel(sub_M, block_N):
                c = bx * block_N + j
                if c < N_out:
                    if base_r + i < M:
                        C[base_r + i, c] = T.Cast(T.bfloat16, C0[i, j])
                    if base_r + sub_M + i < M:
                        C[base_r + sub_M + i, c] = T.Cast(T.bfloat16, C1[i, j])
                    if base_r + 2 * sub_M + i < M:
                        C[base_r + 2 * sub_M + i, c] = T.Cast(T.bfloat16, C2[i, j])
                    if base_r + 3 * sub_M + i < M:
                        C[base_r + 3 * sub_M + i, c] = T.Cast(T.bfloat16, C3[i, j])

    return vocab_drafter_mxfp4_lm_pp256


def _drafter_gumbel_header() -> str:
    """Shared Philox + exact PTX Gumbel-Max noise helper matching target verification."""
    from spark_ds41.sampling.tilelang_sampling import _HEADER as _SAMPLING_HEADER

    return (
        _SAMPLING_HEADER
        + r"""
__device__ __forceinline__ float vllm_drafter_apply_gumbel(
    float logit, float temp, unsigned int word_seed, int global_col) {
  if (temp == 0.0f) return logit;
  if (temp != 1.0f) logit = vllm_div_full(logit, temp);
  const unsigned int w = vllm_randint32(word_seed, global_col);
  return vllm_gumbel_score(logit, w);
}
"""
    )


def _drafter_default_gumbel_inputs(
    markov_w2: nn.Module,
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inert sampling tensors (idx_map=-1 -> temp=0) when callers omit Gumbel state."""
    bufs = getattr(markov_w2, "_drafter_default_gumbel_bufs", None)
    if bufs is None or bufs[0].device != device or bufs[0].shape[0] < rows:
        cap = max(rows, 256)
        bufs = (
            torch.full((cap,), -1, dtype=torch.int32, device=device),
            torch.zeros((cap,), dtype=torch.int64, device=device),
            torch.zeros((1,), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.int64, device=device),
        )
        markov_w2._drafter_default_gumbel_bufs = bufs
    retain_cuda_graph_capture_resource(bufs)
    return bufs[0][:rows], bufs[1][:rows], bufs[2], bufs[3]


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
)
def drafter_mxfp8_markov_partials_kernel(
    N_pad: int,
    K: int = 256,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 128,
    threads: int = 128,
    tiles_per_cta: int = 4,
):
    """Fused in-CTA BF16->MXFP8 cast + MXFP8 Markov W2 GEMM + approx-base add +
    optional coupled keyed Gumbel-Max noise + register tile-argmax partials."""
    assert K == 256 and block_K == 128 and N_pad % block_N == 0
    sf_words = K // 128
    num_tiles = N_pad // block_N
    tpc = min(tiles_per_cta, num_tiles)
    grid_x = (num_tiles + tpc - 1) // tpc
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    N_base = T.dynamic("N_base")
    temp_len, seed_len = T.dynamic("temp_len, seed_len")
    base_stride = T.dynamic("base_stride", "int64")
    idx_stride, pos_stride = T.dynamic("idx_stride, pos_stride", "int64")
    gumbel_header = _drafter_gumbel_header()

    @T.prim_func
    def vocab_drafter_mxfp8_markov_partials(
        A_bf16: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N_pad, K), T.float8_e4m3fn),
        SFB: T.Tensor((num_tiles, sf_words, block_N), T.uint32),
        Base: T.StridedTensor((M, N_base), (base_stride, 1), T.bfloat16),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        idx_map: T.StridedTensor((M,), (idx_stride,), T.int32),
        sample_pos: T.StridedTensor((M,), (pos_stride,), T.int64),
        temperature: T.Tensor((temp_len,), T.float32),
        seeds: T.Tensor((seed_len,), T.int64),
        vocab: T.int32,
        vocab_start: T.int32,
        reverse: T.int32,
    ):
        with T.Kernel(grid_x, T.ceildiv(M, block_M), threads=threads) as (gx_raw, by):
            pdl.chain()
            gx = T.if_then_else(reverse != 0, grid_x - 1 - gx_raw, gx_raw)
            T.import_source(
                gumbel_header + "\n" + _GREEDY_HEADER + "\n" + _DRAFTER_IN_CTA_CAST_HEADER
            )
            A_lin = T.alloc_shared((block_M, K), T.float8_e4m3fn)
            SFA_all = T.alloc_shared((block_M, sf_words), T.uint32)
            A0_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            A1_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((block_N, block_K), T.float8_e4m3fn)
            SFA0_shared = T.alloc_shared((block_M, 1), T.uint32)
            SFA1_shared = T.alloc_shared((block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((block_N, 1), T.uint32)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            s_temp = T.alloc_shared((block_M,), T.float32)
            s_wseed = T.alloc_shared((block_M,), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            if tx < block_M:
                r_row = T.min(by * block_M + tx, M - 1)
                st = idx_map[r_row]
                st_safe = T.max(st, 0)
                s_temp[tx] = T.if_then_else(st >= 0, temperature[st_safe], T.float32(0))
                sd = T.if_then_else(st >= 0, seeds[st_safe], T.int64(0))
                p_val = sample_pos[r_row] - T.int64(1)
                s_wseed[tx] = T.call_extern("uint32", "vllm_randint64", sd, p_val)

            T.call_extern(
                "handle",
                f"vllm_drafter_cast_bf16_to_mxfp8_lin<{block_M}, {K}, {threads}>",
                T.address_of(A_bf16[0, 0]),
                T.address_of(A_lin[0, 0]),
                T.address_of(SFA_all[0, 0]),
                by * block_M, M, tx,
            )
            T.sync_threads()
            T.copy(A_lin[:, 0:block_K], A0_shared)
            T.copy(A_lin[:, block_K : 2 * block_K], A1_shared)
            for i in T.Parallel(block_M):
                SFA0_shared[i, 0] = SFA_all[i, 0]
                SFA1_shared[i, 0] = SFA_all[i, 1]
            T.sync_threads()

            for t in T.serial(tpc):
                bx_raw = gx * tpc + t
                if bx_raw < num_tiles:
                    bx = T.if_then_else(reverse != 0, num_tiles - 1 - bx_raw, bx_raw)
                    T.clear(C_local)
                    T.copy(B[bx * block_N, 0], B_shared)
                    for j in T.Parallel(block_N):
                        SFB_shared[j, 0] = SFB[bx, 0, j]
                    T.mma_gemm_blockscaled(
                        A0_shared, B_shared, C_local, SFA0_shared, SFB_shared,
                        transpose_B=True, k_start=0,
                        sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                        sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                    )
                    T.copy(B[bx * block_N, block_K], B_shared)
                    for j in T.Parallel(block_N):
                        SFB_shared[j, 0] = SFB[bx, 1, j]
                    T.mma_gemm_blockscaled(
                        A1_shared, B_shared, C_local, SFA1_shared, SFB_shared,
                        transpose_B=True, k_start=0,
                        sf_a_granularity_k=_DRAFTER_SF_BLOCK,
                        sf_b_granularity_k=_DRAFTER_SF_BLOCK,
                    )
                    for i, j in T.Parallel(block_M, block_N):
                        row = T.min(by * block_M + i, M - 1)
                        col = T.min(bx * block_N + j, N_base - 1)
                        val = T.Cast(T.float32, Base[row, col]) + C_local[i, j]
                        C_local[i, j] = T.call_extern(
                            "float32",
                            "vllm_drafter_apply_gumbel",
                            val,
                            s_temp[i],
                            s_wseed[i],
                            vocab_start + col,
                        )
                    T.call_extern(
                        "handle",
                        "vllm_vocab_tile_argmax_clocal",
                        block_M, block_N, threads,
                        T.address_of(smem_v[0]), T.address_of(smem_i[0]),
                        T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]),
                        by, bx, M, vocab, num_tiles, tx,
                    )

    return vocab_drafter_mxfp8_markov_partials


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_select_top16_kernel(S: int, topk: int = 16):
    """Select top-16 candidate columns per request from tile-argmax partials."""
    assert topk == 16
    M = T.dynamic("M")
    threads = topk * 32

    @T.prim_func
    def vocab_drafter_select_top16(
        part_val: T.Tensor((M, S), T.float32),
        part_idx: T.Tensor((M, S), T.int32),
        cand_idx: T.Tensor((M, topk), T.int32),
    ):
        with T.Kernel(M, threads=threads) as row:
            pdl.chain()
            T.import_source(_DRAFTER_DUAL_EXACT_RESCORE_HEADER)
            s_pool_v = T.alloc_shared((2 * topk,), T.float32)
            s_pool_i = T.alloc_shared((2 * topk,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_select_top16<{topk}>",
                T.address_of(part_val[0, 0]),
                T.address_of(part_idx[0, 0]),
                T.address_of(cand_idx[0, 0]),
                row, S, tx,
                T.address_of(s_pool_v[0]),
                T.address_of(s_pool_i[0]),
            )

    return vocab_drafter_select_top16


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_rescore_cand_kernel(
    N: int,
    K_lm: int,
    K_mw: int,
    base_lm: int,
    base_mw: int,
    topk: int = 16,
    round_bf16: bool = True,
):
    """Rescore each of the top-16 candidate columns in its own 1-warp CTA across
    16 SMs against exact 12-bit packed BF16 ``lm_head`` and ``markov_w2`` weights."""
    assert topk == 16
    M = T.dynamic("M")
    E_lm = T.dynamic("E_lm")
    E_mw = T.dynamic("E_mw")
    temp_len, seed_len = T.dynamic("temp_len, seed_len")
    x_stride = T.dynamic("x_stride", "int64")
    idx_stride, pos_stride = T.dynamic("idx_stride, pos_stride", "int64")
    lm_bytes = K_lm + K_lm // 2
    mw_bytes = K_mw + K_mw // 2
    rescore_header = _drafter_gumbel_header() + "\n" + _DRAFTER_DUAL_EXACT_RESCORE_HEADER

    @T.prim_func
    def vocab_drafter_rescore_cand(
        X_step: T.StridedTensor((M, K_lm), (x_stride, 1), T.bfloat16),
        M_emb: T.Tensor((M, K_mw), T.bfloat16),
        W_lm: T.Tensor((N, lm_bytes), T.uint8),
        exc_lm: T.Tensor((E_lm,), T.int32),
        off_lm: T.Tensor((N + 1,), T.int32),
        W_mw: T.Tensor((N, mw_bytes), T.uint8),
        exc_mw: T.Tensor((E_mw,), T.int32),
        off_mw: T.Tensor((N + 1,), T.int32),
        cand_idx: T.Tensor((M, topk), T.int32),
        exact_score: T.Tensor((M, topk), T.float32),
        idx_map: T.StridedTensor((M,), (idx_stride,), T.int32),
        sample_pos: T.StridedTensor((M,), (pos_stride,), T.int64),
        temperature: T.Tensor((temp_len,), T.float32),
        seeds: T.Tensor((seed_len,), T.int64),
        vocab_start: T.int32,
    ):
        with T.Kernel(topk, M, threads=32) as (k, row):
            pdl.chain()
            T.import_source(rescore_header)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_rescore_1cand<{K_lm}, {K_mw}, {topk}, {base_lm - 1}, {base_mw - 1}, {'true' if round_bf16 else 'false'}>",
                T.address_of(X_step[0, 0]), x_stride,
                T.address_of(M_emb[0, 0]),
                T.address_of(W_lm[0, 0]), T.address_of(exc_lm[0]), T.address_of(off_lm[0]),
                T.address_of(W_mw[0, 0]), T.address_of(exc_mw[0]), T.address_of(off_mw[0]),
                T.address_of(cand_idx[0, 0]),
                T.address_of(exact_score[0, 0]),
                T.address_of(idx_map[0]), idx_stride,
                T.address_of(sample_pos[0]), pos_stride,
                T.address_of(temperature[0]),
                T.address_of(seeds[0]),
                vocab_start,
                row, k, tx,
            )

    return vocab_drafter_rescore_cand


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def drafter_dual_exact_pick_top2_kernel(topk: int = 16):
    """Pick exact top-1 / top-2 candidate per row into ``pairs``."""
    assert topk == 16
    M = T.dynamic("M")
    pair_width = T.dynamic("pair_width")
    pair_stride = T.dynamic("pair_stride", "int64")

    @T.prim_func
    def vocab_drafter_pick_top2(
        cand_idx: T.Tensor((M, topk), T.int32),
        exact_score: T.Tensor((M, topk), T.float32),
        pairs: T.StridedTensor((M, pair_width), (pair_stride, 1), T.float32),
        vocab_start: T.int32,
        write_top2: T.int32,
    ):
        with T.Kernel(M, threads=32) as row:
            pdl.chain()
            T.import_source(_DRAFTER_DUAL_EXACT_RESCORE_HEADER)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_drafter_pick_top2<{topk}>",
                T.address_of(cand_idx[0, 0]),
                T.address_of(exact_score[0, 0]),
                T.address_of(pairs[0, 0]),
                row, vocab_start, pair_stride, write_top2, tx,
            )

    return vocab_drafter_pick_top2


def _drafter_rescore_buffers(
    markov_w2: nn.Module,
    rows: int,
    device: torch.device,
    topk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe high-water scratch buffers for split top-16 exact rescore."""
    bufs = getattr(markov_w2, "_drafter_rescore_scratch", None)
    if bufs is None or bufs[0].device != device or bufs[0].shape[0] < rows:
        cap = max(rows, 256)
        bufs = (
            torch.empty((cap, topk), dtype=torch.int32, device=device),
            torch.empty((cap, topk), dtype=torch.float32, device=device),
        )
        markov_w2._drafter_rescore_scratch = bufs
    retain_cuda_graph_capture_resource(bufs)
    return bufs[0][:rows], bufs[1][:rows]


def _nonempty_exc_entries(layer: nn.Module) -> torch.Tensor:
    entries = layer.weight_exception_entries
    if entries.numel() > 0:
        return entries
    dummy = getattr(layer, "_tilelang_empty_exc_i32", None)
    if dummy is None or dummy.device != layer.weight.device:
        dummy = torch.zeros(1, dtype=torch.int32, device=layer.weight.device)
        layer._tilelang_empty_exc_i32 = dummy
    return dummy


def prepare_drafter_accelerated_heads(
    lm_head: nn.Module,
    markov_w2: nn.Module,
) -> bool:
    """Prepare drafter-only MXFP4 ``lm_head`` + MXFP8 ``markov_w2`` screening
    weights and pure-TileLang Dual-Exact Top-16 rescore kernels.

    Target ``lm_head`` weights and kernels are never mutated; all drafter-only
    quantized weights and compiled kernels are stored on ``markov_w2``.
    """
    if hasattr(markov_w2, "tilelang_drafter_mxfp4_lm"):
        return True
    lm_dtype = getattr(lm_head, "tilelang_vocab_dtype", torch.bfloat16)
    mw_dtype = getattr(markov_w2, "tilelang_vocab_dtype", torch.bfloat16)
    if not (
        hasattr(lm_head, "packed_bf16_exponent_base")
        and hasattr(markov_w2, "packed_bf16_exponent_base")
        and lm_head.weight.is_cuda
        and markov_w2.weight.is_cuda
        and lm_dtype == mw_dtype
        and lm_dtype in (torch.bfloat16, torch.float32)
    ):
        return False
    n = int(lm_head.weight.shape[0])
    k_lm = int(lm_head.packed_bf16_in_features)
    k_mw = int(markov_w2.packed_bf16_in_features)
    if (
        int(markov_w2.weight.shape[0]) != n
        or n < 64
        or k_lm < 256
        or k_lm % 128 != 0
        or k_mw != 256
    ):
        return False
    n_pad = ((n + 63) // 64) * 64
    num_tiles = n_pad // 64
    base_lm = int(lm_head.packed_bf16_exponent_base)
    base_mw = int(markov_w2.packed_bf16_exponent_base)

    conv_lm_call = prepare.call(packed_bf16_to_mxfp4_kernel, n, n_pad, k_lm, base_lm)
    conv_mw_call = prepare.call(packed_bf16_to_mxfp8_kernel, n, n_pad, k_mw, base_mw)
    lm_calls = {
        16: prepare.call(drafter_mxfp4_lm_head_kernel, n_pad, k_lm, block_M=16, block_N=64, block_K=128, stages=4, threads=128),
        32: prepare.call(drafter_mxfp4_lm_head_kernel, n_pad, k_lm, block_M=32, block_N=64, block_K=128, stages=4, threads=128),
        64: prepare.call(drafter_mxfp4_lm_head_kernel, n_pad, k_lm, block_M=64, block_N=64, block_K=128, stages=4, threads=128),
        128: prepare.call(drafter_mxfp4_lm_head_kernel, n_pad, k_lm, block_M=128, block_N=64, block_K=128, stages=2, threads=256),
        256: prepare.call(drafter_mxfp4_lm_head_pp256_kernel, n_pad, k_lm, block_N=64, block_K=128, threads=256),
    }
    mw_calls = {
        16: prepare.call(drafter_mxfp8_markov_partials_kernel, n_pad, k_mw, block_M=16, block_N=64, block_K=128, threads=128, tiles_per_cta=4),
        32: prepare.call(drafter_mxfp8_markov_partials_kernel, n_pad, k_mw, block_M=32, block_N=64, block_K=128, threads=128, tiles_per_cta=4),
    }
    select_call = prepare.call(drafter_dual_exact_select_top16_kernel, num_tiles, topk=16)
    rescore_cand_call = prepare.call(
        drafter_dual_exact_rescore_cand_kernel,
        n,
        k_lm,
        k_mw,
        base_lm,
        base_mw,
        topk=16,
        round_bf16=(lm_dtype == torch.bfloat16),
    )
    pick_call = prepare.call(drafter_dual_exact_pick_top2_kernel, topk=16)

    def bind() -> None:
        device = lm_head.weight.device
        conv_lm = conv_lm_call[0](*conv_lm_call[1], **conv_lm_call[2])
        conv_mw = conv_mw_call[0](*conv_mw_call[1], **conv_mw_call[2])
        from spark_ds41.worker import display_carveout

        w_lm_q = display_carveout.allocate(
            (n_pad, k_lm // 2), torch.uint8, device, optional=True, cacheable=True
        )
        if w_lm_q is None:
            w_lm_q = torch.empty((n_pad, k_lm // 2), dtype=torch.uint8, device=device)
        w_lm_sf_u8 = torch.empty(
            (n_pad, k_lm // _DRAFTER_SF_BLOCK), dtype=torch.uint8, device=device
        )
        conv_lm(
            lm_head.weight,
            _nonempty_exc_entries(lm_head),
            lm_head.weight_row_offsets,
            w_lm_q,
            w_lm_sf_u8,
        )
        w_lm_sf_t = (
            w_lm_sf_u8.view(torch.uint32)
            .view(num_tiles, 64, k_lm // 128)
            .permute(0, 2, 1)
        )
        w_lm_sf = display_carveout.allocate(
            tuple(w_lm_sf_t.shape), torch.uint32, device, optional=True, cacheable=True
        )
        if w_lm_sf is None:
            w_lm_sf = w_lm_sf_t.contiguous()
        else:
            w_lm_sf.copy_(w_lm_sf_t)
        del w_lm_sf_t, w_lm_sf_u8

        w_mw_q = display_carveout.allocate(
            (n_pad, k_mw), torch.float8_e4m3fn, device, optional=True, cacheable=True
        )
        if w_mw_q is None:
            w_mw_q = torch.empty((n_pad, k_mw), dtype=torch.float8_e4m3fn, device=device)
        w_mw_sf_u8 = torch.empty(
            (n_pad, k_mw // _DRAFTER_SF_BLOCK), dtype=torch.uint8, device=device
        )
        conv_mw(
            markov_w2.weight,
            _nonempty_exc_entries(markov_w2),
            markov_w2.weight_row_offsets,
            w_mw_q,
            w_mw_sf_u8,
        )
        w_mw_sf = (
            w_mw_sf_u8.view(torch.uint32)
            .view(num_tiles, 64, k_mw // 128)
            .permute(0, 2, 1)
            .contiguous()
        )
        del w_mw_sf_u8

        markov_w2._drafter_mxfp4_lm_weights = (w_lm_q, w_lm_sf, n, k_lm)
        markov_w2._drafter_mxfp8_mw_weights = (w_mw_q, w_mw_sf, num_tiles)
        markov_w2.tilelang_drafter_mxfp4_lm = {
            bm: fn(*a, **kw) for bm, (fn, a, kw) in lm_calls.items()
        }
        markov_w2.tilelang_drafter_mxfp8_mw = {
            bm: fn(*a, **kw) for bm, (fn, a, kw) in mw_calls.items()
        }
        markov_w2.tilelang_drafter_select_top16 = select_call[0](
            *select_call[1], **select_call[2]
        )
        markov_w2.tilelang_drafter_rescore_cand = rescore_cand_call[0](
            *rescore_cand_call[1], **rescore_cand_call[2]
        )
        markov_w2.tilelang_drafter_pick_top2 = pick_call[0](
            *pick_call[1], **pick_call[2]
        )
        _drafter_rescore_buffers(markov_w2, 1, device)

    lm_head._tilelang_drafter_accel_declared = True
    markov_w2._tilelang_drafter_accel_declared = True
    all_calls = (
        [conv_lm_call, conv_mw_call, select_call, rescore_cand_call, pick_call]
        + list(lm_calls.values())
        + list(mw_calls.values())
    )
    prepare.declare(lambda: all_calls, bind=bind)
    return True


def drafter_mxfp4_project_base(
    markov_w2: nn.Module,
    x_normed: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drafter-only approximate base logits via TMA MXFP4 ``lm_head``."""
    if not x_normed.is_contiguous():
        x_normed = x_normed.contiguous()
    w_lm_q, w_lm_sf, n, k_lm = markov_w2._drafter_mxfp4_lm_weights
    rows = x_normed.shape[0]
    device = x_normed.device
    x_q = torch.empty((rows, k_lm), dtype=torch.float8_e4m3fn, device=device)
    x_sf = torch.empty((rows, k_lm // 128), dtype=torch.uint32, device=device)
    pdl.per_token_cast(
        x_normed, "e4m3", _DRAFTER_SF_BLOCK, round_sf=True, use_packed_ue8m0=True,
        out=(x_q, x_sf),
    )
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
    bm = 16 if rows <= 16 else (32 if rows <= 32 else (64 if rows <= 64 else (128 if rows <= 128 else 256)))
    markov_w2.tilelang_drafter_mxfp4_lm[bm](x_q, x_sf, w_lm_q, w_lm_sf, out)
    return out


def drafter_mxfp8_markov_rescore_greedy_pairs(
    lm_head: nn.Module,
    markov_w2: nn.Module,
    markov_embed: torch.Tensor,
    x_step: torch.Tensor,
    approx_base_step: torch.Tensor,
    *,
    vocab: int,
    vocab_start: int,
    out: torch.Tensor | None = None,
    top2: bool = False,
    reverse: bool = False,
    idx_map: torch.Tensor | None = None,
    sample_pos: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drafter-only MXFP8 Markov screening + Dual-Exact Top-16 packed-BF16
    rescore into ``pairs`` ``(top1_val, global_top1_idx[, top2_val, global_top2_idx])``.

    When ``idx_map`` / ``sample_pos`` / ``temperature`` / ``seeds`` are passed,
    nonzero-temperature requests add keyed Gumbel-Max noise matching target
    verification (greedy ``temp == 0`` stays bit-exact).
    """
    if not markov_embed.is_contiguous():
        markov_embed = markov_embed.contiguous()
    if x_step.stride(-1) != 1:
        x_step = x_step.contiguous()
    if approx_base_step.stride(-1) != 1:
        approx_base_step = approx_base_step.contiguous()
    w_mw_q, w_mw_sf, num_tiles = markov_w2._drafter_mxfp8_mw_weights
    rows = markov_embed.shape[0]
    if (
        idx_map is None
        or sample_pos is None
        or temperature is None
        or seeds is None
    ):
        idx_map, sample_pos, temperature, seeds = _drafter_default_gumbel_inputs(
            markov_w2, rows, markov_embed.device
        )
    pair_width = 4 if top2 else 2
    partial_vals, partial_idxs, pairs = _vocab_greedy_buffers(
        markov_w2,
        rows,
        num_tiles,
        pair_width,
        markov_embed.device,
        out=out,
    )
    bm_mw = 16 if rows <= 16 else 32
    markov_w2.tilelang_drafter_mxfp8_mw[bm_mw](
        markov_embed,
        w_mw_q,
        w_mw_sf,
        approx_base_step,
        partial_vals,
        partial_idxs,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        int(vocab),
        int(vocab_start),
        1 if reverse else 0,
    )
    cand_idx, exact_score = _drafter_rescore_buffers(
        markov_w2, rows, markov_embed.device
    )
    markov_w2.tilelang_drafter_select_top16(
        partial_vals,
        partial_idxs,
        cand_idx,
    )
    markov_w2.tilelang_drafter_rescore_cand(
        x_step,
        markov_embed,
        lm_head.weight,
        _nonempty_exc_entries(lm_head),
        lm_head.weight_row_offsets,
        markov_w2.weight,
        _nonempty_exc_entries(markov_w2),
        markov_w2.weight_row_offsets,
        cand_idx,
        exact_score,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        int(vocab_start),
    )
    markov_w2.tilelang_drafter_pick_top2(
        cand_idx,
        exact_score,
        pairs,
        int(vocab_start),
        1 if top2 else 0,
    )
    return pairs


# --- One Spark: the screening copy as two halves of 4 bits ---
#
# One rank that holds the whole head knows the best score of every row, so the first pass can
# read 4 bits a weight: ``hi`` of every vocabulary row, with the norm of what it leaves over as
# the bound. ``lo`` codes that rest in 4 more bits and is read only for the columns that can
# still win; what is left after both is read at full precision, as with the 8-bit copy. A code n
# stands for (2n - 15) / 32 of its row's scale, which BF16 holds exactly. Byte c of a
# 128-column group's 64 bytes carries column c in its low nibble and column c + 64 in its high.

_HALVES_HEADER = r"""
__device__ __forceinline__ void vllm_vocab_decode_q4_vec32(
    const void* __restrict__ codes_ptr,
    void* __restrict__ out_a_ptr,
    void* __restrict__ out_b_ptr) {
  const uint4 codes4 = *reinterpret_cast<const uint4*>(codes_ptr);
  const unsigned int* codes = reinterpret_cast<const unsigned int*>(&codes4);
  __nv_bfloat162* oa = reinterpret_cast<__nv_bfloat162*>(out_a_ptr);
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(out_b_ptr);
  // 0x3F80 | (n << 3) is 1 + n / 16; subtracting 1.46875 leaves (2n - 15) / 32 exactly.
  const unsigned int offset = 0x3FBC3FBCu;
  const __nv_bfloat162 off = *reinterpret_cast<const __nv_bfloat162*>(&offset);
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const unsigned int lo = codes[w] & 0x0F0F0F0Fu;
    const unsigned int hi = (codes[w] >> 4) & 0x0F0F0F0Fu;
    const unsigned int a01 = (__byte_perm(lo, 0u, 0x4140u) << 3) | 0x3F803F80u;
    const unsigned int a23 = (__byte_perm(lo, 0u, 0x4342u) << 3) | 0x3F803F80u;
    const unsigned int b01 = (__byte_perm(hi, 0u, 0x4140u) << 3) | 0x3F803F80u;
    const unsigned int b23 = (__byte_perm(hi, 0u, 0x4342u) << 3) | 0x3F803F80u;
    oa[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a01), off);
    oa[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a23), off);
    ob[2 * w + 0] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&b01), off);
    ob[2 * w + 1] = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&b23), off);
  }
}

// The second pass's tile: tightens the first pass's bounds of BN surviving columns and
// appends those that some row can still pick to next_cols.
template <int BM, int BN, int THREADS>
__device__ __forceinline__ void vllm_vocab_lower_half_epilogue(
    const float* __restrict__ c_frag,
    const float* __restrict__ scale_lo,
    const float* __restrict__ drop,
    const float* __restrict__ x_norm,
    const float* __restrict__ row_temp,
    const float* __restrict__ row_thresh,
    const float* __restrict__ u_buf,
    const int* __restrict__ cols_shared,
    int* __restrict__ s_mask,
    int* __restrict__ next_cols,
    int* __restrict__ next_count,
    int by, int bx, int M, int N, int num_active, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int base_j = warp_n * (MMA_N * 8) + (lane & 3) * 2;
  if (tx == 0) { s_mask[0] = 0; s_mask[1] = 0; }
  __syncthreads();
  unsigned int mask = 0u;
  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int row = by * BM + warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      if (row >= M) continue;
      const float xn = x_norm[row];
      const float cut = row_thresh[row];
      const float temp = row_temp[row];
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int idx = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = base_j + n_tile * 8 + h;
          if (bx * BN + j >= num_active) continue;
          const int col = cols_shared[j];
          const float u1 = u_buf[(size_t)row * N + col];
          if (u1 < cut) continue;
          float less = c_frag[idx + h] * scale_lo[col] - xn * drop[col];
          if (temp > 0.0f) less /= temp;
          const float u2 = u1 + less + 4.8e-7f * (fabsf(u1) + fabsf(less)) + 1e-7f;
          if (!(u2 < cut)) mask |= 1u << j;
        }
      }
    }
  }
  mask = __reduce_or_sync(0xffffffffu, mask);
  if (lane == 0 && mask != 0u) atomicOr(&s_mask[0], (int)mask);
  __syncthreads();
  const unsigned int alive = (unsigned int)s_mask[0];
  if (alive != 0u) {
    if (tx == 0) s_mask[1] = atomicAdd(next_count, __popc(alive));
    __syncthreads();
    if (tx < BN && ((alive >> tx) & 1u)) {
      next_cols[s_mask[1] + __popc(alive & ((1u << tx) - 1u))] = cols_shared[tx];
    }
  }
  __syncthreads();
}
#define vllm_vocab_lower_half_epilogue_clocal(BM, BN, THREADS, slo, drop, xnorm, rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx) \
  vllm_vocab_lower_half_epilogue<BM, BN, THREADS>(C_local, slo, drop, xnorm, rtemp, rthresh, ubuf, cols_sh, s_mask, ncols, ncnt, by, bx, M, N, num_active, tx)
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def first_half_partials(
    N: int, K: int, block_M: int = 16, block_N: int = 32, num_stages: int = 4, threads: int = 128, step_groups: int = 2,
    act_stages: int | None = None, coupled: bool = False,
):
    """``screen_vocab_greedy_partials`` (``coupled``: ``screen_vocab_coupled_partials``) for FP32 heads on the upper halves."""
    STEP, HSTEP = GROUP * step_groups, HALF * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    source = (_coupled_full_header() if coupled else _GREEDY_HEADER) + _HALVES_HEADER
    if block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS:
        source += _EVICT_FIRST_16B_HEADER

    @T.prim_func
    def vocab_first_half_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_hi: T.Tensor((N, K // 2), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        next_count: T.Tensor((1,), T.int32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            T.import_source(source)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((block_N, HSTEP), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            if bx == 0 and by == 0 and tx == 0:
                next_count[0] = 0
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps) if num_stages <= 1
                else T.Pipelined(steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last])
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_hi[bx * block_N, s * HSTEP], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            codes[v] = q_shared[j, g * HALF + c + v]
                        T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(codes[0]),
                                      T.address_of(out_a[0]), T.address_of(out_b[0]))
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            if coupled:
                T.call_extern(
                    "handle", "vllm_vocab_coupled_screen_epilogue_clocal", block_M, block_N, threads, 0,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0]), T.address_of(x_norm[0]), T.address_of(row_temp[0]),
                    T.address_of(row_word_seed[0]), T.address_of(cut_cols[0]), T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]), T.address_of(smem_u[0]), T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]), by, bx, M, N, vocab, vocab_start, num_tiles, tx)
            else:
                T.call_extern(
                    "handle", "vllm_vocab_screen_epilogue_clocal", block_M, block_N, threads, 0,
                    T.address_of(row_scale[0]), T.address_of(row_bound[0]), T.address_of(x_norm[0]), T.address_of(cut_cols[0]),
                    T.address_of(u_buf[0, 0]), T.address_of(smem_v[0]), T.address_of(smem_i[0]), T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]), T.address_of(partial_idxs[0, 0]), T.address_of(tile_max_u[0, 0]),
                    by, bx, M, N, vocab, num_tiles, tx)

    return vocab_first_half_partials



@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def second_half_columns(N: int, K: int, block_M: int = 16, block_N: int = 8, threads: int = 32, step_groups: int = 2, grid_x: int = 384):
    """The lower halves of ``active_cols`` against every token row: the columns that some row can still pick, compacted."""
    STEP = GROUP * step_groups
    steps = K // STEP
    slices = HALF // VEC
    items = block_N * step_groups * slices
    assert block_N <= 32 and steps % 2 == 0 and items % threads == 0
    loads = items // threads
    launch_x = min(grid_x, (N + block_N - 1) // block_N)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_second_half_columns(
        A: T.Tensor((M, K), T.bfloat16),
        W_lo: T.Tensor((N, K // 2), T.uint8),
        scale_lo: T.Tensor((N,), T.float32),
        drop: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_thresh: T.Tensor((M,), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        next_cols: T.Tensor((N,), T.int32),
        next_count: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(launch_x, T.ceildiv(M, block_M), threads=threads) as (bx_grid, by):
            pdl.chain()
            T.import_source(_GREEDY_HEADER + _HALVES_HEADER)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            cols_shared = T.alloc_shared((block_N,), T.int32)
            s_mask = T.alloc_shared((2,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            now = T.alloc_local((loads, VEC), T.uint8)
            ahead = T.alloc_local((loads, VEC), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            num_active = T.alloc_var(T.int32, init=active_count[0])
            for tile_it in T.serial(T.ceildiv(T.max(T.ceildiv(num_active, block_N) - bx_grid, 0), launch_x)):
                bx = bx_grid + tile_it * launch_x
                for j_init in T.serial(T.ceildiv(block_N, threads)):
                    if j_init * threads + tx < block_N:
                        cols_shared[j_init * threads + tx] = active_cols[T.min(bx * block_N + j_init * threads + tx, num_active - 1)]
                T.clear(C_local)
                T.sync_threads()
                for i in range(loads):
                    item = i * threads + tx
                    for v in T.vectorized(VEC):
                        now[i, v] = W_lo[cols_shared[item // (step_groups * slices)], item // slices % step_groups * HALF + item % slices * VEC + v]
                for half in T.serial(steps // 2):
                    for odd in range(2):
                        s = half * 2 + odd
                        src, dst = (now, ahead) if odd == 0 else (ahead, now)
                        T.copy(A[by * block_M, s * STEP], A_shared)
                        if s + 1 < steps:
                            for i in range(loads):
                                item = i * threads + tx
                                for v in T.vectorized(VEC):
                                    dst[i, v] = W_lo[cols_shared[item // (step_groups * slices)],
                                                     (s + 1) * (STEP // 2) + item // slices % step_groups * HALF + item % slices * VEC + v]
                        for i in range(loads):
                            item = i * threads + tx
                            j = item // (step_groups * slices)
                            at = item // slices % step_groups * GROUP + item % slices * VEC
                            T.call_extern("handle", "vllm_vocab_decode_q4_vec32", T.address_of(src[i, 0]),
                                          T.address_of(out_a[0]), T.address_of(out_b[0]))
                            for v in T.vectorized(VEC):
                                B_shared[j, at + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j, at + HALF + v] = out_b[v]
                        T.sync_threads()
                        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                        T.sync_threads()
                T.call_extern(
                    "handle", "vllm_vocab_lower_half_epilogue_clocal", block_M, block_N, threads,
                    T.address_of(scale_lo[0]), T.address_of(drop[0]), T.address_of(x_norm[0]), T.address_of(row_temp[0]),
                    T.address_of(row_thresh[0]), T.address_of(u_buf[0, 0]), T.address_of(cols_shared[0]), T.address_of(s_mask[0]),
                    T.address_of(next_cols[0]), T.address_of(next_count[0]), by, bx, M, N, num_active, tx)

    return vocab_second_half_columns


# --- CERT=2: Certified Cauchy-Schwarz W_q screening for Coupled Gumbel-Max ---


_COUPLED_SCREEN_HEADER = r"""
constexpr float kVllmCertFltEps = 1.1920928955078125e-7f;

template <int THREADS, int K, typename IdxT>
__device__ __forceinline__ void vllm_vocab_coupled_x_norm(
    const void* __restrict__ A_ptr,
    const IdxT* __restrict__ idx_mapping,
    const float* __restrict__ temperature,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    float* __restrict__ x_norm,
    float* __restrict__ row_temp,
    unsigned int* __restrict__ row_word_seed,
    int* __restrict__ active_count,
    int* __restrict__ default_cut_cols,
    int row, int tx, float* __restrict__ smem) {
  if (row == 0 && tx == 0) {
    active_count[0] = 0;
  }
  if (tx == 0) {
    default_cut_cols[row] = -1;
    const int slot = static_cast<int>(idx_mapping[row]);
    const float temp = (slot >= 0) ? temperature[slot] : 0.0f;
    const long long seed = (slot >= 0) ? (long long)seeds[slot] : 0LL;
    row_temp[row] = temp;
    row_word_seed[row] = vllm_randint64(seed, (long long)pos[row]);
  }
  float sum_sq = 0.0f;
  const __nv_bfloat162* A2 = reinterpret_cast<const __nv_bfloat162*>(
      reinterpret_cast<const __nv_bfloat16*>(A_ptr) + (size_t)row * K);
  for (int k2 = tx; k2 < K / 2; k2 += THREADS) {
    const float2 f2 = __bfloat1622float2(A2[k2]);
    sum_sq = fmaf(f2.x, f2.x, sum_sq);
    sum_sq = fmaf(f2.y, f2.y, sum_sq);
  }
  const int lane = tx & 31;
  const int warp_id = tx >> 5;
  constexpr int WARPS = THREADS >> 5;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
  }
  if (lane == 0) smem[warp_id] = sum_sq;
  __syncthreads();
  if (warp_id == 0) {
    sum_sq = (lane < WARPS) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    if (lane == 0) {
      x_norm[row] = sqrtf(sum_sq) * 1.0001f + 1e-12f;
    }
  }
}

template <int OUT_BF16>
__device__ __forceinline__ float vllm_vocab_coupled_upper_bound(
    float v0,
    float rb0,
    float xn,
    float temp,
    unsigned int word_seed,
    int gcol,
    float& v_est) {
  if (temp > 0.0f) {
    const unsigned int word = vllm_randint32(word_seed, gcol);
    const float noise = vllm_gumbel_noise(word);
    if (!(rb0 < CUDART_INF_F) || v0 != v0 || xn != xn || noise != noise) {
      v_est = -CUDART_INF_F;
      return CUDART_INF_F;
    }
    float hi_raw = v0 + xn * rb0;
    if constexpr (OUT_BF16 != 0) {
      hi_raw = __bfloat162float(__float2bfloat16_rn(hi_raw))
               + fabsf(hi_raw) * (1.0f / 256.0f) + 1e-5f;
    }
    const float hi_div = vllm_div_full(hi_raw, temp);
    const float eps_div =
        fmaxf(1e-5f, 4.0f * kVllmCertFltEps * fmaxf(fabsf(hi_raw), fabsf(hi_div)));
    const float u = hi_div + noise + eps_div + 4.0f * kVllmCertFltEps * fabsf(noise);
    v_est = vllm_gumbel_score(vllm_div_full(v0, temp), word);
    return (u != u) ? CUDART_INF_F : u;
  } else {
    if (!(rb0 < CUDART_INF_F) || v0 != v0 || xn != xn) {
      v_est = -CUDART_INF_F;
      return CUDART_INF_F;
    }
    float u = v0 + xn * rb0;
    if constexpr (OUT_BF16 != 0) {
      u = __bfloat162float(__float2bfloat16_rn(u));
    }
    v_est = v0;
    return (u != u) ? CUDART_INF_F : u;
  }
}

template <int BM, int BN, int THREADS, int OUT_BF16>
__device__ __forceinline__ void vllm_vocab_coupled_screen_tile_epilogue(
    const float* __restrict__ c_frag,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_bound,
    const float* __restrict__ x_norm,
    const float* __restrict__ row_temp,
    const unsigned int* __restrict__ row_word_seed,
    const int* __restrict__ cut_cols,
    float* __restrict__ u_buf,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ smem_u,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    float* __restrict__ tile_max_u,
    int by, int bx, int M, int N, int vocab, int vocab_start, int num_tiles, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int base_col = bx * BN + warp_n * (MMA_N * 8) + lane_col;

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      const int row = by * BM + r;
      const float xn = (row < M) ? x_norm[row] : 0.0f;
      const float temp = (row < M) ? row_temp[row] : 0.0f;
      const unsigned int wseed = (row < M) ? row_word_seed[row] : 0u;
      const int cut_col = (row < M) ? cut_cols[row] : -1;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      float max_u = -CUDART_INF_F;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int col0 = base_col + n_tile * 8;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (row < M && col0 < vocab) {
          float u0 = -CUDART_INF_F;
          if (col0 != cut_col) {
            const float v0 = c_frag[idx0] * row_scale[col0];
            const float rb0 = row_bound[col0];
            float v_est0 = -CUDART_INF_F;
            u0 = vllm_vocab_coupled_upper_bound<OUT_BF16>(
                v0, rb0, xn, temp, wseed, vocab_start + col0, v_est0);
            if (rb0 < CUDART_INF_F && vllm_vocab_first_argmax_keep(v_est0, col0, best_v, best_i)) {
              best_v = v_est0;
              best_i = col0;
            }
          }
          u_buf[(size_t)row * N + col0] = u0;
          if (!(u0 < max_u)) max_u = u0;
        }
        const int col1 = col0 + 1;
        if (row < M && col1 < vocab) {
          float u1 = -CUDART_INF_F;
          if (col1 != cut_col) {
            const float v1 = c_frag[idx0 + 1] * row_scale[col1];
            const float rb1 = row_bound[col1];
            float v_est1 = -CUDART_INF_F;
            u1 = vllm_vocab_coupled_upper_bound<OUT_BF16>(
                v1, rb1, xn, temp, wseed, vocab_start + col1, v_est1);
            if (rb1 < CUDART_INF_F && vllm_vocab_first_argmax_keep(v_est1, col1, best_v, best_i)) {
              best_v = v_est1;
              best_i = col1;
            }
          }
          u_buf[(size_t)row * N + col1] = u1;
          if (!(u1 < max_u)) max_u = u1;
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        const float ou = __shfl_xor_sync(0xffffffffu, max_u, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
        if (!(ou < max_u)) max_u = ou;
      }
      if (WARPS_N == 1) {
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
          tile_max_u[slot] = max_u;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
          smem_u[r * WARPS_N + warp_n] = max_u;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        float max_u = smem_u[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          const float u = smem_u[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
          if (!(u < max_u)) max_u = u;
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
        tile_max_u[slot] = max_u;
      }
    }
  }
}
#define vllm_vocab_coupled_screen_epilogue_clocal(BM, BN, THREADS, OUT_BF16, rscale, rbound, xnorm, rtemp, rwseed, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, vstart, num_tiles, tx) \
  vllm_vocab_coupled_screen_tile_epilogue<BM, BN, THREADS, OUT_BF16>(C_local, rscale, rbound, xnorm, rtemp, rwseed, cutcols, ubuf, smem_v, smem_i, smem_u, pvals, pidxs, tmaxu, by, bx, M, N, vocab, vstart, num_tiles, tx)

template <int THREADS, int K, int BASE_MINUS_ONE, int OUT_BF16>
__device__ __forceinline__ void vllm_vocab_coupled_row_thresholds(
    const void* __restrict__ A_ptr,
    const unsigned char* __restrict__ W,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    const float* __restrict__ x_norm,
    const float* __restrict__ row_mma_tol,
    const float* __restrict__ row_temp,
    const unsigned int* __restrict__ row_word_seed,
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    float* __restrict__ local_top_lo,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    int* __restrict__ smem_chosen,
    int m, int vocab, int vocab_start, int num_tiles, int E, int top_k, int lo_width, int tx) {
  constexpr int WARPS = THREADS >> 5;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  for (int j = tx; j < lo_width; j += THREADS) {
    local_top_lo[(size_t)m * lo_width + j] = -CUDART_INF_F;
  }
  __syncthreads();
  if (top_k > 16) {
    return;
  }
  const int n_sel = (top_k < 1) ? 1 : top_k;
  const int base = m * num_tiles;
  constexpr int ROW_BYTES = K + K / 2;
  constexpr int GROUPS = K / 128;
  constexpr int TOTAL_SLICES = GROUPS * 4;
  const __nv_bfloat16* a_row = reinterpret_cast<const __nv_bfloat16*>(A_ptr) + (size_t)m * K;
  const float temp = row_temp[m];
  const unsigned int wseed = row_word_seed[m];

  for (int k_idx = 0; k_idx < n_sel; ++k_idx) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    for (int t = tx; t < num_tiles; t += THREADS) {
      const int idx = partial_idxs[base + t];
      bool already = false;
      for (int q = 0; q < k_idx; ++q) {
        if (idx == smem_chosen[q]) {
          already = true;
          break;
        }
      }
      if (!already) {
        const float v = partial_vals[base + t];
        if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
          best_v = v;
          best_i = idx;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_chosen[k_idx] = best_i;
      }
    }
    __syncthreads();
    const int v_hat = smem_chosen[k_idx];
    if (v_hat < 0 || v_hat >= vocab) {
      break;
    }
    const unsigned char* w_row = W + (size_t)v_hat * ROW_BYTES;
    float dot = 0.0f;
    for (int s_idx = tx; s_idx < TOTAL_SLICES; s_idx += THREADS) {
      const int g = s_idx >> 2;
      const int c = (s_idx & 3) * 16;
      alignas(16) __nv_bfloat16 out_a[16];
      alignas(16) __nv_bfloat16 out_b[16];
      vllm_vocab_decode_vec16<BASE_MINUS_ONE>(
          w_row + g * 128 + c,
          w_row + g * 128 + 64 + c,
          w_row + K + g * 64 + c,
          out_a,
          out_b);
      const __nv_bfloat162* a_va = reinterpret_cast<const __nv_bfloat162*>(a_row + g * 128 + c);
      const __nv_bfloat162* a_vb = reinterpret_cast<const __nv_bfloat162*>(a_row + g * 128 + 64 + c);
      const __nv_bfloat162* w_va = reinterpret_cast<const __nv_bfloat162*>(out_a);
      const __nv_bfloat162* w_vb = reinterpret_cast<const __nv_bfloat162*>(out_b);
      #pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float2 af_a = __bfloat1622float2(a_va[v]);
        const float2 wf_a = __bfloat1622float2(w_va[v]);
        dot = fmaf(af_a.x, wf_a.x, dot);
        dot = fmaf(af_a.y, wf_a.y, dot);
        const float2 af_b = __bfloat1622float2(a_vb[v]);
        const float2 wf_b = __bfloat1622float2(w_vb[v]);
        dot = fmaf(af_b.x, wf_b.x, dot);
        dot = fmaf(af_b.y, wf_b.y, dot);
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    }
    if (lane == 0) {
      smem_v[warp_id] = dot;
    }
    __syncthreads();
    if (warp_id == 0) {
      dot = (lane < WARPS) ? smem_v[lane] : 0.0f;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
      }
      if (lane == 0) {
        if (E > 0) {
          const int start = row_offsets[v_hat];
          const int end = row_offsets[v_hat + 1];
          for (int index = start; index < end; ++index) {
            const int entry = exception_entries[index];
            const unsigned short bits = (unsigned short)(entry & 0xFFFF);
            const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
            const int exc_col = entry >> 16;
            dot += val * __bfloat162float(a_row[exc_col]);
          }
        }
        const float tol = x_norm[m] * row_mma_tol[v_hat];
        float lo_raw = dot - tol;
        if constexpr (OUT_BF16 != 0) {
          lo_raw = lo_raw - fabsf(lo_raw) * (1.0f / 128.0f) - 1e-5f;
        }
        float lo_val;
        if (temp > 0.0f) {
          const unsigned int word = vllm_randint32(wseed, vocab_start + v_hat);
          const float noise = vllm_gumbel_noise(word);
          const float lo_div = vllm_div_full(lo_raw, temp);
          const float eps_div =
              fmaxf(1e-5f, 4.0f * kVllmCertFltEps * fmaxf(fabsf(lo_raw), fabsf(lo_div)));
          lo_val = lo_div + noise - eps_div - 4.0f * kVllmCertFltEps * fabsf(noise);
        } else {
          lo_val = lo_raw;
        }
        if (lo_val != lo_val) {
          lo_val = -CUDART_INF_F;
        }
        local_top_lo[(size_t)m * lo_width + k_idx] = lo_val;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void vllm_vocab_global_topk_threshold(
    const float* __restrict__ gathered_lo,
    float* __restrict__ row_thresh,
    int m, int total_cols, int top_k, int tx) {
  if (tx != 0) return;
  if (top_k < 1 || top_k > 16) {
    row_thresh[m] = -CUDART_INF_F;
    return;
  }
  float top[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) top[i] = -CUDART_INF_F;
  const float* row_ptr = gathered_lo + (size_t)m * total_cols;
  for (int c = 0; c < total_cols; ++c) {
    const float v = row_ptr[c];
    if (v != v) continue;
    if (v > top[top_k - 1]) {
      int pos = top_k - 1;
      while (pos > 0 && v > top[pos - 1]) {
        top[pos] = top[pos - 1];
        --pos;
      }
      top[pos] = v;
    }
  }
  row_thresh[m] = top[top_k - 1];
}

template <int BM, int BN, int THREADS, int K, int OUT_BF16>
__device__ __forceinline__ void vllm_vocab_coupled_refine_tile_argmax(
    const float* __restrict__ c_frag,
    const void* __restrict__ A_ptr,
    const int* __restrict__ exception_entries,
    const int* __restrict__ row_offsets,
    const int* __restrict__ cols_shared,
    const int* __restrict__ cut_cols,
    const float* __restrict__ row_temp,
    const unsigned int* __restrict__ row_word_seed,
    float* __restrict__ smem_v,
    int* __restrict__ smem_i,
    float* __restrict__ refined_vals,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int by, int bx, int M, int N, int vocab_start, int num_active, int num_tiles, int E, int tx) {
  constexpr int WARPS = THREADS >> 5;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = WARPS / WARPS_M;
  constexpr int MMA_M = BM / (WARPS_M * 16);
  constexpr int MMA_N = BN / (WARPS_N * 8);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int warp_m = (BM == 16) ? 0 : (warp_id & 1);
  const int warp_n = (BM == 16) ? warp_id : (warp_id >> 1);
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) * 2;
  const int local_base_col = warp_n * (MMA_N * 8) + lane_col;
  const __nv_bfloat16* A_bf16 = reinterpret_cast<const __nv_bfloat16*>(A_ptr);

  #pragma unroll
  for (int m_tile = 0; m_tile < MMA_M; ++m_tile) {
    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
      const int r = warp_m * (MMA_M * 16) + m_tile * 16 + r_half * 8 + lane_row;
      const int row = by * BM + r;
      const int cut_col = (row < M) ? cut_cols[row] : -1;
      const float temp = (row < M) ? row_temp[row] : 0.0f;
      const unsigned int wseed = (row < M) ? row_word_seed[row] : 0u;
      const int token = (row < M) ? row : (M - 1);
      const __nv_bfloat16* a_row = A_bf16 + (size_t)token * K;
      float best_v = -CUDART_INF_F;
      int best_i = 2147483647;
      #pragma unroll
      for (int n_tile = 0; n_tile < MMA_N; ++n_tile) {
        const int j0 = local_base_col + n_tile * 8;
        const int slot0 = bx * BN + j0;
        const int idx0 = ((m_tile * MMA_N + n_tile) * 2 + r_half) * 2;
        if (row < M && slot0 < num_active) {
          const int col0 = cols_shared[j0];
          float v0;
          if (col0 == cut_col) {
            v0 = -CUDART_INF_F;
          } else {
            v0 = c_frag[idx0];
            if (E > 0) {
              const int start = row_offsets[col0];
              const int end = row_offsets[col0 + 1];
              for (int index = start; index < end; ++index) {
                const int entry = exception_entries[index];
                const unsigned short bits = (unsigned short)(entry & 0xFFFF);
                const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                const int exc_col = entry >> 16;
                v0 += val * __bfloat162float(a_row[exc_col]);
              }
            }
            if constexpr (OUT_BF16 != 0) {
              v0 = __bfloat162float(__float2bfloat16_rn(v0));
            }
            if (temp > 0.0f) {
              const unsigned int word = vllm_randint32(wseed, vocab_start + col0);
              v0 = vllm_gumbel_score(vllm_div_full(v0, temp), word);
            }
          }
          refined_vals[(size_t)row * N + slot0] = v0;
          if (vllm_vocab_first_argmax_keep(v0, col0, best_v, best_i)) {
            best_v = v0;
            best_i = col0;
          }
        }
        const int j1 = j0 + 1;
        const int slot1 = slot0 + 1;
        if (row < M && slot1 < num_active) {
          const int col1 = cols_shared[j1];
          float v1;
          if (col1 == cut_col) {
            v1 = -CUDART_INF_F;
          } else {
            v1 = c_frag[idx0 + 1];
            if (E > 0) {
              const int start = row_offsets[col1];
              const int end = row_offsets[col1 + 1];
              for (int index = start; index < end; ++index) {
                const int entry = exception_entries[index];
                const unsigned short bits = (unsigned short)(entry & 0xFFFF);
                const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                const int exc_col = entry >> 16;
                v1 += val * __bfloat162float(a_row[exc_col]);
              }
            }
            if constexpr (OUT_BF16 != 0) {
              v1 = __bfloat162float(__float2bfloat16_rn(v1));
            }
            if (temp > 0.0f) {
              const unsigned int word = vllm_randint32(wseed, vocab_start + col1);
              v1 = vllm_gumbel_score(vllm_div_full(v1, temp), word);
            }
          }
          refined_vals[(size_t)row * N + slot1] = v1;
          if (vllm_vocab_first_argmax_keep(v1, col1, best_v, best_i)) {
            best_v = v1;
            best_i = col1;
          }
        }
      }
      #pragma unroll
      for (int offset = 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (WARPS_N == 1) {
        if ((lane & 3) == 0 && row < M) {
          const int slot = row * num_tiles + bx;
          partial_vals[slot] = best_v;
          partial_idxs[slot] = best_i;
        }
      } else {
        if ((lane & 3) == 0) {
          smem_v[r * WARPS_N + warp_n] = best_v;
          smem_i[r * WARPS_N + warp_n] = best_i;
        }
      }
    }
  }
  if (WARPS_N > 1) {
    __syncthreads();
    for (int r = tx; r < BM; r += THREADS) {
      const int row = by * BM + r;
      if (row < M) {
        float best_v = smem_v[r * WARPS_N];
        int best_i = smem_i[r * WARPS_N];
        #pragma unroll
        for (int wn = 1; wn < WARPS_N; ++wn) {
          const float v = smem_v[r * WARPS_N + wn];
          const int i = smem_i[r * WARPS_N + wn];
          if (vllm_vocab_first_argmax_keep(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
          }
        }
        const int slot = row * num_tiles + bx;
        partial_vals[slot] = best_v;
        partial_idxs[slot] = best_i;
      }
    }
  }
}
#define vllm_vocab_coupled_refine_tile_argmax_clocal(BM, BN, THREADS, K, OUT_BF16, A_ptr, exc_entries, row_offs, cols_sh, cutcols, rtemp, rwseed, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, vstart, num_active, num_tiles, E, tx) \
  vllm_vocab_coupled_refine_tile_argmax<BM, BN, THREADS, K, OUT_BF16>(C_local, A_ptr, exc_entries, row_offs, cols_sh, cutcols, rtemp, rwseed, smem_v, smem_i, rvals, pvals, pidxs, by, bx, M, N, vstart, num_active, num_tiles, E, tx)

template <int THREADS, int PAIR_WIDTH>
__device__ __forceinline__ void vllm_vocab_finish_active_coupled_argmax(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    const float* __restrict__ refined_vals,
    const int* __restrict__ active_cols,
    const int* __restrict__ active_count,
    int block_N, int N, int top_k,
    float* __restrict__ pairs,
    float* __restrict__ row_topk,
    int row, int num_tiles, int vocab_start, int tx,
    float* __restrict__ smem_v, int* __restrict__ smem_i, int* __restrict__ smem_chosen) {
  constexpr int WARPS = THREADS >> 5;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int cnt = active_count[0];
  const float masked_idx = (float)(1 << 30);

  if (cnt <= 0) {
    if (tx == 0) {
      pairs[row * PAIR_WIDTH + 0] = -CUDART_INF_F;
      pairs[row * PAIR_WIDTH + 1] = masked_idx;
      if constexpr (PAIR_WIDTH >= 4) {
        pairs[row * PAIR_WIDTH + 2] = -CUDART_INF_F;
        pairs[row * PAIR_WIDTH + 3] = masked_idx;
      }
      if (top_k > 1) {
        const size_t topk_base = (size_t)row * (2 * top_k);
        for (int r = 0; r < top_k; ++r) {
          row_topk[topk_base + r] = -CUDART_INF_F;
          row_topk[topk_base + top_k + r] = masked_idx;
        }
      }
    }
    return;
  }

  if (top_k <= 1) {
    int active_tiles = (cnt + block_N - 1) / block_N;
    if (active_tiles > num_tiles) active_tiles = num_tiles;
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    const int base = row * num_tiles;
    for (int t = tx; t < active_tiles; t += THREADS) {
      const float v = partial_vals[base + t];
      const int idx = partial_idxs[base + t];
      if (vllm_vocab_first_argmax_keep(v, idx, best_v, best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        pairs[row * PAIR_WIDTH + 0] = best_v;
        pairs[row * PAIR_WIDTH + 1] =
            (best_i < 2147483647) ? (float)((long long)best_i + (long long)vocab_start) : masked_idx;
        if constexpr (PAIR_WIDTH >= 4) {
          pairs[row * PAIR_WIDTH + 2] = -CUDART_INF_F;
          pairs[row * PAIR_WIDTH + 3] = masked_idx;
        }
      }
    }
    return;
  }

  const int k_sel = (top_k > 16) ? 16 : top_k;
  const size_t val_base = (size_t)row * N;
  const size_t topk_base = (size_t)row * (2 * top_k);
  for (int r = 0; r < k_sel; ++r) {
    float best_v = -CUDART_INF_F;
    int best_i = 2147483647;
    for (int s = tx; s < cnt; s += THREADS) {
      const int col = active_cols[s];
      bool already = false;
      for (int q = 0; q < r; ++q) {
        if (col == smem_chosen[q]) {
          already = true;
          break;
        }
      }
      if (!already) {
        const float v = refined_vals[val_base + s];
        if (vllm_vocab_first_argmax_keep(v, col, best_v, best_i)) {
          best_v = v;
          best_i = col;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
      if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      smem_v[warp_id] = best_v;
      smem_i[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
      best_v = (lane < WARPS) ? smem_v[lane] : -CUDART_INF_F;
      best_i = (lane < WARPS) ? smem_i[lane] : 2147483647;
      #pragma unroll
      for (int offset = (WARPS >> 1); offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (vllm_vocab_first_argmax_keep(ov, oi, best_v, best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        smem_chosen[r] = best_i;
        const float g_idx =
            (best_i < 2147483647) ? (float)((long long)best_i + (long long)vocab_start) : masked_idx;
        if (r == 0) {
          pairs[row * PAIR_WIDTH + 0] = best_v;
          pairs[row * PAIR_WIDTH + 1] = g_idx;
          if constexpr (PAIR_WIDTH >= 4) {
            pairs[row * PAIR_WIDTH + 2] = -CUDART_INF_F;
            pairs[row * PAIR_WIDTH + 3] = masked_idx;
          }
        }
        row_topk[topk_base + r] =
            (r == 0) ? best_v : ((best_v != best_v) ? -CUDART_INF_F : best_v);
        row_topk[topk_base + top_k + r] = g_idx;
      }
    }
    __syncthreads();
  }
}
"""


def _coupled_full_header() -> str:
    from spark_ds41.sampling.tilelang_sampling import _HEADER as _GUMBEL_HEADER

    return _GREEDY_HEADER + "\n" + _GUMBEL_HEADER + "\n" + _COUPLED_SCREEN_HEADER


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def coupled_x_norm_kernel(
    K: int, idx_dtype: str = "int64", threads: int = 256
):
    """Row L2 norm + per-row Philox word_seed + temperature setup for CERT=2."""
    if idx_dtype not in ("int32", "int64"):
        raise ValueError(f"idx_dtype must be 'int32' or 'int64', got {idx_dtype!r}")
    idx_c_type = "int64_t" if idx_dtype == "int64" else "int"
    idx_tl_dtype = T.int64 if idx_dtype == "int64" else T.int32
    M, idx_len, temp_len, seed_len, pos_len = T.dynamic(
        "M, idx_len, temp_len, seed_len, pos_len"
    )
    warps = threads // 32
    hdr = _coupled_full_header()

    @T.prim_func
    def vocab_coupled_x_norm(
        A: T.Tensor((M, K), T.bfloat16),
        idx_mapping: T.Tensor((idx_len,), idx_tl_dtype),
        temperature: T.Tensor((temp_len,), T.float32),
        seeds: T.Tensor((seed_len,), T.int64),
        pos: T.Tensor((pos_len,), T.int64),
        x_norm: T.Tensor((M,), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        active_count: T.Tensor((1,), T.int32),
        default_cut_cols: T.Tensor((M,), T.int32),
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(hdr)
            smem = T.alloc_shared((warps,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_coupled_x_norm<{threads}, {K}, {idx_c_type}>",
                T.address_of(A[0, 0]),
                T.address_of(idx_mapping[0]),
                T.address_of(temperature[0]),
                T.address_of(seeds[0]),
                T.address_of(pos[0]),
                T.address_of(x_norm[0]),
                T.address_of(row_temp[0]),
                T.address_of(row_word_seed[0]),
                T.address_of(active_count[0]),
                T.address_of(default_cut_cols[0]),
                row,
                tx,
                T.address_of(smem[0]),
            )

    return vocab_coupled_x_norm


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def screen_vocab_coupled_partials(
    N: int,
    K: int,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 4,
    threads: int = 128,
    step_groups: int = 2,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """CERT=2 Pass 1: 8-bit W_q MMA GEMM + Cauchy-Schwarz + Gumbel upper bound."""
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    hdr = _coupled_full_header() + (
        _EVICT_FIRST_16B_HEADER
        if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
        else ""
    )

    @T.prim_func
    def vocab_screen_coupled_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W_q: T.Tensor((N, K), T.uint8),
        row_scale: T.Tensor((N,), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(hdr)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((block_N, STEP), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            T.clear(C_local)
            last = num_stages - 1
            act_stage = 0 if act_stages is None else last - act_stages + 1
            for s in (
                T.serial(steps)
                if num_stages <= 1
                else T.Pipelined(
                    steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last]
                )
            ):
                T.copy(A[by * block_M, s * STEP], A_shared)
                T.copy(W_q[bx * block_N, s * STEP], q_shared)
                for step in T.serial(T.ceildiv(items, threads)):
                    item = step * threads + tx
                    if items % threads == 0 or item < items:
                        j = item // (step_groups * slices)
                        g = item // slices % step_groups
                        c = item % slices * VEC
                        for v in T.vectorized(VEC):
                            low_a[v] = q_shared[j, g * GROUP + c + v]
                        for v in T.vectorized(VEC):
                            low_b[v] = q_shared[j, g * GROUP + HALF + c + v]
                        T.call_extern(
                            "handle",
                            "vllm_vocab_decode_q8_vec16",
                            T.address_of(low_a[0]),
                            T.address_of(low_b[0]),
                            T.address_of(out_a[0]),
                            T.address_of(out_b[0]),
                        )
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + c + v] = out_a[v]
                        for v in T.vectorized(VEC):
                            B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.call_extern(
                "handle",
                "vllm_vocab_coupled_screen_epilogue_clocal",
                block_M,
                block_N,
                threads,
                1 if out_dtype != T.float32 else 0,
                T.address_of(row_scale[0]),
                T.address_of(row_bound[0]),
                T.address_of(x_norm[0]),
                T.address_of(row_temp[0]),
                T.address_of(row_word_seed[0]),
                T.address_of(cut_cols[0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_u[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(tile_max_u[0, 0]),
                by,
                bx,
                M,
                N,
                vocab,
                vocab_start,
                num_tiles,
                tx,
            )

    return vocab_screen_coupled_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def coupled_row_thresholds_kernel(
    N: int,
    K: int,
    exponent_base: int,
    block_N: int = 32,
    threads: int = 256,
    out_dtype: T.dtype = T.bfloat16,
):
    """CERT=2 Pass 2a: exact 12-bit dot + exceptions + Gumbel lower bounds on
    this shard's top-``top_k`` distinct tile winners into ``local_top_lo``."""
    row_bytes = K + K // 2
    num_tiles = (N + block_N - 1) // block_N
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    warps = threads // 32
    M, E, lo_width = T.dynamic("M, E, lo_width")
    hdr = _coupled_full_header()

    @T.prim_func
    def vocab_coupled_row_thresholds(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        x_norm: T.Tensor((M,), T.float32),
        row_mma_tol: T.Tensor((N,), T.float32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        local_top_lo: T.Tensor((M, lo_width), T.float32),
        vocab: T.int32,
        vocab_start: T.int32,
        top_k: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (m,):
            pdl.chain()
            T.import_source(hdr)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            smem_chosen = T.alloc_shared((16,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_coupled_row_thresholds<{threads}, {K}, {base_minus_one}, {out_bf16}>",
                T.address_of(A[0, 0]),
                T.address_of(W[0, 0]),
                T.address_of(exception_entries[0]),
                T.address_of(row_offsets[0]),
                T.address_of(x_norm[0]),
                T.address_of(row_mma_tol[0]),
                T.address_of(row_temp[0]),
                T.address_of(row_word_seed[0]),
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(local_top_lo[0, 0]),
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_chosen[0]),
                m,
                vocab,
                vocab_start,
                num_tiles,
                E,
                top_k,
                lo_width,
                tx,
            )

    return vocab_coupled_row_thresholds


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def global_topk_threshold_kernel():
    """CERT=2 Pass 2b: pick the ``top_k``-th largest exact lower bound globally
    from the TP-all-gathered ``gathered_lo [M, total_cols]`` into ``row_thresh``."""
    M, total_cols = T.dynamic("M, total_cols")
    hdr = _coupled_full_header()

    @T.prim_func
    def vocab_global_topk_threshold(
        gathered_lo: T.Tensor((M, total_cols), T.float32),
        row_thresh: T.Tensor((M,), T.float32),
        top_k: T.int32,
    ):
        with T.Kernel(M, threads=32) as (m,):
            pdl.chain()
            T.import_source(hdr)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                "vllm_vocab_global_topk_threshold",
                T.address_of(gathered_lo[0, 0]),
                T.address_of(row_thresh[0]),
                m,
                total_cols,
                top_k,
                tx,
            )

    return vocab_global_topk_threshold


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def refine_vocab_coupled_partials(
    N: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 32,
    threads: int = 128,
    step_groups: int = 2,
    out_dtype: T.dtype = T.bfloat16,
    *,
    grid_x: int = 0,
):
    """CERT=2 Pass 4: exact 12-bit MMA + exceptions + Coupled Gumbel-Max score
    on surviving columns ONLY (returns immediately when ``active_count[0] <= 0``)."""
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    launch_x = min(grid_x, num_tiles) if grid_x > 0 else num_tiles
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M, E = T.dynamic("M, E")
    hdr = _coupled_full_header()

    @T.prim_func
    def vocab_packed_coupled_refine_partials(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        row_temp: T.Tensor((M,), T.float32),
        row_word_seed: T.Tensor((M,), T.uint32),
        refined_vals: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        vocab_start: T.int32,
    ):
        with T.Kernel(
            launch_x, T.ceildiv(M, block_M), threads=threads
        ) as (bx_grid, by):
            pdl.chain()
            T.import_source(hdr)
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            cols_shared = T.alloc_shared((block_N,), T.int32)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            num_active = T.alloc_var(T.int32, init=active_count[0])
            if num_active > 0:
                active_tiles = T.ceildiv(num_active, block_N)
                rem_tiles = T.max(active_tiles - bx_grid, 0)
                iters = T.ceildiv(rem_tiles, launch_x) if grid_x > 0 else 1
                for tile_it in T.serial(iters):
                    bx = bx_grid + tile_it * launch_x if grid_x > 0 else bx_grid
                    if grid_x > 0 or bx * block_N < num_active:
                        for j_init in T.serial(T.ceildiv(block_N, threads)):
                            j_idx = j_init * threads + tx
                            if j_idx < block_N:
                                slot = T.min(bx * block_N + j_idx, num_active - 1)
                                cols_shared[j_idx] = active_cols[slot]
                        T.clear(C_local)
                        for s in T.serial(steps):
                            T.copy(A[by * block_M, s * STEP], A_shared)
                            for step in T.serial(T.ceildiv(items, threads)):
                                item = step * threads + tx
                                if items % threads == 0 or item < items:
                                    j = item // (step_groups * slices)
                                    g = item // slices % step_groups
                                    c = item % slices * VEC
                                    w_row = cols_shared[j]
                                    for v in T.vectorized(VEC):
                                        low_a[v] = W[w_row, s * STEP + g * GROUP + c + v]
                                    for v in T.vectorized(VEC):
                                        low_b[v] = W[
                                            w_row, s * STEP + g * GROUP + HALF + c + v
                                        ]
                                    for v in T.vectorized(VEC):
                                        codes[v] = W[
                                            w_row, K + s * (STEP // 2) + g * HALF + c + v
                                        ]
                                    T.call_extern(
                                        "handle",
                                        f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                        T.address_of(low_a[0]),
                                        T.address_of(low_b[0]),
                                        T.address_of(codes[0]),
                                        T.address_of(out_a[0]),
                                        T.address_of(out_b[0]),
                                    )
                                    for v in T.vectorized(VEC):
                                        B_shared[j, g * GROUP + c + v] = out_a[v]
                                    for v in T.vectorized(VEC):
                                        B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                        T.call_extern(
                            "handle",
                            "vllm_vocab_coupled_refine_tile_argmax_clocal",
                            block_M,
                            block_N,
                            threads,
                            K,
                            out_bf16,
                            T.address_of(A[0, 0]),
                            T.address_of(exception_entries[0]),
                            T.address_of(row_offsets[0]),
                            T.address_of(cols_shared[0]),
                            T.address_of(cut_cols[0]),
                            T.address_of(row_temp[0]),
                            T.address_of(row_word_seed[0]),
                            T.address_of(smem_v[0]),
                            T.address_of(smem_i[0]),
                            T.address_of(refined_vals[0, 0]),
                            T.address_of(partial_vals[0, 0]),
                            T.address_of(partial_idxs[0, 0]),
                            by,
                            bx,
                            M,
                            N,
                            vocab_start,
                            num_active,
                            num_tiles,
                            E,
                            tx,
                        )
                        if grid_x > 0:
                            T.sync_threads()

    return vocab_packed_coupled_refine_partials


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def finish_active_vocab_coupled_pairs(
    N: int,
    num_tiles: int,
    block_N: int = 32,
    pair_width: int = 4,
    threads: int = 256,
):
    """CERT=2 Pass 5: finish active coupled pairs and optional ``row_topk``,
    cleanly emitting ``(-inf, float(1<<30))`` when ``active_count[0] <= 0``."""
    warps = threads // 32
    M, topk_elems = T.dynamic("M, topk_elems")
    hdr = _coupled_full_header()

    @T.prim_func
    def vocab_active_coupled_finish(
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        refined_vals: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        pairs: T.Tensor((M, pair_width), T.float32),
        row_topk: T.Tensor((topk_elems,), T.float32),
        vocab_start: T.int32,
        top_k: T.int32,
    ):
        with T.Kernel(M, threads=threads) as (row,):
            pdl.chain()
            T.import_source(hdr)
            smem_v = T.alloc_shared((warps,), T.float32)
            smem_i = T.alloc_shared((warps,), T.int32)
            smem_chosen = T.alloc_shared((16,), T.int32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_finish_active_coupled_argmax<{threads}, {pair_width}>",
                T.address_of(partial_vals[0, 0]),
                T.address_of(partial_idxs[0, 0]),
                T.address_of(refined_vals[0, 0]),
                T.address_of(active_cols[0]),
                T.address_of(active_count[0]),
                block_N,
                N,
                top_k,
                T.address_of(pairs[0, 0]),
                T.address_of(row_topk[0]),
                row,
                num_tiles,
                vocab_start,
                tx,
                T.address_of(smem_v[0]),
                T.address_of(smem_i[0]),
                T.address_of(smem_chosen[0]),
            )

    return vocab_active_coupled_finish


def _packed_head_coupled_kernels(layer: nn.Module, out_dtype: torch.dtype) -> dict:
    n, k = int(layer.weight.shape[0]), layer.packed_bf16_in_features
    exponent_base = layer.packed_bf16_exponent_base
    out = _OUT[out_dtype]
    max_r = cert_max_rows()
    tiles = tuple(
        bm for bm in _head_row_tiles(layer) if bm <= max(16, row_tile(max_r))
    ) or (16,)
    xnorm_calls = {
        "int32": prepare.call(coupled_x_norm_kernel, k, "int32"),
        "int64": prepare.call(coupled_x_norm_kernel, k, "int64"),
    }
    thresh_call = prepare.call(
        coupled_row_thresholds_kernel,
        n,
        k,
        exponent_base,
        block_N=32,
        out_dtype=out,
    )
    global_thresh_call = prepare.call(global_topk_threshold_kernel)
    compact_call = prepare.call(compact_tiles_kernel, n, block_N=32)
    num_tiles = (n + 32 - 1) // 32
    screens = {}
    refines = {}
    finishes = {}
    refine_num_tiles_map = {}
    for block_M in tiles:
        cfg = screen_tile_config(block_M, k)
        if reads_halves(layer):
            screens[block_M] = prepare.call(
                first_half_partials,
                n,
                k,
                block_M=block_M,
                coupled=True,
                **screen_tile_config(block_M, k, FIRST_HALF_CONFIGS),
            )
        else:
            screens[block_M] = prepare.call(
                screen_vocab_coupled_partials,
                n,
                k,
                block_M=block_M,
                out_dtype=out,
                **cfg,
            )
        r_bn, r_th, r_sg = _refine_tile_config(n, k, block_M, cfg)
        r_grid_x = 40 if (r_bn == 8 and n >= 1024) else 0
        r_nt = (n + r_bn - 1) // r_bn
        refine_num_tiles_map[block_M] = r_nt
        refines[block_M] = prepare.call(
            refine_vocab_coupled_partials,
            n,
            k,
            exponent_base,
            block_M=block_M,
            block_N=r_bn,
            threads=r_th,
            step_groups=r_sg,
            out_dtype=out,
            grid_x=r_grid_x,
        )
        if r_nt not in finishes:
            finishes[r_nt] = prepare.call(
                finish_active_vocab_coupled_pairs, n, r_nt, block_N=r_bn
            )
    return {
        "xnorms": xnorm_calls,
        "thresh": thresh_call,
        "global_thresh": global_thresh_call,
        "compact": compact_call,
        "screens": screens,
        "refines": refines,
        "finishes": finishes,
        "num_tiles": num_tiles,
        "refine_num_tiles_map": refine_num_tiles_map,
    }


def _bind_coupled_kernels(layer: nn.Module, coupled: dict) -> None:
    thresh_fn, thresh_args, thresh_kw = coupled["thresh"]
    gth_fn, gth_args, gth_kw = coupled["global_thresh"]
    compact_fn, compact_args, compact_kw = coupled["compact"]
    compiled_xnorms = {
        dt: x_call[0](*x_call[1], **x_call[2])
        for dt, x_call in coupled["xnorms"].items()
    }
    compiled_thresh = thresh_fn(*thresh_args, **thresh_kw)
    compiled_gth = gth_fn(*gth_args, **gth_kw)
    compiled_compact = compact_fn(*compact_args, **compact_kw)
    compiled_finishes = {
        r_nt: f_call[0](*f_call[1], **f_call[2])
        for r_nt, f_call in coupled["finishes"].items()
    }
    screens = coupled["screens"]
    refines = coupled["refines"]
    num_tiles = coupled["num_tiles"]
    refine_num_tiles_map = coupled["refine_num_tiles_map"]
    layer.tilelang_vocab_coupled = {
        block_M: (
            compiled_xnorms,
            scr_fn(*scr_args, **scr_kw),
            compiled_thresh,
            compiled_gth,
            compiled_compact,
            refines[block_M][0](*refines[block_M][1], **refines[block_M][2]),
            compiled_finishes[refine_num_tiles_map[block_M]],
            num_tiles,
        )
        for block_M, (scr_fn, scr_args, scr_kw) in screens.items()
    }
    layer._tilelang_vocab_coupled_refine_num_tiles = dict(refine_num_tiles_map)


def _declare_coupled_screen(layer: nn.Module, out_dtype: torch.dtype) -> None:
    coupled = _packed_head_coupled_kernels(layer, out_dtype)

    def _calls():
        return (
            list(coupled["xnorms"].values())
            + [
                coupled["thresh"],
                coupled["global_thresh"],
                coupled["compact"],
            ]
            + list(coupled["finishes"].values())
            + list(coupled["screens"].values())
            + list(coupled["refines"].values())
        )

    prepare.declare(_calls, bind=lambda: _bind_coupled_kernels(layer, coupled))


def project_head_coupled_pairs(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    vocab: int | None = None,
    vocab_start: int = 0,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    tp_size: int = 1,
    pair_width: int = 4,
    scratch_pairs: bool = False,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 1,
    all_gather_fn=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``CERT=2``: certified Cauchy-Schwarz ``W_q`` screening + exact 12-bit
    refinement for Coupled Gumbel-Max (mixed ``T == 0`` and ``T > 0`` rows),
    with cross-TP ``all_gather`` of ``local_top_lo`` so non-winning shards
    prune to ``active_count == 0``.

    Returns ``pairs [rows, pair_width]`` FP32 (or ``(pairs, row_topk)`` when
    ``top_k > 1``).
    """
    if not x.is_contiguous():
        x = x.contiguous()
    rows = x.shape[0]
    n = int(layer.weight.shape[0])
    if vocab is None:
        vocab = n
    if top_k < 1 or top_k > 16:
        raise ValueError(f"top_k must be in [1, 16], got {top_k}")
    rt = row_tile(rows)
    coupled_map = getattr(layer, "tilelang_vocab_coupled", None)
    if coupled_map is None or rt not in coupled_map:
        out_dtype = getattr(layer, "tilelang_vocab_dtype", torch.bfloat16)
        coupled_spec = _packed_head_coupled_kernels(layer, out_dtype)
        _bind_coupled_kernels(layer, coupled_spec)
        coupled_map = layer.tilelang_vocab_coupled
    if rt not in coupled_map:
        rt = max(coupled_map.keys())
    (
        xnorm_kernels,
        screen_kernel,
        thresh_kernel,
        global_thresh_kernel,
        compact_kernel,
        refine_kernel,
        finish_kernel,
        num_tiles,
    ) = coupled_map[rt]
    halves = _ensure_halves(layer) if reads_halves(layer) else None
    if halves is None:
        W_q, row_scale, row_bound, row_mma_tol = _ensure_screen_weights(layer)
    else:
        row_mma_tol = halves.row_mma_tol
    refine_num_tiles = getattr(
        layer, "_tilelang_vocab_coupled_refine_num_tiles", {}
    ).get(rt, num_tiles)
    (
        partial_vals,
        partial_idxs,
        pairs,
        tile_max_u,
        u_buf,
        x_norm,
        row_thresh,
        active_cols,
        active_count,
        default_cut_cols,
        ref_partial_vals,
        ref_partial_idxs,
    ) = _vocab_screen_buffers(
        layer,
        rows,
        n,
        num_tiles,
        pair_width,
        x.device,
        scratch_pairs=scratch_pairs,
        refine_num_tiles=refine_num_tiles,
    )
    lo_width = max(4, ((top_k + 3) // 4) * 4)
    topk_elems = rows * 2 * top_k if top_k > 1 else 0
    c_scratch = getattr(layer, "_tilelang_vocab_coupled_scratch", None)
    if (
        c_scratch is None
        or len(c_scratch) < 4
        or c_scratch[0].device != x.device
        or c_scratch[0].numel() < rows
        or c_scratch[2].numel() < rows * lo_width
        or c_scratch[3].numel() < topk_elems
    ):
        cap_r = max(rows, c_scratch[0].numel() if c_scratch is not None else 0)
        cap_lo = max(
            rows * lo_width, c_scratch[2].numel() if c_scratch is not None else 0
        )
        cap_topk = max(
            topk_elems,
            c_scratch[3].numel()
            if c_scratch is not None and len(c_scratch) >= 4
            else 0,
        )
        c_scratch = (
            torch.empty(cap_r, dtype=torch.float32, device=x.device),
            torch.empty(cap_r, dtype=torch.uint32, device=x.device),
            torch.empty(cap_lo, dtype=torch.float32, device=x.device),
            torch.empty(cap_topk, dtype=torch.float32, device=x.device),
        )
        layer._tilelang_vocab_coupled_scratch = c_scratch
    retain_cuda_graph_capture_resource(c_scratch)
    row_temp = c_scratch[0][:rows]
    row_word_seed = c_scratch[1][:rows]
    local_top_lo = c_scratch[2][: rows * lo_width].view(rows, lo_width)
    row_topk = (
        c_scratch[3][:topk_elems].view(rows, 2 * top_k) if top_k > 1 else None
    )

    cut_tensor = (
        default_cut_cols
        if cut_cols is None
        else (cut_cols if cut_cols.is_contiguous() else cut_cols.contiguous())
    )
    if expanded_idx_mapping.dtype == torch.int64:
        idx_key = "int64"
        idx_tensor = (
            expanded_idx_mapping
            if expanded_idx_mapping.is_contiguous()
            else expanded_idx_mapping.contiguous()
        )
    elif expanded_idx_mapping.dtype == torch.int32:
        idx_key = "int32"
        idx_tensor = (
            expanded_idx_mapping
            if expanded_idx_mapping.is_contiguous()
            else expanded_idx_mapping.contiguous()
        )
    else:
        idx_key = "int64"
        idx_tensor = expanded_idx_mapping.to(torch.int64).contiguous()
    xnorm_kernel = (
        xnorm_kernels[idx_key]
        if isinstance(xnorm_kernels, dict)
        else xnorm_kernels
    )
    pos_i64 = (
        pos
        if pos.dtype == torch.int64 and pos.is_contiguous()
        else pos.to(torch.int64).contiguous()
    )

    xnorm_kernel(
        x,
        idx_tensor,
        temperature.contiguous(),
        seeds.contiguous(),
        pos_i64,
        x_norm,
        row_temp,
        row_word_seed,
        active_count,
        default_cut_cols,
    )
    if halves is None:
        screen_kernel(
            x,
            W_q,
            row_scale,
            row_bound,
            x_norm,
            row_temp,
            row_word_seed,
            cut_tensor,
            partial_vals,
            partial_idxs,
            tile_max_u,
            u_buf,
            vocab,
            vocab_start,
        )
    else:
        next_cols, next_count, _, _ = _halves_buffers(layer, rows, n, x.device)
        screen_kernel(
            x,
            halves.hi,
            halves.scale_hi,
            halves.row_bound,
            x_norm,
            row_temp,
            row_word_seed,
            cut_tensor,
            partial_vals,
            partial_idxs,
            tile_max_u,
            u_buf,
            next_count,
            vocab,
            vocab_start,
        )
    thresh_kernel(
        x,
        layer.weight,
        _nonempty_exc_entries(layer),
        layer.weight_row_offsets,
        x_norm,
        row_mma_tol,
        row_temp,
        row_word_seed,
        partial_vals,
        partial_idxs,
        local_top_lo,
        vocab,
        vocab_start,
        top_k,
    )
    if tp_size > 1:
        if all_gather_fn is not None:
            gathered_lo = all_gather_fn(local_top_lo)
        else:
            from vllm.distributed import tensor_model_parallel_all_gather

            gathered_lo = tensor_model_parallel_all_gather(local_top_lo, dim=-1)
    else:
        gathered_lo = local_top_lo
    global_thresh_kernel(gathered_lo.contiguous(), row_thresh, top_k)
    compact_kernel(
        row_thresh,
        tile_max_u,
        u_buf,
        active_cols,
        active_count,
        vocab,
    )
    if halves is not None:
        layer._tilelang_vocab_second[rt](
            x,
            halves.lo,
            halves.scale_lo,
            halves.row_drop,
            x_norm,
            row_temp,
            row_thresh,
            u_buf,
            active_cols,
            active_count,
            next_cols,
            next_count,
        )
        active_cols, active_count = next_cols, next_count
    refine_kernel(
        x,
        layer.weight,
        _nonempty_exc_entries(layer),
        layer.weight_row_offsets,
        active_cols,
        active_count,
        cut_tensor,
        row_temp,
        row_word_seed,
        u_buf,
        ref_partial_vals,
        ref_partial_idxs,
        vocab_start,
    )
    finish_kernel(
        ref_partial_vals,
        ref_partial_idxs,
        u_buf,
        active_cols,
        active_count,
        pairs,
        row_topk.view(-1) if row_topk is not None else pairs.view(-1),
        vocab_start,
        top_k,
    )
    if row_topk is not None:
        return pairs, row_topk
    return pairs

__all__ = [
    "BF16_HEAD_CONFIGS",
    "GREEDY_PART",
    "GROUP",
    "PackedBf16Weight",
    "ROW_TILES",
    "TILE_CONFIGS",
    "WINDOW",
    "bf16_vocab_markov_greedy_partials",
    "cert_max_rows",
    "coupled_row_thresholds_kernel",
    "coupled_x_norm_kernel",
    "drafter_dual_exact_pick_top2_kernel",
    "drafter_dual_exact_rescore_cand_kernel",
    "drafter_dual_exact_select_top16_kernel",
    "drafter_mxfp4_lm_head_kernel",
    "drafter_mxfp4_lm_head_pp256_kernel",
    "drafter_mxfp4_project_base",
    "drafter_mxfp8_markov_partials_kernel",
    "drafter_mxfp8_markov_rescore_greedy_pairs",
    "finish_active_vocab_coupled_pairs",
    "finish_vocab_greedy_pairs",
    "global_topk_threshold_kernel",
    "is_cert_sampled_enabled",
    "pack",
    "pack_bf16_weight",
    "packed_bf16_exception_count",
    "packed_bf16_histogram",
    "packed_bf16_pack_rows",
    "packed_bf16_to_mxfp4_kernel",
    "packed_bf16_to_mxfp8_kernel",
    "packed_vocab_markov_greedy_partials",
    "packed_vocab_projection",
    "packed_vocab_projection_tma_hn",
    "packed_vocab_projection_tma_pp",
    "prepare_bf16_head",
    "prepare_drafter_accelerated_heads",
    "prepare_packed_head",
    "project_head",
    "project_head_coupled_pairs",
    "project_head_greedy_pairs",
    "project_head_markov_greedy_pairs",
    "project_head_screened_markov_greedy_pairs",
    "refine_vocab_coupled_partials",
    "screen_head_base",
    "screen_vocab_coupled_partials",
    "row_tile",
    "shared_memory_bytes",
    "tile_config",
    "unpack",
    "unpack_bf16_weight",
]
