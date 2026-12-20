# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash compressed sparse MLA forward for SM120 / SM121.

Every V4.1 attention row reads two streams of 512-wide MQA latents. Each
latent serves as both K and V:

- the sliding-window (SWA) cache: 528-byte records of 512 E4M3 values and
  16 UE8M0 scales, one per 32 coordinates;
- the indexed cache, holding top-k selected compressed entries: 288-byte
  records of 256 bytes of packed E2M1 (low nibble first) and 32 E4M3 scales,
  one per 16 coordinates.

Both caches are vLLM page buffers: each page holds ``page_size`` contiguous
records, followed by any padding the allocator adds to equalize page sizes.
SWA entries are physical slots (``page * page_size + offset``). Indexed
entries are logical positions, resolved through a per-row page table as in
vLLM. All 512 coordinates are quantized, RoPE included.

Each CTA resolves the slots it needs up front, copies the next chunk's raw
records into shared memory with ``cp.async`` while the current chunk
computes, dequantizes them exactly to BF16 in shared memory, and multiplies
on the warp-level MMA path. Masked entries are zero-filled.

The arithmetic is defined over chunks of ``block_I`` entries of the
concatenated [SWA | indexed] list, grouped into segments of
``segment_chunks`` chunks:

- within a segment, chunks update a state ``(O_g, m_g, l_g)`` in order, as
  in flash attention: ``m_g' = max(m_g, max(s))`` with scores
  ``s = q.k * sm_scale * log2(e)``, ``p = exp2(s - m_g')``,
  ``l_g = fma(l_g, a, sum(p))`` and ``O_g = O_g * a + P V`` with
  ``a = exp2(m_g - m_g')``;
- the segment states then fold in order into a state that starts from the
  head's attention sink, with ``M' = max(M, m_g)``,
  ``L = fma(L, exp2(M - M'), l_g * exp2(m_g - M'))``, the same update for
  ``O``, and finally ``out = O * (1 / L)``.

Two schedules implement this contract:

- ``extend``: one CTA per row and head block computes and folds every
  segment in registers;
- ``decode``: one CTA per segment, head block and row writes its segment
  state to a caller-owned workspace, and a merge kernel folds them. This
  gives small batches up to ``segments x head_blocks`` CTAs per row instead
  of one.

Both schedules use the same segment code, and explicit ``T.fma``/``T.fmul``
keep the fold's rounding fixed, so they produce identical bits, for any head
block size. A row's output depends neither on its neighbours nor on the
kernel the batch size selects. ``segment_chunks`` and ``block_I`` are part of
the arithmetic; ``schedule`` and ``block_H`` are not. ``SparseMlaV41Plan``
compiles the kernels for one layer shape, owns the split workspace, and
picks a kernel from the row count.

The output is WO-A's input, as DeepSeek's reference prepares it after the
attention (``wo_input``): the trailing RoPE coordinates of each head rotated
back at the row's position, then ``act_quant(o, 32, "ue8m0", inplace=True)``,
each 32-value block to E4M3 with a UE8M0 scale and back to BF16. Both run in
the kernels' output store, once per row, where the rounded ``O * (1 / L)`` is
already in shared memory: WO-A's GEMM then reads values it uses as they are.

SM120/SM121 have no WGMMA and allow at most 99 KiB of shared memory per
block, so the tiles are ``mma.sync`` tiles of 16..64 heads by 16..32
entries, instead of the 64x64 SM90 tiles in
``examples/deepseek_v4/sparse_attn_fwd_sm90.py``.
"""

from types import SimpleNamespace

import tilelang
import tilelang.language as T
import torch

from . import pdl, prepare
from .gemm import _AMAX_FLOOR, _FP8_MAX_INV, _reference_roundtrip

HEAD_DIM = 512
ROPE_DIM = 64  # each head's trailing RoPE coordinates
NOPE_DIM = HEAD_DIM - ROPE_DIM
SWA_RECORD_BYTES = 528  # 512 x E4M3 + 16 x UE8M0
SWA_GROUP = 32
IDX_RECORD_BYTES = 288  # 256 x packed E2M1 + 32 x E4M3
IDX_GROUP = 16
LOG2E = 1.44269504
# Segments of four 32-entry chunks: the 128-entry sliding window is one segment.
SEGMENT_CHUNKS = 4
# The plan runs decode while it needs at most this many waves of CTAs.
DECODE_MAX_WAVES = 3
# FOLD: every route adds a segment to the running softmax state as
# ``L = fma(l, b, L * a)`` and ``o = fma(acc, b, o * a)``. The other order,
# ``fma(L, a, l * b)``, is not fixed by its source: where the state is still the
# constant start (L = 1, o = 0), as in extend's unrolled one-segment fold on SWA-only
# layers, the compiler may rewrite ``fma(1, a, l * b)`` as ``fma(l, b, a)``, one
# rounding fewer than decode's separate merge kernel, and the routes then differ in a
# few elements of rows with two or more keys. Here the product the constant meets
# (``L * a``, ``o * a``) is exact when L = 1 or o = 0, and the fused product is
# explicit, so every route rounds the same way.


@T.macro
def wo_input(O_shared, heads, position, CosSin, X, amax, inv, scale):
    """Turn ``heads`` rows of attention output in ``O_shared`` (``[heads, 512]``
    BF16) into WO-A's input in place, as the reference does before WO-A::

        o[..., -64:] = inverse_rope(o[..., -64:])  # BF16
        o = act_quant(o, 32, "ue8m0", inplace=True)  # MXFP8 values, BF16

    The rotation is ``rope_``'s inverse arithmetic at ``position`` (GPT-J pairs, FP32
    with ``ieee_fmaf``, cos and sin halves of one ``CosSin`` row, BF16 out); the
    quantization is ``_reference_roundtrip``. ``X``, ``amax``, ``inv`` and ``scale``
    are its ``[heads * 16, 32]`` and ``[heads * 16]`` FP32 fragments."""
    half = ROPE_DIM // 2
    for h, i in T.Parallel(heads, half):
        first = T.Cast(T.float32, O_shared[h, NOPE_DIM + 2 * i])
        second = T.Cast(T.float32, O_shared[h, NOPE_DIM + 2 * i + 1])
        cosine = CosSin[i] if position is None else CosSin[position, i]
        sine = CosSin[half + i] if position is None else CosSin[position, half + i]
        O_shared[h, NOPE_DIM + 2 * i] = T.Cast(
            T.bfloat16, T.ieee_fmaf(first, cosine, second * sine)
        )
        O_shared[h, NOPE_DIM + 2 * i + 1] = T.Cast(
            T.bfloat16, T.ieee_fmaf(first, -sine, second * cosine)
        )
    T.sync_threads()
    _reference_roundtrip(O_shared, O_shared, X, amax, inv, scale, heads, HEAD_DIM)


@T.macro
def wo_input_mxfp8(O_shared, cs_shared, X, amax, inv, Output_q, Output_sf, row, head):
    """Inverse-RoPE and quantize one head row in ``O_shared[0, :]`` directly into
    MXFP8 ``Output_q[row, head, :]`` (E4M3) and ``Output_sf[row, head, :]`` (UE8M0)."""
    half = ROPE_DIM // 2
    for i in T.Parallel(half):
        first = T.Cast(T.float32, O_shared[0, NOPE_DIM + 2 * i])
        second = T.Cast(T.float32, O_shared[0, NOPE_DIM + 2 * i + 1])
        cosine = cs_shared[i]
        sine = cs_shared[half + i]
        O_shared[0, NOPE_DIM + 2 * i] = T.Cast(
            T.bfloat16, T.ieee_fmaf(first, cosine, second * sine)
        )
        O_shared[0, NOPE_DIM + 2 * i + 1] = T.Cast(
            T.bfloat16, T.ieee_fmaf(first, -sine, second * cosine)
        )
    T.sync_threads()
    for r, e in T.Parallel(HEAD_DIM // 32, 32):
        X[r, e] = T.Cast(T.float32, O_shared[0, r * 32 + e])
    T.reduce_absmax(X, amax, dim=1)
    for r in T.Parallel(HEAD_DIM // 32):
        floored = T.max(amax[r], T.float32(_AMAX_FLOOR))
        bits = T.reinterpret(floored * T.float32(_FP8_MAX_INV), T.uint32)
        biased = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
        exponent = T.Cast(T.int32, biased) - 127
        inv[r] = T.reinterpret(T.Cast(T.uint32, 127 - exponent) << 23, T.float32)
        Output_sf[row, head, r] = T.Cast(T.uint8, biased)
    for r, e in T.Parallel(HEAD_DIM // 32, 32):
        Output_q[row, head, r * 32 + e] = T.Cast(T.float8_e4m3fn, X[r, e] * inv[r])


_SMLA_4W_QK_HEADER = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint32_t smla4_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void smla4_load_q_swiz(
    const void* __restrict__ Q_row_v,
    void* __restrict__ Qs_v,
    int tx) {
  const uint4* src = reinterpret_cast<const uint4*>(Q_row_v);
  uint4* dst = reinterpret_cast<uint4*>(Qs_v);
  const int blk = tx >> 5;
  const int lane = tx & 31;
  const int r_in = lane >> 3;
  const int c8 = lane & 7;
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 4 + r_in;
    const int swz = c8 ^ (r & 7);
    dst[blk * 256 + r * 8 + swz] = src[r * 64 + blk * 8 + c8];
  }
}

__device__ __forceinline__ void smla4_rope_q_swiz(
    const float* __restrict__ cs_shared,
    void* __restrict__ Qs_v,
    int tx) {
  // blk = 7 holds cols 448..511: 32 rows x 8 uint4 = 256 uint4 (1 uint4 per thread).
  uint4* dst = reinterpret_cast<uint4*>(Qs_v);
  const int r = tx >> 3;
  const int c8 = tx & 7;
  const int swz = c8 ^ (r & 7);
  uint4 val = dst[7 * 256 + r * 8 + swz];
  const int i0 = c8 * 4;
  __nv_bfloat16* bf = reinterpret_cast<__nv_bfloat16*>(&val);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float first = __bfloat162float(bf[2 * p]);
    const float second = __bfloat162float(bf[2 * p + 1]);
    const float cosine = cs_shared[i0 + p];
    const float sine = cs_shared[32 + i0 + p];
    bf[2 * p]     = __float2bfloat16_rn(__fmaf_rn(first, cosine, -(second * sine)));
    bf[2 * p + 1] = __float2bfloat16_rn(__fmaf_rn(first, sine, second * cosine));
  }
  dst[7 * 256 + r * 8 + swz] = val;
}

__device__ __forceinline__ void smla4_qk_softmax(
    const void* __restrict__ Qs_v,
    const void* __restrict__ KVs_v,
    const int* __restrict__ slots_base,
    void* __restrict__ P_smem_v,
    float* __restrict__ red_sh,
    float* __restrict__ m_g_sm,
    float* __restrict__ l_g_sm,
    float* __restrict__ alpha_sm,
    float scale_log2,
    int is_first,
    int tx) {
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const int r0 = wm * 16;
  const int c0 = wn * 16;
  const int gid = lane >> 2;
  const int c4 = lane & 3;
  const int tid = c4 * 2;
  const int rt = r0 + gid;
  const int rb = r0 + gid + 8;
  const float neg_inf = -INFINITY;

  float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
  float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

  if (tx < 128) {
    const uint4* Qs = reinterpret_cast<const uint4*>(Qs_v);
    const uint4* Ks = reinterpret_cast<const uint4*>(KVs_v);

    const int a_row = r0 + (lane & 15);
    const int a_sw = a_row & 7;
    const int a_c1 = (lane >> 4) & 1;
    const int b_row = c0 + ((lane >> 4) * 8) + (lane & 7);
    const int b_sw = b_row & 7;
    const int b_c1 = (lane >> 3) & 1;

    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    uint32_t na0, na1, na2, na3, nb0, nb1, nb2, nb3;
    {
      int ca = a_c1 ^ a_sw;
      int cb = b_c1 ^ b_sw;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smla4_smem_u32(Qs + a_row * 8 + ca)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smla4_smem_u32(Ks + b_row * 8 + cb)));
    }
    #pragma unroll
    for (int ki = 1; ki < 32; ++ki) {
      int blk = ki >> 2;
      int c8 = (ki & 3) * 2;
      int ca = (c8 + a_c1) ^ a_sw;
      int cb = (c8 + b_c1) ^ b_sw;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(na0), "=r"(na1), "=r"(na2), "=r"(na3) : "r"(smla4_smem_u32(Qs + blk * 256 + a_row * 8 + ca)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(nb0), "=r"(nb1), "=r"(nb2), "=r"(nb3) : "r"(smla4_smem_u32(Ks + blk * 256 + b_row * 8 + cb)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
      a0 = na0; a1 = na1; a2 = na2; a3 = na3;
      b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
    }
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

    const bool v00 = slots_base[c0 + tid] >= 0;
    const bool v01 = slots_base[c0 + tid + 1] >= 0;
    const bool v10 = slots_base[c0 + 8 + tid] >= 0;
    const bool v11 = slots_base[c0 + 8 + tid + 1] >= 0;
    d00 = v00 ? __fmul_rn(d00, scale_log2) : neg_inf;
    d01 = v01 ? __fmul_rn(d01, scale_log2) : neg_inf;
    d02 = v00 ? __fmul_rn(d02, scale_log2) : neg_inf;
    d03 = v01 ? __fmul_rn(d03, scale_log2) : neg_inf;
    d10 = v10 ? __fmul_rn(d10, scale_log2) : neg_inf;
    d11 = v11 ? __fmul_rn(d11, scale_log2) : neg_inf;
    d12 = v10 ? __fmul_rn(d12, scale_log2) : neg_inf;
    d13 = v11 ? __fmul_rn(d13, scale_log2) : neg_inf;

    float m_top = fmaxf(fmaxf(d00, d01), fmaxf(d10, d11));
    float m_bot = fmaxf(fmaxf(d02, d03), fmaxf(d12, d13));
    m_top = fmaxf(m_top, __shfl_xor_sync(0xFFFFFFFFu, m_top, 2));
    m_top = fmaxf(m_top, __shfl_xor_sync(0xFFFFFFFFu, m_top, 1));
    m_bot = fmaxf(m_bot, __shfl_xor_sync(0xFFFFFFFFu, m_bot, 2));
    m_bot = fmaxf(m_bot, __shfl_xor_sync(0xFFFFFFFFu, m_bot, 1));
    if (c4 == 0) {
      red_sh[rt * 20 + wn] = m_top;
      red_sh[rb * 20 + wn] = m_bot;
    }
  }
  __syncthreads();

  float mt_new = 0.f, mb_new = 0.f;
  float a_rt = 0.f, a_rb = 0.f;
  if (tx < 128) {
    uint16_t* Ps = reinterpret_cast<uint16_t*>(P_smem_v);
    float m_top = fmaxf(red_sh[rt * 20 + 0], red_sh[rt * 20 + 1]);
    float m_bot = fmaxf(red_sh[rb * 20 + 0], red_sh[rb * 20 + 1]);
    if (is_first) {
      mt_new = m_top; mb_new = m_bot;
    } else {
      float mt_prev = m_g_sm[rt];
      float mb_prev = m_g_sm[rb];
      mt_new = fmaxf(m_top, mt_prev);
      mb_new = fmaxf(m_bot, mb_prev);
      a_rt = (mt_prev == neg_inf) ? 0.f : exp2f(mt_prev - mt_new);
      a_rb = (mb_prev == neg_inf) ? 0.f : exp2f(mb_prev - mb_new);
    }

    d00 = (d00 != neg_inf) ? exp2f(d00 - mt_new) : 0.f;
    d01 = (d01 != neg_inf) ? exp2f(d01 - mt_new) : 0.f;
    d02 = (d02 != neg_inf) ? exp2f(d02 - mb_new) : 0.f;
    d03 = (d03 != neg_inf) ? exp2f(d03 - mb_new) : 0.f;
    d10 = (d10 != neg_inf) ? exp2f(d10 - mt_new) : 0.f;
    d11 = (d11 != neg_inf) ? exp2f(d11 - mt_new) : 0.f;
    d12 = (d12 != neg_inf) ? exp2f(d12 - mb_new) : 0.f;
    d13 = (d13 != neg_inf) ? exp2f(d13 - mb_new) : 0.f;

    auto swiz_c8 = [](int r, int c8) -> int {
      int b1 = ((c8 >> 1) ^ ((r >> 2) & 1)) & 1;
      int b0 = ((c8 & 1) ^ ((r >> 1) & 1)) & 1;
      return (b1 << 1) | b0;
    };
    const int c8_0 = wn * 2;
    const int c8_1 = wn * 2 + 1;
    *reinterpret_cast<__nv_bfloat162*>(Ps + rt * 32 + swiz_c8(rt, c8_0) * 8 + tid) = __floats2bfloat162_rn(d00, d01);
    *reinterpret_cast<__nv_bfloat162*>(Ps + rb * 32 + swiz_c8(rb, c8_0) * 8 + tid) = __floats2bfloat162_rn(d02, d03);
    *reinterpret_cast<__nv_bfloat162*>(Ps + rt * 32 + swiz_c8(rt, c8_1) * 8 + tid) = __floats2bfloat162_rn(d10, d11);
    *reinterpret_cast<__nv_bfloat162*>(Ps + rb * 32 + swiz_c8(rb, c8_1) * 8 + tid) = __floats2bfloat162_rn(d12, d13);

    if (wn == 0) {
      red_sh[rt * 20 + 2 + c4] = (d00 + d01) + (d10 + d11);
      red_sh[rb * 20 + 2 + c4] = (d02 + d03) + (d12 + d13);
    } else {
      red_sh[rt * 20 + 6 + c4] = (d00 + d01);
      red_sh[rt * 20 + 10 + c4] = (d10 + d11);
      red_sh[rb * 20 + 6 + c4] = (d02 + d03);
      red_sh[rb * 20 + 10 + c4] = (d12 + d13);
    }
  }
  __syncthreads();

  if (tx < 128 && wn == 0) {
    float rt_s = (red_sh[rt * 20 + 2 + c4] + red_sh[rt * 20 + 6 + c4]) + red_sh[rt * 20 + 10 + c4];
    rt_s = rt_s + __shfl_xor_sync(0xFFFFFFFFu, rt_s, 2);
    rt_s = rt_s + __shfl_xor_sync(0xFFFFFFFFu, rt_s, 1);
    float rb_s = (red_sh[rb * 20 + 2 + c4] + red_sh[rb * 20 + 6 + c4]) + red_sh[rb * 20 + 10 + c4];
    rb_s = rb_s + __shfl_xor_sync(0xFFFFFFFFu, rb_s, 2);
    rb_s = rb_s + __shfl_xor_sync(0xFFFFFFFFu, rb_s, 1);
    if (c4 == 0) {
      m_g_sm[rt] = mt_new;
      m_g_sm[rb] = mb_new;
      if (is_first) {
        l_g_sm[rt] = rt_s;
        l_g_sm[rb] = rb_s;
      } else {
        alpha_sm[rt] = a_rt;
        alpha_sm[rb] = a_rb;
        l_g_sm[rt] = __fmaf_rn(l_g_sm[rt], a_rt, rt_s);
        l_g_sm[rb] = __fmaf_rn(l_g_sm[rb], a_rb, rb_s);
      }
    }
  }
}
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }
)
def sparse_mla_fwd_v41(
    heads: int,
    swa_width: int,
    idx_width: int,
    idx_page_size: int,
    schedule: str = "extend",
    swa_page_size: int = 1,
    sm_scale: float = HEAD_DIM**-0.5,
    block_H: int = 32,
    block_I: int = 32,
    threads: int = 256,
    segment_chunks: int = SEGMENT_CHUNKS,
    skip_inactive: bool = True,
    emit_mxfp8: bool = False,
    apply_q_rope: bool = False,
    compact_smem: bool = False,
):
    """Build one schedule of the sparse MLA kernel.

    Both schedules take:

    - ``Q``: ``[rows, heads, 512]`` BF16 queries, with RoPE applied;
    - ``SwaRecords``: ``[pages, swa_page_size * 528]`` uint8 SWA cache pages
      (``[slots, 528]`` when ``swa_page_size`` is 1), any row stride;
    - ``SwaIndices``: ``[rows, swa_width]`` int32 SWA slots, ``-1`` for padding;
    - ``SwaLengths``: ``[rows]`` int32 count of leading SWA entries to use;
    - ``IdxRecords``: ``[pages, idx_page_size * 288]`` uint8 indexed cache
      pages, any row stride (this and the next three are absent when
      ``idx_width == 0``);
    - ``IdxIndices``: ``[rows, idx_width]`` int32 logical indexed positions,
      ``-1`` for padding;
    - ``IdxLengths``: ``[rows]`` int32 count of leading indexed entries to use;
    - ``IdxPageTable``: ``[rows, pages]`` int32 physical page of each logical
      ``idx_page_size`` page, as in vLLM's indexed page table;
    - ``Sinks``: ``[heads]`` FP32 attention-sink logits;
    - ``Positions``: ``[rows]`` int64 row positions and ``CosSin``:
      ``[positions_max, 64]`` FP32 RoPE table rows (cos | sin), for ``wo_input``.

    ``decode`` then takes the FP32 workspaces ``Partial``
    (``[rows, segments, heads, 512]``) and ``PartialStats``
    (``[rows, segments, heads, 2]``). Both write ``Output``
    (``[rows, heads, 512]`` BF16): WO-A's input (``wo_input``). ``rows``, the cache
    page counts and strides, and the page-table width are dynamic.
    """
    # Cache pages are rows of a vLLM page buffer, which may interleave other
    # layers' pages (BLHNC) or pad: the row stride is a runtime value.
    rows, swa_pool, swa_stride, idx_pool, idx_stride, idx_pages = T.dynamic(
        "rows, swa_pool, swa_stride, idx_pool, idx_stride, idx_pages"
    )
    positions_max = T.dynamic("positions_max")
    swa_bytes = swa_page_size * SWA_RECORD_BYTES
    idx_bytes = idx_page_size * IDX_RECORD_BYTES

    D = HEAD_DIM
    BI = block_I
    dtype = T.bfloat16
    accum_dtype = T.float32
    scale_log2 = sm_scale * LOG2E

    assert schedule in ("extend", "decode"), schedule
    assert block_H % 16 == 0, "block_H must be a multiple of the 16-row MMA atom"
    assert BI % 16 == 0, "block_I must be a multiple of 16"
    head_blocks = tilelang.cdiv(heads, block_H)
    pad_heads = heads % block_H != 0
    h_chunk = min(block_H, max(1, threads // 64))
    while block_H % h_chunk != 0:
        h_chunk -= 1
    blocks_per_head = D // 32
    half_rope = ROPE_DIM // 2
    swa_blocks = tilelang.cdiv(swa_width, BI)
    idx_blocks = tilelang.cdiv(idx_width, BI)
    chunks = swa_blocks + idx_blocks
    G = segment_chunks
    segments = tilelang.cdiv(chunks, G)
    # extend resolves every slot of its row up front; decode only its segment's.
    slot_count = chunks * BI if schedule == "extend" else G * BI
    copies = tilelang.cdiv(BI * SWA_RECORD_BYTES // 16, threads)
    # Round SWA staging rows up to a multiple of 6 so the same buffer views
    # cleanly as [idx_rows, 288] for exact-stride indexed cp.async staging.
    swa_rows = tilelang.cdiv(BI, 6) * 6
    idx_rows = swa_rows * SWA_RECORD_BYTES // IDX_RECORD_BYTES
    use_fast_extend = (
        schedule == "extend"
        and (
            (block_H == 32 and threads == 256)
            or (block_H == 16 and threads == 128)
        )
        and BI == 32
        and idx_blocks > 0
        and swa_blocks % G == 0
        and chunks % G == 0
        and idx_rows >= 2 * BI
        and skip_inactive
    )
    use_smla4_qk = (
        use_fast_extend
        and block_H == 32
        and threads == 256
        and not pad_heads
    )
    use_compact_decode = (
        compact_smem
        and schedule == "decode"
        and block_H == 16
        and BI == 32
        and threads == 128
        and idx_blocks > 0
        and swa_blocks % G == 0
        and chunks % G == 0
        and not apply_q_rope
        and skip_inactive
    )
    # Q, the dequantized KV block and P in BF16, the raw record staging rows,
    # the slots, and reduction scratch.
    smem_bytes = (
        2 * (block_H * D + BI * D + block_H * BI)
        + swa_rows * SWA_RECORD_BYTES
        + 4 * slot_count
        + 2048
    )
    assert smem_bytes <= 99 * 1024, (
        f"block_H={block_H}, block_I={BI} needs ~{smem_bytes} B of shared memory; "
        "SM120 allows 99 KiB (use block_I=16 with block_H=64)"
    )

    @T.macro
    def gather_swa(SwaIndices, SwaLengths, row, first, count, slots, base):
        for i in T.Parallel(count):
            pos = first + i
            slot = SwaIndices[row, T.min(pos, swa_width - 1)]
            slots[base + i] = T.if_then_else(
                (pos < swa_width) & (pos < SwaLengths[row]) & (slot >= 0), slot, -1
            )

    @T.macro
    def gather_idx(
        IdxIndices, IdxLengths, IdxPageTable, row, first, count, slots, base
    ):
        # Map logical positions to physical slots through the row's page table.
        for i in T.Parallel(count):
            pos = first + i
            logical = IdxIndices[row, T.min(pos, idx_width - 1)]
            page = IdxPageTable[
                row, T.min(T.max(logical, 0) // idx_page_size, idx_pages - 1)
            ]
            slots[base + i] = T.if_then_else(
                (pos < idx_width) & (pos < IdxLengths[row]) & (logical >= 0),
                page * idx_page_size + logical % idx_page_size,
                -1,
            )

    @T.macro
    def load_copy_slots(chunk, slots, base, copy_slot):
        # Preload copy_slot from shared slots before waiting on the previous
        # cp.async group so shared-memory slot reads do not force an extra
        # barrier before issuing the next chunk's cp.async copies.
        is_swa = True if not idx_blocks else chunk < swa_blocks
        tx = T.get_thread_binding()
        if is_swa:
            swa_segs = SWA_RECORD_BYTES // 16
            for k in T.unroll(tilelang.cdiv(BI * swa_segs, threads)):
                copy_slot[k] = slots[
                    base + T.min((k * threads + tx) // swa_segs, BI - 1)
                ]
        else:
            idx_segs = IDX_RECORD_BYTES // 16
            for k in T.unroll(tilelang.cdiv(BI * idx_segs, threads)):
                copy_slot[k] = slots[
                    base + T.min((k * threads + tx) // idx_segs, BI - 1)
                ]

    @T.macro
    def issue_record_copy(
        Records, record_bytes, page_size, staged, segments, slot, e, valid
    ):
        """Issue one 16-byte cp.async record copy when valid is true."""
        # Invalid slots zero-fill staged via cp.async src-size 0 semantics; tail
        # out-of-range lanes target unused staging padding above row BI - 1.
        T.ptx_cp_async(
            T.access_ptr(staged[e // segments, e % segments * 16], "w", 16),
            T.access_ptr(
                Records[
                    T.max(slot, 0) // page_size,
                    T.max(slot, 0) % page_size * record_bytes
                    + e % segments * 16,
                ],
                "r",
                16,
            ),
            16,
            valid,
        )

    @T.macro
    def issue_stage_records(
        Records, record_bytes, page_size, staged, alloc_rows, copy_slot
    ):
        # cp.async each record into its exact-stride staging row, 16 bytes per
        # copy; masked entries are zero-filled, so they dequantize to zero.
        segments = record_bytes // 16
        total_elems = BI * segments
        full_iters = total_elems // threads
        tx = T.get_thread_binding()
        for k in T.unroll(full_iters):
            e = k * threads + tx
            issue_record_copy(
                Records, record_bytes, page_size, staged, segments,
                copy_slot[k], e, copy_slot[k] >= 0,
            )
        if total_elems % threads != 0:
            k = full_iters
            e = k * threads + tx
            if tilelang.cdiv(total_elems, threads) * threads <= alloc_rows * segments:
                issue_record_copy(
                    Records, record_bytes, page_size, staged, segments,
                    copy_slot[k], e, (e < total_elems) & (copy_slot[k] >= 0),
                )
            else:
                if e < total_elems:
                    issue_record_copy(
                        Records, record_bytes, page_size, staged, segments,
                        copy_slot[k], e, copy_slot[k] >= 0,
                    )
        T.ptx_commit_group()

    @T.macro
    def issue_stage_chunk(
        SwaRecords, IdxRecords, chunk, staged_swa, staged_idx, copy_slot
    ):
        # SWA-only layers compile without the indexed branch.
        is_swa = True if not idx_blocks else chunk < swa_blocks
        if is_swa:
            issue_stage_records(
                SwaRecords,
                SWA_RECORD_BYTES,
                swa_page_size,
                staged_swa,
                swa_rows,
                copy_slot,
            )
        else:
            issue_stage_records(
                IdxRecords,
                IDX_RECORD_BYTES,
                idx_page_size,
                staged_idx,
                idx_rows,
                copy_slot,
            )

    @T.macro
    def stage_chunk(
        SwaRecords,
        IdxRecords,
        chunk,
        slots,
        base,
        staged_swa,
        staged_idx,
        copy_slot,
    ):
        load_copy_slots(chunk, slots, base, copy_slot)
        issue_stage_chunk(
            SwaRecords, IdxRecords, chunk, staged_swa, staged_idx, copy_slot
        )

    from contextlib import suppress
    from pathlib import Path

    tl_cuda_dir = Path(tilelang.__file__).resolve().parent / "src/tl_templates/cuda"
    with suppress(OSError):
        fp4_h = tl_cuda_dir / "cuda_fp4.h"
        if fp4_h.is_file():
            fp4_txt = fp4_h.read_text()
            old_fp4 = (
                "TL_DEVICE __nv_bfloat162\n"
                "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
                "  float2 tmp = __tl_cvt_fp4x2_to_float2(src);\n"
                "  return __floats2bfloat162_rn(tmp.x, tmp.y);\n"
                "}"
            )
            if "cvt.rn.bf16x2.e2m1x2" not in fp4_txt and old_fp4 in fp4_txt:
                fp4_h.write_text(
                    fp4_txt.replace(
                        old_fp4,
                        "TL_DEVICE __nv_bfloat162\n"
                        "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
                        "#if (__CUDACC_VER_MAJOR__ > 13 ||                                              \\\n"
                        "     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) &&             \\\n"
                        "    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)\n"
                        "  uint16_t in_u16 = static_cast<uint16_t>(src);\n"
                        "  unsigned int out;\n"
                        "  asm volatile(\"{\\n\"\n"
                        "               \".reg .b8 byte0;\\n\"\n"
                        "               \"mov.b16 {byte0, _}, %1;\\n\"\n"
                        "               \"cvt.rn.bf16x2.e2m1x2 %0, byte0;\\n\"\n"
                        "               \"}\\n\"\n"
                        "               : \"=r\"(out)\n"
                        "               : \"h\"(in_u16));\n"
                        "  return *reinterpret_cast<__nv_bfloat162 *>(&out);\n"
                        "#else\n"
                        "  float2 tmp = __tl_cvt_fp4x2_to_float2(src);\n"
                        "  return __floats2bfloat162_rn(tmp.x, tmp.y);\n"
                        "#endif\n"
                        "}",
                    )
                )
        fp8_h = tl_cuda_dir / "cuda_fp8.h"
        if fp8_h.is_file():
            fp8_txt = fp8_h.read_text()
            old_fp8_elif = (
                "#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)\n"
                "  // fp8 -> half2, then two exact cvt.bf16.f16 (no fp32 detour).\n"
                "  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);\n"
                "  __nv_bfloat162_raw b;\n"
                "  asm(\"cvt.rn.bf16.f16 %0, %1;\" : \"=h\"(b.x) : \"h\"(h.x));\n"
                "  asm(\"cvt.rn.bf16.f16 %0, %1;\" : \"=h\"(b.y) : \"h\"(h.y));\n"
                "  return *reinterpret_cast<__nv_bfloat162 *>(&b);\n"
            )
            if old_fp8_elif in fp8_txt:
                fp8_h.write_text(fp8_txt.replace(old_fp8_elif, ""))

    @T.macro
    def dequant_swa(staged_swa, staged_swa_fp8, KV_shared):
        if BI == 32 and D == 512 and threads == 256:
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                wid = tx // 32
                lane = tx % 32
                d0 = wid * 64 + (lane % 4) * 16
                r_off = lane // 4
                for k in T.unroll(4):
                    i = k * 8 + r_off
                    scale = T.reinterpret(
                        T.shift_left(
                            T.cast(staged_swa[i, D + d0 // SWA_GROUP], T.uint16),
                            T.uint16(7),
                        ),
                        dtype,
                    )
                    for v in T.vectorized(16):
                        KV_shared[i, d0 + v] = (
                            T.cast(staged_swa_fp8[i, d0 + v], dtype) * scale
                        )
        else:
            assert (BI * D) % (threads * 8) == 0
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                for step in T.unroll(BI * D // (threads * 8)):
                    flat = (step * threads + tx) * 8
                    i = flat // D
                    d0 = flat % D
                    # UE8M0 scale 2^(e - 127), built from the exponent bits.
                    scale = T.reinterpret(
                        T.shift_left(
                            T.cast(staged_swa[i, D + d0 // SWA_GROUP], T.uint16),
                            T.uint16(7),
                        ),
                        dtype,
                    )
                    for v in T.vectorized(8):
                        KV_shared[i, d0 + v] = (
                            T.cast(staged_swa_fp8[i, d0 + v], dtype) * scale
                        )

    @T.macro
    def dequant_idx(staged_idx_fp8, staged_idx_fp4, KV_shared):
        if BI == 32 and D == 512 and threads == 256 and IDX_GROUP == 16:
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                wid = tx // 32
                lane = tx % 32
                d = wid * 64 + (lane % 4) * 16
                r_off = lane // 4
                for k in T.unroll(4):
                    i = k * 8 + r_off
                    scale = T.cast(
                        staged_idx_fp8[i, D // 2 + d // IDX_GROUP], dtype
                    )
                    for j in T.vectorized(16):
                        KV_shared[i, d + j] = (
                            T.cast(staged_idx_fp4[i, d + j], dtype) * scale
                        )
        elif (
            IDX_GROUP == 16
            and D % 16 == 0
            and (BI * D) % (threads * 16) == 0
        ):
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                for k in T.unroll(BI * D // (threads * 16)):
                    pos = (k * threads + tx) * 16
                    i = pos // D
                    d = pos % D
                    scale = T.cast(
                        staged_idx_fp8[i, D // 2 + d // IDX_GROUP], dtype
                    )
                    for j in T.vectorized(16):
                        KV_shared[i, d + j] = (
                            T.cast(staged_idx_fp4[i, d + j], dtype) * scale
                        )
        else:
            for i, d in T.Parallel(BI, D):
                scale = T.cast(staged_idx_fp8[i, D // 2 + d // IDX_GROUP], dtype)
                KV_shared[i, d] = T.cast(staged_idx_fp4[i, d], dtype) * scale

    @T.macro
    def dequant_chunk(
        chunk,
        staged_swa,
        staged_swa_fp8,
        staged_idx_fp8,
        staged_idx_fp4,
        KV_shared,
    ):
        is_swa = True if not idx_blocks else chunk < swa_blocks
        if is_swa:
            dequant_swa(staged_swa, staged_swa_fp8, KV_shared)
        else:
            dequant_idx(staged_idx_fp8, staged_idx_fp4, KV_shared)

    @T.macro
    def load_q(Q, row, h0, Q_shared, cs_shared=None):
        if pad_heads:
            for h, d in T.Parallel(block_H, D):
                Q_shared[h, d] = T.if_then_else(
                    h0 + h < heads, Q[row, T.min(h0 + h, heads - 1), d], 0
                )
        else:
            T.copy(Q[row, h0 : h0 + block_H, :], Q_shared)
        if apply_q_rope:
            T.sync_threads()
            for h, i in T.Parallel(block_H, half_rope):
                if not pad_heads or h0 + h < heads:
                    first = T.Cast(T.float32, Q_shared[h, NOPE_DIM + 2 * i])
                    second = T.Cast(T.float32, Q_shared[h, NOPE_DIM + 2 * i + 1])
                    cosine = cs_shared[i]
                    sine = cs_shared[half_rope + i]
                    Q_shared[h, NOPE_DIM + 2 * i] = T.Cast(
                        T.bfloat16, T.ieee_fmaf(first, cosine, -(second * sine))
                    )
                    Q_shared[h, NOPE_DIM + 2 * i + 1] = T.Cast(
                        T.bfloat16, T.ieee_fmaf(first, sine, second * cosine)
                    )
        T.sync_threads()

    @T.macro
    def issue_record_copy_off(
        Records, record_bytes, page_size, staged, row_off, segments, slot, e, valid
    ):
        T.ptx_cp_async(
            T.access_ptr(staged[row_off + e // segments, e % segments * 16], "w", 16),
            T.access_ptr(
                Records[
                    T.max(slot, 0) // page_size,
                    T.max(slot, 0) % page_size * record_bytes
                    + e % segments * 16,
                ],
                "r",
                16,
            ),
            16,
            valid,
        )

    @T.macro
    def load_idx_slots_fast(slots, base, copy_slot):
        tx = T.get_thread_binding()
        idx_segs = IDX_RECORD_BYTES // 16
        for k in T.unroll(tilelang.cdiv(BI * idx_segs, threads)):
            copy_slot[k] = slots[
                base + T.min((k * threads + tx) // idx_segs, BI - 1)
            ]

    @T.macro
    def issue_idx_staged(IdxRecords, staged_idx, stage_buf, copy_slot):
        tx = T.get_thread_binding()
        idx_segs = IDX_RECORD_BYTES // 16
        total_elems = BI * idx_segs
        full_iters = total_elems // threads
        row_off = stage_buf * BI
        for k in T.unroll(full_iters):
            e = k * threads + tx
            issue_record_copy_off(
                IdxRecords,
                IDX_RECORD_BYTES,
                idx_page_size,
                staged_idx,
                row_off,
                idx_segs,
                copy_slot[k],
                e,
                copy_slot[k] >= 0,
            )
        if total_elems % threads != 0:
            k = full_iters
            e = k * threads + tx
            if e < total_elems:
                issue_record_copy_off(
                    IdxRecords,
                    IDX_RECORD_BYTES,
                    idx_page_size,
                    staged_idx,
                    row_off,
                    idx_segs,
                    copy_slot[k],
                    e,
                    copy_slot[k] >= 0,
                )
        T.ptx_commit_group()

    @T.macro
    def dequant_idx_staged(staged_idx_fp8, staged_idx_fp4, KV_shared, stage_buf):
        row_off = stage_buf * BI
        if BI == 32 and D == 512 and threads == 256:
            # Map each warp across 8 rows x 4 16-elem groups (64 cols/warp) so
            # 32 lanes hit 32 distinct SMEM banks on both staged reads and
            # KV_shared stores (7.3x fewer bank conflicts, 0-ULP bit-exact).
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                wid = tx // 32
                lane = tx % 32
                d = wid * 64 + (lane % 4) * 16
                r_off = lane // 4
                for k in T.unroll(4):
                    i = k * 8 + r_off
                    scale = T.cast(
                        staged_idx_fp8[row_off + i, D // 2 + d // IDX_GROUP], dtype
                    )
                    for j in T.vectorized(16):
                        KV_shared[i, d + j] = (
                            T.cast(staged_idx_fp4[row_off + i, d + j], dtype) * scale
                        )
        elif BI == 32 and D == 512 and threads == 128:
            # Same 8-row x 4-group bank-conflict-free mapping for 4-warp TP4
            # extend CTAs (each warp covers 2 x 64-col halves = 128 cols).
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                wid = tx // 32
                lane = tx % 32
                r_off = lane // 4
                c_off = (lane % 4) * 16
                for half in T.unroll(2):
                    d = (wid * 2 + half) * 64 + c_off
                    for k in T.unroll(4):
                        i = k * 8 + r_off
                        scale = T.cast(
                            staged_idx_fp8[row_off + i, D // 2 + d // IDX_GROUP], dtype
                        )
                        for j in T.vectorized(16):
                            KV_shared[i, d + j] = (
                                T.cast(staged_idx_fp4[row_off + i, d + j], dtype)
                                * scale
                            )
        else:
            for tx in T.thread_binding(threads, thread="threadIdx.x"):
                for k in T.unroll(BI * D // (threads * 16)):
                    pos = (k * threads + tx) * 16
                    i = pos // D
                    d = pos % D
                    scale = T.cast(
                        staged_idx_fp8[row_off + i, D // 2 + d // IDX_GROUP], dtype
                    )
                    for j in T.vectorized(16):
                        KV_shared[i, d + j] = (
                            T.cast(staged_idx_fp4[row_off + i, d + j], dtype) * scale
                        )

    @T.macro
    def chunk_update_fast(
        Q_shared,
        KV_shared,
        slots,
        base,
        P_shared,
        acc_s,
        acc_g,
        m_g,
        l_g,
        m_prev,
        alpha,
        red_max_sh,
        red_sum_sh,
        is_first,
    ):
        """Exact-butterfly 4-barrier chunk update (bit-identical to ``chunk_update``)."""
        if use_smla4_qk:
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                "smla4_qk_softmax",
                T.address_of(Q_shared[0, 0]),
                T.address_of(KV_shared[0, 0]),
                T.address_of(slots[base]),
                T.address_of(P_shared[0, 0]),
                T.address_of(red_max_sh[0, 0]),
                T.address_of(red_sum_sh[0, 0]),
                T.address_of(red_sum_sh[1, 0]),
                T.address_of(red_sum_sh[2, 0]),
                T.float32(scale_log2),
                T.if_then_else(is_first, 1, 0),
                tx,
            )
            T.sync_threads()
            if not is_first:
                for h, d in T.Parallel(block_H, D):
                    acc_g[h, d] = T.fmul(acc_g[h, d], red_sum_sh[2, h])
            T.gemm(
                P_shared,
                KV_shared,
                acc_g,
                policy=T.GemmWarpPolicy.FullRow,
                clear_accum=is_first,
            )
        else:
            T.gemm(
                Q_shared,
                KV_shared,
                acc_s,
                transpose_B=True,
                policy=T.GemmWarpPolicy.FullRow,
                clear_accum=True,
            )
            for h, i in T.Parallel(block_H, BI):
                acc_s[h, i] = T.if_then_else(
                    slots[base + i] >= 0,
                    T.fmul(acc_s[h, i], scale_log2),
                    -T.infinity(accum_dtype),
                )
            if not is_first:
                T.copy(m_g, m_prev)
            for h, p in T.Parallel(block_H, BI // 2):
                vm = T.alloc_var(accum_dtype, init=-T.infinity(accum_dtype))
                for j in T.unroll(2):
                    vm = T.max(vm, acc_s[h, p * 2 + j])
                red_max_sh[h, p] = vm
            T.sync_threads()
            for h in T.Parallel(block_H):
                c4 = T.get_thread_binding() & 3
                v = T.max(
                    T.max(red_max_sh[h, c4], red_max_sh[h, c4 + 8]),
                    T.max(red_max_sh[h, c4 + 4], red_max_sh[h, c4 + 12]),
                )
                v = T.max(v, T.shfl_xor(v, 2))
                v = T.max(v, T.shfl_xor(v, 1))
                if is_first:
                    m_g[h] = v
                else:
                    m_g[h] = T.max(v, m_prev[h])
                    alpha[h] = T.if_then_else(
                        m_prev[h] == -T.infinity(accum_dtype),
                        0,
                        T.exp2(m_prev[h] - m_g[h]),
                    )
            for h, i in T.Parallel(block_H, BI):
                acc_s[h, i] = T.if_then_else(
                    acc_s[h, i] != -T.infinity(accum_dtype),
                    T.exp2(acc_s[h, i] - m_g[h]),
                    0,
                )
            for h, p in T.Parallel(block_H, BI // 2):
                vs = T.alloc_var(accum_dtype, init=0.0)
                for j in T.unroll(2):
                    vs = vs + acc_s[h, p * 2 + j]
                red_sum_sh[h, p] = vs
            T.copy(acc_s, P_shared)
            T.sync_threads()
            for h in T.Parallel(block_H):
                c4 = T.get_thread_binding() & 3
                r = (
                    (red_sum_sh[h, c4] + red_sum_sh[h, c4 + 4])
                    + red_sum_sh[h, c4 + 8]
                ) + red_sum_sh[h, c4 + 12]
                r = r + T.shfl_xor(r, 2)
                r = r + T.shfl_xor(r, 1)
                if is_first:
                    l_g[h] = r
                else:
                    l_g[h] = T.fma(l_g[h], alpha[h], r)
            if not is_first:
                for h, d in T.Parallel(block_H, D):
                    acc_g[h, d] = T.fmul(acc_g[h, d], alpha[h])
            T.gemm(
                P_shared,
                KV_shared,
                acc_g,
                policy=T.GemmWarpPolicy.FullRow,
                clear_accum=is_first,
            )

    @T.macro
    def chunk_update(
        Q_shared,
        KV_shared,
        slots,
        base,
        P_shared,
        acc_s,
        acc_g,
        m_g,
        l_g,
        m_prev,
        alpha,
        row_sum,
    ):
        """Add one chunk to the segment state (acc_g, m_g, l_g) of the block's heads."""
        T.gemm(
            Q_shared,
            KV_shared,
            acc_s,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=True,
        )
        for h, i in T.Parallel(block_H, BI):
            acc_s[h, i] = T.if_then_else(
                slots[base + i] >= 0,
                T.fmul(acc_s[h, i], scale_log2),
                -T.infinity(accum_dtype),
            )
        T.copy(m_g, m_prev)
        T.reduce_max(acc_s, m_g, dim=1, clear=True)
        for h in T.Parallel(block_H):
            m_g[h] = T.max(m_g[h], m_prev[h])
            # The state is empty until the first unmasked entry.
            alpha[h] = T.if_then_else(
                m_prev[h] == -T.infinity(accum_dtype), 0, T.exp2(m_prev[h] - m_g[h])
            )
        for h, i in T.Parallel(block_H, BI):
            acc_s[h, i] = T.if_then_else(
                acc_s[h, i] != -T.infinity(accum_dtype),
                T.exp2(acc_s[h, i] - m_g[h]),
                0,
            )
        T.reduce_sum(acc_s, row_sum, dim=1)
        for h in T.Parallel(block_H):
            l_g[h] = T.fma(l_g[h], alpha[h], row_sum[h])
        for h, d in T.Parallel(block_H, D):
            acc_g[h, d] = T.fmul(acc_g[h, d], alpha[h])
        T.copy(acc_s, P_shared)
        T.sync_threads()
        T.gemm(P_shared, KV_shared, acc_g, policy=T.GemmWarpPolicy.FullRow)
        T.sync_threads()

    @T.macro
    def clear_segment(acc_g, m_g, l_g):
        T.fill(acc_g, 0)
        T.fill(l_g, 0)
        T.fill(m_g, -T.infinity(accum_dtype))

    @T.macro
    def sink_log2(Sinks, h):
        return T.fmul(T.if_then_else(h < heads, Sinks[T.min(h, heads - 1)], 0), LOG2E)

    @T.macro
    def row_active(SwaLengths, IdxLengths, row):
        if not idx_blocks:
            return SwaLengths[row] > 0
        return (SwaLengths[row] > 0) | (IdxLengths[row] > 0)

    @T.macro
    def seg_active(seg, SwaLengths, IdxLengths, row):
        swa_active = (seg * G < swa_blocks) & (seg * G * BI < SwaLengths[row])
        if not idx_blocks:
            return swa_active
        idx_first = T.max(seg * G - swa_blocks, 0) * BI
        return swa_active | (
            (seg * G + G > swa_blocks)
            & (seg * G < chunks)
            & (idx_first < IdxLengths[row])
        )

    @T.macro
    def extend_body(
        Q,
        SwaRecords,
        SwaIndices,
        SwaLengths,
        IdxRecords,
        IdxIndices,
        IdxLengths,
        IdxPageTable,
        Sinks,
        Positions,
        CosSin,
        Output,
        OutputSf=None,
    ):
        with T.Kernel(head_blocks, rows, threads=threads) as (hb, row):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            P_shared = T.alloc_shared([block_H, BI], dtype)
            cs_shared = T.alloc_shared([ROPE_DIM], accum_dtype)
            # Raw records: SWA uses 576-byte padded rows when aliased with 2-stage
            # indexed staging (32 * 576 == 64 * 288 = 18432 B, zero extra SMEM)
            # so dequant_swa hits 32 distinct SMEM banks per warp; indexed views
            # the same buffer as 288-byte rows.
            swa_smem_stride = (
                576
                if (
                    use_fast_extend
                    and swa_rows == BI
                    and idx_rows * IDX_RECORD_BYTES >= swa_rows * 576
                )
                else SWA_RECORD_BYTES
            )
            staged_swa = T.alloc_shared([swa_rows, swa_smem_stride], T.uint8)
            staged_swa_fp8 = T.view(staged_swa, dtype=T.float8_e4m3fn)
            staged_idx = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.uint8)
            staged_idx_fp8 = T.view(
                staged_swa, [idx_rows, IDX_RECORD_BYTES], T.float8_e4m3fn
            )
            staged_idx_fp4 = T.view(
                staged_swa, [idx_rows, IDX_RECORD_BYTES * 2], T.float4_e2m1fn
            )
            slots = T.alloc_shared([slot_count], T.int32)
            if use_smla4_qk:
                T.import_source(_SMLA_4W_QK_HEADER)
                red_max_sh = T.alloc_shared([block_H, 20], accum_dtype)
                red_sum_sh = T.alloc_shared([3, block_H], accum_dtype)
            elif use_fast_extend:
                # Stride 20 (BI // 2 + 4): 8 rows x 4 cols per warp map to all 32
                # distinct SMEM banks (0 bank conflicts vs stride 17's 2-way conflict).
                red_max_sh = T.alloc_shared([block_H, 20], accum_dtype)
                red_sum_sh = T.alloc_shared([block_H, 20], accum_dtype)
            copy_slot = T.alloc_local([copies], T.int32)
            acc_s = T.alloc_fragment([block_H, BI], accum_dtype)
            acc_g = T.alloc_fragment([block_H, D], accum_dtype)
            acc_o = T.alloc_fragment([block_H, D], accum_dtype)
            m_g = T.alloc_fragment([block_H], accum_dtype)
            l_g = T.alloc_fragment([block_H], accum_dtype)
            m_prev = T.alloc_fragment([block_H], accum_dtype)
            alpha = T.alloc_fragment([block_H], accum_dtype)
            row_sum = T.alloc_fragment([block_H], accum_dtype)
            M = T.alloc_fragment([block_H], accum_dtype)
            L = T.alloc_fragment([block_H], accum_dtype)
            a = T.alloc_fragment([block_H], accum_dtype)
            b = T.alloc_fragment([block_H], accum_dtype)
            X = T.alloc_fragment([h_chunk * blocks_per_head, 32], accum_dtype)
            amax = T.alloc_fragment([h_chunk * blocks_per_head], accum_dtype)
            inv = T.alloc_fragment([h_chunk * blocks_per_head], accum_dtype)
            scale = T.alloc_fragment([h_chunk * blocks_per_head], accum_dtype)

            h0 = hb * block_H
            for h in T.Parallel(block_H):
                M[h] = sink_log2(Sinks, h0 + h)
            pos_ext = Positions[row]
            for i in T.Parallel(ROPE_DIM):
                cs_shared[i] = CosSin[pos_ext, i]

            pdl.chain()

            if row_active(SwaLengths, IdxLengths, row):
                # Resolve the row's slots once, so record copies never wait on index loads.
                gather_swa(SwaIndices, SwaLengths, row, 0, swa_blocks * BI, slots, 0)
                if idx_blocks:
                    gather_idx(
                        IdxIndices,
                        IdxLengths,
                        IdxPageTable,
                        row,
                        0,
                        idx_blocks * BI,
                        slots,
                        swa_blocks * BI,
                    )
                T.sync_threads()
                stage_chunk(
                    SwaRecords,
                    IdxRecords,
                    0,
                    slots,
                    0,
                    staged_swa,
                    staged_idx,
                    copy_slot,
                )
                if use_smla4_qk:
                    T.call_extern(
                        "handle",
                        "smla4_load_q_swiz",
                        T.address_of(Q[row, h0, 0]),
                        T.address_of(Q_shared[0, 0]),
                        T.get_thread_binding(),
                    )
                    if apply_q_rope:
                        T.sync_threads()
                        T.call_extern(
                            "handle",
                            "smla4_rope_q_swiz",
                            T.address_of(cs_shared[0]),
                            T.address_of(Q_shared[0, 0]),
                            T.get_thread_binding(),
                        )
                    T.sync_threads()
                else:
                    load_q(Q, row, h0, Q_shared, cs_shared)
                T.fill(acc_o, 0)
                T.fill(L, 1)

                active_segs = T.alloc_var(T.int32)
                active_end = T.alloc_var(T.int32)
                if idx_blocks and skip_inactive and swa_blocks % G == 0:
                    active_segs = (swa_blocks // G) + T.min(
                        tilelang.cdiv(T.max(IdxLengths[row], 0), G * BI),
                        segments - (swa_blocks // G),
                    )
                    active_end = T.min(active_segs * G, chunks)
                else:
                    active_segs = segments
                    active_end = chunks
                if use_fast_extend:
                    swa_segs = swa_blocks // G
                    swa_active_segs = T.min(active_segs, swa_segs)
                    # SWA segments 0..swa_active_segs-1, then prime 2-stage indexed cp.async.
                    for seg in T.serial(swa_active_segs):
                        for c in T.unroll(G):
                            chunk = seg * G + c
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_swa(staged_swa, staged_swa_fp8, KV_shared)
                            T.sync_threads()
                            if chunk + 1 < swa_active_segs * G:
                                stage_chunk(
                                    SwaRecords,
                                    IdxRecords,
                                    chunk + 1,
                                    slots,
                                    (chunk + 1) * BI,
                                    staged_swa,
                                    staged_idx,
                                    copy_slot,
                                )
                            elif (chunk + 1 == swa_blocks) & (active_end > swa_blocks):
                                load_idx_slots_fast(slots, swa_blocks * BI, copy_slot)
                                issue_idx_staged(IdxRecords, staged_idx, 0, copy_slot)
                                if swa_blocks + 1 < active_end:
                                    load_idx_slots_fast(
                                        slots, (swa_blocks + 1) * BI, copy_slot
                                    )
                                    issue_idx_staged(IdxRecords, staged_idx, 1, copy_slot)
                            chunk_update_fast(
                                Q_shared,
                                KV_shared,
                                slots,
                                chunk * BI,
                                P_shared,
                                acc_s,
                                acc_g,
                                m_g,
                                l_g,
                                m_prev,
                                alpha,
                                red_max_sh,
                                red_sum_sh,
                                c == 0,
                            )
                        for h in T.Parallel(block_H):
                            m_seg = red_sum_sh[0, h] if use_smla4_qk else m_g[h]
                            l_seg = red_sum_sh[1, h] if use_smla4_qk else l_g[h]
                            m_new = T.max(M[h], m_seg)
                            a[h] = T.exp2(M[h] - m_new)
                            b[h] = T.exp2(m_seg - m_new)
                            L[h] = T.fma(l_seg, b[h], T.fmul(L[h], a[h]))
                            M[h] = m_new
                        for h, d in T.Parallel(block_H, D):
                            acc_o[h, d] = T.fma(
                                acc_g[h, d], b[h], T.fmul(acc_o[h, d], a[h])
                            )

                    # Indexed segments swa_segs..active_segs-1: 2-stage double-buffered cp.async.
                    for seg in T.serial(swa_segs, active_segs):
                        for c in T.unroll(G):
                            chunk = seg * G + c
                            cur_buf = c % 2
                            if c < G - 1:
                                T.ptx_wait_group(1)
                            elif seg + 1 < active_segs:
                                T.ptx_wait_group(1)
                            else:
                                T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_idx_staged(
                                staged_idx_fp8, staged_idx_fp4, KV_shared, cur_buf
                            )
                            if c < G - 2:
                                load_idx_slots_fast(
                                    slots, (chunk + 2) * BI, copy_slot
                                )
                            elif seg + 1 < active_segs:
                                load_idx_slots_fast(
                                    slots, (chunk + 2) * BI, copy_slot
                                )
                            T.sync_threads()
                            if c < G - 2:
                                issue_idx_staged(
                                    IdxRecords, staged_idx, cur_buf, copy_slot
                                )
                            elif seg + 1 < active_segs:
                                issue_idx_staged(
                                    IdxRecords, staged_idx, cur_buf, copy_slot
                                )
                            chunk_update_fast(
                                Q_shared,
                                KV_shared,
                                slots,
                                chunk * BI,
                                P_shared,
                                acc_s,
                                acc_g,
                                m_g,
                                l_g,
                                m_prev,
                                alpha,
                                red_max_sh,
                                red_sum_sh,
                                c == 0,
                            )
                        for h in T.Parallel(block_H):
                            m_seg = red_sum_sh[0, h] if use_smla4_qk else m_g[h]
                            l_seg = red_sum_sh[1, h] if use_smla4_qk else l_g[h]
                            m_new = T.max(M[h], m_seg)
                            a[h] = T.exp2(M[h] - m_new)
                            b[h] = T.exp2(m_seg - m_new)
                            L[h] = T.fma(l_seg, b[h], T.fmul(L[h], a[h]))
                            M[h] = m_new
                        for h, d in T.Parallel(block_H, D):
                            acc_o[h, d] = T.fma(
                                acc_g[h, d], b[h], T.fmul(acc_o[h, d], a[h])
                            )
                else:
                    for seg in T.serial(active_segs):
                        clear_segment(acc_g, m_g, l_g)
                        for c in T.serial(G):
                            chunk = seg * G + c
                            if chunk < chunks:
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                dequant_chunk(
                                    chunk,
                                    staged_swa,
                                    staged_swa_fp8,
                                    staged_idx_fp8,
                                    staged_idx_fp4,
                                    KV_shared,
                                )
                                T.sync_threads()
                                # The next chunk's records load while this chunk computes.
                                if chunk + 1 < active_end:
                                    stage_chunk(
                                        SwaRecords,
                                        IdxRecords,
                                        chunk + 1,
                                        slots,
                                        (chunk + 1) * BI,
                                        staged_swa,
                                        staged_idx,
                                        copy_slot,
                                    )
                                chunk_update(
                                    Q_shared,
                                    KV_shared,
                                    slots,
                                    chunk * BI,
                                    P_shared,
                                    acc_s,
                                    acc_g,
                                    m_g,
                                    l_g,
                                    m_prev,
                                    alpha,
                                    row_sum,
                                )
                        # Fold the segment into the running state, as the decode merge does,
                        # in the form no constant can change (see FOLD below).
                        for h in T.Parallel(block_H):
                            m_seg = red_sum_sh[0, h] if use_smla4_qk else m_g[h]
                            l_seg = red_sum_sh[1, h] if use_smla4_qk else l_g[h]
                            m_new = T.max(M[h], m_seg)
                            a[h] = T.exp2(M[h] - m_new)
                            b[h] = T.exp2(m_seg - m_new)
                            L[h] = T.fma(l_seg, b[h], T.fmul(L[h], a[h]))
                            M[h] = m_new
                        for h, d in T.Parallel(block_H, D):
                            acc_o[h, d] = T.fma(
                                acc_g[h, d], b[h], T.fmul(acc_o[h, d], a[h])
                            )

                for h in T.Parallel(block_H):
                    L[h] = 1.0 / L[h]
                # WO-A's input, staged in Q_shared once every warp is done with Q.
                T.sync_threads()
                for h, d in T.Parallel(block_H, D):
                    Q_shared[h, d ^ ((h & 7) << 3)] = T.fmul(acc_o[h, d], L[h])
                T.sync_threads()
                for h, i in T.Parallel(block_H, half_rope):
                    if h0 + h < heads:
                        c0 = (((NOPE_DIM + 2 * i) // 8) ^ (h & 7)) * 8 + ((2 * i) % 8)
                        first = T.Cast(T.float32, Q_shared[h, c0])
                        second = T.Cast(T.float32, Q_shared[h, c0 + 1])
                        cosine = cs_shared[i]
                        sine = cs_shared[half_rope + i]
                        r0 = T.Cast(
                            T.bfloat16, T.ieee_fmaf(first, cosine, second * sine)
                        )
                        r1 = T.Cast(
                            T.bfloat16, T.ieee_fmaf(first, -sine, second * cosine)
                        )
                        Q_shared[h, c0] = r0
                        Q_shared[h, c0 + 1] = r1
                T.sync_threads()
                for h_step in T.serial(block_H // h_chunk):
                    h_base = h_step * h_chunk
                    if h0 + h_base < heads:
                        for r, e in T.Parallel(h_chunk * blocks_per_head, 32):
                            hh_l = h_base + r // blocks_per_head
                            blk8 = (((r % blocks_per_head) * 4 + (e // 8)) ^ (hh_l & 7)) * 8
                            X[r, e] = T.Cast(
                                T.float32,
                                Q_shared[hh_l, blk8 + (e % 8)],
                            )
                        T.reduce_absmax(X, amax, dim=1)
                        for r in T.Parallel(h_chunk * blocks_per_head):
                            floored = T.max(amax[r], T.float32(_AMAX_FLOOR))
                            bits = T.reinterpret(
                                floored * T.float32(_FP8_MAX_INV), T.uint32
                            )
                            biased = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
                            exponent = T.Cast(T.int32, biased) - 127
                            inv[r] = T.reinterpret(
                                T.Cast(T.uint32, 127 - exponent) << 23, T.float32
                            )
                            if emit_mxfp8:
                                hh = h0 + h_base + r // blocks_per_head
                                if hh < heads:
                                    OutputSf[row, hh, r % blocks_per_head] = T.Cast(
                                        T.uint8, biased
                                    )
                            else:
                                scale[r] = T.reinterpret(
                                    T.Cast(T.uint32, 127 + exponent) << 23, T.float32
                                )
                        for r, e in T.Parallel(h_chunk * blocks_per_head, 32):
                            hh = h0 + h_base + r // blocks_per_head
                            if hh < heads:
                                if emit_mxfp8:
                                    Output[row, hh, (r % blocks_per_head) * 32 + e] = (
                                        T.Cast(T.float8_e4m3fn, X[r, e] * inv[r])
                                    )
                                else:
                                    Output[row, hh, (r % blocks_per_head) * 32 + e] = (
                                        T.Cast(
                                            T.bfloat16,
                                            T.Cast(
                                                T.float32,
                                                T.Cast(
                                                    T.float8_e4m3fn, X[r, e] * inv[r]
                                                ),
                                            )
                                            * scale[r],
                                        )
                                    )
            else:
                for h, d in T.Parallel(block_H, D):
                    if h0 + h < heads:
                        Output[row, h0 + h, d] = 0
                if emit_mxfp8:
                    for h, b in T.Parallel(block_H, blocks_per_head):
                        if h0 + h < heads:
                            OutputSf[row, h0 + h, b] = 0

    @T.macro
    def decode_body(
        Q,
        SwaRecords,
        SwaIndices,
        SwaLengths,
        IdxRecords,
        IdxIndices,
        IdxLengths,
        IdxPageTable,
        Sinks,
        Positions,
        CosSin,
        Partial,
        PartialStats,
        Output,
        OutputSf=None,
    ):
        with T.Kernel(segments, head_blocks, rows, threads=threads) as (seg, hb, row):
            pdl.chain()
            h0 = hb * block_H
            if use_compact_decode:
                # 50,176 B SMEM (Q 16 KiB + KV 32 KiB + P 1 KiB) -> 2 CTAs/SM on GB10.
                # Raw records stage into the trailing 12 rows of KV_shared (12,288 B >= 9,216 B
                # indexed / 8,448 B half-SWA) while those 12 rows spill to 24-reg tail_bf16.
                swa_segs = SWA_RECORD_BYTES // 16
                swa_half_rows = BI // 2
                idx_segs = IDX_RECORD_BYTES // 16
                tail_start_row = 20
                tail_rows = BI - tail_start_row
                tail_byte_off = tail_start_row * D * 2

                Q_shared = T.alloc_shared([block_H, D], dtype)
                KV_shared = T.alloc_shared([BI, D], dtype)
                kv_u8 = T.view(KV_shared, [BI * D * 2], T.uint8)
                kv_fp8 = T.view(KV_shared, [BI * D * 2], T.float8_e4m3fn)
                kv_fp4 = T.view(KV_shared, [BI * D * 4], T.float4_e2m1fn)
                P_shared = T.alloc_shared([block_H, BI], dtype)
                P_slots = T.view(P_shared, [256], T.int32)
                red_f32 = T.view(P_shared, [block_H, BI // 2], accum_dtype)
                my_slot = T.alloc_var(T.int32)
                m_g = T.alloc_fragment([block_H], accum_dtype)
                l_g = T.alloc_fragment([block_H], accum_dtype)
                m_prev = T.alloc_fragment([block_H], accum_dtype)
                alpha = T.alloc_fragment([block_H], accum_dtype)
                acc_s = T.alloc_fragment([block_H, BI], accum_dtype)
                acc_g = T.alloc_fragment([block_H, D], accum_dtype)
                tail_bf16 = T.alloc_local([tail_rows * D // threads], dtype)

                if seg_active(seg, SwaLengths, IdxLengths, row):
                    tx = T.get_thread_binding()
                    if seg * G < swa_blocks:
                        pos = seg * G * BI + tx
                        slot_s = SwaIndices[row, T.min(pos, swa_width - 1)]
                        my_slot = T.if_then_else(
                            (pos < swa_width) & (pos < SwaLengths[row]) & (slot_s >= 0),
                            slot_s,
                            -1,
                        )
                    else:
                        pos = (seg * G - swa_blocks) * BI + tx
                        logical = IdxIndices[row, T.min(pos, idx_width - 1)]
                        page = IdxPageTable[
                            row,
                            T.min(T.max(logical, 0) // idx_page_size, idx_pages - 1),
                        ]
                        my_slot = T.if_then_else(
                            (pos < idx_width)
                            & (pos < IdxLengths[row])
                            & (logical >= 0),
                            page * idx_page_size + logical % idx_page_size,
                            -1,
                        )
                    P_slots[tx] = my_slot
                    load_q(Q, row, h0, Q_shared)
                    clear_segment(acc_g, m_g, l_g)
                    for c in T.serial(G):
                        chunk = seg * G + c
                        if c > 0:
                            P_slots[tx] = my_slot
                        T.sync_threads()
                        if chunk < swa_blocks:
                            total_s = swa_half_rows * swa_segs
                            for k in T.unroll(total_s // threads):
                                e = k * threads + tx
                                s = P_slots[c * BI + e // swa_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e // swa_segs) * SWA_RECORD_BYTES
                                            + (e % swa_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        SwaRecords[
                                            T.max(s, 0) // swa_page_size,
                                            T.max(s, 0)
                                            % swa_page_size
                                            * SWA_RECORD_BYTES
                                            + (e % swa_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            e_rem = (total_s // threads) * threads + tx
                            if e_rem < total_s:
                                s = P_slots[c * BI + e_rem // swa_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e_rem // swa_segs) * SWA_RECORD_BYTES
                                            + (e_rem % swa_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        SwaRecords[
                                            T.max(s, 0) // swa_page_size,
                                            T.max(s, 0)
                                            % swa_page_size
                                            * SWA_RECORD_BYTES
                                            + (e_rem % swa_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            for step in T.unroll(swa_half_rows * D // (threads * 8)):
                                flat = (step * threads + tx) * 8
                                i = flat // D
                                d0 = flat % D
                                bo = tail_byte_off + i * SWA_RECORD_BYTES
                                sc = T.reinterpret(
                                    T.shift_left(
                                        T.cast(kv_u8[bo + D + d0 // SWA_GROUP], T.uint16),
                                        T.uint16(7),
                                    ),
                                    dtype,
                                )
                                for v in T.vectorized(8):
                                    KV_shared[i, d0 + v] = (
                                        T.cast(kv_fp8[bo + d0 + v], dtype) * sc
                                    )
                            T.sync_threads()
                            for k in T.unroll(total_s // threads):
                                e = k * threads + tx
                                s = P_slots[c * BI + swa_half_rows + e // swa_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e // swa_segs) * SWA_RECORD_BYTES
                                            + (e % swa_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        SwaRecords[
                                            T.max(s, 0) // swa_page_size,
                                            T.max(s, 0)
                                            % swa_page_size
                                            * SWA_RECORD_BYTES
                                            + (e % swa_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            if e_rem < total_s:
                                s = P_slots[c * BI + swa_half_rows + e_rem // swa_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e_rem // swa_segs) * SWA_RECORD_BYTES
                                            + (e_rem % swa_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        SwaRecords[
                                            T.max(s, 0) // swa_page_size,
                                            T.max(s, 0)
                                            % swa_page_size
                                            * SWA_RECORD_BYTES
                                            + (e_rem % swa_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            for step in T.unroll(4 * D // (threads * 8)):
                                flat = (step * threads + tx) * 8
                                i = flat // D
                                d0 = flat % D
                                bo = tail_byte_off + i * SWA_RECORD_BYTES
                                sc = T.reinterpret(
                                    T.shift_left(
                                        T.cast(kv_u8[bo + D + d0 // SWA_GROUP], T.uint16),
                                        T.uint16(7),
                                    ),
                                    dtype,
                                )
                                for v in T.vectorized(8):
                                    KV_shared[16 + i, d0 + v] = (
                                        T.cast(kv_fp8[bo + d0 + v], dtype) * sc
                                    )
                            for step in T.unroll(tail_rows * D // (threads * 8)):
                                flat = (step * threads + tx) * 8
                                i = flat // D
                                d0 = flat % D
                                bo = tail_byte_off + (4 + i) * SWA_RECORD_BYTES
                                sc = T.reinterpret(
                                    T.shift_left(
                                        T.cast(kv_u8[bo + D + d0 // SWA_GROUP], T.uint16),
                                        T.uint16(7),
                                    ),
                                    dtype,
                                )
                                for v in T.vectorized(8):
                                    tail_bf16[step * 8 + v] = (
                                        T.cast(kv_fp8[bo + d0 + v], dtype) * sc
                                    )
                            T.sync_threads()
                            for step in T.unroll(tail_rows * D // (threads * 8)):
                                flat = (step * threads + tx) * 8
                                i = flat // D
                                d0 = flat % D
                                for v in T.vectorized(8):
                                    KV_shared[tail_start_row + i, d0 + v] = tail_bf16[
                                        step * 8 + v
                                    ]
                            T.sync_threads()
                        else:
                            total_i = BI * idx_segs
                            for k in T.unroll(total_i // threads):
                                e = k * threads + tx
                                s = P_slots[c * BI + e // idx_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e // idx_segs) * IDX_RECORD_BYTES
                                            + (e % idx_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        IdxRecords[
                                            T.max(s, 0) // idx_page_size,
                                            T.max(s, 0)
                                            % idx_page_size
                                            * IDX_RECORD_BYTES
                                            + (e % idx_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            e_rem = (total_i // threads) * threads + tx
                            if e_rem < total_i:
                                s = P_slots[c * BI + e_rem // idx_segs]
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        kv_u8[
                                            tail_byte_off
                                            + (e_rem // idx_segs) * IDX_RECORD_BYTES
                                            + (e_rem % idx_segs) * 16
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        IdxRecords[
                                            T.max(s, 0) // idx_page_size,
                                            T.max(s, 0)
                                            % idx_page_size
                                            * IDX_RECORD_BYTES
                                            + (e_rem % idx_segs) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    s >= 0,
                                )
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            for k in T.unroll(tail_start_row * D // (threads * 16)):
                                pos = (k * threads + tx) * 16
                                i = pos // D
                                d = pos % D
                                bo = tail_byte_off + i * IDX_RECORD_BYTES
                                sc = T.cast(kv_fp8[bo + D // 2 + d // IDX_GROUP], dtype)
                                for j in T.vectorized(16):
                                    KV_shared[i, d + j] = (
                                        T.cast(kv_fp4[bo * 2 + d + j], dtype) * sc
                                    )
                            for k in T.unroll(tail_rows * D // (threads * 16)):
                                pos = (k * threads + tx) * 16
                                i = pos // D
                                d = pos % D
                                bo = tail_byte_off + (tail_start_row + i) * IDX_RECORD_BYTES
                                sc = T.cast(kv_fp8[bo + D // 2 + d // IDX_GROUP], dtype)
                                for j in T.vectorized(16):
                                    tail_bf16[k * 16 + j] = (
                                        T.cast(kv_fp4[bo * 2 + d + j], dtype) * sc
                                    )
                            T.sync_threads()
                            for k in T.unroll(tail_rows * D // (threads * 16)):
                                pos = (k * threads + tx) * 16
                                i = pos // D
                                d = pos % D
                                for j in T.vectorized(16):
                                    KV_shared[tail_start_row + i, d + j] = tail_bf16[
                                        k * 16 + j
                                    ]
                            T.sync_threads()
                        T.gemm(
                            Q_shared,
                            KV_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=True,
                        )
                        for h, i in T.Parallel(block_H, BI):
                            acc_s[h, i] = T.if_then_else(
                                P_slots[c * BI + i] >= 0,
                                T.fmul(acc_s[h, i], scale_log2),
                                -T.infinity(accum_dtype),
                            )
                        T.sync_threads()
                        T.copy(m_g, m_prev)
                        for h, p in T.Parallel(block_H, BI // 2):
                            vm = T.alloc_var(accum_dtype, init=-T.infinity(accum_dtype))
                            for j in T.unroll(2):
                                vm = T.max(vm, acc_s[h, p * 2 + j])
                            red_f32[h, p] = vm
                        T.sync_threads()
                        for h in T.Parallel(block_H):
                            c4 = T.get_thread_binding() & 3
                            v = T.max(
                                T.max(
                                    T.max(red_f32[h, c4], red_f32[h, c4 + 4]),
                                    red_f32[h, c4 + 8],
                                ),
                                red_f32[h, c4 + 12],
                            )
                            v = T.max(v, T.shfl_xor(v, 2))
                            v = T.max(v, T.shfl_xor(v, 1))
                            m_g[h] = T.max(v, m_prev[h])
                            alpha[h] = T.if_then_else(
                                m_prev[h] == -T.infinity(accum_dtype),
                                0,
                                T.exp2(m_prev[h] - m_g[h]),
                            )
                        for h, i in T.Parallel(block_H, BI):
                            acc_s[h, i] = T.if_then_else(
                                acc_s[h, i] != -T.infinity(accum_dtype),
                                T.exp2(acc_s[h, i] - m_g[h]),
                                0,
                            )
                        T.sync_threads()
                        for h, p in T.Parallel(block_H, BI // 2):
                            vs = T.alloc_var(accum_dtype, init=0.0)
                            for j in T.unroll(2):
                                vs = vs + acc_s[h, p * 2 + j]
                            red_f32[h, p] = vs
                        T.sync_threads()
                        for h in T.Parallel(block_H):
                            c4 = T.get_thread_binding() & 3
                            r = (
                                (red_f32[h, c4] + red_f32[h, c4 + 4])
                                + red_f32[h, c4 + 8]
                            ) + red_f32[h, c4 + 12]
                            r = r + T.shfl_xor(r, 2)
                            r = r + T.shfl_xor(r, 1)
                            l_g[h] = T.fma(l_g[h], alpha[h], r)
                        T.sync_threads()
                        for h, d in T.Parallel(block_H, D):
                            acc_g[h, d] = T.fmul(acc_g[h, d], alpha[h])
                        T.copy(acc_s, P_shared)
                        T.sync_threads()
                        T.gemm(
                            P_shared,
                            KV_shared,
                            acc_g,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.sync_threads()
                    for h, d in T.Parallel(block_H, D):
                        if h0 + h < heads:
                            Partial[row, seg, h0 + h, d] = acc_g[h, d]
                    for h in T.Parallel(block_H):
                        if h0 + h < heads:
                            PartialStats[row, seg, h0 + h, 0] = m_g[h]
                            PartialStats[row, seg, h0 + h, 1] = l_g[h]
                else:
                    for h in T.Parallel(block_H):
                        if h0 + h < heads:
                            PartialStats[row, seg, h0 + h, 0] = -T.infinity(accum_dtype)
                            PartialStats[row, seg, h0 + h, 1] = T.Cast(accum_dtype, 0)
            else:
                Q_shared = T.alloc_shared([block_H, D], dtype)
                KV_shared = T.alloc_shared([BI, D], dtype)
                P_shared = T.alloc_shared([block_H, BI], dtype)
                staged_swa = T.alloc_shared([swa_rows, SWA_RECORD_BYTES], T.uint8)
                staged_swa_fp8 = T.view(staged_swa, dtype=T.float8_e4m3fn)
                staged_idx = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.uint8)
                staged_idx_fp8 = T.view(
                    staged_swa, [idx_rows, IDX_RECORD_BYTES], T.float8_e4m3fn
                )
                staged_idx_fp4 = T.view(
                    staged_swa, [idx_rows, IDX_RECORD_BYTES * 2], T.float4_e2m1fn
                )
                slots = T.alloc_shared([slot_count], T.int32)
                copy_slot = T.alloc_local([copies], T.int32)
                acc_s = T.alloc_fragment([block_H, BI], accum_dtype)
                acc_g = T.alloc_fragment([block_H, D], accum_dtype)
                m_g = T.alloc_fragment([block_H], accum_dtype)
                l_g = T.alloc_fragment([block_H], accum_dtype)
                m_prev = T.alloc_fragment([block_H], accum_dtype)
                alpha = T.alloc_fragment([block_H], accum_dtype)
                row_sum = T.alloc_fragment([block_H], accum_dtype)

                if not skip_inactive or seg_active(seg, SwaLengths, IdxLengths, row):
                    if not idx_blocks:
                        gather_swa(
                            SwaIndices, SwaLengths, row, seg * G * BI, G * BI, slots, 0
                        )
                    elif swa_blocks % G == 0:
                        if seg * G < swa_blocks:
                            gather_swa(
                                SwaIndices,
                                SwaLengths,
                                row,
                                seg * G * BI,
                                G * BI,
                                slots,
                                0,
                            )
                        else:
                            gather_idx(
                                IdxIndices,
                                IdxLengths,
                                IdxPageTable,
                                row,
                                (seg * G - swa_blocks) * BI,
                                G * BI,
                                slots,
                                0,
                            )
                    else:
                        for c in T.serial(G):
                            chunk = seg * G + c
                            if chunk < swa_blocks:
                                gather_swa(
                                    SwaIndices,
                                    SwaLengths,
                                    row,
                                    chunk * BI,
                                    BI,
                                    slots,
                                    c * BI,
                                )
                            elif chunk < chunks:
                                gather_idx(
                                    IdxIndices,
                                    IdxLengths,
                                    IdxPageTable,
                                    row,
                                    (chunk - swa_blocks) * BI,
                                    BI,
                                    slots,
                                    c * BI,
                                )
                    T.sync_threads()
                    stage_chunk(
                        SwaRecords,
                        IdxRecords,
                        seg * G,
                        slots,
                        0,
                        staged_swa,
                        staged_idx,
                        copy_slot,
                    )
                    load_q(Q, row, h0, Q_shared)
                    clear_segment(acc_g, m_g, l_g)
                    for c in T.serial(G):
                        chunk = seg * G + c
                        if chunk < chunks:
                            if (c + 1 < G) & (chunk + 1 < chunks):
                                load_copy_slots(
                                    chunk + 1, slots, (c + 1) * BI, copy_slot
                                )
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_chunk(
                                chunk,
                                staged_swa,
                                staged_swa_fp8,
                                staged_idx_fp8,
                                staged_idx_fp4,
                                KV_shared,
                            )
                            T.sync_threads()
                            if (c + 1 < G) & (chunk + 1 < chunks):
                                issue_stage_chunk(
                                    SwaRecords,
                                    IdxRecords,
                                    chunk + 1,
                                    staged_swa,
                                    staged_idx,
                                    copy_slot,
                                )
                            chunk_update(
                                Q_shared,
                                KV_shared,
                                slots,
                                c * BI,
                                P_shared,
                                acc_s,
                                acc_g,
                                m_g,
                                l_g,
                                m_prev,
                                alpha,
                                row_sum,
                            )
                    for h, d in T.Parallel(block_H, D):
                        if h0 + h < heads:
                            Partial[row, seg, h0 + h, d] = acc_g[h, d]
                    for h in T.Parallel(block_H):
                        if h0 + h < heads:
                            PartialStats[row, seg, h0 + h, 0] = m_g[h]
                            PartialStats[row, seg, h0 + h, 1] = l_g[h]
                else:
                    for h in T.Parallel(block_H):
                        if h0 + h < heads:
                            PartialStats[row, seg, h0 + h, 0] = -T.infinity(accum_dtype)
                            PartialStats[row, seg, h0 + h, 1] = T.Cast(accum_dtype, 0)

        # Fold the segment partials in order from the sink; store WO-A's input.
        with T.Kernel(heads, rows, threads=128) as (hc, rc):
            o = T.alloc_fragment([D], accum_dtype)
            O_shared = T.alloc_shared([1, D], dtype)
            cs_shared = T.alloc_shared([ROPE_DIM], accum_dtype)
            X = T.alloc_fragment([D // 32, 32], accum_dtype)
            amax = T.alloc_fragment([D // 32], accum_dtype)
            inv = T.alloc_fragment([D // 32], accum_dtype)
            scale = T.alloc_fragment([D // 32], accum_dtype)
            M = T.alloc_var(accum_dtype)
            L = T.alloc_var(accum_dtype)
            a = T.alloc_var(accum_dtype)
            b = T.alloc_var(accum_dtype)
            m_new = T.alloc_var(accum_dtype)

            M = sink_log2(Sinks, hc)
            pos_dec = Positions[rc]
            for i in T.Parallel(ROPE_DIM):
                cs_shared[i] = CosSin[pos_dec, i]
            L = 1.0
            T.clear(o)
            pdl.chain()
            if not skip_inactive or row_active(SwaLengths, IdxLengths, rc):
                for c in T.unroll(segments):
                    m_new = T.max(M, PartialStats[rc, c, hc, 0])
                    a = T.exp2(M - m_new)
                    b = T.exp2(PartialStats[rc, c, hc, 0] - m_new)
                    L = T.fma(PartialStats[rc, c, hc, 1], b, T.fmul(L, a))
                    M = m_new
                    if not skip_inactive or PartialStats[rc, c, hc, 1] > 0:
                        for d in T.Parallel(D):
                            o[d] = T.fma(Partial[rc, c, hc, d], b, T.fmul(o[d], a))
                L = 1.0 / L
                for d in T.Parallel(D):
                    O_shared[0, d] = T.fmul(o[d], L)
                T.sync_threads()
                if emit_mxfp8:
                    wo_input_mxfp8(
                        O_shared, cs_shared, X, amax, inv, Output, OutputSf, rc, hc
                    )
                else:
                    wo_input(O_shared, 1, None, cs_shared, X, amax, inv, scale)
                    T.sync_threads()
                    for d in T.Parallel(D):
                        Output[rc, hc, d] = O_shared[0, d]
            else:
                for d in T.Parallel(D):
                    Output[rc, hc, d] = 0
                if emit_mxfp8:
                    for b in T.Parallel(blocks_per_head):
                        OutputSf[rc, hc, b] = 0

    out_dtype = T.float8_e4m3fn if emit_mxfp8 else dtype
    # SWA-only layers (idx_width == 0) compile without the indexed tensors.
    if schedule == "extend":
        if emit_mxfp8:
            if idx_blocks:

                @T.prim_func
                def sparse_mla(
                    Q: T.Tensor([rows, heads, D], dtype),
                    SwaRecords: T.StridedTensor(
                        [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
                    ),
                    SwaIndices: T.Tensor([rows, swa_width], T.int32),
                    SwaLengths: T.Tensor([rows], T.int32),
                    IdxRecords: T.StridedTensor(
                        [idx_pool, idx_bytes], [idx_stride, 1], T.uint8
                    ),
                    IdxIndices: T.Tensor([rows, idx_width], T.int32),
                    IdxLengths: T.Tensor([rows], T.int32),
                    IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                    Sinks: T.Tensor([heads], accum_dtype),
                    Positions: T.Tensor([rows], T.int64),
                    CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                    Output: T.Tensor([rows, heads, D], out_dtype),
                    OutputSf: T.Tensor([rows, heads, blocks_per_head], T.uint8),
                ):
                    extend_body(
                        Q,
                        SwaRecords,
                        SwaIndices,
                        SwaLengths,
                        IdxRecords,
                        IdxIndices,
                        IdxLengths,
                        IdxPageTable,
                        Sinks,
                        Positions,
                        CosSin,
                        Output,
                        OutputSf,
                    )

                return sparse_mla

            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor(
                    [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
                ),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Output: T.Tensor([rows, heads, D], out_dtype),
                OutputSf: T.Tensor([rows, heads, blocks_per_head], T.uint8),
            ):
                extend_body(
                    Q,
                    SwaRecords,
                    SwaIndices,
                    SwaLengths,
                    None,
                    None,
                    None,
                    None,
                    Sinks,
                    Positions,
                    CosSin,
                    Output,
                    OutputSf,
                )

            return sparse_mla
        if idx_blocks:

            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor(
                    [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
                ),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                IdxRecords: T.StridedTensor(
                    [idx_pool, idx_bytes], [idx_stride, 1], T.uint8
                ),
                IdxIndices: T.Tensor([rows, idx_width], T.int32),
                IdxLengths: T.Tensor([rows], T.int32),
                IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Output: T.Tensor([rows, heads, D], dtype),
            ):
                extend_body(
                    Q,
                    SwaRecords,
                    SwaIndices,
                    SwaLengths,
                    IdxRecords,
                    IdxIndices,
                    IdxLengths,
                    IdxPageTable,
                    Sinks,
                    Positions,
                    CosSin,
                    Output,
                )

            return sparse_mla

        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor(
                [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
            ),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Output: T.Tensor([rows, heads, D], dtype),
        ):
            extend_body(
                Q,
                SwaRecords,
                SwaIndices,
                SwaLengths,
                None,
                None,
                None,
                None,
                Sinks,
                Positions,
                CosSin,
                Output,
            )

        return sparse_mla

    if emit_mxfp8:
        if idx_blocks:

            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor(
                    [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
                ),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                IdxRecords: T.StridedTensor(
                    [idx_pool, idx_bytes], [idx_stride, 1], T.uint8
                ),
                IdxIndices: T.Tensor([rows, idx_width], T.int32),
                IdxLengths: T.Tensor([rows], T.int32),
                IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
                PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
                Output: T.Tensor([rows, heads, D], out_dtype),
                OutputSf: T.Tensor([rows, heads, blocks_per_head], T.uint8),
            ):
                decode_body(
                    Q,
                    SwaRecords,
                    SwaIndices,
                    SwaLengths,
                    IdxRecords,
                    IdxIndices,
                    IdxLengths,
                    IdxPageTable,
                    Sinks,
                    Positions,
                    CosSin,
                    Partial,
                    PartialStats,
                    Output,
                    OutputSf,
                )

            return sparse_mla

        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor(
                [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
            ),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
            PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
            Output: T.Tensor([rows, heads, D], out_dtype),
            OutputSf: T.Tensor([rows, heads, blocks_per_head], T.uint8),
        ):
            decode_body(
                Q,
                SwaRecords,
                SwaIndices,
                SwaLengths,
                None,
                None,
                None,
                None,
                Sinks,
                Positions,
                CosSin,
                Partial,
                PartialStats,
                Output,
                OutputSf,
            )

        return sparse_mla

    if idx_blocks:

        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor(
                [swa_pool, swa_bytes], [swa_stride, 1], T.uint8
            ),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            IdxRecords: T.StridedTensor(
                [idx_pool, idx_bytes], [idx_stride, 1], T.uint8
            ),
            IdxIndices: T.Tensor([rows, idx_width], T.int32),
            IdxLengths: T.Tensor([rows], T.int32),
            IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
            PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
            Output: T.Tensor([rows, heads, D], dtype),
        ):
            decode_body(
                Q,
                SwaRecords,
                SwaIndices,
                SwaLengths,
                IdxRecords,
                IdxIndices,
                IdxLengths,
                IdxPageTable,
                Sinks,
                Positions,
                CosSin,
                Partial,
                PartialStats,
                Output,
            )

        return sparse_mla

    @T.prim_func
    def sparse_mla(
        Q: T.Tensor([rows, heads, D], dtype),
        SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
        SwaIndices: T.Tensor([rows, swa_width], T.int32),
        SwaLengths: T.Tensor([rows], T.int32),
        Sinks: T.Tensor([heads], accum_dtype),
        Positions: T.Tensor([rows], T.int64),
        CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
        Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
        PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
        Output: T.Tensor([rows, heads, D], dtype),
    ):
        decode_body(
            Q,
            SwaRecords,
            SwaIndices,
            SwaLengths,
            None,
            None,
            None,
            None,
            Sinks,
            Positions,
            CosSin,
            Partial,
            PartialStats,
            Output,
        )

    return sparse_mla


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def sparse_mla_fwd_v41_tp8_transposed(
    heads: int,
    swa_width: int,
    idx_width: int,
    idx_page_size: int = 64,
    schedule: str = "extend",
    sm_scale: float = HEAD_DIM**-0.5,
    block_H: int = 8,
    block_I: int = 64,
    threads: int = 128,
    segment_chunks: int = 2,
    skip_inactive: bool = True,
    swa_page_size: int = 1,
    emit_mxfp8: bool = False,
):
    """Pure BF16 transposed Sparse MLA for TP=8 (heads=8, BI=64, G=2, threads=128).

    Computes S^T = K @ Q^T ([64, 512] @ [8, 512]^T -> [64, 8]) and
    O^T = V^T @ P^T ([512, 64] @ [64, 8] -> [512, 8]) with ZERO 50% head padding,
    4 active warps/CTA, and 2x fewer chunks (10 vs 20) while preserving exact
    128-key segment boundaries (G * BI = 128) across BOTH extend and decode so
    solo (decode) and batched (extend) are bit-for-bit identical (0/182 invariance).
    """
    assert heads == 8 and block_H == 8 and block_I == 64 and threads == 128
    assert schedule in ("extend", "decode"), schedule
    assert swa_width > 0 and swa_width % 64 == 0 and idx_width % 64 == 0

    rows, swa_pool, swa_stride, idx_pool, idx_stride, idx_pages = T.dynamic(
        "rows, swa_pool, swa_stride, idx_pool, idx_stride, idx_pages"
    )
    positions_max = T.dynamic("positions_max")
    swa_bytes = swa_page_size * SWA_RECORD_BYTES
    idx_bytes = idx_page_size * IDX_RECORD_BYTES

    D = HEAD_DIM
    BI = 64
    BH = 8
    G = segment_chunks
    dtype = T.bfloat16
    accum_dtype = T.float32
    scale_log2 = sm_scale * LOG2E
    blocks_per_head = D // 32
    half_rope = ROPE_DIM // 2

    swa_blocks = swa_width // BI
    idx_blocks = idx_width // BI
    chunks = swa_blocks + idx_blocks
    segments = tilelang.cdiv(chunks, G)
    slot_count = chunks * BI if schedule == "extend" else G * BI

    swa_segs = SWA_RECORD_BYTES // 16  # 33
    idx_segs = IDX_RECORD_BYTES // 16  # 18
    # 19,008 B = 36 * 528 (holds a 32-row SWA half) = 66 * 288 (holds a full 64-row IDX chunk)!
    staged_bytes = 19008
    swa_rows = staged_bytes // SWA_RECORD_BYTES  # 36
    idx_rows = staged_bytes // IDX_RECORD_BYTES  # 66
    swa_half_copies = tilelang.cdiv(32 * swa_segs, threads)  # 9
    idx_copies = tilelang.cdiv(64 * idx_segs, threads)       # 9 (exact: 64*18 = 1152 = 9*128)
    copies = max(swa_half_copies, idx_copies)


    @T.macro
    def gather_swa(SwaIndices, SwaLengths, row, first, count, slots, base):
        for i in T.Parallel(count):
            pos = first + i
            slot = SwaIndices[row, T.min(pos, swa_width - 1)]
            slots[base + i] = T.if_then_else(
                (pos < swa_width) & (pos < SwaLengths[row]) & (slot >= 0), slot, -1
            )

    @T.macro
    def gather_idx(IdxIndices, IdxLengths, IdxPageTable, row, first, count, slots, base):
        for i in T.Parallel(count):
            pos = first + i
            logical = IdxIndices[row, T.min(pos, idx_width - 1)]
            page = IdxPageTable[
                row, T.min(T.max(logical, 0) // idx_page_size, idx_pages - 1)
            ]
            slots[base + i] = T.if_then_else(
                (pos < idx_width) & (pos < IdxLengths[row]) & (logical >= 0),
                page * idx_page_size + logical % idx_page_size,
                -1,
            )

    @T.macro
    def stage_swa_half(SwaRecords, slots, base, staged_swa, copy_slot):
        tx = T.get_thread_binding()
        for k in T.unroll(swa_half_copies):
            e = k * threads + tx
            copy_slot[k] = T.if_then_else(e < 32 * swa_segs, slots[base + e // swa_segs], -1)
        for k in T.unroll(swa_half_copies):
            e = k * threads + tx
            if e < 32 * swa_segs:
                slot = copy_slot[k]
                valid = slot >= 0
                i = e // swa_segs
                s = e % swa_segs
                page = slot // swa_page_size
                off = (slot % swa_page_size) * SWA_RECORD_BYTES + s * 16
                T.ptx_cp_async(
                    T.access_ptr(staged_swa[i, s * 16], "w", 16),
                    T.access_ptr(
                        SwaRecords[T.if_then_else(valid, page, 0), T.if_then_else(valid, off, 0)],
                        "r",
                        16,
                    ),
                    16,
                    valid,
                )
        T.ptx_commit_group()

    @T.macro
    def stage_idx_full(IdxRecords, slots, base, staged_idx, copy_slot):
        tx = T.get_thread_binding()
        for k in T.unroll(idx_copies):
            e = k * threads + tx
            copy_slot[k] = slots[base + e // idx_segs]
        for k in T.unroll(idx_copies):
            e = k * threads + tx
            slot = copy_slot[k]
            valid = slot >= 0
            i = e // idx_segs
            s = e % idx_segs
            page = slot // idx_page_size
            off = (slot % idx_page_size) * IDX_RECORD_BYTES + s * 16
            T.ptx_cp_async(
                T.access_ptr(staged_idx[i, s * 16], "w", 16),
                T.access_ptr(
                    IdxRecords[T.if_then_else(valid, page, 0), T.if_then_else(valid, off, 0)],
                    "r",
                    16,
                ),
                16,
                valid,
            )
        T.ptx_commit_group()

    @T.macro
    def stage_chunk_start(SwaRecords, IdxRecords, chunk, slots, base, staged_swa, staged_idx, copy_slot):
        is_swa = True if not idx_blocks else chunk < swa_blocks
        if is_swa:
            stage_swa_half(SwaRecords, slots, base, staged_swa, copy_slot)
        else:
            stage_idx_full(IdxRecords, slots, base, staged_idx, copy_slot)

    @T.macro
    def dequant_swa_half(staged_swa, staged_swa_fp8, KV_shared, row_off):
        for tx in T.thread_binding(threads, thread="threadIdx.x"):
            for step in T.unroll(32 * D // (threads * 8)):
                flat = (step * threads + tx) * 8
                i = flat // D
                d0 = flat % D
                scale = T.reinterpret(
                    T.shift_left(T.cast(staged_swa[i, D + d0 // SWA_GROUP], T.uint16), T.uint16(7)),
                    dtype,
                )
                for v in T.vectorized(8):
                    KV_shared[row_off + i, d0 + v] = T.cast(staged_swa_fp8[i, d0 + v], dtype) * scale

    @T.macro
    def dequant_idx_full(staged_idx_fp8, staged_idx_fp4, KV_shared):
        for tx in T.thread_binding(threads, thread="threadIdx.x"):
            for k in T.unroll(BI * D // (threads * 16)):
                pos = (k * threads + tx) * 16
                i = pos // D
                d0 = pos % D
                scale = T.cast(staged_idx_fp8[i, D // 2 + d0 // IDX_GROUP], dtype)
                for j in T.vectorized(16):
                    KV_shared[i, d0 + j] = T.cast(staged_idx_fp4[i, d0 + j], dtype) * scale

    @T.macro
    def chunk_update_t(Q_shared, KV_shared, slots, base, P_T, acc_s, acc_g, m_g, l_g, m_prev, alpha, row_sum):
        T.clear(acc_s)
        T.gemm(KV_shared, Q_shared, acc_s, transpose_B=True)
        for i, h in T.Parallel(BI, BH):
            acc_s[i, h] = T.if_then_else(
                slots[base + i] >= 0,
                T.fmul(acc_s[i, h], scale_log2),
                -T.infinity(accum_dtype),
            )
        T.copy(m_g, m_prev)
        T.reduce_max(acc_s, m_g, dim=0, clear=True)
        for h in T.Parallel(BH):
            m_g[h] = T.max(m_g[h], m_prev[h])
            alpha[h] = T.if_then_else(
                m_prev[h] == -T.infinity(accum_dtype), 0, T.exp2(m_prev[h] - m_g[h])
            )
        for i, h in T.Parallel(BI, BH):
            acc_s[i, h] = T.if_then_else(
                acc_s[i, h] != -T.infinity(accum_dtype),
                T.exp2(acc_s[i, h] - m_g[h]),
                0,
            )
        T.reduce_sum(acc_s, row_sum, dim=0)
        for h in T.Parallel(BH):
            l_g[h] = T.fma(l_g[h], alpha[h], row_sum[h])
        for d, h in T.Parallel(D, BH):
            acc_g[d, h] = T.fmul(acc_g[d, h], alpha[h])
        for i, h in T.Parallel(BI, BH):
            P_T[i, h] = T.Cast(dtype, acc_s[i, h])
        T.sync_threads()
        T.gemm(KV_shared, P_T, acc_g, transpose_A=True)

    @T.macro
    def row_active(SwaLengths, IdxLengths, row):
        if not idx_blocks:
            return SwaLengths[row] > 0
        return (SwaLengths[row] > 0) | (IdxLengths[row] > 0)

    @T.macro
    def seg_active(seg, SwaLengths, IdxLengths, row):
        swa_active = (seg * G < swa_blocks) & (seg * G * BI < SwaLengths[row])
        if not idx_blocks:
            return swa_active
        idx_first = T.max(seg * G - swa_blocks, 0) * BI
        return swa_active | (
            (seg * G + G > swa_blocks) & (seg * G < chunks) & (idx_first < IdxLengths[row])
        )

    @T.macro
    def extend_body(
        Q, SwaRecords, SwaIndices, SwaLengths,
        IdxRecords, IdxIndices, IdxLengths, IdxPageTable,
        Sinks, Positions, CosSin, Output, OutScale=None,
    ):
        with T.Kernel(rows, threads=threads) as row:
            Q_shared = T.alloc_shared([BH, D], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            P_T = T.alloc_shared([BI, BH], dtype)
            cs_shared = T.alloc_shared([ROPE_DIM], accum_dtype)
            staged_swa = T.alloc_shared([swa_rows, SWA_RECORD_BYTES], T.uint8)
            staged_swa_fp8 = T.view(staged_swa, dtype=T.float8_e4m3fn)
            staged_idx = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.uint8)
            staged_idx_fp8 = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.float8_e4m3fn)
            staged_idx_fp4 = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES * 2], T.float4_e2m1fn)
            slots = T.alloc_shared([slot_count], T.int32)
            copy_slot = T.alloc_local([copies], T.int32)

            acc_s = T.alloc_fragment([BI, BH], accum_dtype)
            acc_g = T.alloc_fragment([D, BH], accum_dtype)
            acc_o = T.alloc_fragment([D, BH], accum_dtype)
            m_g = T.alloc_fragment([BH], accum_dtype)
            l_g = T.alloc_fragment([BH], accum_dtype)
            m_prev = T.alloc_fragment([BH], accum_dtype)
            alpha = T.alloc_fragment([BH], accum_dtype)
            row_sum = T.alloc_fragment([BH], accum_dtype)
            M = T.alloc_fragment([BH], accum_dtype)
            L = T.alloc_fragment([BH], accum_dtype)
            a = T.alloc_fragment([BH], accum_dtype)
            b = T.alloc_fragment([BH], accum_dtype)
            X = T.alloc_fragment([BH * blocks_per_head, 32], accum_dtype)
            amax = T.alloc_fragment([BH * blocks_per_head], accum_dtype)
            inv = T.alloc_fragment([BH * blocks_per_head], accum_dtype)
            scale = T.alloc_fragment([BH * blocks_per_head], accum_dtype)

            for h in T.Parallel(BH):
                M[h] = T.fmul(Sinks[h], LOG2E)
            pos_ext = Positions[row]
            for i in T.Parallel(ROPE_DIM):
                cs_shared[i] = CosSin[pos_ext, i]
            pdl.chain()

            if row_active(SwaLengths, IdxLengths, row):
                gather_swa(SwaIndices, SwaLengths, row, 0, swa_blocks * BI, slots, 0)
                if idx_blocks:
                    gather_idx(IdxIndices, IdxLengths, IdxPageTable, row, 0, idx_blocks * BI, slots, swa_blocks * BI)
                T.sync_threads()
                stage_chunk_start(SwaRecords, IdxRecords, 0, slots, 0, staged_swa, staged_idx, copy_slot)
                T.copy(Q[row, :, :], Q_shared)
                T.sync_threads()
                T.fill(acc_o, 0)
                T.fill(L, 1)

                active_segs = T.alloc_var(T.int32)
                active_end = T.alloc_var(T.int32)
                if idx_blocks and skip_inactive and swa_blocks % G == 0:
                    active_segs = (swa_blocks // G) + T.min(
                        tilelang.cdiv(T.max(IdxLengths[row], 0), G * BI),
                        segments - (swa_blocks // G),
                    )
                    active_end = T.min(active_segs * G, chunks)
                else:
                    active_segs = segments
                    active_end = chunks

                for seg in T.serial(active_segs):
                    T.fill(acc_g, 0)
                    T.fill(l_g, 0)
                    T.fill(m_g, -T.infinity(accum_dtype))
                    for c in T.serial(G):
                        chunk = seg * G + c
                        if chunk < chunks:
                            is_swa = True if not idx_blocks else chunk < swa_blocks
                            if is_swa:
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                dequant_swa_half(staged_swa, staged_swa_fp8, KV_shared, 0)
                                T.sync_threads()
                                stage_swa_half(SwaRecords, slots, chunk * BI + 32, staged_swa, copy_slot)
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                dequant_swa_half(staged_swa, staged_swa_fp8, KV_shared, 32)
                            else:
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                dequant_idx_full(staged_idx_fp8, staged_idx_fp4, KV_shared)
                            T.sync_threads()
                            if chunk + 1 < active_end:
                                stage_chunk_start(SwaRecords, IdxRecords, chunk + 1, slots, (chunk + 1) * BI, staged_swa, staged_idx, copy_slot)
                            chunk_update_t(Q_shared, KV_shared, slots, chunk * BI, P_T, acc_s, acc_g, m_g, l_g, m_prev, alpha, row_sum)
                    for h in T.Parallel(BH):
                        m_new = T.max(M[h], m_g[h])
                        a[h] = T.exp2(M[h] - m_new)
                        b[h] = T.exp2(m_g[h] - m_new)
                        L[h] = T.fma(l_g[h], b[h], T.fmul(L[h], a[h]))
                        M[h] = m_new
                    for d, h in T.Parallel(D, BH):
                        acc_o[d, h] = T.fma(acc_g[d, h], b[h], T.fmul(acc_o[d, h], a[h]))

                for h in T.Parallel(BH):
                    L[h] = 1.0 / L[h]
                T.sync_threads()
                for d, h in T.Parallel(D, BH):
                    Q_shared[h, d] = T.fmul(acc_o[d, h], L[h])
                T.sync_threads()
                for h, i in T.Parallel(BH, half_rope):
                    first = T.Cast(T.float32, Q_shared[h, NOPE_DIM + 2 * i])
                    second = T.Cast(T.float32, Q_shared[h, NOPE_DIM + 2 * i + 1])
                    cosine = cs_shared[i]
                    sine = cs_shared[half_rope + i]
                    Q_shared[h, NOPE_DIM + 2 * i] = T.Cast(T.bfloat16, T.ieee_fmaf(first, cosine, second * sine))
                    Q_shared[h, NOPE_DIM + 2 * i + 1] = T.Cast(T.bfloat16, T.ieee_fmaf(first, -sine, second * cosine))
                T.sync_threads()
                for r, e in T.Parallel(BH * blocks_per_head, 32):
                    X[r, e] = T.Cast(T.float32, Q_shared[r // blocks_per_head, (r % blocks_per_head) * 32 + e])
                T.reduce_absmax(X, amax, dim=1)
                for r in T.Parallel(BH * blocks_per_head):
                    floored = T.max(amax[r], T.float32(_AMAX_FLOOR))
                    bits = T.reinterpret(floored * T.float32(_FP8_MAX_INV), T.uint32)
                    biased = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
                    exponent = T.Cast(T.int32, biased) - 127
                    inv[r] = T.reinterpret(T.Cast(T.uint32, 127 - exponent) << 23, T.float32)
                    scale[r] = T.reinterpret(T.Cast(T.uint32, 127 + exponent) << 23, T.float32)
                    if emit_mxfp8:
                        OutScale[row, r // blocks_per_head, r % blocks_per_head] = T.Cast(T.uint8, biased)
                for r, e in T.Parallel(BH * blocks_per_head, 32):
                    hh = r // blocks_per_head
                    dd = (r % blocks_per_head) * 32 + e
                    if emit_mxfp8:
                        Output[row, hh, dd] = T.Cast(T.float8_e4m3fn, X[r, e] * inv[r])
                    else:
                        Output[row, hh, dd] = T.Cast(
                            T.bfloat16,
                            T.Cast(T.float32, T.Cast(T.float8_e4m3fn, X[r, e] * inv[r])) * scale[r],
                        )
            else:
                for h, d in T.Parallel(BH, D):
                    Output[row, h, d] = 0
                if emit_mxfp8:
                    for h, b_i in T.Parallel(BH, blocks_per_head):
                        OutScale[row, h, b_i] = T.Cast(T.uint8, 127)

    @T.macro
    def decode_body(
        Q, SwaRecords, SwaIndices, SwaLengths,
        IdxRecords, IdxIndices, IdxLengths, IdxPageTable,
        Sinks, Positions, CosSin, Partial, PartialStats, Output, OutScale=None,
    ):
        with T.Kernel(segments, rows, threads=threads) as (seg, row):
            pdl.chain()
            Q_shared = T.alloc_shared([BH, D], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            P_T = T.alloc_shared([BI, BH], dtype)
            staged_swa = T.alloc_shared([swa_rows, SWA_RECORD_BYTES], T.uint8)
            staged_swa_fp8 = T.view(staged_swa, dtype=T.float8_e4m3fn)
            staged_idx = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.uint8)
            staged_idx_fp8 = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES], T.float8_e4m3fn)
            staged_idx_fp4 = T.view(staged_swa, [idx_rows, IDX_RECORD_BYTES * 2], T.float4_e2m1fn)
            slots = T.alloc_shared([slot_count], T.int32)
            copy_slot = T.alloc_local([copies], T.int32)
            acc_s = T.alloc_fragment([BI, BH], accum_dtype)
            acc_g = T.alloc_fragment([D, BH], accum_dtype)
            m_g = T.alloc_fragment([BH], accum_dtype)
            l_g = T.alloc_fragment([BH], accum_dtype)
            m_prev = T.alloc_fragment([BH], accum_dtype)
            alpha = T.alloc_fragment([BH], accum_dtype)
            row_sum = T.alloc_fragment([BH], accum_dtype)

            if not skip_inactive or seg_active(seg, SwaLengths, IdxLengths, row):
                if not idx_blocks:
                    gather_swa(SwaIndices, SwaLengths, row, seg * G * BI, G * BI, slots, 0)
                elif swa_blocks % G == 0:
                    if seg * G < swa_blocks:
                        gather_swa(SwaIndices, SwaLengths, row, seg * G * BI, G * BI, slots, 0)
                    else:
                        gather_idx(IdxIndices, IdxLengths, IdxPageTable, row, (seg * G - swa_blocks) * BI, G * BI, slots, 0)
                else:
                    for c in T.serial(G):
                        chunk = seg * G + c
                        if chunk < swa_blocks:
                            gather_swa(SwaIndices, SwaLengths, row, chunk * BI, BI, slots, c * BI)
                        elif chunk < chunks:
                            gather_idx(IdxIndices, IdxLengths, IdxPageTable, row, (chunk - swa_blocks) * BI, BI, slots, c * BI)
                T.sync_threads()
                stage_chunk_start(SwaRecords, IdxRecords, seg * G, slots, 0, staged_swa, staged_idx, copy_slot)
                T.copy(Q[row, :, :], Q_shared)
                T.sync_threads()
                T.fill(acc_g, 0)
                T.fill(l_g, 0)
                T.fill(m_g, -T.infinity(accum_dtype))
                for c in T.serial(G):
                    chunk = seg * G + c
                    if chunk < chunks:
                        is_swa = True if not idx_blocks else chunk < swa_blocks
                        if is_swa:
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_swa_half(staged_swa, staged_swa_fp8, KV_shared, 0)
                            T.sync_threads()
                            stage_swa_half(SwaRecords, slots, c * BI + 32, staged_swa, copy_slot)
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_swa_half(staged_swa, staged_swa_fp8, KV_shared, 32)
                        else:
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            dequant_idx_full(staged_idx_fp8, staged_idx_fp4, KV_shared)
                        T.sync_threads()
                        if (c + 1 < G) & (chunk + 1 < chunks):
                            stage_chunk_start(SwaRecords, IdxRecords, chunk + 1, slots, (c + 1) * BI, staged_swa, staged_idx, copy_slot)
                        chunk_update_t(Q_shared, KV_shared, slots, c * BI, P_T, acc_s, acc_g, m_g, l_g, m_prev, alpha, row_sum)
                for d, h in T.Parallel(D, BH):
                    Partial[row, seg, h, d] = acc_g[d, h]
                for h in T.Parallel(BH):
                    PartialStats[row, seg, h, 0] = m_g[h]
                    PartialStats[row, seg, h, 1] = l_g[h]
            else:
                for h in T.Parallel(BH):
                    PartialStats[row, seg, h, 0] = -T.infinity(accum_dtype)
                    PartialStats[row, seg, h, 1] = T.Cast(accum_dtype, 0)

        # Merge segment partials in exact 0..segments-1 FP32 order (identical to extend_body!)
        with T.Kernel(heads, rows, threads=128) as (hc, rc):
            o = T.alloc_fragment([D], accum_dtype)
            O_shared = T.alloc_shared([1, D], dtype)
            cs_shared = T.alloc_shared([ROPE_DIM], accum_dtype)
            X = T.alloc_fragment([D // 32, 32], accum_dtype)
            amax = T.alloc_fragment([D // 32], accum_dtype)
            inv = T.alloc_fragment([D // 32], accum_dtype)
            scale = T.alloc_fragment([D // 32], accum_dtype)
            M = T.alloc_var(accum_dtype)
            L = T.alloc_var(accum_dtype)
            a = T.alloc_var(accum_dtype)
            b = T.alloc_var(accum_dtype)
            m_new = T.alloc_var(accum_dtype)

            M = T.fmul(Sinks[hc], LOG2E)
            pos_dec = Positions[rc]
            for i in T.Parallel(ROPE_DIM):
                cs_shared[i] = CosSin[pos_dec, i]
            L = 1.0
            T.clear(o)
            pdl.chain()
            if not skip_inactive or row_active(SwaLengths, IdxLengths, rc):
                for c in T.unroll(segments):
                    m_new = T.max(M, PartialStats[rc, c, hc, 0])
                    a = T.exp2(M - m_new)
                    b = T.exp2(PartialStats[rc, c, hc, 0] - m_new)
                    L = T.fma(PartialStats[rc, c, hc, 1], b, T.fmul(L, a))
                    M = m_new
                    if not skip_inactive or PartialStats[rc, c, hc, 1] > 0:
                        for d in T.Parallel(D):
                            o[d] = T.fma(Partial[rc, c, hc, d], b, T.fmul(o[d], a))
                L = 1.0 / L
                for d in T.Parallel(D):
                    O_shared[0, d] = T.fmul(o[d], L)
                T.sync_threads()
                for i in T.Parallel(half_rope):
                    first = T.Cast(T.float32, O_shared[0, NOPE_DIM + 2 * i])
                    second = T.Cast(T.float32, O_shared[0, NOPE_DIM + 2 * i + 1])
                    cosine = cs_shared[i]
                    sine = cs_shared[half_rope + i]
                    O_shared[0, NOPE_DIM + 2 * i] = T.Cast(T.bfloat16, T.ieee_fmaf(first, cosine, second * sine))
                    O_shared[0, NOPE_DIM + 2 * i + 1] = T.Cast(T.bfloat16, T.ieee_fmaf(first, -sine, second * cosine))
                T.sync_threads()
                for b_i, e in T.Parallel(D // 32, 32):
                    X[b_i, e] = T.Cast(T.float32, O_shared[0, b_i * 32 + e])
                T.reduce_absmax(X, amax, dim=1)
                for b_i in T.Parallel(D // 32):
                    floored = T.max(amax[b_i], T.float32(_AMAX_FLOOR))
                    bits = T.reinterpret(floored * T.float32(_FP8_MAX_INV), T.uint32)
                    biased = ((bits - T.uint32(1)) >> 23) + T.uint32(1)
                    exponent = T.Cast(T.int32, biased) - 127
                    inv[b_i] = T.reinterpret(T.Cast(T.uint32, 127 - exponent) << 23, T.float32)
                    scale[b_i] = T.reinterpret(T.Cast(T.uint32, 127 + exponent) << 23, T.float32)
                    if emit_mxfp8:
                        OutScale[rc, hc, b_i] = T.Cast(T.uint8, biased)
                for b_i, e in T.Parallel(D // 32, 32):
                    if emit_mxfp8:
                        Output[rc, hc, b_i * 32 + e] = T.Cast(T.float8_e4m3fn, X[b_i, e] * inv[b_i])
                    else:
                        Output[rc, hc, b_i * 32 + e] = T.Cast(
                            T.bfloat16,
                            T.Cast(T.float32, T.Cast(T.float8_e4m3fn, X[b_i, e] * inv[b_i])) * scale[b_i],
                        )
            else:
                for d in T.Parallel(D):
                    Output[rc, hc, d] = 0
                if emit_mxfp8:
                    for b_i in T.Parallel(D // 32):
                        OutScale[rc, hc, b_i] = T.Cast(T.uint8, 127)

    if schedule == "extend":
        if emit_mxfp8:
            if idx_blocks:
                @T.prim_func
                def sparse_mla(
                    Q: T.Tensor([rows, heads, D], dtype),
                    SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
                    SwaIndices: T.Tensor([rows, swa_width], T.int32),
                    SwaLengths: T.Tensor([rows], T.int32),
                    IdxRecords: T.StridedTensor([idx_pool, idx_bytes], [idx_stride, 1], T.uint8),
                    IdxIndices: T.Tensor([rows, idx_width], T.int32),
                    IdxLengths: T.Tensor([rows], T.int32),
                    IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                    Sinks: T.Tensor([heads], accum_dtype),
                    Positions: T.Tensor([rows], T.int64),
                    CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                    Output: T.Tensor([rows, heads, D], T.float8_e4m3fn),
                    OutScale: T.Tensor([rows, heads, D // 32], T.uint8),
                ):
                    extend_body(Q, SwaRecords, SwaIndices, SwaLengths, IdxRecords, IdxIndices, IdxLengths, IdxPageTable, Sinks, Positions, CosSin, Output, OutScale)
                return sparse_mla
            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Output: T.Tensor([rows, heads, D], T.float8_e4m3fn),
                OutScale: T.Tensor([rows, heads, D // 32], T.uint8),
            ):
                extend_body(Q, SwaRecords, SwaIndices, SwaLengths, None, None, None, None, Sinks, Positions, CosSin, Output, OutScale)
            return sparse_mla
        if idx_blocks:
            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                IdxRecords: T.StridedTensor([idx_pool, idx_bytes], [idx_stride, 1], T.uint8),
                IdxIndices: T.Tensor([rows, idx_width], T.int32),
                IdxLengths: T.Tensor([rows], T.int32),
                IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Output: T.Tensor([rows, heads, D], dtype),
            ):
                extend_body(Q, SwaRecords, SwaIndices, SwaLengths, IdxRecords, IdxIndices, IdxLengths, IdxPageTable, Sinks, Positions, CosSin, Output)
            return sparse_mla
        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Output: T.Tensor([rows, heads, D], dtype),
        ):
            extend_body(Q, SwaRecords, SwaIndices, SwaLengths, None, None, None, None, Sinks, Positions, CosSin, Output)
        return sparse_mla

    if emit_mxfp8:
        if idx_blocks:
            @T.prim_func
            def sparse_mla(
                Q: T.Tensor([rows, heads, D], dtype),
                SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
                SwaIndices: T.Tensor([rows, swa_width], T.int32),
                SwaLengths: T.Tensor([rows], T.int32),
                IdxRecords: T.StridedTensor([idx_pool, idx_bytes], [idx_stride, 1], T.uint8),
                IdxIndices: T.Tensor([rows, idx_width], T.int32),
                IdxLengths: T.Tensor([rows], T.int32),
                IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
                Sinks: T.Tensor([heads], accum_dtype),
                Positions: T.Tensor([rows], T.int64),
                CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
                Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
                PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
                Output: T.Tensor([rows, heads, D], T.float8_e4m3fn),
                OutScale: T.Tensor([rows, heads, D // 32], T.uint8),
            ):
                decode_body(Q, SwaRecords, SwaIndices, SwaLengths, IdxRecords, IdxIndices, IdxLengths, IdxPageTable, Sinks, Positions, CosSin, Partial, PartialStats, Output, OutScale)
            return sparse_mla
        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
            PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
            Output: T.Tensor([rows, heads, D], T.float8_e4m3fn),
            OutScale: T.Tensor([rows, heads, D // 32], T.uint8),
        ):
            decode_body(Q, SwaRecords, SwaIndices, SwaLengths, None, None, None, None, Sinks, Positions, CosSin, Partial, PartialStats, Output, OutScale)
        return sparse_mla
    if idx_blocks:
        @T.prim_func
        def sparse_mla(
            Q: T.Tensor([rows, heads, D], dtype),
            SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
            SwaIndices: T.Tensor([rows, swa_width], T.int32),
            SwaLengths: T.Tensor([rows], T.int32),
            IdxRecords: T.StridedTensor([idx_pool, idx_bytes], [idx_stride, 1], T.uint8),
            IdxIndices: T.Tensor([rows, idx_width], T.int32),
            IdxLengths: T.Tensor([rows], T.int32),
            IdxPageTable: T.Tensor([rows, idx_pages], T.int32),
            Sinks: T.Tensor([heads], accum_dtype),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
            Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
            PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
            Output: T.Tensor([rows, heads, D], dtype),
        ):
            decode_body(Q, SwaRecords, SwaIndices, SwaLengths, IdxRecords, IdxIndices, IdxLengths, IdxPageTable, Sinks, Positions, CosSin, Partial, PartialStats, Output)
        return sparse_mla
    @T.prim_func
    def sparse_mla(
        Q: T.Tensor([rows, heads, D], dtype),
        SwaRecords: T.StridedTensor([swa_pool, swa_bytes], [swa_stride, 1], T.uint8),
        SwaIndices: T.Tensor([rows, swa_width], T.int32),
        SwaLengths: T.Tensor([rows], T.int32),
        Sinks: T.Tensor([heads], accum_dtype),
        Positions: T.Tensor([rows], T.int64),
        CosSin: T.Tensor([positions_max, ROPE_DIM], accum_dtype),
        Partial: T.Tensor([rows, segments, heads, D], accum_dtype),
        PartialStats: T.Tensor([rows, segments, heads, 2], accum_dtype),
        Output: T.Tensor([rows, heads, D], dtype),
    ):
        decode_body(Q, SwaRecords, SwaIndices, SwaLengths, None, None, None, None, Sinks, Positions, CosSin, Partial, PartialStats, Output)
    return sparse_mla


class SparseMlaV41Plan:
    """The kernels for one layer shape.

    All kernels implement the same arithmetic, fixed by ``segment_chunks`` and
    ``block_I``, so choosing one by row count never changes results:

    - ``decode`` with ``split_block_H``-head blocks while it fits one wave of
      CTAs (``split_max_rows``);
    - ``decode`` with ``block_H``-head blocks while it needs at most
      ``DECODE_MAX_WAVES`` waves (``decode_max_rows``);
    - ``extend`` with ``block_H``-head blocks above that.

    The plan holds no buffers: ``scratch_specs(rows)`` lists the segment
    workspace the decode kernels need, which a caller can borrow from a shared
    workspace. ``run`` only launches kernels and can be captured in a CUDA
    graph.

    The constructor takes ``routes``' arguments; ``calls`` lists the kernels a
    plan of those arguments makes, for declaring them before it is built.
    """

    def __init__(self, *args, **kwargs):
        routes = self.routes(*args, **kwargs)
        self.max_rows = routes.max_rows
        self.idx_width = routes.idx_width
        self.swa_bytes = routes.swa_bytes
        self.idx_bytes = routes.idx_bytes
        self.decode_max_rows = routes.decode_max_rows
        self.split_max_rows = routes.split_max_rows
        self.extend_compact_max_rows = routes.extend_compact_max_rows
        self.kernels = {
            name: function(*call_args, **call_kwargs)
            for name, (function, call_args, call_kwargs) in routes.kernels.items()
        }
        self.segments, self.heads = routes.segments, routes.heads
        self.emit_mxfp8 = routes.emit_mxfp8
        self.apply_q_rope = routes.apply_q_rope

    @staticmethod
    def routes(
        heads,
        swa_width,
        idx_width,
        idx_page_size=64,
        *,
        swa_page_size=1,
        max_rows,
        segment_chunks=SEGMENT_CHUNKS,
        decode_max_rows=None,
        split_max_rows=None,
        sm_scale=HEAD_DIM**-0.5,
        block_H=32,
        split_block_H=16,
        block_I=32,
        threads=256,
        device="cuda",
        emit_mxfp8=False,
        apply_q_rope=False,
    ) -> SimpleNamespace:
        """The plan's segments, route bounds and kernels (``prepare.call``s by
        route name) for one layer shape."""
        shape = (heads, swa_width, idx_width, idx_page_size)
        config = dict(
            sm_scale=sm_scale,
            block_I=block_I,
            segment_chunks=segment_chunks,
            swa_page_size=swa_page_size,
            emit_mxfp8=emit_mxfp8,
            apply_q_rope=apply_q_rope,
        )
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        use_tp8_transposed = (
            heads == 8
            and not apply_q_rope
            and block_I == 32
            and segment_chunks == SEGMENT_CHUNKS
            and swa_width % 64 == 0
            and idx_width % 64 == 0
            and idx_width <= 1024
            and (split_max_rows is None or split_max_rows == 0)
        )
        if use_tp8_transposed:
            chunks = tilelang.cdiv(swa_width, 64) + tilelang.cdiv(idx_width, 64)
            segments = tilelang.cdiv(chunks, 2)
            if decode_max_rows is None:
                if segments <= 1:
                    decode_max_rows = 0
                else:
                    base = 24 if segments <= 5 else 32
                    decode_max_rows = max(1, round(base * sms / 48))
            decode_max_rows = min(decode_max_rows, max_rows)
            split_max_rows = 0
            tp8_cfg = dict(
                sm_scale=sm_scale,
                block_I=64,
                segment_chunks=2,
                threads=128,
                swa_page_size=swa_page_size,
                emit_mxfp8=emit_mxfp8,
            )
            kernels = {
                "extend": prepare.call(
                    sparse_mla_fwd_v41_tp8_transposed,
                    *shape,
                    "extend",
                    **tp8_cfg,
                )
            }
            if decode_max_rows:
                kernels["decode"] = prepare.call(
                    sparse_mla_fwd_v41_tp8_transposed,
                    *shape,
                    "decode",
                    **tp8_cfg,
                )
            return SimpleNamespace(
                heads=heads,
                max_rows=max_rows,
                idx_width=idx_width,
                swa_bytes=swa_page_size * SWA_RECORD_BYTES,
                idx_bytes=idx_page_size * IDX_RECORD_BYTES,
                segments=segments,
                decode_max_rows=decode_max_rows,
                split_max_rows=split_max_rows,
                extend_compact_max_rows=0,
                emit_mxfp8=emit_mxfp8,
                apply_q_rope=apply_q_rope,
                kernels=kernels,
            )
        block_H = min(block_H, tilelang.cdiv(heads, 16) * 16)
        threads = min(threads, 32 * min(8, (block_H // 16) * (block_I // 8)))
        chunks = tilelang.cdiv(swa_width, block_I) + tilelang.cdiv(idx_width, block_I)
        segments = tilelang.cdiv(chunks, segment_chunks)
        head_blocks = tilelang.cdiv(heads, block_H)
        tp3_single_block = heads == 24 and head_blocks == 1
        tp34_single_block = heads in (16, 24) and head_blocks == 1
        use_extend_compact = (
            segments > 1
            and heads >= 32
            and heads % 16 == 0
            and block_H == 32
            and split_block_H == 16
            and not apply_q_rope
        )
        extend_compact_max_rows = (
            min(sms // tilelang.cdiv(heads, split_block_H), max_rows)
            if use_extend_compact
            else 0
        )
        if decode_max_rows is None:
            # Single-segment layers (e.g. SWA-only) have no K/V segments to split:
            # decode/split would write FP32 Partial to DRAM and launch a merge kernel
            # for one segment, which is strictly slower than single-kernel extend.
            # For multi-segment layers, split-K decode stays strictly faster than
            # extend up to higher row counts as segment count grows (since extend
            # leaves most SMs idle while scanning all segments serially). These
            # measured 0-ULP crossover schedules keep c1/c2 decode (M=6..16 on
            # TP4/TP3) on split-K decode across topk=512..4096 while handing wide
            # ranks (TP1 64H, TP2 32H) off to single-wave compact 16H extend.
            if segments <= 1:
                decode_max_rows = 0
            elif heads == 16 and head_blocks == 1:
                base = 12 if segments <= 9 else (16 if segments <= 24 else 20)
                decode_max_rows = max(1, round(base * sms / 48))
            elif heads == 24 and head_blocks == 1:
                base = 9 if segments <= 5 else 12
                decode_max_rows = max(1, round(base * sms / 48))
            elif use_extend_compact and heads == 32:
                base = 8 if segments <= 5 else (10 if segments <= 12 else 12)
                decode_max_rows = max(1, round(base * sms / 48))
            elif use_extend_compact and heads == 64:
                base = 4 if segments <= 5 else (5 if segments <= 12 else 6)
                decode_max_rows = max(1, round(base * sms / 48))
            elif use_extend_compact:
                decode_max_rows = (
                    6 * sms // (segments * tilelang.cdiv(heads, split_block_H))
                )
            elif heads >= 32:
                decode_max_rows = tilelang.cdiv(
                    4 * sms, segments * head_blocks
                )
            else:
                decode_waves = 2 if tp34_single_block else DECODE_MAX_WAVES
                decode_max_rows = decode_waves * sms // (segments * head_blocks)
        if split_max_rows is None:
            if segments <= 1 or not split_block_H or tp3_single_block:
                split_max_rows = 0
            elif use_extend_compact:
                split_max_rows = decode_max_rows
            elif heads == 32 and split_block_H == 16:
                split_max_rows = tilelang.cdiv(
                    4 * sms, segments * tilelang.cdiv(heads, split_block_H)
                )
            else:
                split_max_rows = sms // (segments * tilelang.cdiv(heads, split_block_H))
        decode_max_rows = min(decode_max_rows, max_rows)
        split_max_rows = min(split_max_rows, decode_max_rows)
        if extend_compact_max_rows <= decode_max_rows:
            extend_compact_max_rows = 0
        kernels = {
            "extend": prepare.call(
                sparse_mla_fwd_v41,
                *shape,
                "extend",
                block_H=block_H,
                threads=threads,
                **config,
            )
        }
        if extend_compact_max_rows:
            compact_threads = 32 * min(4, (split_block_H // 16) * (block_I // 8))
            kernels["extend_compact"] = prepare.call(
                sparse_mla_fwd_v41,
                *shape,
                "extend",
                block_H=split_block_H,
                threads=compact_threads,
                compact_smem=(split_block_H == 16 and compact_threads == 128),
                **config,
            )
        if decode_max_rows:
            kernels["decode"] = prepare.call(
                sparse_mla_fwd_v41,
                *shape,
                "decode",
                block_H=block_H,
                threads=threads,
                compact_smem=(
                    block_H == 16 and threads == 128 and split_max_rows > 0
                ),
                **config,
            )
        if split_max_rows:
            # One warp per 16x8 tile of the 16-head x block_I score block, at most four.
            split_threads = 32 * min(4, (split_block_H // 16) * (block_I // 8))
            kernels["split"] = prepare.call(
                sparse_mla_fwd_v41,
                *shape,
                "decode",
                block_H=split_block_H,
                threads=split_threads,
                compact_smem=(split_block_H == 16 and split_threads == 128),
                **config,
            )
        return SimpleNamespace(
            heads=heads,
            max_rows=max_rows,
            idx_width=idx_width,
            swa_bytes=swa_page_size * SWA_RECORD_BYTES,
            idx_bytes=idx_page_size * IDX_RECORD_BYTES,
            segments=segments,
            decode_max_rows=decode_max_rows,
            split_max_rows=split_max_rows,
            extend_compact_max_rows=extend_compact_max_rows,
            emit_mxfp8=emit_mxfp8,
            apply_q_rope=apply_q_rope,
            kernels=kernels,
        )

    @classmethod
    def calls(cls, *args, **kwargs) -> list:
        """The kernel calls ``SparseMlaV41Plan(*args, **kwargs)`` makes."""
        return list(cls.routes(*args, **kwargs).kernels.values())

    def scratch_specs(self, rows, kernel=None):
        """``Partial`` and ``PartialStats`` for a decode launch; nothing for extend."""
        if (kernel or self.kernel_for(rows)) in ("extend", "extend_compact"):
            return ()
        return (
            ((rows, self.segments, self.heads, HEAD_DIM), torch.float32),
            ((rows, self.segments, self.heads, 2), torch.float32),
        )

    def kernel_for(self, rows):
        if rows <= self.split_max_rows:
            return "split"
        if rows <= self.decode_max_rows:
            return "decode"
        if rows <= self.extend_compact_max_rows:
            return "extend_compact"
        return "extend"

    def run(
        self,
        q,
        swa_cache,
        swa_indices,
        swa_lengths,
        sinks,
        positions,
        cos_sin,
        out,
        *,
        idx_cache=None,
        idx_indices=None,
        idx_lengths=None,
        idx_page_table=None,
        kernel=None,
        scratch=None,
    ):
        """Attend over uint8 ``[pages, page_size * record_bytes]`` cache pages.

        Writes WO-A's input into ``out``: the rows' attention output with its RoPE
        columns rotated back at ``positions`` (int64) through ``cos_sin`` (the FP32
        ``[positions, 64]`` RoPE table), through the reference's ``act_quant``. The
        page buffers may have any row stride.

        The indexed tensors are required when ``idx_width > 0`` and absent
        otherwise. ``kernel`` forces ``"split"``, ``"decode"`` or ``"extend"``.
        """
        rows = q.shape[0]
        assert rows <= self.max_rows, f"{rows} rows exceed the plan ({self.max_rows})"
        kernel = kernel or self.kernel_for(rows)
        indexed = (idx_cache, idx_indices, idx_lengths, idx_page_table)
        assert all(t is not None for t in indexed) == bool(self.idx_width), (
            "indexed tensors must match idx_width"
        )
        if self.idx_width:
            # Views of each page's records; rows keep the buffer's stride.
            indexed = (idx_cache[:, : self.idx_bytes], *indexed[1:])
        args = (
            q,
            swa_cache[:, : self.swa_bytes],
            swa_indices,
            swa_lengths,
            *(indexed if self.idx_width else ()),
            sinks,
            positions,
            cos_sin,
        )
        out_args = out if isinstance(out, tuple) else (out,)
        if kernel in ("extend", "extend_compact"):
            self.kernels[kernel](*args, *out_args)
        else:
            assert rows <= self.decode_max_rows, (
                f"{rows} rows exceed the decode route ({self.decode_max_rows})"
            )
            if scratch is None:
                scratch = [
                    torch.empty(shape, dtype=dtype, device=q.device)
                    for shape, dtype in self.scratch_specs(rows, kernel)
                ]
            self.kernels[kernel](*args, *scratch, *out_args)
        return out
