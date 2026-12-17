// SPDX-License-Identifier: Apache-2.0
// Native sm_121a (GB10) prefill 64-head sparse MLA + group-outer MXFP8 WO-A.
// Compiled WITHOUT --use_fast_math to preserve IEEE FP32/BF16 rounding.
#include "prefill_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ds41 {
namespace {

// =================================================================================================
// 1. 64-head shared-KV sparse attention (BF16 MMA, paged vLLM caches, fused Q-RoPE + inv-RoPE + MXFP8)
// =================================================================================================

constexpr int kHead = 512;
constexpr int kHeads16 = 16;
constexpr int kHeads64 = 64;
constexpr int kRope = 64;
constexpr int kThreads64 = 512;
constexpr int kBlk64 = 32;
constexpr int kPS64 = kBlk64 + 8;  // 40 bf16s (80 bytes, bank-conflict-free)
constexpr int kCodeB64 = kBlk64 * 512;  // 16384 B
constexpr int kSclB64 = kBlk64 * 32;    // 1024 B
constexpr int kMaxSwa = 128;
constexpr int kMaxIdx = 512;
constexpr int kSwaRecBytes = 528;
constexpr int kIdxRecBytes = 288;
constexpr float kLazy = 8.0f;

constexpr int kQReg64 = 3;
constexpr int kQHi64 = 16 - kQReg64;  // 13

// Shared memory layout (total <= 101,376 B):
constexpr int kOffCode64 = 0;                                         // 32768 (2 x 16384)
constexpr int kOffScl64  = kOffCode64 + 2 * kCodeB64;                 // 32768..34816 (2 x 1024)
constexpr int kOffVal64  = kOffScl64 + 2 * kSclB64;                   // 34816..34880 (2 x 32)
constexpr int kOffQhi64  = kOffVal64 + 2 * kBlk64;                    // 34880..88128 (4*2*13*32*16 = 53248)
constexpr int kOffSwaSl  = kOffQhi64 + 4 * 2 * kQHi64 * 32 * 16;      // 88128..88640 (128*4 = 512)
constexpr int kOffIdxSl  = kOffSwaSl + kMaxSwa * 4;                   // 88640..90688 (512*4 = 2048)
constexpr int kOffSx64   = kOffIdxSl + kMaxIdx * 4;                   // 90688..98880 (16*32*4*4 = 8192)
constexpr int kOffRed64  = kOffSx64 + 16 * 32 * 4 * 4;                // 98880..99904 (4*2*2*16*4 = 1024)
constexpr int kOffCs64   = kOffRed64 + 4 * 2 * 2 * kHeads16 * 4;      // 99904..100160 (64*4 = 256)
constexpr int kOffUpd64  = kOffCs64 + kRope * 4;                      // 100160..100176 (16)
constexpr int kSmem64    = kOffUpd64 + 16;                            // 100176 <= 101376
static_assert(kSmem64 <= 101376, "64H shared memory limit exceeded");

__device__ __forceinline__ int swz(int k, int c) {
  return c ^ ((k ^ ((c >> 2) & 2)) & 7);
}

struct Attn64Args {
  const uint16_t* q;          // [rows, 64, 512] bf16
  const uint8_t* swa_records; // [swa_pages, swa_stride] uint8
  int64_t swa_stride;
  int swa_page_size;
  int swa_page_shift;         // >= 0 if power-of-2, else -1
  const int32_t* swa_indices; // [rows, swa_width] int32
  const int32_t* swa_lengths; // [rows] int32
  int swa_width;

  const uint8_t* idx_records; // [idx_pages, idx_stride] uint8 (nullable when idx_width == 0)
  int64_t idx_stride;
  int idx_page_size;
  int idx_page_shift;         // >= 0 if power-of-2, else -1
  const int32_t* idx_indices; // [rows, idx_width] int32
  const int32_t* idx_lengths; // [rows] int32
  const int32_t* idx_page_table; // [rows, idx_pt_stride] int32
  int idx_width;
  int idx_pt_stride;

  const float* sink64;        // [64] fp32
  const int64_t* positions;   // [rows] int64
  const float* cos_sin;       // [max_pos, 64] fp32 (cos[0..31] | sin[32..63])
  int rows;
  int apply_q_rope;           // 1 = fuse forward Q-RoPE, 0 = Q already rotated
  float scale;                // 512^-0.5

  uint8_t* out_q;             // [rows, 64, 512] e4m3 (if non-null)
  uint8_t* out_s;             // [rows, 64, 16] ue8m0 (if non-null)
  uint16_t* out_bf16;         // [rows, 64, 512] bf16 (fallback if out_q == nullptr)
};

__device__ __forceinline__ void divmod_fast(int32_t v, int32_t d, int shift, int32_t& q, int32_t& r) {
  if (shift >= 0) {
    q = v >> shift;
    r = v & (d - 1);
  } else {
    q = v / d;
    r = v % d;
  }
}

__device__ __forceinline__ void resolve_row_slots(const Attn64Args& a, uint8_t* sm, int r,
                                                  int swa_len, int idx_len) {
  const int tid = threadIdx.x;
  int32_t* swa_sl = reinterpret_cast<int32_t*>(sm + kOffSwaSl);
  int32_t* idx_sl = reinterpret_cast<int32_t*>(sm + kOffIdxSl);
  if (tid < kMaxSwa) {
    int32_t slot = -1;
    if (tid < a.swa_width && tid < swa_len) {
      slot = __ldg(a.swa_indices + static_cast<size_t>(r) * a.swa_width + tid);
    }
    swa_sl[tid] = slot;
  }
  if (a.idx_width > 0) {
    int32_t slot = -1;
    if (tid < a.idx_width && tid < idx_len) {
      const int32_t logical = __ldg(a.idx_indices + static_cast<size_t>(r) * a.idx_width + tid);
      if (logical >= 0) {
        int32_t lp, lo;
        divmod_fast(logical, a.idx_page_size, a.idx_page_shift, lp, lo);
        const int32_t page = __ldg(a.idx_page_table + static_cast<size_t>(r) * a.idx_pt_stride + lp);
        if (page >= 0) {
          slot = page * a.idx_page_size + lo;
        }
      }
    }
    idx_sl[tid] = slot;
  }
}

__device__ __forceinline__ void issue_block64(const Attn64Args& a, uint8_t* sm,
                                              bool is_swa, int blk_in_kind, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode64 + st * kCodeB64;
  uint8_t* scl = sm + kOffScl64 + st * kSclB64;
  uint8_t* val = sm + kOffVal64 + st * kBlk64;
  if (is_swa) {
    const int32_t* sl = reinterpret_cast<const int32_t*>(sm + kOffSwaSl) + kBlk64 * blk_in_kind;
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 5) + 16 * it;
      const int32_t slot = sl[k];
      const bool ok = slot >= 0;
      int32_t page = 0, off = 0;
      if (ok) divmod_fast(slot, a.swa_page_size, a.swa_page_shift, page, off);
      const uint8_t* rec = a.swa_records + static_cast<size_t>(page) * a.swa_stride +
                           static_cast<size_t>(off) * kSwaRecBytes;
      cp_async16_ptr(cod + k * 512 + swz(k, c) * 16, rec + c * 16, ok);
      if (c == 0) {
        cp_async16_ptr(scl + k * 32, rec + 512, ok);
        val[k] = ok ? 1 : 0;
      }
    }
  } else {
    const int32_t* sl = reinterpret_cast<const int32_t*>(sm + kOffIdxSl) + kBlk64 * blk_in_kind;
    const int c = tid & 15;
    const int k = tid >> 4;  // 512 / 16 = 32 keys in 1 shot
    const int32_t slot = sl[k];
    const bool ok = slot >= 0;
    int32_t page = 0, off = 0;
    if (ok) divmod_fast(slot, a.idx_page_size, a.idx_page_shift, page, off);
    const uint8_t* rec = a.idx_records + static_cast<size_t>(page) * a.idx_stride +
                         static_cast<size_t>(off) * kIdxRecBytes;
    cp_async16_ptr(cod + k * 512 + swz(k, c) * 16, rec + c * 16, ok);
    if (c < 2) cp_async16_ptr(scl + k * 32 + c * 16, rec + 256 + c * 16, ok);
    if (c == 0) val[k] = ok ? 1 : 0;
  }
}

__device__ __forceinline__ void load_q64_f16(const Attn64Args& a, uint8_t* sm, const float* cs,
                                             int r, int hg, int kg, int dg,
                                             uint32_t (&qa_reg)[kQReg64][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* qg = a.q + (static_cast<size_t>(r) * kHeads64 + hg * kHeads16) * kHead;
  uint4* qhi_base = reinterpret_cast<uint4*>(sm + kOffQhi64) + ((hg * 2 + dg) * kQHi64) * 32;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (2 * i >= kQReg64 && kg != 0) break;
    uint32_t q0[4], q1[4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = g + 8 * hh;
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(qg + h * kHead + d0));
      float x[8];
      bf16x8(v, x);
      if (a.apply_q_rope && d0 >= kHead - kRope) {
        const int rpair0 = (d0 - (kHead - kRope)) >> 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          rope_pair_fwd(x[2 * j], x[2 * j + 1], cs[rpair0 + j], cs[32 + rpair0 + j]);
          x[2 * j] = bfround(x[2 * j]);
          x[2 * j + 1] = bfround(x[2 * j + 1]);
        }
      }
      q0[hh]     = pack_h2(x[0], x[1]);
      q0[2 + hh] = pack_h2(x[2], x[3]);
      q1[hh]     = pack_h2(x[4], x[5]);
      q1[2 + hh] = pack_h2(x[6], x[7]);
    }
    if (2 * i < kQReg64) {
#pragma unroll
      for (int u = 0; u < 4; ++u) qa_reg[2 * i][u] = q0[u];
      if (2 * i + 1 < kQReg64) {
#pragma unroll
        for (int u = 0; u < 4; ++u) qa_reg[2 * i + 1][u] = q1[u];
      } else if (kg == 0) {
        qhi_base[(2 * i + 1 - kQReg64) * 32 + lane] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
      }
    } else if (kg == 0) {
      qhi_base[(2 * i - kQReg64) * 32 + lane] = make_uint4(q0[0], q0[1], q0[2], q0[3]);
      qhi_base[(2 * i + 1 - kQReg64) * 32 + lane] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void qk_block64_f16(const uint8_t* cod, const uint8_t* scl,
                                               const uint4* qhi_base, int kg, int dg,
                                               const uint32_t (&qa_reg)[kQReg64][4],
                                               float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = ue8m0_h(e2 & 0xFFu);
      uint32_t h1 = ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = word_of(c[s >> 2], s & 3), hs = (s < 8) ? h0 : h1;
        uint32_t qv[4];
        if (s < kQReg64) {
          qv[0] = qa_reg[s][0]; qv[1] = qa_reg[s][1]; qv[2] = qa_reg[s][2]; qv[3] = qa_reg[s][3];
        } else {
          const uint4 u = qhi_base[(s - kQReg64) * 32 + lane];
          qv[0] = u.x; qv[1] = u.y; qv[2] = u.z; qv[3] = u.w;
        }
        mma_f16(acc[j], qv, hmul2(e4m3x2_h2(wd), hs), hmul2(e4m3x2_h2(wd >> 16), hs));
      }
    } else {
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xFFu;
        hs[q] = e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        uint32_t qv[4];
        if (s < kQReg64) {
          qv[0] = qa_reg[s][0]; qv[1] = qa_reg[s][1]; qv[2] = qa_reg[s][2]; qv[3] = qa_reg[s][3];
        } else {
          const uint4 u = qhi_base[(s - kQReg64) * 32 + lane];
          qv[0] = u.x; qv[1] = u.y; qv[2] = u.z; qv[3] = u.w;
        }
        mma_f16(acc[j], qv, hmul2(e2m1x2_h2(wd), hs[s >> 2]),
                hmul2(e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block64_f16(const uint8_t* cod, const uint8_t* scl,
                                               const uint16_t* ps, int w_dim,
                                               float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk64 / 16; ++s) {
    uint32_t af[4];
    ldsm_x4(af, ps + (lane & 15) * kPS64 + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w_dim + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = ue8m0_h(scl[ks[i] * 32 + 2 * w_dim + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | (sc[1] << 16), s23 = sc[2] | (sc[3] << 16);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        mma_f16(o[n], af, hmul2(e4m3x2_h2(x01), s01), hmul2(e4m3x2_h2(x23), s23));
      }
    } else {
      const int c = 2 * w_dim + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w_dim + (g >> 1)];
      }
      const uint32_t s01 = e4m3x2_h2(sb[0] | (sb[1] << 8));
      const uint32_t s23 = e4m3x2_h2(sb[2] | (sb[3] << 8));
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1));
        const uint32_t x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        mma_f16(o[n], af, hmul2(e2m1x2_h2(x01), s01), hmul2(e2m1x2_h2(x23), s23));
      }
    }
  }
}

__device__ __forceinline__ uint32_t finish_pair_inv(float x0, float x1, int d, const float* cs) {
  x0 = bfround(x0);
  x1 = bfround(x1);
  if (d >= kHead - kRope) {
    const int rp = (d - (kHead - kRope)) >> 1;
    rope_pair_inv(x0, x1, cs[rp], cs[32 + rp]);
  }
  return pack_bf16x2(x0, x1);
}

template <bool FP8_OUT>
__global__ void __launch_bounds__(kThreads64, 1) k_vllm_sparse_attn_p64(Attn64Args a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int hg = w >> 2, lw = w & 3, kg = lw >> 1, dg = lw & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx64);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed64) + hg * 4 * kHeads16;
  float* red_l = red_m + 2 * kHeads16;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffSx64 + hg * 2048);
  uint32_t* upd = reinterpret_cast<uint32_t*>(sm + kOffUpd64);
  float* cs = reinterpret_cast<float*>(sm + kOffCs64);
  const uint4* qhi_base = reinterpret_cast<const uint4*>(sm + kOffQhi64) + ((hg * 2 + dg) * kQHi64) * 32;

  const int G = gridDim.x;
  uint32_t qa_reg[kQReg64][4];
  float o0[8][4], o1[8][4];

  for (int r = static_cast<int>(blockIdx.x); r < a.rows; r += G) {
    const int swa_len = min(__ldg(a.swa_lengths + r), a.swa_width);
    const int idx_len = (a.idx_width > 0) ? min(__ldg(a.idx_lengths + r), a.idx_width) : 0;
    const int swa_blks = (swa_len > 0) ? ((swa_len + kBlk64 - 1) / kBlk64) : 0;
    const int idx_blks = (idx_len > 0) ? ((idx_len + kBlk64 - 1) / kBlk64) : 0;
    const int nb = swa_blks + idx_blks;

    if (nb == 0) {
      if constexpr (FP8_OUT) {
        uint4* oq4 = reinterpret_cast<uint4*>(a.out_q + static_cast<size_t>(r) * kHeads64 * kHead);
        for (int i = tid; i < kHeads64 * (kHead / 16); i += kThreads64) oq4[i] = make_uint4(0, 0, 0, 0);
        const uint8_t zero_e = static_cast<uint8_t>(act_scale_byte(0.f));
        uint8_t* os = a.out_s + static_cast<size_t>(r) * kHeads64 * 16;
        for (int i = tid; i < kHeads64 * 16; i += kThreads64) os[i] = zero_e;
      } else {
        uint4* ob4 = reinterpret_cast<uint4*>(a.out_bf16 + static_cast<size_t>(r) * kHeads64 * kHead);
        for (int i = tid; i < kHeads64 * (kHead / 8); i += kThreads64) ob4[i] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();
      continue;
    }

    // Load cos_sin for row r and resolve SWA + indexed slots into SMEM.
    const int64_t pos = __ldg(a.positions + r);
    if (tid < kRope) {
      cs[tid] = __ldg(a.cos_sin + static_cast<size_t>(pos) * kRope + tid);
    }
    resolve_row_slots(a, sm, r, swa_len, idx_len);
    __syncthreads();

    // Prime block 0 into stage 0 while loading Q (with fused Q-RoPE) into regs + Q_hi SMEM.
    issue_block64(a, sm, /*is_swa=*/(0 < swa_blks), /*blk_in_kind=*/0, /*st=*/0);
    cp_async_commit();
    load_q64_f16(a, sm, cs, r, hg, kg, dg, qa_reg);

#pragma unroll
    for (int n = 0; n < 8; ++n) {
      o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
      o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < nb; ++b) {
      const int st = b & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (b + 1 < nb) {
        const bool nxt_swa = (b + 1) < swa_blks;
        const int nxt_k = nxt_swa ? (b + 1) : (b + 1 - swa_blks);
        issue_block64(a, sm, nxt_swa, nxt_k, st ^ 1);
      }
      cp_async_commit();

      const uint8_t* cod = sm + kOffCode64 + st * kCodeB64;
      const uint8_t* scl = sm + kOffScl64 + st * kSclB64;
      const uint8_t* val = sm + kOffVal64 + st * kBlk64;
      const bool cur_swa = b < swa_blks;
      float s[2][4];
      if (cur_swa)
        qk_block64_f16<true>(cod, scl, qhi_base, kg, dg, qa_reg, s);
      else
        qk_block64_f16<false>(cod, scl, qhi_base, kg, dg, qa_reg, s);

      // Asymmetric score exchange: dg==1 publishes into hg's 2048B Sx slice, 1 pair barrier.
      {
        float* slot_kg = sx + (hg * 4 + kg * 2) * 128;
        if (dg == 1) {
          *reinterpret_cast<float4*>(slot_kg + lane * 4) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          *reinterpret_cast<float4*>(slot_kg + (32 + lane) * 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_sync(1 + hg * 2 + kg, 64);
        if (dg == 0) {
          const float4 p0 = *reinterpret_cast<const float4*>(slot_kg + lane * 4);
          const float4 p1 = *reinterpret_cast<const float4*>(slot_kg + (32 + lane) * 4);
          s[0][0] = __fadd_rn(s[0][0], p0.x);
          s[0][1] = __fadd_rn(s[0][1], p0.y);
          s[0][2] = __fadd_rn(s[0][2], p0.z);
          s[0][3] = __fadd_rn(s[0][3], p0.w);
          s[1][0] = __fadd_rn(s[1][0], p1.x);
          s[1][1] = __fadd_rn(s[1][1], p1.y);
          s[1][2] = __fadd_rn(s[1][2], p1.z);
          s[1][3] = __fadd_rn(s[1][3], p1.w);
        }
      }

      float mx0 = -INFINITY, mx1 = -INFINITY;
      if (dg == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
            s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
            if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
            else mx1 = fmaxf(mx1, s[j][e]);
          }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          red_m[kg * kHeads16 + g] = mx0;
          red_m[kg * kHeads16 + g + 8] = mx1;
        }
      }
      if (lw == 0 && lane == 0) upd[hg] = 0u;
      bar_sync(9 + hg, 128);

      auto make_p = [&](float mm0, float mm1) {
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float p0 = (s[j][0] == -INFINITY) ? 0.f : bfround(expf(__fsub_rn(s[j][0], mm0)));
          const float p1 = (s[j][1] == -INFINITY) ? 0.f : bfround(expf(__fsub_rn(s[j][1], mm0)));
          const float p2 = (s[j][2] == -INFINITY) ? 0.f : bfround(expf(__fsub_rn(s[j][2], mm1)));
          const float p3 = (s[j][3] == -INFINITY) ? 0.f : bfround(expf(__fsub_rn(s[j][3], mm1)));
          sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
          sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS64 + col) = pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS64 + col) = pack_h2(p2, p3);
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          red_l[kg * kHeads16 + g] = sum0;
          red_l[kg * kHeads16 + g + 8] = sum1;
        }
      };

      if (dg == 0) {
        if (b > 0) make_p(m0, m1);
        const bool need_upd = (b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy);
        if (__any_sync(0xffffffffu, need_upd) && lane == 0) atomicOr(&upd[hg], 1u);
      }
      bar_sync(9 + hg, 128);

      if (upd[hg]) {
        const float bm0 = fmaxf(red_m[g], red_m[kHeads16 + g]);
        const float bm1 = fmaxf(red_m[g + 8], red_m[kHeads16 + g + 8]);
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = (m0 == -1e30f || m0 == -INFINITY) ? 0.f : expf(__fsub_rn(m0, mn0));
        const float al1 = (m1 == -1e30f || m1 == -INFINITY) ? 0.f : expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o0[n][0] = __fmul_rn(o0[n][0], al0); o0[n][1] = __fmul_rn(o0[n][1], al0);
          o0[n][2] = __fmul_rn(o0[n][2], al1); o0[n][3] = __fmul_rn(o0[n][3], al1);
          o1[n][0] = __fmul_rn(o1[n][0], al0); o1[n][1] = __fmul_rn(o1[n][1], al0);
          o1[n][2] = __fmul_rn(o1[n][2], al1); o1[n][3] = __fmul_rn(o1[n][3], al1);
        }
        m0 = mn0;
        m1 = mn1;
        if (dg == 0) make_p(m0, m1);
        bar_sync(9 + hg, 128);
      }
      l0 = __fadd_rn(l0, __fadd_rn(red_l[g], red_l[kHeads16 + g]));
      l1 = __fadd_rn(l1, __fadd_rn(red_l[g + 8], red_l[kHeads16 + g + 8]));

      if (cur_swa) {
        pv_block64_f16<true>(cod, scl, ps, 2 * lw, o0);
        pv_block64_f16<true>(cod, scl, ps, 2 * lw + 1, o1);
      } else {
        pv_block64_f16<false>(cod, scl, ps, 2 * lw, o0);
        pv_block64_f16<false>(cod, scl, ps, 2 * lw + 1, o1);
      }
    }

    // Finalize row: add attention sink, normalize, inverse RoPE, optional fused block-32 MXFP8 cast.
    {
      const float* sk = a.sink64 + hg * kHeads16;
      const float sk0 = __ldg(sk + g), sk1 = __ldg(sk + g + 8);
      const float mn0 = fmaxf(m0, sk0), mn1 = fmaxf(m1, sk1);
      const float a0 = (m0 == -1e30f || m0 == -INFINITY) ? 0.f : expf(__fsub_rn(m0, mn0));
      const float a1 = (m1 == -1e30f || m1 == -INFINITY) ? 0.f : expf(__fsub_rn(m1, mn1));
      const float b0 = (sk0 == -INFINITY) ? 0.f : expf(__fsub_rn(sk0, mn0));
      const float b1 = (sk1 == -INFINITY) ? 0.f : expf(__fsub_rn(sk1, mn1));
      const float d0 = __fadd_rn(__fmul_rn(l0, a0), b0);
      const float d1 = __fadd_rn(__fmul_rn(l1, a1), b1);
      const float inv0 = (d0 > 0.f) ? __fdiv_rn(a0, d0) : 0.f;
      const float inv1 = (d1 > 0.f) ? __fdiv_rn(a1, d1) : 0.f;

      auto store_half = [&](int w_dim, const float (&oh)[8][4]) {
        const int dbase = 64 * w_dim + 16 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float scale_o = hh ? inv1 : inv0;
          const int head = hg * kHeads16 + g + 8 * hh;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair_inv(__fmul_rn(oh[2 * i][2 * hh], scale_o),
                                    __fmul_rn(oh[2 * i + 1][2 * hh], scale_o),
                                    dbase + 2 * i, cs);
            wv[4 + i] = finish_pair_inv(__fmul_rn(oh[2 * i][2 * hh + 1], scale_o),
                                        __fmul_rn(oh[2 * i + 1][2 * hh + 1], scale_o),
                                        dbase + 8 + 2 * i, cs);
          }
          if constexpr (FP8_OUT) {
            float fv[16];
            float lmax = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              fv[2 * i] = bf16_lo(wv[i]);
              fv[2 * i + 1] = bf16_hi(wv[i]);
              lmax = fmaxf(lmax, fmaxf(fabsf(fv[2 * i]), fabsf(fv[2 * i + 1])));
            }
            const float bmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
            const uint32_t ex = act_scale_byte(bmax);
            const float inv = __uint_as_float((254u - ex) << 23);
            uint32_t q4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              uint16_t p0, p1;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                  : "=h"(p0) : "f"(fv[4 * i + 1] * inv), "f"(fv[4 * i] * inv));
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                  : "=h"(p1) : "f"(fv[4 * i + 3] * inv), "f"(fv[4 * i + 2] * inv));
              q4[i] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            }
            *reinterpret_cast<uint4*>(a.out_q + (static_cast<size_t>(r) * kHeads64 + head) * kHead + dbase) =
                make_uint4(q4[0], q4[1], q4[2], q4[3]);
            if ((t & 1) == 0) {
              a.out_s[(static_cast<size_t>(r) * kHeads64 + head) * 16 + (dbase >> 5)] = static_cast<uint8_t>(ex);
            }
          } else {
            uint4* dst = reinterpret_cast<uint4*>(
                a.out_bf16 + (static_cast<size_t>(r) * kHeads64 + head) * kHead + dbase);
            dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
          }
        }
      };
      store_half(2 * lw, o0);
      store_half(2 * lw + 1, o1);
    }
    __syncthreads();
  }
}

// =================================================================================================
// 2. Group-outer CQSP-64 WO-A MXFP8 x MXFP8 GEMM + peer-major MXFP8 cast (214 TF/s)
// =================================================================================================

struct WoaCqspArgs {
  const uint8_t* xq;  // [M, groups * K] e4m3
  const uint8_t* xs;  // [M, groups * (K/32)] ue8m0
  const uint8_t* W;   // [groups * N, K] row-major e4m3
  const uint8_t* S;   // [groups * (N/32), K/32] ue8m0
  uint8_t* out_q;     // [world, M, groups_per_rank * N] e4m3
  uint8_t* out_s;     // [world, M, groups_per_rank * (N/32)] ue8m0
  int M, N, K;        // N = 1024 per group, K = 4096 per group
  int groups;         // 8
  int world;          // 4
};

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32) k_vllm_woa_mxfp8_pq(WoaCqspArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "woa tile shape");
  extern __shared__ __align__(128) uint8_t smem[];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, N = a.N, K = a.K, KT = K / 64, KB = K / 32;
  const int grp = blockIdx.z;
  const int m0 = blockIdx.y * BM;
  const int n_in_grp = blockIdx.x * BN;
  const int n0 = grp * N + n_in_grp;

  const int groups_per_rank = a.groups / a.world;
  const int peer = grp / groups_per_rank;
  const int out_n0 = (grp % groups_per_rank) * N + n_in_grp;
  const int out_cols = groups_per_rank * N;
  const int out_sf_cols = out_cols / 32;
  const int lda = a.groups * K;
  const int ldas = a.groups * KB;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    aok[j] = (m0 + r) < M;
    asrc[j] = a.xq + static_cast<size_t>(aok[j] ? (m0 + r) : 0) * lda + static_cast<size_t>(grp) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }

  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n0 + r;
    bsrc[j] = a.W + static_cast<size_t>(n) * K + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }

  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + static_cast<size_t>(r) * ldas + static_cast<size_t>(grp) * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int n = n0 + wn * WN + ni * 8;
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(a.S + static_cast<size_t>(n >> 5) * KB);
  }

  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };

  const uint32_t s_base = smem_u32(smem);
  auto load_ab = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + kt * 64, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_ab(s, s);
    cp_async_commit();
  }
  load_sf(0);

  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) load_ab(nk, nk % STAGES);
    cp_async_commit();
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4_u32(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4_u32(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)),
                  bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        bfr[ni][0], bfr[ni][1], sfa[kb][mi], sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();

  uint8_t* dst_q_peer = a.out_q + static_cast<size_t>(peer) * M * out_cols;
  uint8_t* dst_s_peer = a.out_s + static_cast<size_t>(peer) * M * out_sf_cols;
  static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "woa epilogue passes");
  for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
    const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r;
    const int c = 32 * jb + 8 * (lane & 3);
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
    uint32_t e;
    const uint2 qv = quant8(v, e);
    if (row < M) {
      *reinterpret_cast<uint2*>(dst_q_peer + static_cast<size_t>(row) * out_cols + out_n0 + c) = qv;
      if ((lane & 3) == 0)
        dst_s_peer[static_cast<size_t>(row) * out_sf_cols + (out_n0 >> 5) + jb] = static_cast<uint8_t>(e);
    }
  }
}


}  // namespace
}  // namespace ds41

extern "C" {

int vllm_sparse_attn_p64_fp8(
    const void* q,
    const void* swa_records, int64_t swa_stride, int swa_page_size,
    const int32_t* swa_indices, const int32_t* swa_lengths, int swa_width,
    const void* idx_records, int64_t idx_stride, int idx_page_size,
    const int32_t* idx_indices, const int32_t* idx_lengths,
    const int32_t* idx_page_table, int idx_width, int idx_pt_stride,
    const float* sink64, const int64_t* positions, const float* cos_sin,
    int rows, int apply_q_rope,
    void* out_q, void* out_s, void* out_bf16,
    void* stream_ptr) {
  if (rows <= 0) return 0;
  if (swa_width > ds41::kMaxSwa || idx_width > ds41::kMaxIdx) return -1;
  static int nsm = []() {
    int d = 0, n = 48;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
    cudaFuncSetAttribute(ds41::k_vllm_sparse_attn_p64<true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, ds41::kSmem64);
    cudaFuncSetAttribute(ds41::k_vllm_sparse_attn_p64<false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, ds41::kSmem64);
    return n;
  }();
  auto pow2_shift = [](int v) -> int {
    return (v > 0 && (v & (v - 1)) == 0) ? __builtin_ctz(static_cast<unsigned>(v)) : -1;
  };
  ds41::Attn64Args a{};
  a.q = static_cast<const uint16_t*>(q);
  a.swa_records = static_cast<const uint8_t*>(swa_records);
  a.swa_stride = swa_stride;
  a.swa_page_size = swa_page_size;
  a.swa_page_shift = pow2_shift(swa_page_size);
  a.swa_indices = swa_indices;
  a.swa_lengths = swa_lengths;
  a.swa_width = swa_width;
  a.idx_records = static_cast<const uint8_t*>(idx_records);
  a.idx_stride = idx_stride;
  a.idx_page_size = idx_page_size;
  a.idx_page_shift = pow2_shift(idx_page_size);
  a.idx_indices = idx_indices;
  a.idx_lengths = idx_lengths;
  a.idx_page_table = idx_page_table;
  a.idx_width = idx_width;
  a.idx_pt_stride = idx_pt_stride;
  a.sink64 = sink64;
  a.positions = positions;
  a.cos_sin = cos_sin;
  a.rows = rows;
  a.apply_q_rope = apply_q_rope;
  a.scale = static_cast<float>(std::pow(512.0, -0.5));
  a.out_q = static_cast<uint8_t*>(out_q);
  a.out_s = static_cast<uint8_t*>(out_s);
  a.out_bf16 = static_cast<uint16_t*>(out_bf16);

  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  const int grid = std::min(rows, nsm);
  if (a.out_q && a.out_s) {
    ds41::k_vllm_sparse_attn_p64<true><<<grid, ds41::kThreads64, ds41::kSmem64, st>>>(a);
  } else {
    ds41::k_vllm_sparse_attn_p64<false><<<grid, ds41::kThreads64, ds41::kSmem64, st>>>(a);
  }
  return static_cast<int>(cudaGetLastError());
}

int vllm_woa_mxfp8_pq(
    const void* xq, const void* xs,
    const void* W, const void* S,
    void* out_q, void* out_s,
    int M, int N_per_group, int K_per_group, int groups, int world,
    void* stream_ptr) {
  if (M <= 0) return 0;
  if (N_per_group % 256 || K_per_group % 64 || groups % world) return -1;
  constexpr int BM = 128, BN = 256, WM = 64, WN = 64, STAGES = 3;
  constexpr int NTH = (BM / WM) * (BN / WN) * 32;
  constexpr size_t smem = (STAGES * (BM + BN) * 64) > (BM * (BN + 8) * 2)
                              ? (STAGES * (BM + BN) * 64)
                              : (BM * (BN + 8) * 2);
  static bool init = []() {
    cudaFuncSetAttribute(ds41::k_vllm_woa_mxfp8_pq<BM, BN, WM, WN, STAGES>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    return true;
  }();
  (void)init;
  ds41::WoaCqspArgs a{};
  a.xq = static_cast<const uint8_t*>(xq);
  a.xs = static_cast<const uint8_t*>(xs);
  a.W = static_cast<const uint8_t*>(W);
  a.S = static_cast<const uint8_t*>(S);
  a.out_q = static_cast<uint8_t*>(out_q);
  a.out_s = static_cast<uint8_t*>(out_s);
  a.M = M;
  a.N = N_per_group;
  a.K = K_per_group;
  a.groups = groups;
  a.world = world;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid(N_per_group / BN, (M + BM - 1) / BM, groups);
  ds41::k_vllm_woa_mxfp8_pq<BM, BN, WM, WN, STAGES><<<grid, NTH, smem, st>>>(a);
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
