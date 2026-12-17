// SPDX-License-Identifier: Apache-2.0
// Native sm_121a (GB10) prefill MoE: dispatch prep, warp-specialized 96x384x128
// 3D-TMA W1/W3, and persistent 128x256 L2-ticket ordered-combine W2.
// Compiled WITHOUT --use_fast_math to preserve IEEE FP32/BF16 rounding.
#include "prefill_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace ds41 {
namespace {

constexpr int kDim = 5120;
constexpr int kInter = 576;
constexpr int kTopK = 6;
constexpr int kMaxE = 512;

constexpr int kN13Slabs = 9;    // (2 * 576) / 128 = 9 interleaved (64 gate + 64 up) slabs
constexpr int kK13Full = 40;    // 5120 / 128 = 40 full K128 chunks
constexpr int kKB13 = 160;      // 5120 / 32 = 160 scale blocks

constexpr int kN2Slabs = 40;    // 5120 / 128 = 40 output slabs
constexpr int kK2Full = 4;      // 512 / 128 = 4 full K128 chunks
constexpr int kK2Blocks = 5;    // 4 full + 1 tail (64 cols)
constexpr int kKB2 = 18;        // 576 / 32 = 18 scale blocks

// ---------- Cached 3D TMA TensorMap encoder for [num_slabs, 128, k_bytes] uint8 ----------

static bool get_slab_tmap(const void* ptr, int64_t num_slabs, int k_bytes, bool swizzle_64b,
                          CUtensorMap& out) {
  struct Key {
    const void* p;
    int64_t slabs;
    int kb;
    bool swz;
    bool operator==(const Key& o) const {
      return p == o.p && slabs == o.slabs && kb == o.kb && swz == o.swz;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return (reinterpret_cast<uintptr_t>(k.p) >> 4) ^ (static_cast<size_t>(k.slabs) * 2654435761u) ^
             (static_cast<size_t>(k.kb) << 12) ^ (k.swz ? 0x9E3779B9u : 0u);
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, num_slabs, k_bytes, swizzle_64b};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &st) ==
            cudaSuccess &&
        st == cudaDriverEntryPointSuccess) {
      return reinterpret_cast<EncodeFn>(fp);
    }
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {static_cast<cuuint64_t>(k_bytes), 128u,
                              static_cast<cuuint64_t>(num_slabs)};
  const cuuint64_t gstr[2] = {static_cast<cuuint64_t>(k_bytes),
                              static_cast<cuuint64_t>(128) * static_cast<cuuint64_t>(k_bytes)};
  const cuuint32_t bdim[3] = {static_cast<cuuint32_t>(k_bytes), 128u, 1u};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim,
                          gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                          swizzle_64b ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}

// =================================================================================================
// 1. MoE Dispatch Prep (histogram, scan, descending tiles96, ascending tiles128, sorted scatter)
// =================================================================================================

constexpr int kMaxW2Slices = 4;

static inline void compute_w2_slices(int M, int slice_cap, int& n_slices, int& slice_len) {
  if (slice_cap <= 0) slice_cap = 16384;
  int ns = (M + slice_cap - 1) / slice_cap;
  if (ns < 1) ns = 1;
  if (ns > kMaxW2Slices) ns = kMaxW2Slices;
  n_slices = ns;
  slice_len = (M + ns - 1) / ns;
}

template <typename IdxT>
__global__ void __launch_bounds__(1024) k_moe_hist_plan(
    const IdxT* __restrict__ topk_ids, int M, int E, int n_slices, int slice_len,
    int* __restrict__ off, int* __restrict__ cursor,
    int4* __restrict__ tiles96, int* __restrict__ ntiles96,
    int4* __restrict__ tiles128, int* __restrict__ ntiles128,
    uint32_t* __restrict__ work_ctrs, int n_ctrs) {
  __shared__ int cnt_s[kMaxW2Slices][kMaxE];
  __shared__ int cnt[kMaxE];
  __shared__ int ord[kMaxE];
  __shared__ int base96[kMaxE + 1];
  __shared__ int nact_s;

  const int tid = threadIdx.x;
  if (tid < E) {
    cnt[tid] = 0;
#pragma unroll
    for (int s = 0; s < kMaxW2Slices; ++s) cnt_s[s][tid] = 0;
  }
  if (tid == 0) nact_s = 0;
  __syncthreads();

  const int P = M * kTopK;
  for (int i = tid; i < P; i += 1024) {
    const int e = static_cast<int>(topk_ids[i]);
    if (e >= 0 && e < E) {
      const int s = (n_slices == 1) ? 0 : ((i / kTopK) / slice_len);
      atomicAdd(&cnt_s[s][e], 1);
    }
  }
  __syncthreads();

  if (tid < E) {
    int tot = 0;
    for (int s = 0; s < n_slices; ++s) tot += cnt_s[s][tid];
    cnt[tid] = tot;
  }
  __syncthreads();

  // Exclusive scan -> off[0..E], cursor[s*E + e], plus per-slice ascending-expert tiles128.
  if (tid == 0) {
    int acc = 0;
    for (int e = 0; e < E; ++e) {
      off[e] = acc;
      int cur = acc;
      for (int s = 0; s < n_slices; ++s) {
        cursor[s * E + e] = cur;
        cur += cnt_s[s][e];
      }
      acc = cur;
    }
    off[E] = acc;

    int nt128 = 0;
    for (int s = 0; s < n_slices; ++s) {
      ntiles128[s] = nt128;
      for (int e = 0; e < E; ++e) {
        const int c = cnt_s[s][e];
        const int base_se = cursor[s * E + e];
        for (int m0 = 0; m0 < c; m0 += 128) {
          tiles128[nt128++] = make_int4(e, base_se + m0, min(128, c - m0), c);
        }
      }
    }
    ntiles128[n_slices] = nt128;
    for (int i = 0; i < n_ctrs; ++i) work_ctrs[i] = 0u;
  }

  // Parallel O(E^2) rank sort for tiles96: descending count, tie-break ascending expert id.
  if (tid < E && cnt[tid] > 0) {
    const int c = cnt[tid];
    int pos = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = cnt[j];
      if (cj > c || (cj == c && j < tid)) ++pos;
    }
    ord[pos] = tid;
    atomicAdd(&nact_s, 1);
  }
  __syncthreads();

  const int nact = nact_s;
  if (tid == 0) {
    int acc = 0;
    for (int i = 0; i < nact; ++i) {
      base96[i] = acc;
      acc += (cnt[ord[i]] + 95) / 96;
    }
    base96[nact] = acc;
    *ntiles96 = acc;
  }
  __syncthreads();

  if (tid < nact) {
    const int e = ord[tid], c = cnt[e], o0 = off[e];
    int dst = base96[tid];
    for (int m0 = 0; m0 < c; m0 += 96) {
      tiles96[dst++] = make_int4(e, o0 + m0, min(96, c - m0), c);
    }
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(256) k_moe_scatter_sort(
    const IdxT* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    int M, int E, int n_slices, int slice_len,
    int* __restrict__ cursor,
    int* __restrict__ perm_tok, float* __restrict__ perm_w, uint8_t* __restrict__ perm_slot) {
  const int tok = blockIdx.x * blockDim.x + threadIdx.x;
  if (tok >= M) return;

  int ex[kTopK];
  float wt[kTopK];
  int nvalid = 0;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int e = static_cast<int>(topk_ids[static_cast<size_t>(tok) * kTopK + k]);
    const float w = topk_weights[static_cast<size_t>(tok) * kTopK + k];
    if (e >= 0 && e < E) {
      ex[nvalid] = e;
      wt[nvalid] = w;
      ++nvalid;
    }
  }

  // Sort token's active picks in ascending expert-id order so ordered-ticket W2 is deadlock-free.
  for (int i = 1; i < nvalid; ++i) {
    const int ke = ex[i];
    const float kw = wt[i];
    int j = i - 1;
    while (j >= 0 && ex[j] > ke) {
      ex[j + 1] = ex[j];
      wt[j + 1] = wt[j];
      --j;
    }
    ex[j + 1] = ke;
    wt[j + 1] = kw;
  }

  const int cur_base = ((n_slices == 1) ? 0 : (tok / slice_len)) * E;
  for (int k = 0; k < nvalid; ++k) {
    const int pos = atomicAdd(&cursor[cur_base + ex[k]], 1);
    perm_tok[pos] = tok;
    perm_w[pos] = wt[k];
    // Bits 0..2: slot index (0..nvalid-1). Bit 3: is_last flag (handles any nvalid in 1..6).
    perm_slot[pos] = static_cast<uint8_t>(k | ((k == nvalid - 1) ? 8 : 0));
  }
}

// =================================================================================================
// 2. Warp-Specialized 96x384x128 3D-TMA MoE W1/W3 + Fused Clamped SwiGLU * perm_w -> MXFP8
// =================================================================================================

struct W13Args {
  const uint8_t* xq;        // [M, 5120] e4m3
  const uint8_t* xs;        // [M, 160] ue8m0 (== uint32 [M, 40] LE)
  const uint8_t* sfb8;      // compact Narrow 2b/4b codes buffer (uint8 view)
  const uint16_t* narrow;   // [E] uint16 ((unit_base << 1) | is_narrow)
  const uint8_t* base;      // [E, 1152] uint8 base exponent (interleaved slabs)
  const int* perm_tok;      // [P]
  const float* perm_w;      // [P]
  const int4* tiles96;      // [max_t96] (e, base, rows, ecnt)
  const int* ntiles96;      // [1]
  uint8_t* hq;              // [P, 576] e4m3
  uint8_t* hs;              // [P, 18] ue8m0
  float swiglu_limit;       // 10.0f (<= 0 disables clamp)
};

// SMEM layout for W13 (total 78,464 B <= 101,376 B):
//   0 .. 24576:   smA[2][96 * 128]   (24,576 B)
//   24576..73728: smB[2][3 * 8192]   (49,152 B)  [aliased as sH[96][200] bf16 = 38,400 B in epilogue]
//   73728..74496: smSA[2][96 * 4]    (768 B)
//   74496..77568: smSB[2][3 * 128 * 4] (3,072 B)
//   77568..77952: stok[96]           (384 B)
//   77952..78336: srw[96]            (384 B)
//   78336..78400: mbar[4]            (32 B, 64-byte aligned slot)
constexpr int kW13OffA    = 0;
constexpr int kW13OffB    = 24576;
constexpr int kW13OffSA   = 73728;
constexpr int kW13OffSB   = kW13OffSA + 768;
constexpr int kW13OffTok  = kW13OffSB + 3072;
constexpr int kW13OffRw   = kW13OffTok + 384;
constexpr int kW13OffMbar = kW13OffRw + 384;
constexpr int kW13Smem    = kW13OffMbar + 64;
static_assert(kW13Smem <= 99 * 1024, "W13 SMEM limit exceeded");

__global__ void __launch_bounds__(512, 1) k_vllm_moe_w1w3_ws96(
    W13Args a, const __grid_constant__ CUtensorMap tmW13) {
  constexpr int M_TILE = 96;
  constexpr int KC = 128;

  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* smA = dsm + kW13OffA;                                     // [2][12288]
  uint8_t* smB = dsm + kW13OffB;                                     // [2][3 * 8192]
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dsm);         // [96][200]
  uint8_t* smSA = dsm + kW13OffSA;                                   // [2][384]
  uint32_t* smSB = reinterpret_cast<uint32_t*>(dsm + kW13OffSB);     // [2][384]
  int* stok = reinterpret_cast<int*>(dsm + kW13OffTok);              // [96]
  float* srw = reinterpret_cast<float*>(dsm + kW13OffRw);            // [96]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dsm + kW13OffMbar);   // [4]: full[0,1], empty[0,1]

  const int tid = threadIdx.x;
  const int tile_idx = blockIdx.y;
  if (tile_idx >= *a.ntiles96) return;
  const int4 te = a.tiles96[tile_idx];
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x;  // 0, 1, 2 -> slabs 3*q + {0, 1, 2}

  if (tid == 0) {
    mbar_init(&mbar[0], 129u);  // 128 producer threads + 1 TMA tx arrival
    mbar_init(&mbar[1], 129u);
    mbar_init(&mbar[2], 384u);  // 384 consumer threads
    mbar_init(&mbar[3], 384u);
  }
  if (tid < M_TILE) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  __syncthreads();

  if (tid >= 384) {
    // ---- 4 Producer Warps (128 threads) @ 56 regs (56*128 + 152*384 = 65536) ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
    const int pt = tid - 384;  // 0..127
    const uint32_t smA0 = smem_u32(smA);
    const uint32_t smB0 = smem_u32(smB);

    const uint32_t nw_val = static_cast<uint32_t>(__ldg(a.narrow + e));
    const int is_narrow = static_cast<int>(nw_val & 1u);
    const int unit_base = static_cast<int>(nw_val >> 1);

    uint32_t base_w[3];
    int code_base[3];
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int bx = 3 * q + sl;
      base_w[sl] = static_cast<uint32_t>(__ldg(a.base + (static_cast<size_t>(e) * kN13Slabs + bx) * 128 + pt)) *
                   0x01010101u;
      code_base[sl] = (unit_base * kN13Slabs + bx * (2 - is_narrow)) * kK13Full;
    }

    const uint64_t pol_el = l2_policy(2);
    uint32_t empty_ph = 0u;
#pragma unroll 1
    for (int ch = 0; ch < kK13Full; ++ch) {
      const int st = ch & 1;
      if (ch >= 2) {
        mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
        empty_ph ^= (1u << st);
      }
      if (pt == 0) {
        const uint32_t mb_addr = smem_u32(&mbar[st]);
        mbar_expect_tx(&mbar[st], 3u * 8192u);
        const int32_t slab_base = (e * kN13Slabs + 3 * q) * kK13Full + ch;
        tma_load_3d(smB0 + st * 24576 + 0 * 8192, &tmW13, mb_addr, 0, 0, slab_base + 0 * kK13Full);
        tma_load_3d(smB0 + st * 24576 + 1 * 8192, &tmW13, mb_addr, 0, 0, slab_base + 1 * kK13Full);
        tma_load_3d(smB0 + st * 24576 + 2 * 8192, &tmW13, mb_addr, 0, 0, slab_base + 2 * kK13Full);
      }
      // 6 cp.async16/thread for smA (96 rows * 8 chunks of 16B = 768 / 128 = 6); evict_last keeps x hot in L2!
      // Bank-conflict-free swizzle for ldmatrix.m8n8.x4: 16 * (r * 8 + (c ^ (r & 7))).
#pragma unroll 2
      for (int it = 0; it < 6; ++it) {
        const int u = pt + it * 128, r = u >> 3, c = u & 7;
        const int sw = 16 * (r * 8 + (c ^ (r & 7)));
        cp_async16_pol(smA0 + st * 12288 + sw,
                       a.xq + static_cast<size_t>(stok[r]) * kDim + ch * KC + 16 * c, r < rows, pol_el);
      }
      cp_async_commit();

      if (pt < M_TILE) {
        *reinterpret_cast<uint32_t*>(smSA + st * 384 + pt * 4) =
            pt < rows
                ? *reinterpret_cast<const uint32_t*>(a.xs + static_cast<size_t>(stok[pt]) * kKB13 + ch * 4)
                : 0x7F7F7F7Fu;
      }

      // Decode Narrow 2-bit / 4-bit weight scale codes for row pt of slabs 0, 1, 2
#pragma unroll
      for (int sl = 0; sl < 3; ++sl) {
        uint32_t sw;
        if (is_narrow) {
          const uint32_t c8 = __ldg(a.sfb8 + static_cast<size_t>(code_base[sl] + ch) * 128 + pt);
          sw = ((c8 & 0x3u) | (((c8 >> 2) & 0x3u) << 8) | (((c8 >> 4) & 0x3u) << 16) |
                (((c8 >> 6) & 0x3u) << 24)) +
               base_w[sl];
        } else {
          const uint16_t* c16_row =
              reinterpret_cast<const uint16_t*>(a.sfb8 + static_cast<size_t>(code_base[sl] + 2 * ch) * 128);
          const uint32_t c16 = static_cast<uint32_t>(__ldg(c16_row + pt));
          sw = ((c16 & 0xFu) | (((c16 >> 4) & 0xFu) << 8) | (((c16 >> 8) & 0xFu) << 16) |
                (((c16 >> 12) & 0xFu) << 24)) +
               base_w[sl];
        }
        smSB[st * 384 + sl * 128 + pt] = sw;
      }

      cp_async_wait<0>();
      mbar_arrive(&mbar[st]);
    }
    return;
  }

  // ---- 12 Consumer Warps (384 threads) @ 152 regs ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6;       // 0..1 (48 rows each = 3 M16 tiles)
  const int nw = warp % 6;       // 0..5 -> slab sl = nw>>1 (0..2), half = nw&1 (0..1 -> 32 cols)
  const int sl = nw >> 1;
  const int col_in_slab = (nw & 1) * 32;  // 0 or 32 within the slab's 64 gate & 64 up rows
  const int mt = min(3, max(0, (rows - mw * 48 + 15) >> 4));
  const bool warp_active = (mt > 0), warp_full = (mt == 3);

  float acc1[3][4][4], acc3[3][4][4];
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
        acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
      }
  }

  uint32_t full_ph = 0u;
#pragma unroll 1
  for (int ch = 0; ch < kK13Full; ++ch) {
    const int st = ch & 1;
    mbar_wait(&mbar[st], (full_ph >> st) & 1u);
    full_ph ^= (1u << st);

    if (warp_active) {
      const uint8_t* A = smA + st * 12288;
      const uint8_t* SA = smSA + st * 384;
      const uint8_t* Bslab = smB + st * 24576 + sl * 8192;
      const uint32_t* SBslab = smSB + st * 384 + sl * 128;

      const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(SA + (mw * 48 + 0 + g + 8 * (lane & 1)) * 4);
      const uint32_t sfa1 =
          (mt > 1) ? *reinterpret_cast<const uint32_t*>(SA + (mw * 48 + 16 + g + 8 * (lane & 1)) * 4)
                   : 0x7F7F7F7Fu;
      const uint32_t sfa2 =
          (mt > 2) ? *reinterpret_cast<const uint32_t*>(SA + (mw * 48 + 32 + g + 8 * (lane & 1)) * 4)
                   : 0x7F7F7F7Fu;

      auto run_unit = [&](auto unit_tag) {
        constexpr uint16_t UNIT = decltype(unit_tag)::value;
        // Exact GB10 TMA CU_TENSOR_MAP_SWIZZLE_64B mapping (verified on sm_121a):
        //   phys_chunk16 = UNIT ^ ((row >> 1) & 3) -> 0-bank-conflict across all 32 lanes!
        const int b_koff = (static_cast<int>(UNIT) ^ ((g >> 1) & 3)) << 4;
        const int vec16 = static_cast<int>(UNIT) * 2 + (lane >> 4);
        const int ld_r_base = mw * 48 + (lane & 15);
        if (warp_full) {
          uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
          {
            const int r0 = ld_r_base;
            const uint32_t addr0 = smem_u32(A + 16 * (r0 * 8 + (vec16 ^ (r0 & 7))));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(addr0) : "memory");
          }
          {
            const int r1 = ld_r_base + 16;
            const uint32_t addr1 = smem_u32(A + 16 * (r1 * 8 + (vec16 ^ (r1 & 7))));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(addr1) : "memory");
          }
          {
            const int r2 = ld_r_base + 32;
            const uint32_t addr2 = smem_u32(A + 16 * (r2 * 8 + (vec16 ^ (r2 & 7))));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a20), "=r"(a21), "=r"(a22), "=r"(a23) : "r"(addr2) : "memory");
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1;
            const int n1 = col_in_slab + 8 * j + g;
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(Bslab + n1 * 64 + b_koff);
            const uint32_t pk1 = static_cast<uint32_t>(p1[t]) | (static_cast<uint32_t>(p1[t + 4]) << 16);
            const uint32_t sf1 = SBslab[n1];
            e2m1x8_expand(pk1, b0, b1);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc1[0][j], a00, a01, a02, a03, b0, b1, sfa0, sf1);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc1[1][j], a10, a11, a12, a13, b0, b1, sfa1, sf1);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc1[2][j], a20, a21, a22, a23, b0, b1, sfa2, sf1);

            const int n3 = 64 + n1;
            const uint16_t* p3 = reinterpret_cast<const uint16_t*>(Bslab + n3 * 64 + b_koff);
            const uint32_t pk3 = static_cast<uint32_t>(p3[t]) | (static_cast<uint32_t>(p3[t + 4]) << 16);
            const uint32_t sf3 = SBslab[n3];
            e2m1x8_expand(pk3, b0, b1);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc3[0][j], a00, a01, a02, a03, b0, b1, sfa0, sf3);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc3[1][j], a10, a11, a12, a13, b0, b1, sfa1, sf3);
            mma_e4m3_e2m1_bid<UNIT, UNIT>(acc3[2][j], a20, a21, a22, a23, b0, b1, sfa2, sf3);
          }
        } else {
#pragma unroll
          for (int mi = 0; mi < 3; ++mi) {
            if (mi >= mt) break;
            const int r = ld_r_base + mi * 16;
            const uint32_t addr = smem_u32(A + 16 * (r * 8 + (vec16 ^ (r & 7))));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
            const uint32_t sfa = (mi == 0) ? sfa0 : (mi == 1 ? sfa1 : sfa2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint32_t b0, b1;
              const int n1 = col_in_slab + 8 * j + g;
              const uint16_t* p1 = reinterpret_cast<const uint16_t*>(Bslab + n1 * 64 + b_koff);
              const uint32_t pk1 = static_cast<uint32_t>(p1[t]) | (static_cast<uint32_t>(p1[t + 4]) << 16);
              e2m1x8_expand(pk1, b0, b1);
              mma_e4m3_e2m1_bid<UNIT, UNIT>(acc1[mi][j], a0, a1, a2, a3, b0, b1, sfa, SBslab[n1]);

              const int n3 = 64 + n1;
              const uint16_t* p3 = reinterpret_cast<const uint16_t*>(Bslab + n3 * 64 + b_koff);
              const uint32_t pk3 = static_cast<uint32_t>(p3[t]) | (static_cast<uint32_t>(p3[t + 4]) << 16);
              e2m1x8_expand(pk3, b0, b1);
              mma_e4m3_e2m1_bid<UNIT, UNIT>(acc3[mi][j], a0, a1, a2, a3, b0, b1, sfa, SBslab[n3]);
            }
          }
        }
      };
      run_unit(std::integral_constant<uint16_t, 0>{});
      run_unit(std::integral_constant<uint16_t, 1>{});
      run_unit(std::integral_constant<uint16_t, 2>{});
      run_unit(std::integral_constant<uint16_t, 3>{});
    }
    mbar_arrive(&mbar[2 + st]);
  }

  // Wait for all 384 consumers to finish reading smA/smB before reusing dsm as sH[96][200] bf16.
  bar_sync(1, 384);

  constexpr int LDH = 200;  // 192 + 8 padding (bank-conflict-free)
  const bool has_limit = (a.swiglu_limit > 0.f);
  const float lim = a.swiglu_limit;

  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= mt) break;
      const int r0 = mw * 48 + mi * 16 + g, r1 = r0 + 8;
      const float rw0 = (r0 < rows) ? srw[r0] : 0.f;
      const float rw1 = (r1 < rows) ? srw[r1] : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32 * nw + 8 * j + 2 * t;
        if (r0 < rows) {
          const float h0 = swiglu_clamp(bfround(acc1[mi][j][0]), bfround(acc3[mi][j][0]), lim, has_limit) * rw0;
          const float h1 = swiglu_clamp(bfround(acc1[mi][j][1]), bfround(acc3[mi][j][1]), lim, has_limit) * rw0;
          *reinterpret_cast<uint32_t*>(&sH[r0 * LDH + c]) = pack_bf16x2(h0, h1);
        }
        if (r1 < rows) {
          const float h2 = swiglu_clamp(bfround(acc1[mi][j][2]), bfround(acc3[mi][j][2]), lim, has_limit) * rw1;
          const float h3 = swiglu_clamp(bfround(acc1[mi][j][3]), bfround(acc3[mi][j][3]), lim, has_limit) * rw1;
          *reinterpret_cast<uint32_t*>(&sH[r1 * LDH + c]) = pack_bf16x2(h2, h3);
        }
      }
    }
  }
  bar_sync(1, 384);

  // Low-register epilogue: 1 warp per 32-element block (1 float/lane, zero extra regs!)
  for (int u = warp; u < rows * 6; u += 12) {
    const int r = u / 6, jb = u % 6;
    const float v = __bfloat162float(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    const size_t out_row = static_cast<size_t>(base + r);
    a.hq[out_row * kInter + q * 192 + 32 * jb + lane] = quant_e4m3_scalar(v, ex);
    if (lane == 0) a.hs[out_row * kKB2 + q * 6 + jb] = static_cast<uint8_t>(ex);
  }
}

// =================================================================================================
// 3. Persistent 128x256 2-Stage K128 TMA MoE W2 + Ordered-Ticket L2 Combine + Rank-Major Band Scatter
// =================================================================================================

struct W2BandArgs {
  const uint8_t* hq;            // [P, 576] e4m3
  const uint8_t* hs;            // [P, 18] ue8m0
  const uint8_t* w2_tiles;      // [E * 40 * 4, 128, 64] uint8 (used by 3-stage P3 kernel)
  const uint8_t* w2_tails;      // [E * 40, 128, 32] uint8 (K = 512..575)
  const uint8_t* sfb8;          // compact Narrow 2b/4b scale codes buffer (uint8 view)
  const uint16_t* narrow;       // [E] uint16
  const uint8_t* base;          // [E, 5120] uint8
  const int* perm_tok;          // [P]
  const uint8_t* perm_slot;     // [P] (bits 0..2 = slot, bit 3 = is_last)
  const int4* tiles128;         // [max_t128] ascending expert id
  const int* ntiles128;         // [1]
  uint32_t* work_ctr;           // [1]
  float* band_fp32;             // [M, 256] fp32 L2-pinned combine buffer (B = 1)
  uint32_t* tickets;            // [M] uint32 (zero-initialized before band 0, auto-reset on last grp)
  const __nv_bfloat16* shared;  // [M, 5120] bf16 (nullable)

  // Output mode 1 (SP banded RS): send_band != nullptr && recv_band != nullptr
  //   send_band: [4, local, band_cols] bf16 (owner != rank)
  //   recv_band: [4, local, band_cols] bf16 (owner == rank written directly to recv_band[rank])
  // Output mode 2 (standalone 2D test): send_band == nullptr
  //   out_2d: [M, 5120] bf16
  __nv_bfloat16* send_band;
  __nv_bfloat16* recv_band;
  __nv_bfloat16* out_2d;

  int M;
  int local;       // padded_rows / 4 (used when send_band != nullptr)
  int rank;        // 0..3
  int cb256_0;     // starting 256-col block (0..19)
  int ncb256;      // number of 256-col blocks in this band (e.g. 4 for 1024 cols)
  int B;           // 256-col blocks grouped concurrently in L2-pinned band_fp32 (1..4)
  int tok_base;    // first global token index of this L2-resident token slice
  int tok_end;     // exclusive end token index of this slice
  int slice_idx;   // slice index in [0 .. n_slices - 1]
  int world;       // TP world size (used in sp_mode)
  int ab_remap;    // non-zero: input rows are in AB order [h=0..1, r=0..world-1, off=0..local/2-1]
};

__device__ __forceinline__ __nv_bfloat16* sp_band_row(
    const W2BandArgs& a, int tok, int band_cols) {
  int dst_tok = tok;
  if (a.ab_remap && tok < a.M) {
    const int qh = a.local >> 1;
    const int mh = a.world * qh;
    const int is_b = (tok >= mh) ? 1 : 0;
    const int rem = is_b ? (tok - mh) : tok;
    const int own = rem / qh;
    const int off = rem - own * qh;
    dst_tok = own * a.local + is_b * qh + off;
  }
  const int owner = dst_tok / a.local;
  const int lrow = dst_tok - owner * a.local;
  if (owner == a.rank) {
    return a.recv_band + static_cast<size_t>(lrow) * band_cols;
  }
  return a.send_band + (static_cast<size_t>(owner) * a.local + lrow) * band_cols;
}

//                    smA[2][128*128] (32768 B) + smB[2][2*128*64] (32768 B) = 65,536 B
//                    sO[128][256] bf16 = 65,536 B
//                  }
//   65536..67840:  sS[128][18] (2,304 B)
//   67840..72960:  sSW[2][5][128] uint32 (5,120 B)
//   72960..73472:  sm_tok[128] (512 B)
//   73472..73600:  sm_slot[128] (128 B)
//   73600..73664:  mbar[2] + sm_tile_id
constexpr int kW2OffS    = 65536;
constexpr int kW2OffSW   = kW2OffS + 128 * kKB2;              // 67840 (4-byte aligned!)
constexpr int kW2OffTok  = kW2OffSW + 2 * kK2Blocks * 128 * 4; // 72960
constexpr int kW2OffSlot = kW2OffTok + 128 * 4;               // 73472
constexpr int kW2OffMbar = kW2OffSlot + 128;                    // 73600 (16-byte aligned!)
constexpr int kW2Smem    = kW2OffMbar + 64;                    // 73664 <= 99 KiB
static_assert(kW2Smem <= 99 * 1024, "W2 SMEM limit exceeded");

__global__ __maxnreg__(128) void k_vllm_moe_w2_band(
    W2BandArgs a, const __grid_constant__ CUtensorMap tmW2) {
  constexpr int M_TILE = 128;
  constexpr int N_TILE = 256;

  // Keep 0 bytes of static SMEM so dsm starts at SMEM offset 0 (512-byte aligned for TMA SWIZZLE_64B!).
  extern __shared__ __align__(128) uint8_t dsm[];

  uint8_t* smA = dsm;                                            // [2][16384] (128 x 128)
  uint8_t* smB = dsm + 32768;                                    // [2][16384] (2 slabs x 128 x 64)
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm);     // [128][256]
  uint8_t* sS = dsm + kW2OffS;                                   // [128][18]
  uint32_t* sSW = reinterpret_cast<uint32_t*>(dsm + kW2OffSW);   // [2][5][128]
  int* sm_tok = reinterpret_cast<int*>(dsm + kW2OffTok);         // [128]
  uint8_t* sm_slot = dsm + kW2OffSlot;                           // [128]
  uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(dsm + kW2OffMbar);  // [2]
  int& sm_tile_id = *reinterpret_cast<int*>(dsm + kW2OffMbar + 16);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp >> 3, nw = warp & 7;  // 2 M-warps (64 rows each) x 8 N-warps (32 cols each)
  const int sl = nw >> 2;                   // 0 or 1 (which 128-row slab)
  const int col_in_slab = (nw & 3) * 32;    // 0, 32, 64, 96 within slab
  const int wt0 = a.ntiles128[a.slice_idx];
  const int nt = a.ntiles128[a.slice_idx + 1] - wt0;
  const int n_groups = (a.ncb256 + a.B - 1) / a.B;
  const int grp_span = nt * a.B;
  const int total_work = n_groups * grp_span;
  const int band_cols = a.ncb256 * N_TILE;
  const int band_stride = a.B * N_TILE;
  const bool sp_mode = (a.send_band != nullptr && a.recv_band != nullptr);

  // Fast path when a batch has 0 active routed expert tiles (nt == 0):
  // emit shared_out (or zeros) + pad rows directly into the output buffers.
  if (nt == 0) {
    if (blockIdx.x == 0) {
      const uint64_t pol_ef_z = l2_policy(1);
      const int col0 = a.cb256_0 * N_TILE;
      for (int tok = a.tok_base; tok < a.tok_end; ++tok) {
        __nv_bfloat16* dst_row = sp_mode
            ? sp_band_row(a, tok, band_cols)
            : (a.out_2d + static_cast<size_t>(tok) * kDim + col0);
        for (int c8 = tid; c8 < band_cols / 8; c8 += 512) {
          uint4 v = make_uint4(0, 0, 0, 0);
          if (a.shared != nullptr) {
            v = *reinterpret_cast<const uint4*>(
                a.shared + static_cast<size_t>(tok) * kDim + col0 + c8 * 8);
          }
          stg128_pol(dst_row + c8 * 8, v, pol_ef_z);
        }
      }
      if (sp_mode && a.slice_idx == 0 && a.world * a.local > a.M) {
        for (int tok = a.M; tok < a.world * a.local; ++tok) {
          __nv_bfloat16* dst_row = sp_band_row(a, tok, band_cols);
          for (int c8 = tid; c8 < band_cols / 8; c8 += 512) {
            reinterpret_cast<uint4*>(dst_row)[c8] = make_uint4(0, 0, 0, 0);
          }
        }
      }
    }
    return;
  }

  // Zero-fill any SP padding rows [M .. world*local) once on CTA 0 of slice 0.
  if (sp_mode && blockIdx.x == 0 && a.slice_idx == 0 && a.world * a.local > a.M) {
    for (int tok = a.M; tok < a.world * a.local; ++tok) {
      __nv_bfloat16* dst_row = sp_band_row(a, tok, band_cols);
      for (int c8 = tid; c8 < band_cols / 8; c8 += 512) {
        reinterpret_cast<uint4*>(dst_row)[c8] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  const uint32_t smA0 = smem_u32(smA);
  const uint32_t smB0 = smem_u32(smB);

  if (tid == 0) {
    mbar_init(&tma_mbar[0], 1u);
    mbar_init(&tma_mbar[1], 1u);
  }
  __syncthreads();

  uint32_t tma_ph = 0u;
  const uint64_t pol_ef = l2_policy(1), pol_el = l2_policy(2);

  while (true) {
    if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(a.work_ctr, 1u));
    __syncthreads();
    const int tile_id = sm_tile_id;
    if (tile_id >= total_work) break;

    const int g_idx = (n_groups == 1) ? 0 : (tile_id / grp_span);
    const int rem = tile_id - g_idx * grp_span;
    const int nb_base = g_idx * a.B;
    const int cur_B = min(a.B, a.ncb256 - nb_base);
    const int wt = (cur_B == 1) ? rem : (rem / cur_B);
    const int loc = (cur_B == 1) ? 0 : (rem - wt * cur_B);
    if (wt >= nt) continue;
    const int4 te = a.tiles128[wt0 + wt];
    const int e = te.x, base = te.y, rows = te.z;
    const int cb256 = a.cb256_0 + nb_base + loc;
    const int col_global = cb256 * N_TILE;
    const int mt = min(4, max(0, (rows - mw * 64 + 15) >> 4));
    const bool warp_active = (mt > 0);
    const uint64_t pol_h = (loc + 1 < cur_B) ? pol_el : pol_ef;

    auto issue_stage = [&](int st, int ko) {
      if (ko < kK2Full) {
        // smA: 128 rows x 8 chunks of 16B = 1024 -> 2 cp.async16/thread
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int u = tid + it * 512, r = u >> 3, c = u & 7;
          const int sw = 16 * (r * 8 + (c ^ (r & 7)));
          cp_async16_pol(smA0 + st * 16384 + sw,
                         a.hq + static_cast<size_t>(base + (r < rows ? r : 0)) * kInter + ko * 128 + 16 * c,
                         r < rows, pol_h);
        }
        cp_async_commit();
        if (tid == 0) {
          const uint32_t mb_addr = smem_u32(&tma_mbar[st]);
          mbar_expect_tx(&tma_mbar[st], 16384u);
          const int32_t s0 = (e * kN2Slabs + 2 * cb256 + 0) * kK2Full + ko;
          const int32_t s1 = (e * kN2Slabs + 2 * cb256 + 1) * kK2Full + ko;
          tma_load_3d(smB0 + st * 16384 + 0 * 8192, &tmW2, mb_addr, 0, 0, s0);
          tma_load_3d(smB0 + st * 16384 + 1 * 8192, &tmW2, mb_addr, 0, 0, s1);
        }
      } else {
        // Tail ko == 4 (K = 512..575, 64 cols): match ldmatrix smA & TMA SWIZZLE_64B smB!
        const int rA = tid >> 2, cA = tid & 3;
        const int swA = 16 * (rA * 8 + (cA ^ (rA & 7)));
        cp_async16_pol(smA0 + st * 16384 + swA,
                       a.hq + static_cast<size_t>(base + (rA < rows ? rA : 0)) * kInter + 512 + 16 * cA,
                       rA < rows, pol_h);
        const int sl_t = tid >> 8, rem_t = tid & 255, rB = rem_t >> 1, cB = rem_t & 1;
        const size_t tail_slab = static_cast<size_t>(e) * kN2Slabs + 2 * cb256 + sl_t;
        const int swB = rB * 64 + ((cB ^ ((rB >> 1) & 3)) << 4);
        cp_async16_pol(smB0 + st * 16384 + sl_t * 8192 + swB,
                       a.w2_tails + (tail_slab * 128 + rB) * 32 + cB * 16, true, pol_ef);
        cp_async_commit();
      }
    };

    issue_stage(0, 0);

    // Overlap activation scales + token metadata + weight scale decode behind stage 0 TMA!
    for (int i = tid; i < M_TILE * kKB2; i += 512) {
      const int r = i / kKB2;
      sS[i] = r < rows ? a.hs[static_cast<size_t>(base + r) * kKB2 + (i % kKB2)] : 127;
    }
    if (tid < rows) {
      sm_tok[tid] = __ldg(a.perm_tok + base + tid);
      sm_slot[tid] = __ldg(a.perm_slot + base + tid);
    }
    {
      const uint32_t nw_val = static_cast<uint32_t>(__ldg(a.narrow + e));
      const int is_narrow = static_cast<int>(nw_val & 1u);
      const int unit_base = static_cast<int>(nw_val >> 1);
      // 2 slabs x 5 K-blocks x 128 rows = 1280 scale words (<= 3 per thread)
      for (int idx = tid; idx < 2 * kK2Blocks * 128; idx += 512) {
        const int row = idx & 127;
        const int tmp = idx >> 7;
        const int ko = tmp % kK2Blocks;
        const int sl_s = tmp / kK2Blocks;
        const int bx = 2 * cb256 + sl_s;
        const uint32_t bw =
            static_cast<uint32_t>(__ldg(a.base + (static_cast<size_t>(e) * kN2Slabs + bx) * 128 + row)) *
            0x01010101u;
        const int cbase = (unit_base * kN2Slabs + bx * (2 - is_narrow)) * kK2Blocks;
        uint32_t sw;
        if (is_narrow) {
          const uint32_t c8 = __ldg(a.sfb8 + static_cast<size_t>(cbase + ko) * 128 + row);
          sw = ((c8 & 0x3u) | (((c8 >> 2) & 0x3u) << 8) | (((c8 >> 4) & 0x3u) << 16) |
                (((c8 >> 6) & 0x3u) << 24)) +
               bw;
        } else {
          const uint16_t* c16_row =
              reinterpret_cast<const uint16_t*>(a.sfb8 + static_cast<size_t>(cbase + 2 * ko) * 128);
          const uint32_t c16 = static_cast<uint32_t>(__ldg(c16_row + row));
          sw = ((c16 & 0xFu) | (((c16 >> 4) & 0xFu) << 8) | (((c16 >> 8) & 0xFu) << 16) |
                (((c16 >> 12) & 0xFu) << 24)) +
               bw;
        }
        sSW[idx] = sw;
      }
    }

    float acc[4][4][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    }

    // Wait for stage 0 once, then 1 __syncthreads() per K-step with 100% overlap of ko+1!
    cp_async_wait<0>();
    if (tid == 0) mbar_wait(&tma_mbar[0], tma_ph & 1u);
    tma_ph ^= 1u;
    __syncthreads();

#pragma unroll
    for (int ko = 0; ko < kK2Blocks; ++ko) {
      const int st = ko & 1;
      if (ko + 1 < kK2Blocks) issue_stage(st ^ 1, ko + 1);

      if (warp_active) {
        const uint8_t* A_cur = smA + st * 16384;
        const uint8_t* B_cur = smB + st * 16384 + sl * 8192;
        uint32_t sfb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sfb[j] = sSW[(sl * kK2Blocks + ko) * 128 + col_in_slab + 8 * j + g];
        }

        auto do_unit = [&](auto unit_tag) {
          constexpr uint16_t UNIT = decltype(unit_tag)::value;
          const int k32 = ko * 4 + static_cast<int>(UNIT);
          const int b_koff = (static_cast<int>(UNIT) ^ ((g >> 1) & 3)) << 4;
          const int vec16 = static_cast<int>(UNIT) * 2 + (lane >> 4);
          const int ld_r_base = mw * 64 + (lane & 15);
          uint32_t b0[4], b1[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(
                B_cur + (col_in_slab + 8 * j + g) * 64 + b_koff);
            const uint32_t pk =
                static_cast<uint32_t>(p[t]) | (static_cast<uint32_t>(p[t + 4]) << 16);
            e2m1x8_expand(pk, b0[j], b1[j]);
          }
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r_ld = ld_r_base + mi * 16;
            const uint32_t addr = smem_u32(A_cur + 16 * (r_ld * 8 + (vec16 ^ (r_ld & 7))));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
            const uint32_t sfa = sS[(mw * 64 + mi * 16 + g + 8 * (lane & 1)) * kKB2 + k32];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma_e4m3_e2m1_bid<0, UNIT>(acc[mi][j], a0, a1, a2, a3, b0[j], b1[j], sfa, sfb[j]);
            }
          }
        };

        do_unit(std::integral_constant<uint16_t, 0>{});
        do_unit(std::integral_constant<uint16_t, 1>{});
        if (ko < kK2Full) {
          do_unit(std::integral_constant<uint16_t, 2>{});
          do_unit(std::integral_constant<uint16_t, 3>{});
        }
      }
      if (ko + 1 < kK2Blocks) {
        const int nst = st ^ 1;
        cp_async_wait<0>();
        if (ko + 1 < kK2Full) {
          if (tid == 0) mbar_wait(&tma_mbar[nst], (tma_ph >> nst) & 1u);
          tma_ph ^= (1u << nst);
        }
        __syncthreads();
      }
    }

    // All threads done with smA/smB -> write BF16 tile into aliased sO[128][256] (XOR-swizzled).
    __syncthreads();
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mw * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = 32 * nw + 8 * j + 2 * t;
          const int c8_0 = (c >> 3) ^ (r0 & 3), c8_1 = (c >> 3) ^ (r1 & 3), sub = c & 7;
          if (r0 < rows)
            *reinterpret_cast<uint32_t*>(&sO[r0 * N_TILE + (c8_0 << 3) + sub]) =
                pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          if (r1 < rows)
            *reinterpret_cast<uint32_t*>(&sO[r1 * N_TILE + (c8_1 << 3) + sub]) =
                pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
    __syncthreads();

    // Ordered-ticket L2-pinned FP32 combine -> add shared_out LAST -> round ONCE to BF16 -> scatter!
    const uint32_t tk_base = static_cast<uint32_t>(g_idx) * 6u;
    const bool is_last_for_loc = (nb_base + loc + a.B >= a.ncb256);
    const int band_col = loc * N_TILE;
    for (int half = 0; half < 2; ++half) {
      const int r_base = half * 64;
      const int h_valid = min(64, max(0, rows - r_base));
      if (h_valid <= 0) break;

      uint32_t rem_mask = 0u;
#pragma unroll
      for (int rs = 0; rs < 4; ++rs)
        if (warp + rs * 16 < h_valid) rem_mask |= (1u << rs);

      int my_tok = 0;
      uint32_t my_slot = 0u;
      bool my_is_last = false;
      uint32_t* my_tptr = nullptr;
      if (lane < 4 && ((rem_mask >> lane) & 1u)) {
        const int lr = r_base + warp + lane * 16;
        my_tok = sm_tok[lr];
        const uint8_t sb = sm_slot[lr];
        my_slot = static_cast<uint32_t>(sb & 7u);
        my_is_last = ((sb & 8u) != 0);
        my_tptr = a.tickets + static_cast<size_t>(my_tok - a.tok_base) * a.B + loc;
      }

      int empty_sweeps = 0;
      while (rem_mask != 0u) {
        bool lane_ready = false;
        if (lane < 4 && ((rem_mask >> lane) & 1u)) {
          const uint32_t expected = tk_base + my_slot;
          lane_ready = (expected == 0u) ? true : (ld_acq_gpu_u32(my_tptr) == expected);
        }
        const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & 0xFu;
        if (ready_mask == 0u) {
          ++empty_sweeps;
          if (empty_sweeps > 8) __nanosleep(64u);
          else if (empty_sweeps > 2) __nanosleep(32u);
          continue;
        }
        empty_sweeps = 0;
        rem_mask &= ~ready_mask;
        uint32_t rel_mask = 0u;

#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
          if ((ready_mask & (1u << rs)) == 0u) continue;
          const int lr = r_base + warp + rs * 16;
          const int tok = sm_tok[lr];
          const uint8_t sb = sm_slot[lr];
          const uint32_t slot = static_cast<uint32_t>(sb & 7u);
          const bool is_last = ((sb & 8u) != 0);
          const int ltok = tok - a.tok_base;
          float4* acc_f4 =
              reinterpret_cast<float4*>(a.band_fp32 + static_cast<size_t>(ltok) * band_stride + band_col);

          // Each lane handles 4 cols at [4*lane..+3] and 4 cols at [128+4*lane..+3] -> 100% coalesced!
          const int c4_0 = lane, c4_1 = lane + 32;
          const uint2 bv0 = *reinterpret_cast<const uint2*>(
              &sO[lr * N_TILE + (((c4_0 >> 1) ^ (lr & 3)) << 3) + ((c4_0 & 1) << 2)]);
          const uint2 bv1 = *reinterpret_cast<const uint2*>(
              &sO[lr * N_TILE + (((c4_1 >> 1) ^ (lr & 3)) << 3) + ((c4_1 & 1) << 2)]);
          float4 v0 = make_float4(bf16_lo(bv0.x), bf16_hi(bv0.x), bf16_lo(bv0.y), bf16_hi(bv0.y));
          float4 v1 = make_float4(bf16_lo(bv1.x), bf16_hi(bv1.x), bf16_lo(bv1.y), bf16_hi(bv1.y));

          float4 a0, a1;
          if (slot == 0u) {
            a0 = v0;
            a1 = v1;
          } else {
            const uint64_t rpol = (is_last && is_last_for_loc) ? pol_ef : pol_el;
            a0 = ldg_cg_f4(acc_f4 + lane, rpol);
            a1 = ldg_cg_f4(acc_f4 + lane + 32, rpol);
            a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
            a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
            a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
            a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
          }

          if (!is_last) {
            rel_mask |= (1u << rs);
            stg_cg_f4(acc_f4 + lane, a0, pol_el);
            stg_cg_f4(acc_f4 + lane + 32, a1, pol_el);
          } else {
            if (a.shared != nullptr) {
              uint2 sv0, sv1;
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(sv0.x), "=r"(sv0.y)
                           : "l"(a.shared + static_cast<size_t>(tok) * kDim + col_global + 4 * lane),
                             "l"(pol_ef));
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(sv1.x), "=r"(sv1.y)
                           : "l"(a.shared + static_cast<size_t>(tok) * kDim + col_global + 128 + 4 * lane),
                             "l"(pol_ef));
              a0.x = __fadd_rn(a0.x, bf16_lo(sv0.x)); a0.y = __fadd_rn(a0.y, bf16_hi(sv0.x));
              a0.z = __fadd_rn(a0.z, bf16_lo(sv0.y)); a0.w = __fadd_rn(a0.w, bf16_hi(sv0.y));
              a1.x = __fadd_rn(a1.x, bf16_lo(sv1.x)); a1.y = __fadd_rn(a1.y, bf16_hi(sv1.x));
              a1.z = __fadd_rn(a1.z, bf16_lo(sv1.y)); a1.w = __fadd_rn(a1.w, bf16_hi(sv1.y));
            }
            const uint2 out0 = make_uint2(pack_bf16x2(a0.x, a0.y), pack_bf16x2(a0.z, a0.w));
            const uint2 out1 = make_uint2(pack_bf16x2(a1.x, a1.y), pack_bf16x2(a1.z, a1.w));

            __nv_bfloat16* dst_row;
            int dst_col;
            if (sp_mode) {
              dst_row = sp_band_row(a, tok, band_cols);
              dst_col = (nb_base + loc) * N_TILE;
            } else {
              dst_row = a.out_2d + static_cast<size_t>(tok) * kDim;
              dst_col = col_global;
            }
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(dst_row + dst_col + 4 * lane), "r"(out0.x), "r"(out0.y), "l"(pol_ef) : "memory");
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(dst_row + dst_col + 128 + 4 * lane), "r"(out1.x), "r"(out1.y), "l"(pol_ef) : "memory");

            if (is_last_for_loc) {
              __syncwarp();
              if (lane < 8) asm volatile("discard.global.L2 [%0], 128;" :: "l"(acc_f4 + lane * 8) : "memory");
              if (lane == 0) a.tickets[static_cast<size_t>(ltok) * a.B + loc] = 0u;
            } else {
              rel_mask |= (1u << rs);
            }
          }
        }
        if (rel_mask != 0u) {
          fence_acq_rel_gpu();
          __syncwarp();
          if (lane < 4 && ((rel_mask >> lane) & 1u)) {
            const uint32_t next_tk = my_is_last ? (tk_base + 6u) : (tk_base + my_slot + 1u);
            st_rel_gpu_u32(my_tptr, next_tk);
          }
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace
}  // namespace ds41

extern "C" {

int vllm_moe_prep(
    const void* topk_ids, int ids_is_int64, const float* topk_weights,
    int M, int E,
    int* off, int* cursor,
    void* tiles96, int* ntiles96,
    void* tiles128, int* ntiles128,
    uint32_t* work_ctrs, int n_ctrs,
    int* perm_tok, float* perm_w, uint8_t* perm_slot,
    int slice_cap,
    void* stream_ptr) {
  if (M <= 0 || E <= 0 || E > ds41::kMaxE) return -1;
  int n_slices = 1, slice_len = M;
  ds41::compute_w2_slices(M, slice_cap, n_slices, slice_len);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  const int scatter_grid = (M + 255) / 256;
  if (ids_is_int64) {
    ds41::k_moe_hist_plan<int64_t><<<1, 1024, 0, st>>>(
        static_cast<const int64_t*>(topk_ids), M, E, n_slices, slice_len, off, cursor,
        static_cast<int4*>(tiles96), ntiles96, static_cast<int4*>(tiles128), ntiles128,
        work_ctrs, n_ctrs);
    ds41::k_moe_scatter_sort<int64_t><<<scatter_grid, 256, 0, st>>>(
        static_cast<const int64_t*>(topk_ids), topk_weights, M, E, n_slices, slice_len, cursor,
        perm_tok, perm_w, perm_slot);
  } else {
    ds41::k_moe_hist_plan<int32_t><<<1, 1024, 0, st>>>(
        static_cast<const int32_t*>(topk_ids), M, E, n_slices, slice_len, off, cursor,
        static_cast<int4*>(tiles96), ntiles96, static_cast<int4*>(tiles128), ntiles128,
        work_ctrs, n_ctrs);
    ds41::k_moe_scatter_sort<int32_t><<<scatter_grid, 256, 0, st>>>(
        static_cast<const int32_t*>(topk_ids), topk_weights, M, E, n_slices, slice_len, cursor,
        perm_tok, perm_w, perm_slot);
  }
  return static_cast<int>(cudaGetLastError());
}

int vllm_moe_w1w3_ws96(
    const void* xq, const void* xs,
    const void* w13_tiles, const void* sfb8, const void* narrow, const void* base,
    const int* perm_tok, const float* perm_w,
    const void* tiles96, const int* ntiles96, int max_tiles96,
    void* hq, void* hs,
    int E, float swiglu_limit,
    void* stream_ptr) {
  if (max_tiles96 <= 0 || E <= 0) return 0;
  static bool attr_ok = []() {
    cudaFuncSetAttribute(ds41::k_vllm_moe_w1w3_ws96,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, ds41::kW13Smem);
    return true;
  }();
  (void)attr_ok;

  CUtensorMap tm{};
  if (!ds41::get_slab_tmap(w13_tiles, static_cast<int64_t>(E) * ds41::kN13Slabs * ds41::kK13Full, 64,
                           true, tm)) {
    return -2;
  }
  ds41::W13Args a{};
  a.xq = static_cast<const uint8_t*>(xq);
  a.xs = static_cast<const uint8_t*>(xs);
  a.sfb8 = static_cast<const uint8_t*>(sfb8);
  a.narrow = static_cast<const uint16_t*>(narrow);
  a.base = static_cast<const uint8_t*>(base);
  a.perm_tok = perm_tok;
  a.perm_w = perm_w;
  a.tiles96 = static_cast<const int4*>(tiles96);
  a.ntiles96 = ntiles96;
  a.hq = static_cast<uint8_t*>(hq);
  a.hs = static_cast<uint8_t*>(hs);
  a.swiglu_limit = swiglu_limit;

  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid(3, max_tiles96);
  ds41::k_vllm_moe_w1w3_ws96<<<grid, 512, ds41::kW13Smem, st>>>(a, tm);
  return static_cast<int>(cudaGetLastError());
}

int vllm_moe_w2_band(
    const void* hq, const void* hs,
    const void* w2_tiles, const void* w2_tails,
    const void* sfb8, const void* narrow, const void* base,
    const int* perm_tok, const uint8_t* perm_slot,
    const void* tiles128, const int* ntiles128,
    uint32_t* work_ctr, float* band_fp32, uint32_t* tickets,
    const void* shared,
    void* send_band, void* recv_band, void* out_2d,
    int M, int E, int local, int rank, int world, int cb256_0, int ncb256,
    int slice_cap, int ab_remap,
    void* stream_ptr) {
  if (M <= 0 || ncb256 <= 0) return 0;
  static int nsm = []() {
    int d = 0, n = 48;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
    cudaFuncSetAttribute(ds41::k_vllm_moe_w2_band,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, ds41::kW2Smem);
    return n;
  }();

  CUtensorMap tm{};
  if (!ds41::get_slab_tmap(w2_tiles, static_cast<int64_t>(E) * ds41::kN2Slabs * ds41::kK2Full, 64,
                           true, tm)) {
    return -2;
  }

  int n_slices = 1, slice_len = M;
  ds41::compute_w2_slices(M, slice_cap, n_slices, slice_len);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);

  ds41::W2BandArgs a{};
  a.hq = static_cast<const uint8_t*>(hq);
  a.hs = static_cast<const uint8_t*>(hs);
  a.w2_tiles = static_cast<const uint8_t*>(w2_tiles);
  a.w2_tails = static_cast<const uint8_t*>(w2_tails);
  a.sfb8 = static_cast<const uint8_t*>(sfb8);
  a.narrow = static_cast<const uint16_t*>(narrow);
  a.base = static_cast<const uint8_t*>(base);
  a.perm_tok = perm_tok;
  a.perm_slot = perm_slot;
  a.tiles128 = static_cast<const int4*>(tiles128);
  a.ntiles128 = ntiles128;
  a.band_fp32 = band_fp32;
  a.tickets = tickets;
  a.shared = static_cast<const __nv_bfloat16*>(shared);
  a.send_band = static_cast<__nv_bfloat16*>(send_band);
  a.recv_band = static_cast<__nv_bfloat16*>(recv_band);
  a.out_2d = static_cast<__nv_bfloat16*>(out_2d);
  a.M = M;
  a.local = local;
  a.rank = rank;
  a.world = world;
  a.cb256_0 = cb256_0;
  a.ncb256 = ncb256;
  a.ab_remap = ab_remap;

  // Zero-SM DirectMesh uses host-side RDMA, leaving all SMs free for W2 compute.
  const int grid_ctas = nsm;
  for (int s = 0; s < n_slices; ++s) {
    const int tok_base = s * slice_len;
    if (tok_base >= M) break;
    const int M_sub = (tok_base + slice_len <= M) ? slice_len : (M - tok_base);
    const size_t bytes_per_b = static_cast<size_t>(M_sub) * 256u * sizeof(float);
    int B = (bytes_per_b > 0) ? static_cast<int>((16u << 20) / bytes_per_b) : 4;
    if (B < 1) B = 1;
    if (B > 4) B = 4;
    if (B > ncb256) B = ncb256;
    a.work_ctr = work_ctr + s;
    a.B = B;
    a.tok_base = tok_base;
    a.tok_end = tok_base + M_sub;
    a.slice_idx = s;
    ds41::k_vllm_moe_w2_band<<<grid_ctas, 512, ds41::kW2Smem, st>>>(a, tm);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  return 0;
}

}  // extern "C"
