// Shared sm_121a (GB10) PTX primitives for vLLM spark-ds41f prefill acceleration.
// Compiled WITHOUT --use_fast_math to guarantee exact IEEE FP32/BF16 rounding.
#pragma once

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace ds41 {

// ---------- Shared memory addressing & async copies ----------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_async16_pol(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
               :: "r"(dst), "l"(src), "r"(pred ? 16 : 0), "l"(pol) : "memory");
}

__device__ __forceinline__ void cp_async16_ptr(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}

// ---------- L2 cache policies & hinted memory ops ----------

__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_first.L2::evict_normal.b64 %0, 0.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void stg128_pol(void* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

__device__ __forceinline__ float4 ldg_cg_f4(const float4* p, uint64_t pol) {
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p), "l"(pol));
  return r;
}

__device__ __forceinline__ void stg_cg_f4(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// ---------- mbarrier & 3D TMA ----------

__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(m)), "r"(cnt) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(m)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(smem_u32(m)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_u32(m);
  asm volatile(
      "{\n .reg .pred P1;\n MBAR_W_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      " @!P1 bra MBAR_W_%=;\n}\n"
      :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            uint32_t mbar_addr, int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// ---------- ldmatrix & Tensor Core MMAs (sm_121a) ----------

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}

__device__ __forceinline__ void ldsm4_u32(uint32_t addr, uint32_t& r0, uint32_t& r1,
                                          uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

template <uint16_t BID_A, uint16_t BID_B>
__device__ __forceinline__ void mma_e4m3_e4m3_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID_A), "h"((uint16_t)0),
        "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

template <uint16_t BID_A, uint16_t BID_B>
__device__ __forceinline__ void mma_e4m3_e2m1_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID_A), "h"((uint16_t)0),
        "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

// Eight packed e2m1 nibbles (32 bits, low nibble first) -> two 4-byte registers b0, b1 with values in bits 5:2.
__device__ __forceinline__ void e2m1x8_expand(uint32_t pk, uint32_t& b0, uint32_t& b1) {
  const uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
  const uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
  b0 = __byte_perm(lo, hi, 0x5140u);
  b1 = __byte_perm(lo, hi, 0x7362u);
}

// ---------- Format conversions, RoPE, SwiGLU, MXFP8 cast ----------

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

__device__ __forceinline__ float bfround(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[2 * j] = bf16_lo(w[j]);
    v[2 * j + 1] = bf16_hi(w[j]);
  }
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Native 1-instruction FP16 widening helpers for sparse attention (exact for E4M3, E2M1, and BF16 in FP16 range).
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}

__device__ __forceinline__ uint32_t e2m1x2_h2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}

__device__ __forceinline__ uint32_t ue8m0_h(uint32_t e) {
  const int k = static_cast<int>(e) - 127;
  return k >= -14 ? static_cast<uint32_t>(k + 15) << 10 : (k >= -24 ? (1u << (k + 24)) : 0u);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 r = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}

// Two E4M3 bytes (low 16 bits of v) -> bf16x2 (exact for all 254 finite E4M3 values including subnormals).
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t v) {
  uint32_t h2;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(h2) : "r"(v));
  uint16_t b0, b1;
  asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b0) : "h"(static_cast<uint16_t>(h2 & 0xFFFFu)));
  asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b1) : "h"(static_cast<uint16_t>(h2 >> 16)));
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
}

// Two E2M1 nibbles (low byte of v, low nibble first) -> bf16x2 (native sm_121a 1 instruction, exact).
__device__ __forceinline__ uint32_t e2m1x2_bf16x2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.bf16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}

// UE8M0 byte e -> bf16x2 (both halves = 2^(e-127), exact match to sparse_mla.py shift << 7).
__device__ __forceinline__ uint32_t ue8m0_bf16x2(uint32_t e) {
  const uint32_t h = (e & 0xFFu) << 7;
  return h | (h << 16);
}

__device__ __forceinline__ uint32_t bfmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),
                             *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Exact match to spark_ds41 rope.py (GPT-J interleaved pairs with ieee fmaf).
__device__ __forceinline__ void rope_pair_fwd(float& x0, float& x1, float c, float s) {
  const float a = x0, b = x1;
  x0 = __fmaf_rn(a, c, -__fmul_rn(b, s));
  x1 = __fmaf_rn(a, s, __fmul_rn(b, c));
}

__device__ __forceinline__ void rope_pair_inv(float& x0, float& x1, float c, float s) {
  const float a = x0, b = x1;
  x0 = __fmaf_rn(a, c, __fmul_rn(b, s));
  x1 = __fmaf_rn(a, -s, __fmul_rn(b, c));
}

// Exact match to spark_ds41 gemm.py _reference_cast: amax floor 1e-4, ceil(log2(amax / 448)).
__device__ __forceinline__ uint32_t act_scale_byte(float amax) {
  const float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  const uint32_t b = __float_as_uint(v);
  return ((b - 1u) >> 23) + 1u;
}

// Exact 32-element block quantize across 4 adjacent lanes (8 values per lane).
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  uint16_t p0, p1, p2, p3;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(v[1] * inv), "f"(v[0] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(v[3] * inv), "f"(v[2] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(v[5] * inv), "f"(v[4] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(v[7] * inv), "f"(v[6] * inv));
  return make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                    static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

__device__ __forceinline__ uint8_t quant_e4m3_scalar(float v, uint32_t e) {
  const float inv = __uint_as_float((254u - e) << 23);
  uint16_t p;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p) : "f"(0.f), "f"(v * inv));
  return static_cast<uint8_t>(p & 0xFFu);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float swiglu_clamp(float gt, float up, float limit, bool has_limit) {
  if (has_limit) {
    if (gt > limit) gt = limit;
    if (up > limit) up = limit;
    if (up < -limit) up = -limit;
  }
  return (gt / (1.0f + expf(-gt))) * up;
}

}  // namespace ds41
