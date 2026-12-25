// SPDX-License-Identifier: Apache-2.0
// Register decoder of exponent_code.py's layout: the arithmetic of one lane.
// The same code builds for the GPU probe (probe.cu) and for a CPU check
// (host_check.cpp), which runs the 32 lanes of a warp one after another.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define EXC_FN __device__ __forceinline__
#define EXC_POPC64(x) __popcll(x)
#else
#define EXC_FN static inline
#define EXC_POPC64(x) __builtin_popcountll(x)
#endif

namespace exc {

constexpr uint64_t kOdd = 0x5555555555555555ull;

// Code bits this lane owns: one for a tag of 2, two for a tag of 3.
EXC_FN uint32_t code_bits(uint64_t tags) {
  const uint64_t high = (tags >> 1) & kOdd;
  return uint32_t(EXC_POPC64(high)) + uint32_t(EXC_POPC64(high & tags));
}

// 64 bits from bit `shift` (< 32) of three consecutive words.
EXC_FN uint64_t window(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t shift) {
  const uint64_t low = (uint64_t(w1) << 32) | w0;
  return shift == 0 ? low : (low >> shift) | (uint64_t(w2) << (64 - shift));
}

// Four nibbles to the low halves of four bytes.
EXC_FN uint32_t spread(uint32_t x) {
  x = (x | (x << 8)) & 0x00FF00FFu;
  return (x | (x << 4)) & 0x0F0F0F0Fu;
}

// Four weights: `nibbles` holds their signs and mantissas in its low 16 bits.
// Takes their tags and code bits off `tags` and `codes`, and shifts a set bit
// into `escaped` for each escape (its exponent bits are left zero).
EXC_FN uint32_t decode4(uint32_t nibbles, uint64_t &tags, uint64_t &codes,
                        uint32_t lut, uint32_t &escaped) {
  const uint32_t signs = spread(nibbles & 0xFFFFu);
  uint32_t out = ((signs & 0x08080808u) << 4) | (signs & 0x07070707u);
  uint32_t tag4 = uint32_t(tags) & 0xFFu;
  uint32_t code4 = uint32_t(codes) & 0xFFu;
  uint32_t used = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t tag = tag4 & 3u;
    const uint32_t some = tag >> 1;       // the tag has code bits
    const uint32_t two = some & tag;      // it has two
    const uint32_t code = tag + two + (code4 & (some | (two << 1)));
    out |= ((lut >> (4 * code)) & 15u) << (8 * i + 3);
    escaped = (escaped >> 1) | ((code == 7u) ? 0x80000000u : 0u);
    code4 >>= some + two;
    used += some + two;
    tag4 >>= 2;
  }
  tags >>= 8;
  codes >>= used;
  return out;
}

}  // namespace exc
