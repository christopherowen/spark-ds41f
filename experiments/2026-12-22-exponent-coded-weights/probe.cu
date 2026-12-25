// SPDX-License-Identifier: Apache-2.0
// Streams a weight matrix into registers, raw or exponent-coded, and hashes it.
// Not a GEMM: the hash stands where the MMAs would read the decoded fragments.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include "exponent_code.h"

namespace {

// Each step's eight weights enter the lane's hash in order.
__device__ __forceinline__ uint32_t consume(uint32_t hash, uint32_t a, uint32_t b) {
  return ((hash ^ a) * 0x01000193u ^ b) * 0x01000193u;
}

struct Raw {
  const uint8_t *weights;
  uint4 low, high;

  __device__ __forceinline__ void load(int tile, int lane) {
    const uint4 *at = reinterpret_cast<const uint4 *>(weights + int64_t(tile) * 1024 + 32 * lane);
    low = at[0];
    high = at[1];
  }
  template <typename Sink> __device__ __forceinline__ void decode(int, Sink &&sink) {
    sink(0, low.x, low.y);
    sink(1, low.z, low.w);
    sink(2, high.x, high.y);
    sink(3, high.z, high.w);
  }
};

// Exclusive sum over the warp's lanes; `total` gets the whole sum.
__device__ __forceinline__ uint32_t warp_scan(uint32_t value, int lane, uint32_t &total) {
  uint32_t sum = value;
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t below = __shfl_up_sync(0xffffffffu, sum, d);
    if (lane >= d) sum += below;
  }
  total = __shfl_sync(0xffffffffu, sum, 31);
  return sum - value;
}

struct Coded {
  const uint8_t *fixed;
  const uint32_t *offsets, *tail;
  uint32_t lut;
  uint4 nibbles;
  uint64_t tags, codes;
  const uint32_t *words;
  uint32_t escapes_at;

  __device__ __forceinline__ void load(int tile, int lane) {
    const uint8_t *at = fixed + int64_t(tile) * 768;
    nibbles = *reinterpret_cast<const uint4 *>(at + 16 * lane);
    tags = *reinterpret_cast<const uint64_t *>(at + 512 + 8 * lane);
    words = tail + offsets[tile];
    const uint32_t start = warp_scan(exc::code_bits(tags), lane, escapes_at);
    const uint32_t *w = words + (start >> 5);
    codes = exc::window(w[0], w[1], w[2], start & 31);
  }
  template <typename Sink> __device__ __forceinline__ void decode(int lane, Sink &&sink) {
    const uint32_t part[4] = {nibbles.x, nibbles.y, nibbles.z, nibbles.w};
    uint32_t out[8], escaped = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = exc::decode4(part[i >> 1] >> (16 * (i & 1)), tags, codes, lut, escaped);
    if (__any_sync(0xffffffffu, escaped != 0)) {
      uint32_t total;
      uint32_t at = escapes_at + 4 * warp_scan(__popc(escaped), lane, total);
#pragma unroll
      for (int i = 0; i < 32; ++i)
        if ((escaped >> i) & 1) {
          const uint32_t value =
              uint32_t(exc::window(words[at >> 5], words[(at >> 5) + 1], 0, at & 31)) & 15u;
          out[i >> 2] |= value << (8 * (i & 3) + 3);
          at += 4;
        }
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) sink(step, out[2 * step], out[2 * step + 1]);
  }
};

// One warp per eight output rows; each reads its row group's tiles along K.
template <typename Source>
__global__ void stream(Source source, int k_tiles, int32_t *hashes) {
  const int lane = threadIdx.x & 31;
  const int group = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  uint32_t hash = 0x811c9dc5u;
  Source next = source;
  next.load(group * k_tiles, lane);
  for (int k = 0; k < k_tiles; ++k) {
    Source now = next;
    if (k + 1 < k_tiles) next.load(group * k_tiles + k + 1, lane);  // before decoding
    now.decode(lane, [&](int, uint32_t a, uint32_t b) { hash = consume(hash, a, b); });
  }
  hashes[group * 32 + lane] = int32_t(hash);
}

// The decoded weights themselves, in lane order, for the byte check.
template <typename Source>
__global__ void materialize(Source source, int k_tiles, uint32_t *out) {
  const int lane = threadIdx.x & 31;
  const int group = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  for (int k = 0; k < k_tiles; ++k) {
    const int tile = group * k_tiles + k;
    Source now = source;
    now.load(tile, lane);
    uint32_t *at = out + int64_t(tile) * 256 + 8 * lane;
    now.decode(lane, [&](int step, uint32_t a, uint32_t b) {
      at[2 * step] = a;
      at[2 * step + 1] = b;
    });
  }
}

template <typename Source>
void launch(const Source &source, int64_t tiles, int64_t k_tiles, int64_t warps,
            const torch::Tensor &out, bool bytes) {
  TORCH_CHECK(k_tiles > 0 && tiles % (k_tiles * warps) == 0, "blocks must be whole");
  TORCH_CHECK(warps == 2 || warps == 4 || warps == 8, "2, 4 or 8 warps a block");
  const int64_t need = bytes ? tiles * 1024 : tiles / k_tiles * 32 * 4;
  TORCH_CHECK(int64_t(out.nbytes()) == need, "output size");
  c10::cuda::CUDAGuard guard(out.device());
  const auto queue = c10::cuda::getCurrentCUDAStream();
  const int blocks = int(tiles / k_tiles / warps), threads = int(warps * 32);
  if (bytes)
    materialize<Source><<<blocks, threads, 0, queue>>>(source, int(k_tiles), static_cast<uint32_t *>(out.data_ptr()));
  else
    stream<Source><<<blocks, threads, 0, queue>>>(source, int(k_tiles), static_cast<int32_t *>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check(const torch::Tensor &t, torch::ScalarType type) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type, "tensor kind");
}

}  // namespace

void raw(torch::Tensor weights, int64_t k_tiles, int64_t warps, torch::Tensor out, bool bytes) {
  check(weights, torch::kUInt8);
  TORCH_CHECK(weights.numel() % 1024 == 0, "whole tiles");
  Raw source{};
  source.weights = weights.data_ptr<uint8_t>();
  launch(source, weights.numel() / 1024, k_tiles, warps, out, bytes);
}

void coded(torch::Tensor fixed, torch::Tensor offsets, torch::Tensor tail, int64_t lut,
           int64_t k_tiles, int64_t warps, torch::Tensor out, bool bytes) {
  check(fixed, torch::kUInt8);
  check(offsets, torch::kInt32);
  check(tail, torch::kInt32);
  TORCH_CHECK(fixed.numel() == offsets.numel() * 768, "whole tiles");
  Coded source{};
  source.fixed = fixed.data_ptr<uint8_t>();
  source.offsets = reinterpret_cast<const uint32_t *>(offsets.data_ptr<int32_t>());
  source.tail = reinterpret_cast<const uint32_t *>(tail.data_ptr<int32_t>());
  source.lut = uint32_t(lut);
  launch(source, offsets.numel(), k_tiles, warps, out, bytes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("raw", &raw);
  module.def("coded", &coded);
}
