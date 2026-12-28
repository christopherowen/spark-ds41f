// When do expert copies on a stream of their own finish while another stream has kernels queued?
//
// The compute stream gets KERNELS kernels, about 200 ms of work. In the middle of that queue there may be one more
// operation (the "blocker"): a copy or a memset as PyTorch issues it for copy_(), clone(), cpu() or zero_(), or copies on
// a third stream that waits for the middle of the compute stream, as the KV cache's store to the drive does. Then the
// copy stream gets PIECES copies of 1 MiB from pinned to GPU memory. Printed: when the compute stream reached the
// middle, when it ended, and when the first and the last piece were there, in ms after the pieces were issued.
//
//   nvcc -O3 -std=c++17 -arch=native copy_queue.cu -o copy_queue && ./copy_queue
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t ck_error = (x); if (ck_error != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(ck_error)); exit(1); } } while (0)
constexpr size_t MiB = 1 << 20, PIECE = MiB;
constexpr int PIECES = 96, KERNELS = 100;

static double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Reads memory like the engine's kernels, on every SM.
__global__ void work(const uint4* p, size_t bytes, int turns, uint32_t* sink) {
  size_t per = bytes / gridDim.x / 16;
  uint32_t a = 0;
  for (int turn = 0; turn < turns; turn++) {
    const uint4* q = p + (blockIdx.x + turn * 37) % gridDim.x * per;
    for (size_t o = threadIdx.x; o < per; o += blockDim.x) { uint4 v = q[o]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (a == 0x12345678u) *sink = a;
}

__global__ void copy_kernel(const uint4* s, uint4* d, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = s[i];
}

int main() {
  const size_t big = 480 * MiB;
  char *gpu, *slots, *other, *pinned, *pinned2;
  uint32_t* sink;
  CK(cudaMalloc(&gpu, big)); CK(cudaMalloc(&slots, 256 * MiB)); CK(cudaMalloc(&other, 256 * MiB)); CK(cudaMalloc(&sink, 4));
  CK(cudaHostAlloc(&pinned, 256 * MiB, 0)); CK(cudaHostAlloc(&pinned2, 256 * MiB, 0));
  CK(cudaMemset(gpu, 1, big)); memset(pinned, 2, 256 * MiB); memset(pinned2, 3, 256 * MiB);
  cudaStream_t compute, copies, third;
  CK(cudaStreamCreateWithFlags(&third, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
  cudaEvent_t middle, end, first, last;
  CK(cudaEventCreateWithFlags(&middle, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&end, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&first, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&last, cudaEventDisableTiming));

  const char* blockers[] = {"nothing", "pinned to GPU 4 KiB", "pinned to GPU 1 MiB", "GPU to pinned 4 KiB",
                            "GPU to pinned 1 MiB", "GPU to GPU 4 KiB", "GPU to GPU 1 MiB", "GPU to GPU 64 MiB", "memset 64 MiB",
                            "3rd stream to pinned", "3rd stream to GPU"};
  const char* ways[] = {"copy", "copy, overlap flag", "batch, overlap flag", "kernel"};
  for (int big_kernels = 0; big_kernels < 2; big_kernels++) {
    // The same work as 100 kernels of 2 ms or as 4 of 50 ms: a kernel cannot be interrupted by another.
    const int kernels = big_kernels ? 4 : KERNELS;
    const int turns = big_kernels ? KERNELS / 4 : 1;
    auto run_work = [&](int count) {
      for (int i = 0; i < count; i++) work<<<96, 256, 0, compute>>>((const uint4*)gpu, big, turns, sink);
    };
    printf("\n%d kernels\n%-22s %-20s %8s %8s %8s %8s\n", kernels, "in the queue", "experts by", "middle", "end", "first", "last");
    for (int b = 0; b < (big_kernels ? 1 : 11); b++) {
      for (int w = 0; w < 4; w++) {
        std::vector<std::vector<double>> seen(4);
        for (int round = 0; round < 4; round++) {
          CK(cudaDeviceSynchronize());
          run_work(kernels / 2);
          switch (b) {
            case 1: CK(cudaMemcpyAsync(other, pinned2, 4096, cudaMemcpyHostToDevice, compute)); break;
            case 2: CK(cudaMemcpyAsync(other, pinned2, MiB, cudaMemcpyHostToDevice, compute)); break;
            case 3: CK(cudaMemcpyAsync(pinned2, other, 4096, cudaMemcpyDeviceToHost, compute)); break;
            case 4: CK(cudaMemcpyAsync(pinned2, other, MiB, cudaMemcpyDeviceToHost, compute)); break;
            case 5: CK(cudaMemcpyAsync(other, other + 128 * MiB, 4096, cudaMemcpyDeviceToDevice, compute)); break;
            case 6: CK(cudaMemcpyAsync(other, other + 128 * MiB, MiB, cudaMemcpyDeviceToDevice, compute)); break;
            case 7: CK(cudaMemcpyAsync(other, other + 128 * MiB, 64 * MiB, cudaMemcpyDeviceToDevice, compute)); break;
            case 8: CK(cudaMemsetAsync(other, 0, 64 * MiB, compute)); break;
          }
          CK(cudaEventRecord(middle, compute));
          if (b >= 9) {
            // Like the store of the KV cache to the drive: a stream that waits for the compute stream, then copies.
            CK(cudaStreamWaitEvent(third, middle, 0));
            for (int i = 0; i < 8; i++) {
              if (b == 9) CK(cudaMemcpyAsync(pinned2 + i * 224 * 1024, other + i * 224 * 1024, 224 * 1024, cudaMemcpyDeviceToHost, third));
              else CK(cudaMemcpyAsync(other + i * 224 * 1024, pinned2 + i * 224 * 1024, 224 * 1024, cudaMemcpyHostToDevice, third));
            }
          }
          run_work(kernels - kernels / 2);
          CK(cudaEventRecord(end, compute));
          double start = now();
          cudaMemcpyAttributes attr;
          memset(&attr, 0, sizeof attr);
          attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
          attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
          if (w == 2) {
            std::vector<void*> d(PIECES); std::vector<const void*> s(PIECES); std::vector<size_t> n(PIECES, PIECE);
            for (int i = 0; i < PIECES; i++) { d[i] = slots + i * PIECE; s[i] = pinned + i * PIECE; }
            size_t index = 0;
            CK(cudaMemcpyBatchAsync(d.data(), s.data(), n.data(), PIECES, &attr, &index, 1, copies));
            CK(cudaEventRecord(first, copies));
          } else {
            for (int i = 0; i < PIECES; i++) {
              char *d = slots + i * PIECE, *s = pinned + i * PIECE;
              if (w == 0) CK(cudaMemcpyAsync(d, s, PIECE, cudaMemcpyHostToDevice, copies));
              if (w == 1) CK(cudaMemcpyWithAttributesAsync(d, s, PIECE, &attr, copies));
              if (w == 3) copy_kernel<<<96, 256, 0, copies>>>((const uint4*)s, (uint4*)d, PIECE / 16);
              if (i == 0) CK(cudaEventRecord(first, copies));
            }
          }
          CK(cudaEventRecord(last, copies));
          cudaEvent_t events[] = {middle, end, first, last};
          double at[4] = {-1, -1, -1, -1};
          for (int left = 4; left > 0;)
            for (int i = 0; i < 4; i++)
              if (at[i] < 0 && cudaEventQuery(events[i]) == cudaSuccess) { at[i] = now() - start; left--; }
          if (round > 0) for (int i = 0; i < 4; i++) seen[i].push_back(at[i]);
        }
        double m[4];
        for (int i = 0; i < 4; i++) { std::sort(seen[i].begin(), seen[i].end()); m[i] = seen[i][seen[i].size() / 2]; }
        printf("%-22s %-20s %8.1f %8.1f %8.1f %8.1f\n", blockers[b], ways[w], m[0], m[1], m[2], m[3]);
        fflush(stdout);
      }
    }
  }
}
