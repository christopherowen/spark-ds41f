// Do copies finish while a stream has kernels queued and other streams hold copies that wait for those kernels? In attention each layer's side streams
// do that: wait for the compute stream, compute, copy, and the compute stream waits for them. chain_queue.cu had only copies on the compute stream itself.
// The compute stream gets 40 kernels, 160 ms; at even distances a side stream waits for it, copies, and the compute stream waits for the copy.
// Then the copy stream gets 96 pieces of 1 MiB. Printed: ms after that until the work, the first and the last piece are done.
//   nvcc -O3 -std=c++17 -arch=sm_121 side_copies.cu -o side_copies -lcuda && ./side_copies
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t ck_error = (x); if (ck_error != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(ck_error)); exit(1); } } while (0)
constexpr size_t MiB = 1 << 20;
constexpr int PIECES = 96;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void work(const uint4* p, size_t bytes, int turns, uint32_t* sink, bool chained) {
  if (chained) { cudaGridDependencySynchronize(); cudaTriggerProgrammaticLaunchCompletion(); }
  size_t per = bytes / gridDim.x / 16;
  uint32_t a = 0;
  for (int t = 0; t < turns; t++) {
    const uint4* q = p + (blockIdx.x + t * 37) % gridDim.x * per;
    for (size_t o = threadIdx.x; o < per; o += blockDim.x) { uint4 v = q[o]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (a == 0x12345678u) *sink = a;
}

int main() {
  const size_t big = 24 * MiB;
  char *gpu, *slots, *pinned, *other_gpu, *other_pinned; uint32_t* sink;
  CK(cudaMalloc(&gpu, big)); CK(cudaMalloc(&slots, 128 * MiB)); CK(cudaMalloc(&other_gpu, 128 * MiB)); CK(cudaMalloc(&sink, 4));
  CK(cudaHostAlloc(&pinned, 128 * MiB, 0)); CK(cudaHostAlloc(&other_pinned, 128 * MiB, 0));
  CK(cudaMemset(gpu, 1, big)); memset(pinned, 2, 128 * MiB); memset(other_pinned, 3, 128 * MiB);
  cudaStream_t compute, copies; CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
  std::vector<cudaStream_t> side(32);
  for (auto& s : side) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto launch = [&](cudaStream_t s, int turns) { work<<<96, 256, 0, s>>>((const uint4*)gpu, big, turns, sink, false); };
  launch(compute, 20); CK(cudaDeviceSynchronize());
  double t0 = now(); launch(compute, 200); CK(cudaDeviceSynchronize());
  const int turns = std::max(1, int(4.0 / ((now() - t0) / 200)));
  const char* kinds[] = {"nothing", "GPU to GPU", "pinned to GPU", "GPU to pinned", "memset"};
  printf("connections %s\n%-14s %8s %8s %-6s %8s %8s %8s\n", getenv("CUDA_DEVICE_MAX_CONNECTIONS") ? getenv("CUDA_DEVICE_MAX_CONNECTIONS") : "default", "side copies", "KiB", "streams", "back", "work", "first", "last");
  auto measure = [&](int kind, size_t bytes, int streams, bool back) {
    double at[3];
    for (int round = 0; round < 2; round++) {
      CK(cudaDeviceSynchronize());
      std::vector<cudaEvent_t> events;
      auto event = [&](cudaStream_t s) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); CK(cudaEventRecord(e, s)); events.push_back(e); return e; };
      for (int i = 0; i < 40; i++) {
        launch(compute, turns);
        if (streams > 0 && (i + 1) * streams / 40 != i * streams / 40) {
          int j = (i + 1) * streams / 40 - 1; cudaStream_t s = side[j]; size_t o = size_t(j) * 2 * MiB;
          CK(cudaStreamWaitEvent(s, event(compute), 0));
          if (kind == 1) CK(cudaMemcpyAsync(other_gpu + o, other_gpu + 64 * MiB + o, bytes, cudaMemcpyDeviceToDevice, s));
          if (kind == 2) CK(cudaMemcpyAsync(other_gpu + o, other_pinned + o, bytes, cudaMemcpyHostToDevice, s));
          if (kind == 3) CK(cudaMemcpyAsync(other_pinned + o, other_gpu + o, bytes, cudaMemcpyDeviceToHost, s));
          if (kind == 4) CK(cudaMemsetAsync(other_gpu + o, 0, bytes, s));
          if (back) CK(cudaStreamWaitEvent(compute, event(s), 0));
        }
      }
      cudaEvent_t end = event(compute);
      double t = now(); cudaEvent_t first = nullptr;
      for (int i = 0; i < PIECES; i++) { CK(cudaMemcpyAsync(slots + i * MiB, pinned + i * MiB, MiB, cudaMemcpyHostToDevice, copies)); if (i == 0) first = event(copies); }
      cudaEvent_t e[] = {end, first, event(copies)}; double seen[3] = {-1, -1, -1};
      for (int left = 3; left > 0;) for (int i = 0; i < 3; i++) if (seen[i] < 0 && cudaEventQuery(e[i]) == cudaSuccess) { seen[i] = now() - t; left--; }
      memcpy(at, seen, sizeof at);
      CK(cudaDeviceSynchronize()); for (auto v : events) CK(cudaEventDestroy(v));
    }
    printf("%-14s %8zu %8d %-6s %8.1f %8.1f %8.1f\n", kinds[kind], bytes / 1024, streams, back ? "yes" : "no", at[0], at[1], at[2]); fflush(stdout);
  };
  measure(0, 0, 0, false);
  for (int kind = 0; kind < 5; kind++) for (size_t bytes : {size_t(4096), 2 * MiB}) for (int streams : {1, 2, 4, 8, 20}) measure(kind, bytes, streams, true);
  for (int kind = 1; kind < 4; kind++) measure(kind, 2 * MiB, 20, false);
}
