// Does a call that manages the L2 cache's persisting lines hold up copies on another stream until the kernels queued before it are done?
// mHC calls cudaCtxResetPersistingL2Cache at the end of every attention, when all of its kernels are queued (tilelang/mhc.py), and sets a window on the stream.
// The compute stream gets 40 kernels, 160 ms, with the call after the first AFTER of them. Then the copy stream gets 96 pieces of 1 MiB.
// Printed: how long the call held the CPU, and the ms after the last launch until the work, the first and the last piece are done.
//   nvcc -O3 -std=c++17 -arch=sm_121 l2_reset.cu -o l2_reset -lcuda && ./l2_reset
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
  char *gpu, *slots, *pinned; uint32_t* sink;
  CK(cudaMalloc(&gpu, big)); CK(cudaMalloc(&slots, 128 * MiB)); CK(cudaMalloc(&sink, 4)); CK(cudaHostAlloc(&pinned, 128 * MiB, 0));
  CK(cudaMemset(gpu, 1, big)); memset(pinned, 2, 128 * MiB);
  cudaStream_t compute, copies; CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
  int turns = 20;
  auto launch = [&](cudaStream_t s) { work<<<96, 256, 0, s>>>((const uint4*)gpu, big, turns, sink, false); };
  auto window = [&](cudaStream_t s, bool on) {
    cudaStreamAttrValue v; memset(&v, 0, sizeof v);
    if (on) { v.accessPolicyWindow.base_ptr = gpu; v.accessPolicyWindow.num_bytes = 8 * MiB; v.accessPolicyWindow.hitRatio = 1.0f;
              v.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting; v.accessPolicyWindow.missProp = cudaAccessPropertyNormal; }
    CK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &v));
  };
  launch(compute); CK(cudaDeviceSynchronize());
  double t0 = now(); for (int i = 0; i < 10; i++) launch(compute); CK(cudaDeviceSynchronize());
  turns = std::max(1, int(20 * 4.0 / ((now() - t0) / 10)));
  enum { NOTHING, WINDOW, RESET, LIMIT_SAME, LIMIT_OTHER, WINDOW_AND_RESET };
  const char* names[] = {"nothing", "a window on the stream, and off", "reset the persisting lines", "set the same limit again", "set another limit", "window, off, reset"};
  printf("%-34s %6s %8s %8s %8s %8s\n", "the call", "after", "call ms", "work", "first", "last");
  CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 12 * MiB));
  for (int round = 0; round < 2; round++) for (int call = 0; call < 6; call++) for (int after : {1, 20, 40}) {
    CK(cudaDeviceSynchronize());
    cudaEvent_t end, first, last; for (cudaEvent_t* v : {&end, &first, &last}) CK(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
    double held = 0;
    if (call == WINDOW || call == WINDOW_AND_RESET) window(compute, true);
    for (int i = 0; i < 40; i++) {
      launch(compute);
      if (i + 1 != after) continue;
      double t = now();
      if (call == WINDOW || call == WINDOW_AND_RESET) window(compute, false);
      if (call == RESET || call == WINDOW_AND_RESET) CK(cudaCtxResetPersistingL2Cache());
      if (call == LIMIT_SAME) CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 12 * MiB));
      if (call == LIMIT_OTHER) CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (round ? 8 : 10) * MiB));
      held = now() - t;
    }
    CK(cudaEventRecord(end, compute));
    double t = now();
    for (int i = 0; i < PIECES; i++) { CK(cudaMemcpyAsync(slots + i * MiB, pinned + i * MiB, MiB, cudaMemcpyHostToDevice, copies)); if (i == 0) CK(cudaEventRecord(first, copies)); }
    CK(cudaEventRecord(last, copies));
    cudaEvent_t e[] = {end, first, last}; double seen[3] = {-1, -1, -1};
    for (int left = 3; left > 0;) for (int i = 0; i < 3; i++) if (seen[i] < 0 && cudaEventQuery(e[i]) == cudaSuccess) { seen[i] = now() - t; left--; }
    printf("%-34s %6d %8.2f %8.1f %8.1f %8.1f\n", names[call], after, held, seen[0], seen[1], seen[2]); fflush(stdout);
    if (call == LIMIT_OTHER) CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 12 * MiB));
  }
}
