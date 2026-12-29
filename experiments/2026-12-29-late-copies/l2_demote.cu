// Which accesses take the persisting mark off lines of the L2 cache again?
// 8 MiB are read twice under a persisting window (or not). Then one of several ways to take the mark off. Then the
// timed kernel goes over another buffer of 12 to 20 MiB again and again: marked lines leave it less of the 24 MiB cache.
//   nvcc -O3 -std=c++17 -arch=sm_121 l2_demote.cu -o l2_demote -lcuda && ./l2_demote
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
  const size_t slab_bytes = 8 * MiB;
  char *slab, *other; uint32_t* sink;
  CK(cudaMalloc(&slab, slab_bytes)); CK(cudaMalloc(&other, 32 * MiB)); CK(cudaMalloc(&sink, 4));
  CK(cudaMemset(slab, 1, slab_bytes)); CK(cudaMemset(other, 1, 32 * MiB));
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto read = [&](const char* at, size_t bytes, int turns) { work<<<96, 256, 0, s>>>((const uint4*)at, bytes, turns, sink, false); };
  auto window = [&](size_t bytes, cudaAccessProperty hit, float ratio) {
    cudaStreamAttrValue v; memset(&v, 0, sizeof v);
    if (bytes) { v.accessPolicyWindow.base_ptr = slab; v.accessPolicyWindow.num_bytes = bytes; v.accessPolicyWindow.hitRatio = ratio;
                 v.accessPolicyWindow.hitProp = hit; v.accessPolicyWindow.missProp = cudaAccessPropertyNormal; }
    CK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &v));
  };
  CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 12 * MiB));
  const char* names[] = {"never marked", "marked, left as it is", "marked, reset of the whole cache", "marked, read without a window",
                         "marked, read under a normal window", "marked, half of it under a normal window", "marked, other buffer only, 3 times"};
  printf("%-42s %6s %9s\n", "8 MiB", "MiB", "ms");
  for (int mib : {12, 16, 20}) {
    double ms[7][5];
    for (int round = 0; round < 5; round++) for (int way = 0; way < 7; way++) {
      CK(cudaDeviceSynchronize()); CK(cudaCtxResetPersistingL2Cache());
      read(other + 8 * MiB, 24 * MiB, 2);                       // the same start for every way
      if (way > 0) window(slab_bytes, cudaAccessPropertyPersisting, 1.0f);
      read(slab, slab_bytes, 2);
      window(0, cudaAccessPropertyNormal, 0);
      if (way == 2) { CK(cudaDeviceSynchronize()); CK(cudaCtxResetPersistingL2Cache()); }
      if (way == 3) read(slab, slab_bytes, 1);
      if (way == 4 || way == 5) { size_t part = way == 4 ? slab_bytes : slab_bytes / 2; window(part, cudaAccessPropertyNormal, 1.0f); read(slab, part, 1); window(0, cudaAccessPropertyNormal, 0); }
      if (way == 6) read(other, 24 * MiB, 3);
      read(other, mib * MiB, 1);
      CK(cudaDeviceSynchronize());
      double t = now(); read(other, mib * MiB, 40); CK(cudaDeviceSynchronize()); ms[way][round] = now() - t;
    }
    for (int way = 0; way < 7; way++) { std::sort(ms[way], ms[way] + 5); printf("%-42s %6d %9.3f  (%.3f to %.3f)\n", names[way], mib, ms[way][2], ms[way][0], ms[way][4]); }
  }
}
