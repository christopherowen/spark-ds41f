// Do copies on another stream finish while a stream has a long chain of kernels queued? What copy_queue.cu of
// 2026-12-28-copies-during-prompts did not have: many short kernels, kernels chained by programmatic dependent launch, many streams, slots in mapped
// memory (cuMemMap), and more than one copy or memset among the kernels.
// The compute stream gets about 160 ms of work, then the copy stream 96 pieces of 1 MiB. Printed: ms after that until the work, the first and the last piece are done.
//   nvcc -O3 -std=c++17 -arch=native chain_queue.cu -o chain_queue -lcuda && ./chain_queue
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
  cudaStream_t compute; CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  std::vector<cudaStream_t> other(80);
  for (auto& s : other) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto launch = [&](cudaStream_t s, int turns, bool chained) {
    cudaLaunchConfig_t c; memset(&c, 0, sizeof c); c.gridDim = dim3(96); c.blockDim = dim3(256); c.stream = s;
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a; c.numAttrs = chained ? 1 : 0;
    CK(cudaLaunchKernelEx(&c, work, (const uint4*)gpu, big, turns, sink, chained));
  };
  launch(compute, 20, false); CK(cudaDeviceSynchronize());
  double t0 = now(); launch(compute, 200, false); CK(cudaDeviceSynchronize());
  const double per_turn = (now() - t0) / 200;
  printf("connections %s, a kernel of 1 ms has %.0f turns\n%-9s %-8s %-50s %8s %8s %8s\n", getenv("CUDA_DEVICE_MAX_CONNECTIONS") ? getenv("CUDA_DEVICE_MAX_CONNECTIONS") : "default",
         1 / per_turn, "kernels", "chained", "the copy stream", "work", "first", "last");

  char* other_memory; CK(cudaMalloc(&other_memory, 64 * MiB)); char* other_pinned; CK(cudaHostAlloc(&other_pinned, 64 * MiB, 0));
  // Slots as the engine has them: address space with physical memory mapped into it.
  CUmemAllocationProp prop; memset(&prop, 0, sizeof prop); prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  CUmemGenericAllocationHandle handle; CUdeviceptr mapped = 0; CUmemAccessDesc access; access.location = prop.location; access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemAddressReserve(&mapped, 128 * MiB, 0, 0, 0) || cuMemCreate(&handle, 128 * MiB, &prop, 0) || cuMemMap(mapped, 128 * MiB, 0, handle, 0) || cuMemSetAccess(mapped, 128 * MiB, &access, 1)) { puts("no mapped memory"); exit(1); }

  auto measure = [&](const char* name, int kernels, bool chained, int kind, char* to, int among, int many) {
    cudaStream_t copies = kind == 3 ? other[32] : other[0];
    double at[3];
    for (int round = 0; round < 3; round++) {
      CK(cudaDeviceSynchronize());
      cudaEvent_t end, first, last; for (cudaEvent_t* v : {&end, &first, &last}) CK(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
      for (int i = 0; i < kernels; i++) {
        launch(compute, std::max(1, int(160.0 / kernels / per_turn)), chained);
        if (many > 0 && i % std::max(1, kernels / many) == 0) {
          size_t at = size_t(i % 60) * MiB;
          if (among == 1) CK(cudaMemcpyAsync(other_memory + at, other_pinned + at, 4096, cudaMemcpyHostToDevice, compute));
          if (among == 2) CK(cudaMemcpyAsync(other_pinned + at, other_memory + at, 4096, cudaMemcpyDeviceToHost, compute));
          if (among == 3) CK(cudaMemcpyAsync(other_memory + at, other_memory + at + 2 * MiB, MiB, cudaMemcpyDeviceToDevice, compute));
          if (among == 4) CK(cudaMemsetAsync(other_memory + at, 0, MiB, compute));
        }
      }
      CK(cudaEventRecord(end, compute));
      if (kind == 1) for (int i = 1; i < 80; i++) CK(cudaStreamWaitEvent(other[i], end, 0)); // as the layers' side streams do
      if (kind == 2) CK(cudaStreamWaitEvent(copies, end, 0));
      double t = now();
      for (int i = 0; i < PIECES; i++) { CK(cudaMemcpyAsync(to + i * MiB, pinned + i * MiB, MiB, cudaMemcpyHostToDevice, copies)); if (i == 0) CK(cudaEventRecord(first, copies)); }
      CK(cudaEventRecord(last, copies));
      cudaEvent_t e[] = {end, first, last}; double seen[3] = {-1, -1, -1};
      for (int left = 3; left > 0;) for (int i = 0; i < 3; i++) if (seen[i] < 0 && cudaEventQuery(e[i]) == cudaSuccess) { seen[i] = now() - t; left--; }
      if (round == 1) memcpy(at, seen, sizeof at);
    }
    printf("%-9d %-8s %-50s %8.1f %8.1f %8.1f\n", kernels, chained ? "yes" : "no", name, at[0], at[1], at[2]); fflush(stdout);
  };
  for (int kernels : {40, 1600}) for (int chained = 0; chained < 2; chained++) {
    measure("a stream of its own", kernels, chained, 0, slots, 0, 0);
    measure("others wait for the work", kernels, chained, 1, slots, 0, 0);
    measure("it waits for the work itself", kernels, chained, 2, slots, 0, 0);
    measure("the 33rd stream", kernels, chained, 3, slots, 0, 0);
    measure("to mapped memory", kernels, chained, 0, (char*)mapped, 0, 0);
  }
  const char* names[] = {"", "pinned to GPU 4 KiB", "GPU to pinned 4 KiB", "GPU to GPU 1 MiB", "memset 1 MiB"};
  for (int among = 1; among < 5; among++) for (int many : {1, 8, 40, 200}) {
    char name[80]; snprintf(name, sizeof name, "among the kernels: %d x %s", many, names[among]);
    measure(name, 400, false, 0, slots, among, many);
  }
}
