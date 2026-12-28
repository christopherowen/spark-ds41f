// How fast do experts reach their slots while the GPU computes, and what does it cost the kernels?
//
// One stream gets about 200 ms of kernels of one kind. Meanwhile pieces of 1 MiB are copied from pinned to GPU memory,
// with at most 64 on their way, until the kernels are done. Printed for each kind of load and each way to copy: the
// copies' rate, and the time of the kernels with and without them. "none" has no kernels: the rate over 100 ms.
//
//   nvcc -O3 -std=c++17 -arch=native copy_rate.cu -o copy_rate && ./copy_rate
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t ck_error = (x); if (ck_error != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(ck_error)); exit(1); } } while (0)
constexpr size_t MiB = 1 << 20, PIECE = MiB, BIG = 480 * MiB;
constexpr int RING = 64, GROUP = 4;  // pieces on their way, and pieces an event stands for
constexpr size_t STEP = 8192;

static double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Reads through registers.
__global__ void read_registers(const uint4* p, size_t bytes, int turns, uint32_t* sink) {
  size_t per = bytes / gridDim.x / 16;
  uint32_t a = 0;
  for (int turn = 0; turn < turns; turn++) {
    const uint4* q = p + (blockIdx.x + turn * 37) % gridDim.x * per;
    for (size_t o = threadIdx.x; o < per; o += blockDim.x) { uint4 v = q[o]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (a == 0x12345678u) *sink = a;
}

// Reads in bulk into shared memory, eight copies on their way in each block, as the matrix kernels do.
__global__ void read_bulk(const uint4* p, size_t bytes, int turns, uint32_t* sink) {
  __shared__ alignas(128) uint8_t buffer[8][STEP];
  __shared__ uint64_t barrier[8];
  if (threadIdx.x) return;
  for (int i = 0; i < 8; i++)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(&barrier[i])), "r"(1) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  size_t per = bytes / gridDim.x;
  uint32_t phase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool used[8] = {false, false, false, false, false, false, false, false};
  auto wait = [&](int s) {
    uint32_t m = (uint32_t)__cvta_generic_to_shared(&barrier[s]);
    int ok = 0;
    while (!ok)
      asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.s32 %0, 1, 0, q; }"
                   : "=r"(ok) : "r"(m), "r"(phase[s]) : "memory");
    phase[s] ^= 1;
  };
  uint32_t n = 0;
  for (int turn = 0; turn < turns; turn++) {
    const uint8_t* q = (const uint8_t*)p + (blockIdx.x + turn * 37) % gridDim.x * per;
    for (size_t o = 0; o + STEP <= per; o += STEP) {
      int s = n++ & 7;
      if (used[s]) wait(s);
      used[s] = true;
      uint32_t m = (uint32_t)__cvta_generic_to_shared(&barrier[s]), d = (uint32_t)__cvta_generic_to_shared(buffer[s]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(m), "r"((int)STEP) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(d), "l"(q + o), "r"((int)STEP), "r"(m) : "memory");
    }
  }
  for (int s = 0; s < 8; s++) if (used[s]) wait(s);
  if (buffer[0][5] == 251 && buffer[1][7] == 3 && buffer[2][9] == 77 && buffer[3][11] == 91) *sink = 1;
}

// Reads one half and writes the other.
__global__ void read_and_write(uint4* p, size_t bytes, int turns) {
  size_t half = bytes / 32, per = half / gridDim.x;
  for (int turn = 0; turn < turns * 2; turn++) {
    size_t at = (blockIdx.x + turn * 37) % gridDim.x * per;
    for (size_t o = threadIdx.x; o < per; o += blockDim.x) p[half + at + o] = p[at + o];
  }
}

// Computes without touching memory.
__global__ void compute_only(int turns, uint32_t* sink) {
  float a = threadIdx.x * 1e-3f, b = blockIdx.x * 1e-3f;
  for (int i = 0; i < turns * 400000; i++) { a = a * 0.999f + b; b = b * 0.998f + a; }
  if (a == 12345.0f) *sink = 1;
}

__global__ void copy_kernel(const uint4* s, uint4* d, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = s[i];
}

int main() {
  char *gpu, *slots, *pinned;
  uint32_t* sink;
  CK(cudaMalloc(&gpu, BIG)); CK(cudaMalloc(&slots, 1024 * MiB)); CK(cudaMalloc(&sink, 4)); CK(cudaHostAlloc(&pinned, RING * PIECE, 0));
  CK(cudaMemset(gpu, 1, BIG)); memset(pinned, 2, RING * PIECE);
  cudaStream_t compute, usual, second, urgent;
  CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&usual, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithPriority(&urgent, cudaStreamNonBlocking, -1));
  cudaEvent_t end, landed[RING / GROUP];
  CK(cudaEventCreateWithFlags(&end, cudaEventDisableTiming));
  for (int i = 0; i < RING / GROUP; i++) CK(cudaEventCreateWithFlags(&landed[i], cudaEventDisableTiming));

  const char* loads[] = {"none", "compute only", "register reads", "bulk reads", "reads and writes"};
  const char* ways[] = {"no copies", "copy engine", "copy engine, 2 streams", "kernel", "kernel, urgent stream", "kernel, 4 MiB"};
  printf("%-18s %-8s %-24s %10s %12s\n", "load", "kernels", "copies by", "GB/s", "kernels, ms");
  for (int load = 0; load < 5; load++) {
    for (int turns : {1, 25}) {  // kernels of about 2 ms, or of 50 ms
      if (load == 0 && turns > 1) continue;
      for (int way = 0; way < 6; way++) {
        std::vector<double> rate, took;
        for (int round = 0; round < 4; round++) {
          CK(cudaDeviceSynchronize());
          double start = now();
          for (int i = 0; load > 0 && i < 100 / turns; i++) {
            if (load == 1) compute_only<<<96, 256, 0, compute>>>(turns, sink);
            if (load == 2) read_registers<<<96, 256, 0, compute>>>((const uint4*)gpu, BIG, turns, sink);
            if (load == 3) read_bulk<<<48, 32, 0, compute>>>((const uint4*)gpu, BIG, turns, sink);
            if (load == 4) read_and_write<<<96, 256, 0, compute>>>((uint4*)gpu, BIG, turns);
          }
          CK(cudaEventRecord(end, compute));
          const int groups = RING / GROUP;
          long issued = 0, done = 0;  // groups
          double ended = 0;
          while (true) {
            if (load > 0 ? cudaEventQuery(end) == cudaSuccess : now() - start > 100) { ended = now(); break; }
            if (way == 0) continue;
            while (done < issued && cudaEventQuery(landed[done % groups]) == cudaSuccess) done++;
            if (issued - done == groups) continue;
            int g = (int)(issued % groups);
            char *d = slots + (size_t)(issued % 256) * GROUP * PIECE, *s = pinned + (size_t)g * GROUP * PIECE;
            cudaStream_t stream = way == 4 ? urgent : way == 2 && (issued & 1) ? second : usual;
            if (way == 5) {
              copy_kernel<<<96, 256, 0, stream>>>((const uint4*)s, (uint4*)d, GROUP * PIECE / 16);
            } else {
              for (int i = 0; i < GROUP; i++) {
                if (way <= 2) CK(cudaMemcpyAsync(d + i * PIECE, s + i * PIECE, PIECE, cudaMemcpyHostToDevice, stream));
                else copy_kernel<<<96, 256, 0, stream>>>((const uint4*)(s + i * PIECE), (uint4*)(d + i * PIECE), PIECE / 16);
              }
            }
            CK(cudaEventRecord(landed[g], stream));
            issued++;
          }
          if (round > 0) {
            rate.push_back(done * (double)(GROUP * PIECE) / 1e6 / (ended - start));
            took.push_back(ended - start);
          }
        }
        std::sort(rate.begin(), rate.end()); std::sort(took.begin(), took.end());
        printf("%-18s %-8s %-24s %10.1f %12.1f\n", loads[load], load == 0 ? "-" : turns == 1 ? "short" : "long", ways[way], rate[1], took[1]);
        fflush(stdout);
      }
    }
  }
}
