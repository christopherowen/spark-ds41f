// Can a constant read placed AFTER the wait return old data? And how does one placed before it behave?
//
// Kernel A (writer), one block per SM: reads the whole buffer into its SM's L1 (PRE: 0 no, 1 ordinary, 2 constant), waits until every block has done so,
// spins, then block i writes part i of the buffer with this round's value. Kernel K (reader) is launched while A runs (programmatic stream serialization),
// and reads the buffer: before its wait (early), or after it, ordinary or constant. It counts values that are not this round's.
//   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a probe.cu -o probe && ./probe [ROUNDS]
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <cuda_runtime.h>

#define OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int WORDS = 16384, THREADS = 256;  // 64 KiB: fits an L1

__device__ __forceinline__ unsigned plain(const unsigned* p) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ unsigned constant(const unsigned* p) { unsigned v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }

template <int PRE>
__global__ void __launch_bounds__(THREADS, 1) writer(unsigned* buf, unsigned* arrived, unsigned* sink, unsigned round, int blocks, int spin) {
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
  unsigned sum = 0;
  if (PRE) for (int i = threadIdx.x; i < WORDS; i += THREADS) sum += PRE == 2 ? constant(buf + i) : plain(buf + i);
  if (sum == 0x12345678u) sink[0] = sum;
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(arrived, 1u);
  while (*(volatile unsigned*)arrived < (unsigned)blocks) __nanosleep(64);
  __syncthreads();
  unsigned x = round;
  for (int i = 0; i < spin; ++i) x = x * 1664525u + 1013904223u;
  if (x == 0x9abcdef0u) sink[1] = x;
  const int per = WORDS / blocks + 1;
  for (int i = blockIdx.x * per + threadIdx.x; i < min((int)(blockIdx.x + 1) * per, WORDS); i += THREADS) buf[i] = round;
}

template <int CONSTANT, int EARLY>
__global__ void __launch_bounds__(THREADS, 1) reader(const unsigned* buf, const unsigned* zero, unsigned* stale, unsigned round) {
  unsigned bad = 0;
  if (EARLY) {
    for (int i = threadIdx.x; i < WORDS; i += THREADS) bad += (CONSTANT ? constant(buf + i) : plain(buf + i)) != round;
    cudaGridDependencySynchronize();
  } else {
    cudaGridDependencySynchronize();
    const unsigned shift = *(const volatile unsigned*)zero;  // the address depends on a value read after the wait, so the read cannot move ahead of it
    for (int i = threadIdx.x; i < WORDS; i += THREADS) bad += (CONSTANT ? constant(buf + i + shift) : plain(buf + i + shift)) != round;
  }
  if (bad) atomicAdd(stale, bad);
}

template <typename F, typename... A>
void launch(F f, int blocks, bool chained, cudaStream_t s, A... a) {
  cudaLaunchConfig_t c{};
  c.gridDim = dim3(blocks); c.blockDim = dim3(THREADS); c.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at; c.numAttrs = chained ? 1 : 0;
  OK(cudaLaunchKernelEx(&c, f, a...));
}

template <int PRE, int CONSTANT, int EARLY>
void run(int rounds, int blocks, cudaStream_t s, unsigned* buf, unsigned* arrived, unsigned* sink, unsigned* zero, unsigned* stale) {
  for (int chained = 1; chained >= 0; --chained) {
    OK(cudaMemsetAsync(stale, 0, 4, s));
    unsigned hit = 0, total = 0, before = 0;
    for (int r = 1; r <= rounds; ++r) {
      OK(cudaMemsetAsync(arrived, 0, 4, s));
      launch(writer<PRE>, blocks, false, s, buf, arrived, sink, (unsigned)(r + chained * 1000000), blocks, 20000);
      launch(reader<CONSTANT, EARLY>, blocks, chained, s, (const unsigned*)buf, (const unsigned*)zero, stale, (unsigned)(r + chained * 1000000));
      OK(cudaMemcpy(&total, stale, 4, cudaMemcpyDeviceToHost));
      OK(cudaStreamSynchronize(s));
      hit += total != before; before = total;
    }
    printf("writer first reads: %-9s reader: %-8s %-15s %-22s rounds with old data %5u of %d, words %u\n", PRE == 0 ? "nothing" : PRE == 1 ? "ordinary" : "constant",
           CONSTANT ? "constant" : "ordinary", EARLY ? "before its wait" : "after its wait", chained ? "launched early" : "launched after the end", hit, rounds, total);
  }
}

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? atoi(argv[1]) : 2000;
  cudaDeviceProp p; OK(cudaGetDeviceProperties(&p, 0));
  const int blocks = p.multiProcessorCount;
  cudaStream_t s; OK(cudaStreamCreate(&s));
  unsigned *buf, *small; OK(cudaMalloc(&buf, WORDS * 4)); OK(cudaMalloc(&small, 4096)); OK(cudaMemset(buf, 0, WORDS * 4)); OK(cudaMemset(small, 0, 4096));
  unsigned *arrived = small, *sink = small + 64, *zero = small + 256, *stale = small + 512;
  printf("%s, %d SMs, buffer %d KiB\n", p.name, blocks, WORDS * 4 / 1024);
  auto go = [&](auto pre, auto constant, auto early) { run<pre.value, constant.value, early.value>(rounds, blocks, s, buf, arrived, sink, zero, stale); };
  using std::integral_constant;
  integral_constant<int, 0> n0; integral_constant<int, 1> n1; integral_constant<int, 2> n2;
  go(n0, n0, n0); go(n0, n1, n0); go(n1, n0, n0); go(n1, n1, n0); go(n2, n0, n0); go(n2, n1, n0);
  go(n0, n0, n1); go(n0, n1, n1);
}
