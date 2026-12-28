// Can one address range hold GPU memory and, behind it, memory that the drive writes and the GPU reads?
//
// The kernels find an expert by its slot's number, so slots of both kinds need one range. Two ways are tried:
//   mapped  cuMemCreate memory of the host's node, mapped behind GPU memory, with access for the CPU
//   placed  huge pages of the process placed right behind a range that cuMemAddressReserve was asked to put there
// For each: whether the CPU can write, whether io_uring registers it, whether an O_DIRECT read lands (and the GPU sees it, also
// where its L2 held the old bytes), and the GPU's read rate: once, and pieces of 12 MiB four times.
//
//   nvcc -O3 -std=c++17 slot_memory.cu -o slot_memory -lcuda && ./slot_memory FILE     (FILE: 64 MiB or more on the drive)
#include <cuda.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t ck_error = (x); if (ck_error != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(ck_error)); exit(1); } } while (0)
constexpr size_t MiB = 1 << 20, HALF = 512 * MiB, PIECE = 12 * MiB;

__global__ void read_registers(const uint4* p, size_t bytes, int turns, uint32_t* sink) {
  size_t per = bytes / gridDim.x / 16;
  uint32_t a = 0;
  for (int turn = 0; turn < turns; turn++) {
    const uint4* q = p + (blockIdx.x + turn * 37) % gridDim.x * per;
    for (size_t o = threadIdx.x; o < per; o += blockDim.x) { uint4 v = q[o]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (a == 0x12345678u) *sink = a;
}
__global__ void add_up(const uint32_t* p, size_t n, unsigned long long* out) {
  unsigned long long a = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a += p[i];
  atomicAdd(out, a);
}

static double rate(const char* p, size_t set, int turns, int pieces, uint32_t* sink) {
  std::vector<double> all;
  for (int round = 0; round < 5; round++) {
    CK(cudaDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < pieces; i++) read_registers<<<96, 256>>>((const uint4*)(p + i * set), set, turns, sink);
    CK(cudaDeviceSynchronize());
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (round > 0) all.push_back((double)set * turns * pieces / s / 1e9);
  }
  std::sort(all.begin(), all.end());
  return all[all.size() / 2];
}
static int registers_buffer(void* p, size_t n) {
  io_uring_params params;
  memset(&params, 0, sizeof params);
  int fd = (int)syscall(__NR_io_uring_setup, 8, &params);
  if (fd < 0) return errno;
  iovec v{p, n};
  int e = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &v, 1) < 0 ? errno : 0;
  close(fd);
  return e;
}
static unsigned long long gpu_sum(const char* p, size_t n, unsigned long long* cell) {
  unsigned long long got = 0;
  CK(cudaMemcpy(cell, &got, 8, cudaMemcpyHostToDevice));
  add_up<<<96, 256>>>((const uint32_t*)p, n / 4, cell);
  CK(cudaMemcpy(&got, cell, 8, cudaMemcpyDeviceToHost));
  return got;
}

// base: the GPU's part; tail: the other, behind it or before it.
static void report(const char* name, char* base, char* tail, const char* file, uint32_t* sink, unsigned long long* cell) {
  char* border = std::max(base, tail);
  printf("%s, GPU memory %p, the other part %p\n", name, (void*)base, (void*)tail); fflush(stdout);
  CK(cudaMemset(base, 1, HALF)); CK(cudaMemset(tail, 1, HALF));
  printf("  GPU sum across the border %s\n", gpu_sum(border - 64 * MiB, 128 * MiB, cell) == 32ull * MiB * 0x01010101ull ? "right" : "WRONG"); fflush(stdout);
  printf("  GPU reads: GPU part %.0f GB/s once, %.0f four times; other part %.0f once, %.0f four times\n", rate(base, HALF, 1, 1, sink),
         rate(base, PIECE, 4, HALF / PIECE, sink), rate(tail, HALF, 1, 1, sink), rate(tail, PIECE, 4, HALF / PIECE, sink));
  fflush(stdout);
  int probe[2];
  if (pipe(probe) != 0) return;
  // write() from the range gives EFAULT where the CPU has no access, instead of a fault.
  bool can_read = write(probe[1], tail, 1) == 1;
  printf("  the CPU can read it: %s\n", can_read ? "yes" : strerror(errno)); fflush(stdout);
  int e = registers_buffer(tail, 64 * MiB);
  printf("  io_uring registers it: %s\n", e ? strerror(e) : "yes"); fflush(stdout);
  int fd = open(file, O_RDONLY | O_DIRECT);
  if (fd < 0) { printf("  %s: %s\n", file, strerror(errno)); return; }
  void* wanted;
  if (posix_memalign(&wanted, 65536, 5 * PIECE)) return;
  for (size_t o = 0; o < 5 * PIECE;) { ssize_t n = pread(fd, (char*)wanted + o, 5 * PIECE - o, o); if (n <= 0) { printf("  the file is too short\n"); return; } o += n; }
  int wrong = 0;
  double seconds = 0;
  for (int turn = 0; turn < 20; turn++) {
    size_t from = turn % 5 * PIECE;
    unsigned long long want = 0;
    for (size_t i = 0; i < PIECE / 4; i++) want += ((uint32_t*)((char*)wanted + from))[i];
    read_registers<<<96, 256>>>((const uint4*)tail, PIECE, 8, sink);  // the old bytes are in the L2 now
    CK(cudaDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    for (size_t o = 0; o < PIECE;) {
      ssize_t n = pread(fd, tail + o, std::min(PIECE - o, MiB), from + o);
      if (n <= 0) { printf("  an O_DIRECT read into it: %s\n", strerror(errno)); return; }
      o += n;
    }
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    wrong += gpu_sum(tail, PIECE, cell) != want;
  }
  printf("  O_DIRECT reads into it: yes, %d of 20 sums wrong, %.1f GB/s one after the other\n", wrong, 20 * PIECE / seconds / 1e9); fflush(stdout);
}

static CUresult map(CUdeviceptr at, size_t n, CUmemLocationType where, int id) {
  CUmemAllocationProp prop;
  memset(&prop, 0, sizeof prop);
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = where;
  prop.location.id = id;
  CUmemGenericAllocationHandle handle;
  CUresult r = cuMemCreate(&handle, n, &prop, 0);
  if (r == CUDA_SUCCESS) r = cuMemMap(at, n, 0, handle, 0);
  CUmemAccessDesc gpu;
  memset(&gpu, 0, sizeof gpu);
  gpu.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  gpu.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return r == CUDA_SUCCESS ? cuMemSetAccess(at, n, &gpu, 1) : r;
}

// Whether the process has nothing at an address yet, tried by taking it.
static bool free_at(CUdeviceptr at) {
  void* p = mmap((void*)at, HALF, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
  if (p == MAP_FAILED) return false;
  munmap(p, HALF);
  return p == (void*)at;
}
static bool way_fits(CUdeviceptr base) { return free_at(base + HALF) || (base > HALF && free_at(base - HALF)); }

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* file = argv[1];
  // Each way in a process of its own: one that faults leaves the others.
  for (int way = 0; way < 2; way++) {
    fflush(stdout);
    pid_t child = fork();
    if (child) { int status; waitpid(child, &status, 0); if (WIFSIGNALED(status)) printf("  ended by signal %d\n", WTERMSIG(status)); continue; }
    uint32_t* sink;
    unsigned long long* cell;
    CK(cudaMalloc(&sink, 4)); CK(cudaMalloc(&cell, 8));
    CUdeviceptr base = 0;
    if (way == 0) {
      CUresult r = cuMemAddressReserve(&base, 2 * HALF, 0, 0, 0);
      CUresult gpu = r ? r : map(base, HALF, CU_MEM_LOCATION_TYPE_DEVICE, 0);
      CUresult host = gpu ? gpu : map(base + HALF, HALF, CU_MEM_LOCATION_TYPE_HOST_NUMA, 0);
      printf("mapped: reserve %d, GPU memory %d, the host node's memory %d\n", r, gpu, host);
      if (host) _exit(0);
      struct { CUmemLocationType type; const char* name; } cpu[] = {{CU_MEM_LOCATION_TYPE_HOST, "HOST"}, {CU_MEM_LOCATION_TYPE_HOST_NUMA, "HOST_NUMA"}, {CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT, "HOST_NUMA_CURRENT"}};
      for (auto& c : cpu) {
        CUmemAccessDesc access;
        memset(&access, 0, sizeof access);
        access.location.type = c.type;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        printf("  access for the CPU as %s: %d\n", c.name, cuMemSetAccess(base + HALF, HALF, &access, 1));
      }
    } else {
      // Which addresses does CUDA give when asked? A free place of the process, and some round ones.
      char* found = (char*)mmap(nullptr, 2 * HALF + 4 * MiB, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      munmap(found, 2 * HALF + 4 * MiB);
      std::vector<uintptr_t> places = {((uintptr_t)found + 2 * MiB - 1) & ~(2 * MiB - 1)};
      for (int bit = 33; bit < 48; bit++) places.push_back((uintptr_t)1 << bit);
      CUdeviceptr own = 0;
      CK((cudaError_t)cuMemAddressReserve(&own, HALF, 0, 0, 0));
      printf("placed: CUDA's own choice %p; asked for and got:", (void*)own);
      bool done = false;
      for (uintptr_t at : places) {
        CUdeviceptr got = 0;
        CUresult r = cuMemAddressReserve(&got, HALF, 0, (CUdeviceptr)at, 0);
        printf(" %p %s", (void*)at, r ? "refused" : got == at ? "yes" : "elsewhere");
        if (!r && !done && way_fits(got)) { base = got; done = true; printf(" (used)"); }
        else if (!r) cuMemAddressFree(got, HALF);
      }
      printf("\n");
      if (!done && way_fits(own)) { base = own; done = true; printf("  used: CUDA's own choice\n"); }
      if (!done) { printf("  no range has room for huge pages before or behind it\n"); _exit(0); }
      bool behind = free_at(base + HALF);
      char* pages = (char*)(behind ? base + HALF : base - HALF);
      void* tail = mmap(pages, HALF, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
      CUresult r = map(base, HALF, CU_MEM_LOCATION_TYPE_DEVICE, 0);
      printf("  huge pages %s the range %p: %s, GPU memory %d\n", behind ? "behind" : "before", (void*)base, tail == pages ? "yes" : strerror(errno), r);
      if (r || tail != pages) _exit(0);
      madvise(tail, HALF, MADV_HUGEPAGE);
      memset(tail, 1, HALF);
      printf("  registered with CUDA: %s\n", cudaGetErrorString(cudaHostRegister(tail, HALF, cudaHostRegisterMapped)));
      if (!behind) { report("placed", (char*)base, pages, file, sink, cell); _exit(0); }
    }
    report(way == 0 ? "mapped" : "placed", (char*)base, (char*)base + HALF, file, sink, cell);
    fflush(stdout);
    _exit(0);
  }
}
