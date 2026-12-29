// SPDX-License-Identifier: Apache-2.0
//
// How fast does a kernel read each kind of host memory? GB/s, medians.
//
//   nvcc -O2 -std=c++17 -o host_read_speed host_read_speed.cu && ./host_read_speed [REPEATS]
//
// registered         private mmap, set to 0, cudaHostRegister (flag 2), cudaHostGetDevicePointer
// locked+registered  the same with mlock before cudaHostRegister
// cudaHostAlloc, cudaMalloc  for comparison
//
// first: one pass over memory the CPU has just written. again: 50 passes in one kernel, per pass; 8 MiB fit the GPU's L2, 256 MiB do
// not. scattered: 128-byte lines in a random order, one pass. The kinds take turns, in changing order, so that drift hits all alike.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sys/mman.h>

using word = unsigned long long;

__global__ void read_lines(const word *memory, word lines, int passes, word step, word *out) {
    const word threads = (word)gridDim.x * blockDim.x / 16, me = ((word)blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x % 16;  // 16 threads share a 128-byte line
    word sum = 0;
    for (int pass = 0; pass < passes; pass++)
        for (word i = me; i < lines; i += threads) sum += *(const volatile word *)(memory + (i * step & (lines - 1)) * 16 + lane);
    if (sum == 1) *out = sum;
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { printf("%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

struct Kind { std::string name; char *host, *device; };

int main(int argc, char **argv) {
    const int repeats = argc > 1 ? atoi(argv[1]) : 15;
    const size_t size = 256 << 20;
    word *out; check(cudaMalloc(&out, 8), "cudaMalloc");
    std::vector<Kind> kinds;
    for (const bool lock : {false, true}) {
        char *p = (char *)mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), *d;
        memset(p, 0, size);
        const auto t = std::chrono::steady_clock::now();
        if (lock && mlock(p, size)) { perror("mlock"); return 1; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        check(cudaHostRegister(p, size, cudaHostRegisterMapped), "cudaHostRegister");
        check(cudaHostGetDevicePointer((void **)&d, p, 0), "cudaHostGetDevicePointer");
        if (lock) printf("mlock of 256 MiB: %.2f ms\n", ms);
        kinds.push_back({lock ? "locked+registered" : "registered", p, d});
    }
    char *h, *d;
    check(cudaHostAlloc((void **)&h, size, cudaHostAllocMapped), "cudaHostAlloc");
    kinds.push_back({"cudaHostAlloc", h, h});
    check(cudaMalloc(&d, size), "cudaMalloc");
    kinds.push_back({"cudaMalloc", nullptr, d});
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    std::map<std::string, std::vector<double>> seen;
    char *source = (char *)malloc(size);
    for (int r = -1; r < repeats; r++) {
        for (size_t k = 0; k < kinds.size(); k++) {
            const Kind &kind = kinds[r % 2 ? k : kinds.size() - 1 - k];
            for (const size_t bytes : {(size_t)8 << 20, size}) {
                for (const char *what : {"first", "again", "scattered"}) {
                    memset(kind.host ? kind.host : source, r + 2, bytes);
                    if (!kind.host) check(cudaMemcpy(kind.device, source, bytes, cudaMemcpyHostToDevice), "copy");
                    const int passes = !strcmp(what, "again") ? 50 : 1;
                    const word step = !strcmp(what, "scattered") ? 0x9E3779B1ull : 1;
                    if (passes > 1) read_lines<<<1536, 256>>>((const word *)kind.device, bytes / 128, 1, 1, out);
                    cudaEventRecord(a);
                    read_lines<<<1536, 256>>>((const word *)kind.device, bytes / 128, passes, step, out);
                    cudaEventRecord(b);
                    check(cudaEventSynchronize(b), "the read");
                    float ms; cudaEventElapsedTime(&ms, a, b);
                    if (r >= 0) seen[kind.name + "|" + (bytes == size ? "256 MiB" : "8 MiB") + "|" + what].push_back(bytes * (double)passes / ms / 1e6);
                }
            }
        }
    }
    printf("%-18s", "GB/s");
    for (const char *s : {"8 MiB", "256 MiB"}) for (const char *w : {"first", "again", "scattered"}) printf("%22s", (std::string(s) + " " + w).c_str());
    printf("\n");
    for (const Kind &kind : kinds) {
        printf("%-18s", kind.name.c_str());
        for (const char *s : {"8 MiB", "256 MiB"}) for (const char *w : {"first", "again", "scattered"}) {
            auto &v = seen[kind.name + "|" + s + "|" + w];
            std::sort(v.begin(), v.end());
            char cell[64]; snprintf(cell, sizeof cell, "%.0f (%.0f-%.0f)", v[v.size() / 2], v[v.size() / 4], v[v.size() * 3 / 4]);
            printf("%22s", cell);
        }
        printf("\n");
    }
}
