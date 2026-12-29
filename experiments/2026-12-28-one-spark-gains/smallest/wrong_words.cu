// SPDX-License-Identifier: Apache-2.0
//
// A kernel reads wrong words from private memory that is never written after the start, while Linux clears the pages'
// accessed bits (here by MADV_COLD; its own ageing of memory does the same).
//   nvcc -O2 -std=c++17 -o wrong_words wrong_words.cu && ./wrong_words [SECONDS [locked]]
// "locked" calls mlock first: Linux then never clears the bits, and no word is wrong. Exit 1 if a word was wrong.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
using word = unsigned long long;
constexpr size_t bytes = 256u << 20, words = bytes / sizeof(word);

struct Found { word count, at, got; };

// Word i holds i.
__global__ void read_all(const volatile word *memory, Found *found) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) {
        const word got = memory[i];
        if (got != i && atomicAdd(&found->count, 1ull) == 0) { found->at = i; found->got = got; }
    }
}

int main(int argc, char **argv) {
    const double seconds = argc > 1 ? atof(argv[1]) : 30;
    const size_t page = sysconf(_SC_PAGESIZE);
    word *memory = (word *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (size_t i = 0; i < words; i++) memory[i] = i;
    if (argc > 2 && mlock(memory, bytes)) { perror("mlock"); return 2; }
    Found *found;
    if (cudaMallocHost(&found, sizeof *found) != cudaSuccess) { puts("no CUDA device"); return 2; }
    std::atomic<bool> stop{false};
    std::thread ageing([&] {  // 1 to 256 pages somewhere, every half millisecond; more at once and the kernel hardly gets on
        while (!stop) {
            const size_t length = page << rand() % 9, at = rand() % ((bytes - length) / page + 1) * page;
            madvise((char *)memory + at, length, MADV_COLD); usleep(500);
        }
    });
    const auto begin = std::chrono::steady_clock::now();
    long launches = 0, wrong_launches = 0; word wrong_words = 0;
    for (; std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() < seconds; launches++) {
        *found = {};
        read_all<<<4096, 256>>>(memory, found);
        if (const cudaError_t e = cudaDeviceSynchronize()) { puts(cudaGetErrorString(e)); return 2; }
        if (!found->count) continue;
        if (wrong_launches++ < 5)
            printf("launch %ld: %llu wrong words; the first: word %llu of page %llu reads as %llu, word %llu of the same page; the CPU reads %llu\n", launches, found->count,
                   found->at % (page / 8), found->at / (page / 8), found->got, found->got % (page / 8), memory[found->at]);
        wrong_words += found->count;
    }
    stop = true; ageing.join();
    printf("page size %zu: %ld of %ld launches read wrong words, %llu words in all\n", page, wrong_launches, launches, wrong_words);
    return wrong_launches != 0;
}
