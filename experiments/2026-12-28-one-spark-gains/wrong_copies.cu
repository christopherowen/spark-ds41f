// SPDX-License-Identifier: Apache-2.0
//
// Do copies from ordinary process memory to the GPU ever deliver wrong words while the kernel pages the source out or ages it?
//
//   nvcc -O2 -std=c++17 -o wrong_copies wrong_copies.cu && ./wrong_copies KIND EVENT SECONDS BYTES OFFSET [CALL]
//
// KIND   private | registered (posix_memalign, cudaHostRegister) | cuda (cudaHostAlloc)      EVENT  none | cold | pageout |
//        fresh (only with "back": the CPU has never touched the pages that the GPU writes)
// BYTES  length of one copy                  OFFSET start of each copy within its first 64 KiB page (a multiple of 8)
// CALL   sync (default, cudaMemcpy) | async (cudaMemcpyAsync and a wait) | back (cudaMemcpyAsync from the GPU; the CPU checks)
//
// The names of the words and the helper that flushes after 20 ms are those of wrong_words.cu. Copies go to GPU memory, where a
// kernel checks them, so the check itself reads no ordinary memory. "faults" are the page faults of the whole node.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

using word = unsigned long long;
struct Wrong { word at, got; };
constexpr int kept = 64;

__host__ __device__ word name(word round, word page, word place) { return 0xA5ull << 56 | (round & 0xFFFF) << 40 | page << 16 | place; }

// first: the place in the source, in words, of the copy's first word
__global__ void check_words(const word *copy, word words, word first, word per_page, word round, word *count, Wrong *wrong) {
    const word threads = (word)gridDim.x * blockDim.x;
    for (word i = (word)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += threads) {
        const word at = first + i, got = copy[i];
        if (got != name(round, at / per_page, at % per_page)) {
            const word n = atomicAdd(count, 1ull);
            if (n < kept) wrong[n] = {at, got};
        }
    }
}

__global__ void write_words(word *copy, word words, word first, word per_page, word round) {
    const word threads = (word)gridDim.x * blockDim.x;
    for (word i = (word)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += threads) copy[i] = name(round, (first + i) / per_page, (first + i) % per_page);
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { printf("%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

static long long faults_now() {
    char line[256]; long long v = 0;
    FILE *f = fopen("/proc/vmstat", "r");
    while (fgets(line, sizeof line, f)) if (sscanf(line, "pgfault %lld", &v) == 1) break;
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 6) { printf("usage: wrong_copies KIND EVENT SECONDS BYTES OFFSET [CALL]\n"); return 2; }
    const std::string kind = argv[1], event = argv[2], call = argc > 6 ? argv[6] : "sync";
    const double seconds = atof(argv[3]);
    const size_t bytes = strtoull(argv[4], nullptr, 0) & ~7ull, offset = strtoull(argv[5], nullptr, 0) & ~7ull;
    const size_t size = std::max<size_t>(256 << 20, 2 * bytes), page = sysconf(_SC_PAGESIZE);
    const word words = size / 8, per_page = page / 8;
    char *memory;
    if (kind == "cuda") check(cudaHostAlloc((void **)&memory, size, cudaHostAllocMapped), "cudaHostAlloc");
    else if (kind == "registered") {
        if (posix_memalign((void **)&memory, 4096, size)) return 1;
        memset(memory, 0, size);
        check(cudaHostRegister(memory, size, cudaHostRegisterDefault), "cudaHostRegister");
    } else {
        memory = (char *)mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory == MAP_FAILED) { perror("mmap"); return 1; }
    }
    char *device; word *count; Wrong *wrong;
    check(cudaMalloc(&device, bytes), "cudaMalloc");
    check(cudaMallocHost(&count, sizeof *count), "cudaMallocHost");
    check(cudaMallocHost(&wrong, kept * sizeof *wrong), "cudaMallocHost");
    auto write_all = [&](word round) {
        std::vector<std::thread> writers;
        for (int t = 0; t < 8; t++) writers.emplace_back([&, t] {
            for (word at = words / 8 * t; at < words / 8 * (t + 1); at++) ((word *)memory)[at] = name(round, at / per_page, at % per_page);
        });
        for (auto &w : writers) w.join();
    };
    std::atomic<bool> stop{false};
    std::atomic<long long> copying_since{0}, flushes{0}, events{0};
    auto now = [] { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::thread flusher([&] {
        while (!stop) {
            const long long since = copying_since;
            if (since && now() - since > 20000) { if (const pid_t child = fork()) waitpid(child, nullptr, 0); else _exit(0); flushes++; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    std::thread eventer([&] {
        std::mt19937_64 random(5);
        while (!stop && event != "none" && event != "fresh") {
            const size_t length = std::min(size, page << (random() % 9)), at = random() % ((size - length) / page + 1) * page;
            madvise(memory + at, length, event == "cold" ? MADV_COLD : MADV_PAGEOUT);
            events++;
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });
    std::mt19937_64 random(7);
    const long long faults = faults_now();
    const auto began = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(); };
    long long copies = 0, bad = 0, bad_words = 0; double longest = 0; word round = 0;
    const size_t stride = (bytes + offset + page - 1) / page * page, places = size / stride;
    while (elapsed() < seconds) {
        write_all(++round);
        const long long round_began = now();
        for (size_t n = 0; n < std::min<size_t>(places, 4096) && now() - round_began < 500000; n++) {
            const size_t from = random() % places * stride + offset;
            if (from + bytes > size) continue;
            const word stamp = call == "back" ? copies & 0xFFFF : round;
            if (call == "back") {
                write_words<<<std::min<size_t>(4096, (bytes / 8 + 255) / 256), 256>>>((word *)device, bytes / 8, from / 8, per_page, stamp);
                check(cudaDeviceSynchronize(), "the write");
            }
            if (event == "fresh") madvise(memory + from / page * page, (from % page + bytes + page - 1) / page * page, MADV_DONTNEED);
            const long long t = now();
            copying_since = t;
            if (call == "back") { check(cudaMemcpyAsync(memory + from, device, bytes, cudaMemcpyDeviceToHost, 0), "copy"); check(cudaStreamSynchronize(0), "wait"); } else
            if (call == "async") { check(cudaMemcpyAsync(device, memory + from, bytes, cudaMemcpyHostToDevice, 0), "copy"); check(cudaStreamSynchronize(0), "wait"); }
            else check(cudaMemcpy(device, memory + from, bytes, cudaMemcpyHostToDevice), "copy");
            copying_since = 0;
            longest = std::max(longest, (now() - t) / 1e3);
            copies++;
            *count = 0;
            if (call == "back") {
                for (word i = 0; i < bytes / 8; i++) {
                    const word at = from / 8 + i, got = ((volatile word *)memory)[at];
                    if (got != name(stamp, at / per_page, at % per_page)) { if (*count < kept) wrong[*count] = {at, got}; ++*count; }
                }
            } else check_words<<<std::min<size_t>(4096, (bytes / 8 + 255) / 256), 256>>>((const word *)device, bytes / 8, from / 8, per_page, round, count, wrong);
            check(cudaDeviceSynchronize(), "the check");
            if (*count) {
                bad++; bad_words += *count;
                if (bad <= 5) {
                    printf("WRONG copy %lld in round %llu: %llu words\n", copies, round, *count);
                    for (word i = 0; i < std::min<word>(*count, 3); i++) {
                        const Wrong &w = wrong[i];
                        printf("  page %llu word %llu: got %016llx", w.at / per_page, w.at % per_page, w.got);
                        if (w.got >> 56 == 0xA5) printf(" = round %llu page %llu word %llu", w.got >> 40 & 0xFFFF, w.got >> 16 & 0xFFFFFF, w.got & 0xFFFF);
                        printf("\n");
                    }
                }
            }
        }
    }
    stop = true;
    eventer.join(); flusher.join();
    printf("RESULT %s %s %s, %zu bytes at offset %zu: %.0f s, %lld copies, %lld events, %lld faults, %lld flushes, longest copy %.1f ms; wrong: %lld copies, %lld words\n",
           kind.c_str(), event.c_str(), call.c_str(), bytes, offset, elapsed(), copies, (long long)events, faults_now() - faults, (long long)flushes, longest, bad, bad_words);
    fflush(stdout);
    _exit(bad != 0);
}
