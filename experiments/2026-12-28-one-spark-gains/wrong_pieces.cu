// SPDX-License-Identifier: Apache-2.0
//
// Which 4 KiB pieces of a 64 KiB page does the GPU read wrongly, and does the piece that it touches first decide?
//
//   nvcc -O2 -std=c++17 -o wrong_pieces wrong_pieces.cu && ./wrong_pieces KIND EVENT FIRST SECONDS [SHOW [BLOCKS]]
//
// KIND   private | registered (cudaHostRegister, flag 2) | locked (mlock, then registered)
// EVENT  before (MADV_COLD on all pages, finished before the GPU reads) | during (MADV_COLD on random parts while it reads)
// FIRST  0..15: a first kernel reads one 128-byte line of only this piece of every page, then a second one reads everything | all: only
//        the second kernel
// BLOCKS 1..32: so many thread blocks of 256 read each page at once (default: all blocks together, page after page)
//
// Words are named as in wrong_words.cu. For each page with wrong words: the pieces with the number of wrong reads, the pieces whose
// words came instead, the GPU cores (SM) that saw them, and the time from the first to the last wrong read.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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

using word = unsigned long long;
constexpr word piece_words = 512, pieces = 16, per_page = piece_words * pieces;

struct Page { unsigned wrong[16], instead[16]; word cores; word begin, end; unsigned other; };

__host__ __device__ word name(word round, word page, word place) { return 0xA5ull << 56 | (round & 0xFFFF) << 40 | page << 16 | place; }

__global__ void touch_piece(const word *memory, word pages, word piece, word *out) {
    word sum = 0;
    const word lane = threadIdx.x % 16, threads = (word)gridDim.x * blockDim.x / 16;
    for (word page = ((word)blockIdx.x * blockDim.x + threadIdx.x) / 16; page < pages; page += threads)
        sum += *(const volatile word *)(memory + page * per_page + piece * piece_words + lane);
    if (sum == 1) *out = sum;
}

__global__ void check_words(const word *memory, word pages, word round, int passes, int blocks, Page *page_info, word *total) {
    const word threads = (word)gridDim.x * blockDim.x, groups = blocks ? gridDim.x / blocks : 0;
    for (int pass = 0; pass < passes; pass++)
        for (word at = blocks ? blockIdx.x / blocks * per_page + blockIdx.x % blocks * 256 + threadIdx.x : (word)blockIdx.x * blockDim.x + threadIdx.x;
             at < pages * per_page; at += !blocks ? threads : (at + blocks * 256) / per_page == at / per_page ? blocks * 256 : (groups - 1) * per_page + blocks * 256) {
            const word page = at / per_page, place = at % per_page, got = *(const volatile word *)(memory + at);
            if (got == name(round, page, place)) continue;
            word now, core;
            unsigned sm;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            asm volatile("mov.u32 %0, %%smid; cvt.u64.u32 %1, %0;" : "=&r"(sm), "=l"(core));
            Page &p = page_info[page];
            atomicAdd(total, 1ull);
            atomicAdd(&p.wrong[place / piece_words], 1u);
            if (got >> 16 == name(round, page, 0) >> 16 && (got & 511) == (place & 511)) atomicAdd(&p.instead[(got & 0xFFFF) / piece_words], 1u);
            else atomicAdd(&p.other, 1u);
            atomicOr(&p.cores, 1ull << (core & 63));
            atomicMin(&p.begin, now); atomicMax(&p.end, now);
        }
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { printf("%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

int main(int argc, char **argv) {
    if (argc < 5) { printf("usage: wrong_pieces KIND EVENT FIRST SECONDS [SHOW]\n"); return 2; }
    const std::string kind = argv[1], event = argv[2], first = argv[3];
    const double seconds = atof(argv[4]);
    const int show = argc > 5 ? atoi(argv[5]) : 6, blocks = argc > 6 ? atoi(argv[6]) : 0;
    const size_t size = 256 << 20, page = per_page * 8;
    if ((size_t)sysconf(_SC_PAGESIZE) != page) { printf("needs 64 KiB pages\n"); return 2; }
    const word pages = size / page;
    char *memory = (char *)mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(memory, 0, size);
    if (kind == "locked" && mlock(memory, size)) { perror("mlock"); return 1; }
    if (kind != "private") check(cudaHostRegister(memory, size, cudaHostRegisterMapped), "cudaHostRegister");
    Page *info; word *total, *out;
    check(cudaMalloc(&info, pages * sizeof(Page)), "cudaMalloc");
    check(cudaMalloc(&out, 8), "cudaMalloc");
    check(cudaMallocHost(&total, 8), "cudaMallocHost");
    std::vector<Page> clean(pages), seen(pages);
    for (Page &p : clean) { memset(&p, 0, sizeof p); p.begin = ~0ull; }
    std::atomic<bool> stop{false};
    std::atomic<long long> reading_since{0}, flushes{0};
    auto now = [] { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::thread flusher([&] {
        while (!stop) {
            const long long since = reading_since;
            if (since && now() - since > 40000) { if (const pid_t child = fork()) waitpid(child, nullptr, 0); else _exit(0); flushes++; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    std::thread eventer([&] {
        std::mt19937_64 random(5);
        while (!stop && event == "during") {
            const size_t length = page << (random() % 9), at = random() % ((size - length) / page + 1) * page;
            madvise(memory + at, length, MADV_COLD);
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });
    std::map<int, long long> wrong_pieces, sources, pieces_a_page;
    auto faults_now = [] {
        char line[256]; long long v = 0;
        FILE *f = fopen("/proc/vmstat", "r");
        while (fgets(line, sizeof line, f)) if (sscanf(line, "pgfault %lld", &v) == 1) break;
        fclose(f);
        return v;
    };
    const long long faults = faults_now();
    long long wrong_words = 0, rounds = 0, bad_rounds = 0, bad_pages = 0, others = 0, shown = 0;
    const long long began = now();
    while (now() - began < seconds * 1e6) {
        const word round = ++rounds;
        std::vector<std::thread> writers;
        for (int t = 0; t < 8; t++) writers.emplace_back([&, t] {
            for (word p = pages / 8 * t; p < pages / 8 * (t + 1); p++) for (word w = 0; w < per_page; w++) ((word *)memory)[p * per_page + w] = name(round, p, w);
        });
        for (auto &w : writers) w.join();
        check(cudaMemcpy(info, clean.data(), pages * sizeof(Page), cudaMemcpyHostToDevice), "copy");
        *total = 0;
        if (event == "before") madvise(memory, size, MADV_COLD);
        reading_since = now();
        if (first != "all") { touch_piece<<<256, 256>>>((const word *)memory, pages, atoi(first.c_str()), out); check(cudaDeviceSynchronize(), "touch"); }
        check_words<<<4096, 256>>>((const word *)memory, pages, round, 4, blocks, info, total);
        check(cudaDeviceSynchronize(), "the read");
        reading_since = 0;
        if (!*total) continue;
        bad_rounds++; wrong_words += *total;
        check(cudaMemcpy(seen.data(), info, pages * sizeof(Page), cudaMemcpyDeviceToHost), "copy");
        for (word p = 0; p < pages; p++) {
            const Page &s = seen[p];
            int n = 0;
            std::string text, instead;
            for (int i = 0; i < 16; i++) {
                if (s.wrong[i]) { n++; wrong_pieces[i]++; text += " " + std::to_string(i) + ":" + std::to_string(s.wrong[i]); }
                if (s.instead[i]) { sources[i] += s.instead[i]; instead += " " + std::to_string(i); }
            }
            if (!n) continue;
            bad_pages++; pieces_a_page[n]++; others += s.other;
            if (shown++ < show) printf("  round %lld page %llu: wrong pieces%s; words of piece%s instead; %u of another kind; cores %llx; for %.1f us\n",
                                       rounds, p, text.c_str(), instead.c_str(), s.other, s.cores, (s.end - s.begin) / 1e3);
        }
    }
    stop = true;
    eventer.join(); flusher.join();
    auto list = [](const std::map<int, long long> &m) { std::string t; for (auto &[k, v] : m) t += " " + std::to_string(k) + ":" + std::to_string(v); return t.empty() ? std::string(" none") : t; };
    printf("RESULT %s %s first=%s: %lld rounds, %lld wrong, %lld pages; wrong pieces%s; words came from pieces%s; other %lld; pieces a page%s; %lld flushes; blocks a page %d; %lld wrong words, %lld page faults\n",
           kind.c_str(), event.c_str(), first.c_str(), rounds, bad_rounds, bad_pages, list(wrong_pieces).c_str(), list(sources).c_str(), others,
           list(pieces_a_page).c_str(), (long long)flushes, blocks, wrong_words, faults_now() - faults);
    fflush(stdout);
    _exit(bad_rounds != 0);
}
