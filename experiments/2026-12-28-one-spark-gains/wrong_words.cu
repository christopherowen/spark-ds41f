// SPDX-License-Identifier: Apache-2.0
//
// Does the GPU ever read wrong words from ordinary process memory while the kernel drops, swaps or moves its pages?
//
//   nvcc -O2 -std=c++17 -o wrong_words wrong_words.cu && ./wrong_words DIR KIND EVENT SECONDS [MIB [read|write]]
//
// KIND   private | shared | file | locked (private, mlock) | registered (private, cudaHostRegister) | cuda (cudaHostAlloc) |
//        device-pointer (private, set to 0, cudaHostRegister with cudaHostRegisterMapped, read through cudaHostGetDevicePointer) |
//        locked-device-pointer (the same, mlock before cudaHostRegister)
// EVENT  none | cold | pageout | drop (file: unmap the pages and drop them from the page cache) | move (fragment free memory and
//        leave its compaction to the kernel) | short (a second thread writes 6 GiB over and over; for a container with less memory than that) |
//        fork (a child that lives for 5 ms, over and over) | files (reads a file of 6 GiB in DIR through the page cache, over and over)
//        FILL_MIB=N in the environment: "short" writes N MiB instead of 6 GiB; "files" also keeps N MiB in memory and rewrites them
//
// Every word names its page, its place in the page and the round in which it was written, so a wrong word tells whether it is zero,
// old, from another page or from elsewhere. A round: the CPU writes every word (a file: only once), then the GPU reads every word
// several times and checks it, while a second thread makes the events. If a read lasts over 20 ms, that thread calls fork(), which
// flushes the process's address translations: file and shared memory would hang otherwise (unmapped_page_loop.cu).
// With "write" the GPU writes the words, one pass a round, and the CPU checks them.
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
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
struct Wrong { word at, got; int pass; };
constexpr int kept = 256;

__host__ __device__ word name(word round, word page, word place) { return 0xA5ull << 56 | (round & 0xFFFF) << 40 | page << 16 | place; }

__global__ void check_words(const word *memory, word words, word per_page, word round, int passes, word *count, Wrong *wrong) {
    const word threads = (word)gridDim.x * blockDim.x, me = (word)blockIdx.x * blockDim.x + threadIdx.x;
    for (int pass = 0; pass < passes; pass++)
        for (word at = me; at < words; at += threads) {
            const word got = *(const volatile word *)(memory + at);
            if (got != name(round, at / per_page, at % per_page)) {
                const word n = atomicAdd(count, 1ull);
                if (n < kept) wrong[n] = {at, got, pass};
            }
        }
}

__global__ void write_words(word *memory, word words, word per_page, word round) {
    const word threads = (word)gridDim.x * blockDim.x;
    for (word at = (word)blockIdx.x * blockDim.x + threadIdx.x; at < words; at += threads) memory[at] = name(round, at / per_page, at % per_page);
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { printf("%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

static long long counter(const char *name) {
    char line[256], key[128]; long long n = 0, v;
    FILE *f = fopen("/proc/vmstat", "r");
    while (fgets(line, sizeof line, f)) if (sscanf(line, "%127s %lld", key, &v) == 2 && !strcmp(key, name)) n = v;
    fclose(f);
    return n;
}

static long long pages_where(const std::vector<word> &a, const std::vector<word> &b) {
    long long n = 0;
    for (size_t i = 0; i < a.size(); i++) n += (a[i] ^ b[i]) & ((1ull << 55) - 1) ? 1 : 0;
    return n;
}

int main(int argc, char **argv) {
    if (argc < 5) { printf("usage: wrong_words DIR KIND EVENT SECONDS [MIB [read|write]]\n"); return 2; }
    const std::string dir = argv[1], kind = argv[2], event = argv[3];
    const double seconds = atof(argv[4]);
    const size_t size = (size_t)(argc > 5 ? atoi(argv[5]) : 256) << 20, page = sysconf(_SC_PAGESIZE);
    const word words = size / sizeof(word), per_page = page / sizeof(word);
    const bool gpu_writes = argc > 6 && !strcmp(argv[6], "write");
    int fd = -1;
    char *memory;
    if (kind == "cuda") {
        check(cudaHostAlloc((void **)&memory, size, cudaHostAllocMapped), "cudaHostAlloc");
    } else {
        int flags = kind == "shared" ? MAP_SHARED | MAP_ANONYMOUS : kind == "file" ? MAP_SHARED : MAP_PRIVATE | MAP_ANONYMOUS;
        if (kind == "file" && ((fd = open(dir.c_str(), O_TMPFILE | O_RDWR, 0600)) < 0 || ftruncate(fd, size))) { perror("file"); return 1; }
        memory = (char *)mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, 0);
        if (memory == MAP_FAILED) { perror("mmap"); return 1; }
    }
    auto write_all = [&](word round) {
        std::vector<std::thread> writers;
        for (int t = 0; t < 8; t++) writers.emplace_back([&, t] {
            for (word at = words / 8 * t; at < words / 8 * (t + 1); at++) ((word *)memory)[at] = name(round, at / per_page, at % per_page);
        });
        for (auto &w : writers) w.join();
    };
    write_all(0);
    if (fd >= 0) fsync(fd);
    if (kind == "locked" && mlock(memory, size)) { perror("mlock"); return 1; }
    if (kind == "registered") check(cudaHostRegister(memory, size, cudaHostRegisterDefault), "cudaHostRegister");
    char *seen = memory;  // the address the GPU uses
    if (kind == "device-pointer" || kind == "locked-device-pointer") {
        memset(memory, 0, size);
        if (kind == "locked-device-pointer" && mlock(memory, size)) { perror("mlock"); return 1; }
        write_all(0);
        check(cudaHostRegister(memory, size, cudaHostRegisterMapped), "cudaHostRegister");
        check(cudaHostGetDevicePointer((void **)&seen, memory, 0), "cudaHostGetDevicePointer");
        printf("host %p, device pointer %p: %s\n", memory, seen, seen == memory ? "the same" : "different");
    }
    const int pagemap = open("/proc/self/pagemap", O_RDONLY);
    auto frames = [&] { std::vector<word> f(size / page); (void)!pread(pagemap, f.data(), f.size() * 8, (word)memory / page * 8); return f; };

    std::atomic<bool> stop{false};
    std::atomic<long long> reading_since{0}, flushes{0}, events{0};
    auto now = [] { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::thread flusher([&] {
        while (!stop) {
            const long long since = reading_since;
            if (since && now() - since > 20000) { if (const pid_t child = fork()) waitpid(child, nullptr, 0); else _exit(0); flushes++; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    std::thread eventer([&] {
        std::mt19937_64 random(5);
        std::vector<char *> filler;
        const size_t piece = 1 << 20;
        while (!stop && event != "none") {
            if (event == "files") {
                static const size_t length = 6ull << 30, block = 4 << 20, keep = (getenv("FILL_MIB") ? atoll(getenv("FILL_MIB")) : 0ll) << 20;
                static std::vector<char> buffer(block, 1), kept_memory(keep);
                static const int big = [&] {
                    const int f = open(dir.c_str(), O_TMPFILE | O_RDWR, 0600);
                    for (size_t at = 0; at < length && !stop; at += block) if (pwrite(f, buffer.data(), block, at) < 0) { perror("file"); _exit(1); }
                    fsync(f);
                    return f;
                }();
                for (size_t at = 0; at < length && !stop; at += block) {
                    if (pread(big, buffer.data(), block, at) <= 0) { perror("read"); _exit(1); }
                    if (keep) for (size_t k = 0; k < 64; k++) kept_memory[(at / block * 64 + k) * page % keep]++;
                }
                events++;
                continue;
            }
            if (event == "fork") {
                if (const pid_t child = fork()) waitpid(child, nullptr, 0); else { usleep(5000); _exit(0); }
                events++;
                usleep(2000);
                continue;
            }
            if (event == "short") {
                static const size_t fill = (getenv("FILL_MIB") ? strtoull(getenv("FILL_MIB"), nullptr, 0) : 6144) << 20;
                static char *more = (char *)mmap(nullptr, fill, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                for (size_t at = 0; at < fill && !stop; at += page) more[at]++;
                events++;
                continue;
            }
            if (event == "move") {  // small pieces between which every second one is given back: free memory full of holes
                for (int i = 0; i < 4096 && !stop; i++) {
                    char *p = (char *)mmap(nullptr, piece, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    for (size_t at = 0; at < piece; at += page) p[at] = 1;
                    filler.push_back(p);
                }
                for (char *p : filler) for (size_t at = 0; at < piece; at += 2 * page) madvise(p + at, page, MADV_DONTNEED);
                events++;
                if (filler.size() >= 16384) { for (char *p : filler) munmap(p, piece); filler.clear(); }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            const size_t length = std::min(size, page << (random() % 9)), at = random() % ((size - length) / page + 1) * page;
            if (event == "cold") madvise(memory + at, length, MADV_COLD);
            else if (event == "pageout") madvise(memory + at, length, MADV_PAGEOUT);
            else if (event == "drop") { madvise(memory + at, length, MADV_DONTNEED); if (fd >= 0) posix_fadvise(fd, at, length, POSIX_FADV_DONTNEED); }
            events++;
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });

    // Of the range: KiB in memory, KiB marked as used, KiB locked
    auto marks = [&] {
        char line[512]; unsigned long from = 0, to = 0; long long rss = 0, referenced = 0, locked = 0, v;
        FILE *f = fopen("/proc/self/smaps", "r");
        while (fgets(line, sizeof line, f)) {
            unsigned long a, b;
            if (sscanf(line, "%lx-%lx ", &a, &b) == 2) { from = a; to = b; continue; }
            if (to <= (unsigned long)memory || from >= (unsigned long)memory + size) continue;
            if (sscanf(line, "Rss: %lld", &v) == 1) rss += v;
            if (sscanf(line, "Referenced: %lld", &v) == 1) referenced += v;
            if (sscanf(line, "Locked: %lld", &v) == 1) locked += v;
        }
        fclose(f);
        return std::array<long long, 3>{rss, referenced, locked};
    };
    long long looks = 0, unmarked = 0;
    std::thread watcher([&] {
        while (!stop) {
            const auto m = marks();
            looks++; unmarked += m[1] < m[0];
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });
    word *count; Wrong *wrong;
    check(cudaMallocHost(&count, sizeof *count), "cudaMallocHost");
    check(cudaMallocHost(&wrong, kept * sizeof *wrong), "cudaMallocHost");
    const long long migrated = counter("pgmigrate_success"), faults = counter("pgfault");
    const auto began = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(); };
    long long rounds = 0, moved = 0, bad_rounds = 0, bad_words = 0; double longest = 0; word round = 0;
    const int passes = 4;
    std::vector<word> before = frames();
    while (elapsed() < seconds) {
        if (gpu_writes) round++; else if (kind != "file") write_all(++round);
        *count = 0;
        const long long t = now();
        reading_since = t;
        if (gpu_writes) write_words<<<4096, 256>>>((word *)seen, words, per_page, round);
        else check_words<<<4096, 256>>>((const word *)seen, words, per_page, round, passes, count, wrong);
        check(cudaDeviceSynchronize(), "the read");
        reading_since = 0;
        if (gpu_writes) {
            std::atomic<word> n{0};
            std::vector<std::thread> readers;
            for (int t = 0; t < 8; t++) readers.emplace_back([&, t] {
                for (word at = words / 8 * t; at < words / 8 * (t + 1); at++) {
                    const word got = ((volatile word *)memory)[at];
                    if (got != name(round, at / per_page, at % per_page)) { const word k = n++; if (k < kept) wrong[k] = {at, got, 0}; }
                }
            });
            for (auto &reader : readers) reader.join();
            *count = n;
        }
        longest = std::max(longest, (now() - t) / 1e3);
        std::vector<word> after = frames();
        moved += pages_where(before, after);
        before.swap(after);
        if (*count) {
            bad_rounds++; bad_words += *count;
            if (bad_rounds <= 8) {
                printf("WRONG in round %llu after %.1f s: %llu words\n", round, elapsed(), *count);
                for (word i = 0; i < std::min<word>(*count, 6); i++) {
                    const Wrong &w = wrong[i];
                    const bool ours = w.got >> 56 == 0xA5;
                    printf("  page %llu word %llu pass %d: got %016llx", w.at / per_page, w.at % per_page, w.pass, w.got);
                    if (ours) printf(" = round %llu page %llu word %llu", w.got >> 40 & 0xFFFF, w.got >> 16 & 0xFFFFFF, w.got & 0xFFFF);
                    printf(", the CPU sees %s\n", ((word *)memory)[w.at] == name(round, w.at / per_page, w.at % per_page) ? "the right word" : "a wrong word");
                }
            }
        }
        rounds++;
    }
    stop = true;
    eventer.join(); flusher.join(); watcher.join();
    const auto m = marks();
    printf("the range at the end: %lld KiB in memory, %lld marked as used, %lld locked; looks with unmarked pages: %lld of %lld\n", m[0], m[1], m[2], unmarked, looks);
    printf("RESULT %s %s%s: %.0f s, rounds %lld, %lld events, %lld pages changed place, %lld pages moved on the node, %lld page faults, %lld flushes, longest read %.1f ms; wrong: %lld rounds, %lld words\n",
           kind.c_str(), event.c_str(), gpu_writes ? ", GPU writes" : "", elapsed(), rounds, (long long)events, moved, counter("pgmigrate_success") - migrated, counter("pgfault") - faults,
           (long long)flushes, longest, bad_rounds, bad_words);
    fflush(stdout);
    _exit(bad_rounds != 0);
}
