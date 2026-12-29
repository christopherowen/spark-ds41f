// SPDX-License-Identifier: Apache-2.0
//
// The GPU reads ordinary process memory whose pages are in memory but not in the process's page table at that moment. With
// 64 KiB pages on GB10 the read does not end by itself where the memory belongs to a file or is shared: the driver services the
// same fault again and again, although the page table has been right since the first time, until something flushes the
// process's address translations. Private anonymous memory is not affected: the driver takes another way there, which flushes.
//
//   nvcc -O2 -std=c++17 -o unmapped_page_loop unmapped_page_loop.cu && ./unmapped_page_loop DIR [HELP [PAGES]]
//
// DIR is a folder on a local drive, for a temporary file. One line a case: how long the GPU took to read one word of every page,
// the page faults of the whole node meanwhile, and what ended the read. If it has not ended after 2 s, a second thread helps:
//   HELP=flush    (default) fork(), which flushes every translation of the process and changes no page of the range
//   HELP=touch    the CPU reads every page
//   HELP=cold     MADV_COLD on the range: flushes its translations, but takes every entry out of the table for a moment
// If that does not end the read within 2 s, fork() follows, every second.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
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
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

using word = unsigned long long;

__global__ void read_pages(const word *memory, size_t step, word *out, int pages) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pages) out[i] = memory[i * step];
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { printf("%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

static long long node_faults() {
    char line[256]; long long n = 0;
    FILE *f = fopen("/proc/vmstat", "r");
    while (fgets(line, sizeof line, f)) if (sscanf(line, "pgfault %lld", &n) == 1) break;
    fclose(f);
    return n;
}

int main(int argc, char **argv) {
    const size_t page = sysconf(_SC_PAGESIZE);
    const int pages = argc > 3 ? atoi(argv[3]) : 1024;
    const size_t size = pages * page;
    const std::string dir = argc > 1 ? argv[1] : ".", help = argc > 2 ? argv[2] : "flush";
    word *out;
    check(cudaMalloc(&out, pages * sizeof(word)), "cudaMalloc");
    word *there;  // the first launch loads the kernel: not in a timed case
    check(cudaMalloc(&there, pages * sizeof(word)), "cudaMalloc");
    read_pages<<<(pages + 255) / 256, 256>>>(there, 1, out, pages);
    check(cudaDeviceSynchronize(), "the first launch");
    printf("page size %zu, %d pages\n%-8s %-31s %9s %10s %12s  %s\n", page, pages, "memory", "before the read", "in memory", "ms", "page faults", "ended by");
    for (const char *kind : {"private", "shared", "file"}) {
        for (const char *how : {"used by the CPU", "not mapped", "MADV_POPULATE_READ", "MADV_COLD", "MADV_PAGEOUT", "mlock, MADV_PAGEOUT", "cudaHostRegister, MADV_PAGEOUT"}) {
            int fd = -1, flags = MAP_PRIVATE | MAP_ANONYMOUS;
            if (!strcmp(kind, "shared")) flags = MAP_SHARED | MAP_ANONYMOUS;
            if (!strcmp(kind, "file")) {
                fd = open(dir.c_str(), O_TMPFILE | O_RDWR, 0600);
                if (fd < 0 || ftruncate(fd, size)) { perror("temporary file"); return 1; }
                flags = MAP_SHARED;
            }
            char *memory = (char *)mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, 0);
            if (memory == MAP_FAILED) { perror("mmap"); return 1; }
            for (int i = 0; i < pages; i++) *(word *)(memory + i * page) = 1000 + i;
            if (fd >= 0) fsync(fd);
            const bool fresh = !strcmp(how, "not mapped") || !strcmp(how, "MADV_POPULATE_READ");
            if (fresh) madvise(memory, size, MADV_DONTNEED);  // unmaps the pages; a file or shared memory keeps them, private memory is zero then
            const word first = fresh && !strcmp(kind, "private") ? 0 : 1000;
            if (!strcmp(how, "MADV_POPULATE_READ") && madvise(memory, size, MADV_POPULATE_READ)) perror("MADV_POPULATE_READ");
            const bool registered = !strncmp(how, "cudaHost", 8);
            const word *seen_by_gpu = (word *)memory;
            if (registered) {
                check(cudaHostRegister(memory, size, cudaHostRegisterDefault), "cudaHostRegister");
                check(cudaHostGetDevicePointer((void **)&seen_by_gpu, memory, 0), "cudaHostGetDevicePointer");
            }
            if (!strncmp(how, "mlock", 5) && mlock(memory, size)) perror("mlock");
            std::string note;
            if (strstr(how, "COLD") && madvise(memory, size, MADV_COLD)) note = std::string(" (MADV_COLD: ") + strerror(errno) + ")";
            if (strstr(how, "PAGEOUT") && madvise(memory, size, MADV_PAGEOUT)) note = std::string(" (MADV_PAGEOUT: ") + strerror(errno) + ")";
            unsigned char there[4096];
            mincore(memory, size, there);
            int in_memory = 0;
            for (int i = 0; i < pages; i++) in_memory += there[i] & 1;
            std::atomic<bool> ended{false};
            const char *ended_by = "itself";
            auto wait = [&](int ms) {
                for (; ms > 0 && !ended; ms -= 5) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                return !ended;
            };
            std::thread helper([&] {
                static char text[64];
                const auto flush = [] {
                    if (const pid_t child = fork()) waitpid(child, nullptr, 0); else _exit(0);
                };
                if (!wait(2000)) return;
                if (help == "touch") {
                    ended_by = "the CPU's reads after 2 s";
                    for (int i = 0; i < pages; i++) (void)*(volatile word *)(memory + i * page);
                } else if (help == "cold") {
                    ended_by = "MADV_COLD after 2 s";
                    madvise(memory, size, MADV_COLD);
                }
                if (help != "flush" && !wait(2000)) return;
                for (int n = 1; n <= 30; n++) {
                    snprintf(text, sizeof text, "flush %d, after %d s", n, (help == "flush" ? 1 : 3) + n);
                    ended_by = text;
                    flush();
                    if (!wait(1000)) return;
                }
                printf("%s, %s: not ended after 30 flushes\n", kind, how);
                _exit(1);
            });
            const long long faults = node_faults();
            const auto t = std::chrono::steady_clock::now();
            read_pages<<<(pages + 255) / 256, 256>>>(seen_by_gpu, page / sizeof(word), out, pages);
            check(cudaDeviceSynchronize(), "the read");
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            const long long taken = node_faults() - faults;
            ended = true;
            helper.join();
            word *got = (word *)malloc(pages * sizeof(word));
            check(cudaMemcpy(got, out, pages * sizeof(word), cudaMemcpyDeviceToHost), "cudaMemcpy");
            int wrong = 0;
            for (int i = 0; i < pages; i++) wrong += got[i] != (first ? first + i : 0);
            free(got);
            printf("%-8s %-31s %9d %10.2f %12lld  %s%s%s\n", kind, how, in_memory, ms, taken, ended_by, wrong ? ", WRONG WORDS" : "", note.c_str());
            fflush(stdout);
            if (registered) check(cudaHostUnregister(memory), "cudaHostUnregister");
            munmap(memory, size);
            if (fd >= 0) close(fd);
        }
    }
}
