// SPDX-License-Identifier: Apache-2.0
//
// The GPU reads pages of ordinary process memory that are in memory and mapped, but whose "accessed" flag is clear, as the
// kernel leaves them when it ages memory. On GB10 with a 64 KiB kernel the read does not end by itself for some kinds of
// memory: the driver services the same fault again and again, until something flushes the process's address translations.
//
//   nvcc -O2 -o unused_page_loop unused_page_loop.cu && ./unused_page_loop DIR      (DIR: on a local drive, for a temporary file)
//
// One line a case: how long the GPU took to read one word of every page, the page faults of the whole node meanwhile, and
// what ended it: the read itself, or the flush (mprotect to read-only) that a second thread makes after 4 s. After 2 s that
// thread reads every page with the CPU, which shows that a use by the CPU does not end it.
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
#include <unistd.h>

#ifndef MADV_COLD
#define MADV_COLD 20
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
    const size_t page = sysconf(_SC_PAGESIZE), size = 64 << 20;
    const int pages = size / page;
    const std::string dir = argc > 1 ? argv[1] : ".";
    word *out;
    check(cudaMalloc(&out, pages * sizeof(word)), "cudaMalloc");
    word *there;  // the first launch loads the kernel: not in a timed case
    check(cudaMalloc(&there, pages * sizeof(word)), "cudaMalloc");
    read_pages<<<1, 256>>>(there, 1, out, pages);
    check(cudaDeviceSynchronize(), "the first launch");
    printf("page size %zu, %d pages\n%-10s %-34s %10s %12s  %s\n", page, pages, "memory", "before the read", "ms", "page faults", "ended by");
    for (const char *kind : {"file", "shared", "private"}) {
        for (const char *how : {"used by the CPU", "never mapped", "MADV_POPULATE_READ", "MADV_COLD", "mlock, MADV_COLD", "cudaHostRegister, MADV_COLD"}) {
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
            const bool fresh = !strcmp(how, "never mapped") || !strcmp(how, "MADV_POPULATE_READ");
            if (fresh && !strcmp(kind, "private")) { munmap(memory, size); continue; }  // would drop what was written
            if (fresh) madvise(memory, size, MADV_DONTNEED);  // unmaps the pages; the file or shared memory keeps them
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
            std::atomic<int> state{0};  // 1: the read has ended; 2: flushed before that
            std::thread helper([&] {
                for (int ms = 0; ms < 4000 && !state; ms += 5) {
                    if (ms == 2000) for (int i = 0; i < pages; i++) (void)*(volatile word *)(memory + i * page);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                int running = 0;
                if (state.compare_exchange_strong(running, 2)) mprotect(memory, size, PROT_READ);
            });
            const long long faults = node_faults();
            const auto t = std::chrono::steady_clock::now();
            read_pages<<<(pages + 255) / 256, 256>>>(seen_by_gpu, page / sizeof(word), out, pages);
            check(cudaDeviceSynchronize(), "the read");
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            const long long taken = node_faults() - faults;
            int running = 0;
            const bool by_itself = state.compare_exchange_strong(running, 1);
            helper.join();
            word *got = (word *)malloc(pages * sizeof(word));
            check(cudaMemcpy(got, out, pages * sizeof(word), cudaMemcpyDeviceToHost), "cudaMemcpy");
            int wrong = 0;
            for (int i = 0; i < pages; i++) wrong += got[i] != (word)(1000 + i);
            free(got);
            printf("%-10s %-34s %10.2f %12lld  %s%s%s\n", kind, how, ms, taken, by_itself ? "itself" : "the flush after 4 s", wrong ? ", WRONG WORDS" : "", note.c_str());
            fflush(stdout);
            if (registered) check(cudaHostUnregister(memory), "cudaHostUnregister");
            munmap(memory, size);
            if (fd >= 0) close(fd);
        }
    }
}
