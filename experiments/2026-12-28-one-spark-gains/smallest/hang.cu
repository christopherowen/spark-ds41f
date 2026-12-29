// SPDX-License-Identifier: Apache-2.0
//
// A kernel reads one word of a mapped file whose page is in memory, but not in the process's page table yet. The read does not end
// until something flushes the process's address translations: here a fork() after 5 seconds.
//   nvcc -O2 -std=c++17 -o hang hang.cu && ./hang FOLDER [touch]
// "touch" lets the CPU read the page first: the kernel then takes microseconds. Exit 1 if the read had to be ended.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

__global__ void read_word(const volatile int *from, int *to) { *to = *from; }

int main(int argc, char **argv) {
    const size_t page = sysconf(_SC_PAGESIZE);
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/hang.tmp";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600), value = 42;
    if (fd < 0 || ftruncate(fd, page) || pwrite(fd, &value, sizeof value, 0) != sizeof value) { perror(path.c_str()); return 2; }
    unlink(path.c_str());
    int *result;
    if (cudaMallocHost(&result, sizeof *result) != cudaSuccess) { puts("no CUDA device"); return 2; }
    read_word<<<1, 1>>>(result, result);  // loads the kernel
    cudaDeviceSynchronize();
    const volatile int *memory = (int *)mmap(nullptr, page, PROT_READ, MAP_SHARED, fd, 0);  // the page cache has the page, the page table does not
    if (argc > 2) printf("the CPU reads %d\n", *memory);
    std::atomic<bool> done{false}; bool helped = false;
    std::thread help([&] {
        for (int i = 0; i < 5000 && !done; i++) usleep(1000);
        while (!done) { helped = true; puts("still reading after 5 s: fork()"); if (const pid_t child = fork()) waitpid(child, nullptr, 0); else _exit(0); usleep(500000); }
    });
    const auto begin = std::chrono::steady_clock::now();
    read_word<<<1, 1>>>(memory, result);
    const cudaError_t e = cudaDeviceSynchronize();
    done = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    help.join();
    printf("page size %zu: the kernel read %d after %.3f ms: %s\n", page, *result, ms, cudaGetErrorString(e));
    return helped;
}
