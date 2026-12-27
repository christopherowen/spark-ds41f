// Finds where 32-byte samples of GPU memory lie physically: "<sample> <address>" for every 64 KiB chunk of RAM that starts
// with one of them. Reads /proc/kcore (root, read only) and prints nothing else of what it reads.
//   find_samples <file of 32-byte samples>
#define _GNU_SOURCE
#include <elf.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { kThreads = 16, kChunk = 65536, kSample = 32, kSlots = 1 << 20 };
struct Range { uint64_t file, physical, size; };
static struct Range ranges[256];
static int count, fd;
static unsigned char* samples;
static uint32_t slots[kSlots];  // sample number + 1
static pthread_mutex_t print = PTHREAD_MUTEX_INITIALIZER;

static uint32_t slot_of(const unsigned char* s) {
    uint64_t a[4]; memcpy(a, s, kSample);
    uint64_t h = (a[0] ^ a[1] * 0x9E3779B97F4A7C15ull ^ a[2] * 0xC2B2AE3D27D4EB4Full ^ a[3] * 0x165667B19E3779F9ull) * 0x9E3779B97F4A7C15ull;
    return h >> 44;
}

static void* scan(void* arg) {
    const uint64_t id = (uintptr_t)arg;
    for (int r = 0; r < count; ++r) {
        const uint64_t first = (ranges[r].physical + kChunk - 1) / kChunk, last = (ranges[r].physical + ranges[r].size) / kChunk;
        for (uint64_t c = first + (id + kThreads - first % kThreads) % kThreads; c < last; c += kThreads) {
            unsigned char v[kSample];
            if (pread(fd, v, kSample, ranges[r].file + (c * kChunk - ranges[r].physical)) != kSample) continue;
            for (uint32_t s = slot_of(v); slots[s]; s = (s + 1) % kSlots) {
                if (memcmp(samples + (size_t)(slots[s] - 1) * kSample, v, kSample)) continue;
                pthread_mutex_lock(&print); printf("%u %llx\n", slots[s] - 1, (unsigned long long)(c * kChunk)); pthread_mutex_unlock(&print);
            }
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    struct stat st;
    const int in = argc == 2 ? open(argv[1], O_RDONLY) : -1;
    if (in < 0 || fstat(in, &st)) return fprintf(stderr, "usage: find_samples <file>\n"), 2;
    samples = malloc(st.st_size);
    const uint32_t n = st.st_size / kSample;
    if (read(in, samples, st.st_size) != st.st_size || n > kSlots / 2) return fprintf(stderr, "cannot use %s\n", argv[1]), 1;
    for (uint32_t i = 0; i < n; ++i) { uint32_t s = slot_of(samples + (size_t)i * kSample); while (slots[s]) s = (s + 1) % kSlots; slots[s] = i + 1; }
    fd = open("/proc/kcore", O_RDONLY);
    Elf64_Ehdr e;
    if (fd < 0 || pread(fd, &e, sizeof e, 0) != sizeof e) return perror("/proc/kcore"), 1;
    for (int i = 0; i < e.e_phnum && count < 256; ++i) {
        Elf64_Phdr p;
        if (pread(fd, &p, sizeof p, e.e_phoff + (off_t)i * e.e_phentsize) != sizeof p || p.p_type != PT_LOAD) continue;
        if (p.p_paddr == UINT64_MAX || p.p_vaddr >= 0xffff800000000000ull) continue;  // the linear map of RAM only
        ranges[count++] = (struct Range){p.p_offset, p.p_paddr, p.p_memsz};
    }
    pthread_t t[kThreads];
    for (uintptr_t i = 0; i < kThreads; ++i) pthread_create(&t[i], NULL, scan, (void*)i);
    for (int i = 0; i < kThreads; ++i) pthread_join(t[i], NULL);
}
