// Prints the physical address of every 64 KiB chunk that starts with this run's marker: "<chunk> <address>".
// Reads 16 bytes per 64 KiB of system RAM through /proc/kcore (root, read only) and reports nothing else.
//   find_markers <magic, hexadecimal>
#define _GNU_SOURCE
#include <elf.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { kThreads = 16, kChunk = 65536 };
struct Range { uint64_t file, physical, size; };
static struct Range ranges[256];
static int count, fd;
static uint64_t magic;
struct Hit { uint64_t chunk, physical; };
struct Work { int id; struct Hit* hits; size_t n, room; };

static void* scan(void* arg) {
    struct Work* w = arg;
    for (int r = 0; r < count; ++r) {
        const uint64_t first = (ranges[r].physical + kChunk - 1) / kChunk, last = (ranges[r].physical + ranges[r].size) / kChunk;
        for (uint64_t c = first + (w->id + kThreads - first % kThreads) % kThreads; c < last; c += kThreads) {
            uint64_t v[2];
            if (pread(fd, v, 16, ranges[r].file + (c * kChunk - ranges[r].physical)) != 16 || v[0] != magic) continue;
            if (w->n == w->room) w->hits = realloc(w->hits, (w->room = w->room ? 2 * w->room : 4096) * sizeof *w->hits);
            w->hits[w->n++] = (struct Hit){v[1], c * kChunk};
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    if (argc != 2) return fprintf(stderr, "usage: find_markers <magic>\n"), 2;
    magic = strtoull(argv[1], NULL, 16);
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
    struct Work w[kThreads] = {{0}};
    for (int i = 0; i < kThreads; ++i) { w[i].id = i; pthread_create(&t[i], NULL, scan, &w[i]); }
    for (int i = 0; i < kThreads; ++i) {
        pthread_join(t[i], NULL);
        for (size_t k = 0; k < w[i].n; ++k) printf("%llu %llx\n", (unsigned long long)w[i].hits[k].chunk, (unsigned long long)w[i].hits[k].physical);
    }
}
