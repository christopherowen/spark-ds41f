// Finds where in physical memory the expert slots lie: compares the first 16 bytes of every 64 KiB of RAM with the
// first 16 bytes of every 1 MiB of each expert's tiles in the prepared files. Reads only; root, for /proc/kcore.
//   where_experts <directory of layer_NNN.bin> > lines of "layer expert role megabyte physical-address"
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { kThreads = 16, kReaders = 64, kChunk = 65536, kStep = 1 << 20, kPage = 4096, kLayers = 128, kSlots = 1 << 21 };
struct Layer { int fd, experts; uint64_t stride, w13, w2, w2_at; };
struct Key { uint64_t a, b; uint32_t id; int state; };  // state: 0 free, 1 one place, 2 the same bytes in several places
struct Sample { int layer, expert, role, mib; uint64_t offset; };
struct Range { uint64_t file, physical, size; };

static struct Layer layers[kLayers];
static struct Sample* samples;
static size_t n_samples, next_sample;
static uint64_t (*heads)[2];
static struct Key* table;
static struct Range ranges[256];
static int n_ranges, kcore;
static pthread_mutex_t print_lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t field(const char* json, const char* name) {
    char want[64]; snprintf(want, sizeof want, "\"%s\":", name);
    const char* at = strstr(json, want);
    if (!at) { fprintf(stderr, "no %s in a header\n", name); exit(1); }
    return strtoull(at + strlen(want), NULL, 10);
}
static uint64_t mix(uint64_t a, uint64_t b) { a ^= b * 0x9E3779B97F4A7C15ull; a ^= a >> 29; a *= 0xBF58476D1CE4E5B9ull; return a ^ a >> 32; }

static void* read_heads(void* unused) {
    void* page; if (posix_memalign(&page, kPage, kPage)) exit(1);
    for (;;) {
        const size_t i = __atomic_fetch_add(&next_sample, 1, __ATOMIC_RELAXED);
        if (i >= n_samples) break;
        if (pread(layers[samples[i].layer].fd, page, kPage, samples[i].offset) != kPage) { perror("prepared file"); exit(1); }
        memcpy(heads[i], page, 16);
    }
    free(page); return unused;
}

static void* scan(void* arg) {
    const int id = (int)(intptr_t)arg;
    for (int r = 0; r < n_ranges; ++r) {
        const uint64_t first = (ranges[r].physical + kChunk - 1) / kChunk, last = (ranges[r].physical + ranges[r].size) / kChunk;
        for (uint64_t c = first + (id + kThreads - first % kThreads) % kThreads; c < last; c += kThreads) {
            uint64_t v[2];
            if (pread(kcore, v, 16, ranges[r].file + (c * kChunk - ranges[r].physical)) != 16) continue;
            for (uint64_t at = mix(v[0], v[1]);; ++at) {
                const struct Key* k = &table[at & (kSlots - 1)];
                if (!k->state) break;
                if (k->a != v[0] || k->b != v[1]) continue;
                if (k->state == 1) {
                    const struct Sample* s = &samples[k->id];
                    pthread_mutex_lock(&print_lock);
                    printf("%d %d %s %d %llx\n", s->layer, s->expert, s->role ? "w2" : "w13", s->mib, (unsigned long long)c * kChunk);
                    pthread_mutex_unlock(&print_lock);
                }
                break;
            }
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    if (argc != 2) return fprintf(stderr, "usage: where_experts <directory>\n"), 2;
    char* header; if (posix_memalign((void**)&header, kPage, kPage)) return 1;
    for (int l = 0; l < kLayers; ++l) {
        char path[4096]; snprintf(path, sizeof path, "%s/layer_%03d.bin", argv[1], l);
        layers[l].fd = open(path, O_RDONLY | O_DIRECT);
        if (layers[l].fd < 0) { if (errno == ENOENT) continue; return perror(path), 1; }
        if (pread(layers[l].fd, header, kPage, 0) != kPage) return perror(path), 1;
        header[kPage - 1] = 0;
        const char* json = header + 16;
        layers[l].experts = field(json, "num_experts"); layers[l].stride = field(json, "expert_stride");
        layers[l].w13 = field(json, "w13_tiles_slot_bytes"); layers[l].w2 = field(json, "w2_tiles_slot_bytes");
        layers[l].w2_at = field(json, "w13_role_bytes");
        if (layers[l].w13 % kChunk || layers[l].w2 % kChunk) return fprintf(stderr, "tiles are not whole 64 KiB\n"), 1;
        n_samples += layers[l].experts * ((layers[l].w13 + kStep - 1) / kStep + (layers[l].w2 + kStep - 1) / kStep);
    }
    if (!n_samples || n_samples * 2 > kSlots) return fprintf(stderr, "%zu samples\n", n_samples), 1;
    samples = calloc(n_samples, sizeof *samples); heads = calloc(n_samples, sizeof *heads); table = calloc(kSlots, sizeof *table);
    size_t n = 0;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < layers[l].experts; ++e)
            for (int role = 0; role < 2; ++role)
                for (uint64_t at = 0; at < (role ? layers[l].w2 : layers[l].w13); at += kStep)
                    samples[n++] = (struct Sample){l, e, role, (int)(at / kStep), kPage + e * layers[l].stride + (role ? layers[l].w2_at : 0) + at};
    pthread_t t[kReaders];
    for (int i = 0; i < kReaders; ++i) pthread_create(&t[i], NULL, read_heads, NULL);
    for (int i = 0; i < kReaders; ++i) pthread_join(t[i], NULL);
    size_t several = 0;
    for (size_t i = 0; i < n_samples; ++i)
        for (uint64_t at = mix(heads[i][0], heads[i][1]);; ++at) {
            struct Key* k = &table[at & (kSlots - 1)];
            if (!k->state) { *k = (struct Key){heads[i][0], heads[i][1], (uint32_t)i, 1}; break; }
            if (k->a == heads[i][0] && k->b == heads[i][1]) { k->state = 2; ++several; break; }
        }
    kcore = open("/proc/kcore", O_RDONLY);
    Elf64_Ehdr e;
    if (kcore < 0 || pread(kcore, &e, sizeof e, 0) != sizeof e) return perror("/proc/kcore"), 1;
    for (int i = 0; i < e.e_phnum && n_ranges < 256; ++i) {
        Elf64_Phdr p;
        if (pread(kcore, &p, sizeof p, e.e_phoff + (off_t)i * e.e_phentsize) != sizeof p || p.p_type != PT_LOAD) continue;
        if (p.p_paddr == UINT64_MAX || p.p_vaddr >= 0xffff800000000000ull) continue;  // the linear map of RAM only
        ranges[n_ranges++] = (struct Range){p.p_offset, p.p_paddr, p.p_memsz};
    }
    for (int i = 0; i < kThreads; ++i) pthread_create(&t[i], NULL, scan, (void*)(intptr_t)i);
    for (int i = 0; i < kThreads; ++i) pthread_join(t[i], NULL);
    fprintf(stderr, "%zu samples of the files, %zu with the bytes of another\n", n_samples, several);
}
