// Cost of the Engram row cache's lookups (engram_rows/_row_plan.h, all hits) by page size, by
// prefetching the step's rows first, and by kind of destination buffer. No drive is involved.
// cc -O3 -mcpu=native -I<engram_rows> lookup.c -lcudart && ./a.out
#define _GNU_SOURCE
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define PY_SSIZE_T_MAX INT64_MAX
typedef struct { char message[512]; } failure_t;
static void system_error(failure_t *f, const char *op) { snprintf(f->message, sizeof f->message, "%s: %s", op, strerror(errno)); }
#include "_row_plan.h"
extern int cudaHostAlloc(void **, size_t, unsigned);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static uint64_t state = 88172645463325252ull;
static uint64_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
static int by_value(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void *moved(const void *from, size_t bytes, bool huge) {
    size_t size = (bytes + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
    char *raw = mmap(NULL, size + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) { perror("mmap"); exit(1); }
    char *to = (char *)(((uintptr_t)raw + (2u << 20) - 1) & ~(uintptr_t)((2u << 20) - 1));
    if (madvise(to, size, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) { perror("madvise"); exit(1); }
    return memcpy(to, from, bytes);
}

static void prefetch(const ple_plan_t *p, const int64_t *ids, size_t n) {
    for (size_t i = 0; i < n; i++) __builtin_prefetch(p->cache_tags[ple_cache_set_index(ids[i], p->cache_set_mask)]);
    for (size_t i = 0; i < n; i++) {
        size_t set = ple_cache_set_index(ids[i], p->cache_set_mask);
        for (unsigned w = 0; w < PLE_CACHE_WAYS; w++)
            if (p->cache_tags[set][w] == ids[i])
                for (unsigned b = 0; b < 256; b += 64) __builtin_prefetch(p->cache_weights + (set * PLE_CACHE_WAYS + w) * 256u + b);
    }
}

int main(void) {
    const size_t max_lookups = 16448u * 24u;
    char *wc_w, *wc_s, *host_w = malloc(max_lookups * 256u), *host_s = malloc(max_lookups * 8u), row[256] = {1}, scale[8] = {1};
    if (cudaHostAlloc((void **)&wc_w, max_lookups * 256u, 6u) || cudaHostAlloc((void **)&wc_s, max_lookups * 8u, 6u)) return 1;
    memset(host_w, 0, max_lookups * 256u); memset(host_s, 0, max_lookups * 8u);
    int64_t *ids = malloc(max_lookups * 8u);
    size_t cache_rows[] = {262144, 4194304}, lookups[] = {36, 144, 576, 4128u * 24u};
    for (int c = 0; c < 2; c++) {
        ple_plan_t base; memset(&base, 0, sizeof base);
        int64_t table = 200000000;
        if (ple_plan_init(&base, table, table, 0, table, PLE_ALL_COLUMNS, 256, 8, (int64_t)max_lookups, (int64_t)cache_rows[c])) return 2;
        size_t ways = base.cache_sets * PLE_CACHE_WAYS, held = 0;
        int64_t *known = malloc(ways * 8u);
        for (size_t tries = 0; tries < 2 * ways; tries++) { int64_t id = (int64_t)(rnd() % (uint64_t)table); ple_cache_insert(&base, id, row, scale, true); }
        for (size_t s = 0; s < base.cache_sets; s++) for (unsigned w = 0; w < PLE_CACHE_WAYS; w++) if (base.cache_tags[s][w] >= 0) known[held++] = base.cache_tags[s][w];
        for (int huge = 0; huge < 2; huge++) {
            ple_plan_t p = base;
            p.cache_weights = moved(base.cache_weights, ways * 256u, huge);
            p.cache_scales = moved(base.cache_scales, ways * 8u, huge);
            p.cache_tags = moved(base.cache_tags, base.cache_sets * sizeof(*base.cache_tags), huge);
            p.cache_usage = moved(base.cache_usage, base.cache_sets * sizeof(*base.cache_usage), huge);
            for (int ahead = 0; ahead < 2; ahead++) for (int wc = 1; wc >= 0; wc--) {
                printf("%8zu rows  %s pages  %s  %s:", cache_rows[c], huge ? "2 MiB" : "4 KiB", ahead ? "prefetched" : "one by one", wc ? "write-combined" : "cached host   ");
                for (int l = 0; l < 4; l++) {
                    size_t n = lookups[l]; int runs = n > 10000 ? 15 : 400; double t[400]; uint64_t hits = p.cache_hits;
                    for (int r = 0; r < runs; r++) {
                        for (size_t i = 0; i < n; i++) ids[i] = known[rnd() % held];
                        double start = now();
                        if (ahead) prefetch(&p, ids, n);
                        if (!ple_plan(&p, (const char *)ids, n, false, wc ? wc_w : host_w, wc ? wc_s : host_s, false)) return 3;
                        __sync_synchronize();
                        t[r] = now() - start;
                    }
                    if (p.cache_hits - hits != (uint64_t)n * runs) { printf(" misses!"); return 4; }
                    qsort(t, runs, sizeof *t, by_value);
                    printf("  %zu: %.1f us", n, t[runs / 2]);
                }
                printf("\n"); fflush(stdout);
            }
        }
        free(known);
    }
    system("grep AnonHugePages /proc/meminfo");
    return 0;
}
