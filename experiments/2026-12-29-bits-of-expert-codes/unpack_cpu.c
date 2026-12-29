// unpack_cpu.c   How fast do CPU cores decode a prefix code for pairs of 4-bit codes? unpack_cpu CORE... : 8 tables, blocks of 32 codes, 4 streams side by side; each core alone, then all.
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define N (1 << 24)   // pairs in each thread's data: 16 MiB decoded, about one expert
enum { L = 12, T = 8 };
static uint16_t table[T][1 << L], code[T][256]; static uint8_t len[T][256];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double p1[8] = {.1158, .1376, .2026, .0978, .1720, .1292, .1040, .0410}, v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
static void build(int t) {
    double p[16], q[256], s = 0, spread = exp2((t - 3.5) / 4);   // other shares for each table
    for (int i = 0; i < 16; i++) s += p[i] = p1[i & 7] * exp(-(v[i & 7] * v[i & 7]) * (1 / (spread * spread) - 1) / 14);
    for (int i = 0; i < 256; i++) q[i] = p[i >> 4] * p[i & 15] / s / s;
    double room = 1; for (int i = 0; i < 256; i++) { int l = (int)ceil(-log2(q[i])); len[t][i] = l > L ? L : l < 1 ? 1 : l; room -= exp2(-len[t][i]); }
    while (room < 0) { int b = -1; for (int i = 0; i < 256; i++) if (len[t][i] < L && (b < 0 || q[i] < q[b])) b = i; room += exp2(-len[t][b]) / 2; len[t][b]++; }
    for (;;) { int b = -1; double g = 0; for (int i = 0; i < 256; i++) if (exp2(-len[t][i]) <= room && q[i] * exp2(len[t][i]) > g) g = q[i] * exp2(len[t][i]), b = i; if (b < 0) break; room -= exp2(-len[t][b]); len[t][b]--; }
    uint32_t c = 0; for (int l = 1; l <= L; l++) for (int i = 0; i < 256; i++) if (len[t][i] == l) {
        uint32_t r = 0; for (int k = 0; k < l; k++) r |= ((c >> (L - 1 - k)) & 1) << k; code[t][i] = r;
        for (uint32_t f = r; f < 1 << L; f += 1 << l) table[t][f] = i | l << 8; c += 1 << (L - l); }
}
typedef struct { uint8_t *in, *raw, *out, *names; uint64_t at[4]; int cpu; double seconds; } Job;
static uint64_t r = 88172645463325252ull; static uint32_t rnd(void) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r >> 32; }
static double bits;
static void encode(Job *j) {
    j->raw = malloc(N); j->out = malloc(N + 64); j->in = calloc(N + N / 2 + 256, 1); j->names = malloc(N / 16); uint64_t pos = 0; memset(j->out, 1, N);
    for (int s = 0; s < 4; s++) { pos = (pos + 63) & ~63ull; j->at[s] = pos / 8; for (int i = s * (N / 4); i < (s + 1) * (N / 4); i++) {
        if (!(i & 15)) j->names[i / 16] = rnd() & 7; int t = j->names[i / 16]; uint8_t x = table[t][rnd() & ((1 << L) - 1)]; j->raw[i] = x;
        uint64_t w; memcpy(&w, j->in + pos / 8, 8); w |= (uint64_t)code[t][x] << (pos & 7); memcpy(j->in + pos / 8, &w, 8); pos += len[t][x]; } }
    bits = (double)pos / N / 2;
}
static void decode(Job *j) {
    uint8_t *in[4]; uint64_t bit[4] = {0}; for (int s = 0; s < 4; s++) in[s] = j->in + j->at[s];
    for (int b = 0; b < N / 64; b++) {
        const uint16_t *t[4]; for (int s = 0; s < 4; s++) t[s] = table[j->names[b + s * (N / 64)]];
        for (int k = 0; k < 16; k += 4) for (int s = 0; s < 4; s++) {
            uint64_t w; memcpy(&w, in[s] + (bit[s] >> 3), 8); w >>= bit[s] & 7; uint32_t four = 0, used = 0;
            for (int m = 0; m < 4; m++) { uint16_t e = t[s][w & ((1 << L) - 1)]; four |= (uint32_t)(e & 255) << (8 * m); w >>= e >> 8; used += e >> 8; }
            memcpy(j->out + s * (N / 4) + b * 16 + k, &four, 4); bit[s] += used; } }
}
static void *work(void *a) { Job *j = a; cpu_set_t c; CPU_ZERO(&c); CPU_SET(j->cpu, &c); sched_setaffinity(0, sizeof c, &c); decode(j); double t = now(); for (int i = 0; i < 8; i++) decode(j); j->seconds = (now() - t) / 8; return 0; }
int main(int argc, char **argv) {
    for (int t = 0; t < T; t++) build(t);
    int n = argc - 1; Job jobs[32]; pthread_t th[32];
    for (int i = 0; i < n; i++) { jobs[i].cpu = atoi(argv[i + 1]); encode(&jobs[i]); decode(&jobs[i]); if (memcmp(jobs[i].raw, jobs[i].out, N)) { puts("WRONG"); return 1; } }
    printf("%.3f bits a code, correct\n", bits);
    for (int i = 0; i < n; i++) { pthread_create(&th[i], 0, work, &jobs[i]); pthread_join(th[i], 0); printf("core %d alone: %.2f G codes/s\n", jobs[i].cpu, 2e-9 * N / jobs[i].seconds); }
    double sum = 0; for (int i = 0; i < n; i++) pthread_create(&th[i], 0, work, &jobs[i]);
    for (int i = 0; i < n; i++) { pthread_join(th[i], 0); sum += 2e-9 * N / jobs[i].seconds; }
    printf("%d cores together: %.2f G codes/s, so 1 GB of experts (2 G codes) in %.0f ms\n", n, sum, 2e3 / sum); }
