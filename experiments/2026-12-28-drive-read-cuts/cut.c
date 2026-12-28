// How long do n missing experts take from the drive, by where their reads are cut?  cut FILE... : prints ms per batch.
// Every way reads the same bytes: whole experts of 17846272 bytes behind a 4 KiB header, W1/W3 before W2.
#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
enum { DEPTH = 512, STRIDE = 17846272, W13 = 11894784, HEAD = 4096, EXPERTS = 384, MAXF = 40 };
static const uint64_t K = 1024, M = 1024 * 1024;
static struct io_uring_sqe* sqes; static struct io_uring_cqe* cqes;
static unsigned *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask; static int ring, fds[MAXF], nf; static char* buf;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void setup(void) {
    struct io_uring_params p; memset(&p, 0, sizeof p); ring = syscall(__NR_io_uring_setup, DEPTH, &p); if (ring < 0) { perror("ring"); exit(1); }
    size_t ss = p.sq_off.array + p.sq_entries * 4, cs = p.cq_off.cqes + p.cq_entries * sizeof *cqes; if (cs > ss) ss = cs;
    char* r = mmap(0, ss, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQ_RING);
    sqes = mmap(0, p.sq_entries * sizeof *sqes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQES);
    sq_tail = (void*)(r + p.sq_off.tail); sq_mask = (void*)(r + p.sq_off.ring_mask); sq_array = (void*)(r + p.sq_off.array);
    cq_head = (void*)(r + p.cq_off.head); cq_tail = (void*)(r + p.cq_off.tail); cq_mask = (void*)(r + p.cq_off.ring_mask); cqes = (void*)(r + p.cq_off.cqes);
}
static uint64_t used, slot; static unsigned queued;
static void add(int fd, uint64_t off, uint64_t len) {
    const unsigned t = *sq_tail, i = t & *sq_mask; struct io_uring_sqe* s = &sqes[i]; memset(s, 0, sizeof *s);
    s->opcode = IORING_OP_READ; s->fd = fd; s->addr = (uint64_t)(buf + used); s->len = len; s->off = off; s->user_data = len; used += slot;
    sq_array[i] = i; __atomic_store_n(sq_tail, t + 1, __ATOMIC_RELEASE); queued++;
}
// Pieces of at most `piece` bytes; with `grid` the cuts lie on multiples of it in the file, else they count from the start.
static void cut(int fd, uint64_t off, uint64_t len, uint64_t piece, uint64_t grid) {
    while (len) { uint64_t n = grid ? piece - off % grid % piece : piece; if (n > len) n = len; add(fd, off, n); off += n; len -= n; }
}
int main(int argc, char** argv) {
    static const struct { const char* name; uint64_t piece, grid; int whole; } way[] = {
        {"1 MiB from the start (today)", 1048576, 0, 0}, {"1 MiB, cut on 128 KiB", 1048576, 131072, 0}, {"1 MiB, cut on 1 MiB", 1048576, 1048576, 0},
        {"1 MiB, cut on 1 MiB, W13+W2 in one run", 1048576, 1048576, 1}, {"512 KiB, cut on 512 KiB", 524288, 524288, 0}, {"256 KiB, cut on 256 KiB", 262144, 262144, 0}, {"2 MiB, cut on 2 MiB", 2097152, 2097152, 0}};
    enum { WAYS = sizeof way / sizeof *way }; setup(); long shift[2] = {0, 0};
    for (int i = 1; i < argc && nf < MAXF; ++i) {
        fds[nf] = open(argv[i], O_RDONLY | O_DIRECT); if (fds[nf] < 0) { perror(argv[i]); return 1; }
        struct { struct fiemap m; struct fiemap_extent e[900]; } f; memset(&f, 0, sizeof f); f.m.fm_length = ~0ull; f.m.fm_extent_count = 900;
        if (!ioctl(fds[nf], FS_IOC_FIEMAP, &f)) for (unsigned e = 0; e < f.m.fm_mapped_extents; ++e) shift[(f.e[e].fe_physical - f.e[e].fe_logical) % 131072 == 0] += f.e[e].fe_length >> 20;
        nf++;
    }
    printf("%d files; MiB whose place on the drive is on the same 128 KiB grid as in the file: %ld, not: %ld\n", nf, shift[1], shift[0]);
    const uint64_t size = 256 * M; buf = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(buf, size, MADV_HUGEPAGE); memset(buf, 1, size);
    static double sum[WAYS][4], sq[WAYS][4]; static int cnt[WAYS][4]; srand(7); const double end = now() + 55e3;
    while (now() < end) for (int n = 1; n <= 3; ++n) { const int first = rand() % WAYS; for (int k = 0; k < WAYS; ++k) {
        const int w = (first + k) % WAYS; int f[3], e[3]; for (int j = 0; j < n; ++j) { f[j] = fds[rand() % nf]; e[j] = rand() % EXPERTS; }
        used = queued = 0; slot = way[w].piece; uint64_t left = 0;
        if (way[w].whole) for (int j = 0; j < n; ++j) cut(f[j], HEAD + (uint64_t)e[j] * STRIDE, STRIDE, way[w].piece, way[w].grid);
        else { for (int j = 0; j < n; ++j) cut(f[j], HEAD + (uint64_t)e[j] * STRIDE, W13, way[w].piece, way[w].grid); for (int j = 0; j < n; ++j) cut(f[j], HEAD + (uint64_t)e[j] * STRIDE + W13, STRIDE - W13, way[w].piece, way[w].grid); }
        left = queued; const double t = now(); unsigned submit = queued;
        while (left) { const int r = syscall(__NR_io_uring_enter, ring, submit, 1, IORING_ENTER_GETEVENTS, 0, 0); if (r < 0) { perror("enter"); return 1; } submit -= r;
            unsigned h = *cq_head; const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            for (; h != tail; ++h, --left) if (cqes[h & *cq_mask].res != (int)cqes[h & *cq_mask].user_data) { fprintf(stderr, "short read %d\n", cqes[h & *cq_mask].res); return 1; }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE); }
        const double d = now() - t; sum[w][n] += d; sq[w][n] += d * d; cnt[w][n]++;
    } usleep(500); }
    for (int w = 0; w < WAYS; ++w) { printf("%-42s", way[w].name); for (int n = 1; n <= 3; ++n) { const double m = sum[w][n] / cnt[w][n]; printf("  %d: %6.3f ms (%+5.1f%%) %5.2f GB/s", n, m, 100 * (m / (sum[0][n] / cnt[0][n]) - 1), n * STRIDE / m / 1e6); } printf("  n=%d\n", cnt[w][1]); }
}
