// SPDX-License-Identifier: Apache-2.0
//
// Who copies between the GPU and memory that CUDA did not allocate? A library to load before the engine:
//
//   gcc -shared -fPIC -O2 -I$CUDA/include -I$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))') -o host_copies.so host_copies.c -ldl
//   LD_PRELOAD=host_copies.so HOST_COPIES_OUT=/out/host_copies vllm serve ...
//
// It passes every call on unchanged. For cudaMemcpy, cudaMemcpyAsync and cudaMemset(Async) with an address CUDA does not know, or knows only
// by cudaHostRegister, it counts (function, direction, kind of memory, power-of-two size, the innermost six Python lines, or the C callers of a
// thread without Python) and writes HOST_COPIES_OUT.PID every 2 s: count, bytes, smallest and largest size, first and last second, lowest and
// highest address.
#define _GNU_SOURCE
#include <Python.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { char key[1400]; uint64_t count, bytes, least, most, low, high; double first, last; } entry;
static entry *entries;
static int used;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct { uintptr_t start, end; } registered[4096];
static int registrations;
static double written;

static double clock_now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static void write_out(double now) {
    if (now - written < 2) return;
    written = now;
    char path[512], part[520];
    snprintf(path, sizeof path, "%s.%d", getenv("HOST_COPIES_OUT") ? getenv("HOST_COPIES_OUT") : "/tmp/host_copies", getpid());
    snprintf(part, sizeof part, "%s.part", path);
    FILE *f = fopen(part, "w");
    if (!f) return;
    for (int i = 0; i < used; i++) {
        const entry *e = &entries[i];
        fprintf(f, "%lu\t%lu\t%lu-%lu\t%.1f-%.1f\t%lx-%lx\t%s\n", e->count, e->bytes, e->least, e->most, e->first, e->last, e->low, e->high, e->key);
    }
    fclose(f);
    rename(part, path);
}

static void python_lines(char *to, size_t room) {
    size_t n = 0;
    to[0] = 0;
    if (Py_IsInitialized() && PyGILState_GetThisThreadState()) {
        const PyGILState_STATE gil = PyGILState_Ensure();
        PyFrameObject *frame = PyEval_GetFrame();
        Py_XINCREF(frame);
        for (int depth = 0; frame && depth < 6 && n < room - 200; depth++) {
            PyCodeObject *code = PyFrame_GetCode(frame);
            const char *file = PyUnicode_AsUTF8(code->co_filename), *function = PyUnicode_AsUTF8(code->co_name);
            const char *tail = file ? file : "?";
            for (int slashes = 0; tail > file && slashes < 3; ) if (*--tail == '/') slashes++;
            n += snprintf(to + n, room - n, "%s%.90s:%d %.50s", depth ? " < " : "", tail, PyFrame_GetLineNumber(frame), function ? function : "?");
            Py_DECREF(code);
            PyFrameObject *back = PyFrame_GetBack(frame);
            Py_DECREF(frame);
            frame = back;
        }
        Py_XDECREF(frame);
        PyGILState_Release(gil);
    }
    if (!n) {
        void *at[10];
        const int depth = backtrace(at, 10);
        for (int i = 2; i < depth && n < room - 200; i++) {
            Dl_info info;
            if (dladdr(at[i], &info) && info.dli_fname) {
                const char *base = strrchr(info.dli_fname, '/');
                n += snprintf(to + n, room - n, "%s%.60s:%.60s", i > 2 ? " < " : "C ", base ? base + 1 : info.dli_fname, info.dli_sname ? info.dli_sname : "?");
            }
        }
    }
}

// 0: CUDA's own memory; 1: known only by cudaHostRegister; 2: unknown to CUDA
static int kind_of(const void *p) {
    struct cudaPointerAttributes a;
    pthread_mutex_lock(&lock);
    int known = 0;
    for (int i = 0; i < registrations && !known; i++) known = (uintptr_t)p >= registered[i].start && (uintptr_t)p < registered[i].end;
    pthread_mutex_unlock(&lock);
    if (known) return 1;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) return 2;
    return a.type == cudaMemoryTypeUnregistered ? 2 : 0;
}

static void note(const char *call, const char *way, const void *p, size_t bytes) {
    if (!bytes) return;
    const int kind = kind_of(p);
    if (!kind) return;
    char key[1400], lines[1200];
    python_lines(lines, sizeof lines);
    snprintf(key, sizeof key, "%s %s %s 2^%d | %s", call, way, kind == 1 ? "registered" : "ordinary", 63 - __builtin_clzll(bytes), lines);
    const double now = clock_now();
    pthread_mutex_lock(&lock);
    if (!entries) entries = calloc(4096, sizeof *entries);
    int i = 0;
    while (i < used && strcmp(entries[i].key, key)) i++;
    if (i == used && used < 4096) {
        used++;
        strcpy(entries[i].key, key);
        entries[i].first = now; entries[i].least = entries[i].low = UINT64_MAX;
    }
    if (i < used) {
        entry *e = &entries[i];
        e->count++; e->bytes += bytes; e->last = now;
        if (bytes < e->least) e->least = bytes;
        if (bytes > e->most) e->most = bytes;
        if ((uintptr_t)p < e->low) e->low = (uintptr_t)p;
        if ((uintptr_t)p + bytes > e->high) e->high = (uintptr_t)p + bytes;
    }
    write_out(now);
    pthread_mutex_unlock(&lock);
}

#define NEXT(name) static __typeof__(&name) next; if (!next) next = (__typeof__(&name))dlsym(RTLD_NEXT, #name)

cudaError_t cudaHostRegister(void *p, size_t size, unsigned flags) {
    NEXT(cudaHostRegister);
    const cudaError_t e = next(p, size, flags);
    if (e == cudaSuccess) {
        char lines[1200];
        python_lines(lines, sizeof lines);
        fprintf(stderr, "cudaHostRegister %p-%p %zu bytes, flags %u | %s\n", p, (void *)((char *)p + size), size, flags, lines);
        pthread_mutex_lock(&lock);
        if (registrations < 4096) { registered[registrations].start = (uintptr_t)p; registered[registrations++].end = (uintptr_t)p + size; }
        pthread_mutex_unlock(&lock);
    }
    return e;
}

static void note_copy(const char *call, const void *to, const void *from, size_t bytes, enum cudaMemcpyKind way) {
    if (way != cudaMemcpyHostToDevice) note(call, "to host", to, bytes);
    if (way != cudaMemcpyDeviceToHost) note(call, "from host", from, bytes);
}

cudaError_t cudaMemcpy(void *to, const void *from, size_t bytes, enum cudaMemcpyKind way) {
    NEXT(cudaMemcpy);
    note_copy("cudaMemcpy", to, from, bytes, way);
    return next(to, from, bytes, way);
}

cudaError_t cudaMemcpyAsync(void *to, const void *from, size_t bytes, enum cudaMemcpyKind way, cudaStream_t stream) {
    NEXT(cudaMemcpyAsync);
    note_copy("cudaMemcpyAsync", to, from, bytes, way);
    return next(to, from, bytes, way, stream);
}

cudaError_t cudaMemset(void *to, int value, size_t bytes) {
    NEXT(cudaMemset);
    note("cudaMemset", "to host", to, bytes);
    return next(to, value, bytes);
}

cudaError_t cudaMemsetAsync(void *to, int value, size_t bytes, cudaStream_t stream) {
    NEXT(cudaMemsetAsync);
    note("cudaMemsetAsync", "to host", to, bytes);
    return next(to, value, bytes, stream);
}
