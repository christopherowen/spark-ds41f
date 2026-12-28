/* SPDX-License-Identifier: Apache-2.0
 *
 * Gen5 NVMe O_DIRECT + io_uring (IORING_OP_READ_FIXED / IORING_OP_WRITE_FIXED)
 * KV cache offload engine for DeepSeek-V4.1-Flash on DGX Spark (SM121 / GB10).
 *
 * Design:
 *   - Single preallocated 4 KiB-aligned ring file opened O_RDWR | O_CREAT | O_DIRECT
 *     and registered with io_uring_register_files() (IOSQE_FIXED_FILE index 0).
 *   - Fixed 32 MiB pinned host bounce ring (default: 32 x 1 MiB slots, each holding
 *     up to floor(1 MiB / slab_bytes) = 4 DSv4.1 packed slabs of 224 KiB):
 *       * Allocated with cudaHostAlloc(..., cudaHostAllocDefault), page-aligned
 *       * Registered with io_uring_register_buffers() for zero-copy fixed DMA.
 *   - Dedicated non-blocking CUDA copy stream (`cudaStreamNonBlocking`) + background
 *     POSIX worker thread that owns the io_uring instance
 *     (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN`) and pipelines:
 *       LOAD:  async sliding-window READ_FIXED (QD up to 64 -> ~14+ GB/s) ->
 *              trailer + ARM64 PMULL/CRC32x hardware IEEE CRC32 (~26.7 GB/s) ->
 *              async H2D on copy_stream recycled via non-blocking cudaEventQuery.
 *       STORE: cudaStreamWaitEvent(copy_stream, compute_event) -> async D2H
 *              prefetch overlapped with hardware CRC32 + sliding-window
 *              WRITE_FIXED (throttled write_qd <= 4 by default so TP1/TP2
 *              expert_slots reads are never queue-starved).
 *   - Every 4 KiB-aligned NVMe slab carries a 64-byte integrity trailer in its
 *     trailing alignment pad (magic, boot_epoch, generation, key_hash64, slot_id,
 *     payload_bytes, IEEE CRC32, flags). Any mismatch, cleared CRC flag when
 *     verify_crc is active, or short I/O fails the job closed so vLLM cleanly
 *     recomputes rather than risking silent divergence.
 */
#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cuda_runtime_api.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__linux__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#define ENGINE_CAPSULE "spark_ds41.kv_offload.uring_engine"
#define ABI_VERSION 3
#define PAGE_ALIGN 4096u
#define RING_ENTRIES 256u
#define TRAILER_MAGIC 0x53504B5634315F31ULL /* "SPKV41_1" */
#define TRAILER_FLAG_CRC32 1u
#define COTENANT_MAX_WRITE_EXTENT_BYTES (1024u * 1024u)

#define KV_SEG_MODE_FULL 0
#define KV_SEG_MODE_PACKED_2SEG 1
#define KV_SEG_MODE_SCATTER_2SEG 2

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint64_t boot_epoch;
    uint64_t generation;
    uint64_t key_hash64;
    uint32_t slot_id;
    uint32_t payload_bytes;
    uint32_t crc32_val;
    uint32_t flags;
    uint8_t reserved[16];
} kv_slab_trailer_t;

typedef struct kv_done {
    int64_t job_id;
    bool success;
    uint64_t bytes;
    uint64_t elapsed_ns;
    struct kv_done *next;
} kv_done_t;

typedef struct kv_job {
    int64_t job_id;
    bool is_store;
    bool expedited;
    size_t count;
    uint64_t *ptrs;
    uint64_t *sizes;
    int32_t *slot_ids;
    uint64_t *generations;
    uint64_t *key_hashes;
    int seg_mode;
    size_t seg0_off;
    size_t seg0_len;
    size_t seg1_off;
    size_t seg1_len;
    cudaEvent_t ready_event;
    bool has_ready_event;
    uint64_t start_ns;
    /* The job's completion record, allocated when it is accepted: a job that ran always
     * reports, so a caller never waits for one that finished without a trace. */
    kv_done_t *done;
    struct kv_job *next;
} kv_job_t;

/* Tracking record for a bounce slab whose GPU copy (H2D or D2H) is in flight. */
typedef struct {
    size_t bslab;
    size_t job_idx;
    unsigned event_idx;
    bool owns_event; /* True on the last slab in a copy batch sharing event_idx. */
} kv_copy_inflight_t;

typedef struct {
    int fd;
    bool o_direct;
    bool ring_ready;
    bool buffers_registered;
    bool files_registered;
    bool ring_dirty; /* The queue still holds requests the kernel never took. */
    bool ring_lost;  /* Requests are in flight that can no longer be reaped. */
    struct io_uring ring;

    int device;
    cudaStream_t copy_stream;

    size_t num_slots;
    size_t payload_bytes;
    size_t slab_bytes;
    uint64_t boot_epoch;
    unsigned bounce_slots;
    size_t bounce_slot_bytes;
    unsigned slabs_per_bounce;
    size_t total_slabs;
    unsigned read_qd;
    unsigned write_qd;
    bool verify_crc;

    char *bounce_mem;
    struct iovec *iovecs;

    /* Preallocated reusable scratch & CUDA events owned by worker thread. */
    size_t *free_stack;
    size_t *slab_to_j;
    kv_copy_inflight_t *copy_ring;
    cudaEvent_t *copy_events;
    unsigned num_copy_events;

    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    bool sync_init;
    pthread_t thread;
    bool thread_started;
    bool worker_init_done;
    int worker_init_err;
    char worker_init_msg[128];
    bool stopping;
    bool closed;

    kv_job_t *q_head;
    kv_job_t *q_tail;
    kv_job_t *exp_head;
    kv_job_t *exp_tail;
    int64_t active_job_id;
    bool has_active_job;
    size_t inflight_jobs;

    kv_done_t *done_head;
    kv_done_t *done_tail;
    const volatile uint32_t *expert_demand_flag;
    const volatile uint32_t *engram_demand_flag;
    const volatile uint32_t *engram_active_flag;
    uint32_t cotenant_active_mask;
    uint32_t waiting_callers;
} kv_uring_engine_t;

/* ---------------------------------------------------------------------------
 * IEEE 802.3 CRC-32 (bit-identical to zlib.crc32):
 *   - ARM64 PMULL + CRC32x: 4x128-bit polynomial folding (~26.7 GB/s on GB10)
 *   - ARM64 CRC32x fallback: 64-bit hardware crc32x (~4-5 GB/s)
 *   - Portable fallback: 256-entry software table
 * ------------------------------------------------------------------------- */
static uint32_t crc32_table[256];
static int crc32_impl_mode = 0; /* 0 = sw, 1 = arm64 crc32, 2 = arm64 pmull+crc32 */
static pthread_once_t crc32_once = PTHREAD_ONCE_INIT;

static void init_crc32_support(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        crc32_table[i] = c;
    }
#if defined(__aarch64__) && defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
#ifdef HWCAP_CRC32
    if (hwcap & HWCAP_CRC32) {
        crc32_impl_mode = 1;
#ifdef HWCAP_PMULL
        if (hwcap & HWCAP_PMULL) {
            crc32_impl_mode = 2;
        }
#endif
    }
#endif
#endif
}

static uint32_t compute_crc32_sw(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = crc32_table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

#if defined(__aarch64__) && defined(__linux__)
__attribute__((target("+crc")))
static uint32_t compute_crc32_arm64_crc(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    while (i < len && (((uintptr_t)(data + i)) & 7u) != 0u) {
        crc = __builtin_aarch64_crc32b(crc, data[i++]);
    }
    while (i + 8u <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc = __builtin_aarch64_crc32x(crc, v);
        i += 8u;
    }
    while (i < len) {
        crc = __builtin_aarch64_crc32b(crc, data[i++]);
    }
    return crc ^ 0xFFFFFFFFu;
}

__attribute__((target("+crc+crypto")))
static uint32_t compute_crc32_arm64_pmull(const uint8_t *data, size_t len) {
    /* Standard bit-reflected IEEE 802.3 CRC-32 folding constants:
     *   k1 = x^(512+64+32) mod P, k2 = x^(512+32) mod P
     *   k3 = x^(128+64+32) mod P, k4 = x^(128+32) mod P */
    static const uint64_t k1 = 0x154442bd4ULL;
    static const uint64_t k2 = 0x1c6e41596ULL;
    static const uint64_t k3 = 0x1751997d0ULL;
    static const uint64_t k4 = 0x0ccaa009eULL;

    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    while (i < len && (((uintptr_t)(data + i)) & 15u) != 0u) {
        crc = __builtin_aarch64_crc32b(crc, data[i++]);
    }
    if (len - i >= 64u) {
        uint64x2_t x0 = vld1q_u64((const uint64_t *)(data + i));
        uint64x2_t x1 = vld1q_u64((const uint64_t *)(data + i + 16));
        uint64x2_t x2 = vld1q_u64((const uint64_t *)(data + i + 32));
        uint64x2_t x3 = vld1q_u64((const uint64_t *)(data + i + 48));
        x0 = veorq_u64(x0, vsetq_lane_u64((uint64_t)crc, vdupq_n_u64(0), 0));
        i += 64u;
        while (i + 64u <= len) {
            uint64x2_t y0 = vld1q_u64((const uint64_t *)(data + i));
            uint64x2_t y1 = vld1q_u64((const uint64_t *)(data + i + 16));
            uint64x2_t y2 = vld1q_u64((const uint64_t *)(data + i + 32));
            uint64x2_t y3 = vld1q_u64((const uint64_t *)(data + i + 48));
            uint64x2_t t0 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x0, 0), (poly64_t)k1));
            uint64x2_t h0 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x0, 1), (poly64_t)k2));
            uint64x2_t t1 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x1, 0), (poly64_t)k1));
            uint64x2_t h1 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x1, 1), (poly64_t)k2));
            uint64x2_t t2 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x2, 0), (poly64_t)k1));
            uint64x2_t h2 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x2, 1), (poly64_t)k2));
            uint64x2_t t3 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x3, 0), (poly64_t)k1));
            uint64x2_t h3 = vreinterpretq_u64_p128(
                vmull_p64((poly64_t)vgetq_lane_u64(x3, 1), (poly64_t)k2));
            x0 = veorq_u64(veorq_u64(t0, h0), y0);
            x1 = veorq_u64(veorq_u64(t1, h1), y1);
            x2 = veorq_u64(veorq_u64(t2, h2), y2);
            x3 = veorq_u64(veorq_u64(t3, h3), y3);
            i += 64u;
        }
        uint64x2_t t = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x0, 0), (poly64_t)k3));
        uint64x2_t h = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x0, 1), (poly64_t)k4));
        x1 = veorq_u64(veorq_u64(t, h), x1);
        t = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x1, 0), (poly64_t)k3));
        h = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x1, 1), (poly64_t)k4));
        x2 = veorq_u64(veorq_u64(t, h), x2);
        t = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x2, 0), (poly64_t)k3));
        h = vreinterpretq_u64_p128(
            vmull_p64((poly64_t)vgetq_lane_u64(x2, 1), (poly64_t)k4));
        x3 = veorq_u64(veorq_u64(t, h), x3);
        crc = __builtin_aarch64_crc32x(0u, vgetq_lane_u64(x3, 0));
        crc = __builtin_aarch64_crc32x(crc, vgetq_lane_u64(x3, 1));
    }
    while (i + 8u <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc = __builtin_aarch64_crc32x(crc, v);
        i += 8u;
    }
    while (i < len) {
        crc = __builtin_aarch64_crc32b(crc, data[i++]);
    }
    return crc ^ 0xFFFFFFFFu;
}
#endif

static uint32_t compute_crc32(const uint8_t *data, size_t len) {
    pthread_once(&crc32_once, init_crc32_support);
#if defined(__aarch64__) && defined(__linux__)
    if (crc32_impl_mode == 2) {
        return compute_crc32_arm64_pmull(data, len);
    }
    if (crc32_impl_mode == 1) {
        return compute_crc32_arm64_crc(data, len);
    }
#endif
    return compute_crc32_sw(data, len);
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline char *bounce_slab_ptr(kv_uring_engine_t *eng, size_t bslab, unsigned *bslot_out) {
    unsigned bslot = (unsigned)(bslab / eng->slabs_per_bounce);
    unsigned sub = (unsigned)(bslab % eng->slabs_per_bounce);
    if (bslot_out) {
        *bslot_out = bslot;
    }
    return eng->bounce_mem + (size_t)bslot * eng->bounce_slot_bytes
           + (size_t)sub * eng->slab_bytes;
}

static void free_job(kv_job_t *job) {
    if (!job) return;
    if (job->has_ready_event) {
        cudaEventDestroy(job->ready_event);
    }
    free(job->ptrs);
    free(job->sizes);
    free(job->slot_ids);
    free(job->generations);
    free(job->key_hashes);
    free(job->done);
    free(job);
}

static int init_worker_ring(kv_uring_engine_t *eng) {
    unsigned flags = 0u;
#ifdef IORING_SETUP_SINGLE_ISSUER
    flags |= IORING_SETUP_SINGLE_ISSUER;
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
    flags |= IORING_SETUP_COOP_TASKRUN;
#endif
    int ret = -EINVAL;
    if (flags != 0u) {
        ret = io_uring_queue_init(RING_ENTRIES, &eng->ring, flags);
    }
    if (ret < 0) {
        ret = io_uring_queue_init(RING_ENTRIES, &eng->ring, 0u);
    }
    if (ret < 0) {
        snprintf(eng->worker_init_msg, sizeof(eng->worker_init_msg),
                 "io_uring_queue_init failed: %s", strerror(-ret));
        return ret;
    }
    eng->ring_ready = true;

    for (unsigned i = 0; i < eng->bounce_slots; i++) {
        eng->iovecs[i].iov_base = eng->bounce_mem + (size_t)i * eng->bounce_slot_bytes;
        eng->iovecs[i].iov_len = eng->bounce_slot_bytes;
    }
    if (io_uring_register_buffers(&eng->ring, eng->iovecs, eng->bounce_slots) == 0) {
        eng->buffers_registered = true;
    }
    if (io_uring_register_files(&eng->ring, &eng->fd, 1) == 0) {
        eng->files_registered = true;
    }
    return 0;
}

static void teardown_worker_ring(kv_uring_engine_t *eng) {
    if (!eng->ring_ready) return;
    if (eng->buffers_registered) {
        io_uring_unregister_buffers(&eng->ring);
        eng->buffers_registered = false;
    }
    if (eng->files_registered) {
        io_uring_unregister_files(&eng->ring);
        eng->files_registered = false;
    }
    io_uring_queue_exit(&eng->ring);
    eng->ring_ready = false;
}

/* Hand the kernel the `queued` requests a job just prepared, and return how many
 * it took. io_uring_submit() may take only part of the queue. What it leaves
 * goes out with the next submission, so if that belongs to the next job, its
 * completions are counted as that job's and the job ends before its own data is
 * copied. Retry while the kernel makes progress; otherwise mark the ring dirty,
 * which rebuilds it before the next job. */
static unsigned submit_queued(kv_uring_engine_t *eng, unsigned queued) {
    unsigned taken = 0;
    while (taken < queued) {
        int ret = io_uring_submit(&eng->ring);
        if (ret == -EINTR) {
            continue;
        }
        if (ret <= 0) {
            eng->ring_dirty = true;
            break;
        }
        taken += (unsigned)ret;
    }
    return taken < queued ? taken : queued;
}

/* Give the next job an empty ring. Once a ring is lost the kernel may still write
 * into the bounce buffers, so the engine fails every later job instead. */
static bool ensure_clean_ring(kv_uring_engine_t *eng) {
    if (eng->ring_dirty && !eng->ring_lost) {
        teardown_worker_ring(eng);
        if (init_worker_ring(eng) < 0) {
            eng->ring_lost = true;
        }
        eng->ring_dirty = false;
    }
    return !eng->ring_lost;
}

/* Reap any immediately available CQEs (non-blocking) or wait for >= 1 CQE. */
static bool drain_write_cqes(
    kv_uring_engine_t *eng,
    bool block_for_one,
    size_t *inflight,
    size_t *free_top,
    bool *ok,
    uint64_t *bytes_out
) {
    struct io_uring_cqe *cqe = NULL;
    if (block_for_one) {
        int wret = io_uring_wait_cqe(&eng->ring, &cqe);
        while (wret == -EINTR) {
            wret = io_uring_wait_cqe(&eng->ring, &cqe);
        }
        if (wret < 0 || !cqe) {
            *ok = false;
            return false;
        }
    } else {
        if (io_uring_peek_cqe(&eng->ring, &cqe) != 0 || cqe == NULL) {
            return true;
        }
    }
    do {
        uint64_t udata = (uint64_t)cqe->user_data;
        unsigned run = (unsigned)(udata >> 32);
        if (run == 0u) run = 1u;
        size_t bslab0 = (size_t)(udata & 0xFFFFFFFFULL);
        int32_t res = cqe->res;
        io_uring_cqe_seen(&eng->ring, cqe);
        if (*inflight > 0) {
            (*inflight)--;
        }
        if (res != (int32_t)((size_t)run * eng->slab_bytes)) {
            *ok = false;
        } else {
            *bytes_out += (uint64_t)run * (uint64_t)eng->payload_bytes;
        }
        /* Push in reverse so bslab0 sits at the top of free_stack in ascending order. */
        for (unsigned r = run; r > 0u; r--) {
            eng->free_stack[(*free_top)++] = bslab0 + (size_t)(r - 1u);
        }
        if (*inflight == 0) {
            break;
        }
        cqe = NULL;
    } while (io_uring_peek_cqe(&eng->ring, &cqe) == 0 && cqe != NULL);
    return true;
}

static void stamp_store_slab(
    kv_uring_engine_t *eng,
    const kv_job_t *job,
    size_t j,
    char *buf
) {
    size_t pad_len =
        eng->slab_bytes - eng->payload_bytes - sizeof(kv_slab_trailer_t);
    if (pad_len > 0) {
        memset(buf + eng->payload_bytes, 0, pad_len);
    }
    kv_slab_trailer_t tr;
    memset(&tr, 0, sizeof(tr));
    tr.magic = TRAILER_MAGIC;
    tr.boot_epoch = eng->boot_epoch;
    tr.generation = job->generations[j];
    tr.key_hash64 = job->key_hashes[j];
    tr.slot_id = (uint32_t)job->slot_ids[j];
    tr.payload_bytes = (uint32_t)eng->payload_bytes;
    tr.crc32_val = eng->verify_crc
        ? compute_crc32((const uint8_t *)buf, eng->payload_bytes)
        : 0u;
    tr.flags = eng->verify_crc ? TRAILER_FLAG_CRC32 : 0u;
    memcpy(buf + eng->slab_bytes - sizeof(kv_slab_trailer_t), &tr, sizeof(tr));
}

static inline void query_cotenant_state(
    const kv_uring_engine_t *eng,
    bool *cotenant_active_out,
    bool *both_active_out,
    bool *demand_active_out
) {
    const volatile uint32_t *expert_flag =
        __atomic_load_n(&eng->expert_demand_flag, __ATOMIC_ACQUIRE);
    const volatile uint32_t *engram_dflag =
        __atomic_load_n(&eng->engram_demand_flag, __ATOMIC_ACQUIRE);
    const volatile uint32_t *engram_aflag =
        __atomic_load_n(&eng->engram_active_flag, __ATOMIC_ACQUIRE);
    uint32_t mask =
        __atomic_load_n(&eng->cotenant_active_mask, __ATOMIC_ACQUIRE);
    bool expert_demand =
        (expert_flag != NULL && __atomic_load_n(expert_flag, __ATOMIC_ACQUIRE) != 0u);
    bool engram_demand =
        (engram_dflag != NULL && __atomic_load_n(engram_dflag, __ATOMIC_ACQUIRE) != 0u);
    bool expert_active = (expert_flag != NULL) || ((mask & 1u) != 0u);
    bool engram_active =
        (engram_aflag != NULL && __atomic_load_n(engram_aflag, __ATOMIC_ACQUIRE) != 0u) ||
        ((mask & 2u) != 0u) ||
        engram_demand;
    *cotenant_active_out = expert_active || engram_active;
    *both_active_out = expert_active && engram_active;
    *demand_active_out = expert_demand || engram_demand;
}

static inline void compute_store_limits(
    const kv_uring_engine_t *eng,
    size_t base_max_inflight,
    bool cotenant_active,
    bool both_active,
    bool demand_active,
    size_t *effective_qd_out,
    unsigned *max_run_slabs_out
) {
    size_t eff_qd = base_max_inflight;
    unsigned max_run = eng->slabs_per_bounce > 0u ? eng->slabs_per_bounce : 1u;
    if (cotenant_active) {
        size_t cap_qd = (both_active || demand_active) ? 1u : 2u;
        if (eff_qd > cap_qd) {
            eff_qd = cap_qd;
        }
        size_t extent_slabs = COTENANT_MAX_WRITE_EXTENT_BYTES / eng->slab_bytes;
        if (extent_slabs < 1u) {
            extent_slabs = 1u;
        }
        if ((size_t)max_run > extent_slabs) {
            max_run = (unsigned)extent_slabs;
        }
    }
    if (eff_qd < 1u) {
        eff_qd = 1u;
    }
    *effective_qd_out = eff_qd;
    *max_run_slabs_out = max_run;
}

static inline bool job_block_size_valid(
    const kv_uring_engine_t *eng,
    const kv_job_t *job,
    uint64_t sz
) {
    if (job->seg_mode == KV_SEG_MODE_FULL) {
        return sz == (uint64_t)eng->payload_bytes;
    }
    size_t min_span = job->seg0_off + job->seg0_len;
    if (job->seg1_len > 0u) {
        size_t end1 = job->seg1_off + job->seg1_len;
        if (end1 > min_span) {
            min_span = end1;
        }
    }
    return sz >= (uint64_t)min_span;
}

static inline bool stage_store_slab_d2h(
    kv_uring_engine_t *eng,
    const kv_job_t *job,
    size_t j,
    char *dst
) {
    if (job->seg_mode == KV_SEG_MODE_FULL) {
        return cudaMemcpyAsync(
                   dst,
                   (const void *)(uintptr_t)job->ptrs[j],
                   eng->payload_bytes,
                   cudaMemcpyDeviceToHost,
                   eng->copy_stream
               ) == cudaSuccess;
    }
    if (job->seg_mode == KV_SEG_MODE_PACKED_2SEG) {
        if (job->seg0_len > 0u) {
            if (cudaMemcpyAsync(
                    dst,
                    (const void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg0_off),
                    job->seg0_len,
                    cudaMemcpyDeviceToHost,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        if (job->seg1_len > 0u) {
            if (cudaMemcpyAsync(
                    dst + job->seg0_len,
                    (const void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg1_off),
                    job->seg1_len,
                    cudaMemcpyDeviceToHost,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }
    return false;
}

static inline bool stage_load_slab_h2d(
    kv_uring_engine_t *eng,
    const kv_job_t *job,
    size_t j,
    const char *buf,
    uint64_t *bytes_out
) {
    if (job->seg_mode == KV_SEG_MODE_FULL) {
        if (cudaMemcpyAsync(
                (void *)(uintptr_t)job->ptrs[j],
                buf,
                eng->payload_bytes,
                cudaMemcpyHostToDevice,
                eng->copy_stream
            ) != cudaSuccess) {
            return false;
        }
        *bytes_out += (uint64_t)eng->payload_bytes;
        return true;
    }
    if (job->seg_mode == KV_SEG_MODE_PACKED_2SEG) {
        if (job->seg0_len > 0u) {
            if (cudaMemcpyAsync(
                    (void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg0_off),
                    buf,
                    job->seg0_len,
                    cudaMemcpyHostToDevice,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        if (job->seg1_len > 0u) {
            if (cudaMemcpyAsync(
                    (void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg1_off),
                    buf + job->seg0_len,
                    job->seg1_len,
                    cudaMemcpyHostToDevice,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        *bytes_out += (uint64_t)(job->seg0_len + job->seg1_len);
        return true;
    }
    if (job->seg_mode == KV_SEG_MODE_SCATTER_2SEG) {
        if (job->seg0_len > 0u) {
            if (cudaMemcpyAsync(
                    (void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg0_off),
                    buf + job->seg0_off,
                    job->seg0_len,
                    cudaMemcpyHostToDevice,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        if (job->seg1_len > 0u) {
            if (cudaMemcpyAsync(
                    (void *)(uintptr_t)(job->ptrs[j] + (uint64_t)job->seg1_off),
                    buf + job->seg1_off,
                    job->seg1_len,
                    cudaMemcpyHostToDevice,
                    eng->copy_stream
                ) != cudaSuccess) {
                return false;
            }
        }
        *bytes_out += (uint64_t)(job->seg0_len + job->seg1_len);
        return true;
    }
    return false;
}

static bool execute_store_job(kv_uring_engine_t *eng, kv_job_t *job, uint64_t *bytes_out) {
    *bytes_out = 0;
    if (job->count == 0) {
        return true;
    }
    if (job->has_ready_event) {
        if (cudaStreamWaitEvent(eng->copy_stream, job->ready_event, 0) != cudaSuccess) {
            return false;
        }
    }

    const size_t total_slabs = eng->total_slabs;
    size_t max_inflight = eng->write_qd;
    if (max_inflight > total_slabs) max_inflight = total_slabs;
    if (max_inflight > RING_ENTRIES) max_inflight = RING_ENTRIES;
    if (max_inflight == 0) max_inflight = 1;

    /* Keep up to 2x max_inflight full bounce slots staged in D2H so GPU->host
     * transfers overlap 100% with coalesced multi-slab NVMe WRITE_FIXED SQEs
     * even when write_qd is small (e.g. write_qd=2 on TP1/TP2). */
    size_t spb = eng->slabs_per_bounce > 0u ? (size_t)eng->slabs_per_bounce : 1u;
    size_t d2h_cap = max_inflight * spb * 2u;
    if (d2h_cap < 8u) d2h_cap = 8u;
    if (d2h_cap > total_slabs) d2h_cap = total_slabs;
    size_t micro_batch = max_inflight * spb;
    if (micro_batch < spb) micro_batch = spb;
    if (micro_batch > 16u) micro_batch = 16u;
    if (micro_batch > d2h_cap) micro_batch = d2h_cap;
    const size_t ring_cap = total_slabs;

    size_t free_top = total_slabs;
    for (size_t i = 0; i < total_slabs; i++) {
        eng->free_stack[i] = total_slabs - 1u - i;
    }

    size_t d2h_head = 0, d2h_tail = 0, d2h_count = 0;
    unsigned next_ev = 0;
    size_t next_d2h = 0;
    size_t inflight = 0;
    bool ok = true;

    while ((ok && (next_d2h < job->count || d2h_count > 0)) || inflight > 0) {
        /* 1. Reclaim any completed NVMe writes without blocking. */
        if (inflight > 0) {
            drain_write_cqes(eng, false, &inflight, &free_top, &ok, bytes_out);
        }

        /* 2. Stage D2H micro-batches onto copy_stream ahead of NVMe writes. */
        while (ok && next_d2h < job->count && d2h_count < d2h_cap && free_top > 0) {
            size_t want = job->count - next_d2h;
            if (want > micro_batch) want = micro_batch;
            if (want > d2h_cap - d2h_count) want = d2h_cap - d2h_count;
            if (want > free_top) want = free_top;

            unsigned ev_idx = next_ev;
            size_t staged = 0;
            for (size_t k = 0; k < want; k++) {
                size_t j = next_d2h;
                if (!job_block_size_valid(eng, job, job->sizes[j]) ||
                    job->slot_ids[j] < 0 ||
                    (size_t)job->slot_ids[j] >= eng->num_slots) {
                    ok = false;
                    break;
                }
                size_t bslab = eng->free_stack[--free_top];
                char *dst = bounce_slab_ptr(eng, bslab, NULL);
                if (!stage_store_slab_d2h(eng, job, j, dst)) {
                    eng->free_stack[free_top++] = bslab;
                    ok = false;
                    break;
                }
                kv_copy_inflight_t *rec = &eng->copy_ring[d2h_tail];
                rec->bslab = bslab;
                rec->job_idx = j;
                rec->event_idx = ev_idx;
                rec->owns_event = false;
                d2h_tail = (d2h_tail + 1u) % ring_cap;
                d2h_count++;
                next_d2h++;
                staged++;
            }
            if (staged > 0) {
                size_t last_pos = (d2h_tail + ring_cap - 1u) % ring_cap;
                eng->copy_ring[last_pos].owns_event = true;
                next_ev = (next_ev + 1u) % eng->num_copy_events;
                if (cudaEventRecord(eng->copy_events[ev_idx], eng->copy_stream) != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
        }

        /* 3. Stamp CRC32 + submit WRITE_FIXED for every D2H batch that landed.
         * Dynamically cap write_qd to 1-2 extents (<= 1 MiB per SQE) whenever
         * Disk Engram or GlobalExpertSlotPool is active, and stop queueing new
         * writes immediately (draining in-flight CQEs first) while demand reads
         * are in flight. */
        bool cotenant_active = false, both_active = false, demand_active = false;
        query_cotenant_state(eng, &cotenant_active, &both_active, &demand_active);
        size_t effective_max_inflight = max_inflight;
        unsigned max_run_slabs = eng->slabs_per_bounce > 0u ? eng->slabs_per_bounce : 1u;
        compute_store_limits(
            eng,
            max_inflight,
            cotenant_active,
            both_active,
            demand_active,
            &effective_max_inflight,
            &max_run_slabs
        );

        unsigned newly_queued = 0;
        bool paused_for_demand = false;
        while (ok && d2h_count > 0 && inflight < effective_max_inflight) {
            query_cotenant_state(eng, &cotenant_active, &both_active, &demand_active);
            compute_store_limits(
                eng,
                max_inflight,
                cotenant_active,
                both_active,
                demand_active,
                &effective_max_inflight,
                &max_run_slabs
            );
            if (inflight >= effective_max_inflight) {
                break;
            }
            if (demand_active &&
                __atomic_load_n(&eng->waiting_callers, __ATOMIC_ACQUIRE) == 0u) {
                if (inflight > 0u || newly_queued > 0u) {
                    /* Drain in-flight write SQEs before holding or issuing more. */
                    paused_for_demand = true;
                    break;
                }
            }

            /* Find the event protecting the current head batch. */
            unsigned ev_idx = eng->copy_ring[d2h_head].event_idx;
            cudaError_t qerr = cudaEventQuery(eng->copy_events[ev_idx]);
            if (qerr == cudaErrorNotReady) {
                if (inflight == 0 && newly_queued == 0) {
                    /* Nothing in NVMe flight yet: wait for this D2H batch. */
                    if (cudaEventSynchronize(eng->copy_events[ev_idx]) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                } else {
                    break;
                }
            } else if (qerr != cudaSuccess) {
                ok = false;
                break;
            }

            /* Re-check demand bursts after D2H sync: if demand reads are active
             * and inflight == 0, hold up to 50 ms (bypassed immediately if any
             * synchronous caller enters wait_jobs). */
            query_cotenant_state(eng, &cotenant_active, &both_active, &demand_active);
            if (demand_active &&
                __atomic_load_n(&eng->waiting_callers, __ATOMIC_ACQUIRE) == 0u) {
                if (inflight > 0u || newly_queued > 0u) {
                    paused_for_demand = true;
                    break;
                }
                uint64_t hold_t0 = monotonic_ns();
                while (!eng->stopping &&
                       __atomic_load_n(&eng->waiting_callers, __ATOMIC_ACQUIRE) == 0u &&
                       (monotonic_ns() - hold_t0) < 50000000ULL) {
                    query_cotenant_state(
                        eng, &cotenant_active, &both_active, &demand_active
                    );
                    if (!demand_active) {
                        break;
                    }
                    struct timespec req_ts;
                    req_ts.tv_sec = 0;
                    req_ts.tv_nsec = 200000L; /* 200 us */
                    nanosleep(&req_ts, NULL);
                }
                query_cotenant_state(eng, &cotenant_active, &both_active, &demand_active);
                compute_store_limits(
                    eng,
                    max_inflight,
                    cotenant_active,
                    both_active,
                    demand_active,
                    &effective_max_inflight,
                    &max_run_slabs
                );
                if (demand_active &&
                    __atomic_load_n(&eng->waiting_callers, __ATOMIC_ACQUIRE) == 0u) {
                    /* 50 ms starvation bound reached under continuous demand I/O:
                     * trickle at most one single slab (QD=1) to preserve progress. */
                    effective_max_inflight = 1u;
                    max_run_slabs = 1u;
                }
            }

            /* All slabs in this D2H batch (sharing ev_idx) are now on host.
             * Coalesce contiguous (bslab, disk slot_id) runs inside one bounce slot. */
            while (ok && d2h_count > 0 && inflight < effective_max_inflight &&
                   eng->copy_ring[d2h_head].event_idx == ev_idx) {
                if (inflight > 0u || newly_queued > 0u) {
                    query_cotenant_state(
                        eng, &cotenant_active, &both_active, &demand_active
                    );
                    if (demand_active &&
                        __atomic_load_n(&eng->waiting_callers, __ATOMIC_ACQUIRE) == 0u) {
                        paused_for_demand = true;
                        break;
                    }
                }
                struct io_uring_sqe *sqe = io_uring_get_sqe(&eng->ring);
                if (!sqe) {
                    break;
                }
                kv_copy_inflight_t rec0 = eng->copy_ring[d2h_head];
                d2h_head = (d2h_head + 1u) % ring_cap;
                d2h_count--;

                unsigned bslot0 = 0;
                char *buf0 = bounce_slab_ptr(eng, rec0.bslab, &bslot0);
                stamp_store_slab(eng, job, rec0.job_idx, buf0);

                unsigned run = 1u;
                while (run < max_run_slabs &&
                       d2h_count > 0 &&
                       eng->copy_ring[d2h_head].event_idx == ev_idx) {
                    kv_copy_inflight_t cand = eng->copy_ring[d2h_head];
                    if (cand.bslab != rec0.bslab + (size_t)run ||
                        (unsigned)(cand.bslab / eng->slabs_per_bounce) != bslot0 ||
                        job->slot_ids[cand.job_idx] !=
                            job->slot_ids[rec0.job_idx] + (int32_t)run) {
                        break;
                    }
                    d2h_head = (d2h_head + 1u) % ring_cap;
                    d2h_count--;
                    char *cbuf = bounce_slab_ptr(eng, cand.bslab, NULL);
                    stamp_store_slab(eng, job, cand.job_idx, cbuf);
                    run++;
                }

                off_t file_off =
                    (off_t)((uint64_t)job->slot_ids[rec0.job_idx] * (uint64_t)eng->slab_bytes);
                unsigned write_len = (unsigned)((size_t)run * eng->slab_bytes);
                int fd = eng->files_registered ? 0 : eng->fd;
                if (eng->buffers_registered) {
                    io_uring_prep_write_fixed(
                        sqe, fd, buf0, write_len, file_off, (int)bslot0
                    );
                } else {
                    io_uring_prep_write(sqe, fd, buf0, write_len, file_off);
                }
                if (eng->files_registered) {
                    sqe->flags |= IOSQE_FIXED_FILE;
                }
                sqe->user_data = ((uint64_t)run << 32) | (uint64_t)rec0.bslab;
                inflight++;
                newly_queued++;
            }
        }

        if (newly_queued > 0) {
            unsigned taken = submit_queued(eng, newly_queued);
            if (taken < newly_queued) {
                inflight -= newly_queued - taken;
                ok = false;
            }
        }

        /* 4. Wait for at least one NVMe write CQE when queue is full, paused for
         * demand reads, or draining. */
        if (inflight > 0) {
            bool need_wait = (!ok) ||
                             paused_for_demand ||
                             (inflight >= effective_max_inflight) ||
                             (next_d2h >= job->count && d2h_count == 0) ||
                             (free_top == 0 && d2h_count == 0);
            if (need_wait) {
                if (!drain_write_cqes(eng, true, &inflight, &free_top, &ok, bytes_out)) {
                    break;
                }
            }
        }
    }

    if (inflight > 0) {
        eng->ring_lost = true;
    }
    if (!ok) {
        /* Ensure any staged D2H copies finish before reusing bounce memory. */
        cudaStreamSynchronize(eng->copy_stream);
    }
    return ok;
}

static bool recycle_h2d_slabs(
    kv_uring_engine_t *eng,
    bool block_for_head,
    size_t *h2d_head,
    size_t *h2d_count,
    size_t ring_cap,
    size_t *free_top
) {
    while (*h2d_count > 0) {
        unsigned ev_idx = eng->copy_ring[*h2d_head].event_idx;
        cudaError_t qerr = cudaEventQuery(eng->copy_events[ev_idx]);
        if (qerr == cudaErrorNotReady) {
            if (!block_for_head) {
                break;
            }
            if (cudaEventSynchronize(eng->copy_events[ev_idx]) != cudaSuccess) {
                return false;
            }
            block_for_head = false;
        } else if (qerr != cudaSuccess) {
            return false;
        }
        /* Reclaim every slab belonging to this completed H2D event batch in
         * reverse order so ascending bslab indices stay on top of free_stack. */
        size_t batch_len = 0;
        size_t scan = *h2d_head;
        while (batch_len < *h2d_count && eng->copy_ring[scan].event_idx == ev_idx) {
            scan = (scan + 1u) % ring_cap;
            batch_len++;
        }
        for (size_t k = batch_len; k > 0u; k--) {
            size_t pos = (*h2d_head + k - 1u) % ring_cap;
            eng->free_stack[(*free_top)++] = eng->copy_ring[pos].bslab;
        }
        *h2d_head = scan;
        *h2d_count -= batch_len;
    }
    return true;
}

static bool execute_load_job(kv_uring_engine_t *eng, kv_job_t *job, uint64_t *bytes_out) {
    *bytes_out = 0;
    if (job->count == 0) {
        return true;
    }
    if (job->has_ready_event) {
        if (cudaStreamWaitEvent(eng->copy_stream, job->ready_event, 0) != cudaSuccess) {
            return false;
        }
    }

    const size_t total_slabs = eng->total_slabs;
    size_t max_inflight = eng->read_qd;
    if (max_inflight > total_slabs) max_inflight = total_slabs;
    if (max_inflight > RING_ENTRIES) max_inflight = RING_ENTRIES;
    if (max_inflight == 0) max_inflight = 1;
    const size_t ring_cap = total_slabs;

    size_t free_top = total_slabs;
    for (size_t i = 0; i < total_slabs; i++) {
        eng->free_stack[i] = total_slabs - 1u - i;
    }

    size_t h2d_head = 0, h2d_tail = 0, h2d_count = 0;
    unsigned next_ev = 0;
    size_t next_submit = 0;
    size_t inflight = 0;
    bool ok = true;

    while ((next_submit < job->count && ok) || inflight > 0) {
        /* 1. Reclaim any bounce slabs whose H2D copy finished (non-blocking). */
        if (h2d_count > 0) {
            if (!recycle_h2d_slabs(eng, false, &h2d_head, &h2d_count, ring_cap, &free_top)) {
                ok = false;
            }
        }
        /* If no free bounce slabs and nothing in NVMe flight, wait for head H2D. */
        if (ok && next_submit < job->count && free_top == 0 && inflight == 0 && h2d_count > 0) {
            if (!recycle_h2d_slabs(eng, true, &h2d_head, &h2d_count, ring_cap, &free_top)) {
                ok = false;
            }
        }

        /* 2. Refill io_uring READ_FIXED SQEs up to read_qd, coalescing contiguous
         * (bslab, disk slot_id) runs inside a single bounce buffer slot. */
        unsigned newly_queued = 0;
        while (ok && next_submit < job->count && inflight < max_inflight && free_top > 0) {
            if (!job_block_size_valid(eng, job, job->sizes[next_submit]) ||
                job->slot_ids[next_submit] < 0 ||
                (size_t)job->slot_ids[next_submit] >= eng->num_slots) {
                ok = false;
                break;
            }
            struct io_uring_sqe *sqe = io_uring_get_sqe(&eng->ring);
            if (!sqe) {
                break;
            }
            size_t bslab0 = eng->free_stack[--free_top];
            eng->slab_to_j[bslab0] = next_submit;
            unsigned bslot0 = 0;
            char *buf0 = bounce_slab_ptr(eng, bslab0, &bslot0);
            int32_t slot0 = job->slot_ids[next_submit];
            unsigned run = 1u;
            while (run < eng->slabs_per_bounce &&
                   (next_submit + (size_t)run) < job->count &&
                   free_top > 0) {
                size_t cand_bslab = eng->free_stack[free_top - 1u];
                size_t cand_j = next_submit + (size_t)run;
                if (cand_bslab != bslab0 + (size_t)run ||
                    (unsigned)(cand_bslab / eng->slabs_per_bounce) != bslot0 ||
                    !job_block_size_valid(eng, job, job->sizes[cand_j]) ||
                    job->slot_ids[cand_j] != slot0 + (int32_t)run ||
                    job->slot_ids[cand_j] < 0 ||
                    (size_t)job->slot_ids[cand_j] >= eng->num_slots) {
                    break;
                }
                --free_top;
                eng->slab_to_j[cand_bslab] = cand_j;
                run++;
            }

            off_t file_off =
                (off_t)((uint64_t)slot0 * (uint64_t)eng->slab_bytes);
            unsigned read_len = (unsigned)((size_t)run * eng->slab_bytes);
            int fd = eng->files_registered ? 0 : eng->fd;
            if (eng->buffers_registered) {
                io_uring_prep_read_fixed(
                    sqe, fd, buf0, read_len, file_off, (int)bslot0
                );
            } else {
                io_uring_prep_read(sqe, fd, buf0, read_len, file_off);
            }
            if (eng->files_registered) {
                sqe->flags |= IOSQE_FIXED_FILE;
            }
            sqe->user_data = ((uint64_t)run << 32) | (uint64_t)bslab0;
            next_submit += (size_t)run;
            inflight++;
            newly_queued++;
        }

        if (newly_queued > 0) {
            unsigned taken = submit_queued(eng, newly_queued);
            if (taken < newly_queued) {
                inflight -= newly_queued - taken;
                ok = false;
            }
        }

        if (inflight == 0) {
            if (!ok || next_submit >= job->count) {
                break;
            }
            continue;
        }

        /* 3. Reap >= 1 CQE and drain ready CQEs, issuing H2D asynchronously. */
        struct io_uring_cqe *cqe = NULL;
        int wret = io_uring_wait_cqe(&eng->ring, &cqe);
        while (wret == -EINTR) {
            wret = io_uring_wait_cqe(&eng->ring, &cqe);
        }
        if (wret < 0 || !cqe) {
            ok = false;
            break;
        }

        unsigned ev_idx = next_ev;
        unsigned batch_h2d = 0;
        unsigned n_reaped = 0;
        do {
            uint64_t udata = (uint64_t)cqe->user_data;
            unsigned run = (unsigned)(udata >> 32);
            if (run == 0u) run = 1u;
            size_t bslab0 = (size_t)(udata & 0xFFFFFFFFULL);
            int32_t res = cqe->res;
            io_uring_cqe_seen(&eng->ring, cqe);
            inflight--;
            n_reaped++;

            bool len_ok = (res == (int32_t)((size_t)run * eng->slab_bytes));
            if (!len_ok) {
                ok = false;
            }
            for (unsigned r = 0; r < run; r++) {
                size_t bslab = bslab0 + (size_t)r;
                bool copied = false;
                if (ok && len_ok) {
                    size_t j = eng->slab_to_j[bslab];
                    const char *buf = bounce_slab_ptr(eng, bslab, NULL);
                    kv_slab_trailer_t tr;
                    memcpy(&tr, buf + eng->slab_bytes - sizeof(kv_slab_trailer_t), sizeof(tr));
                    bool valid = (tr.magic == TRAILER_MAGIC) &&
                                 (tr.boot_epoch == eng->boot_epoch) &&
                                 (tr.generation == job->generations[j]) &&
                                 (tr.key_hash64 == job->key_hashes[j]) &&
                                 (tr.slot_id == (uint32_t)job->slot_ids[j]) &&
                                 (tr.payload_bytes == (uint32_t)eng->payload_bytes);
                    if (valid && eng->verify_crc) {
                        /* Fail closed if CRC flag bit was cleared by corruption. */
                        if ((tr.flags & TRAILER_FLAG_CRC32) == 0u) {
                            valid = false;
                        } else {
                            uint32_t actual = compute_crc32((const uint8_t *)buf, eng->payload_bytes);
                            if (actual != tr.crc32_val) {
                                valid = false;
                            }
                        }
                    }
                    if (!valid) {
                        ok = false;
                    } else if (!stage_load_slab_h2d(eng, job, j, buf, bytes_out)) {
                        ok = false;
                    } else {
                        copied = true;
                    }
                }
                if (copied) {
                    kv_copy_inflight_t *rec = &eng->copy_ring[h2d_tail];
                    rec->bslab = bslab;
                    rec->job_idx = 0;
                    rec->event_idx = ev_idx;
                    rec->owns_event = false;
                    h2d_tail = (h2d_tail + 1u) % ring_cap;
                    h2d_count++;
                    batch_h2d++;
                } else {
                    eng->free_stack[free_top++] = bslab;
                }
            }
            if (n_reaped == 64u || inflight == 0) {
                break;
            }
            cqe = NULL;
        } while (io_uring_peek_cqe(&eng->ring, &cqe) == 0 && cqe != NULL);

        if (batch_h2d > 0) {
            size_t last_pos = (h2d_tail + ring_cap - 1u) % ring_cap;
            eng->copy_ring[last_pos].owns_event = true;
            next_ev = (next_ev + 1u) % eng->num_copy_events;
            if (cudaEventRecord(eng->copy_events[ev_idx], eng->copy_stream) != cudaSuccess) {
                ok = false;
            }
        }
    }

    if (inflight > 0) {
        eng->ring_lost = true;
    }
    /* Single final sync ensures every H2D slab is visible on GPU before done. */
    if (cudaStreamSynchronize(eng->copy_stream) != cudaSuccess) {
        ok = false;
    }
    return ok;
}

static void *worker_thread_main(void *arg) {
    kv_uring_engine_t *eng = (kv_uring_engine_t *)arg;
    cudaSetDevice(eng->device);

    int ring_ret = init_worker_ring(eng);
    pthread_mutex_lock(&eng->mu);
    eng->worker_init_err = ring_ret;
    eng->worker_init_done = true;
    pthread_cond_broadcast(&eng->done_cv);
    pthread_mutex_unlock(&eng->mu);
    if (ring_ret < 0) {
        return NULL;
    }

    for (;;) {
        pthread_mutex_lock(&eng->mu);
        while (!eng->stopping && eng->exp_head == NULL && eng->q_head == NULL) {
            pthread_cond_wait(&eng->work_cv, &eng->mu);
        }
        kv_job_t *job = NULL;
        if (eng->exp_head != NULL) {
            job = eng->exp_head;
            eng->exp_head = job->next;
            if (eng->exp_head == NULL) eng->exp_tail = NULL;
        } else if (eng->q_head != NULL) {
            job = eng->q_head;
            eng->q_head = job->next;
            if (eng->q_head == NULL) eng->q_tail = NULL;
        }
        if (job == NULL && eng->stopping) {
            pthread_mutex_unlock(&eng->mu);
            break;
        }
        if (job != NULL) {
            eng->active_job_id = job->job_id;
            eng->has_active_job = true;
        }
        pthread_mutex_unlock(&eng->mu);

        if (job == NULL) {
            continue;
        }

        uint64_t xfer_bytes = 0;
        bool ok = ensure_clean_ring(eng) &&
            (job->is_store ? execute_store_job(eng, job, &xfer_bytes)
                           : execute_load_job(eng, job, &xfer_bytes));
        uint64_t elapsed_ns = monotonic_ns() - job->start_ns;

        kv_done_t *done = job->done;
        job->done = NULL;
        done->job_id = job->job_id;
        done->success = ok;
        done->bytes = xfer_bytes;
        done->elapsed_ns = elapsed_ns;
        free_job(job);

        pthread_mutex_lock(&eng->mu);
        eng->has_active_job = false;
        if (eng->done_tail) {
            eng->done_tail->next = done;
        } else {
            eng->done_head = done;
        }
        eng->done_tail = done;
        if (eng->inflight_jobs > 0) {
            eng->inflight_jobs--;
        }
        pthread_cond_broadcast(&eng->done_cv);
        pthread_mutex_unlock(&eng->mu);
    }

    teardown_worker_ring(eng);
    return NULL;
}

static void engine_close(kv_uring_engine_t *eng) {
    if (!eng || eng->closed) return;
    if (eng->sync_init) {
        pthread_mutex_lock(&eng->mu);
        eng->closed = true;
        eng->stopping = true;
        pthread_cond_broadcast(&eng->work_cv);
        pthread_cond_broadcast(&eng->done_cv);
        pthread_mutex_unlock(&eng->mu);
    } else {
        eng->closed = true;
        eng->stopping = true;
    }
    if (eng->thread_started) {
        pthread_join(eng->thread, NULL);
        eng->thread_started = false;
    }
    teardown_worker_ring(eng);

    if (eng->copy_events != NULL) {
        cudaSetDevice(eng->device);
        for (unsigned i = 0; i < eng->num_copy_events; i++) {
            if (eng->copy_events[i] != NULL) {
                cudaEventDestroy(eng->copy_events[i]);
            }
        }
        free(eng->copy_events);
        eng->copy_events = NULL;
        eng->num_copy_events = 0;
    }
    if (eng->copy_stream != NULL) {
        cudaSetDevice(eng->device);
        cudaStreamSynchronize(eng->copy_stream);
        cudaStreamDestroy(eng->copy_stream);
        eng->copy_stream = NULL;
    }
    if (eng->bounce_mem != NULL) {
        cudaFreeHost(eng->bounce_mem);
        eng->bounce_mem = NULL;
    }
    free(eng->iovecs);
    eng->iovecs = NULL;
    free(eng->free_stack);
    eng->free_stack = NULL;
    free(eng->slab_to_j);
    eng->slab_to_j = NULL;
    free(eng->copy_ring);
    eng->copy_ring = NULL;
    if (eng->fd >= 0) {
        close(eng->fd);
        eng->fd = -1;
    }
    kv_job_t *jq = eng->exp_head;
    while (jq) {
        kv_job_t *next = jq->next;
        free_job(jq);
        jq = next;
    }
    eng->exp_head = eng->exp_tail = NULL;
    jq = eng->q_head;
    while (jq) {
        kv_job_t *next = jq->next;
        free_job(jq);
        jq = next;
    }
    eng->q_head = eng->q_tail = NULL;

    kv_done_t *d = eng->done_head;
    while (d) {
        kv_done_t *next = d->next;
        free(d);
        d = next;
    }
    eng->done_head = eng->done_tail = NULL;
}

static void engine_destroy(kv_uring_engine_t *eng) {
    if (!eng) return;
    engine_close(eng);
    if (eng->sync_init) {
        pthread_cond_destroy(&eng->work_cv);
        pthread_cond_destroy(&eng->done_cv);
        pthread_mutex_destroy(&eng->mu);
        eng->sync_init = false;
    }
    free(eng);
}

static void capsule_destructor(PyObject *cap) {
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (eng) {
        engine_destroy(eng);
    }
}

static PyObject *py_create(PyObject *self, PyObject *args) {
    (void)self;
    const char *ring_path = NULL;
    unsigned long long num_slots = 0, payload_bytes = 0, slab_bytes = 0, boot_epoch = 0;
    int device = 0;
    unsigned bounce_slots = 32, read_qd = 64, write_qd = 4;
    unsigned long long bounce_slot_bytes = 1048576ULL;
    int verify_crc = 1;

    if (!PyArg_ParseTuple(
            args,
            "sKKKKiIKIIp",
            &ring_path,
            &num_slots,
            &payload_bytes,
            &slab_bytes,
            &boot_epoch,
            &device,
            &bounce_slots,
            &bounce_slot_bytes,
            &read_qd,
            &write_qd,
            &verify_crc
        )) {
        return NULL;
    }
    if (slab_bytes % PAGE_ALIGN != 0 ||
        slab_bytes < payload_bytes + sizeof(kv_slab_trailer_t) ||
        bounce_slot_bytes < slab_bytes ||
        bounce_slot_bytes % PAGE_ALIGN != 0 ||
        bounce_slots == 0 ||
        num_slots == 0) {
        PyErr_SetString(PyExc_ValueError, "invalid slab or bounce ring geometry");
        return NULL;
    }

    kv_uring_engine_t *eng = calloc(1, sizeof(*eng));
    if (!eng) return PyErr_NoMemory();
    eng->fd = -1;
    eng->device = device;
    eng->num_slots = (size_t)num_slots;
    eng->payload_bytes = (size_t)payload_bytes;
    eng->slab_bytes = (size_t)slab_bytes;
    eng->boot_epoch = (uint64_t)boot_epoch;
    eng->bounce_slots = bounce_slots;
    eng->bounce_slot_bytes = (size_t)bounce_slot_bytes;
    eng->slabs_per_bounce = (unsigned)(bounce_slot_bytes / slab_bytes);
    eng->total_slabs = (size_t)eng->bounce_slots * (size_t)eng->slabs_per_bounce;
    eng->read_qd = read_qd > 0 ? read_qd : 1u;
    eng->write_qd = write_qd > 0 ? write_qd : 1u;
    eng->verify_crc = verify_crc != 0;

    pthread_mutex_init(&eng->mu, NULL);
    pthread_cond_init(&eng->work_cv, NULL);
    pthread_cond_init(&eng->done_cv, NULL);
    eng->sync_init = true;

    eng->fd = open(ring_path, O_RDWR | O_CREAT | O_DIRECT, 0600);
    if (eng->fd >= 0) {
        eng->o_direct = true;
    } else if (errno == EINVAL) {
        eng->fd = open(ring_path, O_RDWR | O_CREAT, 0600);
        eng->o_direct = false;
    }
    if (eng->fd < 0) {
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, ring_path);
        engine_destroy(eng);
        return NULL;
    }

    off_t total_size = (off_t)((uint64_t)eng->num_slots * (uint64_t)eng->slab_bytes);
    if (posix_fallocate(eng->fd, 0, total_size) != 0) {
        if (ftruncate(eng->fd, total_size) != 0) {
            PyErr_SetFromErrnoWithFilename(PyExc_OSError, ring_path);
            engine_destroy(eng);
            return NULL;
        }
    }

    size_t bounce_total = (size_t)eng->bounce_slots * eng->bounce_slot_bytes;
    if (cudaSetDevice(eng->device) != cudaSuccess) {
        PyErr_SetString(PyExc_RuntimeError, "cudaSetDevice failed");
        engine_destroy(eng);
        return NULL;
    }
    /* The GPU copies every block through this memory, so CUDA allocates it. On a kernel
     * with 64 KiB pages the GPU does not read other memory of the process reliably. The
     * checksum of a slab would not tell: the CPU computes it here, after a save's copy and
     * before a load's. */
    if (cudaHostAlloc((void **)&eng->bounce_mem, bounce_total, cudaHostAllocDefault) != cudaSuccess) {
        eng->bounce_mem = NULL;
        PyErr_SetString(PyExc_RuntimeError, "cudaHostAlloc of the KV offload's staging memory failed");
        engine_destroy(eng);
        return NULL;
    }
    if (((uintptr_t)eng->bounce_mem % PAGE_ALIGN) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "the KV offload's staging memory is not aligned for O_DIRECT");
        engine_destroy(eng);
        return NULL;
    }
    memset(eng->bounce_mem, 0, bounce_total);
    if (cudaStreamCreateWithFlags(&eng->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        PyErr_SetString(PyExc_RuntimeError, "cudaStreamCreateWithFlags failed");
        engine_destroy(eng);
        return NULL;
    }

    eng->iovecs = calloc(eng->bounce_slots, sizeof(struct iovec));
    eng->free_stack = malloc(eng->total_slabs * sizeof(size_t));
    eng->slab_to_j = malloc(eng->total_slabs * sizeof(size_t));
    eng->copy_ring = calloc(eng->total_slabs, sizeof(kv_copy_inflight_t));
    eng->num_copy_events = (unsigned)eng->total_slabs;
    if (eng->num_copy_events < 1u) eng->num_copy_events = 1u;
    eng->copy_events = calloc(eng->num_copy_events, sizeof(cudaEvent_t));
    if (!eng->iovecs || !eng->free_stack || !eng->slab_to_j ||
        !eng->copy_ring || !eng->copy_events) {
        PyErr_NoMemory();
        engine_destroy(eng);
        return NULL;
    }
    for (unsigned i = 0; i < eng->num_copy_events; i++) {
        if (cudaEventCreateWithFlags(&eng->copy_events[i], cudaEventDisableTiming) != cudaSuccess) {
            PyErr_SetString(PyExc_RuntimeError, "cudaEventCreateWithFlags failed");
            engine_destroy(eng);
            return NULL;
        }
    }

    if (pthread_create(&eng->thread, NULL, worker_thread_main, eng) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "failed to start kv_uring worker thread");
        engine_destroy(eng);
        return NULL;
    }
    eng->thread_started = true;

    /* Wait for worker thread to initialize its single-issuer io_uring ring. */
    pthread_mutex_lock(&eng->mu);
    while (!eng->worker_init_done) {
        pthread_cond_wait(&eng->done_cv, &eng->mu);
    }
    int init_err = eng->worker_init_err;
    pthread_mutex_unlock(&eng->mu);
    if (init_err < 0) {
        PyErr_Format(PyExc_OSError, "%s", eng->worker_init_msg);
        engine_destroy(eng);
        return NULL;
    }

    return PyCapsule_New(eng, ENGINE_CAPSULE, capsule_destructor);
}

static PyObject *py_submit_job(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    long long job_id = 0;
    int is_store = 0;
    Py_buffer ptrs_buf, sizes_buf, slots_buf, gens_buf, hashes_buf;
    int expedited = 0;
    unsigned long long cuda_stream_handle = 0;
    int seg_mode = KV_SEG_MODE_FULL;
    unsigned long long seg0_off = 0, seg0_len = 0, seg1_off = 0, seg1_len = 0;

    if (!PyArg_ParseTuple(
            args,
            "OLpy*y*y*y*y*pK|iKKKK",
            &cap,
            &job_id,
            &is_store,
            &ptrs_buf,
            &sizes_buf,
            &slots_buf,
            &gens_buf,
            &hashes_buf,
            &expedited,
            &cuda_stream_handle,
            &seg_mode,
            &seg0_off,
            &seg0_len,
            &seg1_off,
            &seg1_len
        )) {
        return NULL;
    }

    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) {
        PyBuffer_Release(&ptrs_buf);
        PyBuffer_Release(&sizes_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&gens_buf);
        PyBuffer_Release(&hashes_buf);
        return NULL;
    }

    if (ptrs_buf.len < 0 || ((size_t)ptrs_buf.len % sizeof(uint64_t)) != 0u) {
        PyBuffer_Release(&ptrs_buf);
        PyBuffer_Release(&sizes_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&gens_buf);
        PyBuffer_Release(&hashes_buf);
        PyErr_SetString(PyExc_ValueError, "ptrs buffer length must be a multiple of 8");
        return NULL;
    }
    size_t count = (size_t)ptrs_buf.len / sizeof(uint64_t);
    if ((size_t)sizes_buf.len != count * sizeof(uint64_t) ||
        (size_t)slots_buf.len != count * sizeof(int32_t) ||
        (size_t)gens_buf.len != count * sizeof(uint64_t) ||
        (size_t)hashes_buf.len != count * sizeof(uint64_t)) {
        PyBuffer_Release(&ptrs_buf);
        PyBuffer_Release(&sizes_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&gens_buf);
        PyBuffer_Release(&hashes_buf);
        PyErr_SetString(PyExc_ValueError, "mismatched buffer lengths in submit_job");
        return NULL;
    }

    bool seg_valid = false;
    if (seg_mode == KV_SEG_MODE_FULL) {
        seg_valid = (seg0_off == 0ULL && seg0_len == 0ULL &&
                     seg1_off == 0ULL && seg1_len == 0ULL);
    } else if (seg_mode == KV_SEG_MODE_PACKED_2SEG) {
        seg_valid = (seg0_len <= eng->payload_bytes &&
                     seg1_len == eng->payload_bytes - (size_t)seg0_len);
    } else if (seg_mode == KV_SEG_MODE_SCATTER_2SEG) {
        seg_valid = (is_store == 0 &&
                     (seg0_len > 0ULL || seg1_len > 0ULL) &&
                     seg0_off <= eng->payload_bytes &&
                     seg0_len <= eng->payload_bytes - (size_t)seg0_off &&
                     seg1_off <= eng->payload_bytes &&
                     seg1_len <= eng->payload_bytes - (size_t)seg1_off);
    }
    if (!seg_valid) {
        PyBuffer_Release(&ptrs_buf);
        PyBuffer_Release(&sizes_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&gens_buf);
        PyBuffer_Release(&hashes_buf);
        PyErr_SetString(PyExc_ValueError, "invalid segment mode or sub-range bounds in submit_job");
        return NULL;
    }

    kv_job_t *job = calloc(1, sizeof(*job));
    if (job) job->done = calloc(1, sizeof(*job->done));
    if (!job || !job->done) {
        free_job(job);
        PyBuffer_Release(&ptrs_buf);
        PyBuffer_Release(&sizes_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&gens_buf);
        PyBuffer_Release(&hashes_buf);
        return PyErr_NoMemory();
    }
    job->job_id = (int64_t)job_id;
    job->is_store = is_store != 0;
    job->expedited = expedited != 0;
    job->count = count;
    job->seg_mode = seg_mode;
    job->seg0_off = (size_t)seg0_off;
    job->seg0_len = (size_t)seg0_len;
    job->seg1_off = (size_t)seg1_off;
    job->seg1_len = (size_t)seg1_len;
    job->start_ns = monotonic_ns();

    if (count > 0) {
        job->ptrs = malloc(count * sizeof(uint64_t));
        job->sizes = malloc(count * sizeof(uint64_t));
        job->slot_ids = malloc(count * sizeof(int32_t));
        job->generations = malloc(count * sizeof(uint64_t));
        job->key_hashes = malloc(count * sizeof(uint64_t));
        if (!job->ptrs || !job->sizes || !job->slot_ids || !job->generations || !job->key_hashes) {
            free_job(job);
            PyBuffer_Release(&ptrs_buf);
            PyBuffer_Release(&sizes_buf);
            PyBuffer_Release(&slots_buf);
            PyBuffer_Release(&gens_buf);
            PyBuffer_Release(&hashes_buf);
            return PyErr_NoMemory();
        }
        memcpy(job->ptrs, ptrs_buf.buf, count * sizeof(uint64_t));
        memcpy(job->sizes, sizes_buf.buf, count * sizeof(uint64_t));
        memcpy(job->slot_ids, slots_buf.buf, count * sizeof(int32_t));
        memcpy(job->generations, gens_buf.buf, count * sizeof(uint64_t));
        memcpy(job->key_hashes, hashes_buf.buf, count * sizeof(uint64_t));

        if (cuda_stream_handle != 0ULL) {
            cudaSetDevice(eng->device);
            cudaStream_t caller_stream = (cudaStream_t)(uintptr_t)cuda_stream_handle;
            if (cudaEventCreateWithFlags(&job->ready_event, cudaEventDisableTiming) != cudaSuccess) {
                free_job(job);
                PyBuffer_Release(&ptrs_buf);
                PyBuffer_Release(&sizes_buf);
                PyBuffer_Release(&slots_buf);
                PyBuffer_Release(&gens_buf);
                PyBuffer_Release(&hashes_buf);
                PyErr_SetString(PyExc_RuntimeError, "cudaEventCreateWithFlags failed in submit_job");
                return NULL;
            }
            if (cudaEventRecord(job->ready_event, caller_stream) != cudaSuccess) {
                cudaEventDestroy(job->ready_event);
                free_job(job);
                PyBuffer_Release(&ptrs_buf);
                PyBuffer_Release(&sizes_buf);
                PyBuffer_Release(&slots_buf);
                PyBuffer_Release(&gens_buf);
                PyBuffer_Release(&hashes_buf);
                PyErr_SetString(PyExc_RuntimeError, "cudaEventRecord failed in submit_job");
                return NULL;
            }
            job->has_ready_event = true;
        }
    }

    PyBuffer_Release(&ptrs_buf);
    PyBuffer_Release(&sizes_buf);
    PyBuffer_Release(&slots_buf);
    PyBuffer_Release(&gens_buf);
    PyBuffer_Release(&hashes_buf);

    pthread_mutex_lock(&eng->mu);
    if (eng->closed || eng->stopping) {
        pthread_mutex_unlock(&eng->mu);
        free_job(job);
        PyErr_SetString(PyExc_RuntimeError, "kv_uring engine is closed");
        return NULL;
    }
    if (job->expedited) {
        if (eng->exp_tail) eng->exp_tail->next = job;
        else eng->exp_head = job;
        eng->exp_tail = job;
    } else {
        if (eng->q_tail) eng->q_tail->next = job;
        else eng->q_head = job;
        eng->q_tail = job;
    }
    eng->inflight_jobs++;
    pthread_cond_signal(&eng->work_cv);
    pthread_mutex_unlock(&eng->mu);

    Py_RETURN_TRUE;
}

static PyObject *py_poll_finished(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;

    pthread_mutex_lock(&eng->mu);
    kv_done_t *list = eng->done_head;
    eng->done_head = eng->done_tail = NULL;
    pthread_mutex_unlock(&eng->mu);

    PyObject *out = PyList_New(0);
    if (!out) {
        while (list) {
            kv_done_t *n = list->next;
            free(list);
            list = n;
        }
        return NULL;
    }
    while (list) {
        kv_done_t *n = list->next;
        PyObject *tup = Py_BuildValue(
            "(LOKK)",
            (long long)list->job_id,
            list->success ? Py_True : Py_False,
            (unsigned long long)list->bytes,
            (unsigned long long)list->elapsed_ns
        );
        free(list);
        list = n;
        if (!tup || PyList_Append(out, tup) < 0) {
            Py_XDECREF(tup);
            Py_DECREF(out);
            while (list) {
                kv_done_t *m = list->next;
                free(list);
                list = m;
            }
            return NULL;
        }
        Py_DECREF(tup);
    }
    return out;
}

static bool job_id_is_pending(const kv_uring_engine_t *eng, int64_t jid) {
    if (eng->has_active_job && eng->active_job_id == jid) {
        return true;
    }
    for (const kv_job_t *j = eng->exp_head; j != NULL; j = j->next) {
        if (j->job_id == jid) return true;
    }
    for (const kv_job_t *j = eng->q_head; j != NULL; j = j->next) {
        if (j->job_id == jid) return true;
    }
    return false;
}

static PyObject *py_wait_jobs(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    PyObject *seq = NULL;
    if (!PyArg_ParseTuple(args, "OO", &cap, &seq)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;

    PyObject *fast = PySequence_Fast(seq, "job_ids must be a sequence");
    if (!fast) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    int64_t *targets = n > 0 ? malloc((size_t)n * sizeof(int64_t)) : NULL;
    if (n > 0 && !targets) {
        Py_DECREF(fast);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        targets[i] = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
        if (PyErr_Occurred()) {
            free(targets);
            Py_DECREF(fast);
            return NULL;
        }
    }
    Py_DECREF(fast);

    Py_BEGIN_ALLOW_THREADS
    __atomic_add_fetch(&eng->waiting_callers, 1u, __ATOMIC_ACQ_REL);
    pthread_mutex_lock(&eng->mu);
    for (;;) {
        bool any_pending = false;
        for (Py_ssize_t i = 0; i < n; i++) {
            if (job_id_is_pending(eng, targets[i])) {
                any_pending = true;
                break;
            }
        }
        if (!any_pending || eng->closed) {
            break;
        }
        pthread_cond_wait(&eng->done_cv, &eng->mu);
    }
    pthread_mutex_unlock(&eng->mu);
    __atomic_sub_fetch(&eng->waiting_callers, 1u, __ATOMIC_ACQ_REL);
    Py_END_ALLOW_THREADS

    free(targets);
    Py_RETURN_NONE;
}

static PyObject *py_set_expert_demand_flag(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned long long flag_ptr = 0ULL;
    if (!PyArg_ParseTuple(args, "OK", &cap, &flag_ptr)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;
    const volatile uint32_t *ptr =
        (flag_ptr != 0ULL) ? (const volatile uint32_t *)(uintptr_t)flag_ptr : NULL;
    __atomic_store_n(&eng->expert_demand_flag, ptr, __ATOMIC_RELEASE);
    Py_RETURN_NONE;
}

static PyObject *py_set_engram_demand_flag(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned long long flag_ptr = 0ULL;
    if (!PyArg_ParseTuple(args, "OK", &cap, &flag_ptr)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;
    const volatile uint32_t *ptr =
        (flag_ptr != 0ULL) ? (const volatile uint32_t *)(uintptr_t)flag_ptr : NULL;
    __atomic_store_n(&eng->engram_demand_flag, ptr, __ATOMIC_RELEASE);
    Py_RETURN_NONE;
}

static PyObject *py_set_engram_active_flag(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    unsigned long long flag_ptr = 0ULL;
    if (!PyArg_ParseTuple(args, "OK", &cap, &flag_ptr)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;
    const volatile uint32_t *ptr =
        (flag_ptr != 0ULL) ? (const volatile uint32_t *)(uintptr_t)flag_ptr : NULL;
    __atomic_store_n(&eng->engram_active_flag, ptr, __ATOMIC_RELEASE);
    Py_RETURN_NONE;
}

static PyObject *py_set_cotenant_flags(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    int expert_active = 0, engram_active = 0;
    if (!PyArg_ParseTuple(args, "Opp", &cap, &expert_active, &engram_active)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;
    uint32_t mask = (expert_active ? 1u : 0u) | (engram_active ? 2u : 0u);
    __atomic_store_n(&eng->cotenant_active_mask, mask, __ATOMIC_RELEASE);
    Py_RETURN_NONE;
}

static PyObject *py_close(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap = NULL;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    kv_uring_engine_t *eng =
        (kv_uring_engine_t *)PyCapsule_GetPointer(cap, ENGINE_CAPSULE);
    if (!eng) return NULL;
    Py_BEGIN_ALLOW_THREADS
    engine_close(eng);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject *py_crc32_mode(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    pthread_once(&crc32_once, init_crc32_support);
    const char *name =
        crc32_impl_mode == 2 ? "arm64_pmull"
        : (crc32_impl_mode == 1 ? "arm64_crc32" : "sw_table");
    return PyUnicode_FromString(name);
}

static PyMethodDef module_methods[] = {
    {"create", py_create, METH_VARARGS, "Create an io_uring NVMe KV engine."},
    {"submit_job", py_submit_job, METH_VARARGS, "Submit an async load or store job."},
    {"poll_finished", py_poll_finished, METH_VARARGS, "Drain completed job tuples."},
    {"wait_jobs", py_wait_jobs, METH_VARARGS, "Wait until specified job IDs complete."},
    {"set_expert_demand_flag", py_set_expert_demand_flag, METH_VARARGS, "Bind atomic expert_slots demand-I/O flag address for write SQE pacing."},
    {"set_engram_demand_flag", py_set_engram_demand_flag, METH_VARARGS, "Bind atomic engram_rows demand-I/O flag address for write SQE pacing."},
    {"set_engram_active_flag", py_set_engram_active_flag, METH_VARARGS, "Bind atomic engram_rows active-reader count address for write_qd capping."},
    {"set_cotenant_flags", py_set_cotenant_flags, METH_VARARGS, "Explicitly mark expert_slots / Disk Engram co-tenancy for write_qd capping."},
    {"close", py_close, METH_VARARGS, "Close the engine and release resources."},
    {"crc32_mode", py_crc32_mode, METH_NOARGS, "Return active CRC32 backend name."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_kv_uring_engine",
    "Gen5 NVMe O_DIRECT io_uring KV cache transfer engine",
    -1,
    module_methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__kv_uring_engine(void) {
    PyObject *m = PyModule_Create(&module_def);
    if (!m) return NULL;
    if (PyModule_AddIntConstant(m, "ABI_VERSION", ABI_VERSION) < 0 ||
        PyModule_AddIntConstant(m, "SEG_MODE_FULL", KV_SEG_MODE_FULL) < 0 ||
        PyModule_AddIntConstant(m, "SEG_MODE_PACKED_2SEG", KV_SEG_MODE_PACKED_2SEG) < 0 ||
        PyModule_AddIntConstant(m, "SEG_MODE_SCATTER_2SEG", KV_SEG_MODE_SCATTER_2SEG) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
