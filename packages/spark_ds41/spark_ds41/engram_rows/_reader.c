/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the b12x project
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Disk readers for DeepSeek-V4.1's Engram tables on one rank.
 *
 * One worker thread serves every reader's steps in the order the model submits
 * them: per step, the first Engram layer's table, then the second's, so the rows
 * the forward needs first are read first and the two tables never compete for the
 * disk. A step's lookups split by when their row IDs exist. Those the host already
 * hashed (prompt tokens: the runner prepares a step before the GPU runs it) come
 * with the step as its early IDs, and the worker reads them as soon as the GPU has
 * finished gathering the reader's previous step (the GPU writes that step's
 * sequence number into the control block after its gather), so they are read while
 * the previous step computes. The rest (tokens the GPU samples) are known when the
 * GPU has written the step's sequence number into the control block (the stream
 * writes it after copying the row IDs to the host); the worker then reads those,
 * and publishes the step by writing its sequence number into the control block. A
 * step with no early IDs is read entirely the second way; one whose IDs are all
 * early does not wait for the GPU's. The worker never takes the GIL and never calls CUDA, so nothing
 * another thread does in Python or in the CUDA driver can hold back the rows. A
 * failed step is recorded and not published, and the control block says so: the
 * GPU's wait then stops it at once with a named record instead of letting it read
 * stale rows.
 *
 * Request planning (_row_plan.h) and io_uring execution: rows are sorted,
 * deduplicated and coalesced into 4 KiB-aligned O_DIRECT reads into
 * registered staging buffers, then scattered to their lookup slots. A short read
 * continues into the rest of its buffer; only the end of the file fails it.
 */
#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char message[512];
} failure_t;

static void system_error(failure_t *failure, const char *operation) {
    snprintf(failure->message, sizeof(failure->message), "%s: %s", operation, strerror(errno));
}

#include "_row_plan.h"

#define READER_CAPSULE "vllm.engram_rows.reader"
#define ABI_VERSION 10

/* Control block: 32-bit words in mapped host memory, one 64-byte line per writer. */
#define CTRL_IDS_SEQ 0      /* the GPU stream: the step whose row IDs are on the host */
#define CTRL_CONSUMED_SEQ 1 /* the GPU: the step whose rows it has gathered */
#define CTRL_ROWS_SEQ 16    /* the worker: the step whose rows are in the buffers */
#define CTRL_TIMEOUT_US 32  /* the host: how long the GPU waits for a step's rows */
#define CTRL_WAITED_US 33   /* the GPU: how long a timed-out wait waited */
#define CTRL_FAILED_SEQ 34  /* the GPU: the step a timed-out wait was for */
#define CTRL_SEEN_SEQ 35    /* the GPU: CTRL_ROWS_SEQ observed at timeout */
#define CTRL_PHASE 48       /* the worker: PHASE_* */
#define CTRL_PHASE_SEQ 49   /* the worker: the step it is on */
#define CTRL_WORDS 64

enum { PHASE_IDLE = 0, PHASE_WAITING_IDS = 1, PHASE_READING = 2, PHASE_FAILED = 3, PHASE_WAITING_CONSUMED = 4 };

/* An early ID the host does not know: the GPU's ID for that lookup is read later. */
#define UNKNOWN_ID INT64_MIN

#define QUEUE 64u /* steps queued across all readers */

typedef struct {
    char *buffer;
    size_t job;
    unsigned done; /* bytes of the job read so far: a short read continues */
} slot_t;

typedef struct {
    uint32_t sequence;
    uint32_t count;
    int64_t *early;   /* the host's IDs (UNKNOWN_ID where only the GPU knows), or NULL */
    bool has_unknown; /* some lookup needs the GPU's ID */
    bool is_prefetch; /* warm the user-space row cache without publishing a GPU step */
    bool is_trim;     /* give the memory that only large steps use back */
    bool has_is_prefill; /* caller explicitly specified decode vs prefill */
    bool is_prefill;     /* explicit prefill flag when has_is_prefill is true */
} step_t;

typedef struct {
    ple_plan_t plan;
    bool poisoned;
    bool prefetch_yielded;
    unsigned slots_count;
    slot_t *slots;
    char *buffers; /* the shared ones, or own_buffers */
    char *own_buffers;
    struct io_uring ring;
    bool ring_ready;
    bool files_registered;
    int *registered_fds;
    struct iovec *iovecs;
    unsigned *free_slots;
    /* Mapped host buffers, owned by the Python wrapper for the reader's lifetime. */
    const char *ids;
    char *weights, *scales;
    char *early_weights, *early_scales; /* rows ahead of their step: see take_early */
    char *small_early_weights, *small_early_scales;
    size_t small_early_rows;
    int64_t *prefetched_early;
    uint32_t prefetched_count;
    char *prefetched_weights, *prefetched_scales; /* where the prefetched rows lie */
    char *active_weights, *active_scales;
    uint32_t *control;
    int64_t *late; /* the GPU's IDs of a step's lookups the host did not know, -1 elsewhere */
    bool check_early; /* debug: an early ID must equal the GPU's */
    /* Serving: started (sources fixed) and closing are set once; pending (steps
     * queued or being read) is guarded by the queue's mutex, the rest by mutex. */
    bool started, closing, counted_active;
    unsigned pending;
    uint32_t timeout_pause_depth; /* atomic: > 0 suspends wait_for_gpu's timeout clock */
    pthread_mutex_t mutex;
    uint64_t ids_timeout_ns, delay_ns;
    failure_t failure; /* the first failure; no step is read after it */
    uint64_t steps_done, lookups_done, early_lookups, fadvise_bytes;
    uint64_t early_prefetched_steps, prefetch_steps, prefetch_failures;
    uint64_t total_read_calls, total_unique_blocks, total_read_bytes;
    double ids_wait_seconds, read_seconds, consumed_wait_seconds, early_read_seconds;
} reader_t;

static uint64_t now_ns(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

static bool reached(uint32_t value, uint32_t target) { return (int32_t)(value - target) >= 0; }

static void control_store(reader_t *reader, int word, uint32_t value) {
    __atomic_store_n(&reader->control[word], value, __ATOMIC_RELAXED);
}

/* Urgent foreground steps queued across all readers: background prefetches yield to them. */
static volatile uint32_t g_urgent_steps = 0u;

static inline bool foreground_waiting(void) {
    return __atomic_load_n(&g_urgent_steps, __ATOMIC_ACQUIRE) > 0u;
}

static inline bool prefetch_should_yield(const reader_t *reader) {
    return reader->plan.is_prefetch && foreground_waiting();
}

static void ple_error(reader_t *reader, const char *operation, int error) {
    if (!reader->plan.failure.message[0])
        snprintf(reader->plan.failure.message, sizeof(reader->plan.failure.message), "%s: %s",
                 operation, strerror(error));
}

/* Copy a completed job's fragments from its slot buffer to their lookup slots. */
static void ple_scatter(reader_t *reader, size_t index, const char *buffer) {
    ple_job_t *job = &reader->plan.jobs[index];
    char *dst_weights = reader->active_weights;
    char *dst_scales = reader->active_scales;
    if (!reader->plan.packed) {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &reader->plan.fragments[i];
            char *dst = (fragment->scale
                             ? dst_scales + (size_t)fragment->lookup * 8u
                             : dst_weights + (size_t)fragment->lookup * 256u) +
                        fragment->in_row;
            memcpy(dst, buffer + (fragment->offset - job->offset), fragment->length);
        }
    } else {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &reader->plan.fragments[i];
            ple_scatter_packed_fragment(fragment, buffer + (fragment->offset - job->offset),
                                        dst_weights, dst_scales);
        }
    }
    job->saved_buffer = buffer;
}

/* Queue a read of the rest of the slot's job into the rest of its buffer. */
static bool ple_prepare(reader_t *reader, unsigned slot) {
    struct io_uring_sqe *sqe = io_uring_get_sqe(&reader->ring);
    if (!sqe) {
        ple_error(reader, "io_uring SQ capacity", ENOSPC);
        reader->poisoned = true;
        return false;
    }
    slot_t *s = &reader->slots[slot];
    ple_job_t *job = &reader->plan.jobs[s->job];
    io_uring_prep_read_fixed(sqe, (int)job->file, s->buffer + s->done, job->length - s->done,
                             job->offset + s->done, (int)slot);
    sqe->flags |= IOSQE_FIXED_FILE;
    io_uring_sqe_set_data64(sqe, slot);
    return true;
}

/* Submit every prepared SQE. A short positive submit accounts for exactly that many
 * SQEs; retry only the rest. A failed submit may leave prepared SQEs, so stop
 * issuing, drain every submitted CQE, and retire the ring without submitting them. */
static void ple_flush(reader_t *reader, unsigned prepared, unsigned *outstanding) {
    while (prepared) {
        reader->plan.submit_calls++;
        int result = io_uring_submit(&reader->ring);
        if (result == -EINTR) continue;
        if (result <= 0) {
            ple_error(reader, "io_uring submit", result < 0 ? -result : EIO);
            reader->poisoned = true;
            return;
        }
        *outstanding += (unsigned)result;
        prepared -= (unsigned)result;
    }
}

/* Account one completion of the slot's job. Returns whether the slot is free again;
 * a partial read (or EAGAIN/EINTR) queues the rest and *continued counts it. */
static bool ple_complete(reader_t *reader, unsigned slot, int status, unsigned *continued) {
    slot_t *s = &reader->slots[slot];
    ple_job_t *job = &reader->plan.jobs[s->job];
    reader->plan.read_calls++;
    if (status == -EAGAIN || status == -EINTR) {
        if (ple_prepare(reader, slot)) {
            (*continued)++;
            return false;
        }
        return true;
    }
    if (status < 0) {
        ple_error(reader, "io_uring READ_FIXED", -status);
        return true;
    }
    reader->plan.read_bytes += (unsigned)status;
    s->done += (unsigned)status;
    if (s->done >= job->expected) {
        ple_scatter(reader, s->job, s->buffer);
        return true;
    }
    if (status == 0) {
        if (!reader->plan.failure.message[0])
            snprintf(reader->plan.failure.message, sizeof(reader->plan.failure.message),
                     "short Engram row read at offset %lld: the file ended %u bytes early; the "
                     "checkpoint changed or was truncated",
                     (long long)job->offset, job->expected - s->done);
        return true;
    }
    if (ple_prepare(reader, slot)) {
        (*continued)++;
        return false;
    }
    return true;
}

/* Assign the next jobs to free slots and queue their reads; returns how many. */
static unsigned ple_prepare_wave(reader_t *reader, unsigned free_count, size_t *next) {
    size_t remaining = reader->plan.job_count - *next;
    unsigned count = remaining < free_count ? (unsigned)remaining : free_count;
    unsigned prepared = 0;
    bool stash = *next > 0 && reader->plan.miss_count > 0 && !reader->plan.miss_src_weights;
    for (unsigned i = 0; i < count; i++) {
        unsigned slot = reader->free_slots[i];
        if (stash) ple_stash_job(&reader->plan, reader->slots[slot].job);
        reader->slots[slot].job = (*next)++;
        reader->slots[slot].done = 0;
        if (!ple_prepare(reader, slot)) break;
        prepared++;
    }
    return prepared;
}

/* Batched single-ring execution on the reader's primary ring (used for decode
 * and small steps < PLE_PAR_MIN_JOBS, or as fallback if helper rings fail). */
static void ple_uring_run_single(reader_t *reader) {
    unsigned outstanding = 0;
    size_t next = 0;
    const unsigned batch_wait = reader->plan.job_count >= 64 ? 32u : 1u;
    for (unsigned i = 0; i < reader->slots_count; i++) reader->free_slots[i] = i;
    unsigned prepared = ple_prepare_wave(reader, reader->slots_count, &next);
    while (outstanding + prepared > 0) {
        if (reader->poisoned || reader->plan.failure.message[0]) {
            /* Start no further job after an error, but leave the ring empty: a read left in
             * its queue would complete in the middle of a later step's. */
            if (prepared && !reader->poisoned) ple_flush(reader, prepared, &outstanding);
            prepared = 0;
            if (!outstanding) break;
            struct io_uring_cqe *cqe = NULL;
            int r = io_uring_wait_cqe(&reader->ring, &cqe);
            if (r < 0) {
                if (r != -EINTR && r != -EAGAIN) {
                    ple_error(reader, "io_uring completion wait", -r);
                    reader->poisoned = true;
                }
                continue;
            }
        } else {
            unsigned inflight = outstanding + prepared;
            unsigned wait_n = batch_wait < inflight ? batch_wait : inflight;
            if (wait_n < 1u) wait_n = 1u;
            if (prepared > 0 || wait_n > 1u) {
                reader->plan.submit_calls++;
                int r = io_uring_submit_and_wait(&reader->ring, wait_n);
                if (r < 0) {
                    if (r == -EINTR || r == -EAGAIN) continue;
                    ple_error(reader, "io_uring submit", -r);
                    reader->poisoned = true;
                    prepared = 0;
                    continue;
                }
                outstanding += (unsigned)r;
                if ((unsigned)r <= prepared) prepared -= (unsigned)r;
                else prepared = 0;
                /* If short submit left SQEs pending, flush them before waiting again. */
                if (prepared > 0) {
                    ple_flush(reader, prepared, &outstanding);
                    prepared = 0;
                }
            } else {
                struct io_uring_cqe *cqe = NULL;
                int r = io_uring_wait_cqe(&reader->ring, &cqe);
                if (r < 0) {
                    if (r != -EINTR && r != -EAGAIN) {
                        ple_error(reader, "io_uring completion wait", -r);
                        reader->poisoned = true;
                    }
                    continue;
                }
            }
        }
        unsigned seen = 0, free_count = 0, continued = 0, head;
        struct io_uring_cqe *cqe = NULL;
        io_uring_for_each_cqe(&reader->ring, head, cqe) {
            unsigned slot = (unsigned)io_uring_cqe_get_data64(cqe);
            int status = cqe->res;
            seen++;
            if (outstanding) outstanding--;
            if (ple_complete(reader, slot, status, &continued))
                reader->free_slots[free_count++] = slot;
            if (!outstanding) break;
        }
        io_uring_cq_advance(&reader->ring, seen);
        prepared += continued;
        if (!reader->plan.failure.message[0] && !reader->poisoned &&
            next < reader->plan.job_count) {
            if (prefetch_should_yield(reader)) {
                __atomic_store_n(&reader->prefetch_yielded, true, __ATOMIC_RELAXED);
                next = reader->plan.job_count;
            } else {
                prepared += ple_prepare_wave(reader, free_count, &next);
            }
        }
    }
    if (reader->poisoned) {
        io_uring_queue_exit(&reader->ring);
        reader->ring_ready = false;
    }
}

/* --- Parallel multi-ring io_uring pool for multi-stream decode & prefill ------
 * On Gen5 x4 NVMe, one CPU core saturates around ~660-770K random 4 KiB IOPS
 * (130-150 ms per 16K cold prefill layer), whereas 4 threads with per-thread
 * SINGLE_ISSUER|DEFER_TASKRUN rings reach ~1.5M IOPS (~65 ms/layer, 2.3x).
 * Initialized lazily on the first step with >= PLE_PAR_MIN_JOBS so c1 decode
 * and tiny unit tests spawn zero extra threads and allocate zero buffers. */
#define PLE_PAR_LANES 4u
#define PLE_PAR_HELPERS (PLE_PAR_LANES - 1u)
#define PLE_PAR_QD 256u
#define PLE_PAR_MIN_JOBS 64u
#define PLE_SHARED_SLOTS (PLE_PAR_LANES * PLE_PAR_QD)

/* The buffers every ring of the process reads into. One worker thread runs one read at a
 * time, on a reader's own ring or on the lanes', and has taken what it needs from the
 * buffers (ple_cache_commit) before the next, so the rings can share them. Never freed. */
static char *shared_buffers;

static void allocate_shared_buffers(void) {
    void *buffers = NULL;
    if (posix_memalign(&buffers, PLE_BLOCK, (size_t)PLE_SHARED_SLOTS * PLE_READ_MAX) == 0)
        shared_buffers = buffers;
}

static char *get_shared_buffers(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, allocate_shared_buffers);
    return shared_buffers;
}

typedef struct {
    struct io_uring ring;
    bool ring_ready;
    bool failed_init;
    slot_t slots[PLE_PAR_QD];
    struct iovec iovecs[PLE_PAR_QD];
    unsigned free_slots[PLE_PAR_QD];
    /* Per-step slice state (written by coordinator before wakeup, read by lane). */
    reader_t *reader;
    size_t job_begin;
    size_t job_end;
    /* Per-step thread-local results (merged after barrier). */
    uint64_t read_calls;
    uint64_t read_bytes;
    uint64_t submit_calls;
    bool has_staged_misses;
    failure_t failure;
} ple_lane_t;

static struct {
    pthread_mutex_t mutex;
    pthread_cond_t start_cv;
    pthread_cond_t done_cv;
    bool initialized;
    bool usable;
    uint64_t generation;
    unsigned active_helpers;
    unsigned done_helpers;
    ple_lane_t lanes[PLE_PAR_LANES]; /* 0 = worker thread, 1..3 = helper threads */
    pthread_t helper_threads[PLE_PAR_HELPERS];
} ple_par = {.mutex = PTHREAD_MUTEX_INITIALIZER};

static void pin_worker_to_max_l2_cpus(void);

static bool ple_lane_init(ple_lane_t *lane) {
    if (lane->ring_ready) return true;
    if (lane->failed_init) return false;
    char *buffers = get_shared_buffers();
    if (!buffers) {
        lane->failed_init = true;
        return false;
    }
    buffers += (size_t)(lane - ple_par.lanes) * PLE_PAR_QD * PLE_READ_MAX;
    for (unsigned i = 0; i < PLE_PAR_QD; i++) {
        lane->slots[i].buffer = buffers + (size_t)i * PLE_READ_MAX;
        lane->iovecs[i].iov_base = lane->slots[i].buffer;
        lane->iovecs[i].iov_len = PLE_READ_MAX;
    }
    static const unsigned flag_candidates[] = {
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
#endif
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN)
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN,
#endif
        0u,
    };
    int err = -EINVAL;
    for (size_t fi = 0; fi < sizeof(flag_candidates) / sizeof(flag_candidates[0]); fi++) {
        struct io_uring_params params;
        memset(&params, 0, sizeof(params));
        params.flags = flag_candidates[fi];
        err = io_uring_queue_init_params(PLE_PAR_QD, &lane->ring, &params);
        if (err == 0) break;
    }
    if (err < 0) {
        lane->failed_init = true;
        return false;
    }
    if (io_uring_register_buffers(&lane->ring, lane->iovecs, PLE_PAR_QD) < 0) {
        io_uring_queue_exit(&lane->ring);
        lane->failed_init = true;
        return false;
    }
    lane->ring_ready = true;
    return true;
}

static bool ple_lane_prep(ple_lane_t *lane, unsigned slot, bool fixed_files) {
    struct io_uring_sqe *sqe = io_uring_get_sqe(&lane->ring);
    if (!sqe) {
        if (!lane->failure.message[0])
            snprintf(lane->failure.message, sizeof(lane->failure.message),
                     "io_uring SQ capacity: %s", strerror(ENOSPC));
        return false;
    }
    slot_t *s = &lane->slots[slot];
    ple_job_t *job = &lane->reader->plan.jobs[s->job];
    int fd_or_idx = fixed_files ? (int)job->file : lane->reader->plan.files[job->file].fd;
    io_uring_prep_read_fixed(sqe, fd_or_idx, s->buffer + s->done,
                             job->length - s->done, job->offset + s->done, (int)slot);
    if (fixed_files) sqe->flags |= IOSQE_FIXED_FILE;
    io_uring_sqe_set_data64(sqe, slot);
    return true;
}

static void ple_lane_stash_job(ple_lane_t *lane, size_t index) {
    ple_plan_t *plan = &lane->reader->plan;
    ple_job_t *job = &plan->jobs[index];
    const char *buffer = job->saved_buffer;
    if (!buffer) return;
    if (!plan->packed) {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &plan->fragments[i];
            uint32_t m = fragment->miss_idx;
            if (m == PLE_NO_MISS) continue;
            char *dst = (fragment->scale
                             ? plan->miss_scales + (size_t)m * 8u
                             : plan->miss_weights + (size_t)m * 256u) +
                        fragment->in_row;
            memcpy(dst, buffer + (fragment->offset - job->offset), fragment->length);
            lane->has_staged_misses = true;
        }
    } else {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &plan->fragments[i];
            uint32_t m = fragment->miss_idx;
            if (m == PLE_NO_MISS) continue;
            const char *src = buffer + (fragment->offset - job->offset);
            ple_scatter_packed_row_part(fragment->in_row, fragment->length, src,
                                        plan->miss_weights + (size_t)m * 256u,
                                        plan->miss_scales + (size_t)m * 8u);
            lane->has_staged_misses = true;
        }
    }
    job->saved_buffer = NULL;
}

static void ple_lane_run(ple_lane_t *lane) {
    reader_t *reader = lane->reader;
    lane->read_calls = 0;
    lane->read_bytes = 0;
    lane->submit_calls = 0;
    lane->has_staged_misses = false;
    lane->failure.message[0] = 0;
    if (lane->job_begin >= lane->job_end) return;
    if (!ple_lane_init(lane)) {
        snprintf(lane->failure.message, sizeof(lane->failure.message),
                 "parallel Engram io_uring lane initialization failed");
        return;
    }

    /* Register reader fds only on large prefill bursts (>= 512 jobs/lane) so
     * multi-stream decode bursts avoid per-step io_uring_unregister_files RCU
     * synchronization while reader close never observes lingering helper refs. */
    bool fixed_files = false;
    int stack_fds[64];
    int *fds = stack_fds;
    size_t nf = reader->plan.file_count;
    if (nf > 0 && (lane->job_end - lane->job_begin) >= 512u) {
        if (nf > 64) fds = malloc(nf * sizeof(int));
        if (fds) {
            for (size_t i = 0; i < nf; i++) fds[i] = reader->plan.files[i].fd;
            if (io_uring_register_files(&lane->ring, fds, (unsigned)nf) == 0) {
                fixed_files = true;
            }
            if (fds != stack_fds) free(fds);
        }
    }

    const bool can_stash = reader->plan.miss_count > 0 && !reader->plan.miss_src_weights;
    size_t next = lane->job_begin;
    const size_t end = lane->job_end;
    unsigned outstanding = 0;
    unsigned prepared = 0;
    for (unsigned i = 0; i < PLE_PAR_QD; i++) lane->free_slots[i] = i;

    size_t rem = end - next;
    unsigned init_n = rem < PLE_PAR_QD ? (unsigned)rem : PLE_PAR_QD;
    for (unsigned i = 0; i < init_n; i++) {
        unsigned slot = lane->free_slots[i];
        lane->slots[slot].job = next++;
        lane->slots[slot].done = 0;
        if (!ple_lane_prep(lane, slot, fixed_files)) break;
        prepared++;
    }

    while (outstanding + prepared > 0) {
        if (lane->failure.message[0]) {
            /* As in ple_uring_run_single: no further job, and nothing left in the queue. */
            while (prepared > 0) {
                int rs = io_uring_submit(&lane->ring);
                if (rs == -EINTR) continue;
                if (rs <= 0) break;
                outstanding += (unsigned)rs;
                prepared -= (unsigned)rs < prepared ? (unsigned)rs : prepared;
            }
            prepared = 0;
            if (!outstanding) break;
            struct io_uring_cqe *cqe = NULL;
            int r = io_uring_wait_cqe(&lane->ring, &cqe);
            if (r < 0) {
                if (r != -EINTR && r != -EAGAIN) break;
                continue;
            }
        } else {
            unsigned inflight = outstanding + prepared;
            unsigned cap = (end - lane->job_begin) >= 256u ? 32u : 8u;
            unsigned wait_n = inflight < cap ? inflight : cap;
            lane->submit_calls++;
            int r = io_uring_submit_and_wait(&lane->ring, wait_n);
            if (r < 0) {
                if (r == -EINTR || r == -EAGAIN) continue;
                snprintf(lane->failure.message, sizeof(lane->failure.message),
                         "io_uring submit: %s", strerror(-r));
                prepared = 0;
                continue;
            }
            outstanding += (unsigned)r;
            if ((unsigned)r <= prepared) prepared -= (unsigned)r;
            else prepared = 0;
            while (prepared > 0) {
                lane->submit_calls++;
                int rs = io_uring_submit(&lane->ring);
                if (rs == -EINTR) continue;
                if (rs <= 0) {
                    snprintf(lane->failure.message, sizeof(lane->failure.message),
                             "io_uring submit: %s", strerror(rs < 0 ? -rs : EIO));
                    prepared = 0;
                    break;
                }
                outstanding += (unsigned)rs;
                prepared -= (unsigned)rs;
            }
        }
        unsigned seen = 0, free_count = 0, continued = 0, head;
        struct io_uring_cqe *cqe = NULL;
        io_uring_for_each_cqe(&lane->ring, head, cqe) {
            unsigned slot = (unsigned)io_uring_cqe_get_data64(cqe);
            int status = cqe->res;
            seen++;
            if (outstanding) outstanding--;
            slot_t *s = &lane->slots[slot];
            ple_job_t *job = &reader->plan.jobs[s->job];
            lane->read_calls++;
            if (status == -EAGAIN || status == -EINTR) {
                if (ple_lane_prep(lane, slot, fixed_files)) continued++;
                else lane->free_slots[free_count++] = slot;
            } else if (status < 0) {
                if (!lane->failure.message[0])
                    snprintf(lane->failure.message, sizeof(lane->failure.message),
                             "io_uring READ_FIXED: %s", strerror(-status));
                lane->free_slots[free_count++] = slot;
            } else {
                lane->read_bytes += (unsigned)status;
                s->done += (unsigned)status;
                if (s->done >= job->expected) {
                    ple_scatter(reader, s->job, s->buffer);
                    lane->free_slots[free_count++] = slot;
                } else if (status == 0) {
                    if (!lane->failure.message[0])
                        snprintf(lane->failure.message, sizeof(lane->failure.message),
                                 "short Engram row read at offset %lld: the file ended %u bytes early; "
                                 "the checkpoint changed or was truncated",
                                 (long long)job->offset, job->expected - s->done);
                    lane->free_slots[free_count++] = slot;
                } else {
                    if (ple_lane_prep(lane, slot, fixed_files)) continued++;
                    else lane->free_slots[free_count++] = slot;
                }
            }
            if (!outstanding) break;
        }
        io_uring_cq_advance(&lane->ring, seen);
        prepared += continued;
        if (!lane->failure.message[0] && next < end) {
            if (prefetch_should_yield(reader)) {
                __atomic_store_n(&reader->prefetch_yielded, true, __ATOMIC_RELAXED);
                next = end;
            } else {
                size_t left = end - next;
                unsigned take = left < free_count ? (unsigned)left : free_count;
                for (unsigned i = 0; i < take; i++) {
                    unsigned slot = lane->free_slots[i];
                    if (can_stash) ple_lane_stash_job(lane, lane->slots[slot].job);
                    lane->slots[slot].job = next++;
                    lane->slots[slot].done = 0;
                    if (!ple_lane_prep(lane, slot, fixed_files)) break;
                    prepared++;
                }
            }
        }
    }

    if (fixed_files) {
        (void)io_uring_unregister_files(&lane->ring);
    }
    if (outstanding > 0 || io_uring_sq_ready(&lane->ring) > 0) {
        /* The kernel refused or lost reads: this lane's ring cannot serve another step. */
        io_uring_queue_exit(&lane->ring);
        lane->ring_ready = false;
        lane->failed_init = true;
    }
}

static void *ple_helper_main(void *arg) {
    unsigned idx = (unsigned)(uintptr_t)arg;
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    pin_worker_to_max_l2_cpus();
    ple_lane_t *lane = &ple_par.lanes[idx];
    uint64_t seen_gen = 0;
    pthread_mutex_lock(&ple_par.mutex);
    for (;;) {
        while (ple_par.generation == seen_gen) {
            pthread_cond_wait(&ple_par.start_cv, &ple_par.mutex);
        }
        seen_gen = ple_par.generation;
        pthread_mutex_unlock(&ple_par.mutex);
        ple_lane_run(lane);
        pthread_mutex_lock(&ple_par.mutex);
        ple_par.done_helpers++;
        if (ple_par.done_helpers == ple_par.active_helpers) {
            pthread_cond_signal(&ple_par.done_cv);
        }
    }
    return NULL;
}

static bool ple_par_ensure_started(void) {
    if (ple_par.initialized) return ple_par.usable;
    ple_par.initialized = true;
    pthread_cond_init(&ple_par.start_cv, NULL);
    pthread_cond_init(&ple_par.done_cv, NULL);
    if (!ple_lane_init(&ple_par.lanes[0])) {
        ple_par.usable = false;
        return false;
    }
    for (unsigned i = 0; i < PLE_PAR_HELPERS; i++) {
        if (pthread_create(&ple_par.helper_threads[i], NULL, ple_helper_main,
                           (void *)(uintptr_t)(i + 1u)) != 0) {
            ple_par.usable = false;
            return false;
        }
    }
    ple_par.usable = true;
    return true;
}

static void ple_uring_run(reader_t *reader) {
    if (reader->plan.job_count < PLE_PAR_MIN_JOBS || !ple_par_ensure_started()) {
        ple_uring_run_single(reader);
        return;
    }
    size_t total = reader->plan.job_count;
    pthread_mutex_lock(&ple_par.mutex);
    for (unsigned i = 0; i < PLE_PAR_LANES; i++) {
        ple_par.lanes[i].reader = reader;
        ple_par.lanes[i].job_begin = (total * (size_t)i) / PLE_PAR_LANES;
        ple_par.lanes[i].job_end = (total * (size_t)(i + 1u)) / PLE_PAR_LANES;
    }
    ple_par.active_helpers = PLE_PAR_HELPERS;
    ple_par.done_helpers = 0;
    ple_par.generation++;
    pthread_cond_broadcast(&ple_par.start_cv);
    pthread_mutex_unlock(&ple_par.mutex);

    ple_lane_run(&ple_par.lanes[0]);

    pthread_mutex_lock(&ple_par.mutex);
    while (ple_par.done_helpers < ple_par.active_helpers) {
        pthread_cond_wait(&ple_par.done_cv, &ple_par.mutex);
    }
    pthread_mutex_unlock(&ple_par.mutex);

    for (unsigned i = 0; i < PLE_PAR_LANES; i++) {
        reader->plan.read_calls += ple_par.lanes[i].read_calls;
        reader->plan.read_bytes += ple_par.lanes[i].read_bytes;
        reader->plan.submit_calls += ple_par.lanes[i].submit_calls;
        if (ple_par.lanes[i].has_staged_misses) reader->plan.has_staged_misses = true;
        if (ple_par.lanes[i].failure.message[0] && !reader->plan.failure.message[0]) {
            reader->plan.failure = ple_par.lanes[i].failure;
        }
    }
}

static int ple_register_files(ple_plan_t *plan, void *owner) {
    (void)plan;
    reader_t *reader = owner;
    int *fds = realloc(reader->registered_fds, reader->plan.file_count * sizeof(*fds));
    if (!fds) return -ENOMEM;
    reader->registered_fds = fds;
    for (size_t i = 0; i < reader->plan.file_count; i++) fds[i] = reader->plan.files[i].fd;
    if (reader->files_registered) {
        int error = io_uring_unregister_files(&reader->ring);
        if (error < 0) {
            reader->poisoned = true;
            return error;
        }
        reader->files_registered = false;
    }
    int error = io_uring_register_files(&reader->ring, fds, (unsigned)reader->plan.file_count);
    if (!error) reader->files_registered = true;
    else reader->poisoned = true;
    return error;
}

/* Read the rows of ``count`` lookups whose IDs are ``ids`` into compacted
 * ``dst_weights`` and ``dst_scales`` (indexed by owned slot); an ID outside this
 * rank's shard (or -1, or UNKNOWN_ID) leaves its slot untouched. */
static volatile uint32_t g_engram_demand_io = 0u;
static volatile uint32_t g_engram_active_readers = 0u;

static failure_t read_rows_into(reader_t *reader, const char *ids, uint32_t count,
                                bool ids_compact, char *dst_weights, char *dst_scales,
                                bool dst_is_cached) {
    reader->plan.failure.message[0] = 0;
    reader->plan.lookups = count;
    reader->plan.requested_bytes = reader->plan.read_bytes = reader->plan.read_calls = 0;
    reader->plan.unique_blocks = reader->plan.coalesced_reads = reader->plan.submit_calls = 0;
    if (reader->poisoned) {
        snprintf(reader->plan.failure.message, sizeof(reader->plan.failure.message),
                 "Engram reader is unusable after an io_uring submission or completion failure");
        return reader->plan.failure;
    }
    reader->active_weights = dst_weights;
    reader->active_scales = dst_scales;
    bool planned = ple_plan(&reader->plan, ids, count, ids_compact, dst_weights, dst_scales,
                            dst_is_cached);
    if (planned && reader->plan.job_count) {
        __atomic_add_fetch(&g_engram_demand_io, 1u, __ATOMIC_ACQ_REL);
        ple_uring_run(reader);
        __atomic_sub_fetch(&g_engram_demand_io, 1u, __ATOMIC_ACQ_REL);
    }
    pthread_mutex_lock(&reader->mutex);
    reader->total_read_calls += reader->plan.read_calls;
    reader->total_unique_blocks += reader->plan.unique_blocks;
    reader->total_read_bytes += reader->plan.read_bytes;
    pthread_mutex_unlock(&reader->mutex);
    return reader->plan.failure;
}

/* The early buffers of large steps, 192 MiB for a 32K prompt chunk on one Spark. The readers
 * share them, since the worker serves one step at a time and only a prefetch leaves rows in
 * them for later. The worker alone allocates and fills them; the mutex guards holder, whose
 * prefetched rows they may hold, against that reader's release. */
static struct {
    pthread_mutex_t mutex;
    char *weights, *scales;
    size_t rows;
    reader_t *holder;
} large_early = {.mutex = PTHREAD_MUTEX_INITIALIZER};

/* Point early_weights and early_scales at buffers for a step of ``count`` lookups: the
 * reader's own for a small step, else the shared ones. Rows prefetched into them are gone:
 * their step then reads them itself. */
static bool take_early(reader_t *reader, uint32_t count) {
    if (count <= reader->small_early_rows) {
        reader->early_weights = reader->small_early_weights;
        reader->early_scales = reader->small_early_scales;
        if (reader->prefetched_weights == reader->early_weights) reader->prefetched_count = 0;
        return true;
    }
    size_t rows = reader->plan.max_owned_lookups;
    pthread_mutex_lock(&large_early.mutex);
    if (large_early.holder) large_early.holder->prefetched_count = 0;
    large_early.holder = reader;
    pthread_mutex_unlock(&large_early.mutex);
    if (large_early.rows < rows) {
        free(large_early.weights);
        free(large_early.scales);
        large_early.weights = NULL;
        large_early.scales = malloc(rows * 8u);
        /* Huge pages: zeroing 192 MiB takes 4 ms with them and 27 ms without. */
        void *weights = NULL;
        if (posix_memalign(&weights, 2u << 20, rows * 256u) == 0) {
            madvise(weights, rows * 256u, MADV_HUGEPAGE);
            large_early.weights = weights;
        }
        large_early.rows = large_early.weights && large_early.scales ? rows : 0;
    }
    reader->early_weights = large_early.weights;
    reader->early_scales = large_early.scales;
    if (large_early.rows) return true;
    snprintf(reader->plan.failure.message, sizeof(reader->plan.failure.message),
             "no memory for the rows of %zu Engram lookups", rows);
    return false;
}

/* The whole pages of a buffer read as zeros from now on, and take memory again when written. */
static void drop_pages(void *buffer, size_t bytes) {
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t begin = ((uintptr_t)buffer + page - 1) & ~(page - 1);
    uintptr_t end = ((uintptr_t)buffer + bytes) & ~(page - 1);
    if (buffer && begin < end) madvise((void *)begin, end - begin, MADV_DONTNEED);
}

/* Give back what a prompt chunk's step used and small steps do not. Rows prefetched for a
 * step still to come stay. On the worker, between two steps. */
static void trim(reader_t *reader) {
    if (!reader->plan.miss_count) {
        drop_pages(reader->plan.fragments, reader->plan.capacity * sizeof(*reader->plan.fragments));
        drop_pages(reader->plan.jobs, reader->plan.capacity * sizeof(*reader->plan.jobs));
        if (reader->plan.cache_sets) {
            size_t rows = reader->plan.max_owned_lookups;
            drop_pages(reader->plan.miss_lookups, rows * sizeof(*reader->plan.miss_lookups));
            drop_pages(reader->plan.miss_ids, rows * sizeof(*reader->plan.miss_ids));
        }
    }
    drop_pages(reader->late, reader->plan.max_owned_lookups * sizeof(*reader->late));
    pthread_mutex_lock(&large_early.mutex);
    if (!large_early.holder || !large_early.holder->prefetched_count) {
        drop_pages(large_early.weights, large_early.rows * 256u);
        drop_pages(large_early.scales, large_early.rows * 8u);
    }
    pthread_mutex_unlock(&large_early.mutex);
}

static failure_t read_rows(reader_t *reader, const char *ids, uint32_t count, bool ids_compact) {
    /* A large step's rows for the cache wait in the early buffers. */
    if (ple_stages_apart(&reader->plan, count) && !take_early(reader, count))
        return reader->plan.failure;
    ple_stage_misses(&reader->plan, count, reader->early_weights, reader->early_scales);
    return read_rows_into(reader, ids, count, ids_compact, reader->weights, reader->scales, false);
}

/* --- worker ------------------------------------------------------------------ */

/* Wait until the GPU has written ``target`` (or later) into control word ``word``: spin
 * for 200 us (a step the GPU is already on answers within it), then poll every 10 us.
 * Elapsed time while ``timeout_pause_depth > 0`` (e.g. host or vision input preparation)
 * does not count against ``ids_timeout_ns``. */
static bool wait_for_gpu(reader_t *reader, int word, uint32_t target, failure_t *failure,
                         const char *what, const char *hint) {
    uint64_t start = now_ns();
    uint64_t last = start;
    uint64_t active_ns = 0;
    for (;;) {
        if (reached(__atomic_load_n(&reader->control[word], __ATOMIC_ACQUIRE), target))
            return true;
        if (__atomic_load_n(&reader->closing, __ATOMIC_RELAXED)) {
            snprintf(failure->message, sizeof(failure->message), "Engram reader closed before %s %u", what,
                     target);
            return false;
        }
        uint64_t now = now_ns();
        if (__atomic_load_n(&reader->timeout_pause_depth, __ATOMIC_ACQUIRE) == 0 && now > last) {
            active_ns += now - last;
        }
        last = now;
        if (active_ns > reader->ids_timeout_ns) {
            snprintf(failure->message, sizeof(failure->message), "%s %u did not come within %.1f s: %s", what,
                     target, (double)reader->ids_timeout_ns * 1e-9, hint);
            return false;
        }
        if (now - start > 200000) {
            struct timespec pause = {0, 10000};
            nanosleep(&pause, NULL);
        } else {
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        }
    }
}

static void pause_for_delay(reader_t *reader) {
    if (reader->delay_ns) {
        struct timespec pause = {(time_t)(reader->delay_ns / 1000000000ull),
                                 (long)(reader->delay_ns % 1000000000ull)};
        nanosleep(&pause, NULL);
    }
}

/* The step's early part: when the GPU has already gathered the previous step (>99% of
 * steps), read directly into mapped weights/scales with zero bounce buffer or extra copy.
 * Only when the previous gather is still in flight, stage into private early buffers
 * immediately (overlapping NVMe I/O with GPU execution) and copy once consumed. */
static bool read_early(reader_t *reader, step_t step, failure_t *failure, double *consumed_wait,
                       double *early_read, uint64_t *early_count) {
    /* Sequences run 1, 2, ... 0xFFFFFFFF, 1: the step before 1 is 0xFFFFFFFF (or none,
     * when the control block's 0 has reached it already). */
    uint32_t previous = step.sequence == 1 ? 0xFFFFFFFFu : step.sequence - 1;
    bool early_match = false;
    uint32_t match_limit = 0;
    if (reader->prefetched_count > 0 && reader->prefetched_early && step.early) {
        early_match = true;
        bool in_tail_pad = false;
        unsigned col_cursor = 0;
        size_t slot = 0;
        for (uint32_t i = 0; i < step.count; i++) {
            unsigned c = col_cursor;
            if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
            if (reader->plan.col_to_slot[c] < 0) continue;
            if (!in_tail_pad && i < reader->prefetched_count &&
                reader->prefetched_early[slot] == step.early[i]) {
                slot++;
                match_limit = i + 1u;
                continue;
            }
            in_tail_pad = true;
            if (step.early[i] != -1) {
                early_match = false;
                break;
            }
        }
        if (match_limit == 0) {
            early_match = false;
        }
    }
    if (early_match) {
        uint32_t copy_count = match_limit;
        reader->prefetched_count = 0;
        pthread_mutex_lock(&reader->mutex);
        reader->early_prefetched_steps++;
        pthread_mutex_unlock(&reader->mutex);
        if (reached(__atomic_load_n(&reader->control[CTRL_CONSUMED_SEQ], __ATOMIC_ACQUIRE), previous)) {
            *consumed_wait = 0.0;
        } else {
            control_store(reader, CTRL_PHASE, PHASE_WAITING_CONSUMED);
            uint64_t wait_start = now_ns();
            if (!wait_for_gpu(reader, CTRL_CONSUMED_SEQ, previous, failure,
                              "the GPU's gather of the rows of Engram step",
                              "the GPU never gathered the previous step's rows"))
                return false;
            *consumed_wait = (double)(now_ns() - wait_start) * 1e-9;
        }
        uint64_t copy_start = now_ns();
        unsigned col_cursor = 0;
        size_t slot = 0;
        for (uint32_t i = 0; i < copy_count; i++) {
            unsigned c = col_cursor;
            if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
            int8_t col_slot = reader->plan.col_to_slot[c];
            int64_t id = step.early[i];
            if (col_slot < 0) {
                if (id != UNKNOWN_ID) (*early_count)++;
                continue;
            }
            size_t dst_slot = slot++;
            if (id == UNKNOWN_ID) continue;
            (*early_count)++;
            if (id < reader->plan.tp_start || id >= reader->plan.tp_end)
                continue;
            if (reader->plan.cache_sets) reader->plan.cache_hits++;
            memcpy(reader->weights + dst_slot * 256u,
                   reader->prefetched_weights + dst_slot * 256u, 256u);
            memcpy(reader->scales + dst_slot * 8u,
                   reader->prefetched_scales + dst_slot * 8u, 8u);
        }
        for (uint32_t i = copy_count; i < step.count; i++) {
            if (step.early[i] != UNKNOWN_ID) (*early_count)++;
        }
        *early_read = (double)(now_ns() - copy_start) * 1e-9;
        return true;
    }
    /* Decode steps run between the parts of a prompt chunk: keep the rows prefetched for a
     * later part while the steps before it leave their buffers alone. */
    if (step.count > reader->small_early_rows) reader->prefetched_count = 0;
    if (reached(__atomic_load_n(&reader->control[CTRL_CONSUMED_SEQ], __ATOMIC_ACQUIRE), previous)) {
        *consumed_wait = 0.0;
        uint64_t read_start = now_ns();
        pause_for_delay(reader);
        control_store(reader, CTRL_PHASE, PHASE_READING);
        *failure = read_rows(reader, (const char *)step.early, step.count, false);
        *early_read = (double)(now_ns() - read_start) * 1e-9;
        for (uint32_t i = 0; i < step.count; i++) *early_count += step.early[i] != UNKNOWN_ID;
        return !failure->message[0];
    }

    uint64_t read_start = now_ns();
    pause_for_delay(reader);
    control_store(reader, CTRL_PHASE, PHASE_READING);
    if (!take_early(reader, step.count)) {
        *failure = reader->plan.failure;
        return false;
    }
    *failure = read_rows_into(reader, (const char *)step.early, step.count, false,
                              reader->early_weights, reader->early_scales, true);
    uint64_t read_done = now_ns();
    if (failure->message[0]) {
        *early_read = (double)(read_done - read_start) * 1e-9;
        return false;
    }
    pthread_mutex_lock(&reader->mutex);
    reader->early_prefetched_steps++;
    pthread_mutex_unlock(&reader->mutex);

    control_store(reader, CTRL_PHASE, PHASE_WAITING_CONSUMED);
    uint64_t wait_start = now_ns();
    if (!wait_for_gpu(reader, CTRL_CONSUMED_SEQ, previous, failure,
                      "the GPU's gather of the rows of Engram step",
                      "the GPU never gathered the previous step's rows"))
        return false;
    uint64_t consumed_at = now_ns();
    *consumed_wait = (double)(consumed_at - wait_start) * 1e-9;

    unsigned col_cursor = 0;
    size_t slot = 0;
    for (uint32_t i = 0; i < step.count; i++) {
        unsigned c = col_cursor;
        if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
        int8_t col_slot = reader->plan.col_to_slot[c];
        int64_t id = step.early[i];
        if (col_slot < 0) {
            if (id != UNKNOWN_ID) (*early_count)++;
            continue;
        }
        size_t dst_slot = slot++;
        if (id == UNKNOWN_ID) continue;
        (*early_count)++;
        if (id < reader->plan.tp_start || id >= reader->plan.tp_end)
            continue;
        memcpy(reader->weights + dst_slot * 256u,
               reader->early_weights + dst_slot * 256u, 256u);
        memcpy(reader->scales + dst_slot * 8u,
               reader->early_scales + dst_slot * 8u, 8u);
    }
    *early_read = (double)((read_done - read_start) + (now_ns() - consumed_at)) * 1e-9;
    return true;
}

/* The GPU's IDs: check the early ones (debug) and compact owned lookups the host did
 * not know into reader->late (-1 elsewhere). */
static bool late_ids(reader_t *reader, step_t step, uint32_t *late_owned_count, failure_t *failure) {
    const int64_t *gpu = (const int64_t *)reader->ids;
    unsigned col_cursor = 0;
    uint32_t owned = 0;
    for (uint32_t i = 0; i < step.count; i++) {
        unsigned c = col_cursor;
        if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
        int8_t col_slot = reader->plan.col_to_slot[c];
        if (!reader->check_early && col_slot < 0) continue;
        int64_t id;
        memcpy(&id, gpu + i, sizeof(id));
        if (step.early && step.early[i] != UNKNOWN_ID) {
            if (reader->check_early && step.early[i] != id) {
                snprintf(failure->message, sizeof(failure->message),
                         "Engram step %u lookup %u: the host hashed row %lld, the GPU row %lld", step.sequence,
                         i, (long long)step.early[i], (long long)id);
                return false;
            }
            if (col_slot >= 0) reader->late[owned++] = -1;
        } else if (col_slot >= 0) {
            reader->late[owned++] = id;
        }
    }
    *late_owned_count = owned;
    return true;
}

static uint64_t drop_plan_page_cache(reader_t *reader) {
    if (reader->plan.job_count == 0) {
        reader->plan.job_count = 0;
        return 0;
    }
    uint64_t bytes = 0;
    if (reader->plan.job_count <= 4096) {
        for (size_t i = 0; i < reader->plan.job_count; i++) {
            ple_job_t *job = &reader->plan.jobs[i];
            int fd = reader->plan.files[job->file].fd;
            if (posix_fadvise(fd, job->offset, job->length, POSIX_FADV_DONTNEED) == 0) {
                bytes += job->length;
            }
        }
        reader->plan.job_count = 0;
        return bytes;
    }
    /* Large prefill burst: issue one coalesced POSIX_FADV_DONTNEED per touched
     * file instead of ~100K per-job syscalls (saves ~20 ms/layer on O_DIRECT). */
    size_t nf = reader->plan.file_count;
    int64_t min_stack[64], max_stack[64];
    uint64_t sum_stack[64];
    int64_t *min_off = nf <= 64 ? min_stack : malloc(nf * sizeof(int64_t));
    int64_t *max_end = nf <= 64 ? max_stack : malloc(nf * sizeof(int64_t));
    uint64_t *file_sum = nf <= 64 ? sum_stack : malloc(nf * sizeof(uint64_t));
    if (!min_off || !max_end || !file_sum) {
        if (min_off != min_stack) free(min_off);
        if (max_end != max_stack) free(max_end);
        if (file_sum != sum_stack) free(file_sum);
        reader->plan.job_count = 0;
        return 0;
    }
    for (size_t f = 0; f < nf; f++) {
        min_off[f] = INT64_MAX;
        max_end[f] = 0;
        file_sum[f] = 0;
    }
    for (size_t i = 0; i < reader->plan.job_count; i++) {
        ple_job_t *job = &reader->plan.jobs[i];
        size_t f = job->file;
        if (f < nf) {
            if (job->offset < min_off[f]) min_off[f] = job->offset;
            int64_t end = job->offset + (int64_t)job->length;
            if (end > max_end[f]) max_end[f] = end;
            file_sum[f] += job->length;
        }
    }
    for (size_t f = 0; f < nf; f++) {
        if (file_sum[f] == 0) continue;
        int fd = reader->plan.files[f].fd;
        if (posix_fadvise(fd, min_off[f], max_end[f] - min_off[f], POSIX_FADV_DONTNEED) == 0) {
            bytes += file_sum[f];
        }
    }
    if (min_off != min_stack) free(min_off);
    if (max_end != max_stack) free(max_end);
    if (file_sum != sum_stack) free(file_sum);
    reader->plan.job_count = 0;
    return bytes;
}

static void serve(reader_t *reader, step_t step) {
    failure_t failure = {{0}};
    if (step.is_prefetch) {
        reader->prefetched_count = 0;
        reader->plan.has_explicit_is_prefill = false;
        reader->plan.explicit_is_prefill = false;
        __atomic_store_n(&reader->prefetch_yielded, false, __ATOMIC_RELAXED);
        if (!foreground_waiting() && step.early && reader->plan.cache_sets &&
            reader->prefetched_early && take_early(reader, step.count)) {
            reader->plan.is_prefetch = true;
            failure = read_rows_into(reader, (const char *)step.early, step.count, false,
                                     reader->early_weights, reader->early_scales, true);
            reader->plan.is_prefetch = false;
            if (__atomic_load_n(&reader->prefetch_yielded, __ATOMIC_RELAXED)) {
                reader->plan.miss_count = 0;
                reader->plan.has_staged_misses = false;
            } else if (!failure.message[0] && !reader->poisoned) {
                ple_cache_commit(&reader->plan);
                unsigned col_cursor = 0;
                size_t slot = 0;
                for (uint32_t i = 0; i < step.count; i++) {
                    unsigned c = col_cursor;
                    if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
                    if (reader->plan.col_to_slot[c] < 0) continue;
                    reader->prefetched_early[slot++] = step.early[i];
                }
                reader->prefetched_weights = reader->early_weights;
                reader->prefetched_scales = reader->early_scales;
                reader->prefetched_count = step.count;
            }
            (void)drop_plan_page_cache(reader);
        } else {
            __atomic_store_n(&reader->prefetch_yielded, true, __ATOMIC_RELAXED);
        }
        /* No step waits for a prefetch. While the reader still works, a failed one is only a
         * miss: forget its rows, and the step that needs them reads them itself (and fails
         * then if the drive really does). A poisoned reader cannot read again. */
        bool fatal = failure.message[0] && reader->poisoned;
        uint64_t failures = 0;
        pthread_mutex_lock(&reader->mutex);
        if (fatal) {
            if (!reader->failure.message[0]) reader->failure = failure;
        } else if (failure.message[0]) {
            failures = ++reader->prefetch_failures;
        } else {
            reader->prefetch_steps++;
        }
        pthread_mutex_unlock(&reader->mutex);
        if (fatal) {
            control_store(reader, CTRL_PHASE, PHASE_FAILED);
        } else if (failure.message[0]) {
            reader->plan.failure.message[0] = 0;
            reader->plan.miss_count = 0;
            reader->plan.has_staged_misses = false;
            /* The 1st, 2nd, 4th, 8th...: enough to see a drive going bad. */
            if ((failures & (failures - 1u)) == 0)
                fprintf(stderr, "Engram prefetch failed (%llu so far), its step will read the rows: %s\n",
                        (unsigned long long)failures, failure.message);
        }
        return;
    }
    reader->plan.job_count = 0;
    reader->plan.has_explicit_is_prefill = step.has_is_prefill;
    reader->plan.explicit_is_prefill = step.is_prefill;
    control_store(reader, CTRL_PHASE_SEQ, step.sequence);
    uint64_t early_count = 0, fadvise_early = 0;
    double consumed_wait = 0.0, early_read = 0.0;
    bool ok = !step.early || read_early(reader, step, &failure, &consumed_wait, &early_read, &early_count);
    if (ok && step.early && step.has_unknown) {
        ple_cache_commit(&reader->plan);
        fadvise_early = drop_plan_page_cache(reader);
    }
    uint64_t start = now_ns(), ids_at = start, read_at = start;
    if (ok && (step.has_unknown || reader->check_early)) {
        control_store(reader, CTRL_PHASE, PHASE_WAITING_IDS);
        ok = wait_for_gpu(reader, CTRL_IDS_SEQ, step.sequence, &failure, "the row IDs of Engram step",
                          "the GPU is blocked before the step's Engram staging");
        ids_at = now_ns();
        if (ok && !step.early) pause_for_delay(reader);
        uint32_t late_owned_count = 0;
        if (ok) ok = late_ids(reader, step, &late_owned_count, &failure);
        if (ok && step.has_unknown) {
            control_store(reader, CTRL_PHASE, PHASE_READING);
            failure = read_rows(reader, (const char *)reader->late, late_owned_count, true);
        }
        read_at = now_ns();
    }
    if (failure.message[0]) {
        pthread_mutex_lock(&reader->mutex);
        if (!reader->failure.message[0]) reader->failure = failure;
        pthread_mutex_unlock(&reader->mutex);
        control_store(reader, CTRL_PHASE, PHASE_FAILED);
        return;
    }
    /* The rows are in place before the GPU can see the step.
     * On ARM64, drain write-combining (Normal Non-Cacheable) staging buffers
     * before publishing CTRL_ROWS_SEQ in cacheable mapped control memory. */
#if defined(__aarch64__)
    __asm__ __volatile__("dmb sy" ::: "memory");
#endif
    __atomic_store_n(&reader->control[CTRL_ROWS_SEQ], step.sequence, __ATOMIC_RELEASE);
#if defined(__aarch64__)
    __asm__ __volatile__("dsb ish" ::: "memory");
#endif
    control_store(reader, CTRL_PHASE, PHASE_IDLE);
    /* Off-critical-path cache population: the GPU has already been woken via CTRL_ROWS_SEQ. */
    ple_cache_commit(&reader->plan);
    uint64_t fadvise_late = drop_plan_page_cache(reader);
    pthread_mutex_lock(&reader->mutex);
    reader->steps_done++;
    reader->lookups_done += step.count;
    reader->early_lookups += early_count;
    reader->fadvise_bytes += fadvise_early + fadvise_late;
    reader->consumed_wait_seconds += consumed_wait;
    reader->early_read_seconds += early_read;
    reader->ids_wait_seconds += (double)(ids_at - start) * 1e-9;
    reader->read_seconds += (double)(read_at - ids_at) * 1e-9;
    pthread_mutex_unlock(&reader->mutex);
}

/* The process's one worker and its queue of (reader, step) jobs. */
typedef struct {
    reader_t *reader;
    step_t step;
} job_t;

static struct {
    pthread_mutex_t mutex;
    pthread_cond_t wake, space, idle;
    job_t fg_jobs[QUEUE];
    uint64_t fg_head, fg_tail; /* urgent foreground steps (submit) */
    job_t bg_jobs[QUEUE];
    uint64_t bg_head, bg_tail; /* background jobs (prefetch, trim) */
    bool started;
} queue = {.mutex = PTHREAD_MUTEX_INITIALIZER};

static pthread_once_t queue_once = PTHREAD_ONCE_INIT;

static void queue_init(void) {
    pthread_condattr_t monotonic;
    pthread_condattr_init(&monotonic);
    pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC);
    pthread_cond_init(&queue.wake, &monotonic);
    pthread_cond_init(&queue.space, &monotonic);
    pthread_cond_init(&queue.idle, &monotonic);
    pthread_condattr_destroy(&monotonic);
}

static unsigned worker_l2_kib;

static unsigned read_cpu_l2_kib(int cpu) {
    char path[128], buf[32];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index2/size", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return 0;
    buf[n] = '\0';
    char *end = NULL;
    unsigned long val = strtoul(buf, &end, 10);
    if (end == buf || val == 0) return 0;
    while (*end == ' ' || *end == '\t') end++;
    if (*end == 'M' || *end == 'm') return (unsigned)(val * 1024ul);
    if (*end == 'G' || *end == 'g') return (unsigned)(val * 1024ul * 1024ul);
    return (unsigned)val;
}

static int parse_cpu_list_mask(const char *spec, const cpu_set_t *allowed, cpu_set_t *out) {
    CPU_ZERO(out);
    if (!spec || !*spec) return 0;
    const char *p = spec;
    int count = 0;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') p++;
        char *end = NULL;
        long start = strtol(p, &end, 10);
        if (end == p || start < 0 || start >= CPU_SETSIZE) return 0;
        long stop = start;
        p = end;
        if (*p == '-') {
            p++;
            stop = strtol(p, &end, 10);
            if (end == p || stop < start || stop >= CPU_SETSIZE) return 0;
            p = end;
        }
        for (long c = start; c <= stop; c++) {
            if (!allowed || CPU_ISSET((int)c, allowed)) {
                if (!CPU_ISSET((int)c, out)) {
                    CPU_SET((int)c, out);
                    count++;
                }
            }
        }
        while (*p == ' ' || *p == '\t') p++;
        if (*p == ',') p++;
        else if (*p != '\0') return 0;
    }
    return count;
}

static void pin_worker_to_max_l2_cpus(void) {
    pthread_setname_np(pthread_self(), "engram-reader");
    /* The worker's core plan (cpu_affinity.py) names this thread's cores. */
    const char *env = getenv("SPARK_DS41F_ENGRAM_CPU_AFFINITY");
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    if (env && *env) {
        cpu_set_t explicit_set;
        if (parse_cpu_list_mask(env, &allowed, &explicit_set) > 0 ||
            parse_cpu_list_mask(env, NULL, &explicit_set) > 0) {
            if (sched_setaffinity(0, sizeof(explicit_set), &explicit_set) == 0) {
                unsigned max_kib = 0;
                for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
                    if (!CPU_ISSET(cpu, &explicit_set)) continue;
                    unsigned kib = read_cpu_l2_kib(cpu);
                    if (kib > max_kib) max_kib = kib;
                }
                if (max_kib > 0) {
                    __atomic_store_n(&worker_l2_kib, max_kib, __ATOMIC_RELAXED);
                }
                return;
            }
        }
    }
    unsigned max_kib = 0;
    cpu_set_t best;
    CPU_ZERO(&best);
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        unsigned kib = read_cpu_l2_kib(cpu);
        if (kib > max_kib) {
            max_kib = kib;
            CPU_ZERO(&best);
            CPU_SET(cpu, &best);
        } else if (kib > 0 && kib == max_kib) {
            CPU_SET(cpu, &best);
        }
    }
    if (max_kib > 0 && CPU_COUNT(&best) > 0) {
        if (sched_setaffinity(0, sizeof(best), &best) == 0) {
            __atomic_store_n(&worker_l2_kib, max_kib, __ATOMIC_RELAXED);
        }
    }
}

static void *worker_main(void *arg) {
    (void)arg;
    /* Sleep as asked: the default 50 us timer slack would stretch every 10 us poll. */
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    pin_worker_to_max_l2_cpus();
    pthread_mutex_lock(&queue.mutex);
    for (;;) {
        while (queue.fg_head == queue.fg_tail && queue.bg_head == queue.bg_tail)
            pthread_cond_wait(&queue.wake, &queue.mutex);
        job_t job;
        if (queue.fg_head != queue.fg_tail) {
            job = queue.fg_jobs[queue.fg_head % QUEUE];
            queue.fg_head++;
            __atomic_sub_fetch(&g_urgent_steps, 1u, __ATOMIC_RELEASE);
            pthread_cond_broadcast(&queue.space);
        } else {
            job = queue.bg_jobs[queue.bg_head % QUEUE];
            queue.bg_head++;
        }
        pthread_mutex_unlock(&queue.mutex);
        pthread_mutex_lock(&job.reader->mutex);
        bool failed = job.reader->failure.message[0] != 0;
        pthread_mutex_unlock(&job.reader->mutex);
        if (!failed && job.step.is_trim) trim(job.reader);
        else if (!failed) serve(job.reader, job.step);
        free(job.step.early);
        pthread_mutex_lock(&queue.mutex);
        job.reader->pending--;
        pthread_cond_broadcast(&queue.idle);
    }
    return NULL;
}

/* Close the reader: its queued steps fail at once, then it is freed. */
static void release(reader_t *reader) {
    if (!reader) return;
    pthread_mutex_lock(&queue.mutex);
    __atomic_store_n(&reader->closing, true, __ATOMIC_RELAXED);
    while (reader->pending) pthread_cond_wait(&queue.idle, &queue.mutex);
    pthread_mutex_unlock(&queue.mutex);
    if (reader->counted_active) {
        reader->counted_active = false;
        __atomic_sub_fetch(&g_engram_active_readers, 1u, __ATOMIC_ACQ_REL);
    }
    if (reader->ring_ready) io_uring_queue_exit(&reader->ring);
    free(reader->iovecs);
    free(reader->late);
    pthread_mutex_lock(&large_early.mutex);
    if (large_early.holder == reader) large_early.holder = NULL;
    pthread_mutex_unlock(&large_early.mutex);
    free(reader->small_early_weights);
    free(reader->small_early_scales);
    free(reader->prefetched_early);
    free(reader->free_slots);
    free(reader->registered_fds);
    ple_plan_release(&reader->plan);
    free(reader->own_buffers);
    free(reader->slots);
    pthread_mutex_destroy(&reader->mutex);
    free(reader);
}

static void delete_capsule(PyObject *capsule) {
    reader_t *reader = PyCapsule_GetPointer(capsule, READER_CAPSULE);
    if (reader) {
        Py_BEGIN_ALLOW_THREADS
        release(reader);
        Py_END_ALLOW_THREADS
    }
}

/* --- Python surface ---------------------------------------------------------- */

static reader_t *get_reader(PyObject *capsule) {
    return PyCapsule_GetPointer(capsule, READER_CAPSULE);
}

/* reader(table_rows, shard_start, shard_end, columns, max_lookups, queue_depth, ids, weights,
 *        scales, control, ids_timeout_s, delay_s, check_early[, cache_rows]): the rank
 * reads the rows in [shard_start, shard_end) of the hash columns in the 24-bit mask ``columns``
 * (lookup i is column i % 24); the four buffers are addresses of host memory that outlives the
 * reader; check_early (debug) fails a step whose early ID differs from the GPU's. */
static PyObject *py_reader(PyObject *self, PyObject *args) {
    (void)self;
    long long table_rows, shard_start, shard_end, max_lookups;
    unsigned int columns;
    int depth;
    unsigned long long ids, weights, scales, control;
    double ids_timeout, delay;
    int check_early;
    long long cache_rows = PLE_DEFAULT_CACHE_ROWS;
    int pin_scales = -1;
    if (!PyArg_ParseTuple(args, "LLLILiKKKKddp|Li", &table_rows, &shard_start, &shard_end, &columns, &max_lookups,
                          &depth, &ids, &weights, &scales, &control, &ids_timeout, &delay, &check_early,
                          &cache_rows, &pin_scales))
        return NULL;
    if (table_rows <= 0 || shard_start < 0 || shard_end < shard_start || shard_end > table_rows ||
        !columns || (columns & ~PLE_ALL_COLUMNS) || cache_rows < 0 ||
        max_lookups <= 0 || max_lookups > UINT32_MAX || depth <= 0 || depth > 32768 || !ids ||
        !weights || !scales || !control || !(ids_timeout > 0) || delay < 0)
        return PyErr_Format(PyExc_ValueError, "invalid Engram reader geometry, buffers or times");
    reader_t *reader = calloc(1, sizeof(*reader));
    if (!reader) return PyErr_NoMemory();
    pthread_mutex_init(&reader->mutex, NULL);
    /* One whole-table source per plane: shard 0 spans every row. */
    int error = ple_plan_init(&reader->plan, table_rows, table_rows, shard_start, shard_end, columns, 256, 8,
                              max_lookups, cache_rows);
    if (error) {
        release(reader);
        return error == ENOMEM ? PyErr_NoMemory()
                               : PyErr_Format(PyExc_ValueError, "Engram row plan: %s", strerror(error));
    }
    if (pin_scales >= 0) reader->plan.pin_scales = pin_scales != 0;
    reader->ids = (const char *)(uintptr_t)ids;
    reader->weights = (char *)(uintptr_t)weights;
    reader->scales = (char *)(uintptr_t)scales;
    reader->control = (uint32_t *)(uintptr_t)control;
    reader->ids_timeout_ns = (uint64_t)(ids_timeout * 1e9);
    reader->delay_ns = (uint64_t)(delay * 1e9);
    reader->check_early = check_early != 0;
    size_t max_owned = reader->plan.max_owned_lookups;
    reader->late = malloc(max_owned * sizeof(*reader->late));
    reader->small_early_rows = max_owned < PLE_CACHE_MAX_LOOKUPS ? max_owned : PLE_CACHE_MAX_LOOKUPS;
    reader->small_early_weights = malloc(reader->small_early_rows * 256u);
    reader->small_early_scales = malloc(reader->small_early_rows * 8u);
    reader->prefetched_early = malloc(max_owned * sizeof(*reader->prefetched_early));
    if (!reader->late || !reader->small_early_weights || !reader->small_early_scales ||
        !reader->prefetched_early) {
        release(reader);
        return PyErr_NoMemory();
    }
    reader->slots_count = (unsigned)depth;
    reader->slots = calloc(reader->slots_count, sizeof(*reader->slots));
    reader->buffers = reader->slots_count <= PLE_SHARED_SLOTS ? get_shared_buffers() : NULL;
    if (!reader->buffers) {
        error = posix_memalign((void **)&reader->own_buffers, PLE_BLOCK,
                               (size_t)reader->slots_count * PLE_READ_MAX);
        reader->buffers = reader->own_buffers;
    }
    if (!reader->slots || error) {
        release(reader);
        return PyErr_NoMemory();
    }
    for (unsigned i = 0; i < reader->slots_count; i++)
        reader->slots[i].buffer = reader->buffers + (size_t)i * PLE_READ_MAX;
#ifdef IORING_SETUP_COOP_TASKRUN
    error = io_uring_queue_init(reader->slots_count, &reader->ring, IORING_SETUP_COOP_TASKRUN);
    if (error < 0)
#endif
    error = io_uring_queue_init(reader->slots_count, &reader->ring, 0);
    if (error < 0) {
        release(reader);
        return PyErr_Format(PyExc_RuntimeError,
                            "io_uring initialization failed: %s; enable io_uring in the kernel and "
                            "container policy",
                            strerror(-error));
    }
    reader->ring_ready = true;
    reader->iovecs = calloc(reader->slots_count, sizeof(*reader->iovecs));
    reader->free_slots = calloc(reader->slots_count, sizeof(*reader->free_slots));
    if (!reader->iovecs || !reader->free_slots) {
        release(reader);
        return PyErr_NoMemory();
    }
    for (unsigned i = 0; i < reader->slots_count; i++) {
        reader->iovecs[i].iov_base = reader->slots[i].buffer;
        reader->iovecs[i].iov_len = PLE_READ_MAX;
    }
    error = io_uring_register_buffers(&reader->ring, reader->iovecs, reader->slots_count);
    if (error < 0) {
        release(reader);
        return PyErr_Format(PyExc_RuntimeError,
                            "io_uring buffer registration failed: %s; raise the locked-memory limit "
                            "or reduce queue_depth",
                            strerror(-error));
    }
    PyObject *capsule = PyCapsule_New(reader, READER_CAPSULE, delete_capsule);
    if (!capsule) release(reader);
    return capsule;
}

/* add(reader, path, offset, scale): register the table's weight or scale plane. */
static PyObject *py_add(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule;
    const char *path;
    long long offset;
    int scale;
    if (!PyArg_ParseTuple(args, "OsLp", &capsule, &path, &offset, &scale)) return NULL;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    int error;
    failure_t failure = {{0}};
    Py_BEGIN_ALLOW_THREADS
    pthread_mutex_lock(&reader->mutex);
    if (__atomic_load_n(&reader->started, __ATOMIC_RELAXED)) {
        error = EBUSY;
    } else {
        reader->plan.failure.message[0] = 0;
        error = ple_add_source(&reader->plan, 0, path, offset, scale != 0, ple_register_files, reader);
        failure = reader->plan.failure;
        if (!error && !failure.message[0] && !reader->counted_active) {
            reader->counted_active = true;
            __atomic_add_fetch(&g_engram_active_readers, 1u, __ATOMIC_ACQ_REL);
        }
    }
    pthread_mutex_unlock(&reader->mutex);
    Py_END_ALLOW_THREADS
    if (error == EBUSY) return PyErr_Format(PyExc_RuntimeError, "Engram sources are fixed once steps run");
    if (failure.message[0]) return PyErr_Format(PyExc_RuntimeError, "%s", failure.message);
    if (error) return PyErr_Format(PyExc_ValueError, "Engram source: %s", strerror(error));
    Py_RETURN_NONE;
}

static bool extract_col_array(PyObject *obj, int64_t out[PLE_COLUMNS], bool *present) {
    if (obj == Py_None) {
        *present = false;
        return true;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS) < 0) return false;
    if (view.len != (Py_ssize_t)(PLE_COLUMNS * sizeof(int64_t))) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "Engram column map array must be %u int64 values", PLE_COLUMNS);
        return false;
    }
    memcpy(out, view.buf, PLE_COLUMNS * sizeof(int64_t));
    PyBuffer_Release(&view);
    *present = true;
    return true;
}

/* add_packed(reader, path, offset[, col_start, col_end, col_delta]): register a single-plane
 * 4 KiB-page-aligned (15 x 264B rows per 4096B page) row-interleaved source. */
static PyObject *py_add_packed(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule, *start_obj = Py_None, *end_obj = Py_None, *delta_obj = Py_None;
    const char *path;
    long long offset;
    if (!PyArg_ParseTuple(args, "OsL|OOO", &capsule, &path, &offset, &start_obj, &end_obj, &delta_obj))
        return NULL;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    int64_t col_start[PLE_COLUMNS] = {0}, col_end[PLE_COLUMNS] = {0}, col_delta[PLE_COLUMNS] = {0};
    bool has_start = false, has_end = false, has_delta = false;
    if (!extract_col_array(start_obj, col_start, &has_start) ||
        !extract_col_array(end_obj, col_end, &has_end) ||
        !extract_col_array(delta_obj, col_delta, &has_delta))
        return NULL;
    if (has_start != has_end || has_start != has_delta)
        return PyErr_Format(PyExc_ValueError, "Engram column map requires col_start, col_end and col_delta together");
    int error;
    failure_t failure = {{0}};
    Py_BEGIN_ALLOW_THREADS
    pthread_mutex_lock(&reader->mutex);
    if (__atomic_load_n(&reader->started, __ATOMIC_RELAXED)) {
        error = EBUSY;
    } else {
        reader->plan.failure.message[0] = 0;
        error = ple_add_packed_source(&reader->plan, 0, path, offset,
                                      has_start ? col_start : NULL,
                                      has_end ? col_end : NULL,
                                      has_delta ? col_delta : NULL,
                                      ple_register_files, reader);
        failure = reader->plan.failure;
        if (!error && !failure.message[0] && !reader->counted_active) {
            reader->counted_active = true;
            __atomic_add_fetch(&g_engram_active_readers, 1u, __ATOMIC_ACQ_REL);
        }
    }
    pthread_mutex_unlock(&reader->mutex);
    Py_END_ALLOW_THREADS
    if (error == EBUSY) return PyErr_Format(PyExc_RuntimeError, "Engram sources are fixed once steps run");
    if (failure.message[0]) return PyErr_Format(PyExc_RuntimeError, "%s", failure.message);
    if (error) return PyErr_Format(PyExc_ValueError, "Engram packed source: %s", strerror(error));
    Py_RETURN_NONE;
}

static bool pread_exact(int fd, char *buf, size_t len, off_t offset, failure_t *failure, const char *what) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, offset + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            system_error(failure, what);
            return false;
        }
        if (n == 0) {
            snprintf(failure->message, sizeof(failure->message), "%s: unexpected end of file", what);
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static bool pwrite_exact(int fd, const char *buf, size_t len, off_t offset, failure_t *failure, const char *what) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, buf + done, len - done, offset + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            system_error(failure, what);
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

/* pack_columns(weight_path, weight_offset, scale_path, scale_offset, out_path, col_starts, col_rows):
 * stream the owned columns' 256-byte E4M3 weights and 8-byte E8M0 scales into a 4 KiB-aligned
 * 15-row-per-page (15 * 264 = 3,960 B + 136 B padding per 4096 B page) file at out_path,
 * dropping OS page-cache pages after each chunk so unified memory stays free. */
static PyObject *py_pack_columns(PyObject *self, PyObject *args) {
    (void)self;
    const char *w_path, *s_path, *out_path;
    long long w_offset, s_offset;
    PyObject *starts_obj, *rows_obj;
    if (!PyArg_ParseTuple(args, "sLsLsOO", &w_path, &w_offset, &s_path, &s_offset, &out_path,
                          &starts_obj, &rows_obj))
        return NULL;
    if (w_offset < 0 || s_offset < 0)
        return PyErr_Format(PyExc_ValueError, "Engram source offsets must be non-negative");
    Py_buffer starts_view, rows_view;
    if (PyObject_GetBuffer(starts_obj, &starts_view, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(rows_obj, &rows_view, PyBUF_C_CONTIGUOUS) < 0) {
        PyBuffer_Release(&starts_view);
        return NULL;
    }
    if (starts_view.len <= 0 || starts_view.len != rows_view.len ||
        starts_view.len % (Py_ssize_t)sizeof(int64_t) != 0) {
        PyBuffer_Release(&starts_view);
        PyBuffer_Release(&rows_view);
        return PyErr_Format(PyExc_ValueError, "col_starts and col_rows must be equal-length non-empty int64 arrays");
    }
    size_t num_cols = (size_t)starts_view.len / sizeof(int64_t);
    int64_t *col_starts = malloc(num_cols * sizeof(int64_t));
    int64_t *col_rows = malloc(num_cols * sizeof(int64_t));
    if (!col_starts || !col_rows) {
        free(col_starts);
        free(col_rows);
        PyBuffer_Release(&starts_view);
        PyBuffer_Release(&rows_view);
        return PyErr_NoMemory();
    }
    memcpy(col_starts, starts_view.buf, num_cols * sizeof(int64_t));
    memcpy(col_rows, rows_view.buf, num_cols * sizeof(int64_t));
    PyBuffer_Release(&starts_view);
    PyBuffer_Release(&rows_view);

    size_t chunk_pages = 4096u;
    size_t chunk_rows = chunk_pages * PLE_PACKED_ROWS_PER_PAGE;
    char *w_buf = malloc(chunk_rows * 256u);
    char *s_buf = malloc(chunk_rows * 8u);
    char *p_buf = calloc(chunk_pages, PLE_BLOCK);
    size_t tmp_len = strlen(out_path) + 32u;
    char *tmp_path = malloc(tmp_len);
    if (!w_buf || !s_buf || !p_buf || !tmp_path) {
        free(col_starts);
        free(col_rows);
        free(w_buf);
        free(s_buf);
        free(p_buf);
        free(tmp_path);
        return PyErr_NoMemory();
    }
    snprintf(tmp_path, tmp_len, "%s.tmp.%d", out_path, (int)getpid());
    failure_t failure = {{0}};
    Py_BEGIN_ALLOW_THREADS
    int w_fd = open(w_path, O_RDONLY | O_CLOEXEC);
    int s_fd = open(s_path, O_RDONLY | O_CLOEXEC);
    int out_fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (w_fd < 0) system_error(&failure, "open weight source");
    else if (s_fd < 0) system_error(&failure, "open scale source");
    else if (out_fd < 0) system_error(&failure, "open packed output");
    off_t out_off = 0;
    size_t buffered_rows = 0;
    for (size_t c = 0; c < num_cols && !failure.message[0]; c++) {
        int64_t start = col_starts[c], rows = col_rows[c];
        if (start < 0 || rows < 0) {
            snprintf(failure.message, sizeof(failure.message), "negative column start or row count");
            break;
        }
        int64_t done = 0;
        while (done < rows && !failure.message[0]) {
            size_t space = chunk_rows - buffered_rows;
            size_t rem = (size_t)(rows - done);
            size_t n = rem > space ? space : rem;
            off_t w_off = (off_t)w_offset + (off_t)(start + done) * 256;
            off_t s_off = (off_t)s_offset + (off_t)(start + done) * 8;
            if (!pread_exact(w_fd, w_buf, n * 256u, w_off, &failure, "read weight column") ||
                !pread_exact(s_fd, s_buf, n * 8u, s_off, &failure, "read scale column"))
                break;
            for (size_t r = 0; r < n; r++) {
                size_t phys = buffered_rows + r;
                char *dst = p_buf + (phys / PLE_PACKED_ROWS_PER_PAGE) * PLE_BLOCK +
                            (phys % PLE_PACKED_ROWS_PER_PAGE) * PLE_PACKED_ROW_BYTES;
                memcpy(dst, w_buf + r * 256u, 256u);
                memcpy(dst + 256u, s_buf + r * 8u, 8u);
            }
            buffered_rows += n;
            (void)posix_fadvise(w_fd, w_off, (off_t)(n * 256u), POSIX_FADV_DONTNEED);
            (void)posix_fadvise(s_fd, s_off, (off_t)(n * 8u), POSIX_FADV_DONTNEED);
            if (buffered_rows == chunk_rows) {
                size_t write_len = chunk_pages * PLE_BLOCK;
                if (!pwrite_exact(out_fd, p_buf, write_len, out_off, &failure, "write packed column"))
                    break;
                (void)posix_fadvise(out_fd, out_off, (off_t)write_len, POSIX_FADV_DONTNEED);
                out_off += (off_t)write_len;
                buffered_rows = 0;
            }
            done += (int64_t)n;
        }
    }
    if (!failure.message[0] && buffered_rows > 0) {
        size_t tail_pages = (buffered_rows + PLE_PACKED_ROWS_PER_PAGE - 1u) / PLE_PACKED_ROWS_PER_PAGE;
        size_t last_page_rows = buffered_rows % PLE_PACKED_ROWS_PER_PAGE;
        if (last_page_rows > 0) {
            char *last_page = p_buf + (tail_pages - 1u) * PLE_BLOCK;
            memset(last_page + last_page_rows * PLE_PACKED_ROW_BYTES, 0,
                   PLE_BLOCK - last_page_rows * PLE_PACKED_ROW_BYTES);
        }
        size_t write_len = tail_pages * PLE_BLOCK;
        if (pwrite_exact(out_fd, p_buf, write_len, out_off, &failure, "write packed column tail")) {
            (void)posix_fadvise(out_fd, out_off, (off_t)write_len, POSIX_FADV_DONTNEED);
            out_off += (off_t)write_len;
        }
    }
    if (!failure.message[0]) {
        if (fsync(out_fd) != 0) system_error(&failure, "fsync packed output");
        else (void)posix_fadvise(out_fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (w_fd >= 0) close(w_fd);
    if (s_fd >= 0) close(s_fd);
    if (out_fd >= 0) close(out_fd);
    if (!failure.message[0]) {
        if (rename(tmp_path, out_path) != 0) system_error(&failure, "rename packed output");
    }
    if (failure.message[0]) unlink(tmp_path);
    Py_END_ALLOW_THREADS
    free(col_starts);
    free(col_rows);
    free(w_buf);
    free(s_buf);
    free(p_buf);
    free(tmp_path);
    if (failure.message[0]) return PyErr_Format(PyExc_RuntimeError, "%s", failure.message);
    Py_RETURN_NONE;
}

/* has_unknown(early): whether any int64 element of ``early`` equals UNKNOWN_ID. */
static PyObject *py_has_unknown(PyObject *self, PyObject *early_object) {
    (void)self;
    Py_buffer view;
    if (PyObject_GetBuffer(early_object, &view, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (view.len < 0 || view.len % (Py_ssize_t)sizeof(int64_t) != 0) {
        PyBuffer_Release(&view);
        return PyErr_Format(PyExc_ValueError, "Engram early IDs must be int64 values");
    }
    const int64_t *early = (const int64_t *)view.buf;
    size_t count = (size_t)view.len / sizeof(int64_t);
    bool found = false;
    for (size_t i = 0; i < count; i++) {
        if (early[i] == UNKNOWN_ID) {
            found = true;
            break;
        }
    }
    PyBuffer_Release(&view);
    return PyBool_FromLong(found);
}

/* submit(reader, sequence, count, wait_s, early, has_unknown): queue one step behind every
 * step already queued. ``early`` is None or ``count`` int64 IDs the host hashed
 * (UNKNOWN_ID where only the GPU knows the ID), copied here. Returns at once unless
 * the queue is full; then it waits for space, without the GIL. */
static PyObject *py_submit(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule, *early_object = Py_None;
    unsigned int sequence, count;
    double wait;
    int has_unknown_arg = -1;
    int is_prefill_arg = -1;
    if (!PyArg_ParseTuple(args, "OIId|Oii", &capsule, &sequence, &count, &wait, &early_object,
                          &has_unknown_arg, &is_prefill_arg))
        return NULL;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    if (count > reader->plan.max_lookups)
        return PyErr_Format(PyExc_ValueError, "Engram step of %u lookups exceeds the reader's capacity", count);
    int64_t *early = NULL;
    bool has_unknown = true;
    if (early_object != Py_None) {
        Py_buffer view;
        if (PyObject_GetBuffer(early_object, &view, PyBUF_C_CONTIGUOUS) < 0) return NULL;
        if (view.len != (Py_ssize_t)count * (Py_ssize_t)sizeof(int64_t)) {
            PyBuffer_Release(&view);
            return PyErr_Format(PyExc_ValueError, "Engram early IDs must be %u int64 values", count);
        }
        early = malloc((size_t)count * sizeof(*early) + 1);
        if (!early) {
            PyBuffer_Release(&view);
            return PyErr_NoMemory();
        }
        memcpy(early, view.buf, (size_t)count * sizeof(*early));
        PyBuffer_Release(&view);
        if (has_unknown_arg >= 0) {
            has_unknown = has_unknown_arg != 0;
        } else {
            has_unknown = false;
            for (uint32_t i = 0; i < count && !has_unknown; i++) has_unknown = early[i] == UNKNOWN_ID;
        }
    }
    const char *problem = NULL;
    failure_t failure = {{0}};
    Py_BEGIN_ALLOW_THREADS
    struct timespec deadline;
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    deadline.tv_sec += (time_t)wait;
    deadline.tv_nsec += (long)((wait - (double)(time_t)wait) * 1e9);
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&queue.mutex);
    for (;;) {
        pthread_mutex_lock(&reader->mutex);
        failure = reader->failure;
        pthread_mutex_unlock(&reader->mutex);
        if (failure.message[0] || queue.fg_tail - queue.fg_head < QUEUE) break;
        if (pthread_cond_timedwait(&queue.space, &queue.mutex, &deadline) == ETIMEDOUT) break;
    }
    if (!failure.message[0]) {
        if (queue.fg_tail - queue.fg_head >= QUEUE) {
            problem = "Engram readers fell more than 64 steps behind";
        } else if (!queue.started) {
            pthread_t thread;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&thread, &attr, worker_main, NULL)) problem = "Engram reader thread did not start";
            else queue.started = true;
            pthread_attr_destroy(&attr);
        }
        if (!problem) {
            __atomic_store_n(&reader->started, true, __ATOMIC_RELAXED);
            queue.fg_jobs[queue.fg_tail % QUEUE] = (job_t){
                reader,
                {sequence, count, early, has_unknown, false, false, is_prefill_arg >= 0, is_prefill_arg > 0}
            };
            early = NULL;
            queue.fg_tail++;
            __atomic_add_fetch(&g_urgent_steps, 1u, __ATOMIC_RELEASE);
            reader->pending++;
            pthread_cond_signal(&queue.wake);
        }
    }
    pthread_mutex_unlock(&queue.mutex);
    Py_END_ALLOW_THREADS
    free(early); /* not queued */
    if (failure.message[0]) return PyErr_Format(PyExc_RuntimeError, "%s", failure.message);
    if (problem) return PyErr_Format(PyExc_RuntimeError, "%s", problem);
    Py_RETURN_NONE;
}

/* trim(reader): after the steps queued so far, give back the memory that only large steps
 * use. Skipped when the worker has nothing to give back yet or is far behind. */
static PyObject *py_trim(PyObject *self, PyObject *capsule) {
    (void)self;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    pthread_mutex_lock(&queue.mutex);
    if (queue.started && queue.bg_tail - queue.bg_head < QUEUE) {
        queue.bg_jobs[queue.bg_tail % QUEUE] = (job_t){reader, {0, 0, NULL, false, false, true, false, false}};
        queue.bg_tail++;
        reader->pending++;
        pthread_cond_signal(&queue.wake);
    }
    pthread_mutex_unlock(&queue.mutex);
    Py_RETURN_NONE;
}

/* prefetch(reader, ids, wait_s): queue a background cache warm-up for ``ids`` (contiguous
 * int64 buffer) without advancing or touching the GPU step buffers or control block. */
static PyObject *py_prefetch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule, *ids_object;
    double wait = 60.0;
    if (!PyArg_ParseTuple(args, "OO|d", &capsule, &ids_object, &wait)) return NULL;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    Py_buffer view;
    if (PyObject_GetBuffer(ids_object, &view, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (view.len < 0 || view.len % (Py_ssize_t)sizeof(int64_t) != 0) {
        PyBuffer_Release(&view);
        return PyErr_Format(PyExc_ValueError, "Engram prefetch IDs must be int64 values");
    }
    size_t total = (size_t)view.len / sizeof(int64_t);
    if (total == 0 || !reader->plan.cache_sets) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    if (total > reader->plan.max_lookups) {
        PyBuffer_Release(&view);
        return PyErr_Format(PyExc_ValueError, "Engram prefetch of %zu lookups exceeds capacity", total);
    }
    int64_t *early = malloc(total * sizeof(*early));
    if (!early) {
        PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    memcpy(early, view.buf, total * sizeof(*early));
    PyBuffer_Release(&view);

    const char *problem = NULL;
    failure_t failure = {{0}};
    Py_BEGIN_ALLOW_THREADS
    (void)wait;
    pthread_mutex_lock(&queue.mutex);
    pthread_mutex_lock(&reader->mutex);
    failure = reader->failure;
    pthread_mutex_unlock(&reader->mutex);
    if (!failure.message[0] && queue.bg_tail - queue.bg_head < QUEUE) {
        if (!queue.started) {
            pthread_t thread;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&thread, &attr, worker_main, NULL)) problem = "Engram reader thread did not start";
            else queue.started = true;
            pthread_attr_destroy(&attr);
        }
        if (!problem) {
            __atomic_store_n(&reader->started, true, __ATOMIC_RELAXED);
            queue.bg_jobs[queue.bg_tail % QUEUE] = (job_t){
                reader,
                {0, (uint32_t)total, early, false, true, false, false, false}
            };
            early = NULL;
            queue.bg_tail++;
            reader->pending++;
            pthread_cond_signal(&queue.wake);
        }
    }
    pthread_mutex_unlock(&queue.mutex);
    Py_END_ALLOW_THREADS
    free(early);
    if (failure.message[0]) return PyErr_Format(PyExc_RuntimeError, "%s", failure.message);
    if (problem) return PyErr_Format(PyExc_RuntimeError, "%s", problem);
    Py_RETURN_NONE;
}

/* status(reader): the first failure (or None) and the worker's counters. */
static PyObject *py_status(PyObject *self, PyObject *capsule) {
    (void)self;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    failure_t failure;
    uint64_t steps, lookups, queued, early, fadvise_bytes, early_prefetched, prefetches, prefetch_failures;
    uint64_t cache_hits, cache_misses, read_calls, unique_blocks, read_bytes;
    double ids_wait, read, consumed_wait, early_read;
    Py_BEGIN_ALLOW_THREADS
    pthread_mutex_lock(&queue.mutex);
    queued = reader->pending;
    pthread_mutex_unlock(&queue.mutex);
    pthread_mutex_lock(&reader->mutex);
    failure = reader->failure;
    steps = reader->steps_done;
    lookups = reader->lookups_done;
    ids_wait = reader->ids_wait_seconds;
    read = reader->read_seconds;
    early = reader->early_lookups;
    fadvise_bytes = reader->fadvise_bytes;
    early_prefetched = reader->early_prefetched_steps;
    prefetches = reader->prefetch_steps;
    prefetch_failures = reader->prefetch_failures;
    cache_hits = reader->plan.cache_hits;
    cache_misses = reader->plan.cache_misses;
    read_calls = reader->total_read_calls;
    unique_blocks = reader->total_unique_blocks;
    read_bytes = reader->total_read_bytes;
    consumed_wait = reader->consumed_wait_seconds;
    early_read = reader->early_read_seconds;
    pthread_mutex_unlock(&reader->mutex);
    Py_END_ALLOW_THREADS
    PyObject *message = failure.message[0] ? PyUnicode_FromString(failure.message) : Py_NewRef(Py_None);
    if (!message) return NULL;
    unsigned l2_kib = __atomic_load_n(&worker_l2_kib, __ATOMIC_RELAXED);
    PyObject *result = Py_BuildValue(
        "{s:N,s:K,s:K,s:K,s:K,s:K,s:d,s:d,s:d,s:d,s:I,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "failure", message, "steps", (unsigned long long)steps, "lookups", (unsigned long long)lookups,
        "early_lookups", (unsigned long long)early, "queued", (unsigned long long)queued,
        "fadvise_bytes", (unsigned long long)fadvise_bytes, "ids_wait_seconds", ids_wait,
        "read_seconds", read, "consumed_wait_seconds", consumed_wait,
        "early_read_seconds", early_read, "worker_l2_kib", l2_kib,
        "early_prefetched_steps", (unsigned long long)early_prefetched,
        "prefetch_steps", (unsigned long long)prefetches,
        "prefetch_failures", (unsigned long long)prefetch_failures,
        "cache_hits", (unsigned long long)cache_hits,
        "cache_misses", (unsigned long long)cache_misses,
        "read_calls", (unsigned long long)read_calls,
        "unique_blocks", (unsigned long long)unique_blocks,
        "read_bytes", (unsigned long long)read_bytes);
    return result;
}

static PyObject *py_demand_io_flag_ptr(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromUnsignedLongLong((unsigned long long)(uintptr_t)&g_engram_demand_io);
}

static PyObject *py_active_readers_flag_ptr(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromUnsignedLongLong((unsigned long long)(uintptr_t)&g_engram_active_readers);
}

static PyObject *py_has_active_demand_io(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyBool_FromLong(__atomic_load_n(&g_engram_demand_io, __ATOMIC_ACQUIRE) != 0u);
}

static PyObject *py_active_reader_count(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromUnsignedLong(
        (unsigned long)__atomic_load_n(&g_engram_active_readers, __ATOMIC_ACQUIRE)
    );
}

/* pause_timeout(reader): suspend wait_for_gpu's timeout clock (nestable). */
static PyObject *py_pause_timeout(PyObject *self, PyObject *capsule) {
    (void)self;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    __atomic_add_fetch(&reader->timeout_pause_depth, 1u, __ATOMIC_ACQ_REL);
    Py_RETURN_NONE;
}

/* resume_timeout(reader): resume wait_for_gpu's timeout clock after pause_timeout. */
static PyObject *py_resume_timeout(PyObject *self, PyObject *capsule) {
    (void)self;
    reader_t *reader = get_reader(capsule);
    if (!reader) return NULL;
    uint32_t cur = __atomic_load_n(&reader->timeout_pause_depth, __ATOMIC_ACQUIRE);
    while (cur > 0u) {
        if (__atomic_compare_exchange_n(&reader->timeout_pause_depth, &cur, cur - 1u, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            break;
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"reader", py_reader, METH_VARARGS, NULL},
    {"add", py_add, METH_VARARGS, NULL},
    {"add_packed", py_add_packed, METH_VARARGS, NULL},
    {"pack_columns", py_pack_columns, METH_VARARGS, NULL},
    {"has_unknown", py_has_unknown, METH_O, NULL},
    {"submit", py_submit, METH_VARARGS, NULL},
    {"prefetch", py_prefetch, METH_VARARGS, NULL},
    {"trim", py_trim, METH_O, NULL},
    {"pause_timeout", py_pause_timeout, METH_O, NULL},
    {"resume_timeout", py_resume_timeout, METH_O, NULL},
    {"status", py_status, METH_O, NULL},
    {"demand_io_flag_ptr", py_demand_io_flag_ptr, METH_NOARGS, NULL},
    {"active_readers_flag_ptr", py_active_readers_flag_ptr, METH_NOARGS, NULL},
    {"has_active_demand_io", py_has_active_demand_io, METH_NOARGS, NULL},
    {"active_reader_count", py_active_reader_count, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, .m_name = "_engram_rows_reader", .m_size = -1, .m_methods = methods,
};

PyMODINIT_FUNC PyInit__engram_rows_reader(void) {
    pthread_once(&queue_once, queue_init);
    PyObject *result = PyModule_Create(&module);
    if (!result) return NULL;
    if (PyModule_AddIntConstant(result, "ABI_VERSION", ABI_VERSION) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_IDS_SEQ", CTRL_IDS_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_CONSUMED_SEQ", CTRL_CONSUMED_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_ROWS_SEQ", CTRL_ROWS_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_TIMEOUT_US", CTRL_TIMEOUT_US) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_WAITED_US", CTRL_WAITED_US) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_FAILED_SEQ", CTRL_FAILED_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_SEEN_SEQ", CTRL_SEEN_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_PHASE", CTRL_PHASE) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_PHASE_SEQ", CTRL_PHASE_SEQ) < 0 ||
        PyModule_AddIntConstant(result, "CTRL_WORDS", CTRL_WORDS) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
