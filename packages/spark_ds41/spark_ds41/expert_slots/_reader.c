/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Role-major O_DIRECT + io_uring (IORING_OP_READ_FIXED) reader for routed MoE
 * expert slots on unified-memory SM121 (GB10).
 *
 * Each expert's 4 KiB-aligned record in the layer pack file is laid out in two
 * contiguous role slabs:
 *   1. Role 0 (w13 / gate_up_proj):
 *      - w13_tiles (multiple of 8 KiB = 2 x 4 KiB pages)
 *      - w13_meta  (codes13 + optional tail13 + base13, padded to 4 KiB)
 *   2. Role 1 (w2 / down_proj):
 *      - w2_tiles  (multiple of 8 KiB = 2 x 4 KiB pages)
 *      - w2_meta   (codes2 + optional tail2 + base2, padded to 4 KiB)
 *
 * Dynamic slot regions of w13_tiles and w2_tiles (allocated via cudaHostAlloc /
 * pin_memory and mapped zero-copy into the GPU address space) are registered
 * with io_uring_register_buffers as per-slot fixed buffers alongside a 4 KiB-
 * aligned metadata staging buffer. On a slot miss (or cross-layer router
 * lookahead prefetch), submit_reads() queues all w13 SQEs ahead of all w2 SQEs
 * in one io_uring_submit() call. wait_role(ROLE_W13) reaps until all w13 reads
 * finish so the GPU can launch gate_up_proj and SwiGLU immediately while the
 * NVMe link transfers w2 in parallel; wait_role(ROLE_W2) reaps the remaining
 * w2 CQEs before down_proj launches.
 */
#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define READER_CAPSULE "vllm.expert_slots.reader"
#define ABI_VERSION 1
#define RING_DEPTH 1024u
#define PACK_HEADER_BYTES 4096u

#define COORD_RING_DEPTH 256u
#define COORD_PIECE_BYTES (2u * 1024u * 1024u)
#define COORD_MAX_INFLIGHT 16u
#define COORD_MAX_PRED_INFLIGHT 8u
#define COORD_MAX_PIECES 32u
#define COORD_MAX_FILES 256u
#define COORD_MAX_BUFS 1024u
#define COORD_MAX_REG_CHUNKS 8u
#define COORD_MAX_CHUNK_BYTES (512ull * 1024ull * 1024ull)
#define COORD_WAKE_TAG 0xFFFFFFFFFFFFFFFFull

enum {
    KIND_W13_TILES = 1u,
    KIND_W13_META = 2u,
    KIND_W2_TILES = 3u,
    KIND_W2_META = 4u
};

enum {
    ROLE_W13 = 0,
    ROLE_W2 = 1,
    ROLE_ALL = 2
};

typedef struct {
    int fd;
    bool o_direct;
    bool ring_ready;
    bool buffers_registered;
    bool files_registered;
    struct io_uring ring;
    struct iovec *iovecs;
    unsigned iovec_count;

    unsigned num_experts;
    unsigned static_slots;
    unsigned dynamic_slots;

    size_t w13_tiles_slot_bytes;
    size_t w13_codes_slot_bytes;
    size_t w13_tails_slot_bytes;
    size_t w13_base_slot_bytes;
    size_t w13_meta_aligned_bytes;
    size_t w13_role_bytes;

    size_t w2_tiles_slot_bytes;
    size_t w2_codes_slot_bytes;
    size_t w2_tails_slot_bytes;
    size_t w2_base_slot_bytes;
    size_t w2_meta_aligned_bytes;
    size_t w2_role_bytes;

    size_t expert_stride;
    size_t meta_slot_stride;
    size_t header_bytes;

    char *w13_tiles_base;
    char *w13_codes_base;
    char *w13_tails_base;
    char *w13_base_base;

    char *w2_tiles_base;
    char *w2_codes_base;
    char *w2_tails_base;
    char *w2_base_base;

    char *meta_staging;

    unsigned pending_w13;
    unsigned pending_w2;

    uint64_t total_bytes_read;
    uint64_t w13_bytes_read;
    uint64_t w2_bytes_read;
    uint64_t w13_wait_ns;
    uint64_t w2_wait_ns;
    uint64_t submissions;
    uint64_t experts_loaded;
    uint64_t lba_ordered_submissions;
    uint64_t contiguous_slot_pairs;

    int coord_err;
    char coord_err_msg[256];
    bool coord_registered;
    int coord_file_idx;
    unsigned coord_w13_slots_per_chunk;
    unsigned coord_w13_num_chunks;
    int coord_w13_buf_idx[COORD_MAX_REG_CHUNKS];
    unsigned coord_w2_slots_per_chunk;
    unsigned coord_w2_num_chunks;
    int coord_w2_buf_idx[COORD_MAX_REG_CHUNKS];
    int coord_meta_buf_idx;
} expert_slot_reader_t;

typedef struct coord_job coord_job_t;

enum {
    PIECE_QUEUED = 0,
    PIECE_INFLIGHT = 1,
    PIECE_DONE = 2,
    PIECE_CANCELED = 3
};

typedef struct {
    coord_job_t *job;
    void *buf;
    size_t nbytes;
    off_t offset;
    unsigned kind;
    unsigned state;
    bool was_pred;
    int buf_idx;
} coord_piece_t;

struct coord_job {
    expert_slot_reader_t *r;
    int32_t expert;
    unsigned dyn_slot;
    bool is_pred;
    bool abandoned;
    unsigned num_pieces;
    unsigned w13_end;
    unsigned next_w13;
    unsigned next_w2;
    unsigned rem_w13;
    unsigned rem_w2;
    unsigned inflight;
    coord_piece_t pieces[COORD_MAX_PIECES];
    struct coord_job *prev;
    struct coord_job *next;
};

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool initialized;
    bool shutdown;
    int wake_efd;
    uint64_t wake_buf;
    bool wake_armed;
    struct io_uring ring;
    pthread_t worker;
    bool files_sparse;
    bool buffers_sparse;
    bool file_used[COORD_MAX_FILES];
    bool buf_used[COORD_MAX_BUFS];
    unsigned registered_buf_count;
    unsigned total_inflight;
    unsigned pred_inflight;
    coord_job_t *jobs_head;
    coord_job_t *jobs_tail;
    uint64_t pieces_demand;
    uint64_t pieces_pred;
    uint64_t pieces_canceled;
    uint64_t jobs_promoted;
    uint64_t jobs_abandoned;
    uint64_t jobs_landed_hit;
} coord_t;

static coord_t g_coord = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
    .initialized = false,
    .shutdown = false,
    .wake_efd = -1,
};

static void coord_detach_reader(expert_slot_reader_t *r);

typedef struct {
    int32_t expert;
    int32_t dyn_slot;
} expert_slot_req_t;

static int cmp_expert_slot_req(const void *a, const void *b) {
    const expert_slot_req_t *ra = (const expert_slot_req_t *)a;
    const expert_slot_req_t *rb = (const expert_slot_req_t *)b;
    if (ra->expert != rb->expert) {
        return (ra->expert < rb->expert) ? -1 : 1;
    }
    if (ra->dyn_slot != rb->dyn_slot) {
        return (ra->dyn_slot < rb->dyn_slot) ? -1 : 1;
    }
    return 0;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void scatter_w13_meta(expert_slot_reader_t *r, unsigned d) {
    const char *src = r->meta_staging + (size_t)d * r->meta_slot_stride;
    memcpy(r->w13_codes_base + (size_t)d * r->w13_codes_slot_bytes, src, r->w13_codes_slot_bytes);
    src += r->w13_codes_slot_bytes;
    if (r->w13_tails_base != NULL && r->w13_tails_slot_bytes > 0) {
        memcpy(r->w13_tails_base + (size_t)d * r->w13_tails_slot_bytes, src, r->w13_tails_slot_bytes);
        src += r->w13_tails_slot_bytes;
    }
    memcpy(r->w13_base_base + (size_t)d * r->w13_base_slot_bytes, src, r->w13_base_slot_bytes);
}

static void scatter_w2_meta(expert_slot_reader_t *r, unsigned d) {
    const char *src =
        r->meta_staging + (size_t)d * r->meta_slot_stride + r->w13_meta_aligned_bytes;
    memcpy(r->w2_codes_base + (size_t)d * r->w2_codes_slot_bytes, src, r->w2_codes_slot_bytes);
    src += r->w2_codes_slot_bytes;
    if (r->w2_tails_base != NULL && r->w2_tails_slot_bytes > 0) {
        memcpy(r->w2_tails_base + (size_t)d * r->w2_tails_slot_bytes, src, r->w2_tails_slot_bytes);
        src += r->w2_tails_slot_bytes;
    }
    memcpy(r->w2_base_base + (size_t)d * r->w2_base_slot_bytes, src, r->w2_base_slot_bytes);
}

static int reap_one_cqe(expert_slot_reader_t *r, char *err_buf, size_t err_cap) {
    struct io_uring_cqe *cqe = NULL;
    int ret = io_uring_wait_cqe(&r->ring, &cqe);
    while (ret == -EINTR) {
        ret = io_uring_wait_cqe(&r->ring, &cqe);
    }
    if (ret < 0) {
        snprintf(err_buf, err_cap, "io_uring_wait_cqe failed: %s", strerror(-ret));
        return -1;
    }
    int32_t res = cqe->res;
    uint64_t tag = cqe->user_data;
    io_uring_cqe_seen(&r->ring, cqe);

    unsigned kind = (unsigned)(tag >> 32);
    unsigned d = (unsigned)(tag & 0xFFFFFFFFu);
    if (res < 0) {
        snprintf(
            err_buf,
            err_cap,
            "io_uring read failed (kind=%u, slot=%u): %s",
            kind,
            d,
            strerror(-res)
        );
        if (kind == KIND_W13_TILES || kind == KIND_W13_META) {
            if (r->pending_w13 > 0) r->pending_w13--;
        } else {
            if (r->pending_w2 > 0) r->pending_w2--;
        }
        return -1;
    }

    size_t expected = 0;
    if (kind == KIND_W13_TILES) {
        expected = r->w13_tiles_slot_bytes;
        if (r->pending_w13 > 0) r->pending_w13--;
        r->w13_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W13_META) {
        expected = r->w13_meta_aligned_bytes;
        scatter_w13_meta(r, d);
        if (r->pending_w13 > 0) r->pending_w13--;
        r->w13_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W2_TILES) {
        expected = r->w2_tiles_slot_bytes;
        if (r->pending_w2 > 0) r->pending_w2--;
        r->w2_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W2_META) {
        expected = r->w2_meta_aligned_bytes;
        scatter_w2_meta(r, d);
        if (r->pending_w2 > 0) r->pending_w2--;
        r->w2_bytes_read += (uint64_t)res;
    } else {
        snprintf(err_buf, err_cap, "unknown io_uring tag kind=%u", kind);
        return -1;
    }

    r->total_bytes_read += (uint64_t)res;
    if ((size_t)res != expected) {
        snprintf(
            err_buf,
            err_cap,
            "short io_uring read (kind=%u, slot=%u): got %d bytes, expected %zu",
            kind,
            d,
            res,
            expected
        );
        return -1;
    }
    return 0;
}

static void prep_slot_sqe(
    expert_slot_reader_t *r,
    struct io_uring_sqe *sqe,
    void *buf,
    size_t nbytes,
    off_t offset,
    unsigned buf_index,
    uint64_t user_data
) {
    int fd = r->files_registered ? 0 : r->fd;
    if (r->buffers_registered) {
        io_uring_prep_read_fixed(sqe, fd, buf, (unsigned)nbytes, offset, (int)buf_index);
    } else {
        io_uring_prep_read(sqe, fd, buf, (unsigned)nbytes, offset);
    }
    if (r->files_registered) {
        sqe->flags |= IOSQE_FIXED_FILE;
    }
    sqe->user_data = user_data;
}

static void reader_close(expert_slot_reader_t *r) {
    if (r == NULL) {
        return;
    }
    coord_detach_reader(r);
    if (r->ring_ready) {
        char err_buf[256];
        while (r->pending_w13 > 0 || r->pending_w2 > 0) {
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                break;
            }
        }
        if (r->buffers_registered) {
            io_uring_unregister_buffers(&r->ring);
            r->buffers_registered = false;
        }
        if (r->files_registered) {
            io_uring_unregister_files(&r->ring);
            r->files_registered = false;
        }
        io_uring_queue_exit(&r->ring);
        r->ring_ready = false;
    }
    if (r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
    free(r->iovecs);
    r->iovecs = NULL;
}

static void capsule_destructor(PyObject *capsule) {
    expert_slot_reader_t *r =
        (expert_slot_reader_t *)PyCapsule_GetPointer(capsule, READER_CAPSULE);
    if (r != NULL) {
        reader_close(r);
        free(r);
    }
}

static expert_slot_reader_t *get_reader(PyObject *capsule) {
    expert_slot_reader_t *r =
        (expert_slot_reader_t *)PyCapsule_GetPointer(capsule, READER_CAPSULE);
    if (r == NULL) {
        return NULL;
    }
    if (!r->ring_ready || r->fd < 0) {
        PyErr_SetString(PyExc_RuntimeError, "expert slot reader is closed");
        return NULL;
    }
    return r;
}

static PyObject *py_open_reader(PyObject *self, PyObject *args) {
    (void)self;
    const char *path = NULL;
    unsigned num_experts = 0;
    unsigned static_slots = 0;
    unsigned dynamic_slots = 0;

    unsigned long long w13_tiles_ptr = 0;
    Py_ssize_t w13_tiles_slot_bytes = 0;
    unsigned long long w13_codes_ptr = 0;
    Py_ssize_t w13_codes_slot_bytes = 0;
    unsigned long long w13_tails_ptr = 0;
    Py_ssize_t w13_tails_slot_bytes = 0;
    unsigned long long w13_base_ptr = 0;
    Py_ssize_t w13_base_slot_bytes = 0;
    Py_ssize_t w13_meta_aligned_bytes = 0;

    unsigned long long w2_tiles_ptr = 0;
    Py_ssize_t w2_tiles_slot_bytes = 0;
    unsigned long long w2_codes_ptr = 0;
    Py_ssize_t w2_codes_slot_bytes = 0;
    unsigned long long w2_tails_ptr = 0;
    Py_ssize_t w2_tails_slot_bytes = 0;
    unsigned long long w2_base_ptr = 0;
    Py_ssize_t w2_base_slot_bytes = 0;
    Py_ssize_t w2_meta_aligned_bytes = 0;

    unsigned long long meta_staging_ptr = 0;

    if (!PyArg_ParseTuple(
            args,
            "sIIIKnKnKnKnnKnKnKnKnnK",
            &path,
            &num_experts,
            &static_slots,
            &dynamic_slots,
            &w13_tiles_ptr,
            &w13_tiles_slot_bytes,
            &w13_codes_ptr,
            &w13_codes_slot_bytes,
            &w13_tails_ptr,
            &w13_tails_slot_bytes,
            &w13_base_ptr,
            &w13_base_slot_bytes,
            &w13_meta_aligned_bytes,
            &w2_tiles_ptr,
            &w2_tiles_slot_bytes,
            &w2_codes_ptr,
            &w2_codes_slot_bytes,
            &w2_tails_ptr,
            &w2_tails_slot_bytes,
            &w2_base_ptr,
            &w2_base_slot_bytes,
            &w2_meta_aligned_bytes,
            &meta_staging_ptr
        )) {
        return NULL;
    }

    expert_slot_reader_t *r = (expert_slot_reader_t *)calloc(1, sizeof(*r));
    if (r == NULL) {
        return PyErr_NoMemory();
    }
    r->fd = -1;
    r->num_experts = num_experts;
    r->static_slots = static_slots;
    r->dynamic_slots = dynamic_slots;

    r->w13_tiles_slot_bytes = (size_t)w13_tiles_slot_bytes;
    r->w13_codes_slot_bytes = (size_t)w13_codes_slot_bytes;
    r->w13_tails_slot_bytes = (size_t)w13_tails_slot_bytes;
    r->w13_base_slot_bytes = (size_t)w13_base_slot_bytes;
    r->w13_meta_aligned_bytes = (size_t)w13_meta_aligned_bytes;
    r->w13_role_bytes = r->w13_tiles_slot_bytes + r->w13_meta_aligned_bytes;

    r->w2_tiles_slot_bytes = (size_t)w2_tiles_slot_bytes;
    r->w2_codes_slot_bytes = (size_t)w2_codes_slot_bytes;
    r->w2_tails_slot_bytes = (size_t)w2_tails_slot_bytes;
    r->w2_base_slot_bytes = (size_t)w2_base_slot_bytes;
    r->w2_meta_aligned_bytes = (size_t)w2_meta_aligned_bytes;
    r->w2_role_bytes = r->w2_tiles_slot_bytes + r->w2_meta_aligned_bytes;

    r->expert_stride = r->w13_role_bytes + r->w2_role_bytes;
    r->meta_slot_stride = r->w13_meta_aligned_bytes + r->w2_meta_aligned_bytes;

    r->w13_tiles_base = (char *)(uintptr_t)w13_tiles_ptr;
    r->w13_codes_base = (char *)(uintptr_t)w13_codes_ptr;
    r->w13_tails_base = w13_tails_ptr ? (char *)(uintptr_t)w13_tails_ptr : NULL;
    r->w13_base_base = (char *)(uintptr_t)w13_base_ptr;

    r->w2_tiles_base = (char *)(uintptr_t)w2_tiles_ptr;
    r->w2_codes_base = (char *)(uintptr_t)w2_codes_ptr;
    r->w2_tails_base = w2_tails_ptr ? (char *)(uintptr_t)w2_tails_ptr : NULL;
    r->w2_base_base = (char *)(uintptr_t)w2_base_ptr;

    r->meta_staging = (char *)(uintptr_t)meta_staging_ptr;

    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
        r->fd = fd;
        r->o_direct = true;
    } else if (errno == EINVAL) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
            free(r);
            return NULL;
        }
        r->fd = fd;
        r->o_direct = false;
    } else {
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
        free(r);
        return NULL;
    }

    struct stat st;
    r->header_bytes = 0;
    if (fstat(r->fd, &st) == 0) {
        size_t body_bytes = (size_t)r->num_experts * r->expert_stride;
        if ((size_t)st.st_size == (size_t)PACK_HEADER_BYTES + body_bytes) {
            r->header_bytes = (size_t)PACK_HEADER_BYTES;
        }
    }

    int ret = io_uring_queue_init(RING_DEPTH, &r->ring, 0);
    if (ret < 0) {
        close(r->fd);
        free(r);
        errno = -ret;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    r->ring_ready = true;

    if (io_uring_register_files(&r->ring, &r->fd, 1) == 0) {
        r->files_registered = true;
    }

    if (dynamic_slots > 0) {
        unsigned iov_count = 2u * dynamic_slots + 1u;
        r->iovecs = (struct iovec *)calloc(iov_count, sizeof(struct iovec));
        if (r->iovecs == NULL) {
            reader_close(r);
            free(r);
            return PyErr_NoMemory();
        }
        r->iovec_count = iov_count;
        for (unsigned d = 0; d < dynamic_slots; d++) {
            r->iovecs[d].iov_base = r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes;
            r->iovecs[d].iov_len = r->w13_tiles_slot_bytes;
            r->iovecs[dynamic_slots + d].iov_base =
                r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes;
            r->iovecs[dynamic_slots + d].iov_len = r->w2_tiles_slot_bytes;
        }
        r->iovecs[2u * dynamic_slots].iov_base = r->meta_staging;
        r->iovecs[2u * dynamic_slots].iov_len = (size_t)dynamic_slots * r->meta_slot_stride;

        if (io_uring_register_buffers(&r->ring, r->iovecs, iov_count) == 0) {
            r->buffers_registered = true;
        }
    }

    PyObject *cap = PyCapsule_New(r, READER_CAPSULE, capsule_destructor);
    if (cap == NULL) {
        reader_close(r);
        free(r);
        return NULL;
    }
    return cap;
}

static PyObject *py_submit_reads(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_buffer experts_buf = {0};
    Py_buffer slots_buf = {0};

    if (!PyArg_ParseTuple(
            args, "Oy*y*", &capsule, &experts_buf, &slots_buf
        )) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        return NULL;
    }

    if (experts_buf.len != slots_buf.len || (experts_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0) {
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyErr_SetString(PyExc_ValueError, "experts and dyn_slots must be equal-length int32 buffers");
        return NULL;
    }

    unsigned count = (unsigned)(experts_buf.len / (Py_ssize_t)sizeof(int32_t));
    const int32_t *experts = (const int32_t *)experts_buf.buf;
    const int32_t *dyn_slots = (const int32_t *)slots_buf.buf;

    expert_slot_req_t *reqs = NULL;
    if (count > 0) {
        reqs = (expert_slot_req_t *)malloc((size_t)count * sizeof(expert_slot_req_t));
        if (reqs == NULL) {
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            return PyErr_NoMemory();
        }
    }
    for (unsigned i = 0; i < count; i++) {
        if (experts[i] < 0 || (unsigned)experts[i] >= r->num_experts) {
            free(reqs);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            PyErr_Format(PyExc_ValueError, "expert id %d out of range 0..%u", experts[i], r->num_experts);
            return NULL;
        }
        if (dyn_slots[i] < 0 || (unsigned)dyn_slots[i] >= r->dynamic_slots) {
            free(reqs);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            PyErr_Format(PyExc_ValueError, "dynamic slot %d out of range 0..%u", dyn_slots[i], r->dynamic_slots);
            return NULL;
        }
        reqs[i].expert = experts[i];
        reqs[i].dyn_slot = dyn_slots[i];
    }
    if (count > 1) {
        qsort(reqs, (size_t)count, sizeof(expert_slot_req_t), cmp_expert_slot_req);
    }

    char err_buf[256] = {0};
    int err = 0;
    unsigned D = r->dynamic_slots;

    Py_BEGIN_ALLOW_THREADS
    for (unsigned i = 1; i < count; i++) {
        if (reqs[i].expert == reqs[i - 1].expert + 1 &&
            reqs[i].dyn_slot == reqs[i - 1].dyn_slot + 1) {
            r->contiguous_slot_pairs++;
        }
    }

    /* Phase 1: submit all w13 reads first in ascending LBA order. */
    for (unsigned i = 0; i < count && err == 0; i++) {
        while (r->pending_w13 + r->pending_w2 + 2u > RING_DEPTH) {
            io_uring_submit(&r->ring);
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (err < 0) break;

        unsigned e = (unsigned)reqs[i].expert;
        unsigned d = (unsigned)reqs[i].dyn_slot;
        off_t base_off = (off_t)(r->header_bytes + (size_t)e * r->expert_stride);

        struct io_uring_sqe *sqe_tiles = io_uring_get_sqe(&r->ring);
        if (sqe_tiles == NULL) {
            io_uring_submit(&r->ring);
            sqe_tiles = io_uring_get_sqe(&r->ring);
        }
        prep_slot_sqe(
            r,
            sqe_tiles,
            r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes,
            r->w13_tiles_slot_bytes,
            base_off,
            d,
            ((uint64_t)KIND_W13_TILES << 32) | (uint64_t)d
        );
        r->pending_w13++;

        struct io_uring_sqe *sqe_meta = io_uring_get_sqe(&r->ring);
        if (sqe_meta == NULL) {
            io_uring_submit(&r->ring);
            sqe_meta = io_uring_get_sqe(&r->ring);
        }
        prep_slot_sqe(
            r,
            sqe_meta,
            r->meta_staging + (size_t)d * r->meta_slot_stride,
            r->w13_meta_aligned_bytes,
            base_off + (off_t)r->w13_tiles_slot_bytes,
            2u * D,
            ((uint64_t)KIND_W13_META << 32) | (uint64_t)d
        );
        r->pending_w13++;
    }

    /* Phase 2: submit all w2 reads after w13 reads. */
    for (unsigned i = 0; i < count && err == 0; i++) {
        while (r->pending_w13 + r->pending_w2 + 2u > RING_DEPTH) {
            io_uring_submit(&r->ring);
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (err < 0) break;

        unsigned e = (unsigned)reqs[i].expert;
        unsigned d = (unsigned)reqs[i].dyn_slot;
        off_t w2_off = (off_t)(r->header_bytes + (size_t)e * r->expert_stride + r->w13_role_bytes);

        struct io_uring_sqe *sqe_tiles = io_uring_get_sqe(&r->ring);
        if (sqe_tiles == NULL) {
            io_uring_submit(&r->ring);
            sqe_tiles = io_uring_get_sqe(&r->ring);
        }
        prep_slot_sqe(
            r,
            sqe_tiles,
            r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes,
            r->w2_tiles_slot_bytes,
            w2_off,
            D + d,
            ((uint64_t)KIND_W2_TILES << 32) | (uint64_t)d
        );
        r->pending_w2++;

        struct io_uring_sqe *sqe_meta = io_uring_get_sqe(&r->ring);
        if (sqe_meta == NULL) {
            io_uring_submit(&r->ring);
            sqe_meta = io_uring_get_sqe(&r->ring);
        }
        prep_slot_sqe(
            r,
            sqe_meta,
            r->meta_staging + (size_t)d * r->meta_slot_stride + r->w13_meta_aligned_bytes,
            r->w2_meta_aligned_bytes,
            w2_off + (off_t)r->w2_tiles_slot_bytes,
            2u * D,
            ((uint64_t)KIND_W2_META << 32) | (uint64_t)d
        );
        r->pending_w2++;
    }

    if (err == 0 && count > 0) {
        int sret = io_uring_submit(&r->ring);
        if (sret < 0) {
            snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret));
            err = -1;
        } else {
            r->submissions++;
            r->lba_ordered_submissions++;
            r->experts_loaded += count;
        }
    }
    Py_END_ALLOW_THREADS

    free(reqs);
    PyBuffer_Release(&experts_buf);
    PyBuffer_Release(&slots_buf);

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_wait_role(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int role = ROLE_ALL;

    if (!PyArg_ParseTuple(args, "Oi", &capsule, &role)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }

    char err_buf[256] = {0};
    int err = 0;

    Py_BEGIN_ALLOW_THREADS
    uint64_t t0 = monotonic_ns();
    if (role == ROLE_W13) {
        while (r->pending_w13 > 0) {
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->w13_wait_ns += monotonic_ns() - t0;
    } else if (role == ROLE_W2) {
        while (r->pending_w2 > 0) {
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->w2_wait_ns += monotonic_ns() - t0;
    } else {
        while (r->pending_w13 > 0 || r->pending_w2 > 0) {
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->w2_wait_ns += monotonic_ns() - t0;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_stats(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    return Py_BuildValue(
        "{s:O,s:O,s:O,s:I,s:I,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "o_direct", r->o_direct ? Py_True : Py_False,
        "buffers_registered", r->buffers_registered ? Py_True : Py_False,
        "files_registered", r->files_registered ? Py_True : Py_False,
        "pending_w13", r->pending_w13,
        "pending_w2", r->pending_w2,
        "header_bytes", (unsigned long long)r->header_bytes,
        "total_bytes_read", (unsigned long long)r->total_bytes_read,
        "w13_bytes_read", (unsigned long long)r->w13_bytes_read,
        "w2_bytes_read", (unsigned long long)r->w2_bytes_read,
        "w13_wait_ns", (unsigned long long)r->w13_wait_ns,
        "w2_wait_ns", (unsigned long long)r->w2_wait_ns,
        "submissions", (unsigned long long)r->submissions,
        "experts_loaded", (unsigned long long)r->experts_loaded,
        "lba_ordered_submissions", (unsigned long long)r->lba_ordered_submissions,
        "contiguous_slot_pairs", (unsigned long long)r->contiguous_slot_pairs
    );
}

static PyObject *py_close_reader(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    expert_slot_reader_t *r =
        (expert_slot_reader_t *)PyCapsule_GetPointer(capsule, READER_CAPSULE);
    if (r == NULL) {
        return NULL;
    }
    reader_close(r);
    Py_RETURN_NONE;
}

/* ---------------- Global piece-level io_uring coordinator ---------------- */

static void coord_wake_locked(void) {
    if (g_coord.wake_efd >= 0) {
        uint64_t one = 1;
        ssize_t n = write(g_coord.wake_efd, &one, sizeof(one));
        (void)n;
    }
}

static void coord_link_job_locked(coord_job_t *job) {
    job->prev = g_coord.jobs_tail;
    job->next = NULL;
    if (g_coord.jobs_tail != NULL) {
        g_coord.jobs_tail->next = job;
    } else {
        g_coord.jobs_head = job;
    }
    g_coord.jobs_tail = job;
}

static void coord_unlink_job_locked(coord_job_t *job) {
    if (job->prev != NULL) {
        job->prev->next = job->next;
    } else {
        g_coord.jobs_head = job->next;
    }
    if (job->next != NULL) {
        job->next->prev = job->prev;
    } else {
        g_coord.jobs_tail = job->prev;
    }
    job->prev = NULL;
    job->next = NULL;
}

static coord_job_t *coord_alloc_job(
    expert_slot_reader_t *r, int32_t expert, unsigned dyn_slot, bool is_pred
) {
    coord_job_t *job = (coord_job_t *)calloc(1, sizeof(*job));
    if (job == NULL) {
        return NULL;
    }
    job->r = r;
    job->expert = expert;
    job->dyn_slot = dyn_slot;
    job->is_pred = is_pred;
    job->abandoned = false;

    size_t piece_sz = COORD_PIECE_BYTES;
    size_t max_tile = r->w13_tiles_slot_bytes > r->w2_tiles_slot_bytes
                          ? r->w13_tiles_slot_bytes
                          : r->w2_tiles_slot_bytes;
    while (piece_sz > 0 &&
           ((r->w13_tiles_slot_bytes + piece_sz - 1) / piece_sz) +
                   ((r->w2_tiles_slot_bytes + piece_sz - 1) / piece_sz) + 2u >
               COORD_MAX_PIECES) {
        piece_sz *= 2u;
        if (piece_sz >= max_tile) {
            break;
        }
    }

    off_t base_off = (off_t)(r->header_bytes + (size_t)expert * r->expert_stride);
    unsigned idx = 0;

    /* Role 0: w13 tiles in 2 MiB pieces + w13 meta. */
    int w13_bidx = -1;
    if (r->coord_w13_num_chunks > 0 && r->coord_w13_slots_per_chunk > 0) {
        unsigned ch = dyn_slot / r->coord_w13_slots_per_chunk;
        if (ch < r->coord_w13_num_chunks) w13_bidx = r->coord_w13_buf_idx[ch];
    }
    char *w13_buf = r->w13_tiles_base + (size_t)dyn_slot * r->w13_tiles_slot_bytes;
    for (size_t off = 0; off < r->w13_tiles_slot_bytes; off += piece_sz) {
        size_t len = r->w13_tiles_slot_bytes - off;
        if (len > piece_sz) len = piece_sz;
        coord_piece_t *p = &job->pieces[idx++];
        p->job = job;
        p->buf = w13_buf + off;
        p->nbytes = len;
        p->offset = base_off + (off_t)off;
        p->kind = KIND_W13_TILES;
        p->state = PIECE_QUEUED;
        p->buf_idx = w13_bidx;
    }
    if (r->w13_meta_aligned_bytes > 0) {
        coord_piece_t *p = &job->pieces[idx++];
        p->job = job;
        p->buf = r->meta_staging + (size_t)dyn_slot * r->meta_slot_stride;
        p->nbytes = r->w13_meta_aligned_bytes;
        p->offset = base_off + (off_t)r->w13_tiles_slot_bytes;
        p->kind = KIND_W13_META;
        p->state = PIECE_QUEUED;
        p->buf_idx = r->coord_meta_buf_idx;
    }
    job->w13_end = idx;
    job->next_w13 = 0;
    job->rem_w13 = idx;

    /* Role 1: w2 tiles in 2 MiB pieces + w2 meta. */
    int w2_bidx = -1;
    if (r->coord_w2_num_chunks > 0 && r->coord_w2_slots_per_chunk > 0) {
        unsigned ch = dyn_slot / r->coord_w2_slots_per_chunk;
        if (ch < r->coord_w2_num_chunks) w2_bidx = r->coord_w2_buf_idx[ch];
    }
    off_t w2_off = base_off + (off_t)r->w13_role_bytes;
    char *w2_buf = r->w2_tiles_base + (size_t)dyn_slot * r->w2_tiles_slot_bytes;
    for (size_t off = 0; off < r->w2_tiles_slot_bytes; off += piece_sz) {
        size_t len = r->w2_tiles_slot_bytes - off;
        if (len > piece_sz) len = piece_sz;
        coord_piece_t *p = &job->pieces[idx++];
        p->job = job;
        p->buf = w2_buf + off;
        p->nbytes = len;
        p->offset = w2_off + (off_t)off;
        p->kind = KIND_W2_TILES;
        p->state = PIECE_QUEUED;
        p->buf_idx = w2_bidx;
    }
    if (r->w2_meta_aligned_bytes > 0) {
        coord_piece_t *p = &job->pieces[idx++];
        p->job = job;
        p->buf = r->meta_staging + (size_t)dyn_slot * r->meta_slot_stride +
                 r->w13_meta_aligned_bytes;
        p->nbytes = r->w2_meta_aligned_bytes;
        p->offset = w2_off + (off_t)r->w2_tiles_slot_bytes;
        p->kind = KIND_W2_META;
        p->state = PIECE_QUEUED;
        p->buf_idx = r->coord_meta_buf_idx;
    }
    job->num_pieces = idx;
    job->next_w2 = job->w13_end;
    job->rem_w2 = idx - job->w13_end;
    return job;
}

static coord_piece_t *coord_pick_next_piece_locked(void) {
    /* Priority 1: demand w13 pieces. */
    for (coord_job_t *j = g_coord.jobs_head; j != NULL; j = j->next) {
        if (!j->is_pred && !j->abandoned) {
            while (j->next_w13 < j->w13_end &&
                   j->pieces[j->next_w13].state != PIECE_QUEUED) {
                j->next_w13++;
            }
            if (j->next_w13 < j->w13_end) {
                return &j->pieces[j->next_w13++];
            }
        }
    }
    /* Priority 2: demand w2 pieces. */
    for (coord_job_t *j = g_coord.jobs_head; j != NULL; j = j->next) {
        if (!j->is_pred && !j->abandoned) {
            while (j->next_w2 < j->num_pieces &&
                   j->pieces[j->next_w2].state != PIECE_QUEUED) {
                j->next_w2++;
            }
            if (j->next_w2 < j->num_pieces) {
                return &j->pieces[j->next_w2++];
            }
        }
    }
    /* Priority 3: predicted pieces, capped at COORD_MAX_PRED_INFLIGHT. */
    if (g_coord.pred_inflight >= COORD_MAX_PRED_INFLIGHT) {
        return NULL;
    }
    for (coord_job_t *j = g_coord.jobs_head; j != NULL; j = j->next) {
        if (j->is_pred && !j->abandoned) {
            while (j->next_w13 < j->w13_end &&
                   j->pieces[j->next_w13].state != PIECE_QUEUED) {
                j->next_w13++;
            }
            if (j->next_w13 < j->w13_end) {
                return &j->pieces[j->next_w13++];
            }
        }
    }
    for (coord_job_t *j = g_coord.jobs_head; j != NULL; j = j->next) {
        if (j->is_pred && !j->abandoned) {
            while (j->next_w2 < j->num_pieces &&
                   j->pieces[j->next_w2].state != PIECE_QUEUED) {
                j->next_w2++;
            }
            if (j->next_w2 < j->num_pieces) {
                return &j->pieces[j->next_w2++];
            }
        }
    }
    return NULL;
}

static void coord_handle_cqe_locked(struct io_uring_cqe *cqe) {
    uint64_t tag = cqe->user_data;
    int32_t res = cqe->res;
    if (tag == COORD_WAKE_TAG) {
        g_coord.wake_armed = false;
        return;
    }
    if (tag == 0ull) {
        return;
    }
    coord_piece_t *p = (coord_piece_t *)(uintptr_t)tag;
    coord_job_t *j = p->job;
    expert_slot_reader_t *r = j->r;

    if (g_coord.total_inflight > 0) g_coord.total_inflight--;
    if (p->was_pred && g_coord.pred_inflight > 0) g_coord.pred_inflight--;
    if (j->inflight > 0) j->inflight--;
    p->state = PIECE_DONE;

    if (res < 0 || (size_t)res != p->nbytes) {
        if (!j->abandoned && r->coord_err == 0) {
            r->coord_err = -1;
            if (res < 0) {
                snprintf(
                    r->coord_err_msg,
                    sizeof(r->coord_err_msg),
                    "coordinator io_uring read failed (expert=%d, slot=%u): %s",
                    j->expert,
                    j->dyn_slot,
                    strerror(-res)
                );
            } else {
                snprintf(
                    r->coord_err_msg,
                    sizeof(r->coord_err_msg),
                    "coordinator short read (expert=%d, slot=%u): got %d, expected %zu",
                    j->expert,
                    j->dyn_slot,
                    res,
                    p->nbytes
                );
            }
        }
    } else {
        r->total_bytes_read += (uint64_t)res;
        if (p->kind == KIND_W13_TILES || p->kind == KIND_W13_META) {
            r->w13_bytes_read += (uint64_t)res;
            if (!j->abandoned && p->kind == KIND_W13_META) {
                scatter_w13_meta(r, j->dyn_slot);
            }
        } else {
            r->w2_bytes_read += (uint64_t)res;
            if (!j->abandoned && p->kind == KIND_W2_META) {
                scatter_w2_meta(r, j->dyn_slot);
            }
        }
    }

    if (p->kind == KIND_W13_TILES || p->kind == KIND_W13_META) {
        if (j->rem_w13 > 0) j->rem_w13--;
    } else {
        if (j->rem_w2 > 0) j->rem_w2--;
    }

    bool notify = false;
    if (j->abandoned && j->inflight == 0) {
        coord_unlink_job_locked(j);
        free(j);
        notify = true;
    } else if (j->rem_w13 == 0 || j->rem_w2 == 0) {
        notify = true;
    }
    if (notify) {
        pthread_cond_broadcast(&g_coord.cv);
    }
}

static void *coord_worker_main(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_coord.mu);
    while (!g_coord.shutdown) {
        unsigned submitted = 0;
        while (g_coord.total_inflight < COORD_MAX_INFLIGHT) {
            coord_piece_t *p = coord_pick_next_piece_locked();
            if (p == NULL) {
                break;
            }
            struct io_uring_sqe *sqe = io_uring_get_sqe(&g_coord.ring);
            if (sqe == NULL) {
                break;
            }
            int fd_arg = (p->job->r->coord_file_idx >= 0)
                             ? p->job->r->coord_file_idx
                             : p->job->r->fd;
            if (p->buf_idx >= 0) {
                io_uring_prep_read_fixed(
                    sqe, fd_arg, p->buf, (unsigned)p->nbytes, p->offset, p->buf_idx
                );
            } else {
                io_uring_prep_read(
                    sqe, fd_arg, p->buf, (unsigned)p->nbytes, p->offset
                );
            }
            if (p->job->r->coord_file_idx >= 0) {
                sqe->flags |= IOSQE_FIXED_FILE;
            }
            sqe->user_data = (uint64_t)(uintptr_t)p;
            p->state = PIECE_INFLIGHT;
            p->was_pred = p->job->is_pred;
            p->job->inflight++;
            g_coord.total_inflight++;
            if (p->was_pred) {
                g_coord.pred_inflight++;
                g_coord.pieces_pred++;
            } else {
                g_coord.pieces_demand++;
            }
            submitted++;
        }
        if (!g_coord.wake_armed && g_coord.wake_efd >= 0) {
            struct io_uring_sqe *wsqe = io_uring_get_sqe(&g_coord.ring);
            if (wsqe != NULL) {
                io_uring_prep_read(
                    wsqe, g_coord.wake_efd, &g_coord.wake_buf, sizeof(g_coord.wake_buf), 0
                );
                wsqe->user_data = COORD_WAKE_TAG;
                g_coord.wake_armed = true;
                submitted++;
            }
        }
        if (submitted > 0) {
            io_uring_submit(&g_coord.ring);
        }

        /* Drain any already-ready CQEs before sleeping. */
        struct io_uring_cqe *cqe = NULL;
        bool reaped_any = false;
        while (io_uring_peek_cqe(&g_coord.ring, &cqe) == 0 && cqe != NULL) {
            coord_handle_cqe_locked(cqe);
            io_uring_cqe_seen(&g_coord.ring, cqe);
            reaped_any = true;
        }
        if (reaped_any) {
            continue;
        }

        pthread_mutex_unlock(&g_coord.mu);
        cqe = NULL;
        int wret = io_uring_wait_cqe(&g_coord.ring, &cqe);
        pthread_mutex_lock(&g_coord.mu);
        if (wret == 0 && cqe != NULL) {
            coord_handle_cqe_locked(cqe);
            io_uring_cqe_seen(&g_coord.ring, cqe);
            while (io_uring_peek_cqe(&g_coord.ring, &cqe) == 0 && cqe != NULL) {
                coord_handle_cqe_locked(cqe);
                io_uring_cqe_seen(&g_coord.ring, cqe);
            }
        }
    }
    pthread_mutex_unlock(&g_coord.mu);
    return NULL;
}

static int coord_ensure_started(char *err_buf, size_t err_cap) {
    pthread_mutex_lock(&g_coord.mu);
    if (g_coord.initialized) {
        pthread_mutex_unlock(&g_coord.mu);
        return 0;
    }
    int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (efd < 0) {
        snprintf(err_buf, err_cap, "eventfd failed: %s", strerror(errno));
        pthread_mutex_unlock(&g_coord.mu);
        return -1;
    }
    int ret = io_uring_queue_init(COORD_RING_DEPTH, &g_coord.ring, 0);
    if (ret < 0) {
        close(efd);
        snprintf(err_buf, err_cap, "coordinator io_uring_queue_init failed: %s", strerror(-ret));
        pthread_mutex_unlock(&g_coord.mu);
        return -1;
    }
    g_coord.wake_efd = efd;
    g_coord.wake_armed = false;
    g_coord.shutdown = false;
    g_coord.total_inflight = 0;
    g_coord.pred_inflight = 0;
    g_coord.files_sparse =
        (io_uring_register_files_sparse(&g_coord.ring, COORD_MAX_FILES) == 0);
    g_coord.buffers_sparse =
        (io_uring_register_buffers_sparse(&g_coord.ring, COORD_MAX_BUFS) == 0);
    memset(g_coord.file_used, 0, sizeof(g_coord.file_used));
    memset(g_coord.buf_used, 0, sizeof(g_coord.buf_used));
    g_coord.registered_buf_count = 0;
    int pret = pthread_create(&g_coord.worker, NULL, coord_worker_main, NULL);
    if (pret != 0) {
        io_uring_queue_exit(&g_coord.ring);
        close(efd);
        g_coord.wake_efd = -1;
        snprintf(err_buf, err_cap, "pthread_create failed: %s", strerror(pret));
        pthread_mutex_unlock(&g_coord.mu);
        return -1;
    }
    g_coord.initialized = true;
    pthread_mutex_unlock(&g_coord.mu);
    return 0;
}

static void coord_cancel_job_locked(coord_job_t *j) {
    j->abandoned = true;
    for (unsigned i = 0; i < j->num_pieces; i++) {
        if (j->pieces[i].state == PIECE_QUEUED) {
            j->pieces[i].state = PIECE_CANCELED;
            g_coord.pieces_canceled++;
            if (j->pieces[i].kind == KIND_W13_TILES ||
                j->pieces[i].kind == KIND_W13_META) {
                if (j->rem_w13 > 0) j->rem_w13--;
            } else {
                if (j->rem_w2 > 0) j->rem_w2--;
            }
        }
    }
}

static int coord_alloc_buf_slot_locked(void *base, size_t len) {
    if (!g_coord.buffers_sparse || base == NULL || len == 0) {
        return -1;
    }
    for (unsigned i = 0; i < COORD_MAX_BUFS; i++) {
        if (!g_coord.buf_used[i]) {
            struct iovec iov = {.iov_base = base, .iov_len = len};
            __u64 tag = 0ull;
            if (io_uring_register_buffers_update_tag(&g_coord.ring, i, &iov, &tag, 1) == 1) {
                g_coord.buf_used[i] = true;
                g_coord.registered_buf_count++;
                return (int)i;
            }
            return -1;
        }
    }
    return -1;
}

static void coord_free_buf_slot_locked(int idx) {
    if (!g_coord.buffers_sparse || idx < 0 || (unsigned)idx >= COORD_MAX_BUFS) {
        return;
    }
    if (g_coord.buf_used[idx]) {
        struct iovec iov = {.iov_base = NULL, .iov_len = 0};
        __u64 tag = 0ull;
        io_uring_register_buffers_update_tag(&g_coord.ring, (unsigned)idx, &iov, &tag, 1);
        g_coord.buf_used[idx] = false;
        if (g_coord.registered_buf_count > 0) {
            g_coord.registered_buf_count--;
        }
    }
}

static void coord_register_reader_locked(expert_slot_reader_t *r) {
    if (r->coord_registered) {
        return;
    }
    r->coord_registered = true;
    r->coord_file_idx = -1;
    r->coord_meta_buf_idx = -1;
    r->coord_w13_num_chunks = 0;
    r->coord_w2_num_chunks = 0;
    for (unsigned i = 0; i < COORD_MAX_REG_CHUNKS; i++) {
        r->coord_w13_buf_idx[i] = -1;
        r->coord_w2_buf_idx[i] = -1;
    }
    if (g_coord.files_sparse && r->fd >= 0) {
        for (unsigned i = 0; i < COORD_MAX_FILES; i++) {
            if (!g_coord.file_used[i]) {
                int fd = r->fd;
                if (io_uring_register_files_update(&g_coord.ring, i, &fd, 1) == 1) {
                    g_coord.file_used[i] = true;
                    r->coord_file_idx = (int)i;
                }
                break;
            }
        }
    }
    if (g_coord.buffers_sparse && r->dynamic_slots > 0) {
        /* Register w13_tiles in slot-aligned <= 512 MiB chunks directly (zero-copy!). */
        if (r->w13_tiles_slot_bytes > 0) {
            unsigned spc = (unsigned)(COORD_MAX_CHUNK_BYTES / r->w13_tiles_slot_bytes);
            if (spc == 0) spc = 1;
            unsigned nch = (r->dynamic_slots + spc - 1u) / spc;
            if (nch <= COORD_MAX_REG_CHUNKS) {
                r->coord_w13_slots_per_chunk = spc;
                r->coord_w13_num_chunks = nch;
                for (unsigned c = 0; c < nch; c++) {
                    unsigned s0 = c * spc;
                    unsigned cnt = r->dynamic_slots - s0;
                    if (cnt > spc) cnt = spc;
                    r->coord_w13_buf_idx[c] = coord_alloc_buf_slot_locked(
                        r->w13_tiles_base + (size_t)s0 * r->w13_tiles_slot_bytes,
                        (size_t)cnt * r->w13_tiles_slot_bytes
                    );
                }
            }
        }
        /* Register w2_tiles in slot-aligned <= 512 MiB chunks directly (zero-copy!). */
        if (r->w2_tiles_slot_bytes > 0) {
            unsigned spc = (unsigned)(COORD_MAX_CHUNK_BYTES / r->w2_tiles_slot_bytes);
            if (spc == 0) spc = 1;
            unsigned nch = (r->dynamic_slots + spc - 1u) / spc;
            if (nch <= COORD_MAX_REG_CHUNKS) {
                r->coord_w2_slots_per_chunk = spc;
                r->coord_w2_num_chunks = nch;
                for (unsigned c = 0; c < nch; c++) {
                    unsigned s0 = c * spc;
                    unsigned cnt = r->dynamic_slots - s0;
                    if (cnt > spc) cnt = spc;
                    r->coord_w2_buf_idx[c] = coord_alloc_buf_slot_locked(
                        r->w2_tiles_base + (size_t)s0 * r->w2_tiles_slot_bytes,
                        (size_t)cnt * r->w2_tiles_slot_bytes
                    );
                }
            }
        }
        /* Register meta_staging directly. */
        size_t meta_bytes = (size_t)r->dynamic_slots * r->meta_slot_stride;
        if (meta_bytes > 0 && meta_bytes <= COORD_MAX_CHUNK_BYTES) {
            r->coord_meta_buf_idx = coord_alloc_buf_slot_locked(r->meta_staging, meta_bytes);
        }
    }
}

static void coord_detach_reader(expert_slot_reader_t *r) {
    pthread_mutex_lock(&g_coord.mu);
    if (!g_coord.initialized) {
        pthread_mutex_unlock(&g_coord.mu);
        return;
    }
    coord_job_t *j = g_coord.jobs_head;
    while (j != NULL) {
        coord_job_t *nxt = j->next;
        if (j->r == r) {
            coord_cancel_job_locked(j);
            if (j->inflight == 0) {
                coord_unlink_job_locked(j);
                free(j);
            }
        }
        j = nxt;
    }
    coord_wake_locked();
    for (;;) {
        bool any = false;
        for (coord_job_t *c = g_coord.jobs_head; c != NULL; c = c->next) {
            if (c->r == r) {
                any = true;
                break;
            }
        }
        if (!any) break;
        pthread_cond_wait(&g_coord.cv, &g_coord.mu);
    }
    if (r->coord_registered) {
        for (unsigned c = 0; c < r->coord_w13_num_chunks; c++) {
            coord_free_buf_slot_locked(r->coord_w13_buf_idx[c]);
            r->coord_w13_buf_idx[c] = -1;
        }
        for (unsigned c = 0; c < r->coord_w2_num_chunks; c++) {
            coord_free_buf_slot_locked(r->coord_w2_buf_idx[c]);
            r->coord_w2_buf_idx[c] = -1;
        }
        coord_free_buf_slot_locked(r->coord_meta_buf_idx);
        r->coord_meta_buf_idx = -1;
        if (g_coord.files_sparse && r->coord_file_idx >= 0 &&
            (unsigned)r->coord_file_idx < COORD_MAX_FILES &&
            g_coord.file_used[r->coord_file_idx]) {
            int neg = -1;
            io_uring_register_files_update(
                &g_coord.ring, (unsigned)r->coord_file_idx, &neg, 1
            );
            g_coord.file_used[r->coord_file_idx] = false;
            r->coord_file_idx = -1;
        }
        r->coord_registered = false;
    }
    pthread_mutex_unlock(&g_coord.mu);
}

static PyObject *coord_submit_impl(PyObject *args, bool is_pred) {
    PyObject *capsule = NULL;
    Py_buffer experts_buf = {0};
    Py_buffer slots_buf = {0};
    if (!PyArg_ParseTuple(args, "Oy*y*", &capsule, &experts_buf, &slots_buf)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        return NULL;
    }
    if (experts_buf.len != slots_buf.len ||
        (experts_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0) {
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyErr_SetString(PyExc_ValueError, "experts and dyn_slots must be equal-length int32 buffers");
        return NULL;
    }
    char err_buf[256] = {0};
    if (coord_ensure_started(err_buf, sizeof(err_buf)) < 0) {
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }

    unsigned count = (unsigned)(experts_buf.len / (Py_ssize_t)sizeof(int32_t));
    const int32_t *experts = (const int32_t *)experts_buf.buf;
    const int32_t *dyn_slots = (const int32_t *)slots_buf.buf;
    expert_slot_req_t *reqs = NULL;
    if (count > 0) {
        reqs = (expert_slot_req_t *)malloc((size_t)count * sizeof(*reqs));
        if (reqs == NULL) {
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            return PyErr_NoMemory();
        }
    }
    for (unsigned i = 0; i < count; i++) {
        if (experts[i] < 0 || (unsigned)experts[i] >= r->num_experts ||
            dyn_slots[i] < 0 || (unsigned)dyn_slots[i] >= r->dynamic_slots) {
            free(reqs);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            PyErr_SetString(PyExc_ValueError, "expert or dyn_slot out of range");
            return NULL;
        }
        reqs[i].expert = experts[i];
        reqs[i].dyn_slot = dyn_slots[i];
    }
    /* Sort demand reads by ascending LBA; preserve rank priority for predictions. */
    if (!is_pred && count > 1) {
        qsort(reqs, (size_t)count, sizeof(*reqs), cmp_expert_slot_req);
    }

    int oom = 0;
    Py_BEGIN_ALLOW_THREADS
    pthread_mutex_lock(&g_coord.mu);
    coord_register_reader_locked(r);
    for (unsigned i = 0; i < count; i++) {
        coord_job_t *job = coord_alloc_job(r, reqs[i].expert, (unsigned)reqs[i].dyn_slot, is_pred);
        if (job == NULL) {
            oom = 1;
            break;
        }
        coord_link_job_locked(job);
    }
    if (!oom && count > 0) {
        r->submissions++;
        r->experts_loaded += count;
        if (!is_pred) {
            r->lba_ordered_submissions++;
        }
        coord_wake_locked();
    }
    pthread_mutex_unlock(&g_coord.mu);
    Py_END_ALLOW_THREADS

    free(reqs);
    PyBuffer_Release(&experts_buf);
    PyBuffer_Release(&slots_buf);
    if (oom) {
        return PyErr_NoMemory();
    }
    Py_RETURN_NONE;
}

static PyObject *py_coord_submit_demand(PyObject *self, PyObject *args) {
    (void)self;
    return coord_submit_impl(args, false);
}

static PyObject *py_coord_submit_predict(PyObject *self, PyObject *args) {
    (void)self;
    return coord_submit_impl(args, true);
}

static PyObject *py_coord_settle(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_buffer active_buf = {0};
    if (!PyArg_ParseTuple(args, "Oy*", &capsule, &active_buf)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&active_buf);
        return NULL;
    }
    if ((active_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0) {
        PyBuffer_Release(&active_buf);
        PyErr_SetString(PyExc_ValueError, "active_experts must be int32 buffer");
        return NULL;
    }
    unsigned n_active = (unsigned)(active_buf.len / (Py_ssize_t)sizeof(int32_t));
    const int32_t *active = (const int32_t *)active_buf.buf;

    PyObject *promoted = PyList_New(0);
    PyObject *landed = PyList_New(0);
    PyObject *canceled_slots = PyList_New(0);
    PyObject *abandoned_busy_slots = PyList_New(0);
    if (!promoted || !landed || !canceled_slots || !abandoned_busy_slots) {
        Py_XDECREF(promoted);
        Py_XDECREF(landed);
        Py_XDECREF(canceled_slots);
        Py_XDECREF(abandoned_busy_slots);
        PyBuffer_Release(&active_buf);
        return NULL;
    }

    pthread_mutex_lock(&g_coord.mu);
    if (g_coord.initialized) {
        bool woke = false;
        coord_job_t *j = g_coord.jobs_head;
        while (j != NULL) {
            coord_job_t *nxt = j->next;
            if (j->r == r) {
                if (j->abandoned) {
                    if (j->inflight > 0) {
                        PyObject *v = PyLong_FromUnsignedLong(j->dyn_slot);
                        if (v) {
                            PyList_Append(abandoned_busy_slots, v);
                            Py_DECREF(v);
                        }
                    } else {
                        coord_unlink_job_locked(j);
                        free(j);
                    }
                } else if (j->is_pred) {
                    bool selected = false;
                    for (unsigned k = 0; k < n_active; k++) {
                        if (active[k] == j->expert) {
                            selected = true;
                            break;
                        }
                    }
                    if (selected) {
                        if (j->rem_w13 == 0 && j->rem_w2 == 0) {
                            g_coord.jobs_landed_hit++;
                            PyObject *v = PyLong_FromLong(j->expert);
                            if (v) {
                                PyList_Append(landed, v);
                                Py_DECREF(v);
                            }
                            coord_unlink_job_locked(j);
                            free(j);
                        } else {
                            j->is_pred = false;
                            g_coord.jobs_promoted++;
                            woke = true;
                            PyObject *v = PyLong_FromLong(j->expert);
                            if (v) {
                                PyList_Append(promoted, v);
                                Py_DECREF(v);
                            }
                        }
                    } else {
                        if (j->rem_w13 == 0 && j->rem_w2 == 0) {
                            /* Already landed; leave in cache as probationary/demoted. */
                            coord_unlink_job_locked(j);
                            free(j);
                        } else {
                            coord_cancel_job_locked(j);
                            g_coord.jobs_abandoned++;
                            woke = true;
                            if (j->inflight == 0) {
                                PyObject *v = PyLong_FromUnsignedLong(j->dyn_slot);
                                if (v) {
                                    PyList_Append(canceled_slots, v);
                                    Py_DECREF(v);
                                }
                                coord_unlink_job_locked(j);
                                free(j);
                            } else {
                                PyObject *v = PyLong_FromUnsignedLong(j->dyn_slot);
                                if (v) {
                                    PyList_Append(abandoned_busy_slots, v);
                                    Py_DECREF(v);
                                }
                            }
                        }
                    }
                }
            }
            j = nxt;
        }
        if (woke) {
            coord_wake_locked();
        }
    }
    pthread_mutex_unlock(&g_coord.mu);
    PyBuffer_Release(&active_buf);

    return Py_BuildValue(
        "(NNNN)", promoted, landed, canceled_slots, abandoned_busy_slots
    );
}

static PyObject *py_coord_wait_role(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int role = ROLE_ALL;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &role)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }

    int err = 0;
    char err_buf[256] = {0};

    Py_BEGIN_ALLOW_THREADS
    uint64_t t0 = monotonic_ns();
    pthread_mutex_lock(&g_coord.mu);
    if (g_coord.initialized) {
        for (;;) {
            bool pending = false;
            for (coord_job_t *j = g_coord.jobs_head; j != NULL; j = j->next) {
                if (j->r != r) continue;
                if (role == ROLE_W13) {
                    if (!j->is_pred && !j->abandoned && j->rem_w13 > 0) {
                        pending = true;
                        break;
                    }
                } else if (role == ROLE_W2) {
                    if (!j->is_pred && !j->abandoned && (j->rem_w13 > 0 || j->rem_w2 > 0)) {
                        pending = true;
                        break;
                    }
                } else {
                    if (j->abandoned) {
                        if (j->inflight > 0) {
                            pending = true;
                            break;
                        }
                    } else if (j->rem_w13 > 0 || j->rem_w2 > 0) {
                        pending = true;
                        break;
                    }
                }
            }
            if (!pending) break;
            pthread_cond_wait(&g_coord.cv, &g_coord.mu);
        }
        /* Free finished demand jobs (and all finished jobs on ROLE_ALL). */
        if (role == ROLE_W2 || role == ROLE_ALL) {
            coord_job_t *j = g_coord.jobs_head;
            while (j != NULL) {
                coord_job_t *nxt = j->next;
                if (j->r == r && j->inflight == 0) {
                    bool free_it = j->abandoned ||
                                   (!j->is_pred && j->rem_w13 == 0 && j->rem_w2 == 0) ||
                                   (role == ROLE_ALL && j->rem_w13 == 0 && j->rem_w2 == 0);
                    if (free_it) {
                        coord_unlink_job_locked(j);
                        free(j);
                    }
                }
                j = nxt;
            }
        }
        if (r->coord_err != 0) {
            err = r->coord_err;
            snprintf(err_buf, sizeof(err_buf), "%s", r->coord_err_msg);
            r->coord_err = 0;
            r->coord_err_msg[0] = '\0';
        }
    }
    if (role == ROLE_W13) {
        r->w13_wait_ns += monotonic_ns() - t0;
    } else {
        r->w2_wait_ns += monotonic_ns() - t0;
    }
    pthread_mutex_unlock(&g_coord.mu);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_coord_stats(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    pthread_mutex_lock(&g_coord.mu);
    PyObject *out = Py_BuildValue(
        "{s:O,s:O,s:I,s:I,s:I,s:K,s:K,s:K,s:K,s:K,s:K}",
        "initialized", g_coord.initialized ? Py_True : Py_False,
        "buffers_registered", (g_coord.buffers_sparse && g_coord.registered_buf_count > 0) ? Py_True : Py_False,
        "registered_buf_count", g_coord.registered_buf_count,
        "total_inflight", g_coord.total_inflight,
        "pred_inflight", g_coord.pred_inflight,
        "pieces_demand", (unsigned long long)g_coord.pieces_demand,
        "pieces_pred", (unsigned long long)g_coord.pieces_pred,
        "pieces_canceled", (unsigned long long)g_coord.pieces_canceled,
        "jobs_promoted", (unsigned long long)g_coord.jobs_promoted,
        "jobs_abandoned", (unsigned long long)g_coord.jobs_abandoned,
        "jobs_landed_hit", (unsigned long long)g_coord.jobs_landed_hit
    );
    pthread_mutex_unlock(&g_coord.mu);
    return out;
}

static PyMethodDef methods[] = {
    {"open_reader", py_open_reader, METH_VARARGS, "Open an O_DIRECT io_uring expert slot reader."},
    {"submit_reads", py_submit_reads, METH_VARARGS, "Submit role-major w13 and w2 reads into dynamic slots."},
    {"wait_role", py_wait_role, METH_VARARGS, "Wait for w13 (0), w2 (1), or all (2) pending reads."},
    {"stats", py_stats, METH_VARARGS, "Return reader telemetry and registration flags."},
    {"close_reader", py_close_reader, METH_VARARGS, "Close the reader and unregister io_uring resources."},
    {"coord_submit_demand", py_coord_submit_demand, METH_VARARGS, "Submit demand expert reads to the global piece-level coordinator."},
    {"coord_submit_predict", py_coord_submit_predict, METH_VARARGS, "Submit predicted expert reads to the global piece-level coordinator."},
    {"coord_settle", py_coord_settle, METH_VARARGS, "Settle outstanding predicted reads for a layer against active experts."},
    {"coord_wait_role", py_coord_wait_role, METH_VARARGS, "Wait for w13 (0), w2 (1), or all (2) coordinator reads for a layer."},
    {"coord_stats", py_coord_stats, METH_NOARGS, "Return global piece-level coordinator statistics."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_expert_slots_reader",
    "Role-major O_DIRECT io_uring reader for routed MoE expert slots.",
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__expert_slots_reader(void) {
    PyObject *m = PyModule_Create(&module_def);
    if (m == NULL) {
        return NULL;
    }
    if (PyModule_AddIntConstant(m, "ABI_VERSION", ABI_VERSION) < 0) return NULL;
    if (PyModule_AddIntConstant(m, "ROLE_W13", ROLE_W13) < 0) return NULL;
    if (PyModule_AddIntConstant(m, "ROLE_W2", ROLE_W2) < 0) return NULL;
    if (PyModule_AddIntConstant(m, "ROLE_ALL", ROLE_ALL) < 0) return NULL;
    return m;
}
