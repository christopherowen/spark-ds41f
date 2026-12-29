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
 * The slots are GPU memory (cudaMalloc), which the GPU's L2 caches and the drive cannot
 * write to. So the caller also gives tile_pieces of pinned staging, registered with
 * io_uring_register_buffers. Each piece (at most 1 MiB) of a tile read lands there and is
 * copied to its slot on a stream of its own as soon as it completes, and is reused once its
 * copy has finished. The calls that report a slot as readable (wait_role, wait_slot_ready,
 * drain_ready_cqes, pump_dspark_window) make the caller's stream wait for the copies on the
 * GPU, so the CPU need not. A role's metadata passes through staging of its own.
 *
 * On a slot miss (or cross-layer router lookahead prefetch), submit_pool_reads()
 * queues all w13 SQEs ahead of all w2 SQEs in one io_uring_submit() call.
 * wait_role(ROLE_W13) reaps until all w13 reads finish so the GPU can launch
 * gate_up_proj and SwiGLU immediately while the NVMe link transfers w2 in parallel;
 * wait_role(ROLE_W2) reaps the remaining w2 CQEs before down_proj launches.
 */
#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>

#include "_guess.h"

#include "_packed.h"

#define READER_CAPSULE "vllm.expert_slots.reader"
#define ABI_VERSION 16
#define RING_DEPTH 1024u
#define PACK_HEADER_BYTES 4096u
#define MAX_POOL_FILES 128u
#define MAX_BG_QUEUE 512u
/* Cap active demand bytes strictly below blk-mq nr_requests * max_hw_sectors_kb
 * (~128 MiB on Gen5 NVMe with nr_requests=1023, max_hw_sectors_kb=128 KiB) so
 * io_uring_submit() never blocks in blk_mq_get_tag() and role-major W13-before-W2
 * ordering is preserved without elevator interleaving. */
#define DEMAND_INFLIGHT_CAP_BYTES (96ull * 1024ull * 1024ull)
#define DEMAND_REFILL_LOW_BYTES (64ull * 1024ull * 1024ull)
#define DEMAND_FAST_SUBMIT_BYTES (108ull * 1024ull * 1024ull)
#define POOL_CHUNK_TARGET (384ull * 1024ull * 1024ull)
#define PIECE_BYTES (1ull * 1024ull * 1024ull)
/* Registered buffers: the tile staging, then the metadata staging. */
#define TILE_BUFFER 0u
#define META_BUFFERS 1u
#define KNEE_BYTES (24ull * 1024ull * 1024ull)
/* Guesses with the drive at a time: what is there goes before the next layer's own reads.
 * It is enough, because the CPU sends the next one while it waits (wait_stream, wait_role). */
#define PRED_CAP_BYTES (8ull * 1024ull * 1024ull)
/* What is still being read when the next layer's routes arrive holds up that layer's own
 * reads. The drive needs this long for PRED_CAP_BYTES, so a guess that starts later than that
 * before the routes must be more likely right than wrong. */
#define LATE_GUESS_NS 700000ull
#define LATE_GUESS_CHANCE 0.5f
#define LOW_BG_CAP_BYTES (4ull * 1024ull * 1024ull)
#define COPY_MARKS 64u
/* The kernel that unpacks takes up to UNPACK_BATCH pieces; UNPACK_BLOCKS blocks of
 * UNPACK_THREADS threads share the chunks of each. */
#define UNPACK_BATCH 8u
#define UNPACK_BLOCKS 16u
#define UNPACK_THREADS 256u
#define MAX_HALF_PIECES 64u

/* The CUDA runtime, found with dlsym so liburing stays the only link dependency. */
typedef int (*cuda_memcpy_async_fn)(void *, const void *, size_t, int, void *);
typedef int (*cuda_event_create_flags_fn)(void **, unsigned int);
typedef int (*cuda_event_record_fn)(void *, void *);
typedef int (*cuda_event_query_fn)(void *);
typedef int (*cuda_event_sync_fn)(void *);
typedef int (*cuda_event_destroy_fn)(void *);
typedef int (*cuda_stream_sync_fn)(void *);
typedef int (*cuda_stream_wait_event_fn)(void *, void *, unsigned int);
typedef int (*cuda_stream_is_capturing_fn)(void *, int *);
typedef int (*cu_launch_kernel_fn)(
    void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **
);

typedef struct {
    cuda_memcpy_async_fn memcpy_async;
    cuda_event_create_flags_fn ev_create;
    cuda_event_record_fn ev_record;
    cuda_event_query_fn ev_query;
    cuda_event_sync_fn ev_sync;
    cuda_event_destroy_fn ev_destroy;
    cuda_stream_sync_fn stream_sync;
    cuda_stream_wait_event_fn stream_wait_event;
    cuda_stream_is_capturing_fn stream_is_capturing;
    cu_launch_kernel_fn launch_kernel; /* only for packed tiles */
} cuda_api_t;

#define CUDA_EVENT_DISABLE_TIMING 2u
#define CUDA_HOST_TO_DEVICE 1
#define CUDA_ERROR_NOT_READY 600

static bool load_cuda_api(cuda_api_t *c) {
    void *dl = dlopen("libcudart.so", RTLD_LAZY | RTLD_NOLOAD);
    if (dl == NULL) dl = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
    if (dl == NULL) dl = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
    if (dl == NULL) dl = dlopen(NULL, RTLD_LAZY);
    if (dl == NULL) return false;
    c->memcpy_async = (cuda_memcpy_async_fn)(uintptr_t)dlsym(dl, "cudaMemcpyAsync");
    c->ev_create = (cuda_event_create_flags_fn)(uintptr_t)dlsym(dl, "cudaEventCreateWithFlags");
    c->ev_record = (cuda_event_record_fn)(uintptr_t)dlsym(dl, "cudaEventRecord");
    c->ev_query = (cuda_event_query_fn)(uintptr_t)dlsym(dl, "cudaEventQuery");
    c->ev_sync = (cuda_event_sync_fn)(uintptr_t)dlsym(dl, "cudaEventSynchronize");
    c->ev_destroy = (cuda_event_destroy_fn)(uintptr_t)dlsym(dl, "cudaEventDestroy");
    c->stream_sync = (cuda_stream_sync_fn)(uintptr_t)dlsym(dl, "cudaStreamSynchronize");
    c->stream_wait_event = (cuda_stream_wait_event_fn)(uintptr_t)dlsym(dl, "cudaStreamWaitEvent");
    c->stream_is_capturing =
        (cuda_stream_is_capturing_fn)(uintptr_t)dlsym(dl, "cudaStreamIsCapturing");
    return c->memcpy_async != NULL && c->ev_create != NULL && c->ev_record != NULL &&
           c->ev_query != NULL && c->ev_sync != NULL && c->ev_destroy != NULL &&
           c->stream_sync != NULL && c->stream_wait_event != NULL &&
           c->stream_is_capturing != NULL;
}

enum {
    BG_TIER_PRED = 0u,
    BG_TIER_LOW = 1u
};

enum {
    KIND_W13_TILES = 1u,
    KIND_W13_META = 2u,
    KIND_W2_TILES = 3u,
    KIND_W2_META = 4u,
    KIND_BG_W13_TILES = 5u,
    KIND_BG_W13_META = 6u,
    KIND_BG_W2_TILES = 7u,
    KIND_BG_W2_META = 8u
};

enum {
    ROLE_W13 = 0,
    ROLE_W2 = 1,
    ROLE_ALL = 2
};

typedef struct {
    bool active;
    unsigned tier;
    unsigned file_idx;
    unsigned expert;
    unsigned dyn_slot;
    long long target_step;
    float prob;
    size_t w13_off;
    bool w13_meta_sent;
    size_t w2_off;
    bool w2_meta_sent;
} bg_req_t;

typedef struct {
    bool o_direct;
    bool ring_ready;
    bool buffers_registered;
    bool files_registered;
    struct io_uring ring;
    struct iovec *iovecs;
    unsigned iovec_count;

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
    size_t piece_bytes;
    size_t knee_bytes;
    size_t pred_cap_bytes;
    size_t low_bg_cap_bytes;
    size_t demand_cap_bytes;  /* demand reads in flight before the rest wait in the queue */
    size_t inflight_bytes;
    size_t bg_inflight_bytes;

    char *w13_tiles_base;
    char *w13_codes_base;
    char *w13_tails_base;
    char *w13_base_base;

    char *w2_tiles_base;
    char *w2_codes_base;
    char *w2_tails_base;
    char *w2_base_base;

    char *meta_staging;

    /* Staging for the tiles: tile_pieces pieces of PIECE_BYTES. tile_dst says where in a
     * slot the piece being read or copied belongs. */
    char *tile_staging;
    unsigned tile_pieces;
    char **tile_dst;
    /* The plain bytes of a piece that is packed, and its file; 0 for one that is not. */
    uint32_t *tile_plain;
    uint32_t *tile_bytes;
    uint8_t *tile_file;
    uint32_t *tile_free;
    unsigned tile_free_top;

    /* Files with packed tiles (_packed.h): for each expert the pages where its parts begin,
     * the pieces of its W13 tiles, their metadata, the pieces of its W2 tiles and their
     * metadata; and the tables, for the CPU and for the GPU. NULL for a plain file. */
    uint32_t *packed_at[MAX_POOL_FILES];
    uint16_t *packed_entries[MAX_POOL_FILES];
    unsigned long long packed_tables[MAX_POOL_FILES];
    /* For each registered file the one to use when a call reads at least packed_least experts:
     * its packed form, or itself. */
    unsigned packed_form[MAX_POOL_FILES];
    unsigned packed_least[MAX_POOL_FILES];
    /* The kernel that unpacks on the copy stream, and GPU memory for the packed pieces: they
     * are used in turn, and the stream's order keeps a piece until it is unpacked. Without
     * that memory the kernel reads the staging. */
    void *unpack_function;
    char *unpack_memory;
    unsigned unpack_pieces;
    unsigned unpack_next;
    /* Pieces that are on their way to the GPU and still to be unpacked: a batch of them
     * costs the GPU about as much as one alone. launch_unpack hands them over, at the latest
     * before anything waits for the copies. This is the kernel's argument. */
    struct {
        unsigned long long in[UNPACK_BATCH], tables[UNPACK_BATCH], out[UNPACK_BATCH];
        unsigned chunks[UNPACK_BATCH];
    } unpack;
    unsigned unpack_count;
    unsigned unpack_most; /* pieces in a batch */
    uint64_t pieces_unpacked;
    uint64_t unpack_launches;

    /* The W13 tiles that start_first_half reads before their expert has a slot: the staging
     * pieces in order, each without a tile_dst, and how much of each has arrived. Empty
     * again when submit_pool_reads names the slot. */
    struct {
        unsigned pieces;
        unsigned file_idx;
        unsigned expert;
        unsigned piece[MAX_HALF_PIECES];
        size_t arrived[MAX_HALF_PIECES];
    } unplaced;

    /* Copies from staging to the slots, all on copy_stream and so in the order they were
     * issued. copy_fifo holds the staging each copy reads until an event recorded after it
     * (a mark) completes. With no copy_stream the slots are host memory and a copy is a
     * memcpy: the reader's own tests run without a GPU. */
    cuda_api_t cuda;
    bool cuda_loaded;
    void *stream_event; /* of wait_stream */
    /* When the GPU last got work that waits for nothing, whether that was after a wait for a
     * layer's own experts, and how long the GPU then takes until the next routes (the middle
     * of what was seen, for both cases). */
    uint64_t launch_ns;
    bool launch_waited;
    double until_routes_ns[2];
    void *copy_stream;
    uint32_t *copy_fifo;
    unsigned copy_fifo_cap;
    uint64_t copy_issued;
    uint64_t copy_marked;
    uint64_t copy_retired;
    struct {
        void *event;
        uint64_t upto;
    } marks[COPY_MARKS];
    unsigned mark_head;
    unsigned mark_count;
    /* The last copy that fenced_stream already waits for. */
    void *fenced_stream;
    uint64_t fenced_upto;

    unsigned pending_w13;
    unsigned pending_w2;
    unsigned pending_bg;
    /* Reads the kernel has taken and not completed yet. The pending counts above also
     * cover queued reads, so only this one says whether a completion can still arrive. */
    unsigned kernel_inflight;

    int pool_fds[MAX_POOL_FILES];
    size_t pool_header_bytes[MAX_POOL_FILES];
    unsigned pool_num_experts[MAX_POOL_FILES];
    unsigned pool_file_count;
    unsigned meta_spc; /* metadata slots per registered buffer */
    unsigned meta_chunks;
    unsigned meta_staging_slots;
    uint32_t *w13_meta_free;
    unsigned w13_meta_free_top;
    uint32_t *w2_meta_free;
    unsigned w2_meta_free_top;
    uint8_t *slot_ready;
    uint16_t *slot_bg_w13_inf;
    uint16_t *slot_bg_w2_inf;
    uint8_t *slot_promoted;
    uint8_t *slot_aborted;
    int16_t *slot_bg_qidx;
    int32_t *aborted_done;
    uint32_t *promoted_active; /* room for every slot: one is in it once at most */
    unsigned promoted_active_cnt;
    bg_req_t bg_queue[MAX_BG_QUEUE];
    unsigned bg_queue_active;
    struct {
        uint32_t file_idx;
        uint32_t expert;
        uint32_t dyn_slot;
        size_t start_off;
        bool need_meta;
    } *demand_w13_q, *demand_w2_q;
    unsigned demand_w13_head;
    unsigned demand_w13_tail;
    unsigned demand_w13_cap;
    unsigned demand_w2_head;
    unsigned demand_w2_tail;
    unsigned demand_w2_cap;

    uint64_t total_bytes_read;
    uint64_t plain_bytes_read; /* the same reads, with what packed pieces hold */
    uint64_t w13_bytes_read;
    uint64_t w2_bytes_read;
    uint64_t bg_bytes_read;
    uint64_t w13_wait_ns;
    uint64_t w13_wait_bg_busy_ns;
    uint64_t w13_wait_bg_idle_ns;
    uint64_t w13_waits_bg_busy;
    uint64_t w13_waits_bg_idle;
    uint64_t w2_wait_ns;
    uint64_t submissions;
    uint64_t experts_loaded;
    uint64_t bg_promoted;
    uint64_t bg_cancelled_unstarted;
    uint64_t bg_aborted_partial;
    uint64_t lba_ordered_submissions;
    uint64_t contiguous_slot_pairs;
    uint64_t copy_wait_ns;
    int64_t *evict_lc_scratch;
    uint8_t *evict_prot_scratch;
} expert_slot_reader_t;

typedef struct {
    int32_t file_idx;
    int32_t expert;
    int32_t dyn_slot;
    size_t w13_off; /* its W13 tiles from here on are still to read */
} pool_slot_req_t;

static int cmp_pool_slot_req(const void *a, const void *b) {
    const pool_slot_req_t *ra = (const pool_slot_req_t *)a;
    const pool_slot_req_t *rb = (const pool_slot_req_t *)b;
    if (ra->file_idx != rb->file_idx) {
        return (ra->file_idx < rb->file_idx) ? -1 : 1;
    }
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

/* What a copy_fifo entry frees: a tile piece or a role's metadata slot. */
enum { STAGE_TILE = 0u, STAGE_W13_META = 1u, STAGE_W2_META = 2u };

static void free_staging(expert_slot_reader_t *r, unsigned what, unsigned index) {
    if (what == STAGE_TILE) {
        r->tile_free[r->tile_free_top++] = index;
    } else if (what == STAGE_W13_META) {
        r->w13_meta_free[r->w13_meta_free_top++] = index;
    } else {
        r->w2_meta_free[r->w2_meta_free_top++] = index;
    }
}

/* Free the staging of finished copies. With wait, first wait for the oldest mark. */
static int retire_copies(expert_slot_reader_t *r, bool wait) {
    while (r->mark_count > 0u) {
        void *event = r->marks[r->mark_head].event;
        int ret;
        if (wait) {
            uint64_t t0 = monotonic_ns();
            ret = r->cuda.ev_sync(event);
            r->copy_wait_ns += monotonic_ns() - t0;
            wait = false;
        } else {
            ret = r->cuda.ev_query(event);
            if (ret == CUDA_ERROR_NOT_READY) return 0;
        }
        if (ret != 0) return -1;
        uint64_t upto = r->marks[r->mark_head].upto;
        for (; r->copy_retired < upto; r->copy_retired++) {
            uint32_t entry = r->copy_fifo[r->copy_retired % r->copy_fifo_cap];
            free_staging(r, entry >> 24, entry & 0xFFFFFFu);
        }
        r->mark_head = (r->mark_head + 1u) % COPY_MARKS;
        r->mark_count--;
    }
    return 0;
}

static int launch_unpack(expert_slot_reader_t *r) {
    unsigned count = r->unpack_count;
    if (count == 0u) return 0;
    r->unpack_count = 0u;
    r->unpack_launches++;
    void *args[] = {&r->unpack};
    return r->cuda.launch_kernel(
               r->unpack_function, count * UNPACK_BLOCKS, 1u, 1u, UNPACK_THREADS, 1u, 1u, 0u, r->copy_stream, args,
               NULL
           ) == 0 ? 0 : -1;
}

/* Record an event after the copies issued since the last mark. */
static int mark_copies(expert_slot_reader_t *r) {
    if (launch_unpack(r) < 0) return -1;
    if (r->copy_marked == r->copy_issued) return 0;
    if (r->mark_count == COPY_MARKS && retire_copies(r, true) < 0) return -1;
    unsigned m = (r->mark_head + r->mark_count) % COPY_MARKS;
    if (r->cuda.ev_record(r->marks[m].event, r->copy_stream) != 0) return -1;
    r->marks[m].upto = r->copy_issued;
    r->mark_count++;
    r->copy_marked = r->copy_issued;
    return 0;
}

/* Whether *free_top reaches need, counting staging whose copies have finished. With wait,
 * wait for copies still running; staging a read is still filling needs a completion. */
static bool staging_ready(
    expert_slot_reader_t *r, const unsigned *free_top, unsigned need, bool wait
) {
    if (*free_top >= need) return true;
    if (r->copy_stream == NULL || mark_copies(r) < 0 || retire_copies(r, false) < 0) return false;
    while (wait && *free_top < need && r->mark_count > 0u) {
        if (retire_copies(r, true) < 0) return false;
    }
    return *free_top >= need;
}

/* The next queued demand read can start: its metadata has staging. With no read in flight
 * only running copies can hold it, so wait for them. */
static bool demand_w13_head_ready(expert_slot_reader_t *r) {
    return r->demand_w13_head < r->demand_w13_tail &&
           (!r->demand_w13_q[r->demand_w13_head].need_meta ||
            staging_ready(r, &r->w13_meta_free_top, 1u, r->kernel_inflight == 0u));
}

static bool demand_w2_head_ready(expert_slot_reader_t *r) {
    return r->demand_w2_head < r->demand_w2_tail &&
           (!r->demand_w2_q[r->demand_w2_head].need_meta ||
            staging_ready(r, &r->w2_meta_free_top, 1u, r->kernel_inflight == 0u));
}

/* Wait on the CPU for every copy issued. */
static int sync_copies(expert_slot_reader_t *r) {
    if (r->copy_stream == NULL) return 0;
    if (mark_copies(r) < 0) return -1;
    while (r->mark_count > 0u) {
        if (retire_copies(r, true) < 0) return -1;
    }
    return 0;
}

/* Make stream wait on the GPU for every copy issued. */
static int order_after_copies(expert_slot_reader_t *r, void *stream, char *err_buf, size_t err_cap) {
    if (r->copy_stream == NULL) return 0;
    int capturing = 0;
    if (mark_copies(r) < 0 || retire_copies(r, false) < 0) goto failed;
    if (r->mark_count == 0u) return 0;
    if (stream == r->fenced_stream && r->fenced_upto == r->copy_marked) return 0;
    if (r->cuda.stream_is_capturing(stream, &capturing) != 0) goto failed;
    if (capturing != 0) {
        /* A graph must not hold this wait: it is for these copies only. */
        if (sync_copies(r) < 0) goto failed;
        return 0;
    }
    unsigned last = (r->mark_head + r->mark_count - 1u) % COPY_MARKS;
    if (r->cuda.stream_wait_event(stream, r->marks[last].event, 0u) != 0) goto failed;
    r->fenced_stream = stream;
    r->fenced_upto = r->copy_marked;
    return 0;
failed:
    snprintf(err_buf, err_cap, "ordering the GPU after expert copies failed");
    return -1;
}

static int copy_to_slot(expert_slot_reader_t *r, char *dst, const char *src, size_t nbytes) {
    if (nbytes == 0u) return 0;
    if (r->copy_stream == NULL) {
        memcpy(dst, src, nbytes);
        return 0;
    }
    return r->cuda.memcpy_async(dst, src, nbytes, CUDA_HOST_TO_DEVICE, r->copy_stream) == 0 ? 0 : -1;
}

/* Unpack a piece of staging into a slot, on the GPU behind the copies issued so far. */
static int unpack_to_slot(expert_slot_reader_t *r, unsigned index) {
    const char *src = r->tile_staging + (size_t)index * PIECE_BYTES;
    unsigned f = r->tile_file[index];
    size_t plain = r->tile_plain[index];
    r->pieces_unpacked++;
    if (r->copy_stream == NULL) {
        unpack_piece(
            r->packed_entries[f], (const uint8_t *)src, (uint8_t *)r->tile_dst[index], plain
        );
        return 0;
    }
    if (r->unpack_function == NULL) return -1;
    if (r->unpack_memory != NULL) {
        char *held = r->unpack_memory + (size_t)r->unpack_next * PIECE_BYTES;
        r->unpack_next = (r->unpack_next + 1u) % r->unpack_pieces;
        if (copy_to_slot(r, held, src, r->tile_bytes[index]) < 0) return -1;
        src = held;
    }
    unsigned i = r->unpack_count++;
    r->unpack.in[i] = (uintptr_t)src;
    r->unpack.tables[i] = r->packed_tables[f];
    r->unpack.out[i] = (uintptr_t)r->tile_dst[index];
    r->unpack.chunks[i] = (unsigned)(plain / PACKED_CHUNK);
    /* With no read under way nothing else will fill the batch. */
    return r->unpack_count >= r->unpack_most || r->kernel_inflight == 0u ? launch_unpack(r) : 0;
}

/* A slot that changes its expert gets the same place written twice: in the order asked for. */
static int finish_unpacking_to(expert_slot_reader_t *r, const char *dst) {
    for (unsigned i = 0; i < r->unpack_count; i++) {
        if (r->unpack.out[i] == (uintptr_t)dst) return launch_unpack(r);
    }
    return 0;
}

/* The staging is free again when the copies issued so far have finished. */
static void free_staging_after_copy(expert_slot_reader_t *r, unsigned what, unsigned index) {
    if (r->copy_stream == NULL) {
        free_staging(r, what, index);
        return;
    }
    r->copy_fifo[r->copy_issued % r->copy_fifo_cap] = (what << 24) | index;
    r->copy_issued++;
}

static int copy_w13_meta(expert_slot_reader_t *r, unsigned d, unsigned stage_slot) {
    const char *src = r->meta_staging + (size_t)stage_slot * r->meta_slot_stride;
    size_t tails = (r->w13_tails_base != NULL) ? r->w13_tails_slot_bytes : 0u;
    size_t codes = r->w13_codes_slot_bytes;
    size_t base = r->w13_base_slot_bytes;
    if (copy_to_slot(r, r->w13_codes_base + (size_t)d * codes, src, codes) < 0 ||
        copy_to_slot(r, r->w13_tails_base + (size_t)d * tails, src + codes, tails) < 0) {
        return -1;
    }
    return copy_to_slot(r, r->w13_base_base + (size_t)d * base, src + codes + tails, base);
}

static int copy_w2_meta(expert_slot_reader_t *r, unsigned d, unsigned stage_slot) {
    const char *src =
        r->meta_staging + (size_t)stage_slot * r->meta_slot_stride + r->w13_meta_aligned_bytes;
    size_t tails = (r->w2_tails_base != NULL) ? r->w2_tails_slot_bytes : 0u;
    size_t codes = r->w2_codes_slot_bytes;
    size_t base = r->w2_base_slot_bytes;
    if (copy_to_slot(r, r->w2_codes_base + (size_t)d * codes, src, codes) < 0 ||
        copy_to_slot(r, r->w2_tails_base + (size_t)d * tails, src + codes, tails) < 0) {
        return -1;
    }
    return copy_to_slot(r, r->w2_base_base + (size_t)d * base, src + codes + tails, base);
}

/* Copy what a completed read left in staging to slot d, unless the read was cancelled. */
static int land_read(
    expert_slot_reader_t *r, unsigned what, unsigned index, unsigned d, size_t nbytes, bool wanted
) {
    int ret = 0;
    if (wanted) {
        if (what == STAGE_TILE && r->tile_dst[index] == NULL) {
            /* No slot yet: place_first_half copies it. */
            for (unsigned i = 0; i < r->unplaced.pieces; i++) {
                if (r->unplaced.piece[i] == index) r->unplaced.arrived[i] = nbytes;
            }
            return 0;
        }
        if (what == STAGE_TILE && finish_unpacking_to(r, r->tile_dst[index]) < 0) {
            ret = -1;
        } else if (what == STAGE_TILE && r->tile_plain[index] != 0u) {
            ret = unpack_to_slot(r, index);
        } else if (what == STAGE_TILE) {
            ret = copy_to_slot(
                r, r->tile_dst[index], r->tile_staging + (size_t)index * PIECE_BYTES, nbytes
            );
        } else {
            ret = (what == STAGE_W13_META) ? copy_w13_meta(r, d, index) : copy_w2_meta(r, d, index);
        }
        free_staging_after_copy(r, what, index);
    } else {
        free_staging(r, what, index);
    }
    return ret;
}

/* Slot d is where the tiles of start_first_half belong: copy those that have arrived. */
static int place_first_half(expert_slot_reader_t *r, unsigned d) {
    unsigned pieces = r->unplaced.pieces;
    r->unplaced.pieces = 0u;
    for (unsigned i = 0; i < pieces; i++) {
        unsigned piece = r->unplaced.piece[i];
        r->tile_dst[piece] =
            r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes + (size_t)i * r->piece_bytes;
        if (r->unplaced.arrived[i] > 0u &&
            land_read(r, STAGE_TILE, piece, d, r->unplaced.arrived[i], true) < 0) {
            return -1;
        }
    }
    return 0;
}

/* Whether need pieces of tiles can be read: see staging_ready. */
static bool tiles_ready(expert_slot_reader_t *r, unsigned need, bool wait) {
    return staging_ready(r, &r->tile_free_top, need, wait);
}

typedef struct {
    off_t at;
    size_t nbytes;
} file_part_t;

/* Where in its file a part of an expert is: the plain bytes of its tiles from off on, or
 * behind the last of them its metadata. */
static file_part_t file_part(
    const expert_slot_reader_t *r, unsigned f, unsigned e, bool w2, size_t off, size_t plain
) {
    const uint32_t *at = r->packed_at[f];
    if (at == NULL) {
        return (file_part_t){
            (off_t)(r->pool_header_bytes[f] + (size_t)e * r->expert_stride +
                    (w2 ? r->w13_role_bytes : 0u) + off),
            plain
        };
    }
    size_t w13_pieces = (r->w13_tiles_slot_bytes + PIECE_BYTES - 1u) / PIECE_BYTES;
    size_t w2_pieces = (r->w2_tiles_slot_bytes + PIECE_BYTES - 1u) / PIECE_BYTES;
    at += (size_t)e * (w13_pieces + w2_pieces + 2u) + (w2 ? w13_pieces + 1u : 0u) +
          (off + PIECE_BYTES - 1u) / PIECE_BYTES;
    return (file_part_t){(off_t)at[0] * PACKED_PAGE, (size_t)(at[1] - at[0]) * PACKED_PAGE};
}

typedef struct {
    char *buf;
    unsigned piece; /* its staging piece, for the read's tag */
    off_t at;
    size_t nbytes; /* to read */
} tile_read_t;

/* Where to read the tiles of expert e at off of slot d's role: a piece of staging, which the
 * caller has checked with tiles_ready. */
static tile_read_t take_tile_read(
    expert_slot_reader_t *r, unsigned f, unsigned e, unsigned d, bool w2, size_t off, size_t plain
) {
    char *dst = w2 ? r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes + off
                   : r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes + off;
    unsigned piece = r->tile_free[--r->tile_free_top];
    file_part_t part = file_part(r, f, e, w2, off, plain);
    r->tile_dst[piece] = dst;
    r->tile_bytes[piece] = (uint32_t)part.nbytes;
    r->tile_plain[piece] = part.nbytes < plain ? (uint32_t)plain : 0u;
    r->tile_file[piece] = (uint8_t)f;
    return (tile_read_t){r->tile_staging + (size_t)piece * PIECE_BYTES, piece, part.at, part.nbytes};
}

static inline uint64_t make_sqe_tag(unsigned d, unsigned kind, unsigned mslot, size_t nbytes) {
    return ((uint64_t)nbytes << 40) |
           (((uint64_t)mslot & 0xFFFFull) << 24) |
           (((uint64_t)kind & 0xFull) << 20) |
           ((uint64_t)d & 0xFFFFFull);
}

/* Hand every queued read to the kernel, adding those it takes to *accepted. One
 * io_uring_submit() may take only part of the queue; a caller that then waits for all
 * of its reads would wait forever for the ones still queued. Returns 0, or -errno with
 * the rest left in the queue. */
static int submit_ring(struct io_uring *ring, unsigned *accepted) {
    unsigned stalls = 0u;
    while (io_uring_sq_ready(ring) > 0u) {
        int ret = io_uring_submit(ring);
        if (ret > 0) {
            *accepted += (unsigned)ret;
            stalls = 0u;
            continue;
        }
        if (ret == -EINTR) {
            continue;
        }
        if (ret != 0 && ret != -EAGAIN && ret != -EBUSY) {
            return ret;
        }
        /* Short of kernel resources for now: give it up to about a second. */
        if (++stalls > 1000u) {
            return ret != 0 ? ret : -EAGAIN;
        }
        usleep(1000);
    }
    return 0;
}

static int submit_queued(expert_slot_reader_t *r) {
    return submit_ring(&r->ring, &r->kernel_inflight);
}

/* A free submission entry, submitting the queue first when it is full. NULL with
 * err_buf set when the kernel refuses it. */
static struct io_uring_sqe *next_sqe(expert_slot_reader_t *r, char *err_buf, size_t err_cap) {
    struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
    if (sqe == NULL) {
        int ret = submit_queued(r);
        if (ret == 0) {
            sqe = io_uring_get_sqe(&r->ring);
        }
        if (sqe == NULL) {
            snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(ret < 0 ? -ret : EAGAIN));
        }
    }
    return sqe;
}

static int consume_cqe(
    expert_slot_reader_t *r,
    struct io_uring_cqe *cqe,
    char *err_buf,
    size_t err_cap
) {
    int32_t res = cqe->res;
    uint64_t tag = cqe->user_data;
    io_uring_cqe_seen(&r->ring, cqe);
    if (r->kernel_inflight > 0u) r->kernel_inflight--;

    unsigned d = (unsigned)(tag & 0xFFFFFu);
    unsigned kind = (unsigned)((tag >> 20) & 0xFu);
    unsigned mslot = (unsigned)((tag >> 24) & 0xFFFFu);
    size_t expected = (size_t)(tag >> 40);
    bool is_bg = (kind >= KIND_BG_W13_TILES && kind <= KIND_BG_W2_META);
    unsigned what =
        (kind == KIND_W13_META || kind == KIND_BG_W13_META) ? STAGE_W13_META
        : (kind == KIND_W2_META || kind == KIND_BG_W2_META) ? STAGE_W2_META
                                                            : STAGE_TILE;

    if (r->inflight_bytes >= expected) {
        r->inflight_bytes -= expected;
    } else {
        r->inflight_bytes = 0;
    }
    if (is_bg) {
        if (r->bg_inflight_bytes >= expected) {
            r->bg_inflight_bytes -= expected;
        } else {
            r->bg_inflight_bytes = 0;
        }
    }

    if (res < 0) {
        snprintf(
            err_buf,
            err_cap,
            "io_uring read failed (kind=%u, slot=%u): %s",
            kind,
            d,
            strerror(-res)
        );
        free_staging(r, what, mslot);
        if (kind == KIND_W13_TILES || kind == KIND_W13_META) {
            if (r->pending_w13 > 0) r->pending_w13--;
        } else if (kind == KIND_W2_TILES || kind == KIND_W2_META) {
            if (r->pending_w2 > 0) r->pending_w2--;
        } else {
            if (r->pending_bg > 0) r->pending_bg--;
            if (d < r->dynamic_slots) {
                if (kind == KIND_BG_W13_TILES || kind == KIND_BG_W13_META) {
                    if (r->slot_promoted != NULL && r->slot_promoted[d] != 0u && r->pending_w13 > 0) {
                        r->pending_w13--;
                    }
                    if (r->slot_bg_w13_inf != NULL && r->slot_bg_w13_inf[d] > 0) {
                        r->slot_bg_w13_inf[d]--;
                    }
                } else {
                    if (r->slot_promoted != NULL && r->slot_promoted[d] != 0u && r->pending_w2 > 0) {
                        r->pending_w2--;
                    }
                    if (r->slot_bg_w2_inf != NULL && r->slot_bg_w2_inf[d] > 0) {
                        r->slot_bg_w2_inf[d]--;
                    }
                }
            }
        }
        return -1;
    }

    if (kind < KIND_W13_TILES || kind > KIND_BG_W2_META) {
        snprintf(err_buf, err_cap, "unknown io_uring tag kind=%u", kind);
        return -1;
    }
    bool wanted =
        !is_bg || r->slot_aborted == NULL || d >= r->dynamic_slots || r->slot_aborted[d] == 0u;
    uint64_t plain = what == STAGE_TILE && r->tile_plain[mslot] != 0u ? r->tile_plain[mslot] : (uint64_t)res;
    if (land_read(r, what, mslot, d, (size_t)res, wanted) < 0) {
        snprintf(err_buf, err_cap, "copying an expert to its slot failed (kind=%u, slot=%u)", kind, d);
        return -1;
    }
    if (kind == KIND_W13_TILES || kind == KIND_W13_META) {
        if (r->pending_w13 > 0) r->pending_w13--;
        r->w13_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W2_TILES || kind == KIND_W2_META) {
        if (r->pending_w2 > 0) r->pending_w2--;
        r->w2_bytes_read += (uint64_t)res;
    }

    if (is_bg) {
        if (r->pending_bg > 0) r->pending_bg--;
        r->bg_bytes_read += (uint64_t)res;
        if (d < r->dynamic_slots) {
            if (kind == KIND_BG_W13_TILES || kind == KIND_BG_W13_META) {
                if (r->slot_promoted != NULL && r->slot_promoted[d] != 0u && r->pending_w13 > 0) {
                    r->pending_w13--;
                }
                if (r->slot_bg_w13_inf != NULL && r->slot_bg_w13_inf[d] > 0) {
                    r->slot_bg_w13_inf[d]--;
                }
            } else {
                if (r->slot_promoted != NULL && r->slot_promoted[d] != 0u && r->pending_w2 > 0) {
                    r->pending_w2--;
                }
                if (r->slot_bg_w2_inf != NULL && r->slot_bg_w2_inf[d] > 0) {
                    r->slot_bg_w2_inf[d]--;
                }
            }
            bool no_inf =
                (r->slot_bg_w13_inf == NULL || r->slot_bg_w13_inf[d] == 0u) &&
                (r->slot_bg_w2_inf == NULL || r->slot_bg_w2_inf[d] == 0u);
            bool not_queued = (r->slot_bg_qidx == NULL || r->slot_bg_qidx[d] < 0);
            if (no_inf && not_queued) {
                if (r->slot_aborted != NULL && r->slot_aborted[d] != 0u) {
                    r->slot_aborted[d] = 0u;
                    if (r->slot_ready != NULL) {
                        __atomic_store_n(&r->slot_ready[d], 1u, __ATOMIC_RELEASE);
                    }
                } else if (r->slot_promoted == NULL || r->slot_promoted[d] == 0u) {
                    if (r->slot_ready != NULL) {
                        __atomic_store_n(&r->slot_ready[d], 1u, __ATOMIC_RELEASE);
                    }
                }
            }
        }
    }

    r->total_bytes_read += (uint64_t)res;
    r->plain_bytes_read += plain;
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

static inline unsigned demand_w13_queued(const expert_slot_reader_t *r) {
    return r->demand_w13_tail - r->demand_w13_head;
}

static inline unsigned demand_w2_queued(const expert_slot_reader_t *r) {
    return r->demand_w2_tail - r->demand_w2_head;
}

/* Process-wide lock-free demand-I/O flag shared with _kv_uring so background KV
 * cache WRITE_FIXED SQEs yield to critical-path ROLE_W13/ROLE_W2 expert reads
 * while still staging D2H cudaMemcpyAsync + ARM64 PMULL CRC32 concurrently. */
static volatile uint32_t g_expert_demand_active = 0u;
static volatile uint32_t g_prefill_demand_depth = 0u;

static inline void sync_expert_demand_flag(const expert_slot_reader_t *r) {
    bool busy = (r != NULL) && (
        r->pending_w13 > 0u ||
        r->pending_w2 > 0u ||
        demand_w13_queued(r) > 0u ||
        demand_w2_queued(r) > 0u
    );
    uint32_t depth = __atomic_load_n(&g_prefill_demand_depth, __ATOMIC_RELAXED);
    uint32_t val = (busy ? 1u : 0u) | ((depth > 0u) ? 2u : 0u);
    __atomic_store_n(&g_expert_demand_active, val, __ATOMIC_RELEASE);
}

static inline unsigned calc_range_sqes(
    size_t total_bytes,
    size_t start_off,
    size_t step_sz,
    bool need_meta
) {
    unsigned n = need_meta ? 1u : 0u;
    if (start_off < total_bytes) {
        size_t rem = total_bytes - start_off;
        n += (unsigned)((rem + step_sz - 1u) / step_sz);
    }
    return n;
}

static int reap_one_cqe(expert_slot_reader_t *r, char *err_buf, size_t err_cap) {
    struct io_uring_cqe *cqe = NULL;
    if (r->kernel_inflight == 0u) {
        /* Nothing the kernel holds can complete. Submit what an earlier failure left in
         * the queue, or say so: waiting here would never return. */
        int sret = submit_queued(r);
        if (sret < 0 || r->kernel_inflight == 0u) {
            snprintf(err_buf, err_cap, "io_uring wait with no read in flight: %s",
                     sret < 0 ? strerror(-sret) : "the reads were never submitted");
            return -1;
        }
    }
    int ret = io_uring_wait_cqe(&r->ring, &cqe);
    while (ret == -EINTR) {
        ret = io_uring_wait_cqe(&r->ring, &cqe);
    }
    if (ret < 0) {
        snprintf(err_buf, err_cap, "io_uring_wait_cqe failed: %s", strerror(-ret));
        return -1;
    }
    return consume_cqe(r, cqe, err_buf, err_cap);
}

static int reap_cqe_batch(
    expert_slot_reader_t *r,
    unsigned max_extra,
    char *err_buf,
    size_t err_cap
) {
    if (reap_one_cqe(r, err_buf, err_cap) < 0) {
        return -1;
    }
    for (unsigned i = 0; i < max_extra && io_uring_cq_ready(&r->ring) > 0u; i++) {
        struct io_uring_cqe *cqe = NULL;
        if (io_uring_peek_cqe(&r->ring, &cqe) != 0 || cqe == NULL) {
            break;
        }
        if (consume_cqe(r, cqe, err_buf, err_cap) < 0) {
            return -1;
        }
    }
    return 0;
}

static void prep_pool_sqe(
    expert_slot_reader_t *r,
    struct io_uring_sqe *sqe,
    unsigned file_idx,
    void *buf,
    size_t nbytes,
    off_t offset,
    unsigned buf_index,
    uint64_t user_data
) {
    int fd = r->files_registered ? (int)file_idx : r->pool_fds[file_idx];
    if (r->buffers_registered) {
        io_uring_prep_read_fixed(sqe, fd, buf, (unsigned)nbytes, offset, (int)buf_index);
    } else {
        io_uring_prep_read(sqe, fd, buf, (unsigned)nbytes, offset);
    }
    if (r->files_registered) {
        sqe->flags |= IOSQE_FIXED_FILE;
    }
    sqe->user_data = user_data;
    r->inflight_bytes += nbytes;
    unsigned kind = (unsigned)((user_data >> 20) & 0xFu);
    if (kind >= KIND_BG_W13_TILES && kind <= KIND_BG_W2_META) {
        r->bg_inflight_bytes += nbytes;
    }
}

static inline bool bg_req_is_started(const bg_req_t *q) {
    return q->w13_off > 0 || q->w13_meta_sent || q->w2_off > 0 || q->w2_meta_sent;
}

static inline bool bg_req_better(const bg_req_t *a, const bg_req_t *b) {
    if (a->tier != b->tier) {
        return a->tier < b->tier;
    }
    if (a->target_step != b->target_step) {
        return a->target_step < b->target_step;
    }
    if (a->prob != b->prob) {
        return a->prob > b->prob;
    }
    bool as = bg_req_is_started(a);
    bool bs = bg_req_is_started(b);
    if (as != bs) {
        return as;
    }
    if (a->file_idx != b->file_idx) {
        return a->file_idx < b->file_idx;
    }
    return a->expert < b->expert;
}

static int init_reader_ring(struct io_uring *ring, unsigned entries) {
    unsigned flags = 0u;
#ifdef IORING_SETUP_SINGLE_ISSUER
    flags |= IORING_SETUP_SINGLE_ISSUER;
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
    flags |= IORING_SETUP_COOP_TASKRUN;
#endif
    if (flags != 0u) {
        int ret = io_uring_queue_init(entries, ring, flags);
        if (ret == 0) {
            return 0;
        }
    }
    return io_uring_queue_init(entries, ring, 0u);
}

static int pump_bg_pieces(
    expert_slot_reader_t *r,
    bool do_submit,
    bool force_for_wait,
    unsigned most,      /* start at most so many reads now */
    float least_chance, /* of guesses */
    char *err_buf,
    size_t err_cap
) {
    if (r->bg_queue_active == 0) {
        return 0;
    }
    if (!force_for_wait && (r->pending_w13 > 0 || demand_w13_queued(r) > 0)) {
        return 0;
    }
    bool behind_w2 = (!force_for_wait && (r->pending_w2 > 0 || demand_w2_queued(r) > 0));
    if (behind_w2 && r->inflight_bytes >= r->knee_bytes) {
        return 0;
    }

    unsigned sqes_queued = 0;
    size_t step = r->piece_bytes;

    while (r->bg_queue_active > 0 && most-- > 0u) {
        if (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH) {
            break;
        }
        /* With no read in flight only running copies can hold staging, so wait for them:
         * nothing else would free it. */
        bool wait = force_for_wait || r->kernel_inflight == 0u;
        bool have_tile = tiles_ready(r, 1u, wait);
        bool have_w13_meta = staging_ready(r, &r->w13_meta_free_top, 1u, wait);
        bool have_w2_meta = staging_ready(r, &r->w2_meta_free_top, 1u, wait);
        int best_idx = -1;
        for (unsigned i = 0; i < MAX_BG_QUEUE; i++) {
            const bg_req_t *q = &r->bg_queue[i];
            if (!q->active) continue;
            if (behind_w2 && q->tier != BG_TIER_PRED) continue;
            if (q->tier == BG_TIER_PRED && q->prob < least_chance) continue;
            /* Skip a request whose next piece has no staging. */
            bool have_staging = (q->w13_off < r->w13_tiles_slot_bytes) ? have_tile
                                : !q->w13_meta_sent                    ? have_w13_meta
                                : (q->w2_off < r->w2_tiles_slot_bytes) ? have_tile
                                                                       : have_w2_meta;
            if (!have_staging) continue;
            if (best_idx < 0 || bg_req_better(q, &r->bg_queue[best_idx])) {
                best_idx = (int)i;
            }
        }
        if (best_idx < 0) {
            break;
        }

        bg_req_t *best = &r->bg_queue[best_idx];
        size_t cap = force_for_wait
            ? r->knee_bytes
            : ((best->tier == BG_TIER_PRED) ? r->pred_cap_bytes : r->low_bg_cap_bytes);
        if (r->bg_inflight_bytes >= cap || (behind_w2 && r->inflight_bytes >= r->knee_bytes)) {
            break;
        }

        unsigned f = best->file_idx;
        unsigned e = best->expert;
        unsigned d = best->dyn_slot;

        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (sqe == NULL) {
            int sret0 = submit_queued(r);
            if (sret0 < 0) {
                snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret0));
                return -1;
            }
            r->submissions++;
            sqes_queued = 0;
            sqe = io_uring_get_sqe(&r->ring);
            if (sqe == NULL) {
                break;
            }
        }

        if (best->w13_off < r->w13_tiles_slot_bytes) {
            size_t chunk = r->w13_tiles_slot_bytes - best->w13_off;
            if (chunk > step) chunk = step;
            tile_read_t tile = take_tile_read(r, f, e, d, false, best->w13_off, chunk);
            prep_pool_sqe(
                r,
                sqe,
                f,
                tile.buf,
                tile.nbytes,
                tile.at,
                TILE_BUFFER,
                make_sqe_tag(d, KIND_BG_W13_TILES, tile.piece, tile.nbytes)
            );
            best->w13_off += chunk;
            r->pending_bg++;
            r->slot_bg_w13_inf[d]++;
            sqes_queued++;
        } else if (!best->w13_meta_sent) {
            unsigned mslot = r->w13_meta_free[--r->w13_meta_free_top];
            unsigned meta_bidx = META_BUFFERS + mslot / r->meta_spc;
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride,
                r->w13_meta_aligned_bytes,
                file_part(r, f, e, false, r->w13_tiles_slot_bytes, 0u).at,
                meta_bidx,
                make_sqe_tag(d, KIND_BG_W13_META, mslot, r->w13_meta_aligned_bytes)
            );
            best->w13_meta_sent = true;
            r->pending_bg++;
            r->slot_bg_w13_inf[d]++;
            sqes_queued++;
        } else if (best->w2_off < r->w2_tiles_slot_bytes) {
            size_t chunk = r->w2_tiles_slot_bytes - best->w2_off;
            if (chunk > step) chunk = step;
            tile_read_t tile = take_tile_read(r, f, e, d, true, best->w2_off, chunk);
            prep_pool_sqe(
                r,
                sqe,
                f,
                tile.buf,
                tile.nbytes,
                tile.at,
                TILE_BUFFER,
                make_sqe_tag(d, KIND_BG_W2_TILES, tile.piece, tile.nbytes)
            );
            best->w2_off += chunk;
            r->pending_bg++;
            r->slot_bg_w2_inf[d]++;
            sqes_queued++;
        } else {
            unsigned mslot = r->w2_meta_free[--r->w2_meta_free_top];
            unsigned meta_bidx = META_BUFFERS + mslot / r->meta_spc;
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride + r->w13_meta_aligned_bytes,
                r->w2_meta_aligned_bytes,
                file_part(r, f, e, true, r->w2_tiles_slot_bytes, 0u).at,
                meta_bidx,
                make_sqe_tag(d, KIND_BG_W2_META, mslot, r->w2_meta_aligned_bytes)
            );
            best->w2_meta_sent = true;
            r->pending_bg++;
            r->slot_bg_w2_inf[d]++;
            sqes_queued++;
        }

        if (best->w13_off >= r->w13_tiles_slot_bytes &&
            best->w13_meta_sent &&
            best->w2_off >= r->w2_tiles_slot_bytes &&
            best->w2_meta_sent) {
            best->active = false;
            if (r->slot_bg_qidx != NULL && d < r->dynamic_slots) {
                r->slot_bg_qidx[d] = -1;
            }
            if (r->bg_queue_active > 0) {
                r->bg_queue_active--;
            }
            r->experts_loaded++;
        }
    }

    if (do_submit && sqes_queued > 0) {
        int sret = submit_queued(r);
        if (sret < 0) {
            snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret));
            return -1;
        }
        r->submissions++;
    }
    return 0;
}

static int pump_bg_queue(
    expert_slot_reader_t *r, bool do_submit, bool force_for_wait, char *err_buf, size_t err_cap
) {
    return pump_bg_pieces(r, do_submit, force_for_wait, UINT_MAX, 0.0f, err_buf, err_cap);
}

static void finalize_promoted_slots(expert_slot_reader_t *r) {
    for (unsigned i = 0; i < r->promoted_active_cnt; i++) {
        unsigned d = r->promoted_active[i];
        if (d < r->dynamic_slots) {
            if (r->slot_promoted != NULL) {
                r->slot_promoted[d] = 0u;
            }
            if (r->slot_ready != NULL) {
                __atomic_store_n(&r->slot_ready[d], 1u, __ATOMIC_RELEASE);
            }
        }
    }
    r->promoted_active_cnt = 0;
}

static void reader_close(expert_slot_reader_t *r) {
    if (r == NULL) {
        return;
    }
    r->bg_queue_active = 0;
    r->demand_w13_head = 0;
    r->demand_w13_tail = 0;
    r->demand_w2_head = 0;
    r->demand_w2_tail = 0;
    if (r->ring_ready) {
        char err_buf[256];
        /* Every read the kernel took writes into our buffers: wait for all of them, failed
         * ones included, before the buffers go. Reads still queued are never submitted. */
        while (r->kernel_inflight > 0u) {
            unsigned before = r->kernel_inflight;
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0 && r->kernel_inflight == before) {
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
    if (r->stream_event != NULL) {
        (void)r->cuda.ev_destroy(r->stream_event);
        r->stream_event = NULL;
    }
    if (r->copy_stream != NULL) {
        /* The copies read staging and write slots: finish them before either goes. */
        (void)launch_unpack(r);
        (void)r->cuda.stream_sync(r->copy_stream);
        for (unsigned i = 0; i < COPY_MARKS; i++) {
            if (r->marks[i].event != NULL) (void)r->cuda.ev_destroy(r->marks[i].event);
            r->marks[i].event = NULL;
        }
        r->mark_count = 0;
        r->copy_stream = NULL;
    }
    free(r->copy_fifo);
    r->copy_fifo = NULL;
    free(r->tile_free);
    r->tile_free = NULL;
    r->tile_free_top = 0;
    free(r->tile_dst);
    r->tile_dst = NULL;
    free(r->tile_plain);
    r->tile_plain = NULL;
    free(r->tile_bytes);
    r->tile_bytes = NULL;
    free(r->tile_file);
    r->tile_file = NULL;
    for (unsigned i = 0; i < r->pool_file_count; i++) {
        if (r->pool_fds[i] >= 0) {
            close(r->pool_fds[i]);
            r->pool_fds[i] = -1;
        }
        free(r->packed_at[i]);
        r->packed_at[i] = NULL;
        free(r->packed_entries[i]);
        r->packed_entries[i] = NULL;
    }
    r->pool_file_count = 0;
    free(r->w13_meta_free);
    r->w13_meta_free = NULL;
    r->w13_meta_free_top = 0;
    free(r->w2_meta_free);
    r->w2_meta_free = NULL;
    r->w2_meta_free_top = 0;
    free(r->slot_bg_w13_inf);
    r->slot_bg_w13_inf = NULL;
    free(r->slot_bg_w2_inf);
    r->slot_bg_w2_inf = NULL;
    free(r->slot_promoted);
    r->slot_promoted = NULL;
    free(r->slot_aborted);
    r->slot_aborted = NULL;
    free(r->slot_bg_qidx);
    r->slot_bg_qidx = NULL;
    free(r->aborted_done);
    r->aborted_done = NULL;
    free(r->promoted_active);
    r->promoted_active = NULL;
    r->slot_ready = NULL;
    free(r->evict_lc_scratch);
    r->evict_lc_scratch = NULL;
    free(r->evict_prot_scratch);
    r->evict_prot_scratch = NULL;
    free(r->demand_w13_q);
    r->demand_w13_q = NULL;
    r->demand_w13_cap = 0;
    free(r->demand_w2_q);
    r->demand_w2_q = NULL;
    r->demand_w2_cap = 0;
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
    if (!r->ring_ready) {
        PyErr_SetString(PyExc_RuntimeError, "expert slot reader is closed");
        return NULL;
    }
    return r;
}

static int pump_demand_queues(
    expert_slot_reader_t *r,
    bool allow_w2,
    bool w2_full,
    bool wait,
    char *err_buf,
    size_t err_cap
);

/* Collect up to ``most`` of the reads that have arrived, without waiting for any. */
static int collect_arrived(
    expert_slot_reader_t *r, unsigned most, unsigned *count, char *err_buf, size_t err_cap
) {
    struct io_uring_cqe *cqe = NULL;
    while (most-- > 0u && io_uring_peek_cqe(&r->ring, &cqe) == 0 && cqe != NULL) {
        if (consume_cqe(r, cqe, err_buf, err_cap) < 0) return -1;
        (*count)++;
        cqe = NULL;
    }
    return 0;
}

/* Mark what the stream holds now, for the next wait_stream. */
static bool mark_stream(expert_slot_reader_t *r, unsigned long long stream_ptr) {
    if (!r->cuda_loaded) r->cuda_loaded = load_cuda_api(&r->cuda);
    if (!r->cuda_loaded ||
        (r->stream_event == NULL &&
         r->cuda.ev_create(&r->stream_event, CUDA_EVENT_DISABLE_TIMING) != 0) ||
        r->cuda.ev_record(r->stream_event, (void *)(uintptr_t)stream_ptr) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "the expert slot reader could not mark the stream");
        return false;
    }
    return true;
}

/* mark_stream(reader, stream): what the stream gets from here on is not waited for by
 * wait_stream(reader, stream, True). */
static PyObject *py_mark_stream(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OK", &capsule, &stream_ptr)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL || !mark_stream(r, stream_ptr)) {
        return NULL;
    }
    Py_RETURN_NONE;
}

/* wait_stream(reader, stream, marked=False): wait on the CPU until the GPU has run everything
 * the stream holds, or, if marked, what it held at mark_stream. Meanwhile collect the reads that arrive and send the next ones: the drive would
 * stand still otherwise once it has read what it was given. */
static PyObject *py_wait_stream(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned long long stream_ptr = 0;
    int marked = 0;
    if (!PyArg_ParseTuple(args, "OK|p", &capsule, &stream_ptr, &marked)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (marked && r->stream_event == NULL) {
        PyErr_SetString(PyExc_ValueError, "no mark to wait for");
        return NULL;
    }
    if (!marked && !mark_stream(r, stream_ptr)) {
        return NULL;
    }
    char err_buf[256] = {0};
    int err = 0;
    Py_BEGIN_ALLOW_THREADS
    unsigned arrived = 0;
    int state;
    bool waited = false;
    double *until_routes = &r->until_routes_ns[r->launch_waited ? 1 : 0];
    while ((state = r->cuda.ev_query(r->stream_event)) == CUDA_ERROR_NOT_READY && err == 0) {
        waited = true;
        if (r->kernel_inflight == 0u && r->bg_queue_active == 0u) {
            state = r->cuda.ev_sync(r->stream_event); /* the drive has nothing to do */
            break;
        }
        /* With IORING_SETUP_COOP_TASKRUN a finished read shows up only once this thread has
         * been in the kernel. */
        if (r->kernel_inflight > 0u) (void)io_uring_get_events(&r->ring);
        err = collect_arrived(r, 1u, &arrived, err_buf, sizeof(err_buf));
        if (err == 0 && (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u)) {
            err = pump_demand_queues(r, true, r->pending_w13 == 0u, false, err_buf, sizeof(err_buf));
        }
        /* One read a turn: starting one takes 12 us and copying one to its slot about as much,
         * and the caller has a layer to launch as soon as the GPU is done. */
        if (err == 0) {
            double gone = (double)(monotonic_ns() - r->launch_ns);
            bool late = *until_routes > 0.0 && gone + (double)LATE_GUESS_NS > *until_routes;
            err = pump_bg_pieces(
                r, true, false, 1u, late ? LATE_GUESS_CHANCE : 0.0f, err_buf, sizeof(err_buf)
            );
        }
    }
    if (err < 0) state = r->cuda.ev_sync(r->stream_event);
    uint64_t now = monotonic_ns();
    if (r->launch_ns != 0u) {
        /* A step of 2% towards each new time ends at their middle; the few long ones (the
         * drafter between two steps, a prompt) do not move it. */
        bool longer = (double)(now - r->launch_ns) > *until_routes;
        if (*until_routes == 0.0) *until_routes = 1e6;
        else if (!longer) *until_routes *= 0.98;
        else if (waited) *until_routes *= 1.02;
    }
    r->launch_ns = now;
    r->launch_waited = false;
    if (err == 0 && state != 0) {
        snprintf(err_buf, sizeof(err_buf), "waiting for the stream failed: CUDA error %d", state);
        err = -1;
    }
    sync_expert_demand_flag(r);
    if (arrived > 0u) __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS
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
    unsigned long long stream_ptr = 0;

    if (!PyArg_ParseTuple(args, "OiK", &capsule, &role, &stream_ptr)) {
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
        if (r->pending_w13 > 0 || demand_w13_queued(r) > 0) {
            bool bg_busy = (r->pending_bg > 0);
            while (r->pending_w13 > 0 || demand_w13_queued(r) > 0) {
                bool want_w13 =
                    (demand_w13_head_ready(r) &&
                     (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w13 == 0u));
                bool want_w2_lead =
                    (demand_w13_queued(r) == 0 && demand_w2_head_ready(r) &&
                     r->pending_w13 <= 24u && r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES);
                if (want_w13 || want_w2_lead) {
                    if (pump_demand_queues(r, true, false, true, err_buf, sizeof(err_buf)) < 0) {
                        err = -1;
                        break;
                    }
                }
                if (r->pending_w13 == 0 && demand_w13_queued(r) == 0) {
                    break;
                }
                if (reap_cqe_batch(r, 32u, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            uint64_t dt = monotonic_ns() - t0;
            r->w13_wait_ns += dt;
            if (bg_busy) {
                r->w13_wait_bg_busy_ns += dt;
                r->w13_waits_bg_busy++;
            } else {
                r->w13_wait_bg_idle_ns += dt;
                r->w13_waits_bg_idle++;
            }
        }
        if (err == 0 && r->pending_w13 == 0 && demand_w13_queued(r) == 0) {
            if (demand_w2_queued(r) > 0) {
                if (pump_demand_queues(r, true, true, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                }
            }
        }
        /* Background reads stay queued: starting them takes 0.2 ms an expert, and the
         * caller has kernels to launch now. The wait for W2 starts them. */
    } else if (role == ROLE_W2) {
        bool first_turn = true;
        while (err == 0 && (r->pending_w2 > 0 || demand_w2_queued(r) > 0)) {
            bool want_w13 =
                (demand_w13_head_ready(r) &&
                 (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w13 == 0u));
            bool want_w2 =
                (demand_w13_queued(r) == 0 && demand_w2_head_ready(r) &&
                 (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w2 == 0u));
            if (want_w13 || want_w2) {
                if (pump_demand_queues(r, true, true, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (r->pending_w2 == 0 && demand_w2_queued(r) == 0) {
                break;
            }
            /* Guesses follow what is needed while the CPU waits for it. */
            if (pump_bg_pieces(r, true, false, first_turn ? UINT_MAX : 1u, 0.0f, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
            first_turn = false;
            if (reap_cqe_batch(r, 32u, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->launch_ns = monotonic_ns();
        r->launch_waited = true;
        r->w2_wait_ns += r->launch_ns - t0;
        if (err == 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
            demand_w13_queued(r) == 0 && demand_w2_queued(r) == 0) {
            finalize_promoted_slots(r); /* and kernels to launch again: see above */
        }
    } else {
        while (r->pending_w13 > 0 || r->pending_w2 > 0 ||
               demand_w13_queued(r) > 0 || demand_w2_queued(r) > 0) {
            bool want_w13 =
                (demand_w13_head_ready(r) &&
                 (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w13 == 0u));
            bool w2_full = (r->pending_w13 == 0);
            bool want_w2 =
                (demand_w13_queued(r) == 0 && demand_w2_head_ready(r) &&
                 (w2_full ? (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w2 == 0u)
                          : (r->pending_w13 <= 24u && r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES)));
            if (want_w13 || want_w2) {
                if (pump_demand_queues(r, true, w2_full, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (r->pending_w13 == 0 && r->pending_w2 == 0 &&
                demand_w13_queued(r) == 0 && demand_w2_queued(r) == 0) {
                break;
            }
            if (reap_cqe_batch(r, 32u, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->w2_wait_ns += monotonic_ns() - t0;
        if (err == 0) {
            finalize_promoted_slots(r);
            if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
            }
        }
    }
    if (err == 0) {
        err = order_after_copies(r, (void *)(uintptr_t)stream_ptr, err_buf, sizeof(err_buf));
    }
    sync_expert_demand_flag(r);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_sync_copies(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    int err = 0;
    Py_BEGIN_ALLOW_THREADS
    err = sync_copies(r);
    Py_END_ALLOW_THREADS
    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, "waiting for expert copies failed");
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
        "{s:O,s:O,s:O,s:I,s:I,s:I,s:I,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "o_direct", r->o_direct ? Py_True : Py_False,
        "buffers_registered", r->buffers_registered ? Py_True : Py_False,
        "files_registered", r->files_registered ? Py_True : Py_False,
        "pending_w13", r->pending_w13,
        "pending_w2", r->pending_w2,
        "pending_bg", r->pending_bg,
        "bg_queue_active", r->bg_queue_active,
        "piece_bytes", (unsigned long long)r->piece_bytes,
        "pieces_unpacked", (unsigned long long)r->pieces_unpacked,
        "unpack_launches", (unsigned long long)r->unpack_launches,
        "inflight_bytes", (unsigned long long)r->inflight_bytes,
        "bg_inflight_bytes", (unsigned long long)r->bg_inflight_bytes,
        "total_bytes_read", (unsigned long long)r->total_bytes_read,
        "plain_bytes_read", (unsigned long long)r->plain_bytes_read,
        "w13_bytes_read", (unsigned long long)r->w13_bytes_read,
        "w2_bytes_read", (unsigned long long)r->w2_bytes_read,
        "bg_bytes_read", (unsigned long long)r->bg_bytes_read,
        "w13_wait_ns", (unsigned long long)r->w13_wait_ns,
        "w13_wait_bg_busy_ns", (unsigned long long)r->w13_wait_bg_busy_ns,
        "w13_wait_bg_idle_ns", (unsigned long long)r->w13_wait_bg_idle_ns,
        "w13_waits_bg_busy", (unsigned long long)r->w13_waits_bg_busy,
        "w13_waits_bg_idle", (unsigned long long)r->w13_waits_bg_idle,
        "w2_wait_ns", (unsigned long long)r->w2_wait_ns,
        "submissions", (unsigned long long)r->submissions,
        "experts_loaded", (unsigned long long)r->experts_loaded,
        "bg_promoted", (unsigned long long)r->bg_promoted,
        "bg_cancelled_unstarted", (unsigned long long)r->bg_cancelled_unstarted,
        "bg_aborted_partial", (unsigned long long)r->bg_aborted_partial,
        "lba_ordered_submissions", (unsigned long long)r->lba_ordered_submissions,
        "contiguous_slot_pairs", (unsigned long long)r->contiguous_slot_pairs,
        "copies_issued", (unsigned long long)r->copy_issued,
        "copy_wait_ns", (unsigned long long)r->copy_wait_ns
    );
}

/* How many slots of this size one registered buffer holds. */
static unsigned slots_per_buffer(size_t slot_bytes) {
    size_t n = POOL_CHUNK_TARGET / (slot_bytes ? slot_bytes : 1u);
    return (unsigned)(n > 0 ? n : 1u);
}

/* Describe count slots from base as buffers of up to per_buffer slots. */
static void add_buffers(
    struct iovec *iov, char *base, unsigned count, size_t slot_bytes, unsigned per_buffer
) {
    for (unsigned s0 = 0; s0 < count; s0 += per_buffer, iov++) {
        unsigned n = (count - s0 < per_buffer) ? count - s0 : per_buffer;
        iov->iov_base = base + (size_t)s0 * slot_bytes;
        iov->iov_len = (size_t)n * slot_bytes;
    }
}

static PyObject *py_open_pool_reader(PyObject *self, PyObject *args) {
    (void)self;
    unsigned total_slots = 0;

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
    unsigned long long slot_ready_ptr = 0;
    unsigned meta_staging_slots = 0;
    unsigned long long tile_staging_ptr = 0;
    unsigned tile_pieces = 0;
    unsigned long long copy_stream_ptr = 0;

    if (!PyArg_ParseTuple(
            args,
            "IKnKnKnKnnKnKnKnKnnKKIKIK",
            &total_slots,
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
            &meta_staging_ptr,
            &slot_ready_ptr,
            &meta_staging_slots,
            &tile_staging_ptr,
            &tile_pieces,
            &copy_stream_ptr
        )) {
        return NULL;
    }
    if (tile_pieces == 0u || tile_pieces > 0xFFFFu || tile_staging_ptr == 0ull) {
        PyErr_SetString(PyExc_ValueError, "tile staging is 1 to 65535 pieces");
        return NULL;
    }

    expert_slot_reader_t *r = (expert_slot_reader_t *)calloc(1, sizeof(*r));
    if (r == NULL) {
        return PyErr_NoMemory();
    }
    for (unsigned i = 0; i < MAX_POOL_FILES; i++) {
        r->pool_fds[i] = -1;
    }
    r->dynamic_slots = total_slots;
    r->meta_staging_slots = (meta_staging_slots > 0 && meta_staging_slots <= total_slots)
        ? meta_staging_slots
        : total_slots;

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
    r->slot_ready = slot_ready_ptr ? (uint8_t *)(uintptr_t)slot_ready_ptr : NULL;
    r->piece_bytes = PIECE_BYTES;
    r->knee_bytes = KNEE_BYTES;
    r->pred_cap_bytes = PRED_CAP_BYTES;
    r->demand_cap_bytes = DEMAND_INFLIGHT_CAP_BYTES;
    r->low_bg_cap_bytes = LOW_BG_CAP_BYTES;
    if (total_slots > 0) {
        r->slot_bg_w13_inf = (uint16_t *)calloc(total_slots, sizeof(uint16_t));
        r->slot_bg_w2_inf = (uint16_t *)calloc(total_slots, sizeof(uint16_t));
        r->slot_promoted = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->slot_aborted = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->slot_bg_qidx = (int16_t *)malloc((size_t)total_slots * sizeof(int16_t));
        r->aborted_done = (int32_t *)malloc((size_t)total_slots * sizeof(int32_t));
        r->promoted_active = (uint32_t *)malloc((size_t)total_slots * sizeof(uint32_t));
        r->evict_lc_scratch = (int64_t *)malloc((size_t)total_slots * sizeof(int64_t));
        r->evict_prot_scratch = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->w13_meta_free = (uint32_t *)malloc((size_t)r->meta_staging_slots * sizeof(uint32_t));
        r->w2_meta_free = (uint32_t *)malloc((size_t)r->meta_staging_slots * sizeof(uint32_t));
        r->tile_staging = (char *)(uintptr_t)tile_staging_ptr;
        r->tile_pieces = tile_pieces;
        r->tile_free = (uint32_t *)malloc((size_t)tile_pieces * sizeof(uint32_t));
        r->tile_dst = (char **)calloc(tile_pieces, sizeof(char *));
        r->tile_plain = (uint32_t *)calloc(tile_pieces, sizeof(uint32_t));
        r->tile_bytes = (uint32_t *)calloc(tile_pieces, sizeof(uint32_t));
        r->tile_file = (uint8_t *)calloc(tile_pieces, sizeof(uint8_t));
        r->copy_fifo_cap = tile_pieces + 2u * r->meta_staging_slots;
        r->copy_fifo = (uint32_t *)malloc((size_t)r->copy_fifo_cap * sizeof(uint32_t));
        if (r->tile_free == NULL || r->tile_dst == NULL || r->copy_fifo == NULL ||
            r->tile_plain == NULL || r->tile_bytes == NULL || r->tile_file == NULL ||
            r->slot_bg_w13_inf == NULL || r->slot_bg_w2_inf == NULL ||
            r->slot_promoted == NULL || r->slot_aborted == NULL ||
            r->slot_bg_qidx == NULL || r->aborted_done == NULL ||
            r->promoted_active == NULL ||
            r->evict_lc_scratch == NULL || r->evict_prot_scratch == NULL ||
            r->w13_meta_free == NULL || r->w2_meta_free == NULL) {
            reader_close(r);
            free(r);
            return PyErr_NoMemory();
        }
        for (unsigned i = 0; i < total_slots; i++) {
            r->slot_bg_qidx[i] = -1;
        }
        for (unsigned i = 0; i < r->meta_staging_slots; i++) {
            unsigned rev = r->meta_staging_slots - 1u - i;
            r->w13_meta_free[i] = rev;
            r->w2_meta_free[i] = rev;
        }
        r->w13_meta_free_top = r->meta_staging_slots;
        r->w2_meta_free_top = r->meta_staging_slots;
        for (unsigned i = 0; i < tile_pieces; i++) {
            r->tile_free[i] = tile_pieces - 1u - i;
        }
        r->tile_free_top = tile_pieces;
    }
    if (copy_stream_ptr != 0ull) {
        bool ok = r->cuda_loaded = load_cuda_api(&r->cuda);
        for (unsigned i = 0; ok && i < COPY_MARKS; i++) {
            ok = r->cuda.ev_create(&r->marks[i].event, CUDA_EVENT_DISABLE_TIMING) == 0;
        }
        if (ok) {
            r->copy_stream = (void *)(uintptr_t)copy_stream_ptr;
        } else {
            for (unsigned i = 0; i < COPY_MARKS; i++) {
                if (r->marks[i].event != NULL) (void)r->cuda.ev_destroy(r->marks[i].event);
                r->marks[i].event = NULL;
            }
            reader_close(r);
            free(r);
            PyErr_SetString(PyExc_RuntimeError, "the expert slot reader could not set up CUDA copies");
            return NULL;
        }
    }

    int ret = init_reader_ring(&r->ring, RING_DEPTH);
    if (ret < 0) {
        reader_close(r);
        free(r);
        errno = -ret;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    r->ring_ready = true;

    if (io_uring_register_files_sparse(&r->ring, MAX_POOL_FILES) == 0) {
        r->files_registered = true;
    }

    if (total_slots > 0) {
        r->meta_spc = slots_per_buffer(r->meta_slot_stride);
        r->meta_chunks = (r->meta_staging_slots + r->meta_spc - 1u) / r->meta_spc;

        unsigned iov_count = META_BUFFERS + r->meta_chunks;
        if (iov_count <= 1024u) {
            r->iovecs = (struct iovec *)calloc(iov_count, sizeof(struct iovec));
            if (r->iovecs == NULL) {
                reader_close(r);
                free(r);
                return PyErr_NoMemory();
            }
            r->iovec_count = iov_count;
            struct iovec *iov = r->iovecs;
            iov->iov_base = r->tile_staging;
            iov->iov_len = (size_t)tile_pieces * PIECE_BYTES;
            iov++;
            add_buffers(iov, r->meta_staging, r->meta_staging_slots, r->meta_slot_stride, r->meta_spc);
            if (io_uring_register_buffers(&r->ring, r->iovecs, iov_count) == 0) {
                r->buffers_registered = true;
            }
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

/* set_queue_limits(reader, piece, predicted, low) (tests only): smaller limits in bytes, so
 * that a queue of small experts still has to wait. */
static PyObject *py_set_queue_limits(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_ssize_t piece = 0, pred_cap = 0, low_bg_cap = 0;
    if (!PyArg_ParseTuple(args, "Onnn", &capsule, &piece, &pred_cap, &low_bg_cap)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (piece <= 0 || piece % 4096 != 0 || (unsigned long long)piece > PIECE_BYTES ||
        pred_cap <= 0 || low_bg_cap <= 0) {
        PyErr_SetString(PyExc_ValueError, "a piece is a multiple of 4096 bytes up to 1 MiB, and every limit is positive");
        return NULL;
    }
    r->piece_bytes = (size_t)piece;
    r->pred_cap_bytes = (size_t)pred_cap;
    r->low_bg_cap_bytes = (size_t)low_bg_cap;
    Py_RETURN_NONE;
}

static PyObject *py_register_pool_file(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    const char *path = NULL;
    unsigned num_experts = 0;
    if (!PyArg_ParseTuple(args, "OsI", &capsule, &path, &num_experts)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (r->pool_file_count >= MAX_POOL_FILES) {
        PyErr_SetString(PyExc_RuntimeError, "exceeded MAX_POOL_FILES in pool reader");
        return NULL;
    }

    bool used_odirect = false;
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
        used_odirect = true;
    } else if (errno == EINVAL) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
        }
    } else {
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    }

    unsigned fidx = r->pool_file_count;
    r->pool_fds[fidx] = fd;
    r->packed_form[fidx] = fidx;
    r->pool_num_experts[fidx] = num_experts;
    if (fidx == 0) {
        r->o_direct = used_odirect;
    } else if (!used_odirect) {
        r->o_direct = false;
    }

    struct stat st;
    r->pool_header_bytes[fidx] = 0;
    if (fstat(fd, &st) == 0) {
        size_t body_bytes = (size_t)num_experts * r->expert_stride;
        if ((size_t)st.st_size >= (size_t)PACK_HEADER_BYTES + body_bytes) {
            r->pool_header_bytes[fidx] = (size_t)PACK_HEADER_BYTES;
        }
    }
    if (r->files_registered) {
        if (io_uring_register_files_update(&r->ring, fidx, &fd, 1) < 0) {
            io_uring_unregister_files(&r->ring);
            r->files_registered = false;
        }
    }
    r->pool_file_count++;
    return PyLong_FromUnsignedLong(fidx);
}

/* set_packed(reader, file_idx, at, entries, tables, plain, least): the file's tiles are
 * packed. at: where the parts of its experts begin (packed_at), and the end; entries: the
 * tables; tables: the GPU's copy of them. A call that reads at least `least` experts of the
 * file `plain`, which holds the same ones, reads them from this one. */
static PyObject *py_set_packed(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned f = 0;
    Py_buffer at = {0}, entries = {0};
    unsigned long long tables = 0;
    unsigned plain = 0, least = 0;
    if (!PyArg_ParseTuple(args, "OIy*y*KII", &capsule, &f, &at, &entries, &tables, &plain, &least)) {
        return NULL;
    }
    PyObject *result = NULL;
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) goto done;
    size_t parts = (r->w13_tiles_slot_bytes + PIECE_BYTES - 1u) / PIECE_BYTES +
                   (r->w2_tiles_slot_bytes + PIECE_BYTES - 1u) / PIECE_BYTES + 2u;
    if (f >= r->pool_file_count || r->packed_at[f] != NULL || r->piece_bytes != PIECE_BYTES ||
        plain >= r->pool_file_count || r->pool_num_experts[plain] != r->pool_num_experts[f] ||
        (size_t)at.len != (r->pool_num_experts[f] * parts + 1u) * sizeof(uint32_t) ||
        (size_t)entries.len != PACKED_ENTRIES * sizeof(uint16_t)) {
        PyErr_SetString(PyExc_ValueError, "not the parts and tables of a registered file");
        goto done;
    }
    const uint32_t *pages = (const uint32_t *)at.buf;
    for (size_t i = 0; i < r->pool_num_experts[f] * parts; i++) {
        size_t part = i % parts, w13 = (r->w13_tiles_slot_bytes + PIECE_BYTES - 1u) / PIECE_BYTES;
        size_t meta = part == w13 ? r->w13_meta_aligned_bytes
                      : part == parts - 1u ? r->w2_meta_aligned_bytes : 0u;
        size_t nbytes = pages[i + 1u] > pages[i] ? (size_t)(pages[i + 1u] - pages[i]) * PACKED_PAGE : 0u;
        if (nbytes == 0u || (meta != 0u ? nbytes != meta : nbytes > PIECE_BYTES)) {
            PyErr_Format(PyExc_ValueError, "part %zu of expert %zu has a wrong size", part, i / parts);
            goto done;
        }
    }
    r->packed_at[f] = (uint32_t *)malloc((size_t)at.len);
    r->packed_entries[f] = (uint16_t *)malloc((size_t)entries.len);
    if (r->packed_at[f] == NULL || r->packed_entries[f] == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    memcpy(r->packed_at[f], at.buf, (size_t)at.len);
    memcpy(r->packed_entries[f], entries.buf, (size_t)entries.len);
    r->packed_tables[f] = tables;
    r->packed_form[plain] = f;
    r->packed_least[plain] = least;
    result = Py_NewRef(Py_None);
done:
    PyBuffer_Release(&at);
    PyBuffer_Release(&entries);
    return result;
}

/* set_unpacker(reader, function, memory, pieces, most): the kernel for packed tiles, pieces of
 * PIECE_BYTES of GPU memory for what it reads, or 0 to read the staging, and how many pieces
 * it takes at most in one launch. */
static PyObject *py_set_unpacker(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned long long function = 0, memory = 0;
    unsigned pieces = 0, most = 0;
    if (!PyArg_ParseTuple(args, "OKKII", &capsule, &function, &memory, &pieces, &most)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    void *dl = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    r->cuda.launch_kernel =
        dl != NULL ? (cu_launch_kernel_fn)(uintptr_t)dlsym(dl, "cuLaunchKernel") : NULL;
    if (r->copy_stream == NULL || r->cuda.launch_kernel == NULL || function == 0ull ||
        most == 0u || most > UNPACK_BATCH || (memory != 0ull && pieces < most) || r->unpack_count != 0u) {
        PyErr_SetString(PyExc_ValueError, "unpacking needs the GPU, a kernel and its memory");
        return NULL;
    }
    r->unpack_function = (void *)(uintptr_t)function;
    r->unpack_memory = (char *)(uintptr_t)memory;
    r->unpack_pieces = pieces;
    r->unpack_most = most;
    r->unpack_next = 0u;
    Py_RETURN_NONE;
}

/* pack_tiles(entries, one_zero, tiles, out): pack a role's tiles, piece after piece, each from
 * a new page of out on, and return the bytes of each. A piece that packing does not make a
 * page smaller stays as it is. */
static PyObject *py_pack_tiles(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer entries = {0}, tiles = {0}, out = {0};
    int only_one_zero = 0;
    if (!PyArg_ParseTuple(args, "y*py*w*", &entries, &only_one_zero, &tiles, &out)) {
        return NULL;
    }
    PyObject *result = NULL;
    size_t sizes[256];
    size_t pieces = ((size_t)tiles.len + PIECE_BYTES - 1u) / PIECE_BYTES;
    packed_codes_t *codes = (packed_codes_t *)malloc(sizeof(*codes));
    bool good = codes != NULL && entries.len == (Py_ssize_t)(PACKED_ENTRIES * sizeof(uint16_t)) &&
                tiles.len % PACKED_PAGE == 0 && out.len >= tiles.len && pieces <= 256u;
    if (good) {
        Py_BEGIN_ALLOW_THREADS
        good = packed_codes(codes, (const uint16_t *)entries.buf, only_one_zero != 0);
        uint8_t *dst = (uint8_t *)out.buf;
        for (size_t i = 0; good && i < pieces; i++) {
            const uint8_t *src = (const uint8_t *)tiles.buf + i * PIECE_BYTES;
            size_t plain = (size_t)tiles.len - i * PIECE_BYTES;
            if (plain > PIECE_BYTES) plain = PIECE_BYTES;
            size_t used = pack_piece(codes, src, plain, dst, plain - PACKED_PAGE);
            sizes[i] = used == 0u ? plain : (used + PACKED_PAGE - 1u) / PACKED_PAGE * PACKED_PAGE;
            if (used == 0u) {
                memcpy(dst, src, plain);
            } else {
                memset(dst + used, 0, sizes[i] - used);
            }
            dst += sizes[i];
        }
        Py_END_ALLOW_THREADS
    }
    free(codes);
    if (!good) {
        PyErr_SetString(PyExc_ValueError, "tables without a code for every byte, or buffers of a wrong size");
    } else if ((result = PyTuple_New((Py_ssize_t)pieces)) != NULL) {
        for (size_t i = 0; i < pieces; i++) {
            PyTuple_SET_ITEM(result, (Py_ssize_t)i, PyLong_FromSize_t(sizes[i]));
        }
    }
    PyBuffer_Release(&entries);
    PyBuffer_Release(&tiles);
    PyBuffer_Release(&out);
    return result;
}

/* unpack_tiles(entries, packed, out): the plain bytes of one packed piece. */
static PyObject *py_unpack_tiles(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer entries = {0}, packed = {0}, out = {0};
    if (!PyArg_ParseTuple(args, "y*y*w*", &entries, &packed, &out)) {
        return NULL;
    }
    bool good = entries.len == (Py_ssize_t)(PACKED_ENTRIES * sizeof(uint16_t)) && packed.len <= out.len;
    if (good) {
        Py_BEGIN_ALLOW_THREADS
        if (packed.len == out.len) {
            memcpy(out.buf, packed.buf, (size_t)out.len);
        } else {
            unpack_piece((const uint16_t *)entries.buf, (const uint8_t *)packed.buf, (uint8_t *)out.buf, (size_t)out.len);
        }
        Py_END_ALLOW_THREADS
    } else {
        PyErr_SetString(PyExc_ValueError, "buffers of a wrong size");
    }
    PyBuffer_Release(&entries);
    PyBuffer_Release(&packed);
    PyBuffer_Release(&out);
    if (!good) return NULL;
    Py_RETURN_NONE;
}

static int enqueue_one_bg_req(
    expert_slot_reader_t *r,
    unsigned tier,
    unsigned file_idx,
    unsigned expert,
    unsigned dyn_slot,
    long long target_step,
    float prob
) {
    if (r->slot_ready != NULL) {
        __atomic_store_n(&r->slot_ready[dyn_slot], 0u, __ATOMIC_RELEASE);
    }
    if (r->slot_promoted != NULL) r->slot_promoted[dyn_slot] = 0u;
    if (r->slot_aborted != NULL) r->slot_aborted[dyn_slot] = 0u;
    if (r->slot_bg_w13_inf != NULL) r->slot_bg_w13_inf[dyn_slot] = 0u;
    if (r->slot_bg_w2_inf != NULL) r->slot_bg_w2_inf[dyn_slot] = 0u;

    int qidx = (r->slot_bg_qidx != NULL) ? (int)r->slot_bg_qidx[dyn_slot] : -1;
    if (qidx < 0 || qidx >= (int)MAX_BG_QUEUE || !r->bg_queue[qidx].active) {
        qidx = -1;
        for (unsigned i = 0; i < MAX_BG_QUEUE; i++) {
            if (!r->bg_queue[i].active) {
                qidx = (int)i;
                break;
            }
        }
    } else {
        if (r->bg_queue_active > 0) r->bg_queue_active--;
    }
    if (qidx < 0) {
        return -1;
    }

    bg_req_t *q = &r->bg_queue[qidx];
    q->active = true;
    q->tier = tier;
    q->file_idx = file_idx;
    q->expert = expert;
    q->dyn_slot = dyn_slot;
    q->target_step = target_step;
    q->prob = prob;
    q->w13_off = 0;
    q->w13_meta_sent = false;
    q->w2_off = 0;
    q->w2_meta_sent = false;
    if (r->slot_bg_qidx != NULL) {
        r->slot_bg_qidx[dyn_slot] = (int16_t)qidx;
    }
    r->bg_queue_active++;
    return 0;
}

static int submit_pool_w13_range(
    expert_slot_reader_t *r,
    unsigned f,
    unsigned e,
    unsigned d,
    size_t start_off,
    bool need_meta,
    unsigned *sqes_added,
    char *err_buf,
    size_t err_cap
) {
    size_t step_sz = r->piece_bytes;

    for (size_t off = start_off; off < r->w13_tiles_slot_bytes; ) {
        size_t chunk = r->w13_tiles_slot_bytes - off;
        if (chunk > step_sz) chunk = step_sz;
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               !tiles_ready(r, 1u, true)) {
            if (*sqes_added > 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret_bp));
                    return -1;
                }
                r->submissions++;
                *sqes_added = 0;
            }
            if (reap_cqe_batch(r, 32u, err_buf, err_cap) < 0) {
                return -1;
            }
        }
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (sqe == NULL) {
            sqe = next_sqe(r, err_buf, err_cap);
            if (sqe == NULL) {
                return -1;
            }
            r->submissions++;
            *sqes_added = 0;
        }
        tile_read_t tile = take_tile_read(r, f, e, d, false, off, chunk);
        prep_pool_sqe(
            r,
            sqe,
            f,
            tile.buf,
            tile.nbytes,
            tile.at,
            TILE_BUFFER,
            make_sqe_tag(d, KIND_W13_TILES, tile.piece, tile.nbytes)
        );
        r->pending_w13++;
        (*sqes_added)++;
        off += chunk;
    }

    if (need_meta) {
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               !staging_ready(r, &r->w13_meta_free_top, 1u, true)) {
            if (*sqes_added > 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret_bp));
                    return -1;
                }
                r->submissions++;
                *sqes_added = 0;
            }
            if (reap_cqe_batch(r, 32u, err_buf, err_cap) < 0) {
                return -1;
            }
        }
        unsigned mslot = r->w13_meta_free[--r->w13_meta_free_top];
        unsigned meta_bidx = META_BUFFERS + mslot / r->meta_spc;
        struct io_uring_sqe *sqe_meta = io_uring_get_sqe(&r->ring);
        if (sqe_meta == NULL) {
            sqe_meta = next_sqe(r, err_buf, err_cap);
            if (sqe_meta == NULL) {
                return -1;
            }
            r->submissions++;
            *sqes_added = 0;
        }
        prep_pool_sqe(
            r,
            sqe_meta,
            f,
            r->meta_staging + (size_t)mslot * r->meta_slot_stride,
            r->w13_meta_aligned_bytes,
            file_part(r, f, e, false, r->w13_tiles_slot_bytes, 0u).at,
            meta_bidx,
            make_sqe_tag(d, KIND_W13_META, mslot, r->w13_meta_aligned_bytes)
        );
        r->pending_w13++;
        (*sqes_added)++;
    }
    return 0;
}

static int submit_pool_w2_range(
    expert_slot_reader_t *r,
    unsigned f,
    unsigned e,
    unsigned d,
    size_t start_off,
    bool need_meta,
    unsigned *sqes_added,
    char *err_buf,
    size_t err_cap
) {
    size_t step_sz = r->piece_bytes;

    for (size_t off = start_off; off < r->w2_tiles_slot_bytes; ) {
        size_t chunk = r->w2_tiles_slot_bytes - off;
        if (chunk > step_sz) chunk = step_sz;
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               !tiles_ready(r, 1u, true)) {
            if (*sqes_added > 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret_bp));
                    return -1;
                }
                r->submissions++;
                *sqes_added = 0;
            }
            if (reap_cqe_batch(r, 32u, err_buf, err_cap) < 0) {
                return -1;
            }
        }
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (sqe == NULL) {
            sqe = next_sqe(r, err_buf, err_cap);
            if (sqe == NULL) {
                return -1;
            }
            r->submissions++;
            *sqes_added = 0;
        }
        tile_read_t tile = take_tile_read(r, f, e, d, true, off, chunk);
        prep_pool_sqe(
            r,
            sqe,
            f,
            tile.buf,
            tile.nbytes,
            tile.at,
            TILE_BUFFER,
            make_sqe_tag(d, KIND_W2_TILES, tile.piece, tile.nbytes)
        );
        r->pending_w2++;
        (*sqes_added)++;
        off += chunk;
    }

    if (need_meta) {
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               !staging_ready(r, &r->w2_meta_free_top, 1u, true)) {
            if (*sqes_added > 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret_bp));
                    return -1;
                }
                r->submissions++;
                *sqes_added = 0;
            }
            if (reap_cqe_batch(r, 32u, err_buf, err_cap) < 0) {
                return -1;
            }
        }
        unsigned mslot = r->w2_meta_free[--r->w2_meta_free_top];
        unsigned meta_bidx = META_BUFFERS + mslot / r->meta_spc;
        struct io_uring_sqe *sqe_meta = io_uring_get_sqe(&r->ring);
        if (sqe_meta == NULL) {
            sqe_meta = next_sqe(r, err_buf, err_cap);
            if (sqe_meta == NULL) {
                return -1;
            }
            r->submissions++;
            *sqes_added = 0;
        }
        prep_pool_sqe(
            r,
            sqe_meta,
            f,
            r->meta_staging + (size_t)mslot * r->meta_slot_stride + r->w13_meta_aligned_bytes,
            r->w2_meta_aligned_bytes,
            file_part(r, f, e, true, r->w2_tiles_slot_bytes, 0u).at,
            meta_bidx,
            make_sqe_tag(d, KIND_W2_META, mslot, r->w2_meta_aligned_bytes)
        );
        r->pending_w2++;
        (*sqes_added)++;
    }
    return 0;
}

static int push_demand_w13(
    expert_slot_reader_t *r,
    unsigned f,
    unsigned e,
    unsigned d,
    size_t start_off,
    bool need_meta,
    char *err_buf,
    size_t err_cap
) {
    if (r->demand_w13_head == r->demand_w13_tail) {
        r->demand_w13_head = 0;
        r->demand_w13_tail = 0;
    }
    if (r->demand_w13_tail == r->demand_w13_cap) {
        if (r->demand_w13_head > 0) {
            unsigned n = r->demand_w13_tail - r->demand_w13_head;
            memmove(
                r->demand_w13_q,
                r->demand_w13_q + r->demand_w13_head,
                (size_t)n * sizeof(*r->demand_w13_q)
            );
            r->demand_w13_head = 0;
            r->demand_w13_tail = n;
        } else {
            unsigned new_cap = r->demand_w13_cap ? (r->demand_w13_cap * 2u) : 256u;
            void *p = realloc(r->demand_w13_q, (size_t)new_cap * sizeof(*r->demand_w13_q));
            if (p == NULL) {
                snprintf(err_buf, err_cap, "out of memory growing demand_w13_q");
                return -1;
            }
            r->demand_w13_q = p;
            r->demand_w13_cap = new_cap;
        }
    }
    r->demand_w13_q[r->demand_w13_tail].file_idx = f;
    r->demand_w13_q[r->demand_w13_tail].expert = e;
    r->demand_w13_q[r->demand_w13_tail].dyn_slot = d;
    r->demand_w13_q[r->demand_w13_tail].start_off = start_off;
    r->demand_w13_q[r->demand_w13_tail].need_meta = need_meta;
    r->demand_w13_tail++;
    return 0;
}

static int push_demand_w2(
    expert_slot_reader_t *r,
    unsigned f,
    unsigned e,
    unsigned d,
    size_t start_off,
    bool need_meta,
    char *err_buf,
    size_t err_cap
) {
    if (r->demand_w2_head == r->demand_w2_tail) {
        r->demand_w2_head = 0;
        r->demand_w2_tail = 0;
    }
    if (r->demand_w2_tail == r->demand_w2_cap) {
        if (r->demand_w2_head > 0) {
            unsigned n = r->demand_w2_tail - r->demand_w2_head;
            memmove(
                r->demand_w2_q,
                r->demand_w2_q + r->demand_w2_head,
                (size_t)n * sizeof(*r->demand_w2_q)
            );
            r->demand_w2_head = 0;
            r->demand_w2_tail = n;
        } else {
            unsigned new_cap = r->demand_w2_cap ? (r->demand_w2_cap * 2u) : 256u;
            void *p = realloc(r->demand_w2_q, (size_t)new_cap * sizeof(*r->demand_w2_q));
            if (p == NULL) {
                snprintf(err_buf, err_cap, "out of memory growing demand_w2_q");
                return -1;
            }
            r->demand_w2_q = p;
            r->demand_w2_cap = new_cap;
        }
    }
    r->demand_w2_q[r->demand_w2_tail].file_idx = f;
    r->demand_w2_q[r->demand_w2_tail].expert = e;
    r->demand_w2_q[r->demand_w2_tail].dyn_slot = d;
    r->demand_w2_q[r->demand_w2_tail].start_off = start_off;
    r->demand_w2_q[r->demand_w2_tail].need_meta = need_meta;
    r->demand_w2_tail++;
    return 0;
}

/* Start the queued demand reads that have room. With wait, wait for copies that hold the
 * staging they need. */
static int pump_demand_queues(
    expert_slot_reader_t *r,
    bool allow_w2,
    bool w2_full,
    bool wait,
    char *err_buf,
    size_t err_cap
) {
    size_t step_sz = r->piece_bytes;
    unsigned sqes_added = 0u;

    while (r->demand_w13_head < r->demand_w13_tail) {
        unsigned idx = r->demand_w13_head;
        unsigned f = r->demand_w13_q[idx].file_idx;
        unsigned e = r->demand_w13_q[idx].expert;
        unsigned d = r->demand_w13_q[idx].dyn_slot;
        size_t start_off = r->demand_w13_q[idx].start_off;
        bool need_meta = r->demand_w13_q[idx].need_meta;
        unsigned need_sqes = calc_range_sqes(r->w13_tiles_slot_bytes, start_off, step_sz, need_meta);
        if (r->inflight_bytes >= r->demand_cap_bytes &&
            (r->pending_w13 + r->pending_w2) > 0u) {
            break;
        }
        unsigned need_tiles = need_sqes - (need_meta ? 1u : 0u);
        if (need_meta && !staging_ready(r, &r->w13_meta_free_top, 1u, wait)) {
            break;
        }
        if (need_tiles <= r->tile_pieces && !tiles_ready(r, need_tiles, wait)) {
            break;
        }
        if (need_sqes < RING_DEPTH) {
            if (r->pending_w13 + r->pending_w2 + r->pending_bg + need_sqes >= RING_DEPTH) {
                break;
            }
            if (io_uring_sq_space_left(&r->ring) < need_sqes) {
                if (sqes_added > 0u) {
                    int sret = submit_queued(r);
                    if (sret < 0) {
                        snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret));
                        return -1;
                    }
                    r->submissions++;
                    sqes_added = 0u;
                }
                if (io_uring_sq_space_left(&r->ring) < need_sqes) {
                    break;
                }
            }
        }
        r->demand_w13_head++;
        if (submit_pool_w13_range(
                r, f, e, d, start_off, need_meta, &sqes_added, err_buf, err_cap
            ) < 0) {
            return -1;
        }
    }
    if (r->demand_w13_head == r->demand_w13_tail) {
        r->demand_w13_head = 0;
        r->demand_w13_tail = 0;
    }

    if (allow_w2 && r->demand_w13_head == r->demand_w13_tail) {
        while (r->demand_w2_head < r->demand_w2_tail) {
            unsigned idx = r->demand_w2_head;
            unsigned f = r->demand_w2_q[idx].file_idx;
            unsigned e = r->demand_w2_q[idx].expert;
            unsigned d = r->demand_w2_q[idx].dyn_slot;
            size_t start_off = r->demand_w2_q[idx].start_off;
            bool need_meta = r->demand_w2_q[idx].need_meta;
            unsigned need_sqes = calc_range_sqes(r->w2_tiles_slot_bytes, start_off, step_sz, need_meta);
            if (!w2_full && r->pending_w13 > 0u) {
                if (r->pending_w13 > 24u ||
                    (r->inflight_bytes >= DEMAND_REFILL_LOW_BYTES && r->pending_w2 > 0u)) {
                    break;
                }
            }
            if (r->inflight_bytes >= r->demand_cap_bytes &&
                (r->pending_w13 + r->pending_w2) > 0u) {
                break;
            }
            unsigned need_tiles = need_sqes - (need_meta ? 1u : 0u);
            if (need_meta && !staging_ready(r, &r->w2_meta_free_top, 1u, wait)) {
                break;
            }
            if (need_tiles <= r->tile_pieces && !tiles_ready(r, need_tiles, wait)) {
                break;
            }
            if (need_sqes < RING_DEPTH) {
                if (r->pending_w13 + r->pending_w2 + r->pending_bg + need_sqes >= RING_DEPTH) {
                    break;
                }
                if (io_uring_sq_space_left(&r->ring) < need_sqes) {
                    if (sqes_added > 0u) {
                        int sret = submit_queued(r);
                        if (sret < 0) {
                            snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret));
                            return -1;
                        }
                        r->submissions++;
                        sqes_added = 0u;
                    }
                    if (io_uring_sq_space_left(&r->ring) < need_sqes) {
                        break;
                    }
                }
            }
            r->demand_w2_head++;
            if (submit_pool_w2_range(
                    r, f, e, d, start_off, need_meta, &sqes_added, err_buf, err_cap
                ) < 0) {
                return -1;
            }
        }
        if (r->demand_w2_head == r->demand_w2_tail) {
            r->demand_w2_head = 0;
            r->demand_w2_tail = 0;
        }
    }

    if (sqes_added > 0u) {
        int sret = submit_queued(r);
        if (sret < 0) {
            snprintf(err_buf, err_cap, "io_uring_submit failed: %s", strerror(-sret));
            return -1;
        }
        r->submissions++;
    }
    return 0;
}

/* start_first_half(reader, file_idx, expert): start to read an expert's W13 tiles into staging
 * before its slot is chosen. The caller names the slot with its next submit_pool_reads for
 * that expert, which reads the rest. Does nothing, and returns False, without staging or when
 * the reads would have to wait for room. */
static PyObject *py_start_first_half(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned f = 0;
    unsigned e = 0;
    if (!PyArg_ParseTuple(args, "OII", &capsule, &f, &e)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (f >= r->pool_file_count || r->pool_fds[f] < 0 || e >= r->pool_num_experts[f]) {
        PyErr_Format(PyExc_ValueError, "no expert %u in pool file %u", e, f);
        return NULL;
    }
    char err_buf[256] = {0};
    int err = 0;
    bool started = false;
    Py_BEGIN_ALLOW_THREADS
    unsigned pieces = calc_range_sqes(r->w13_tiles_slot_bytes, 0u, r->piece_bytes, false);
    if (r->tile_pieces > 0u && r->unplaced.pieces == 0u && pieces <= MAX_HALF_PIECES &&
        demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u &&
        r->pending_w13 + r->pending_w2 + r->pending_bg + pieces < RING_DEPTH &&
        tiles_ready(r, pieces, false) && io_uring_sq_space_left(&r->ring) >= pieces) {
        for (unsigned i = 0; i < pieces; i++) {
            r->unplaced.piece[i] = r->tile_free[r->tile_free_top - 1u - i];
            r->unplaced.arrived[i] = 0u;
        }
        unsigned sqes_added = 0u;
        err = submit_pool_w13_range(r, f, e, 0u, 0u, false, &sqes_added, err_buf, sizeof(err_buf));
        if (err == 0) {
            for (unsigned i = 0; i < pieces; i++) r->tile_dst[r->unplaced.piece[i]] = NULL;
            r->unplaced.pieces = pieces;
            r->unplaced.file_idx = f;
            r->unplaced.expert = e;
            int sret = submit_queued(r);
            if (sret < 0) {
                snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret));
                err = -1;
            }
            r->submissions++;
            started = true;
        }
    }
    sync_expert_demand_flag(r);
    Py_END_ALLOW_THREADS
    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    return PyBool_FromLong(started);
}

static PyObject *py_submit_pool_reads(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_buffer files_buf = {0};
    Py_buffer experts_buf = {0};
    Py_buffer slots_buf = {0};
    int is_background = 0;
    Py_buffer prom_buf = {0};
    bool has_prom = false;
    unsigned long long cap_bytes = 0; /* of this call's first submission; 0: the usual */

    if (!PyArg_ParseTuple(
            args,
            "Oy*y*y*|py*K",
            &capsule,
            &files_buf,
            &experts_buf,
            &slots_buf,
            &is_background,
            &prom_buf,
            &cap_bytes
        )) {
        return NULL;
    }
    has_prom = (prom_buf.buf != NULL);

    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        if (has_prom) PyBuffer_Release(&prom_buf);
        return NULL;
    }
    if (files_buf.len != experts_buf.len || experts_buf.len != slots_buf.len ||
        (experts_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0 ||
        (has_prom && (prom_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0)) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        if (has_prom) PyBuffer_Release(&prom_buf);
        PyErr_SetString(PyExc_ValueError, "file_indices, experts, and slots must be equal-length int32 buffers");
        return NULL;
    }

    unsigned count = (unsigned)(experts_buf.len / (Py_ssize_t)sizeof(int32_t));
    const int32_t *fidxs = (const int32_t *)files_buf.buf;
    const int32_t *experts = (const int32_t *)experts_buf.buf;
    const int32_t *slots = (const int32_t *)slots_buf.buf;
    unsigned prom_count = has_prom ? (unsigned)(prom_buf.len / (Py_ssize_t)sizeof(int32_t)) : 0u;
    const int32_t *prom_slots = has_prom ? (const int32_t *)prom_buf.buf : NULL;

    for (unsigned i = 0; i < prom_count; i++) {
        if (prom_slots[i] < 0 || (unsigned)prom_slots[i] >= r->dynamic_slots) {
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            if (has_prom) PyBuffer_Release(&prom_buf);
            PyErr_Format(PyExc_ValueError, "promoted slot %d out of range", prom_slots[i]);
            return NULL;
        }
    }

    pool_slot_req_t *reqs = NULL;
    if (count > 0) {
        reqs = (pool_slot_req_t *)malloc((size_t)count * sizeof(pool_slot_req_t));
        if (reqs == NULL) {
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            if (has_prom) PyBuffer_Release(&prom_buf);
            return PyErr_NoMemory();
        }
    }
    for (unsigned i = 0; i < count; i++) {
        if (fidxs[i] < 0 || (unsigned)fidxs[i] >= r->pool_file_count || r->pool_fds[fidxs[i]] < 0) {
            free(reqs);
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            if (has_prom) PyBuffer_Release(&prom_buf);
            PyErr_Format(PyExc_ValueError, "pool file_idx %d out of range", fidxs[i]);
            return NULL;
        }
        unsigned max_e = r->pool_num_experts[fidxs[i]];
        if (experts[i] < 0 || (unsigned)experts[i] >= max_e) {
            free(reqs);
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            if (has_prom) PyBuffer_Release(&prom_buf);
            PyErr_Format(PyExc_ValueError, "expert id %d out of range 0..%u", experts[i], max_e);
            return NULL;
        }
        if (slots[i] < 0 || (unsigned)slots[i] >= r->dynamic_slots) {
            free(reqs);
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            if (has_prom) PyBuffer_Release(&prom_buf);
            PyErr_Format(PyExc_ValueError, "global slot %d out of range 0..%u", slots[i], r->dynamic_slots);
            return NULL;
        }
        reqs[i].file_idx = fidxs[i];
        reqs[i].expert = experts[i];
        reqs[i].dyn_slot = slots[i];
        reqs[i].w13_off = 0u;
    }
    if (count > 1) {
        qsort(reqs, (size_t)count, sizeof(pool_slot_req_t), cmp_pool_slot_req);
    }

    char err_buf[256] = {0};
    int err = 0;

    Py_BEGIN_ALLOW_THREADS
    if (is_background) {
        for (unsigned i = 0; i < count; i++) {
            if (enqueue_one_bg_req(
                    r,
                    BG_TIER_PRED,
                    (unsigned)reqs[i].file_idx,
                    (unsigned)reqs[i].expert,
                    (unsigned)reqs[i].dyn_slot,
                    (long long)i,
                    0.5f
                ) < 0) {
                snprintf(err_buf, sizeof(err_buf), "expert background queue full (MAX_BG_QUEUE=%u)", MAX_BG_QUEUE);
                err = -1;
                break;
            }
        }
        if (err == 0 && count > 0) {
            r->lba_ordered_submissions++;
            if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
            }
        }
    } else {
        /* Demand read + zero-duplicate promotion of any in-flight/queued bg slots. */
        bg_req_t *prom_saved = (bg_req_t *)malloc(((size_t)prom_count + 1u) * sizeof(bg_req_t));
        unsigned prom_saved_cnt = 0;
        if (prom_saved == NULL) {
            snprintf(err_buf, sizeof(err_buf), "out of memory taking over %u queued reads", prom_count);
            err = -1;
        }

        for (unsigned i = 0; i < count && r->unplaced.pieces > 0u; i++) {
            if ((unsigned)reqs[i].file_idx == r->unplaced.file_idx &&
                (unsigned)reqs[i].expert == r->unplaced.expert) {
                reqs[i].w13_off = r->w13_tiles_slot_bytes;
                if (place_first_half(r, (unsigned)reqs[i].dyn_slot) < 0) {
                    snprintf(err_buf, sizeof(err_buf), "copying an expert to its slot failed");
                    err = -1;
                }
            }
        }

        /* Unpacking takes the GPU's time, reading the drive's: only a call that reads several
         * experts gains. Those it takes over stay with the file they began with. */
        for (unsigned i = 0; i < count; i++) {
            unsigned f = (unsigned)reqs[i].file_idx;
            if (count >= r->packed_least[f]) reqs[i].file_idx = (int32_t)r->packed_form[f];
        }

        for (unsigned i = 0; i < prom_count && err == 0; i++) {
            unsigned d = (unsigned)prom_slots[i];
            if (r->slot_ready != NULL &&
                __atomic_load_n(&r->slot_ready[d], __ATOMIC_ACQUIRE) != 0u) {
                continue;
            }
            if (r->slot_promoted != NULL && r->slot_promoted[d] == 0u) {
                if (r->promoted_active_cnt == r->dynamic_slots) {
                    snprintf(err_buf, sizeof(err_buf), "slot %u is taken over twice", d);
                    err = -1;
                    break;
                }
                r->slot_promoted[d] = 1u;
                r->pending_w13 += r->slot_bg_w13_inf[d];
                r->pending_w2 += r->slot_bg_w2_inf[d];
                r->promoted_active[r->promoted_active_cnt++] = d;
                r->bg_promoted++;
            }
            int qidx = (r->slot_bg_qidx != NULL) ? (int)r->slot_bg_qidx[d] : -1;
            if (qidx >= 0 && qidx < (int)MAX_BG_QUEUE && r->bg_queue[qidx].active) {
                prom_saved[prom_saved_cnt++] = r->bg_queue[qidx];
                r->bg_queue[qidx].active = false;
                r->slot_bg_qidx[d] = -1;
                if (r->bg_queue_active > 0) r->bg_queue_active--;
            }
        }

        size_t step_sz = r->piece_bytes;
        unsigned total_w13_sqes = 0u;
        unsigned total_w2_sqes = 0u;
        unsigned need_w13_meta = count;
        unsigned need_w2_meta = count;
        for (unsigned i = 0; i < prom_saved_cnt; i++) {
            const bg_req_t *pq = &prom_saved[i];
            if (pq->w13_off < r->w13_tiles_slot_bytes || !pq->w13_meta_sent) {
                total_w13_sqes += calc_range_sqes(
                    r->w13_tiles_slot_bytes, pq->w13_off, step_sz, !pq->w13_meta_sent
                );
                if (!pq->w13_meta_sent) need_w13_meta++;
            }
            if (pq->w2_off < r->w2_tiles_slot_bytes || !pq->w2_meta_sent) {
                total_w2_sqes += calc_range_sqes(
                    r->w2_tiles_slot_bytes, pq->w2_off, step_sz, !pq->w2_meta_sent
                );
                if (!pq->w2_meta_sent) need_w2_meta++;
            }
        }
        if (count > 0u) {
            total_w13_sqes += count * calc_range_sqes(r->w13_tiles_slot_bytes, 0u, step_sz, true);
            total_w2_sqes += count * calc_range_sqes(r->w2_tiles_slot_bytes, 0u, step_sz, true);
        }
        unsigned total_sqes = total_w13_sqes + total_w2_sqes;
        size_t est_bytes = (size_t)(count + prom_saved_cnt) * r->expert_stride;
        bool fast_single_submit =
            ((cap_bytes == 0ull || est_bytes <= cap_bytes) &&
             demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u &&
             r->inflight_bytes + est_bytes <= DEMAND_FAST_SUBMIT_BYTES &&
             r->pending_w13 + r->pending_w2 + r->pending_bg + total_sqes < RING_DEPTH &&
             staging_ready(r, &r->w13_meta_free_top, need_w13_meta, false) &&
             staging_ready(r, &r->w2_meta_free_top, need_w2_meta, false) &&
             tiles_ready(r, total_sqes - need_w13_meta - need_w2_meta, false) &&
             io_uring_sq_space_left(&r->ring) >= total_sqes);

        if (fast_single_submit) {
            unsigned sqes_added = 0;
            /* Phase 1: remaining W13 of promoted slots + full W13 of new misses. */
            for (unsigned i = 0; i < prom_saved_cnt && err == 0; i++) {
                const bg_req_t *pq = &prom_saved[i];
                if (pq->w13_off < r->w13_tiles_slot_bytes || !pq->w13_meta_sent) {
                    if (submit_pool_w13_range(
                            r,
                            pq->file_idx,
                            pq->expert,
                            pq->dyn_slot,
                            pq->w13_off,
                            !pq->w13_meta_sent,
                            &sqes_added,
                            err_buf,
                            sizeof(err_buf)
                        ) < 0) {
                        err = -1;
                    }
                }
            }
            for (unsigned i = 0; i < count && err == 0; i++) {
                unsigned d = (unsigned)reqs[i].dyn_slot;
                if (submit_pool_w13_range(
                        r,
                        (unsigned)reqs[i].file_idx,
                        (unsigned)reqs[i].expert,
                        d,
                        reqs[i].w13_off,
                        true,
                        &sqes_added,
                        err_buf,
                        sizeof(err_buf)
                    ) < 0) {
                    err = -1;
                }
            }

            /* Phase 2: remaining W2 of promoted slots + full W2 of new misses. */
            for (unsigned i = 0; i < prom_saved_cnt && err == 0; i++) {
                const bg_req_t *pq = &prom_saved[i];
                if (pq->w2_off < r->w2_tiles_slot_bytes || !pq->w2_meta_sent) {
                    if (submit_pool_w2_range(
                            r,
                            pq->file_idx,
                            pq->expert,
                            pq->dyn_slot,
                            pq->w2_off,
                            !pq->w2_meta_sent,
                            &sqes_added,
                            err_buf,
                            sizeof(err_buf)
                        ) < 0) {
                        err = -1;
                    }
                }
            }
            for (unsigned i = 0; i < count && err == 0; i++) {
                unsigned d = (unsigned)reqs[i].dyn_slot;
                if (submit_pool_w2_range(
                        r,
                        (unsigned)reqs[i].file_idx,
                        (unsigned)reqs[i].expert,
                        d,
                        0u,
                        true,
                        &sqes_added,
                        err_buf,
                        sizeof(err_buf)
                    ) < 0) {
                    err = -1;
                }
            }

            if (err == 0 && sqes_added > 0) {
                int sret = submit_queued(r);
                if (sret < 0) {
                    snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret));
                    err = -1;
                } else {
                    r->submissions++;
                    r->lba_ordered_submissions++;
                    r->experts_loaded += count + prom_saved_cnt;
                }
            }
        } else {
            /* Large burst or constrained ring/meta: enqueue role-major W13 then W2 and
             * submit one non-blocking blk-mq window so GPU resident compute overlaps NVMe
             * and the block layer never interleaves W2 ahead of W13. */
            for (unsigned i = 0; i < prom_saved_cnt && err == 0; i++) {
                const bg_req_t *pq = &prom_saved[i];
                if (pq->w13_off < r->w13_tiles_slot_bytes || !pq->w13_meta_sent) {
                    if (push_demand_w13(
                            r, pq->file_idx, pq->expert, pq->dyn_slot,
                            pq->w13_off, !pq->w13_meta_sent, err_buf, sizeof(err_buf)
                        ) < 0) {
                        err = -1;
                    }
                }
            }
            for (unsigned i = 0; i < count && err == 0; i++) {
                if (push_demand_w13(
                        r, (unsigned)reqs[i].file_idx, (unsigned)reqs[i].expert,
                        (unsigned)reqs[i].dyn_slot, reqs[i].w13_off, true, err_buf, sizeof(err_buf)
                    ) < 0) {
                    err = -1;
                }
            }
            for (unsigned i = 0; i < prom_saved_cnt && err == 0; i++) {
                const bg_req_t *pq = &prom_saved[i];
                if (pq->w2_off < r->w2_tiles_slot_bytes || !pq->w2_meta_sent) {
                    if (push_demand_w2(
                            r, pq->file_idx, pq->expert, pq->dyn_slot,
                            pq->w2_off, !pq->w2_meta_sent, err_buf, sizeof(err_buf)
                        ) < 0) {
                        err = -1;
                    }
                }
            }
            for (unsigned i = 0; i < count && err == 0; i++) {
                if (push_demand_w2(
                        r, (unsigned)reqs[i].file_idx, (unsigned)reqs[i].expert,
                        (unsigned)reqs[i].dyn_slot, 0u, true, err_buf, sizeof(err_buf)
                    ) < 0) {
                    err = -1;
                }
            }
            if (err == 0 && (count + prom_saved_cnt) > 0u) {
                if (cap_bytes > 0ull) r->demand_cap_bytes = (size_t)cap_bytes;
                int pumped = pump_demand_queues(r, true, cap_bytes > 0ull, true, err_buf, sizeof(err_buf));
                r->demand_cap_bytes = DEMAND_INFLIGHT_CAP_BYTES;
                if (pumped < 0) {
                    err = -1;
                } else {
                    r->lba_ordered_submissions++;
                    r->experts_loaded += count + prom_saved_cnt;
                }
            }
        }
        free(prom_saved);
    }
    sync_expert_demand_flag(r);
    Py_END_ALLOW_THREADS

    free(reqs);
    PyBuffer_Release(&files_buf);
    PyBuffer_Release(&experts_buf);
    PyBuffer_Release(&slots_buf);
    if (has_prom) PyBuffer_Release(&prom_buf);

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_enqueue_pool_bg_reads(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_buffer files_buf = {0};
    Py_buffer experts_buf = {0};
    Py_buffer slots_buf = {0};
    Py_buffer steps_buf = {0};
    Py_buffer probs_buf = {0};
    unsigned tier = BG_TIER_PRED;

    if (!PyArg_ParseTuple(
            args,
            "Oy*y*y*y*y*|I",
            &capsule,
            &files_buf,
            &experts_buf,
            &slots_buf,
            &steps_buf,
            &probs_buf,
            &tier
        )) {
        return NULL;
    }

    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&steps_buf);
        PyBuffer_Release(&probs_buf);
        return NULL;
    }

    unsigned count = (unsigned)(experts_buf.len / (Py_ssize_t)sizeof(int32_t));
    if (files_buf.len != experts_buf.len || experts_buf.len != slots_buf.len ||
        (experts_buf.len % (Py_ssize_t)sizeof(int32_t)) != 0 ||
        steps_buf.len != (Py_ssize_t)count * (Py_ssize_t)sizeof(int64_t) ||
        probs_buf.len != (Py_ssize_t)count * (Py_ssize_t)sizeof(float)) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&steps_buf);
        PyBuffer_Release(&probs_buf);
        PyErr_SetString(
            PyExc_ValueError,
            "enqueue_pool_bg_reads expects matching int32(files,experts,slots), int64(steps), float32(probs)"
        );
        return NULL;
    }

    const int32_t *fidxs = (const int32_t *)files_buf.buf;
    const int32_t *experts = (const int32_t *)experts_buf.buf;
    const int32_t *slots = (const int32_t *)slots_buf.buf;
    const int64_t *steps = (const int64_t *)steps_buf.buf;
    const float *probs = (const float *)probs_buf.buf;

    for (unsigned i = 0; i < count; i++) {
        if (fidxs[i] < 0 || (unsigned)fidxs[i] >= r->pool_file_count || r->pool_fds[fidxs[i]] < 0 ||
            experts[i] < 0 || (unsigned)experts[i] >= r->pool_num_experts[fidxs[i]] ||
            slots[i] < 0 || (unsigned)slots[i] >= r->dynamic_slots) {
            PyBuffer_Release(&files_buf);
            PyBuffer_Release(&experts_buf);
            PyBuffer_Release(&slots_buf);
            PyBuffer_Release(&steps_buf);
            PyBuffer_Release(&probs_buf);
            PyErr_SetString(PyExc_ValueError, "enqueue_pool_bg_reads argument out of range");
            return NULL;
        }
    }

    char err_buf[256] = {0};
    int err = 0;
    unsigned eff_tier = (tier == BG_TIER_PRED) ? BG_TIER_PRED : BG_TIER_LOW;

    Py_BEGIN_ALLOW_THREADS
    for (unsigned i = 0; i < count; i++) {
        if (enqueue_one_bg_req(
                r,
                eff_tier,
                (unsigned)fidxs[i],
                (unsigned)experts[i],
                (unsigned)slots[i],
                (long long)steps[i],
                probs[i]
            ) < 0) {
            snprintf(err_buf, sizeof(err_buf), "expert background queue full (MAX_BG_QUEUE=%u)", MAX_BG_QUEUE);
            err = -1;
            break;
        }
    }
    if (err == 0 && count > 0) {
        if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&files_buf);
    PyBuffer_Release(&experts_buf);
    PyBuffer_Release(&slots_buf);
    PyBuffer_Release(&steps_buf);
    PyBuffer_Release(&probs_buf);

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

/* guesses_waiting(reader): guessed experts not completely with the drive yet. */
static PyObject *py_guesses_waiting(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    long waiting = 0;
    unsigned left = r->bg_queue_active;
    for (unsigned i = 0; i < MAX_BG_QUEUE && left > 0u; i++) {
        if (!r->bg_queue[i].active) continue;
        left--;
        if (r->bg_queue[i].tier == BG_TIER_PRED) waiting++;
    }
    return PyLong_FromLong(waiting);
}

static PyObject *py_cancel_stale_bg(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int file_idx = -1;
    long long max_target_step = 0;

    if (!PyArg_ParseTuple(args, "OiL", &capsule, &file_idx, &max_target_step)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (r->bg_queue_active == 0) {
        return Py_BuildValue("y#y#y#", "", (Py_ssize_t)0, "", (Py_ssize_t)0, "", (Py_ssize_t)0);
    }

    int32_t unstarted[MAX_BG_QUEUE];
    int32_t started_ready[MAX_BG_QUEUE];
    int32_t started_inflight[MAX_BG_QUEUE];
    unsigned n_unstarted = 0;
    unsigned n_started_ready = 0;
    unsigned n_started_inflight = 0;

    for (unsigned i = 0; i < MAX_BG_QUEUE; i++) {
        bg_req_t *q = &r->bg_queue[i];
        if (!q->active) continue;
        if (file_idx >= 0 && (int)q->file_idx != file_idx) continue;
        if (file_idx >= -1 && q->tier != BG_TIER_PRED) continue;
        if (q->target_step > max_target_step) continue;

        unsigned d = q->dyn_slot;
        bool started = bg_req_is_started(q);
        q->active = false;
        if (r->slot_bg_qidx != NULL && d < r->dynamic_slots) {
            r->slot_bg_qidx[d] = -1;
        }
        if (r->bg_queue_active > 0) {
            r->bg_queue_active--;
        }

        bool has_inf =
            (d < r->dynamic_slots) &&
            ((r->slot_bg_w13_inf != NULL && r->slot_bg_w13_inf[d] > 0u) ||
             (r->slot_bg_w2_inf != NULL && r->slot_bg_w2_inf[d] > 0u));
        if (!started && !has_inf) {
            r->bg_cancelled_unstarted++;
            if (r->slot_ready != NULL && d < r->dynamic_slots) {
                __atomic_store_n(&r->slot_ready[d], 1u, __ATOMIC_RELEASE);
            }
            unstarted[n_unstarted++] = (int32_t)d;
        } else if (!has_inf) {
            r->bg_aborted_partial++;
            if (r->slot_ready != NULL && d < r->dynamic_slots) {
                __atomic_store_n(&r->slot_ready[d], 1u, __ATOMIC_RELEASE);
            }
            started_ready[n_started_ready++] = (int32_t)d;
        } else {
            r->bg_aborted_partial++;
            if (r->slot_aborted != NULL && d < r->dynamic_slots) {
                r->slot_aborted[d] = 1u;
            }
            started_inflight[n_started_inflight++] = (int32_t)d;
        }
    }

    return Py_BuildValue(
        "y#y#y#",
        (const char *)unstarted,
        (Py_ssize_t)n_unstarted * (Py_ssize_t)sizeof(int32_t),
        (const char *)started_ready,
        (Py_ssize_t)n_started_ready * (Py_ssize_t)sizeof(int32_t),
        (const char *)started_inflight,
        (Py_ssize_t)n_started_inflight * (Py_ssize_t)sizeof(int32_t)
    );
}

/* drain_ready_cqes(reader, stream, send=True): collect the reads that have arrived; with
 * send, also start queued background reads. */
static PyObject *py_drain_ready_cqes(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned long long stream_ptr = 0;
    int send = 1;
    if (!PyArg_ParseTuple(args, "OK|p", &capsule, &stream_ptr, &send)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    char err_buf[256] = {0};
    unsigned reaped = 0;
    int err = collect_arrived(r, UINT_MAX, &reaped, err_buf, sizeof(err_buf));
    if (err == 0 && (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u)) {
        if (pump_demand_queues(r, true, (r->pending_w13 == 0u), false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    if (err == 0 && send && r->bg_queue_active > 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
        demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u) {
        if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    if (err == 0) {
        err = order_after_copies(r, (void *)(uintptr_t)stream_ptr, err_buf, sizeof(err_buf));
    }
    if (reaped > 0) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    sync_expert_demand_flag(r);
    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    return PyLong_FromUnsignedLong(reaped);
}

static PyObject *py_pump_dspark_window(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned long long low_cap_override = 0;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OKK", &capsule, &low_cap_override, &stream_ptr)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    char err_buf[256] = {0};
    unsigned reaped = 0;
    int err = collect_arrived(r, UINT_MAX, &reaped, err_buf, sizeof(err_buf));
    if (err == 0 && (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u)) {
        if (pump_demand_queues(r, true, (r->pending_w13 == 0u), true, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    if (err == 0 && r->bg_queue_active > 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
        demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u) {
        size_t saved_low_cap = r->low_bg_cap_bytes;
        size_t eff_cap = (size_t)low_cap_override;
        if (eff_cap > r->knee_bytes) {
            eff_cap = r->knee_bytes;
        }
        if (eff_cap > saved_low_cap) {
            r->low_bg_cap_bytes = eff_cap;
        }
        if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
        r->low_bg_cap_bytes = saved_low_cap;
    }
    if (err == 0) {
        err = order_after_copies(r, (void *)(uintptr_t)stream_ptr, err_buf, sizeof(err_buf));
    }
    if (reaped > 0) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    sync_expert_demand_flag(r);
    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    return PyLong_FromUnsignedLong(reaped);
}

static PyObject *py_wait_slot_ready(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    unsigned slot = 0;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OIK", &capsule, &slot, &stream_ptr)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    if (slot >= r->dynamic_slots) {
        PyErr_SetString(PyExc_ValueError, "slot out of range");
        return NULL;
    }
    char err_buf[256] = {0};
    int err = 0;
    Py_BEGIN_ALLOW_THREADS
    bool needed_wait =
        (r->slot_ready != NULL && __atomic_load_n(&r->slot_ready[slot], __ATOMIC_ACQUIRE) == 0u);
    bool bg_busy = (r->pending_bg > 0 || r->bg_queue_active > 0);
    uint64_t t0 = monotonic_ns();
    while (r->slot_ready != NULL &&
           __atomic_load_n(&r->slot_ready[slot], __ATOMIC_ACQUIRE) == 0u) {
        if (r->slot_bg_qidx != NULL && r->slot_bg_qidx[slot] >= 0) {
            int qidx = (int)r->slot_bg_qidx[slot];
            if (qidx >= 0 && qidx < (int)MAX_BG_QUEUE && r->bg_queue[qidx].active) {
                r->bg_queue[qidx].tier = BG_TIER_PRED;
                r->bg_queue[qidx].target_step = -1000000000ll;
                r->bg_queue[qidx].prob = 1e9f;
            }
            if (pump_bg_queue(r, true, true, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u) {
            if (pump_demand_queues(r, true, true, true, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (r->pending_w13 + r->pending_w2 + r->pending_bg == 0u) {
            if (r->bg_queue_active > 0) {
                if (pump_bg_queue(r, true, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            } else if (demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u) {
                __atomic_store_n(&r->slot_ready[slot], 1u, __ATOMIC_RELEASE);
                break;
            }
        }
        if (reap_cqe_batch(r, 32u, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
            break;
        }
    }
    if (err == 0 && r->bg_queue_active > 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
        demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u) {
        if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    if (needed_wait) {
        uint64_t dt = monotonic_ns() - t0;
        r->w13_wait_ns += dt;
        if (bg_busy) {
            r->w13_wait_bg_busy_ns += dt;
            r->w13_waits_bg_busy++;
        } else {
            r->w13_wait_bg_idle_ns += dt;
            r->w13_waits_bg_idle++;
        }
    }
    if (err == 0) {
        err = order_after_copies(r, (void *)(uintptr_t)stream_ptr, err_buf, sizeof(err_buf));
    }
    sync_expert_demand_flag(r);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS

    if (err < 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf);
        return NULL;
    }
    Py_RETURN_NONE;
}

/* Exact O(n) MSB radix-select for int64_t: immune to O(n^2) duplicate-key
 * degradation (e.g. cold-boot slots sharing last_call == 0) and branch-free on
 * the inner histogram pass (L1-resident 2048-bin counts). */
static int64_t select_kth_i64(int64_t *arr, int n, int k) {
    if (n <= 1) {
        return (n == 1) ? arr[0] : 0;
    }
    int64_t lo = arr[0];
    int64_t hi = arr[0];
    for (int i = 1; i < n; i++) {
        int64_t v = arr[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    int cur_n = n;
    int rem_k = k;
    while (lo < hi && cur_n > 32) {
        uint64_t span = (uint64_t)hi - (uint64_t)lo;
        unsigned bits = 64u - (unsigned)__builtin_clzll(span);
        unsigned shift = (bits > 11u) ? (bits - 11u) : 0u;
        unsigned nbins = (unsigned)(span >> shift) + 1u;
        uint32_t hist[2048];
        memset(hist, 0, (size_t)nbins * sizeof(uint32_t));
        for (int i = 0; i < cur_n; i++) {
            unsigned b = (unsigned)(((uint64_t)arr[i] - (uint64_t)lo) >> shift);
            hist[b]++;
        }
        int acc = 0;
        unsigned target_b = 0u;
        for (unsigned b = 0u; b < nbins; b++) {
            int next_acc = acc + (int)hist[b];
            if (rem_k < next_acc) {
                target_b = b;
                break;
            }
            acc = next_acc;
        }
        rem_k -= acc;
        if (shift == 0u) {
            return (int64_t)((uint64_t)lo + (uint64_t)target_b);
        }
        int next_n = 0;
        int64_t next_lo = hi;
        int64_t next_hi = lo;
        for (int i = 0; i < cur_n; i++) {
            int64_t v = arr[i];
            if ((unsigned)(((uint64_t)v - (uint64_t)lo) >> shift) == target_b) {
                arr[next_n++] = v;
                if (v < next_lo) next_lo = v;
                if (v > next_hi) next_hi = v;
            }
        }
        cur_n = next_n;
        lo = next_lo;
        hi = next_hi;
    }
    if (lo == hi || cur_n <= 1) {
        return lo;
    }
    for (int i = 1; i < cur_n; i++) {
        int64_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
    return arr[rem_k];
}

typedef struct {
    double prio;
    int32_t slot;
} slot_prio_t;

static inline bool slot_prio_less(slot_prio_t a, slot_prio_t b) {
    if (a.prio != b.prio) {
        return a.prio < b.prio;
    }
    return a.slot < b.slot;
}

static void heap_sift_down(slot_prio_t *heap, int k, int idx) {
    while (true) {
        int largest = idx;
        int l = (idx << 1) + 1;
        int r = l + 1;
        if (l < k && slot_prio_less(heap[largest], heap[l])) {
            largest = l;
        }
        if (r < k && slot_prio_less(heap[largest], heap[r])) {
            largest = r;
        }
        if (largest == idx) {
            break;
        }
        slot_prio_t tmp = heap[idx];
        heap[idx] = heap[largest];
        heap[largest] = tmp;
        idx = largest;
    }
}

static PyObject *py_decode_split_routes(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long topk_ptr = 0;
    int n_elem = 0;
    int is_int64 = 0;
    int num_experts = 0;
    unsigned long long e2s_ptr = 0;
    unsigned long long hit_out_ptr = 0;
    unsigned long long miss_out_ptr = 0;
    unsigned long long combine_pos_ptr = 0;
    unsigned long long slot_prob_ptr = 0;
    unsigned long long slot_lc_ptr = 0;
    unsigned long long slot_score_ptr = 0;
    unsigned long long exp_scores_ptr = 0;
    long long tick = 0;
    double max_score_d = 32.0;
    int topk_cols = 8;
    int total_slots = 0;

    if (!PyArg_ParseTuple(
            args,
            "KiiiKKKKKKKKLdii",
            &topk_ptr,
            &n_elem,
            &is_int64,
            &num_experts,
            &e2s_ptr,
            &hit_out_ptr,
            &miss_out_ptr,
            &combine_pos_ptr,
            &slot_prob_ptr,
            &slot_lc_ptr,
            &slot_score_ptr,
            &exp_scores_ptr,
            &tick,
            &max_score_d,
            &topk_cols,
            &total_slots
        )) {
        return NULL;
    }
    if (n_elem <= 0 || n_elem > 1024 || num_experts <= 0 || num_experts > 1024 || topk_cols <= 0) {
        PyErr_SetString(PyExc_ValueError, "decode_split_routes geometry out of range");
        return NULL;
    }

    const int32_t *e2s = (const int32_t *)(uintptr_t)e2s_ptr;
    int32_t *combine_pos = (int32_t *)(uintptr_t)combine_pos_ptr;
    uint8_t *slot_prob = (uint8_t *)(uintptr_t)slot_prob_ptr;
    int64_t *slot_lc = (int64_t *)(uintptr_t)slot_lc_ptr;
    float *slot_score = (float *)(uintptr_t)slot_score_ptr;
    float *exp_scores = (float *)(uintptr_t)exp_scores_ptr;
    float max_score = (float)max_score_d;

    uint64_t seen_hit[16] = {0};
    uint64_t seen_miss[16] = {0};
    int32_t hit_slots[1024];
    int32_t miss_exps[1024];
    int n_hits = 0;
    int n_misses = 0;
    int la_promoted = 0;
    int max_live_row = 0;
    uint64_t live_row_lo = 0ull;
    uint64_t live_row_hi = 0ull;

    if (is_int64) {
        const int64_t *tk = (const int64_t *)(uintptr_t)topk_ptr;
        int64_t *hit_out = (int64_t *)(uintptr_t)hit_out_ptr;
        int64_t *miss_out = (int64_t *)(uintptr_t)miss_out_ptr;
        for (int i = 0; i < n_elem; i++) {
            int64_t exp64 = tk[i];
            if (exp64 < 0 || exp64 >= (int64_t)num_experts) {
                hit_out[i] = -1;
                miss_out[i] = -1;
                combine_pos[i] = -1;
                continue;
            }
            int exp = (int)exp64;
            int row = i / topk_cols;
            int row1 = row + 1;
            if (row1 > max_live_row) max_live_row = row1;
            if (row >= 0 && row < 64) {
                live_row_lo |= (1ull << (unsigned)row);
            } else if (row >= 64 && row < 128) {
                live_row_hi |= (1ull << (unsigned)(row - 64));
            }
            combine_pos[i] = (int32_t)i;
            int32_t slot = e2s[exp];
            unsigned w = (unsigned)exp >> 6;
            uint64_t bit = 1ull << ((unsigned)exp & 63u);
            if (slot >= 0 && slot < total_slots) {
                hit_out[i] = exp64;
                miss_out[i] = -1;
                if ((seen_hit[w] & bit) == 0ull) {
                    seen_hit[w] |= bit;
                    hit_slots[n_hits++] = slot;
                    if (slot_prob[slot] != 0) {
                        slot_prob[slot] = 0;
                        la_promoted++;
                    }
                    slot_lc[slot] = (int64_t)tick;
                    float ns = exp_scores[exp] + 1.0f;
                    if (ns > max_score) ns = max_score;
                    exp_scores[exp] = ns;
                    slot_score[slot] = ns;
                }
            } else {
                hit_out[i] = -1;
                miss_out[i] = exp64;
                if ((seen_miss[w] & bit) == 0ull) {
                    seen_miss[w] |= bit;
                    miss_exps[n_misses++] = (int32_t)exp;
                }
            }
        }
    } else {
        const int32_t *tk = (const int32_t *)(uintptr_t)topk_ptr;
        int32_t *hit_out = (int32_t *)(uintptr_t)hit_out_ptr;
        int32_t *miss_out = (int32_t *)(uintptr_t)miss_out_ptr;
        for (int i = 0; i < n_elem; i++) {
            int32_t exp = tk[i];
            if (exp < 0 || exp >= num_experts) {
                hit_out[i] = -1;
                miss_out[i] = -1;
                combine_pos[i] = -1;
                continue;
            }
            int row = i / topk_cols;
            int row1 = row + 1;
            if (row1 > max_live_row) max_live_row = row1;
            if (row >= 0 && row < 64) {
                live_row_lo |= (1ull << (unsigned)row);
            } else if (row >= 64 && row < 128) {
                live_row_hi |= (1ull << (unsigned)(row - 64));
            }
            combine_pos[i] = (int32_t)i;
            int32_t slot = e2s[exp];
            unsigned w = (unsigned)exp >> 6;
            uint64_t bit = 1ull << ((unsigned)exp & 63u);
            if (slot >= 0 && slot < total_slots) {
                hit_out[i] = exp;
                miss_out[i] = -1;
                if ((seen_hit[w] & bit) == 0ull) {
                    seen_hit[w] |= bit;
                    hit_slots[n_hits++] = slot;
                    if (slot_prob[slot] != 0) {
                        slot_prob[slot] = 0;
                        la_promoted++;
                    }
                    slot_lc[slot] = (int64_t)tick;
                    float ns = exp_scores[exp] + 1.0f;
                    if (ns > max_score) ns = max_score;
                    exp_scores[exp] = ns;
                    slot_score[slot] = ns;
                }
            } else {
                hit_out[i] = -1;
                miss_out[i] = exp;
                if ((seen_miss[w] & bit) == 0ull) {
                    seen_miss[w] |= bit;
                    miss_exps[n_misses++] = exp;
                }
            }
        }
    }

    for (int i = 1; i < n_misses; i++) {
        int32_t key = miss_exps[i];
        int j = i - 1;
        while (j >= 0 && miss_exps[j] > key) {
            miss_exps[j + 1] = miss_exps[j];
            j--;
        }
        miss_exps[j + 1] = key;
    }

    PyObject *miss_bytes = PyBytes_FromStringAndSize(
        (const char *)miss_exps, (Py_ssize_t)n_misses * (Py_ssize_t)sizeof(int32_t)
    );
    PyObject *hit_bytes = PyBytes_FromStringAndSize(
        (const char *)hit_slots, (Py_ssize_t)n_hits * (Py_ssize_t)sizeof(int32_t)
    );
    if (miss_bytes == NULL || hit_bytes == NULL) {
        Py_XDECREF(miss_bytes);
        Py_XDECREF(hit_bytes);
        return NULL;
    }
    return Py_BuildValue(
        "iiiiNNKK",
        n_hits,
        n_misses,
        la_promoted,
        max_live_row,
        miss_bytes,
        hit_bytes,
        (unsigned long long)live_row_lo,
        (unsigned long long)live_row_hi
    );
}

/* How much likelier than by chance each expert of a layer is while the experts of
 * this step are active.
 *
 * Counts are kept per row, a token's PAIR_TOPK_MAX experts at most, so that they depend
 * on the text alone and not on how many rows its steps had: a step that copies 16 or 31
 * tokens would otherwise make every pair of some 60 or 90 experts look related.
 * counts[f][e] is how often f was used in the same row as e or in one of the
 * PAIR_ROWS_BACK rows before it in the same request; past[seat] holds those rows' ids
 * for a request, the latest last, -1 for none. If f and e had nothing to do with each
 * other, counts[f][e] * 16 * rows / uses[e] would be PAIR_CHANCE * uses[f].
 *
 * A request's weight of e is the product over the request's n experts f of (that
 * ratio)^(1/4), with PAIR_SMOOTH added to both sides so that a rarely seen f says little,
 * and the exponent times PAIR_EXPERTS / n above PAIR_EXPERTS experts. gain[e] is the
 * mean over the step's requests. log2 is read from the float's bits (linear between
 * powers of two) and summed as integers. The Python fallback gives the same bits if the
 * compiler does not fuse a product and a sum (checked: GCC 13.3 on aarch64 with the
 * flags of _native.py). Called once per layer and step, after routing and before the
 * eviction; a prompt step (weigh = 0) only counts, at most the last PAIR_PROMPT_ROWS rows
 * of each request, because it picks its victims by another rule. The arrays' length is a multiple of PAIR_BLOCK, so that -O2 vectorizes
 * the inner loops.
 *
 * All counts are halved after PAIR_HALVE_ROWS rows, so that old texts fade, but not while
 * one long answer or copy is written: the pairs of the texts before it are needed again.
 * counts[f][e] grows by at most PAIR_ROWS_BACK + 1 in a row that uses e, so it stays below
 * 65,536 if uses[e] stays below PAIR_HALVE_USES, which halves them too. */
#define PAIR_BLOCK 16
#define PAIR_ROWS_BACK 12
#define PAIR_TOPK_MAX 16
#define PAIR_CHANCE (16.0f * (PAIR_ROWS_BACK + 1))
#define PAIR_SMOOTH 128.0f
#define PAIR_EXPERTS 12
#define PAIR_HALVE_ROWS 8192
#define PAIR_HALVE_USES 4096
#define PAIR_PROMPT_ROWS 256
#define PAIR_MAX_LOG2 (20 * 8192)

static inline int32_t float_bits(float x) {
    int32_t i;
    memcpy(&i, &x, sizeof(i));
    return i;
}

static inline int pair_id(const void *ids, int is_int64, size_t at, int n_experts) {
    const int64_t e = is_int64 ? ((const int64_t *)ids)[at] : (int64_t)((const int32_t *)ids)[at];
    return e >= 0 && e < n_experts ? (int)e : -1;
}

static PyObject *py_update_pair_gain(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ids_ptr = 0, ends_ptr = 0, seats_ptr = 0;
    unsigned long long counts_ptr = 0, uses_ptr = 0, past_ptr = 0, gain_ptr = 0;
    int n_rows = 0, topk = 0, is_int64 = 0, n_reqs = 0, n_seats = 0;
    int n_experts = 0, width = 0, steps = 0, weigh = 0;
    if (!PyArg_ParseTuple(
            args, "KiiiKKiiiiKKKKip", &ids_ptr, &n_rows, &topk, &is_int64, &ends_ptr,
            &seats_ptr, &n_reqs, &n_seats, &n_experts, &width, &counts_ptr, &uses_ptr,
            &past_ptr, &gain_ptr, &steps, &weigh
        )) {
        return NULL;
    }
    if (n_rows < 0 || topk <= 0 || topk > PAIR_TOPK_MAX || n_reqs < 0 || width <= 0 ||
        width > 1024 || width % PAIR_BLOCK != 0 || n_experts < 0 || n_experts > width ||
        steps < 0) {
        PyErr_SetString(PyExc_ValueError, "update_pair_gain geometry out of range");
        return NULL;
    }
    const void *ids = (const void *)(uintptr_t)ids_ptr;
    const int32_t *ends = (const int32_t *)(uintptr_t)ends_ptr;
    const int32_t *seats = (const int32_t *)(uintptr_t)seats_ptr;
    uint16_t *counts = (uint16_t *)(uintptr_t)counts_ptr;
    int32_t *uses = (int32_t *)(uintptr_t)uses_ptr;
    int16_t *past = (int16_t *)(uintptr_t)past_ptr;
    float *gain = (float *)(uintptr_t)gain_ptr;
    const size_t past_ids = (size_t)PAIR_ROWS_BACK * (size_t)topk;
    for (int r = 0; r < n_reqs; r++) {
        if (seats[r] < 0 || seats[r] >= n_seats || ends[r] > n_rows ||
            ends[r] < (r > 0 ? ends[r - 1] : 0)) {
            PyErr_SetString(PyExc_ValueError, "update_pair_gain requests out of range");
            return NULL;
        }
    }

    if (weigh) {
        float lift[1024];
        float total[1024] = {0};
        int weighed = 0;
        const float scaled_steps = 16.0f * (float)(steps + 1);
        for (int e = 0; e < width; e++) {
            lift[e] = scaled_steps / (float)(uses[e] + 1);
        }
        for (int r = 0; r < n_reqs; r++) {
            uint8_t cur[1024] = {0};
            int32_t sum[1024] = {0};
            int n_cur = 0;
            const size_t stop = (size_t)ends[r] * (size_t)topk;
            for (size_t i = r > 0 ? (size_t)ends[r - 1] * (size_t)topk : 0; i < stop; i++) {
                const int f = pair_id(ids, is_int64, i, n_experts);
                if (f < 0 || cur[f]) continue;
                cur[f] = 1u;
                n_cur++;
                const uint16_t *row = counts + (size_t)f * (size_t)width;
                const float by_chance = PAIR_CHANCE * (float)uses[f];
                const int32_t expected = float_bits(by_chance + PAIR_SMOOTH);
                for (int b = 0; b < width; b += PAIR_BLOCK) {
                    for (int e = b; e < b + PAIR_BLOCK; e++) {
                        const float seen = (float)row[e] * lift[e];
                        sum[e] += (float_bits(seen + PAIR_SMOOTH) - expected) >> 10;
                    }
                }
            }
            if (n_cur == 0) continue;
            weighed++;
            /* 1/4 of the sum, less above PAIR_EXPERTS experts: 8192 per power of two. */
            const int32_t share =
                PAIR_EXPERTS * 1024 / (n_cur > PAIR_EXPERTS ? n_cur : PAIR_EXPERTS);
            for (int e = 0; e < width; e++) {
                int32_t log2_gain = (int32_t)(((int64_t)sum[e] * share) >> 12);
                if (log2_gain > PAIR_MAX_LOG2) log2_gain = PAIR_MAX_LOG2;
                if (log2_gain < -PAIR_MAX_LOG2) log2_gain = -PAIR_MAX_LOG2;
                const int32_t bits = 0x3F800000 + log2_gain * 1024;
                float weight;
                memcpy(&weight, &bits, sizeof(weight));
                total[e] += weight;
            }
        }
        if (weighed == 0) {
            return PyLong_FromLong(steps);
        }
        const float per_request = 1.0f / (float)weighed;
        for (int e = 0; e < width; e++) gain[e] = total[e] * per_request;
    }

    int request = 0;
    const int counted = n_reqs > 0 ? ends[n_reqs - 1] : 0;
    for (int i = 0; i < counted; i++) {
        while (i >= ends[request]) request++;
        if (!weigh && i < ends[request] - PAIR_PROMPT_ROWS) {
            i = ends[request] - PAIR_PROMPT_ROWS;
        }
        int16_t row_ids[PAIR_TOPK_MAX];
        int n_row = 0;
        for (int k = 0; k < topk; k++) {
            const int e = pair_id(ids, is_int64, (size_t)i * (size_t)topk + (size_t)k, n_experts);
            int seen = e < 0;
            for (int j = 0; j < n_row && !seen; j++) seen = row_ids[j] == e;
            if (!seen) row_ids[n_row++] = (int16_t)e;
        }
        if (n_row == 0) continue;
        for (int k = n_row; k < topk; k++) row_ids[k] = -1;
        int16_t *before = past + (size_t)seats[request] * past_ids;
        int most_uses = 0;
        for (int k = 0; k < n_row; k++) {
            uint16_t *row = counts + (size_t)row_ids[k] * (size_t)width;
            for (int j = 0; j < n_row; j++) row[row_ids[j]]++;
            const int n_uses = ++uses[row_ids[k]];
            if (n_uses > most_uses) most_uses = n_uses;
        }
        for (size_t k = 0; k < past_ids; k++) {
            if (before[k] < 0) continue;
            uint16_t *row = counts + (size_t)before[k] * (size_t)width;
            for (int j = 0; j < n_row; j++) row[row_ids[j]]++;
        }
        memmove(before, before + topk, (past_ids - (size_t)topk) * sizeof(*before));
        memcpy(before + past_ids - topk, row_ids, (size_t)topk * sizeof(*before));
        if (++steps >= PAIR_HALVE_ROWS || most_uses >= PAIR_HALVE_USES) {
            steps /= 2;
            for (int e = 0; e < width; e++) uses[e] /= 2;
            for (size_t k = 0; k < (size_t)width * (size_t)width; k++) counts[k] /= 2u;
        }
    }
    return PyLong_FromLong(steps);
}

static PyObject *py_pool_select_victims(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int rem = 0;
    int exclude_view_id = -1;
    Py_buffer prot_buf = {0};
    int is_prefill = 0;
    int n_target = 40;
    long long tick = 0;
    double lru_window_frac = 0.5;
    unsigned long long owner_layer_ptr = 0;
    unsigned long long slot_score_ptr = 0;
    unsigned long long slot_lc_ptr = 0;
    unsigned long long slot_prob_ptr = 0;
    unsigned long long layer_count_ptr = 0;
    unsigned long long layer_floor_ptr = 0;
    int n_layers = 0;
    int cur_view_id = -1;
    double max_score_d = 32.0;
    unsigned long long owner_expert_ptr = 0;
    unsigned long long pair_gain_ptr = 0;
    int pair_width = 0;

    if (!PyArg_ParseTuple(
            args,
            "Oiis*iiLdKKKKKKi|idKKi",
            &capsule,
            &rem,
            &exclude_view_id,
            &prot_buf,
            &is_prefill,
            &n_target,
            &tick,
            &lru_window_frac,
            &owner_layer_ptr,
            &slot_score_ptr,
            &slot_lc_ptr,
            &slot_prob_ptr,
            &layer_count_ptr,
            &layer_floor_ptr,
            &n_layers,
            &cur_view_id,
            &max_score_d,
            &owner_expert_ptr,
            &pair_gain_ptr,
            &pair_width
        )) {
        return NULL;
    }

    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        PyBuffer_Release(&prot_buf);
        return NULL;
    }
    int S = (int)r->dynamic_slots;
    if (rem <= 0 || rem > 128 || S <= 0 || r->slot_ready == NULL ||
        r->evict_lc_scratch == NULL || r->evict_prot_scratch == NULL) {
        PyBuffer_Release(&prot_buf);
        return PyBytes_FromStringAndSize("", 0);
    }

    const int32_t *prot_slots = (const int32_t *)prot_buf.buf;
    int n_prot = (int)(prot_buf.len / (Py_ssize_t)sizeof(int32_t));
    uint8_t *prot_mask = r->evict_prot_scratch;
    for (int i = 0; i < n_prot; i++) {
        int32_t ps = prot_slots[i];
        if (ps >= 0 && ps < S) {
            prot_mask[ps] = 1u;
        }
    }

    const uint8_t *slot_ready = r->slot_ready;
    const int32_t *owners = (const int32_t *)(uintptr_t)owner_layer_ptr;
    const float *scores = (const float *)(uintptr_t)slot_score_ptr;
    const int64_t *last_call = (const int64_t *)(uintptr_t)slot_lc_ptr;
    const uint8_t *prob = (const uint8_t *)(uintptr_t)slot_prob_ptr;
    const int32_t *l_cnt = (const int32_t *)(uintptr_t)layer_count_ptr;
    const int32_t *l_flr = (const int32_t *)(uintptr_t)layer_floor_ptr;
    const int32_t *owner_exps = (const int32_t *)(uintptr_t)owner_expert_ptr;
    const float *pair_gain = (const float *)(uintptr_t)pair_gain_ptr;

    const bool phase_active = (n_target > 1 && cur_view_id >= 0 && cur_view_id < n_target);
    const bool collect_pool = (!is_prefill && lru_window_frac > 0.0 && lru_window_frac < 1.0);
    uint8_t layer_at_floor[MAX_POOL_FILES];
    double layer_d_norm[MAX_POOL_FILES];
    int lim_l = (n_layers > 0) ? ((n_layers < (int)MAX_POOL_FILES) ? n_layers : (int)MAX_POOL_FILES) : 0;
    for (int l = 0; l < lim_l; l++) {
        layer_at_floor[l] = (l_cnt[l] <= l_flr[l]) ? 1u : 0u;
        if (phase_active && l < n_target) {
            int d = l - cur_view_id;
            if (d <= 0) d += n_target;
            layer_d_norm[l] = (double)d / (double)n_target;
        } else {
            layer_d_norm[l] = 0.5;
        }
    }

    int n_cand = 0;
    int n_pool = 0;
    int64_t *lc_scratch = r->evict_lc_scratch;

    for (int s = 0; s < S; s++) {
        if (slot_ready[s] == 0u || prot_mask[s] != 0u) continue;
        int32_t ow = owners[s];
        if (exclude_view_id >= 0 && ow == exclude_view_id) continue;
        n_cand++;
        if (collect_pool && prob[s] == 0u) {
            bool below_fl = (ow >= 0 && ow < lim_l)
                ? (layer_at_floor[ow] != 0u)
                : (ow >= 0 && ow < n_layers && l_cnt[ow] <= l_flr[ow]);
            if (!below_fl) {
                lc_scratch[n_pool++] = last_call[s];
            }
        }
    }

    int take = (rem < n_cand) ? rem : n_cand;
    if (take <= 0) {
        for (int i = 0; i < n_prot; i++) {
            int32_t ps = prot_slots[i];
            if (ps >= 0 && ps < S) prot_mask[ps] = 0u;
        }
        PyBuffer_Release(&prot_buf);
        return PyBytes_FromStringAndSize("", 0);
    }

    bool use_mru_cut = false;
    int64_t lc_cut = 0;
    int min_cand_for_lru = (take * 2 > 16) ? (take * 2) : 16;
    if (collect_pool && n_cand > min_cand_for_lru && n_pool > take) {
        int win_sz = (int)((double)n_pool * lru_window_frac);
        if (win_sz < take) win_sz = take;
        if (win_sz < n_pool) {
            lc_cut = select_kth_i64(lc_scratch, n_pool, win_sz - 1);
            use_mru_cut = true;
        }
    }

    const double ms_eff = (max_score_d > 1.0) ? max_score_d : 32.0;
    const double ms_denom = ms_eff + 0.05;
    float score_cut_f = 1e30f;
    bool has_score_cut = false;
    double heap_top_cached = 1e30;

    slot_prio_t heap[128];
    int heap_sz = 0;
    for (int s = 0; s < S; s++) {
        if (slot_ready[s] == 0u || prot_mask[s] != 0u) continue;
        int32_t ow = owners[s];
        if (exclude_view_id >= 0 && ow == exclude_view_id) continue;

        double prio;
        int64_t lc = last_call[s];
        if (ow < 0) {
            prio = -2e6 + (double)s * 1e-9;
        } else if (prob[s] != 0u) {
            prio = -1e6 + (double)lc * 1e-9;
        } else {
            bool mru_hit = (use_mru_cut && lc > lc_cut);
            int pf_hit = 0;
            if (is_prefill) {
                if (lc > 0 && ((int64_t)tick - lc) < (int64_t)n_target) {
                    pf_hit = 2;
                } else if (scores[s] >= 1.0f) {
                    pf_hit = 1;
                }
            }
            bool flr_hit = (ow >= 0 && ow < lim_l)
                ? (layer_at_floor[ow] != 0u)
                : (ow >= 0 && ow < n_layers && l_cnt[ow] <= l_flr[ow]);
            double s_val = (double)scores[s];
            if (s_val < 0.0) s_val = 0.0;
            /* A layer of another kind can have more experts than the table is wide. */
            if (pair_gain != NULL && ow >= 0 && ow < n_layers &&
                owner_exps[s] >= 0 && owner_exps[s] < pair_width) {
                double g = (double)pair_gain[(size_t)ow * (size_t)pair_width
                                             + (size_t)owner_exps[s]];
                s_val = (s_val + 0.05) * g - 0.05;
            }
            double band = (mru_hit ? 1e3 : 0.0)
                + ((pf_hit == 2) ? 2e3 : ((pf_hit == 1) ? 1e3 : 0.0))
                + (flr_hit ? 1e4 : 0.0);
            /* Safe exact lower-bound pruning when heap is full:
             * for lc >= 0, base prio = 100/(d_norm + 1/p) + lc*1e-12 > 0, so
             * prio > band, and for band == 0, s_val > score_cut_f implies
             * prio > heap[0].prio strictly (NaN fails > and is never pruned). */
            if (heap_sz == take && lc >= 0) {
                if (band >= heap_top_cached) {
                    continue;
                }
                if (band == 0.0 && has_score_cut && s_val > (double)score_cut_f) {
                    continue;
                }
            }
            double p = (s_val + 0.05) / ms_denom;
            if (p > 1.0) p = 1.0;
            double d_norm = (ow >= 0 && ow < lim_l) ? layer_d_norm[ow] : 0.5;
            if (ow >= lim_l && phase_active && ow < n_target) {
                int d = (ow - cur_view_id) % n_target;
                if (d <= 0) d += n_target;
                d_norm = (double)d / (double)n_target;
            }
            /* Phase-aware expected next-use distance (d/L + 1/p, equivalent to
             * circular-layer distance d + L/p); invert to bounded keep priority
             * in (0, 100) so MRU (+1e3), prefill (+2e3), and floor (+1e4) bands
             * stay strictly separated. */
            prio = 100.0 / (d_norm + (1.0 / p)) + (double)lc * 1e-12;
            if (mru_hit) {
                prio += 1e3;
            }
            if (pf_hit == 2) {
                prio += 2e3;
            } else if (pf_hit == 1) {
                prio += 1e3;
            }
            if (flr_hit) {
                prio += 1e4;
            }
        }

        slot_prio_t item;
        item.prio = prio;
        item.slot = (int32_t)s;
        bool heap_changed = false;
        if (heap_sz < take) {
            int idx = heap_sz++;
            heap[idx] = item;
            while (idx > 0) {
                int p = (idx - 1) >> 1;
                if (slot_prio_less(heap[p], heap[idx])) {
                    slot_prio_t tmp = heap[p];
                    heap[p] = heap[idx];
                    heap[idx] = tmp;
                    idx = p;
                } else {
                    break;
                }
            }
            heap_changed = (heap_sz == take);
        } else if (slot_prio_less(item, heap[0])) {
            heap[0] = item;
            heap_sift_down(heap, take, 0);
            heap_changed = true;
        }
        if (heap_changed) {
            heap_top_cached = heap[0].prio;
            if (heap_top_cached > 0.0 && heap_top_cached < 49.0) {
                double inv_p_max = (100.0 / heap_top_cached) - 1.0;
                double p_lb = 1.0 / inv_p_max;
                if (p_lb < 1.0) {
                    double s_lb = p_lb * ms_denom - 0.05;
                    score_cut_f = (float)(s_lb + 1e-5 * (s_lb > 1.0 ? s_lb : 1.0));
                    has_score_cut = true;
                } else {
                    has_score_cut = false;
                }
            } else {
                has_score_cut = false;
            }
        }
    }

    for (int i = 0; i < n_prot; i++) {
        int32_t ps = prot_slots[i];
        if (ps >= 0 && ps < S) prot_mask[ps] = 0u;
    }
    PyBuffer_Release(&prot_buf);

    int32_t picked[128];
    for (int i = 0; i < heap_sz; i++) {
        picked[i] = heap[i].slot;
    }
    return PyBytes_FromStringAndSize(
        (const char *)picked, (Py_ssize_t)heap_sz * (Py_ssize_t)sizeof(int32_t)
    );
}


/* Pipelined O_DIRECT io_uring READ_FIXED into a small host-pinned bounce ring
 * with overlapped cudaMemcpyAsync (resolved dynamically via dlsym so liburing
 * stays the only link dependency) or host memcpy when stream_ptr == 0. */
static PyObject *py_read_file_uring_pipelined(PyObject *self, PyObject *args) {
    (void)self;
    const char *path = NULL;
    unsigned long long dst_ptr = 0;
    unsigned long long bounce_ptr = 0;
    unsigned long long file_off = 0;
    unsigned long long nbytes = 0;
    unsigned long long slot_bytes = 0;
    unsigned n_slots = 0;
    int dst_is_cuda = 0;
    unsigned long long stream_ptr = 0;

    if (!PyArg_ParseTuple(
            args,
            "sKKKKKIiK",
            &path,
            &dst_ptr,
            &bounce_ptr,
            &file_off,
            &nbytes,
            &slot_bytes,
            &n_slots,
            &dst_is_cuda,
            &stream_ptr
        )) {
        return NULL;
    }

    if (nbytes == 0ull) {
        Py_RETURN_NONE;
    }
    if (dst_ptr == 0ull || bounce_ptr == 0ull || slot_bytes == 0ull || n_slots == 0u) {
        PyErr_SetString(PyExc_ValueError, "invalid buffer or slot parameters");
        return NULL;
    }
    if (n_slots > 64u) {
        n_slots = 64u;
    }

    cuda_api_t cuda = {0};
    bool use_cuda = (dst_is_cuda != 0);
    if (use_cuda && !load_cuda_api(&cuda)) {
        PyErr_SetString(PyExc_RuntimeError, "failed to resolve CUDA runtime symbols for pipelined reader");
        return NULL;
    }

    int err_code = 0;
    char err_buf[256] = {0};

    Py_BEGIN_ALLOW_THREADS
    bool used_odirect = false;
    int fd = -1;
#ifdef O_DIRECT
    if ((file_off % 4096ull) == 0ull && (nbytes % 4096ull) == 0ull &&
        (slot_bytes % 4096ull) == 0ull && (bounce_ptr % 4096ull) == 0ull) {
        fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            used_odirect = true;
        }
    }
#endif
    if (fd < 0) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) {
        err_code = errno;
        snprintf(err_buf, sizeof(err_buf), "open failed: %s", strerror(err_code));
    } else {
        struct io_uring ring;
        unsigned depth = n_slots * 4u;
        if (depth < 64u) depth = 64u;
        if (depth > 256u) depth = 256u;
        int rret = init_reader_ring(&ring, depth);
        if (rret < 0) {
            err_code = -rret;
            snprintf(err_buf, sizeof(err_buf), "io_uring_queue_init failed: %s", strerror(err_code));
            close(fd);
        } else {
            char *bounce = (char *)(uintptr_t)bounce_ptr;
            char *dst = (char *)(uintptr_t)dst_ptr;
            void *stream = (void *)(uintptr_t)stream_ptr;
            struct iovec iov;
            iov.iov_base = bounce;
            iov.iov_len = (size_t)slot_bytes * (size_t)n_slots;
            bool fixed_buf = (io_uring_register_buffers(&ring, &iov, 1) == 0);
            bool fixed_file = (io_uring_register_files(&ring, &fd, 1) == 0);

            unsigned free_stack[64];
            unsigned free_top = n_slots;
            for (unsigned i = 0u; i < n_slots; i++) {
                free_stack[i] = n_slots - 1u - i;
            }
            size_t s_off[64];
            size_t s_len[64];
            void *evs[64];
            uint8_t ev_pend[64];
            memset(evs, 0, sizeof(evs));
            memset(ev_pend, 0, sizeof(ev_pend));
            if (use_cuda) {
                for (unsigned i = 0u; i < n_slots; i++) {
                    if (cuda.ev_create(&evs[i], 2u /* cudaEventDisableTiming */) != 0) {
                        err_code = EIO;
                        snprintf(err_buf, sizeof(err_buf), "cudaEventCreateWithFlags failed");
                        break;
                    }
                }
            }

            size_t issued = 0;
            size_t total = (size_t)nbytes;
            unsigned inflight = 0u;

            while (err_code == 0 && (issued < total || inflight > 0u)) {
                unsigned sub = 0u;
                while (issued < total && free_top > 0u) {
                    unsigned s = free_stack[--free_top];
                    if (use_cuda && ev_pend[s]) {
                        if (cuda.ev_sync(evs[s]) != 0) {
                            err_code = EIO;
                            snprintf(err_buf, sizeof(err_buf), "cudaEventSynchronize failed");
                            break;
                        }
                        ev_pend[s] = 0u;
                    }
                    size_t len = total - issued;
                    if (len > (size_t)slot_bytes) len = (size_t)slot_bytes;
                    struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                    if (sqe == NULL) {
                        free_stack[free_top++] = s;
                        break;
                    }
                    s_off[s] = issued;
                    s_len[s] = len;
                    char *sptr = bounce + (size_t)s * (size_t)slot_bytes;
                    if (fixed_buf) {
                        io_uring_prep_read_fixed(
                            sqe,
                            fixed_file ? 0 : fd,
                            sptr,
                            (unsigned)len,
                            (uint64_t)(file_off + (unsigned long long)issued),
                            0
                        );
                    } else {
                        io_uring_prep_read(
                            sqe,
                            fixed_file ? 0 : fd,
                            sptr,
                            (unsigned)len,
                            (uint64_t)(file_off + (unsigned long long)issued)
                        );
                    }
                    if (fixed_file) {
                        sqe->flags |= IOSQE_FIXED_FILE;
                    }
                    sqe->user_data = (uint64_t)s;
                    issued += len;
                    inflight++;
                    sub++;
                }
                if (err_code != 0) break;
                if (sub > 0u) {
                    unsigned accepted = 0u;
                    int sret = submit_ring(&ring, &accepted);
                    if (sret < 0) {
                        err_code = -sret;
                        snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(err_code));
                        break;
                    }
                }
                if (inflight > 0u) {
                    struct io_uring_cqe *cqe = NULL;
                    int wret = io_uring_wait_cqe(&ring, &cqe);
                    if (wret < 0) {
                        if (wret == -EINTR) continue;
                        err_code = -wret;
                        snprintf(err_buf, sizeof(err_buf), "io_uring_wait_cqe failed: %s", strerror(err_code));
                        break;
                    }
                    unsigned head = 0u;
                    unsigned cnt = 0u;
                    io_uring_for_each_cqe(&ring, head, cqe) {
                        unsigned s = (unsigned)cqe->user_data;
                        int res = cqe->res;
                        cnt++;
                        if (err_code == 0) {
                            if (res < 0) {
                                err_code = -res;
                                snprintf(err_buf, sizeof(err_buf), "io_uring read failed: %s", strerror(err_code));
                            } else if ((size_t)res != s_len[s]) {
                                err_code = EIO;
                                snprintf(err_buf, sizeof(err_buf), "short read: got %d expected %zu", res, s_len[s]);
                            } else {
                                char *sptr = bounce + (size_t)s * (size_t)slot_bytes;
                                if (use_cuda) {
                                    /* cudaMemcpyHostToDevice == 1 */
                                    if (cuda.memcpy_async(dst + s_off[s], sptr, s_len[s], 1, stream) != 0 ||
                                        cuda.ev_record(evs[s], stream) != 0) {
                                        err_code = EIO;
                                        snprintf(err_buf, sizeof(err_buf), "cudaMemcpyAsync/EventRecord failed");
                                    } else {
                                        ev_pend[s] = 1u;
                                    }
                                } else {
                                    memcpy(dst + s_off[s], sptr, s_len[s]);
                                }
                            }
                        }
                        free_stack[free_top++] = s;
                    }
                    io_uring_cq_advance(&ring, cnt);
                    inflight -= cnt;
                }
            }

            if (use_cuda) {
                if (err_code == 0 && cuda.stream_sync(stream) != 0) {
                    err_code = EIO;
                    snprintf(err_buf, sizeof(err_buf), "cudaStreamSynchronize failed");
                }
                for (unsigned i = 0u; i < n_slots; i++) {
                    if (evs[i] != NULL) {
                        cuda.ev_destroy(evs[i]);
                    }
                }
            }
            if (!used_odirect) {
#ifdef POSIX_FADV_DONTNEED
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            }
            io_uring_queue_exit(&ring);
            close(fd);
        }
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    Py_END_ALLOW_THREADS

    if (err_code != 0) {
        PyErr_SetString(PyExc_RuntimeError, err_buf[0] ? err_buf : "pipelined io_uring read failed");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_demand_io_flag_ptr(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromUnsignedLongLong(
        (unsigned long long)(uintptr_t)&g_expert_demand_active
    );
}

static PyObject *py_set_prefill_demand_depth(PyObject *self, PyObject *args) {
    (void)self;
    int depth = 0;
    if (!PyArg_ParseTuple(args, "i", &depth)) {
        return NULL;
    }
    uint32_t d = (depth > 0) ? (uint32_t)depth : 0u;
    __atomic_store_n(&g_prefill_demand_depth, d, __ATOMIC_RELAXED);
    if (d > 0u) {
        __atomic_or_fetch(&g_expert_demand_active, 2u, __ATOMIC_RELEASE);
    } else {
        __atomic_and_fetch(&g_expert_demand_active, ~2u, __ATOMIC_RELEASE);
    }
    Py_RETURN_NONE;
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
    __atomic_store_n(&g_prefill_demand_depth, 0u, __ATOMIC_RELAXED);
    sync_expert_demand_flag(NULL);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"open_pool_reader", py_open_pool_reader, METH_VARARGS, "Open a shared multi-file O_DIRECT io_uring expert pool reader."},
    {"register_pool_file", py_register_pool_file, METH_VARARGS, "Register a layer pack file into a shared pool reader."},
    {"set_packed", py_set_packed, METH_VARARGS, "The tiles of a registered file are packed."},
    {"set_unpacker", py_set_unpacker, METH_VARARGS, "The kernel that unpacks tiles into the slots."},
    {"pack_tiles", py_pack_tiles, METH_VARARGS, "Pack a role's tiles, piece by piece."},
    {"unpack_tiles", py_unpack_tiles, METH_VARARGS, "The plain bytes of one packed piece."},
    {"start_first_half", py_start_first_half, METH_VARARGS, "Start to read an expert's w13 tiles before its slot is chosen."},
    {"submit_pool_reads", py_submit_pool_reads, METH_VARARGS, "Submit role-major or background reads into global pool slots."},
    {"enqueue_pool_bg_reads", py_enqueue_pool_bg_reads, METH_VARARGS, "Enqueue priority-ordered background reads striped in 2 MiB pieces."},
    {"cancel_stale_bg", py_cancel_stale_bg, METH_VARARGS, "Cancel unstarted and abort in-flight stale background predictions."},
    {"guesses_waiting", py_guesses_waiting, METH_VARARGS, "Guessed experts not completely with the drive yet."},
    {"open_guess", py_open_guess, METH_VARARGS, "A model of how likely a guessed expert is needed."},
    {"guess_experts", py_guess_experts, METH_VARARGS, "The experts a layer probably needs and that are not in memory, the surest first."},
    {"learn_guess", py_learn_guess, METH_VARARGS, "Compare the last guess with its layer's routes."},
    {"guess_stats", py_guess_stats, METH_VARARGS, "Experts judged, needed, and expected to be needed."},
    {"drain_ready_cqes", py_drain_ready_cqes, METH_VARARGS, "Collect the reads that have arrived; unless told not to, start queued background reads."},
    {"pump_dspark_window", py_pump_dspark_window, METH_VARARGS, "Reap completed CQEs and pump background queue with a temporary draft-window low-tier cap."},
    {"wait_slot_ready", py_wait_slot_ready, METH_VARARGS, "Wait until an in-flight background slot finishes reading."},
    {"mark_stream", py_mark_stream, METH_VARARGS, "Mark what a stream holds now, for wait_stream."},
    {"wait_stream", py_wait_stream, METH_VARARGS, "Wait for the GPU to finish a stream's work, sending queued reads meanwhile."},
    {"wait_role", py_wait_role, METH_VARARGS, "Wait for w13 (0), w2 (1), or all (2) pending reads."},
    {"decode_split_routes", py_decode_split_routes, METH_VARARGS, "Split decode routes into hit/miss views and touch resident hit slots."},
    {"update_pair_gain", py_update_pair_gain, METH_VARARGS, "Weigh a layer's experts by how often they were used together with this step's experts, then count the step's rows."},
    {"pool_select_victims", py_pool_select_victims, METH_VARARGS, "Select lowest-priority eligible victim slots in O(slots) C."},
    {"set_queue_limits", py_set_queue_limits, METH_VARARGS, "Tests only: smaller queue limits."},
    {"sync_copies", py_sync_copies, METH_VARARGS, "Wait on the CPU until every copy to a slot has finished."},
    {"stats", py_stats, METH_VARARGS, "Return reader telemetry and registration flags."},
    {"read_file_uring_pipelined", py_read_file_uring_pipelined, METH_VARARGS, "Pipelined O_DIRECT io_uring READ_FIXED into host bounce + overlapped H2D copy."},
    {"demand_io_flag_ptr", py_demand_io_flag_ptr, METH_NOARGS, "Return address of process-wide atomic demand-I/O flag."},
    {"set_prefill_demand_depth", py_set_prefill_demand_depth, METH_VARARGS, "Update active multi-wave prefill demand depth bit."},
    {"close_reader", py_close_reader, METH_VARARGS, "Close the reader and unregister io_uring resources."},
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
    if (PyModule_AddIntConstant(m, "BG_TIER_PRED", BG_TIER_PRED) < 0) return NULL;
    if (PyModule_AddIntConstant(m, "BG_TIER_LOW", BG_TIER_LOW) < 0) return NULL;
    return m;
}
