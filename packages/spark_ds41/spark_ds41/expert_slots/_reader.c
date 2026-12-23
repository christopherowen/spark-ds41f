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
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>

#define READER_CAPSULE "vllm.expert_slots.reader"
#define ABI_VERSION 5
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
#define DEFAULT_PIECE_BYTES (1ull * 1024ull * 1024ull)
#define DEFAULT_KNEE_BYTES (24ull * 1024ull * 1024ull)
#define DEFAULT_PRED_CAP_BYTES (16ull * 1024ull * 1024ull)
#define DEFAULT_LOW_BG_CAP_BYTES (4ull * 1024ull * 1024ull)
#define MAX_TAG_NBYTES 0xFFF000ull /* 16,773,120 (< 2^24, 4 KiB aligned) */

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
    size_t piece_bytes;
    size_t knee_bytes;
    size_t pred_cap_bytes;
    size_t low_bg_cap_bytes;
    size_t inflight_bytes;
    size_t bg_inflight_bytes;
    bool use_piece_queue;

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
    unsigned pending_bg;
    /* Reads the kernel has taken and not completed yet. The pending counts above also
     * cover queued reads, so only this one says whether a completion can still arrive. */
    unsigned kernel_inflight;

    bool is_pool;
    int pool_fds[MAX_POOL_FILES];
    size_t pool_header_bytes[MAX_POOL_FILES];
    unsigned pool_num_experts[MAX_POOL_FILES];
    unsigned pool_file_count;
    unsigned w13_spc;
    unsigned w13_chunks;
    unsigned w2_spc;
    unsigned w2_chunks;
    unsigned meta_spc;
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
    unsigned aborted_done_cnt;
    uint32_t promoted_active[256];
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
    int64_t *evict_lc_scratch;
    uint8_t *evict_prot_scratch;
} expert_slot_reader_t;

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

typedef struct {
    int32_t file_idx;
    int32_t expert;
    int32_t dyn_slot;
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

static void scatter_w13_meta(expert_slot_reader_t *r, unsigned d, unsigned stage_slot) {
    const char *src = r->meta_staging + (size_t)stage_slot * r->meta_slot_stride;
    memcpy(r->w13_codes_base + (size_t)d * r->w13_codes_slot_bytes, src, r->w13_codes_slot_bytes);
    src += r->w13_codes_slot_bytes;
    if (r->w13_tails_base != NULL && r->w13_tails_slot_bytes > 0) {
        memcpy(r->w13_tails_base + (size_t)d * r->w13_tails_slot_bytes, src, r->w13_tails_slot_bytes);
        src += r->w13_tails_slot_bytes;
    }
    memcpy(r->w13_base_base + (size_t)d * r->w13_base_slot_bytes, src, r->w13_base_slot_bytes);
}

static void scatter_w2_meta(expert_slot_reader_t *r, unsigned d, unsigned stage_slot) {
    const char *src =
        r->meta_staging + (size_t)stage_slot * r->meta_slot_stride + r->w13_meta_aligned_bytes;
    memcpy(r->w2_codes_base + (size_t)d * r->w2_codes_slot_bytes, src, r->w2_codes_slot_bytes);
    src += r->w2_codes_slot_bytes;
    if (r->w2_tails_base != NULL && r->w2_tails_slot_bytes > 0) {
        memcpy(r->w2_tails_base + (size_t)d * r->w2_tails_slot_bytes, src, r->w2_tails_slot_bytes);
        src += r->w2_tails_slot_bytes;
    }
    memcpy(r->w2_base_base + (size_t)d * r->w2_base_slot_bytes, src, r->w2_base_slot_bytes);
}

static inline void cpu_relax_spin(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline uint64_t make_sqe_tag(unsigned d, unsigned kind, unsigned mslot, size_t nbytes) {
    return ((uint64_t)nbytes << 40) |
           (((uint64_t)mslot & 0xFFFFull) << 24) |
           (((uint64_t)kind & 0xFull) << 20) |
           ((uint64_t)d & 0xFFFFFull);
}

static size_t parse_env_bytes(const char *name, size_t fallback, size_t min_val, size_t max_val) {
    const char *val = getenv(name);
    if (val == NULL || val[0] == '\0') {
        return fallback;
    }
    char *endp = NULL;
    unsigned long long parsed = strtoull(val, &endp, 10);
    if (endp == val) {
        return fallback;
    }
    size_t sz = (size_t)parsed;
    if (sz < min_val) sz = min_val;
    if (sz > max_val) sz = max_val;
    sz = (sz / 4096u) * 4096u;
    if (sz < 4096u) sz = 4096u;
    return sz;
}

static bool parse_env_bool(const char *name, bool fallback) {
    const char *val = getenv(name);
    if (val == NULL || val[0] == '\0') {
        return fallback;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
        return false;
    }
    return true;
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
    unsigned stage_slot = r->is_pool ? mslot : d;
    bool is_bg = (kind >= KIND_BG_W13_TILES && kind <= KIND_BG_W2_META);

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
        if (r->is_pool) {
            if ((kind == KIND_W13_META || kind == KIND_BG_W13_META) &&
                r->w13_meta_free != NULL && r->w13_meta_free_top < r->meta_staging_slots) {
                r->w13_meta_free[r->w13_meta_free_top++] = mslot;
            } else if ((kind == KIND_W2_META || kind == KIND_BG_W2_META) &&
                       r->w2_meta_free != NULL && r->w2_meta_free_top < r->meta_staging_slots) {
                r->w2_meta_free[r->w2_meta_free_top++] = mslot;
            }
        }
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

    if (kind == KIND_W13_TILES) {
        if (r->pending_w13 > 0) r->pending_w13--;
        r->w13_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W13_META) {
        scatter_w13_meta(r, d, stage_slot);
        if (r->is_pool && r->w13_meta_free != NULL) {
            r->w13_meta_free[r->w13_meta_free_top++] = mslot;
        }
        if (r->pending_w13 > 0) r->pending_w13--;
        r->w13_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W2_TILES) {
        if (r->pending_w2 > 0) r->pending_w2--;
        r->w2_bytes_read += (uint64_t)res;
    } else if (kind == KIND_W2_META) {
        scatter_w2_meta(r, d, stage_slot);
        if (r->is_pool && r->w2_meta_free != NULL) {
            r->w2_meta_free[r->w2_meta_free_top++] = mslot;
        }
        if (r->pending_w2 > 0) r->pending_w2--;
        r->w2_bytes_read += (uint64_t)res;
    } else if (kind == KIND_BG_W13_TILES) {
        is_bg = true;
    } else if (kind == KIND_BG_W13_META) {
        if (r->slot_aborted == NULL || d >= r->dynamic_slots || r->slot_aborted[d] == 0u) {
            scatter_w13_meta(r, d, stage_slot);
        }
        if (r->is_pool && r->w13_meta_free != NULL) {
            r->w13_meta_free[r->w13_meta_free_top++] = mslot;
        }
        is_bg = true;
    } else if (kind == KIND_BG_W2_TILES) {
        is_bg = true;
    } else if (kind == KIND_BG_W2_META) {
        if (r->slot_aborted == NULL || d >= r->dynamic_slots || r->slot_aborted[d] == 0u) {
            scatter_w2_meta(r, d, stage_slot);
        }
        if (r->is_pool && r->w2_meta_free != NULL) {
            r->w2_meta_free[r->w2_meta_free_top++] = mslot;
        }
        is_bg = true;
    } else {
        snprintf(err_buf, err_cap, "unknown io_uring tag kind=%u", kind);
        return -1;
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

static inline bool demand_w13_head_ready(const expert_slot_reader_t *r) {
    return r->demand_w13_head < r->demand_w13_tail &&
           (!r->demand_w13_q[r->demand_w13_head].need_meta || r->w13_meta_free_top > 0u);
}

static inline bool demand_w2_head_ready(const expert_slot_reader_t *r) {
    return r->demand_w2_head < r->demand_w2_tail &&
           (!r->demand_w2_q[r->demand_w2_head].need_meta || r->w2_meta_free_top > 0u);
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
    r->inflight_bytes += nbytes;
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

static int pump_bg_queue(
    expert_slot_reader_t *r,
    bool do_submit,
    bool force_for_wait,
    char *err_buf,
    size_t err_cap
) {
    if (!r->is_pool || r->bg_queue_active == 0) {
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
    size_t step = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;

    while (r->bg_queue_active > 0) {
        if (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH) {
            break;
        }
        int best_idx = -1;
        for (unsigned i = 0; i < MAX_BG_QUEUE; i++) {
            const bg_req_t *q = &r->bg_queue[i];
            if (!q->active) continue;
            if (behind_w2 && q->tier != BG_TIER_PRED) continue;
            /* Check if next piece requires a meta staging slot currently unavailable. */
            if (q->w13_off >= r->w13_tiles_slot_bytes && !q->w13_meta_sent) {
                if (r->w13_meta_free_top == 0u) continue;
            } else if (q->w13_off >= r->w13_tiles_slot_bytes && q->w13_meta_sent &&
                       q->w2_off >= r->w2_tiles_slot_bytes && !q->w2_meta_sent) {
                if (r->w2_meta_free_top == 0u) continue;
            }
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
        off_t base_off = (off_t)(r->pool_header_bytes[f] + (size_t)e * r->expert_stride);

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
            unsigned w13_bidx = d / r->w13_spc;
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes + best->w13_off,
                chunk,
                base_off + (off_t)best->w13_off,
                w13_bidx,
                make_sqe_tag(d, KIND_BG_W13_TILES, 0u, chunk)
            );
            best->w13_off += chunk;
            r->pending_bg++;
            r->slot_bg_w13_inf[d]++;
            sqes_queued++;
        } else if (!best->w13_meta_sent) {
            unsigned mslot = r->w13_meta_free[--r->w13_meta_free_top];
            unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride,
                r->w13_meta_aligned_bytes,
                base_off + (off_t)r->w13_tiles_slot_bytes,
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
            unsigned w2_bidx = r->w13_chunks + (d / r->w2_spc);
            off_t w2_off = base_off + (off_t)r->w13_role_bytes + (off_t)best->w2_off;
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes + best->w2_off,
                chunk,
                w2_off,
                w2_bidx,
                make_sqe_tag(d, KIND_BG_W2_TILES, 0u, chunk)
            );
            best->w2_off += chunk;
            r->pending_bg++;
            r->slot_bg_w2_inf[d]++;
            sqes_queued++;
        } else {
            unsigned mslot = r->w2_meta_free[--r->w2_meta_free_top];
            unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);
            off_t w2_meta_off =
                base_off + (off_t)r->w13_role_bytes + (off_t)r->w2_tiles_slot_bytes;
            prep_pool_sqe(
                r,
                sqe,
                f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride + r->w13_meta_aligned_bytes,
                r->w2_meta_aligned_bytes,
                w2_meta_off,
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
    if (r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
    if (r->is_pool) {
        for (unsigned i = 0; i < r->pool_file_count; i++) {
            if (r->pool_fds[i] >= 0) {
                close(r->pool_fds[i]);
                r->pool_fds[i] = -1;
            }
        }
        r->pool_file_count = 0;
    }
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
    if (!r->ring_ready || (!r->is_pool && r->fd < 0)) {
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
    r->piece_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_PIECE_BYTES", DEFAULT_PIECE_BYTES, 4096u, MAX_TAG_NBYTES
    );
    r->knee_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_KNEE_BYTES", DEFAULT_KNEE_BYTES, 4096u, 512ull * 1024ull * 1024ull
    );
    r->pred_cap_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_PRED_CAP_BYTES", DEFAULT_PRED_CAP_BYTES, 4096u, 256ull * 1024ull * 1024ull
    );
    r->low_bg_cap_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_LOW_BG_CAP_BYTES", DEFAULT_LOW_BG_CAP_BYTES, 4096u, 256ull * 1024ull * 1024ull
    );
    r->use_piece_queue = parse_env_bool("SPARK_DS41F_READER_USE_PIECE_QUEUE", true);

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
        if ((size_t)st.st_size >= (size_t)PACK_HEADER_BYTES + body_bytes) {
            r->header_bytes = (size_t)PACK_HEADER_BYTES;
        }
    }

    int ret = init_reader_ring(&r->ring, RING_DEPTH);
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

    /* Phase 1: submit all w13 reads first in ascending LBA order (striped in 1 MiB pieces). */
    size_t step_sz = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;
    for (unsigned i = 0; i < count && err == 0; i++) {
        unsigned e = (unsigned)reqs[i].expert;
        unsigned d = (unsigned)reqs[i].dyn_slot;
        off_t base_off = (off_t)(r->header_bytes + (size_t)e * r->expert_stride);

        for (size_t off = 0; off < r->w13_tiles_slot_bytes && err == 0; ) {
            size_t chunk = r->w13_tiles_slot_bytes - off;
            if (chunk > step_sz) chunk = step_sz;
            while (r->pending_w13 + r->pending_w2 + 1u >= RING_DEPTH) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                    err = -1;
                    break;
                }
                if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (err < 0) break;
            struct io_uring_sqe *sqe_tiles = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_tiles == NULL) {
                err = -1;
                break;
            }
            prep_slot_sqe(
                r,
                sqe_tiles,
                r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes + off,
                chunk,
                base_off + (off_t)off,
                d,
                make_sqe_tag(d, KIND_W13_TILES, 0u, chunk)
            );
            r->pending_w13++;
            off += chunk;
        }
        if (err < 0) break;

        while (r->pending_w13 + r->pending_w2 + 1u >= RING_DEPTH) {
            int sret_bp = submit_queued(r);
            if (sret_bp < 0) {
                snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                err = -1;
                break;
            }
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (err < 0) break;

        struct io_uring_sqe *sqe_meta = next_sqe(r, err_buf, sizeof(err_buf));
        if (sqe_meta == NULL) {
            err = -1;
            break;
        }
        prep_slot_sqe(
            r,
            sqe_meta,
            r->meta_staging + (size_t)d * r->meta_slot_stride,
            r->w13_meta_aligned_bytes,
            base_off + (off_t)r->w13_tiles_slot_bytes,
            2u * D,
            make_sqe_tag(d, KIND_W13_META, 0u, r->w13_meta_aligned_bytes)
        );
        r->pending_w13++;
    }

    /* Phase 2: submit all w2 reads after w13 reads (striped in 2 MiB pieces). */
    for (unsigned i = 0; i < count && err == 0; i++) {
        unsigned e = (unsigned)reqs[i].expert;
        unsigned d = (unsigned)reqs[i].dyn_slot;
        off_t w2_off = (off_t)(r->header_bytes + (size_t)e * r->expert_stride + r->w13_role_bytes);

        for (size_t off = 0; off < r->w2_tiles_slot_bytes && err == 0; ) {
            size_t chunk = r->w2_tiles_slot_bytes - off;
            if (chunk > step_sz) chunk = step_sz;
            while (r->pending_w13 + r->pending_w2 + 1u >= RING_DEPTH) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                    err = -1;
                    break;
                }
                if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (err < 0) break;
            struct io_uring_sqe *sqe_tiles = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_tiles == NULL) {
                err = -1;
                break;
            }
            prep_slot_sqe(
                r,
                sqe_tiles,
                r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes + off,
                chunk,
                w2_off + (off_t)off,
                D + d,
                make_sqe_tag(d, KIND_W2_TILES, 0u, chunk)
            );
            r->pending_w2++;
            off += chunk;
        }
        if (err < 0) break;

        while (r->pending_w13 + r->pending_w2 + 1u >= RING_DEPTH) {
            int sret_bp = submit_queued(r);
            if (sret_bp < 0) {
                snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                err = -1;
                break;
            }
            if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        if (err < 0) break;

        struct io_uring_sqe *sqe_meta = next_sqe(r, err_buf, sizeof(err_buf));
        if (sqe_meta == NULL) {
            err = -1;
            break;
        }
        prep_slot_sqe(
            r,
            sqe_meta,
            r->meta_staging + (size_t)d * r->meta_slot_stride + r->w13_meta_aligned_bytes,
            r->w2_meta_aligned_bytes,
            w2_off + (off_t)r->w2_tiles_slot_bytes,
            2u * D,
            make_sqe_tag(d, KIND_W2_META, 0u, r->w2_meta_aligned_bytes)
        );
        r->pending_w2++;
    }

    if (err == 0 && count > 0) {
        int sret = submit_queued(r);
        if (sret < 0) {
            snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret));
            err = -1;
        } else {
            r->submissions++;
            r->lba_ordered_submissions++;
            r->experts_loaded += count;
        }
    }
    sync_expert_demand_flag(r);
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

static int pump_demand_queues(
    expert_slot_reader_t *r,
    bool allow_w2,
    bool w2_full,
    char *err_buf,
    size_t err_cap
);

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
                    if (pump_demand_queues(r, true, false, err_buf, sizeof(err_buf)) < 0) {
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
                if (pump_demand_queues(r, true, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                }
            }
            if (err == 0 && pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
            }
        }
    } else if (role == ROLE_W2) {
        while (r->pending_w2 > 0 || demand_w2_queued(r) > 0) {
            bool want_w13 =
                (demand_w13_head_ready(r) &&
                 (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w13 == 0u));
            bool want_w2 =
                (demand_w13_queued(r) == 0 && demand_w2_head_ready(r) &&
                 (r->inflight_bytes <= DEMAND_REFILL_LOW_BYTES || r->pending_w2 == 0u));
            if (want_w13 || want_w2) {
                if (pump_demand_queues(r, true, true, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (r->pending_w2 == 0 && demand_w2_queued(r) == 0) {
                break;
            }
            if (reap_cqe_batch(r, 32u, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
                break;
            }
        }
        r->w2_wait_ns += monotonic_ns() - t0;
        if (err == 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
            demand_w13_queued(r) == 0 && demand_w2_queued(r) == 0) {
            finalize_promoted_slots(r);
            if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
                err = -1;
            }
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
                if (pump_demand_queues(r, true, w2_full, err_buf, sizeof(err_buf)) < 0) {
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
    sync_expert_demand_flag(r);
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
        "{s:O,s:O,s:O,s:I,s:I,s:I,s:I,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "o_direct", r->o_direct ? Py_True : Py_False,
        "buffers_registered", r->buffers_registered ? Py_True : Py_False,
        "files_registered", r->files_registered ? Py_True : Py_False,
        "pending_w13", r->pending_w13,
        "pending_w2", r->pending_w2,
        "pending_bg", r->pending_bg,
        "bg_queue_active", r->bg_queue_active,
        "header_bytes", (unsigned long long)r->header_bytes,
        "piece_bytes", (unsigned long long)r->piece_bytes,
        "inflight_bytes", (unsigned long long)r->inflight_bytes,
        "bg_inflight_bytes", (unsigned long long)r->bg_inflight_bytes,
        "total_bytes_read", (unsigned long long)r->total_bytes_read,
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
        "contiguous_slot_pairs", (unsigned long long)r->contiguous_slot_pairs
    );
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

    if (!PyArg_ParseTuple(
            args,
            "IKnKnKnKnnKnKnKnKnnKK|I",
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
            &meta_staging_slots
        )) {
        return NULL;
    }

    expert_slot_reader_t *r = (expert_slot_reader_t *)calloc(1, sizeof(*r));
    if (r == NULL) {
        return PyErr_NoMemory();
    }
    r->fd = -1;
    r->is_pool = true;
    for (unsigned i = 0; i < MAX_POOL_FILES; i++) {
        r->pool_fds[i] = -1;
    }
    r->static_slots = 0;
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
    r->piece_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_PIECE_BYTES", DEFAULT_PIECE_BYTES, 4096u, MAX_TAG_NBYTES
    );
    r->knee_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_KNEE_BYTES", DEFAULT_KNEE_BYTES, 4096u, 512ull * 1024ull * 1024ull
    );
    r->pred_cap_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_PRED_CAP_BYTES", DEFAULT_PRED_CAP_BYTES, 4096u, 256ull * 1024ull * 1024ull
    );
    r->low_bg_cap_bytes = parse_env_bytes(
        "SPARK_DS41F_READER_LOW_BG_CAP_BYTES", DEFAULT_LOW_BG_CAP_BYTES, 4096u, 256ull * 1024ull * 1024ull
    );
    r->use_piece_queue = parse_env_bool("SPARK_DS41F_READER_USE_PIECE_QUEUE", true);
    if (total_slots > 0) {
        r->slot_bg_w13_inf = (uint16_t *)calloc(total_slots, sizeof(uint16_t));
        r->slot_bg_w2_inf = (uint16_t *)calloc(total_slots, sizeof(uint16_t));
        r->slot_promoted = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->slot_aborted = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->slot_bg_qidx = (int16_t *)malloc((size_t)total_slots * sizeof(int16_t));
        r->aborted_done = (int32_t *)malloc((size_t)total_slots * sizeof(int32_t));
        r->evict_lc_scratch = (int64_t *)malloc((size_t)total_slots * sizeof(int64_t));
        r->evict_prot_scratch = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
        r->w13_meta_free = (uint32_t *)malloc((size_t)r->meta_staging_slots * sizeof(uint32_t));
        r->w2_meta_free = (uint32_t *)malloc((size_t)r->meta_staging_slots * sizeof(uint32_t));
        if (r->slot_bg_w13_inf == NULL || r->slot_bg_w2_inf == NULL ||
            r->slot_promoted == NULL || r->slot_aborted == NULL ||
            r->slot_bg_qidx == NULL || r->aborted_done == NULL ||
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
        size_t w13_spc_sz = POOL_CHUNK_TARGET / (r->w13_tiles_slot_bytes ? r->w13_tiles_slot_bytes : 1u);
        size_t w2_spc_sz = POOL_CHUNK_TARGET / (r->w2_tiles_slot_bytes ? r->w2_tiles_slot_bytes : 1u);
        size_t meta_spc_sz = POOL_CHUNK_TARGET / (r->meta_slot_stride ? r->meta_slot_stride : 1u);
        r->w13_spc = (unsigned)(w13_spc_sz > 0 ? w13_spc_sz : 1u);
        r->w2_spc = (unsigned)(w2_spc_sz > 0 ? w2_spc_sz : 1u);
        r->meta_spc = (unsigned)(meta_spc_sz > 0 ? meta_spc_sz : 1u);
        r->w13_chunks = (total_slots + r->w13_spc - 1u) / r->w13_spc;
        r->w2_chunks = (total_slots + r->w2_spc - 1u) / r->w2_spc;
        r->meta_chunks = (r->meta_staging_slots + r->meta_spc - 1u) / r->meta_spc;

        unsigned iov_count = r->w13_chunks + r->w2_chunks + r->meta_chunks;
        if (iov_count <= 1024u) {
            r->iovecs = (struct iovec *)calloc(iov_count, sizeof(struct iovec));
            if (r->iovecs == NULL) {
                reader_close(r);
                free(r);
                return PyErr_NoMemory();
            }
            r->iovec_count = iov_count;
            unsigned idx = 0;
            for (unsigned c = 0; c < r->w13_chunks; c++) {
                unsigned s0 = c * r->w13_spc;
                unsigned cnt = total_slots - s0;
                if (cnt > r->w13_spc) cnt = r->w13_spc;
                r->iovecs[idx].iov_base = r->w13_tiles_base + (size_t)s0 * r->w13_tiles_slot_bytes;
                r->iovecs[idx].iov_len = (size_t)cnt * r->w13_tiles_slot_bytes;
                idx++;
            }
            for (unsigned c = 0; c < r->w2_chunks; c++) {
                unsigned s0 = c * r->w2_spc;
                unsigned cnt = total_slots - s0;
                if (cnt > r->w2_spc) cnt = r->w2_spc;
                r->iovecs[idx].iov_base = r->w2_tiles_base + (size_t)s0 * r->w2_tiles_slot_bytes;
                r->iovecs[idx].iov_len = (size_t)cnt * r->w2_tiles_slot_bytes;
                idx++;
            }
            for (unsigned c = 0; c < r->meta_chunks; c++) {
                unsigned s0 = c * r->meta_spc;
                unsigned cnt = r->meta_staging_slots - s0;
                if (cnt > r->meta_spc) cnt = r->meta_spc;
                r->iovecs[idx].iov_base = r->meta_staging + (size_t)s0 * r->meta_slot_stride;
                r->iovecs[idx].iov_len = (size_t)cnt * r->meta_slot_stride;
                idx++;
            }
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
    if (!r->is_pool) {
        PyErr_SetString(PyExc_RuntimeError, "register_pool_file requires a pool reader");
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
    size_t step_sz = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;
    off_t base_off = (off_t)(r->pool_header_bytes[f] + (size_t)e * r->expert_stride);
    unsigned w13_bidx = d / r->w13_spc;

    for (size_t off = start_off; off < r->w13_tiles_slot_bytes; ) {
        size_t chunk = r->w13_tiles_slot_bytes - off;
        if (chunk > step_sz) chunk = step_sz;
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH) {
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
        prep_pool_sqe(
            r,
            sqe,
            f,
            r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes + off,
            chunk,
            base_off + (off_t)off,
            w13_bidx,
            make_sqe_tag(d, KIND_W13_TILES, 0u, chunk)
        );
        r->pending_w13++;
        (*sqes_added)++;
        off += chunk;
    }

    if (need_meta) {
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               r->w13_meta_free_top == 0u) {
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
        unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);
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
            base_off + (off_t)r->w13_tiles_slot_bytes,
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
    size_t step_sz = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;
    off_t w2_base_off =
        (off_t)(r->pool_header_bytes[f] + (size_t)e * r->expert_stride + r->w13_role_bytes);
    unsigned w2_bidx = r->w13_chunks + (d / r->w2_spc);

    for (size_t off = start_off; off < r->w2_tiles_slot_bytes; ) {
        size_t chunk = r->w2_tiles_slot_bytes - off;
        if (chunk > step_sz) chunk = step_sz;
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH) {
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
        prep_pool_sqe(
            r,
            sqe,
            f,
            r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes + off,
            chunk,
            w2_base_off + (off_t)off,
            w2_bidx,
            make_sqe_tag(d, KIND_W2_TILES, 0u, chunk)
        );
        r->pending_w2++;
        (*sqes_added)++;
        off += chunk;
    }

    if (need_meta) {
        while (r->pending_w13 + r->pending_w2 + r->pending_bg + 1u >= RING_DEPTH ||
               r->w2_meta_free_top == 0u) {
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
        unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);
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
            w2_base_off + (off_t)r->w2_tiles_slot_bytes,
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

static int pump_demand_queues(
    expert_slot_reader_t *r,
    bool allow_w2,
    bool w2_full,
    char *err_buf,
    size_t err_cap
) {
    if (!r->is_pool) {
        return 0;
    }
    size_t step_sz = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;
    unsigned sqes_added = 0u;

    while (r->demand_w13_head < r->demand_w13_tail) {
        unsigned idx = r->demand_w13_head;
        unsigned f = r->demand_w13_q[idx].file_idx;
        unsigned e = r->demand_w13_q[idx].expert;
        unsigned d = r->demand_w13_q[idx].dyn_slot;
        size_t start_off = r->demand_w13_q[idx].start_off;
        bool need_meta = r->demand_w13_q[idx].need_meta;
        unsigned need_sqes = calc_range_sqes(r->w13_tiles_slot_bytes, start_off, step_sz, need_meta);
        if (r->inflight_bytes >= DEMAND_INFLIGHT_CAP_BYTES &&
            (r->pending_w13 + r->pending_w2) > 0u) {
            break;
        }
        if (need_meta && r->w13_meta_free_top == 0u) {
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
            if (r->inflight_bytes >= DEMAND_INFLIGHT_CAP_BYTES &&
                (r->pending_w13 + r->pending_w2) > 0u) {
                break;
            }
            if (need_meta && r->w2_meta_free_top == 0u) {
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

static PyObject *py_submit_pool_reads(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    Py_buffer files_buf = {0};
    Py_buffer experts_buf = {0};
    Py_buffer slots_buf = {0};
    int is_background = 0;
    Py_buffer prom_buf = {0};
    bool has_prom = false;

    if (!PyArg_ParseTuple(
            args,
            "Oy*y*y*|py*",
            &capsule,
            &files_buf,
            &experts_buf,
            &slots_buf,
            &is_background,
            &prom_buf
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
    if (!r->is_pool) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        if (has_prom) PyBuffer_Release(&prom_buf);
        PyErr_SetString(PyExc_RuntimeError, "submit_pool_reads requires a pool reader");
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
    }
    if (count > 1) {
        qsort(reqs, (size_t)count, sizeof(pool_slot_req_t), cmp_pool_slot_req);
    }

    char err_buf[256] = {0};
    int err = 0;

    Py_BEGIN_ALLOW_THREADS
    if (is_background && r->use_piece_queue) {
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
    } else if (!is_background) {
        /* Demand read + zero-duplicate promotion of any in-flight/queued bg slots. */
        bg_req_t prom_saved[64];
        unsigned prom_saved_cnt = 0;

        for (unsigned i = 0; i < prom_count; i++) {
            unsigned d = (unsigned)prom_slots[i];
            if (r->slot_ready != NULL &&
                __atomic_load_n(&r->slot_ready[d], __ATOMIC_ACQUIRE) != 0u) {
                continue;
            }
            if (r->slot_promoted != NULL && r->slot_promoted[d] == 0u) {
                r->slot_promoted[d] = 1u;
                r->pending_w13 += r->slot_bg_w13_inf[d];
                r->pending_w2 += r->slot_bg_w2_inf[d];
                if (r->promoted_active_cnt < 256u) {
                    r->promoted_active[r->promoted_active_cnt++] = d;
                }
                r->bg_promoted++;
            }
            int qidx = (r->slot_bg_qidx != NULL) ? (int)r->slot_bg_qidx[d] : -1;
            if (qidx >= 0 && qidx < (int)MAX_BG_QUEUE && r->bg_queue[qidx].active) {
                if (prom_saved_cnt < 64u) {
                    prom_saved[prom_saved_cnt++] = r->bg_queue[qidx];
                }
                r->bg_queue[qidx].active = false;
                r->slot_bg_qidx[d] = -1;
                if (r->bg_queue_active > 0) r->bg_queue_active--;
            }
        }

        size_t step_sz = r->piece_bytes > 0 ? r->piece_bytes : DEFAULT_PIECE_BYTES;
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
            (demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u &&
             r->inflight_bytes + est_bytes <= DEMAND_FAST_SUBMIT_BYTES &&
             r->pending_w13 + r->pending_w2 + r->pending_bg + total_sqes < RING_DEPTH &&
             need_w13_meta <= r->w13_meta_free_top &&
             need_w2_meta <= r->w2_meta_free_top &&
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
                        0u,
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
                        (unsigned)reqs[i].dyn_slot, 0u, true, err_buf, sizeof(err_buf)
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
                if (pump_demand_queues(r, true, false, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                } else {
                    r->lba_ordered_submissions++;
                    r->experts_loaded += count + prom_saved_cnt;
                }
            }
        }
    } else {
        /* Legacy whole-expert FIFO background fallback (use_piece_queue=false). */
        for (unsigned i = 0; i < count; i++) {
            unsigned d = (unsigned)reqs[i].dyn_slot;
            if (r->slot_ready != NULL) {
                __atomic_store_n(&r->slot_ready[d], 0u, __ATOMIC_RELEASE);
            }
            r->slot_bg_w13_inf[d] = 2u;
            r->slot_bg_w2_inf[d] = 2u;
        }
        for (unsigned i = 0; i < count && err == 0; i++) {
            while (r->pending_w13 + r->pending_w2 + r->pending_bg + 2u > RING_DEPTH ||
                   r->w13_meta_free_top == 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                    err = -1;
                    break;
                }
                if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (err < 0) break;
            unsigned f = (unsigned)reqs[i].file_idx;
            unsigned e = (unsigned)reqs[i].expert;
            unsigned d = (unsigned)reqs[i].dyn_slot;
            unsigned mslot = r->w13_meta_free[--r->w13_meta_free_top];
            off_t base_off = (off_t)(r->pool_header_bytes[f] + (size_t)e * r->expert_stride);
            unsigned w13_bidx = d / r->w13_spc;
            unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);

            struct io_uring_sqe *sqe_tiles = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_tiles == NULL) {
                err = -1;
                break;
            }
            prep_pool_sqe(
                r, sqe_tiles, f,
                r->w13_tiles_base + (size_t)d * r->w13_tiles_slot_bytes,
                r->w13_tiles_slot_bytes, base_off, w13_bidx,
                make_sqe_tag(d, KIND_BG_W13_TILES, 0u, r->w13_tiles_slot_bytes)
            );
            r->pending_bg++;

            struct io_uring_sqe *sqe_meta = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_meta == NULL) {
                err = -1;
                break;
            }
            prep_pool_sqe(
                r, sqe_meta, f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride,
                r->w13_meta_aligned_bytes, base_off + (off_t)r->w13_tiles_slot_bytes, meta_bidx,
                make_sqe_tag(d, KIND_BG_W13_META, mslot, r->w13_meta_aligned_bytes)
            );
            r->pending_bg++;
        }
        for (unsigned i = 0; i < count && err == 0; i++) {
            while (r->pending_w13 + r->pending_w2 + r->pending_bg + 2u > RING_DEPTH ||
                   r->w2_meta_free_top == 0u) {
                int sret_bp = submit_queued(r);
                if (sret_bp < 0) {
                    snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret_bp));
                    err = -1;
                    break;
                }
                if (reap_one_cqe(r, err_buf, sizeof(err_buf)) < 0) {
                    err = -1;
                    break;
                }
            }
            if (err < 0) break;
            unsigned f = (unsigned)reqs[i].file_idx;
            unsigned e = (unsigned)reqs[i].expert;
            unsigned d = (unsigned)reqs[i].dyn_slot;
            unsigned mslot = r->w2_meta_free[--r->w2_meta_free_top];
            off_t w2_off = (off_t)(
                r->pool_header_bytes[f] + (size_t)e * r->expert_stride + r->w13_role_bytes
            );
            unsigned w2_bidx = r->w13_chunks + (d / r->w2_spc);
            unsigned meta_bidx = r->w13_chunks + r->w2_chunks + (mslot / r->meta_spc);

            struct io_uring_sqe *sqe_tiles = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_tiles == NULL) {
                err = -1;
                break;
            }
            prep_pool_sqe(
                r, sqe_tiles, f,
                r->w2_tiles_base + (size_t)d * r->w2_tiles_slot_bytes,
                r->w2_tiles_slot_bytes, w2_off, w2_bidx,
                make_sqe_tag(d, KIND_BG_W2_TILES, 0u, r->w2_tiles_slot_bytes)
            );
            r->pending_bg++;

            struct io_uring_sqe *sqe_meta = next_sqe(r, err_buf, sizeof(err_buf));
            if (sqe_meta == NULL) {
                err = -1;
                break;
            }
            prep_pool_sqe(
                r, sqe_meta, f,
                r->meta_staging + (size_t)mslot * r->meta_slot_stride + r->w13_meta_aligned_bytes,
                r->w2_meta_aligned_bytes, w2_off + (off_t)r->w2_tiles_slot_bytes, meta_bidx,
                make_sqe_tag(d, KIND_BG_W2_META, mslot, r->w2_meta_aligned_bytes)
            );
            r->pending_bg++;
        }
        if (err == 0 && count > 0) {
            int sret = submit_queued(r);
            if (sret < 0) {
                snprintf(err_buf, sizeof(err_buf), "io_uring_submit failed: %s", strerror(-sret));
                err = -1;
            } else {
                r->submissions++;
                r->lba_ordered_submissions++;
                r->experts_loaded += count;
            }
        }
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
    if (!r->is_pool) {
        PyBuffer_Release(&files_buf);
        PyBuffer_Release(&experts_buf);
        PyBuffer_Release(&slots_buf);
        PyBuffer_Release(&steps_buf);
        PyBuffer_Release(&probs_buf);
        PyErr_SetString(PyExc_RuntimeError, "enqueue_pool_bg_reads requires a pool reader");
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
    if (!r->is_pool || r->bg_queue_active == 0) {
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

static PyObject *py_drain_ready_cqes(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    char err_buf[256] = {0};
    int err = 0;
    unsigned reaped = 0;
    struct io_uring_cqe *cqe = NULL;
    while (io_uring_peek_cqe(&r->ring, &cqe) == 0 && cqe != NULL) {
        if (consume_cqe(r, cqe, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
            break;
        }
        reaped++;
        cqe = NULL;
    }
    if (err == 0 && (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u)) {
        if (pump_demand_queues(r, true, (r->pending_w13 == 0u), err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
    }
    if (err == 0 && r->bg_queue_active > 0 && r->pending_w13 == 0 && r->pending_w2 == 0 &&
        demand_w13_queued(r) == 0u && demand_w2_queued(r) == 0u) {
        if (pump_bg_queue(r, true, false, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
        }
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
    unsigned long long low_cap_override = 16ull * 1024ull * 1024ull;
    if (!PyArg_ParseTuple(args, "O|K", &capsule, &low_cap_override)) {
        return NULL;
    }
    expert_slot_reader_t *r = get_reader(capsule);
    if (r == NULL) {
        return NULL;
    }
    char err_buf[256] = {0};
    int err = 0;
    unsigned reaped = 0;
    struct io_uring_cqe *cqe = NULL;
    while (io_uring_peek_cqe(&r->ring, &cqe) == 0 && cqe != NULL) {
        if (consume_cqe(r, cqe, err_buf, sizeof(err_buf)) < 0) {
            err = -1;
            break;
        }
        reaped++;
        cqe = NULL;
    }
    if (err == 0 && (demand_w13_queued(r) > 0u || demand_w2_queued(r) > 0u)) {
        if (pump_demand_queues(r, true, (r->pending_w13 == 0u), err_buf, sizeof(err_buf)) < 0) {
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
    if (!PyArg_ParseTuple(args, "OI", &capsule, &slot)) {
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
            if (pump_demand_queues(r, true, true, err_buf, sizeof(err_buf)) < 0) {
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

    if (!PyArg_ParseTuple(
            args,
            "Oiis*iiLdKKKKKKi|id",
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
            &max_score_d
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
            double band = (mru_hit ? 1e3 : 0.0)
                + ((pf_hit == 2) ? 2e3 : ((pf_hit == 1) ? 1e3 : 0.0))
                + (flr_hit ? 1e4 : 0.0);
            /* Safe exact lower-bound pruning when heap is full:
             * for lc >= 0, base prio = 100/(d_norm + 1/p) + lc*1e-12 > 0, so
             * prio > band, and for band == 0, scores[s] > score_cut_f implies
             * prio > heap[0].prio strictly (NaN fails > and is never pruned). */
            if (heap_sz == take && lc >= 0) {
                if (band >= heap_top_cached) {
                    continue;
                }
                if (band == 0.0 && has_score_cut && scores[s] > score_cut_f) {
                    continue;
                }
            }
            double s_val = (double)scores[s];
            if (s_val < 0.0) s_val = 0.0;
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
typedef int (*cuda_memcpy_async_fn)(void *, const void *, size_t, int, void *);
typedef int (*cuda_event_create_flags_fn)(void **, unsigned int);
typedef int (*cuda_event_record_fn)(void *, void *);
typedef int (*cuda_event_sync_fn)(void *);
typedef int (*cuda_event_destroy_fn)(void *);
typedef int (*cuda_stream_sync_fn)(void *);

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

    cuda_memcpy_async_fn fn_memcpy_async = NULL;
    cuda_event_create_flags_fn fn_ev_create = NULL;
    cuda_event_record_fn fn_ev_record = NULL;
    cuda_event_sync_fn fn_ev_sync = NULL;
    cuda_event_destroy_fn fn_ev_destroy = NULL;
    cuda_stream_sync_fn fn_stream_sync = NULL;
    bool use_cuda = (dst_is_cuda != 0);
    if (use_cuda) {
        void *dl = dlopen("libcudart.so", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == NULL) dl = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == NULL) dl = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == NULL) dl = dlopen(NULL, RTLD_LAZY);
        if (dl != NULL) {
            fn_memcpy_async = (cuda_memcpy_async_fn)(uintptr_t)dlsym(dl, "cudaMemcpyAsync");
            fn_ev_create = (cuda_event_create_flags_fn)(uintptr_t)dlsym(dl, "cudaEventCreateWithFlags");
            fn_ev_record = (cuda_event_record_fn)(uintptr_t)dlsym(dl, "cudaEventRecord");
            fn_ev_sync = (cuda_event_sync_fn)(uintptr_t)dlsym(dl, "cudaEventSynchronize");
            fn_ev_destroy = (cuda_event_destroy_fn)(uintptr_t)dlsym(dl, "cudaEventDestroy");
            fn_stream_sync = (cuda_stream_sync_fn)(uintptr_t)dlsym(dl, "cudaStreamSynchronize");
        }
        if (fn_memcpy_async == NULL || fn_ev_create == NULL || fn_ev_record == NULL ||
            fn_ev_sync == NULL || fn_ev_destroy == NULL || fn_stream_sync == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "failed to resolve CUDA runtime symbols for pipelined reader");
            return NULL;
        }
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
                    if (fn_ev_create(&evs[i], 2u /* cudaEventDisableTiming */) != 0) {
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
                        if (fn_ev_sync(evs[s]) != 0) {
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
                                    if (fn_memcpy_async(dst + s_off[s], sptr, s_len[s], 1, stream) != 0 ||
                                        fn_ev_record(evs[s], stream) != 0) {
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
                if (err_code == 0 && fn_stream_sync(stream) != 0) {
                    err_code = EIO;
                    snprintf(err_buf, sizeof(err_buf), "cudaStreamSynchronize failed");
                }
                for (unsigned i = 0u; i < n_slots; i++) {
                    if (evs[i] != NULL) {
                        fn_ev_destroy(evs[i]);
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
    {"open_reader", py_open_reader, METH_VARARGS, "Open an O_DIRECT io_uring expert slot reader."},
    {"open_pool_reader", py_open_pool_reader, METH_VARARGS, "Open a shared multi-file O_DIRECT io_uring expert pool reader."},
    {"register_pool_file", py_register_pool_file, METH_VARARGS, "Register a layer pack file into a shared pool reader."},
    {"submit_reads", py_submit_reads, METH_VARARGS, "Submit role-major w13 and w2 reads into dynamic slots."},
    {"submit_pool_reads", py_submit_pool_reads, METH_VARARGS, "Submit role-major or background reads into global pool slots."},
    {"enqueue_pool_bg_reads", py_enqueue_pool_bg_reads, METH_VARARGS, "Enqueue priority-ordered background reads striped in 2 MiB pieces."},
    {"cancel_stale_bg", py_cancel_stale_bg, METH_VARARGS, "Cancel unstarted and abort in-flight stale background predictions."},
    {"drain_ready_cqes", py_drain_ready_cqes, METH_VARARGS, "Non-blockingly reap any completed CQEs on the ring."},
    {"pump_dspark_window", py_pump_dspark_window, METH_VARARGS, "Reap completed CQEs and pump background queue with a temporary draft-window low-tier cap."},
    {"wait_slot_ready", py_wait_slot_ready, METH_VARARGS, "Wait until an in-flight background slot finishes reading."},
    {"wait_role", py_wait_role, METH_VARARGS, "Wait for w13 (0), w2 (1), or all (2) pending reads."},
    {"decode_split_routes", py_decode_split_routes, METH_VARARGS, "Split decode routes into hit/miss views and touch resident hit slots."},
    {"pool_select_victims", py_pool_select_victims, METH_VARARGS, "Select lowest-priority eligible victim slots in O(slots) C."},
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
