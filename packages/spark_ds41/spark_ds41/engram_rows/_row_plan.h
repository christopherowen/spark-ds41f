/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the b12x project
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Row planning for the Engram disk reader: immutable source registration and
 * allocation-free planning of 4 KiB-aligned direct reads. Leaves the slots of
 * other ranks' rows untouched: a rank owns the rows in [tp_start, tp_end) of
 * the hash columns in its mask (lookup i is column i % 24). */

#ifndef SPARK_DS41_ROW_PLAN_H
#define SPARK_DS41_ROW_PLAN_H
#include <fcntl.h>
#include <time.h>
#define PLE_BLOCK 4096u
/* The longest read: every slot of every ring has a registered buffer of this size. Hashed rows
 * are far apart: a 32K prompt chunk reads 3% of a column's pages, so four in a row are one in
 * a million. */
#define PLE_READ_MAX 16384u
#define PLE_COLUMNS 24u
#define PLE_ALL_COLUMNS ((1u << PLE_COLUMNS) - 1u)
#define PLE_PACKED_ROW_BYTES 264u
#define PLE_PACKED_ROWS_PER_PAGE 15u
#define PLE_CACHE_WAYS 4u
#define PLE_CACHE_MAX_USAGE 3u
#define PLE_DEFAULT_CACHE_ROWS 65536
#define PLE_CACHE_MAX_TOKENS 64u
#define PLE_CACHE_MAX_LOOKUPS (PLE_CACHE_MAX_TOKENS * PLE_COLUMNS)
#define PLE_NO_MISS UINT32_MAX
#define PLE_STEP_DEDUP_SLOTS 512u

typedef struct {
    int fd;
    dev_t device;
    ino_t inode;
    int64_t bytes;
} ple_file_t;

typedef struct {
    int64_t shard;
    int64_t offset;
    size_t file;
    bool scale;
    char *pinned_scales;
} ple_source_t;

typedef struct {
    size_t file;
    int64_t offset;
    unsigned length;
    uint32_t lookup;
    uint32_t miss_idx;
    uint16_t in_row;
    uint8_t scale;
} ple_fragment_t;

typedef struct {
    size_t file, begin, end;
    int64_t offset;
    unsigned length, expected;
    const char *saved_buffer;
} ple_job_t;

typedef struct {
    int64_t shard_rows, padded_rows, tp_start, tp_end;
    uint32_t columns;
    uint8_t owned_cols;
    int8_t col_to_slot[PLE_COLUMNS];
    uint8_t slot_to_col[PLE_COLUMNS];
    bool packed, has_col_map, has_staged_misses, pin_scales, is_prefetch, miss_is_prefill;
    bool has_explicit_is_prefill, explicit_is_prefill;
    int64_t col_start[PLE_COLUMNS], col_end[PLE_COLUMNS], col_delta[PLE_COLUMNS];
    size_t weight_bytes, scale_bytes, max_lookups, max_owned_lookups, capacity;
    ple_fragment_t *fragments;
    ple_job_t *jobs;
    size_t fragment_count, job_count;
    ple_file_t *files;
    ple_source_t *sources;
    size_t file_count, source_count;
    failure_t failure;
    uint64_t lookups, requested_bytes, read_bytes, read_calls;
    uint64_t unique_blocks, coalesced_reads, submit_calls;
    double execution_seconds, planning_seconds;
    int64_t (*cache_tags)[PLE_CACHE_WAYS];
    uint8_t (*cache_usage)[PLE_CACHE_WAYS];
    uint8_t *cache_clocks;
    char *cache_weights, *cache_scales;
    size_t cache_sets, cache_set_mask;
    uint64_t cache_populated;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    size_t miss_count;
    /* Rows on their way into the cache: a small step's in buffers of their own, any
     * other's in larger ones the caller lends for the read (ple_stage_misses). */
    char *small_miss_weights, *small_miss_scales;
    size_t small_miss_rows;
    char *miss_weights, *miss_scales;
    const char *miss_src_weights, *miss_src_scales;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline int ple_source_compare(const void *left, const void *right) {
    const ple_source_t *a = left, *b = right;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}

static inline void ple_plan_release(ple_plan_t *reader) {
    for (size_t i = 0; i < reader->file_count; i++) close(reader->files[i].fd);
    for (size_t i = 0; i < reader->source_count; i++) free(reader->sources[i].pinned_scales);
    free(reader->files);
    free(reader->sources);
    free(reader->fragments);
    free(reader->jobs);
    free(reader->cache_tags);
    free(reader->cache_usage);
    free(reader->cache_clocks);
    free(reader->cache_weights);
    free(reader->cache_scales);
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->small_miss_weights);
    free(reader->small_miss_scales);
}

static inline int ple_plan_init(ple_plan_t *reader, int64_t shard_rows,
        int64_t padded_rows, int64_t tp_start, int64_t tp_end, uint32_t columns,
        int64_t weight_bytes, int64_t scale_bytes, int64_t max_lookups,
        int64_t cache_rows) {
    if (shard_rows <= 0 || padded_rows <= 0 || tp_start < 0 || tp_end < tp_start ||
        !columns || (columns & ~PLE_ALL_COLUMNS) || cache_rows < 0 ||
        tp_end > padded_rows || weight_bytes <= 0 || scale_bytes < 0 || max_lookups <= 0 ||
        max_lookups > PY_SSIZE_T_MAX / 8)
        return EINVAL;
    memset(reader->slot_to_col, 0, sizeof(reader->slot_to_col));
    uint8_t owned_cols = 0;
    for (unsigned c = 0; c < PLE_COLUMNS; c++) {
        if ((columns >> c) & 1u) {
            reader->col_to_slot[c] = (int8_t)owned_cols;
            reader->slot_to_col[owned_cols] = (uint8_t)c;
            owned_cols++;
        } else {
            reader->col_to_slot[c] = -1;
        }
    }
    size_t max_tokens = ((size_t)max_lookups - 1u) / PLE_COLUMNS + 1u;
    if (max_tokens > SIZE_MAX / owned_cols) return EOVERFLOW;
    size_t max_owned = max_tokens * (size_t)owned_cols;
    if ((size_t)weight_bytes > (size_t)PY_SSIZE_T_MAX / max_owned ||
        (scale_bytes > 0 && (size_t)scale_bytes > (size_t)PY_SSIZE_T_MAX / max_owned) ||
        max_owned > (size_t)PY_SSIZE_T_MAX / 8u)
        return EINVAL;
    size_t per_row = (size_t)weight_bytes / PLE_BLOCK + 2;
    if (scale_bytes) per_row += (size_t)scale_bytes / PLE_BLOCK + 2;
    if (max_owned > SIZE_MAX / per_row ||
        max_owned * per_row > SIZE_MAX / sizeof(ple_fragment_t) ||
        max_owned * per_row > SIZE_MAX / sizeof(ple_job_t)) return EOVERFLOW;
    reader->shard_rows = shard_rows;
    reader->padded_rows = padded_rows;
    reader->tp_start = tp_start;
    reader->tp_end = tp_end;
    reader->columns = columns;
    reader->owned_cols = owned_cols;
    reader->weight_bytes = (size_t)weight_bytes;
    reader->scale_bytes = (size_t)scale_bytes;
    reader->max_lookups = (size_t)max_lookups;
    reader->max_owned_lookups = max_owned;
    reader->pin_scales = true;
    reader->capacity = max_owned * per_row;
    reader->fragments = calloc(reader->capacity, sizeof(*reader->fragments));
    reader->jobs = calloc(reader->capacity, sizeof(*reader->jobs));
    if (!reader->fragments || !reader->jobs) return ENOMEM;
    if (cache_rows > 0) {
        size_t min_sets = ((size_t)cache_rows + PLE_CACHE_WAYS - 1) / PLE_CACHE_WAYS;
        size_t sets = 1;
        while (sets < min_sets) {
            if (sets > SIZE_MAX / 2) return EOVERFLOW;
            sets <<= 1;
        }
        if (sets > SIZE_MAX / (PLE_CACHE_WAYS * 256u)) return EOVERFLOW;
        size_t total_ways = sets * PLE_CACHE_WAYS;
        size_t miss_cap = max_owned;
        size_t small = max_owned < PLE_CACHE_MAX_LOOKUPS ? max_owned : PLE_CACHE_MAX_LOOKUPS;
        reader->cache_sets = sets;
        reader->cache_set_mask = sets - 1;
        void *tags_ptr = NULL, *weights_ptr = NULL, *miss_w_ptr = NULL;
        if (posix_memalign(&tags_ptr, 64u, sets * sizeof(*reader->cache_tags)) != 0 ||
            posix_memalign(&weights_ptr, 64u, total_ways * 256u) != 0 ||
            posix_memalign(&miss_w_ptr, 64u, small * 256u) != 0) {
            free(tags_ptr);
            free(weights_ptr);
            free(miss_w_ptr);
            return ENOMEM;
        }
        reader->cache_tags = tags_ptr;
        reader->cache_weights = weights_ptr;
        reader->miss_weights = reader->small_miss_weights = miss_w_ptr;
        reader->small_miss_rows = small;
        reader->cache_clocks = calloc(sets, sizeof(*reader->cache_clocks));
        reader->cache_usage = calloc(sets, sizeof(*reader->cache_usage));
        reader->cache_scales = malloc(total_ways * 8u);
        reader->miss_lookups = malloc(miss_cap * sizeof(*reader->miss_lookups));
        reader->miss_ids = malloc(miss_cap * sizeof(*reader->miss_ids));
        reader->miss_scales = reader->small_miss_scales = malloc(small * 8u);
        if (!reader->cache_clocks || !reader->cache_usage || !reader->cache_scales ||
            !reader->miss_lookups || !reader->miss_ids || !reader->miss_scales)
            return ENOMEM;
        memset(reader->cache_tags, 0xFF, sets * sizeof(*reader->cache_tags));
        memset(reader->cache_weights, 0, total_ways * 256u);
        memset(reader->cache_scales, 0, total_ways * 8u);
    }
    return 0;
}

/* Whether a read of ``count`` rows stages those for the cache in the caller's buffers. */
static inline bool ple_stages_apart(const ple_plan_t *reader, size_t count) {
    return count > reader->small_miss_rows;
}

/* Where the next read stages its ``count`` rows for the cache: ``weights`` and ``scales``
 * are buffers of max_owned_lookups rows, used if ple_stages_apart. */
static inline void ple_stage_misses(ple_plan_t *reader, size_t count, char *weights, char *scales) {
    bool lent = ple_stages_apart(reader, count);
    reader->miss_weights = lent ? weights : reader->small_miss_weights;
    reader->miss_scales = lent ? scales : reader->small_miss_scales;
}

static inline int64_t ple_packed_span_bytes(int64_t rows) {
    if (rows <= 0) return 0;
    int64_t last = rows - 1;
    return (last / (int64_t)PLE_PACKED_ROWS_PER_PAGE) * (int64_t)PLE_BLOCK +
           (last % (int64_t)PLE_PACKED_ROWS_PER_PAGE + 1) * (int64_t)PLE_PACKED_ROW_BYTES;
}

static inline int ple_add_source_rows(ple_plan_t *reader, int64_t shard, const char *path,
        int64_t offset, bool scale, int64_t expected_rows,
        int (*register_files)(ple_plan_t *, void *), void *owner) {
    if (shard < 0 || shard > (reader->padded_rows - 1) / reader->shard_rows || offset < 0 ||
        (scale && !reader->scale_bytes)) return EINVAL;
    int64_t first = shard * reader->shard_rows;
    int64_t rows = expected_rows >= 0 ? expected_rows : (reader->padded_rows - first);
    if (expected_rows < 0 && rows > reader->shard_rows) rows = reader->shard_rows;
    int64_t span_bytes = 0;
    if (reader->packed) {
        if (rows > 0 && (rows - 1) / (int64_t)PLE_PACKED_ROWS_PER_PAGE >
                            (INT64_MAX - offset - (int64_t)PLE_BLOCK) / (int64_t)PLE_BLOCK)
            return EOVERFLOW;
        span_bytes = ple_packed_span_bytes(rows);
    } else {
        size_t row_bytes = scale ? reader->scale_bytes : reader->weight_bytes;
        if (rows > (INT64_MAX - offset) / (int64_t)row_bytes) return EOVERFLOW;
        span_bytes = rows * (int64_t)row_bytes;
    }
    if (expected_rows < 0 && (first >= reader->tp_end || first + rows <= reader->tp_start)) return 0;
    failure_t failure = {{0}};
    ple_source_t key = {.shard = shard, .scale = scale};
    if (reader->source_count && bsearch(&key, reader->sources, reader->source_count,
                                        sizeof(key), ple_source_compare)) {
        snprintf(failure.message, sizeof(failure.message), "PLE source shard/plane is already registered");
    } else {
        /* Reject FIFOs via fstat without blocking waiting for a writer. */
        int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_DIRECT);
        struct stat status;
        if (fd < 0) system_error(&failure, "open PLE source");
        else if (fstat(fd, &status) != 0) system_error(&failure, "fstat PLE source");
        else if (!S_ISREG(status.st_mode) || offset + span_bytes > status.st_size)
            snprintf(failure.message, sizeof(failure.message), "PLE source range exceeds a regular file's size");
        else {
            size_t file = 0;
            while (file < reader->file_count &&
                   (reader->files[file].device != status.st_dev || reader->files[file].inode != status.st_ino)) file++;
            ple_source_t *sources = realloc(reader->sources, (reader->source_count + 1) * sizeof(*sources));
            if (!sources) snprintf(failure.message, sizeof(failure.message), "could not allocate PLE source descriptor");
            else {
                reader->sources = sources;
                if (file == reader->file_count) {
                    ple_file_t *files = realloc(reader->files, (file + 1) * sizeof(*files));
                    if (!files) snprintf(failure.message, sizeof(failure.message), "could not allocate PLE file descriptor");
                    else {
                        reader->files = files;
                        reader->files[file] = (ple_file_t){fd, status.st_dev, status.st_ino, status.st_size};
                        reader->file_count++;
                        fd = -1;
                        int error = register_files ? register_files(reader, owner) : 0;
                        if (error < 0) {
                            snprintf(failure.message, sizeof(failure.message),
                                     "row file registration failed: %s", strerror(-error));
                        }
                    }
                } else if (reader->files[file].bytes != status.st_size) {
                    snprintf(failure.message, sizeof(failure.message), "PLE source file size changed during registration");
                }
                char *pinned_scales = NULL;
                if (!failure.message[0] && scale && !reader->packed && reader->pin_scales && span_bytes > 0) {
                    pinned_scales = malloc((size_t)span_bytes);
                    if (!pinned_scales) {
                        snprintf(failure.message, sizeof(failure.message),
                                 "could not allocate pinned PLE scale plane");
                    } else {
                        int pin_fd = open(path, O_RDONLY | O_CLOEXEC);
                        if (pin_fd < 0) {
                            system_error(&failure, "open pinned PLE scale source");
                        } else {
                            size_t done = 0;
                            while (done < (size_t)span_bytes) {
                                ssize_t n = pread(pin_fd, pinned_scales + done,
                                                  (size_t)span_bytes - done,
                                                  (off_t)(offset + (int64_t)done));
                                if (n < 0) {
                                    if (errno == EINTR) continue;
                                    system_error(&failure, "read pinned PLE scale source");
                                    break;
                                }
                                if (n == 0) {
                                    snprintf(failure.message, sizeof(failure.message),
                                             "short read while pinning PLE scale source");
                                    break;
                                }
                                done += (size_t)n;
                            }
                            (void)posix_fadvise(pin_fd, (off_t)offset, (off_t)span_bytes,
                                                POSIX_FADV_DONTNEED);
                            close(pin_fd);
                        }
                        if (failure.message[0]) {
                            free(pinned_scales);
                            pinned_scales = NULL;
                        }
                    }
                }
                if (!failure.message[0]) {
                    reader->sources[reader->source_count++] =
                        (ple_source_t){shard, offset, file, scale != 0, pinned_scales};
                    qsort(reader->sources, reader->source_count, sizeof(*sources), ple_source_compare);
                    int target_fd = reader->files[file].fd;
                    int64_t range_start = (offset / (int64_t)PLE_BLOCK) * (int64_t)PLE_BLOCK;
                    int64_t range_end = offset + span_bytes;
                    (void)posix_fadvise(target_fd, range_start, range_end - range_start, POSIX_FADV_DONTNEED);
                }
            }
        }
        if (fd >= 0) close(fd);
    }
    if (failure.message[0] && !reader->failure.message[0]) reader->failure = failure;
    return failure.message[0] ? EIO : 0;
}

static inline int ple_add_source(ple_plan_t *reader, int64_t shard, const char *path,
        int64_t offset, bool scale, int (*register_files)(ple_plan_t *, void *), void *owner) {
    if (reader->packed) return EINVAL;
    return ple_add_source_rows(reader, shard, path, offset, scale, -1, register_files, owner);
}

static inline int ple_add_packed_source(ple_plan_t *reader, int64_t shard, const char *path,
        int64_t offset, const int64_t *col_start, const int64_t *col_end, const int64_t *col_delta,
        int (*register_files)(ple_plan_t *, void *), void *owner) {
    if (reader->source_count && !reader->packed) return EINVAL;
    int64_t expected_rows = -1;
    if (col_start || col_end || col_delta) {
        if (!col_start || !col_end || !col_delta || shard != 0) return EINVAL;
        expected_rows = 0;
        for (unsigned c = 0; c < PLE_COLUMNS; c++) {
            if (!((reader->columns >> c) & 1u)) continue;
            if (col_start[c] < 0 || col_delta[c] < 0 ||
                col_end[c] < col_start[c] || col_end[c] > reader->padded_rows ||
                col_start[c] < col_delta[c])
                return EINVAL;
            int64_t phys_end = col_end[c] - col_delta[c];
            if (phys_end > expected_rows) expected_rows = phys_end;
        }
        memcpy(reader->col_start, col_start, sizeof(reader->col_start));
        memcpy(reader->col_end, col_end, sizeof(reader->col_end));
        memcpy(reader->col_delta, col_delta, sizeof(reader->col_delta));
        reader->has_col_map = true;
    }
    reader->packed = true;
    reader->weight_bytes = PLE_PACKED_ROW_BYTES;
    reader->scale_bytes = 0;
    return ple_add_source_rows(reader, shard, path, offset, false, expected_rows, register_files, owner);
}

static inline int ple_fragment_compare(const void *left, const void *right) {
    const ple_fragment_t *a = left, *b = right;
    if (a->file != b->file) return a->file < b->file ? -1 : 1;
    return a->offset < b->offset ? -1 : a->offset > b->offset;
}

/* libc qsort may allocate a merge buffer on every run. Heap-sort in place to
 * keep all batch metadata persistent, including for duplicate-heavy batches. */
static inline void ple_sift(ple_fragment_t *items, size_t root, size_t count) {
    ple_fragment_t value = items[root];
    while (root < count / 2) {
        size_t child = root * 2 + 1;
        if (child + 1 < count && ple_fragment_compare(&items[child], &items[child + 1]) < 0)
            child++;
        if (ple_fragment_compare(&value, &items[child]) >= 0) break;
        items[root] = items[child];
        root = child;
    }
    items[root] = value;
}

static inline void ple_sort(ple_plan_t *reader) {
    ple_fragment_t *items = reader->fragments;
    size_t count = reader->fragment_count;
    if (count <= 1) return;
    if (count <= 32) {
        for (size_t i = 1; i < count; i++) {
            ple_fragment_t value = items[i];
            size_t j = i;
            while (j > 0 && ple_fragment_compare(&value, &items[j - 1]) < 0) {
                items[j] = items[j - 1];
                j--;
            }
            items[j] = value;
        }
        return;
    }
    if (count < 1024) {
        for (size_t i = count / 2; i > 0; i--) ple_sift(items, i - 1, count);
        for (size_t end = count; end > 1; end--) {
            ple_fragment_t value = items[end - 1];
            items[end - 1] = items[0];
            items[0] = value;
            ple_sift(items, 0, end - 1);
        }
        return;
    }
    /* Jobs are built only after sorting. Reuse that fixed-capacity allocation
     * as radix scratch instead of allocating another prefill-sized buffer. */
    _Static_assert(sizeof(ple_job_t) >= sizeof(ple_fragment_t),
                   "job allocation must cover fragment sort scratch");
    ple_fragment_t *scratch = (ple_fragment_t *)reader->jobs;
    ple_fragment_t *source = items, *target = scratch;
    uint64_t offset_variation = 0, file_variation = 0;
    for (size_t i = 1; i < count; i++) {
        offset_variation |= (uint64_t)(items[i].offset ^ items[0].offset);
        file_variation |= (uint64_t)(items[i].file ^ items[0].file);
    }
    /* Stable LSD passes sort offset first, then the primary file key. Skip
     * constant bytes, including the file key for a single-container table. */
    for (int file = 0; file < 2; file++) {
        uint64_t variation = file ? file_variation : offset_variation;
        for (unsigned shift = 0; shift < 64; shift += 8) {
            if (((variation >> shift) & 255) == 0) continue;
            size_t positions[256] = {0};
            for (size_t i = 0; i < count; i++) {
                uint64_t key = file ? (uint64_t)source[i].file : (uint64_t)source[i].offset;
                positions[(key >> shift) & 255]++;
            }
            size_t prefix = 0;
            for (unsigned i = 0; i < 256; i++) {
                size_t size = positions[i];
                positions[i] = prefix;
                prefix += size;
            }
            for (size_t i = 0; i < count; i++) {
                uint64_t key = file ? (uint64_t)source[i].file : (uint64_t)source[i].offset;
                target[positions[(key >> shift) & 255]++] = source[i];
            }
            ple_fragment_t *swap = source;
            source = target;
            target = swap;
        }
    }
    if (source != items) memcpy(items, source, count * sizeof(*items));
}

static inline size_t ple_cache_set_index(int64_t id, size_t mask) {
    uint64_t h = (uint64_t)id * 0x9E3779B97F4A7C15ULL;
    return (size_t)((h ^ (h >> 32)) & mask);
}

static inline void ple_scatter_packed_row_part(size_t in_row, unsigned length,
        const char *src, char *dst_weight, char *dst_scale) {
    if (length == PLE_PACKED_ROW_BYTES) {
        memcpy(dst_weight, src, 256u);
        memcpy(dst_scale, src + 256u, 8u);
        return;
    }
    size_t end_in_row = in_row + length;
    if (in_row < 256u) {
        size_t w_len = (end_in_row <= 256u ? end_in_row : 256u) - in_row;
        memcpy(dst_weight + in_row, src, w_len);
    }
    if (end_in_row > 256u) {
        size_t s_start = in_row > 256u ? in_row - 256u : 0u;
        size_t s_len = (end_in_row - 256u) - s_start;
        size_t src_off = in_row < 256u ? 256u - in_row : 0u;
        memcpy(dst_scale + s_start, src + src_off, s_len);
    }
}

static inline void ple_scatter_packed_fragment(const ple_fragment_t *fragment, const char *src,
        char *dst_weights, char *dst_scales) {
    size_t lookup = fragment->lookup;
    ple_scatter_packed_row_part(fragment->in_row, fragment->length, src,
                                dst_weights + lookup * 256u, dst_scales + lookup * 8u);
}

static inline void ple_cache_insert(ple_plan_t *reader, int64_t id,
        const char *weight_src, const char *scale_src, bool is_prefill) {
    size_t set_idx = ple_cache_set_index(id, reader->cache_set_mask);
    int64_t *tags = reader->cache_tags[set_idx];
    uint8_t *usage = reader->cache_usage[set_idx];
    for (unsigned w = 0; w < PLE_CACHE_WAYS; w++) {
        if (tags[w] == id) {
            if (usage[w] < PLE_CACHE_MAX_USAGE) usage[w]++;
            return;
        }
    }
    unsigned start = reader->cache_clocks[set_idx] & (PLE_CACHE_WAYS - 1);
    for (unsigned step = 0; step < PLE_CACHE_WAYS; step++) {
        unsigned w = (start + step) & (PLE_CACHE_WAYS - 1);
        if (tags[w] < 0) {
            reader->cache_clocks[set_idx] = (uint8_t)((w + 1) & (PLE_CACHE_WAYS - 1));
            tags[w] = id;
            usage[w] = is_prefill ? 0u : 1u;
            size_t way_idx = set_idx * PLE_CACHE_WAYS + (size_t)w;
            memcpy(reader->cache_weights + way_idx * 256u, weight_src, 256u);
            memcpy(reader->cache_scales + way_idx * 8u, scale_src, 8u);
            reader->cache_populated++;
            return;
        }
    }
    for (unsigned step = 0; step < PLE_CACHE_WAYS; step++) {
        unsigned w = (start + step) & (PLE_CACHE_WAYS - 1);
        if (usage[w] == 0u) {
            reader->cache_clocks[set_idx] = (uint8_t)((w + 1) & (PLE_CACHE_WAYS - 1));
            tags[w] = id;
            usage[w] = is_prefill ? 0u : 1u;
            size_t way_idx = set_idx * PLE_CACHE_WAYS + (size_t)w;
            memcpy(reader->cache_weights + way_idx * 256u, weight_src, 256u);
            memcpy(reader->cache_scales + way_idx * 8u, scale_src, 8u);
            reader->cache_populated++;
            return;
        }
    }
    if (is_prefill) {
        for (unsigned step = 0; step < PLE_CACHE_WAYS; step++) {
            unsigned w = (start + step) & (PLE_CACHE_WAYS - 1);
            if (usage[w] == 1u) {
                reader->cache_clocks[set_idx] = (uint8_t)((w + 1) & (PLE_CACHE_WAYS - 1));
                tags[w] = id;
                usage[w] = 0u;
                size_t way_idx = set_idx * PLE_CACHE_WAYS + (size_t)w;
                memcpy(reader->cache_weights + way_idx * 256u, weight_src, 256u);
                memcpy(reader->cache_scales + way_idx * 8u, scale_src, 8u);
                reader->cache_populated++;
                return;
            }
        }
        return;
    }
    unsigned victim = start;
    for (;;) {
        if (--usage[victim] == 0u) break;
        victim = (victim + 1) & (PLE_CACHE_WAYS - 1);
    }
    reader->cache_clocks[set_idx] = (uint8_t)((victim + 1) & (PLE_CACHE_WAYS - 1));
    tags[victim] = id;
    usage[victim] = 1u;
    size_t way_idx = set_idx * PLE_CACHE_WAYS + (size_t)victim;
    memcpy(reader->cache_weights + way_idx * 256u, weight_src, 256u);
    memcpy(reader->cache_scales + way_idx * 8u, scale_src, 8u);
    reader->cache_populated++;
}

static inline void ple_stash_job(ple_plan_t *reader, size_t index) {
    ple_job_t *job = &reader->jobs[index];
    const char *buffer = job->saved_buffer;
    if (!buffer) return;
    if (!reader->packed) {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &reader->fragments[i];
            uint32_t m = fragment->miss_idx;
            if (m == PLE_NO_MISS) continue;
            char *dst = (fragment->scale
                             ? reader->miss_scales + (size_t)m * 8u
                             : reader->miss_weights + (size_t)m * 256u) +
                        fragment->in_row;
            memcpy(dst, buffer + (fragment->offset - job->offset), fragment->length);
            reader->has_staged_misses = true;
        }
    } else {
        for (size_t i = job->begin; i < job->end; i++) {
            ple_fragment_t *fragment = &reader->fragments[i];
            uint32_t m = fragment->miss_idx;
            if (m == PLE_NO_MISS) continue;
            const char *src = buffer + (fragment->offset - job->offset);
            ple_scatter_packed_row_part(fragment->in_row, fragment->length, src,
                                        reader->miss_weights + (size_t)m * 256u,
                                        reader->miss_scales + (size_t)m * 8u);
            reader->has_staged_misses = true;
        }
    }
    job->saved_buffer = NULL;
}

static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    if (w_base) {
        for (size_t k = 0; k < reader->miss_count; k++) {
            uint32_t lookup = reader->miss_lookups[k];
            int64_t id = reader->miss_ids[k];
            ple_cache_insert(reader, id,
                             w_base + (size_t)lookup * 256u,
                             s_base + (size_t)lookup * 8u,
                             is_prefill);
        }
    } else {
        for (size_t j = 0; j < reader->job_count; j++) {
            ple_stash_job(reader, j);
        }
        if (reader->has_staged_misses) {
            for (size_t k = 0; k < reader->miss_count; k++) {
                int64_t id = reader->miss_ids[k];
                if (id >= 0) {
                    ple_cache_insert(reader, id,
                                     reader->miss_weights + k * 256u,
                                     reader->miss_scales + k * 8u,
                                     is_prefill);
                }
            }
        }
    }
    reader->miss_count = 0;
    reader->has_staged_misses = false;
}

static inline bool ple_plan(ple_plan_t *reader, const char *ids, size_t count,
        bool ids_compact, char *dst_weights, char *dst_scales, bool dst_is_cached) {
    reader->fragment_count = reader->job_count = 0;
    reader->miss_count = 0;
    reader->has_staged_misses = false;
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    reader->miss_src_weights = dst_is_cached ? dst_weights : NULL;
    reader->miss_src_scales = dst_is_cached ? dst_scales : NULL;
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    if (fill_cache) memset(step_seen_id, 0xFF, sizeof(step_seen_id));
    int planes = reader->scale_bytes ? 2 : 1;
    bool fast_shard0 = reader->source_count >= (size_t)planes &&
                       reader->sources[0].shard == 0 && !reader->sources[0].scale &&
                       (planes == 1 || (reader->sources[1].shard == 0 && reader->sources[1].scale));
    size_t live_col_lookups = 0;
    unsigned col_cursor = 0;
    size_t slot_cursor = 0;
    for (size_t i = 0; i < count; i++) {
        unsigned col;
        size_t slot;
        if (ids_compact) {
            col = reader->slot_to_col[col_cursor];
            if (++col_cursor == reader->owned_cols) col_cursor = 0;
            slot = i;
        } else {
            col = col_cursor;
            if (++col_cursor == PLE_COLUMNS) col_cursor = 0;
            if (reader->col_to_slot[col] < 0) continue;
            slot = slot_cursor++;
        }
        int64_t id;
        memcpy(&id, ids + i * sizeof(id), sizeof(id));
        if (id >= 0)
            live_col_lookups++;
        /* Another rank's row (or a dead lookup): its slot is not read; the gather writes
         * zeros for it without loading the slot. */
        if (id < reader->tp_start || id >= reader->tp_end)
            continue;
        int64_t phys_id = id;
        if (reader->has_col_map) {
            if (id < reader->col_start[col] || id >= reader->col_end[col]) {
                snprintf(reader->failure.message, sizeof(reader->failure.message),
                         "Engram row %lld is outside hash column %u range [%lld, %lld)",
                         (long long)id, col, (long long)reader->col_start[col],
                         (long long)reader->col_end[col]);
                return false;
            }
            phys_id = id - reader->col_delta[col];
        }
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            size_t set_idx = ple_cache_set_index(id, reader->cache_set_mask);
            if (check_cache) {
                const int64_t *tags = reader->cache_tags[set_idx];
                int hit_way = -1;
                for (unsigned w = 0; w < PLE_CACHE_WAYS; w++) {
                    if (tags[w] == id) {
                        hit_way = (int)w;
                        break;
                    }
                }
                if (hit_way >= 0) {
                    uint8_t *usage = reader->cache_usage[set_idx];
                    if (usage[hit_way] < PLE_CACHE_MAX_USAGE) usage[hit_way]++;
                    size_t way_idx = set_idx * PLE_CACHE_WAYS + (size_t)hit_way;
                    memcpy(dst_weights + slot * 256u, reader->cache_weights + way_idx * 256u, 256u);
                    memcpy(dst_scales + slot * 8u, reader->cache_scales + way_idx * 8u, 8u);
                    reader->cache_hits++;
                    continue;
                }
            }
            reader->cache_misses++;
            if (fill_cache) {
                size_t dedup_slot = set_idx & (PLE_STEP_DEDUP_SLOTS - 1u);
                if (step_seen_id[dedup_slot] != id) {
                    step_seen_id[dedup_slot] = id;
                    size_t m = reader->miss_count++;
                    reader->miss_lookups[m] = (uint32_t)slot;
                    reader->miss_ids[m] = id;
                    if (!dst_is_cached) frag_miss = (uint32_t)m;
                }
            }
        } else if (reader->cache_sets > 0) {
            reader->cache_misses++;
        }
        bool in_shard0 = fast_shard0 && (uint64_t)phys_id < (uint64_t)reader->shard_rows;
        for (int plane = 0; plane < planes; plane++) {
            ple_source_t *source;
            int64_t rel_row;
            if (in_shard0) {
                source = &reader->sources[plane];
                rel_row = phys_id;
            } else {
                ple_source_t key = {.shard = phys_id / reader->shard_rows, .scale = plane != 0};
                source = reader->source_count ? bsearch(&key, reader->sources,
                    reader->source_count, sizeof(key), ple_source_compare) : NULL;
                if (!source) {
                    snprintf(reader->failure.message, sizeof(reader->failure.message),
                             "missing PLE %s source for shard %lld", plane ? "scale" : "weight", (long long)key.shard);
                    return false;
                }
                rel_row = phys_id % reader->shard_rows;
            }
            size_t bytes = plane ? reader->scale_bytes : reader->weight_bytes;
            if (plane && source->pinned_scales) {
                const char *scale_src = source->pinned_scales + (size_t)rel_row * bytes;
                memcpy(dst_scales + slot * bytes, scale_src, bytes);
                if (fill_cache && frag_miss != PLE_NO_MISS && !dst_is_cached) {
                    memcpy(reader->miss_scales + (size_t)frag_miss * 8u, scale_src, bytes);
                }
                continue;
            }
            uint16_t in_row = 0;
            int64_t offset = reader->packed
                ? source->offset + (rel_row / (int64_t)PLE_PACKED_ROWS_PER_PAGE) * (int64_t)PLE_BLOCK +
                      (rel_row % (int64_t)PLE_PACKED_ROWS_PER_PAGE) * (int64_t)PLE_PACKED_ROW_BYTES
                : source->offset + rel_row * (int64_t)bytes;
            reader->requested_bytes += bytes;
            while (bytes) {
                unsigned length = PLE_BLOCK - (uint64_t)offset % PLE_BLOCK;
                if (bytes < length) length = (unsigned)bytes;
                reader->fragments[reader->fragment_count++] =
                    (ple_fragment_t){source->file, offset, length, (uint32_t)slot, frag_miss, in_row, (uint8_t)(plane != 0)};
                offset += length;
                in_row = (uint16_t)(in_row + length);
                bytes -= length;
            }
        }
    }
    if (reader->is_prefetch) {
        reader->miss_is_prefill = false;
    } else if (reader->has_explicit_is_prefill) {
        reader->miss_is_prefill = reader->explicit_is_prefill;
    } else {
        size_t max_decode_owned =
            (size_t)PLE_CACHE_MAX_TOKENS * (size_t)reader->owned_cols;
        reader->miss_is_prefill = live_col_lookups > max_decode_owned;
    }
    ple_sort(reader);
    size_t cursor = 0;
    while (cursor < reader->fragment_count) {
        size_t begin = cursor;
        ple_fragment_t *fragment = &reader->fragments[cursor];
        size_t file = fragment->file;
        int64_t first = fragment->offset & ~(int64_t)(PLE_BLOCK - 1);
        int64_t last = first;
        reader->unique_blocks++;
        cursor++;
        while (cursor < reader->fragment_count) {
            fragment = &reader->fragments[cursor];
            int64_t block = fragment->offset & ~(int64_t)(PLE_BLOCK - 1);
            if (fragment->file != file || (block != last &&
                (block - last != PLE_BLOCK || block - first >= PLE_READ_MAX))) break;
            if (block != last) { reader->unique_blocks++; last = block; }
            cursor++;
        }
        unsigned aligned = (unsigned)(last - first) + PLE_BLOCK;
        int64_t available = reader->files[file].bytes - first;
        unsigned expected = available < aligned ? (unsigned)available : aligned;
        reader->jobs[reader->job_count++] = (ple_job_t){file, begin, cursor, first, aligned, expected, NULL};
        if (last != first) reader->coalesced_reads++;
    }
    return true;
}


#endif
