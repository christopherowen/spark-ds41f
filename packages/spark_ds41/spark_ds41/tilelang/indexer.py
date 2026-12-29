# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash sparse-attention indexer for SM120 / SM121: scores and top-k.

The V4.1 indexer has 32 heads of width 128. It keeps its keys in a paged
MXFP4 cache: each page holds ``page_size`` rows of 64 bytes of packed E2M1
(low nibble first), followed by ``page_size`` rows of 4 UE8M0 scales (one per
32 dims). Queries are quantized to MXFP4 the same way, and per-head weights
arrive as BF16, already multiplied by ``1/64`` and rounded.

The published score keeps distinct BF16 rounding stages. For each position
``j`` and head ``h``:

    dot   = bf16(q_h . k_j)                     # FP32 accumulation
    c_h   = bf16(max(dot, 0) * w_h)
    score = bf16(c_0 + c_1 + ... + c_31)         # FP32, increasing head order

``indexer_score_v41`` computes ``q . k`` straight from the packed operands with
SM120's MXFP4 block-scaled MMA
(``mma.sync.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::2X.ue8m0``), then
applies the rounding stages and the ordered head sum in the epilogue. It
scores either every position of a row's context, or only the positions in a
candidate list (V4.1's reindex layers).

``IndexerTopK`` selects the top ``k`` entries of each row exactly. Each
4096-entry segment caches order-preserving 16-bit keys of its BF16 scores in
shared memory, runs a two-pass 8-bit radix select and an ordered compaction
(ties at the threshold keep the lowest positions), and keeps its own top
``k``. Long rows then merge the segment winners with the same selection, so
small batches still spread over many CTAs. Positions come back in ascending
order, padded with ``-1``.
``group=8`` ranks blocks of eight positions by their maximum, always keeping
the block that holds the last visible position: V4.1's candidate-domain
selection at its candidate source layer. It returns the blocks' ids, ascending
and ``-1`` padded, and their count of visible positions. Every selected block
but the last is wholly visible and the last holds the row's last position, so
candidate ``j < count`` of such a list is position
``ids[j // 8] * 8 + j % 8``: the reindex layers read their candidates that way,
from an eighth of the bytes of a position list.

Selection is deterministic: the same scores give the same positions
regardless of thread timing or batch composition.
"""

import tilelang
import tilelang.language as T
import torch

from . import pdl, prepare
from .gemm import SF_BLOCK, _E2M1_HEADER

INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOPK = 512
CANDIDATE_BLOCKS = 2048
CANDIDATE_BLOCK = 8
# Order-preserving uint16 key of BF16 -inf: entries at or below it are never selected.
_KEY_NEG_INF = 0x007F
# BlockMax-32 exact two-stage pruning for wide prefill dense/source indexers:
# each warp emits one 32-position superblock max via hardware redux.sync.max.u32
# (coalesced in 16-tile / 64-byte chunks). Selecting the top-K superblocks
# mathematically contains 100% of the exact top-K positions (or 8-token candidate
# blocks), pruning 93-97% of the global Scores reads with zero approximation.
_BLOCKMAX_BLOCK = 32
_BLOCKMAX_CHUNK_SHIFT = 5
_BLOCKMAX_MAX_CTAS = 48
_BLOCKMAX_SMALL_MAX_ROWS = 128
_BLOCKMAX_SMALL_ROW_GROUP = 4
_BLOCKMAX_PREFILL_ROW_GROUP = 6
# A request's decode step has six rows, its next token and five drafts.
_REQUEST_ROW_GROUP, _REQUEST_BLOCKS = 6, 4 * 48
_PREFILL_CAND_MAX_CTAS = 12
_DECODE_CAND_MAX_CTAS = 256

_PURE_SCORE_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_BUFFER_INIT_CHECK: True,
}

# The words a block keeps in shared memory while it finds its request's rows, and the most rows a launch may have.
_REQUEST_SHARE_WORDS, _REQUEST_SHARE_ROWS = 276, _BLOCKMAX_SMALL_MAX_ROWS
_REQUEST_SHARE_HEADER = r"""
#ifndef DSV41_INDEXER_REQUEST_SHARE_H
#define DSV41_INDEXER_REQUEST_SHARE_H
#include <stdint.h>

// The rows and the share of their text that block `block` of `blocks` takes. The rows of one request read the same keys, so a group of rows begins where a
// request begins and holds its live rows (length above 0). A row belongs to the request of the row above it when both read the page with the end of the
// shorter text: beginnings are shared between requests, ends are not. A wrong guess costs time only: the scorer still compares the pages of the rows it groups.
// A group holds at most `group` rows, and only four or two when the texts are too short to give each block `spread` tiles of a larger group: a block's rows
// are scored one pair after the other, which short texts wait for. Every group gets one block, and the others go to the groups by their tiles times
// (rows + 2), a tile's keys costing about as much as scoring two rows.
// Returns first row | rows << 7 | share << 10 | shares << 20, or 0 without a live row. For at most 128 rows, on 128 threads.
static __device__ __forceinline__ int tl_request_share(
    const void* lengths_, const void* page_table_, const void* active_, void* shared, int rows, int table_width, int page_size, int width,
    int group, int spread, int block, int blocks) {
  const int* lengths = reinterpret_cast<const int*>(lengths_);
  const int* pages = reinterpret_cast<const int*>(page_table_);
  uint32_t* live = reinterpret_cast<uint32_t*>(shared);  // one bit a row: is it live, does a request begin there, does a group begin there
  uint32_t *request = live + 4, *starts = live + 8, *tiles = live + 12, *work = live + 16;
  int* extents = reinterpret_cast<int*>(live + 144);  // the rows' lengths, which the scorer reads from here
  uint32_t* weights = live + 272;
  const int r = threadIdx.x, word = r >> 5;
  const int limit = min(max(reinterpret_cast<const int*>(active_)[0], 0), width);
  int here = 0, above = 0;
  if (r < rows) {
    here = min(max(lengths[r], 0), limit);
    if (r > 0) above = min(max(lengths[r - 1], 0), limit);
  }
  bool begins = here > 0;
  if (here > 0 && above > 0) {
    begins = false;
    if (table_width > 0) {
      int page = min((min(here, above) - 1) / page_size, table_width - 1);
      begins = pages[(int64_t)r * table_width + page] != pages[(int64_t)(r - 1) * table_width + page];
    }
  }
  uint32_t live_bits = __ballot_sync(0xffffffffu, here > 0), request_bits = __ballot_sync(0xffffffffu, begins);
  uint32_t row_tiles = __reduce_add_sync(0xffffffffu, (uint32_t)((here + 63) >> 6));
  if ((r & 31) == 0) {
    live[word] = live_bits;
    request[word] = request_bits;
    tiles[word] = row_tiles;
  }
  extents[r] = here;
  __syncthreads();

  row_tiles = tiles[0] + tiles[1] + tiles[2] + tiles[3];
  while (group > 2 && row_tiles < (uint32_t)(group * spread * blocks)) group -= 2;
  int n = 0;
  if (here > 0) {
    // The first row of a run of live rows begins a request, so there is a bit at or above this row.
    int w = word;
    uint32_t m = request[w] & (0xffffffffu >> (31 - (r & 31)));
    while (m == 0 && w > 0) m = request[--w];
    if ((r - (w * 32 + 31 - __clz(m))) % group == 0) {
      for (n = 1; n < group && r + n < 128; ++n) {
        int q = r + n;
        if (((live[q >> 5] & ~request[q >> 5]) >> (q & 31) & 1u) == 0) break;
      }
    }
  }
  // A group's work is kept at its first row; the sums of 32 rows let a block skip to the word that holds its group.
  uint32_t weight = (uint32_t)(((here + 63) >> 6) * (n + 2)) * (n > 0);
  uint32_t start_bits = __ballot_sync(0xffffffffu, n > 0), word_weight = __reduce_add_sync(0xffffffffu, weight);
  if ((r & 31) == 0) {
    starts[word] = start_bits;
    weights[word] = word_weight;
  }
  work[r] = weight << 4 | (uint32_t)n;
  __syncthreads();

  const uint32_t total = weights[0] + weights[1] + weights[2] + weights[3];
  const int groups = __popc(starts[0]) + __popc(starts[1]) + __popc(starts[2]) + __popc(starts[3]);
  int pick = 0;
  if (groups > 0) {
    int lead = (int)__clz(total), shift = lead < 10 ? 10 - lead : 0;  // blocks are below 2^10: the products stay below 2^32
    const uint32_t all = total >> shift, spare = (uint32_t)(blocks - groups);
    // The first g groups, with `done` of the work, have g + floor(done * spare / all) blocks.
    auto beyond = [&](int g, uint32_t done) { return block >= g && (done >> shift) * spare < (uint32_t)(block - g + 1) * all; };
    auto blocks_of = [&](int g, uint32_t done) { return g + (int)((done >> shift) * spare / all); };
    int g = 0, w = 0;
    uint32_t done = 0;
    while (w < 3 && beyond(g + __popc(starts[w]), done + weights[w])) {
      g += __popc(starts[w]);
      done += weights[w++];
    }
    for (uint32_t m = starts[w]; m != 0; m &= m - 1) {
      int row = w * 32 + __ffs(m) - 1;
      uint32_t with = done + (work[row] >> 4);
      if (!beyond(g + 1, with)) {
        int begin = blocks_of(g, done);
        pick = row | (int)(work[row] & 15u) << 7 | (block - begin) << 10 | (blocks_of(g + 1, with) - begin) << 20;
        break;
      }
      done = with;
      ++g;
    }
  }
  __syncthreads();
  return pick;
}
#endif
"""

_BF16X2_EPILOGUE_HEADER = r"""
#ifndef DSV41_INDEXER_BF16X2_EPILOGUE_H
#define DSV41_INDEXER_BF16X2_EPILOGUE_H
#include <stdint.h>

// Paired BF16 relu-multiply matching bf16(max_nan(bf16(dot), 0) * w).
// PTX cvt.rn.bf16x2.f32 packs (a1 -> hi16, a0 -> lo16); max.NaN.bf16x2 preserves
// NaN dots identically to DeepSeek's relu_ reference.
static __device__ __forceinline__ uint32_t tl_relu_mul_bf16x2(
    float a0, float a1, uint32_t w2) {
  uint32_t res;
  asm(
      "{\n\t"
      ".reg .b32 bf2, mx, zero;\n\t"
      "mov.b32 zero, 0;\n\t"
      "cvt.rn.bf16x2.f32 bf2, %2, %1;\n\t"
      "max.NaN.bf16x2 mx, bf2, zero;\n\t"
      "mul.rn.bf16x2 %0, mx, %3;\n\t"
      "}\n\t"
      : "=r"(res) : "f"(a0), "f"(a1), "r"(w2));
  return res;
}

// 4-lane warp transpose of 4 paired BF16 values + exact increasing-head-order
// FP32 accumulation (identical order to scalar h = 0..31 sum).
static __device__ __forceinline__ float tl_xpose_shfl_sum(
    float s, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int t_in_q) {
  int b0 = t_in_q & 1;
  int b1 = (t_in_q >> 1) & 1;
  uint32_t a0 = b0 ? m1 : m0;
  uint32_t a1 = b0 ? m0 : m1;
  uint32_t bb0 = b0 ? m3 : m2;
  uint32_t bb1 = b0 ? m2 : m3;
  uint32_t loc = b1 ? bb0 : a0;
  uint32_t r1 = __shfl_xor_sync(0xffffffffu, b1 ? bb1 : a1, 1, 4);
  uint32_t r2 = __shfl_xor_sync(0xffffffffu, b1 ? a0 : bb0, 2, 4);
  uint32_t r3 = __shfl_xor_sync(0xffffffffu, b1 ? a1 : bb1, 3, 4);
  uint32_t x0 = b0 ? r1 : loc;
  uint32_t x1 = b0 ? loc : r1;
  uint32_t y0 = b0 ? r3 : r2;
  uint32_t y1 = b0 ? r2 : r3;
  uint32_t u0 = b1 ? y0 : x0;
  uint32_t u1 = b1 ? y1 : x1;
  uint32_t u2 = b1 ? x0 : y0;
  uint32_t u3 = b1 ? x1 : y1;
  s += __uint_as_float(u0 << 16);
  s += __uint_as_float(u0 & 0xFFFF0000u);
  s += __uint_as_float(u1 << 16);
  s += __uint_as_float(u1 & 0xFFFF0000u);
  s += __uint_as_float(u2 << 16);
  s += __uint_as_float(u2 & 0xFFFF0000u);
  s += __uint_as_float(u3 << 16);
  s += __uint_as_float(u3 & 0xFFFF0000u);
  return s;
}

// Convert FP32 score to BF16, gather across warp for coalesced store, and
// reduce per-sub-row 16-position BlockMax via hardware redux.sync.max.u32.
static __device__ __forceinline__ void tl_store_and_bmax_u16(
    float s, int src_lane, int sub_r, int lane,
    void* scores_ptr, void* bmax_a, void* bmax_b) {
  uint16_t bs;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bs) : "f"(s));
  uint32_t g = __shfl_sync(0xffffffffu, (uint32_t)bs, src_lane, 32);
  *(uint16_t*)scores_ptr = (uint16_t)g;
  uint32_t ok = (g >= 0x8000u) ? (g ^ 0xFFFFu) : (g | 0x8000u);
  uint32_t va = (sub_r == 0) ? ok : 0u;
  uint32_t vb = (sub_r != 0) ? ok : 0u;
  uint32_t mx_a, mx_b;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_a) : "r"(va));
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_b) : "r"(vb));
  if (lane == 0) {
    *(uint16_t*)bmax_a = (uint16_t)mx_a;
    *(uint16_t*)bmax_b = (uint16_t)mx_b;
  }
}

static __device__ __forceinline__ void tl_store_cs_and_bmax_u16(
    float s, int src_lane, int sub_r, int lane,
    void* scores_ptr, void* bmax_a, void* bmax_b) {
  uint16_t bs;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bs) : "f"(s));
  uint32_t g = __shfl_sync(0xffffffffu, (uint32_t)bs, src_lane, 32);
  asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(scores_ptr), "h"((uint16_t)g));
  uint32_t ok = (g >= 0x8000u) ? (g ^ 0xFFFFu) : (g | 0x8000u);
  uint32_t va = (sub_r == 0) ? ok : 0u;
  uint32_t vb = (sub_r != 0) ? ok : 0u;
  uint32_t mx_a, mx_b;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_a) : "r"(va));
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_b) : "r"(vb));
  if (lane == 0) {
    *(uint16_t*)bmax_a = (uint16_t)mx_a;
    *(uint16_t*)bmax_b = (uint16_t)mx_b;
  }
}

static __device__ __forceinline__ void tl_store_and_bmax_u16_masked(
    float s, int src_lane, int sub_r, int lane, int store_ok,
    void* scores_ptr, void* bmax_a, void* bmax_b) {
  uint16_t bs;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bs) : "f"(s));
  uint32_t g = __shfl_sync(0xffffffffu, (uint32_t)bs, src_lane, 32);
  if (store_ok) {
    *(uint16_t*)scores_ptr = (uint16_t)g;
  }
  uint32_t ok = (g >= 0x8000u) ? (g ^ 0xFFFFu) : (g | 0x8000u);
  uint32_t va = (sub_r == 0) ? ok : 0u;
  uint32_t vb = (sub_r != 0) ? ok : 0u;
  uint32_t mx_a, mx_b;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_a) : "r"(va));
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_b) : "r"(vb));
  if (lane == 0) {
    *(uint16_t*)bmax_a = (uint16_t)mx_a;
    *(uint16_t*)bmax_b = (uint16_t)mx_b;
  }
}

static __device__ __forceinline__ void tl_store_cs_and_bmax_u16_masked(
    float s, int src_lane, int sub_r, int lane, int store_ok,
    void* scores_ptr, void* bmax_a, void* bmax_b) {
  uint16_t bs;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bs) : "f"(s));
  uint32_t g = __shfl_sync(0xffffffffu, (uint32_t)bs, src_lane, 32);
  if (store_ok) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(scores_ptr), "h"((uint16_t)g));
  }
  uint32_t ok = (g >= 0x8000u) ? (g ^ 0xFFFFu) : (g | 0x8000u);
  uint32_t va = (sub_r == 0) ? ok : 0u;
  uint32_t vb = (sub_r != 0) ? ok : 0u;
  uint32_t mx_a, mx_b;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_a) : "r"(va));
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx_b) : "r"(vb));
  if (lane == 0) {
    *(uint16_t*)bmax_a = (uint16_t)mx_a;
    *(uint16_t*)bmax_b = (uint16_t)mx_b;
  }
}
#endif
"""


def _score_layout_64x64():
    return T.Fragment(
        [64, 64],
        forward_thread_fn=lambda i, j: (i // 16) * 32 + (i % 8) * 4 + (j % 8) // 2,
        forward_index_fn=lambda i, j: (j // 8) * 4 + ((i % 16) // 8) * 2 + (j % 2),
    )


def _score_layout_32x32_t32():
    return T.Fragment(
        [32, 32],
        forward_thread_fn=lambda i, j: (i % 8) * 4 + (j % 8) // 2,
        forward_index_fn=lambda i, j: (i // 16) * 16
        + (j // 8) * 4
        + ((i % 16) // 8) * 2
        + (j % 2),
    )


def page_bytes(page_size: int) -> int:
    """Index-cache page bytes: ``[page_size, 64]`` data, ``[page_size, 4]`` UE8M0."""
    return page_size * (INDEX_DIM // 2 + INDEX_DIM // SF_BLOCK)


def _make(kernel_call):
    """The kernel of a ``prepare.call`` (a cache hit once it is prepared)."""
    function, args, kwargs = kernel_call
    return function(*args, **kwargs)


_DECODE_SCORE_MAX_ROWS = 96
_BLOCKMAX_MIN_ROWS = _DECODE_SCORE_MAX_ROWS + 1  # keep short-context <=96 decode on R=3/4
_BLOCKMAX_DECODE_MIN_ROWS = 6
_BLOCKMAX_DECODE_MIN_CELLS = 4_194_304  # >=4M cells (e.g. M>=16@262K, M>=8@524K, M>=6@1M)
_DECODE_SCORE_ROW_GROUP = 3
_DECODE_SCORE_ROW_GROUP_ALT = 4
_PREFILL_SCORE_ROW_GROUP = 4


def _decode_score_max_ctas(width: int) -> int:
    # Wave-aligned 1-wave CTA cap for SM121 (48 SMs x 3 CTAs/SM = 144 CTAs/wave);
    # avoids second-wave tail overhead on wide (e.g. 1M) plans at decode contexts.
    del width
    return 144


def _score_call(width, page_size, candidates):
    if candidates:
        return prepare.call(
            indexer_score_v41,
            width,
            page_size,
            True,
            max_ctas=_PREFILL_CAND_MAX_CTAS,
        )
    return prepare.call(
        indexer_score_v41,
        width,
        page_size,
        False,
        row_group=_PREFILL_SCORE_ROW_GROUP,
    )


def _score_decode_call(
    width,
    page_size,
    candidates=False,
    *,
    row_group: int = _DECODE_SCORE_ROW_GROUP,
):
    if candidates:
        return prepare.call(
            indexer_score_v41,
            width,
            page_size,
            True,
            max_ctas=_DECODE_CAND_MAX_CTAS,
        )
    return prepare.call(
        indexer_score_v41,
        width,
        page_size,
        False,
        max_ctas=_decode_score_max_ctas(width),
        row_group=row_group,
    )


def _blockmax_score_call(
    width,
    page_size,
    candidate_blocks,
    *,
    row_group: int = _BLOCKMAX_PREFILL_ROW_GROUP,
    request_blocks: int = 0,
):
    return prepare.call(
        indexer_score_blockmax_v41,
        width,
        page_size,
        candidate_blocks,
        row_group=row_group,
        request_blocks=request_blocks,
    )


def _request_score_call(width, page_size, candidate_blocks):
    """The scorer of a decode step's rows, and of any launch up to 128: a group of
    rows begins with each request, and four blocks an SM share the work."""
    return _blockmax_score_call(
        width,
        page_size,
        candidate_blocks,
        row_group=_REQUEST_ROW_GROUP,
        request_blocks=_REQUEST_BLOCKS,
    )


def quantize_call(
    page_size=None,
    *,
    rope_heads: int = 0,
    rope_dim: int = 0,
    ratio: int = 1,
):
    """The MXFP4 quantizer ``quantize_mxfp4`` launches, or with ``page_size`` the
    index-key writer ``write_index_keys`` launches, as a ``prepare.call``."""
    kwargs = {}
    if rope_heads > 0:
        kwargs = dict(rope_heads=rope_heads, rope_dim=rope_dim, ratio=ratio)
    if page_size is None:
        return prepare.call(mxfp4_quantize_v41, **kwargs)
    return prepare.call(mxfp4_quantize_v41, True, page_size, **kwargs)


def norm_quantize_call(
    eps: float,
    page_size: int,
    ratio: int = 1,
    slot_dtype: torch.dtype = torch.int64,
    *,
    shards: int = 1,
):
    """The fused ``k_norm + rope + write_index_keys`` kernel ``norm_rope_write_index_keys``
    launches, as a ``prepare.call``."""
    kwargs = {"shards": shards} if shards > 1 else {}
    return prepare.call(
        mxfp4_norm_rope_quantize_v41,
        eps,
        page_size,
        ratio,
        str(slot_dtype).removeprefix("torch."),
        **kwargs,
    )


def _row_extent(Lengths, Active, row, width, extent_div: int = 1):
    """Positions a row selects from: ``min(Lengths, Active, width)``, at least zero.

    Candidate rows have no ``Active`` cap: their length counts candidates.
    When ``extent_div > 1``, ``width`` is counted in superblocks of
    ``extent_div`` positions and the clamped position extent is divided upward.
    """
    raw_cap = width * extent_div if extent_div > 1 else width
    extent = T.max(Lengths[row], 0)
    if Active is not None:
        extent = T.min(extent, T.max(Active[0], 0))
    extent = T.min(extent, raw_cap)
    return T.ceildiv(extent, extent_div) if extent_div > 1 else extent


def _candidate_block(Candidates, row, j):
    """Candidate ``j``'s block id (``-1``: masked). Candidate rows score whole tiles of
    a width that is a multiple of the tile, so ``j`` never passes the list."""
    return Candidates[row, j // CANDIDATE_BLOCK]


def _candidate_position(Candidates, row, j, count=None):
    """Candidate ``j``'s position, always one the row has written. A masked block reads
    block 0, whole in any row of more than one block. With ``count`` (the tile holding
    the row's count), past it the last block's ids point past the row's end, so the
    offset is 0: the first position of the last kept block, which holds the row's last
    position, or position 0 past the kept blocks; without it ``j`` is below the count.
    As a multiple of the block plus an offset below it, the page arithmetic on it folds
    to the block id's."""
    block = T.max(_candidate_block(Candidates, row, j), 0)
    offset = j % CANDIDATE_BLOCK
    if count is not None:
        offset = T.Select(j < count, offset, 0)
    return block * CANDIDATE_BLOCK + offset


_SCORE_LOAD_HEADER = r"""
#include <tl_templates/cuda/instruction/mma_block_scale.h>
__device__ __forceinline__ void __tl_load_k_shared_dense(
    const void* __restrict__ KPool,
    const uint* __restrict__ KScale,
    const int* __restrict__ PageTable,
    void* __restrict__ K_shared,
    void* __restrict__ SFK_shared,
    int row,
    int p0,
    int extent,
    int page_size,
    int table_width,
    int pool_pages,
    int pool_stride,
    int scale_stride,
    int scale_word0
) {
    int tx = threadIdx.x;
    int logical_page = min(p0 / page_size, table_width - 1);
    int raw_page = (table_width >= 1) ? PageTable[(int64_t)row * table_width + logical_page] : 0;
    int page = min(max(raw_page, 0), pool_pages - 1);
    int64_t page_byte_base = ((int64_t)page * pool_stride) >> 1;
    uint4* k_smem = reinterpret_cast<uint4*>(K_shared);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int p = half * 32 + (tx >> 2);
        int c = tx & 3;
        int pos = p0 + p;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (pos < extent && page >= 0 && page < pool_pages) {
            const uint4* gptr = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(KPool) + page_byte_base + ((pos % page_size) * 64) + c * 16
            );
            val = *gptr;
        }
        int smem_idx = p * 4 + (c ^ ((p >> 1) & 3));
        k_smem[smem_idx] = val;
    }
    if (tx < 64) {
        int pos = p0 + tx;
        uint sval = 0;
        if (pos < extent && page >= 0 && page < pool_pages) {
            sval = KScale[(int64_t)page * scale_stride + scale_word0 + (pos % page_size)];
        }
        reinterpret_cast<uint*>(SFK_shared)[tx] = sval;
    }
    __syncthreads();
}

__device__ __forceinline__ void __tl_load_k_shared_candidates(
    const void* __restrict__ KPool,
    const uint* __restrict__ KScale,
    const int* __restrict__ PageTable,
    const int* __restrict__ Candidates,
    void* __restrict__ K_shared,
    void* __restrict__ SFK_shared,
    int row,
    int p0,
    int extent,
    int blocks,
    int page_size,
    int table_width,
    int pool_pages,
    int pool_stride,
    int scale_stride,
    int scale_word0
) {
    int tx = threadIdx.x;
    bool whole = (p0 + 64 <= extent);
    uint4* k_smem = reinterpret_cast<uint4*>(K_shared);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int p = half * 32 + (tx >> 2);
        int c = tx & 3;
        int j = p0 + p;
        int blk = max(Candidates[(int64_t)row * blocks + (j >> 3)], 0);
        int offset = (!whole && j >= extent) ? 0 : (j & 7);
        int pos = (blk << 3) + offset;
        int logical_page = min(pos / page_size, table_width - 1);
        int raw_page = (table_width >= 1) ? PageTable[(int64_t)row * table_width + logical_page] : 0;
        int page = min(max(raw_page, 0), pool_pages - 1);
        uint4 val = make_uint4(0, 0, 0, 0);
        if (page >= 0 && page < pool_pages) {
            int64_t page_byte_base = ((int64_t)page * pool_stride) >> 1;
            const uint4* gptr = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(KPool) + page_byte_base + ((pos % page_size) * 64) + c * 16
            );
            val = *gptr;
        }
        int smem_idx = p * 4 + (c ^ ((p >> 1) & 3));
        k_smem[smem_idx] = val;
    }
    if (tx < 64) {
        int j = p0 + tx;
        int blk = max(Candidates[(int64_t)row * blocks + (j >> 3)], 0);
        int offset = (!whole && j >= extent) ? 0 : (j & 7);
        int pos = (blk << 3) + offset;
        int logical_page = min(pos / page_size, table_width - 1);
        int raw_page = (table_width >= 1) ? PageTable[(int64_t)row * table_width + logical_page] : 0;
        int page = min(max(raw_page, 0), pool_pages - 1);
        uint sval = 0;
        if (page >= 0 && page < pool_pages) {
            sval = KScale[(int64_t)page * scale_stride + scale_word0 + (pos % page_size)];
        }
        reinterpret_cast<uint*>(SFK_shared)[tx] = sval;
    }
    __syncthreads();
}

__device__ __forceinline__ void __tl_reduce_store_scores_candidates(
    const float* __restrict__ contrib,
    const int* __restrict__ Candidates,
    bfloat16_t* __restrict__ Scores,
    int row,
    int p0,
    int extent,
    int width,
    int blocks
) {
    int tx = threadIdx.x;
    __syncthreads();
    if (tx < 64) {
        int j = p0 + tx;
        if (j < extent && j < width) {
            int blk = Candidates[(int64_t)row * blocks + (j >> 3)];
            if (blk >= 0) {
                asm volatile("" ::: "memory");
                float s = 0.0f;
                const float* c_row = contrib + tx * 32;
                #pragma unroll
                for (int h = 0; h < 32; ++h) {
                    s += c_row[h];
                }
                Scores[(int64_t)row * width + j] = (bfloat16_t)s;
            } else {
                Scores[(int64_t)row * width + j] = (std::numeric_limits<bfloat16_t>::infinity() * bfloat16_t(-1.0f));
            }
        }
    }
}
// The dense loader's global reads into registers, for the next tile while this one computes, and
// their store into shared memory: together exactly __tl_load_k_shared_dense.
__device__ __forceinline__ void __tl_fetch_k_dense(
    const void* __restrict__ KPool,
    const uint* __restrict__ KScale,
    const int* __restrict__ PageTable,
    int row, int p0, int extent, int page_size, int table_width, int pool_pages,
    int pool_stride, int scale_stride, int scale_word0,
    uint4 (&v)[2], uint& s
) {
    int tx = threadIdx.x;
    int logical_page = min(p0 / page_size, table_width - 1);
    int raw_page = (table_width >= 1) ? PageTable[(int64_t)row * table_width + logical_page] : 0;
    int page = min(max(raw_page, 0), pool_pages - 1);
    int64_t page_byte_base = ((int64_t)page * pool_stride) >> 1;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int p = half * 32 + (tx >> 2);
        int c = tx & 3;
        int pos = p0 + p;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (pos < extent && page >= 0 && page < pool_pages) {
            val = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(KPool) + page_byte_base + ((pos % page_size) * 64) + c * 16
            );
        }
        v[half] = val;
    }
    s = 0;
    if (tx < 64) {
        int pos = p0 + tx;
        if (pos < extent && page >= 0 && page < pool_pages) {
            s = KScale[(int64_t)page * scale_stride + scale_word0 + (pos % page_size)];
        }
    }
}

__device__ __forceinline__ void __tl_store_k_shared(
    void* __restrict__ K_shared, void* __restrict__ SFK_shared, const uint4 (&v)[2], uint s
) {
    int tx = threadIdx.x;
    uint4* k_smem = reinterpret_cast<uint4*>(K_shared);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int p = half * 32 + (tx >> 2);
        int c = tx & 3;
        k_smem[p * 4 + (c ^ ((p >> 1) & 3))] = v[half];
    }
    if (tx < 64) {
        reinterpret_cast<uint*>(SFK_shared)[tx] = s;
    }
    __syncthreads();
}

template <int R>
__device__ __forceinline__ void __tl_score_rows_dense_fast(
    const fp4_e2_t* Q,
    const uint* QScale,
    const bfloat16_t* __restrict__ Weights,
    const void* __restrict__ KPool,
    const uint* __restrict__ KScale,
    const int* __restrict__ PageTable,
    const int* __restrict__ Lengths,
    const int* __restrict__ Active,
    bfloat16_t* __restrict__ Scores,
    void* __restrict__ K_shared,
    void* __restrict__ SFK_shared,
    void* __restrict__ Q_shared,
    float* __restrict__ contrib,
    int row0,
    int cta,
    int ctas,
    int rows,
    int width,
    int page_size,
    int table_width,
    int pool_pages,
    int pool_stride,
    int scale_stride,
    int scale_word0
) {
    int tx = threadIdx.x;
    int act = max(Active[0], 0);
    int exts[R];
    int max_ext = 0;
    int min_ext = width;
    int row_ref = row0;
    // A decode launch pads each request's rows; the padding has length 0. Those rows are skipped, and
    // only the live ones decide whether the group can share its keys: row_ref is the first of them.
    #pragma unroll
    for (int r = R - 1; r >= 0; --r) {
        int row = row0 + r;
        int e = (row < rows) ? min(min(max(Lengths[row], 0), act), width) : 0;
        exts[r] = e;
        max_ext = max(max_ext, e);
        if (e > 0) {
            min_ext = min(min_ext, e);
            row_ref = row;
        }
    }
    if (cta * 64 >= max_ext) return;

    fp4_e2_2_t B_reg[R][2][16];
    uint32_t sfq_reg[R][2];
    __nv_bfloat162 w2_reg[R][2];

    int smem_q_off = (((tx >> 2) * 64) + ((((((tx & 31) >> 4) + ((tx & 3) >> 1)) & 1) * 32)) + ((((((tx & 15) >> 3) + (tx & 1)) & 1) * 16)));
    int ld_q_base = (((tx >> 6) * 1024) + (((tx & 31) >> 4) * 512) + ((tx & 7) * 64) + ((((((tx & 15) >> 3) + ((tx & 3) >> 1)) & 1) * 16)));
    int sfq_idx0 = ((tx >> 6) * 16) + ((tx & 31) >> 2);

    // The kernel launched just before writes Q and QScale, so neither is marked __restrict__: that would allow
    // reading them before this kernel's wait. The reads of every row go out here, before the first barrier, and overlap.
    uint4 q_words[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        sfq_reg[r][0] = 0;
        sfq_reg[r][1] = 0;
        w2_reg[r][0] = __float2bfloat162_rn(0.0f);
        w2_reg[r][1] = __float2bfloat162_rn(0.0f);
        if (exts[r] == 0) continue;
        q_words[r] = *(const uint4*)(Q + (int64_t)row * 2048 + tx * 16);
        const uint* qsc = QScale + (int64_t)row * 32;
        sfq_reg[r][0] = qsc[sfq_idx0];
        sfq_reg[r][1] = qsc[sfq_idx0 + 8];
        const bfloat16_t* wptr = Weights + (int64_t)row * 32;
        #pragma unroll
        for (int w_i = 0; w_i < 2; ++w_i) {
            int h0 = ((tx >> 6) * 16) + (w_i * 8) + ((tx & 3) * 2);
            w2_reg[r][w_i] = *reinterpret_cast<const __nv_bfloat162*>(wptr + h0);
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (exts[r] == 0) continue;
        *(uint4*)(((fp4_e2_t*)Q_shared) + smem_q_off) = q_words[r];
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int ld_q_off = ld_q_base + (((((tx & 7) >> 2) + ki) & 1) * 32);
            tl::ptx_ldmatrix_x4(&(((fp4_e2_t*)Q_shared)[ld_q_off]), &(B_reg[r][ki][0]));
        }
        __syncthreads();
    }

    int num_iters = ((max(((max_ext + 63) >> 6) - cta, 0)) + ctas - 1) / ctas;
    int sfk_base = (((tx & 63) >> 5) * 32) + ((tx & 1) * 8) + ((tx & 31) >> 2);

    uint4 pre_v[2];
    uint pre_s = 0;
    int pre_p0 = -1;
    for (int i = 0; i < num_iters; ++i) {
        int p0 = (cta + i * ctas) * 64;
        int lpage = min(p0 / page_size, table_width - 1);
        bool same_k = (R > 1) && ((p0 % page_size) + 64 <= page_size) && (p0 + 64 <= min_ext);
        if (same_k && table_width >= 1) {
            int p_ref = PageTable[(int64_t)row_ref * table_width + lpage];
            #pragma unroll
            for (int r = 1; r < R; ++r) {
                if (exts[r] > 0 && PageTable[(int64_t)(row0 + r) * table_width + lpage] != p_ref) {
                    same_k = false;
                }
            }
        }

        fp4_e2_2_t A_reg[2][32];
        uint32_t sfk_reg[2];

        if (same_k && (R > 1)) {
            if (pre_p0 == p0) {
                __tl_store_k_shared(K_shared, SFK_shared, pre_v, pre_s);
            } else {
                __tl_load_k_shared_dense(
                    KPool, KScale, PageTable, K_shared, SFK_shared,
                    row_ref, p0, max_ext, page_size, table_width,
                    pool_pages, pool_stride, scale_stride, scale_word0
                );
            }
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                #pragma unroll
                for (int i_2 = 0; i_2 < 2; ++i_2) {
                    int ld_k_off = (((tx & 63) >> 5) * 2048) + (i_2 * 1024) + ((tx & 15) * 64) + (((((tx & 7) >> 2) + ki) & 1) * 32) + (((((tx & 31) >> 4) + ((tx & 3) >> 1)) & 1) * 16);
                    tl::ptx_ldmatrix_x4(&(((fp4_e2_t*)K_shared)[ld_k_off]), &(A_reg[ki][i_2 * 16]));
                }
            }
            sfk_reg[0] = ((const uint*)SFK_shared)[sfk_base];
            sfk_reg[1] = ((const uint*)SFK_shared)[sfk_base + 16];
            // The next tile's reads go out now and land while this tile computes. A fast-path tile
            // reads row_ref's pages, which every live row of the group shares; any other path ignores them.
            pre_p0 = -1;
            if (i + 1 < num_iters) {
                int p0n = (cta + (i + 1) * ctas) * 64;
                __tl_fetch_k_dense(
                    KPool, KScale, PageTable, row_ref, p0n, max_ext, page_size, table_width,
                    pool_pages, pool_stride, scale_stride, scale_word0, pre_v, pre_s
                );
                pre_p0 = p0n;
            }

            #pragma unroll
            for (int rp = 0; rp < (R & ~1); rp += 2) {
                if ((exts[rp] | exts[rp + 1]) == 0) continue;
                if (rp > 0) __syncthreads();
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int r = rp + sub;
                    if (exts[r] == 0) continue;
                    float acc[16];
                    #pragma unroll
                    for (int z = 0; z < 16; ++z) acc[z] = 0.0f;

                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        #pragma unroll
                        for (int i_3 = 0; i_3 < 2; ++i_3) {
                            tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                                acc + (i_3 * 8),
                                reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                                reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 0),
                                acc + (i_3 * 8),
                                sfk_reg[i_3],
                                sfq_reg[r][0],
                                static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                            );
                            tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                                acc + (i_3 * 8 + 4),
                                reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                                reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 8),
                                acc + (i_3 * 8 + 4),
                                sfk_reg[i_3],
                                sfq_reg[r][1],
                                static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                            );
                        }
                    }

                    #pragma unroll
                    for (int i_4 = 0; i_4 < 8; ++i_4) {
                        float2 v_ = *(float2*)(acc + (i_4 * 2));
                        // bf16(relu(bf16(dot)) * w), a NaN dot kept as DeepSeek's relu_ keeps it: the product of two bf16 values is exact, so one
                        // bf16x2 multiply rounds it as the float path's rounding of the float product does.
                        __nv_bfloat162 __m = __hmax2_nan(__float22bfloat162_rn(v_), __float2bfloat162_rn(0.0f));
                        uint1 __2;
                        (reinterpret_cast<__nv_bfloat162*>(&__2))[0] = __hmul2(__m, w2_reg[r][(i_4 & 3) >> 1]);
                        int p_row = (((tx & 63) >> 5) * 32) + ((i_4 >> 2) * 16) + ((i_4 & 1) * 8) + ((tx & 31) >> 2);
                        int h_col = ((tx >> 6) * 16) + (((i_4 & 3) >> 1) * 8) + ((tx & 3) * 2);
                        int swz_col = h_col ^ (((p_row >> 3) & 3) << 1);
                        bfloat16_t* contrib_bf16 = reinterpret_cast<bfloat16_t*>(contrib);
                        *(uint1*)(contrib_bf16 + ((sub * 64 + p_row) * 40 + swz_col)) = __2;
                    }
                }
                __syncthreads();
                int sub = tx >> 6;
                int p = tx & 63;
                int r = rp + sub;
                int row = row0 + r;
                int ext = (sub == 0) ? exts[rp] : exts[rp + 1];
                int j = p0 + p;
                if (j < ext && j < width) {
                    asm volatile("" ::: "memory");
                    float s = 0.0f;
                    const bfloat16_t* c_row = reinterpret_cast<const bfloat16_t*>(contrib) + (sub * 64 + p) * 40;
                    // Heads 2k and 2k + 1 stay adjacent under the even swizzle: one 32-bit load
                    // each, added in head order.
                    const uint32_t* c_pair = reinterpret_cast<const uint32_t*>(c_row);
                    int pmask = (p >> 3) & 3;
                    #pragma unroll
                    for (int h2 = 0; h2 < 16; ++h2) {
                        uint32_t two = c_pair[h2 ^ pmask];
                        float2 f = tl::__tl_cvt_bf16x2_to_f32x2(*reinterpret_cast<__nv_bfloat162*>(&two));
                        s += f.x;
                        s += f.y;
                    }
                    Scores[(int64_t)row * width + j] = (bfloat16_t)s;
                }
            }
            if constexpr ((R & 1) != 0) {
                constexpr int r = R - 1;
                if (exts[r] == 0) continue;
                __syncthreads();
                float acc[16];
                #pragma unroll
                for (int z = 0; z < 16; ++z) acc[z] = 0.0f;

                #pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    #pragma unroll
                    for (int i_3 = 0; i_3 < 2; ++i_3) {
                        tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                            acc + (i_3 * 8),
                            reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                            reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 0),
                            acc + (i_3 * 8),
                            sfk_reg[i_3],
                            sfq_reg[r][0],
                            static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                        );
                        tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                            acc + (i_3 * 8 + 4),
                            reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                            reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 8),
                            acc + (i_3 * 8 + 4),
                            sfk_reg[i_3],
                            sfq_reg[r][1],
                            static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                        );
                    }
                }
                #pragma unroll
                for (int i_4 = 0; i_4 < 8; ++i_4) {
                    float2 v_ = *(float2*)(acc + (i_4 * 2));
                    __nv_bfloat162 __m = __hmax2_nan(__float22bfloat162_rn(v_), __float2bfloat162_rn(0.0f));
                    uint1 __2;
                    (reinterpret_cast<__nv_bfloat162*>(&__2))[0] = __hmul2(__m, w2_reg[r][(i_4 & 3) >> 1]);
                    int p_row = (((tx & 63) >> 5) * 32) + ((i_4 >> 2) * 16) + ((i_4 & 1) * 8) + ((tx & 31) >> 2);
                    int h_col = ((tx >> 6) * 16) + (((i_4 & 3) >> 1) * 8) + ((tx & 3) * 2);
                    int swz_col = h_col ^ (((p_row >> 3) & 3) << 1);
                    bfloat16_t* contrib_bf16 = reinterpret_cast<bfloat16_t*>(contrib);
                    *(uint1*)(contrib_bf16 + (p_row * 40 + swz_col)) = __2;
                }
                __syncthreads();
                if (tx < 64) {
                    int j = p0 + tx;
                    if (j < width) {
                        asm volatile("" ::: "memory");
                        float s = 0.0f;
                        const bfloat16_t* c_row = reinterpret_cast<const bfloat16_t*>(contrib) + tx * 40;
                        const uint32_t* c_pair = reinterpret_cast<const uint32_t*>(c_row);
                        int pmask = (tx >> 3) & 3;
                        #pragma unroll
                        for (int h2 = 0; h2 < 16; ++h2) {
                            uint32_t two = c_pair[h2 ^ pmask];
                            float2 f = tl::__tl_cvt_bf16x2_to_f32x2(*reinterpret_cast<__nv_bfloat162*>(&two));
                            s += f.x;
                            s += f.y;
                        }
                        Scores[(int64_t)(row0 + r) * width + j] = (bfloat16_t)s;
                    }
                }
            }
            continue;
        }

        int loaded_page = -2;
        bool full_tile_ok = ((p0 % page_size) + 64 <= page_size);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            int ext = exts[r];
            if (p0 < ext) {
                bool is_full = full_tile_ok && (p0 + 64 <= ext);
                int cur_p = (table_width >= 1) ? PageTable[(int64_t)row * table_width + lpage] : 0;
                if (!is_full || cur_p != loaded_page) {
                    __syncthreads();
                    __tl_load_k_shared_dense(
                        KPool, KScale, PageTable, K_shared, SFK_shared,
                        row, p0, ext, page_size, table_width,
                        pool_pages, pool_stride, scale_stride, scale_word0
                    );
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        #pragma unroll
                        for (int i_2 = 0; i_2 < 2; ++i_2) {
                            int ld_k_off = (((tx & 63) >> 5) * 2048) + (i_2 * 1024) + ((tx & 15) * 64) + (((((tx & 7) >> 2) + ki) & 1) * 32) + (((((tx & 31) >> 4) + ((tx & 3) >> 1)) & 1) * 16);
                            tl::ptx_ldmatrix_x4(&(((fp4_e2_t*)K_shared)[ld_k_off]), &(A_reg[ki][i_2 * 16]));
                        }
                    }
                    sfk_reg[0] = ((const uint*)SFK_shared)[sfk_base];
                    sfk_reg[1] = ((const uint*)SFK_shared)[sfk_base + 16];
                    loaded_page = is_full ? cur_p : -2;
                }

                float acc[16];
                #pragma unroll
                for (int z = 0; z < 16; ++z) acc[z] = 0.0f;

                #pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    #pragma unroll
                    for (int i_3 = 0; i_3 < 2; ++i_3) {
                        tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                            acc + (i_3 * 8),
                            reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                            reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 0),
                            acc + (i_3 * 8),
                            sfk_reg[i_3],
                            sfq_reg[r][0],
                            static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                        );
                        tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                            acc + (i_3 * 8 + 4),
                            reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                            reinterpret_cast<const uint32_t*>(B_reg[r][ki] + 8),
                            acc + (i_3 * 8 + 4),
                            sfk_reg[i_3],
                            sfq_reg[r][1],
                            static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                        );
                    }
                }

                if (r > 0) __syncthreads();
                #pragma unroll
                for (int i_4 = 0; i_4 < 8; ++i_4) {
                    float2 v_ = *(float2*)(acc + (i_4 * 2));
                    // bf16(relu(bf16(dot)) * w), a NaN dot kept as DeepSeek's relu_ keeps it: the product of two bf16 values is exact, so one
                    // bf16x2 multiply rounds it as the float path's rounding of the float product does.
                    __nv_bfloat162 __m = __hmax2_nan(__float22bfloat162_rn(v_), __float2bfloat162_rn(0.0f));
                    uint1 __2;
                    (reinterpret_cast<__nv_bfloat162*>(&__2))[0] = __hmul2(__m, w2_reg[r][(i_4 & 3) >> 1]);
                    int p_row = (((tx & 63) >> 5) * 32) + ((i_4 >> 2) * 16) + ((i_4 & 1) * 8) + ((tx & 31) >> 2);
                    int h_col = ((tx >> 6) * 16) + (((i_4 & 3) >> 1) * 8) + ((tx & 3) * 2);
                    int swz_col = h_col ^ (((p_row >> 3) & 3) << 1);
                    bfloat16_t* contrib_bf16 = reinterpret_cast<bfloat16_t*>(contrib);
                    *(uint1*)(contrib_bf16 + (p_row * 40 + swz_col)) = __2;
                }
                __syncthreads();
                if (tx < 64) {
                    int j = p0 + tx;
                    if (j < ext && j < width) {
                        asm volatile("" ::: "memory");
                        float s = 0.0f;
                        const bfloat16_t* c_row = reinterpret_cast<const bfloat16_t*>(contrib) + tx * 40;
                        const uint32_t* c_pair = reinterpret_cast<const uint32_t*>(c_row);
                        int pmask = (tx >> 3) & 3;
                        #pragma unroll
                        for (int h2 = 0; h2 < 16; ++h2) {
                            uint32_t two = c_pair[h2 ^ pmask];
                            float2 f = tl::__tl_cvt_bf16x2_to_f32x2(*reinterpret_cast<__nv_bfloat162*>(&two));
                            s += f.x;
                            s += f.y;
                        }
                        Scores[(int64_t)row * width + j] = (bfloat16_t)s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void __tl_score_row_candidates_fast(
    const fp4_e2_t* __restrict__ Q,
    const uint* __restrict__ QScale,
    const bfloat16_t* __restrict__ Weights,
    const void* __restrict__ KPool,
    const uint* __restrict__ KScale,
    const int* __restrict__ PageTable,
    const int* __restrict__ Candidates,
    const int* __restrict__ CandidateLengths,
    bfloat16_t* __restrict__ Scores,
    void* __restrict__ K_shared,
    void* __restrict__ SFK_shared,
    void* __restrict__ Q_shared,
    float* __restrict__ contrib,
    int row,
    int cta,
    int ctas,
    int rows,
    int width,
    int blocks,
    int page_size,
    int table_width,
    int pool_pages,
    int pool_stride,
    int scale_stride,
    int scale_word0
) {
    if (row >= rows) return;
    int extent = min(max(CandidateLengths[row], 0), width);
    if (cta * 64 >= extent) return;

    int tx = threadIdx.x;
    fp4_e2_2_t B_reg[2][16];
    uint32_t sfq_reg[2];
    __nv_bfloat162 w2_reg[2];

    int smem_q_off = (((tx >> 2) * 64) + ((((((tx & 31) >> 4) + ((tx & 3) >> 1)) & 1) * 32)) + ((((((tx & 15) >> 3) + (tx & 1)) & 1) * 16)));
    int ld_q_base = (((tx >> 6) * 1024) + (((tx & 31) >> 4) * 512) + ((tx & 7) * 64) + ((((((tx & 15) >> 3) + ((tx & 3) >> 1)) & 1) * 16)));
    int sfq_idx0 = ((tx >> 6) * 16) + ((tx & 31) >> 2);

    *(fp4_e2_32_t*)(((fp4_e2_t*)Q_shared) + smem_q_off) = *(const fp4_e2_32_t*)(Q + (int64_t)row * 2048 + tx * 16);
    __syncthreads();
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        int ld_q_off = ld_q_base + (((((tx & 7) >> 2) + ki) & 1) * 32);
        tl::ptx_ldmatrix_x4(&(((fp4_e2_t*)Q_shared)[ld_q_off]), &(B_reg[ki][0]));
    }
    const uint* qsc = QScale + (int64_t)row * 32;
    sfq_reg[0] = qsc[sfq_idx0];
    sfq_reg[1] = qsc[sfq_idx0 + 8];
    const bfloat16_t* wptr = Weights + (int64_t)row * 32;
    #pragma unroll
    for (int w_i = 0; w_i < 2; ++w_i) {
        int h0 = ((tx >> 6) * 16) + (w_i * 8) + ((tx & 3) * 2);
        w2_reg[w_i] = *reinterpret_cast<const __nv_bfloat162*>(wptr + h0);
    }

    int num_iters = ((max(((extent + 63) >> 6) - cta, 0)) + ctas - 1) / ctas;
    int sfk_base = (((tx & 63) >> 5) * 32) + ((tx & 1) * 8) + ((tx & 31) >> 2);

    for (int i = 0; i < num_iters; ++i) {
        int p0 = (cta + i * ctas) * 64;
        __tl_load_k_shared_candidates(
            KPool, KScale, PageTable, Candidates, K_shared, SFK_shared,
            row, p0, extent, blocks, page_size, table_width,
            pool_pages, pool_stride, scale_stride, scale_word0
        );

        fp4_e2_2_t A_reg[2][32];
        float acc[16];
        #pragma unroll
        for (int z = 0; z < 16; ++z) acc[z] = 0.0f;

        uint32_t sfk0 = ((const uint*)SFK_shared)[sfk_base];
        uint32_t sfk1 = ((const uint*)SFK_shared)[sfk_base + 16];

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            #pragma unroll
            for (int i_2 = 0; i_2 < 2; ++i_2) {
                int ld_k_off = (((tx & 63) >> 5) * 2048) + (i_2 * 1024) + ((tx & 15) * 64) + (((((tx & 7) >> 2) + ki) & 1) * 32) + (((((tx & 31) >> 4) + ((tx & 3) >> 1)) & 1) * 16);
                tl::ptx_ldmatrix_x4(&(((fp4_e2_t*)K_shared)[ld_k_off]), &(A_reg[ki][i_2 * 16]));
            }
            #pragma unroll
            for (int i_3 = 0; i_3 < 2; ++i_3) {
                uint32_t sfk_val = (i_3 == 0) ? sfk0 : sfk1;
                tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                    acc + (i_3 * 8),
                    reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                    reinterpret_cast<const uint32_t*>(B_reg[ki] + 0),
                    acc + (i_3 * 8),
                    sfk_val, sfq_reg[0],
                    static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                );
                tl::sm120_mma_sync_blockscaled<tl::SM120MmaBlockScaledKind::kMxf4nvf4, 2, tl::SM120MmaScaleType::kUE8M0>(
                    acc + (i_3 * 8 + 4),
                    reinterpret_cast<const uint32_t*>(A_reg[ki] + (i_3 * 16)),
                    reinterpret_cast<const uint32_t*>(B_reg[ki] + 8),
                    acc + (i_3 * 8 + 4),
                    sfk_val, sfq_reg[1],
                    static_cast<uint16_t>(ki * 2), 0, static_cast<uint16_t>(ki * 2), 0
                );
            }
        }

        #pragma unroll
        for (int i_4 = 0; i_4 < 8; ++i_4) {
            float2 v_ = *(float2*)(acc + (i_4 * 2));
            // bf16(relu(bf16(dot)) * w), a NaN dot kept as DeepSeek's relu_ keeps it.
            __nv_bfloat162 __m = __hmax2_nan(__float22bfloat162_rn(v_), __float2bfloat162_rn(0.0f));
            uint1 __2;
            (reinterpret_cast<__nv_bfloat162*>(&__2))[0] = __hmul2(__m, w2_reg[(i_4 & 3) >> 1]);
            int p_row = (((tx & 63) >> 5) * 32) + ((i_4 >> 2) * 16) + ((i_4 & 1) * 8) + ((tx & 31) >> 2);
            int h_col = ((tx >> 6) * 16) + (((i_4 & 3) >> 1) * 8) + ((tx & 3) * 2);
            int swz_col = h_col ^ (((p_row >> 3) & 3) << 1);
            bfloat16_t* contrib_bf16 = reinterpret_cast<bfloat16_t*>(contrib);
            *(uint1*)(contrib_bf16 + (p_row * 40 + swz_col)) = __2;
        }
        __syncthreads();
        if (tx < 64) {
            int j = p0 + tx;
            if (j < extent && j < width) {
                int blk = Candidates[(int64_t)row * blocks + (j >> 3)];
                if (blk >= 0) {
                    asm volatile("" ::: "memory");
                    float s = 0.0f;
                    const bfloat16_t* c_row = reinterpret_cast<const bfloat16_t*>(contrib) + tx * 40;
                    const uint32_t* c_pair = reinterpret_cast<const uint32_t*>(c_row);
                    int pmask = (tx >> 3) & 3;
                    #pragma unroll
                    for (int h2 = 0; h2 < 16; ++h2) {
                        uint32_t two = c_pair[h2 ^ pmask];
                        float2 f = tl::__tl_cvt_bf16x2_to_f32x2(*reinterpret_cast<__nv_bfloat162*>(&two));
                        s += f.x;
                        s += f.y;
                    }
                    Scores[(int64_t)row * width + j] = (bfloat16_t)s;
                } else {
                    Scores[(int64_t)row * width + j] = (std::numeric_limits<bfloat16_t>::infinity() * bfloat16_t(-1.0f));
                }
            }
        }
    }
}

"""


@tilelang.jit(pass_configs=_PURE_SCORE_PASS_CONFIGS)
def indexer_score_v41(
    width: int,
    page_size: int,
    candidates: bool = False,
    heads: int = INDEX_HEADS,
    block_P: int = 64,
    threads: int = 128,
    max_ctas: int = 128,
    row_group: int = 0,
):
    """Build the score kernel. Inputs:

    - ``Q``: ``[rows, heads, 128]`` E2M1 queries (``[rows, heads, 64]`` int8 storage);
    - ``QScale``: ``[rows, heads]`` uint32, the four UE8M0 scales of each head;
    - ``Weights``: ``[rows, heads]`` BF16 head weights;
    - ``KPool``: E2M1 view (``[pages, page_bytes * 2]`` logical) of the index cache;
    - ``KScale``: uint32 view (``[pages, page_bytes / 4]``) of the same cache.
      Both may keep the allocator's page stride when it pads pages;
    - ``PageTable``: ``[rows, table_width]`` int32 physical page per logical page;
    - ``Lengths``: ``[rows]`` int32 positions per row;
    - ``Active``: ``[1]`` int32 width cap;
    - candidate mode: ``Candidates`` ``[rows, width // CANDIDATE_BLOCK]`` int32
      block ids (``-1``: a masked block) and ``CandidateLengths`` ``[rows]``,
      candidate ``j`` being position ``Candidates[j // 8] * 8 + j % 8``; its
      source layer writes the ids whole, ``-1`` padded.

    Writes ``Scores`` (``[rows, width]`` BF16) up to each row's extent, ``-inf``
    for masked candidates; entries past the extent are left unwritten and the
    top-k never reads them. No key or scale is read past the visible positions
    either.
    Each row gets at most ``max_ctas`` CTAs, which loop over its live tiles, so
    the launch scales with the context in use rather than the planned width.
    """
    assert page_size % block_P == 0 or candidates, (
        "dense tiles must not straddle a page"
    )
    assert not candidates or width % block_P == 0, "candidate rows score whole tiles"
    blocks = width // CANDIDATE_BLOCK
    rows, pool_pages, table_width, pool_stride, scale_stride = T.dynamic(
        "rows, pool_pages, table_width, pool_stride, scale_stride"
    )
    D = INDEX_DIM
    fp4 = T.float4_e2m1fn
    accum_dtype = T.float32
    page_words = page_bytes(page_size) // 4
    scale_word0 = page_size * D // 2 // 4  # first scale word of a page
    ctas = min(tilelang.cdiv(width, block_P), max_ctas)

    @T.macro
    def load_keys(
        KPool, KScale, PageTable, row, p0, position, loads, K_shared, SFK_shared
    ):
        for p, d in T.Parallel(block_P, D):
            pos = position(p0, p)
            page = T.min(
                T.max(PageTable[row, T.min(pos // page_size, table_width - 1)], 0),
                pool_pages - 1,
            )
            K_shared[p, d] = T.if_then_else(
                loads(p0, p),
                KPool[page, (pos % page_size) * D + d],
                T.cast(0, fp4),
            )
        for p in T.Parallel(block_P):
            pos = position(p0, p)
            page = T.min(
                T.max(PageTable[row, T.min(pos // page_size, table_width - 1)], 0),
                pool_pages - 1,
            )
            SFK_shared[p, 0] = T.if_then_else(
                loads(p0, p),
                KScale[page, scale_word0 + pos % page_size],
                T.cast(0, T.uint32),
            )

    use_vec128 = block_P == 64 and D == 128 and threads == 128

    @T.macro
    def score_row(
        Q,
        QScale,
        Weights,
        KPool,
        KScale,
        PageTable,
        Candidates,
        row,
        cta,
        extent,
        position,
        slot_valid,
        loads,
        whole,
        whole_position,
        Scores,
    ):
        K_shared = T.alloc_shared([block_P, D], fp4)
        Q_shared = T.alloc_shared([heads, D], fp4)
        SFK_shared = T.alloc_shared([block_P, 1], T.uint32)
        SFQ_shared = T.alloc_shared([heads, 1], T.uint32)
        W_shared = T.alloc_shared([heads], accum_dtype)
        contrib = T.alloc_shared([block_P, heads], accum_dtype)
        acc = T.alloc_fragment([block_P, heads], accum_dtype)
        total = T.alloc_fragment([block_P], accum_dtype)

        if cta * block_P < extent:
            for h, d in T.Parallel(heads, D):
                Q_shared[h, d] = Q[row, h, d]
            for h in T.Parallel(heads):
                SFQ_shared[h, 0] = QScale[row, h]
                W_shared[h] = T.cast(Weights[row, h], accum_dtype)
            T.sync_threads()
            for i in T.serial(
                T.ceildiv(T.max(T.ceildiv(extent, block_P) - cta, 0), ctas)
            ):
                p0 = (cta + i * ctas) * block_P
                # No load reaches past the visible positions (DeepSeek's reference reads
                # ``index_k[:, : end_pos // ratio]``). Tile rows that ``loads`` refuses
                # (a dense row's rows past its extent) load no key or scale and score
                # zeros, which the store drops. Only the key and scale loads are
                # predicated: the page read stays unconditional, so a dense tile's
                # addresses stay affine and its loads issue together. Every candidate
                # row loads: its position is always a visible one (a masked or padding
                # candidate's too, ``_candidate_position``), and its score is masked at
                # the end. Only the tile holding a candidate row's count bounds its
                # positions by it: a tile ``whole`` below the count takes
                # ``whole_position``, chosen once for the tile.
                if use_vec128 and not candidates:
                    T.call_extern(
                        "handle",
                        "__tl_load_k_shared_dense",
                        T.address_of(KPool[0, 0]),
                        T.address_of(KScale[0, 0]),
                        T.address_of(PageTable[0, 0]),
                        T.address_of(K_shared[0, 0]),
                        T.address_of(SFK_shared[0, 0]),
                        row,
                        p0,
                        extent,
                        page_size,
                        table_width,
                        pool_pages,
                        pool_stride,
                        scale_stride,
                        scale_word0,
                    )
                elif use_vec128 and candidates:
                    T.call_extern(
                        "handle",
                        "__tl_load_k_shared_candidates",
                        T.address_of(KPool[0, 0]),
                        T.address_of(KScale[0, 0]),
                        T.address_of(PageTable[0, 0]),
                        T.address_of(Candidates[0, 0]),
                        T.address_of(K_shared[0, 0]),
                        T.address_of(SFK_shared[0, 0]),
                        row,
                        p0,
                        extent,
                        blocks,
                        page_size,
                        table_width,
                        pool_pages,
                        pool_stride,
                        scale_stride,
                        scale_word0,
                    )
                elif whole is None:
                    load_keys(
                        KPool,
                        KScale,
                        PageTable,
                        row,
                        p0,
                        position,
                        loads,
                        K_shared,
                        SFK_shared,
                    )
                elif whole(p0):
                    load_keys(
                        KPool,
                        KScale,
                        PageTable,
                        row,
                        p0,
                        whole_position,
                        loads,
                        K_shared,
                        SFK_shared,
                    )
                else:
                    load_keys(
                        KPool,
                        KScale,
                        PageTable,
                        row,
                        p0,
                        position,
                        loads,
                        K_shared,
                        SFK_shared,
                    )
                T.sync_threads()
                T.mma_gemm_blockscaled(
                    K_shared,
                    Q_shared,
                    acc,
                    SFK_shared,
                    SFQ_shared,
                    transpose_B=True,
                    clear_accum=True,
                    k_start=0,
                    sf_a_granularity_k=SF_BLOCK,
                    sf_b_granularity_k=SF_BLOCK,
                )
                # The published rounding stages: BF16 dot, ReLU, BF16 weighted product.
                for p, h in T.Parallel(block_P, heads):
                    dot = T.max(
                        T.cast(T.cast(acc[p, h], T.bfloat16), accum_dtype), 0.0
                    )
                    contrib[p, h] = T.cast(
                        T.cast(T.fmul(dot, W_shared[h]), T.bfloat16), accum_dtype
                    )
                T.sync_threads()
                if use_vec128 and candidates:
                    T.call_extern(
                        "handle",
                        "__tl_reduce_store_scores_candidates",
                        T.address_of(contrib[0, 0]),
                        T.address_of(Candidates[0, 0]),
                        T.address_of(Scores[0, 0]),
                        row,
                        p0,
                        extent,
                        width,
                        blocks,
                    )
                else:
                    T.fill(total, 0)
                    for h in T.serial(heads):  # increasing head order, FP32
                        for p in T.Parallel(block_P):
                            total[p] += contrib[p, h]
                    for p in T.Parallel(block_P):
                        if p0 + p < extent:
                            Scores[row, p0 + p] = T.if_then_else(
                                slot_valid(p0, p),
                                T.cast(total[p], T.bfloat16),
                                -T.infinity(T.bfloat16),
                            )
                T.sync_threads()

    fast_vec128 = (
        use_vec128 and block_P == 64 and D == 128 and threads == 128 and heads == 32
    )
    if fast_vec128:
        assert heads % 8 == 0 and heads <= 32, (
            "even 4-way contrib_bf16 XOR swizzle requires heads in [8, 32] divisible by 8"
        )
    scale_word0 = page_size * D // 2 // 4
    if not candidates and fast_vec128 and row_group > 0:
        row_blocks = T.ceildiv(rows, row_group)

        @T.prim_func
        def indexer_score(
            Q: T.Tensor([rows, heads, D], fp4),
            QScale: T.Tensor([rows, heads], T.uint32),
            Weights: T.Tensor([rows, heads], T.bfloat16),
            KPool: T.StridedTensor([pool_pages, page_words * 8], [pool_stride, 1], fp4),
            KScale: T.StridedTensor(
                [pool_pages, page_words], [scale_stride, 1], T.uint32
            ),
            PageTable: T.Tensor([rows, table_width], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Scores: T.Tensor([rows, width], T.bfloat16),
        ):
            with T.Kernel(ctas, row_blocks, threads=threads) as (bx, by):
                T.import_source(_SCORE_LOAD_HEADER)
                pdl.chain()
                linear_block = by * ctas + bx
                cta = linear_block // row_blocks
                rb = linear_block % row_blocks
                K_shared = T.alloc_shared([block_P, D], fp4)
                SFK_shared = T.alloc_shared([block_P, 1], T.uint32)
                Q_shared = T.alloc_shared([heads, D], fp4)
                contrib = T.alloc_shared([block_P, 40], T.float32)
                T.call_extern(
                    "handle",
                    f"__tl_score_rows_dense_fast<{row_group}>",
                    T.address_of(Q[0, 0, 0]),
                    T.address_of(QScale[0, 0]),
                    T.address_of(Weights[0, 0]),
                    T.address_of(KPool[0, 0]),
                    T.address_of(KScale[0, 0]),
                    T.address_of(PageTable[0, 0]),
                    T.address_of(Lengths[0]),
                    T.address_of(Active[0]),
                    T.address_of(Scores[0, 0]),
                    T.address_of(K_shared[0, 0]),
                    T.address_of(SFK_shared[0, 0]),
                    T.address_of(Q_shared[0, 0]),
                    T.address_of(contrib[0, 0]),
                    rb * row_group,
                    cta,
                    ctas,
                    rows,
                    width,
                    page_size,
                    table_width,
                    pool_pages,
                    pool_stride,
                    scale_stride,
                    scale_word0,
                )

        return indexer_score

    if not candidates and fast_vec128:
        row_blocks = T.if_then_else(rows >= 64, T.ceildiv(rows, 4), T.ceildiv(rows, 2))

        @T.prim_func
        def indexer_score(
            Q: T.Tensor([rows, heads, D], fp4),
            QScale: T.Tensor([rows, heads], T.uint32),
            Weights: T.Tensor([rows, heads], T.bfloat16),
            KPool: T.StridedTensor([pool_pages, page_words * 8], [pool_stride, 1], fp4),
            KScale: T.StridedTensor(
                [pool_pages, page_words], [scale_stride, 1], T.uint32
            ),
            PageTable: T.Tensor([rows, table_width], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Scores: T.Tensor([rows, width], T.bfloat16),
        ):
            with T.Kernel(ctas, row_blocks, threads=threads) as (bx, by):
                T.import_source(_SCORE_LOAD_HEADER)
                pdl.chain()
                linear_block = by * ctas + bx
                cta = linear_block // row_blocks
                rb = linear_block % row_blocks
                K_shared = T.alloc_shared([block_P, D], fp4)
                SFK_shared = T.alloc_shared([block_P, 1], T.uint32)
                Q_shared = T.alloc_shared([heads, D], fp4)
                contrib = T.alloc_shared([block_P, 40], T.float32)
                if rows >= 64:
                    T.call_extern(
                        "handle",
                        "__tl_score_rows_dense_fast<4>",
                        T.address_of(Q[0, 0, 0]),
                        T.address_of(QScale[0, 0]),
                        T.address_of(Weights[0, 0]),
                        T.address_of(KPool[0, 0]),
                        T.address_of(KScale[0, 0]),
                        T.address_of(PageTable[0, 0]),
                        T.address_of(Lengths[0]),
                        T.address_of(Active[0]),
                        T.address_of(Scores[0, 0]),
                        T.address_of(K_shared[0, 0]),
                        T.address_of(SFK_shared[0, 0]),
                        T.address_of(Q_shared[0, 0]),
                        T.address_of(contrib[0, 0]),
                        rb * 4,
                        cta,
                        ctas,
                        rows,
                        width,
                        page_size,
                        table_width,
                        pool_pages,
                        pool_stride,
                        scale_stride,
                        scale_word0,
                    )
                else:
                    T.call_extern(
                        "handle",
                        "__tl_score_rows_dense_fast<2>",
                        T.address_of(Q[0, 0, 0]),
                        T.address_of(QScale[0, 0]),
                        T.address_of(Weights[0, 0]),
                        T.address_of(KPool[0, 0]),
                        T.address_of(KScale[0, 0]),
                        T.address_of(PageTable[0, 0]),
                        T.address_of(Lengths[0]),
                        T.address_of(Active[0]),
                        T.address_of(Scores[0, 0]),
                        T.address_of(K_shared[0, 0]),
                        T.address_of(SFK_shared[0, 0]),
                        T.address_of(Q_shared[0, 0]),
                        T.address_of(contrib[0, 0]),
                        rb * 2,
                        cta,
                        ctas,
                        rows,
                        width,
                        page_size,
                        table_width,
                        pool_pages,
                        pool_stride,
                        scale_stride,
                        scale_word0,
                    )

        return indexer_score

    if not candidates:

        @T.prim_func
        def indexer_score(
            Q: T.Tensor([rows, heads, D], fp4),
            QScale: T.Tensor([rows, heads], T.uint32),
            Weights: T.Tensor([rows, heads], T.bfloat16),
            KPool: T.StridedTensor([pool_pages, page_words * 8], [pool_stride, 1], fp4),
            KScale: T.StridedTensor(
                [pool_pages, page_words], [scale_stride, 1], T.uint32
            ),
            PageTable: T.Tensor([rows, table_width], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Scores: T.Tensor([rows, width], T.bfloat16),
        ):
            with T.Kernel(ctas, rows, threads=threads) as (bx, by):
                if use_vec128:
                    T.import_source(_SCORE_LOAD_HEADER)
                pdl.chain()
                linear_block = by * ctas + bx
                cta = linear_block // rows
                row = linear_block % rows
                extent = _row_extent(Lengths, Active, row, width)
                score_row(
                    Q,
                    QScale,
                    Weights,
                    KPool,
                    KScale,
                    PageTable,
                    None,
                    row,
                    cta,
                    extent,
                    lambda p0, p: p0 + p,
                    lambda p0, p: True,
                    lambda p0, p: p0 + p < extent,
                    None,
                    None,
                    Scores,
                )

        return indexer_score

    fast_cand = (
        fast_vec128
        and page_size % CANDIDATE_BLOCK == 0
        and width % 32 == 0
    )
    if fast_cand:
        cand_block_P = 32
        blocks_per_page = page_size // CANDIDATE_BLOCK
        total_w_tiles = width // cand_block_P
        cand_ctas = min(total_w_tiles, max_ctas)
        chunk_tiles = tilelang.cdiv(total_w_tiles, cand_ctas)

        @T.macro
        def issue_cand_whole(
            KPool,
            KScale,
            PageTable,
            Candidates,
            K_s,
            SFK_s,
            blk_valid_s,
            row,
            p0,
            lane,
            stage,
        ):
            my_page = T.alloc_var(T.int32, init=0)
            my_base = T.alloc_var(T.int32, init=0)
            my_bv = T.alloc_var(T.int32, init=0)
            if lane < 4:
                raw_blk = Candidates[row, (p0 >> 3) + lane]
                if (raw_blk >= 0) & (table_width >= 1):
                    lpage = T.min(raw_blk // blocks_per_page, table_width - 1)
                    raw_pg = PageTable[row, lpage]
                    my_page = T.min(T.max(raw_pg, 0), pool_pages - 1)
                    my_base = (raw_blk % blocks_per_page) * CANDIDATE_BLOCK
                    my_bv = 1
                blk_valid_s[stage, lane] = my_bv
            c = lane & 3
            off = lane >> 2
            for b_i in (0, 1, 2, 3):
                pg = T.shfl_sync(my_page, b_i, 32)
                bs = T.shfl_sync(my_base, b_i, 32)
                bv = T.shfl_sync(my_bv, b_i, 32)
                p = b_i * 8 + off
                vld = (bv != 0) & (pg >= 0) & (pg < pool_pages)
                T.ptx_cp_async(
                    T.access_ptr(K_s[stage, p, c * 32], "w", 32),
                    T.access_ptr(KPool[pg, (bs + off) * D + c * 32], "r", 32),
                    32,
                    predicate=vld,
                )
                if lane < 2:
                    sp = b_i * 8 + lane * 4
                    T.ptx_cp_async(
                        T.access_ptr(SFK_s[stage, sp, 0], "w", 4),
                        T.access_ptr(
                            KScale[pg, scale_word0 + bs + lane * 4], "r", 4
                        ),
                        4,
                        predicate=vld,
                    )
            T.ptx_commit_group()

        @T.macro
        def issue_cand_partial(
            KPool,
            KScale,
            PageTable,
            Candidates,
            K_s,
            SFK_s,
            blk_valid_s,
            row,
            p0,
            extent,
            lane,
            stage,
        ):
            my_page = T.alloc_var(T.int32, init=0)
            my_base = T.alloc_var(T.int32, init=0)
            my_bv = T.alloc_var(T.int32, init=0)
            if lane < 4:
                raw_blk = Candidates[row, (p0 >> 3) + lane]
                if (raw_blk >= 0) & (table_width >= 1):
                    lpage = T.min(raw_blk // blocks_per_page, table_width - 1)
                    raw_pg = PageTable[row, lpage]
                    my_page = T.min(T.max(raw_pg, 0), pool_pages - 1)
                    my_base = (raw_blk % blocks_per_page) * CANDIDATE_BLOCK
                    my_bv = 1
                blk_valid_s[stage, lane] = my_bv
            c = lane & 3
            off = lane >> 2
            for b_i in (0, 1, 2, 3):
                pg = T.shfl_sync(my_page, b_i, 32)
                bs = T.shfl_sync(my_base, b_i, 32)
                bv = T.shfl_sync(my_bv, b_i, 32)
                p = b_i * 8 + off
                vld = (
                    (bv != 0)
                    & (pg >= 0)
                    & (pg < pool_pages)
                    & (p0 + p < extent)
                )
                T.ptx_cp_async(
                    T.access_ptr(K_s[stage, p, c * 32], "w", 32),
                    T.access_ptr(KPool[pg, (bs + off) * D + c * 32], "r", 32),
                    32,
                    predicate=vld,
                )
                if lane < 8:
                    sp = b_i * 8 + lane
                    svld = (
                        (bv != 0)
                        & (pg >= 0)
                        & (pg < pool_pages)
                        & (p0 + sp < extent)
                    )
                    T.ptx_cp_async(
                        T.access_ptr(SFK_s[stage, sp, 0], "w", 1),
                        T.access_ptr(KScale[pg, scale_word0 + bs + lane], "r", 1),
                        1,
                        predicate=svld,
                    )
            T.ptx_commit_group()

        @T.macro
        def epilogue_cand_t32(
            acc,
            w_reg,
            Scores,
            row,
            p0,
            extent,
            my_blk_v,
            lane,
            gid,
            t_in_q,
            src_lane_32,
            is_whole,
            check_nan,
        ):
            p_q0 = gid
            p_q1 = 8 + gid
            p_q2 = 16 + gid
            p_q3 = 24 + gid
            nan_bits = T.alloc_var(T.uint32, init=0)
            if check_nan:
                for ni_n in (0, 1, 2, 3):
                    h0_n = ni_n * 8 + t_in_q * 2
                    a00 = acc[p_q0, h0_n]
                    a01 = acc[p_q0, h0_n + 1]
                    a10 = acc[p_q1, h0_n]
                    a11 = acc[p_q1, h0_n + 1]
                    a20 = acc[p_q2, h0_n]
                    a21 = acc[p_q2, h0_n + 1]
                    a30 = acc[p_q3, h0_n]
                    a31 = acc[p_q3, h0_n + 1]
                    if (
                        (T.reinterpret(a00, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ) | (
                        (T.reinterpret(a01, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ):
                        nan_bits = nan_bits | T.uint32(1)
                    if (
                        (T.reinterpret(a10, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ) | (
                        (T.reinterpret(a11, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ):
                        nan_bits = nan_bits | T.uint32(2)
                    if (
                        (T.reinterpret(a20, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ) | (
                        (T.reinterpret(a21, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ):
                        nan_bits = nan_bits | T.uint32(4)
                    if (
                        (T.reinterpret(a30, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ) | (
                        (T.reinterpret(a31, T.uint32) & T.uint32(0x7FFFFFFF))
                        > T.uint32(0x7F800000)
                    ):
                        nan_bits = nan_bits | T.uint32(8)
                nan_bits = nan_bits | T.shfl_xor(nan_bits, 1, 4)
                nan_bits = nan_bits | T.shfl_xor(nan_bits, 2, 4)
            s = T.alloc_var(T.float32, init=0.0)
            for ni in (0, 1, 2, 3):
                h0 = ni * 8 + t_in_q * 2
                w2 = w_reg[ni]
                m0 = T.call_extern(
                    "uint32",
                    "tl_relu_mul_bf16x2",
                    acc[p_q0, h0],
                    acc[p_q0, h0 + 1],
                    w2,
                )
                m1 = T.call_extern(
                    "uint32",
                    "tl_relu_mul_bf16x2",
                    acc[p_q1, h0],
                    acc[p_q1, h0 + 1],
                    w2,
                )
                m2 = T.call_extern(
                    "uint32",
                    "tl_relu_mul_bf16x2",
                    acc[p_q2, h0],
                    acc[p_q2, h0 + 1],
                    w2,
                )
                m3 = T.call_extern(
                    "uint32",
                    "tl_relu_mul_bf16x2",
                    acc[p_q3, h0],
                    acc[p_q3, h0 + 1],
                    w2,
                )
                s = T.call_extern(
                    "float32", "tl_xpose_shfl_sum", s, m0, m1, m2, m3, t_in_q
                )
            bs_u16 = T.alloc_var(
                T.uint32,
                init=T.cast(T.reinterpret(T.cast(s, T.bfloat16), T.uint16), T.uint32),
            )
            if check_nan:
                if ((nan_bits >> t_in_q) & T.uint32(1)) != T.uint32(0):
                    bs_u16 = T.uint32(0x7FC0)
            gathered = T.shfl_sync(bs_u16, src_lane_32, 32)
            j = p0 + lane
            if is_whole:
                Scores[row, j] = T.Select(
                    my_blk_v != 0,
                    T.reinterpret(T.cast(gathered, T.uint16), T.bfloat16),
                    -T.infinity(T.bfloat16),
                )
            else:
                if j < extent:
                    Scores[row, j] = T.Select(
                        my_blk_v != 0,
                        T.reinterpret(T.cast(gathered, T.uint16), T.bfloat16),
                        -T.infinity(T.bfloat16),
                    )

        @T.prim_func
        def indexer_score(
            Q: T.Tensor([rows, heads, D], fp4),
            QScale: T.Tensor([rows, heads], T.uint32),
            Weights: T.Tensor([rows, heads], T.bfloat16),
            KPool: T.StridedTensor(
                [pool_pages, page_words * 8], [pool_stride, 1], fp4
            ),
            KScale: T.StridedTensor(
                [pool_pages, page_words], [scale_stride, 1], T.uint32
            ),
            PageTable: T.Tensor([rows, table_width], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Candidates: T.Tensor([rows, blocks], T.int32),
            CandidateLengths: T.Tensor([rows], T.int32),
            Scores: T.Tensor([rows, width], T.bfloat16),
        ):
            with T.Kernel(rows, cand_ctas, threads=32) as (row, cta):
                T.import_source(_BF16X2_EPILOGUE_HEADER)
                T.annotate_min_blocks_per_sm(15)
                pdl.chain()
                lane = T.get_thread_binding()
                t_in_q = lane & 3
                gid = lane >> 2

                extent = T.alloc_var(
                    T.int32, init=T.min(T.max(CandidateLengths[row], 0), width)
                )
                t_start = T.alloc_var(T.int32, init=cta * chunk_tiles)
                t_end = T.alloc_var(
                    T.int32,
                    init=T.min(
                        (cta + 1) * chunk_tiles, T.ceildiv(extent, cand_block_P)
                    ),
                )
                n_iters = T.alloc_var(T.int32, init=t_end - t_start)

                if n_iters > 0:
                    K_s = T.alloc_shared([2, 32, D], fp4)
                    SFK_s = T.alloc_shared([2, 32, 1], T.uint32)
                    Q_s = T.alloc_shared([heads, D], fp4)
                    SFQ_s = T.alloc_shared([heads, 1], T.uint32)
                    W_s = T.alloc_shared([heads], T.bfloat16)
                    blk_valid_s = T.alloc_shared([2, 4], T.int32)

                    layout = _score_layout_32x32_t32()
                    acc = T.alloc_fragment([32, heads], T.float32)
                    T.annotate_layout({acc: layout})

                    T.copy(Q[row, :, :], Q_s, disable_tma=True)
                    qs_u = QScale[row, lane]
                    SFQ_s[lane, 0] = qs_u
                    W_s[lane] = Weights[row, lane]
                    T.sync_warp()
                    w_reg = T.alloc_local([4], T.uint32)
                    for ni_w in T.unroll(4):
                        h0_w = ni_w * 8 + t_in_q * 2
                        w_reg[ni_w] = T.cast(
                            T.reinterpret(W_s[h0_w], T.uint16), T.uint32
                        ) | (
                            T.cast(T.reinterpret(W_s[h0_w + 1], T.uint16), T.uint32)
                            << 16
                        )
                    T.sync_warp()
                    q_nan_lane = (
                        ((qs_u ^ T.uint32(0xFFFFFFFF)) - T.uint32(0x01010101))
                        & qs_u
                        & T.uint32(0x80808080)
                    )
                    q_any_nan = T.alloc_var(
                        T.uint32, init=T.warp_reduce_max(q_nan_lane)
                    )

                    src_lane_32 = (
                        ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1)
                    )
                    n_whole = T.alloc_var(
                        T.int32,
                        init=T.max(T.min(t_end, extent // cand_block_P) - t_start, 0),
                    )
                    has_partial = n_whole < n_iters

                    if q_any_nan == T.uint32(0):
                        if n_whole > 0:
                            issue_cand_whole(
                                KPool,
                                KScale,
                                PageTable,
                                Candidates,
                                K_s,
                                SFK_s,
                                blk_valid_s,
                                row,
                                t_start * cand_block_P,
                                lane,
                                0,
                            )
                            if 1 < n_whole:
                                issue_cand_whole(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    Candidates,
                                    K_s,
                                    SFK_s,
                                    blk_valid_s,
                                    row,
                                    (t_start + 1) * cand_block_P,
                                    lane,
                                    1,
                                )
                            n_pairs = n_whole >> 1
                            for it2 in T.serial(n_pairs):
                                it0 = it2 * 2
                                T.ptx_wait_group(1)
                                T.sync_warp()
                                bv0 = T.alloc_var(
                                    T.int32, init=blk_valid_s[0, lane >> 3]
                                )
                                T.mma_gemm_blockscaled(
                                    K_s[0, :, :],
                                    Q_s,
                                    acc,
                                    SFK_s[0, :, :],
                                    SFQ_s,
                                    transpose_B=True,
                                    policy=T.GemmWarpPolicy.FullRow,
                                    clear_accum=True,
                                    k_start=0,
                                    sf_a_granularity_k=SF_BLOCK,
                                    sf_b_granularity_k=SF_BLOCK,
                                )
                                if it0 + 2 < n_whole:
                                    T.sync_warp()
                                    issue_cand_whole(
                                        KPool,
                                        KScale,
                                        PageTable,
                                        Candidates,
                                        K_s,
                                        SFK_s,
                                        blk_valid_s,
                                        row,
                                        (t_start + it0 + 2) * cand_block_P,
                                        lane,
                                        0,
                                    )
                                epilogue_cand_t32(
                                    acc,
                                    w_reg,
                                    Scores,
                                    row,
                                    (t_start + it0) * cand_block_P,
                                    extent,
                                    bv0,
                                    lane,
                                    gid,
                                    t_in_q,
                                    src_lane_32,
                                    True,
                                    False,
                                )

                                it1 = it0 + 1
                                if it1 + 1 < n_whole:
                                    T.ptx_wait_group(1)
                                else:
                                    T.ptx_wait_group(0)
                                T.sync_warp()
                                bv1 = T.alloc_var(
                                    T.int32, init=blk_valid_s[1, lane >> 3]
                                )
                                T.mma_gemm_blockscaled(
                                    K_s[1, :, :],
                                    Q_s,
                                    acc,
                                    SFK_s[1, :, :],
                                    SFQ_s,
                                    transpose_B=True,
                                    policy=T.GemmWarpPolicy.FullRow,
                                    clear_accum=True,
                                    k_start=0,
                                    sf_a_granularity_k=SF_BLOCK,
                                    sf_b_granularity_k=SF_BLOCK,
                                )
                                if it1 + 2 < n_whole:
                                    T.sync_warp()
                                    issue_cand_whole(
                                        KPool,
                                        KScale,
                                        PageTable,
                                        Candidates,
                                        K_s,
                                        SFK_s,
                                        blk_valid_s,
                                        row,
                                        (t_start + it1 + 2) * cand_block_P,
                                        lane,
                                        1,
                                    )
                                epilogue_cand_t32(
                                    acc,
                                    w_reg,
                                    Scores,
                                    row,
                                    (t_start + it1) * cand_block_P,
                                    extent,
                                    bv1,
                                    lane,
                                    gid,
                                    t_in_q,
                                    src_lane_32,
                                    True,
                                    False,
                                )

                            if (n_whole & 1) != 0:
                                it_last = n_whole - 1
                                T.ptx_wait_group(0)
                                T.sync_warp()
                                bv_l = T.alloc_var(
                                    T.int32, init=blk_valid_s[0, lane >> 3]
                                )
                                T.mma_gemm_blockscaled(
                                    K_s[0, :, :],
                                    Q_s,
                                    acc,
                                    SFK_s[0, :, :],
                                    SFQ_s,
                                    transpose_B=True,
                                    policy=T.GemmWarpPolicy.FullRow,
                                    clear_accum=True,
                                    k_start=0,
                                    sf_a_granularity_k=SF_BLOCK,
                                    sf_b_granularity_k=SF_BLOCK,
                                )
                                epilogue_cand_t32(
                                    acc,
                                    w_reg,
                                    Scores,
                                    row,
                                    (t_start + it_last) * cand_block_P,
                                    extent,
                                    bv_l,
                                    lane,
                                    gid,
                                    t_in_q,
                                    src_lane_32,
                                    True,
                                    False,
                                )

                        if has_partial:
                            T.sync_warp()
                            p0_p = (t_start + n_whole) * cand_block_P
                            issue_cand_partial(
                                KPool,
                                KScale,
                                PageTable,
                                Candidates,
                                K_s,
                                SFK_s,
                                blk_valid_s,
                                row,
                                p0_p,
                                extent,
                                lane,
                                0,
                            )
                            T.ptx_wait_group(0)
                            T.sync_warp()
                            bv_p = T.alloc_var(
                                T.int32, init=blk_valid_s[0, lane >> 3]
                            )
                            T.mma_gemm_blockscaled(
                                K_s[0, :, :],
                                Q_s,
                                acc,
                                SFK_s[0, :, :],
                                SFQ_s,
                                transpose_B=True,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            epilogue_cand_t32(
                                acc,
                                w_reg,
                                Scores,
                                row,
                                p0_p,
                                extent,
                                bv_p,
                                lane,
                                gid,
                                t_in_q,
                                src_lane_32,
                                False,
                                False,
                            )
                    else:
                        for it_n in T.serial(n_iters):
                            T.sync_warp()
                            p0_n = (t_start + it_n) * cand_block_P
                            issue_cand_partial(
                                KPool,
                                KScale,
                                PageTable,
                                Candidates,
                                K_s,
                                SFK_s,
                                blk_valid_s,
                                row,
                                p0_n,
                                extent,
                                lane,
                                0,
                            )
                            T.ptx_wait_group(0)
                            T.sync_warp()
                            bv_n = T.alloc_var(
                                T.int32, init=blk_valid_s[0, lane >> 3]
                            )
                            T.mma_gemm_blockscaled(
                                K_s[0, :, :],
                                Q_s,
                                acc,
                                SFK_s[0, :, :],
                                SFQ_s,
                                transpose_B=True,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            epilogue_cand_t32(
                                acc,
                                w_reg,
                                Scores,
                                row,
                                p0_n,
                                extent,
                                bv_n,
                                lane,
                                gid,
                                t_in_q,
                                src_lane_32,
                                False,
                                True,
                            )

        return indexer_score

    @T.prim_func
    def indexer_score(
        Q: T.Tensor([rows, heads, D], fp4),
        QScale: T.Tensor([rows, heads], T.uint32),
        Weights: T.Tensor([rows, heads], T.bfloat16),
        KPool: T.StridedTensor([pool_pages, page_words * 8], [pool_stride, 1], fp4),
        KScale: T.StridedTensor([pool_pages, page_words], [scale_stride, 1], T.uint32),
        PageTable: T.Tensor([rows, table_width], T.int32),
        Lengths: T.Tensor([rows], T.int32),
        Active: T.Tensor([1], T.int32),
        Candidates: T.Tensor([rows, blocks], T.int32),
        CandidateLengths: T.Tensor([rows], T.int32),
        Scores: T.Tensor([rows, width], T.bfloat16),
    ):
        with T.Kernel(ctas, rows, threads=threads) as (cta, row):
            if use_vec128:
                T.import_source(_SCORE_LOAD_HEADER)
            pdl.chain()
            extent = _row_extent(CandidateLengths, None, row, width)
            score_row(
                Q,
                QScale,
                Weights,
                KPool,
                KScale,
                PageTable,
                Candidates,
                row,
                cta,
                extent,
                lambda p0, p: _candidate_position(Candidates, row, p0 + p, extent),
                lambda p0, p: _candidate_block(Candidates, row, p0 + p) >= 0,
                lambda p0, p: True,
                lambda p0: p0 + block_P <= extent,
                lambda p0, p: _candidate_position(Candidates, row, p0 + p),
                Scores,
            )

    return indexer_score


@tilelang.jit(pass_configs=_PURE_SCORE_PASS_CONFIGS)
def indexer_score_blockmax_v41(
    width: int,
    page_size: int,
    force_last_block: bool = False,
    heads: int = INDEX_HEADS,
    block_P: int = 64,
    threads: int = 128,
    max_ctas: int = _BLOCKMAX_MAX_CTAS,
    row_group: int = _BLOCKMAX_PREFILL_ROW_GROUP,
    chunk_shift: int = _BLOCKMAX_CHUNK_SHIFT,
    min_chunk_t: int = 1,
    min_blocks: int = 0,
    request_blocks: int = 0,
    request_spread: int = 4,
    request_unit: int = 2,
):
    """Dense prefill score kernel emitting both ``Scores`` and 32-position ``BlockMax``.

    Pure TileLang 4x1 FullRow schedule (zero SMEM contrib round-trip, 2-stage
    ``cp.async`` K-prefetch, warp-shuffle exact head-order reduction, and
    coalesced 32-position ``BlockMax`` flush). Bit-identical to
    ``indexer_score_v41`` on every live position.

    ``request_blocks`` launches that many blocks for any number of rows up to
    ``_REQUEST_SHARE_ROWS`` and lets each find its rows: a group then holds the live
    rows of one request only, up to ``row_group``, and gets blocks by its work. Without
    it a group is any ``row_group`` rows in a row and has ``max_ctas`` blocks.
    """
    assert page_size % block_P == 0, "dense tiles must not straddle a page"
    assert width % _BLOCKMAX_BLOCK == 0, "width must be a multiple of 32"
    assert block_P == 64 and threads == 128 and heads == INDEX_HEADS
    assert row_group >= 2 and row_group % 2 == 0
    D = INDEX_DIM
    fp4 = T.float4_e2m1fn
    page_words = page_bytes(page_size) // 4
    scale_word0 = page_size * D // 2 // 4
    ctas = min(tilelang.cdiv(width, block_P), max_ctas)
    n_blocks = width // _BLOCKMAX_BLOCK
    eff_chunk_shift = chunk_shift if width >= 32768 else min(chunk_shift, 4)
    chunk_t = 1 << eff_chunk_shift
    chunk_b = chunk_t * 2
    chunk_w = chunk_t * 4
    R = row_group
    min_blocks = min_blocks or 4
    stream_scores = width > _LONG_SEGMENT_ENTRIES

    rows, table_width, pool_pages, pool_stride, scale_stride = T.dynamic(
        "rows, table_width, pool_pages, pool_stride, scale_stride"
    )
    row_blocks = T.ceildiv(rows, R)
    grid = (request_blocks, 1) if request_blocks else (row_blocks, ctas)
    source = _BF16X2_EPILOGUE_HEADER + (_REQUEST_SHARE_HEADER if request_blocks else "")
    assert not request_blocks or (
        _REQUEST_SHARE_ROWS <= request_blocks < 1024 and R < 8
    ), "a block's share is packed into 10 bits, a group's rows into 3"

    def find_share(Lengths, PageTable, Active, shared, block):
        """What ``tl_request_share`` returns, or 0 where the grid gives the group."""
        if not request_blocks:
            return T.cast(0, T.int32)
        return T.call_extern(
            "int32",
            "tl_request_share",
            T.address_of(Lengths[0]),
            T.address_of(PageTable[0, 0]),
            T.address_of(Active[0]),
            T.address_of(shared[R]),
            rows,
            table_width,
            page_size,
            width,
            R,
            request_spread,
            block,
            request_blocks,
        )

    def share_of(found, rb, cta):
        """A block's first row, its number in its group, and the group's blocks."""
        if not request_blocks:
            return rb * R, cta, ctas
        return found & 127, (found >> 10) & 1023, T.max(found >> 20, 1)

    def in_group(found, r, rr):
        """Whether row ``rr``, the group's ``r``-th, belongs to this block's group."""
        return r < ((found >> 7) & 7) if request_blocks else rr < rows

    def extent_of(Lengths, shared, act, rr):
        if request_blocks:
            return shared[R + 144 + rr]
        return T.min(T.min(T.max(Lengths[rr], 0), act), width)

    def beside_live(found, r):
        """Whether the other row of row ``r``'s pair may be live, so that the pair's
        queries need a value. By request a group's rows are its first ones."""
        return (r >> 1) * 2 < ((found >> 7) & 7) if request_blocks else True

    def chunks_of(total_tiles, share, shares, rounds, chunk_n):
        """How many chunks of the group's text this block takes."""
        if not request_blocks:
            total_chunks = T.ceildiv(total_tiles, chunk_n)
            return T.ceildiv(T.max(total_chunks - share, 0), shares)
        first, tiles = chunk_of(total_tiles, share, shares, rounds, chunk_n)
        return T.Select(tiles > 0, rounds, 0)

    def whole_units(tiles):
        """Tiles rounded up to whole pages of keys, so that a chunk of whole pages
        still fits ``chunk_t``."""
        return T.ceildiv(tiles, request_unit) * request_unit if request_blocks else tiles

    def chunk_of(total_tiles, chunk, shares, rounds, chunk_n):
        """The first tile of a chunk and its tiles. By request the text is split evenly,
        between pages of keys where a block has a page or more; otherwise all chunks but
        the last have ``chunk_n`` tiles."""
        if not request_blocks:
            first = chunk * chunk_n
            return first, T.min(chunk_n, total_tiles - first)
        chunks = shares * rounds
        unit = T.Select(total_tiles >= request_unit * chunks, request_unit, 1)
        units = T.ceildiv(total_tiles, unit)
        first = T.min(chunk * units // chunks * unit, total_tiles)
        return first, T.min((chunk + 1) * units // chunks * unit, total_tiles) - first

    @T.macro
    def issue_k_whole(KPool, KScale, PageTable, K_s, SFK_s, row_k, p0, tx, stage):
        raw_pg = T.alloc_var(T.int32, init=0)
        if table_width >= 1:
            lpage = T.min(p0 // page_size, table_width - 1)
            raw_pg = PageTable[row_k, lpage]
        page = T.min(T.max(raw_pg, 0), pool_pages - 1)
        pos_base = p0 % page_size
        vld_pg = (table_width >= 1) & (page >= 0) & (page < pool_pages)
        c = tx & 3
        p_a = tx >> 2
        p_b = 32 + p_a
        T.ptx_cp_async(
            T.access_ptr(K_s[stage, p_a, c * 32], "w", 32),
            T.access_ptr(KPool[page, (pos_base + p_a) * D + c * 32], "r", 32),
            32,
            predicate=vld_pg,
        )
        T.ptx_cp_async(
            T.access_ptr(K_s[stage, p_b, c * 32], "w", 32),
            T.access_ptr(KPool[page, (pos_base + p_b) * D + c * 32], "r", 32),
            32,
            predicate=vld_pg,
        )
        if tx < 16:
            T.ptx_cp_async(
                T.access_ptr(SFK_s[stage, tx * 4, 0], "w", 4),
                T.access_ptr(KScale[page, scale_word0 + pos_base + tx * 4], "r", 4),
                4,
                predicate=vld_pg,
            )
        T.ptx_commit_group()

    @T.macro
    def issue_k_partial(
        KPool, KScale, PageTable, K_s, SFK_s, row_k, p0, ext_k, tx, stage
    ):
        raw_pg = T.alloc_var(T.int32, init=0)
        if table_width >= 1:
            lpage = T.min(p0 // page_size, table_width - 1)
            raw_pg = PageTable[row_k, lpage]
        page = T.min(T.max(raw_pg, 0), pool_pages - 1)
        pos_base = p0 % page_size
        vld_pg = (table_width >= 1) & (page >= 0) & (page < pool_pages)
        c = tx & 3
        p_a = tx >> 2
        p_b = 32 + p_a
        T.ptx_cp_async(
            T.access_ptr(K_s[stage, p_a, c * 32], "w", 32),
            T.access_ptr(KPool[page, (pos_base + p_a) * D + c * 32], "r", 32),
            32,
            predicate=vld_pg & (p0 + p_a < ext_k),
        )
        T.ptx_cp_async(
            T.access_ptr(K_s[stage, p_b, c * 32], "w", 32),
            T.access_ptr(KPool[page, (pos_base + p_b) * D + c * 32], "r", 32),
            32,
            predicate=vld_pg & (p0 + p_b < ext_k),
        )
        if tx < 64:
            T.ptx_cp_async(
                T.access_ptr(SFK_s[stage, tx, 0], "w", 1),
                T.access_ptr(KScale[page, scale_word0 + pos_base + tx], "r", 1),
                1,
                predicate=vld_pg & (p0 + tx < ext_k),
            )
        T.ptx_commit_group()

    def pair_live(live, rp, check_row):
        """Whether a pair of rows holds a live one; a full group is not asked."""
        return ((live >> (rp * 2)) & 3) != 0 if check_row else True

    @T.macro
    def run_tile_stage(
        KPool,
        KScale,
        PageTable,
        K_s,
        SFK_s,
        Q_s,
        SFQ_s,
        w_reg,
        acc,
        Scores,
        bmax_smem,
        row0,
        row_k,
        live,
        p0,
        st,
        stage,
        issue_next,
        p0_next,
        tx,
        lane,
        warp,
        gid,
        t_in_q,
        src_lane_pair,
        sub_r,
        p_in_w,
        check_row,
    ):
        p_lo = warp * 16 + gid
        p_hi = warp * 16 + 8 + gid
        s = T.alloc_var(T.float32, init=0.0)

        for rp in T.unroll(R // 2):
            if pair_live(live, rp, check_row):
                T.mma_gemm_blockscaled(
                    K_s[stage, :, :],
                    Q_s[rp, :, :],
                    acc,
                    SFK_s[stage, :, :],
                    SFQ_s[rp, :, :],
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=True,
                    k_start=0,
                    sf_a_granularity_k=SF_BLOCK,
                    sf_b_granularity_k=SF_BLOCK,
                )
            if rp == (R // 2) - 1:
                if issue_next:
                    T.sync_threads()
                    issue_k_whole(
                        KPool, KScale, PageTable, K_s, SFK_s, row_k, p0_next, tx, stage
                    )

            if pair_live(live, rp, check_row):
                s = 0.0
                for ni in (0, 1, 2, 3):
                    h0 = ni * 8 + t_in_q * 2
                    w2_0 = w_reg[rp, 0, ni]
                    w2_1 = w_reg[rp, 1, ni]
                    m0 = T.call_extern(
                        "uint32",
                        "tl_relu_mul_bf16x2",
                        acc[p_lo, h0],
                        acc[p_lo, h0 + 1],
                        w2_0,
                    )
                    m1 = T.call_extern(
                        "uint32",
                        "tl_relu_mul_bf16x2",
                        acc[p_hi, h0],
                        acc[p_hi, h0 + 1],
                        w2_0,
                    )
                    m2 = T.call_extern(
                        "uint32",
                        "tl_relu_mul_bf16x2",
                        acc[p_lo, 32 + h0],
                        acc[p_lo, 32 + h0 + 1],
                        w2_1,
                    )
                    m3 = T.call_extern(
                        "uint32",
                        "tl_relu_mul_bf16x2",
                        acc[p_hi, 32 + h0],
                        acc[p_hi, 32 + h0 + 1],
                        w2_1,
                    )
                    s = T.call_extern(
                        "float32", "tl_xpose_shfl_sum", s, m0, m1, m2, m3, t_in_q
                    )
                ra = rp * 2
                if check_row:
                    r_dst = row0 + ra + sub_r
                    store_ok = (live >> (ra + sub_r)) & 1
                    T.call_extern(
                        "handle",
                        "tl_store_cs_and_bmax_u16_masked"
                        if stream_scores
                        else "tl_store_and_bmax_u16_masked",
                        s,
                        src_lane_pair,
                        sub_r,
                        lane,
                        store_ok,
                        T.address_of(
                            Scores[T.min(r_dst, rows - 1), p0 + warp * 16 + p_in_w]
                        ),
                        T.address_of(bmax_smem[ra, st * 4 + warp]),
                        T.address_of(bmax_smem[ra + 1, st * 4 + warp]),
                    )
                else:
                    T.call_extern(
                        "handle",
                        "tl_store_cs_and_bmax_u16"
                        if stream_scores
                        else "tl_store_and_bmax_u16",
                        s,
                        src_lane_pair,
                        sub_r,
                        lane,
                        T.address_of(Scores[row0 + ra + sub_r, p0 + warp * 16 + p_in_w]),
                        T.address_of(bmax_smem[ra, st * 4 + warp]),
                        T.address_of(bmax_smem[ra + 1, st * 4 + warp]),
                    )

    @T.prim_func
    def indexer_score_blockmax(
        Q: T.Tensor([rows, heads, D], fp4),
        QScale: T.Tensor([rows, heads], T.uint32),
        Weights: T.Tensor([rows, heads], T.bfloat16),
        KPool: T.StridedTensor([pool_pages, page_words * 8], [pool_stride, 1], fp4),
        KScale: T.StridedTensor(
            [pool_pages, page_words], [scale_stride, 1], T.uint32
        ),
        PageTable: T.Tensor([rows, table_width], T.int32),
        Lengths: T.Tensor([rows], T.int32),
        Active: T.Tensor([1], T.int32),
        Scores: T.Tensor([rows, width], T.bfloat16),
        BlockMax: T.Tensor([rows, n_blocks], T.bfloat16),
    ):
        with T.Kernel(*grid, threads=128) as (rb, cta):
            T.import_source(source)
            T.annotate_min_blocks_per_sm(min_blocks)
            pdl.chain()
            tx = T.get_thread_binding()
            lane = tx & 31
            warp = tx >> 5
            t_in_q = tx & 3
            gid = lane >> 2

            act = T.alloc_var(T.int32, init=T.max(Active[0], 0))
            exts_s = T.alloc_shared(
                [R + (_REQUEST_SHARE_WORDS if request_blocks else 0)], T.int32
            )
            found = T.alloc_var(
                T.int32, init=find_share(Lengths, PageTable, Active, exts_s, rb)
            )
            row0 = share_of(found, rb, cta)[0]
            share = share_of(found, rb, cta)[1]
            shares = share_of(found, rb, cta)[2]
            max_ext = T.alloc_var(T.int32, init=0)
            min_ext = T.alloc_var(T.int32, init=width)
            # A decode launch pads each request's rows, and the padding has length 0. Only live rows
            # decide whether the group shares its keys; row_k is the first of them.
            live = T.alloc_var(T.int32, init=0)
            row_k = T.alloc_var(T.int32, init=row0)
            for r in reversed(range(R)):
                rr = row0 + r
                e = T.alloc_var(T.int32, init=0)
                if in_group(found, r, rr):
                    e = extent_of(Lengths, exts_s, act, rr)
                if e > 0:
                    min_ext = T.min(min_ext, e)
                    live = live | (1 << r)
                    row_k = rr
                max_ext = T.max(max_ext, e)
                if tx == 0:
                    exts_s[r] = e

            total_tiles = T.alloc_var(T.int32, init=(max_ext + 63) >> 6)
            # Tiles a chunk: as few as spread this group's text over all its blocks. A fixed chunk leaves
            # most blocks without work until the text is ctas * chunk_t tiles long.
            rounds = T.max(T.ceildiv(whole_units(total_tiles), shares * chunk_t), 1)
            chunk_n = T.alloc_var(
                T.int32,
                init=T.min(
                    T.max(T.ceildiv(total_tiles, shares * rounds), min_chunk_t), chunk_t
                ),
            )
            num_chunks = T.alloc_var(
                T.int32, init=chunks_of(total_tiles, share, shares, rounds, chunk_n)
            )

            if num_chunks > 0:
                K_s = T.alloc_shared([2, 64, D], fp4)
                SFK_s = T.alloc_shared([2, 64, 1], T.uint32)
                Q_s = T.alloc_shared([R // 2, 64, D], fp4)
                SFQ_s = T.alloc_shared([R // 2, 64, 1], T.uint32)
                W_s = T.alloc_shared([R // 2, 64], T.bfloat16)
                bmax_smem = T.alloc_shared([R, chunk_w], T.uint16)
                q_nan_s = T.alloc_shared([1], T.uint32)
                same_k_s = T.alloc_shared([1], T.int32)

                acc = T.alloc_fragment([64, 64], T.float32)
                T.annotate_layout({acc: _score_layout_64x64()})

                q_nan_lane = T.alloc_var(T.uint32, init=0)
                for r in range(R):
                    rr = row0 + r
                    rp_l = r >> 1
                    sub_l = r & 1
                    if in_group(found, r, rr):
                        T.copy(
                            Q[rr, :, :],
                            Q_s[rp_l, sub_l * 32 : (sub_l + 1) * 32, :],
                            disable_tma=True,
                        )
                        if tx < heads:
                            qs_u = QScale[rr, tx]
                            SFQ_s[rp_l, sub_l * 32 + tx, 0] = qs_u
                            W_s[rp_l, sub_l * 32 + tx] = Weights[rr, tx]
                            q_nan_lane = q_nan_lane | (
                                ((qs_u ^ T.uint32(0xFFFFFFFF)) - T.uint32(0x01010101))
                                & qs_u
                                & T.uint32(0x80808080)
                            )
                    elif beside_live(found, r):
                        T.copy(
                            Q[row0, :, :],
                            Q_s[rp_l, sub_l * 32 : (sub_l + 1) * 32, :],
                            disable_tma=True,
                        )
                        if tx < heads:
                            SFQ_s[rp_l, sub_l * 32 + tx, 0] = T.cast(0, T.uint32)
                            W_s[rp_l, sub_l * 32 + tx] = T.cast(0.0, T.bfloat16)
                if warp == 0:
                    q_nan_w = T.warp_reduce_max(q_nan_lane)
                    if lane == 0:
                        q_nan_s[0] = q_nan_w
                T.sync_threads()
                q_any_nan = T.alloc_var(T.uint32, init=q_nan_s[0])

                w_reg = T.alloc_local([R // 2, 2, 4], T.uint32)
                for rp_w in T.unroll(R // 2):
                    for ni_w in T.unroll(4):
                        h0_w = ni_w * 8 + t_in_q * 2
                        w_reg[rp_w, 0, ni_w] = T.cast(
                            T.reinterpret(W_s[rp_w, h0_w], T.uint16), T.uint32
                        ) | (
                            T.cast(
                                T.reinterpret(W_s[rp_w, h0_w + 1], T.uint16), T.uint32
                            )
                            << 16
                        )
                        w_reg[rp_w, 1, ni_w] = T.cast(
                            T.reinterpret(W_s[rp_w, 32 + h0_w], T.uint16), T.uint32
                        ) | (
                            T.cast(
                                T.reinterpret(W_s[rp_w, 32 + h0_w + 1], T.uint16),
                                T.uint32,
                            )
                            << 16
                        )

                src_lane_pair = (
                    ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1)
                )
                sub_r = lane >> 4
                p_in_w = lane & 15
                p_lo = warp * 16 + gid
                p_hi = warp * 16 + 8 + gid

                for ch in T.serial(num_chunks):
                    chunk = share + ch * shares
                    t_chunk0 = chunk_of(total_tiles, chunk, shares, rounds, chunk_n)[0]
                    n_st = T.alloc_var(
                        T.int32,
                        init=chunk_of(total_tiles, chunk, shares, rounds, chunk_n)[1],
                    )
                    # The leading tiles that every live row holds whole and in the same pages share one
                    # read of their keys; the rest, at least the tile with the text's end, go row by row.
                    n_fast = T.alloc_var(
                        T.int32,
                        init=T.min(T.max((min_ext >> 6) - t_chunk0, 0), n_st),
                    )
                    if q_any_nan != T.uint32(0):
                        n_fast = 0
                    if (n_fast > 0) & (table_width >= 1):
                        if warp == 0:
                            my_same = T.alloc_var(T.int32, init=n_fast)
                            for st_c in T.serial(T.ceildiv(n_fast, 32)):
                                st_idx = st_c * 32 + lane
                                if st_idx < n_fast:
                                    lp_c = T.min(
                                        ((t_chunk0 + st_idx) * 64) // page_size,
                                        table_width - 1,
                                    )
                                    p_ref = PageTable[row_k, lp_c]
                                    for r_c in range(R):
                                        if ((live >> r_c) & 1) != 0:
                                            if PageTable[row0 + r_c, lp_c] != p_ref:
                                                my_same = T.min(my_same, st_idx)
                            n_same = T.warp_reduce_min(my_same)
                            if lane == 0:
                                same_k_s[0] = n_same
                        T.sync_threads()
                        n_fast = same_k_s[0]

                    if n_fast > 0:
                        if live == (1 << R) - 1:
                            issue_k_whole(
                                KPool,
                                KScale,
                                PageTable,
                                K_s,
                                SFK_s,
                                row_k,
                                t_chunk0 * 64,
                                tx,
                                0,
                            )
                            if 1 < n_fast:
                                issue_k_whole(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    row_k,
                                    (t_chunk0 + 1) * 64,
                                    tx,
                                    1,
                                )
                            n_pairs = n_fast >> 1
                            for st2 in T.serial(n_pairs):
                                st0 = st2 * 2
                                T.ptx_wait_group(1)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st0) * 64,
                                    st0,
                                    0,
                                    st0 + 2 < n_fast,
                                    (t_chunk0 + st0 + 2) * 64,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    False,
                                )
                                st1 = st0 + 1
                                if st1 + 1 < n_fast:
                                    T.ptx_wait_group(1)
                                else:
                                    T.ptx_wait_group(0)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st1) * 64,
                                    st1,
                                    1,
                                    st1 + 2 < n_fast,
                                    (t_chunk0 + st1 + 2) * 64,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    False,
                                )
                            if (n_fast & 1) != 0:
                                st_l = n_fast - 1
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st_l) * 64,
                                    st_l,
                                    0,
                                    False,
                                    0,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    False,
                                )
                        else:
                            issue_k_whole(
                                KPool,
                                KScale,
                                PageTable,
                                K_s,
                                SFK_s,
                                row_k,
                                t_chunk0 * 64,
                                tx,
                                0,
                            )
                            if 1 < n_fast:
                                issue_k_whole(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    row_k,
                                    (t_chunk0 + 1) * 64,
                                    tx,
                                    1,
                                )
                            n_pairs = n_fast >> 1
                            for st2 in T.serial(n_pairs):
                                st0 = st2 * 2
                                T.ptx_wait_group(1)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st0) * 64,
                                    st0,
                                    0,
                                    st0 + 2 < n_fast,
                                    (t_chunk0 + st0 + 2) * 64,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    True,
                                )
                                st1 = st0 + 1
                                if st1 + 1 < n_fast:
                                    T.ptx_wait_group(1)
                                else:
                                    T.ptx_wait_group(0)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st1) * 64,
                                    st1,
                                    1,
                                    st1 + 2 < n_fast,
                                    (t_chunk0 + st1 + 2) * 64,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    True,
                                )
                            if (n_fast & 1) != 0:
                                st_l = n_fast - 1
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                run_tile_stage(
                                    KPool,
                                    KScale,
                                    PageTable,
                                    K_s,
                                    SFK_s,
                                    Q_s,
                                    SFQ_s,
                                    w_reg,
                                    acc,
                                    Scores,
                                    bmax_smem,
                                    row0,
                                    row_k,
                                    live,
                                    (t_chunk0 + st_l) * 64,
                                    st_l,
                                    0,
                                    False,
                                    0,
                                    tx,
                                    lane,
                                    warp,
                                    gid,
                                    t_in_q,
                                    src_lane_pair,
                                    sub_r,
                                    p_in_w,
                                    True,
                                )
                    if n_fast < n_st:
                        T.sync_threads()
                        for st_r in T.serial(n_st - n_fast):
                            st = n_fast + st_r
                            p0 = (t_chunk0 + st) * 64
                            for r in T.unroll(R):
                                rr = row0 + r
                                ext_r = exts_s[r]
                                if (rr < rows) & (p0 < ext_r):
                                    T.sync_threads()
                                    issue_k_partial(
                                        KPool,
                                        KScale,
                                        PageTable,
                                        K_s,
                                        SFK_s,
                                        rr,
                                        p0,
                                        ext_r,
                                        tx,
                                        0,
                                    )
                                    T.ptx_wait_group(0)
                                    T.sync_threads()
                                    rp = r >> 1
                                    sub_want = r & 1
                                    ks_p = SFK_s[0, warp * 16 + (lane & 15), 0]
                                    tile_nan_s = T.alloc_var(
                                        T.uint32,
                                        init=q_any_nan
                                        | T.warp_reduce_max(
                                            (
                                                (ks_p ^ T.uint32(0xFFFFFFFF))
                                                - T.uint32(0x01010101)
                                            )
                                            & ks_p
                                            & T.uint32(0x80808080)
                                        ),
                                    )
                                    T.mma_gemm_blockscaled(
                                        K_s[0, :, :],
                                        Q_s[rp, :, :],
                                        acc,
                                        SFK_s[0, :, :],
                                        SFQ_s[rp, :, :],
                                        transpose_B=True,
                                        policy=T.GemmWarpPolicy.FullRow,
                                        clear_accum=True,
                                        k_start=0,
                                        sf_a_granularity_k=SF_BLOCK,
                                        sf_b_granularity_k=SF_BLOCK,
                                    )
                                    nan_bits_s = T.alloc_var(T.uint32, init=0)
                                    if tile_nan_s != T.uint32(0):
                                        for ni_n in (0, 1, 2, 3):
                                            h0_n = ni_n * 8 + t_in_q * 2
                                            a00 = acc[p_lo, h0_n]
                                            a01 = acc[p_lo, h0_n + 1]
                                            a10 = acc[p_hi, h0_n]
                                            a11 = acc[p_hi, h0_n + 1]
                                            a20 = acc[p_lo, 32 + h0_n]
                                            a21 = acc[p_lo, 32 + h0_n + 1]
                                            a30 = acc[p_hi, 32 + h0_n]
                                            a31 = acc[p_hi, 32 + h0_n + 1]
                                            if (
                                                (
                                                    T.reinterpret(a00, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ) | (
                                                (
                                                    T.reinterpret(a01, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ):
                                                nan_bits_s = nan_bits_s | T.uint32(1)
                                            if (
                                                (
                                                    T.reinterpret(a10, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ) | (
                                                (
                                                    T.reinterpret(a11, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ):
                                                nan_bits_s = nan_bits_s | T.uint32(2)
                                            if (
                                                (
                                                    T.reinterpret(a20, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ) | (
                                                (
                                                    T.reinterpret(a21, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ):
                                                nan_bits_s = nan_bits_s | T.uint32(4)
                                            if (
                                                (
                                                    T.reinterpret(a30, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ) | (
                                                (
                                                    T.reinterpret(a31, T.uint32)
                                                    & T.uint32(0x7FFFFFFF)
                                                )
                                                > T.uint32(0x7F800000)
                                            ):
                                                nan_bits_s = nan_bits_s | T.uint32(8)
                                        nan_bits_s = nan_bits_s | T.shfl_xor(
                                            nan_bits_s, 1, 4
                                        )
                                        nan_bits_s = nan_bits_s | T.shfl_xor(
                                            nan_bits_s, 2, 4
                                        )
                                    s_s = T.alloc_var(T.float32, init=0.0)
                                    for ni in (0, 1, 2, 3):
                                        h0 = ni * 8 + t_in_q * 2
                                        w2_0 = w_reg[rp, 0, ni]
                                        w2_1 = w_reg[rp, 1, ni]
                                        m0_s = T.call_extern(
                                            "uint32",
                                            "tl_relu_mul_bf16x2",
                                            acc[p_lo, h0],
                                            acc[p_lo, h0 + 1],
                                            w2_0,
                                        )
                                        m1_s = T.call_extern(
                                            "uint32",
                                            "tl_relu_mul_bf16x2",
                                            acc[p_hi, h0],
                                            acc[p_hi, h0 + 1],
                                            w2_0,
                                        )
                                        m2_s = T.call_extern(
                                            "uint32",
                                            "tl_relu_mul_bf16x2",
                                            acc[p_lo, 32 + h0],
                                            acc[p_lo, 32 + h0 + 1],
                                            w2_1,
                                        )
                                        m3_s = T.call_extern(
                                            "uint32",
                                            "tl_relu_mul_bf16x2",
                                            acc[p_hi, 32 + h0],
                                            acc[p_hi, 32 + h0 + 1],
                                            w2_1,
                                        )
                                        s_s = T.call_extern(
                                            "float32",
                                            "tl_xpose_shfl_sum",
                                            s_s,
                                            m0_s,
                                            m1_s,
                                            m2_s,
                                            m3_s,
                                            t_in_q,
                                        )
                                    bs_u16 = T.alloc_var(
                                        T.uint32,
                                        init=T.cast(
                                            T.reinterpret(
                                                T.cast(s_s, T.bfloat16), T.uint16
                                            ),
                                            T.uint32,
                                        ),
                                    )
                                    if tile_nan_s != T.uint32(0):
                                        if (
                                            (nan_bits_s >> t_in_q) & T.uint32(1)
                                        ) != T.uint32(0):
                                            bs_u16 = T.uint32(0x7FC0)
                                    gathered = T.shfl_sync(bs_u16, src_lane_pair, 32)
                                    ok = T.alloc_var(T.uint32, init=0)
                                    if sub_r == sub_want:
                                        j = p0 + warp * 16 + p_in_w
                                        if (j < ext_r) & (j < width):
                                            Scores[rr, j] = T.reinterpret(
                                                T.cast(gathered, T.uint16), T.bfloat16
                                            )
                                            ok = T.Select(
                                                gathered >= 0x8000,
                                                gathered ^ 0xFFFF,
                                                gathered | 0x8000,
                                            )
                                    mx = T.warp_reduce_max(ok)
                                    if lane == 0:
                                        bmax_smem[r, st * 4 + warp] = T.cast(
                                            mx, T.uint16
                                        )

                    T.sync_threads()
                    for it_f in T.serial(T.ceildiv(R * chunk_b, 128)):
                        idx = it_f * 128 + tx
                        if idx < R * chunk_b:
                            fr = idx // chunk_b
                            fb = idx % chunk_b
                            frow = row0 + fr
                            blk_id = t_chunk0 * 2 + fb
                            ext_r = exts_s[fr]
                            if (
                                (frow < rows)
                                & (fb < n_st * 2)
                                & (blk_id < ((ext_r + 31) >> 5))
                            ):
                                mx = T.alloc_var(
                                    T.uint32,
                                    init=T.max(
                                        T.cast(bmax_smem[fr, fb * 2], T.uint32),
                                        T.cast(bmax_smem[fr, fb * 2 + 1], T.uint32),
                                    ),
                                )
                                if force_last_block:
                                    if (blk_id == ((ext_r - 1) >> 5)) & (
                                        mx < 0xFF80
                                    ):
                                        mx = T.uint32(0xFF80)
                                mb = T.cast(
                                    T.Select(
                                        mx >= 0x8000, mx ^ 0x8000, mx ^ 0xFFFF
                                    ),
                                    T.uint16,
                                )
                                BlockMax[frow, blk_id] = T.reinterpret(
                                    mb, T.bfloat16
                                )
                    T.sync_threads()

    return indexer_score_blockmax


def _mxfp4_word(vals, first, scale):
    """Eight scaled values ``vals[first : first + 8]`` packed as four E2M1 bytes."""
    return T.call_extern(
        "uint32",
        "dsv41_e2m1x8",
        T.fmul(T.cast(vals[first], T.float32), scale),
        T.fmul(T.cast(vals[first + 1], T.float32), scale),
        T.fmul(T.cast(vals[first + 2], T.float32), scale),
        T.fmul(T.cast(vals[first + 3], T.float32), scale),
        T.fmul(T.cast(vals[first + 4], T.float32), scale),
        T.fmul(T.cast(vals[first + 5], T.float32), scale),
        T.fmul(T.cast(vals[first + 6], T.float32), scale),
        T.fmul(T.cast(vals[first + 7], T.float32), scale),
    )


def _mxfp4_store_group(ptr, vals, scale):
    """Quantize and store 32 values (16 packed E2M1 bytes) with a 128-bit store."""
    return T.call_extern(
        "void",
        "dsv41_store_e2m1x32",
        ptr,
        _mxfp4_word(vals, 0, scale),
        _mxfp4_word(vals, 8, scale),
        _mxfp4_word(vals, 16, scale),
        _mxfp4_word(vals, 24, scale),
    )


@tilelang.jit
def mxfp4_quantize_v41(
    paged: bool = False,
    page_size: int = 64,
    threads: int = 128,
    rope_heads: int = 0,
    rope_dim: int = 0,
    ratio: int = 1,
):
    """MXFP4-quantize ``[rows, 128]`` BF16 vectors, one thread per 32-value group.

    Each group's UE8M0 scale is ``pow2_ceil(max(amax, 6 * 2^-126) * fp32(1/6))``
    and its values round to nearest even E2M1 so index queries and keys match
    the DeepSeek-V4.1 MXFP4 quantizer specification. With ``rope_heads > 0``,
    the trailing ``rope_dim`` columns of each head are rotated in registers at
    ``Positions`` (``rope_kernel``'s GPT-J interleaved ``ieee_fmaf`` arithmetic)
    before quantization. The output is either contiguous (``Q`` ``[rows, 64]``
    packed, ``S`` ``[rows, 4]``) or, with ``paged``, written through ``Slots``
    (``[rows]`` int64; negative slots skip) into index-cache pages ``Pool``
    (``[pages, page bytes]``, any row stride).
    """
    rows, pool_pages, pool_stride = T.dynamic("rows, pool_pages, pool_stride")
    tokens, positions_max = T.dynamic("tokens, positions_max")
    groups = INDEX_DIM // SF_BLOCK
    half = SF_BLOCK // 2
    assert rope_heads == 0 or (rope_dim > 0 and rope_dim % SF_BLOCK == 0)
    start_group = groups - (rope_dim // SF_BLOCK) if rope_heads > 0 else groups
    rope_half = rope_dim // 2

    @T.macro
    def body(X, Positions, CosSin, Q, S, Slots, Pool):
        with T.Kernel(T.ceildiv(rows * groups, threads), threads=threads) as bx:
            T.import_source(_E2M1_HEADER)
            tx = T.get_thread_binding()
            g = bx * threads + tx
            row, k = g // groups, g % groups
            vals = T.alloc_local([SF_BLOCK], T.bfloat16)
            pos_l = T.alloc_local([1], T.int64)
            slot_l = T.alloc_local([1], T.int64)
            amax = T.alloc_var(T.float32)
            if row < rows:
                if rope_heads > 0:
                    if k >= start_group:
                        token = row // rope_heads
                        pos_l[0] = T.cast(
                            Positions[token] // ratio * ratio
                            if ratio > 1
                            else Positions[token],
                            T.int64,
                        )
                if paged:
                    slot_l[0] = Slots[row]
            pdl.chain()
            if row < rows:
                for i in T.serial(SF_BLOCK):
                    vals[i] = X[row, k * SF_BLOCK + i]
                if rope_heads > 0:
                    if k >= start_group:
                        pos = pos_l[0]
                        pair_base = (k - start_group) * half
                        for i in T.unroll(half):
                            first = T.cast(vals[2 * i], T.float32)
                            second = T.cast(vals[2 * i + 1], T.float32)
                            cosine = CosSin[pos, pair_base + i]
                            sine = CosSin[pos, rope_half + pair_base + i]
                            vals[2 * i] = T.cast(
                                T.ieee_fmaf(first, cosine, -(second * sine)),
                                T.bfloat16,
                            )
                            vals[2 * i + 1] = T.cast(
                                T.ieee_fmaf(first, sine, second * cosine),
                                T.bfloat16,
                            )
                amax = 6.0 * 2.0**-126
                for i in T.serial(SF_BLOCK):
                    amax = T.max(amax, T.abs(T.cast(vals[i], T.float32)))
                bits = T.reinterpret(T.fmul(amax, T.float32(1.0 / 6.0)), T.uint32)
                sf = T.cast(T.shift_right(bits, 23) & 0xFF, T.int32) + T.cast(
                    (bits & 0x7FFFFF) != 0, T.int32
                )
                scale = T.reinterpret(
                    T.cast(T.shift_left(254 - sf, 23), T.uint32), T.float32
                )
                if paged:
                    slot = slot_l[0]
                    page, token = slot // page_size, slot % page_size
                    if (slot >= 0) & (page < pool_pages):
                        _mxfp4_store_group(
                            T.address_of(
                                Pool[page, token * (INDEX_DIM // 2) + k * half]
                            ),
                            vals,
                            scale,
                        )
                        Pool[
                            page, page_size * (INDEX_DIM // 2) + token * groups + k
                        ] = T.cast(sf, T.uint8)
                else:
                    _mxfp4_store_group(
                        T.address_of(Q[row, k * half]),
                        vals,
                        scale,
                    )
                    S[row, k] = T.cast(sf, T.uint8)

    if paged:
        if rope_heads > 0:

            @T.prim_func
            def indexer_mxfp4_quantize(
                X: T.Tensor([rows, INDEX_DIM], T.bfloat16),
                Positions: T.Tensor([tokens], T.int64),
                CosSin: T.Tensor([positions_max, rope_dim], T.float32),
                Slots: T.Tensor([rows], T.int64),
                Pool: T.StridedTensor(
                    [pool_pages, page_bytes(page_size)], [pool_stride, 1], T.uint8
                ),
            ):
                body(X, Positions, CosSin, None, None, Slots, Pool)

            return indexer_mxfp4_quantize

        @T.prim_func
        def indexer_mxfp4_quantize(
            X: T.Tensor([rows, INDEX_DIM], T.bfloat16),
            Slots: T.Tensor([rows], T.int64),
            Pool: T.StridedTensor(
                [pool_pages, page_bytes(page_size)], [pool_stride, 1], T.uint8
            ),
        ):
            body(X, None, None, None, None, Slots, Pool)

        return indexer_mxfp4_quantize

    if rope_heads > 0:

        @T.prim_func
        def indexer_mxfp4_quantize(
            X: T.Tensor([rows, INDEX_DIM], T.bfloat16),
            Positions: T.Tensor([tokens], T.int64),
            CosSin: T.Tensor([positions_max, rope_dim], T.float32),
            Q: T.Tensor([rows, INDEX_DIM // 2], T.uint8),
            S: T.Tensor([rows, groups], T.uint8),
        ):
            body(X, Positions, CosSin, Q, S, None, None)

        return indexer_mxfp4_quantize

    @T.prim_func
    def indexer_mxfp4_quantize(
        X: T.Tensor([rows, INDEX_DIM], T.bfloat16),
        Q: T.Tensor([rows, INDEX_DIM // 2], T.uint8),
        S: T.Tensor([rows, groups], T.uint8),
    ):
        body(X, None, None, Q, S, None, None)

    return indexer_mxfp4_quantize


def quantize_mxfp4(x, q, scales, *, positions=None, cos_sin=None, ratio: int = 1):
    """MXFP4-quantize ``[..., 128]`` BF16 into ``q`` and ``scales``.

    ``q`` is ``[..., 64]`` packed E2M1; ``scales`` is ``[..., 4]`` UE8M0. With
    ``positions`` and ``cos_sin``, rotates the trailing ``cos_sin.shape[1]``
    columns of each head in registers before quantizing.
    """
    if x.shape[0] == 0:
        return q, scales
    if positions is not None and cos_sin is not None:
        heads = x.shape[1] if x.ndim == 3 else 1
        _make(
            quantize_call(
                rope_heads=heads, rope_dim=cos_sin.shape[1], ratio=ratio
            )
        )(
            x.reshape(-1, INDEX_DIM),
            positions,
            cos_sin,
            q.view(-1, INDEX_DIM // 2),
            scales.view(-1, INDEX_DIM // SF_BLOCK),
        )
        return q, scales
    _make(quantize_call())(
        x.reshape(-1, INDEX_DIM),
        q.view(-1, INDEX_DIM // 2),
        scales.view(-1, INDEX_DIM // SF_BLOCK),
    )
    return q, scales


def write_index_keys(keys, pool, slots, page_size):
    """Quantize ``[rows, 128]`` keys into index-cache pages at ``slots`` (-1 skips)."""
    kernel = _make(quantize_call(page_size))
    kernel(keys, slots.to(torch.int64), pool[:, : page_bytes(page_size)])


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def mxfp4_norm_rope_quantize_v41(
    eps: float,
    page_size: int = 64,
    ratio: int = 1,
    slot_dtype: str = "int64",
    shards: int = 1,
):
    """Fused (optional split-K ``shards`` reduction +) 128-column RMSNorm
    (``norm_forward``'s reduction), trailing 64-column GPT-J RoPE
    (``rope_kernel``) and paged MXFP4 key write (``mxfp4_quantize_v41(paged=True)``)
    in one launch, bit for bit."""
    from .front import ROPE_DIM, _THREADS, _VEC, _row_split

    k = _row_split(INDEX_DIM)
    assert (
        k["num_row_warps"] == 1
        and k["row_threads"] == 8
        and k["num_thread_vec"] == 2
        and ROPE_DIM == 64
    )
    kb, kt = k["block_m"], k["row_threads"]
    half = ROPE_DIM // 2
    pairs = _VEC // 2
    out_scale = 1.0
    rows, positions_max = T.dynamic("rows, positions_max")
    pool_pages, pool_stride = T.dynamic("pool_pages, pool_stride")

    @T.macro
    def body(X, Weight, Positions, CosSin, Slots, Pool):
        with T.Kernel(T.ceildiv(rows, kb), threads=_THREADS) as bx:
            T.import_source(_E2M1_HEADER)
            tid = T.get_thread_binding()
            k_sum_partial = T.alloc_fragment((kb, kt), T.float32)
            k_warp_reducer = T.alloc_reducer((kb, 1), T.float32, op="sum")
            k_warp_fragment = T.alloc_fragment((kb, 1), T.float32)
            k_sum_shared = T.alloc_shared((kb, 1), T.float32)
            k_row_partial = T.alloc_fragment((kb, kt, 1), T.float32)
            k_sum_reducer = T.alloc_reducer((kb, kt), T.float32, op="sum")
            k_sum_fragment = T.alloc_fragment((kb, kt), T.float32)
            T.annotate_layout(
                {
                    k_sum_partial: k["row_layout"],
                    k_warp_fragment: k["warp_layout"],
                    k_row_partial: k["row_reduce_layout"],
                    k_sum_fragment: k["row_layout"],
                }
            )
            k_x = T.alloc_local((k["num_thread_vec"], _VEC), T.bfloat16)
            k_y = T.alloc_local((k["num_thread_vec"], _VEC), T.bfloat16)
            acc_local = T.alloc_local((_VEC,), T.float32)
            y_fp32_local = T.alloc_local((_VEC,), T.float32)
            sum_local = T.alloc_local((2,), T.float32)
            weight_local = T.alloc_local((k["num_thread_vec"], _VEC), T.bfloat16)
            cs = T.alloc_local((_VEC,), T.float32)
            slot_local = T.alloc_local((1,), T.int64)

            row_id = tid // kt
            lane = tid % kt
            token_id = bx * kb + row_id
            for vi in T.unroll(k["num_thread_vec"]):
                token_offset = (vi * kt + lane) * _VEC
                for j in T.vectorized(_VEC):
                    weight_local[vi, j] = Weight[token_offset + j]
            if token_id < rows:
                slot_local[0] = T.cast(Slots[token_id], T.int64)
                pos = (
                    Positions[token_id] // ratio * ratio
                    if ratio > 1
                    else Positions[token_id]
                )
                for i in T.vectorized(pairs):
                    cs[i] = CosSin[pos, lane * pairs + i]
                for i in T.vectorized(pairs):
                    cs[pairs + i] = CosSin[pos, half + lane * pairs + i]
            else:
                slot_local[0] = T.int64(-1)
            pdl.chain()
            T.clear(sum_local)
            for vi in T.unroll(k["num_thread_vec"]):
                token_offset = (vi * kt + lane) * _VEC
                if token_id < rows:
                    if shards > 1:
                        for j in T.vectorized(_VEC):
                            acc_local[j] = X[0, token_id, token_offset + j]
                        for s in T.serial(1, shards):
                            for j in T.vectorized(_VEC):
                                acc_local[j] += X[s, token_id, token_offset + j]
                        for j in T.unroll(_VEC):
                            k_x[vi, j] = T.cast(acc_local[j], T.bfloat16)
                    else:
                        for j in T.vectorized(_VEC):
                            k_x[vi, j] = X[token_id, token_offset + j]
                else:
                    T.clear(k_x[vi, :])
                for j in T.vectorized(_VEC):
                    sum_local[j % 2] += T.float32(k_x[vi, j]) * T.float32(k_x[vi, j])
            k_sum_partial[row_id, lane] = sum_local[0] + sum_local[1]
            T.reducer_init(k_warp_reducer)
            for i, w, j in T.Parallel(
                kb, 1, kt, loop_layout=k["warp_reduce_layout"]
            ):
                T.reducer_update(k_warp_reducer[i, w], k_sum_partial[i, w * kt + j])
            T.finalize_reducer(k_warp_reducer, k_warp_fragment)
            if lane == 0:
                k_sum_shared[row_id, 0] = k_warp_fragment[row_id, 0]
            T.sync_threads()
            for i, j, w in T.Parallel(kb, kt, 1, loop_layout=k["row_reduce_layout"]):
                k_row_partial[i, j, w] = k_sum_shared[i, w]
            T.reducer_init(k_sum_reducer)
            for i, j, w in T.Parallel(kb, kt, 1, loop_layout=k["row_reduce_layout"]):
                T.reducer_update(k_sum_reducer[i, j], k_row_partial[i, j, w])
            T.finalize_reducer(k_sum_reducer, k_sum_fragment)

            rstd_value = T.alloc_var(
                T.float32,
                init=T.rsqrt(k_sum_fragment[row_id, lane] / INDEX_DIM + eps),
            )
            for vi in T.unroll(k["num_thread_vec"]):
                for j in T.vectorized(_VEC):
                    y_fp32_local[j] = (
                        T.float32(k_x[vi, j])
                        * rstd_value
                        * (T.float32(weight_local[vi, j]) * out_scale)
                    )
                for j in T.vectorized(_VEC):
                    k_y[vi, j] = y_fp32_local[j]

            if token_id < rows:
                for j in T.unroll(pairs):
                    first = T.cast(k_y[1, 2 * j], T.float32)
                    second = T.cast(k_y[1, 2 * j + 1], T.float32)
                    cosine = cs[j]
                    sine = cs[pairs + j]
                    k_y[1, 2 * j] = T.cast(
                        T.ieee_fmaf(first, cosine, -(second * sine)), T.bfloat16
                    )
                    k_y[1, 2 * j + 1] = T.cast(
                        T.ieee_fmaf(first, sine, second * cosine), T.bfloat16
                    )

            for vi in T.unroll(k["num_thread_vec"]):
                group = vi * 2 + (lane // 4)
                group_lane = lane % 4
                amax = T.alloc_var(T.float32, init=6.0 * 2.0**-126)
                for j in T.unroll(_VEC):
                    amax = T.max(amax, T.abs(T.cast(k_y[vi, j], T.float32)))
                amax = T.max(amax, T.shfl_xor(amax, 1))
                amax = T.max(amax, T.shfl_xor(amax, 2))
                if token_id < rows:
                    slot = slot_local[0]
                    page = slot // page_size
                    tok = slot % page_size
                    if (slot >= 0) & (page < pool_pages):
                        bits = T.reinterpret(
                            T.fmul(amax, T.float32(1.0 / 6.0)), T.uint32
                        )
                        sf = T.cast(T.shift_right(bits, 23) & 0xFF, T.int32) + T.cast(
                            (bits & 0x7FFFFF) != 0, T.int32
                        )
                        scale = T.reinterpret(
                            T.cast(T.shift_left(254 - sf, 23), T.uint32), T.float32
                        )
                        T.call_extern(
                            "void",
                            "dsv41_store_e2m1x8",
                            T.address_of(
                                Pool[
                                    page,
                                    tok * (INDEX_DIM // 2)
                                    + group * 16
                                    + group_lane * pairs,
                                ]
                            ),
                            T.fmul(T.cast(k_y[vi, 0], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 1], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 2], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 3], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 4], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 5], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 6], T.float32), scale),
                            T.fmul(T.cast(k_y[vi, 7], T.float32), scale),
                        )
                        if group_lane == 0:
                            Pool[
                                page,
                                page_size * (INDEX_DIM // 2) + tok * 4 + group,
                            ] = T.cast(sf, T.uint8)

    if shards > 1:

        @T.prim_func
        def indexer_mxfp4_quantize(
            P: T.Tensor([shards, rows, INDEX_DIM], T.float32),
            Weight: T.Tensor([INDEX_DIM], T.bfloat16),
            Positions: T.Tensor([rows], T.int64),
            CosSin: T.Tensor([positions_max, ROPE_DIM], T.float32),
            Slots: T.Tensor([rows], slot_dtype),
            Pool: T.StridedTensor(
                [pool_pages, page_bytes(page_size)], [pool_stride, 1], T.uint8
            ),
        ):
            body(P, Weight, Positions, CosSin, Slots, Pool)

        return indexer_mxfp4_quantize

    @T.prim_func
    def indexer_mxfp4_quantize(
        X: T.Tensor([rows, INDEX_DIM], T.bfloat16),
        Weight: T.Tensor([INDEX_DIM], T.bfloat16),
        Positions: T.Tensor([rows], T.int64),
        CosSin: T.Tensor([positions_max, ROPE_DIM], T.float32),
        Slots: T.Tensor([rows], slot_dtype),
        Pool: T.StridedTensor(
            [pool_pages, page_bytes(page_size)], [pool_stride, 1], T.uint8
        ),
    ):
        body(X, Weight, Positions, CosSin, Slots, Pool)

    return indexer_mxfp4_quantize


def norm_rope_write_index_keys(
    raw_keys, weight, eps: float, positions, cos_sin, pool, slots, page_size: int, ratio: int = 1
):
    """Fused (optional split-K reduction +) RMSNorm + RoPE + paged MXFP4 quantize/write
    of ``[rows, 128]`` BF16 keys or ``[shards, rows, 128]`` FP32 split-K partials."""
    if raw_keys.shape[-2] == 0:
        return
    shards = raw_keys.shape[0] if raw_keys.ndim == 3 else 1
    kernel = _make(
        norm_quantize_call(eps, page_size, ratio, slots.dtype, shards=shards)
    )
    kernel(
        raw_keys,
        weight,
        positions,
        cos_sin,
        slots,
        pool[:, : page_bytes(page_size)],
    )


def _key16(x):
    """Order-preserving uint16 key of a BF16 value, as int32."""
    bits = T.cast(T.reinterpret(x, T.uint16), T.int32)
    return T.if_then_else(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)


def _value16(key):
    """The BF16 value of an order-preserving key."""
    return T.reinterpret(
        T.cast(T.if_then_else(key >= 0x8000, key ^ 0x8000, key ^ 0xFFFF), T.uint16),
        T.bfloat16,
    )


_TOPK_THREADS = 512
_DECODE_TOPK_THREADS = 1024
_DECODE_TOPK_SINGLE_MAX_ROWS = 48
_DECODE_TOPK_MULTI_MAX_CTAS = 64
_SEGMENT_ENTRIES = _TOPK_THREADS * 8
_LONG_TOPK_MAX = CANDIDATE_BLOCKS
_LONG_SEGMENT_ENTRIES = _TOPK_THREADS * 32


def _segment_entries(topk: int) -> int:
    return _LONG_SEGMENT_ENTRIES if topk <= _LONG_TOPK_MAX else _SEGMENT_ENTRIES


def _swizzle_key_idx(idx, swizzle: bool = False):
    return (idx ^ ((idx >> 5) & 31)) if swizzle else idx


def _select_macros(threads, topk, swizzle: bool = False):
    """Radix threshold and ordered compaction over keys held in shared memory."""
    radix = 256
    steps = threads.bit_length() - 1

    @T.macro
    def block_scan(values, warp_sums, tx, n_steps, warp_offset: int = 0):
        # Inclusive scan of values[0:(1 << n_steps)] via intra-warp shuffle and warp spine.
        val = T.alloc_var(T.int32)
        prior = T.alloc_var(T.int32)
        if n_steps <= 5:
            count = 1 << n_steps
            val = T.if_then_else(tx < count, values[T.min(tx, count - 1)], 0)
            for s in T.unroll(n_steps):
                prior = T.shfl_up(val, 1 << s)
                if tx >= (1 << s):
                    val += prior
            if tx < count:
                values[tx] = val
        else:
            count = 1 << n_steps
            warps = count // 32
            warp_steps = n_steps - 5
            w_val = T.alloc_var(T.int32)
            warp_base = T.alloc_var(T.int32)
            lane = tx % 32
            warp = tx // 32
            val = T.if_then_else(tx < count, values[T.min(tx, count - 1)], 0)
            for s in T.unroll(5):
                prior = T.shfl_up(val, 1 << s)
                if lane >= (1 << s):
                    val += prior
            if (warp < warps) & (lane == 31):
                warp_sums[warp_offset + warp] = val
            T.sync_threads()
            w_val = T.if_then_else(
                lane < warps, warp_sums[warp_offset + T.min(lane, warps - 1)], 0
            )
            for s in T.unroll(warp_steps):
                prior = T.shfl_up(w_val, 1 << s)
                if lane >= (1 << s):
                    w_val += prior
            warp_base = T.if_then_else(
                warp > 0, T.shfl_sync(w_val, T.max(warp - 1, 0)), 0
            )
            if tx < count:
                values[tx] = warp_base + val

    @T.macro
    def suffix_counts(hist, scan, tx):
        # hist[b] <- number of keys whose digit is >= b; hist[radix] = 0.
        if tx < radix:
            scan[tx] = hist[radix - 1 - tx]
        T.sync_threads()
        if threads >= 512:
            block_scan(scan, scan, tx, 8, warp_offset=256)
        else:
            warp_sums = T.alloc_shared([32], T.int32)
            block_scan(scan, warp_sums, tx, 8, warp_offset=0)
        if tx < radix:
            hist[radix - 1 - tx] = scan[tx]
        if tx == 0:
            hist[radix] = 0
        T.sync_threads()

    @T.macro
    def threshold(keys, n, tx, hist, scan, params):
        """Top ``topk`` of keys[0:n]: params[0] <- threshold, params[1] <- ties kept."""
        key = T.alloc_var(T.int32)
        if tx < radix + 1:
            hist[tx] = 0
        if tx == 0:
            params[2] = 0
            params[3] = 0
        T.sync_threads()
        for i in T.serial(T.ceildiv(n, threads)):
            if i * threads + tx < n:
                key = T.cast(keys[_swizzle_key_idx(i * threads + tx, swizzle)], T.int32)
                if key > _KEY_NEG_INF:
                    T.atomic_add(hist[key >> 8], 1)
        T.sync_threads()
        suffix_counts(hist, scan, tx)
        if tx < radix:  # noqa: SIM102 - the guard keeps hist[tx + 1] in bounds; TIR & is not short-circuit
            if (hist[tx] >= topk) & (hist[tx + 1] < topk):
                params[2] = tx
        T.sync_threads()
        hi = T.alloc_var(T.int32)
        above = T.alloc_var(T.int32)
        selectable = T.alloc_var(T.int32)
        hi = params[2]
        above = hist[hi + 1]
        selectable = hist[0]
        T.sync_threads()
        if tx < radix + 1:
            hist[tx] = 0
        T.sync_threads()
        for i in T.serial(T.ceildiv(n, threads)):
            if i * threads + tx < n:
                key = T.cast(keys[_swizzle_key_idx(i * threads + tx, swizzle)], T.int32)
                if (key > _KEY_NEG_INF) & ((key >> 8) == hi):
                    T.atomic_add(hist[key & 0xFF], 1)
        T.sync_threads()
        suffix_counts(hist, scan, tx)
        if tx < radix:  # noqa: SIM102 - the guard keeps hist[tx + 1] in bounds
            if (above + hist[tx] >= topk) & (above + hist[tx + 1] < topk):
                params[3] = tx
        T.sync_threads()
        if tx == 0:
            if selectable <= topk:
                # Everything selectable survives.
                params[0] = _KEY_NEG_INF + 1
                params[1] = selectable
            else:
                params[0] = (hi << 8) | params[3]
                params[1] = topk - above - hist[params[3] + 1]
        T.sync_threads()

    @T.macro
    def compact(keys, per, tx, scan, params, sel_idx, sel_key, n=None, warp_sums=None):
        """Write the selected indices and keys to sel_idx/sel_key in index order.

        Ties at the threshold keep the lowest indices. Each thread owns
        keys[tx * own : (tx + 1) * own], where ``own`` is ``per``, or with an
        active count ``n`` the ``ceil(n / threads)`` that spreads keys[0:n]
        over every thread. Leaves the selected count in scan[threads - 1].
        """
        key = T.alloc_var(T.int32)
        n_gt = T.alloc_var(T.int32)
        n_eq = T.alloc_var(T.int32)
        sel_eq = T.alloc_var(T.int32)
        out_pos = T.alloc_var(T.int32)
        taken = T.alloc_var(T.int32)
        thr = T.alloc_var(T.int32)
        need = T.alloc_var(T.int32)
        thr = params[0]
        need = params[1]
        n_gt = 0
        n_eq = 0
        own = per if n is None else T.ceildiv(n, threads)
        if n is None or tx * own < n:
            for v in T.serial(own):
                if n is None or tx * own + v < n:
                    key = T.cast(keys[_swizzle_key_idx(tx * own + v, swizzle)], T.int32)
                    if key > thr:
                        n_gt += 1
                    elif key == thr:
                        n_eq += 1
        if warp_sums is None:
            warp_sums = T.alloc_shared([32], T.int32)
        if per * threads < 32768:
            # One scan of packed (ties << 16 | above) counts: the ties kept before
            # this thread are min(need, ties before it), so out_pos needs no
            # second scan. Both fields stay below 2**15.
            scan[tx] = (n_eq << 16) | n_gt
            T.sync_threads()
            block_scan(scan, warp_sums, tx, steps)
            eq_before = T.alloc_var(T.int32)
            gt_before = T.alloc_var(T.int32)
            eq_before = (scan[tx] >> 16) - n_eq
            gt_before = (scan[tx] & 0xFFFF) - n_gt
            sel_eq = T.max(T.min(need - eq_before, n_eq), 0)
            out_pos = gt_before + T.min(T.max(need, 0), eq_before)
            T.sync_threads()
            if tx == threads - 1:
                scan[tx] = gt_before + n_gt + T.min(T.max(need, 0), eq_before + n_eq)
        else:
            scan[tx] = n_eq
            T.sync_threads()
            block_scan(scan, warp_sums, tx, steps)
            sel_eq = T.max(T.min(need - (scan[tx] - n_eq), n_eq), 0)
            T.sync_threads()
            scan[tx] = n_gt + sel_eq
            T.sync_threads()
            block_scan(scan, warp_sums, tx, steps)
            out_pos = scan[tx] - n_gt - sel_eq
        taken = 0
        if (n_gt > 0) | (sel_eq > 0):
            for v in T.serial(own):
                if n is None or tx * own + v < n:
                    key = T.cast(keys[_swizzle_key_idx(tx * own + v, swizzle)], T.int32)
                    if (key > thr) | ((key == thr) & (taken < sel_eq)):
                        if key == thr:
                            taken += 1
                        sel_idx[out_pos] = tx * own + v
                        sel_key[out_pos] = T.cast(key, sel_key.dtype)
                        out_pos += 1
        T.sync_threads()

    return threshold, compact


def _final_writer(threads, topk, group):
    @T.macro
    def write_final(
        Indices, Values, Counts, Gather, row, extent, valid, entry, value, params
    ):
        """Write the selected entries (``entry(slot)`` where ``valid(slot)``), ``-1`` padded.

        Grouped entries are block ids; ``Counts`` receives their positions below
        ``extent``. ``Gather`` (candidate rows) holds candidate block ids:
        entry ``e`` is position ``Gather[e // CANDIDATE_BLOCK] * CANDIDATE_BLOCK +
        e % CANDIDATE_BLOCK``.
        """
        tx = T.get_thread_binding()
        count = T.alloc_var(T.int32)
        count = 0
        for i in T.serial(T.ceildiv(topk, threads)):
            slot = i * threads + tx
            if slot < topk:
                if valid(slot):
                    e = entry(slot)
                    Values[row, slot] = value(slot)
                    if Gather is not None:
                        Indices[row, slot] = (
                            Gather[row, e // CANDIDATE_BLOCK] * CANDIDATE_BLOCK
                            + e % CANDIDATE_BLOCK
                        )
                    else:
                        Indices[row, slot] = e
                    if group > 1:
                        count += T.min(group, extent - e * group)
                else:
                    Values[row, slot] = -T.infinity(T.bfloat16)
                    Indices[row, slot] = -1
        if Counts is not None:
            T.sync_threads()
            if tx == 0:
                params[0] = 0
            T.sync_threads()
            T.atomic_add(params[0], count)
            T.sync_threads()
            if tx == 0:
                Counts[row] = params[0]

    @T.macro
    def write_empty_final(Indices, Values, Counts, row):
        tx = T.get_thread_binding()
        for i in T.serial(T.ceildiv(topk, threads)):
            slot = i * threads + tx
            if slot < topk:
                Values[row, slot] = -T.infinity(T.bfloat16)
                Indices[row, slot] = -1
        if Counts is not None:
            if tx == 0:
                Counts[row] = 0

    return write_final, write_empty_final


_KEY_LOAD_HEADER = r"""
// Order-preserving uint16 keys of a dense segment's BF16 scores into the swizzled key buffer:
// the same key in the same slot as the scalar loop, read eight scores per 16-byte load.
template <int THREADS>
__device__ __forceinline__ void __tl_load_keys16(
    const bfloat16_t* __restrict__ row_scores,
    uint16_t* __restrict__ keys,
    int seg_start,
    int n_active
) {
    int tx = threadIdx.x;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row_scores) + seg_start;
    int full = ((reinterpret_cast<uintptr_t>(src) & 15) == 0) ? (n_active & ~7) : 0;
    for (int base = tx * 8; base < full; base += THREADS * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(src + base);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t bits = (w[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
            uint32_t key = (bits >= 0x8000u) ? (bits ^ 0xFFFFu) : (bits | 0x8000u);
            int idx = base + k;
            keys[idx ^ ((idx >> 5) & 31)] = (uint16_t)key;
        }
    }
    for (int j = full + tx; j < n_active; j += THREADS) {
        uint32_t bits = src[j];
        uint32_t key = (bits >= 0x8000u) ? (bits ^ 0xFFFFu) : (bits | 0x8000u);
        keys[j ^ ((j >> 5) & 31)] = (uint16_t)key;
    }
}
"""


_GROUP8_LOAD_HEADER = r"""
// Vectorized 16-byte (8 BF16) group-8 block-max key loader for candidate-block top-k:
// each thread reads one aligned 8-token block per uint4 load and stores its max key16
// (forcing 0xFF80 on the last visible block) into the swizzled shared-memory buffer.
template <int THREADS>
__device__ __forceinline__ void __tl_load_group8_keys16(
    const bfloat16_t* __restrict__ row_scores,
    uint16_t* __restrict__ keys,
    int seg_start,
    int n_active,
    int extent,
    int width
) {
    int tx = threadIdx.x;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row_scores);
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15) == 0) && ((width & 7) == 0);
    int last_blk = (extent - 1) >> 3;
    for (int j = tx; j < n_active; j += THREADS) {
        int blk = seg_start + j;
        int base = blk << 3;
        uint32_t best = 0u;
        if (blk == last_blk) {
            best = 0xFF80u;
        } else if (aligned && (base + 8) <= extent && (base + 8) <= width) {
            uint4 v = *reinterpret_cast<const uint4*>(src + base);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t bits = (w[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
                uint32_t key = (bits >= 0x8000u) ? (bits ^ 0xFFFFu) : (bits | 0x8000u);
                if (key > best) best = key;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (base + k < extent) {
                    int p = base + k;
                    if (p >= width) p = width - 1;
                    uint32_t bits = src[p];
                    uint32_t key = (bits >= 0x8000u) ? (bits ^ 0xFFFFu) : (bits | 0x8000u);
                    if (key > best) best = key;
                }
            }
        }
        keys[j ^ ((j >> 5) & 31)] = (uint16_t)best;
    }
}
"""


_GATHER_LOAD_HEADER = r"""
// Vectorized 16-byte (8 BF16) gather loaders for block-max and candidate-block top-k.
__device__ __forceinline__ uint32_t __tl_bf16_bits_to_key16(uint32_t bits) {
    return (bits >= 0x8000u) ? (bits ^ 0xFFFFu) : (bits | 0x8000u);
}

template <int THREADS>
__device__ __forceinline__ void __tl_load_gather_keys16(
    const bfloat16_t* __restrict__ row_scores,
    const int* __restrict__ row_gather,
    uint16_t* __restrict__ keys,
    int seg_start,
    int n_active,
    int width
) {
    int tx = threadIdx.x;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row_scores);
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15) == 0) && ((width & 7) == 0);
    int n_blks = (n_active + 7) >> 3;
    int g0 = seg_start >> 3;
    for (int b = tx; b < n_blks; b += THREADS) {
        int blk = row_gather[g0 + b];
        int j0 = b << 3;
        if (blk >= 0) {
            int pos0 = blk << 3;
            if (aligned && (pos0 + 8) <= width && (j0 + 8) <= n_active) {
                uint4 v = *reinterpret_cast<const uint4*>(src + pos0);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int idx = j0 + k;
                    if (idx < n_active) {
                        uint32_t bits = (w[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
                        keys[idx ^ ((idx >> 5) & 31)] = (uint16_t)__tl_bf16_bits_to_key16(bits);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int idx = j0 + k;
                    if (idx < n_active) {
                        int p = pos0 + k;
                        if (p >= width) p = width - 1;
                        keys[idx ^ ((idx >> 5) & 31)] = (uint16_t)__tl_bf16_bits_to_key16(src[p]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int idx = j0 + k;
                if (idx < n_active) keys[idx ^ ((idx >> 5) & 31)] = 0u;
            }
        }
    }
}

template <int THREADS>
__device__ __forceinline__ void __tl_load_gather32_group1(
    const bfloat16_t* __restrict__ row_scores,
    const int* __restrict__ row_super,
    uint16_t* __restrict__ keys,
    int n_super,
    int extent,
    int width
) {
    int tx = threadIdx.x;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row_scores);
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15) == 0) && ((width & 7) == 0);
    int n_chunks = n_super << 2;
    for (int c = tx; c < n_chunks; c += THREADS) {
        int sb = row_super[c >> 2];
        int base = (sb << 5) + ((c & 3) << 3);
        int j0 = c << 3;
        if (sb >= 0 && base < extent) {
            if (aligned && (base + 8) <= width) {
                uint4 v = *reinterpret_cast<const uint4*>(src + base);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int idx = j0 + k;
                    uint32_t key = 0u;
                    if (base + k < extent) {
                        uint32_t bits = (w[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
                        key = __tl_bf16_bits_to_key16(bits);
                    }
                    keys[idx ^ ((idx >> 5) & 31)] = (uint16_t)key;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int idx = j0 + k;
                    uint32_t key = 0u;
                    if (base + k < extent) {
                        int p = base + k;
                        if (p >= width) p = width - 1;
                        key = __tl_bf16_bits_to_key16(src[p]);
                    }
                    keys[idx ^ ((idx >> 5) & 31)] = (uint16_t)key;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int idx = j0 + k;
                keys[idx ^ ((idx >> 5) & 31)] = 0u;
            }
        }
    }
}

template <int THREADS>
__device__ __forceinline__ void __tl_load_gather32_group8(
    const bfloat16_t* __restrict__ row_scores,
    const int* __restrict__ row_super,
    uint16_t* __restrict__ keys,
    int n_super,
    int extent,
    int width
) {
    int tx = threadIdx.x;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row_scores);
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15) == 0) && ((width & 7) == 0);
    int n_active = n_super << 2;
    int last_blk = (extent - 1) >> 3;
    for (int j = tx; j < n_active; j += THREADS) {
        int sb = row_super[j >> 2];
        int blk = (sb << 2) + (j & 3);
        int base = blk << 3;
        uint32_t best = 0u;
        if (sb >= 0 && base < extent) {
            if (blk == last_blk) {
                best = 0xFF80u;
            } else if (aligned && (base + 8) <= width) {
                uint4 v = *reinterpret_cast<const uint4*>(src + base);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t bits = (w[k >> 1] >> ((k & 1) * 16)) & 0xFFFFu;
                    uint32_t key = __tl_bf16_bits_to_key16(bits);
                    if (key > best) best = key;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (base + k < extent) {
                        int p = base + k;
                        if (p >= width) p = width - 1;
                        uint32_t key = __tl_bf16_bits_to_key16(src[p]);
                        if (key > best) best = key;
                    }
                }
            }
        }
        keys[j ^ ((j >> 5) & 31)] = (uint16_t)best;
    }
}
"""


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}
)
def indexer_topk_segment_v41(
    width: int,
    topk: int = INDEX_TOPK,
    group: int = 1,
    final: bool = True,
    candidates: bool = False,
    threads: int = _TOPK_THREADS,
    gather_scores: bool = False,
    extent_div: int = 1,
):
    """Stage 1: the exact top-``topk`` of each segment of a row.

    Inputs: ``Scores`` (``[rows, width]`` BF16), ``Lengths`` (``[rows]`` int32)
    and, unless ``candidates`` or ``gather_scores``, ``Active`` (``[1]`` int32):
    a row selects from its first ``min(Lengths, Active, width)`` positions. With
    ``group > 1`` an entry is a block of ``group`` positions keyed by its
    maximum; the block holding the last position always ranks first.

    ``final`` (one segment per row) writes ``Indices`` (``[rows, topk]`` int32
    ascending positions, or block ids with ``group > 1``, ``-1`` padded) and
    ``Values`` (``[rows, topk]`` BF16); ``candidates`` and ``gather_scores`` map
    entries through ``Gather`` (block ids), with ``gather_scores`` reading dense
    ``Scores`` at the gathered block positions, and ``group > 1`` also writes
    ``Counts`` (``[rows]`` positions kept). Otherwise it writes each live
    segment's winners, in entry order, to ``WorkValues`` / ``WorkEntries``
    (``[rows, segments * topk]``, ``-1`` padded); segments past a row's extent
    are left unwritten.
    """
    assert not ((candidates or gather_scores) and group > 1), (
        "candidate rows select positions, not blocks"
    )
    rows = T.dynamic("rows")
    entries = (
        CANDIDATE_BLOCKS * CANDIDATE_BLOCK
        if gather_scores
        else tilelang.cdiv(width, group)
    )
    segment = _segment_entries(topk)
    key_dtype = T.uint16 if topk <= _LONG_TOPK_MAX else T.int32
    swizzle = topk <= _LONG_TOPK_MAX
    if swizzle:
        assert segment % 32 == 0, (
            "_swizzle_key_idx requires 32-element aligned shared-memory key capacity"
        )
    segments = tilelang.cdiv(entries, segment)
    assert not final or segments == 1, "a final segment must cover the row"
    per = segment // threads
    # Dense uint16 keys load eight scores a thread at a time (``__tl_load_keys16``).
    vector_keys = group == 1 and not gather_scores and swizzle
    vector_group8 = group == 8 and not gather_scores and swizzle and width % 8 == 0
    vector_gather_keys = (
        gather_scores
        and group == 1
        and swizzle
        and CANDIDATE_BLOCK == 8
        and width % CANDIDATE_BLOCK == 0
        and segment % CANDIDATE_BLOCK == 0
    )
    threshold, compact = _select_macros(threads, topk, swizzle)
    write_final, write_empty_final = _final_writer(threads, topk, group)

    @T.macro
    def select_segment(
        Scores, Gather, extent, row, seg, keys, hist, scan, params, sel_idx, sel_key
    ):
        tx = T.get_thread_binding()
        best = T.alloc_var(T.int32)
        n_entries = T.ceildiv(extent, group)
        n_active = T.min(segment, T.max(n_entries - seg * segment, 0))
        if vector_keys:
            T.call_extern(
                "handle",
                f"__tl_load_keys16<{threads}>",
                T.address_of(Scores[row, 0]),
                T.address_of(keys[0]),
                seg * segment,
                n_active,
            )
        elif vector_group8:
            T.call_extern(
                "handle",
                f"__tl_load_group8_keys16<{threads}>",
                T.address_of(Scores[row, 0]),
                T.address_of(keys[0]),
                seg * segment,
                n_active,
                extent,
                width,
            )
        elif vector_gather_keys:
            T.call_extern(
                "handle",
                f"__tl_load_gather_keys16<{threads}>",
                T.address_of(Scores[row, 0]),
                T.address_of(Gather[row, 0]),
                T.address_of(keys[0]),
                seg * segment,
                n_active,
                width,
            )
        else:
            for i in T.serial(T.ceildiv(n_active, threads)):
                j = i * threads + tx
                if j < n_active:
                    e = seg * segment + j
                    if gather_scores:
                        blk = Gather[row, e // CANDIDATE_BLOCK]
                        pos = blk * CANDIDATE_BLOCK + e % CANDIDATE_BLOCK
                        keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                            T.if_then_else(
                                blk >= 0,
                                _key16(Scores[row, T.min(T.max(pos, 0), width - 1)]),
                                0,
                            ),
                            key_dtype,
                        )
                    elif group == 1:
                        keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                            _key16(Scores[row, T.min(e, width - 1)]), key_dtype
                        )
                    else:
                        best = 0
                        for o in T.serial(group):
                            if e * group + o < extent:
                                best = T.max(
                                    best,
                                    _key16(Scores[row, T.min(e * group + o, width - 1)]),
                                )
                        # The block holding the last visible position always survives.
                        keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                            T.if_then_else(e == (extent - 1) // group, 0xFF80, best),
                            key_dtype,
                        )
        T.sync_threads()
        threshold(keys, n_active, tx, hist, scan, params)
        compact(keys, per, tx, scan, params, sel_idx, sel_key, n_active, warp_sums=hist)

    @T.macro
    def body(
        Scores,
        Lengths,
        Active,
        Gather,
        Indices,
        Values,
        Counts,
        WorkValues,
        WorkEntries,
    ):
        with T.Kernel(segments, rows, threads=threads) as (seg, row):
            if vector_keys:
                T.import_source(_KEY_LOAD_HEADER)
            elif vector_group8:
                T.import_source(_GROUP8_LOAD_HEADER)
            elif vector_gather_keys:
                T.import_source(_GATHER_LOAD_HEADER)
            pdl.chain()
            tx = T.get_thread_binding()
            keys = T.alloc_shared([segment], key_dtype)
            hist = T.alloc_shared([257], T.int32)
            scan = T.alloc_shared([threads], T.int32)
            params = T.alloc_shared([4], T.int32)
            sel_idx = T.alloc_shared([topk], T.int32)
            sel_key = T.alloc_shared([topk], key_dtype)
            extent = _row_extent(
                Lengths,
                Active,
                row,
                entries if gather_scores else width,
                extent_div=extent_div,
            )
            if final:
                if extent > 0:
                    select_segment(
                        Scores,
                        Gather,
                        extent,
                        row,
                        0,
                        keys,
                        hist,
                        scan,
                        params,
                        sel_idx,
                        sel_key,
                    )
                    total = scan[threads - 1]
                    write_final(
                        Indices,
                        Values,
                        Counts,
                        Gather,
                        row,
                        extent,
                        lambda slot: slot < total,
                        lambda slot: sel_idx[slot],
                        lambda slot: _value16(T.cast(sel_key[slot], T.int32)),
                        params,
                    )
                else:
                    write_empty_final(Indices, Values, Counts, row)
            elif seg * segment < T.ceildiv(extent, group):
                # Segments past the row's extent hold nothing; the merges skip them.
                select_segment(
                    Scores,
                    Gather,
                    extent,
                    row,
                    seg,
                    keys,
                    hist,
                    scan,
                    params,
                    sel_idx,
                    sel_key,
                )
                total = scan[threads - 1]
                for i in T.serial(T.ceildiv(topk, threads)):
                    slot = i * threads + tx
                    if slot < topk:
                        if slot < total:
                            WorkValues[row, seg * topk + slot] = _value16(
                                T.cast(sel_key[slot], T.int32)
                            )
                            WorkEntries[row, seg * topk + slot] = (
                                seg * segment + sel_idx[slot]
                            )
                        else:
                            WorkValues[row, seg * topk + slot] = -T.infinity(T.bfloat16)
                            WorkEntries[row, seg * topk + slot] = -1

    if not final:
        if candidates:

            @T.prim_func
            def indexer_topk_segment(
                Scores: T.Tensor([rows, width], T.bfloat16),
                Lengths: T.Tensor([rows], T.int32),
                WorkValues: T.Tensor([rows, segments * topk], T.bfloat16),
                WorkEntries: T.Tensor([rows, segments * topk], T.int32),
            ):
                body(
                    Scores,
                    Lengths,
                    None,
                    None,
                    None,
                    None,
                    None,
                    WorkValues,
                    WorkEntries,
                )

            return indexer_topk_segment

        @T.prim_func
        def indexer_topk_segment(
            Scores: T.Tensor([rows, width], T.bfloat16),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            WorkValues: T.Tensor([rows, segments * topk], T.bfloat16),
            WorkEntries: T.Tensor([rows, segments * topk], T.int32),
        ):
            body(
                Scores, Lengths, Active, None, None, None, None, WorkValues, WorkEntries
            )

        return indexer_topk_segment

    if candidates or gather_scores:
        gather_cols = (
            CANDIDATE_BLOCKS if gather_scores else width // CANDIDATE_BLOCK
        )

        @T.prim_func
        def indexer_topk_segment(
            Scores: T.Tensor([rows, width], T.bfloat16),
            Lengths: T.Tensor([rows], T.int32),
            Gather: T.Tensor([rows, gather_cols], T.int32),
            Indices: T.Tensor([rows, topk], T.int32),
            Values: T.Tensor([rows, topk], T.bfloat16),
        ):
            body(Scores, Lengths, None, Gather, Indices, Values, None, None, None)

        return indexer_topk_segment

    if group > 1:

        @T.prim_func
        def indexer_topk_segment(
            Scores: T.Tensor([rows, width], T.bfloat16),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Indices: T.Tensor([rows, topk], T.int32),
            Values: T.Tensor([rows, topk], T.bfloat16),
            Counts: T.Tensor([rows], T.int32),
        ):
            body(Scores, Lengths, Active, None, Indices, Values, Counts, None, None)

        return indexer_topk_segment

    @T.prim_func
    def indexer_topk_segment(
        Scores: T.Tensor([rows, width], T.bfloat16),
        Lengths: T.Tensor([rows], T.int32),
        Active: T.Tensor([1], T.int32),
        Indices: T.Tensor([rows, topk], T.int32),
        Values: T.Tensor([rows, topk], T.bfloat16),
    ):
        body(Scores, Lengths, Active, None, Indices, Values, None, None, None)

    return indexer_topk_segment


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}
)
def indexer_topk_merge_v41(
    width: int,
    topk: int = INDEX_TOPK,
    group: int = 1,
    lists: int = 2,
    span: int = _SEGMENT_ENTRIES,
    fan_in: int = 16,
    candidates: bool = False,
    threads: int = _TOPK_THREADS,
    extent_div: int = 1,
):
    """Merge winner lists: the exact top-``topk`` of every ``fan_in`` lists.

    Input list ``l`` of a row holds the winners, in ascending entry order, of
    entries ``[l * span, (l + 1) * span)``; lists past the row's extent
    (``Lengths`` and ``Active`` as in ``indexer_topk_segment_v41``) are never
    read. One output list leaves each group of ``fan_in`` inputs, again in
    entry order, so ties keep the lowest positions at every level exactly as
    a one-pass selection would. With one group the merge is final and writes
    ``Indices``, ``Values`` (and ``Counts``) like the final segment kernel;
    otherwise it writes ``OutValues`` / ``OutEntries`` (``[rows, groups *
    topk]``), leaving groups past the extent unwritten.
    """
    assert not (candidates and group > 1), "candidate rows select positions, not blocks"
    rows = T.dynamic("rows")
    groups = tilelang.cdiv(lists, fan_in)
    final = groups == 1
    n = min(lists, fan_in) * topk
    n_pad = tilelang.cdiv(n, threads) * threads
    per = n_pad // threads
    key_dtype = T.uint16 if topk <= _LONG_TOPK_MAX else T.int32
    key_bytes = 2 if topk <= _LONG_TOPK_MAX else 4
    swizzle = topk <= _LONG_TOPK_MAX
    assert n_pad * key_bytes <= 64 * 1024, (
        f"{n} merge keys exceed shared memory; lower fan_in"
    )
    threshold, compact = _select_macros(threads, topk, swizzle)
    write_final, write_empty_final = _final_writer(threads, topk, group)

    @T.macro
    def body(WorkValues, WorkEntries, Lengths, Active, Gather, Indices, Values, Counts):
        with T.Kernel(groups, rows, threads=threads) as (g, row):
            pdl.chain()
            tx = T.get_thread_binding()
            keys = T.alloc_shared([n_pad], key_dtype)
            hist = T.alloc_shared([257], T.int32)
            scan = T.alloc_shared([threads], T.int32)
            params = T.alloc_shared([4], T.int32)
            sel_idx = T.alloc_shared([topk], T.int32)
            sel_key = T.alloc_shared([topk], key_dtype)
            extent = _row_extent(Lengths, Active, row, width, extent_div=extent_div)
            live = T.min(
                T.ceildiv(T.ceildiv(extent, group), span), lists
            )  # input lists with entries
            base = g * fan_in * topk
            group_live = T.min(T.max(live - g * fan_in, 0), fan_in)
            if group_live <= 0:
                if final:
                    write_empty_final(Indices, Values, Counts, row)
            elif group_live == 1:
                # A single live input list is already sorted by ascending entry index
                # with -1 / -inf padding; forward it without radix selection.
                if final:
                    write_final(
                        Indices,
                        Values,
                        Counts,
                        Gather,
                        row,
                        extent,
                        lambda slot: WorkEntries[row, base + slot] >= 0,
                        lambda slot: WorkEntries[row, base + slot],
                        lambda slot: WorkValues[row, base + slot],
                        params,
                    )
                else:
                    for i in T.serial(T.ceildiv(topk, threads)):
                        slot = i * threads + tx
                        if slot < topk:
                            Values[row, g * topk + slot] = WorkValues[row, base + slot]
                            Indices[row, g * topk + slot] = WorkEntries[
                                row, base + slot
                            ]
            else:
                n_active = group_live * topk
                for i in T.serial(T.ceildiv(n_active, threads)):
                    j = i * threads + tx
                    if j < n_active:
                        c = base + j
                        keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                            T.if_then_else(
                                WorkEntries[row, c] >= 0,
                                _key16(WorkValues[row, c]),
                                0,
                            ),
                            key_dtype,
                        )
                T.sync_threads()
                threshold(keys, n_active, tx, hist, scan, params)
                compact(
                    keys,
                    per,
                    tx,
                    scan,
                    params,
                    sel_idx,
                    sel_key,
                    n_active,
                    warp_sums=hist,
                )
                total = scan[threads - 1]
                if final:
                    write_final(
                        Indices,
                        Values,
                        Counts,
                        Gather,
                        row,
                        extent,
                        lambda slot: slot < total,
                        lambda slot: WorkEntries[row, sel_idx[slot]],
                        lambda slot: _value16(T.cast(sel_key[slot], T.int32)),
                        params,
                    )
                else:
                    for i in T.serial(T.ceildiv(topk, threads)):
                        slot = i * threads + tx
                        if slot < topk:
                            if slot < total:
                                Values[row, g * topk + slot] = _value16(
                                    T.cast(sel_key[slot], T.int32)
                                )
                                Indices[row, g * topk + slot] = WorkEntries[
                                    row, base + sel_idx[slot]
                                ]
                            else:
                                Values[row, g * topk + slot] = -T.infinity(T.bfloat16)
                                Indices[row, g * topk + slot] = -1

    if not final:
        if candidates:

            @T.prim_func
            def indexer_topk_merge(
                WorkValues: T.Tensor([rows, lists * topk], T.bfloat16),
                WorkEntries: T.Tensor([rows, lists * topk], T.int32),
                Lengths: T.Tensor([rows], T.int32),
                OutValues: T.Tensor([rows, groups * topk], T.bfloat16),
                OutEntries: T.Tensor([rows, groups * topk], T.int32),
            ):
                body(
                    WorkValues,
                    WorkEntries,
                    Lengths,
                    None,
                    None,
                    OutEntries,
                    OutValues,
                    None,
                )

            return indexer_topk_merge

        @T.prim_func
        def indexer_topk_merge(
            WorkValues: T.Tensor([rows, lists * topk], T.bfloat16),
            WorkEntries: T.Tensor([rows, lists * topk], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            OutValues: T.Tensor([rows, groups * topk], T.bfloat16),
            OutEntries: T.Tensor([rows, groups * topk], T.int32),
        ):
            body(
                WorkValues,
                WorkEntries,
                Lengths,
                Active,
                None,
                OutEntries,
                OutValues,
                None,
            )

        return indexer_topk_merge

    if candidates:

        @T.prim_func
        def indexer_topk_merge(
            WorkValues: T.Tensor([rows, lists * topk], T.bfloat16),
            WorkEntries: T.Tensor([rows, lists * topk], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Gather: T.Tensor([rows, width // CANDIDATE_BLOCK], T.int32),
            Indices: T.Tensor([rows, topk], T.int32),
            Values: T.Tensor([rows, topk], T.bfloat16),
        ):
            body(WorkValues, WorkEntries, Lengths, None, Gather, Indices, Values, None)

        return indexer_topk_merge

    if group > 1:

        @T.prim_func
        def indexer_topk_merge(
            WorkValues: T.Tensor([rows, lists * topk], T.bfloat16),
            WorkEntries: T.Tensor([rows, lists * topk], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Indices: T.Tensor([rows, topk], T.int32),
            Values: T.Tensor([rows, topk], T.bfloat16),
            Counts: T.Tensor([rows], T.int32),
        ):
            body(
                WorkValues, WorkEntries, Lengths, Active, None, Indices, Values, Counts
            )

        return indexer_topk_merge

    @T.prim_func
    def indexer_topk_merge(
        WorkValues: T.Tensor([rows, lists * topk], T.bfloat16),
        WorkEntries: T.Tensor([rows, lists * topk], T.int32),
        Lengths: T.Tensor([rows], T.int32),
        Active: T.Tensor([1], T.int32),
        Indices: T.Tensor([rows, topk], T.int32),
        Values: T.Tensor([rows, topk], T.bfloat16),
    ):
        body(WorkValues, WorkEntries, Lengths, Active, None, Indices, Values, None)

    return indexer_topk_merge


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}
)
def indexer_topk_gather32_v41(
    width: int,
    topk: int = INDEX_TOPK,
    group: int = 1,
    super_size: int = _BLOCKMAX_BLOCK,
    threads: int = _TOPK_THREADS,
):
    """Exact single-pass top-``topk`` gathered from ``topk`` ``super_size``-position blocks.

    For ``group == 1`` (dense layers), selects the exact top-``topk`` token
    positions across ``SuperBlocks`` (``[rows, topk]`` ascending superblock ids)
    and writes ``Indices`` and ``Values``. For ``group > 1`` (source layers,
    ``group = CANDIDATE_BLOCK``), selects the exact top-``topk`` ``group``-sized
    candidate blocks (with the last visible block always ranking first) and
    writes ``CandOut``, ``CandVals``, and ``CandCounts``.
    """
    assert super_size % group == 0
    sub_per_super = super_size // group
    entries = topk * sub_per_super
    assert entries <= _LONG_SEGMENT_ENTRIES
    assert entries % threads == 0
    per = entries // threads
    key_dtype = T.uint16
    swizzle = True
    assert entries % 32 == 0, (
        "_swizzle_key_idx requires 32-element aligned shared-memory key capacity"
    )
    rows = T.dynamic("rows")
    threshold, compact = _select_macros(threads, topk, swizzle)

    vector_gather32 = super_size == 32 and group in (1, 8) and width % 8 == 0

    @T.macro
    def body(Scores, SuperBlocks, Lengths, Active, Indices, Values, Counts):
        with T.Kernel(1, rows, threads=threads) as (_, row):
            if vector_gather32:
                T.import_source(_GATHER_LOAD_HEADER)
            pdl.chain()
            tx = T.get_thread_binding()
            keys = T.alloc_shared([entries], key_dtype)
            hist = T.alloc_shared([257], T.int32)
            scan = T.alloc_shared([threads], T.int32)
            params = T.alloc_shared([4], T.int32)
            sel_idx = T.alloc_shared([topk], T.int32)
            sel_key = T.alloc_shared([topk], key_dtype)
            extent = _row_extent(Lengths, Active, row, width)
            if extent > 0:
                n_super = T.min(T.ceildiv(extent, super_size), topk)
                n_active = n_super * sub_per_super
                last_blk = (extent - 1) // group
                if vector_gather32 and group == 1:
                    T.call_extern(
                        "handle",
                        f"__tl_load_gather32_group1<{threads}>",
                        T.address_of(Scores[row, 0]),
                        T.address_of(SuperBlocks[row, 0]),
                        T.address_of(keys[0]),
                        n_super,
                        extent,
                        width,
                    )
                elif vector_gather32 and group == 8:
                    T.call_extern(
                        "handle",
                        f"__tl_load_gather32_group8<{threads}>",
                        T.address_of(Scores[row, 0]),
                        T.address_of(SuperBlocks[row, 0]),
                        T.address_of(keys[0]),
                        n_super,
                        extent,
                        width,
                    )
                else:
                    for i in T.serial(T.ceildiv(n_active, threads)):
                        j = i * threads + tx
                        if j < n_active:
                            sb = SuperBlocks[row, j // sub_per_super]
                            blk = sb * sub_per_super + (j % sub_per_super)
                            base_pos = blk * group
                            if sb >= 0 and base_pos < extent:
                                if group == 1:
                                    keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                                        _key16(Scores[row, T.min(base_pos, width - 1)]),
                                        key_dtype,
                                    )
                                elif blk == last_blk:
                                    keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                                        0xFF80, key_dtype
                                    )
                                else:
                                    best = T.alloc_var(T.int32)
                                    best = 0
                                    for o in T.serial(group):
                                        if base_pos + o < extent:
                                            best = T.max(
                                                best,
                                                _key16(
                                                    Scores[
                                                        row,
                                                        T.min(base_pos + o, width - 1),
                                                    ]
                                                ),
                                            )
                                    keys[_swizzle_key_idx(j, swizzle)] = T.cast(
                                        best, key_dtype
                                    )
                            else:
                                keys[_swizzle_key_idx(j, swizzle)] = T.cast(0, key_dtype)
                T.sync_threads()
                threshold(keys, n_active, tx, hist, scan, params)
                compact(
                    keys,
                    per,
                    tx,
                    scan,
                    params,
                    sel_idx,
                    sel_key,
                    n_active,
                    warp_sums=hist,
                )
                total = scan[threads - 1]
                pos_cnt = T.alloc_var(T.int32)
                pos_cnt = 0
                for i in T.serial(T.ceildiv(topk, threads)):
                    s = i * threads + tx
                    if s < topk:
                        if s < total:
                            j = sel_idx[s]
                            sb = SuperBlocks[row, j // sub_per_super]
                            blk = sb * sub_per_super + (j % sub_per_super)
                            Indices[row, s] = blk
                            Values[row, s] = _value16(T.cast(sel_key[s], T.int32))
                            if Counts is not None:
                                pos_cnt += T.min(group, T.max(extent - blk * group, 0))
                        else:
                            Indices[row, s] = -1
                            Values[row, s] = -T.infinity(T.bfloat16)
                if Counts is not None:
                    # All warps must finish reading the selected count in the last
                    # scan slot before an idle warp can overwrite it with zero.
                    T.sync_threads()
                    scan[tx] = pos_cnt
                    T.sync_threads()
                    for s_off in (256, 128, 64, 32, 16, 8, 4, 2, 1):
                        if tx < s_off:
                            scan[tx] = scan[tx] + scan[tx + s_off]
                        T.sync_threads()
                    if tx == 0:
                        Counts[row] = scan[0]
            else:
                for i in T.serial(T.ceildiv(topk, threads)):
                    s = i * threads + tx
                    if s < topk:
                        Indices[row, s] = -1
                        Values[row, s] = -T.infinity(T.bfloat16)
                if Counts is not None and tx == 0:
                    Counts[row] = 0

    if group > 1:

        @T.prim_func
        def indexer_topk_gather32(
            Scores: T.Tensor([rows, width], T.bfloat16),
            SuperBlocks: T.Tensor([rows, topk], T.int32),
            Lengths: T.Tensor([rows], T.int32),
            Active: T.Tensor([1], T.int32),
            Indices: T.Tensor([rows, topk], T.int32),
            Values: T.Tensor([rows, topk], T.bfloat16),
            Counts: T.Tensor([rows], T.int32),
        ):
            body(Scores, SuperBlocks, Lengths, Active, Indices, Values, Counts)

        return indexer_topk_gather32

    @T.prim_func
    def indexer_topk_gather32(
        Scores: T.Tensor([rows, width], T.bfloat16),
        SuperBlocks: T.Tensor([rows, topk], T.int32),
        Lengths: T.Tensor([rows], T.int32),
        Active: T.Tensor([1], T.int32),
        Indices: T.Tensor([rows, topk], T.int32),
        Values: T.Tensor([rows, topk], T.bfloat16),
    ):
        body(Scores, SuperBlocks, Lengths, Active, Indices, Values, None)

    return indexer_topk_gather32


_MERGE_KEYS = 8192  # keys one merge CTA holds in shared memory (32 KiB)
_LONG_MERGE_KEYS = 16384  # uint16 keys one merge CTA holds in shared memory (32 KiB)


def _merge_keys(topk: int) -> int:
    return _LONG_MERGE_KEYS if topk <= _LONG_TOPK_MAX else _MERGE_KEYS


def _take(scratch, specs):
    """Split caller scratch into ``specs`` tensors, allocating any that are missing."""
    if scratch is None:
        return [
            torch.empty(shape, dtype=dtype, device="cuda") for shape, dtype in specs
        ]
    assert len(scratch) == len(specs), (
        f"expected {len(specs)} scratch tensors, got {len(scratch)}"
    )
    return list(scratch)


class IndexerTopK:
    """Exact top-k over BF16 row scores: one pass, or segments plus merges.

    Rows longer than one segment select each segment's winners, then merge
    them ``fan_in`` lists at a time until one list remains, so any width fits
    SM120 shared memory. Every route returns the same positions: each merge
    sees exact winners in entry order and applies the same score-then-position
    order. Segments and merge groups past a row's extent are skipped.
    ``candidates`` rows select from their first ``Lengths`` candidates (a list
    of candidate block ids) and return the candidates' positions; grouped rows
    return block ids.
    """

    def __init__(
        self,
        width,
        topk=INDEX_TOPK,
        group=1,
        candidates=False,
        *,
        gather_scores=False,
        extent_div=1,
    ):
        self.topk, self.group, self.candidates = topk, group, candidates
        self.gather_scores = gather_scores
        self.extent_div = extent_div
        self.segments, first, levels = self.routes(
            width,
            topk,
            group,
            candidates,
            gather_scores=gather_scores,
            extent_div=extent_div,
        )
        if self.segments == 1:
            self.single = _make(first)
        else:
            self.stage1 = _make(first)
        decode_first = self._decode_first_call(
            width,
            topk,
            group,
            self.segments == 1,
            candidates,
            gather_scores=gather_scores,
            extent_div=extent_div,
        )
        self.decode_first = _make(decode_first) if decode_first is not None else None
        # (kernel, input lists, output lists)
        self.levels = [(_make(kernel), lists, out) for kernel, lists, out in levels]

    @staticmethod
    def _decode_first_call(
        width,
        topk,
        group,
        final,
        candidates,
        *,
        gather_scores=False,
        extent_div=1,
    ):
        if (
            extent_div != 1
            or topk > _LONG_TOPK_MAX
            or _segment_entries(topk) % _DECODE_TOPK_THREADS != 0
        ):
            return None
        if gather_scores:
            return prepare.call(
                indexer_topk_segment_v41,
                width,
                topk,
                group,
                True,
                candidates,
                _DECODE_TOPK_THREADS,
                True,
            )
        return prepare.call(
            indexer_topk_segment_v41,
            width,
            topk,
            group,
            final,
            candidates,
            _DECODE_TOPK_THREADS,
        )

    @staticmethod
    def routes(
        width,
        topk=INDEX_TOPK,
        group=1,
        candidates=False,
        *,
        gather_scores=False,
        extent_div=1,
    ):
        """``(segments, first, levels)``: the segment count, the first kernel (the
        final segment kernel of a one-segment row, else stage 1) and the merge
        levels ``(kernel, input lists, output lists)``, kernels as
        ``prepare.call``s."""
        div_kw = {"extent_div": extent_div} if extent_div != 1 else {}
        if gather_scores:
            first = prepare.call(
                indexer_topk_segment_v41,
                width,
                topk,
                group,
                True,
                candidates,
                _TOPK_THREADS,
                True,
                **div_kw,
            )
            return 1, first, []
        entries = tilelang.cdiv(width, group)
        seg_entries = _segment_entries(topk)
        segments = tilelang.cdiv(entries, seg_entries)
        levels = []
        if segments == 1:
            first = prepare.call(
                indexer_topk_segment_v41,
                width,
                topk,
                group,
                True,
                candidates,
                **div_kw,
            )
            return segments, first, levels
        first = prepare.call(
            indexer_topk_segment_v41,
            width,
            topk,
            group,
            False,
            candidates,
            **div_kw,
        )
        fan_in = max(2, _merge_keys(topk) // topk)
        lists, span = segments, seg_entries
        merge = indexer_topk_merge_v41
        if topk > 4096 and group == 1 and not candidates:
            from .wide_topk_merge import wide_indexer_topk_merge
            merge = wide_indexer_topk_merge
        while True:
            outputs = tilelang.cdiv(lists, fan_in)
            kernel = prepare.call(
                merge,
                width,
                topk,
                group,
                lists,
                span,
                fan_in,
                candidates,
                **div_kw,
            )
            levels.append((kernel, lists, outputs))
            if outputs == 1:
                break
            lists, span = outputs, span * fan_in
        return segments, first, levels

    @classmethod
    def calls(
        cls,
        width,
        topk=INDEX_TOPK,
        group=1,
        candidates=False,
        *,
        gather_scores=False,
        extent_div=1,
    ) -> list:
        """The kernel calls ``IndexerTopK(width, topk, group, candidates)`` makes."""
        segments, first, levels = cls.routes(
            width,
            topk,
            group,
            candidates,
            gather_scores=gather_scores,
            extent_div=extent_div,
        )
        out = [first]
        decode_first = cls._decode_first_call(
            width,
            topk,
            group,
            segments == 1,
            candidates,
            gather_scores=gather_scores,
            extent_div=extent_div,
        )
        if decode_first is not None:
            out.append(decode_first)
        out.extend(kernel for kernel, _, _ in levels)
        return out

    def scratch_specs(self, rows):
        """Two ping-pong winner buffers (values, entries) for the merge levels."""
        if self.segments == 1:
            return ()
        widest = (self.segments * self.topk, self.levels[0][2] * self.topk)
        return tuple(
            ((rows * cols,), dtype)
            for cols in widest
            for dtype in (torch.bfloat16, torch.int32)
        )

    def run(
        self,
        scores,
        lengths,
        active,
        indices,
        values,
        *,
        gather=None,
        counts=None,
        scratch=None,
    ):
        """Select into ``indices`` / ``values``; grouped selections fill ``counts``.

        ``active`` is the ``[1]`` width cap of dense rows; candidate rows take
        ``gather`` (their candidate block ids) instead.
        """
        rows = scores.shape[0]
        uses_gather = self.candidates or self.gather_scores
        cap = () if uses_gather else (active,)
        final = (
            *((gather,) if uses_gather else ()),
            indices,
            values,
            *((counts,) if self.group > 1 else ()),
        )
        if self.segments == 1:
            if (
                self.decode_first is not None
                and rows <= _DECODE_TOPK_SINGLE_MAX_ROWS
            ):
                self.decode_first(scores, lengths, *cap, *final)
            else:
                self.single(scores, lengths, *cap, *final)
            return indices
        flat = _take(scratch, self.scratch_specs(rows))
        buffers = ((flat[0], flat[1]), (flat[2], flat[3]))

        def lists_of(buffer, lists):
            return tuple(
                t[: rows * lists * self.topk].view(rows, lists * self.topk)
                for t in buffer
            )

        if (
            self.decode_first is not None
            and self.segments * rows <= _DECODE_TOPK_MULTI_MAX_CTAS
        ):
            self.decode_first(scores, lengths, *cap, *lists_of(buffers[0], self.segments))
        else:
            self.stage1(scores, lengths, *cap, *lists_of(buffers[0], self.segments))
        for level, (kernel, lists, outputs) in enumerate(self.levels):
            work = lists_of(buffers[level % 2], lists)
            if outputs == 1:
                kernel(*work, lengths, *cap, *final)
            else:
                kernel(
                    *work, lengths, *cap, *lists_of(buffers[(level + 1) % 2], outputs)
                )
        return indices


class IndexerV41Plan:
    """Score and top-k kernels for one context width.

    ``candidates=True`` scores only the positions in a candidate list (V4.1's
    reindex layers). ``candidate_blocks=True`` also selects the top
    ``CANDIDATE_BLOCKS`` blocks of ``CANDIDATE_BLOCK`` positions, the
    candidate list a source layer publishes for the reindex layers after it.

    The plan holds no buffers: ``scratch_specs(rows)`` lists the scratch a
    call needs, which a caller can borrow from a shared workspace.
    """

    @staticmethod
    def _gather_from_blocks(width, topk, candidate_blocks) -> bool:
        return (
            candidate_blocks
            and width > CANDIDATE_BLOCKS * CANDIDATE_BLOCK
            and topk < CANDIDATE_BLOCKS
        )

    @classmethod
    def _use_fast_prefill_score(cls, width, page_size, candidates) -> bool:
        return (
            not candidates
            and width <= _LONG_SEGMENT_ENTRIES
            and width % _BLOCKMAX_BLOCK == 0
            and page_size % 64 == 0
        )

    @classmethod
    def _use_blockmax(
        cls, width, page_size, topk, candidates, candidate_blocks
    ) -> bool:
        if (
            candidates
            or width <= _LONG_SEGMENT_ENTRIES
            or width % _BLOCKMAX_BLOCK != 0
            or page_size % 64 != 0
        ):
            return False
        if candidate_blocks:
            return (
                CANDIDATE_BLOCKS <= _LONG_TOPK_MAX
                and CANDIDATE_BLOCKS * (_BLOCKMAX_BLOCK // CANDIDATE_BLOCK)
                <= _LONG_SEGMENT_ENTRIES
                and cls._gather_from_blocks(width, topk, candidate_blocks)
            )
        return (
            topk <= _LONG_TOPK_MAX
            and topk * _BLOCKMAX_BLOCK <= _LONG_SEGMENT_ENTRIES
        )

    def __init__(
        self,
        width,
        page_size,
        *,
        topk=INDEX_TOPK,
        candidates=False,
        candidate_blocks=False,
    ):
        assert not (candidates and candidate_blocks), (
            "a layer reads or publishes candidates, not both"
        )
        self.width, self.page_size, self.topk = width, page_size, topk
        self.candidates, self.candidate_blocks = candidates, candidate_blocks
        self.score = _make(_score_call(width, page_size, candidates))
        self.score_decode = _make(_score_decode_call(width, page_size, candidates))
        self.score_decode_rg4 = (
            None
            if candidates
            else _make(
                _score_decode_call(
                    width,
                    page_size,
                    False,
                    row_group=_DECODE_SCORE_ROW_GROUP_ALT,
                )
            )
        )
        gather_scores = self._gather_from_blocks(width, topk, candidate_blocks)
        self.select = IndexerTopK(
            width, topk, 1, candidates, gather_scores=gather_scores
        )
        self.select_blocks = (
            IndexerTopK(width, CANDIDATE_BLOCKS, CANDIDATE_BLOCK)
            if candidate_blocks
            else None
        )
        self._fast_prefill_score = (
            _make(
                _blockmax_score_call(
                    width,
                    page_size,
                    False,
                    row_group=_BLOCKMAX_SMALL_ROW_GROUP,
                )
            )
            if self._use_fast_prefill_score(width, page_size, candidates)
            else None
        )
        self._blockmax = self._use_blockmax(
            width, page_size, topk, candidates, candidate_blocks
        )
        if self._blockmax:
            bm_topk = CANDIDATE_BLOCKS if candidate_blocks else topk
            bm_group = CANDIDATE_BLOCK if candidate_blocks else 1
            self._bm_topk = bm_topk
            self._bm_score = _make(
                _blockmax_score_call(
                    width,
                    page_size,
                    candidate_blocks,
                    row_group=_BLOCKMAX_PREFILL_ROW_GROUP,
                )
            )
            self._bm_score_small = _make(
                _request_score_call(width, page_size, candidate_blocks)
            )
            self._bm_select = IndexerTopK(
                width // _BLOCKMAX_BLOCK,
                bm_topk,
                1,
                extent_div=_BLOCKMAX_BLOCK,
            )
            self._bm_gather = _make(
                prepare.call(
                    indexer_topk_gather32_v41, width, bm_topk, bm_group
                )
            )
        else:
            self._bm_topk = 0
            self._bm_score = None
            self._bm_score_small = None
            self._bm_select = None
            self._bm_gather = None

    @staticmethod
    def calls(
        width,
        page_size,
        *,
        topk=INDEX_TOPK,
        candidates=False,
        candidate_blocks=False,
    ) -> list:
        """The kernel calls ``IndexerV41Plan`` of these arguments makes."""
        gather_scores = IndexerV41Plan._gather_from_blocks(
            width, topk, candidate_blocks
        )
        calls = [
            _score_call(width, page_size, candidates),
            _score_decode_call(width, page_size, candidates),
            *(
                []
                if candidates
                else [
                    _score_decode_call(
                        width,
                        page_size,
                        False,
                        row_group=_DECODE_SCORE_ROW_GROUP_ALT,
                    )
                ]
            ),
            *IndexerTopK.calls(
                width, topk, 1, candidates, gather_scores=gather_scores
            ),
        ]
        if candidate_blocks:
            calls.extend(IndexerTopK.calls(width, CANDIDATE_BLOCKS, CANDIDATE_BLOCK))
        if IndexerV41Plan._use_fast_prefill_score(width, page_size, candidates):
            calls.append(
                _blockmax_score_call(
                    width,
                    page_size,
                    False,
                    row_group=_BLOCKMAX_SMALL_ROW_GROUP,
                )
            )
        if IndexerV41Plan._use_blockmax(
            width, page_size, topk, candidates, candidate_blocks
        ):
            bm_topk = CANDIDATE_BLOCKS if candidate_blocks else topk
            bm_group = CANDIDATE_BLOCK if candidate_blocks else 1
            calls.extend(
                [
                    _blockmax_score_call(
                        width,
                        page_size,
                        candidate_blocks,
                        row_group=_BLOCKMAX_PREFILL_ROW_GROUP,
                    ),
                    _request_score_call(width, page_size, candidate_blocks),
                    *IndexerTopK.calls(
                        width // _BLOCKMAX_BLOCK,
                        bm_topk,
                        1,
                        extent_div=_BLOCKMAX_BLOCK,
                    ),
                    prepare.call(
                        indexer_topk_gather32_v41, width, bm_topk, bm_group
                    ),
                ]
            )
        return calls

    def _should_use_blockmax(self, rows: int) -> bool:
        return self._blockmax and (
            rows >= _BLOCKMAX_MIN_ROWS
            or (
                rows >= _BLOCKMAX_DECODE_MIN_ROWS
                and rows * self.width >= _BLOCKMAX_DECODE_MIN_CELLS
            )
        )

    def peak_scratch_specs(self, max_rows: int) -> tuple[tuple, ...]:
        """Scratch spec tuples covering both ``max_rows`` and, when ``max_rows``
        crosses into BlockMax pruning, the largest un-pruned row count below it
        so ``WorkspaceManager`` never grows after memory profiling."""
        out = [self.scratch_specs(max_rows)]
        if self._should_use_blockmax(max_rows) and max_rows > 1:
            r_prev = min(
                max_rows - 1,
                max(
                    _BLOCKMAX_DECODE_MIN_ROWS - 1,
                    (_BLOCKMAX_DECODE_MIN_CELLS - 1) // self.width,
                ),
            )
            if r_prev >= 1 and not self._should_use_blockmax(r_prev):
                out.append(self.scratch_specs(r_prev))
        return tuple(out)

    def scratch_specs(self, rows):
        if self._should_use_blockmax(rows):
            specs = [
                ((rows, self.width), torch.bfloat16),  # scores
                ((rows, self.topk), torch.bfloat16),  # selected values
                ((rows, self.width // _BLOCKMAX_BLOCK), torch.bfloat16),  # block_max
                ((rows, self._bm_topk), torch.int32),  # superblock ids
                ((rows, self._bm_topk), torch.bfloat16),  # superblock values
                *self._bm_select.scratch_specs(rows),
            ]
            if self.select_blocks is not None:
                specs.append(((rows, CANDIDATE_BLOCKS), torch.bfloat16))
                specs.extend(self.select.scratch_specs(rows))
            return tuple(specs)
        specs = [
            ((rows, self.width), torch.bfloat16),  # scores
            ((rows, self.topk), torch.bfloat16),  # selected values
            *self.select.scratch_specs(rows),
        ]
        if self.select_blocks is not None:
            specs.append(((rows, CANDIDATE_BLOCKS), torch.bfloat16))
            specs.extend(self.select_blocks.scratch_specs(rows))
        if self._fast_prefill_score is not None and rows > _DECODE_SCORE_MAX_ROWS:
            specs.append(((rows, self.width // _BLOCKMAX_BLOCK), torch.bfloat16))
        return tuple(specs)

    def run(
        self,
        q_packed,
        q_scales,
        weights,
        pool,
        page_table,
        lengths,
        active,
        candidates=None,
        candidate_lengths=None,
        *,
        out=None,
        candidate_out=None,
        candidate_out_lengths=None,
        scratch=None,
    ):
        """Select each row's top positions into ``out``; returns ``(out, scores)``.

        Reindex plans take ``candidates`` (``[rows, CANDIDATE_BLOCKS]`` block ids)
        / ``candidate_lengths`` (positions); source plans write ``candidate_out``
        (``[rows, CANDIDATE_BLOCKS]`` ascending block ids, ``-1`` padded) and
        ``candidate_out_lengths`` (its count of positions). Scores past a row's
        extent are unwritten.
        """
        rows = q_packed.shape[0]
        buffers = _take(scratch, self.scratch_specs(rows))
        scores, values = buffers[:2]
        if out is None:
            out = torch.empty(
                (rows, self.topk), dtype=torch.int32, device=q_packed.device
            )
        nbytes = page_bytes(self.page_size)
        args = (
            q_packed.view(torch.int8),
            q_scales.view(torch.uint32).reshape(rows, -1),
            weights,
            # Pages may carry allocator padding past their records.
            pool.view(torch.int8)[:, :nbytes],
            pool.view(torch.uint32)[:, : nbytes // 4],
            page_table,
            lengths,
            active,
        )
        if self._should_use_blockmax(rows):
            block_max, super_blocks, super_values = buffers[2:5]
            bm_sel_n = len(self._bm_select.scratch_specs(rows))
            bm_sel_buffers = buffers[5 : 5 + bm_sel_n]
            if rows <= _BLOCKMAX_SMALL_MAX_ROWS:
                self._bm_score_small(*args, scores, block_max)
            else:
                self._bm_score(*args, scores, block_max)
            self._bm_select.run(
                block_max,
                lengths,
                active,
                super_blocks,
                super_values,
                scratch=bm_sel_buffers,
            )
            if self.select_blocks is not None:
                block_values, *select_buffers = buffers[5 + bm_sel_n :]
                self._bm_gather(
                    scores,
                    super_blocks,
                    lengths,
                    active,
                    candidate_out,
                    block_values,
                    candidate_out_lengths,
                )
                self.select.run(
                    scores,
                    candidate_out_lengths,
                    None,
                    out,
                    values,
                    gather=candidate_out,
                    scratch=select_buffers,
                )
                return out, scores
            self._bm_gather(scores, super_blocks, lengths, active, out, values)
            return out, scores
        fast_block_max = None
        if self._fast_prefill_score is not None and rows > _DECODE_SCORE_MAX_ROWS:
            fast_block_max = buffers[-1]
            buffers = buffers[:-1]
        select_scratch = len(self.select.scratch_specs(rows))
        select_buffers = buffers[2 : 2 + select_scratch]
        if self.candidates:
            if rows <= _DECODE_SCORE_MAX_ROWS:
                self.score_decode(*args, candidates, candidate_lengths, scores)
            else:
                self.score(*args, candidates, candidate_lengths, scores)
            self.select.run(
                scores,
                candidate_lengths,
                None,
                out,
                values,
                gather=candidates,
                scratch=select_buffers,
            )
            return out, scores
        if self.score_decode is not None and rows <= _DECODE_SCORE_MAX_ROWS:
            if (
                self.score_decode_rg4 is not None
                and tilelang.cdiv(rows, _DECODE_SCORE_ROW_GROUP_ALT)
                < tilelang.cdiv(rows, _DECODE_SCORE_ROW_GROUP)
            ):
                self.score_decode_rg4(*args, scores)
            else:
                self.score_decode(*args, scores)
        elif fast_block_max is not None:
            self._fast_prefill_score(*args, scores, fast_block_max)
        else:
            self.score(*args, scores)
        if self.select_blocks is not None:
            block_values, *block_buffers = buffers[2 + select_scratch :]
            self.select_blocks.run(
                scores,
                lengths,
                active,
                candidate_out,
                block_values,
                counts=candidate_out_lengths,
                scratch=block_buffers,
            )
            if self.select.gather_scores:
                self.select.run(
                    scores,
                    candidate_out_lengths,
                    None,
                    out,
                    values,
                    gather=candidate_out,
                    scratch=select_buffers,
                )
                return out, scores
        self.select.run(scores, lengths, active, out, values, scratch=select_buffers)
        return out, scores
