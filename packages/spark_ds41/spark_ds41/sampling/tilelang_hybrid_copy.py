# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid copy-drafting kernels extending ``copy_drafts.CopyDrafter`` past DSpark's
position-5 cliff without changing target verification or output distribution.

Two operating modes (both 100% TP-rank-deterministic and CUDA-graph capturable):

1. Default per-request isolated mode (``SPARK_DS41F_HYBRID_COPY=1``,
   ``SPARK_DS41F_HYBRID_SHARED_CORPUS=0``):
   - Reads strictly the request's own history ``all_token_ids[slot, :total_len[slot]]``
     plus a static DeepSeek-V4.1 ``<｜DSML｜...>`` tool-call grammar table.
   - Keeps ``dspark_drafts[r, 0..4]`` intact and extends ``[5..cap-1]`` via a
     32-lane warp scan over the request's own recent 4,096 tokens for exact
     8-gram tail matches ``[history[-3:], dspark[0..4]]``, prefix-verified
     6..15-token self-matches (``agree >= 2`` for len>=10, ``>= 3`` for len 6..9),
     and static DSML grammar continuations.
   - Applies tile-aware progressive ``alloc`` widening: cold turns stay inside
     GB10's ``block_M=16`` decode tile tier (``<= 15`` drafts), unlocking up to
     ``lookahead`` (31) only after a confirmed ``pos5+`` hit (``slot_streak >= 1``),
     and clamping high-concurrency batches (``num_reqs >= 6``) within 192 decode
     rows so they remain inside one-shot RoCE and CUDA graph capacity.

2. Opt-in shared corpus mode (``SPARK_DS41F_HYBRID_SHARED_CORPUS=1``):
   - Adds a 256K-token circular GPU ring buffer + 512K-bucket 6/8-gram hash
     tables (~5.1 MiB GPU) flushed in unbroken >=32-token blocks (with 32-token
     overlap, indexing up to 2,048 prompt tokens on turn 1) using commutative
     ``atomicMax(ht[h], abs_pos)`` so all TP ranks stay bit-identical with zero
     collectives. Intended strictly for single-tenant / private agent clusters.
"""

from dataclasses import dataclass
from typing import Sequence

import torch
import tilelang
import tilelang.language as T


RING_BITS = 18
RING_SIZE = 1 << RING_BITS  # 262,144 tokens (1 MiB int32)
RING_MASK = RING_SIZE - 1
HT_BITS = 19
HT_SIZE = 1 << HT_BITS      # 524,288 buckets (2 MiB int32 each)
HT_MASK = HT_SIZE - 1

MAX_DSML_RULES = 64
MAX_PAT_LEN = 8
MAX_CONT_LEN = 26


DEFAULT_DSML_TEXT_RULES: list[tuple[str, str, float]] = [
    ("<｜DSML｜", "function_calls>\n<｜DSML｜invoke name=\"", 0.92),
    ("<｜DSML｜function_calls>", "\n<｜DSML｜invoke name=\"", 0.96),
    ("<｜DSML｜function_calls>\n", "<｜DSML｜invoke name=\"", 0.97),
    ("\">\n<｜DSML｜", "parameter name=\"", 0.95),
    ("<｜DSML｜parameter", " name=\"", 0.97),
    ("\" string=\"", "true\">", 0.94),
    ("</｜DSML｜parameter>\n<｜DSML｜", "parameter name=\"", 0.85),
    ("</｜DSML｜parameter>\n</｜DSML｜", "invoke>\n</｜DSML｜function_calls>", 0.93),
    ("</｜DSML｜invoke>\n", "</｜DSML｜function_calls>", 0.92),
    ("</｜DSML｜invoke>", "\n</｜DSML｜function_calls>", 0.91),
    ("<｜DSML｜invoke", " name=\"", 0.97),
]


_HYBRID_COPY_CUDA_HEADER = r"""
#include <stdint.h>

static constexpr int RING_SIZE_C     = 262144;
static constexpr int RING_MASK_C     = 262143;
static constexpr int RING_RESET_HI_C = 0x70000000;
static constexpr int HT_SIZE_C       = 524288;
static constexpr int HT_MASK_C       = 524287;
static constexpr int MAX_PAT_C       = 8;
static constexpr int MAX_CONT_C      = 26;
static constexpr int FLUSH_MIN_C     = 32;
static constexpr int FLUSH_OVL_C     = 32;
static constexpr int FLUSH_MAX_C     = 2048;
static constexpr int SELF_SCAN_C     = 4096;

__device__ __forceinline__ uint32_t hc_mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

__device__ __forceinline__ uint32_t hc_hash6(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5
) {
    uint32_t h = 0x811c9dc5u;
    h = hc_mix32(h, static_cast<uint32_t>(t0));
    h = hc_mix32(h, static_cast<uint32_t>(t1));
    h = hc_mix32(h, static_cast<uint32_t>(t2));
    h = hc_mix32(h, static_cast<uint32_t>(t3));
    h = hc_mix32(h, static_cast<uint32_t>(t4));
    h = hc_mix32(h, static_cast<uint32_t>(t5));
    return (h ^ (h >> 16)) & HT_MASK_C;
}

__device__ __forceinline__ uint32_t hc_hash8(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3,
    int32_t t4, int32_t t5, int32_t t6, int32_t t7
) {
    uint32_t h = 0x243f6a88u;
    h = hc_mix32(h, static_cast<uint32_t>(t0));
    h = hc_mix32(h, static_cast<uint32_t>(t1));
    h = hc_mix32(h, static_cast<uint32_t>(t2));
    h = hc_mix32(h, static_cast<uint32_t>(t3));
    h = hc_mix32(h, static_cast<uint32_t>(t4));
    h = hc_mix32(h, static_cast<uint32_t>(t5));
    h = hc_mix32(h, static_cast<uint32_t>(t6));
    h = hc_mix32(h, static_cast<uint32_t>(t7));
    return (h ^ (h >> 16)) & HT_MASK_C;
}

__device__ __forceinline__ bool hc_ring_valid(int32_t cand_pos, int32_t head, int lookahead) {
    if (cand_pos < 7) return false;
    int32_t age = head - cand_pos;
    return (age > 0) && (age < (RING_SIZE_C - lookahead - 64));
}

__device__ __forceinline__ void hc_corpus_append_dev(
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ all_token_ids,
    int max_seq,
    const int32_t* __restrict__ total_len,
    int32_t* __restrict__ slot_upto,
    int num_reqs,
    int32_t* __restrict__ ring_tokens,
    int32_t* __restrict__ ring_head,
    int32_t* __restrict__ ht8,
    int32_t* __restrict__ ht6,
    int32_t* __restrict__ s_meta,
    int tid
) {
    int nreq = num_reqs < 255 ? num_reqs : 255;
    // Prevent signed 32-bit cursor overflow in long-lived workers by resetting
    // ring + hash tables deterministically across all TP ranks before INT32_MAX.
    if (ring_head[0] >= RING_RESET_HI_C) {
        for (int i = tid; i < RING_SIZE_C; i += 128) {
            ring_tokens[i] = -1;
        }
        for (int i = tid; i < HT_SIZE_C; i += 128) {
            ht8[i] = -1;
            ht6[i] = -1;
        }
        __syncthreads();
        if (tid == 0) {
            ring_head[0] = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t cur = ring_head[0];
        int32_t launch_budget = RING_SIZE_C - 64;
        int32_t launch_used = 0;
        for (int r = 0; r < nreq; ++r) {
            int64_t slot = idx_mapping[r];
            int32_t base_p = cur;
            int32_t st = 0;
            int32_t clen = 0;
            if (slot >= 0) {
                int32_t tlen = total_len[slot];
                if (tlen > max_seq) tlen = max_seq;
                int32_t prev = slot_upto[slot];
                if (tlen < prev) prev = 0;
                int32_t delta = tlen - prev;
                if (delta >= FLUSH_MIN_C) {
                    int32_t take = delta > FLUSH_MAX_C ? FLUSH_MAX_C : delta;
                    int32_t fresh_start = tlen - take;
                    int32_t ovl = fresh_start >= FLUSH_OVL_C ? FLUSH_OVL_C : fresh_start;
                    int32_t cand_st = fresh_start - ovl;
                    int32_t cand_clen = tlen - cand_st;
                    // Never allow two rows in the same launch to wrap and race on
                    // the same physical ring slot; defer remaining rows to next step.
                    if (launch_used + cand_clen + 1 <= launch_budget) {
                        st = cand_st;
                        clen = cand_clen;
                        slot_upto[slot] = tlen;
                        cur += clen + 1;
                        launch_used += clen + 1;
                    }
                }
            }
            s_meta[r * 3 + 0] = base_p;
            s_meta[r * 3 + 1] = st;
            s_meta[r * 3 + 2] = clen;
        }
        ring_head[0] = cur;
    }
    __syncthreads();

    for (int r = 0; r < nreq; ++r) {
        int32_t clen = s_meta[r * 3 + 2];
        if (clen <= 0) continue;
        int64_t slot = idx_mapping[r];
        int32_t base_pos = s_meta[r * 3 + 0];
        int32_t st = s_meta[r * 3 + 1];
        const int32_t* row = all_token_ids + slot * static_cast<int64_t>(max_seq);
        for (int i = tid; i < clen; i += 128) {
            ring_tokens[(base_pos + i) & RING_MASK_C] = row[st + i];
        }
        if (tid == 0) {
            ring_tokens[(base_pos + clen) & RING_MASK_C] = -1;
        }
    }
    __syncthreads();

    for (int r = 0; r < nreq; ++r) {
        int32_t clen = s_meta[r * 3 + 2];
        if (clen <= 11) continue;
        int64_t slot = idx_mapping[r];
        int32_t base_pos = s_meta[r * 3 + 0];
        int32_t st = s_meta[r * 3 + 1];
        const int32_t* row = all_token_ids + slot * static_cast<int64_t>(max_seq);
        int32_t end_i = clen - 4;
        for (int i = tid; i < end_i; i += 128) {
            int32_t hp = st + i;
            int32_t abs_pos = base_pos + i;
            if (i >= 5) {
                uint32_t h6 = hc_hash6(
                    row[hp - 5], row[hp - 4], row[hp - 3],
                    row[hp - 2], row[hp - 1], row[hp]
                );
                atomicMax(&ht6[h6], abs_pos);
            }
            if (i >= 7) {
                uint32_t h8 = hc_hash8(
                    row[hp - 7], row[hp - 6], row[hp - 5], row[hp - 4],
                    row[hp - 3], row[hp - 2], row[hp - 1], row[hp]
                );
                atomicMax(&ht8[h8], abs_pos);
            }
        }
    }
}

// Warp-parallel prepare step (32 lanes per request):
// - Updates deterministic per-slot hit streak.
// - Searches the request's own last 4,096 tokens for a 6..15-token self-match (always enabled).
// - When use_shared_corpus != 0, also probes CorpusSuffixRing (8-gram and 6-gram).
// - Applies tile-aware progressive alloc widening (block_M=16 on cold turns, <=192 rows at c6+).
__device__ __forceinline__ void hc_prepare_warp_dev(
    int r,
    int lane,
    int num_reqs,
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ all_token_ids,
    int max_seq,
    const int32_t* __restrict__ total_len,
    const int32_t* __restrict__ num_sampled,
    const int32_t* __restrict__ prev_source,
    int32_t* __restrict__ slot_streak,
    const int32_t* __restrict__ ring_tokens,
    const int32_t* __restrict__ ring_head,
    const int32_t* __restrict__ ht8,
    const int32_t* __restrict__ ht6,
    const int32_t* __restrict__ dsml_pat,
    const int32_t* __restrict__ dsml_pat_len,
    int num_dsml_rules,
    const int32_t* __restrict__ base_alloc,
    int32_t* __restrict__ out_alloc,
    int32_t* __restrict__ cand_out,  // [num_reqs, 4]: (mode, pos, match_len, is_self)
    int lookahead,
    int dspark_steps,
    int min_full_match,
    int use_shared_corpus
) {
    int64_t slot = idx_mapping[r];
    if (slot < 0) {
        if (lane == 0) {
            int32_t av = base_alloc[r];
            if (av < dspark_steps) av = dspark_steps;
            cand_out[r * 4 + 0] = 0;
            cand_out[r * 4 + 1] = -1;
            cand_out[r * 4 + 2] = 0;
            cand_out[r * 4 + 3] = 0;
            out_alloc[r] = av;
        }
        return;
    }

    int32_t tlen = total_len[slot];
    const int32_t* row = all_token_ids + slot * static_cast<int64_t>(max_seq);

    // Parallel 32-lane scan of request's OWN history for 6..15-token suffix match
    // (deterministically picks longest match, tie-breaking by most recent end position).
    int64_t self_best_key = -1;
    if (tlen >= 12) {
        int32_t s0 = row[tlen - 6], s1 = row[tlen - 5], s2 = row[tlen - 4];
        int32_t s3 = row[tlen - 3], s4 = row[tlen - 2], s5 = row[tlen - 1];
        int32_t scan_hi = tlen - 7;  // end index e in [5 .. tlen - 2], need >= 1 cont token
        int32_t scan_lo = scan_hi - SELF_SCAN_C;
        if (scan_lo < 5) scan_lo = 5;
        for (int32_t e = scan_hi - lane; e >= scan_lo; e -= 32) {
            if (row[e] == s5 && row[e - 1] == s4 && row[e - 2] == s3 &&
                row[e - 3] == s2 && row[e - 4] == s1 && row[e - 5] == s0) {
                int32_t mlen = 6;
                int32_t lim = (e + 1 < 16) ? (e + 1) : 16;
                if (tlen < lim) lim = tlen;
                while (mlen < lim && row[e - mlen] == row[tlen - 1 - mlen]) {
                    ++mlen;
                }
                int64_t key = (static_cast<int64_t>(mlen) << 32) | static_cast<uint32_t>(e);
                if (key > self_best_key) self_best_key = key;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            int64_t other = __shfl_down_sync(0xFFFFFFFFu, self_best_key, offset);
            if (other > self_best_key) self_best_key = other;
        }
    }

    if (lane != 0) return;

    int32_t alloc_v = base_alloc[r];
    if (alloc_v < dspark_steps) alloc_v = dspark_steps;

    int32_t streak = slot_streak[slot];
    int32_t ns = num_sampled[r];
    if (prev_source[slot] >= 2 && ns > (dspark_steps + 1)) {
        streak = (streak < 4) ? (streak + 1) : 4;
    } else if (ns > 0) {
        streak = 0;
    }
    slot_streak[slot] = streak;

    int32_t mode = 0;
    int32_t best_pos = -1;
    int32_t best_len = 0;
    int32_t is_self = 0;

    // 1) Opt-in shared corpus lookup (when enabled)
    if (use_shared_corpus != 0) {
        int32_t head = ring_head[0];
        if (tlen >= 8) {
            uint32_t h8 = hc_hash8(
                row[tlen - 8], row[tlen - 7], row[tlen - 6], row[tlen - 5],
                row[tlen - 4], row[tlen - 3], row[tlen - 2], row[tlen - 1]
            );
            int32_t cand = ht8[h8];
            if (hc_ring_valid(cand, head, lookahead)) {
                int mlen = 0;
                int max_check = tlen < 32 ? tlen : 32;
                while (mlen < max_check && (cand - mlen) >= 0) {
                    int32_t rt = ring_tokens[(cand - mlen) & RING_MASK_C];
                    if (rt < 0 || rt != row[tlen - 1 - mlen]) break;
                    ++mlen;
                }
                if (mlen >= 8 && ring_tokens[(cand + 1) & RING_MASK_C] >= 0) {
                    best_pos = cand;
                    best_len = mlen;
                    mode = (mlen >= min_full_match) ? 1 : 2;
                    is_self = 0;
                }
            }
        }
        if (mode == 0 && tlen >= 6) {
            uint32_t h6 = hc_hash6(
                row[tlen - 6], row[tlen - 5], row[tlen - 4],
                row[tlen - 3], row[tlen - 2], row[tlen - 1]
            );
            int32_t cand = ht6[h6];
            if (hc_ring_valid(cand, head, lookahead)) {
                int mlen = 0;
                int max_check = tlen < 16 ? tlen : 16;
                while (mlen < max_check && (cand - mlen) >= 0) {
                    int32_t rt = ring_tokens[(cand - mlen) & RING_MASK_C];
                    if (rt < 0 || rt != row[tlen - 1 - mlen]) break;
                    ++mlen;
                }
                if (mlen >= 6 && ring_tokens[(cand + 1) & RING_MASK_C] >= 0) {
                    best_pos = cand;
                    best_len = mlen;
                    mode = 2;
                    is_self = 0;
                }
            }
        }
    }

    // 2) Per-request own-history 6..15-token self-match (strictly isolated, always available)
    if (self_best_key >= 0) {
        int32_t slen = static_cast<int32_t>(self_best_key >> 32);
        int32_t spos = static_cast<int32_t>(self_best_key & 0xFFFFFFFFu);
        if (mode == 0 || (mode == 2 && slen > best_len)) {
            best_pos = spos;
            best_len = slen;
            mode = 2;
            is_self = 1;
        }
    }

    // 3) Static DSML prefix match
    if (mode == 0 && tlen >= 1) {
        for (int k = 0; k < num_dsml_rules; ++k) {
            int plen = dsml_pat_len[k];
            if (plen <= 0 || plen > tlen) continue;
            bool ok = true;
            for (int j = 0; j < plen; ++j) {
                if (row[tlen - plen + j] != dsml_pat[k * MAX_PAT_C + j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                mode = 3;
                break;
            }
        }
    }

    cand_out[r * 4 + 0] = mode;
    cand_out[r * 4 + 1] = best_pos;
    cand_out[r * 4 + 2] = best_len;
    cand_out[r * 4 + 3] = is_self;

    // max_safe bounds hybrid widening increases (never shrinking a stock copy_alloc
    // decision, which AdaptiveVerification trims separately when needed).
    int32_t max_safe = lookahead;
    if (num_reqs >= 6) {
        int32_t per_req = (192 / num_reqs) - 1;
        if (per_req < dspark_steps) per_req = dspark_steps;
        if (per_req < max_safe) max_safe = per_req;
    }

    int32_t want = dspark_steps;
    if (mode == 1) {
        want = (streak >= 1) ? max_safe : (15 < max_safe ? 15 : max_safe);
    } else if (mode == 3) {
        want = (streak >= 1 && num_reqs <= 2) ? max_safe : (13 < max_safe ? 13 : max_safe);
    } else if (mode == 2) {
        if (streak >= 1 && num_reqs <= 2) {
            want = max_safe;
        } else if (best_len >= 10 || streak >= 1) {
            want = 15 < max_safe ? 15 : max_safe;
        }
    }
    if (alloc_v < want) alloc_v = want;
    out_alloc[r] = alloc_v;
}

__device__ __forceinline__ void hc_propose_warp_dev(
    int r,
    int lane,
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ all_token_ids,
    int max_seq,
    const int32_t* __restrict__ total_len,
    const int32_t* __restrict__ base_chosen,
    const int64_t* __restrict__ base_drafts,
    const float*   __restrict__ base_conf,
    const int64_t* __restrict__ dspark_drafts,
    const float*   __restrict__ dspark_conf,
    const int32_t* __restrict__ ring_tokens,
    const int32_t* __restrict__ ring_head,
    const int32_t* __restrict__ ht8,
    const int32_t* __restrict__ cand_in,
    const int32_t* __restrict__ dsml_pat,
    const int32_t* __restrict__ dsml_pat_len,
    const int32_t* __restrict__ dsml_cont,
    const int32_t* __restrict__ dsml_cont_len,
    const float*   __restrict__ dsml_conf,
    int num_dsml_rules,
    int64_t* __restrict__ out_drafts,
    float*   __restrict__ out_conf,
    int32_t* __restrict__ out_source,
    int32_t* __restrict__ slot_source,
    const int32_t* __restrict__ slot_streak,
    int lookahead,
    int dspark_steps,
    float corpus_decay,
    float hybrid_decay,
    int use_shared_corpus
) {
    int64_t slot = idx_mapping[r];
    int64_t* od = out_drafts + r * lookahead;
    float*   oc = out_conf   + r * lookahead;
    const int64_t* bd = base_drafts + r * lookahead;
    const float*   bc = base_conf   + r * lookahead;

    // Detect whether stock copy_apply actually selected a copy continuation past
    // dspark_steps (copy_apply pads unused positions with -1 when DSpark wins).
    bool stock_won = (slot >= 0) && (lookahead > dspark_steps) && (bd[dspark_steps] >= 0);
    if (slot < 0 || stock_won) {
        for (int j = lane; j < lookahead; j += 32) {
            od[j] = bd[j];
            oc[j] = bc[j];
        }
        if (lane == 0) {
            int32_t sc = (slot < 0) ? 0 : 1;
            out_source[r] = sc;
            if (slot >= 0) slot_source[slot] = sc;
        }
        return;
    }

    int32_t tlen = total_len[slot];
    const int32_t* row = all_token_ids + slot * static_cast<int64_t>(max_seq);

    // Parallel warp scan for Hybrid Spark Probe A ([hist[-3:], dspark[0..4]]) in request's OWN history
    int32_t self_best_p = -1;
    if (dspark_steps == 5 && tlen >= 12) {
        int32_t g0 = row[tlen - 3], g1 = row[tlen - 2], g2 = row[tlen - 1];
        int32_t g3 = static_cast<int32_t>(dspark_drafts[r * 5 + 0]);
        int32_t g4 = static_cast<int32_t>(dspark_drafts[r * 5 + 1]);
        int32_t g5 = static_cast<int32_t>(dspark_drafts[r * 5 + 2]);
        int32_t g6 = static_cast<int32_t>(dspark_drafts[r * 5 + 3]);
        int32_t g7 = static_cast<int32_t>(dspark_drafts[r * 5 + 4]);
        int32_t scan_hi = tlen - 9;
        int32_t scan_lo = scan_hi - SELF_SCAN_C;
        if (scan_lo < 0) scan_lo = 0;
        for (int32_t p = scan_hi - lane; p >= scan_lo; p -= 32) {
            if (row[p + 7] == g7 && row[p + 6] == g6 && row[p + 5] == g5 &&
                row[p + 4] == g4 && row[p + 3] == g3 && row[p + 2] == g2 &&
                row[p + 1] == g1 && row[p + 0] == g0) {
                self_best_p = p + 7;
                break;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            int32_t other = __shfl_down_sync(0xFFFFFFFFu, self_best_p, offset);
            if (other > self_best_p) self_best_p = other;
        }
    }

    if (lane != 0) return;

    int32_t cand_mode = cand_in[r * 4 + 0];
    int32_t cand_pos  = cand_in[r * 4 + 1];
    int32_t cand_len  = cand_in[r * 4 + 2];
    int32_t cand_self = cand_in[r * 4 + 3];
    int32_t streak    = slot_streak[slot];
    int32_t hybrid_cap = (streak >= 1) ? lookahead : (15 < lookahead ? 15 : lookahead);

    // 1) Opt-in shared corpus FULL match (>= min_full_match)
    if (use_shared_corpus != 0 && cand_mode == 1 && cand_self == 0) {
        int32_t head = ring_head[0];
        if (hc_ring_valid(cand_pos, head, lookahead)) {
            int avail = 0;
            while (avail < lookahead && ring_tokens[(cand_pos + 1 + avail) & RING_MASK_C] >= 0) {
                ++avail;
            }
            if (avail > dspark_steps) {
                float c = 0.94f;
                for (int j = 0; j < avail; ++j) {
                    int32_t tok = ring_tokens[(cand_pos + 1 + j) & RING_MASK_C];
                    od[j] = static_cast<int64_t>(tok);
                    oc[j] = c;
                    c *= corpus_decay;
                }
                for (int j = avail; j < lookahead; ++j) {
                    od[j] = -1;
                    oc[j] = 0.0f;
                }
                out_source[r] = 2;
                slot_source[slot] = 2;
                return;
            }
        }
    }

    // Default fallback: preserve base_drafts / base_conf verbatim with -1 tail padding.
    int32_t ds[8];
    float   dc_arr[8];
    float   last_ds_conf = 0.0f;
    for (int j = 0; j < dspark_steps; ++j) {
        int64_t dt = dspark_drafts[r * dspark_steps + j];
        float   dc = dspark_conf[r * dspark_steps + j];
        ds[j] = static_cast<int32_t>(dt);
        dc_arr[j] = dc;
        last_ds_conf = dc;
    }
    for (int j = 0; j < lookahead; ++j) {
        od[j] = (j < dspark_steps) ? bd[j] : -1;
        oc[j] = (j < dspark_steps) ? bc[j] : 0.0f;
    }
    out_source[r] = 0;
    slot_source[slot] = 0;

    if (last_ds_conf < 0.05f || dspark_steps != 5) {
        return;
    }

    // 2a-self) Hybrid Spark Probe A in request's own history
    if (self_best_p >= 7 && (self_best_p + 1) < tlen && hybrid_cap > dspark_steps) {
        for (int j = 0; j < dspark_steps; ++j) {
            od[j] = static_cast<int64_t>(ds[j]);
            oc[j] = dc_arr[j];
        }
        float c = last_ds_conf * hybrid_decay;
        int filled = 0;
        for (int j = dspark_steps; j < hybrid_cap; ++j) {
            int32_t idx = self_best_p + 1 + (j - dspark_steps);
            if (idx >= tlen) break;
            od[j] = static_cast<int64_t>(row[idx]);
            oc[j] = c;
            c *= hybrid_decay;
            ++filled;
        }
        if (filled > 0) {
            out_source[r] = 3;
            slot_source[slot] = 3;
            return;
        }
    }

    // 2a-corpus) Opt-in shared corpus Probe A ([hist[-3:], dspark[0..4]])
    if (use_shared_corpus != 0 && tlen >= 3 && hybrid_cap > dspark_steps) {
        int32_t head = ring_head[0];
        int32_t g0 = row[tlen - 3], g1 = row[tlen - 2], g2 = row[tlen - 1];
        int32_t g3 = ds[0], g4 = ds[1], g5 = ds[2], g6 = ds[3], g7 = ds[4];
        uint32_t h8 = hc_hash8(g0, g1, g2, g3, g4, g5, g6, g7);
        int32_t pos = ht8[h8];
        if (hc_ring_valid(pos, head, lookahead)) {
            int32_t seq8[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
            bool ok = true;
            for (int k = 0; k < 8; ++k) {
                if (ring_tokens[(pos - 7 + k) & RING_MASK_C] != seq8[k]) {
                    ok = false;
                    break;
                }
            }
            if (ok && ring_tokens[(pos + 1) & RING_MASK_C] >= 0) {
                for (int j = 0; j < dspark_steps; ++j) {
                    od[j] = static_cast<int64_t>(ds[j]);
                    oc[j] = dc_arr[j];
                }
                float c = last_ds_conf * hybrid_decay;
                int filled = 0;
                for (int j = dspark_steps; j < hybrid_cap; ++j) {
                    int32_t tok = ring_tokens[(pos + 1 + (j - dspark_steps)) & RING_MASK_C];
                    if (tok < 0) break;
                    od[j] = static_cast<int64_t>(tok);
                    oc[j] = c;
                    c *= hybrid_decay;
                    ++filled;
                }
                if (filled > 0) {
                    out_source[r] = 3;
                    slot_source[slot] = 3;
                    return;
                }
            }
        }
    }

    // 2b) Hybrid Spark Probe B: 6..15-token match (in-slot OR opt-in shared corpus) confirmed by DSpark.
    // Validate total continuation length > dspark_steps BEFORE mutating od/oc so short candidates
    // never overwrite DSpark's drafts.
    if (cand_mode == 2 && cand_pos >= 0 && hybrid_cap > dspark_steps) {
        if (cand_self == 1) {
            int agree = 0;
            for (int k = 0; k < dspark_steps; ++k) {
                int32_t idx = cand_pos + 1 + k;
                if (idx >= tlen || row[idx] != ds[k]) break;
                ++agree;
            }
            int need_agree = (cand_len >= 10) ? 2 : 3;
            int avail = tlen - (cand_pos + 1);
            if (avail > hybrid_cap) avail = hybrid_cap;
            if (agree >= need_agree && avail > dspark_steps) {
                for (int j = 0; j < agree; ++j) {
                    od[j] = static_cast<int64_t>(ds[j]);
                    oc[j] = dc_arr[j];
                }
                float c = dc_arr[agree - 1] * hybrid_decay;
                for (int j = agree; j < avail; ++j) {
                    od[j] = static_cast<int64_t>(row[cand_pos + 1 + j]);
                    oc[j] = c;
                    c *= hybrid_decay;
                }
                out_source[r] = 4;
                slot_source[slot] = 4;
                return;
            }
        } else if (use_shared_corpus != 0) {
            int32_t head = ring_head[0];
            if (hc_ring_valid(cand_pos, head, lookahead)) {
                int agree = 0;
                for (int k = 0; k < dspark_steps; ++k) {
                    int32_t ct = ring_tokens[(cand_pos + 1 + k) & RING_MASK_C];
                    if (ct < 0 || ct != ds[k]) break;
                    ++agree;
                }
                int need_agree = (cand_len >= 10) ? 2 : 3;
                if (agree >= need_agree) {
                    int avail = agree;
                    while (avail < hybrid_cap && ring_tokens[(cand_pos + 1 + avail) & RING_MASK_C] >= 0) {
                        ++avail;
                    }
                    if (avail > dspark_steps) {
                        for (int j = 0; j < agree; ++j) {
                            od[j] = static_cast<int64_t>(ds[j]);
                            oc[j] = dc_arr[j];
                        }
                        float c = dc_arr[agree - 1] * hybrid_decay;
                        for (int j = agree; j < avail; ++j) {
                            int32_t tok = ring_tokens[(cand_pos + 1 + j) & RING_MASK_C];
                            od[j] = static_cast<int64_t>(tok);
                            oc[j] = c;
                            c *= hybrid_decay;
                        }
                        out_source[r] = 4;
                        slot_source[slot] = 4;
                        return;
                    }
                }
            }
        }
    }

    // 2c) Static DSML tool-call continuation on tail of [history, dspark[0..4]]
    if (num_dsml_rules > 0 && hybrid_cap > dspark_steps) {
        int32_t win[13];
        int htake = tlen < 8 ? tlen : 8;
        for (int i = 0; i < htake; ++i) {
            win[i] = row[tlen - htake + i];
        }
        for (int i = 0; i < dspark_steps; ++i) {
            win[htake + i] = ds[i];
        }
        int wlen = htake + dspark_steps;

        int best_rule = -1;
        int best_plen = 0;
        for (int k = 0; k < num_dsml_rules; ++k) {
            int plen = dsml_pat_len[k];
            if (plen <= best_plen || plen > wlen) continue;
            bool ok = true;
            for (int j = 0; j < plen; ++j) {
                if (win[wlen - plen + j] != dsml_pat[k * MAX_PAT_C + j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                best_rule = k;
                best_plen = plen;
            }
        }
        if (best_rule >= 0) {
            int clen = dsml_cont_len[best_rule];
            int lim = dspark_steps + clen;
            if (lim > hybrid_cap) lim = hybrid_cap;
            if (lim > dspark_steps) {
                for (int j = 0; j < dspark_steps; ++j) {
                    od[j] = static_cast<int64_t>(ds[j]);
                    oc[j] = dc_arr[j];
                }
                float rc = dsml_conf[best_rule];
                float c = last_ds_conf * rc;
                for (int j = dspark_steps; j < lim; ++j) {
                    od[j] = static_cast<int64_t>(dsml_cont[best_rule * MAX_CONT_C + (j - dspark_steps)]);
                    oc[j] = c;
                    c *= rc;
                }
                out_source[r] = 5;
                slot_source[slot] = 5;
            }
        }
    }
}
"""


_APPEND_CACHE: dict[int, object] = {}
_PREPARE_CACHE: dict[tuple[int, int, int, int], object] = {}
_PROPOSE_CACHE: dict[tuple[int, int, int], object] = {}


def _get_append_kernel(max_seq: int):
    if max_seq in _APPEND_CACHE:
        return _APPEND_CACHE[max_seq]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _build():
        R = T.dynamic("R")
        MR = T.dynamic("MR")

        @T.prim_func
        def hybrid_copy_corpus_append(
            idx_mapping: T.Tensor((R,), T.int64),
            all_token_ids: T.Tensor((MR, max_seq), T.int32),
            total_len: T.Tensor((MR,), T.int32),
            slot_upto: T.Tensor((MR,), T.int32),
            ring_tokens: T.Tensor((RING_SIZE,), T.int32),
            ring_head: T.Tensor((1,), T.int32),
            ht8: T.Tensor((HT_SIZE,), T.int32),
            ht6: T.Tensor((HT_SIZE,), T.int32),
        ):
            with T.Kernel(1, threads=128) as (_):
                T.import_source(_HYBRID_COPY_CUDA_HEADER)
                tid = T.get_thread_binding(0)
                s_meta = T.alloc_shared((768,), T.int32)
                T.call_extern(
                    "handle",
                    "hc_corpus_append_dev",
                    T.address_of(idx_mapping[0]),
                    T.address_of(all_token_ids[0, 0]),
                    max_seq,
                    T.address_of(total_len[0]),
                    T.address_of(slot_upto[0]),
                    R,
                    T.address_of(ring_tokens[0]),
                    T.address_of(ring_head[0]),
                    T.address_of(ht8[0]),
                    T.address_of(ht6[0]),
                    T.address_of(s_meta[0]),
                    tid,
                )

        return hybrid_copy_corpus_append

    fn = _build()
    _APPEND_CACHE[max_seq] = fn
    return fn


def _get_prepare_kernel(max_seq: int, lookahead: int, dspark_steps: int, min_full_match: int):
    key = (max_seq, lookahead, dspark_steps, min_full_match)
    if key in _PREPARE_CACHE:
        return _PREPARE_CACHE[key]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _build():
        R = T.dynamic("R")
        MR = T.dynamic("MR")
        RS = T.dynamic("RS")
        HS = T.dynamic("HS")

        @T.prim_func
        def hybrid_copy_prepare(
            idx_mapping: T.Tensor((R,), T.int64),
            all_token_ids: T.Tensor((MR, max_seq), T.int32),
            total_len: T.Tensor((MR,), T.int32),
            num_sampled: T.Tensor((R,), T.int32),
            prev_source: T.Tensor((MR,), T.int32),
            slot_streak: T.Tensor((MR,), T.int32),
            ring_tokens: T.Tensor((RS,), T.int32),
            ring_head: T.Tensor((1,), T.int32),
            ht8: T.Tensor((HS,), T.int32),
            ht6: T.Tensor((HS,), T.int32),
            dsml_pat: T.Tensor((MAX_DSML_RULES, MAX_PAT_LEN), T.int32),
            dsml_pat_len: T.Tensor((MAX_DSML_RULES,), T.int32),
            base_alloc: T.Tensor((R,), T.int32),
            out_alloc: T.Tensor((R,), T.int32),
            cand_out: T.Tensor((R, 4), T.int32),
            num_dsml_rules: T.int32,
            use_shared_corpus: T.int32,
        ):
            with T.Kernel(R, threads=32) as (bx):
                T.import_source(_HYBRID_COPY_CUDA_HEADER)
                lane = T.get_thread_binding(0)
                T.call_extern(
                    "handle",
                    "hc_prepare_warp_dev",
                    bx,
                    lane,
                    R,
                    T.address_of(idx_mapping[0]),
                    T.address_of(all_token_ids[0, 0]),
                    max_seq,
                    T.address_of(total_len[0]),
                    T.address_of(num_sampled[0]),
                    T.address_of(prev_source[0]),
                    T.address_of(slot_streak[0]),
                    T.address_of(ring_tokens[0]),
                    T.address_of(ring_head[0]),
                    T.address_of(ht8[0]),
                    T.address_of(ht6[0]),
                    T.address_of(dsml_pat[0, 0]),
                    T.address_of(dsml_pat_len[0]),
                    num_dsml_rules,
                    T.address_of(base_alloc[0]),
                    T.address_of(out_alloc[0]),
                    T.address_of(cand_out[0, 0]),
                    lookahead,
                    dspark_steps,
                    min_full_match,
                    use_shared_corpus,
                )

        return hybrid_copy_prepare

    fn = _build()
    _PREPARE_CACHE[key] = fn
    return fn


def _get_propose_kernel(max_seq: int, lookahead: int, dspark_steps: int):
    key = (max_seq, lookahead, dspark_steps)
    if key in _PROPOSE_CACHE:
        return _PROPOSE_CACHE[key]

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _build():
        R = T.dynamic("R")
        MR = T.dynamic("MR")
        RS = T.dynamic("RS")
        HS = T.dynamic("HS")

        @T.prim_func
        def hybrid_copy_propose(
            idx_mapping: T.Tensor((R,), T.int64),
            all_token_ids: T.Tensor((MR, max_seq), T.int32),
            total_len: T.Tensor((MR,), T.int32),
            base_chosen: T.Tensor((R, 3), T.int32),
            base_drafts: T.Tensor((R, lookahead), T.int64),
            base_conf: T.Tensor((R, lookahead), T.float32),
            dspark_drafts: T.Tensor((R, dspark_steps), T.int64),
            dspark_conf: T.Tensor((R, dspark_steps), T.float32),
            ring_tokens: T.Tensor((RS,), T.int32),
            ring_head: T.Tensor((1,), T.int32),
            ht8: T.Tensor((HS,), T.int32),
            cand_in: T.Tensor((R, 4), T.int32),
            dsml_pat: T.Tensor((MAX_DSML_RULES, MAX_PAT_LEN), T.int32),
            dsml_pat_len: T.Tensor((MAX_DSML_RULES,), T.int32),
            dsml_cont: T.Tensor((MAX_DSML_RULES, MAX_CONT_LEN), T.int32),
            dsml_cont_len: T.Tensor((MAX_DSML_RULES,), T.int32),
            dsml_conf: T.Tensor((MAX_DSML_RULES,), T.float32),
            out_drafts: T.Tensor((R, lookahead), T.int64),
            out_conf: T.Tensor((R, lookahead), T.float32),
            out_source: T.Tensor((R,), T.int32),
            slot_source: T.Tensor((MR,), T.int32),
            slot_streak: T.Tensor((MR,), T.int32),
            num_dsml_rules: T.int32,
            corpus_decay: T.float32,
            hybrid_decay: T.float32,
            use_shared_corpus: T.int32,
        ):
            with T.Kernel(R, threads=32) as (bx):
                T.import_source(_HYBRID_COPY_CUDA_HEADER)
                lane = T.get_thread_binding(0)
                T.call_extern(
                    "handle",
                    "hc_propose_warp_dev",
                    bx,
                    lane,
                    T.address_of(idx_mapping[0]),
                    T.address_of(all_token_ids[0, 0]),
                    max_seq,
                    T.address_of(total_len[0]),
                    T.address_of(base_chosen[0, 0]),
                    T.address_of(base_drafts[0, 0]),
                    T.address_of(base_conf[0, 0]),
                    T.address_of(dspark_drafts[0, 0]),
                    T.address_of(dspark_conf[0, 0]),
                    T.address_of(ring_tokens[0]),
                    T.address_of(ring_head[0]),
                    T.address_of(ht8[0]),
                    T.address_of(cand_in[0, 0]),
                    T.address_of(dsml_pat[0, 0]),
                    T.address_of(dsml_pat_len[0]),
                    T.address_of(dsml_cont[0, 0]),
                    T.address_of(dsml_cont_len[0]),
                    T.address_of(dsml_conf[0]),
                    num_dsml_rules,
                    T.address_of(out_drafts[0, 0]),
                    T.address_of(out_conf[0, 0]),
                    T.address_of(out_source[0]),
                    T.address_of(slot_source[0]),
                    T.address_of(slot_streak[0]),
                    lookahead,
                    dspark_steps,
                    corpus_decay,
                    hybrid_decay,
                    use_shared_corpus,
                )

        return hybrid_copy_propose

    fn = _build()
    _PROPOSE_CACHE[key] = fn
    return fn


@dataclass
class DSMLRule:
    pattern: Sequence[int]
    continuation: Sequence[int]
    confidence: float = 0.94


def build_dsml_rules_from_tokenizer(tokenizer) -> list[DSMLRule]:
    """Tokenize canonical DeepSeek-V4.1 DSML tool-call transitions without special BOS."""
    rules: list[DSMLRule] = []
    seen: set[tuple[int, ...]] = set()
    for pat_txt, cont_txt, conf in DEFAULT_DSML_TEXT_RULES:
        p_ids = tokenizer.encode(pat_txt, add_special_tokens=False)
        c_ids = tokenizer.encode(cont_txt, add_special_tokens=False)
        if not p_ids or not c_ids:
            continue
        if len(p_ids) > MAX_PAT_LEN:
            p_ids = p_ids[-MAX_PAT_LEN:]
        if len(c_ids) > MAX_CONT_LEN:
            c_ids = c_ids[:MAX_CONT_LEN]
        key = tuple(p_ids)
        if key in seen:
            continue
        seen.add(key)
        rules.append(DSMLRule(p_ids, c_ids, conf))
        if len(rules) >= MAX_DSML_RULES:
            break
    return rules


class HybridCopyExtension:
    """GPU-resident hybrid copy-drafting extension for ``CopyDrafter``.

    When ``shared_corpus=False`` (default), zero cross-request state is allocated
    or read: every proposal uses strictly the request's own history and static
    DSML grammar rules.
    """

    def __init__(
        self,
        max_reqs: int,
        max_seq: int,
        lookahead: int = 31,
        dspark_steps: int = 5,
        min_full_match: int = 16,
        shared_corpus: bool = False,
        corpus_decay: float = 0.94,
        hybrid_decay: float = 0.80,
        dsml_rules: Sequence[DSMLRule] = (),
        device: torch.device | str = "cuda",
    ):
        if max_reqs < 1 or max_seq < 1:
            raise ValueError(f"max_reqs ({max_reqs}) and max_seq ({max_seq}) must be >= 1")
        if dspark_steps < 1 or dspark_steps > 5:
            raise ValueError(f"dspark_steps must be in [1, 5], got {dspark_steps}")
        if lookahead < dspark_steps:
            raise ValueError(f"lookahead ({lookahead}) must be >= dspark_steps ({dspark_steps})")
        self.max_reqs = max_reqs
        self.max_seq = max_seq
        self.lookahead = lookahead
        self.dspark_steps = dspark_steps
        self.min_full_match = min_full_match
        self.shared_corpus = bool(shared_corpus)
        self.corpus_decay = float(corpus_decay)
        self.hybrid_decay = float(hybrid_decay)
        self.device = torch.device(device)

        if self.shared_corpus:
            self.ring_tokens = torch.full((RING_SIZE,), -1, dtype=torch.int32, device=self.device)
            self.ring_head = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.ht8 = torch.full((HT_SIZE,), -1, dtype=torch.int32, device=self.device)
            self.ht6 = torch.full((HT_SIZE,), -1, dtype=torch.int32, device=self.device)
            self.slot_upto = torch.zeros((max_reqs,), dtype=torch.int32, device=self.device)
            self._append_fn = _get_append_kernel(max_seq)
        else:
            # Tiny 1-element dummy buffers so kernel signature stays uniform with 0 MiB overhead
            self.ring_tokens = torch.full((1,), -1, dtype=torch.int32, device=self.device)
            self.ring_head = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.ht8 = torch.full((1,), -1, dtype=torch.int32, device=self.device)
            self.ht6 = torch.full((1,), -1, dtype=torch.int32, device=self.device)
            self.slot_upto = None
            self._append_fn = None

        self.slot_source = torch.zeros((max_reqs,), dtype=torch.int32, device=self.device)
        self.slot_streak = torch.zeros((max_reqs,), dtype=torch.int32, device=self.device)
        self._zero_sampled = torch.zeros((max_reqs,), dtype=torch.int32, device=self.device)

        self.cand_buf = torch.zeros((max_reqs, 4), dtype=torch.int32, device=self.device)
        self.out_alloc = torch.full((max_reqs,), dspark_steps, dtype=torch.int32, device=self.device)
        self.out_drafts = torch.full((max_reqs, lookahead), -1, dtype=torch.int64, device=self.device)
        self.out_conf = torch.zeros((max_reqs, lookahead), dtype=torch.float32, device=self.device)
        self.out_source = torch.zeros((max_reqs,), dtype=torch.int32, device=self.device)

        self.dsml_pat = torch.zeros((MAX_DSML_RULES, MAX_PAT_LEN), dtype=torch.int32, device=self.device)
        self.dsml_pat_len = torch.zeros((MAX_DSML_RULES,), dtype=torch.int32, device=self.device)
        self.dsml_cont = torch.zeros((MAX_DSML_RULES, MAX_CONT_LEN), dtype=torch.int32, device=self.device)
        self.dsml_cont_len = torch.zeros((MAX_DSML_RULES,), dtype=torch.int32, device=self.device)
        self.dsml_conf = torch.zeros((MAX_DSML_RULES,), dtype=torch.float32, device=self.device)
        self.num_dsml_rules = 0
        self.load_dsml_rules(dsml_rules)

        self._prepare_fn = _get_prepare_kernel(max_seq, lookahead, dspark_steps, min_full_match)
        self._propose_fn = _get_propose_kernel(max_seq, lookahead, dspark_steps)

    def load_dsml_rules(self, rules: Sequence[DSMLRule]) -> None:
        self.dsml_pat.zero_()
        self.dsml_pat_len.zero_()
        self.dsml_cont.zero_()
        self.dsml_cont_len.zero_()
        self.dsml_conf.zero_()
        n = min(len(rules), MAX_DSML_RULES)
        for i in range(n):
            r = rules[i]
            pl = min(len(r.pattern), MAX_PAT_LEN)
            cl = min(len(r.continuation), MAX_CONT_LEN)
            self.dsml_pat[i, :pl] = torch.tensor(r.pattern[:pl], dtype=torch.int32, device=self.device)
            self.dsml_pat_len[i] = pl
            self.dsml_cont[i, :cl] = torch.tensor(r.continuation[:cl], dtype=torch.int32, device=self.device)
            self.dsml_cont_len[i] = cl
            self.dsml_conf[i] = float(r.confidence)
        self.num_dsml_rules = n

    def reset_slots(self, rows: torch.Tensor) -> None:
        """Reset per-slot state for newly admitted requests (zero host sync)."""
        if self.slot_upto is not None:
            self.slot_upto.index_fill_(0, rows, 0)
        self.slot_source.index_fill_(0, rows, 0)
        self.slot_streak.index_fill_(0, rows, 0)

    def update_corpus(
        self,
        idx_mapping: torch.Tensor,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
    ) -> None:
        if not self.shared_corpus or self._append_fn is None:
            return
        self._append_fn(
            idx_mapping,
            all_token_ids,
            total_len,
            self.slot_upto,
            self.ring_tokens,
            self.ring_head,
            self.ht8,
            self.ht6,
        )

    def prepare_alloc(
        self,
        idx_mapping: torch.Tensor,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
        base_alloc: torch.Tensor,
        num_sampled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_reqs = idx_mapping.shape[0]
        out_a = self.out_alloc[:num_reqs]
        cand = self.cand_buf[:num_reqs]
        ns = self._zero_sampled[:num_reqs] if num_sampled is None else num_sampled[:num_reqs]
        self._prepare_fn(
            idx_mapping,
            all_token_ids,
            total_len,
            ns,
            self.slot_source,
            self.slot_streak,
            self.ring_tokens,
            self.ring_head,
            self.ht8,
            self.ht6,
            self.dsml_pat,
            self.dsml_pat_len,
            base_alloc[:num_reqs],
            out_a,
            cand,
            self.num_dsml_rules,
            1 if self.shared_corpus else 0,
        )
        return out_a

    def propose(
        self,
        idx_mapping: torch.Tensor,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
        base_chosen: torch.Tensor,
        base_drafts: torch.Tensor,
        base_conf: torch.Tensor,
        dspark_drafts: torch.Tensor,
        dspark_conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_reqs = idx_mapping.shape[0]
        od = self.out_drafts[:num_reqs]
        oc = self.out_conf[:num_reqs]
        osrc = self.out_source[:num_reqs]
        self._propose_fn(
            idx_mapping,
            all_token_ids,
            total_len,
            base_chosen[:num_reqs],
            base_drafts[:num_reqs],
            base_conf[:num_reqs],
            dspark_drafts[:num_reqs],
            dspark_conf[:num_reqs],
            self.ring_tokens,
            self.ring_head,
            self.ht8,
            self.cand_buf[:num_reqs],
            self.dsml_pat,
            self.dsml_pat_len,
            self.dsml_cont,
            self.dsml_cont_len,
            self.dsml_conf,
            od,
            oc,
            osrc,
            self.slot_source,
            self.slot_streak,
            self.num_dsml_rules,
            self.corpus_decay,
            self.hybrid_decay,
            1 if self.shared_corpus else 0,
        )
        return od, oc, osrc
