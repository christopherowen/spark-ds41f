# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang kernels of copy drafting (``copy_drafts.CopyDrafter``).

A request matches its own token history up to its current length. The longest
exact suffix match (up to ``MAX_LEVEL`` tokens) wins. Within the same exact
match length, prefer a source with the full lookahead remaining, breaking ties
by latest position; if none has that much continuation, use the source with the
most remaining tokens. Short copies remain available.

``copy_match`` writes packed ``int64`` scores ``(run << 32) | priority`` into
``sources`` (``-1`` for no match). A full source at end ``e`` has priority
``e + lookahead``; a shorter one has priority ``length - e``
(``1 .. lookahead - 1``). Valid priorities never exceed ``length + lookahead``
and fit in the low 32 bits, so a single plain ``int64`` max reduction orders
exact match length, full-vs-short continuation, and recency without atomics or
extra buffers. ``copy_alloc`` decodes the low 32 bits back to the source
position using the same lookahead and the same step's length.

Short contexts (``<= _DENSE_SCAN_LIMIT``) are scanned densely in full in
32-element aligned warp tiles latest first, followed by short continuations in
block 0. Because tiles visit strictly decreasing priorities within each warp,
a warp reduces its best packed score across all 32 lanes whenever any lane
improves it and raises its required match length ``need_len`` to
``best_len + 1``, probing a four-point anchor filter (``key[0]``, ``key[1]``,
``key[need_len // 2]``, and ``key[need_len - 1]``) before walking a candidate
suffix in 8-token parallel steps.

Longer contexts (``> _DENSE_SCAN_LIMIT``) combine a dense scan over the most
recent ``_RECENT_WINDOW`` tokens with an O(1) per-request 8-stride GPU 8-gram
hash index (``copy_index``). Every ``>= 16``-token match ending at ``e``
contains an 8-aligned 8-gram ending at ``a = (e // 8) * 8`` with
``delta = e - a`` in ``0..7``, and longer matches contain additional 8-aligned
8-grams across ``delta in 0..248``. Probing all ``delta in 0..248`` across 4
ways in parallel recovers matches anywhere in the request's history up to 1M
tokens while keeping the hash table strictly per-slot (zero cross-request
sharing). ``copy_index`` inserts only new 8-aligned positions beyond each
slot's ``indexed_upto`` cursor, each through an ``atomicMax`` cascade down the
bucket's four ways (a way keeps the larger of its entry and the carry and passes
the smaller on), so a bucket holds its four largest entries, the latest positions
of the current generation, whatever order the threads insert in: every TP rank
indexes a request identically and proposes the same copy. ``copy_match`` advances
``indexed_upto`` once the index pass completes.

- ``copy_alloc``: a warp a request, before the drafter's proposal is needed.
  First the copy state of the request's last proposal is updated from this
  step's verification of it: a copy whose live verified drafts (its admitted
  drafts, at most the dead-row cut) were all accepted doubles its cap (from
  ``initial`` up to the lookahead), a partial acceptance of at least ``initial``
  steps the cap down one doubling, and a shorter acceptance or a proposal
  without a copy returns it to ``initial``. The accepted and judged drafts
  update the request's acceptance estimate (decayed counts over a prior). Then
  a single ``int64`` warp max reduction over the chunks selects the winning
  score, decodes its source position, and writes the choice (``chosen``: the
  source, the ``min(cap, total_len - source)`` drafts it offers, and the
  ``min(2 cap, lookahead, total_len - source)`` the next proposal offers if
  this one is accepted in full; ``estimates``: the estimate) and ``alloc``.
- ``copy_apply``: a warp a request, once DSpark has drafted: the proposal of
  ``copy_alloc``'s choice when its cumulative geometric survival yield
  (``sum_{j=1..offered} estimate^j``) is at least DSpark's cumulative survival
  yield (``sum_j prod_{m<=j} dspark_confidences[r, m]``), each copied token at
  the estimate as its confidence and as its planned confidence up to the next
  proposal's drafts; otherwise DSpark's drafts and confidences, with the slot's
  pending copy state cleared so the next step does not judge DSpark's tokens as
  a copy proposal.

Every launch has a fixed grid for its request count, no host synchronization and
no dynamic allocation, so it can be captured in a CUDA graph.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shapes must resolve.
import torch

from spark_ds41.tilelang import pdl
from vllm.config.speculative import CopyDraftsConfig
from vllm.tilelang_utils import T, tilelang
from spark_ds41.sampling.tilelang_inputs import (
    _DTYPES,
    _PASS,
    RUNNER_IDX_DTYPE,
    _call,
    _kernel,
)

MAX_LEVEL = CopyDraftsConfig.MAX_LEVEL
# Blocks a request's history spreads over (copy_index / copy_match).
CHUNKS = 32
_MATCH_THREADS = 256
_MATCH_WARPS = _MATCH_THREADS // 32
_SELECT_THREADS = 32
# The acceptance estimate: (hits + PRIOR_HITS) / (trials + PRIOR_TRIALS), the
# counts decayed by DECAY at each verified copy, so a copy that starts is
# trusted at 0.95 and the estimate follows the request's last ten or so copies.
PRIOR_HITS = 19.0
PRIOR_TRIALS = 20.0
DECAY = 0.9
# The cap doubles at most this many times (initial << 16 exceeds any lookahead).
MAX_DOUBLINGS = 16
# Copy state columns: int32 (doublings, pending drafts), float32 (hits, trials).
STATE_COLUMNS = 2
# Per-slot edit/cursor tracking (all 0 at a request's start):
#   int32: (cur_p1, prev_len, since, change_p1, eq, pend_old_p1, pend_new,
#           pending_kind, pending_x, lay_early)
#   float32: (same, hr, ht, h2, t2, f_h[0..8], f_t[0..8], first_conf)
RESUME_INT_COLUMNS = 10
RESUME_FLOAT_COLUMNS = 24
CHANGE_NEAR_TOKENS = 32
CHANGE_ODDS = 3.0
CHANGE_AGREE_DISCOUNT = 0.3
CHANGE_DISAGREE_WEIGHT = 0.5
PROB_EPS = 1e-4
COPY_TOKEN_DECAY = 0.99
WORD_SLOTS = _SELECT_THREADS
WORD_TABLE_WIDTH = WORD_SLOTS * 3  # (old_tok, new_tok, count) * 32 = 384 B/slot
WORD_PRIOR_WEIGHT = 0.5
CURSOR_WINDOW = 32
CURSOR_BACK = 8
CURSOR_HOLD = 64
CURSOR_MIN_EQUAL = 3
CURSOR_LAY_EQUAL = 5
CURSOR_MIN_SHARE = 0.60
CURSOR_SPAN = 32.0
CURSOR_INIT_SHARE = 0.40
CURSOR_TAIL_PRIOR = 0.88
CURSOR_TAIL_WEIGHT = 10.0
CURSOR_TAIL_DECAY = 0.98
CURSOR_FIRST_WEIGHT = 4.0
CURSOR_RATE_PRICE = 0.20
# copy_alloc's choice of a request: (source, offered drafts, next drafts).
# A negative offered count encodes short-suffix splice-only mode (8 <= run < min_match)
# with ``avail = -offered <= block`` continuation tokens and zero extra batch rows.
CHOSEN_COLUMNS = 3
SPLICE_MIN_MATCH = 8
SPLICE_CONF_THRESHOLD = 0.80
SPLICE_AGREE_CONF = 0.88
SPLICE_TAIL_CONF = 0.82

# Per-slot 8-stride 8-gram hash table geometry for >32K contexts:
# 32,768 buckets * 4 ways * 4 bytes = 512 KiB per slot (8 MiB at 16 reqs,
# 16 MiB at 32 reqs). Strictly per-slot: zero cross-request sharing.
# Each int32 entry packs (gen << 17) | (a >> 3): 17 bits hold 8-aligned
# positions up to 1,048,568 (full 1M context) and 14 positive bits hold a
# per-slot generation tag (1..16,383). Slot reuse bumps the slot's generation
# instead of zeroing 512 KiB; only 14-bit wraparound clears the row.
HASH_BUCKETS = 32768
HASH_WAYS = 4
HASH_TABLE_WIDTH = HASH_BUCKETS * HASH_WAYS
INDEX_STRIDE = 8
INDEX_GRAM = 8
INDEX_STATE_COLUMNS = 4  # (indexed_upto, generation, cursor_src_p1, cursor_len)
_HASH_POS_BITS = 17
_HASH_POS_MASK = (1 << _HASH_POS_BITS) - 1
_HASH_MAX_GEN = (1 << (31 - _HASH_POS_BITS)) - 1
_HASH_PROBE_BLOCKS = 4  # 4 * 256 = 1024 lanes = 256 deltas * 4 ways

assert MAX_LEVEL == _MATCH_THREADS, "a thread loads one key token"
assert CHUNKS == _SELECT_THREADS, "a lane reads one chunk's source"
assert _HASH_PROBE_BLOCKS * _MATCH_THREADS == MAX_LEVEL * HASH_WAYS

# Contexts up to _DENSE_SCAN_LIMIT are scanned densely in full; longer contexts
# scan the newest _RECENT_WINDOW tokens densely and probe the per-slot 8-gram
# hash index across the entire earlier history.
_DENSE_SCAN_LIMIT = 32768
_RECENT_WINDOW = 16384


@T.macro
def _hash8(t0, t1, t2, t3, t4, t5, t6, t7, bucket_out):
    h = T.alloc_var(T.uint32, init=T.uint32(2166136261))
    h = (h ^ T.cast(t0, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t1, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t2, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t3, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t4, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t5, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t6, T.uint32)) * T.uint32(16777619)
    h = (h ^ T.cast(t7, T.uint32)) * T.uint32(16777619)
    h = h ^ (h >> T.uint32(16))
    h = h * T.uint32(0x85EBCA6B)
    h = h ^ (h >> T.uint32(13))
    bucket_out[0] = T.cast(h & T.uint32(HASH_BUCKETS - 1), T.int32)


@tilelang.jit(pass_configs=_PASS)
def copy_index_kernel(idx_dtype: str):
    """Incrementally index 8-aligned 8-grams into each slot's hash table when
    the request length exceeds ``_DENSE_SCAN_LIMIT``."""
    num_reqs = T.dynamic("num_reqs")
    history_rows, history_cols, history_stride = T.dynamic(
        "history_rows, history_cols, history_stride"
    )
    total_rows = T.dynamic("total_rows")
    grid_threads = CHUNKS * _MATCH_THREADS

    @T.prim_func
    def copy_index(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        history: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        total_len: T.Tensor((total_rows,), T.int32),
        indexed_upto: T.Tensor((total_rows, INDEX_STATE_COLUMNS), T.int32),
        hash_table: T.Tensor((total_rows, HASH_TABLE_WIDTH), T.int32),
    ):
        with T.Kernel(num_reqs, CHUNKS, threads=_MATCH_THREADS) as (r, c):
            pdl.chain()
            tx = T.get_thread_binding()
            slot = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            bucket = T.alloc_local((1,), T.int32)
            carry = T.alloc_local((1,), T.int32)
            if slot >= 0:
                length = total_len[slot]
                if length > _DENSE_SCAN_LIMIT:
                    prev = indexed_upto[slot, 0]
                    gen = T.max(indexed_upto[slot, 1], T.int32(1))
                    end_aligned = (
                        (length - _RECENT_WINDOW) // INDEX_STRIDE
                    ) * INDEX_STRIDE
                    first_a = T.max(prev + INDEX_STRIDE, INDEX_GRAM)
                    tid = c * _MATCH_THREADS + tx
                    a = T.alloc_var(
                        T.int32, init=first_a + tid * INDEX_STRIDE
                    )
                    while a <= end_aligned and (a >> 3) <= _HASH_POS_MASK:
                        _hash8(
                            history[slot, a - 8],
                            history[slot, a - 7],
                            history[slot, a - 6],
                            history[slot, a - 5],
                            history[slot, a - 4],
                            history[slot, a - 3],
                            history[slot, a - 2],
                            history[slot, a - 1],
                            bucket,
                        )
                        # Max cascade: each way keeps the larger of its entry and
                        # the carry and passes the smaller on, so a bucket ends
                        # holding its four largest entries in descending order
                        # whatever order the threads insert in: every TP rank
                        # builds the same table, and so proposes the same copy.
                        # The current generation outranks every stale entry.
                        carry[0] = (gen << _HASH_POS_BITS) | (a >> 3)
                        base = bucket[0] * HASH_WAYS
                        for w in T.unroll(HASH_WAYS):
                            if carry[0] > 0:
                                old = T.call_extern(
                                    "int32",
                                    "atomicMax",
                                    T.address_of(hash_table[slot, base + w]),
                                    carry[0],
                                )
                                if old == carry[0]:
                                    carry[0] = 0
                                else:
                                    carry[0] = T.min(old, carry[0])
                        a += grid_threads * INDEX_STRIDE

    return copy_index


@tilelang.jit(pass_configs=_PASS)
def copy_match_kernel(min_match: int, lookahead: int, idx_dtype: str):
    """See the module docstring: each block's best packed ``(run << 32) | priority`` score."""
    assert 1 <= lookahead <= _MATCH_THREADS
    second_offset = 2 if min_match >= 2 else 1
    num_reqs = T.dynamic("num_reqs")
    history_rows, history_cols, history_stride = T.dynamic(
        "history_rows, history_cols, history_stride"
    )
    total_rows = T.dynamic("total_rows")
    span = CHUNKS * _MATCH_THREADS  # window ends a pass of the grid covers

    @T.macro
    def count_run(slot, history, key, e, run, stepping, ok):
        run[0] = 0
        stepping[0] = 1
        while run[0] + 8 <= MAX_LEVEL and run[0] + 8 <= e and stepping[0] != 0:
            ok[0] = (
                T.if_then_else(history[slot, e - 1 - run[0]] == key[run[0]], 1, 0)
                & T.if_then_else(
                    history[slot, e - 2 - run[0]] == key[run[0] + 1], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 3 - run[0]] == key[run[0] + 2], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 4 - run[0]] == key[run[0] + 3], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 5 - run[0]] == key[run[0] + 4], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 6 - run[0]] == key[run[0] + 5], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 7 - run[0]] == key[run[0] + 6], 1, 0
                )
                & T.if_then_else(
                    history[slot, e - 8 - run[0]] == key[run[0] + 7], 1, 0
                )
            )
            if ok[0] != 0:
                run[0] = run[0] + 8
            else:
                stepping[0] = 0
        while (
            run[0] < MAX_LEVEL
            and run[0] < e
            and history[slot, e - 1 - run[0]] == key[run[0]]
        ):
            run[0] = run[0] + 1

    @T.macro
    def evaluate_end(
        slot,
        history,
        key,
        k0,
        k1,
        e,
        priority,
        need_len,
        half_idx,
        k_half,
        k_need,
        matched,
        run,
        stepping,
        ok,
        best,
        hit,
    ):
        matched[0] = 0
        if (
            e >= need_len[0]
            and history[slot, e - 1] == k0
            and history[slot, e - second_offset] == k1
            and history[slot, e - 1 - half_idx[0]] == k_half[0]
            and history[slot, e - need_len[0]] == k_need[0]
        ):
            matched[0] = 1
        if matched[0] != 0:
            count_run(slot, history, key, e, run, stepping, ok)
            if run[0] >= need_len[0]:
                score = (T.cast(run[0], T.int64) << 32) | T.cast(priority, T.int64)
                if score > best[0]:
                    best[0] = score
                    hit[0] = 1

    @T.macro
    def sync_warp_state(key, best, need_len, half_idx, k_half, k_need, searching):
        for distance in (16, 8, 4, 2, 1):
            best[0] = T.max(best[0], T.shfl_xor(best[0], distance))
        best_len = T.cast(best[0] >> 32, T.int32)
        if best_len >= MAX_LEVEL:
            searching[0] = 0
        elif best_len >= need_len[0]:
            need_len[0] = best_len + 1
            half_idx[0] = T.min(T.max(need_len[0] // 2, 1), MAX_LEVEL - 1)
            k_half[0] = key[half_idx[0]]
            k_need[0] = key[need_len[0] - 1]

    @T.prim_func
    def copy_match(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        history: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        total_len: T.Tensor((total_rows,), T.int32),
        indexed_upto: T.Tensor((total_rows, INDEX_STATE_COLUMNS), T.int32),
        hash_table: T.Tensor((total_rows, HASH_TABLE_WIDTH), T.int32),
        sources: T.Tensor((num_reqs, CHUNKS), T.int64),
    ):
        with T.Kernel(num_reqs, CHUNKS, threads=_MATCH_THREADS) as (r, c):
            pdl.chain()
            tx = T.get_thread_binding()
            key = T.alloc_shared((MAX_LEVEL,), T.int32)
            partial = T.alloc_shared((_MATCH_WARPS,), T.int64)
            best = T.alloc_local((1,), T.int64)
            hit = T.alloc_local((1,), T.int32)
            matched = T.alloc_local((1,), T.int32)
            need_len = T.alloc_local((1,), T.int32)
            half_idx = T.alloc_local((1,), T.int32)
            k_half = T.alloc_local((1,), T.int32)
            k_need = T.alloc_local((1,), T.int32)
            run = T.alloc_local((1,), T.int32)
            stepping = T.alloc_local((1,), T.int32)
            ok = T.alloc_local((1,), T.int32)
            searching = T.alloc_local((1,), T.int32)
            bucket = T.alloc_local((1,), T.int32)
            slot = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            length = T.alloc_var(T.int32, init=0)
            if slot >= 0:
                length = total_len[slot]
            full_last = T.alloc_var(T.int32, init=length - lookahead)
            top_aligned = T.alloc_var(
                T.int32,
                init=T.if_then_else(
                    full_last >= min_match, ((full_last + 31) // 32) * 32, 0
                ),
            )
            if length <= min_match or (
                c > 0 and top_aligned - c * _MATCH_THREADS < min_match
            ):
                # The block's share is empty: no end to compare
                # (the branch is the whole block's, so no barrier diverges).
                if tx == 0:
                    sources[r, c] = T.int64(-1)
            else:
                # The key: the context's last tokens, latest first.
                key[tx] = -1
                if tx < length:
                    key[tx] = history[slot, length - 1 - tx]
                best[0] = T.int64(-1)
                T.sync_threads()
                k0 = T.alloc_var(T.int32, init=key[0])
                k1 = T.alloc_var(T.int32, init=key[second_offset - 1])
                need_len[0] = min_match
                half_idx[0] = T.min(T.max(min_match // 2, 1), MAX_LEVEL - 1)
                k_half[0] = key[half_idx[0]]
                k_need[0] = key[min_match - 1]
                # Commit the indexed_upto cursor after copy_index completed.
                if length > _DENSE_SCAN_LIMIT and c == 0 and tx == 0:
                    indexed_upto[slot, 0] = (
                        (length - _RECENT_WINDOW) // INDEX_STRIDE
                    ) * INDEX_STRIDE
                # Forward-locality cursor fast path: if the previous copy's
                # continuation matches at cursor_e = last_src + delta_len,
                # short-circuit immediately on a MAX_LEVEL hit or tighten
                # need_len before scanning history.
                c_src_p1 = T.alloc_var(T.int32, init=indexed_upto[slot, 2])
                c_len = T.alloc_var(T.int32, init=indexed_upto[slot, 3])
                cursor_e = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(
                        c_src_p1 > 0 and c_len > 0 and length > c_len,
                        (c_src_p1 - 1) + (length - c_len),
                        T.int32(-1),
                    ),
                )
                if tx == 0:
                    partial[0] = T.int64(-1)
                    if min_match <= cursor_e and cursor_e <= full_last:
                        evaluate_end(
                            slot,
                            history,
                            key,
                            k0,
                            k1,
                            cursor_e,
                            cursor_e + lookahead,
                            need_len,
                            half_idx,
                            k_half,
                            k_need,
                            matched,
                            run,
                            stepping,
                            ok,
                            best,
                            hit,
                        )
                        partial[0] = best[0]
                        best[0] = T.int64(-1)
                T.sync_threads()
                cursor_score = T.alloc_var(T.int64, init=partial[0])
                T.sync_threads()
                searching[0] = 1
                if cursor_score >= 0:
                    cursor_run = T.cast(cursor_score >> 32, T.int32)
                    if c == 0 and tx == 0:
                        best[0] = cursor_score
                    if cursor_run >= MAX_LEVEL:
                        searching[0] = 0
                    elif cursor_run >= need_len[0]:
                        need_len[0] = cursor_run + 1
                        half_idx[0] = T.min(T.max(need_len[0] // 2, 1), MAX_LEVEL - 1)
                        k_half[0] = key[half_idx[0]]
                        k_need[0] = key[need_len[0] - 1]
                # Post-edit forward re-entry probe: one parallel 256-token wave
                # immediately after cursor_e in block 0 before full scan.
                if c == 0 and searching[0] != 0 and cursor_e >= 0:
                    hit[0] = 0
                    e_fwd = cursor_e + 1 + tx
                    if min_match <= e_fwd and e_fwd <= full_last:
                        evaluate_end(
                            slot,
                            history,
                            key,
                            k0,
                            k1,
                            e_fwd,
                            e_fwd + lookahead,
                            need_len,
                            half_idx,
                            k_half,
                            k_need,
                            matched,
                            run,
                            stepping,
                            ok,
                            best,
                            hit,
                        )
                    if (
                        T.call_extern(
                            "int32",
                            "__any_sync",
                            T.uint32(0xFFFFFFFF),
                            hit[0] != 0,
                        )
                        != 0
                    ):
                        sync_warp_state(
                            key,
                            best,
                            need_len,
                            half_idx,
                            k_half,
                            k_need,
                            searching,
                        )
                # Stage 1: full continuations (e in [min_match, full_last]) in
                # 32-element aligned warp tiles from highest priority down.
                warp_tile = T.alloc_var(
                    T.int32,
                    init=top_aligned - (c + 1) * _MATCH_THREADS + (tx // 32) * 32,
                )
                if length <= _DENSE_SCAN_LIMIT:
                    while warp_tile + 32 >= min_match and searching[0] != 0:
                        hit[0] = 0
                        e = warp_tile + tx % 32 + 1
                        if min_match <= e and e <= full_last:
                            evaluate_end(
                                slot,
                                history,
                                key,
                                k0,
                                k1,
                                e,
                                e + lookahead,
                                need_len,
                                half_idx,
                                k_half,
                                k_need,
                                matched,
                                run,
                                stepping,
                                ok,
                                best,
                                hit,
                            )
                        if (
                            T.call_extern(
                                "int32",
                                "__any_sync",
                                T.uint32(0xFFFFFFFF),
                                hit[0] != 0,
                            )
                            != 0
                        ):
                            sync_warp_state(
                                key,
                                best,
                                need_len,
                                half_idx,
                                k_half,
                                k_need,
                                searching,
                            )
                        warp_tile -= span
                else:
                    recent_floor = T.alloc_var(
                        T.int32, init=T.max(top_aligned - _RECENT_WINDOW, 0)
                    )
                    # Phase A: dense scan over the newest _RECENT_WINDOW tokens.
                    while warp_tile >= recent_floor and searching[0] != 0:
                        hit[0] = 0
                        e = warp_tile + tx % 32 + 1
                        if min_match <= e and e <= full_last:
                            evaluate_end(
                                slot,
                                history,
                                key,
                                k0,
                                k1,
                                e,
                                e + lookahead,
                                need_len,
                                half_idx,
                                k_half,
                                k_need,
                                matched,
                                run,
                                stepping,
                                ok,
                                best,
                                hit,
                            )
                        if (
                            T.call_extern(
                                "int32",
                                "__any_sync",
                                T.uint32(0xFFFFFFFF),
                                hit[0] != 0,
                            )
                            != 0
                        ):
                            sync_warp_state(
                                key,
                                best,
                                need_len,
                                half_idx,
                                k_half,
                                k_need,
                                searching,
                            )
                        warp_tile -= span

                    # Phase B: O(1) parallel probe of the per-slot 8-gram hash
                    # table across all 249 deltas (0..MAX_LEVEL-8) x 4 ways in
                    # blocks 0..3 for matches in [min_match, recent_floor].
                    if c < _HASH_PROBE_BLOCKS and searching[0] != 0:
                        gen = T.max(indexed_upto[slot, 1], T.int32(1))
                        delta = c * (_MATCH_THREADS // HASH_WAYS) + (tx // HASH_WAYS)
                        way = tx % HASH_WAYS
                        if delta <= MAX_LEVEL - INDEX_GRAM:
                            _hash8(
                                key[delta + 7],
                                key[delta + 6],
                                key[delta + 5],
                                key[delta + 4],
                                key[delta + 3],
                                key[delta + 2],
                                key[delta + 1],
                                key[delta],
                                bucket,
                            )
                            raw_cand = hash_table[
                                slot, bucket[0] * HASH_WAYS + way
                            ]
                            if (raw_cand >> _HASH_POS_BITS) == gen:
                                a_cand = (raw_cand & _HASH_POS_MASK) << 3
                                if a_cand > 0:
                                    e_cand = a_cand + delta
                                    if (
                                        min_match <= e_cand
                                        and e_cand <= recent_floor
                                    ):
                                        evaluate_end(
                                            slot,
                                            history,
                                            key,
                                            k0,
                                            k1,
                                            e_cand,
                                            e_cand + lookahead,
                                            need_len,
                                            half_idx,
                                            k_half,
                                            k_need,
                                            matched,
                                            run,
                                            stepping,
                                            ok,
                                            best,
                                            hit,
                                        )

                # Stage 2: short continuations (at most lookahead - 1 ends) in block 0.
                if c == 0 and searching[0] != 0:
                    e_short = T.max(min_match, full_last + 1) + tx
                    if e_short < length:
                        evaluate_end(
                            slot,
                            history,
                            key,
                            k0,
                            k1,
                            e_short,
                            length - e_short,
                            need_len,
                            half_idx,
                            k_half,
                            k_need,
                            matched,
                            run,
                            stepping,
                            ok,
                            best,
                            hit,
                        )
                for distance in (16, 8, 4, 2, 1):
                    best[0] = T.max(best[0], T.shfl_xor(best[0], distance))
                if tx % 32 == 0:
                    partial[tx // 32] = best[0]
                T.sync_threads()
                if tx == 0:
                    latest = T.alloc_var(T.int64, init=T.int64(-1))
                    for w in T.unroll(_MATCH_WARPS):
                        latest = T.max(latest, partial[w])
                    sources[r, c] = latest

    return copy_match


@T.macro
def _cursor_first_prior(x, out_prior):
    out_prior[0] = T.if_then_else(
        x <= 0,
        T.float32(0.05),
        T.if_then_else(
            x == 1,
            T.float32(0.30),
            T.if_then_else(
                x == 2,
                T.float32(0.60),
                T.if_then_else(
                    x <= 4,
                    T.float32(0.82),
                    T.if_then_else(
                        x == 5,
                        T.float32(0.85),
                        T.if_then_else(
                            x == 6,
                            T.float32(0.87),
                            T.if_then_else(
                                x == 7, T.float32(0.90), T.float32(0.92)
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


@tilelang.jit(pass_configs=_PASS)
def copy_alloc_kernel(
    min_match: int,
    lookahead: int,
    block: int,
    initial: int,
    idx_dtype: str,
    has_resume: bool = False,
):
    """See the module docstring: the copy state's update and the choice."""
    num_reqs = T.dynamic("num_reqs")
    history_rows, history_cols, history_stride = T.dynamic(
        "history_rows, history_cols, history_stride"
    )
    total_rows = T.dynamic("total_rows")
    state_rows = T.dynamic("state_rows")

    @T.prim_func
    def copy_alloc(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        history: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        total_len: T.Tensor((total_rows,), T.int32),
        sources: T.Tensor((num_reqs, CHUNKS), T.int64),
        num_sampled: T.Tensor((num_reqs,), T.int32),
        verified: T.Tensor((num_reqs,), T.int32),
        cut: T.Tensor((num_reqs,), T.int32),
        int_state: T.Tensor((state_rows, STATE_COLUMNS), T.int32),
        float_state: T.Tensor((state_rows, STATE_COLUMNS), T.float32),
        indexed_upto: T.Tensor((total_rows, INDEX_STATE_COLUMNS), T.int32),
        resume_int: T.Tensor((state_rows, RESUME_INT_COLUMNS), T.int32),
        resume_float: T.Tensor((state_rows, RESUME_FLOAT_COLUMNS), T.float32),
        word_table: T.Tensor((state_rows, WORD_TABLE_WIDTH), T.int32),
        draft_tags: T.Tensor((state_rows, lookahead), T.int32),
        chosen: T.Tensor((num_reqs, CHOSEN_COLUMNS), T.int32),
        estimates: T.Tensor((num_reqs,), T.float32),
        alloc: T.Tensor((num_reqs,), T.int32),
    ):
        with T.Kernel(num_reqs, threads=_SELECT_THREADS) as r:
            pdl.chain()
            tx = T.get_thread_binding()
            sh_w_old = T.alloc_shared((WORD_SLOTS,), T.int32)
            sh_w_new = T.alloc_shared((WORD_SLOTS,), T.int32)
            sh_w_cnt = T.alloc_shared((WORD_SLOTS,), T.int32)
            sh_ctrl = T.alloc_shared((4,), T.int32)
            slot = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            if has_resume and slot >= 0:
                sh_w_old[tx] = word_table[slot, 3 * tx]
                sh_w_new[tx] = word_table[slot, 3 * tx + 1]
                sh_w_cnt[tx] = word_table[slot, 3 * tx + 2]
            else:
                sh_w_old[tx] = 0
                sh_w_new[tx] = 0
                sh_w_cnt[tx] = 0
            T.sync_threads()
            # Single int64 max reduction over chunks: longest exact match wins,
            # breaking ties by priority (full continuation, then recency).
            best_score = T.alloc_var(T.int64, init=sources[r, tx])
            for step in (16, 8, 4, 2, 1):
                best_score = T.max(best_score, T.shfl_xor(best_score, step))
            best_run = T.alloc_var(
                T.int32,
                init=T.if_then_else(
                    best_score >= 0,
                    T.cast(best_score >> 32, T.int32),
                    T.int32(0),
                ),
            )
            source = T.alloc_var(
                T.int32,
                init=T.if_then_else(
                    best_score >= 0,
                    T.cast(best_score & T.int64(0xFFFFFFFF), T.int32),
                    T.int32(-1),
                ),
            )
            if tx == 0:
                sh_ctrl[0] = 0
                sh_ctrl[1] = 0
                sh_ctrl[2] = 0
                sh_ctrl[3] = 0
                if slot < 0:
                    chosen[r, 0] = -1
                    chosen[r, 1] = 0
                    chosen[r, 2] = 0
                    estimates[r] = T.float32(PRIOR_HITS / PRIOR_TRIALS)
                    alloc[r] = block
                else:
                    length = total_len[slot]
                    if source >= 0:
                        source = T.if_then_else(
                            source >= lookahead, source - lookahead, length - source
                        )
                    doublings = T.alloc_var(T.int32, init=int_state[slot, 0])
                    pending = int_state[slot, 1]
                    hits = T.alloc_var(T.float32, init=float_state[slot, 0])
                    trials = T.alloc_var(T.float32, init=float_state[slot, 1])
                    same = T.alloc_var(T.float32, init=T.float32(0.0))
                    hr = T.alloc_var(T.float32, init=T.float32(0.0))
                    ht = T.alloc_var(T.float32, init=T.float32(0.0))
                    h2 = T.alloc_var(T.float32, init=T.float32(0.0))
                    t2 = T.alloc_var(T.float32, init=T.float32(0.0))
                    prev_kind = T.alloc_var(T.int32, init=1)
                    prev_x = T.alloc_var(T.int32, init=0)
                    if has_resume:
                        same = resume_float[slot, 0]
                        hr = resume_float[slot, 1]
                        ht = resume_float[slot, 2]
                        h2 = resume_float[slot, 3]
                        t2 = resume_float[slot, 4]
                        prev_kind = resume_int[slot, 7]
                        prev_x = T.min(
                            T.max(resume_int[slot, 8], T.int32(0)),
                            T.int32(CURSOR_BACK),
                        )
                    if pending > 0 and num_sampled[r] > 0:
                        live = T.min(pending, T.min(verified[r], cut[r]))
                        if live > 0:
                            accepted = T.min(num_sampled[r] - 1, live)
                            doublings = T.if_then_else(
                                accepted >= live,
                                T.min(doublings + 1, MAX_DOUBLINGS),
                                T.if_then_else(
                                    accepted >= initial,
                                    T.max(doublings - 1, 0),
                                    0,
                                ),
                            )
                            if has_resume:
                                judged = T.min(accepted + 1, live)
                                for j in T.serial(judged):
                                    tag = draft_tags[slot, j]
                                    hit_j = T.if_then_else(
                                        j < accepted,
                                        T.float32(1.0),
                                        T.float32(0.0),
                                    )
                                    if tag == 1:
                                        hr = hr * T.float32(DECAY) + hit_j
                                        ht = ht * T.float32(DECAY) + T.float32(1.0)
                                    elif tag == 2:
                                        pass
                                    elif prev_kind != 2:
                                        hits = (
                                            hits * T.float32(COPY_TOKEN_DECAY)
                                            + hit_j
                                        )
                                        trials = (
                                            trials * T.float32(COPY_TOKEN_DECAY)
                                            + T.float32(1.0)
                                        )
                                    elif j == 0:
                                        first_hit = T.if_then_else(
                                            accepted > 0,
                                            T.float32(1.0),
                                            T.float32(0.0),
                                        )
                                        resume_float[slot, 5 + prev_x] = (
                                            resume_float[slot, 5 + prev_x]
                                            * T.float32(DECAY)
                                            + first_hit
                                        )
                                        resume_float[slot, 14 + prev_x] = (
                                            resume_float[slot, 14 + prev_x]
                                            * T.float32(DECAY)
                                            + T.float32(1.0)
                                        )
                                    else:
                                        h2 = (
                                            h2 * T.float32(CURSOR_TAIL_DECAY)
                                            + hit_j
                                        )
                                        t2 = (
                                            t2 * T.float32(CURSOR_TAIL_DECAY)
                                            + T.float32(1.0)
                                        )
                            else:
                                hits = hits * DECAY + T.cast(accepted, T.float32)
                                trials = trials * DECAY + T.cast(
                                    T.min(accepted + 1, live), T.float32
                                )
                    is_full_copy = source >= 0 and best_run >= min_match
                    if has_resume:
                        cur_p1 = T.alloc_var(T.int32, init=resume_int[slot, 0])
                        prev_len = T.alloc_var(T.int32, init=resume_int[slot, 1])
                        since = T.alloc_var(T.int32, init=resume_int[slot, 2])
                        change_p1 = T.alloc_var(T.int32, init=resume_int[slot, 3])
                        eq = T.alloc_var(T.int32, init=resume_int[slot, 4])
                        pend_old_p1 = T.alloc_var(T.int32, init=resume_int[slot, 5])
                        pend_new = T.alloc_var(T.int32, init=resume_int[slot, 6])
                        found_idx = T.alloc_local((1,), T.int32)
                        ins_idx = T.alloc_local((1,), T.int32)
                        min_cnt = T.alloc_local((1,), T.int32)
                        if (
                            prev_len > 0
                            and length > prev_len
                            and length - prev_len <= lookahead + 1
                        ):
                            take = length - prev_len
                            for step_i in T.serial(take):
                                pos = prev_len + step_i
                                if cur_p1 > 0 and (cur_p1 - 1) < pos:
                                    cur_idx = cur_p1 - 1
                                    u = history[slot, cur_idx]
                                    v = history[slot, pos]
                                    found_idx[0] = -1
                                    for m in T.serial(WORD_SLOTS):
                                        if sh_w_cnt[m] > 0 and sh_w_old[m] == u:
                                            found_idx[0] = m
                                    matched_word = T.if_then_else(
                                        found_idx[0] >= 0
                                        and sh_w_new[found_idx[0]] == v,
                                        1,
                                        0,
                                    )
                                    agreed_tok = T.if_then_else(
                                        u == v or matched_word != 0,
                                        T.float32(1.0),
                                        T.float32(0.0),
                                    )
                                    same = same * T.float32(
                                        1.0 - 1.0 / CURSOR_SPAN
                                    ) + agreed_tok * T.float32(1.0 / CURSOR_SPAN)
                                    if u == v:
                                        if change_p1 > 0:
                                            change_p1 = T.min(
                                                change_p1 + 1,
                                                T.int32(CHANGE_NEAR_TOKENS + 2),
                                            )
                                        eq = eq + 1
                                        if found_idx[0] >= 0:
                                            sh_w_cnt[found_idx[0]] = 0
                                        if pend_old_p1 > 0 and eq >= 2:
                                            w0 = pend_old_p1 - 1
                                            w1 = pend_new
                                            ins_idx[0] = -1
                                            for m in T.serial(WORD_SLOTS):
                                                if (
                                                    sh_w_cnt[m] > 0
                                                    and sh_w_old[m] == w0
                                                ):
                                                    ins_idx[0] = m
                                            if ins_idx[0] < 0:
                                                min_cnt[0] = T.int32(0x7FFFFFFF)
                                                ins_idx[0] = 0
                                                for m in T.serial(WORD_SLOTS):
                                                    if sh_w_cnt[m] < min_cnt[0]:
                                                        min_cnt[0] = sh_w_cnt[m]
                                                        ins_idx[0] = m
                                            sh_w_old[ins_idx[0]] = w0
                                            sh_w_new[ins_idx[0]] = w1
                                            sh_w_cnt[ins_idx[0]] = 1
                                            pend_old_p1 = 0
                                            pend_new = 0
                                    else:
                                        change_p1 = 1
                                        if matched_word != 0:
                                            sh_w_cnt[found_idx[0]] = (
                                                sh_w_cnt[found_idx[0]] + 1
                                            )
                                            eq = eq + 1
                                        else:
                                            if eq >= 2:
                                                pend_old_p1 = u + 1
                                                pend_new = v
                                            else:
                                                pend_old_p1 = 0
                                                pend_new = 0
                                            eq = 0
                                    cur_p1 = cur_p1 + 1
                            since = since + take
                        if num_sampled[r] > 0 or is_full_copy:
                            prev_len = length
                        if is_full_copy:
                            if cur_p1 == 0:
                                same = T.float32(CURSOR_INIT_SHARE)
                            cur_p1 = source + 1
                            since = 0
                        elif cur_p1 > 0 and since <= CURSOR_HOLD and length > 1:
                            sh_ctrl[0] = 1
                            sh_ctrl[1] = cur_p1 - 1
                            sh_ctrl[2] = length
                        resume_int[slot, 0] = cur_p1
                        resume_int[slot, 1] = prev_len
                        resume_int[slot, 2] = since
                        resume_int[slot, 3] = change_p1
                        resume_int[slot, 4] = eq
                        resume_int[slot, 5] = pend_old_p1
                        resume_int[slot, 6] = pend_new
                        resume_float[slot, 0] = same
                        resume_float[slot, 1] = hr
                        resume_float[slot, 2] = ht
                        resume_float[slot, 3] = h2
                        resume_float[slot, 4] = t2
                    sh_ctrl[3] = doublings
                    float_state[slot, 0] = hits
                    float_state[slot, 1] = trials
            T.sync_threads()
            best_loc = T.alloc_var(T.int64, init=T.int64(-1))
            if has_resume and sh_ctrl[0] != 0:
                cur_base = sh_ctrl[1]
                p_len = sh_ctrl[2]
                lo_s = T.max(T.int32(1), cur_base - CURSOR_WINDOW)
                hi_s = T.min(p_len - 1, cur_base + CURSOR_WINDOW)
                loc_a = T.alloc_local((1,), T.int32)
                loc_ok = T.alloc_local((1,), T.int32)
                for wave in T.unroll(3):
                    s = cur_base - CURSOR_WINDOW + wave * _SELECT_THREADS + tx
                    if s >= lo_s and s <= hi_s:
                        loc_a[0] = 0
                        loc_ok[0] = 1
                        while (
                            loc_a[0] < CURSOR_BACK
                            and s - 1 - loc_a[0] >= 0
                            and p_len - 1 - loc_a[0] >= 0
                            and loc_ok[0] != 0
                        ):
                            u_b = history[slot, s - 1 - loc_a[0]]
                            v_b = history[slot, p_len - 1 - loc_a[0]]
                            match_b = T.alloc_var(
                                T.int32, init=T.if_then_else(u_b == v_b, 1, 0)
                            )
                            if match_b == 0:
                                for m in T.serial(WORD_SLOTS):
                                    if (
                                        sh_w_cnt[m] > 0
                                        and sh_w_old[m] == u_b
                                        and sh_w_new[m] == v_b
                                    ):
                                        match_b = 1
                            if match_b != 0:
                                loc_a[0] = loc_a[0] + 1
                            else:
                                loc_ok[0] = 0
                        dist = T.if_then_else(
                            s >= cur_base, s - cur_base, cur_base - s
                        )
                        loc_key = (
                            (T.cast(loc_a[0], T.int64) << 40)
                            | (T.cast(CURSOR_WINDOW - dist, T.int64) << 32)
                            | T.cast(s, T.int64)
                        )
                        best_loc = T.max(best_loc, loc_key)
                for step in (16, 8, 4, 2, 1):
                    best_loc = T.max(best_loc, T.shfl_xor(best_loc, step))
            if tx == 0 and slot >= 0:
                length = total_len[slot]
                doublings_fin = sh_ctrl[3]
                hits_fin = float_state[slot, 0]
                trials_fin = float_state[slot, 1]
                is_full_copy = source >= 0 and best_run >= min_match
                is_splice = source >= 0 and best_run < min_match
                cap = T.min(T.int32(initial) << doublings_fin, lookahead)
                distance = length - source
                out_source = T.alloc_var(T.int32, init=source)
                offered = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(is_full_copy, T.min(cap, distance), 0),
                )
                after = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(
                        is_full_copy, T.min(T.min(2 * cap, lookahead), distance), 0
                    ),
                )
                splice_avail = T.if_then_else(
                    is_splice, T.min(T.int32(block), distance), 0
                )
                est = T.alloc_var(
                    T.float32,
                    init=(hits_fin + PRIOR_HITS) / (trials_fin + PRIOR_TRIALS),
                )
                first_c = T.alloc_var(T.float32, init=est)
                out_kind = T.alloc_var(
                    T.int32, init=T.if_then_else(is_full_copy, 1, 0)
                )
                out_x = T.alloc_var(T.int32, init=0)
                lay_early = T.alloc_var(T.int32, init=0)
                if has_resume and sh_ctrl[0] != 0 and best_loc >= 0:
                    loc_x = T.cast(best_loc >> 40, T.int32)
                    loc_cur = T.cast(best_loc & T.int64(0xFFFFFFFF), T.int32)
                    resume_int[slot, 0] = loc_cur + 1
                    e2 = (
                        resume_float[slot, 3]
                        + T.float32(CURSOR_TAIL_PRIOR * CURSOR_TAIL_WEIGHT)
                    ) / (
                        resume_float[slot, 4] + T.float32(CURSOR_TAIL_WEIGHT)
                    )
                    prior_x = T.alloc_local((1,), T.float32)
                    _cursor_first_prior(loc_x, prior_x)
                    c0 = T.min(
                        (
                            resume_float[slot, 5 + loc_x]
                            + prior_x[0] * T.float32(CURSOR_FIRST_WEIGHT)
                        )
                        / (
                            resume_float[slot, 14 + loc_x]
                            + T.float32(CURSOR_FIRST_WEIGHT)
                        ),
                        T.float32(1.0),
                    )
                    if loc_x >= CURSOR_MIN_EQUAL and resume_float[
                        slot, 0
                    ] >= T.float32(CURSOR_MIN_SHARE):
                        out_source = loc_cur
                        offered = T.min(T.int32(lookahead), length - loc_cur)
                        after = T.int32(lookahead)
                        est = e2
                        first_c = c0
                        out_kind = 2
                        out_x = loc_x
                        lay_early = 1
                    elif loc_x >= CURSOR_LAY_EQUAL:
                        after = T.int32(lookahead)
                        est = e2
                        first_c = e2
                        lay_early = 1
                if is_full_copy:
                    indexed_upto[slot, 2] = source + 1
                    indexed_upto[slot, 3] = length
                int_state[slot, 0] = T.if_then_else(
                    out_kind > 0, doublings_fin, 0
                )
                int_state[slot, 1] = offered
                if has_resume:
                    resume_int[slot, 7] = out_kind
                    resume_int[slot, 8] = out_x
                    resume_int[slot, 9] = lay_early
                    resume_float[slot, 23] = first_c
                chosen[r, 0] = out_source
                chosen[r, 1] = T.if_then_else(
                    out_kind == 0 and is_splice, -splice_avail, offered
                )
                chosen[r, 2] = after
                estimates[r] = est
                alloc[r] = T.max(after, block)
            T.sync_threads()
            if has_resume and slot >= 0:
                word_table[slot, 3 * tx] = sh_w_old[tx]
                word_table[slot, 3 * tx + 1] = sh_w_new[tx]
                word_table[slot, 3 * tx + 2] = sh_w_cnt[tx]

    return copy_alloc


@tilelang.jit(pass_configs=_PASS)
def copy_apply_kernel(
    lookahead: int,
    block: int,
    idx_dtype: str,
    has_resume: bool = False,
):
    """See the module docstring: the proposal of ``copy_alloc``'s choice."""
    assert block <= _SELECT_THREADS
    num_reqs = T.dynamic("num_reqs")
    history_rows, history_cols, history_stride = T.dynamic(
        "history_rows, history_cols, history_stride"
    )
    state_rows = T.dynamic("state_rows")
    draft_rows, draft_stride = T.dynamic("draft_rows, draft_stride")
    conf_rows, conf_stride = T.dynamic("conf_rows, conf_stride")
    passes = -(-lookahead // _SELECT_THREADS)

    @T.prim_func
    def copy_apply(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        history: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        chosen: T.Tensor((num_reqs, CHOSEN_COLUMNS), T.int32),
        estimates: T.Tensor((num_reqs,), T.float32),
        int_state: T.Tensor((state_rows, STATE_COLUMNS), T.int32),
        resume_int: T.Tensor((state_rows, RESUME_INT_COLUMNS), T.int32),
        resume_float: T.Tensor((state_rows, RESUME_FLOAT_COLUMNS), T.float32),
        word_table: T.Tensor((state_rows, WORD_TABLE_WIDTH), T.int32),
        draft_tags: T.Tensor((state_rows, lookahead), T.int32),
        dspark_drafts: T.StridedTensor((draft_rows, block), (draft_stride, 1), T.int64),
        dspark_confidences: T.StridedTensor(
            (conf_rows, block), (conf_stride, 1), T.float32
        ),
        drafts: T.Tensor((num_reqs, lookahead), T.int64),
        confidences: T.Tensor((num_reqs, lookahead), T.float32),
        planned: T.Tensor((num_reqs, lookahead), T.float32),
    ):
        with T.Kernel(num_reqs, threads=_SELECT_THREADS) as r:
            pdl.chain()
            tx = T.get_thread_binding()
            sh_dim = max(lookahead, _SELECT_THREADS)
            sh_tok = T.alloc_shared((sh_dim,), T.int64)
            sh_conf = T.alloc_shared((sh_dim,), T.float32)
            sh_tag = T.alloc_shared((sh_dim,), T.int32)
            sh_w_old = T.alloc_shared((WORD_SLOTS,), T.int32)
            sh_w_new = T.alloc_shared((WORD_SLOTS,), T.int32)
            sh_w_cnt = T.alloc_shared((WORD_SLOTS,), T.int32)
            slot = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            if has_resume and slot >= 0:
                sh_w_old[tx] = word_table[slot, 3 * tx]
                sh_w_new[tx] = word_table[slot, 3 * tx + 1]
                sh_w_cnt[tx] = word_table[slot, 3 * tx + 2]
            else:
                sh_w_old[tx] = 0
                sh_w_new[tx] = 0
                sh_w_cnt[tx] = 0
            T.sync_threads()
            start = T.alloc_var(T.int32, init=chosen[r, 0])
            offered = T.alloc_var(T.int32, init=chosen[r, 1])
            after = T.alloc_var(T.int32, init=chosen[r, 2])
            estimate = T.alloc_var(T.float32, init=estimates[r])
            dspark_valid = T.alloc_var(T.int32, init=0)
            for j in T.unroll(block):
                if dspark_drafts[r, j] >= T.int64(0) and dspark_valid == j:
                    dspark_valid = j + 1
            dspark_yield = T.alloc_var(T.float32, init=T.float32(0))
            dspark_survival = T.alloc_var(T.float32, init=T.float32(1))
            for j in T.unroll(block):
                c_j = T.if_then_else(
                    j < dspark_valid, dspark_confidences[r, j], T.float32(0)
                )
                dspark_survival *= c_j
                dspark_yield += dspark_survival
            use_copy = T.alloc_var(T.int32, init=0)
            if slot >= 0 and start >= 0 and offered > 0:
                first_c = T.alloc_var(T.float32, init=estimate)
                hr = T.alloc_var(T.float32, init=T.float32(0.0))
                ht = T.alloc_var(T.float32, init=T.float32(0.0))
                if has_resume:
                    first_c = resume_float[slot, 23]
                    hr = resume_float[slot, 1]
                    ht = resume_float[slot, 2]
                for k in T.unroll(passes):
                    col = k * _SELECT_THREADS + tx
                    if col < sh_dim:
                        if col < offered:
                            src_tok = history[slot, start + col]
                            tok_val = T.alloc_var(
                                T.int64, init=T.cast(src_tok, T.int64)
                            )
                            conf_val = T.alloc_var(
                                T.float32,
                                init=T.if_then_else(
                                    col == 0, first_c, estimate
                                ),
                            )
                            tag_val = T.alloc_var(T.int32, init=T.int32(0))
                            if has_resume:
                                for m in T.serial(WORD_SLOTS):
                                    if (
                                        sh_w_cnt[m] >= 1
                                        and sh_w_old[m] == src_tok
                                    ):
                                        k_f = T.cast(sh_w_cnt[m], T.float32)
                                        tok_val = T.cast(sh_w_new[m], T.int64)
                                        conf_val = (
                                            k_f
                                            + T.float32(WORD_PRIOR_WEIGHT) * hr
                                        ) / (
                                            k_f
                                            + T.float32(WORD_PRIOR_WEIGHT) * ht
                                            + T.float32(1.0)
                                        )
                                        tag_val = T.int32(1)
                            sh_tok[col] = tok_val
                            sh_conf[col] = conf_val
                            sh_tag[col] = tag_val
                        else:
                            sh_tok[col] = T.int64(-1)
                            sh_conf[col] = T.float32(0)
                            sh_tag[col] = T.int32(0)
                T.sync_threads()
                if has_resume:
                    change_p1 = resume_int[slot, 3]
                    over_n = T.if_then_else(
                        change_p1 > 0 and change_p1 <= CHANGE_NEAR_TOKENS + 1,
                        T.min(dspark_valid, offered),
                        T.int32(0),
                    )
                    cur_tok = T.alloc_var(T.int64, init=sh_tok[tx])
                    cur_conf = T.alloc_var(T.float32, init=sh_conf[tx])
                    cur_tag = T.alloc_var(T.int32, init=sh_tag[tx])
                    if tx < over_n:
                        d_tok = dspark_drafts[r, tx]
                        q = T.min(
                            T.max(
                                dspark_confidences[r, tx], T.float32(PROB_EPS)
                            ),
                            T.float32(1.0 - PROB_EPS),
                        )
                        e = T.min(
                            T.max(cur_conf, T.float32(PROB_EPS)),
                            T.float32(1.0 - PROB_EPS),
                        )
                        if d_tok == cur_tok:
                            boosted = (q * e) / (
                                q * e
                                + (T.float32(1.0) - q)
                                * (T.float32(1.0) - e)
                                * T.float32(CHANGE_AGREE_DISCOUNT)
                            )
                            cur_conf = T.max(e, boosted)
                        else:
                            odds = (q / (T.float32(1.0) - q)) * (
                                (T.float32(1.0) - e) / e
                            )
                            if odds > T.float32(CHANGE_ODDS):
                                cur_tok = d_tok
                                cur_conf = odds / (T.float32(1.0) + odds)
                                cur_tag = T.int32(2)
                            else:
                                cur_conf = e / (
                                    T.float32(1.0)
                                    + T.float32(CHANGE_DISAGREE_WEIGHT) * odds
                                )
                    T.sync_threads()
                    sh_tok[tx] = cur_tok
                    sh_conf[tx] = cur_conf
                    sh_tag[tx] = cur_tag
                    T.sync_threads()
                if has_resume and resume_int[slot, 7] == 2:
                    dspark_rate = T.alloc_var(
                        T.float32,
                        init=T.float32(1.0 / (1.0 + CURSOR_RATE_PRICE)),
                    )
                    ds_s = T.alloc_var(T.float32, init=T.float32(1.0))
                    ds_e = T.alloc_var(T.float32, init=T.float32(1.0))
                    for j in T.unroll(block):
                        if j < dspark_valid:
                            ds_s *= dspark_confidences[r, j]
                            ds_e += ds_s
                            dspark_rate = T.max(
                                dspark_rate,
                                ds_e
                                / (
                                    T.float32(1.0)
                                    + T.float32(CURSOR_RATE_PRICE)
                                    * T.cast(2 + j, T.float32)
                                ),
                            )
                    copy_rate = T.alloc_var(
                        T.float32,
                        init=T.float32(1.0 / (1.0 + CURSOR_RATE_PRICE)),
                    )
                    cp_s = T.alloc_var(T.float32, init=T.float32(1.0))
                    cp_e = T.alloc_var(T.float32, init=T.float32(1.0))
                    for j in T.serial(offered):
                        cp_s *= sh_conf[j]
                        cp_e += cp_s
                        copy_rate = T.max(
                            copy_rate,
                            cp_e
                            / (
                                T.float32(1.0)
                                + T.float32(CURSOR_RATE_PRICE)
                                * T.cast(2 + j, T.float32)
                            ),
                        )
                    if copy_rate >= dspark_rate:
                        use_copy = 1
                else:
                    copy_yield = T.alloc_var(T.float32, init=T.float32(0))
                    copy_survival = T.alloc_var(T.float32, init=T.float32(1))
                    for j in T.serial(offered):
                        copy_survival *= sh_conf[j]
                        copy_yield += copy_survival
                    if copy_yield >= dspark_yield:
                        use_copy = 1
            if slot >= 0 and start >= 0 and offered > 0 and use_copy == 0 and tx == 0:
                int_state[slot, 0] = 0
                int_state[slot, 1] = 0
                if has_resume:
                    resume_int[slot, 7] = 0
                    chosen[r, 1] = 0
                    chosen[r, 2] = 0
            # Short-suffix confidence-gated tail splice (offered < 0, avail = -offered <= block):
            # boost agreeing prefix confidences and splice history tokens past the first
            # low-confidence divergence point without expanding the batch beyond active DSpark drafts.
            splice_avail = T.alloc_var(
                T.int32,
                init=T.if_then_else(
                    slot >= 0 and start >= 0 and offered < 0,
                    T.min(-offered, dspark_valid),
                    0,
                ),
            )
            agree = T.alloc_var(T.int32, init=0)
            do_splice = T.alloc_var(T.int32, init=0)
            if splice_avail > 0:
                matching = T.alloc_var(T.int32, init=1)
                for j in T.unroll(block):
                    if j < splice_avail and matching != 0:
                        hist_tok = T.cast(history[slot, start + j], T.int64)
                        if dspark_drafts[r, j] == hist_tok:
                            agree = agree + 1
                        else:
                            matching = 0
                if agree < splice_avail:
                    div_conf = dspark_confidences[r, T.min(agree, block - 1)]
                    if div_conf < T.float32(SPLICE_CONF_THRESHOLD):
                        do_splice = 1
            lay_early = T.alloc_var(T.int32, init=0)
            if has_resume and slot >= 0:
                lay_early = resume_int[slot, 9]
            for k in T.unroll(passes):
                col = k * _SELECT_THREADS + tx
                if col < lookahead:
                    if use_copy != 0:
                        drafts[r, col] = sh_tok[col]
                        confidences[r, col] = sh_conf[col]
                        planned[r, col] = T.if_then_else(
                            col < after, estimate, T.float32(0)
                        )
                        if has_resume:
                            draft_tags[slot, col] = sh_tag[col]
                    elif splice_avail > 0 and col < block:
                        base_tok = dspark_drafts[r, T.min(col, block - 1)]
                        base_conf = dspark_confidences[r, T.min(col, block - 1)]
                        if col < agree:
                            drafts[r, col] = base_tok
                            boosted = T.max(base_conf, T.float32(SPLICE_AGREE_CONF))
                            confidences[r, col] = boosted
                            planned[r, col] = T.if_then_else(
                                lay_early != 0 and col < after,
                                T.max(boosted, estimate),
                                boosted,
                            )
                        elif do_splice != 0 and col < splice_avail:
                            drafts[r, col] = T.cast(
                                history[slot, start + T.min(col, splice_avail - 1)],
                                T.int64,
                            )
                            confidences[r, col] = T.float32(SPLICE_TAIL_CONF)
                            planned[r, col] = T.if_then_else(
                                lay_early != 0 and col < after,
                                T.max(T.float32(SPLICE_TAIL_CONF), estimate),
                                T.float32(SPLICE_TAIL_CONF),
                            )
                        else:
                            drafts[r, col] = base_tok
                            confidences[r, col] = base_conf
                            planned[r, col] = T.if_then_else(
                                lay_early != 0 and col < after,
                                T.max(base_conf, estimate),
                                base_conf,
                            )
                    else:
                        value = T.if_then_else(
                            col < block,
                            dspark_confidences[r, T.min(col, block - 1)],
                            T.float32(0),
                        )
                        drafts[r, col] = T.if_then_else(
                            col < block,
                            dspark_drafts[r, T.min(col, block - 1)],
                            T.int64(-1),
                        )
                        confidences[r, col] = value
                        planned[r, col] = T.if_then_else(
                            lay_early != 0 and col < after,
                            T.max(value, estimate),
                            value,
                        )

    return copy_apply


def copy_index_key(idx_dtype: torch.dtype) -> tuple:
    return (_DTYPES[idx_dtype],)


def copy_match_key(
    min_match: int, lookahead: int, idx_dtype: torch.dtype
) -> tuple:
    return (min_match, lookahead, _DTYPES[idx_dtype])


def copy_alloc_key(
    min_match: int,
    lookahead: int,
    block: int,
    initial: int,
    idx_dtype: torch.dtype,
    has_resume: bool = False,
) -> tuple:
    return (min_match, lookahead, block, initial, _DTYPES[idx_dtype], has_resume)


def copy_apply_key(
    lookahead: int,
    block: int,
    idx_dtype: torch.dtype,
    has_resume: bool = False,
) -> tuple:
    return (lookahead, block, _DTYPES[idx_dtype], has_resume)


_DUMMY_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, ...]] = {}


def _dummy_resume(device: torch.device, state_rows: int, lookahead: int) -> tuple[torch.Tensor, ...]:
    key = (device, state_rows, lookahead)
    cached = _DUMMY_CACHE.get(key)
    if cached is None:
        cached = _DUMMY_CACHE[key] = (
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            torch.zeros((state_rows, RESUME_INT_COLUMNS), dtype=torch.int32, device=device),
            torch.zeros((state_rows, RESUME_FLOAT_COLUMNS), dtype=torch.float32, device=device),
            torch.zeros((state_rows, WORD_TABLE_WIDTH), dtype=torch.int32, device=device),
            torch.zeros((state_rows, lookahead), dtype=torch.int32, device=device),
        )
    return cached


def copy_index(
    idx_mapping: torch.Tensor,
    history: torch.Tensor,
    total_len: torch.Tensor,
    indexed_upto: torch.Tensor,
    hash_table: torch.Tensor,
) -> None:
    """Incrementally populate each slot's 8-stride 8-gram hash table."""
    if idx_mapping.shape[0]:
        _kernel(copy_index_kernel, *copy_index_key(idx_mapping.dtype))(
            idx_mapping, history, total_len, indexed_upto, hash_table
        )


def copy_match(
    idx_mapping: torch.Tensor,
    history: torch.Tensor,
    total_len: torch.Tensor,
    sources: torch.Tensor,
    min_match: int,
    lookahead: int = CopyDraftsConfig.max_drafts,
    indexed_upto: torch.Tensor | None = None,
    hash_table: torch.Tensor | None = None,
) -> None:
    """Write per-chunk packed ``(run << 32) | priority`` scores (see module docstring)."""
    if idx_mapping.shape[0]:
        if indexed_upto is None:
            indexed_upto = torch.zeros(
                (total_len.shape[0], INDEX_STATE_COLUMNS),
                dtype=torch.int32,
                device=total_len.device,
            )
            indexed_upto[:, 1] = 1
        if hash_table is None:
            hash_table = torch.zeros(
                (total_len.shape[0], HASH_TABLE_WIDTH),
                dtype=torch.int32,
                device=total_len.device,
            )
            copy_index(idx_mapping, history, total_len, indexed_upto, hash_table)
        _kernel(
            copy_match_kernel, *copy_match_key(min_match, lookahead, idx_mapping.dtype)
        )(idx_mapping, history, total_len, indexed_upto, hash_table, sources)


def copy_alloc(
    idx_mapping: torch.Tensor,
    total_len: torch.Tensor,
    sources: torch.Tensor,
    num_sampled: torch.Tensor,
    verified: torch.Tensor,
    cut: torch.Tensor,
    int_state: torch.Tensor,
    float_state: torch.Tensor,
    chosen: torch.Tensor,
    estimates: torch.Tensor,
    alloc: torch.Tensor,
    min_match: int,
    lookahead: int,
    block: int,
    initial: int,
    indexed_upto: torch.Tensor | None = None,
    *,
    history: torch.Tensor | None = None,
    resume_int: torch.Tensor | None = None,
    resume_float: torch.Tensor | None = None,
    word_table: torch.Tensor | None = None,
    draft_tags: torch.Tensor | None = None,
) -> None:
    """The batch's requests' copy state updated in place from ``sources``, their
    choice into ``chosen`` and ``estimates``, and ``alloc[:num_reqs]``."""
    num_reqs = idx_mapping.shape[0]
    if not num_reqs:
        return
    has_resume = (
        history is not None
        and resume_int is not None
        and resume_float is not None
        and word_table is not None
        and draft_tags is not None
    )
    key = copy_alloc_key(
        min_match, lookahead, block, initial, idx_mapping.dtype, has_resume
    )
    if num_sampled.dtype != torch.int32:
        num_sampled = num_sampled.to(torch.int32)
    if verified.dtype != torch.int32:
        verified = verified.to(torch.int32)
    if cut.dtype != torch.int32:
        cut = cut.to(torch.int32)
    if indexed_upto is None:
        indexed_upto = torch.zeros(
            (total_len.shape[0], INDEX_STATE_COLUMNS),
            dtype=torch.int32,
            device=total_len.device,
        )
    if not has_resume:
        history, resume_int, resume_float, word_table, draft_tags = _dummy_resume(
            int_state.device, int_state.shape[0], lookahead
        )
    _kernel(copy_alloc_kernel, *key)(
        idx_mapping,
        history,
        total_len,
        sources,
        num_sampled,
        verified,
        cut,
        int_state,
        float_state,
        indexed_upto,
        resume_int,
        resume_float,
        word_table,
        draft_tags,
        chosen,
        estimates,
        alloc,
    )


def copy_apply(
    idx_mapping: torch.Tensor,
    history: torch.Tensor,
    chosen: torch.Tensor,
    estimates: torch.Tensor,
    int_state: torch.Tensor,
    dspark_drafts: torch.Tensor,
    dspark_confidences: torch.Tensor,
    drafts: torch.Tensor,
    confidences: torch.Tensor,
    planned: torch.Tensor,
    *,
    resume_int: torch.Tensor | None = None,
    resume_float: torch.Tensor | None = None,
    word_table: torch.Tensor | None = None,
    draft_tags: torch.Tensor | None = None,
) -> None:
    """The batch's proposals from ``copy_alloc``'s choice into ``drafts``,
    ``confidences`` and ``planned`` (each ``[num_reqs, lookahead]``)."""
    num_reqs = idx_mapping.shape[0]
    if not num_reqs:
        return
    lookahead = drafts.shape[1]
    block = dspark_drafts.shape[1]
    has_resume = (
        resume_int is not None
        and resume_float is not None
        and word_table is not None
        and draft_tags is not None
    )
    if not has_resume:
        _, resume_int, resume_float, word_table, draft_tags = _dummy_resume(
            int_state.device, int_state.shape[0], lookahead
        )
    key = copy_apply_key(lookahead, block, idx_mapping.dtype, has_resume)
    _kernel(copy_apply_kernel, *key)(
        idx_mapping,
        history,
        chosen,
        estimates,
        int_state,
        resume_int,
        resume_float,
        word_table,
        draft_tags,
        dspark_drafts,
        dspark_confidences,
        drafts,
        confidences,
        planned,
    )


def copy_calls(
    min_match: int,
    lookahead: int,
    block: int,
    initial: int,
    *,
    splice_min_match: int = 0,
) -> list:
    """The runner's launches: its batch index, the request state's history."""
    idx = torch.int64
    assert _DTYPES[idx] == RUNNER_IDX_DTYPE
    match_min = (
        min(min_match, splice_min_match) if splice_min_match > 0 else min_match
    )
    return [
        _call(copy_index_kernel, *copy_index_key(idx)),
        _call(copy_match_kernel, *copy_match_key(match_min, lookahead, idx)),
        _call(
            copy_alloc_kernel,
            *copy_alloc_key(min_match, lookahead, block, initial, idx, True),
        ),
        _call(copy_apply_kernel, *copy_apply_key(lookahead, block, idx, True)),
    ]
