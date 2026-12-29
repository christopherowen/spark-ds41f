# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash MoE dispatch and combine for SM120 / SM121.

V4.1 Flash routes every token to 6 of 384 experts (the drafter: 3 of 128).
A router, such as ``router.moe_topk_gate_forward`` or vLLM's
``dsv4_topk``, writes the experts as ``topk_idx[rows, topk]`` (``-1`` for
padding tokens) and their weights as ``topk_weights[rows, topk]``. Each
(row, slot) pair is a route, numbered ``row * topk + slot``.

``moe_dispatch_v41`` groups the routes by expert in the contiguous layout of
grouped GEMMs (as in DeepGEMM's ``m_grouped_*_contiguous``): each expert's
routes are consecutive, in route order, and padded to a multiple of
``block_M``. It writes:

- ``order[tiles * block_M]``: the route at each row of the layout, ``-1`` for
  padding;
- ``route_pos[rows, topk]``: the layout row of each route, ``-1`` for
  padding tokens;
- ``layout_weights[tiles * block_M]``: the route weight at each row, ``0``
  for padding;
- ``tile_expert[tiles]``: the expert of each ``block_M`` tile, ``-1`` past
  the last used tile, so a grouped GEMM with a fixed grid can stop early;
- ``expert_count[E]``, ``expert_offset[E]``, ``num_tiles[1]``, and
  ``psum[E] = expert_offset + expert_count``, the end of each expert's routes
  as a kernel that reads per-expert prefix sums expects (the layout's token
  alignment equals ``block_M``).

A route's rank within its expert is its position among that expert's routes
in route order, computed with warp match masks and per-warp counts. The
layout is therefore a pure function of ``topk_idx``.

DeepSeek applies each route's weight before the down projection:
``moe_swiglu_cast`` reads ``layout_weights`` and fuses the weight, the SwiGLU
clamp and the MXFP8 cast of the down projection's input, with DeepSeek's
reference arithmetic, over the live tiles only.
``moe_combine_v41`` then sums each token's expert outputs, read from the
layout through ``route_pos``, in slot order in FP32, and optionally adds the
shared expert's output. With ``weighted=True`` it applies the weights itself
with explicit ``T.fma``. Neither kernel uses atomics on
results, so a token's output does not depend on the rest of the batch.
"""

import ctypes
from functools import cache
import math

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl, prepare

from .gemm import (
    SF_BLOCK,
    scale_words,
)
from .linear import MXFP8Rows, _calls, _launch
from .scale_codes import (
    encode_expert_scale_codes,
    encode_scale_codes_1bit,
    narrow_code_offsets,
    overlay_byte_codes,
    pack_expert_scale_codes,
    pack_scale_codes,
    tile_byte_codes,
)
from .throughput import MMA_THROUGHPUT_HEADER, THROUGHPUT_STRIPS, mma_throughput

# Routes handled by one CTA of the dispatch kernels.
_CHUNK = 512
# Once a call's gate/up grouped GEMM spans at least this many worst-case SM waves
# (``rows * topk * ceil(2 * intermediate / block_N) >= LATE_TRIGGER_WAVES * num_sms``),
# early PDL trigger starves the concurrent shared-expert down GEMM on the aux stream
# more than it saves on the routed chain, and fused SwiGLU + late PDL trigger wins
# under multi-layer cold-L2 (8 rows on TP3 target, 11 on TP4, 16 on TP6 / TP3 drafter).
LATE_TRIGGER_WAVES = 28
TALL_PREFILL_ROWS = 512
# With a slot map the 32-row and 64-row tiles start at SLOT_WIDE_MID_ROWS and the three
# values beside it, and the 96-row tiles at 1,280 rows, from where they are never slower than
# the 64-row ones on one Spark or on two.
TALL_SLOT_PREFILL_ROWS = 1280
TALL_BLOCK_M = 96
# On four Sparks a prompt with no answering request beside it takes the 96-row tiles in
# strips from here on, up to the rows whose sum goes straight to the network: running text
# returns to the same experts and needs a fifth to a quarter fewer tiles
# (experiments/2026-12-29-prompt-tiles-in-strips).
PROMPT_TALL_ROWS = range(258, 410)
# Hidden-column strip count for prefill/tall down-projection + combine.
# Streaming down + combine across disjoint hidden-column strips shrinks
# down_output by this factor with zero extra weight reads and 0-ULP identical bits.
DEFAULT_COLUMN_STRIPS = 4


def _column_strip_width(
    hidden: int, block_N: int, strips: int = DEFAULT_COLUMN_STRIPS
) -> int | None:
    """Per-strip column width when ``hidden`` divides cleanly into ``strips``
    ``block_N``-aligned strips (each a multiple of 8 for combine), else None."""
    if strips <= 1 or hidden % (strips * block_N) != 0:
        return None
    width = hidden // strips
    if width < block_N or width % 8 != 0:
        return None
    return width
# Fused 1-bit decode W13+W2 beats mid(bm=32)/banded+2-bit W2+combine up to 768 rows
# (-10.2 / -6.1 / -5.7 ms/40L at 256 / 384 / 512 rows, -28.3 ms on 512-tok + template
# = 568-row prefill encoder layers L0..19).
DECODE_1BIT_MAX_ROWS = 768
# With a slot map the 32-row and 64-row tiles start at 96 and 192 rows for one Spark's
# 2,304-wide experts, above its decode and draft steps, and at 205 and 568 for the narrower ones
# of two. 205 rows is the first step whose output is split over two Sparks, which never runs the
# one-bit kernels, and is above their decode steps. A 16-row tile reads an expert again for
# every 16 routes to it, and text routes unevenly: timed with the experts of recorded answers
# (experiments/2026-12-29-expert-tiles-one-spark and -two-sparks).
SLOT_WIDE_INTER = 2048
SLOT_WIDE_MID_ROWS, SLOT_WIDE_PREFILL_ROWS = 96, 192
SLOT_MID_ROWS, SLOT_PREFILL_ROWS = 205, 568
# GB10 exposes 18 MiB max persisting L2 out of 24 MiB, with a hard L2
# way-partition cliff at >=14 MiB on concurrent prefill GEMMs/mHC; 12 MiB matches
# mhc.l2_persist_scope so both share one persisting carve-out with zero per-layer
# synchronizing cudaDeviceSetLimit calls.
_W2_L2_PERSIST_CAP_BYTES = 12 * 1024 * 1024


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CudaStreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CudaAccessPolicyWindow),
        ("pad", ctypes.c_uint64 * 8),
    ]


_CUDART_LIB = None
_CUDART_INIT_DONE = False
_L2_PERSIST_DEV_CAPS: dict[int, tuple[int, int]] = {}
_L2_PERSIST_DEV_LIMIT: dict[int, int] = {}


def _cudart():
    global _CUDART_LIB, _CUDART_INIT_DONE
    if not _CUDART_INIT_DONE:
        _CUDART_INIT_DONE = True
        try:
            _CUDART_LIB = ctypes.CDLL("libcudart.so")
        except OSError:
            _CUDART_LIB = None
    return _CUDART_LIB


def _l2_persist_caps(dev_idx: int) -> tuple[int, int]:
    caps = _L2_PERSIST_DEV_CAPS.get(dev_idx)
    if caps is not None:
        return caps
    rt = _cudart()
    if rt is None:
        _L2_PERSIST_DEV_CAPS[dev_idx] = (0, 0)
        return (0, 0)
    max_persist = ctypes.c_int(0)
    max_win = ctypes.c_int(0)
    # cudaDevAttrMaxPersistingL2CacheSize == 108, cudaDevAttrMaxAccessPolicyWindowSize == 109
    if (
        rt.cudaDeviceGetAttribute(ctypes.byref(max_persist), 108, int(dev_idx)) != 0
        or rt.cudaDeviceGetAttribute(ctypes.byref(max_win), 109, int(dev_idx)) != 0
    ):
        caps = (0, 0)
    else:
        caps = (
            min(max(int(max_persist.value), 0), _W2_L2_PERSIST_CAP_BYTES),
            max(int(max_win.value), 0),
        )
    _L2_PERSIST_DEV_CAPS[dev_idx] = caps
    return caps


def _set_l2_persist_window(
    dev_idx: int,
    stream_ptr: int,
    base_ptr: int,
    num_bytes: int,
    miss_streaming: bool,
) -> bool:
    from . import mhc as _tl_mhc

    cap, max_win = _l2_persist_caps(dev_idx)
    if cap <= 0 or max_win <= 0 or num_bytes <= 0:
        return False
    rt = _cudart()
    if rt is None:
        return False
    win_bytes = min(num_bytes, max_win)
    if _tl_mhc.l2_persist_scope_active(dev_idx):
        shared_lim = _tl_mhc.ensure_l2_persist_limit(dev_idx)
        if shared_lim <= 0:
            return False
        win_lim = min(cap, shared_lim, win_bytes)
    else:
        win_lim = min(cap, win_bytes)
        if _L2_PERSIST_DEV_LIMIT.get(dev_idx, 0) != win_lim:
            # cudaLimitPersistingL2CacheSize == 6.
            if rt.cudaDeviceSetLimit(6, ctypes.c_size_t(win_lim)) != 0:
                _L2_PERSIST_DEV_CAP_RESET(dev_idx)
                return False
            _L2_PERSIST_DEV_LIMIT[dev_idx] = win_lim
    attr = _CudaStreamAttrValue()
    # Cap window size to win_lim so hitRatio == 1.0 (pinning 100% of the first
    # win_lim bytes in persisting L2 instead of streaming the overflow fraction
    # via missProp, which saves ~55 ms across 65K prefill on GB10).
    eff_win = min(win_bytes, win_lim)
    attr.accessPolicyWindow.base_ptr = base_ptr
    attr.accessPolicyWindow.num_bytes = eff_win
    attr.accessPolicyWindow.hitRatio = 1.0
    attr.accessPolicyWindow.hitProp = 2  # cudaAccessPropertyPersisting
    attr.accessPolicyWindow.missProp = 1 if miss_streaming else 0
    # cudaStreamAttributeAccessPolicyWindow == 1
    return (
        rt.cudaStreamSetAttribute(
            ctypes.c_void_p(stream_ptr), 1, ctypes.byref(attr)
        )
        == 0
    )


def _L2_PERSIST_DEV_CAP_RESET(dev_idx: int) -> None:
    _L2_PERSIST_DEV_CAPS[dev_idx] = (0, 0)
    _L2_PERSIST_DEV_LIMIT[dev_idx] = 0


def _reset_l2_persist_window(dev_idx: int, stream_ptr: int) -> None:
    from . import mhc as _tl_mhc

    rt = _cudart()
    if rt is None:
        return
    attr = _CudaStreamAttrValue()
    attr.accessPolicyWindow.base_ptr = 0
    attr.accessPolicyWindow.num_bytes = 0
    attr.accessPolicyWindow.hitRatio = 0.0
    attr.accessPolicyWindow.hitProp = 0
    attr.accessPolicyWindow.missProp = 0
    rt.cudaStreamSetAttribute(
        ctypes.c_void_p(stream_ptr), 1, ctypes.byref(attr)
    )
    # Clearing the stream policy alone leaves already-persisted lines pinned in
    # L2 across subsequent layers, starving non-persisted GEMMs of half the L2.
    # Reset the persisting lines while keeping the device limit intact inside
    # l2_persist_scope (zero cudaDeviceSetLimit syncs).
    rt.cudaCtxResetPersistingL2Cache()
    if (
        not _tl_mhc.l2_persist_scope_active(dev_idx)
        and _L2_PERSIST_DEV_LIMIT.get(dev_idx, 0) != 0
    ):
        # Standalone call outside l2_persist_scope: restore 0 when done.
        rt.cudaDeviceSetLimit(6, ctypes.c_size_t(0))
        _L2_PERSIST_DEV_LIMIT[dev_idx] = 0


def default_moe_bands(hidden: int) -> int:
    """Default column-band count for banded W2 SP prefill.

    Ten bands (512-column / 1024-byte power-of-2 row stride for hidden=5120)
    halve the exposed final-band DirectMesh RDMA tail versus 5 bands while
    staying strictly below the 16-slot DirectMesh worker ring capacity (so
    enqueues never block or wrap ring flag slots) and pairing with batched
    L2-persisting ticket combine for minimum W2 runtime.
    """
    if hidden % (10 * 256) == 0:
        return 10
    return 5 if hidden % (5 * 256) == 0 else 4


def late_trigger_rows(
    topk: int,
    intermediate: int,
    block_N: int = 128,
    *,
    num_sms: int | None = None,
) -> int:
    """Minimum decode row count at which grouped GEMMs switch to late PDL trigger
    (and fused gate/up SwiGLU when enabled) for ``(topk, intermediate, block_N)``."""
    if num_sms is None:
        if torch.cuda.is_available():
            num_sms = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
        else:
            num_sms = 20
    n_blocks = max(1, (2 * intermediate + block_N - 1) // block_N)
    ctas_per_row = max(1, topk * n_blocks)
    return max(2, math.ceil(LATE_TRIGGER_WAVES * num_sms / ctas_per_row))


def _dispatch_macros(num_experts, threads):
    warps = threads // 32
    warp_steps = (warps - 1).bit_length()
    assert threads >= num_experts and threads & (threads - 1) == 0

    @T.macro
    def clear_warp_count(tx, warp_count):
        for i in T.serial(T.ceildiv((warps + 1) * num_experts, threads)):
            if i * threads + tx < (warps + 1) * num_experts:
                warp_count[
                    (i * threads + tx) // num_experts, (i * threads + tx) % num_experts
                ] = 0

    @T.macro
    def rank_routes(TopkIdx, routes, base, topk, tx, warp_count):
        """For route base + tx: its expert, and its rank among the chunk's routes to it.

        Leaves the chunk's per-expert counts in warp_count[warps, :].
        """
        expert = T.alloc_var(T.int32)
        rank = T.alloc_var(T.int32)
        peers = T.alloc_var(T.uint32)
        run = T.alloc_var(T.int32)
        held = T.alloc_var(T.int32)
        lane = tx % 32
        warp = tx // 32
        T.sync_threads()
        r = T.min(base + tx, routes - 1)
        expert = T.if_then_else(
            base + tx < routes, T.cast(TopkIdx[r // topk, r % topk], T.int32), -1
        )
        peers = T.match_any_sync(expert)
        rank = T.cast(
            T.popcount(
                peers
                & (T.shift_left(T.uint32(1), T.cast(lane, T.uint32)) - T.uint32(1))
            ),
            T.int32,
        )
        if (expert >= 0) & (rank == 0):
            warp_count[warp, expert] = T.cast(T.popcount(peers), T.int32)
        T.sync_threads()
        # Exclusive per-warp bases of each expert, in warp order.
        if tx < num_experts:
            run = 0
            for w in T.serial(warps):
                held = warp_count[w, tx]
                warp_count[w, tx] = run
                run += held
            warp_count[warps, tx] = run
        T.sync_threads()
        if expert >= 0:
            rank += warp_count[warp, expert]
        return expert, rank

    @T.macro
    def layout(
        count,
        block_M,
        tx,
        scan,
        ExpertCount,
        ExpertOffset,
        Psum,
        Order,
        LayoutWeights,
        TileExpert,
        NumTiles,
        tiles,
        ExpertToSlot=None,
        sort_descending: bool = False,
    ):
        """From per-expert route counts: padded offsets, tile map and padding rows.

        With ``sort_descending=True`` (large prefill layouts), orders experts by
        descending route count (tie-breaking by ascending expert id) so heavy
        experts schedule first and small experts fill the tail SM wave, keeping
        0-ULP identical arithmetic.
        """
        padded = T.alloc_var(T.int32)
        val = T.alloc_var(T.int32)
        prior = T.alloc_var(T.int32)
        w_val = T.alloc_var(T.int32)
        warp_base = T.alloc_var(T.int32)
        offset = T.alloc_var(T.int32)
        used_tiles = T.alloc_var(T.int32)
        slot = T.alloc_var(T.int32)
        exp_id = T.alloc_var(T.int32)
        exp_cnt = T.alloc_var(T.int32)
        lane = tx % 32
        warp = tx // 32
        if sort_descending:
            counts_s = T.alloc_shared([num_experts], T.int32)
            ord_s = T.alloc_shared([num_experts], T.int32)
            if tx < num_experts:
                counts_s[tx] = count
            T.sync_threads()
            if tx < num_experts:
                rank_pos = T.alloc_var(T.int32)
                rank_pos = 0
                for j in T.serial(num_experts):
                    cj = counts_s[j]
                    if (cj > count) | ((cj == count) & (j < tx)):
                        rank_pos += 1
                ord_s[rank_pos] = tx
            T.sync_threads()
            exp_id = T.if_then_else(tx < num_experts, ord_s[T.min(tx, num_experts - 1)], 0)
            exp_cnt = T.if_then_else(tx < num_experts, counts_s[exp_id], 0)
        else:
            exp_id = tx
            exp_cnt = count
        padded = T.if_then_else(
            tx < num_experts, T.ceildiv(exp_cnt, block_M) * block_M, 0
        )
        # scan may share storage with buffers the caller read last.
        T.sync_threads()
        val = padded
        for s in T.unroll(5):
            prior = T.shfl_up(val, 1 << s)
            if lane >= (1 << s):
                val += prior
        if lane == 31:
            scan[warp] = val
        T.sync_threads()
        w_val = T.if_then_else(lane < warps, scan[T.min(lane, warps - 1)], 0)
        for s in T.unroll(warp_steps):
            prior = T.shfl_up(w_val, 1 << s)
            if lane >= (1 << s):
                w_val += prior
        warp_base = T.if_then_else(
            warp > 0, T.shfl_sync(w_val, T.max(warp - 1, 0)), 0
        )
        offset = warp_base + val - padded
        used_tiles = T.shfl_sync(w_val, warps - 1) // block_M
        if tx < num_experts:
            ExpertCount[exp_id] = exp_cnt
            ExpertOffset[exp_id] = offset
            Psum[exp_id] = offset + exp_cnt
            for i in T.serial(padded - exp_cnt):
                Order[offset + exp_cnt + i] = -1
                LayoutWeights[offset + exp_cnt + i] = 0
            if ExpertToSlot is not None:
                slot = ExpertToSlot[exp_id]
                packed_te = T.if_then_else(slot >= 0, (slot << 12) | exp_id, -1)
                for t in T.serial(padded // block_M):
                    TileExpert[offset // block_M + t] = packed_te
            else:
                for t in T.serial(padded // block_M):
                    TileExpert[offset // block_M + t] = exp_id
        if tx == 0:
            NumTiles[0] = used_tiles
        for i in T.serial(T.ceildiv(tiles, threads)):
            if (i * threads + tx < tiles) & (i * threads + tx >= used_tiles):
                TileExpert[i * threads + tx] = -1
        return offset

    return clear_warp_count, rank_routes, layout


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def moe_dispatch_v41(
    num_experts: int,
    topk: int,
    block_M: int,
    part: str = "fused",
    idx_dtype=T.int64,
    threads: int = _CHUNK,
    slot_map: bool = False,
    route_output: bool = False,
    sort_descending: bool = True,
    rank_by_expert: bool = False,
):
    """Build one dispatch kernel.

    ``part="fused"`` handles up to ``threads`` routes in one CTA. Larger batches
    run ``"count"`` (per-chunk ranks and counts), ``"layout"`` (offsets and the
    tile map) and ``"scatter"`` (positions). With ``slot_map=True``, ``TileExpert``
    packs ``(ExpertToSlot[expert] << 12) | expert`` (or ``-1`` when unmapped) so
    grouped GEMMs index physical expert slots for weights/1-bit codes while
    addressing per-layer resident CSR exception pointers by logical ``expert``.
    With ``route_output=True`` on ``"scatter"``, ``RoutePos`` records compact
    route indices ``r`` while ``Order`` keeps the padded layout for both GEMMs.
    """
    assert not route_output or part == "scatter"
    assert not slot_map or num_experts <= 4096
    rows, tiles, chunks = T.dynamic("rows, tiles, chunks")
    warps = threads // 32
    clear_warp_count, rank_routes, layout = _dispatch_macros(num_experts, threads)

    if part == "fused":

        @T.macro
        def fused_body(
            TopkIdx,
            TopkWeights,
            Order,
            LayoutWeights,
            RoutePos,
            TileExpert,
            ExpertCount,
            ExpertOffset,
            Psum,
            NumTiles,
            ExpertToSlot=None,
        ):
            with T.Kernel(1, threads=threads):
                warp_count = T.alloc_shared([warps + 1, num_experts], T.int32)
                scan = T.alloc_shared([threads], T.int32)
                count = T.alloc_var(T.int32)
                tx = T.get_thread_binding()
                clear_warp_count(tx, warp_count)
                pdl.chain()
                routes = rows * topk
                expert, rank = rank_routes(TopkIdx, routes, 0, topk, tx, warp_count)
                count = T.if_then_else(
                    tx < num_experts, warp_count[warps, T.min(tx, num_experts - 1)], 0
                )
                offset = layout(
                    count,
                    block_M,
                    tx,
                    scan,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    NumTiles,
                    tiles,
                    ExpertToSlot,
                )
                T.sync_threads()
                if tx < num_experts:
                    scan[tx] = offset
                T.sync_threads()
                if tx < routes:
                    tok = tx // topk
                    slot = tx % topk
                    if rank_by_expert:
                        asc_rank = T.alloc_var(T.int32)
                        asc_rank = 0
                        if expert >= 0:
                            for k_i in T.unroll(topk):
                                other = T.cast(TopkIdx[tok, k_i], T.int32)
                                asc_rank += T.if_then_else(
                                    (other >= 0)
                                    & (
                                        (other < expert)
                                        | ((other == expert) & (k_i < slot))
                                    ),
                                    1,
                                    0,
                                )
                        else:
                            for k_i in T.unroll(topk):
                                other = T.cast(TopkIdx[tok, k_i], T.int32)
                                asc_rank += T.if_then_else(
                                    (other >= 0) | (k_i < slot), 1, 0
                                )
                    else:
                        asc_rank = slot
                    if expert >= 0:
                        if ExpertToSlot is not None:
                            if ExpertToSlot[expert] >= 0:
                                Order[scan[expert] + rank] = (
                                    tok * topk + asc_rank if rank_by_expert else tx
                                )
                                LayoutWeights[scan[expert] + rank] = TopkWeights[
                                    tok, slot
                                ]
                                RoutePos[tok, asc_rank] = scan[expert] + rank
                            else:
                                Order[scan[expert] + rank] = -1
                                LayoutWeights[scan[expert] + rank] = 0
                                RoutePos[tok, asc_rank] = -1
                        else:
                            Order[scan[expert] + rank] = (
                                tok * topk + asc_rank if rank_by_expert else tx
                            )
                            LayoutWeights[scan[expert] + rank] = TopkWeights[
                                tok, slot
                            ]
                            RoutePos[tok, asc_rank] = scan[expert] + rank
                    else:
                        RoutePos[tok, asc_rank] = -1

        if slot_map:

            @T.prim_func
            def moe_dispatch(
                TopkIdx: T.Tensor([rows, topk], idx_dtype),
                TopkWeights: T.Tensor([rows, topk], T.float32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                RoutePos: T.Tensor([rows, topk], T.int32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
                ExpertToSlot: T.Tensor([num_experts], T.int32),
            ):
                fused_body(
                    TopkIdx,
                    TopkWeights,
                    Order,
                    LayoutWeights,
                    RoutePos,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                    ExpertToSlot,
                )

        else:

            @T.prim_func
            def moe_dispatch(
                TopkIdx: T.Tensor([rows, topk], idx_dtype),
                TopkWeights: T.Tensor([rows, topk], T.float32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                RoutePos: T.Tensor([rows, topk], T.int32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
            ):
                fused_body(
                    TopkIdx,
                    TopkWeights,
                    Order,
                    LayoutWeights,
                    RoutePos,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                )

        return moe_dispatch

    if part == "count":

        @T.prim_func
        def moe_dispatch(
            TopkIdx: T.Tensor([rows, topk], idx_dtype),
            ChunkCount: T.Tensor([chunks, num_experts], T.int32),
            Rank: T.Tensor([rows * topk], T.int32),
        ):
            with T.Kernel(chunks, threads=threads) as c:
                warp_count = T.alloc_shared([warps + 1, num_experts], T.int32)
                tx = T.get_thread_binding()
                clear_warp_count(tx, warp_count)
                pdl.chain()
                expert, rank = rank_routes(
                    TopkIdx, rows * topk, c * threads, topk, tx, warp_count
                )
                if tx < num_experts:
                    ChunkCount[c, tx] = warp_count[warps, tx]
                if c * threads + tx < rows * topk:
                    Rank[c * threads + tx] = rank

        return moe_dispatch

    if part == "layout":

        @T.macro
        def layout_body(
            ChunkCount,
            Order,
            LayoutWeights,
            TileExpert,
            ExpertCount,
            ExpertOffset,
            Psum,
            NumTiles,
            ExpertToSlot=None,
        ):
            with T.Kernel(1, threads=threads):
                pdl.chain()
                scan = T.alloc_shared([threads], T.int32)
                count = T.alloc_var(T.int32)
                tx = T.get_thread_binding()
                # Exclusive per-expert bases of each chunk, in chunk order.
                held = T.alloc_var(T.int32)
                count = 0
                if tx < num_experts:
                    for c in T.serial(chunks):
                        held = ChunkCount[c, tx]
                        ChunkCount[c, tx] = count
                        count += held
                layout(
                    count,
                    block_M,
                    tx,
                    scan,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    NumTiles,
                    tiles,
                    ExpertToSlot,
                    sort_descending=sort_descending,
                )

        if slot_map:

            @T.prim_func
            def moe_dispatch(
                ChunkCount: T.Tensor([chunks, num_experts], T.int32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
                ExpertToSlot: T.Tensor([num_experts], T.int32),
            ):
                layout_body(
                    ChunkCount,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                    ExpertToSlot,
                )

        else:

            @T.prim_func
            def moe_dispatch(
                ChunkCount: T.Tensor([chunks, num_experts], T.int32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
            ):
                layout_body(
                    ChunkCount,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                )

        return moe_dispatch

    assert part == "scatter", part

    @T.macro
    def scatter_body(
        TopkIdx,
        TopkWeights,
        ChunkCount,
        Rank,
        ExpertOffset,
        Order,
        LayoutWeights,
        RoutePos,
        ExpertToSlot=None,
    ):
        with T.Kernel(chunks, threads=threads) as c:
            pdl.chain()
            tx = T.get_thread_binding()
            expert = T.alloc_var(T.int32)
            r = c * threads + tx
            if r < rows * topk:
                tok = r // topk
                slot = r % topk
                expert = T.cast(TopkIdx[tok, slot], T.int32)
                if rank_by_expert:
                    asc_rank = T.alloc_var(T.int32)
                    asc_rank = 0
                    if expert >= 0:
                        for k_i in T.unroll(topk):
                            other = T.cast(TopkIdx[tok, k_i], T.int32)
                            asc_rank += T.if_then_else(
                                (other >= 0)
                                & (
                                    (other < expert)
                                    | ((other == expert) & (k_i < slot))
                                ),
                                1,
                                0,
                            )
                    else:
                        for k_i in T.unroll(topk):
                            other = T.cast(TopkIdx[tok, k_i], T.int32)
                            asc_rank += T.if_then_else(
                                (other >= 0) | (k_i < slot), 1, 0
                            )
                else:
                    asc_rank = slot
                if expert >= 0:
                    pos = ExpertOffset[expert] + ChunkCount[c, expert] + Rank[r]
                    if ExpertToSlot is not None:
                        if ExpertToSlot[expert] >= 0:
                            if rank_by_expert:
                                route_id = tok * topk + asc_rank
                                Order[pos] = route_id
                                RoutePos[tok, asc_rank] = route_id if route_output else pos
                            else:
                                Order[pos] = r
                                RoutePos[tok, slot] = r if route_output else pos
                            LayoutWeights[pos] = TopkWeights[tok, slot]
                        else:
                            Order[pos] = -1
                            LayoutWeights[pos] = 0
                            RoutePos[tok, asc_rank] = -1
                    else:
                        if rank_by_expert:
                            route_id = tok * topk + asc_rank
                            Order[pos] = route_id
                            RoutePos[tok, asc_rank] = route_id if route_output else pos
                        else:
                            Order[pos] = r
                            # Order still feeds both padded matrix multiplies; only the
                            # down projection's output destination moves to route order.
                            RoutePos[tok, slot] = r if route_output else pos
                        LayoutWeights[pos] = TopkWeights[tok, slot]
                else:
                    RoutePos[tok, asc_rank] = -1

    if slot_map:

        @T.prim_func
        def moe_dispatch(
            TopkIdx: T.Tensor([rows, topk], idx_dtype),
            TopkWeights: T.Tensor([rows, topk], T.float32),
            ChunkCount: T.Tensor([chunks, num_experts], T.int32),
            Rank: T.Tensor([rows * topk], T.int32),
            ExpertOffset: T.Tensor([num_experts], T.int32),
            Order: T.Tensor([tiles * block_M], T.int32),
            LayoutWeights: T.Tensor([tiles * block_M], T.float32),
            RoutePos: T.Tensor([rows, topk], T.int32),
            ExpertToSlot: T.Tensor([num_experts], T.int32),
        ):
            scatter_body(
                TopkIdx,
                TopkWeights,
                ChunkCount,
                Rank,
                ExpertOffset,
                Order,
                LayoutWeights,
                RoutePos,
                ExpertToSlot,
            )

    else:

        @T.prim_func
        def moe_dispatch(
            TopkIdx: T.Tensor([rows, topk], idx_dtype),
            TopkWeights: T.Tensor([rows, topk], T.float32),
            ChunkCount: T.Tensor([chunks, num_experts], T.int32),
            Rank: T.Tensor([rows * topk], T.int32),
            ExpertOffset: T.Tensor([num_experts], T.int32),
            Order: T.Tensor([tiles * block_M], T.int32),
            LayoutWeights: T.Tensor([tiles * block_M], T.float32),
            RoutePos: T.Tensor([rows, topk], T.int32),
        ):
            scatter_body(
                TopkIdx,
                TopkWeights,
                ChunkCount,
                Rank,
                ExpertOffset,
                Order,
                LayoutWeights,
                RoutePos,
            )

    return moe_dispatch


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_combine_v41(
    hidden: int,
    topk: int,
    shared: bool = False,
    weighted: bool = False,
    block_D: int = 1024,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    n_bands: int = 1,
    strip_hidden: int | None = None,
    accumulate: bool = False,
):
    """``Out[t] = sum_k [Weights[t, k] *] Y[RoutePos[t, k]] (+ Shared[t])``.

    FP32 in slot order; ``out_dtype`` out (FP32 keeps the routes' sum unrounded
    until the rank's partial, shared expert included, rounds once).
    When ``n_bands > 1`` and ``shared`` is True, ``Shared`` has width
    ``n_bands * hidden`` and ``band_idx`` selects column band ``band_idx * hidden``.

    With ``strip_hidden`` set (strictly dividing ``hidden``), ``Y`` holds one
    ``strip_hidden``-wide column strip of the down output and the kernel takes
    a trailing ``col_offset: T.int32`` argument, writing
    ``Out[t, col_offset : col_offset + strip_hidden]`` (and reading
    ``Shared[t, col_offset : col_offset + strip_hidden]`` when ``shared=True``).

    With ``accumulate=True`` (FP32 ``out_dtype`` and ``shared=False``), initializes
    the accumulator from ``Out[t, col_offset : col_offset + width]`` so multi-wave
    offloaded prefills can sum disjoint expert waves directly into one FP32 buffer
    without staging all ``(rows * topk, hidden)`` route outputs.
    """
    if accumulate:
        assert out_dtype == T.float32 and not shared, (
            "accumulate=True requires FP32 out_dtype and shared=False"
        )
    rows, layout_rows = T.dynamic("rows, layout_rows")
    shared_rows = T.dynamic("shared_rows")  # rows with a shared input; any otherwise
    assert n_bands >= 1 and (n_bands == 1 or shared)
    assert n_bands == 1 or (strip_hidden is None and not accumulate)
    if strip_hidden is not None:
        assert 0 < strip_hidden < hidden and hidden % strip_hidden == 0, (
            f"strip_hidden={strip_hidden} must strictly divide hidden={hidden}"
        )
        width = strip_hidden
    else:
        width = hidden
    while width % block_D:
        block_D //= 2
    assert block_D >= 8, f"width={width} must be a multiple of 8"

    if n_bands > 1:

        @T.prim_func
        def moe_combine_banded(
            Y: T.Tensor([layout_rows, hidden], T.bfloat16),
            RoutePos: T.Tensor([rows, topk], T.int32),
            Weights: T.Tensor([rows, topk], T.float32),
            Shared: T.Tensor([shared_rows, n_bands * hidden], T.bfloat16),
            Out: T.Tensor([rows, hidden], out_dtype),
            band_idx: T.int32,
        ):
            with T.Kernel(hidden // block_D, rows, threads=threads) as (bd, row):
                acc = T.alloc_fragment([block_D], T.float32)
                pos = T.alloc_local([topk], T.int32)
                w = T.alloc_local([topk], T.float32) if weighted else None
                sv = T.alloc_fragment([block_D], T.bfloat16)
                T.clear(acc)
                for k in T.unroll(topk):
                    pos[k] = RoutePos[row, k]
                    if weighted:
                        w[k] = Weights[row, k]
                pdl.chain()
                band_base = band_idx * hidden
                for d in T.Parallel(block_D):
                    sv[d] = Shared[row, band_base + bd * block_D + d]
                for k in T.unroll(topk):
                    if pos[k] >= 0:
                        for d in T.Parallel(block_D):
                            if weighted:
                                acc[d] = T.fma(
                                    w[k],
                                    T.cast(Y[pos[k], bd * block_D + d], T.float32),
                                    acc[d],
                                )
                            else:
                                acc[d] = acc[d] + T.cast(
                                    Y[pos[k], bd * block_D + d], T.float32
                                )
                for d in T.Parallel(block_D):
                    Out[row, bd * block_D + d] = T.cast(
                        acc[d] + T.cast(sv[d], T.float32), out_dtype
                    )

        return moe_combine_banded

    @T.macro
    def combine_body(Y, RoutePos, Weights, Shared, Out, col_offset):
        with T.Kernel(width // block_D, rows, threads=threads) as (bd, row):
            acc = T.alloc_fragment([block_D], T.float32)
            pos = T.alloc_local([topk], T.int32)
            w = T.alloc_local([topk], T.float32) if weighted else None
            sv = T.alloc_fragment([block_D], T.bfloat16) if shared else None
            if accumulate:
                has_any = T.alloc_local([1], T.int32)
                has_any[0] = 0
                for k in T.unroll(topk):
                    pos[k] = RoutePos[row, k]
                    if pos[k] >= 0:
                        has_any[0] = 1
                pdl.chain()
                if has_any[0] != 0:
                    for d in T.Parallel(block_D):
                        acc[d] = Out[row, col_offset + bd * block_D + d]
                    for k in T.unroll(topk):
                        if pos[k] >= 0:
                            for d in T.Parallel(block_D):
                                acc[d] = acc[d] + T.cast(
                                    Y[pos[k], bd * block_D + d], T.float32
                                )
                    for d in T.Parallel(block_D):
                        Out[row, col_offset + bd * block_D + d] = acc[d]
            else:
                T.clear(acc)
                for k in T.unroll(topk):
                    pos[k] = RoutePos[row, k]
                    if weighted:
                        w[k] = Weights[row, k]
                pdl.chain()
                if shared:
                    # Requested after the wait, which orders it after the shared
                    # expert's stores on the aux stream, and before the routes' loads;
                    # added after their sum: the shared row's latency stays hidden.
                    for d in T.Parallel(block_D):
                        sv[d] = Shared[row, col_offset + bd * block_D + d]
                for k in T.unroll(topk):
                    if pos[k] >= 0:
                        for d in T.Parallel(block_D):
                            if weighted:
                                acc[d] = T.fma(
                                    w[k],
                                    T.cast(Y[pos[k], bd * block_D + d], T.float32),
                                    acc[d],
                                )
                            else:
                                acc[d] = acc[d] + T.cast(
                                    Y[pos[k], bd * block_D + d], T.float32
                                )
                for d in T.Parallel(block_D):
                    if shared:
                        Out[row, col_offset + bd * block_D + d] = T.cast(
                            acc[d] + T.cast(sv[d], T.float32), out_dtype
                        )
                    else:
                        Out[row, col_offset + bd * block_D + d] = T.cast(
                            acc[d], out_dtype
                        )

    if strip_hidden is None:

        @T.prim_func
        def moe_combine(
            Y: T.Tensor([layout_rows, hidden], T.bfloat16),
            RoutePos: T.Tensor([rows, topk], T.int32),
            Weights: T.Tensor([rows, topk], T.float32),
            Shared: T.Tensor([shared_rows, hidden], T.bfloat16),
            Out: T.Tensor([rows, hidden], out_dtype),
        ):
            combine_body(Y, RoutePos, Weights, Shared, Out, 0)

    else:
        shared_cols = hidden if shared else strip_hidden

        @T.prim_func
        def moe_combine(
            Y: T.Tensor([layout_rows, strip_hidden], T.bfloat16),
            RoutePos: T.Tensor([rows, topk], T.int32),
            Weights: T.Tensor([rows, topk], T.float32),
            Shared: T.Tensor([shared_rows, shared_cols], T.bfloat16),
            Out: T.Tensor([rows, hidden], out_dtype),
            col_offset: T.int32,
        ):
            combine_body(Y, RoutePos, Weights, Shared, Out, col_offset)

    return moe_combine


@cache
def _bf16_unshared_combine(
    hidden: int, topk: int, weighted: bool, strip_hidden: int | None = None
):
    return moe_combine_v41(
        hidden, topk, False, weighted, out_dtype=T.bfloat16, strip_hidden=strip_hidden
    )


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_combine_v41_roce(
    hidden: int,
    topk: int,
    direct_roce_spec,
    shared: bool = False,
    weighted: bool = False,
    block_D: int = 1024,
    threads: int = 128,
):
    """``moe_combine_v41`` writing BF16 directly into SparkNet's pinned
    ``send[seq & 1]`` slot and ringing ``roce_doorbell_anygrid``.

    Uses the exact same FP32 slot-order accumulation (+ shared addend in FP32)
    and single BF16 rounding as ``moe_combine_v41``, preserving 0-ULP parity
    while eliminating the device output write and the separate all-reduce
    staging pass.
    """
    from .roce_direct import (
        render_direct_source,
        roce_read_seq,
        roce_send_slot_offset,
        roce_stage_epilogue,
        roce_stage_pack_from_ptr,
        staged_block_shift,
        staged_ring_bytes,
        staged_row_cols,
    )

    row_cols = staged_row_cols(direct_roce_spec, hidden)
    assert not direct_roce_spec.part_tiles or hidden == direct_roce_spec.row_tiles * 128
    rows, layout_rows = T.dynamic("rows, layout_rows")
    shared_rows, n_counters = T.dynamic("shared_rows, n_counters")
    while hidden % block_D:
        block_D //= 2
    assert block_D >= 8 and block_D % 8 == 0, f"hidden={hidden} must be a multiple of 8"
    if block_D < threads * 8:
        threads = block_D // 8
    assert block_D % (threads * 8) == 0
    packs_per_thread = block_D // (threads * 8)
    grid_d = hidden // block_D
    roce_header = render_direct_source(direct_roce_spec)

    @T.prim_func
    def moe_combine_roce(
        Y: T.Tensor([layout_rows, hidden], T.bfloat16),
        RoutePos: T.Tensor([rows, topk], T.int32),
        Weights: T.Tensor([rows, topk], T.float32),
        Shared: T.Tensor([shared_rows, hidden], T.bfloat16),
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        stage_index: T.int32,
        rung_index: T.int32,
    ):
        with T.Kernel(grid_d, rows, threads=threads) as (bd, row):
            T.import_source(roce_header)
            tx = T.get_thread_binding()
            pos = T.alloc_local([topk], T.int32)
            w = T.alloc_local([topk], T.float32) if weighted else None
            acc = T.alloc_local([8], T.float32)
            sv = T.alloc_local([8], T.bfloat16) if shared else None
            yv = T.alloc_local([8], T.bfloat16)
            ov = T.alloc_local([8], T.bfloat16)
            for k in T.unroll(topk):
                pos[k] = RoutePos[row, k]
                if weighted:
                    w[k] = Weights[row, k]
            pdl.wait()
            seq = roce_read_seq(counters)
            send_slot_off = roce_send_slot_offset(send_off, slot_bytes, seq)
            for p_step in T.unroll(packs_per_thread):
                col = bd * block_D + (p_step * threads + tx) * 8
                for v in T.unroll(8):
                    acc[v] = T.float32(0)
                if shared:
                    for v in T.vectorized(8):
                        sv[v] = Shared[row, col + v]
                for k in T.unroll(topk):
                    if pos[k] >= 0:
                        for v in T.vectorized(8):
                            yv[v] = Y[pos[k], col + v]
                        for v in T.unroll(8):
                            if weighted:
                                acc[v] = T.fma(
                                    w[k], T.cast(yv[v], T.float32), acc[v]
                                )
                            else:
                                acc[v] = acc[v] + T.cast(yv[v], T.float32)
                for v in T.unroll(8):
                    if shared:
                        ov[v] = T.cast(
                            acc[v] + T.cast(sv[v], T.float32), T.bfloat16
                        )
                    else:
                        ov[v] = T.cast(acc[v], T.bfloat16)
                roce_stage_pack_from_ptr(
                    T.address_of(ov[0]),
                    region_base,
                    send_slot_off,
                    (T.cast(row, T.int64) * row_cols + T.cast(col, T.int64)) * 2
                    + T.cast(staged_block_shift(direct_roce_spec, rows, col), T.int64),
                )
            roce_stage_epilogue(
                counters,
                region_base,
                ctrl_off,
                stage_index,
                rung_index,
                grid_d * rows,
                staged_ring_bytes(direct_roce_spec, rows, hidden),
                seq,
                tx,
            )

    return moe_combine_roce


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_combine_strip_v41_roce(
    hidden: int,
    strip_hidden: int,
    topk: int,
    direct_roce_spec,
    shared: bool = False,
    weighted: bool = False,
):
    """``moe_combine_v41_roce`` for one column strip of the down output, one CTA a row.

    The strips of one all-reduce are launched one after the other, in any order, and the
    last one gets ``last_strip = 1``. A sliced send rings for each rank's block as its
    columns complete, so the first strips are on the wire while the later ones are
    computed; otherwise the last CTA of all strips rings once."""
    from .roce_direct import (
        TILE_COLS,
        render_direct_source,
        roce_read_seq,
        roce_send_slot_offset,
        roce_stage_epilogue,
        roce_stage_pack_from_ptr,
        staged_block_shift,
        staged_ring_bytes,
        staged_row_cols,
    )

    spec = direct_roce_spec
    row_cols = staged_row_cols(spec, hidden)
    assert not spec.part_tiles or hidden == spec.row_tiles * TILE_COLS
    assert hidden % strip_hidden == 0 and strip_hidden % (32 * 8) == 0
    # A CTA reports its columns to one block only.
    sliced, strip_tiles = spec.sliced, strip_hidden // TILE_COLS
    assert not sliced or spec.part_tiles % strip_tiles == 0
    strip_ctas = hidden // strip_hidden
    threads = strip_hidden // 8
    rows, layout_rows = T.dynamic("rows, layout_rows")
    shared_rows, n_counters = T.dynamic("shared_rows, n_counters")
    roce_header = render_direct_source(spec)

    @T.prim_func
    def moe_combine_strip_roce(
        Y: T.Tensor([layout_rows, strip_hidden], T.bfloat16),
        RoutePos: T.Tensor([rows, topk], T.int32),
        Weights: T.Tensor([rows, topk], T.float32),
        Shared: T.Tensor([shared_rows, hidden if shared else strip_hidden], T.bfloat16),
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        stage_index: T.int32,
        rung_index: T.int32,
        slice_index: T.int32,
        col_offset: T.int32,
        last_strip: T.int32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(roce_header)
            tx = T.get_thread_binding()
            pos = T.alloc_local([topk], T.int32)
            w = T.alloc_local([topk], T.float32) if weighted else None
            acc = T.alloc_local([8], T.float32)
            sv = T.alloc_local([8], T.bfloat16) if shared else None
            yv = T.alloc_local([8], T.bfloat16)
            ov = T.alloc_local([8], T.bfloat16)
            for k in T.unroll(topk):
                pos[k] = RoutePos[row, k]
                if weighted:
                    w[k] = Weights[row, k]
            pdl.wait()
            if last_strip == 0:
                pdl.trigger()  # the next strip's down GEMM waits for this kernel's end
            seq = roce_read_seq(counters)
            send_slot_off = roce_send_slot_offset(send_off, slot_bytes, seq)
            col = col_offset + tx * 8
            for v in T.unroll(8):
                acc[v] = T.float32(0)
            if shared:
                for v in T.vectorized(8):
                    sv[v] = Shared[row, col + v]
            for k in T.unroll(topk):
                if pos[k] >= 0:
                    for v in T.vectorized(8):
                        yv[v] = Y[pos[k], tx * 8 + v]
                    for v in T.unroll(8):
                        if weighted:
                            acc[v] = T.fma(w[k], T.cast(yv[v], T.float32), acc[v])
                        else:
                            acc[v] = acc[v] + T.cast(yv[v], T.float32)
            for v in T.unroll(8):
                if shared:
                    ov[v] = T.cast(acc[v] + T.cast(sv[v], T.float32), T.bfloat16)
                else:
                    ov[v] = T.cast(acc[v], T.bfloat16)
            roce_stage_pack_from_ptr(
                T.address_of(ov[0]),
                region_base,
                send_slot_off,
                (T.cast(row, T.int64) * row_cols + T.cast(col, T.int64)) * 2
                + T.cast(staged_block_shift(spec, rows, col), T.int64),
            )
            if sliced:
                T.sync_threads()
                if tx == 0:
                    if (
                        T.call_extern(
                            "uint32",
                            "tl_roce_slice_epilogue",
                            T.address_of(counters[0]),
                            stage_index,
                            slice_index,
                            rung_index,
                            col_offset // TILE_COLS,
                            T.uint32(strip_tiles),
                            T.cast(rows, T.uint32),
                            region_base + T.cast(ctrl_off, T.int64),
                            rows,
                            seq,
                        )
                        != T.uint32(0)
                    ):
                        pdl.trigger()
            else:
                roce_stage_epilogue(
                    counters,
                    region_base,
                    ctrl_off,
                    stage_index,
                    rung_index,
                    strip_ctas * rows,
                    staged_ring_bytes(spec, rows, hidden),
                    seq,
                    tx,
                )

    return moe_combine_strip_roce


@cache
def _roce_combine_kernel(
    hidden: int, topk: int, direct_roce_spec, shared: bool, weighted: bool
):
    return moe_combine_v41_roce(
        hidden, topk, direct_roce_spec, shared=shared, weighted=weighted
    )


@cache
def _roce_strip_kernel(
    hidden: int, strip_hidden: int, topk: int, spec, shared: bool, weighted: bool
):
    return moe_combine_strip_v41_roce(
        hidden, strip_hidden, topk, spec, shared, weighted
    )


def layout_tiles(rows: int, topk: int, block_M: int, num_experts: int) -> int:
    """Tight capacity for any assignment of at most ``rows * topk`` routes.

    Each nonempty expert spends one route on its first tile; every additional
    tile costs ``block_M`` more routes within that expert.
    """
    routes = rows * topk
    active = min(routes, num_experts)
    return active + (routes - active) // block_M


class MoeDispatchV41Plan:
    """Dispatch and combine kernels for one routing shape.

    The plan holds no buffers: ``workspace_specs(rows)`` lists the layout a
    call needs, which a caller can borrow from a shared workspace.
    ``dispatch`` and ``combine`` only launch kernels, so they can be captured
    in a CUDA graph. ``kernels()`` lists the plan's kernels as calls; ``bind()``
    stores them once they are prepared (its owner declares them).
    """

    _LAYOUT = (
        "order",
        "layout_weights",
        "route_pos",
        "tile_expert",
        "expert_count",
        "expert_offset",
        "psum",
        "num_tiles",
    )

    def __init__(
        self,
        num_experts,
        topk,
        block_M,
        hidden,
        idx_dtype=torch.int64,
        out_dtype=torch.bfloat16,
        *,
        min_routes: int = 1,
        max_routes: int | None = None,
        weighted: bool = False,
        slot_map: bool = False,
        route_output: bool = False,
        sort_descending: bool = True,
        dual_scatter: bool = False,
        strip_hidden: int | None = None,
    ):
        self.num_experts, self.topk, self.block_M, self.hidden = (
            num_experts,
            topk,
            block_M,
            hidden,
        )
        self.idx_dtype = idx_dtype
        self.out_dtype = out_dtype
        self.min_routes = min_routes
        self.max_routes = max_routes
        self.route_output = route_output
        assert not route_output or min_routes > _CHUNK
        self.weighted = weighted
        self.slot_map = slot_map
        self.sort_descending = sort_descending
        self.dual_scatter = dual_scatter or (slot_map and not sort_descending)
        self.strip_hidden = strip_hidden

    def kernels(self) -> dict:
        """Every kernel of the plan, as the calls ``bind`` makes."""
        num_experts, topk, block_M, hidden = (
            self.num_experts,
            self.topk,
            self.block_M,
            self.hidden,
        )
        tl_idx = {torch.int64: T.int64, torch.int32: T.int32}[self.idx_dtype]
        tl_out = {torch.bfloat16: T.bfloat16, torch.float32: T.float32}[self.out_dtype]
        parts = (
            *(("fused",) if self.min_routes <= _CHUNK else ()),
            *(
                ("count", "layout", "scatter")
                if self.max_routes is None or self.max_routes > _CHUNK
                else ()
            ),
        )
        kernels = {
            part: (
                prepare.call(
                    moe_dispatch_v41,
                    num_experts,
                    topk,
                    block_M,
                    part,
                    tl_idx,
                    slot_map=True,
                    sort_descending=self.sort_descending,
                )
                if self.slot_map and part in ("fused", "layout")
                else prepare.call(
                    moe_dispatch_v41,
                    num_experts,
                    topk,
                    block_M,
                    part,
                    tl_idx,
                    **(
                        {"sort_descending": self.sort_descending}
                        if part == "layout"
                        else (
                            {"rank_by_expert": not self.sort_descending}
                            if part == "fused" and not self.sort_descending
                            else {}
                        )
                    ),
                )
            )
            for part in parts
        }
        if "fused" in kernels and self.slot_map and not self.sort_descending:
            # Slot-mapped plans need slot-ordered ``fused`` for multi-pass
            # ``run_routed`` merges (hit/miss masks with -1 holes) AND
            # ascending-expert-ranked ``fused_rank`` for single-pass ``run()``.
            kernels["fused_rank"] = prepare.call(
                moe_dispatch_v41,
                num_experts,
                topk,
                block_M,
                "fused",
                tl_idx,
                slot_map=True,
                sort_descending=self.sort_descending,
                rank_by_expert=True,
            )
        if "scatter" in kernels:
            sm_kw = {"slot_map": True} if self.slot_map else {}
            if self.dual_scatter:
                # Needs slot-ordered Order[pos] for run_routed / 2K-1bit / Mega-1bit
                # (including unsorted/dead routes) AND ascending-expert-ranked
                # Order[pos] for L2-ticket prefill (M >= 512).
                kernels["scatter"] = prepare.call(
                    moe_dispatch_v41,
                    num_experts,
                    topk,
                    block_M,
                    "scatter",
                    tl_idx,
                    route_output=self.route_output,
                    **sm_kw,
                )
                kernels["scatter_rank"] = prepare.call(
                    moe_dispatch_v41,
                    num_experts,
                    topk,
                    block_M,
                    "scatter",
                    tl_idx,
                    route_output=self.route_output,
                    rank_by_expert=True,
                    **sm_kw,
                )
            elif self.route_output or not self.sort_descending or self.slot_map:
                kernels["scatter"] = prepare.call(
                    moe_dispatch_v41,
                    num_experts,
                    topk,
                    block_M,
                    "scatter",
                    tl_idx,
                    route_output=self.route_output,
                    rank_by_expert=not self.sort_descending,
                    **sm_kw,
                )
        combine_kw = (
            {"strip_hidden": self.strip_hidden}
            if self.strip_hidden is not None
            else {}
        )
        weights = (False, True) if self.weighted else (False,)
        kernels["combine_kernels"] = {
            (s, w): prepare.call(
                moe_combine_v41, hidden, topk, s, w, out_dtype=tl_out, **combine_kw
            )
            for s in (False, True)
            for w in weights
        }
        # A wider output (the FP32 partial) can instead take the shared expert's
        # output, add it in FP32 and round once to BF16 (``combine(shared=...)``).
        kernels["fold_kernels"] = (
            {}
            if self.out_dtype == torch.bfloat16
            else {
                w: prepare.call(
                    moe_combine_v41,
                    hidden,
                    topk,
                    True,
                    w,
                    out_dtype=T.bfloat16,
                    **combine_kw,
                )
                for w in weights
            }
        )
        # Slot-mapped stripped prefill plans stream multi-wave expert batches
        # directly into an FP32 (rows, hidden) accumulator per column strip.
        kernels["accum_kernels"] = (
            {
                acc: prepare.call(
                    moe_combine_v41,
                    hidden,
                    topk,
                    False,
                    False,
                    out_dtype=T.float32,
                    strip_hidden=self.strip_hidden,
                    accumulate=acc,
                )
                for acc in (False, True)
            }
            if (self.slot_map and self.strip_hidden is not None)
            else {}
        )
        from .roce_direct import (
            DIRECT_ROCE_MAX_ROWS,
            direct_spec_from_handle,
            tp_direct_handle,
            two_step_spec,
            two_step_staging_spec,
        )

        if self.min_routes <= DIRECT_ROCE_MAX_ROWS * self.topk:

            handle = tp_direct_handle()
            if handle is not None and self.strip_hidden is not None:
                specs = (
                    direct_spec_from_handle(handle),
                    two_step_staging_spec(handle, hidden),
                )
                kernels["roce_strip_kernels"] = {
                    (spec, s, w): prepare.call(
                        moe_combine_strip_v41_roce,
                        hidden,
                        self.strip_hidden,
                        topk,
                        spec,
                        s,
                        w,
                    )
                    for spec in specs
                    if spec is not None
                    for s in (False, True)
                    for w in weights
                }
            elif handle is not None:
                spec = direct_spec_from_handle(handle)
                kernels["roce_combine_kernels"] = {
                    (s, w): prepare.call(
                        moe_combine_v41_roce, hidden, topk, spec, s, w
                    )
                    for s in (False, True)
                    for w in weights
                }
                block_spec = two_step_spec(handle, hidden)
                if block_spec is not None:
                    kernels["roce_two_step_combine_kernels"] = {
                        (s, w): prepare.call(
                            moe_combine_v41_roce, hidden, topk, block_spec, s, w
                        )
                        for s in (False, True)
                        for w in weights
                    }
        return kernels

    def bind(self) -> None:
        """Store the plan's kernels (``fused``, ``count``, ``layout``, ``scatter``,
        ``combine_kernels``, ``fold_kernels``), once they are prepared."""
        for name, kernel in _launch(self.kernels()).items():
            setattr(self, name, kernel)

    def tiles(self, rows):
        return layout_tiles(rows, self.topk, self.block_M, self.num_experts)

    def workspace_specs(self, rows):
        routes, tiles, experts = rows * self.topk, self.tiles(rows), self.num_experts
        specs = [
            ((tiles * self.block_M,), torch.int32),  # order
            ((tiles * self.block_M,), torch.float32),  # layout_weights
            ((rows, self.topk), torch.int32),  # route_pos
            ((tiles,), torch.int32),  # tile_expert
            ((experts,), torch.int32),  # expert_count
            ((experts,), torch.int32),  # expert_offset
            ((experts,), torch.int32),  # psum
            ((1,), torch.int32),  # num_tiles
        ]
        if routes > _CHUNK:
            specs += [
                ((tilelang.cdiv(routes, _CHUNK), experts), torch.int32),
                ((routes,), torch.int32),
            ]
        return tuple(specs)

    def dispatch(
        self,
        topk_idx,
        topk_weights,
        workspace,
        expert_to_slot=None,
        *,
        rank_by_expert: bool = False,
    ):
        """Lay the routes out by expert in ``workspace`` (from ``workspace_specs``).

        Returns the named layout.
        """
        rows = topk_idx.shape[0]
        layout = dict(zip(self._LAYOUT, workspace))
        slot_args = (expert_to_slot,) if self.slot_map else ()
        if self.slot_map and expert_to_slot is None:
            raise ValueError("slot_map dispatch requires expert_to_slot")
        if rows * self.topk <= _CHUNK:
            fused_fn = (
                self.fused_rank
                if (rank_by_expert and hasattr(self, "fused_rank"))
                else self.fused
            )
            fused_fn(
                topk_idx,
                topk_weights,
                *(layout[name] for name in self._LAYOUT),
                *slot_args,
            )
        else:
            chunk_count, rank = workspace[len(self._LAYOUT) :]
            self.count(topk_idx, chunk_count, rank)
            self.layout(
                chunk_count,
                layout["order"],
                layout["layout_weights"],
                layout["tile_expert"],
                layout["expert_count"],
                layout["expert_offset"],
                layout["psum"],
                layout["num_tiles"],
                *slot_args,
            )
            scatter_fn = (
                self.scatter_rank
                if (rank_by_expert and hasattr(self, "scatter_rank"))
                else self.scatter
            )
            scatter_fn(
                topk_idx,
                topk_weights,
                chunk_count,
                rank,
                layout["expert_offset"],
                layout["order"],
                layout["layout_weights"],
                layout["route_pos"],
                *slot_args,
            )
        return layout

    def combine(
        self,
        y,
        layout,
        out,
        topk_weights=None,
        shared=None,
        start=0,
        stop=None,
        *,
        shared_offset: int | None = None,
        allow_unshared_fold: bool = False,
        direct_roce=None,
        col_offset: int = 0,
        last_strip: bool = True,
    ):
        """Sum each token's expert outputs into ``out``: tokens ``start:stop`` (every
        token by default) into ``out``'s rows.

        Pass ``topk_weights`` only if the experts did not apply them. A BF16 ``out``
        of a plan with a wider output dtype takes ``shared``: the routes' FP32 sum
        plus the shared output, rounded once. With ``allow_unshared_fold=True`` and
        ``shared=None``, rounds the routed FP32 sum directly to BF16 without reading
        a shared buffer (used for peer blocks when the owning rank folds the full
        local shared expert output). A token's sum reads only its own routes, so
        its row has the same bits however the tokens are split. When ``direct_roce``
        is a ``SparknetDirectHandle``, writes BF16 directly into SparkNet's pinned
        send slot and rings ``roce_doorbell_anygrid``; a plan of column strips says
        with ``last_strip`` which launch completes the rows.
        """
        route_pos = layout["route_pos"]
        rows = route_pos.shape[0]
        stop = rows if stop is None else stop
        weights = (
            layout["layout_weights"][: rows * self.topk].view(rows, self.topk)
            if topk_weights is None
            else topk_weights
        )
        if direct_roce is not None:
            assert start == 0 and stop == rows
            from .roce_direct import direct_spec_from_handle, staging_spec

            key = (shared is not None, topk_weights is not None)
            if self.strip_hidden is not None:
                spec = staging_spec(direct_roce)
                kernel = getattr(self, "roce_strip_kernels", {}).get((spec, *key))
                if kernel is None:
                    kernel = _roce_strip_kernel(
                        self.hidden, self.strip_hidden, self.topk, spec, *key
                    )
                kernel(
                    y,
                    route_pos,
                    weights,
                    y if shared is None else shared[:rows],
                    direct_roce.counters,
                    int(direct_roce.region_base),
                    int(direct_roce.send_off),
                    int(direct_roce.ctrl_off),
                    int(direct_roce.slot_bytes),
                    int(direct_roce.stage_idx),
                    int(direct_roce.rung_idx),
                    int(direct_roce.slice_idx) if spec.sliced else 0,
                    int(col_offset),
                    int(last_strip),
                )
                return None
            roce_map = getattr(
                self,
                "roce_two_step_combine_kernels"
                if getattr(direct_roce, "part_tiles", 0)
                else "roce_combine_kernels",
                None,
            )
            kernel = roce_map.get(key) if roce_map is not None else None
            if kernel is None:
                spec = direct_spec_from_handle(direct_roce)
                kernel = _roce_combine_kernel(
                    self.hidden, self.topk, spec, key[0], key[1]
                )
            shared_slice = y if shared is None else shared[:rows]
            kernel(
                y,
                route_pos,
                weights,
                shared_slice,
                direct_roce.counters,
                int(direct_roce.region_base),
                int(direct_roce.send_off),
                int(direct_roce.ctrl_off),
                int(direct_roce.slot_bytes),
                int(direct_roce.stage_idx),
                int(direct_roce.rung_idx),
            )
            return None
        if out.dtype != self.out_dtype:
            assert out.dtype == torch.bfloat16 and (
                shared is not None or allow_unshared_fold
            ), "only a shared input folds a wider combine into BF16"
            if shared is None:
                kernel = _bf16_unshared_combine(
                    self.hidden,
                    self.topk,
                    topk_weights is not None,
                    strip_hidden=self.strip_hidden,
                )
            else:
                kernel = self.fold_kernels[topk_weights is not None]
        else:
            kernel = self.combine_kernels[
                (shared is not None, topk_weights is not None)
            ]
        # Without a shared input the kernel never reads it: any BF16 rows do.
        if shared is None:
            shared_slice = y
        else:
            s_start = start if shared_offset is None else shared_offset
            s_stop = s_start + (stop - start)
            shared_slice = shared[s_start:s_stop]
        strip_args = (col_offset,) if self.strip_hidden is not None else ()
        kernel(
            y,
            route_pos[start:stop],
            weights[start:stop],
            shared_slice,
            out,
            *strip_args,
        )
        return out

    def combine_accumulate(
        self,
        y,
        layout,
        accum_out,
        *,
        accumulate: bool = False,
        col_offset: int = 0,
    ):
        """Write or add one column strip's routes in FP32 into ``accum_out``."""
        route_pos = layout["route_pos"]
        rows = route_pos.shape[0]
        weights = layout["layout_weights"][: rows * self.topk].view(rows, self.topk)
        kernel = self.accum_kernels[bool(accumulate)]
        kernel(y, route_pos, weights, y, accum_out, col_offset)
        return accum_out


# TMA unpacks E2M1 for the MMA (CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B) only in
# boxes of exactly 128 K elements, from tensors whose K is a multiple of 128.
FP4_TMA_K = 128

_FUSED_SWIGLU_EPILOGUE_HEADER = r"""
template <int BLOCK_M, int ROW_STEP, bool HAS_LIMIT>
__device__ __forceinline__ void __tl_fused_swiglu_epilogue(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* Weights,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float limit_f) {
  const int tx = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int w_off = warp >> 1;
  const int g = warp & 1;
  const int col64 = (g << 5) | lane;
  const int64_t row_base = (int64_t)t * (int64_t)BLOCK_M;
  const int64_t c_col = (int64_t)bx * 64 + col64;
  const int64_t sf_col = (int64_t)bx * 2 + g;
  constexpr int ITERS = (BLOCK_M + ROW_STEP - 1) / ROW_STEP;
  #pragma unroll
  for (int row_iter = 0; row_iter < ITERS; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + w_off;
    if (ep_i >= BLOCK_M || rows_shared[ep_i] < 0) {
      break;
    }
    const int64_t out_row = row_base + ep_i;
    float val_l = (float)C_shared[ep_i * 128 + col64];
    float val_r = (float)C_shared[ep_i * 128 + 64 + col64];
    if constexpr (HAS_LIMIT) {
      if (val_l > limit_f) {
        val_l = limit_f;
      }
      if (val_r > limit_f) {
        val_r = limit_f;
      }
      if (val_r < -limit_f) {
        val_r = -limit_f;
      }
    }
    const float act = (val_l / (1.0f + expf(-val_l))) * val_r * Weights[out_row];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    // The UE8M0 scale map is monotone on magnitudes, and fmaxf with the
    // positive floor maps NaN to the minimum code (including an all-NaN warp).
    const float sf = fmaxf(fabsf(val), 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = __reduce_max_sync(
        0xffffffffu, ((bits - 1u) >> 23) + 1u);
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
      if (c_col + 32 == inter) {
        for (int pad_s = sf_col + 1; pad_s < hsf_width; ++pad_s) {
          C_sf[out_row * (int64_t)hsf_width + pad_s] = 0;
        }
      }
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    C[out_row * (int64_t)inter + c_col] = (fp8_e4_t)(val * sf_inv);
  }
}

template <int BLOCK_M, int ROW_STEP, bool HAS_LIMIT, int C_STRIDE = 128>
__device__ __forceinline__ void __tl_fused_swiglu_epilogue_smem_w(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* __restrict__ w_shared,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float limit_f) {
  constexpr int ITERS = (BLOCK_M + ROW_STEP - 1) / ROW_STEP;
  #pragma unroll
  for (int row_iter = 0; row_iter < ITERS; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + ((int)threadIdx.x >> 6);
    if (ep_i >= BLOCK_M || rows_shared[ep_i] < 0) {
      break;
    }
    const int col64 = (int)threadIdx.x & 63;
    const int lane = (int)threadIdx.x & 31;
    const int out_row = t * BLOCK_M + ep_i;
    const int c_col = bx * 64 + col64;
    const int sf_col = bx * 2 + (col64 >> 5);
    float val_l = (float)C_shared[ep_i * C_STRIDE + col64];
    float val_r = (float)C_shared[ep_i * C_STRIDE + 64 + col64];
    if constexpr (HAS_LIMIT) {
      if (val_l > limit_f) {
        val_l = limit_f;
      }
      if (val_r > limit_f) {
        val_r = limit_f;
      }
      if (val_r < -limit_f) {
        val_r = -limit_f;
      }
    }
    const float act = (val_l / (1.0f + expf(-val_l))) * val_r * w_shared[ep_i];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    const float sf = fmaxf(fabsf(val), 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = __reduce_max_sync(
        0xffffffffu, ((bits - 1u) >> 23) + 1u);
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
      if (c_col + 32 == inter) {
        for (int pad_s = sf_col + 1; pad_s < hsf_width; ++pad_s) {
          C_sf[out_row * (int64_t)hsf_width + pad_s] = 0;
        }
      }
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    const fp8_e4_t q = (fp8_e4_t)(val * sf_inv);
    unsigned int b0 = (unsigned int)(*reinterpret_cast<const unsigned char*>(&q));
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
      unsigned int packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      asm volatile("st.global.cs.u32 [%0], %1;"
                   :: "l"(C + out_row * (int64_t)inter + c_col), "r"(packed) : "memory");
    }
  }
}
"""


_MOE_CP_ASYNC_8B_EF_HEADER = r"""
#ifndef VLLM_DS41_MOE_CP_ASYNC_8B_EF_H_
#define VLLM_DS41_MOE_CP_ASYNC_8B_EF_H_
namespace tl {
__device__ __forceinline__ unsigned long long dsv41_moe_ef_policy() {
  unsigned long long p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void dsv41_cp_async_8b_evict_first(
    void* smem_addr, const void* global_ptr) {
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  unsigned long long p = dsv41_moe_ef_policy();
  asm volatile(
      "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
      :: "r"(addr), "l"(global_ptr), "l"(p));
}
__device__ __forceinline__ void dsv41_cp_async_16b_evict_first(
    void* smem_addr, const void* global_ptr) {
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  unsigned long long p = dsv41_moe_ef_policy();
  asm volatile(
      "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(global_ptr), "l"(p));
}
}  // namespace tl
#endif
"""


_ONEBIT_SCALE_DECODE_HEADER = r"""
#ifndef VLLM_DS41_ONEBIT_SCALE_DECODE_H_
#define VLLM_DS41_ONEBIT_SCALE_DECODE_H_
#include <stdint.h>

__device__ __forceinline__ uint32_t tl_load_base4_u32(
    const uint8_t* __restrict__ sfbase_slab, int lane) {
  return reinterpret_cast<const uint32_t*>(sfbase_slab)[lane];
}

__device__ __forceinline__ void tl_decode_1bit_smem_vec(
    const uint8_t* __restrict__ sfc1_slab,
    uint32_t* __restrict__ sfb_slab,
    uint32_t base4,
    int st, int en,
    const uint32_t* __restrict__ sm_exc_slab,
    const uint32_t* __restrict__ exc_data,
    int lane) {
  const uint32_t w16 = (uint32_t)reinterpret_cast<const uint16_t*>(sfc1_slab)[lane];
  uint4 out;
  out.x = (((w16 & 0xFu) * 0x00204081u) & 0x01010101u) + ((base4 & 0xFFu) * 0x01010101u);
  out.y = ((((w16 >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 8) & 0xFFu) * 0x01010101u);
  out.z = ((((w16 >> 8) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 16) & 0xFFu) * 0x01010101u);
  out.w = (((w16 >> 12) * 0x00204081u) & 0x01010101u) + ((base4 >> 24) * 0x01010101u);
  reinterpret_cast<uint4*>(sfb_slab)[lane] = out;
  if (st < en) {
    __syncwarp();
    uint8_t* sfb_u8 = reinterpret_cast<uint8_t*>(sfb_slab);
    const int cnt = en - st;
    if (lane < cnt) {
      const uint32_t r = sm_exc_slab[lane];
      const uint32_t row = r >> 10;
      const uint32_t sk = (r >> 8) & 3u;
      sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
    }
    if (cnt > 32) {
      for (int off = 32 + lane; off < cnt; off += 32) {
        const uint32_t r = exc_data[st + off];
        const uint32_t row = r >> 10;
        const uint32_t sk = (r >> 8) & 3u;
        sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
      }
    }
  }
}

__device__ __forceinline__ void tl_decode_1bit_ws_lean(
    const uint8_t* __restrict__ sfb1_slab,
    uint32_t* __restrict__ sfb_slab,
    uint32_t base4,
    const int* __restrict__ exc_ptr_tile,
    const uint32_t* __restrict__ exc_data,
    int lane) {
  const uint32_t w16 = (uint32_t)reinterpret_cast<const uint16_t*>(sfb1_slab)[lane];
  const int st = exc_ptr_tile[0];
  const int en = exc_ptr_tile[1];
  const int cnt = en - st;
  uint32_t exc0 = 0u;
  if (lane < cnt) {
    exc0 = exc_data[st + lane];
  }
  uint4 out;
  out.x = (((w16 & 0xFu) * 0x00204081u) & 0x01010101u) + ((base4 & 0xFFu) * 0x01010101u);
  out.y = ((((w16 >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 8) & 0xFFu) * 0x01010101u);
  out.z = ((((w16 >> 8) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 16) & 0xFFu) * 0x01010101u);
  out.w = (((w16 >> 12) * 0x00204081u) & 0x01010101u) + ((base4 >> 24) * 0x01010101u);
  reinterpret_cast<uint4*>(sfb_slab)[lane] = out;
  if (cnt > 0) {
    __syncwarp();
    uint8_t* sfb_u8 = reinterpret_cast<uint8_t*>(sfb_slab);
    if (lane < cnt) {
      const uint32_t row = exc0 >> 10;
      const uint32_t sk = (exc0 >> 8) & 3u;
      sfb_u8[row * 4u + sk] = (uint8_t)(exc0 & 0xFFu);
    }
    if (cnt > 32) {
      for (int off = 32 + lane; off < cnt; off += 32) {
        const uint32_t r = exc_data[st + off];
        const uint32_t row = r >> 10;
        const uint32_t sk = (r >> 8) & 3u;
        sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
      }
    }
  }
}

__device__ __forceinline__ void tl_decode_1bit_w2_par(
    const uint8_t* __restrict__ sfb1_slab,
    const uint8_t* __restrict__ sfbase_slab,
    uint32_t* __restrict__ sfb_slab,
    int st, int en,
    const uint32_t* __restrict__ exc_data,
    int lane) {
  const uint32_t base4 = reinterpret_cast<const uint32_t*>(sfbase_slab)[lane];
  const uint32_t w16 = (uint32_t)reinterpret_cast<const uint16_t*>(sfb1_slab)[lane];
  const int cnt = en - st;
  uint32_t exc0 = 0u;
  if (lane < cnt) {
    exc0 = exc_data[st + lane];
  }
  uint4 out;
  out.x = (((w16 & 0xFu) * 0x00204081u) & 0x01010101u) + ((base4 & 0xFFu) * 0x01010101u);
  out.y = ((((w16 >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 8) & 0xFFu) * 0x01010101u);
  out.z = ((((w16 >> 8) & 0xFu) * 0x00204081u) & 0x01010101u) + (((base4 >> 16) & 0xFFu) * 0x01010101u);
  out.w = (((w16 >> 12) * 0x00204081u) & 0x01010101u) + ((base4 >> 24) * 0x01010101u);
  reinterpret_cast<uint4*>(sfb_slab)[lane] = out;
  if (cnt > 0) {
    __syncwarp();
    uint8_t* sfb_u8 = reinterpret_cast<uint8_t*>(sfb_slab);
    if (lane < cnt) {
      const uint32_t row = exc0 >> 10;
      const uint32_t sk = (exc0 >> 8) & 3u;
      sfb_u8[row * 4u + sk] = (uint8_t)(exc0 & 0xFFu);
    }
    if (cnt > 32) {
      for (int off = 32 + lane; off < cnt; off += 32) {
        const uint32_t r = exc_data[st + off];
        const uint32_t row = r >> 10;
        const uint32_t sk = (r >> 8) & 3u;
        sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
      }
    }
  }
}

__device__ __forceinline__ void tl_decode_1bit_warp0(
    const uint8_t* __restrict__ sfc1_stage,
    uint32_t* __restrict__ sfb_stage,
    uint32_t bw0, uint32_t bw1, uint32_t bw2, uint32_t bw3,
    int st, int en,
    uint32_t pref_rec,
    const uint32_t* __restrict__ exc_data,
    int tx) {
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int j = c * 32 + tx;
    const uint32_t b = (uint32_t)sfc1_stage[j >> 1];
    const uint32_t nib = (b >> ((j & 1) << 2)) & 0xFu;
    const uint32_t bw = (c == 0) ? bw0 : ((c == 1) ? bw1 : ((c == 2) ? bw2 : bw3));
    sfb_stage[j] = ((nib * 0x00204081u) & 0x01010101u) + bw;
  }
  if (st < en) {
    __syncwarp();
    uint8_t* sfb_u8 = reinterpret_cast<uint8_t*>(sfb_stage);
    const int cnt = en - st;
    if (tx < cnt) {
      const uint32_t r = pref_rec;
      const uint32_t row = r >> 10;
      const uint32_t sk = (r >> 8) & 3u;
      sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
    }
    if (cnt > 32) {
      for (int off = 32 + tx; off < cnt; off += 32) {
        const uint32_t r = exc_data[st + off];
        const uint32_t row = r >> 10;
        const uint32_t sk = (r >> 8) & 3u;
        sfb_u8[row * 4u + sk] = (uint8_t)(r & 0xFFu);
      }
    }
  }
}
#endif
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def _grouped_fp8_fp4_gemm(
    N: int,
    K: int,
    topk: int = 6,
    gather: bool = True,
    block_M: int = 32,
    block_N: int = 128,
    num_stages: int = 3,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    coded_scales: bool = False,
    narrow_codes: bool = False,
    trigger_after_loop: bool = False,
    swizzle_panel: int = 0,
    eviction_policy: str | None = None,
    fuse_swiglu: bool = False,
    swiglu_limit: float | None = None,
    route_output: bool = False,
    n_bands: int = 1,
    slot_map: bool = False,
    strip_N: int | None = None,
):
    """``C[r] = (A[row(r)] * SFA) @ (B[e] * SFB[e])^T``, ``e`` the expert of row ``r``.

    ``A``: ``[rows, K]`` E4M3 with packed UE8M0 words ``SFA[rows, ceil(K / 128)]``.
    The weights are E2M1 with ``SFB[experts, N, ceil(K / 128)]``, in the
    tile-major layout of ``tile_expert_weights``: ``B`` holds the 128-wide K
    tiles, each a contiguous ``[block_N, 128]`` slab, and when ``K % 128 == 64``
    ``BT`` holds each row block's 64-wide K tail as packed bytes.

    A ``num_stages``-deep pipeline loads the next K blocks while the current one
    multiplies: the 128-wide weight tiles by TMA, which unpacks E2M1 for the MMA;
    the tail by ``cp.async``, eight packed bytes into the start of each
    sixteen-byte group of the same unpacked layout; the gathered activation rows
    and the scale words by ``cp.async``. The tail block multiplies only its 64
    columns, so no operand or scale is padded (TP4's 576-wide expert rows are
    four tiles and a tail).

    With ``coded_scales`` the weights' scales come from ``pack_scale_codes`` in
    ``tile_codes`` layout: ``SFB`` holds each tile's ``block_N`` 4-bit-delta codes
    per K block contiguously (one 16-byte ``cp.async`` per 8 rows) and ``SFBase``
    each row's base exponent. Every thread expands its row's code into the scale
    word the MMA reads, after the stage lands; the words, and so every output bit,
    are the uncoded ones, from half the scale bytes.

    With ``trigger_after_loop`` the kernel begins with ``pdl.wait()`` and triggers its
    dependent's launch after its K loop (``pdl.trigger()``) instead of at its start, so
    the dependent launches near its end (see ``pdl``).

    With ``swizzle_panel > 0``, ``T.use_swizzle(panel_size=swizzle_panel)``
    rasterizes the ``(N / block_N, tiles)`` grid in panels of ``swizzle_panel``
    consecutive M-tiles, stepping M-tiles first within each column block ``bx``
    and reversing ``bx`` on odd panels, so consecutive M-tiles of the same
    expert can access each ``bx`` weight slab closer together. Cache benefit
    depends on occupancy and panel boundaries. Empty logical tiles still return
    early but can interleave with live CTAs inside a partial panel. When
    ``swizzle_panel <= 0`` and ``eviction_policy`` is ``None``, TMA weight loads
    default to ``"evict_first"`` so single-use streamed expert weights do not
    displace prefetched weights, gathered activations, or intermediate buffers
    in L2.
    """
    if eviction_policy is None and swizzle_panel <= 0:
        eviction_policy = "evict_first"
    block_K = FP4_TMA_K
    tail = K % block_K
    k_full = K // block_K
    assert tail in (0, 64) and k_full >= 1, "K must be a multiple of 64, at least 128"
    assert N % block_N == 0, "N must be a multiple of block_N"
    assert threads >= 32 and threads % 32 == 0
    assert not route_output or (not gather and not fuse_swiglu)
    assert n_bands >= 1 and (N // block_N) % n_bands == 0
    assert n_bands == 1 or (
        not fuse_swiglu and not gather and coded_scales and narrow_codes
    )
    if strip_N is not None:
        assert n_bands == 1, "strip_N and n_bands > 1 are mutually exclusive"
        assert not gather and not fuse_swiglu, (
            "strip_N is only supported for down GEMMs"
        )
        assert 0 < strip_N < N and strip_N % block_N == 0 and N % strip_N == 0, (
            f"strip_N={strip_N} must strictly divide N={N} and be a multiple of block_N={block_N}"
        )
    if fuse_swiglu:
        assert gather and trigger_after_loop and block_N % 128 == 0
        assert coded_scales and narrow_codes
        assert threads % 64 == 0 and block_M % (threads // 64) == 0
    slab_N = 128
    assert block_N % slab_N == 0, "block_N must be a multiple of the 128-row weight slab"
    slabs = block_N // slab_N
    # Keep FP4 weights packed in SMEM (via TileLang SM120 packed-FP4 TMA) for
    # multi-slab prefill tiles (halves weight SMEM so 128x384 W1/W3 and 128x256
    # W2 fit inside SM120's 99 KiB SMEM limit).
    packed_b = slabs > 1
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    k_blocks = k_full + (tail > 0)
    tokens, tiles, num_experts = T.dynamic("tokens, tiles, num_experts")
    a_rows = tokens if gather else tiles * block_M
    accum_dtype = T.float32
    sf_words = scale_words(K)
    row_segments = block_K // 16  # 16-byte cp.async copies of one A row
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    tail_groups = tail // 16  # sixteen-element groups of one tail row
    tail_segs_packed = (tail // 2) // 16  # 16-byte packed copies of one tail row
    bt_copies = (
        tilelang.cdiv(block_N * tail_segs_packed, threads)
        if packed_b
        else tilelang.cdiv(block_N * tail_groups, threads)
    )
    stages = num_stages
    assert stages >= 2
    n_slabs = N // slab_N
    n_blocks = N // block_N
    out_N = strip_N if strip_N is not None else (N // n_bands)
    band_N = out_N
    band_blocks = out_N // block_N
    total_k_tiles = num_experts * n_slabs * k_blocks
    num_exc = T.dynamic("num_exc") if narrow_codes else None
    exc_ptr_elems = slabs * k_blocks + 1
    exc_ptr_iters = tilelang.cdiv(exc_ptr_elems, threads)
    b_shape = (num_experts * n_slabs * k_full, slab_N, block_K)
    bt_shape = (num_experts * n_slabs, slab_N, tail // 2)
    slab_code_chunks = slab_N * 2 // 16  # 16-byte copies of one slab's 4-bit codes
    code_chunks = slabs * slab_code_chunks
    assert not coded_scales or (block_N % 8 == 0 and code_chunks <= threads)
    assert not narrow_codes or (
        coded_scales and block_N % 128 == 0 and threads >= slabs * 32
    )
    warp0_coded_sfb = coded_scales and not narrow_codes and code_chunks <= 32
    sfb_stride = 32 if warp0_coded_sfb else threads
    sfb_copies = tilelang.cdiv(block_N, sfb_stride)
    _hdr_parts = []
    if narrow_codes:
        _hdr_parts.append(_ONEBIT_SCALE_DECODE_HEADER)
    if fuse_swiglu:
        _hdr_parts.append(_FUSED_SWIGLU_EPILOGUE_HEADER)
    if tail > 0 and not packed_b and eviction_policy == "evict_first":
        _hdr_parts.append(_MOE_CP_ASYNC_8B_EF_HEADER)
    throughput = (
        N,
        K,
        block_M,
        block_N,
        strip_N,
        num_stages,
        threads,
    ) in THROUGHPUT_STRIPS
    if throughput:
        _hdr_parts.append(MMA_THROUGHPUT_HEADER)
    kernel_header = "\n".join(_hdr_parts)
    has_kernel_header = bool(kernel_header)

    @T.macro
    def tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s):
        """Issue one full-K TMA weight tile load into stage s."""
        if slabs == 1:
            tile = (expert * n_slabs + bx) * k_full + ko
            T.tma_copy(
                B[tile : tile + 1, 0:slab_N, 0:block_K],
                B_shared[s : s + 1, :, :],
                barrier=loaded[s],
                eviction_policy=eviction_policy,
            )
        else:
            for q in range(slabs):
                tile = (expert * n_slabs + bx * slabs + q) * k_full + ko
                T.tma_copy(
                    B[tile : tile + 1, 0:slab_N, 0:block_K],
                    B_shared[s : s + 1, q * slab_N : (q + 1) * slab_N, 0:block_K],
                    barrier=loaded[s],
                    eviction_policy=eviction_policy,
                )
        if tx < 32:
            T.barrier_arrive(loaded[s])

    @T.macro
    def load_weight_cp_async(BT, SFB, B_shared, B_shared_u8, SFB_shared, expert, bx, tx, ko,
                             s, SFB8, SFC8, Narrow=None, code_base=None,
                             max_ko=-1, sm_exc_ptr=None, sm_exc_reg=None):  # fmt: skip
        """Stage s <- K block ko tail weight bytes (if any) and scale words/codes."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if not always_full:
            # The tail exists at trace time (BT); its block is chosen on device.
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    if packed_b:
                        for c in T.unroll(bt_copies):
                            e = c * threads + tx
                            if e < block_N * tail_segs_packed:
                                n = e // tail_segs_packed
                                g = e % tail_segs_packed
                                q = n // slab_N
                                rn = n % slab_N
                                T.ptx_cp_async(
                                    T.access_ptr(B_shared_u8[s, n, g * 16], "w", 16),
                                    T.access_ptr(
                                        BT[expert * n_slabs + bx * slabs + q, rn, g * 16],
                                        "r",
                                        16,
                                    ),
                                    16,
                                )
                    else:
                        for c in T.unroll(bt_copies):
                            e = c * threads + tx
                            if e < block_N * tail_groups:
                                n = e // tail_groups
                                g = e % tail_groups
                                if eviction_policy == "evict_first":
                                    T.call_extern(
                                        "handle",
                                        "tl::dsv41_cp_async_8b_evict_first",
                                        T.address_of(B_shared[s, n, g * 16]),
                                        T.address_of(
                                            BT[expert * n_slabs + bx, n, g * 8]
                                        ),
                                    )
                                else:
                                    T.ptx_cp_async(
                                        T.access_ptr(B_shared[s, n, g * 16], "w", 8),
                                        T.access_ptr(
                                            BT[expert * n_slabs + bx, n, g * 8],
                                            "r",
                                            8,
                                        ),
                                        8,
                                    )
        if coded_scales:
            if narrow_codes:
                # 1-bit + CSR scale codes: warp q (< slabs) copies its slab's
                # 64-byte nibble row and first <=32 CSR exception records via cp.async.
                wid = tx // 32
                lane = tx % 32
                if wid < slabs:
                    if lane < 4:
                        T.ptx_cp_async(
                            T.access_ptr(SFC8[s, wid * 64 + lane * 16], "w", 16),
                            T.access_ptr(
                                SFB[code_base + wid * k_blocks + ko, lane * 16],
                                "r",
                                16,
                            ),
                            16,
                        )
                    st = sm_exc_ptr[wid * k_blocks + ko]
                    en = sm_exc_ptr[wid * k_blocks + ko + 1]
                    if st + lane < en:
                        T.ptx_cp_async(
                            T.access_ptr(sm_exc_reg[s, wid * 32 + lane], "w", 1),
                            T.access_ptr(Narrow[st + lane], "r", 1),
                            1,
                        )
            else:
                if tx < code_chunks:
                    q = tx // slab_code_chunks
                    c16 = tx % slab_code_chunks
                    row = (expert * n_slabs + bx * slabs + q) * k_blocks + ko
                    T.ptx_cp_async(
                        T.access_ptr(SFB_shared[s, q * slab_N + c16 * 8], "w", 8),
                        T.access_ptr(SFB[row, c16 * 8], "r", 8),
                        8,  # elements: eight 2-byte codes, one 16-byte copy
                    )
        else:
            for c in T.unroll(sfb_copies):
                j = c * threads + tx
                if j < block_N:
                    T.ptx_cp_async(
                        T.access_ptr(SFB_shared[s, j, 0], "w", 1),
                        T.access_ptr(SFB[expert, bx * block_N + j, ko], "r", 1),
                        1,
                    )

    @T.macro
    def load_weight_tile(B, BT, SFB, B_shared, B_shared_u8, SFB_shared, loaded, expert, bx,
                         tx, ko, s, SFB8, SFC8, Narrow=None, code_base=None,
                         max_ko=-1, sm_exc_ptr=None, sm_exc_reg=None):  # fmt: skip
        """Stage s <- K block ko weight tile and expert scale words/codes."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if always_full:
            tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s)
        else:
            if ko < k_full:
                tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s)
        load_weight_cp_async(
            BT, SFB, B_shared, B_shared_u8, SFB_shared, expert, bx, tx, ko, s, SFB8, SFC8,
            Narrow, code_base, max_ko, sm_exc_ptr, sm_exc_reg,
        )

    @T.macro
    def load_act_tile(A, SFA, A_shared, SFA_shared, a_row, sfa_row, loaded,
                      tx, ko, s, max_ko=-1):  # fmt: skip
        """Stage s <- K block ko gathered activation rows/scales and commit barrier."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        # Padding rows (row -1) are zero-filled without reading memory; the
        # tail block copies only its own columns.
        columns = (
            row_segments
            if always_full
            else T.if_then_else(ko < k_full, row_segments, tail_groups)
        )
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments and e % row_segments < columns:
                T.ptx_cp_async(
                    T.access_ptr(
                        A_shared[s, e // row_segments, e % row_segments * 16],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        A[T.max(a_row[c], 0), ko * block_K + e % row_segments * 16],
                        "r",
                        16,
                    ),
                    16,
                    a_row[c] >= 0,
                )
        # One scale word per row covers the block's four K32 atoms.
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[T.max(sfa_row[c], 0), ko], "r", 1),
                    1,
                    sfa_row[c] >= 0,
                )
        # Commit this stage's cp.async copies into a FIFO async group; TMA
        # uses loaded[s] separately so mbarrier.expect_tx never shares phases
        # with cp.async.mbarrier.arrive.noinc.
        T.ptx_commit_group()

    @T.macro
    def load_k_tile(A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared, B_shared_u8,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, ko, s, Narrow, code_base, max_ko,
                    sm_exc_ptr=None, sm_exc_reg=None):  # fmt: skip
        """Dispatch weight/activation/scale staging for full or 1-bit scale-code tiles."""
        if narrow_codes:
            load_weight_tile(
                B, BT, SFB, B_shared, B_shared_u8, sf_dest, loaded, expert, bx, tx, ko, s,
                SFB8, SFC8, Narrow, code_base, max_ko, sm_exc_ptr, sm_exc_reg,
            )
        else:
            load_weight_tile(
                B, BT, SFB, B_shared, B_shared_u8, sf_dest, loaded, expert, bx, tx, ko, s,
                SFB, SFB_shared, max_ko=max_ko,
            )
        load_act_tile(
            A, SFA, A_shared, SFA_shared, a_row, sfa_row, loaded, tx, ko, s, max_ko
        )

    @T.macro
    def expand_wide_sfb(SFC_shared, SFB_shared, base_word, s, j):
        """Expand four packed 4-bit scale deltas into one uint32 scale word."""
        code = T.cast(SFC_shared[s, j], T.uint32)
        SFB_shared[s, j, 0] = (
            (code & T.uint32(0xF))
            | ((code >> 4) & T.uint32(0xF)) << 8
            | ((code >> 8) & T.uint32(0xF)) << 16
            | ((code >> 12) & T.uint32(0xF)) << 24
        ) + base_word

    @T.macro
    def mma_full_k_tile(A_shared, B_shared, C_local, SFA_shared, SFB_shared, s):
        """Accumulate one full block_K tile from stage s into C_local."""
        T.mma_gemm_blockscaled(
            A_shared[s, :, :],
            B_shared[s, :, :],
            C_local,
            SFA_shared[s, :, :],
            SFB_shared[s, :, :],
            transpose_B=True,
            k_start=0,
            sf_a_granularity_k=SF_BLOCK,
            sf_b_granularity_k=SF_BLOCK,
        )

    @T.macro
    def k_step(A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared, B_shared, B_shared_u8,
               SFA_shared, SFB_shared, sf_dest, base_words, a_row, sfa_row,
               loaded, expert, bx, tx, C_local, Narrow, code_base,
               ko, s, phase, nxt_s, do_load, max_ko,
               sm_exc_ptr=None, sm_exc_reg=None):  # fmt: skip
        """Execute one K-loop pipeline step with compile-time stage and phase."""
        # The stage loaded next was last read by iteration ko - 1.
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared, B_shared_u8,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, nxt, nxt_s, Narrow, code_base, max_nxt,
                    sm_exc_ptr, sm_exc_reg,
                )
            else:
                if nxt < k_blocks:
                    load_k_tile(
                        A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared, B_shared_u8,
                        SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                        loaded, expert, bx, tx, nxt, nxt_s, Narrow,
                        code_base, max_nxt, sm_exc_ptr, sm_exc_reg,
                    )
        if max_ko < k_full:
            T.barrier_wait(loaded[s], phase)
        else:
            if ko < k_full:
                T.barrier_wait(loaded[s], phase)
        if do_load:
            if max_nxt < k_blocks:
                T.ptx_wait_group(stages - 1)
            else:
                if nxt < k_blocks:
                    T.ptx_wait_group(stages - 1)
                else:
                    T.ptx_wait_group(k_blocks - 1 - max_ko)
        else:
            T.ptx_wait_group(k_blocks - 1 - max_ko)
        if narrow_codes:
            # Each warp q < slabs issued cp.async into SFC8[s, q*64..q*64+63]
            # and sm_exc_reg[s, q*32..q*32+31], so a warp barrier orders those
            # copies before warp q expands SFB_shared, and one CTA barrier below
            # publishes A_shared, SFA_shared, BT, and all slabs of SFB_shared.
            wid = tx // 32
            lane = tx % 32
            if wid < slabs:
                T.sync_warp()
                T.call_extern(
                    "handle",
                    "tl_decode_1bit_smem_vec",
                    T.address_of(SFC8[s, wid * 64]),
                    T.address_of(SFB_shared[s, wid * slab_N, 0]),
                    base_words,
                    sm_exc_ptr[wid * k_blocks + ko],
                    sm_exc_ptr[wid * k_blocks + ko + 1],
                    T.address_of(sm_exc_reg[s, wid * 32]),
                    T.address_of(Narrow[0]),
                    lane,
                )
            if threads == 32:
                T.sync_warp()
            else:
                T.sync_threads()
        elif warp0_coded_sfb:
            # Only Warp 0 issued cp.async into SFC_shared, so a warp barrier
            # orders those copies before Warp 0 expands SFB_shared, and one CTA
            # barrier below publishes A_shared, SFA_shared, BT, and SFB_shared.
            if tx < 32:
                T.sync_warp()
                for c in T.unroll(sfb_copies):
                    j = c * 32 + tx
                    if block_N % 32 == 0 or j < block_N:
                        expand_wide_sfb(
                            SFC_shared, SFB_shared, base_words[c], s, j
                        )
            if threads == 32:
                T.sync_warp()
            else:
                T.sync_threads()
        elif coded_scales:
            T.sync_threads()
            for c in T.unroll(sfb_copies):
                j = c * threads + tx
                if j < block_N:
                    expand_wide_sfb(
                        SFC_shared, SFB_shared, base_words[c], s, j
                    )
            T.sync_threads()
        else:
            if threads == 32:
                T.sync_warp()
            else:
                T.sync_threads()
        if max_ko < k_full:
            mma_full_k_tile(
                A_shared, B_shared, C_local, SFA_shared, SFB_shared, s
            )
        else:
            if ko < k_full:
                mma_full_k_tile(
                    A_shared, B_shared, C_local, SFA_shared, SFB_shared, s
                )
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    T.mma_gemm_blockscaled(
                        A_shared[s, :, 0:tail],
                        B_shared[s, :, 0:tail],
                        C_local,
                        SFA_shared[s, :, :],
                        SFB_shared[s, :, :],
                        transpose_B=True,
                        k_start=0,
                        sf_a_granularity_k=SF_BLOCK,
                        sf_b_granularity_k=SF_BLOCK,
                    )

    @T.macro
    def body(
        A,
        SFA,
        B,
        BT,
        SFB,
        SFBase,
        Order,
        TileExpert,
        C,
        SFB8=None,
        Narrow=None,
        C_sf=None,
        Weights=None,
        band_idx=0,
        n_block_offset=0,
    ):
        with T.Kernel(band_blocks, tiles, threads=threads) as (bx_local, t):
            bx = (
                bx_local + n_block_offset
                if strip_N is not None
                else (bx_local + band_idx * band_blocks if n_bands > 1 else bx_local)
            )
            if has_kernel_header:
                T.import_source(kernel_header)
            if swizzle_panel > 0:
                T.use_swizzle(panel_size=swizzle_panel)
            if gather:
                if trigger_after_loop:
                    pdl.wait()
                else:
                    pdl.chain()
            if throughput:
                mma_throughput()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K),
                T.float4_e2m1fn if packed_b else T.float4_e2m1_unpacked,
            )
            B_shared_u8 = (
                T.view(B_shared, (stages, block_N, block_K // 2), T.uint8)
                if packed_b and tail > 0
                else None
            )
            C_shared = (
                T.alloc_shared((block_M, slab_N), T.bfloat16) if fuse_swiglu else None
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            # 4-bit-only coded path (slot_map); unused on 1-bit + CSR or uncoded path.
            SFC_shared = (
                T.alloc_shared((stages, block_N), T.uint16)
                if (coded_scales and not narrow_codes)
                else None
            )
            # 1-bit + CSR coded path: 64 bytes/slab nibble codes + per-CTA CSR
            # offsets + SMEM exception prefetch buffer (0 extra registers).
            SFC8 = (
                T.alloc_shared((stages, slabs * 64), T.uint8) if narrow_codes else None
            )
            sm_exc_ptr = (
                T.alloc_shared((exc_ptr_elems,), T.int32) if narrow_codes else None
            )
            sm_exc_reg = (
                T.alloc_shared((stages, slabs * 32), T.uint32) if narrow_codes else None
            )
            base_words = (
                T.alloc_var(T.uint32)
                if narrow_codes
                else (
                    T.alloc_local((sfb_copies,), T.uint32) if coded_scales else None
                )
            )
            code_base = T.alloc_var(T.int32) if narrow_codes else None
            rows_shared = T.alloc_shared((block_M,), T.int32)
            a_row = T.alloc_local((a_copies,), T.int32)
            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            tx = T.get_thread_binding()

            route_reg = T.alloc_var(T.int32)
            raw_te = TileExpert[t]
            if raw_te < 0:
                T.thread_return()
            expert = (raw_te >> 12) if slot_map else raw_te
            exc_expert = (raw_te & 0xFFF) if (slot_map and narrow_codes) else expert
            if not gather:
                if tx < block_M:
                    route_reg = Order[t * block_M + tx]
                    rows_shared[tx] = T.if_then_else(
                        route_reg >= 0, t * block_M + tx, -1
                    )
            else:
                for i in T.Parallel(block_M):
                    route = Order[t * block_M + i]
                    rows_shared[i] = T.if_then_else(
                        route >= 0, route // topk if gather else t * block_M + i, -1
                    )
            if narrow_codes:
                base_words = T.uint32(0)
                wid_init = tx // 32
                lane_init = tx % 32
                if wid_init < slabs:
                    base_words = T.call_extern(
                        "uint32",
                        "tl_load_base4_u32",
                        T.address_of(SFBase[expert, bx * block_N + wid_init * slab_N]),
                        lane_init,
                    )
                code_base = (expert * n_slabs + bx * slabs) * k_blocks
                exc_base = (exc_expert * n_slabs + bx * slabs) * k_blocks
                for c in T.unroll(exc_ptr_iters):
                    idx = c * threads + tx
                    if idx < exc_ptr_elems:
                        sm_exc_ptr[idx] = SFB8[exc_base + idx]
            elif coded_scales:
                if warp0_coded_sfb:
                    if tx < 32:
                        for c in T.unroll(sfb_copies):
                            j = c * 32 + tx
                            if block_N % 32 == 0 or j < block_N:
                                base_words[c] = T.cast(
                                    SFBase[expert, bx * block_N + j], T.uint32
                                ) * T.uint32(0x01010101)
                else:
                    for c in T.unroll(sfb_copies):
                        j = c * threads + tx
                        if j < block_N:
                            base_words[c] = T.cast(
                                SFBase[expert, bx * block_N + j], T.uint32
                            ) * T.uint32(0x01010101)
            # Allocating the stage barriers after the TileExpert early return
            # keeps empty CTAs free of barrier initialization and synchronization,
            # while the barrier-init sync publishes rows_shared and sm_exc_ptr in one barrier.
            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                sf_dest = (
                    SFC_shared if (coded_scales and not narrow_codes) else SFB_shared
                )

                T.clear(C_local)
                if not gather:
                    # Down weights and scale codes depend only on metadata loaded above:
                    # preload every stage's TMA weight tile and stage 0's cp.async scales
                    # before stalling on SwiGLU's PDL signal, keeping stages 1..stages-2
                    # cp.async copies aligned with their own commit_group() after wait.
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            if p == 0:
                                if narrow_codes:
                                    load_weight_tile(
                                        B, BT, SFB, B_shared, B_shared_u8, sf_dest, loaded,
                                        expert, bx, tx, p, p, SFB8, SFC8,
                                        Narrow, code_base, p, sm_exc_ptr, sm_exc_reg,
                                    )
                                else:
                                    load_weight_tile(
                                        B, BT, SFB, B_shared, B_shared_u8, sf_dest, loaded,
                                        expert, bx, tx, p, p, SFB, SFB_shared,
                                        max_ko=p,
                                    )
                            elif p < k_full:
                                tma_weight_tile(
                                    B, B_shared, loaded, expert, bx, tx, p, p
                                )
                    if trigger_after_loop:
                        pdl.wait()
                    else:
                        pdl.chain()
                    for c in T.unroll(a_copies):
                        a_row[c] = rows_shared[
                            T.min((c * threads + tx) // row_segments, block_M - 1)
                        ]
                    for c in T.unroll(sfa_copies):
                        sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            if p > 0:
                                if narrow_codes:
                                    load_weight_cp_async(
                                        BT, SFB, B_shared, B_shared_u8, sf_dest, expert, bx,
                                        tx, p, p, SFB8, SFC8, Narrow,
                                        code_base, p, sm_exc_ptr, sm_exc_reg,
                                    )
                                else:
                                    load_weight_cp_async(
                                        BT, SFB, B_shared, B_shared_u8, sf_dest, expert, bx,
                                        tx, p, p, SFB, SFB_shared, max_ko=p,
                                    )
                            load_act_tile(
                                A, SFA, A_shared, SFA_shared, a_row, sfa_row,
                                loaded, tx, p, p, p,
                            )
                else:
                    for c in T.unroll(a_copies):
                        a_row[c] = rows_shared[
                            T.min((c * threads + tx) // row_segments, block_M - 1)
                        ]
                    for c in T.unroll(sfa_copies):
                        sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            load_k_tile(
                                A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared, B_shared_u8,
                                SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                                loaded, expert, bx, tx, p, p, Narrow,
                                code_base, p, sm_exc_ptr, sm_exc_reg,
                            )

                # Unroll by 2 * stages so stage indices and barrier parity phases
                # fold at compile time in both the serial body and tail.
                period = 2 * stages
                full_groups = k_blocks // period
                rem = k_blocks % period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            max_ko = (full_groups - 1) * period + ko_inner
                            k_step(
                                A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared,
                                A_shared, B_shared, B_shared_u8, SFA_shared, SFB_shared,
                                sf_dest, base_words, a_row, sfa_row, loaded,
                                expert, bx, tx, C_local, Narrow, code_base,
                                ko, ko_inner % stages, ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                                sm_exc_ptr, sm_exc_reg,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared,
                        B_shared, B_shared_u8, SFA_shared, SFB_shared, sf_dest, base_words,
                        a_row, sfa_row, loaded, expert, bx, tx, C_local,
                        Narrow, code_base, ko, ko % stages,
                        (ko // stages) % 2, (ko + stages - 1) % stages,
                        ko + stages - 1 < k_blocks, ko,
                        sm_exc_ptr, sm_exc_reg,
                    )
                if trigger_after_loop:
                    pdl.trigger()
                if fuse_swiglu:
                    row_step = threads // 64
                    has_limit = "true" if swiglu_limit is not None else "false"
                    limit_arg = T.float32(
                        swiglu_limit if swiglu_limit is not None else 0.0
                    )
                    for q in T.unroll(slabs):
                        T.sync_threads()
                        for i, j in T.Parallel(block_M, block_N):
                            if (
                                (rows_shared[i] >= 0)
                                & (j >= q * slab_N)
                                & (j < (q + 1) * slab_N)
                            ):
                                C_shared[i, j - q * slab_N] = T.cast(
                                    C_local[i, j], T.bfloat16
                                )
                        T.sync_threads()
                        T.call_extern(
                            "handle",
                            f"__tl_fused_swiglu_epilogue<{block_M}, {row_step}, {has_limit}>",
                            T.address_of(C_shared[0, 0]),
                            T.address_of(rows_shared[0]),
                            T.address_of(Weights[0]),
                            T.address_of(C[0, 0]),
                            T.address_of(C_sf[0, 0]),
                            t,
                            bx * slabs + q,
                            inter,
                            hsf_width,
                            limit_arg,
                        )
                else:
                    # Only real rows are stored; padding rows of the layout stay untouched.
                    for i, j in T.Parallel(block_M, block_N):
                        if rows_shared[i] >= 0:
                            dest = (
                                Order[t * block_M + i]
                                if route_output
                                else t * block_M + i
                            )
                            C[dest, bx_local * block_N + j] = C_local[i, j]


    output_rows = T.dynamic("output_rows") if route_output else tiles * block_M
    sfb_spec = (
        T.Tensor((total_k_tiles, slab_N // 2), T.uint8)
        if narrow_codes
        else T.Tensor((num_experts * n_slabs * k_blocks, slab_N), T.uint16)
        if coded_scales
        else T.Tensor((num_experts, N, sf_words), T.uint32)
    )
    base_spec = T.Tensor((num_experts, N), T.uint8)
    # 1-bit + CSR path: SFB8 slot holds ExcPtr (int32), Narrow slot holds ExcData (uint32).
    exc_ptr_len = (
        T.dynamic("exc_ptr_len") if (narrow_codes and slot_map) else (total_k_tiles + 1)
    )
    sfb8_spec = T.Tensor((exc_ptr_len,), T.int32)
    narrow_spec = T.Tensor((num_exc,), T.uint32) if narrow_codes else None

    if fuse_swiglu:
        if tail:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB: sfb_spec,
                SFB8: sfb8_spec,
                Narrow: narrow_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                Weights: T.Tensor((tiles * block_M,), T.float32),
                C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
                C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    SFB8,
                    Narrow,
                    C_sf,
                    Weights,
                )

            return moe_grouped_fp8_fp4_gemm

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            Weights: T.Tensor((tiles * block_M,), T.float32),
            C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
            C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB,
                SFBase,
                Order,
                TileExpert,
                C,
                SFB8,
                Narrow,
                C_sf,
                Weights,
            )

        return moe_grouped_fp8_fp4_gemm

    if n_bands > 1:
        if tail:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB: sfb_spec,
                SFB8: sfb8_spec,
                Narrow: narrow_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, band_N), out_dtype),
                band_idx: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    SFB8,
                    Narrow,
                    band_idx=band_idx,
                )

            return moe_grouped_fp8_fp4_gemm

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, band_N), out_dtype),
            band_idx: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB,
                SFBase,
                Order,
                TileExpert,
                C,
                SFB8,
                Narrow,
                band_idx=band_idx,
            )

        return moe_grouped_fp8_fp4_gemm

    if strip_N is not None:
        if tail and coded_scales and narrow_codes:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB: sfb_spec,
                SFB8: sfb8_spec,
                Narrow: narrow_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, out_N), out_dtype),
                n_block_offset: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    SFB8,
                    Narrow,
                    n_block_offset=n_block_offset,
                )

            return moe_grouped_fp8_fp4_gemm

        if tail and coded_scales:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB: sfb_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, out_N), out_dtype),
                n_block_offset: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    n_block_offset=n_block_offset,
                )

            return moe_grouped_fp8_fp4_gemm

        if coded_scales and narrow_codes:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                SFB: sfb_spec,
                SFB8: sfb8_spec,
                Narrow: narrow_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, out_N), out_dtype),
                n_block_offset: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    None,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    SFB8,
                    Narrow,
                    n_block_offset=n_block_offset,
                )

            return moe_grouped_fp8_fp4_gemm

        if coded_scales:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                SFB: sfb_spec,
                SFBase: base_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, out_N), out_dtype),
                n_block_offset: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    None,
                    SFB,
                    SFBase,
                    Order,
                    TileExpert,
                    C,
                    n_block_offset=n_block_offset,
                )

            return moe_grouped_fp8_fp4_gemm

        if tail:

            @T.prim_func
            def moe_grouped_fp8_fp4_gemm(
                A: T.Tensor((a_rows, K), T.float8_e4m3fn),
                SFA: T.Tensor((a_rows, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB: sfb_spec,
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                C: T.Tensor((output_rows, out_N), out_dtype),
                n_block_offset: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB,
                    None,
                    Order,
                    TileExpert,
                    C,
                    n_block_offset=n_block_offset,
                )

            return moe_grouped_fp8_fp4_gemm

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, out_N), out_dtype),
            n_block_offset: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB,
                None,
                Order,
                TileExpert,
                C,
                n_block_offset=n_block_offset,
            )

        return moe_grouped_fp8_fp4_gemm

    if tail and coded_scales and narrow_codes:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow)

        return moe_grouped_fp8_fp4_gemm

    if tail and coded_scales:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C)

        return moe_grouped_fp8_fp4_gemm

    if coded_scales and narrow_codes:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, N), out_dtype),
        ):
            body(A, SFA, B, None, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow)

        return moe_grouped_fp8_fp4_gemm

    if coded_scales:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, N), out_dtype),
        ):
            body(A, SFA, B, None, SFB, SFBase, Order, TileExpert, C)

        return moe_grouped_fp8_fp4_gemm

    if tail:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((output_rows, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, None, Order, TileExpert, C)

        return moe_grouped_fp8_fp4_gemm

    @T.prim_func
    def moe_grouped_fp8_fp4_gemm(
        A: T.Tensor((a_rows, K), T.float8_e4m3fn),
        SFA: T.Tensor((a_rows, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB: sfb_spec,
        Order: T.Tensor((tiles * block_M,), T.int32),
        TileExpert: T.Tensor((tiles,), T.int32),
        C: T.Tensor((output_rows, N), out_dtype),
    ):
        body(A, SFA, B, None, SFB, None, Order, TileExpert, C)

    return moe_grouped_fp8_fp4_gemm


_W2_L2_TICKET_HEADER = r"""
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t tl_w2_atomic_inc_u32(uint32_t* p) {
  return atomicAdd(p, 1u);
}

__device__ __forceinline__ uint32_t tl_w2_ld_acq_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tl_w2_st_rel_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void tl_w2_cp_async_ef16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol));
}

__device__ __forceinline__ void tl_w2_cp_async_ef16_z(
    void* smem_ptr, const void* gmem_ptr, int src_size) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size), "l"(pol));
}

__device__ __forceinline__ float4 tl_w2_ldg_cg_f4_nh(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tl_w2_stg_cg_f4_nh(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 tl_w2_ldg_cg_f4_hint(const float4* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(pol) : "memory");
  return v;
}

__device__ __forceinline__ void tl_w2_stg_cg_f4_hint(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}

__device__ __forceinline__ uint32_t tl_w2_pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float tl_w2_bf16_lo(uint32_t u) {
  uint16_t h = static_cast<uint16_t>(u & 0xFFFFu);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}

__device__ __forceinline__ float tl_w2_bf16_hi(uint32_t u) {
  uint16_t h = static_cast<uint16_t>(u >> 16);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}

template <int ROWS_CHUNK, int STRIDE, int NUM_WARPS, int TOPK, int PERSIST_L2>
__device__ __forceinline__ void tl_w2_l2_ticket_combine_direct(
    const void* __restrict__ c_smem_bf16,
    const int* __restrict__ sm_tok,
    const uint8_t* __restrict__ sm_slot,
    float* __restrict__ band_fp32,
    uint32_t* __restrict__ tickets,
    const void* __restrict__ shared_bf16,
    void* __restrict__ send_buf_bf16,
    void* __restrict__ recv_self_bf16,
    int sm_row_base,
    int sub_band,
    int global_col,
    int hidden_dim,
    int band_width,
    uint32_t tk_base,
    int is_last_sub,
    int has_shared,
    int self_rank,
    int world_size,
    int local_rows,
    int ab_split_q,
    int tx) {
  constexpr int R_PER_WARP = ROWS_CHUNK / NUM_WARPS;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const uint16_t* sm = reinterpret_cast<const uint16_t*>(c_smem_bf16);
  const uint16_t* sh = reinterpret_cast<const uint16_t*>(shared_bf16);
  uint16_t* send_b = reinterpret_cast<uint16_t*>(send_buf_bf16);
  uint16_t* recv_s = reinterpret_cast<uint16_t*>(recv_self_bf16);
  const int qa = (ab_split_q == 1) ? (local_rows >> 1) : ab_split_q;
  const int qb = local_rows - qa;
  const int ma = world_size * qa;
  const bool qa_pow2 = (qa > 0) && ((qa & (qa - 1)) == 0);
  const int qa_shift = qa_pow2 ? (__ffs(qa) - 1) : 0;
  const int qa_mask = qa - 1;
  const bool qb_pow2 = (qb > 0) && ((qb & (qb - 1)) == 0);
  const int qb_shift = qb_pow2 ? (__ffs(qb) - 1) : 0;
  const int qb_mask = qb - 1;
  const bool lr_pow2 = (local_rows > 0) && ((local_rows & (local_rows - 1)) == 0);
  const int lr_shift = lr_pow2 ? (__ffs(local_rows) - 1) : 0;
  const int lr_mask = local_rows - 1;

  uint64_t pol_ef = 0, pol_el = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  if constexpr (!PERSIST_L2) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));
  }

  uint32_t rem_mask = 0u;
  int my_tok = -1;
  uint32_t my_slot = 0u;
  bool my_is_last = false;
  uint32_t* my_tptr = nullptr;

  #pragma unroll
  for (int rs = 0; rs < R_PER_WARP; ++rs) {
    const int lr = warp + rs * NUM_WARPS;
    if (sm_tok[sm_row_base + lr] >= 0) rem_mask |= (1u << rs);
  }
  if (lane < R_PER_WARP && ((rem_mask >> lane) & 1u)) {
    const int lr = warp + lane * NUM_WARPS;
    my_tok = sm_tok[sm_row_base + lr];
    my_slot = static_cast<uint32_t>(sm_slot[sm_row_base + lr]);
    my_is_last = (my_slot == static_cast<uint32_t>(TOPK - 1));
    my_tptr = tickets + my_tok;
  }

  int empty = 0;
  while (rem_mask != 0u) {
    bool lane_ready = false;
    if (lane < R_PER_WARP && ((rem_mask >> lane) & 1u)) {
      const uint32_t expected = tk_base + my_slot;
      lane_ready = (expected == 0u) ? true : (tl_w2_ld_acq_u32(my_tptr) == expected);
    }
    const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & ((1u << R_PER_WARP) - 1u);
    if (ready_mask == 0u) {
      ++empty;
      if (empty > 8) __nanosleep(64u);
      else if (empty > 2) __nanosleep(32u);
      continue;
    }
    empty = 0;
    // Only lanes 0..R_PER_WARP-1 executed ld.acquire.gpu above; under PTX 8.x
    // memory consistency, __ballot_sync is CTA-scope and does not propagate
    // GPU-scope acquire semantics to lanes 4..31 before their band_fp32 reads.
    const bool need_acq = __any_sync(
        0xFFFFFFFFu,
        lane < R_PER_WARP && ((ready_mask >> lane) & 1u) && (tk_base + my_slot != 0u));
    if (need_acq) {
      asm volatile("fence.acquire.gpu;" ::: "memory");
    }
    rem_mask &= ~ready_mask;
    uint32_t rel_mask = 0u;

    float4 acc0[R_PER_WARP], acc1[R_PER_WARP];
    uint2 shv0[R_PER_WARP], shv1[R_PER_WARP];
    int toks[R_PER_WARP];
    uint32_t slots[R_PER_WARP];

    #pragma unroll
    for (int rs = 0; rs < R_PER_WARP; ++rs) {
      if ((ready_mask & (1u << rs)) == 0u) continue;
      const int tok = __shfl_sync(0xFFFFFFFFu, my_tok, rs);
      const uint32_t slot = __shfl_sync(0xFFFFFFFFu, my_slot, rs);
      toks[rs] = tok;
      slots[rs] = slot;
      const bool is_last = (slot == static_cast<uint32_t>(TOPK - 1));
      if (slot != 0u) {
        float4* acc_f4 = reinterpret_cast<float4*>(band_fp32 + static_cast<size_t>(tok) * 256);
        if constexpr (PERSIST_L2) {
          acc0[rs] = tl_w2_ldg_cg_f4_nh(acc_f4 + lane);
          acc1[rs] = tl_w2_ldg_cg_f4_nh(acc_f4 + lane + 32);
        } else {
          const uint64_t rpol = is_last ? pol_ef : pol_el;
          acc0[rs] = tl_w2_ldg_cg_f4_hint(acc_f4 + lane, rpol);
          acc1[rs] = tl_w2_ldg_cg_f4_hint(acc_f4 + lane + 32, rpol);
        }
      }
      if (is_last && has_shared) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(shv0[rs].x), "=r"(shv0[rs].y)
                     : "l"(sh + static_cast<size_t>(tok) * hidden_dim + global_col + 4 * lane), "l"(pol_ef));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(shv1[rs].x), "=r"(shv1[rs].y)
                     : "l"(sh + static_cast<size_t>(tok) * hidden_dim + global_col + 128 + 4 * lane), "l"(pol_ef));
      }
    }

    #pragma unroll
    for (int rs = 0; rs < R_PER_WARP; ++rs) {
      if ((ready_mask & (1u << rs)) == 0u) continue;
      const int lr = warp + rs * NUM_WARPS;
      const int tok = toks[rs];
      const uint32_t slot = slots[rs];
      const bool is_last = (slot == static_cast<uint32_t>(TOPK - 1));
      float4* acc_f4 = reinterpret_cast<float4*>(band_fp32 + static_cast<size_t>(tok) * 256);

      const uint2 bv0 = *reinterpret_cast<const uint2*>(sm + lr * STRIDE + 4 * lane);
      const uint2 bv1 = *reinterpret_cast<const uint2*>(sm + lr * STRIDE + 128 + 4 * lane);
      float4 v0 = make_float4(tl_w2_bf16_lo(bv0.x), tl_w2_bf16_hi(bv0.x), tl_w2_bf16_lo(bv0.y), tl_w2_bf16_hi(bv0.y));
      float4 v1 = make_float4(tl_w2_bf16_lo(bv1.x), tl_w2_bf16_hi(bv1.x), tl_w2_bf16_lo(bv1.y), tl_w2_bf16_hi(bv1.y));

      float4 a0, a1;
      if (slot == 0u) {
        a0 = v0; a1 = v1;
      } else {
        a0.x = __fadd_rn(acc0[rs].x, v0.x); a0.y = __fadd_rn(acc0[rs].y, v0.y);
        a0.z = __fadd_rn(acc0[rs].z, v0.z); a0.w = __fadd_rn(acc0[rs].w, v0.w);
        a1.x = __fadd_rn(acc1[rs].x, v1.x); a1.y = __fadd_rn(acc1[rs].y, v1.y);
        a1.z = __fadd_rn(acc1[rs].z, v1.z); a1.w = __fadd_rn(acc1[rs].w, v1.w);
      }

      if (!is_last) {
        if constexpr (PERSIST_L2) {
          tl_w2_stg_cg_f4_nh(acc_f4 + lane, a0);
          tl_w2_stg_cg_f4_nh(acc_f4 + lane + 32, a1);
        } else {
          tl_w2_stg_cg_f4_hint(acc_f4 + lane, a0, pol_el);
          tl_w2_stg_cg_f4_hint(acc_f4 + lane + 32, a1, pol_el);
        }
        rel_mask |= (1u << rs);
      } else {
        if (has_shared) {
          a0.x = __fadd_rn(a0.x, tl_w2_bf16_lo(shv0[rs].x)); a0.y = __fadd_rn(a0.y, tl_w2_bf16_hi(shv0[rs].x));
          a0.z = __fadd_rn(a0.z, tl_w2_bf16_lo(shv0[rs].y)); a0.w = __fadd_rn(a0.w, tl_w2_bf16_hi(shv0[rs].y));
          a1.x = __fadd_rn(a1.x, tl_w2_bf16_lo(shv1[rs].x)); a1.y = __fadd_rn(a1.y, tl_w2_bf16_hi(shv1[rs].x));
          a1.z = __fadd_rn(a1.z, tl_w2_bf16_lo(shv1[rs].y)); a1.w = __fadd_rn(a1.w, tl_w2_bf16_hi(shv1[rs].y));
        }
        const uint2 out0 = make_uint2(tl_w2_pack_bf16x2(a0.x, a0.y), tl_w2_pack_bf16x2(a0.z, a0.w));
        const uint2 out1 = make_uint2(tl_w2_pack_bf16x2(a1.x, a1.y), tl_w2_pack_bf16x2(a1.z, a1.w));
        int owner, lrow;
        if (qa > 0) {
          if (tok < ma) {
            if (qa_pow2) { owner = tok >> qa_shift; lrow = tok & qa_mask; }
            else { owner = tok / qa; lrow = tok % qa; }
          } else {
            const int adj = tok - ma;
            if (qb_pow2) { owner = adj >> qb_shift; lrow = qa + (adj & qb_mask); }
            else { owner = adj / qb; lrow = qa + (adj % qb); }
          }
        } else {
          if (lr_pow2) { owner = tok >> lr_shift; lrow = tok & lr_mask; }
          else { owner = tok / local_rows; lrow = tok % local_rows; }
        }
        uint16_t* dst_row = (owner == self_rank)
            ? (recv_s + static_cast<size_t>(lrow) * band_width)
            : (send_b + (static_cast<size_t>(owner) * local_rows + lrow) * band_width);
        const int dst_col = sub_band * 256;
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(dst_row + dst_col + 4 * lane), "r"(out0.x), "r"(out0.y), "l"(pol_ef) : "memory");
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(dst_row + dst_col + 128 + 4 * lane), "r"(out1.x), "r"(out1.y), "l"(pol_ef) : "memory");
        __syncwarp();
        if (lane < 8) asm volatile("discard.global.L2 [%0], 128;" :: "l"(acc_f4 + lane * 8) : "memory");
        if (is_last_sub) {
          if (lane == 0) tl_w2_st_rel_u32(tickets + tok, 0u);
        } else {
          rel_mask |= (1u << rs);
        }
      }
    }
    if (rel_mask != 0u) {
      asm volatile("fence.release.gpu;" ::: "memory");
      __syncwarp();
      if (lane < R_PER_WARP && ((rel_mask >> lane) & 1u)) {
        const uint32_t next_tk = my_is_last ? (tk_base + static_cast<uint32_t>(TOPK)) : (tk_base + my_slot + 1u);
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(my_tptr), "r"(next_tk) : "memory");
      }
    }
  }
}
"""


def _ws_gate_up_block_n(two_inter: int) -> int:
    """Largest warp-specialized W1/W3 ``block_N`` in ``{384, 256, 128}`` dividing
    ``2 * intermediate`` (384 for TP4/TP3, 256 for TP8 trimmed I=128, 128 for TP8
    I=320), or 0 when none divides."""
    for bn in (384, 256, 128):
        if two_inter % bn == 0:
            return bn
    return 0


_WS_GATE_UP_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _build_moe_ws_gate_up_fused_96(
    N: int,
    K: int,
    topk: int = 6,
    block_M: int = 96,
    block_N: int = 384,
    num_stages: int = 2,
    swizzle_panel: int = 16,
    swiglu_limit: float | None = None,
    slot_map: bool = False,
    dyn_b_evict: bool = False,
    half_tile_fastpath: bool = False,
):
    """Warp-specialized 384-thread (256 consumer + 128 producer) packed-FP4
    SMEM W1/W3 GEMM for ``block_M`` in ``{32, 48, 64, 96}`` and ``block_N`` in
    ``{128, 256, 384}`` with lossless 1-bit + CSR scale decode and all-384-thread
    fused SwiGLU MXFP8 epilogue (0 register spills, 0-ULP bit-exact with
    ``_grouped_fp8_fp4_gemm``).

    When ``dyn_b_evict=True``, TMA weight loads omit ``evict_first`` whenever
    ``a_rows * K > 24 MiB`` (activations exceed L2) and
    ``TileExpert[t + 1] == raw_te`` so consecutive tiles of a multi-tile expert
    reuse the weight slab from L2 while smaller batches and final expert tiles
    still evict weights first to preserve activation residency. When
    ``half_tile_fastpath=True``, tiles whose upper half is empty
    (``rows_shared[block_M // 2] < 0``) skip upper-half activation copies, MMA,
    and epilogue work."""
    block_K, slab_N = FP4_TMA_K, 128
    assert (
        block_M in (32, 48, 64, 96)
        and block_N in (128, 256, 384)
        and K % block_K == 0
        and N % block_N == 0
    )
    slabs = block_N // slab_N
    n_slabs = N // slab_N
    n_blocks = N // block_N
    k_blocks = K // block_K
    sf_words = scale_words(K)
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    has_limit = "true" if swiglu_limit is not None else "false"
    stages = num_stages
    assert stages >= 2
    a_copies = (block_M * (block_K // 16)) // 128  # 16-byte A segments per producer thread
    half_M = block_M // 2
    half_copies = (half_M * (block_K // 16)) // 128
    # Every 384-thread WS kernel executes explicit warpgroup setmaxnreg on
    # SM120/SM121 within the 384*168 = 64,512 CTA register pool. Without
    # setmaxnreg, SM120/SM121 exhibits non-deterministic stale-accum drops on
    # consumer warps 4..7 under cold-L2 tile scheduling. Tiles whose FP32
    # accumulator exceeds 168 regs/consumer (96x384: 144 accum regs) shift
    # budget to 40/232 (128*40 + 256*232 = 64,512 <= 64,512) with
    # TL_PTXAS_REGISTER_USAGE_LEVEL=3; smaller tiles use 160/168 at default
    # register level for 0 stack frame and 0 spills.
    if (block_M * block_N) > (256 * 112):
        prod_regs, cons_regs = 40, 232
    else:
        prod_regs, cons_regs = 160, 168
    c_rows = 48 if block_M == 96 else (32 if block_M == 64 else block_M)
    c_chunks = block_M // c_rows
    assert not half_tile_fastpath or (c_rows == half_M and c_chunks == 2)
    row_step = 6  # all 384 threads (12 warps) run fused SwiGLU epilogue
    a_rows, tiles, num_experts, num_exc = T.dynamic(
        "a_rows, tiles, num_experts, num_exc"
    )
    b_shape = (num_experts * n_slabs * k_blocks, slab_N, block_K)
    total_k_tiles = num_experts * n_slabs * k_blocks
    exc_ptr_len = T.dynamic("exc_ptr_len") if slot_map else (total_k_tiles + 1)

    @T.prim_func
    def ws_gate_up_96(
        A: T.Tensor((a_rows, K), T.float8_e4m3fn),
        SFA: T.Tensor((a_rows, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
        ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
        ExcData: T.Tensor((num_exc,), T.uint32),
        SFBase: T.Tensor((num_experts, N), T.uint8),
        Order: T.Tensor((tiles * block_M,), T.int32),
        TileExpert: T.Tensor((tiles,), T.int32),
        Weights: T.Tensor((tiles * block_M,), T.float32),
        C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
        C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
    ):
        with T.Kernel(n_blocks, tiles, threads=384) as (bx, t):
            T.import_source(
                _FUSED_SWIGLU_EPILOGUE_HEADER + "\n" + _ONEBIT_SCALE_DECODE_HEADER
            )
            if swizzle_panel > 0:
                T.use_swizzle(panel_size=swizzle_panel)
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1fn)
            C_shared = T.alloc_shared((c_rows, slab_N + 8), T.bfloat16)
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            rows_shared = T.alloc_shared((block_M,), T.int32)
            w_shared = T.alloc_shared((block_M,), T.float32)
            tx = T.get_thread_binding()

            raw_te = TileExpert[t]
            if raw_te < 0:
                T.thread_return()
            expert = (raw_te >> 12) if slot_map else raw_te
            exc_expert = (raw_te & 0xFFF) if slot_map else raw_te

            has_next_same_exp = T.alloc_var(T.int32)
            has_next_same_exp = 0
            if dyn_b_evict:
                if (a_rows > (56 * 1024 * 1024) // K) & ((t + 1) < tiles):
                    if TileExpert[t + 1] == raw_te:
                        has_next_same_exp = 1

            if tx < block_M:
                route = Order[t * block_M + tx]
                rows_shared[tx] = T.if_then_else(route >= 0, route // topk, -1)
                w_shared[tx] = Weights[t * block_M + tx]
            T.sync_threads()

            if half_tile_fastpath:
                is_half = T.alloc_var(T.int32)
                is_half = 0
                if rows_shared[half_M] < 0:
                    is_half = 1

            with T.sblock("ws_gemm"):
                full = T.alloc_barrier([128] * stages)
                empty = T.alloc_barrier([256] * stages)
                epi_bar = T.alloc_barrier([256, 384])
                limit_val = float(swiglu_limit) if swiglu_limit is not None else 0.0

                if tx >= 256:
                    T.set_max_nreg(prod_regs, 0)
                    ptx = tx - 256
                    pwid = ptx // 32
                    plane = ptx % 32
                    a_row = T.alloc_local((a_copies,), T.int32)
                    sfa_r = T.alloc_var(T.int32)
                    for c in T.unroll(a_copies):
                        seg = c * 128 + ptx
                        a_row[c] = rows_shared[seg // 8]
                    sfa_r = rows_shared[T.min(ptx, block_M - 1)]

                    # Producer warps 1..slabs decode slabs 0..slabs-1 in parallel;
                    # warp 0 stays dedicated to TMA weight copies.
                    base4 = T.alloc_var(T.uint32)
                    slab_tile_base = T.alloc_var(T.int32)
                    base4 = T.uint32(0)
                    slab_tile_base = 0
                    if slot_map:
                        exc_tile_base = T.alloc_var(T.int32)
                        exc_tile_base = 0
                    if (pwid >= 1) & (pwid <= slabs):
                        q_own = pwid - 1
                        base4 = T.call_extern(
                            "uint32",
                            "tl_load_base4_u32",
                            T.address_of(
                                SFBase[expert, bx * block_N + q_own * slab_N]
                            ),
                            plane,
                        )
                        slab_tile_base = (
                            expert * n_slabs + bx * slabs + q_own
                        ) * k_blocks
                        if slot_map:
                            exc_tile_base = (
                                exc_expert * n_slabs + bx * slabs + q_own
                            ) * k_blocks

                    for ko in T.serial(k_blocks):
                        s = ko % stages
                        ep = ((ko // stages) & 1) ^ 1
                        if ko >= stages:
                            T.barrier_wait(empty[s], ep)
                        if ptx < 32:
                            if dyn_b_evict and (has_next_same_exp != 0):
                                for q in T.unroll(slabs):
                                    tile_b = (
                                        expert * n_slabs + bx * slabs + q
                                    ) * k_blocks + ko
                                    T.tma_copy(
                                        B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                        B_shared[
                                            s : s + 1,
                                            q * slab_N : (q + 1) * slab_N,
                                            0:block_K,
                                        ],
                                        barrier=full[s],
                                    )
                            else:
                                for q in T.unroll(slabs):
                                    tile_b = (
                                        expert * n_slabs + bx * slabs + q
                                    ) * k_blocks + ko
                                    T.tma_copy(
                                        B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                        B_shared[
                                            s : s + 1,
                                            q * slab_N : (q + 1) * slab_N,
                                            0:block_K,
                                        ],
                                        barrier=full[s],
                                        eviction_policy="evict_first",
                                    )
                        if half_tile_fastpath and (is_half != 0):
                            for c in T.unroll(half_copies):
                                seg = c * 128 + ptx
                                row_a = seg // 8
                                col_a = (seg % 8) * 16
                                src_r = a_row[c]
                                T.ptx_cp_async(
                                    T.access_ptr(A_shared[s, row_a, col_a], "w", 16),
                                    T.access_ptr(
                                        A[T.max(src_r, 0), ko * block_K + col_a],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    T.if_then_else(src_r >= 0, 16, 0),
                                )
                        else:
                            for c in T.unroll(a_copies):
                                seg = c * 128 + ptx
                                row_a = seg // 8
                                col_a = (seg % 8) * 16
                                src_r = a_row[c]
                                T.ptx_cp_async(
                                    T.access_ptr(A_shared[s, row_a, col_a], "w", 16),
                                    T.access_ptr(
                                        A[T.max(src_r, 0), ko * block_K + col_a],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    T.if_then_else(src_r >= 0, 16, 0),
                                )
                        T.ptx_commit_group()
                        if ptx < block_M:
                            SFA_shared[s, ptx, 0] = T.if_then_else(
                                sfa_r >= 0, SFA[T.max(sfa_r, 0), ko], T.uint32(0)
                            )
                        if (pwid >= 1) & (pwid <= slabs):
                            q_own = pwid - 1
                            T.call_extern(
                                "handle",
                                "tl_decode_1bit_ws_lean",
                                T.address_of(SFB1[slab_tile_base + ko, 0]),
                                T.address_of(SFB_shared[s, q_own * slab_N, 0]),
                                base4,
                                T.address_of(ExcPtr[(exc_tile_base if slot_map else slab_tile_base) + ko]),
                                T.address_of(ExcData[0]),
                                plane,
                            )
                        T.ptx_wait_group(0)
                        T.barrier_arrive(full[s])
                    # Producer warps join epilogue (all 384 threads / 12 warps) via mbarrier
                    # (legal across warp-specialized branches; avoids divergent bar.sync 0).
                    if half_tile_fastpath and (is_half != 0):
                        for q in T.unroll(slabs):
                            T.barrier_wait(epi_bar[0], q & 1)
                            T.call_extern(
                                "handle",
                                f"__tl_fused_swiglu_epilogue_smem_w<{c_rows}, {row_step}, {has_limit}, {slab_N + 8}>",
                                T.address_of(C_shared[0, 0]),
                                T.address_of(rows_shared[0]),
                                T.address_of(w_shared[0]),
                                T.address_of(C[0, 0]),
                                T.address_of(C_sf[0, 0]),
                                t * c_chunks,
                                bx * slabs + q,
                                inter,
                                hsf_width,
                                T.float32(limit_val),
                            )
                            if q + 1 < slabs:
                                T.barrier_arrive(epi_bar[1])
                    else:
                        epi_total = slabs * c_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(c_chunks):
                                ep_idx = q * c_chunks + ch
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                T.call_extern(
                                    "handle",
                                    f"__tl_fused_swiglu_epilogue_smem_w<{c_rows}, {row_step}, {has_limit}, {slab_N + 8}>",
                                    T.address_of(C_shared[0, 0]),
                                    T.address_of(rows_shared[ch * c_rows]),
                                    T.address_of(w_shared[ch * c_rows]),
                                    T.address_of(C[0, 0]),
                                    T.address_of(C_sf[0, 0]),
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                    inter,
                                    hsf_width,
                                    T.float32(limit_val),
                                )
                                if ep_idx + 1 < epi_total:
                                    T.barrier_arrive(epi_bar[1])
                else:
                    T.set_max_nreg(cons_regs, 1)
                    if half_tile_fastpath and (is_half != 0):
                        C_half = T.alloc_fragment((half_M, block_N), T.float32)
                        T.clear(C_half)
                        for ko in T.serial(k_blocks):
                            s = ko % stages
                            fp = (ko // stages) & 1
                            T.barrier_wait(full[s], fp)
                            T.mma_gemm_blockscaled(
                                A_shared[s, 0:half_M, :],
                                B_shared[s, :, :],
                                C_half,
                                SFA_shared[s, 0:half_M, :],
                                SFB_shared[s, :, :],
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            T.barrier_arrive(empty[s])
                        for q in T.unroll(slabs):
                            if q > 0:
                                T.barrier_wait(epi_bar[1], (q - 1) & 1)
                            for i, j in T.Parallel(half_M, block_N):
                                if (
                                    (rows_shared[i] >= 0)
                                    & (j >= q * slab_N)
                                    & (j < (q + 1) * slab_N)
                                ):
                                    C_shared[i, j - q * slab_N] = T.cast(
                                        C_half[i, j], T.bfloat16
                                    )
                            T.barrier_arrive(epi_bar[0])
                            T.barrier_wait(epi_bar[0], q & 1)
                            T.call_extern(
                                "handle",
                                f"__tl_fused_swiglu_epilogue_smem_w<{c_rows}, {row_step}, {has_limit}, {slab_N + 8}>",
                                T.address_of(C_shared[0, 0]),
                                T.address_of(rows_shared[0]),
                                T.address_of(w_shared[0]),
                                T.address_of(C[0, 0]),
                                T.address_of(C_sf[0, 0]),
                                t * c_chunks,
                                bx * slabs + q,
                                inter,
                                hsf_width,
                                T.float32(limit_val),
                            )
                            if q + 1 < slabs:
                                T.barrier_arrive(epi_bar[1])
                    else:
                        C_local = T.alloc_fragment((block_M, block_N), T.float32)
                        T.clear(C_local)
                        for ko in T.serial(k_blocks):
                            s = ko % stages
                            fp = (ko // stages) & 1
                            T.barrier_wait(full[s], fp)
                            T.mma_gemm_blockscaled(
                                A_shared[s, :, :],
                                B_shared[s, :, :],
                                C_local,
                                SFA_shared[s, :, :],
                                SFB_shared[s, :, :],
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            T.barrier_arrive(empty[s])
                        epi_total = slabs * c_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(c_chunks):
                                ep_idx = q * c_chunks + ch
                                if ep_idx > 0:
                                    T.barrier_wait(epi_bar[1], (ep_idx - 1) & 1)
                                for i, j in T.Parallel(block_M, block_N):
                                    if (
                                        (i >= ch * c_rows)
                                        & (i < (ch + 1) * c_rows)
                                        & (rows_shared[i] >= 0)
                                        & (j >= q * slab_N)
                                        & (j < (q + 1) * slab_N)
                                    ):
                                        C_shared[
                                            i - ch * c_rows, j - q * slab_N
                                        ] = T.cast(C_local[i, j], T.bfloat16)
                                T.barrier_arrive(epi_bar[0])
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                T.call_extern(
                                    "handle",
                                    f"__tl_fused_swiglu_epilogue_smem_w<{c_rows}, {row_step}, {has_limit}, {slab_N + 8}>",
                                    T.address_of(C_shared[0, 0]),
                                    T.address_of(rows_shared[ch * c_rows]),
                                    T.address_of(w_shared[ch * c_rows]),
                                    T.address_of(C[0, 0]),
                                    T.address_of(C_sf[0, 0]),
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                    inter,
                                    hsf_width,
                                    T.float32(limit_val),
                                )
                                if ep_idx + 1 < epi_total:
                                    T.barrier_arrive(epi_bar[1])

    return ws_gate_up_96


moe_ws_gate_up_fused_96 = tilelang.jit(
    pass_configs={
        **_WS_GATE_UP_PASS_CONFIGS,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 3,
    },
)(_build_moe_ws_gate_up_fused_96)
moe_ws_gate_up_fused_96.__name__ = "moe_ws_gate_up_fused_96"

_moe_ws_gate_up_fused_96_compact = tilelang.jit(
    pass_configs=_WS_GATE_UP_PASS_CONFIGS,
)(_build_moe_ws_gate_up_fused_96)
_moe_ws_gate_up_fused_96_compact.__name__ = "moe_ws_gate_up_fused_96"


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_w2_l2_ticket_band(
    N: int,
    K: int,
    topk: int = 6,
    n_bands: int = 4,
    num_sms: int = 48,
    block_M: int = TALL_BLOCK_M,
    a_evict: str | None = "evict_first",
    persist_l2: bool = False,
    slot_map: bool = False,
):
    """Persistent 512-thread packed-FP4 SMEM W2 GEMM fused with L2-resident
    FP32 ticket-ordered combine, shared-expert add, and branchless DirectMesh
    band scatter (0-ULP bit-exact with ascending-expert-id combine)."""
    block_N, block_K, slab_N, stages, threads = 256, 128, 128, 2, 512
    chunk_a = 16
    use_cond_a = block_M > chunk_a and block_M % chunk_a == 0
    n_achunks = block_M // chunk_a
    a_tma_kw = {"eviction_policy": a_evict} if a_evict is not None else {}
    slabs = block_N // slab_N  # 2
    tail = K % block_K
    k_full = K // block_K
    assert tail in (0, 64) and k_full >= 2
    k_blocks = k_full + (tail > 0)
    c_rows = (
        32
        if (block_M % 32 == 0 and k_blocks > 5)
        else (48 if block_M % 48 == 0 else (32 if block_M % 32 == 0 else 16))
    )
    assert block_M % c_rows == 0 and block_M <= 128
    c_chunks = block_M // c_rows
    sfa_total = block_M * k_blocks
    sfa_copies = tilelang.cdiv(sfa_total, threads)
    band_N = N // n_bands
    assert band_N % block_N == 0
    sub_bands = band_N // block_N
    n_slabs = N // slab_N
    sf_words = scale_words(K)
    c_stride = 264  # +8 bf16 padding -> zero SMEM bank conflicts
    num_warps = threads // 32  # 16
    sfb_tile_count = slabs * k_blocks
    sfb_warp_iters = tilelang.cdiv(sfb_tile_count, num_warps)

    M, tiles, num_experts, num_exc, world_d, local_d = T.dynamic(
        "M, tiles, num_experts, num_exc, world_d, local_d"
    )
    b_shape = (num_experts * n_slabs * k_full, slab_N, block_K)
    bt_shape = (num_experts * n_slabs, slab_N, tail // 2) if tail > 0 else None
    total_k_tiles = num_experts * n_slabs * k_blocks
    exc_ptr_len = T.dynamic("exc_ptr_len") if slot_map else (total_k_tiles + 1)

    @T.macro
    def body(
        A,
        SFA,
        B,
        BT,
        SFB1,
        ExcPtr,
        ExcData,
        SFBase,
        Order,
        TileExpert,
        NumTiles,
        Shared,
        BandFP32,
        Tickets,
        WorkCtrs,
        SendBuf,
        RecvSelf,
        band_idx,
        has_shared,
        self_rank,
        world_size,
        local_rows,
        ab_remap,
    ):
        with T.Kernel(num_sms, threads=threads) as (sm_id,):
            T.import_source(
                _W2_L2_TICKET_HEADER + "\n" + _ONEBIT_SCALE_DECODE_HEADER
            )
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1fn)
            B_shared_u8 = (
                T.view(B_shared, (stages, block_N, block_K // 2), T.uint8)
                if tail > 0
                else None
            )
            SFA_all = T.alloc_shared((k_blocks, block_M, 1), T.uint32)
            SFB_all = T.alloc_shared((k_blocks, block_N, 1), T.uint32)
            C_chunk = T.alloc_shared((c_rows, c_stride), T.bfloat16)
            sm_tok = T.alloc_shared((block_M,), T.int32)
            sm_slot = T.alloc_shared((block_M,), T.uint8)
            tile_s = T.alloc_shared((1,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            loaded = T.alloc_barrier([32] * stages)
            flip_phase_0 = ((k_full + 1) // 2) % 2 == 1
            flip_phase_1 = (k_full // 2) % 2 == 1
            tile_phase_0 = T.alloc_var(T.int32)
            tile_phase_1 = T.alloc_var(T.int32)
            tile_phase_0 = 0
            tile_phase_1 = 0
            tx = T.get_thread_binding()
            wid = tx // 32
            lane = tx % 32
            num_tiles = NumTiles[0]

            for sb in T.serial(sub_bands):
                bx = band_idx * sub_bands + sb
                tk_base = T.cast(sb * topk, T.uint32)
                is_last_sub = T.if_then_else(sb == sub_bands - 1, 1, 0)
                done = T.alloc_var(T.int32)
                done = 0
                while done == 0:
                    if tx == 0:
                        tile_s[0] = T.cast(
                            T.call_extern(
                                "uint32",
                                "tl_w2_atomic_inc_u32",
                                T.address_of(WorkCtrs[band_idx * sub_bands + sb]),
                            ),
                            T.int32,
                        )
                    T.sync_threads()
                    t = tile_s[0]
                    if t >= num_tiles:
                        done = 1
                    else:
                        raw_te = TileExpert[t]
                        if raw_te >= 0:
                            expert = (raw_te >> 12) if slot_map else raw_te
                            exc_expert = (raw_te & 0xFFF) if slot_map else raw_te
                            if use_cond_a:
                                # Load Order first so dead 16-row A TMA slices are never read from DRAM.
                                if tx < block_M:
                                    route = Order[t * block_M + tx]
                                    if route >= 0:
                                        sm_tok[tx] = route // topk
                                        sm_slot[tx] = T.cast(route % topk, T.uint8)
                                    else:
                                        sm_tok[tx] = -1
                                        sm_slot[tx] = T.uint8(0)
                                T.sync_threads()
                                for ac in T.unroll(n_achunks):
                                    if (ac == 0) | (sm_tok[ac * chunk_a] >= 0):
                                        T.tma_copy(
                                            A[
                                                t * block_M + ac * chunk_a : t * block_M
                                                + (ac + 1) * chunk_a,
                                                0:block_K,
                                            ],
                                            A_shared[
                                                0,
                                                ac * chunk_a : (ac + 1) * chunk_a,
                                                0:block_K,
                                            ],
                                            barrier=loaded[0],
                                            **a_tma_kw,
                                        )
                            else:
                                # Stage 0 preload FIRST so TMA overlaps with Order/SFA/SFB setup.
                                T.tma_copy(
                                    A[t * block_M : (t + 1) * block_M, 0:block_K],
                                    A_shared[0, 0:block_M, 0:block_K],
                                    barrier=loaded[0],
                                    **a_tma_kw,
                                )
                            for q in T.unroll(slabs):
                                tile0 = (expert * n_slabs + bx * slabs + q) * k_full
                                T.tma_copy(
                                    B[tile0 : tile0 + 1, 0:slab_N, 0:block_K],
                                    B_shared[
                                        0:1,
                                        q * slab_N : (q + 1) * slab_N,
                                        0:block_K,
                                    ],
                                    barrier=loaded[0],
                                    eviction_policy="evict_first",
                                )
                            if tx < 32:
                                T.barrier_arrive(loaded[0])

                            if not use_cond_a:
                                if tx < block_M:
                                    route = Order[t * block_M + tx]
                                    if route >= 0:
                                        sm_tok[tx] = route // topk
                                        sm_slot[tx] = T.cast(route % topk, T.uint8)
                                    else:
                                        sm_tok[tx] = -1
                                        sm_slot[tx] = T.uint8(0)
                            # Coalesced multi-thread SFA_all preload.
                            for sc in T.unroll(sfa_copies):
                                sidx = sc * threads + tx
                                if sidx < sfa_total:
                                    r_s = sidx // k_blocks
                                    k_s = sidx % k_blocks
                                    if use_cond_a:
                                        SFA_all[k_s, r_s, 0] = T.if_then_else(
                                            sm_tok[r_s] >= 0,
                                            SFA[t * block_M + r_s, k_s],
                                            T.uint32(0),
                                        )
                                    else:
                                        SFA_all[k_s, r_s, 0] = T.if_then_else(
                                            Order[t * block_M + r_s] >= 0,
                                            SFA[t * block_M + r_s, k_s],
                                            T.uint32(0),
                                        )
                            # Warp-parallel 1-bit + CSR decode of all (q, kk) SFB_all slabs
                            # (zero SFB loads in K-loop; overlaps with stage 0 TMA).
                            for it in T.unroll(sfb_warp_iters):
                                tidx = it * num_warps + wid
                                if tidx < sfb_tile_count:
                                    q_i = tidx // k_blocks
                                    kk_i = tidx % k_blocks
                                    gtile = (
                                        expert * n_slabs + bx * slabs + q_i
                                    ) * k_blocks + kk_i
                                    etile = (
                                        exc_expert * n_slabs + bx * slabs + q_i
                                    ) * k_blocks + kk_i
                                    T.call_extern(
                                        "handle",
                                        "tl_decode_1bit_w2_par",
                                        T.address_of(SFB1[gtile, 0]),
                                        T.address_of(
                                            SFBase[
                                                expert, bx * block_N + q_i * slab_N
                                            ]
                                        ),
                                        T.address_of(
                                            SFB_all[kk_i, q_i * slab_N, 0]
                                        ),
                                        ExcPtr[etile],
                                        ExcPtr[etile + 1],
                                        T.address_of(ExcData[0]),
                                        lane,
                                    )
                            T.clear(C_local)

                            for ko in T.unroll(k_blocks):
                                s = ko % 2
                                nxt_s = (ko + 1) % 2
                                flip = ((ko // 2) % 2) ^ (
                                    tile_phase_0 if s == 0 else tile_phase_1
                                )
                                if ko > 0 and ko < k_full:
                                    T.sync_threads()
                                if ko + 1 < k_blocks:
                                    nxt = ko + 1
                                    if nxt < k_full:
                                        if use_cond_a:
                                            for ac in T.unroll(n_achunks):
                                                if (ac == 0) | (sm_tok[ac * chunk_a] >= 0):
                                                    T.tma_copy(
                                                        A[
                                                            t * block_M + ac * chunk_a : t
                                                            * block_M
                                                            + (ac + 1) * chunk_a,
                                                            nxt * block_K : (nxt + 1)
                                                            * block_K,
                                                        ],
                                                        A_shared[
                                                            nxt_s,
                                                            ac * chunk_a : (ac + 1)
                                                            * chunk_a,
                                                            0:block_K,
                                                        ],
                                                        barrier=loaded[nxt_s],
                                                        **a_tma_kw,
                                                    )
                                        else:
                                            T.tma_copy(
                                                A[
                                                    t * block_M : (t + 1) * block_M,
                                                    nxt * block_K : (nxt + 1) * block_K,
                                                ],
                                                A_shared[nxt_s, 0:block_M, 0:block_K],
                                                barrier=loaded[nxt_s],
                                                **a_tma_kw,
                                            )
                                        for q in T.unroll(slabs):
                                            tilen = (
                                                expert * n_slabs + bx * slabs + q
                                            ) * k_full + nxt
                                            T.tma_copy(
                                                B[
                                                    tilen : tilen + 1,
                                                    0:slab_N,
                                                    0:block_K,
                                                ],
                                                B_shared[
                                                    nxt_s : nxt_s + 1,
                                                    q * slab_N : (q + 1) * slab_N,
                                                    0:block_K,
                                                ],
                                                barrier=loaded[nxt_s],
                                                eviction_policy="evict_first",
                                            )
                                        if tx < 32:
                                            T.barrier_arrive(loaded[nxt_s])
                                    elif tail > 0:
                                        r = tx // 4
                                        col = (tx % 4) * 16
                                        if r < block_M:
                                            if a_evict == "evict_first":
                                                T.call_extern(
                                                    "handle",
                                                    "tl_w2_cp_async_ef16_z",
                                                    T.address_of(
                                                        A_shared[nxt_s, r, col]
                                                    ),
                                                    T.address_of(
                                                        A[
                                                            t * block_M + r,
                                                            nxt * block_K + col,
                                                        ]
                                                    ),
                                                    T.if_then_else(sm_tok[r] >= 0, 16, 0),
                                                )
                                            else:
                                                T.ptx_cp_async(
                                                    T.access_ptr(
                                                        A_shared[nxt_s, r, col],
                                                        "w",
                                                        16,
                                                    ),
                                                    T.access_ptr(
                                                        A[
                                                            t * block_M + r,
                                                            nxt * block_K + col,
                                                        ],
                                                        "r",
                                                        16,
                                                    ),
                                                    16,
                                                    T.if_then_else(sm_tok[r] >= 0, 16, 0),
                                                )
                                        j = tx // 2
                                        bcol = (tx % 2) * 16
                                        T.call_extern(
                                            "handle",
                                            "tl_w2_cp_async_ef16",
                                            T.address_of(
                                                B_shared_u8[nxt_s, j, bcol]
                                            ),
                                            T.address_of(
                                                BT[
                                                    expert * n_slabs
                                                    + bx * slabs
                                                    + j // slab_N,
                                                    j % slab_N,
                                                    bcol,
                                                ]
                                            ),
                                        )
                                        T.ptx_commit_group()

                                if ko < k_full:
                                    T.barrier_wait(loaded[s], flip)
                                elif tail > 0:
                                    T.ptx_wait_group(0)
                                if ko == 0 or ko == k_full:
                                    T.sync_threads()
                                if ko < k_full:
                                    T.mma_gemm_blockscaled(
                                        A_shared[s, :, :],
                                        B_shared[s, :, :],
                                        C_local,
                                        SFA_all[ko, :, :],
                                        SFB_all[ko, :, :],
                                        transpose_B=True,
                                        k_start=0,
                                        sf_a_granularity_k=SF_BLOCK,
                                        sf_b_granularity_k=SF_BLOCK,
                                    )
                                else:
                                    T.mma_gemm_blockscaled(
                                        A_shared[s, :, 0:tail],
                                        B_shared[s, :, 0:tail],
                                        C_local,
                                        SFA_all[ko, :, :],
                                        SFB_all[ko, :, :],
                                        transpose_B=True,
                                        k_start=0,
                                        sf_a_granularity_k=SF_BLOCK,
                                        sf_b_granularity_k=SF_BLOCK,
                                    )

                            for ch in T.unroll(c_chunks):
                                if (ch == 0) | (sm_tok[ch * c_rows] >= 0):
                                    if ch > 0:
                                        T.sync_threads()
                                    for i, j in T.Parallel(block_M, block_N):
                                        if (i >= ch * c_rows) & (i < (ch + 1) * c_rows):
                                            C_chunk[i - ch * c_rows, j] = T.cast(
                                                C_local[i, j], T.bfloat16
                                            )
                                    T.sync_threads()
                                    T.call_extern(
                                        "handle",
                                        f"tl_w2_l2_ticket_combine_direct<{c_rows}, {c_stride}, 16, {topk}, {1 if persist_l2 else 0}>",
                                        T.address_of(C_chunk[0, 0]),
                                        T.address_of(sm_tok[0]),
                                        T.address_of(sm_slot[0]),
                                        T.address_of(BandFP32[0, 0]),
                                        T.address_of(Tickets[0]),
                                        T.address_of(Shared[0, 0]),
                                        T.address_of(SendBuf[0, 0, 0]),
                                        T.address_of(RecvSelf[0, 0]),
                                        ch * c_rows,
                                        sb,
                                        bx * block_N,
                                        N,
                                        band_N,
                                        tk_base,
                                        is_last_sub,
                                        has_shared,
                                        self_rank,
                                        world_size,
                                        local_rows,
                                        ab_remap,
                                        tx,
                                    )
                            if flip_phase_0:
                                tile_phase_0 = tile_phase_0 ^ 1
                            if flip_phase_1:
                                tile_phase_1 = tile_phase_1 ^ 1
                            T.sync_threads()
                T.sync_threads()

    if tail > 0:

        @T.prim_func
        def w2_l2_ticket_band(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
            ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
            ExcData: T.Tensor((num_exc,), T.uint32),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            NumTiles: T.Tensor((1,), T.int32),
            Shared: T.Tensor((M, N), T.bfloat16),
            BandFP32: T.Tensor((M, 256), T.float32),
            Tickets: T.Tensor((M,), T.uint32),
            WorkCtrs: T.Tensor((n_bands * sub_bands,), T.uint32),
            SendBuf: T.Tensor((world_d, local_d, band_N), T.bfloat16),
            RecvSelf: T.Tensor((local_d, band_N), T.bfloat16),
            band_idx: T.int32,
            has_shared: T.int32,
            self_rank: T.int32,
            world_size: T.int32,
            local_rows: T.int32,
            ab_remap: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                BT,
                SFB1,
                ExcPtr,
                ExcData,
                SFBase,
                Order,
                TileExpert,
                NumTiles,
                Shared,
                BandFP32,
                Tickets,
                WorkCtrs,
                SendBuf,
                RecvSelf,
                band_idx,
                has_shared,
                self_rank,
                world_size,
                local_rows,
                ab_remap,
            )

    else:

        @T.prim_func
        def w2_l2_ticket_band(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
            ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
            ExcData: T.Tensor((num_exc,), T.uint32),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            NumTiles: T.Tensor((1,), T.int32),
            Shared: T.Tensor((M, N), T.bfloat16),
            BandFP32: T.Tensor((M, 256), T.float32),
            Tickets: T.Tensor((M,), T.uint32),
            WorkCtrs: T.Tensor((n_bands * sub_bands,), T.uint32),
            SendBuf: T.Tensor((world_d, local_d, band_N), T.bfloat16),
            RecvSelf: T.Tensor((local_d, band_N), T.bfloat16),
            band_idx: T.int32,
            has_shared: T.int32,
            self_rank: T.int32,
            world_size: T.int32,
            local_rows: T.int32,
            ab_remap: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB1,
                ExcPtr,
                ExcData,
                SFBase,
                Order,
                TileExpert,
                NumTiles,
                Shared,
                BandFP32,
                Tickets,
                WorkCtrs,
                SendBuf,
                RecvSelf,
                band_idx,
                has_shared,
                self_rank,
                world_size,
                local_rows,
                ab_remap,
            )

    return w2_l2_ticket_band


_W2_FUSED_COMBINE_HEADER = r"""
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t tl_atomic_add_acq_rel_u32(uint32_t* p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

template <int TOPK>
__device__ __forceinline__ int tl_w2_write_dead_rows(
    const int* __restrict__ route_pos,
    const void* __restrict__ shared_bf16,
    void* __restrict__ out_bf16,
    void* __restrict__ scratch_smem,
    int M,
    int bx,
    int hidden,
    int has_shared,
    int out_cols = 0) {
  const int tx = (int)threadIdx.x;
  const int col = bx * 128 + tx;
  const int out_stride = out_cols ? out_cols : hidden;
  const uint16_t* sh = reinterpret_cast<const uint16_t*>(shared_bf16);
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16);
  // Reuse C_smem (>= 4096 bytes) for dead token indices: sm_buf[0] = count, sm_buf[1..128] = toks.
  int* sm_buf = reinterpret_cast<int*>(scratch_smem);
  int total_dead = 0;
  for (int base = 0; base < M; base += 128) {
    __syncthreads();
    if (tx == 0) sm_buf[0] = 0;
    __syncthreads();
    const int tok = base + tx;
    if (tok < M) {
      int any_live = 0;
      #pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        if (route_pos[(size_t)tok * TOPK + k] >= 0) any_live = 1;
      }
      if (!any_live) {
        const int idx = atomicAdd(&sm_buf[0], 1);
        sm_buf[1 + idx] = tok;
      }
    }
    __syncthreads();
    const int n_dead = sm_buf[0];
    total_dead += n_dead;
    for (int i = 0; i < n_dead; ++i) {
      const int dtok = sm_buf[1 + i];
      if (has_shared) {
        const uint16_t sbits = sh[(size_t)dtok * hidden + col];
        const float sf = __fadd_rn(
            0.0f, __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sbits)));
        const __nv_bfloat16 ob = __float2bfloat16_rn(sf);
        out[(size_t)dtok * out_stride + col] = *reinterpret_cast<const uint16_t*>(&ob);
      } else {
        out[(size_t)dtok * out_stride + col] = 0u;
      }
    }
  }
  return total_dead;
}

template <int TOPK, int BLOCK_M>
__device__ __forceinline__ int tl_w2_fused_combine_epilogue(
    const void* __restrict__ c_smem_bf16,
    const int* __restrict__ sm_tok,
    const int* __restrict__ sm_slot,
    const int* __restrict__ route_pos,
    void* __restrict__ scratch_bf16,
    uint32_t* __restrict__ done_cnt,
    const void* __restrict__ shared_bf16,
    void* __restrict__ out_bf16,
    int bx,
    int n_slabs,
    int hidden,
    int has_shared,
    int out_cols = 0) {
  const int tx = (int)threadIdx.x;
  const int out_stride = out_cols ? out_cols : hidden;
  const uint16_t* c_sm = reinterpret_cast<const uint16_t*>(c_smem_bf16);
  uint16_t* scr = reinterpret_cast<uint16_t*>(scratch_bf16);
  const uint16_t* sh = reinterpret_cast<const uint16_t*>(shared_bf16);
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16);
  const int col = bx * 128 + tx;

  __shared__ int sm_last_mask[BLOCK_M];

  int n_valid = 0;
  #pragma unroll
  for (int r = 0; r < BLOCK_M; ++r) {
    if (sm_tok[r] < 0) break;
    ++n_valid;
  }
  if (n_valid == 0) return 0;

  uint64_t pol_el;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));
  for (int r = 0; r < n_valid; ++r) {
    const int tok = sm_tok[r];
    const int slot = sm_slot[r];
    const uint16_t val = c_sm[r * 128 + tx];
    uint16_t* dst = scr + ((size_t)tok * TOPK + slot) * hidden + col;
    asm volatile("st.global.cg.L2::cache_hint.u16 [%0], %1, %2;" :: "l"(dst), "h"(val), "l"(pol_el) : "memory");
  }

  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();

  if (tx < n_valid) {
    const int tok = sm_tok[tx];
    int live_cnt = 0;
    int mask = 0;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (route_pos[(size_t)tok * TOPK + k] >= 0) {
        ++live_cnt;
        mask |= (1 << k);
      }
    }
    uint32_t* ctr = done_cnt + (size_t)tok * n_slabs + bx;
    const uint32_t old = tl_atomic_add_acq_rel_u32(ctr, 1u);
    if (old == (uint32_t)(live_cnt - 1)) {
      *ctr = 0u;
      sm_last_mask[tx] = mask;
    } else {
      sm_last_mask[tx] = 0;
    }
  }
  __syncthreads();

  int any_last = 0;
  for (int r = 0; r < n_valid; ++r) any_last |= sm_last_mask[r];
  if (any_last) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }

  uint64_t pol_ef;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  int written = 0;
  for (int r = 0; r < n_valid; ++r) {
    const int mask = sm_last_mask[r];
    if (mask == 0) continue;
    ++written;
    const int tok = sm_tok[r];
    const int my_slot = sm_slot[r];
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if ((mask & (1 << k)) == 0) continue;
      uint16_t bits;
      if (k == my_slot) {
        bits = c_sm[r * 128 + tx];
      } else {
        const uint16_t* src = scr + ((size_t)tok * TOPK + k) * hidden + col;
        asm volatile("ld.global.cg.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(bits) : "l"(src), "l"(pol_ef) : "memory");
      }
      const float vf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
      acc = __fadd_rn(acc, vf);
    }
    if (has_shared) {
      const uint16_t sbits = sh[(size_t)tok * hidden + col];
      const float sf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sbits));
      acc = __fadd_rn(acc, sf);
    }
    const __nv_bfloat16 ob = __float2bfloat16_rn(acc);
    out[(size_t)tok * out_stride + col] = *reinterpret_cast<const uint16_t*>(&ob);
  }
  return written;
}
"""

_MEGA_DECODE_HELPER_HEADER = r"""
__device__ __forceinline__ uint32_t tl_m_ld_acq_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tl_m_st_rel_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void tl_m_fence_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t tl_m_ld_cg_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int tl_m_wait_ready(const uint32_t* ready_q, int pos) {
  uint32_t v = tl_m_ld_acq_u32(ready_q + pos);
  int spins = 0;
  while (v == 0u) {
    if (++spins > 4) __nanosleep(spins < 16 ? 64u : 256u);
    v = tl_m_ld_acq_u32(ready_q + pos);
  }
  return (int)(v - 1u);
}

template <int BLOCK_M, int ROW_STEP, bool HAS_LIMIT>
__device__ __forceinline__ void tl_m_swiglu_cg_and_signal(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* Weights,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    uint32_t* __restrict__ exp_done,
    uint32_t* __restrict__ ready_tail,
    uint32_t* __restrict__ ready_q,
    int t,
    int bx,
    int n_slabs_w13,
    int inter,
    int hsf_width,
    float limit_f) {
  const int tx = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int w_off = warp >> 1;
  const int g = warp & 1;
  const int col64 = (g << 5) | lane;
  const int64_t row_base = (int64_t)t * (int64_t)BLOCK_M;
  const int64_t c_col = (int64_t)bx * 64 + col64;
  const int64_t sf_col = (int64_t)bx * 2 + g;
  uint64_t pol_el;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));
  #pragma unroll
  for (int row_iter = 0; row_iter < BLOCK_M / ROW_STEP; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + w_off;
    if (rows_shared[ep_i] < 0) break;
    const int64_t out_row = row_base + ep_i;
    float val_l = (float)C_shared[ep_i * 128 + col64];
    float val_r = (float)C_shared[ep_i * 128 + 64 + col64];
    if constexpr (HAS_LIMIT) {
      if (val_l > limit_f) val_l = limit_f;
      if (val_r > limit_f) val_r = limit_f;
      if (val_r < -limit_f) val_r = -limit_f;
    }
    const float act = (val_l / (1.0f + expf(-val_l))) * val_r * Weights[out_row];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    const float sf = fmaxf(fabsf(val), 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = __reduce_max_sync(0xffffffffu, ((bits - 1u) >> 23) + 1u);
    if (lane == 0) {
      unsigned char* sfp = C_sf + out_row * (int64_t)hsf_width + sf_col;
      unsigned short be16 = (unsigned short)biased_exp;
      asm volatile("st.global.cg.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(sfp), "h"(be16), "l"(pol_el) : "memory");
      if (c_col + 32 == inter) {
        for (int pad_s = sf_col + 1; pad_s < hsf_width; ++pad_s) {
          unsigned char* pp = C_sf + out_row * (int64_t)hsf_width + pad_s;
          unsigned short z16 = 0;
          asm volatile("st.global.cg.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(pp), "h"(z16), "l"(pol_el) : "memory");
        }
      }
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    fp8_e4_t fq = (fp8_e4_t)(val * sf_inv);
    unsigned short fq16 = (unsigned short)(*reinterpret_cast<unsigned char*>(&fq));
    unsigned char* cp = reinterpret_cast<unsigned char*>(C) + out_row * (int64_t)inter + c_col;
    asm volatile("st.global.cg.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(cp), "h"(fq16), "l"(pol_el) : "memory");
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();
  if (tx == 0) {
    uint32_t old = tl_atomic_add_acq_rel_u32(exp_done + t, 1u);
    if (old == (uint32_t)(n_slabs_w13 - 1)) {
      uint32_t q_idx = tl_atomic_add_acq_rel_u32(ready_tail, 1u);
      tl_m_st_rel_u32(ready_q + q_idx, (uint32_t)(t + 1));
    }
  }
}

__device__ __forceinline__ void tl_m_cleanup_if_last(
    uint32_t* ctrl,
    uint32_t* exp_done,
    uint32_t* ready_q,
    int num_tiles,
    int grid_size) {
  __syncthreads();
  __shared__ int is_last;
  const int tx = (int)threadIdx.x;
  if (tx == 0) {
    uint32_t old = tl_atomic_add_acq_rel_u32(ctrl + 3, 1u);
    is_last = (old == (uint32_t)(grid_size - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (is_last) {
    if (tx < 4) ctrl[tx] = 0u;
    for (int i = tx; i < num_tiles; i += 128) {
      exp_done[i] = 0u;
      ready_q[i] = 0u;
    }
  }
}
"""

_ROCE_MOE_1BIT_HELPER_HEADER = r"""
__device__ __forceinline__ uint32_t tl_roce_doorbell_weighted(
    int* stage_counter,
    uint32_t target,
    uint32_t weight,
    roce_byte* ctrl,
    uint32_t nbytes,
    uint32_t seq,
    int* rung) {
  if (weight == 0u) return 0u;
  // GPU-scope release makes this CTA's stores visible to all CTAs on the GPU;
  // only the final CTA executes the single system-scope fence inside
  // roce_doorbell_anygrid before ringing the NIC doorbell (eliminating
  // thousands of redundant per-CTA fence.acq_rel.sys stalls at M>=48).
  __threadfence();
  uint32_t prior = tl_atomic_add_acq_rel_u32(
      reinterpret_cast<uint32_t*>(stage_counter), weight);
  if (prior + weight != target) return 0u;
  *reinterpret_cast<volatile uint32_t*>(stage_counter) = 0u;
  return roce_doorbell_anygrid(stage_counter, 1u, ctrl, nbytes, seq, rung);
}

__device__ __forceinline__ uint32_t tl_m_cleanup_and_roce_doorbell(
    uint32_t* ctrl,
    uint32_t* exp_done,
    uint32_t* ready_q,
    int num_tiles,
    int grid_size,
    int* stage_counter,
    roce_byte* roce_ctrl,
    uint32_t nbytes,
    uint32_t seq,
    int* rung) {
  __syncthreads();
  __shared__ int is_last;
  const int tx = (int)threadIdx.x;
  if (tx == 0) {
    __threadfence();
    uint32_t old = tl_atomic_add_acq_rel_u32(ctrl + 3, 1u);
    is_last = (old == (uint32_t)(grid_size - 1)) ? 1 : 0;
    if (is_last) {
      roce_doorbell_anygrid(stage_counter, 1u, roce_ctrl, nbytes, seq, rung);
    }
  }
  __syncthreads();
  if (is_last) {
    if (tx < 4) ctrl[tx] = 0u;
    for (int i = tx; i < num_tiles; i += 128) {
      exp_done[i] = 0u;
      ready_q[i] = 0u;
    }
  }
  return (tx == 0 && is_last) ? 1u : 0u;
}
"""

_COMBINED_2K_W13_1BIT_HEADER = (
    _ONEBIT_SCALE_DECODE_HEADER
    + "\n"
    + _FUSED_SWIGLU_EPILOGUE_HEADER
    + "\n"
    + _MOE_CP_ASYNC_8B_EF_HEADER
)
_COMBINED_2K_W2_1BIT_HEADER = (
    _ONEBIT_SCALE_DECODE_HEADER
    + "\n"
    + _W2_FUSED_COMBINE_HEADER
    + "\n"
    + _MOE_CP_ASYNC_8B_EF_HEADER
)
_COMBINED_MEGA_1BIT_HEADER = (
    _ONEBIT_SCALE_DECODE_HEADER
    + "\n"
    + _W2_FUSED_COMBINE_HEADER
    + "\n"
    + _MEGA_DECODE_HELPER_HEADER
    + "\n"
    + _MOE_CP_ASYNC_8B_EF_HEADER
)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def w13_fused_swiglu_1bit(
    N: int,
    K: int,
    topk: int = 6,
    block_M: int = 16,
    block_N: int = 128,
    num_stages: int = 3,
    threads: int = 128,
    swiglu_limit: float | None = 10.0,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Decode W13 + fused SwiGLU MXFP8 epilogue (early PDL) with lossless 1-bit + CSR scale codes."""
    block_K = FP4_TMA_K
    slab_N = 128
    assert block_N == 128 and threads == 128 and K % block_K == 0 and N % slab_N == 0
    k_blocks = K // block_K
    assert k_blocks >= 1
    n_slabs = N // slab_N
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    sf_words = scale_words(K)
    stages = num_stages
    row_segments = block_K // 16
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    sfb_copies = 4
    ep_copies = tilelang.cdiv(k_blocks + 1, threads)
    has_limit = "true" if swiglu_limit is not None else "false"
    row_step = threads // 64

    tokens, tiles, num_experts, num_exc = T.dynamic(
        "tokens, tiles, num_experts, num_exc"
    )
    b_shape = (num_experts * n_slabs * k_blocks, slab_N, block_K)
    total_k_tiles = num_experts * n_slabs * k_blocks
    exc_ptr_len = T.dynamic("exc_ptr_len") if slot_map else (total_k_tiles + 1)

    @T.macro
    def load_stage(
        A,
        SFA,
        B,
        SFB1,
        ExcData,
        A_shared,
        B_shared,
        SFA_shared,
        SFC1,
        sm_exc_ptr,
        exc_reg,
        loaded,
        a_row,
        sfa_row,
        expert,
        bx,
        cta_tile_base,
        tx,
        ko,
        s,
    ):
        tile = (expert * n_slabs + bx) * k_blocks + ko
        T.tma_copy(
            B[tile : tile + 1, 0:slab_N, 0:block_K],
            B_shared[s : s + 1, :, :],
            barrier=loaded[s],
            eviction_policy="evict_first",
        )
        if tx < 32:
            T.barrier_arrive(loaded[s])
            st = sm_exc_ptr[ko]
            en = sm_exc_ptr[ko + 1]
            if st + tx < en:
                exc_reg[s] = ExcData[st + tx]
        if tx < 4:
            T.call_extern(
                "handle",
                "tl::dsv41_cp_async_16b_evict_first",
                T.address_of(SFC1[s, tx * 16]),
                T.address_of(SFB1[cta_tile_base + ko, tx * 16]),
            )
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments:
                T.ptx_cp_async(
                    T.access_ptr(
                        A_shared[s, e // row_segments, (e % row_segments) * 16],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        A[T.max(a_row[c], 0), ko * block_K + (e % row_segments) * 16],
                        "r",
                        16,
                    ),
                    16,
                    a_row[c] >= 0,
                )
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[T.max(sfa_row[c], 0), ko], "r", 1),
                    1,
                    sfa_row[c] >= 0,
                )
        T.ptx_commit_group()

    @T.prim_func
    def moe_w13_fused_swiglu_1bit(
        A: T.Tensor((tokens, K), T.float8_e4m3fn),
        SFA: T.Tensor((tokens, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
        ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
        ExcData: T.Tensor((num_exc,), T.uint32),
        SFBase: T.Tensor((num_experts, N), T.uint8),
        Order: T.Tensor((tiles * block_M,), T.int32),
        TileExpert: T.Tensor((tiles,), T.int32),
        Weights: T.Tensor((tiles * block_M,), T.float32),
        C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
        C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
    ):
        with T.Kernel(n_slabs, tiles, threads=threads) as (bx, t):
            T.import_source(_COMBINED_2K_W13_1BIT_HEADER)
            pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K),
                T.float4_e2m1fn if packed_b else T.float4_e2m1_unpacked,
            )
            C_shared = T.alloc_shared((block_M, slab_N), T.bfloat16)
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            SFC1 = T.alloc_shared((stages, block_N // 2), T.uint8)
            sm_exc_ptr = T.alloc_shared((k_blocks + 1,), T.int32)
            rows_shared = T.alloc_shared((block_M,), T.int32)
            base_words = T.alloc_local((sfb_copies,), T.uint32)
            exc_reg = T.alloc_local((stages,), T.uint32)
            a_row = T.alloc_local((a_copies,), T.int32)
            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            raw_te = TileExpert[t]
            if raw_te < 0:
                T.thread_return()
            expert = (raw_te >> 12) if slot_map else raw_te
            exc_expert = (raw_te & 0xFFF) if slot_map else raw_te
            if tx < block_M:
                route = Order[t * block_M + tx]
                rows_shared[tx] = T.if_then_else(route >= 0, route // topk, -1)
            if tx < 32:
                for c in T.unroll(sfb_copies):
                    j = c * 32 + tx
                    base_words[c] = T.cast(
                        SFBase[expert, bx * block_N + j], T.uint32
                    ) * T.uint32(0x01010101)
            cta_tile_base = (expert * n_slabs + bx) * k_blocks
            exc_tile_base = (exc_expert * n_slabs + bx) * k_blocks
            for c in T.unroll(ep_copies):
                idx = c * threads + tx
                if idx <= k_blocks:
                    sm_exc_ptr[idx] = ExcPtr[exc_tile_base + idx]

            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                T.clear(C_local)
                for p in T.unroll(stages):
                    exc_reg[p] = T.uint32(0)
                for c in T.unroll(a_copies):
                    a_row[c] = rows_shared[
                        T.min((c * threads + tx) // row_segments, block_M - 1)
                    ]
                for c in T.unroll(sfa_copies):
                    sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                for p in T.unroll(stages - 1):
                    if p < k_blocks:
                        load_stage(
                            A,
                            SFA,
                            B,
                            SFB1,
                            ExcData,
                            A_shared,
                            B_shared,
                            SFA_shared,
                            SFC1,
                            sm_exc_ptr,
                            exc_reg,
                            loaded,
                            a_row,
                            sfa_row,
                            expert,
                            bx,
                            cta_tile_base,
                            tx,
                            p,
                            p,
                        )

                period = 2 * stages
                full_groups = max(0, (k_blocks - (stages - 1)) // period)
                rem = k_blocks - full_groups * period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            s = ko_inner % stages
                            phase = ko_inner // stages
                            nxt_s = (ko_inner + stages - 1) % stages
                            nxt = ko + stages - 1
                            T.sync_threads()
                            load_stage(
                                A,
                                SFA,
                                B,
                                SFB1,
                                ExcData,
                                A_shared,
                                B_shared,
                                SFA_shared,
                                SFC1,
                                sm_exc_ptr,
                                exc_reg,
                                loaded,
                                a_row,
                                sfa_row,
                                expert,
                                bx,
                                cta_tile_base,
                                tx,
                                nxt,
                                nxt_s,
                            )
                            T.barrier_wait(loaded[s], phase)
                            T.ptx_wait_group(stages - 1)
                            if tx < 32:
                                T.sync_warp()
                                T.call_extern(
                                    "handle",
                                    "tl_decode_1bit_warp0",
                                    T.address_of(SFC1[s, 0]),
                                    T.address_of(SFB_shared[s, 0, 0]),
                                    base_words[0],
                                    base_words[1],
                                    base_words[2],
                                    base_words[3],
                                    sm_exc_ptr[ko],
                                    sm_exc_ptr[ko + 1],
                                    exc_reg[s],
                                    T.address_of(ExcData[0]),
                                    tx,
                                )
                            T.sync_threads()
                            T.mma_gemm_blockscaled(
                                A_shared[s, :, :],
                                B_shared[s, :, :],
                                C_local,
                                SFA_shared[s, :, :],
                                SFB_shared[s, :, :],
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    s = ko % stages
                    phase = (ko // stages) % 2
                    nxt_s = (ko + stages - 1) % stages
                    nxt = ko + stages - 1
                    T.sync_threads()
                    if nxt < k_blocks:
                        load_stage(
                            A,
                            SFA,
                            B,
                            SFB1,
                            ExcData,
                            A_shared,
                            B_shared,
                            SFA_shared,
                            SFC1,
                            sm_exc_ptr,
                            exc_reg,
                            loaded,
                            a_row,
                            sfa_row,
                            expert,
                            bx,
                            cta_tile_base,
                            tx,
                            nxt,
                            nxt_s,
                        )
                    T.barrier_wait(loaded[s], phase)
                    if nxt < k_blocks:
                        T.ptx_wait_group(stages - 1)
                    else:
                        T.ptx_wait_group(k_blocks - 1 - ko)
                    if tx < 32:
                        T.sync_warp()
                        T.call_extern(
                            "handle",
                            "tl_decode_1bit_warp0",
                            T.address_of(SFC1[s, 0]),
                            T.address_of(SFB_shared[s, 0, 0]),
                            base_words[0],
                            base_words[1],
                            base_words[2],
                            base_words[3],
                            sm_exc_ptr[ko],
                            sm_exc_ptr[ko + 1],
                            exc_reg[s],
                            T.address_of(ExcData[0]),
                            tx,
                        )
                    T.sync_threads()
                    T.mma_gemm_blockscaled(
                        A_shared[s, :, :],
                        B_shared[s, :, :],
                        C_local,
                        SFA_shared[s, :, :],
                        SFB_shared[s, :, :],
                        transpose_B=True,
                        k_start=0,
                        sf_a_granularity_k=SF_BLOCK,
                        sf_b_granularity_k=SF_BLOCK,
                    )

                limit_arg = T.float32(swiglu_limit if swiglu_limit is not None else 0.0)
                T.sync_threads()
                for i, j in T.Parallel(block_M, block_N):
                    if rows_shared[i] >= 0:
                        C_shared[i, j] = T.cast(C_local[i, j], T.bfloat16)
                T.sync_threads()
                T.call_extern(
                    "handle",
                    f"__tl_fused_swiglu_epilogue<{block_M}, {row_step}, {has_limit}>",
                    T.address_of(C_shared[0, 0]),
                    T.address_of(rows_shared[0]),
                    T.address_of(Weights[0]),
                    T.address_of(C[0, 0]),
                    T.address_of(C_sf[0, 0]),
                    t,
                    bx,
                    inter,
                    hsf_width,
                    limit_arg,
                )

    return moe_w13_fused_swiglu_1bit


def _w2_fused_combine_1bit_impl(
    N: int,
    K: int,
    topk: int = 6,
    block_M: int = 16,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 128,
    direct_roce_spec=None,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Shared implementation for ``w2_fused_combine_1bit`` and ``w2_fused_combine_1bit_roce``."""
    block_K = FP4_TMA_K
    slab_N = 128
    assert block_N == 128 and threads == 128 and N % slab_N == 0
    tail = K % block_K
    k_full = K // block_K
    assert tail in (0, 64) and k_full >= 1
    assert not (packed_b and tail > 0), "packed_b tail cp.async is not implemented"
    k_blocks = k_full + (tail > 0)
    n_slabs = N // slab_N
    sf_words = scale_words(K)
    stages = num_stages
    row_segments = block_K // 16
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    tail_groups = tail // 16
    bt_copies = tilelang.cdiv(block_N * tail_groups, threads) if tail > 0 else 0
    sfb_copies = 4
    ep_copies = tilelang.cdiv(k_blocks + 1, threads)
    use_roce = direct_roce_spec is not None
    if use_roce:
        from .roce_direct import (
            render_direct_source,
            roce_read_seq,
            roce_send_slot_offset,
            slice_order_other,
            slice_order_tile,
            staged_block_shift,
            staged_ring_bytes,
            staged_row_cols,
        )

        assert not direct_roce_spec.part_tiles or n_slabs == direct_roce_spec.row_tiles
        row_cols = staged_row_cols(direct_roce_spec, N)
        header = (
            _COMBINED_2K_W2_1BIT_HEADER
            + "\n"
            + render_direct_source(direct_roce_spec)
            + "\n"
            + _ROCE_MOE_1BIT_HELPER_HEADER
        )
    else:
        header = _COMBINED_2K_W2_1BIT_HEADER
    sliced = use_roce and direct_roce_spec.sliced

    M, tiles, num_experts, num_exc = T.dynamic("M, tiles, num_experts, num_exc")
    n_counters = T.dynamic("n_counters") if use_roce else None
    b_shape = (num_experts * n_slabs * k_full, slab_N, block_K)
    bt_shape = (num_experts * n_slabs, slab_N, tail // 2)
    total_k_tiles = num_experts * n_slabs * k_blocks
    exc_ptr_len = T.dynamic("exc_ptr_len") if slot_map else (total_k_tiles + 1)

    @T.macro
    def body(
        A,
        SFA,
        B,
        BT,
        SFB1,
        ExcPtr,
        ExcData,
        SFBase,
        Order,
        TileExpert,
        RoutePos,
        Scratch,
        DoneCnt,
        Shared,
        Out,
        has_shared,
        counters,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_index,
        rung_index,
        slice_index,
    ):
        with T.Kernel(n_slabs, tiles, threads=threads) as (gx, gy):
            T.import_source(header)
            bx = slice_order_tile(direct_roce_spec, gx, gy, tiles) if sliced else gx
            t = slice_order_other(direct_roce_spec, gx, gy, tiles) if sliced else gy
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K),
                T.float4_e2m1fn if packed_b else T.float4_e2m1_unpacked,
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            SFC1 = T.alloc_shared((stages, block_N // 2), T.uint8)
            sm_exc_ptr = T.alloc_shared((k_blocks + 1,), T.int32)
            C_smem = T.alloc_shared((block_M, block_N), T.bfloat16)
            rows_shared = T.alloc_shared((block_M,), T.int32)
            sm_tok = T.alloc_shared((block_M,), T.int32)
            sm_slot = T.alloc_shared((block_M,), T.int32)
            base_words = T.alloc_local((sfb_copies,), T.uint32)
            exc_reg = T.alloc_local((stages,), T.uint32)
            a_row = T.alloc_local((a_copies,), T.int32)
            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            raw_te = TileExpert[t]
            if (raw_te < 0) & (t > 0):
                T.thread_return()
            expert = (
                T.if_then_else(raw_te >= 0, raw_te >> 12, -1) if slot_map else raw_te
            )
            exc_expert = (
                T.if_then_else(raw_te >= 0, raw_te & 0xFFF, -1) if slot_map else raw_te
            )
            cta_tile_base = (T.max(expert, 0) * n_slabs + bx) * k_blocks
            exc_tile_base = (T.max(exc_expert, 0) * n_slabs + bx) * k_blocks
            if expert >= 0:
                if tx < block_M:
                    route_reg = Order[t * block_M + tx]
                    rows_shared[tx] = T.if_then_else(
                        route_reg >= 0, t * block_M + tx, -1
                    )
                    sm_tok[tx] = T.if_then_else(route_reg >= 0, route_reg // topk, -1)
                    sm_slot[tx] = T.if_then_else(route_reg >= 0, route_reg % topk, 0)
                if tx < 32:
                    for c in T.unroll(sfb_copies):
                        j = c * 32 + tx
                        base_words[c] = T.cast(
                            SFBase[expert, bx * block_N + j], T.uint32
                        ) * T.uint32(0x01010101)
                for c in T.unroll(ep_copies):
                    idx = c * threads + tx
                    if idx <= k_blocks:
                        sm_exc_ptr[idx] = ExcPtr[exc_tile_base + idx]

            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                T.clear(C_local)
                for p in T.unroll(stages):
                    exc_reg[p] = T.uint32(0)
                # Preload stage 0 TMA weights + 1-bit scales before PDL wait.
                if expert >= 0:
                    tile0 = (expert * n_slabs + bx) * k_full
                    T.tma_copy(
                        B[tile0 : tile0 + 1, 0:slab_N, 0:block_K],
                        B_shared[0:1, :, :],
                        barrier=loaded[0],
                        eviction_policy="evict_first",
                    )
                    if tx < 32:
                        T.barrier_arrive(loaded[0])
                        st0 = sm_exc_ptr[0]
                        en0 = sm_exc_ptr[1]
                        if st0 + tx < en0:
                            exc_reg[0] = ExcData[st0 + tx]
                    if tx < 4:
                        T.call_extern(
                            "handle",
                            "tl::dsv41_cp_async_16b_evict_first",
                            T.address_of(SFC1[0, tx * 16]),
                            T.address_of(SFB1[cta_tile_base, tx * 16]),
                        )
                if use_roce:
                    pdl.wait()
                else:
                    pdl.chain()
                if expert < 0:
                    if t == 0:
                        if use_roce:
                            seq_d = roce_read_seq(counters)
                            send_slot_d = roce_send_slot_offset(
                                send_off, slot_bytes, seq_d
                            )
                            n_dead_d = T.call_extern(
                                "int32",
                                f"tl_w2_write_dead_rows<{topk}>",
                                T.address_of(RoutePos[0, 0]),
                                T.address_of(Shared[0, 0]),
                                T.call_extern(
                                    "roce_ptr",
                                    region_base
                                    + send_slot_d
                                    + T.cast(
                                        staged_block_shift(
                                            direct_roce_spec, M, bx * slab_N
                                        ),
                                        T.int64,
                                    ),
                                    dtype="handle",
                                ),
                                T.address_of(C_smem[0, 0]),
                                M,
                                bx,
                                N,
                                has_shared,
                                row_cols,
                            )
                            if n_dead_d > 0:
                                T.sync_threads()
                                if tx == 0:
                                    last_d = T.alloc_var(T.uint32)
                                    if sliced:
                                        last_d = T.call_extern(
                                            "uint32",
                                            "tl_roce_slice_epilogue",
                                            T.address_of(counters[0]),
                                            stage_index,
                                            slice_index,
                                            rung_index,
                                            bx,
                                            T.cast(n_dead_d, T.uint32),
                                            T.cast(M, T.uint32),
                                            region_base + T.cast(ctrl_off, T.int64),
                                            M,
                                            seq_d,
                                        )
                                    else:
                                        last_d = T.call_extern(
                                            "uint32",
                                            "tl_roce_doorbell_weighted",
                                            T.address_of(counters[stage_index]),
                                            T.cast(M * n_slabs, T.uint32),
                                            T.cast(n_dead_d, T.uint32),
                                            T.call_extern(
                                                "roce_ptr",
                                                region_base + T.cast(ctrl_off, T.int64),
                                                dtype="handle",
                                            ),
                                            staged_ring_bytes(direct_roce_spec, M, N),
                                            seq_d,
                                            T.address_of(counters[rung_index]),
                                        )
                                    if last_d != T.uint32(0):
                                        pdl.trigger()
                        else:
                            T.call_extern(
                                "handle",
                                f"tl_w2_write_dead_rows<{topk}>",
                                T.address_of(RoutePos[0, 0]),
                                T.address_of(Shared[0, 0]),
                                T.address_of(Out[0, 0]),
                                T.address_of(C_smem[0, 0]),
                                M,
                                bx,
                                N,
                                has_shared,
                            )
                    T.thread_return()
                for c in T.unroll(a_copies):
                    a_row[c] = rows_shared[
                        T.min((c * threads + tx) // row_segments, block_M - 1)
                    ]
                for c in T.unroll(sfa_copies):
                    sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                for c in T.unroll(a_copies):
                    e = c * threads + tx
                    if e < a_segments:
                        T.ptx_cp_async(
                            T.access_ptr(
                                A_shared[0, e // row_segments, (e % row_segments) * 16],
                                "w",
                                16,
                            ),
                            T.access_ptr(
                                A[T.max(a_row[c], 0), (e % row_segments) * 16],
                                "r",
                                16,
                            ),
                            16,
                            a_row[c] >= 0,
                        )
                for c in T.unroll(sfa_copies):
                    i = c * threads + tx
                    if i < block_M:
                        T.ptx_cp_async(
                            T.access_ptr(SFA_shared[0, i, 0], "w", 1),
                            T.access_ptr(SFA[T.max(sfa_row[c], 0), 0], "r", 1),
                            1,
                            sfa_row[c] >= 0,
                        )
                T.ptx_commit_group()

                for ko in T.unroll(k_blocks):
                    s = ko % stages
                    phase = (ko // stages) % 2
                    nxt = ko + 1
                    nxt_s = nxt % stages
                    T.sync_threads()
                    if nxt < k_blocks:
                        if nxt < k_full:
                            tilen = (expert * n_slabs + bx) * k_full + nxt
                            T.tma_copy(
                                B[tilen : tilen + 1, 0:slab_N, 0:block_K],
                                B_shared[nxt_s : nxt_s + 1, :, :],
                                barrier=loaded[nxt_s],
                                eviction_policy="evict_first",
                            )
                            if tx < 32:
                                T.barrier_arrive(loaded[nxt_s])
                        elif BT is not None:
                            for c in T.unroll(bt_copies):
                                e = c * threads + tx
                                if e < block_N * tail_groups:
                                    n = e // tail_groups
                                    g = e % tail_groups
                                    T.call_extern(
                                        "handle",
                                        "tl::dsv41_cp_async_8b_evict_first",
                                        T.address_of(B_shared[nxt_s, n, g * 16]),
                                        T.address_of(
                                            BT[expert * n_slabs + bx, n, g * 8]
                                        ),
                                    )
                        if tx < 4:
                            T.call_extern(
                                "handle",
                                "tl::dsv41_cp_async_16b_evict_first",
                                T.address_of(SFC1[nxt_s, tx * 16]),
                                T.address_of(SFB1[cta_tile_base + nxt, tx * 16]),
                            )
                        if tx < 32:
                            stn = sm_exc_ptr[nxt]
                            enn = sm_exc_ptr[nxt + 1]
                            if stn + tx < enn:
                                exc_reg[nxt_s] = ExcData[stn + tx]
                        cols = row_segments if nxt < k_full else tail_groups
                        for c in T.unroll(a_copies):
                            e = c * threads + tx
                            if e < a_segments and (e % row_segments) < cols:
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        A_shared[
                                            nxt_s,
                                            e // row_segments,
                                            (e % row_segments) * 16,
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        A[
                                            T.max(a_row[c], 0),
                                            nxt * block_K + (e % row_segments) * 16,
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    a_row[c] >= 0,
                                )
                        for c in T.unroll(sfa_copies):
                            i = c * threads + tx
                            if i < block_M:
                                T.ptx_cp_async(
                                    T.access_ptr(SFA_shared[nxt_s, i, 0], "w", 1),
                                    T.access_ptr(
                                        SFA[T.max(sfa_row[c], 0), nxt], "r", 1
                                    ),
                                    1,
                                    sfa_row[c] >= 0,
                                )
                        T.ptx_commit_group()
                    if ko < k_full:
                        T.barrier_wait(loaded[s], phase)
                    if nxt < k_blocks:
                        T.ptx_wait_group(1)
                    else:
                        T.ptx_wait_group(0)
                    if tx < 32:
                        T.sync_warp()
                        T.call_extern(
                            "handle",
                            "tl_decode_1bit_warp0",
                            T.address_of(SFC1[s, 0]),
                            T.address_of(SFB_shared[s, 0, 0]),
                            base_words[0],
                            base_words[1],
                            base_words[2],
                            base_words[3],
                            sm_exc_ptr[ko],
                            sm_exc_ptr[ko + 1],
                            exc_reg[s],
                            T.address_of(ExcData[0]),
                            tx,
                        )
                    T.sync_threads()
                    if ko < k_full:
                        T.mma_gemm_blockscaled(
                            A_shared[s, :, :],
                            B_shared[s, :, :],
                            C_local,
                            SFA_shared[s, :, :],
                            SFB_shared[s, :, :],
                            transpose_B=True,
                            k_start=0,
                            sf_a_granularity_k=SF_BLOCK,
                            sf_b_granularity_k=SF_BLOCK,
                        )
                    elif tail > 0:
                        T.mma_gemm_blockscaled(
                            A_shared[s, :, 0:tail],
                            B_shared[s, :, 0:tail],
                            C_local,
                            SFA_shared[s, :, :],
                            SFB_shared[s, :, :],
                            transpose_B=True,
                            k_start=0,
                            sf_a_granularity_k=SF_BLOCK,
                            sf_b_granularity_k=SF_BLOCK,
                        )

                T.sync_threads()
                for i, j in T.Parallel(block_M, block_N):
                    if rows_shared[i] >= 0:
                        C_smem[i, j] = T.cast(C_local[i, j], T.bfloat16)
                T.sync_threads()
                if use_roce:
                    seq = roce_read_seq(counters)
                    send_slot_off = roce_send_slot_offset(send_off, slot_bytes, seq)
                    out_off = (
                        region_base
                        + send_slot_off
                        + T.cast(
                            staged_block_shift(direct_roce_spec, M, bx * slab_N),
                            T.int64,
                        )
                    )
                    w_tot = T.alloc_var(T.int32)
                    w_tot = T.call_extern(
                        "int32",
                        f"tl_w2_fused_combine_epilogue<{topk}, {block_M}>",
                        T.address_of(C_smem[0, 0]),
                        T.address_of(sm_tok[0]),
                        T.address_of(sm_slot[0]),
                        T.address_of(RoutePos[0, 0]),
                        T.address_of(Scratch[0, 0, 0]),
                        T.address_of(DoneCnt[0, 0]),
                        T.address_of(Shared[0, 0]),
                        T.call_extern("roce_ptr", out_off, dtype="handle"),
                        bx,
                        n_slabs,
                        N,
                        has_shared,
                        row_cols,
                    )
                    if t == 0:
                        w_tot = w_tot + T.call_extern(
                            "int32",
                            f"tl_w2_write_dead_rows<{topk}>",
                            T.address_of(RoutePos[0, 0]),
                            T.address_of(Shared[0, 0]),
                            T.call_extern("roce_ptr", out_off, dtype="handle"),
                            T.address_of(C_smem[0, 0]),
                            M,
                            bx,
                            N,
                            has_shared,
                            row_cols,
                        )
                    if w_tot > 0:
                        T.sync_threads()
                        if tx == 0:
                            last_w = T.alloc_var(T.uint32)
                            if sliced:
                                last_w = T.call_extern(
                                    "uint32",
                                    "tl_roce_slice_epilogue",
                                    T.address_of(counters[0]),
                                    stage_index,
                                    slice_index,
                                    rung_index,
                                    bx,
                                    T.cast(w_tot, T.uint32),
                                    T.cast(M, T.uint32),
                                    region_base + T.cast(ctrl_off, T.int64),
                                    M,
                                    seq,
                                )
                            else:
                                last_w = T.call_extern(
                                    "uint32",
                                    "tl_roce_doorbell_weighted",
                                    T.address_of(counters[stage_index]),
                                    T.cast(M * n_slabs, T.uint32),
                                    T.cast(w_tot, T.uint32),
                                    T.call_extern(
                                        "roce_ptr",
                                        region_base + T.cast(ctrl_off, T.int64),
                                        dtype="handle",
                                    ),
                                    staged_ring_bytes(direct_roce_spec, M, N),
                                    seq,
                                    T.address_of(counters[rung_index]),
                                )
                            if last_w != T.uint32(0):
                                pdl.trigger()
                else:
                    T.call_extern(
                        "handle",
                        f"tl_w2_fused_combine_epilogue<{topk}, {block_M}>",
                        T.address_of(C_smem[0, 0]),
                        T.address_of(sm_tok[0]),
                        T.address_of(sm_slot[0]),
                        T.address_of(RoutePos[0, 0]),
                        T.address_of(Scratch[0, 0, 0]),
                        T.address_of(DoneCnt[0, 0]),
                        T.address_of(Shared[0, 0]),
                        T.address_of(Out[0, 0]),
                        bx,
                        n_slabs,
                        N,
                        has_shared,
                    )
                    if t == 0:
                        T.call_extern(
                            "handle",
                            f"tl_w2_write_dead_rows<{topk}>",
                            T.address_of(RoutePos[0, 0]),
                            T.address_of(Shared[0, 0]),
                            T.address_of(Out[0, 0]),
                            T.address_of(C_smem[0, 0]),
                            M,
                            bx,
                            N,
                            has_shared,
                        )

    if use_roce:
        if tail > 0:

            @T.prim_func
            def moe_w2_fused_combine_1bit_roce(
                A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
                SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                BT: T.Tensor(bt_shape, T.uint8),
                SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
                ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
                ExcData: T.Tensor((num_exc,), T.uint32),
                SFBase: T.Tensor((num_experts, N), T.uint8),
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                RoutePos: T.Tensor((M, topk), T.int32),
                Scratch: T.Tensor((M, topk, N), T.bfloat16),
                DoneCnt: T.Tensor((M, n_slabs), T.uint32),
                Shared: T.Tensor((M, N), T.bfloat16),
                has_shared: T.int32,
                counters: T.Tensor((n_counters,), T.int32),
                region_base: T.int64,
                send_off: T.int32,
                ctrl_off: T.int32,
                slot_bytes: T.int32,
                stage_index: T.int32,
                rung_index: T.int32,
                slice_index: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    BT,
                    SFB1,
                    ExcPtr,
                    ExcData,
                    SFBase,
                    Order,
                    TileExpert,
                    RoutePos,
                    Scratch,
                    DoneCnt,
                    Shared,
                    None,
                    has_shared,
                    counters,
                    region_base,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    stage_index,
                    rung_index,
                    slice_index,
                )

        else:

            @T.prim_func
            def moe_w2_fused_combine_1bit_roce(
                A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
                SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
                B: T.Tensor(b_shape, T.float4_e2m1fn),
                SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
                ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
                ExcData: T.Tensor((num_exc,), T.uint32),
                SFBase: T.Tensor((num_experts, N), T.uint8),
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                RoutePos: T.Tensor((M, topk), T.int32),
                Scratch: T.Tensor((M, topk, N), T.bfloat16),
                DoneCnt: T.Tensor((M, n_slabs), T.uint32),
                Shared: T.Tensor((M, N), T.bfloat16),
                has_shared: T.int32,
                counters: T.Tensor((n_counters,), T.int32),
                region_base: T.int64,
                send_off: T.int32,
                ctrl_off: T.int32,
                slot_bytes: T.int32,
                stage_index: T.int32,
                rung_index: T.int32,
                slice_index: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B,
                    None,
                    SFB1,
                    ExcPtr,
                    ExcData,
                    SFBase,
                    Order,
                    TileExpert,
                    RoutePos,
                    Scratch,
                    DoneCnt,
                    Shared,
                    None,
                    has_shared,
                    counters,
                    region_base,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    stage_index,
                    rung_index,
                    slice_index,
                )

        return moe_w2_fused_combine_1bit_roce

    if tail > 0:

        @T.prim_func
        def moe_w2_fused_combine_1bit(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
            ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
            ExcData: T.Tensor((num_exc,), T.uint32),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            RoutePos: T.Tensor((M, topk), T.int32),
            Scratch: T.Tensor((M, topk, N), T.bfloat16),
            DoneCnt: T.Tensor((M, n_slabs), T.uint32),
            Shared: T.Tensor((M, N), T.bfloat16),
            Out: T.Tensor((M, N), T.bfloat16),
            has_shared: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                BT,
                SFB1,
                ExcPtr,
                ExcData,
                SFBase,
                Order,
                TileExpert,
                RoutePos,
                Scratch,
                DoneCnt,
                Shared,
                Out,
                has_shared,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    else:

        @T.prim_func
        def moe_w2_fused_combine_1bit(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
            ExcPtr: T.Tensor((exc_ptr_len,), T.int32),
            ExcData: T.Tensor((num_exc,), T.uint32),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            RoutePos: T.Tensor((M, topk), T.int32),
            Scratch: T.Tensor((M, topk, N), T.bfloat16),
            DoneCnt: T.Tensor((M, n_slabs), T.uint32),
            Shared: T.Tensor((M, N), T.bfloat16),
            Out: T.Tensor((M, N), T.bfloat16),
            has_shared: T.int32,
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB1,
                ExcPtr,
                ExcData,
                SFBase,
                Order,
                TileExpert,
                RoutePos,
                Scratch,
                DoneCnt,
                Shared,
                Out,
                has_shared,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    return moe_w2_fused_combine_1bit


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def w2_fused_combine_1bit(
    N: int,
    K: int,
    topk: int = 6,
    block_M: int = 16,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 128,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Decode W2 + deterministic 0-ULP fused combine + lossless 1-bit & CSR scale codes (2 CTAs/SM)."""
    return _w2_fused_combine_1bit_impl(
        N,
        K,
        topk,
        block_M,
        block_N,
        num_stages,
        threads,
        direct_roce_spec=None,
        slot_map=slot_map,
        packed_b=packed_b,
    )


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def w2_fused_combine_1bit_roce(
    N: int,
    K: int,
    direct_roce_spec,
    topk: int = 6,
    block_M: int = 16,
    block_N: int = 128,
    num_stages: int = 2,
    threads: int = 128,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Decode W2 + deterministic 0-ULP fused combine writing directly to SparkNet's send[seq & 1] slot + doorbell."""
    return _w2_fused_combine_1bit_impl(
        N,
        K,
        topk,
        block_M,
        block_N,
        num_stages,
        threads,
        direct_roce_spec=direct_roce_spec,
        slot_map=slot_map,
        packed_b=packed_b,
    )


def _mega_decode_moe_1bit_impl(
    H: int = 5120,
    I: int = 576,
    topk: int = 6,
    num_sms: int = 48,
    w2_slabs_per_task: int = 1,
    swiglu_limit: float | None = 10.0,
    direct_roce_spec=None,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Shared implementation for ``mega_decode_moe_1bit`` and ``mega_decode_moe_1bit_roce``."""
    block_M = 16
    block_N = 128
    block_K = FP4_TMA_K
    slab_N = 128
    threads = 128
    stages = 2
    assert H % block_K == 0 and (2 * I) % slab_N == 0
    n_slabs_13 = (2 * I) // slab_N
    n_slabs_2 = H // slab_N
    assert n_slabs_2 % w2_slabs_per_task == 0
    w2_tasks_per_exp = n_slabs_2 // w2_slabs_per_task
    k_blocks_13 = H // block_K
    k_full_2 = I // block_K
    tail_2 = I % block_K
    assert k_blocks_13 >= 2 and k_full_2 >= 2 and tail_2 in (0, 64)
    assert not (packed_b and tail_2 > 0), "packed_b tail cp.async is not implemented"
    k_blocks_2 = k_full_2 + (tail_2 > 0)
    sf_words_13 = scale_words(H)
    sf_words_2 = scale_words(I)
    hsf_width = 4 * sf_words_2
    row_segments = block_K // 16
    tail_groups = tail_2 // 16
    bt_copies = tilelang.cdiv(block_N * tail_groups, threads) if tail_2 > 0 else 0
    sfb_copies = 4
    w13_ep_len = k_blocks_13 + 1
    w2_ep_len = w2_slabs_per_task * k_blocks_2 + 1
    exc_ptr_smem_len = max(w13_ep_len, w2_ep_len)
    w13_ep_copies = tilelang.cdiv(w13_ep_len, threads)
    w2_ep_copies = tilelang.cdiv(w2_ep_len, threads)
    has_lim_str = "true" if swiglu_limit is not None else "false"
    limit_val = float(swiglu_limit) if swiglu_limit is not None else 0.0
    full_groups_13 = max(0, (k_blocks_13 - 1) // 4)
    rem_13 = k_blocks_13 - full_groups_13 * 4
    flip_13_0 = ((k_blocks_13 + 1) // 2) % 2
    flip_13_1 = (k_blocks_13 // 2) % 2
    flip_2_0 = ((k_full_2 + 1) // 2) % 2
    flip_2_1 = (k_full_2 // 2) % 2
    use_roce = direct_roce_spec is not None
    if use_roce:
        from .roce_direct import (
            render_direct_source,
            roce_read_seq,
            roce_send_slot_offset,
        )

        header = (
            _COMBINED_MEGA_1BIT_HEADER
            + "\n"
            + render_direct_source(direct_roce_spec)
            + "\n"
            + _ROCE_MOE_1BIT_HELPER_HEADER
        )
    else:
        header = _COMBINED_MEGA_1BIT_HEADER

    M, tiles, num_experts, num_exc_13, num_exc_2 = T.dynamic(
        "M, tiles, num_experts, num_exc_13, num_exc_2"
    )
    n_counters = T.dynamic("n_counters") if use_roce else None
    b13_shape = (num_experts * n_slabs_13 * k_blocks_13, slab_N, block_K)
    b2_shape = (num_experts * n_slabs_2 * k_full_2, slab_N, block_K)
    bt2_shape = (num_experts * n_slabs_2, slab_N, tail_2 // 2)
    tot_kt_13 = num_experts * n_slabs_13 * k_blocks_13
    tot_kt_2 = num_experts * n_slabs_2 * k_blocks_2
    exc_ptr_13_len = T.dynamic("exc_ptr_13_len") if slot_map else (tot_kt_13 + 1)
    exc_ptr_2_len = T.dynamic("exc_ptr_2_len") if slot_map else (tot_kt_2 + 1)

    @T.macro
    def body(
        A,
        SFA,
        B13,
        SFB13_1,
        ExcPtr13,
        ExcData13,
        SFBase13,
        B2,
        BT2,
        SFB2_1,
        ExcPtr2,
        ExcData2,
        SFBase2,
        Order,
        TileExpert,
        RoutePos,
        Weights,
        NumTiles,
        HQ,
        HQ_SF,
        HQ_SF32,
        Scratch,
        DoneCnt,
        Ctrl,
        ExpDone,
        ReadyQ,
        Shared,
        Out,
        has_shared,
        counters,
        region_base,
        send_off,
        ctrl_off,
        slot_bytes,
        stage_index,
        rung_index,
    ):
        with T.Kernel(num_sms, threads=threads) as (sm_id,):
            T.import_source(header)
            if use_roce:
                pdl.wait()
            else:
                pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K),
                T.float4_e2m1fn if packed_b else T.float4_e2m1_unpacked,
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFA_w2 = T.alloc_shared((k_blocks_2, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            SFC1 = T.alloc_shared((stages, block_N // 2), T.uint8)
            sm_exc_ptr = T.alloc_shared((exc_ptr_smem_len,), T.int32)
            C_smem = T.alloc_shared((block_M, block_N), T.bfloat16)
            rows_shared = T.alloc_shared((block_M,), T.int32)
            sm_tok = T.alloc_shared((block_M,), T.int32)
            sm_slot = T.alloc_shared((block_M,), T.int32)
            task_s = T.alloc_shared((1,), T.int32)
            t_ready_s = T.alloc_shared((1,), T.int32)
            if use_roce:
                s_seq = T.alloc_shared((1,), T.uint32)
            base_words = T.alloc_local((sfb_copies,), T.uint32)
            exc_reg0 = T.alloc_var(T.uint32)
            exc_reg1 = T.alloc_var(T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()

            if use_roce:
                if tx == 0:
                    s_seq[0] = roce_read_seq(counters)
                T.sync_threads()

            num_tiles = NumTiles[0]
            total_w13 = num_tiles * n_slabs_13
            total_w2 = num_tiles * w2_tasks_per_exp

            # Scalar mbarrier parity registers (0 local stack frame, 0 spills).
            ph0 = T.alloc_var(T.int32)
            ph1 = T.alloc_var(T.int32)
            ph0 = 0
            ph1 = 0

            with T.sblock("mega"):
                loaded = T.alloc_barrier([32] * stages)
                exc_reg0 = T.uint32(0)
                exc_reg1 = T.uint32(0)

                # Phase 1: W13 + FusedSwiGLU -> lock-free ReadyQ
                done1 = T.alloc_var(T.int32)
                done1 = 0
                while done1 == 0:
                    T.sync_threads()
                    if tx == 0:
                        task_s[0] = T.cast(
                            T.call_extern(
                                "uint32",
                                "tl_atomic_add_acq_rel_u32",
                                T.address_of(Ctrl[0]),
                                T.uint32(1),
                            ),
                            T.int32,
                        )
                    T.sync_threads()
                    task = task_s[0]
                    if task >= total_w13:
                        done1 = 1
                    else:
                        t = task // n_slabs_13
                        bx = task % n_slabs_13
                        raw_te = TileExpert[t]
                        if (not slot_map) or (raw_te >= 0):
                            expert = (raw_te >> 12) if slot_map else raw_te
                            exc_expert = (raw_te & 0xFFF) if slot_map else raw_te
                            if tx < block_M:
                                route = Order[t * block_M + tx]
                                rows_shared[tx] = T.if_then_else(
                                    route >= 0, route // topk, -1
                                )
                            if tx < 32:
                                for c in T.unroll(sfb_copies):
                                    j = c * 32 + tx
                                    base_words[c] = T.cast(
                                        SFBase13[expert, bx * block_N + j], T.uint32
                                    ) * T.uint32(0x01010101)
                            cta_tb = (expert * n_slabs_13 + bx) * k_blocks_13
                            exc_tb = (exc_expert * n_slabs_13 + bx) * k_blocks_13
                            for c in T.unroll(w13_ep_copies):
                                idx = c * threads + tx
                                if idx < w13_ep_len:
                                    sm_exc_ptr[idx] = ExcPtr13[exc_tb + idx]
                            T.sync_threads()
                            a_row = rows_shared[tx // row_segments]
                            sfa_row = rows_shared[T.min(tx, block_M - 1)]
                            T.clear(C_local)

                            tile_b0 = (expert * n_slabs_13 + bx) * k_blocks_13
                            T.tma_copy(
                                B13[tile_b0 : tile_b0 + 1, 0:slab_N, 0:block_K],
                                B_shared[0:1, :, :],
                                barrier=loaded[0],
                                eviction_policy="evict_first",
                            )
                            if tx < 32:
                                T.barrier_arrive(loaded[0])
                                stp = sm_exc_ptr[0]
                                enp = sm_exc_ptr[1]
                                if stp + tx < enp:
                                    exc_reg0 = ExcData13[stp + tx]
                            if tx < 4:
                                T.call_extern(
                                    "handle",
                                    "tl::dsv41_cp_async_16b_evict_first",
                                    T.address_of(SFC1[0, tx * 16]),
                                    T.address_of(SFB13_1[cta_tb, tx * 16]),
                                )
                            T.ptx_cp_async(
                                T.access_ptr(
                                    A_shared[
                                        0,
                                        tx // row_segments,
                                        (tx % row_segments) * 16,
                                    ],
                                    "w",
                                    16,
                                ),
                                T.access_ptr(
                                    A[
                                        T.max(a_row, 0),
                                        (tx % row_segments) * 16,
                                    ],
                                    "r",
                                    16,
                                ),
                                16,
                                a_row >= 0,
                            )
                            if tx < block_M:
                                T.ptx_cp_async(
                                    T.access_ptr(SFA_shared[0, tx, 0], "w", 1),
                                    T.access_ptr(SFA[T.max(sfa_row, 0), 0], "r", 1),
                                    1,
                                    sfa_row >= 0,
                                )
                            T.ptx_commit_group()

                            if full_groups_13 > 0:
                                for ko_outer in T.serial(full_groups_13):
                                    for ko_inner in T.unroll(4):
                                        ko = ko_outer * 4 + ko_inner
                                        s = ko_inner % 2
                                        nxt_s = (ko_inner + 1) % 2
                                        nxt = ko + 1
                                        flip = ko_inner // 2
                                        T.sync_threads()
                                        tile_b = (
                                            expert * n_slabs_13 + bx
                                        ) * k_blocks_13 + nxt
                                        T.tma_copy(
                                            B13[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                            B_shared[nxt_s : nxt_s + 1, :, :],
                                            barrier=loaded[nxt_s],
                                            eviction_policy="evict_first",
                                        )
                                        if tx < 32:
                                            T.barrier_arrive(loaded[nxt_s])
                                            stn = sm_exc_ptr[nxt]
                                            enn = sm_exc_ptr[nxt + 1]
                                            if stn + tx < enn:
                                                if nxt_s == 0:
                                                    exc_reg0 = ExcData13[stn + tx]
                                                else:
                                                    exc_reg1 = ExcData13[stn + tx]
                                        if tx < 4:
                                            T.call_extern(
                                                "handle",
                                                "tl::dsv41_cp_async_16b_evict_first",
                                                T.address_of(SFC1[nxt_s, tx * 16]),
                                                T.address_of(
                                                    SFB13_1[cta_tb + nxt, tx * 16]
                                                ),
                                            )
                                        T.ptx_cp_async(
                                            T.access_ptr(
                                                A_shared[
                                                    nxt_s,
                                                    tx // row_segments,
                                                    (tx % row_segments) * 16,
                                                ],
                                                "w",
                                                16,
                                            ),
                                            T.access_ptr(
                                                A[
                                                    T.max(a_row, 0),
                                                    nxt * block_K
                                                    + (tx % row_segments) * 16,
                                                ],
                                                "r",
                                                16,
                                            ),
                                            16,
                                            a_row >= 0,
                                        )
                                        if tx < block_M:
                                            T.ptx_cp_async(
                                                T.access_ptr(
                                                    SFA_shared[nxt_s, tx, 0], "w", 1
                                                ),
                                                T.access_ptr(
                                                    SFA[T.max(sfa_row, 0), nxt], "r", 1
                                                ),
                                                1,
                                                sfa_row >= 0,
                                            )
                                        T.ptx_commit_group()
                                        if s == 0:
                                            T.barrier_wait(loaded[0], ph0 ^ flip)
                                        else:
                                            T.barrier_wait(loaded[1], ph1 ^ flip)
                                        T.ptx_wait_group(1)
                                        if tx < 32:
                                            T.sync_warp()
                                            er = exc_reg0 if s == 0 else exc_reg1
                                            T.call_extern(
                                                "handle",
                                                "tl_decode_1bit_warp0",
                                                T.address_of(SFC1[s, 0]),
                                                T.address_of(SFB_shared[s, 0, 0]),
                                                base_words[0],
                                                base_words[1],
                                                base_words[2],
                                                base_words[3],
                                                sm_exc_ptr[ko],
                                                sm_exc_ptr[ko + 1],
                                                er,
                                                T.address_of(ExcData13[0]),
                                                tx,
                                            )
                                        T.sync_threads()
                                        T.mma_gemm_blockscaled(
                                            A_shared[s, :, :],
                                            B_shared[s, :, :],
                                            C_local,
                                            SFA_shared[s, :, :],
                                            SFB_shared[s, :, :],
                                            transpose_B=True,
                                            k_start=0,
                                            sf_a_granularity_k=SF_BLOCK,
                                            sf_b_granularity_k=SF_BLOCK,
                                        )

                            for ko_inner in T.unroll(rem_13):
                                ko = full_groups_13 * 4 + ko_inner
                                s = ko_inner % 2
                                nxt_s = (ko_inner + 1) % 2
                                nxt = ko + 1
                                flip = (ko_inner // 2) % 2
                                T.sync_threads()
                                if nxt < k_blocks_13:
                                    tile_b = (expert * n_slabs_13 + bx) * k_blocks_13 + nxt
                                    T.tma_copy(
                                        B13[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                        B_shared[nxt_s : nxt_s + 1, :, :],
                                        barrier=loaded[nxt_s],
                                        eviction_policy="evict_first",
                                    )
                                    if tx < 32:
                                        T.barrier_arrive(loaded[nxt_s])
                                        stn = sm_exc_ptr[nxt]
                                        enn = sm_exc_ptr[nxt + 1]
                                        if stn + tx < enn:
                                            if nxt_s == 0:
                                                exc_reg0 = ExcData13[stn + tx]
                                            else:
                                                exc_reg1 = ExcData13[stn + tx]
                                    if tx < 4:
                                        T.call_extern(
                                            "handle",
                                            "tl::dsv41_cp_async_16b_evict_first",
                                            T.address_of(SFC1[nxt_s, tx * 16]),
                                            T.address_of(SFB13_1[cta_tb + nxt, tx * 16]),
                                        )
                                    T.ptx_cp_async(
                                        T.access_ptr(
                                            A_shared[
                                                nxt_s,
                                                tx // row_segments,
                                                (tx % row_segments) * 16,
                                            ],
                                            "w",
                                            16,
                                        ),
                                        T.access_ptr(
                                            A[
                                                T.max(a_row, 0),
                                                nxt * block_K + (tx % row_segments) * 16,
                                            ],
                                            "r",
                                            16,
                                        ),
                                        16,
                                        a_row >= 0,
                                    )
                                    if tx < block_M:
                                        T.ptx_cp_async(
                                            T.access_ptr(SFA_shared[nxt_s, tx, 0], "w", 1),
                                            T.access_ptr(
                                                SFA[T.max(sfa_row, 0), nxt], "r", 1
                                            ),
                                            1,
                                            sfa_row >= 0,
                                        )
                                    T.ptx_commit_group()
                                if s == 0:
                                    T.barrier_wait(loaded[0], ph0 ^ flip)
                                else:
                                    T.barrier_wait(loaded[1], ph1 ^ flip)
                                if nxt < k_blocks_13:
                                    T.ptx_wait_group(1)
                                else:
                                    T.ptx_wait_group(0)
                                if tx < 32:
                                    T.sync_warp()
                                    er = exc_reg0 if s == 0 else exc_reg1
                                    T.call_extern(
                                        "handle",
                                        "tl_decode_1bit_warp0",
                                        T.address_of(SFC1[s, 0]),
                                        T.address_of(SFB_shared[s, 0, 0]),
                                        base_words[0],
                                        base_words[1],
                                        base_words[2],
                                        base_words[3],
                                        sm_exc_ptr[ko],
                                        sm_exc_ptr[ko + 1],
                                        er,
                                        T.address_of(ExcData13[0]),
                                        tx,
                                    )
                                T.sync_threads()
                                T.mma_gemm_blockscaled(
                                    A_shared[s, :, :],
                                    B_shared[s, :, :],
                                    C_local,
                                    SFA_shared[s, :, :],
                                    SFB_shared[s, :, :],
                                    transpose_B=True,
                                    k_start=0,
                                    sf_a_granularity_k=SF_BLOCK,
                                    sf_b_granularity_k=SF_BLOCK,
                                )

                            if flip_13_0:
                                ph0 = ph0 ^ 1
                            if flip_13_1:
                                ph1 = ph1 ^ 1

                            T.sync_threads()
                            for i, j in T.Parallel(block_M, block_N):
                                if rows_shared[i] >= 0:
                                    C_smem[i, j] = T.cast(C_local[i, j], T.bfloat16)
                            T.sync_threads()
                        else:
                            if tx < block_M:
                                rows_shared[tx] = -1
                            T.sync_threads()
                        T.call_extern(
                            "handle",
                            f"tl_m_swiglu_cg_and_signal<{block_M}, 2, {has_lim_str}>",
                            T.address_of(C_smem[0, 0]),
                            T.address_of(rows_shared[0]),
                            T.address_of(Weights[0]),
                            T.address_of(HQ[0, 0]),
                            T.address_of(HQ_SF[0, 0]),
                            T.address_of(ExpDone[0]),
                            T.address_of(Ctrl[2]),
                            T.address_of(ReadyQ[0]),
                            t,
                            bx,
                            n_slabs_13,
                            I,
                            hsf_width,
                            T.float32(limit_val),
                        )

                # Phase 2: W2 + FusedCombine (multi-slab overlapped)
                done2 = T.alloc_var(T.int32)
                done2 = 0
                while done2 == 0:
                    T.sync_threads()
                    if tx == 0:
                        task_s[0] = T.cast(
                            T.call_extern(
                                "uint32",
                                "tl_atomic_add_acq_rel_u32",
                                T.address_of(Ctrl[1]),
                                T.uint32(1),
                            ),
                            T.int32,
                        )
                    T.sync_threads()
                    task2 = task_s[0]
                    if task2 >= total_w2:
                        done2 = 1
                    else:
                        ready_pos = task2 // w2_tasks_per_exp
                        bx_base = (task2 % w2_tasks_per_exp) * w2_slabs_per_task
                        if tx == 0:
                            t_ready_s[0] = T.call_extern(
                                "int32",
                                "tl_m_wait_ready",
                                T.address_of(ReadyQ[0]),
                                ready_pos,
                            )
                        T.sync_threads()
                        T.call_extern("handle", "tl_m_fence_gpu")
                        t = t_ready_s[0]
                        raw_te2 = TileExpert[t]
                        if (not slot_map) or (raw_te2 >= 0):
                            expert = (raw_te2 >> 12) if slot_map else raw_te2
                            exc_expert = (raw_te2 & 0xFFF) if slot_map else raw_te2
                            if tx < block_M:
                                route_reg = Order[t * block_M + tx]
                                rows_shared[tx] = T.if_then_else(
                                    route_reg >= 0, t * block_M + tx, -1
                                )
                                sm_tok[tx] = T.if_then_else(
                                    route_reg >= 0, route_reg // topk, -1
                                )
                                sm_slot[tx] = T.if_then_else(
                                    route_reg >= 0, route_reg % topk, 0
                                )
                                if route_reg >= 0:
                                    for kk in T.unroll(k_blocks_2):
                                        SFA_w2[kk, tx, 0] = T.call_extern(
                                            "uint32",
                                            "tl_m_ld_cg_u32",
                                            T.address_of(HQ_SF32[t * block_M + tx, kk]),
                                        )
                                else:
                                    for kk in T.unroll(k_blocks_2):
                                        SFA_w2[kk, tx, 0] = T.uint32(0)
                            cta_tb_base = (expert * n_slabs_2 + bx_base) * k_blocks_2
                            exc_tb_base = (exc_expert * n_slabs_2 + bx_base) * k_blocks_2
                            for c in T.unroll(w2_ep_copies):
                                idx = c * threads + tx
                                if idx < w2_ep_len:
                                    sm_exc_ptr[idx] = ExcPtr2[exc_tb_base + idx]
                            T.sync_threads()
                            a_row = rows_shared[tx // row_segments]

                            tile_b0 = (expert * n_slabs_2 + bx_base) * k_full_2
                            T.tma_copy(
                                B2[tile_b0 : tile_b0 + 1, 0:slab_N, 0:block_K],
                                B_shared[0:1, :, :],
                                barrier=loaded[0],
                                eviction_policy="evict_first",
                            )
                            if tx < 32:
                                T.barrier_arrive(loaded[0])
                                stp = sm_exc_ptr[0]
                                enp = sm_exc_ptr[1]
                                if stp + tx < enp:
                                    exc_reg0 = ExcData2[stp + tx]
                            if tx < 4:
                                T.call_extern(
                                    "handle",
                                    "tl::dsv41_cp_async_16b_evict_first",
                                    T.address_of(SFC1[0, tx * 16]),
                                    T.address_of(SFB2_1[cta_tb_base, tx * 16]),
                                )
                            T.ptx_cp_async(
                                T.access_ptr(
                                    A_shared[
                                        0,
                                        tx // row_segments,
                                        (tx % row_segments) * 16,
                                    ],
                                    "w",
                                    16,
                                ),
                                T.access_ptr(
                                    HQ[
                                        T.max(a_row, 0),
                                        (tx % row_segments) * 16,
                                    ],
                                    "r",
                                    16,
                                ),
                                16,
                                a_row >= 0,
                            )
                            T.ptx_commit_group()

                            for sl in T.unroll(w2_slabs_per_task):
                                bx = bx_base + sl
                                cta_tb = cta_tb_base + sl * k_blocks_2
                                ep_off = sl * k_blocks_2
                                if tx < 32:
                                    for c in T.unroll(sfb_copies):
                                        j = c * 32 + tx
                                        base_words[c] = T.cast(
                                            SFBase2[expert, bx * block_N + j], T.uint32
                                        ) * T.uint32(0x01010101)
                                T.clear(C_local)

                                for ko in T.unroll(k_blocks_2):
                                    s = ko % 2
                                    nxt_s = (ko + 1) % 2
                                    nxt = ko + 1
                                    flip = (ko // 2) % 2
                                    T.sync_threads()
                                    if nxt < k_blocks_2:
                                        if nxt < k_full_2:
                                            tile_b = (
                                                expert * n_slabs_2 + bx
                                            ) * k_full_2 + nxt
                                            T.tma_copy(
                                                B2[
                                                    tile_b : tile_b + 1,
                                                    0:slab_N,
                                                    0:block_K,
                                                ],
                                                B_shared[nxt_s : nxt_s + 1, :, :],
                                                barrier=loaded[nxt_s],
                                                eviction_policy="evict_first",
                                            )
                                            if tx < 32:
                                                T.barrier_arrive(loaded[nxt_s])
                                        elif BT2 is not None:
                                            for c in T.unroll(bt_copies):
                                                e = c * threads + tx
                                                if e < block_N * tail_groups:
                                                    n = e // tail_groups
                                                    g = e % tail_groups
                                                    T.call_extern(
                                                        "handle",
                                                        "tl::dsv41_cp_async_8b_evict_first",
                                                        T.address_of(
                                                            B_shared[nxt_s, n, g * 16]
                                                        ),
                                                        T.address_of(
                                                            BT2[
                                                                expert * n_slabs_2 + bx,
                                                                n,
                                                                g * 8,
                                                            ]
                                                        ),
                                                    )
                                        if tx < 32:
                                            stn = sm_exc_ptr[ep_off + nxt]
                                            enn = sm_exc_ptr[ep_off + nxt + 1]
                                            if stn + tx < enn:
                                                if nxt_s == 0:
                                                    exc_reg0 = ExcData2[stn + tx]
                                                else:
                                                    exc_reg1 = ExcData2[stn + tx]
                                        if tx < 4:
                                            T.call_extern(
                                                "handle",
                                                "tl::dsv41_cp_async_16b_evict_first",
                                                T.address_of(SFC1[nxt_s, tx * 16]),
                                                T.address_of(
                                                    SFB2_1[cta_tb + nxt, tx * 16]
                                                ),
                                            )
                                        cols = row_segments if nxt < k_full_2 else tail_groups
                                        if (tx % row_segments) < cols:
                                            T.ptx_cp_async(
                                                T.access_ptr(
                                                    A_shared[
                                                        nxt_s,
                                                        tx // row_segments,
                                                        (tx % row_segments) * 16,
                                                    ],
                                                    "w",
                                                    16,
                                                ),
                                                T.access_ptr(
                                                    HQ[
                                                        T.max(a_row, 0),
                                                        nxt * block_K
                                                        + (tx % row_segments) * 16,
                                                    ],
                                                    "r",
                                                    16,
                                                ),
                                                16,
                                                a_row >= 0,
                                            )
                                        T.ptx_commit_group()
                                    if ko < k_full_2:
                                        if s == 0:
                                            T.barrier_wait(loaded[0], ph0 ^ flip)
                                        else:
                                            T.barrier_wait(loaded[1], ph1 ^ flip)
                                    if nxt < k_blocks_2:
                                        T.ptx_wait_group(1)
                                    else:
                                        T.ptx_wait_group(0)
                                    if tx < 32:
                                        T.sync_warp()
                                        er = exc_reg0 if s == 0 else exc_reg1
                                        T.call_extern(
                                            "handle",
                                            "tl_decode_1bit_warp0",
                                            T.address_of(SFC1[s, 0]),
                                            T.address_of(SFB_shared[s, 0, 0]),
                                            base_words[0],
                                            base_words[1],
                                            base_words[2],
                                            base_words[3],
                                            sm_exc_ptr[ep_off + ko],
                                            sm_exc_ptr[ep_off + ko + 1],
                                            er,
                                            T.address_of(ExcData2[0]),
                                            tx,
                                        )
                                    T.sync_threads()
                                    if ko < k_full_2:
                                        T.mma_gemm_blockscaled(
                                            A_shared[s, :, :],
                                            B_shared[s, :, :],
                                            C_local,
                                            SFA_w2[ko, :, :],
                                            SFB_shared[s, :, :],
                                            transpose_B=True,
                                            k_start=0,
                                            sf_a_granularity_k=SF_BLOCK,
                                            sf_b_granularity_k=SF_BLOCK,
                                        )
                                    elif tail_2 > 0:
                                        T.mma_gemm_blockscaled(
                                            A_shared[s, :, 0:tail_2],
                                            B_shared[s, :, 0:tail_2],
                                            C_local,
                                            SFA_w2[ko, :, :],
                                            SFB_shared[s, :, :],
                                            transpose_B=True,
                                            k_start=0,
                                            sf_a_granularity_k=SF_BLOCK,
                                            sf_b_granularity_k=SF_BLOCK,
                                        )

                                if flip_2_0:
                                    ph0 = ph0 ^ 1
                                if flip_2_1:
                                    ph1 = ph1 ^ 1

                                T.sync_threads()
                                if sl + 1 < w2_slabs_per_task:
                                    bx_n = bx + 1
                                    cta_tb_n = cta_tb + k_blocks_2
                                    ep_off_n = ep_off + k_blocks_2
                                    tile_bn = (expert * n_slabs_2 + bx_n) * k_full_2
                                    T.tma_copy(
                                        B2[tile_bn : tile_bn + 1, 0:slab_N, 0:block_K],
                                        B_shared[0:1, :, :],
                                        barrier=loaded[0],
                                        eviction_policy="evict_first",
                                    )
                                    if tx < 32:
                                        T.barrier_arrive(loaded[0])
                                        stp = sm_exc_ptr[ep_off_n]
                                        enp = sm_exc_ptr[ep_off_n + 1]
                                        if stp + tx < enp:
                                            exc_reg0 = ExcData2[stp + tx]
                                    if tx < 4:
                                        T.call_extern(
                                            "handle",
                                            "tl::dsv41_cp_async_16b_evict_first",
                                            T.address_of(SFC1[0, tx * 16]),
                                            T.address_of(SFB2_1[cta_tb_n, tx * 16]),
                                        )
                                    T.ptx_cp_async(
                                        T.access_ptr(
                                            A_shared[
                                                0,
                                                tx // row_segments,
                                                (tx % row_segments) * 16,
                                            ],
                                            "w",
                                            16,
                                        ),
                                        T.access_ptr(
                                            HQ[
                                                T.max(a_row, 0),
                                                (tx % row_segments) * 16,
                                            ],
                                            "r",
                                            16,
                                        ),
                                        16,
                                        a_row >= 0,
                                    )
                                    T.ptx_commit_group()

                                for i, j in T.Parallel(block_M, block_N):
                                    if rows_shared[i] >= 0:
                                        C_smem[i, j] = T.cast(C_local[i, j], T.bfloat16)
                                T.sync_threads()
                                if use_roce:
                                    send_slot_off = roce_send_slot_offset(
                                        send_off, slot_bytes, s_seq[0]
                                    )
                                    T.call_extern(
                                        "handle",
                                        f"tl_w2_fused_combine_epilogue<{topk}, {block_M}>",
                                        T.address_of(C_smem[0, 0]),
                                        T.address_of(sm_tok[0]),
                                        T.address_of(sm_slot[0]),
                                        T.address_of(RoutePos[0, 0]),
                                        T.address_of(Scratch[0, 0, 0]),
                                        T.address_of(DoneCnt[0, 0]),
                                        T.address_of(Shared[0, 0]),
                                        T.call_extern(
                                            "roce_ptr",
                                            region_base + send_slot_off,
                                            dtype="handle",
                                        ),
                                        bx,
                                        n_slabs_2,
                                        H,
                                        has_shared,
                                    )
                                else:
                                    T.call_extern(
                                        "handle",
                                        f"tl_w2_fused_combine_epilogue<{topk}, {block_M}>",
                                        T.address_of(C_smem[0, 0]),
                                        T.address_of(sm_tok[0]),
                                        T.address_of(sm_slot[0]),
                                        T.address_of(RoutePos[0, 0]),
                                        T.address_of(Scratch[0, 0, 0]),
                                        T.address_of(DoneCnt[0, 0]),
                                        T.address_of(Shared[0, 0]),
                                        T.address_of(Out[0, 0]),
                                        bx,
                                        n_slabs_2,
                                        H,
                                        has_shared,
                                    )

                # Write any dead rows (all topk_ids == -1) across all H slabs.
                for bx_step in T.serial(T.ceildiv(n_slabs_2, num_sms)):
                    bx_d = bx_step * num_sms + sm_id
                    if bx_d < n_slabs_2:
                        if use_roce:
                            send_slot_d = roce_send_slot_offset(
                                send_off, slot_bytes, s_seq[0]
                            )
                            T.call_extern(
                                "handle",
                                f"tl_w2_write_dead_rows<{topk}>",
                                T.address_of(RoutePos[0, 0]),
                                T.address_of(Shared[0, 0]),
                                T.call_extern(
                                    "roce_ptr",
                                    region_base + send_slot_d,
                                    dtype="handle",
                                ),
                                T.address_of(C_smem[0, 0]),
                                M,
                                bx_d,
                                H,
                                has_shared,
                            )
                        else:
                            T.call_extern(
                                "handle",
                                f"tl_w2_write_dead_rows<{topk}>",
                                T.address_of(RoutePos[0, 0]),
                                T.address_of(Shared[0, 0]),
                                T.address_of(Out[0, 0]),
                                T.address_of(C_smem[0, 0]),
                                M,
                                bx_d,
                                H,
                                has_shared,
                            )

                # Last exiting CTA fires RDMA doorbell immediately, then resets Ctrl, ExpDone, ReadyQ.
                if use_roce:
                    last_m = T.alloc_var(T.uint32)
                    last_m = T.call_extern(
                        "uint32",
                        "tl_m_cleanup_and_roce_doorbell",
                        T.address_of(Ctrl[0]),
                        T.address_of(ExpDone[0]),
                        T.address_of(ReadyQ[0]),
                        num_tiles,
                        num_sms,
                        T.address_of(counters[stage_index]),
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(ctrl_off, T.int64),
                            dtype="handle",
                        ),
                        T.cast(M * H * 2, T.uint32),
                        s_seq[0],
                        T.address_of(counters[rung_index]),
                    )
                    if last_m != T.uint32(0):
                        pdl.trigger()
                else:
                    T.call_extern(
                        "handle",
                        "tl_m_cleanup_if_last",
                        T.address_of(Ctrl[0]),
                        T.address_of(ExpDone[0]),
                        T.address_of(ReadyQ[0]),
                        num_tiles,
                        num_sms,
                    )

    if use_roce:
        if tail_2 > 0:

            @T.prim_func
            def moe_mega_decode_1bit_roce(
                A: T.Tensor((M, H), T.float8_e4m3fn),
                SFA: T.Tensor((M, sf_words_13), T.uint32),
                B13: T.Tensor(b13_shape, T.float4_e2m1fn),
                SFB13_1: T.Tensor((tot_kt_13, slab_N // 2), T.uint8),
                ExcPtr13: T.Tensor((exc_ptr_13_len,), T.int32),
                ExcData13: T.Tensor((num_exc_13,), T.uint32),
                SFBase13: T.Tensor((num_experts, 2 * I), T.uint8),
                B2: T.Tensor(b2_shape, T.float4_e2m1fn),
                BT2: T.Tensor(bt2_shape, T.uint8),
                SFB2_1: T.Tensor((tot_kt_2, slab_N // 2), T.uint8),
                ExcPtr2: T.Tensor((exc_ptr_2_len,), T.int32),
                ExcData2: T.Tensor((num_exc_2,), T.uint32),
                SFBase2: T.Tensor((num_experts, H), T.uint8),
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                RoutePos: T.Tensor((M, topk), T.int32),
                Weights: T.Tensor((tiles * block_M,), T.float32),
                NumTiles: T.Tensor((1,), T.int32),
                HQ: T.Tensor((tiles * block_M, I), T.float8_e4m3fn),
                HQ_SF: T.Tensor((tiles * block_M, hsf_width), T.uint8),
                HQ_SF32: T.Tensor((tiles * block_M, sf_words_2), T.uint32),
                Scratch: T.Tensor((M, topk, H), T.bfloat16),
                DoneCnt: T.Tensor((M, n_slabs_2), T.uint32),
                Ctrl: T.Tensor((4,), T.uint32),
                ExpDone: T.Tensor((tiles,), T.uint32),
                ReadyQ: T.Tensor((tiles,), T.uint32),
                Shared: T.Tensor((M, H), T.bfloat16),
                has_shared: T.int32,
                counters: T.Tensor((n_counters,), T.int32),
                region_base: T.int64,
                send_off: T.int32,
                ctrl_off: T.int32,
                slot_bytes: T.int32,
                stage_index: T.int32,
                rung_index: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B13,
                    SFB13_1,
                    ExcPtr13,
                    ExcData13,
                    SFBase13,
                    B2,
                    BT2,
                    SFB2_1,
                    ExcPtr2,
                    ExcData2,
                    SFBase2,
                    Order,
                    TileExpert,
                    RoutePos,
                    Weights,
                    NumTiles,
                    HQ,
                    HQ_SF,
                    HQ_SF32,
                    Scratch,
                    DoneCnt,
                    Ctrl,
                    ExpDone,
                    ReadyQ,
                    Shared,
                    None,
                    has_shared,
                    counters,
                    region_base,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    stage_index,
                    rung_index,
                )

        else:

            @T.prim_func
            def moe_mega_decode_1bit_roce(
                A: T.Tensor((M, H), T.float8_e4m3fn),
                SFA: T.Tensor((M, sf_words_13), T.uint32),
                B13: T.Tensor(b13_shape, T.float4_e2m1fn),
                SFB13_1: T.Tensor((tot_kt_13, slab_N // 2), T.uint8),
                ExcPtr13: T.Tensor((exc_ptr_13_len,), T.int32),
                ExcData13: T.Tensor((num_exc_13,), T.uint32),
                SFBase13: T.Tensor((num_experts, 2 * I), T.uint8),
                B2: T.Tensor(b2_shape, T.float4_e2m1fn),
                SFB2_1: T.Tensor((tot_kt_2, slab_N // 2), T.uint8),
                ExcPtr2: T.Tensor((exc_ptr_2_len,), T.int32),
                ExcData2: T.Tensor((num_exc_2,), T.uint32),
                SFBase2: T.Tensor((num_experts, H), T.uint8),
                Order: T.Tensor((tiles * block_M,), T.int32),
                TileExpert: T.Tensor((tiles,), T.int32),
                RoutePos: T.Tensor((M, topk), T.int32),
                Weights: T.Tensor((tiles * block_M,), T.float32),
                NumTiles: T.Tensor((1,), T.int32),
                HQ: T.Tensor((tiles * block_M, I), T.float8_e4m3fn),
                HQ_SF: T.Tensor((tiles * block_M, hsf_width), T.uint8),
                HQ_SF32: T.Tensor((tiles * block_M, sf_words_2), T.uint32),
                Scratch: T.Tensor((M, topk, H), T.bfloat16),
                DoneCnt: T.Tensor((M, n_slabs_2), T.uint32),
                Ctrl: T.Tensor((4,), T.uint32),
                ExpDone: T.Tensor((tiles,), T.uint32),
                ReadyQ: T.Tensor((tiles,), T.uint32),
                Shared: T.Tensor((M, H), T.bfloat16),
                has_shared: T.int32,
                counters: T.Tensor((n_counters,), T.int32),
                region_base: T.int64,
                send_off: T.int32,
                ctrl_off: T.int32,
                slot_bytes: T.int32,
                stage_index: T.int32,
                rung_index: T.int32,
            ):
                body(
                    A,
                    SFA,
                    B13,
                    SFB13_1,
                    ExcPtr13,
                    ExcData13,
                    SFBase13,
                    B2,
                    None,
                    SFB2_1,
                    ExcPtr2,
                    ExcData2,
                    SFBase2,
                    Order,
                    TileExpert,
                    RoutePos,
                    Weights,
                    NumTiles,
                    HQ,
                    HQ_SF,
                    HQ_SF32,
                    Scratch,
                    DoneCnt,
                    Ctrl,
                    ExpDone,
                    ReadyQ,
                    Shared,
                    None,
                    has_shared,
                    counters,
                    region_base,
                    send_off,
                    ctrl_off,
                    slot_bytes,
                    stage_index,
                    rung_index,
                )

        return moe_mega_decode_1bit_roce

    if tail_2 > 0:

        @T.prim_func
        def moe_mega_decode_1bit(
            A: T.Tensor((M, H), T.float8_e4m3fn),
            SFA: T.Tensor((M, sf_words_13), T.uint32),
            B13: T.Tensor(b13_shape, T.float4_e2m1fn),
            SFB13_1: T.Tensor((tot_kt_13, slab_N // 2), T.uint8),
            ExcPtr13: T.Tensor((exc_ptr_13_len,), T.int32),
            ExcData13: T.Tensor((num_exc_13,), T.uint32),
            SFBase13: T.Tensor((num_experts, 2 * I), T.uint8),
            B2: T.Tensor(b2_shape, T.float4_e2m1fn),
            BT2: T.Tensor(bt2_shape, T.uint8),
            SFB2_1: T.Tensor((tot_kt_2, slab_N // 2), T.uint8),
            ExcPtr2: T.Tensor((exc_ptr_2_len,), T.int32),
            ExcData2: T.Tensor((num_exc_2,), T.uint32),
            SFBase2: T.Tensor((num_experts, H), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            RoutePos: T.Tensor((M, topk), T.int32),
            Weights: T.Tensor((tiles * block_M,), T.float32),
            NumTiles: T.Tensor((1,), T.int32),
            HQ: T.Tensor((tiles * block_M, I), T.float8_e4m3fn),
            HQ_SF: T.Tensor((tiles * block_M, hsf_width), T.uint8),
            HQ_SF32: T.Tensor((tiles * block_M, sf_words_2), T.uint32),
            Scratch: T.Tensor((M, topk, H), T.bfloat16),
            DoneCnt: T.Tensor((M, n_slabs_2), T.uint32),
            Ctrl: T.Tensor((4,), T.uint32),
            ExpDone: T.Tensor((tiles,), T.uint32),
            ReadyQ: T.Tensor((tiles,), T.uint32),
            Shared: T.Tensor((M, H), T.bfloat16),
            Out: T.Tensor((M, H), T.bfloat16),
            has_shared: T.int32,
        ):
            body(
                A,
                SFA,
                B13,
                SFB13_1,
                ExcPtr13,
                ExcData13,
                SFBase13,
                B2,
                BT2,
                SFB2_1,
                ExcPtr2,
                ExcData2,
                SFBase2,
                Order,
                TileExpert,
                RoutePos,
                Weights,
                NumTiles,
                HQ,
                HQ_SF,
                HQ_SF32,
                Scratch,
                DoneCnt,
                Ctrl,
                ExpDone,
                ReadyQ,
                Shared,
                Out,
                has_shared,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    else:

        @T.prim_func
        def moe_mega_decode_1bit(
            A: T.Tensor((M, H), T.float8_e4m3fn),
            SFA: T.Tensor((M, sf_words_13), T.uint32),
            B13: T.Tensor(b13_shape, T.float4_e2m1fn),
            SFB13_1: T.Tensor((tot_kt_13, slab_N // 2), T.uint8),
            ExcPtr13: T.Tensor((exc_ptr_13_len,), T.int32),
            ExcData13: T.Tensor((num_exc_13,), T.uint32),
            SFBase13: T.Tensor((num_experts, 2 * I), T.uint8),
            B2: T.Tensor(b2_shape, T.float4_e2m1fn),
            SFB2_1: T.Tensor((tot_kt_2, slab_N // 2), T.uint8),
            ExcPtr2: T.Tensor((exc_ptr_2_len,), T.int32),
            ExcData2: T.Tensor((num_exc_2,), T.uint32),
            SFBase2: T.Tensor((num_experts, H), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            RoutePos: T.Tensor((M, topk), T.int32),
            Weights: T.Tensor((tiles * block_M,), T.float32),
            NumTiles: T.Tensor((1,), T.int32),
            HQ: T.Tensor((tiles * block_M, I), T.float8_e4m3fn),
            HQ_SF: T.Tensor((tiles * block_M, hsf_width), T.uint8),
            HQ_SF32: T.Tensor((tiles * block_M, sf_words_2), T.uint32),
            Scratch: T.Tensor((M, topk, H), T.bfloat16),
            DoneCnt: T.Tensor((M, n_slabs_2), T.uint32),
            Ctrl: T.Tensor((4,), T.uint32),
            ExpDone: T.Tensor((tiles,), T.uint32),
            ReadyQ: T.Tensor((tiles,), T.uint32),
            Shared: T.Tensor((M, H), T.bfloat16),
            Out: T.Tensor((M, H), T.bfloat16),
            has_shared: T.int32,
        ):
            body(
                A,
                SFA,
                B13,
                SFB13_1,
                ExcPtr13,
                ExcData13,
                SFBase13,
                B2,
                None,
                SFB2_1,
                ExcPtr2,
                ExcData2,
                SFBase2,
                Order,
                TileExpert,
                RoutePos,
                Weights,
                NumTiles,
                HQ,
                HQ_SF,
                HQ_SF32,
                Scratch,
                DoneCnt,
                Ctrl,
                ExpDone,
                ReadyQ,
                Shared,
                Out,
                has_shared,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    return moe_mega_decode_1bit


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def mega_decode_moe_1bit(
    H: int = 5120,
    I: int = 576,
    topk: int = 6,
    num_sms: int = 48,
    w2_slabs_per_task: int = 2,
    swiglu_limit: float | None = 10.0,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Single-launch persistent decode MoE fusing W13+SwiGLU -> ready queue -> W2+Combine
    with lossless 1-bit + CSR scale codes, dynamic compile-time mbarrier phase parities,
    multi-slab W2 overlap, and self-resetting CUDA-graph state."""
    return _mega_decode_moe_1bit_impl(
        H,
        I,
        topk,
        num_sms,
        w2_slabs_per_task,
        swiglu_limit,
        direct_roce_spec=None,
        slot_map=slot_map,
        packed_b=packed_b,
    )


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def mega_decode_moe_1bit_roce(
    H: int,
    I: int,
    direct_roce_spec,
    topk: int = 6,
    num_sms: int = 48,
    w2_slabs_per_task: int = 2,
    swiglu_limit: float | None = 10.0,
    slot_map: bool = False,
    packed_b: bool = False,
):
    """Persistent decode MoE (W13+SwiGLU -> W2+Combine) writing directly to SparkNet's send[seq & 1] slot + doorbell."""
    return _mega_decode_moe_1bit_impl(
        H,
        I,
        topk,
        num_sms,
        w2_slabs_per_task,
        swiglu_limit,
        direct_roce_spec=direct_roce_spec,
        slot_map=slot_map,
        packed_b=packed_b,
    )


@cache
def _roce_w2_1bit_kernel(
    hidden: int,
    inter: int,
    direct_roce_spec,
    topk: int,
    block_M: int,
    block_N: int,
    slot_map: bool = False,
):
    return w2_fused_combine_1bit_roce(
        hidden,
        inter,
        direct_roce_spec,
        topk=topk,
        block_M=block_M,
        block_N=block_N,
        num_stages=2,
        slot_map=slot_map,
    )


@cache
def _roce_mega_1bit_kernel(
    hidden: int,
    inter: int,
    direct_roce_spec,
    topk: int,
    num_sms: int,
    w2_slabs_per_task: int,
    swiglu_limit: float | None,
    slot_map: bool = False,
):
    return mega_decode_moe_1bit_roce(
        hidden,
        inter,
        direct_roce_spec,
        topk=topk,
        num_sms=num_sms,
        w2_slabs_per_task=w2_slabs_per_task,
        swiglu_limit=swiglu_limit,
        slot_map=slot_map,
    )




def grouped_fp8_fp4_gemm(
    num_experts: int,
    N: int,
    K: int,
    topk: int = 6,
    gather: bool = True,
    block_M: int = 32,
    block_N: int = 128,
    num_stages: int = 3,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    coded_scales: bool = False,
    narrow_codes: bool = False,
    trigger_after_loop: bool = False,
    swizzle_panel: int = 0,
    eviction_policy: str | None = None,
    fuse_swiglu: bool = False,
    swiglu_limit: float | None = None,
    route_output: bool = False,
    n_bands: int = 1,
    slot_map: bool = False,
    strip_N: int | None = None,
):
    """Compatibility wrapper over ``_grouped_fp8_fp4_gemm`` whose expert count is
    dynamic at runtime, so layers with distinct offload slot budgets share one
    compiled kernel (and ``gather=False`` normalizes unused ``topk`` to 1)."""
    del num_experts
    return _grouped_fp8_fp4_gemm(
        N,
        K,
        topk if gather else 1,
        gather,
        block_M,
        block_N=block_N,
        num_stages=num_stages,
        threads=threads,
        out_dtype=out_dtype,
        coded_scales=coded_scales,
        narrow_codes=narrow_codes,
        trigger_after_loop=trigger_after_loop,
        swizzle_panel=swizzle_panel,
        eviction_policy=eviction_policy,
        fuse_swiglu=fuse_swiglu,
        swiglu_limit=swiglu_limit,
        route_output=route_output,
        n_bands=n_bands,
        slot_map=slot_map,
        strip_N=strip_N,
    )


def _interleave_gate_up_slabs(tensor: torch.Tensor, slab: int = 64) -> torch.Tensor:
    """Interleave ``[E, 2 * I, ...]`` gate and up rows in ``slab``-row pairs.

    Every ``2 * slab`` (``block_N = 128``) row block holds ``slab`` gate rows
    followed by the matching ``slab`` up rows, so one prefill ``gate_up``
    column tile computes both halves needed by SwiGLU.
    """
    experts, two_inter = tensor.shape[:2]
    inter = two_inter // 2
    rest = tensor.shape[2:]
    return (
        tensor.view(experts, 2, inter // slab, slab, *rest)
        .transpose(1, 2)
        .contiguous()
        .view(experts, two_inter, *rest)
    )


def tile_expert_weights(b_packed, block_N, *, interleave_gate_up: bool = False):
    """Tile-major copy of ``[E, N, K / 2]`` packed E2M1 expert weights.

    Returns ``(tiles, tails)``. Tile ``(e, n, k)`` (``block_N`` rows by 128
    columns) becomes one contiguous ``[block_N, 64]``-byte slab of ``tiles``,
    at index ``(e * N / block_N + n) * (K // 128) + k``. When ``K % 128 == 64``,
    ``tails[e * N / block_N + n]`` holds that row block's last 64 columns as
    ``[block_N, 32]`` bytes; otherwise ``tails`` is None.

    When ``interleave_gate_up`` is True, fuses ``_interleave_gate_up_slabs``
    (each ``block_N`` row tile holds ``block_N // 2`` gate rows followed by the
    matching ``block_N // 2`` up rows) into the tile permutation with zero
    intermediate allocation.
    """
    E, N, half_k = b_packed.shape
    k_full, tail = divmod(2 * half_k, FP4_TMA_K)
    slab_bytes = FP4_TMA_K // 2
    if interleave_gate_up and block_N % 2 == 0 and N % block_N == 0:
        slab = block_N // 2
        n_blocks = N // block_N
        b = b_packed.view(E, 2, n_blocks, slab, half_k)
        full = b[..., : k_full * FP4_TMA_K // 2]
        if slab_bytes % 8 == 0 and full.is_contiguous():
            tiles = (
                full.view(torch.int64)
                .reshape(E, 2, n_blocks, slab, k_full, slab_bytes // 8)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .view(b_packed.dtype)
                .reshape(-1, block_N, slab_bytes)
            )
        else:
            tiles = (
                full.reshape(E, 2, n_blocks, slab, k_full, slab_bytes)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .reshape(-1, block_N, slab_bytes)
            )
        if not tail:
            return tiles, None
        tails = (
            b[..., k_full * FP4_TMA_K // 2 :]
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .reshape(-1, block_N, tail // 2)
        )
        return tiles, tails.view(torch.uint8)
    b = b_packed.view(E, N // block_N, block_N, half_k)
    full = b[..., : k_full * FP4_TMA_K // 2]
    if slab_bytes % 8 == 0 and full.is_contiguous():
        tiles = (
            full.view(torch.int64)
            .reshape(E, N // block_N, block_N, k_full, slab_bytes // 8)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b_packed.dtype)
            .reshape(-1, block_N, slab_bytes)
        )
    else:
        tiles = (
            full.reshape(E, N // block_N, block_N, k_full, slab_bytes)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, block_N, slab_bytes)
            .contiguous()
        )
    if not tail:
        return tiles, None
    tails = b[..., k_full * FP4_TMA_K // 2 :].reshape(-1, block_N, tail // 2)
    return tiles, tails.contiguous().view(torch.uint8)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_swiglu_cast(
    intermediate,
    block_M,
    limit,
    rows_per_cta=None,
    slab_interleaved: bool = False,
):
    """The routed experts' SwiGLU, route weight and MXFP8 cast over the live tiles.

    ``H[L, 2I]`` (the gate/up GEMM's BF16 output, gate columns first) becomes
    ``Out[L, I]`` E4M3 with ``OutSF[L, *]`` UE8M0 bytes, one per 32 columns, for
    every layout row with ``Order[row] >= 0``; padding rows are not written, as the
    down GEMM's padding outputs are never read. A CTA takes ``rows_per_cta`` rows of
    one tile, loading all of them before computing any, and the CTAs of tiles past
    ``num_tiles`` (``TileExpert < 0``) stop there, so a decode step pays for its
    live rows only.

    The arithmetic follows DeepSeek's reference ``Expert.forward`` (as
    ``activation.swiglu_clamp_cast_kernel`` does for the shared expert): gate and up
    projections are widened to FP32, clamped at ``limit`` by compare and select (so a
    NaN passes as through ``torch.clamp``), multiplied as
    ``(gate / (1 + exp(-gate))) * up * weight`` in FP32, rounded to ``bfloat16``
    (``self.w2(x.to(dtype))``), and then cast to MXFP8 with ``get_sf_and_inv`` over
    each 32-column block.
    """
    from spark_ds41.tilelang.quant_common import (
        get_best_vectorize_size,
        get_cast_output_config,
        get_sf_and_inv,
    )

    in_dtype = T.bfloat16
    out_config = get_cast_output_config("e4m3", (1, SF_BLOCK), False, True, True)
    warp = 32
    vec = max(
        math.gcd(intermediate, get_best_vectorize_size(in_dtype) * warp) // warp, 1
    )
    chunk = warp * vec
    assert intermediate % chunk == 0, "a warp's columns must tile the row"
    assert SF_BLOCK % vec == 0, "a scale block spans whole thread vectors"
    if slab_interleaved:
        assert intermediate % 64 == 0, "interleaved gate/up slabs require 64-col width"
    warps = intermediate // chunk  # one row's warps
    if rows_per_cta is None:
        # Fewer warps a row (TP3's 768 columns: 3) want fewer rows a CTA in flight
        # (GB10 bench, experiments/2026-10-18-r6w-swiglu).
        rows_per_cta = 4 if warps >= 4 else 2
    assert block_M % rows_per_cta == 0
    threads = warp * warps
    reduce_rounds = (SF_BLOCK // vec).bit_length() - 1
    sf_lanes = SF_BLOCK // vec
    sf_blocks = intermediate // SF_BLOCK
    sf_width = 4 * scale_words(intermediate)
    sf_pad = sf_width - sf_blocks
    tiles = T.dynamic("tiles")
    rows = tiles * block_M

    @T.macro
    def compute_row(
        r,
        base,
        col,
        tid,
        weights,
        xl,
        xr,
        xl_f,
        xr_f,
        x_bf16,
        x,
        stored,
        amax,
        Out,
        OutSF,
    ):
        row = base + r
        weight = T.alloc_var(T.float32, init=weights[r])
        for j in T.vectorized(vec):
            xl_f[j] = T.float32(xl[r, j])
            xr_f[j] = T.float32(xr[r, j])
        for j in T.unroll(vec):
            val_l = T.alloc_var(T.float32, init=xl_f[j])
            val_r = T.alloc_var(T.float32, init=xr_f[j])
            if limit is not None:
                val_l = T.Select(val_l > limit, limit, val_l)
                val_r = T.Select(val_r > limit, limit, val_r)
                val_r = T.Select(val_r < -limit, -limit, val_r)
            val = T.alloc_var(
                T.float32,
                init=(val_l / (1.0 + T.exp(-val_l))) * val_r * weight,
            )
            x_bf16[j] = T.cast(val, in_dtype)
            x[j] = T.cast(x_bf16[j], T.float32)
        for j in T.vectorized(2):
            amax[j] = 0
        for j in T.unroll(vec):
            amax[j % 2] = T.max(amax[j % 2], T.abs(x[j]))
        amax[0] = T.max(amax[0], amax[1])
        for j in T.unroll(reduce_rounds):
            amax[0] = T.max(amax[0], T.shfl_xor(amax[0], 1 << j))
        sf, sf_inv = get_sf_and_inv(amax[0], out_config)
        if (tid % warp) % sf_lanes == 0:
            OutSF[row, col // SF_BLOCK] = sf
        if sf_pad > 0:
            if tid < sf_pad:
                OutSF[row, sf_blocks + tid] = T.uint8(0)
        for j in T.vectorized(vec):
            x[j] *= sf_inv
        for j in T.vectorized(vec):
            stored[j] = T.cast(x[j], T.float8_e4m3fn)
        for j in T.vectorized(vec):
            Out[row, col + j] = stored[j]

    @T.prim_func
    def moe_swiglu_cast_kernel(
        H: T.Tensor((rows, 2 * intermediate), in_dtype),
        Out: T.Tensor((rows, intermediate), T.float8_e4m3fn),
        OutSF: T.Tensor((rows, sf_width), T.uint8),
        Order: T.Tensor((rows,), T.int32),
        Weights: T.Tensor((rows,), T.float32),
        TileExpert: T.Tensor((tiles,), T.int32),
    ):
        with T.Kernel(block_M // rows_per_cta, tiles, threads=threads) as (slab, t):
            tid = T.get_thread_binding()
            col = (tid // warp) * chunk + (tid % warp) * vec
            slab_col = (col // 64) * 128 + (col % 64) if slab_interleaved else col
            up_col = slab_col + 64 if slab_interleaved else intermediate + col
            orders = T.alloc_local((rows_per_cta,), T.int32)
            weights = T.alloc_local((rows_per_cta,), T.float32)
            xl = T.alloc_local((rows_per_cta, vec), in_dtype)
            xr = T.alloc_local((rows_per_cta, vec), in_dtype)
            xl_f = T.alloc_local((vec,), T.float32)
            xr_f = T.alloc_local((vec,), T.float32)
            x_bf16 = T.alloc_local((vec,), in_dtype)
            x = T.alloc_local((vec,), T.float32)
            stored = T.alloc_local((vec,), T.float8_e4m3fn)
            amax = T.alloc_local((2,), T.float32)
            base = t * block_M + slab * rows_per_cta
            expert = TileExpert[t]
            # Routes within each tile are packed contiguously from row 0, so a negative
            # order at row 0 (or row 1) implies all remaining rows in the slab are padding.
            if expert >= 0:
                orders[0] = Order[base]
                if orders[0] >= 0:
                    weights[0] = Weights[base]
                    if rows_per_cta > 1:
                        orders[1] = Order[base + 1]
                        if orders[1] >= 0:
                            weights[1] = Weights[base + 1]
                            for r in T.unroll(rows_per_cta - 2):
                                orders[r + 2] = Order[base + r + 2]
                                if orders[r + 2] >= 0:
                                    weights[r + 2] = Weights[base + r + 2]
            pdl.chain()
            if expert >= 0 and orders[0] >= 0:
                for j in T.vectorized(vec):
                    xl[0, j] = H[base, slab_col + j]
                for j in T.vectorized(vec):
                    xr[0, j] = H[base, up_col + j]
                if rows_per_cta > 1 and orders[1] >= 0:
                    for j in T.vectorized(vec):
                        xl[1, j] = H[base + 1, slab_col + j]
                    for j in T.vectorized(vec):
                        xr[1, j] = H[base + 1, up_col + j]
                    for r in T.unroll(rows_per_cta - 2):
                        if orders[r + 2] >= 0:
                            for j in T.vectorized(vec):
                                xl[r + 2, j] = H[base + r + 2, slab_col + j]
                            for j in T.vectorized(vec):
                                xr[r + 2, j] = H[base + r + 2, up_col + j]
                compute_row(
                    0,
                    base,
                    col,
                    tid,
                    weights,
                    xl,
                    xr,
                    xl_f,
                    xr_f,
                    x_bf16,
                    x,
                    stored,
                    amax,
                    Out,
                    OutSF,
                )
                if rows_per_cta > 1 and orders[1] >= 0:
                    compute_row(
                        1,
                        base,
                        col,
                        tid,
                        weights,
                        xl,
                        xr,
                        xl_f,
                        xr_f,
                        x_bf16,
                        x,
                        stored,
                        amax,
                        Out,
                        OutSF,
                    )
                    for r in T.unroll(rows_per_cta - 2):
                        if orders[r + 2] >= 0:
                            compute_row(
                                r + 2,
                                base,
                                col,
                                tid,
                                weights,
                                xl,
                                xr,
                                xl_f,
                                xr_f,
                                x_bf16,
                                x,
                                stored,
                                amax,
                                Out,
                                OutSF,
                            )

    return moe_swiglu_cast_kernel


def tile_codes(codes: torch.Tensor, block_N: int) -> torch.Tensor:
    """``pack_scale_codes``' ``[E, N, words]`` codes in the coded GEMM's layout:
    ``[E * N / block_N * words, block_N]``, each tile's codes for one K block
    contiguous, so a stage loads them in 16-byte copies."""
    E, N, words = codes.shape
    return (
        codes.view(torch.int16)
        .view(E, N // block_N, block_N, words)
        .permute(0, 1, 3, 2)
        .reshape(-1, block_N)
        .contiguous()
        .view(torch.uint16)
    )


def _spans(specs):
    """Byte offset and size of each spec laid out back to back, 256-byte aligned."""
    spans, offset = [], 0
    for shape, dtype in specs:
        nbytes = dtype.itemsize
        for dim in shape:
            nbytes *= dim
        spans.append((offset, nbytes))
        offset += (nbytes + 255) // 256 * 256
    return spans, offset


def carve(scratch, specs):
    """Views of ``specs`` in ``scratch``, laid out as ``workspace_bytes``."""
    spans, _ = _spans(specs)
    return [
        scratch[offset : offset + nbytes].view(dtype).view(shape)
        for (offset, nbytes), (shape, dtype) in zip(spans, specs)
    ]


def workspace_bytes(specs) -> int:
    return _spans(specs)[1]


_pool_ticket_buffers: tuple[torch.Tensor, torch.Tensor] | None = None


def _slot_pool_ticket_buffers(
    rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The L2-ticket kernel's scratch, one for all layers whose experts share a slot pool.

    Those layers run one after the other, and the kernel leaves every ticket at zero.
    """
    from spark_ds41.prompt_memory import chunk_buffer

    global _pool_ticket_buffers
    kept = _pool_ticket_buffers
    if kept is None or kept[0].shape[0] < rows or kept[0].device != device:
        kept = _pool_ticket_buffers = (
            chunk_buffer(rows, 256, dtype=torch.float32, device=device, fill=None),
            torch.zeros((rows,), dtype=torch.uint32, device=device),
        )
    return kept


class MoeExpertsV41Plan:
    """Routed MXFP4 experts, MXFP8 activations: dispatch, two grouped GEMMs, combine.

    Expert weights come from ``prepare_weights``: ``w13`` (``[E, 2I, H / 2]``
    packed E2M1, gate rows first) and ``w2`` (``[E, H, I / 2]``), each with
    its UE8M0 bytes, become tile-major. The tokens arrive cast to MXFP8 by the
    kernel that produced them (``linear.MXFP8Rows``: the mHC entry). The fused
    SwiGLU (``moe_swiglu_cast``: DeepSeek's clamp, route weight before the down
    projection, MXFP8 cast) runs between the GEMMs. The plan holds no buffers;
    ``workspace_specs(rows)`` lists one call's scratch. Its owner calls
    ``declare_kernels()`` when preparing kernels; ``run`` launches the kernels it
    binds.

    Each grouped-GEMM tile holds ``block_M`` routes of one expert and reads that
    expert's weight slab again, so a call's tile height is chosen by its rows
    (``tile_height``): decode steps and short prefills keep ``decode_block_M``
    (16 rows, one SM120 MMA atom tall), where nearly every active expert has at
    most 16 routes and wider tiles only pad empty rows; medium prefills, once the
    average expert fills a ``decode_block_M`` tile, step up to ``block_M`` (32);
    and long prefills, where the average expert has at least one full ``block_M``
    tile, use ``prefill_block_M`` (64) rows a tile and read the weights half as
    often a route (GB10, one layer's experts at TP3's 768 columns a rank: 11%
    faster at 8,192 tokens, 19% at 16,384; spark-ds41f
    experiments/2026-10-26-tp3-budget-memory). A row's sum over K runs in the same
    order at every height, so its output has the same bits.
    """

    def __init__(
        self,
        num_experts,
        topk,
        hidden,
        intermediate,
        *,
        swiglu_limit=None,
        decode_block_M=16,
        block_M=32,
        prefill_block_M=64,
        prefill_swizzle_panel=4,
        block_N=128,
        num_stages=3,
        down_num_stages=None,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32, torch.int64),
        max_rows: int | None = None,
        num_slots: int | None = None,
        narrow_codes: bool | None = None,
        slot_map: bool | None = None,
        late_rows: int | None = None,
        world_size: int | None = None,
        column_strips: int | None = None,
    ):
        self.num_experts, self.topk, self.hidden, self.intermediate = (
            num_experts,
            topk,
            hidden,
            intermediate,
        )
        self.num_slots = num_experts if num_slots is None else num_slots
        self.slot_map = (
            (self.num_slots != num_experts) if slot_map is None else bool(slot_map)
        )
        if self.num_slots <= 0 or (not self.slot_map and self.num_slots > num_experts):
            raise ValueError(
                f"num_slots ({self.num_slots}) must be in 1..{num_experts}"
            )
        self.narrow_codes = True if narrow_codes is None else bool(narrow_codes)
        self.world_size = world_size
        (
            self.decode_block_M,
            self.block_M,
            self.prefill_block_M,
            self.block_N,
        ) = (
            decode_block_M,
            block_M,
            prefill_block_M,
            block_N,
        )
        self.prefill_swizzle_panel = prefill_swizzle_panel
        self.num_stages = num_stages
        self.down_num_stages = (
            (
                3
                if (
                    intermediate % FP4_TMA_K == 0
                    and intermediate // FP4_TMA_K >= 3
                )
                else 2
            )
            if down_num_stages is None
            else down_num_stages
        )
        self.swiglu_limit = swiglu_limit
        # Routers emit int32 or int64 expert ids. The combine writes ``out_dtype``.
        self.out_dtype = out_dtype
        self.idx_dtypes = tuple(idx_dtypes)
        self.max_rows = max_rows
        self.late_trigger_rows = (
            late_trigger_rows(topk, intermediate, block_N)
            if late_rows is None
            else int(late_rows)
        )
        use_ws_mid = (
            block_M != decode_block_M
            and not self.slot_map
            and self.narrow_codes
            and self.block_N == 128
            and intermediate % 64 == 0
            and hidden % FP4_TMA_K == 0
            and _ws_gate_up_block_n(2 * intermediate) > 0
            and block_M in (32, 48, 64, 96)
        )
        slot_tiles = self.slot_map and self.narrow_codes and block_M != decode_block_M
        if intermediate >= SLOT_WIDE_INTER:
            slot_mid_routes = SLOT_WIDE_MID_ROWS * topk
            slot_prefill_routes = SLOT_WIDE_PREFILL_ROWS * topk
        else:
            slot_mid_routes = SLOT_MID_ROWS * topk
            slot_prefill_routes = SLOT_PREFILL_ROWS * topk
        mid_min_routes = (
            min(decode_block_M * num_experts, _CHUNK + 1)
            if use_ws_mid
            else decode_block_M * num_experts
        )
        if slot_tiles:
            mid_min_routes = min(mid_min_routes, slot_mid_routes)
        self.mid_min_routes = mid_min_routes
        prefill_routes_per_expert = (
            max(decode_block_M, block_M * 3 // 4)
            if (self.narrow_codes and prefill_block_M > block_M)
            else block_M
        )
        self.decode_1bit_max_rows = (
            min(DECODE_1BIT_MAX_ROWS, (mid_min_routes - 1) // topk)
            if slot_tiles
            else DECODE_1BIT_MAX_ROWS
        )
        self.prefill_min_routes = prefill_routes_per_expert * num_experts
        if slot_tiles and prefill_block_M > block_M:
            self.prefill_min_routes = min(self.prefill_min_routes, slot_prefill_routes)
        prefill_min_routes = self.prefill_min_routes
        decode_max_routes = (
            mid_min_routes - 1
            if block_M != decode_block_M
            else (prefill_min_routes - 1 if prefill_block_M != decode_block_M else None)
        )
        mid_max_routes = (
            prefill_min_routes - 1 if prefill_block_M != block_M else None
        )
        if max_rows is not None:
            max_routes = max_rows * topk
            decode_max_routes = (
                max_routes
                if decode_max_routes is None
                else min(decode_max_routes, max_routes)
            )
            mid_max_routes = (
                max_routes
                if mid_max_routes is None
                else min(mid_max_routes, max_routes)
            )
        else:
            max_routes = None
        self.tall_min_rows = (
            TALL_SLOT_PREFILL_ROWS if self.slot_map else TALL_PREFILL_ROWS
        )
        tall_min_routes = self.tall_min_rows * topk
        has_tall = (
            self.narrow_codes
            and self.block_N == 128
            and self.prefill_block_M == 64
            and self.prefill_block_M > self.block_M
            and self._has_prefill_tiles()
            and self._has_swiglu_fusion()
            and tall_min_routes
            > (decode_block_M * num_experts if self.slot_map else mid_min_routes)
            and (max_routes is None or max_routes >= tall_min_routes)
        )
        if has_tall and tall_min_routes <= prefill_min_routes:
            mid_max_routes = (
                tall_min_routes - 1
                if mid_max_routes is None
                else min(mid_max_routes, tall_min_routes - 1)
            )
        prefill_max_routes = (
            (
                max(prefill_min_routes, tall_min_routes - 1)
                if max_routes is None
                else min(max_routes, max(prefill_min_routes, tall_min_routes - 1))
            )
            if has_tall
            else max_routes
        )
        self._default_bands = default_moe_bands(hidden)
        self._l2_ticket_bands = (
            1 if self.world_size == 1 else self._default_bands
        )
        has_l2_ticket = (
            self.narrow_codes
            and self.block_N == 128
            and self._has_swiglu_fusion()
            and hidden % (self._l2_ticket_bands * 256) == 0
            and (intermediate // FP4_TMA_K) >= 2
            and (intermediate % FP4_TMA_K) in (0, 64)
        )
        self._has_l2_ticket_w2 = has_l2_ticket
        # Stream prefill/tall down-projection + combine across disjoint hidden-column
        # strips when hidden divides evenly into block_N-aligned strips. Decode and
        # mid tiers stay unstripped with zero extra launches or CUDA-graph overhead.
        if column_strips is not None:
            req_strips = int(column_strips)
            if req_strips < 1:
                raise ValueError(f"column_strips ({req_strips}) must be >= 1")
        else:
            # Slot-mapped unfused plans (TP1/TP2) alias h (2*inter) and stripped
            # down output: 2 strips (2560 cols) halves hq re-reads and wave
            # kernel launches while preserving 100% of TP1's RAM win and ~85% of
            # TP2's.
            req_strips = 2 if self.slot_map else DEFAULT_COLUMN_STRIPS
        can_strip = req_strips > 1 and self._has_prefill_tiles()
        strip_w = (
            _column_strip_width(hidden, block_N, req_strips) if can_strip else None
        )
        if column_strips is not None and req_strips > 1 and strip_w is None:
            raise ValueError(
                f"column_strips={req_strips} requires prefill "
                f"tiles and hidden={hidden} divisible by {req_strips * block_N}"
            )
        self.strip_cols = hidden if strip_w is None else strip_w
        self.num_strips = hidden // self.strip_cols
        strip_dispatch_kw = (
            {"strip_hidden": self.strip_cols} if self.num_strips > 1 else {}
        )
        # Rows of a prompt alone that take the 96-row tiles below their usual start.
        self.prompt_tall_rows = (
            PROMPT_TALL_ROWS
            if (
                has_tall
                and world_size == 4
                and not self.slot_map
                and self.num_strips > 1
                and PROMPT_TALL_ROWS.stop <= self.tall_min_rows
                and PROMPT_TALL_ROWS.start * topk > _CHUNK
            )
            else range(0)
        )
        dispatch_kw = {"slot_map": True} if self.slot_map else {}
        asc_kw = {"sort_descending": False} if has_l2_ticket else {}
        decode_asc_kw = asc_kw
        self.has_decode_1bit = (
            self.narrow_codes
            and self.decode_block_M == 16
            and self.block_N == 128
            and self.hidden % FP4_TMA_K == 0
            and self.hidden // FP4_TMA_K >= 1
            and self.intermediate >= FP4_TMA_K
            and self.intermediate % 64 == 0
            and (self.intermediate % FP4_TMA_K) in (0, 64)
            and self._has_swiglu_fusion()
        )
        self.has_mega_decode_1bit = (
            self.has_decode_1bit
            and (self.hidden // FP4_TMA_K) >= 2
            and (self.intermediate // FP4_TMA_K) >= 2
        )
        decode_1bit_routes = self.decode_1bit_max_rows * topk
        if self.has_decode_1bit and decode_max_routes is not None:
            cap = (
                min(max_routes, decode_1bit_routes)
                if max_routes is not None
                else decode_1bit_routes
            )
            decode_dispatch_max_routes = max(decode_max_routes, cap)
        else:
            decode_dispatch_max_routes = decode_max_routes
        self.decode_dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                decode_block_M,
                hidden,
                dtype,
                out_dtype,
                max_routes=decode_dispatch_max_routes,
                **dispatch_kw,
                **decode_asc_kw,
            )
            for dtype in self.idx_dtypes
        }
        self.dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                block_M,
                hidden,
                dtype,
                out_dtype,
                min_routes=mid_min_routes,
                max_routes=mid_max_routes,
                **dispatch_kw,
                **asc_kw,
            )
            for dtype in self.idx_dtypes
        }
        self.prefill_dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                prefill_block_M,
                hidden,
                dtype,
                out_dtype,
                min_routes=prefill_min_routes,
                max_routes=prefill_max_routes,
                **dispatch_kw,
                **asc_kw,
                **strip_dispatch_kw,
            )
            for dtype in self.idx_dtypes
        }
        self._l2_band_fp32: torch.Tensor | None = None
        self._l2_tickets: torch.Tensor | None = None
        self._l2_work_ctrs: torch.Tensor | None = None
        self._decode_done_cnt: torch.Tensor | None = None
        self._decode_ctrl: torch.Tensor | None = None
        self._decode_exp_done: torch.Tensor | None = None
        self._decode_ready_q: torch.Tensor | None = None
        self._decode_dummy_exc: torch.Tensor | None = None
        self._decode_num_sms = (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            if torch.cuda.is_available()
            else 48
        )
        self.tall_dispatch = (
            {
                dtype: MoeDispatchV41Plan(
                    num_experts,
                    topk,
                    TALL_BLOCK_M,
                    hidden,
                    dtype,
                    out_dtype,
                    min_routes=(
                        self.prompt_tall_rows.start * topk
                        if self.prompt_tall_rows
                        else tall_min_routes
                    ),
                    max_routes=max_routes,
                    route_output=True,
                    **dispatch_kw,
                    **asc_kw,
                    **strip_dispatch_kw,
                )
                for dtype in self.idx_dtypes
            }
            if has_tall
            else {}
        )
        band_w_for_tall = (
            hidden // self._default_bands
            if self._has_banded_down(self._default_bands)
            else hidden
        )
        self._tall_down_block_N = (
            256
            if (band_w_for_tall % 256 == 0 and self.strip_cols % 256 == 0)
            else self.block_N
        )

    def _has_mid_tiles(self) -> bool:
        return self.block_M != self.decode_block_M and (
            self.max_rows is None or self.max_rows * self.topk >= self.mid_min_routes
        )

    def _has_prefill_tiles(self) -> bool:
        return self.prefill_block_M != self.block_M and (
            self.max_rows is None
            or self.max_rows * self.topk >= self.prefill_min_routes
        )

    def _prefill_tier_reachable(self) -> bool:
        if not self._has_prefill_tiles():
            return False
        return not (
            bool(self.tall_dispatch)
            and self.tall_min_rows * self.topk <= self.prefill_min_routes
        )

    def _has_swiglu_fusion(self) -> bool:
        return (
            self.narrow_codes
            and self.block_N == 128
            and self.intermediate % 64 == 0
            and (
                self.max_rows is None
                or self.max_rows >= self.late_trigger_rows
                or self._has_mid_tiles()
                or self._has_prefill_tiles()
            )
        )

    def _is_fused_rows(self, rows: int) -> bool:
        if not self._has_swiglu_fusion():
            return False
        height = self.tile_height(rows)
        if height == self.decode_block_M:
            return rows >= self.late_trigger_rows
        return True

    def _uses_column_strips(self, rows: int) -> bool:
        if self.num_strips <= 1:
            return False
        return rows * self.topk >= self.prefill_min_routes or (
            self.tile_height(rows) == TALL_BLOCK_M and bool(self.tall_dispatch)
        )

    def _has_banded_down(self, bands: int | None = None) -> bool:
        if bands is None:
            bands = self._default_bands
        return (
            self.world_size != 1
            and bands >= 2
            and self.narrow_codes
            and self.hidden % (bands * self.block_N) == 0
            and (
                self._has_prefill_tiles()
                or bool(self.tall_dispatch)
                or (
                    self._has_l2_ticket_w2
                    and (
                        self._has_mid_tiles()
                        or self.max_rows is None
                        or self.max_rows * self.topk > _CHUNK
                    )
                )
            )
        )

    def can_run_l2_ticket_direct(self, rows: int) -> bool:
        if (
            not self._has_l2_ticket_w2
            or self._l2_ticket_bands != 1
            or rows < TALL_PREFILL_ROWS
            or rows * self.topk <= _CHUNK
        ):
            return False
        height = self.tile_height(rows)
        if height == TALL_BLOCK_M and self.tall_dispatch:
            return hasattr(self, "tall_down_l2_ticket")
        if height == self.prefill_block_M and self._has_prefill_tiles():
            return hasattr(self, "prefill_down_l2_ticket")
        if height == self.block_M and self._has_mid_tiles():
            return hasattr(self, "mid_down_l2_ticket")
        if height == self.decode_block_M:
            return hasattr(self, "decode_down_l2_ticket")
        return False

    def can_run_banded(self, rows: int, bands: int | None = None) -> bool:
        if bands is None:
            bands = self._default_bands
        if bands != self._default_bands or not self._has_banded_down(bands):
            return False
        height = self.tile_height(rows)
        if height == TALL_BLOCK_M and self.tall_dispatch:
            return hasattr(self, "tall_down_banded")
        if height == self.prefill_block_M and self._has_prefill_tiles():
            return hasattr(self, "prefill_down_banded")
        if height == self.block_M and self._has_mid_tiles():
            return hasattr(self, "mid_down_banded")
        if height == self.decode_block_M and rows * self.topk > _CHUNK:
            return hasattr(self, "decode_down_banded")
        return False

    def _dispatches(self) -> tuple[MoeDispatchV41Plan, ...]:
        out = list(self.decode_dispatch.values())
        if self._has_mid_tiles():
            out.extend(self.dispatch.values())
        if self._prefill_tier_reachable():
            out.extend(self.prefill_dispatch.values())
        out.extend(self.tall_dispatch.values())
        return tuple(out)

    def kernels(self) -> dict:
        """The grouped GEMMs and the fused SwiGLU at each reachable tile height, as
        the calls ``bind`` makes: ``gate_up``, ``down`` and ``swiglu`` at
        ``decode_block_M``; at the same height ``late_gate_up`` and ``late_down``,
        which trigger after their K loop (calls of ``self.late_trigger_rows`` rows or
        more); with a ``mid_`` prefix at ``block_M``, a ``prefill_`` prefix at
        ``prefill_block_M``, and a ``tall_`` prefix at 128 rows for long prefills."""
        config = dict(
            block_N=self.block_N,
            coded_scales=True,
            narrow_codes=self.narrow_codes,
            slot_map=self.slot_map,
        )
        topk, hidden, inter = (
            self.topk,
            self.hidden,
            self.intermediate,
        )
        fuse_swiglu = self._has_swiglu_fusion()
        mid_swizzle = min(self.prefill_swizzle_panel, 2) if fuse_swiglu else 0
        tiers = [("", self.decode_block_M, False, 0)]
        if self.max_rows is None or self.max_rows >= self.late_trigger_rows:
            tiers.append(("late_", self.decode_block_M, True, 0))
        if self._has_mid_tiles():
            tiers.append(("mid_", self.block_M, True, mid_swizzle))
        if self._prefill_tier_reachable():
            tiers.append(
                ("prefill_", self.prefill_block_M, True, self.prefill_swizzle_panel)
            )
        ws_bn = (
            _ws_gate_up_block_n(2 * inter)
            if (fuse_swiglu and hidden % FP4_TMA_K == 0)
            else 0
        )
        ws_n_blocks = (2 * inter) // ws_bn if ws_bn > 0 else 0
        ws_tall_swizzle = 3 if ws_n_blocks == 3 else 8
        kernels = {}
        for prefix, block_M, late, swizzle in tiers:
            down_stages = (
                self.down_num_stages
                if block_M in (self.decode_block_M, self.block_M)
                else self.num_stages
            )
            gemm_config = (
                {**config, "swizzle_panel": swizzle} if swizzle else config
            )
            fused = fuse_swiglu and prefix in ("late_", "mid_", "prefill_")
            gate_up_config = (
                {**gemm_config, "fuse_swiglu": True, "swiglu_limit": self.swiglu_limit}
                if fused
                else gemm_config
            )
            if (
                prefix in ("mid_", "prefill_")
                and ws_bn > 0
                and block_M in (32, 48, 64, 96)
            ):
                ws_kw = (
                    {
                        "swizzle_panel": 8 if ws_n_blocks == 3 else swizzle,
                        "half_tile_fastpath": block_M == 64,
                    }
                    if prefix == "prefill_"
                    else {"swizzle_panel": swizzle}
                )
                ws_fn = (
                    moe_ws_gate_up_fused_96
                    if (block_M * ws_bn) > (256 * 112)
                    else _moe_ws_gate_up_fused_96_compact
                )
                kernels[f"{prefix}gate_up"] = prepare.call(
                    ws_fn,
                    2 * inter,
                    hidden,
                    topk=topk,
                    block_M=block_M,
                    block_N=ws_bn,
                    num_stages=2,
                    swiglu_limit=self.swiglu_limit,
                    slot_map=self.slot_map,
                    **ws_kw,
                )
            else:
                kernels[f"{prefix}gate_up"] = prepare.call(
                    _grouped_fp8_fp4_gemm,
                    2 * inter,
                    hidden,
                    topk,
                    True,
                    block_M,
                    num_stages=self.num_stages,
                    **gate_up_config,
                    trigger_after_loop=late,
                )
            down_config = (
                {**gemm_config, "strip_N": self.strip_cols}
                if (prefix == "prefill_" and self.num_strips > 1)
                else gemm_config
            )
            kernels[f"{prefix}down"] = prepare.call(
                _grouped_fp8_fp4_gemm,
                hidden,
                inter,
                1,
                False,
                block_M,
                num_stages=down_stages,
                **down_config,
                trigger_after_loop=late,
            )
            if prefix != "late_" and not fused:  # the SwiGLU is the same at either trigger
                swiglu_kwargs = {"slab_interleaved": True} if fuse_swiglu else {}
                kernels[f"{prefix}swiglu"] = prepare.call(
                    moe_swiglu_cast, inter, block_M, self.swiglu_limit, **swiglu_kwargs
                )
        if self.tall_dispatch:
            if TALL_BLOCK_M in (32, 48, 64, 96) and ws_bn > 0:
                ws_tall_fn = (
                    moe_ws_gate_up_fused_96
                    if (TALL_BLOCK_M * ws_bn) > (256 * 112)
                    else _moe_ws_gate_up_fused_96_compact
                )
                kernels["tall_gate_up"] = prepare.call(
                    ws_tall_fn,
                    2 * inter,
                    hidden,
                    topk=topk,
                    block_M=TALL_BLOCK_M,
                    block_N=ws_bn,
                    num_stages=2,
                    swizzle_panel=ws_tall_swizzle,
                    swiglu_limit=self.swiglu_limit,
                    slot_map=self.slot_map,
                    dyn_b_evict=True,
                    half_tile_fastpath=(TALL_BLOCK_M in (64, 96)),
                )
            else:
                tall_gu_opts = {
                    **config,
                    "swizzle_panel": (
                        4 if (2 * inter) % 384 == 0 else self.prefill_swizzle_panel
                    ),
                    "fuse_swiglu": True,
                    "swiglu_limit": self.swiglu_limit,
                    "num_stages": 2,
                    "threads": 256,
                    "trigger_after_loop": True,
                }
                if (2 * inter) % 384 == 0:
                    tall_gu_opts["block_N"] = 384
                    tall_gu_opts["eviction_policy"] = "evict_first"
                kernels["tall_gate_up"] = prepare.call(
                    _grouped_fp8_fp4_gemm,
                    2 * inter,
                    hidden,
                    topk,
                    True,
                    TALL_BLOCK_M,
                    **tall_gu_opts,
                )
            tall_down_opts = {
                **config,
                **(
                    {"swizzle_panel": self.prefill_swizzle_panel}
                    if self.prefill_swizzle_panel
                    else {}
                ),
                **({"strip_N": self.strip_cols} if self.num_strips > 1 else {}),
                "num_stages": 2,
                "threads": 256,
                "route_output": True,
                "trigger_after_loop": True,
            }
            if self._tall_down_block_N == 256:
                tall_down_opts["block_N"] = 256
                tall_down_opts["eviction_policy"] = "evict_first"
            kernels["tall_down"] = prepare.call(
                _grouped_fp8_fp4_gemm,
                hidden,
                inter,
                1,
                False,
                TALL_BLOCK_M,
                **tall_down_opts,
            )
        bands = self._default_bands
        l2_bands = self._l2_ticket_bands
        num_sms = (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            if torch.cuda.is_available()
            else 48
        )
        if self._has_banded_down(bands):
            if self._has_l2_ticket_w2:
                if self.decode_block_M in (16, 32, 48, 64, 96) and (
                    self.max_rows is None or self.max_rows * self.topk > _CHUNK
                ):
                    down_key = "late_down" if "late_down" in kernels else "down"
                    fn, args, opts = kernels[down_key]
                    kernels["decode_down_banded"] = prepare.call(
                        fn, *args, **{**opts, "n_bands": bands}
                    )
                if self._has_mid_tiles() and self.block_M in (16, 32, 48, 64, 96):
                    fn, args, opts = kernels["mid_down"]
                    kernels["mid_down_banded"] = prepare.call(
                        fn, *args, **{**opts, "n_bands": bands}
                    )
            if self._prefill_tier_reachable():
                fn, args, opts = kernels["prefill_down"]
                banded_opts = {k: v for k, v in opts.items() if k != "strip_N"}
                kernels["prefill_down_banded"] = prepare.call(
                    fn, *args, **{**banded_opts, "n_bands": bands}
                )
            if self.tall_dispatch:
                fn, args, opts = kernels["tall_down"]
                banded_opts = {k: v for k, v in opts.items() if k != "strip_N"}
                kernels["tall_down_banded"] = prepare.call(
                    fn, *args, **{**banded_opts, "n_bands": bands}
                )
            kernels["banded_combine"] = prepare.call(
                moe_combine_v41,
                hidden // bands,
                topk,
                False,
                False,
                out_dtype=T.bfloat16,
            )
            kernels["banded_combine_shared"] = prepare.call(
                moe_combine_v41,
                hidden // bands,
                topk,
                True,
                False,
                out_dtype=T.bfloat16,
                n_bands=bands,
            )
        if self._has_l2_ticket_w2 and (
            l2_bands == 1 or self._has_banded_down(bands)
        ):
            if self.decode_block_M in (16, 32, 48, 64, 96) and (
                self.max_rows is None or self.max_rows * self.topk > _CHUNK
            ):
                kernels["decode_down_l2_ticket"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=self.decode_block_M,
                    a_evict=None,
                    slot_map=self.slot_map,
                )
            if self._has_mid_tiles() and self.block_M in (16, 32, 48, 64, 96):
                kernels["mid_down_l2_ticket"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=self.block_M,
                    a_evict=None,
                    slot_map=self.slot_map,
                )
            if self._prefill_tier_reachable() and self.prefill_block_M in (
                16,
                32,
                48,
                64,
                96,
            ):
                kernels["prefill_down_l2_ticket_l2"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=self.prefill_block_M,
                    a_evict=None,
                    slot_map=self.slot_map,
                )
                kernels["prefill_down_l2_ticket"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=self.prefill_block_M,
                    a_evict="evict_first",
                    slot_map=self.slot_map,
                )
            if self.tall_dispatch:
                kernels["tall_down_l2_ticket_l2"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=TALL_BLOCK_M,
                    a_evict=None,
                    persist_l2=False,
                    slot_map=self.slot_map,
                )
                kernels["tall_down_l2_ticket"] = prepare.call(
                    moe_w2_l2_ticket_band,
                    hidden,
                    inter,
                    topk=topk,
                    n_bands=l2_bands,
                    num_sms=num_sms,
                    block_M=TALL_BLOCK_M,
                    a_evict="evict_first",
                    persist_l2=False,
                    slot_map=self.slot_map,
                )
        if self.has_decode_1bit:
            # 3-stage unpacked FP4 TMA pipelining (60.3 KiB, 1 CTA/SM) hides
            # cold-LPDDR5X latency at every row count from 2 up. 2-stage unpacked
            # FP4 (41.0 KiB, 2 CTAs/SM) wins only at one row
            # (experiments/2026-12-24-candidate-90, over a cold L2).
            kernels["decode_w13_1bit"] = prepare.call(
                w13_fused_swiglu_1bit,
                2 * inter,
                hidden,
                topk=topk,
                block_M=self.decode_block_M,
                block_N=self.block_N,
                num_stages=self.num_stages,
                swiglu_limit=self.swiglu_limit,
                slot_map=self.slot_map,
                packed_b=False,
            )
            kernels["decode_w13_1bit_m1"] = prepare.call(
                w13_fused_swiglu_1bit,
                2 * inter,
                hidden,
                topk=topk,
                block_M=self.decode_block_M,
                block_N=self.block_N,
                num_stages=2,
                swiglu_limit=self.swiglu_limit,
                slot_map=self.slot_map,
                packed_b=False,
            )
            # Long-K TP1 (I=2304, 18 full 128-K blocks) benefits from 3-stage TMA
            # pipelining in w2_fused_combine_1bit (0 spills, 0-ULP); shorter-K ranks
            # (TP2..TP8) stay on 2 stages.
            w2_decode_stages = 3 if (inter >= 2048 and inter % 128 == 0) else 2
            kernels["decode_w2_1bit"] = prepare.call(
                w2_fused_combine_1bit,
                hidden,
                inter,
                topk=topk,
                block_M=self.decode_block_M,
                block_N=self.block_N,
                num_stages=w2_decode_stages,
                slot_map=self.slot_map,
            )
            mega_ctas = max(self._decode_num_sms, (3 * self._decode_num_sms) // 2)
            if self.has_mega_decode_1bit:
                kernels["decode_mega_1bit"] = prepare.call(
                    mega_decode_moe_1bit,
                    hidden,
                    inter,
                    topk=topk,
                    num_sms=mega_ctas,
                    w2_slabs_per_task=1,
                    swiglu_limit=self.swiglu_limit,
                    slot_map=self.slot_map,
                )
            from .roce_direct import (
                direct_spec_from_handle,
                tp_direct_handle,
                two_step_staging_spec,
            )

            roce_handle = tp_direct_handle()
            if roce_handle is not None:
                block_spec = two_step_staging_spec(roce_handle, hidden)
                if block_spec is not None:
                    kernels["decode_w2_1bit_roce_two_step"] = prepare.call(
                        w2_fused_combine_1bit_roce,
                        hidden,
                        inter,
                        block_spec,
                        topk=topk,
                        block_M=self.decode_block_M,
                        block_N=self.block_N,
                        num_stages=w2_decode_stages,
                        slot_map=self.slot_map,
                    )
                spec = direct_spec_from_handle(roce_handle)
                kernels["decode_w2_1bit_roce"] = prepare.call(
                    w2_fused_combine_1bit_roce,
                    hidden,
                    inter,
                    spec,
                    topk=topk,
                    block_M=self.decode_block_M,
                    block_N=self.block_N,
                    num_stages=w2_decode_stages,
                    slot_map=self.slot_map,
                )
                if self.has_mega_decode_1bit:
                    kernels["decode_mega_1bit_roce"] = prepare.call(
                        mega_decode_moe_1bit_roce,
                        hidden,
                        inter,
                        spec,
                        topk=topk,
                        num_sms=mega_ctas,
                        w2_slabs_per_task=1,
                        swiglu_limit=self.swiglu_limit,
                        slot_map=self.slot_map,
                    )
        return kernels

    def tile_height(self, rows: int) -> int:
        """The tile height of a call of ``rows`` tokens: 96-row ``tall_`` tiles from
        ``self.tall_min_rows`` (512; with a slot map 1,280) when enabled,
        ``prefill_block_M`` once ``rows * topk >= self.prefill_min_routes`` (1,536 tokens for V4.1's
        384 experts at top-6; with a slot map 192 and 568),
        ``block_M`` once ``rows * topk >= self.mid_min_routes`` (86 tokens for V4.1's
        warp-specialized 32-row W1/W3, else ``decode_block_M * num_experts``), else
        ``decode_block_M``."""
        routes = rows * self.topk
        if self.tall_dispatch and rows >= self.tall_min_rows:
            return TALL_BLOCK_M
        if routes >= self.prefill_min_routes:
            return self.prefill_block_M
        if routes >= self.mid_min_routes:
            return self.block_M
        return self.decode_block_M

    def _dispatch_for(self, rows: int, idx_dtype):
        """The dispatch plan of a call at its tile height."""
        height = self.tile_height(rows)
        if height == self.decode_block_M:
            return self.decode_dispatch[idx_dtype]
        if height == self.block_M:
            return self.dispatch[idx_dtype]
        if height == TALL_BLOCK_M and self.tall_dispatch:
            return self.tall_dispatch[idx_dtype]
        return self.prefill_dispatch[idx_dtype]

    def _kernels_for(self, rows: int):
        """The (gate/up, SwiGLU, down) kernels of a call at its tile height, its
        grouped GEMMs triggering late from ``self.late_trigger_rows`` rows."""
        height = self.tile_height(rows)
        if height != self.decode_block_M:
            if height == self.block_M:
                swiglu = None if self._has_swiglu_fusion() else self.mid_swiglu
                return self.mid_gate_up, swiglu, self.mid_down
            if height == TALL_BLOCK_M and self.tall_dispatch:
                return self.tall_gate_up, None, self.tall_down
            swiglu = None if self._has_swiglu_fusion() else self.prefill_swiglu
            return self.prefill_gate_up, swiglu, self.prefill_down
        if rows >= self.late_trigger_rows:
            swiglu = None if self._has_swiglu_fusion() else self.swiglu
            return self.late_gate_up, swiglu, self.late_down
        return self.gate_up, self.swiglu, self.down

    def declare_kernels(self) -> None:
        """Declare the grouped GEMMs, the fused SwiGLU and each reachable dispatch
        plan's kernels, stored on the plans once prepared."""

        def calls() -> list[prepare.TileLangCall]:
            out = _calls(self.kernels())
            for dispatch in self._dispatches():
                out.extend(_calls(dispatch.kernels()))
            if self.slot_map:
                from spark_ds41.tilelang.expert_offload import expert_offload_calls

                out.extend(expert_offload_calls())
            return out

        def bind() -> None:
            from .roce_direct import (
                direct_spec_from_handle,
                tp_direct_handle,
                two_step_staging_spec,
            )

            roce_handle = tp_direct_handle()
            self._decode_roce_spec = self._decode_roce_two_step_spec = None
            if roce_handle is not None:
                self._decode_roce_spec = direct_spec_from_handle(roce_handle)
                self._decode_roce_two_step_spec = two_step_staging_spec(
                    roce_handle, self.hidden
                )
            for name, kernel in _launch(self.kernels()).items():
                setattr(self, name, kernel)
            for dispatch in self._dispatches():
                dispatch.bind()
            if self.has_decode_1bit and torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
                self._ensure_decode_1bit_buffers(
                    self._default_decode_rows_cap(),
                    layout_tiles(3, self.topk, self.decode_block_M, self.num_experts),
                    dev,
                )

        prepare.declare(calls, bind=bind)

    def _default_decode_rows_cap(self) -> int:
        if self.block_M != self.decode_block_M:
            cap = max(1, (self.decode_block_M * self.num_experts - 1) // self.topk)
        else:
            cap = 1024
        if self.max_rows is not None:
            cap = min(cap, max(1, self.max_rows))
        return max(cap, 64)

    def _ensure_decode_1bit_buffers(
        self, rows: int, tiles: int, device: torch.device
    ) -> None:
        from vllm.v1.worker.workspace import retain_cuda_graph_capture_resource

        n_slabs = self.hidden // self.block_N
        if (
            self._decode_done_cnt is None
            or self._decode_done_cnt.device != device
            or self._decode_done_cnt.shape[0] < rows
        ):
            cap = max(rows, self._default_decode_rows_cap())
            self._decode_done_cnt = torch.zeros(
                (cap, n_slabs), dtype=torch.uint32, device=device
            )
        if self._decode_ctrl is None or self._decode_ctrl.device != device:
            self._decode_ctrl = torch.zeros((4,), dtype=torch.uint32, device=device)
        if self._decode_dummy_exc is None or self._decode_dummy_exc.device != device:
            self._decode_dummy_exc = torch.zeros(
                (1,), dtype=torch.uint32, device=device
            )
        if self.has_mega_decode_1bit:
            mega_tiles = layout_tiles(
                16, self.topk, self.decode_block_M, self.num_experts
            )
            need_mega = (
                self._decode_exp_done is None
                or self._decode_exp_done.device != device
                or (rows <= 16 and self._decode_exp_done.shape[0] < tiles)
            )
            if need_mega:
                tcap = max(tiles if rows <= 16 else 0, mega_tiles)
                self._decode_exp_done = torch.zeros(
                    (tcap,), dtype=torch.uint32, device=device
                )
                self._decode_ready_q = torch.zeros(
                    (tcap,), dtype=torch.uint32, device=device
                )
        retain_cuda_graph_capture_resource(
            (
                self._decode_done_cnt,
                self._decode_ctrl,
                self._decode_dummy_exc,
                self._decode_exp_done,
                self._decode_ready_q,
            )
        )

    def prepare_weight(
        self,
        w,
        scale,
        *,
        gate_up: bool | None = None,
    ):
        """One GEMM's ``(tiles, tails, codes, codes_2bit, narrow, base)``
        in ``overlay_byte_codes(tile_codes(...), tile_byte_codes(...), narrow)``
        and ``narrow_code_offsets(narrow)`` layout."""
        if gate_up is None:
            gate_up = (
                w.shape[1] == 2 * self.intermediate
                and w.shape[2] * 2 == self.hidden
            )
        fuse_interleave = bool(gate_up and self._has_swiglu_fusion())
        if fuse_interleave:
            scale = _interleave_gate_up_slabs(scale)
        if self.narrow_codes:
            codes, codes_2bit, narrow_offsets, base = encode_scale_codes_1bit(
                scale, 128
            )
        else:
            packed_codes, base = pack_scale_codes(scale)
            codes = tile_codes(packed_codes, self.block_N)
            codes_2bit = None
            narrow_offsets = None
            del packed_codes
        tiles, tails = tile_expert_weights(
            w.view(torch.int8), self.block_N, interleave_gate_up=fuse_interleave
        )
        return tiles, tails, codes, codes_2bit, narrow_offsets, base

    def prepare_weights(self, w13, w13_scale, w2, w2_scale):
        """Per GEMM ``(tiles, tails, codes, codes_2bit, narrow, base)``.

        ``tails`` is None unless the GEMM's K is 64 past a multiple of 128 (the
        down projection of TP4's 576-wide expert rows). ``codes`` and
        ``codes_2bit`` are ``overlay_byte_codes``' uint16 and uint8 views of one
        compact buffer: an expert whose every row has delta <= 3 is narrow and
        takes one ``[n_blocks * k_blocks, block_N]``-byte unit (four 2-bit deltas
        a byte, low bits first); a wide expert takes two units (its ``tile_codes``
        4-bit codes). ``narrow`` is ``narrow_code_offsets``' uint16
        ``(unit_base << 1) | is_narrow`` per expert. A narrow expert's GEMM loads
        ``codes_2bit``; a wide expert loads ``codes``.
        """
        return (
            self.prepare_weight(w13, w13_scale, gate_up=True),
            self.prepare_weight(w2, w2_scale, gate_up=False),
        )

    def workspace_specs(self, rows, idx_dtype=torch.int64):
        """One call's scratch, laid out for the call's tile height (``tile_height``):
        ``prefill_block_M`` tiles pad each expert's routes to more rows.

        When SwiGLU runs as a separate kernel (``not fused``), ``gate_up``'s BF16
        output ``h`` is consumed completely by ``swiglu`` (writing ``hq, h_sf``)
        before ``down`` writes its BF16 output ``y``, so ``h`` and ``y`` alias
        one contiguous BF16 slab of width ``max(hidden, 2 * inter)``.
        """
        dispatch = self._dispatch_for(rows, idx_dtype)
        layout_rows = dispatch.tiles(rows) * dispatch.block_M
        hidden, inter = self.hidden, self.intermediate
        fused = self._is_fused_rows(rows)
        stripped = self._uses_column_strips(rows)
        if stripped:
            bf16_cols = self.strip_cols if fused else max(self.strip_cols, 2 * inter)
            eff_strip_routes = (
                min(self.prefill_min_routes, self.tall_min_rows * self.topk)
                if self.tall_dispatch
                else self.prefill_min_routes
            )
            prev_unstripped_rows = (eff_strip_routes - 1) // self.topk
            if prev_unstripped_rows > 0:
                prev_u_dispatch = self._dispatch_for(prev_unstripped_rows, idx_dtype)
                if prev_u_dispatch.route_output:
                    prev_u_64_dispatch = (
                        self.dispatch[idx_dtype]
                        if self.tall_min_rows * self.topk <= self.prefill_min_routes
                        else self.prefill_dispatch[idx_dtype]
                    )
                    prev_u_64_rows = (
                        prev_u_64_dispatch.tiles(self.tall_min_rows - 1)
                        * prev_u_64_dispatch.block_M
                    )
                    prev_u_layout = max(
                        prev_unstripped_rows * self.topk, prev_u_64_rows
                    )
                else:
                    prev_u_layout = (
                        prev_u_dispatch.tiles(prev_unstripped_rows)
                        * prev_u_dispatch.block_M
                    )
                prev_u_cols = (
                    hidden
                    if self._is_fused_rows(prev_unstripped_rows)
                    else max(hidden, 2 * inter)
                )
                prev_unstripped_equiv = math.ceil(
                    prev_u_layout * prev_u_cols / bf16_cols
                )
            else:
                prev_unstripped_equiv = 0
            if dispatch.route_output:
                prev_dispatch = (
                    self.dispatch[idx_dtype]
                    if self.tall_min_rows * self.topk <= self.prefill_min_routes
                    else self.prefill_dispatch[idx_dtype]
                )
                prev_64_rows = (
                    prev_dispatch.tiles(self.tall_min_rows - 1) * prev_dispatch.block_M
                )
                bf16_rows = max(rows * self.topk, prev_64_rows, prev_unstripped_equiv)
            else:
                bf16_rows = max(layout_rows, prev_unstripped_equiv)
        else:
            bf16_cols = hidden if fused else max(hidden, 2 * inter)
            bf16_rows = layout_rows
            if dispatch.route_output:
                assert fused
                # Size the BF16 output buffer to also accommodate padded calls
                # right below the 96-row tiles' start.
                prev_dispatch = (
                    self.dispatch[idx_dtype]
                    if self.tall_min_rows * self.topk <= self.prefill_min_routes
                    else self.prefill_dispatch[idx_dtype]
                )
                prev_64_rows = (
                    prev_dispatch.tiles(self.tall_min_rows - 1) * prev_dispatch.block_M
                )
                bf16_rows = max(rows * self.topk, prev_64_rows)
        specs = [
            *dispatch.workspace_specs(rows),
            ((layout_rows, inter), torch.float8_e4m3fn),  # down input, MXFP8
            ((layout_rows, 4 * scale_words(inter)), torch.uint8),
            ((bf16_rows, bf16_cols), torch.bfloat16),  # down output (aliases gate/up output)
        ]
        if self.has_decode_1bit and rows <= DECODE_1BIT_MAX_ROWS:
            d_disp = self.decode_dispatch[idx_dtype]
            d_layout_rows = d_disp.tiles(rows) * self.decode_block_M
            d_specs = (
                *d_disp.workspace_specs(rows),
                ((d_layout_rows, inter), torch.float8_e4m3fn),
                ((d_layout_rows, 4 * scale_words(inter)), torch.uint8),
                ((rows * self.topk, hidden), torch.bfloat16),
            )
            need_bytes = workspace_bytes(d_specs)
            cur_bytes = workspace_bytes(specs)
            if need_bytes > cur_bytes:
                extra_elems = math.ceil((need_bytes - cur_bytes) / 2)
                bf16_rows += math.ceil(extra_elems / bf16_cols)
                specs[-1] = ((bf16_rows, bf16_cols), torch.bfloat16)
        if rows in self.prompt_tall_rows:
            extra = workspace_bytes(self._prompt_tall_specs(rows, idx_dtype))
            extra -= workspace_bytes(specs)
            if extra > 0:
                bf16_rows += math.ceil(extra / 2 / bf16_cols)
                specs[-1] = ((bf16_rows, bf16_cols), torch.bfloat16)
        return tuple(specs)

    def _prompt_tall_specs(self, rows, idx_dtype):
        """The scratch of ``prompt_tall_rows``' tiles; ``workspace_specs`` holds it too."""
        dispatch = self.tall_dispatch[idx_dtype]
        layout_rows = dispatch.tiles(rows) * dispatch.block_M
        return (
            *dispatch.workspace_specs(rows),
            ((layout_rows, self.intermediate), torch.float8_e4m3fn),
            ((layout_rows, 4 * scale_words(self.intermediate)), torch.uint8),
            ((rows * self.topk, self.strip_cols), torch.bfloat16),
        )

    def run(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        out,
        workspace=None,
        shared=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
        shared_span: tuple[int, int] | None = None,
        skip_shared: bool = False,
        direct_roce=None,
        scale_codes_1bit=None,
        defer_out=None,
        prompt_only: bool = False,
    ):
        """``out[t] = sum_k w[t, k] * down_e(swiglu(gate_up_e(x[t]))) (+ shared[t])``.

        ``e`` is the token's k-th expert. ``x`` is the tokens' MXFP8 rows, as their
        producer wrote them. ``weights`` comes from ``prepare_weights``;
        ``workspace`` is a byte buffer of at least
        ``workspace_bytes(workspace_specs(rows))``. ``shared`` (BF16 rows) is added
        to the FP32 sum before the one rounding to ``out``'s dtype; a callable
        ``shared`` is called just before the combine launch (it may wait for
        another stream) and returns those rows.

        With ``out`` None the combine is not launched: the result is
        ``combine(start, stop, rows_out)``, which writes the output's rows
        ``start:stop`` into ``rows_out`` (in the dtype ``out`` would have) with one
        launch, the same bits however the rows are split. When ``skip_shared`` is
        True, the combine skips adding ``shared`` and rounds routed outputs straight
        to BF16 so routed and shared partials reduce symmetrically. ``prompt_only`` says
        that no row belongs to a request that is already answering: such a call of
        ``self.prompt_tall_rows`` rows takes the 96-row tiles, with the same bits.
        """
        if scale_codes_1bit is not None:
            sc13, sc2 = scale_codes_1bit
        else:
            sc13 = getattr(weights[0], "scale_codes_1bit", None)
            sc2 = getattr(weights[1], "scale_codes_1bit", None)
            if sc13 is None and sc2 is None and self.narrow_codes:
                _, _, c13, c13_2, n13, b13 = weights[0]
                _, _, c2, c2_2, n2, b2 = weights[1]
                if (
                    c13_2 is not None
                    and n13 is not None
                    and c2_2 is not None
                    and n2 is not None
                ):
                    sc13 = (c13, c13_2, n13, b13)
                    sc2 = (c2, c2_2, n2, b2)
        rows = topk_ids.shape[0]
        if prompt_only and rows in self.prompt_tall_rows and out is not None:
            return self._run_stripped(
                x,
                topk_ids,
                topk_weights,
                weights,
                out,
                workspace=workspace,
                shared=None if skip_shared else shared,
                wait_w2=wait_w2,
                shared_span=shared_span,
                skip_shared=skip_shared,
                direct_roce=direct_roce,
                prompt_tall=True,
            )
        if (
            self.has_decode_1bit
            and out is not None
            and out.dtype == torch.bfloat16
            and wait_w2 is None
            and sc13 is not None
            and sc2 is not None
            and (
                self.tile_height(rows) == self.decode_block_M
                or rows <= self.decode_1bit_max_rows
            )
            and hasattr(self, "decode_w13_1bit")
        ):
            if not skip_shared and shared is None and out.dtype != self.out_dtype:
                raise AssertionError(
                    "only a shared input folds a wider combine into BF16"
                )
            return self._run_decode_1bit(
                x,
                topk_ids,
                topk_weights,
                weights,
                (sc13, sc2),
                out,
                workspace=workspace,
                shared=None if skip_shared else shared,
                direct_roce=None if skip_shared else direct_roce,
                expert_to_slot=expert_to_slot,
            )
        if self._uses_column_strips(rows):
            return self._run_stripped(
                x,
                topk_ids,
                topk_weights,
                weights,
                out,
                workspace=workspace,
                shared=None if skip_shared else shared,
                expert_to_slot=expert_to_slot,
                wait_w2=wait_w2,
                shared_span=shared_span,
                skip_shared=skip_shared,
                defer_out=defer_out,
            )
        dispatch, layout, y = self.run_routed(
            x,
            topk_ids,
            topk_weights,
            weights,
            workspace=workspace,
            expert_to_slot=expert_to_slot,
            wait_w2=wait_w2,
            rank_by_expert=not self._dispatch_for(rows, topk_ids.dtype).sort_descending,
        )
        if skip_shared:
            if out is not None:
                return dispatch.combine(
                    y, layout, out, shared=None, allow_unshared_fold=True
                )

            def combine(start, stop, rows_out):
                dispatch.combine(
                    y,
                    layout,
                    rows_out,
                    shared=None,
                    start=start,
                    stop=stop,
                    allow_unshared_fold=True,
                )

            return combine
        if callable(shared):
            shared = shared()
        if out is not None and shared is not None:
            from spark_ds41.model.kernels import wait_shared_rows

            wait_shared_rows()
        if direct_roce is not None and out is not None:
            return dispatch.combine(
                y, layout, out, shared=shared, direct_roce=direct_roce
            )
        if out is not None:
            return dispatch.combine(y, layout, out, shared=shared)

        if shared_span is None and isinstance(shared, torch.Tensor):
            from spark_ds41.model.moe import provided_local_sp_shared_span

            shared_span = provided_local_sp_shared_span(shared)

        if shared_span is not None:
            loc_start, loc_stop = shared_span

            def combine(start, stop, rows_out):
                if shared is not None and start >= loc_start and stop <= loc_stop:
                    dispatch.combine(
                        y,
                        layout,
                        rows_out,
                        shared=shared,
                        start=start,
                        stop=stop,
                        shared_offset=start - loc_start,
                    )
                else:
                    assert stop <= loc_start or start >= loc_stop, (
                        f"combine slice [{start}, {stop}) partially overlaps "
                        f"local shared span [{loc_start}, {loc_stop})"
                    )
                    dispatch.combine(
                        y,
                        layout,
                        rows_out,
                        shared=None,
                        start=start,
                        stop=stop,
                        allow_unshared_fold=True,
                    )

            return combine

        def combine(start, stop, rows_out):
            dispatch.combine(y, layout, rows_out, shared=shared, start=start, stop=stop)

        return combine

    def _run_decode_1bit(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        scale_codes_1bit,
        out,
        *,
        workspace=None,
        shared=None,
        direct_roce=None,
        expert_to_slot=None,
    ):
        rows = topk_ids.shape[0]
        if rows == 0:
            if callable(shared):
                shared()
            return out
        dispatch = self.decode_dispatch[topk_ids.dtype]
        disp_specs = dispatch.workspace_specs(rows)
        layout_rows = dispatch.tiles(rows) * self.decode_block_M
        specs = (
            *disp_specs,
            ((layout_rows, self.intermediate), torch.float8_e4m3fn),
            ((layout_rows, 4 * scale_words(self.intermediate)), torch.uint8),
            ((rows * self.topk, self.hidden), torch.bfloat16),
        )
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(disp_specs)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=not dispatch.sort_descending,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=not dispatch.sort_descending,
            )
        )
        order = layout["order"]
        tile_expert = layout["tile_expert"]
        route_pos = layout["route_pos"]
        layout_weights = layout["layout_weights"]
        hq, h_sf, hy = buffers[count:]
        h_words = h_sf.view(torch.uint32)
        x_vals = x.values[:rows]
        x_words = x.scales[:rows].view(torch.uint32)
        scratch = hy.view(rows, self.topk, self.hidden)
        tiles = tile_expert.shape[0]
        self._ensure_decode_1bit_buffers(rows, tiles, dev)
        done_cnt = self._decode_done_cnt[:rows]
        dummy_exc = self._decode_dummy_exc

        gate_up, down = weights
        b13 = gate_up[0]
        b2, bt2 = down[0], down[1]
        sfb13_1, exc_ptr13, exc_data13, base13_1 = scale_codes_1bit[0]
        sfb2_1, exc_ptr2, exc_data2, base2_1 = scale_codes_1bit[1]
        if exc_data13.numel() == 0:
            exc_data13 = dummy_exc
        if exc_data2.numel() == 0:
            exc_data2 = dummy_exc

        if (
            rows == 2
            and self.has_mega_decode_1bit
            and hasattr(self, "decode_mega_1bit")
        ):
            if callable(shared):
                shared = shared()
            has_sh = 1 if shared is not None else 0
            sh_buf = shared[:rows] if shared is not None else out[:rows]
            w2_tail_args = (bt2,) if bt2 is not None else ()
            if direct_roce is not None:
                from .roce_direct import direct_spec_from_handle

                spec = direct_spec_from_handle(direct_roce)
                mega_ctas = max(
                    self._decode_num_sms, (3 * self._decode_num_sms) // 2
                )
                bound_spec = getattr(self, "_decode_roce_spec", None)
                if bound_spec == spec and hasattr(self, "decode_mega_1bit_roce"):
                    mega_kernel = self.decode_mega_1bit_roce
                else:
                    mega_kernel = _roce_mega_1bit_kernel(
                        self.hidden,
                        self.intermediate,
                        spec,
                        self.topk,
                        mega_ctas,
                        1,
                        self.swiglu_limit,
                        slot_map=self.slot_map,
                    )
                mega_kernel(
                    x_vals,
                    x_words,
                    b13,
                    sfb13_1,
                    exc_ptr13,
                    exc_data13,
                    base13_1,
                    b2,
                    *w2_tail_args,
                    sfb2_1,
                    exc_ptr2,
                    exc_data2,
                    base2_1,
                    order,
                    tile_expert,
                    route_pos,
                    layout_weights,
                    layout["num_tiles"],
                    hq,
                    h_sf,
                    h_words,
                    scratch,
                    done_cnt,
                    self._decode_ctrl,
                    self._decode_exp_done[:tiles],
                    self._decode_ready_q[:tiles],
                    sh_buf,
                    has_sh,
                    direct_roce.counters,
                    int(direct_roce.region_base),
                    int(direct_roce.send_off),
                    int(direct_roce.ctrl_off),
                    int(direct_roce.slot_bytes),
                    int(direct_roce.stage_idx),
                    int(direct_roce.rung_idx),
                )
                return out
            mega_kernel = self.decode_mega_1bit
            mega_kernel(
                x_vals,
                x_words,
                b13,
                sfb13_1,
                exc_ptr13,
                exc_data13,
                base13_1,
                b2,
                *w2_tail_args,
                sfb2_1,
                exc_ptr2,
                exc_data2,
                base2_1,
                order,
                tile_expert,
                route_pos,
                layout_weights,
                layout["num_tiles"],
                hq,
                h_sf,
                h_words,
                scratch,
                done_cnt,
                self._decode_ctrl,
                self._decode_exp_done[:tiles],
                self._decode_ready_q[:tiles],
                sh_buf,
                out,
                has_sh,
            )
            return out

        w13_kernel = (
            self.decode_w13_1bit_m1
            if rows == 1 and hasattr(self, "decode_w13_1bit_m1")
            else self.decode_w13_1bit
        )
        w13_kernel(
            x_vals,
            x_words,
            b13,
            sfb13_1,
            exc_ptr13,
            exc_data13,
            base13_1,
            order,
            tile_expert,
            layout_weights,
            hq,
            h_sf,
        )
        if callable(shared):
            shared = shared()
        has_sh = 1 if shared is not None else 0
        sh_buf = shared[:rows] if shared is not None else out[:rows]
        w2_tail_args = (bt2,) if bt2 is not None else ()
        if direct_roce is not None:
            from .roce_direct import staging_spec

            spec = staging_spec(direct_roce)
            bound_spec = getattr(self, "_decode_roce_spec", None)
            if bound_spec == spec and hasattr(self, "decode_w2_1bit_roce"):
                w2_kernel = self.decode_w2_1bit_roce
            elif spec.part_tiles and spec == getattr(
                self, "_decode_roce_two_step_spec", None
            ):
                w2_kernel = self.decode_w2_1bit_roce_two_step
            else:
                w2_kernel = _roce_w2_1bit_kernel(
                    self.hidden,
                    self.intermediate,
                    spec,
                    self.topk,
                    self.decode_block_M,
                    self.block_N,
                    slot_map=self.slot_map,
                )
            w2_kernel(
                hq,
                h_words,
                b2,
                *w2_tail_args,
                sfb2_1,
                exc_ptr2,
                exc_data2,
                base2_1,
                order,
                tile_expert,
                route_pos,
                scratch,
                done_cnt,
                sh_buf,
                has_sh,
                direct_roce.counters,
                int(direct_roce.region_base),
                int(direct_roce.send_off),
                int(direct_roce.ctrl_off),
                int(direct_roce.slot_bytes),
                int(direct_roce.stage_idx),
                int(direct_roce.rung_idx),
                int(direct_roce.slice_idx) if spec.sliced else 0,
            )
            return out
        self.decode_w2_1bit(
            hq,
            h_words,
            b2,
            *w2_tail_args,
            sfb2_1,
            exc_ptr2,
            exc_data2,
            base2_1,
            order,
            tile_expert,
            route_pos,
            scratch,
            done_cnt,
            sh_buf,
            out,
            has_sh,
        )
        return out

    def _present_weight(self, w_tuple, device: torch.device):
        if (
            self.narrow_codes
            and len(w_tuple) >= 5
            and w_tuple[4] is not None
            and w_tuple[4].numel() == 0
        ):
            if self._decode_dummy_exc is None or self._decode_dummy_exc.device != device:
                self._decode_dummy_exc = torch.zeros(
                    (1,), dtype=torch.uint32, device=device
                )
            w_tuple = (*w_tuple[:4], self._decode_dummy_exc, *w_tuple[5:])
        return _present(w_tuple)

    def _l2_ticket_kernel_for(self, rows: int):
        if not self._has_l2_ticket_w2:
            return None
        # Keep A (hq) L2-resident while expected hq + BandFP32 fits GB10's
        # 24 MiB L2 (~23 MiB budget: rows <= 5383 on TP4 I=576, <= 4282 on
        # TP3 I=768, <= 1624 on TP1 I=2304); switch to evict_first (+ persist_l2
        # on tall) above to protect BandFP32.
        fits_l2 = (
            rows * (self.topk * self.intermediate + 1024) <= 23 * 1024 * 1024
        )
        height = self.tile_height(rows)
        if height == TALL_BLOCK_M and self.tall_dispatch:
            kname = (
                "tall_down_l2_ticket_l2" if fits_l2 else "tall_down_l2_ticket"
            )
            return getattr(
                self, kname, getattr(self, "tall_down_l2_ticket", None)
            )
        if height == self.prefill_block_M and self._has_prefill_tiles():
            kname = (
                "prefill_down_l2_ticket_l2"
                if fits_l2
                else "prefill_down_l2_ticket"
            )
            return getattr(
                self, kname, getattr(self, "prefill_down_l2_ticket", None)
            )
        if height == self.block_M and self._has_mid_tiles():
            return getattr(self, "mid_down_l2_ticket", None)
        if height == self.decode_block_M and rows * self.topk > _CHUNK:
            return getattr(self, "decode_down_l2_ticket", None)
        return None

    def _ensure_l2_ticket_buffers(
        self, rows: int, sub_bands: int, device: torch.device
    ):
        if self.slot_map:
            band_fp32, tickets = _slot_pool_ticket_buffers(
                max(rows, self.max_rows or 0), device
            )
        else:
            if (
                self._l2_band_fp32 is None
                or self._l2_band_fp32.shape[0] < rows
                or self._l2_band_fp32.device != device
            ):
                cap = max(rows, 12288)
                self._l2_band_fp32 = torch.empty(
                    (cap, 256), dtype=torch.float32, device=device
                )
                self._l2_tickets = torch.zeros(
                    (cap,), dtype=torch.uint32, device=device
                )
            band_fp32, tickets = self._l2_band_fp32, self._l2_tickets
        if (
            self._l2_work_ctrs is None
            or self._l2_work_ctrs.shape[0] < sub_bands
            or self._l2_work_ctrs.device != device
        ):
            self._l2_work_ctrs = torch.zeros(
                (sub_bands,), dtype=torch.uint32, device=device
            )
        return (
            band_fp32[:rows],
            tickets[:rows],
            self._l2_work_ctrs[:sub_bands],
        )

    def run_l2_ticket_direct(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        out,
        workspace=None,
        shared=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
    ):
        """Single-node (world_size == 1, n_bands == 1) fused L2-ticket W2 + combine
        writing directly into ``out`` with zero intermediate ``y`` write."""
        rows = topk_ids.shape[0]
        if rows == 0:
            if callable(shared):
                shared()
            return out
        l2_ticket_kernel = self._l2_ticket_kernel_for(rows)
        assert l2_ticket_kernel is not None and self._l2_ticket_bands == 1
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, _ = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=True,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], rank_by_expert=True
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        if swiglu_kernel is None:
            hq, h_sf, _ = buffers[count:]
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            hq, h_sf, hy = buffers[count:]
            layout_rows = hy.shape[0]
            h = hy.view(-1)[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        if callable(shared):
            shared = shared()
        has_sh = 1 if shared is not None else 0
        sh_buf = shared if shared is not None else out
        sub_bands = self.hidden // 256
        band_fp32, tickets, work_ctrs = self._ensure_l2_ticket_buffers(
            rows, sub_bands, dev
        )
        work_ctrs.zero_()
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        use_l2_persist = (
            self.tile_height(rows) == TALL_BLOCK_M
            and self.tall_dispatch
            and l2_ticket_kernel is getattr(self, "tall_down_l2_ticket", None)
        )
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        if use_l2_persist:
            _set_l2_persist_window(
                dev_idx,
                stream_ptr,
                band_fp32.data_ptr(),
                band_fp32.nbytes,
                True,
            )
        try:
            l2_ticket_kernel(
                hq,
                h_words,
                *dn_args,
                order,
                tile_expert,
                layout["num_tiles"],
                sh_buf,
                band_fp32,
                tickets,
                work_ctrs,
                out.unsqueeze(0),
                out,
                0,
                int(has_sh),
                0,
                1,
                int(rows),
                0,
            )
        finally:
            if use_l2_persist:
                _reset_l2_persist_window(dev_idx, stream_ptr)
        return out

    def _run_stripped(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        out,
        workspace=None,
        shared=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
        shared_span: tuple[int, int] | None = None,
        skip_shared: bool = False,
        defer_out=None,
        direct_roce=None,
        prompt_tall: bool = False,
    ):
        """Run dispatch + gate_up/SwiGLU once, then stream down + combine
        across ``self.num_strips`` disjoint hidden-column strips of width
        ``self.strip_cols``. With ``direct_roce`` each strip's sum goes into the
        network's send slot, the next rank's block first and this rank's own last."""
        rows = topk_ids.shape[0]
        tile_rows = self.tall_min_rows if prompt_tall else rows
        dispatch = self._dispatch_for(tile_rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(tile_rows)
        specs = (
            self._prompt_tall_specs(rows, topk_ids.dtype)
            if prompt_tall
            else self.workspace_specs(rows, topk_ids.dtype)
        )
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=not dispatch.sort_descending,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=not dispatch.sort_descending,
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        hq, h_sf, y_buf = buffers[count:]
        layout_rows = hq.shape[0]
        h_words = h_sf.view(torch.uint32)
        y_rows = rows * self.topk if dispatch.route_output else layout_rows
        if swiglu_kernel is None:
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
            y = y_buf.view(-1)[: y_rows * self.strip_cols].view(
                y_rows, self.strip_cols
            )
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.strip_cols].view(y_rows, self.strip_cols)
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        if out is not None:
            target = out
        elif defer_out is not None:
            target = defer_out
        else:
            target = torch.empty(
                (rows, self.hidden), dtype=self.out_dtype, device=dev
            )
        down_block_N = (
            self._tall_down_block_N if dispatch.route_output else self.block_N
        )
        strip_n_blocks = self.strip_cols // down_block_N
        first_strip = 0
        if direct_roce is not None:
            assert shared_span is None and not skip_shared
            first_strip = (int(direct_roce.rank) + 1) % self.num_strips
        for launched in range(self.num_strips):
            strip_idx = (first_strip + launched) % self.num_strips
            col_offset = strip_idx * self.strip_cols
            n_block_offset = strip_idx * strip_n_blocks
            down_kernel(
                hq,
                h_words,
                *dn_args,
                order,
                tile_expert,
                y,
                n_block_offset,
            )
            if launched == 0:
                if callable(shared):
                    shared = shared()
                if not skip_shared and shared is not None:
                    from spark_ds41.model.kernels import wait_shared_rows

                    wait_shared_rows()  # this combine is not deferred to the exchange
            if direct_roce is not None:
                dispatch.combine(
                    y,
                    layout,
                    target,
                    shared=shared,
                    direct_roce=direct_roce,
                    col_offset=col_offset,
                    last_strip=launched == self.num_strips - 1,
                )
            elif skip_shared:
                dispatch.combine(
                    y,
                    layout,
                    target,
                    shared=None,
                    allow_unshared_fold=True,
                    col_offset=col_offset,
                )
            elif shared_span is not None and shared is not None:
                span_start, span_stop = shared_span
                if span_start > 0:
                    dispatch.combine(
                        y,
                        layout,
                        target[:span_start],
                        shared=None,
                        start=0,
                        stop=span_start,
                        allow_unshared_fold=True,
                        col_offset=col_offset,
                    )
                if span_stop > span_start:
                    dispatch.combine(
                        y,
                        layout,
                        target[span_start:span_stop],
                        shared=shared,
                        start=span_start,
                        stop=span_stop,
                        shared_offset=0,
                        col_offset=col_offset,
                    )
                if span_stop < rows:
                    dispatch.combine(
                        y,
                        layout,
                        target[span_stop:],
                        shared=None,
                        start=span_stop,
                        stop=rows,
                        allow_unshared_fold=True,
                        col_offset=col_offset,
                    )
            else:
                dispatch.combine(
                    y,
                    layout,
                    target,
                    shared=shared,
                    col_offset=col_offset,
                )
        if out is not None:
            return out

        def combine(start, stop, rows_out):
            rows_out.copy_(target[start:stop])

        return combine

    def run_stripped_accumulate(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        accum_out,
        *,
        accumulate: bool = False,
        workspace=None,
        expert_to_slot=None,
        wait_w2=None,
    ):
        """Run one wave of a column-stripped slot-mapped prefill, streaming
        ``down`` + FP32 ``combine_accumulate`` across ``self.num_strips`` strips
        into ``accum_out`` (shape ``(rows, hidden)``, FP32)."""
        rows = topk_ids.shape[0]
        if not self._uses_column_strips(rows):
            raise ValueError(
                "run_stripped_accumulate requires a column-stripped prefill row count"
            )
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=not dispatch.sort_descending,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=not dispatch.sort_descending,
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        hq, h_sf, y_buf = buffers[count:]
        layout_rows = hq.shape[0]
        h_words = h_sf.view(torch.uint32)
        y_rows = rows * self.topk if dispatch.route_output else layout_rows
        if swiglu_kernel is None:
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
            y = y_buf.view(-1)[: y_rows * self.strip_cols].view(
                y_rows, self.strip_cols
            )
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.strip_cols].view(y_rows, self.strip_cols)
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_block_N = (
            self._tall_down_block_N if dispatch.route_output else self.block_N
        )
        strip_n_blocks = self.strip_cols // down_block_N
        for strip_idx in range(self.num_strips):
            col_offset = strip_idx * self.strip_cols
            n_block_offset = strip_idx * strip_n_blocks
            down_kernel(
                hq,
                h_words,
                *dn_args,
                order,
                tile_expert,
                y,
                n_block_offset,
            )
            dispatch.combine_accumulate(
                y,
                layout,
                accum_out,
                accumulate=accumulate,
                col_offset=col_offset,
            )
        return dispatch, layout

    def run_stripped_scatter(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        y_strips,
        scatter_fn,
        *,
        workspace=None,
        expert_to_slot=None,
        wait_w2=None,
    ):
        """Run one wave of a column-stripped slot-mapped prefill, streaming
        ``down`` across ``self.num_strips`` strips and scattering valid routes
        into ``y_strips[strip_idx]`` (shape ``(rows * topk, strip_cols)`` BF16)
        so a final ``combine(..., col_offset=...)`` reduces routes in exact
        ``k=0..topk-1`` slot order (strict 0-ULP bit-identical across arbitrary
        cache residency and wave splits)."""
        rows = topk_ids.shape[0]
        if not self._uses_column_strips(rows):
            raise ValueError(
                "run_stripped_scatter requires a column-stripped prefill row count"
            )
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=False,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=False,
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        hq, h_sf, y_buf = buffers[count:]
        layout_rows = hq.shape[0]
        h_words = h_sf.view(torch.uint32)
        y_rows = rows * self.topk if dispatch.route_output else layout_rows
        if swiglu_kernel is None:
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
            y = y_buf.view(-1)[: y_rows * self.strip_cols].view(
                y_rows, self.strip_cols
            )
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.strip_cols].view(y_rows, self.strip_cols)
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_block_N = (
            self._tall_down_block_N if dispatch.route_output else self.block_N
        )
        strip_n_blocks = self.strip_cols // down_block_N
        route_pos = layout["route_pos"]
        for strip_idx in range(self.num_strips):
            n_block_offset = strip_idx * strip_n_blocks
            down_kernel(
                hq,
                h_words,
                *dn_args,
                order,
                tile_expert,
                y,
                n_block_offset,
            )
            scatter_fn(y, route_pos, y_strips[strip_idx], self.strip_cols)
        return dispatch, layout

    def run_routed(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        workspace=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
        rank_by_expert: bool = False,
    ):
        """Run dispatch, gate_up/swiglu, and down without combining routes.

        Returns ``(dispatch, layout, y)`` where ``y`` holds the BF16 per-route
        down-projection rows addressed by ``layout["route_pos"]``.
        """
        rows = topk_ids.shape[0]
        if self._uses_column_strips(rows):
            raise ValueError(
                "column-stripped prefill calls stream down+combine per strip; "
                "use plan.run() instead of plan.run_routed()"
            )
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=rank_by_expert,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=rank_by_expert,
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        # The gather reads the live rows only; padding rows past them are not read.
        x_words = x.scales.view(torch.uint32)
        hq, h_sf, y_buf = buffers[count:]
        layout_rows = hq.shape[0]
        h_words = h_sf.view(torch.uint32)
        y_rows = rows * self.topk if dispatch.route_output else layout_rows
        if swiglu_kernel is None:
            y = y_buf[:y_rows]
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.hidden].view(y_rows, self.hidden)
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_kernel(hq, h_words, *dn_args, order, tile_expert, y)
        return dispatch, layout, y

    def run_banded(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        workspace=None,
        *,
        bands: int | None = None,
        expert_to_slot=None,
        wait_w2=None,
        shared=None,
    ):
        """Run dispatch and gate_up/swiglu once, then return ``run_band(band_idx)``
        which runs W2 for column band ``band_idx`` (width ``hidden // bands``) and
        returns ``combine_band(start, stop, rows_out)`` writing BF16 (folding
        ``shared[:, band_idx*band_h:(band_idx+1)*band_h]`` in FP32 when given)."""
        if bands is None:
            bands = self._default_bands
        assert bands == self._default_bands and self.can_run_banded(
            int(topk_ids.shape[0]), bands
        )
        rows = topk_ids.shape[0]
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        height = self.tile_height(rows)
        gate_up_kernel, swiglu_kernel, _ = self._kernels_for(rows)
        if height == TALL_BLOCK_M and self.tall_dispatch:
            down_banded = self.tall_down_banded
        elif height == self.prefill_block_M and self._has_prefill_tiles():
            down_banded = self.prefill_down_banded
        elif height == self.block_M and self._has_mid_tiles():
            down_banded = self.mid_down_banded
        else:
            down_banded = self.decode_down_banded
        combine_kernel = self.banded_combine
        combine_shared_kernel = getattr(self, "banded_combine_shared", None)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=x.values.device
            )
        dev = x.values.device
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        gu_args = self._present_weight(gate_up, dev)
        dn_args = self._present_weight(down, dev)
        l2_ticket_kernel = (
            self._l2_ticket_kernel_for(rows)
            if self._l2_ticket_bands == bands
            else None
        )
        use_l2_ticket = l2_ticket_kernel is not None
        layout = (
            dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                expert_to_slot=expert_to_slot,
                rank_by_expert=use_l2_ticket,
            )
            if self.slot_map
            else dispatch.dispatch(
                topk_ids,
                topk_weights,
                buffers[:count],
                rank_by_expert=use_l2_ticket,
            )
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        hq, h_sf, y_buf = buffers[count:]
        layout_rows = hq.shape[0]
        h_words = h_sf.view(torch.uint32)
        y_rows = rows * self.topk if dispatch.route_output else layout_rows
        if swiglu_kernel is None:
            gate_up_kernel(
                x.values,
                x_words,
                *gu_args,
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            gate_up_kernel(x.values, x_words, *gu_args, order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        if callable(shared):
            shared = shared()
        band_h = self.hidden // bands
        y_band = y_buf.view(-1)[: y_rows * band_h].view(y_rows, band_h)
        down_args = dn_args
        route_pos = layout["route_pos"]
        weights_view = layout["layout_weights"][: rows * self.topk].view(
            rows, self.topk
        )

        def run_band(band_idx: int):
            down_banded(
                hq, h_words, *down_args, order, tile_expert, y_band, int(band_idx)
            )

            def combine_band(start: int, stop: int, rows_out: torch.Tensor) -> None:
                if shared is not None:
                    assert combine_shared_kernel is not None
                    combine_shared_kernel(
                        y_band,
                        route_pos[start:stop],
                        weights_view[start:stop],
                        shared[start:stop],
                        rows_out,
                        int(band_idx),
                    )
                else:
                    combine_kernel(
                        y_band,
                        route_pos[start:stop],
                        weights_view[start:stop],
                        y_band,
                        rows_out,
                    )

            return combine_band

        if l2_ticket_kernel is not None:
            sub_bands = band_h // 256
            band_fp32, tickets, work_ctrs = self._ensure_l2_ticket_buffers(
                rows, bands * sub_bands, dev
            )
            num_tiles_t = layout["num_tiles"]
            has_sh = 1 if shared is not None else 0
            # When shared is None the kernel never reads it; pass any BF16 tensor
            # of shape (rows, hidden) or dummy slice matching Shared's symbolic dim.
            sh_buf = (
                shared
                if shared is not None
                else (
                    y_buf.view(-1)[: rows * self.hidden].view(rows, self.hidden)
                    if y_buf.numel() >= rows * self.hidden
                    else torch.empty(
                        (rows, self.hidden), dtype=y_buf.dtype, device=dev
                    )
                )
            )

            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            use_l2_persist = (
                height == TALL_BLOCK_M
                and self.tall_dispatch
                and l2_ticket_kernel is getattr(self, "tall_down_l2_ticket", None)
            )

            def run_band_direct(
                band_idx: int,
                send_buf: torch.Tensor,
                recv_self: torch.Tensor,
                self_rank: int,
                world_size: int,
                local_rows: int,
                ab_remap: int | bool,
            ) -> None:
                if band_idx == 0:
                    work_ctrs.zero_()
                stream_ptr = torch.cuda.current_stream(dev).cuda_stream
                if use_l2_persist and band_idx == 0:
                    _set_l2_persist_window(
                        dev_idx,
                        stream_ptr,
                        band_fp32.data_ptr(),
                        band_fp32.nbytes,
                        True,
                    )
                try:
                    l2_ticket_kernel(
                        hq,
                        h_words,
                        *down_args,
                        order,
                        tile_expert,
                        num_tiles_t,
                        sh_buf,
                        band_fp32,
                        tickets,
                        work_ctrs,
                        send_buf,
                        recv_self,
                        int(band_idx),
                        int(has_sh),
                        int(self_rank),
                        int(world_size),
                        int(local_rows),
                        int(ab_remap),
                    )
                except Exception:
                    if use_l2_persist:
                        _reset_l2_persist_window(dev_idx, stream_ptr)
                    raise
                if use_l2_persist and band_idx == bands - 1:
                    _reset_l2_persist_window(dev_idx, stream_ptr)

            run_band._sp_banded_direct = run_band_direct

        return run_band


def _present(weights):
    """A GEMM's weight arguments: the tiles, the K tails when it has them, the scale
    codes and the row bases.

    ``prepare_weights`` returns ``(tiles, tails, codes, codes_2bit, narrow, base)``.
    The kernel loads ``codes_2bit`` for an expert whose ``narrow`` flag is 1 and
    ``codes`` otherwise.
    """
    return tuple(w for w in weights if w is not None)
