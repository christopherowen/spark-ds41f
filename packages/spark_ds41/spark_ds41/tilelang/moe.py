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
    narrow_code_offsets,
    overlay_byte_codes,
    pack_expert_scale_codes,
    tile_byte_codes,
)

# Routes handled by one CTA of the dispatch kernels.
_CHUNK = 512
# Once a call's gate/up grouped GEMM spans at least this many worst-case SM waves
# (``rows * topk * ceil(2 * intermediate / block_N) >= LATE_TRIGGER_WAVES * num_sms``),
# early PDL trigger starves the concurrent shared-expert down GEMM on the aux stream
# more than it saves on the routed chain, and fused SwiGLU + late PDL trigger wins
# under multi-layer cold-L2 (8 rows on TP3 target, 11 on TP4, 16 on TP6 / TP3 drafter).
LATE_TRIGGER_WAVES = 28
LATE_TRIGGER_ROWS = 16
TALL_PREFILL_ROWS = 8192
TALL_BLOCK_M = 128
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
    ):
        """From per-expert route counts: padded offsets, tile map and padding rows."""
        padded = T.alloc_var(T.int32)
        val = T.alloc_var(T.int32)
        prior = T.alloc_var(T.int32)
        w_val = T.alloc_var(T.int32)
        warp_base = T.alloc_var(T.int32)
        offset = T.alloc_var(T.int32)
        used_tiles = T.alloc_var(T.int32)
        slot = T.alloc_var(T.int32)
        lane = tx % 32
        warp = tx // 32
        padded = T.if_then_else(
            tx < num_experts, T.ceildiv(count, block_M) * block_M, 0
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
            ExpertCount[tx] = count
            ExpertOffset[tx] = offset
            Psum[tx] = offset + count
            for i in T.serial(padded - count):
                Order[offset + count + i] = -1
                LayoutWeights[offset + count + i] = 0
            slot = ExpertToSlot[tx] if ExpertToSlot is not None else tx
            for t in T.serial(padded // block_M):
                TileExpert[offset // block_M + t] = slot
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
):
    """Build one dispatch kernel.

    ``part="fused"`` handles up to ``threads`` routes in one CTA. Larger batches
    run ``"count"`` (per-chunk ranks and counts), ``"layout"`` (offsets and the
    tile map) and ``"scatter"`` (positions). With ``slot_map=True``, ``TileExpert``
    stores ``ExpertToSlot[expert]`` so grouped GEMMs index physical expert slots.
    With ``route_output=True`` on ``"scatter"``, ``RoutePos`` records compact
    route indices ``r`` while ``Order`` keeps the padded layout for both GEMMs.
    """
    assert not route_output or (part == "scatter" and not slot_map)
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
                    if expert >= 0:
                        if ExpertToSlot is not None:
                            if ExpertToSlot[expert] >= 0:
                                Order[scan[expert] + rank] = tx
                                LayoutWeights[scan[expert] + rank] = TopkWeights[
                                    tx // topk, tx % topk
                                ]
                                RoutePos[tx // topk, tx % topk] = scan[expert] + rank
                            else:
                                Order[scan[expert] + rank] = -1
                                LayoutWeights[scan[expert] + rank] = 0
                                RoutePos[tx // topk, tx % topk] = -1
                        else:
                            Order[scan[expert] + rank] = tx
                            LayoutWeights[scan[expert] + rank] = TopkWeights[
                                tx // topk, tx % topk
                            ]
                            RoutePos[tx // topk, tx % topk] = scan[expert] + rank
                    else:
                        RoutePos[tx // topk, tx % topk] = -1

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
        with T.Kernel(chunks, threads=threads) as c:
            pdl.chain()
            tx = T.get_thread_binding()
            expert = T.alloc_var(T.int32)
            r = c * threads + tx
            if r < rows * topk:
                expert = T.cast(TopkIdx[r // topk, r % topk], T.int32)
                if expert >= 0:
                    pos = ExpertOffset[expert] + ChunkCount[c, expert] + Rank[r]
                    Order[pos] = r
                    LayoutWeights[pos] = TopkWeights[r // topk, r % topk]
                    # Order still feeds both padded matrix multiplies; only the
                    # down projection's output destination moves to route order.
                    RoutePos[r // topk, r % topk] = r if route_output else pos
                else:
                    RoutePos[r // topk, r % topk] = -1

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
    strip_hidden: int | None = None,
    accumulate: bool = False,
    packed_out: bool = False,
):
    """``Out[t] = sum_k [Weights[t, k] *] Y[RoutePos[t, k]] (+ Shared[t])``.

    FP32 in slot order; ``out_dtype`` out (FP32 keeps the routes' sum unrounded
    until the rank's partial, shared expert included, rounds once).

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
    if packed_out:
        assert strip_hidden is not None and not accumulate, (
            "packed_out=True requires strip_hidden and accumulate=False"
        )
    rows, layout_rows = T.dynamic("rows, layout_rows")
    shared_rows = T.dynamic("shared_rows")  # rows with a shared input; any otherwise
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
                out_col_base = 0 if packed_out else col_offset
                for d in T.Parallel(block_D):
                    if shared:
                        Out[row, out_col_base + bd * block_D + d] = T.cast(
                            acc[d] + T.cast(sv[d], T.float32), out_dtype
                        )
                    else:
                        Out[row, out_col_base + bd * block_D + d] = T.cast(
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
        out_cols = strip_hidden if packed_out else hidden

        @T.prim_func
        def moe_combine(
            Y: T.Tensor([layout_rows, strip_hidden], T.bfloat16),
            RoutePos: T.Tensor([rows, topk], T.int32),
            Weights: T.Tensor([rows, topk], T.float32),
            Shared: T.Tensor([shared_rows, shared_cols], T.bfloat16),
            Out: T.Tensor([rows, out_cols], out_dtype),
            col_offset: T.int32,
        ):
            combine_body(Y, RoutePos, Weights, Shared, Out, col_offset)

    return moe_combine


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
        assert not route_output or (not slot_map and min_routes > _CHUNK)
        self.weighted = weighted
        self.slot_map = slot_map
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
                )
                if self.slot_map and part in ("fused", "layout")
                else prepare.call(
                    moe_dispatch_v41, num_experts, topk, block_M, part, tl_idx
                )
            )
            for part in parts
        }
        if self.route_output:
            kernels["scatter"] = prepare.call(
                moe_dispatch_v41,
                num_experts,
                topk,
                block_M,
                "scatter",
                tl_idx,
                route_output=True,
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
        if self.strip_hidden is not None and not self.slot_map:
            kernels["packed_combine_kernels"] = {
                (s, w): prepare.call(
                    moe_combine_v41,
                    hidden,
                    topk,
                    s,
                    w,
                    out_dtype=tl_out,
                    strip_hidden=self.strip_hidden,
                    packed_out=True,
                )
                for s in (False, True)
                for w in weights
            }
            kernels["packed_fold_kernels"] = (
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
                        strip_hidden=self.strip_hidden,
                        packed_out=True,
                    )
                    for w in weights
                }
            )
        else:
            kernels["packed_combine_kernels"] = {}
            kernels["packed_fold_kernels"] = {}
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

    def dispatch(self, topk_idx, topk_weights, workspace, expert_to_slot=None):
        """Lay the routes out by expert in ``workspace`` (from ``workspace_specs``).

        Returns the named layout.
        """
        rows = topk_idx.shape[0]
        layout = dict(zip(self._LAYOUT, workspace))
        slot_args = (expert_to_slot,) if self.slot_map else ()
        if self.slot_map and expert_to_slot is None:
            raise ValueError("slot_map dispatch requires expert_to_slot")
        if rows * self.topk <= _CHUNK:
            self.fused(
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
            self.scatter(
                topk_idx,
                topk_weights,
                chunk_count,
                rank,
                layout["expert_offset"],
                layout["order"],
                layout["layout_weights"],
                layout["route_pos"],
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
        col_offset: int = 0,
        packed_out: bool = False,
    ):
        """Sum each token's expert outputs into ``out``: tokens ``start:stop`` (every
        token by default) into ``out``'s rows.

        Pass ``topk_weights`` only if the experts did not apply them. A BF16 ``out``
        of a plan with a wider output dtype takes ``shared``: the routes' FP32 sum
        plus the shared output, rounded once. A token's sum reads only its own
        routes, so its row has the same bits however the tokens are split.
        """
        route_pos = layout["route_pos"]
        rows = route_pos.shape[0]
        stop = rows if stop is None else stop
        weights = (
            layout["layout_weights"][: rows * self.topk].view(rows, self.topk)
            if topk_weights is None
            else topk_weights
        )
        if packed_out and self.strip_hidden is None:
            raise ValueError("packed_out combine requires a stripped plan")
        if out.dtype != self.out_dtype:
            assert out.dtype == torch.bfloat16 and shared is not None, (
                "only a shared input folds a wider combine into BF16"
            )
            kernels_map = (
                self.packed_fold_kernels if packed_out else self.fold_kernels
            )
            kernel = kernels_map[topk_weights is not None]
        else:
            kernels_map = (
                self.packed_combine_kernels if packed_out else self.combine_kernels
            )
            kernel = kernels_map[(shared is not None, topk_weights is not None)]
        # Without a shared input the kernel never reads it: any BF16 rows do.
        strip_args = (col_offset,) if self.strip_hidden is not None else ()
        kernel(
            y,
            route_pos[start:stop],
            weights[start:stop],
            y if shared is None else shared[start:stop],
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
    const float* __restrict__ Weights,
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
  #pragma unroll
  for (int row_iter = 0; row_iter < BLOCK_M / ROW_STEP; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + w_off;
    if (rows_shared[ep_i] < 0) {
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
    if strip_N is not None:
        assert not gather and not fuse_swiglu, (
            "strip_N is only supported for down GEMMs"
        )
        assert 0 < strip_N < N and strip_N % block_N == 0 and N % strip_N == 0, (
            f"strip_N={strip_N} must strictly divide N={N} and be a multiple of block_N={block_N}"
        )
    out_N = N if strip_N is None else strip_N
    out_n_blocks = out_N // block_N
    if fuse_swiglu:
        assert gather and trigger_after_loop and block_N == 128
        assert coded_scales and narrow_codes
        assert threads % 64 == 0 and block_M % (threads // 64) == 0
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
    bt_copies = tilelang.cdiv(block_N * tail_groups, threads)
    stages = num_stages
    assert stages >= 2
    n_blocks = N // block_N
    code_rows = (
        T.dynamic("code_rows") if narrow_codes else num_experts * n_blocks * k_blocks
    )
    b_shape = (num_experts * n_blocks * k_full, block_N, block_K)
    bt_shape = (num_experts * n_blocks, block_N, tail // 2)
    code_chunks = block_N * 2 // 16  # 16-byte copies of one stage's 4-bit codes
    # A narrow expert's code is one uint8 a row (four 2-bit deltas), half the bytes.
    code_chunks8 = block_N // 16
    assert not coded_scales or (block_N % 8 == 0 and code_chunks <= threads)
    assert not narrow_codes or (
        coded_scales and block_N % 16 == 0 and code_chunks8 <= threads
    )
    warp0_coded_sfb = coded_scales and code_chunks <= 32
    sfb_stride = 32 if warp0_coded_sfb else threads
    sfb_copies = tilelang.cdiv(block_N, sfb_stride)

    @T.macro
    def tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s):
        """Issue one full-K TMA weight tile load into stage s."""
        tile = (expert * n_blocks + bx) * k_full + ko
        T.tma_copy(
            B[tile : tile + 1, 0:block_N, 0:block_K],
            B_shared[s : s + 1, :, :],
            barrier=loaded[s],
            eviction_policy=eviction_policy,
        )
        if tx < 32:
            T.barrier_arrive(loaded[s])

    @T.macro
    def load_weight_cp_async(BT, SFB, B_shared, SFB_shared, expert, bx, tx, ko,
                             s, SFB8, SFC8, Narrow_flag=None, code_base=None,
                             max_ko=-1):  # fmt: skip
        """Stage s <- K block ko tail weight bytes (if any) and scale words/codes."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if not always_full:
            # The tail exists at trace time (BT); its block is chosen on device.
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    for c in T.unroll(bt_copies):
                        e = c * threads + tx
                        if e < block_N * tail_groups:
                            n = e // tail_groups
                            g = e % tail_groups
                            T.ptx_cp_async(
                                T.access_ptr(B_shared[s, n, g * 16], "w", 8),
                                T.access_ptr(
                                    BT[expert * n_blocks + bx, n, g * 8], "r", 8
                                ),
                                8,
                            )
        if coded_scales:
            # SFB_shared is this stage's 4-bit codes; the words are expanded later.
            # A narrow expert loads half as many bytes: one uint8 a row. The
            # expert is one per CTA, so the branch is uniform across the block.
            if narrow_codes:
                if Narrow_flag != 0:
                    if tx < code_chunks8:
                        T.ptx_cp_async(
                            T.access_ptr(SFC8[s, tx * 16], "w", 16),
                            T.access_ptr(SFB8[code_base + ko, tx * 16], "r", 16),
                            16,  # elements: sixteen 1-byte codes
                        )
                else:
                    if tx < code_chunks:
                        T.ptx_cp_async(
                            T.access_ptr(SFB_shared[s, tx * 8], "w", 8),
                            T.access_ptr(
                                SFB[
                                    code_base + 2 * ko + tx // code_chunks8,
                                    (tx % code_chunks8) * 8,
                                ],
                                "r",
                                8,
                            ),
                            8,  # elements: eight 2-byte codes, one 16-byte copy
                        )
            else:
                row = (expert * n_blocks + bx) * k_blocks + ko
                if tx < code_chunks:
                    T.ptx_cp_async(
                        T.access_ptr(SFB_shared[s, tx * 8], "w", 8),
                        T.access_ptr(SFB[row, tx * 8], "r", 8),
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
    def load_weight_tile(B, BT, SFB, B_shared, SFB_shared, loaded, expert, bx,
                         tx, ko, s, SFB8, SFC8, Narrow_flag=None, code_base=None,
                         max_ko=-1):  # fmt: skip
        """Stage s <- K block ko weight tile and expert scale words/codes."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if always_full:
            tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s)
        else:
            if ko < k_full:
                tma_weight_tile(B, B_shared, loaded, expert, bx, tx, ko, s)
        load_weight_cp_async(
            BT, SFB, B_shared, SFB_shared, expert, bx, tx, ko, s, SFB8, SFC8,
            Narrow_flag, code_base, max_ko,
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
    def load_k_tile(A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, ko, s, Narrow_flag, code_base, max_ko):  # fmt: skip
        """Dispatch weight/activation/scale staging for full or narrow-code tiles."""
        if narrow_codes:
            load_weight_tile(
                B, BT, SFB, B_shared, sf_dest, loaded, expert, bx, tx, ko, s,
                SFB8, SFC8, Narrow_flag, code_base, max_ko,
            )
        else:
            load_weight_tile(
                B, BT, SFB, B_shared, sf_dest, loaded, expert, bx, tx, ko, s,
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
    def k_step(A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared, B_shared,
               SFA_shared, SFB_shared, sf_dest, base_words, a_row, sfa_row,
               loaded, expert, bx, tx, C_local, Narrow_flag, code_base,
               ko, s, phase, nxt_s, do_load, max_ko):  # fmt: skip
        """Execute one K-loop pipeline step with compile-time stage and phase."""
        # The stage loaded next was last read by iteration ko - 1.
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, nxt, nxt_s, Narrow_flag, code_base, max_nxt,
                )
            else:
                if nxt < k_blocks:
                    load_k_tile(
                        A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                        SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                        loaded, expert, bx, tx, nxt, nxt_s, Narrow_flag,
                        code_base, max_nxt,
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
        if warp0_coded_sfb:
            # Only Warp 0 issued cp.async into SFC8 / SFC_shared, so a warp
            # barrier orders those copies before Warp 0 expands SFB_shared, and
            # one CTA barrier below publishes A_shared, SFA_shared, BT, and
            # SFB_shared together.
            if tx < 32:
                T.sync_warp()
                for c in T.unroll(sfb_copies):
                    j = c * 32 + tx
                    if block_N % 32 == 0 or j < block_N:
                        if narrow_codes:
                            if Narrow_flag != 0:
                                code8 = T.cast(SFC8[s, j], T.uint32)
                                SFB_shared[s, j, 0] = (
                                    (code8 & T.uint32(0x3))
                                    | ((code8 >> 2) & T.uint32(0x3)) << 8
                                    | ((code8 >> 4) & T.uint32(0x3)) << 16
                                    | ((code8 >> 6) & T.uint32(0x3)) << 24
                                ) + base_words[c]
                            else:
                                expand_wide_sfb(
                                    SFC_shared, SFB_shared, base_words[c], s, j
                                )
                        else:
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
                    if narrow_codes:
                        if Narrow_flag != 0:
                            code8 = T.cast(SFC8[s, j], T.uint32)
                            SFB_shared[s, j, 0] = (
                                (code8 & T.uint32(0x3))
                                | ((code8 >> 2) & T.uint32(0x3)) << 8
                                | ((code8 >> 4) & T.uint32(0x3)) << 16
                                | ((code8 >> 6) & T.uint32(0x3)) << 24
                            ) + base_words[c]
                        else:
                            expand_wide_sfb(
                                SFC_shared, SFB_shared, base_words[c], s, j
                            )
                    else:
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
        n_block_offset=0,
    ):
        with T.Kernel(out_n_blocks, tiles, threads=threads) as (bx, t):
            if fuse_swiglu:
                T.import_source(_FUSED_SWIGLU_EPILOGUE_HEADER)
            if swizzle_panel > 0:
                T.use_swizzle(panel_size=swizzle_panel)
            w_bx = bx if strip_N is None else bx + n_block_offset
            if gather:
                if trigger_after_loop:
                    pdl.wait()
                else:
                    pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K), T.float4_e2m1_unpacked
            )
            C_shared = (
                T.alloc_shared((block_M, block_N), T.bfloat16) if fuse_swiglu else None
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            # The coded path's codes and per-row base words; the uncoded path
            # allocates neither.
            SFC_shared = (
                T.alloc_shared((stages, block_N), T.uint16) if coded_scales else None
            )
            # One uint8 a row for a narrow expert's 2-bit codes. Unused when
            # narrow_codes is off, so that kernel does not allocate it.
            SFC8 = (
                T.alloc_shared((stages, block_N), T.uint8) if narrow_codes else None
            )
            base_words = (
                T.alloc_local((sfb_copies,), T.uint32) if coded_scales else None
            )
            code_base = T.alloc_var(T.int32) if narrow_codes else None
            Narrow_flag = T.alloc_var(T.int32) if narrow_codes else None
            rows_shared = T.alloc_shared((block_M,), T.int32)
            a_row = T.alloc_local((a_copies,), T.int32)
            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            tx = T.get_thread_binding()

            route_reg = T.alloc_var(T.int32)
            expert = TileExpert[t]
            if expert < 0:
                T.thread_return()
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
            if coded_scales:
                if warp0_coded_sfb:
                    if tx < 32:
                        for c in T.unroll(sfb_copies):
                            j = c * 32 + tx
                            if block_N % 32 == 0 or j < block_N:
                                base_words[c] = T.cast(
                                    SFBase[expert, w_bx * block_N + j], T.uint32
                                ) * T.uint32(0x01010101)
                else:
                    for c in T.unroll(sfb_copies):
                        j = c * threads + tx
                        if j < block_N:
                            base_words[c] = T.cast(
                                SFBase[expert, w_bx * block_N + j], T.uint32
                            ) * T.uint32(0x01010101)
                if narrow_codes:
                    code_base = T.cast(Narrow[expert], T.int32)
                    Narrow_flag = code_base & 1
                    code_base = (
                        (code_base >> 1) * n_blocks
                        + w_bx * (2 - Narrow_flag)
                    ) * k_blocks
            # Allocating the stage barriers after the TileExpert early return
            # keeps empty CTAs free of barrier initialization and synchronization,
            # while the barrier-init sync publishes rows_shared in one barrier.
            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                sf_dest = SFC_shared if coded_scales else SFB_shared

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
                                        B, BT, SFB, B_shared, sf_dest, loaded,
                                        expert, w_bx, tx, p, p, SFB8, SFC8,
                                        Narrow_flag, code_base, p,
                                    )
                                else:
                                    load_weight_tile(
                                        B, BT, SFB, B_shared, sf_dest, loaded,
                                        expert, w_bx, tx, p, p, SFB, SFB_shared,
                                        max_ko=p,
                                    )
                            elif p < k_full:
                                tma_weight_tile(
                                    B, B_shared, loaded, expert, w_bx, tx, p, p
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
                                        BT, SFB, B_shared, sf_dest, expert, w_bx,
                                        tx, p, p, SFB8, SFC8, Narrow_flag,
                                        code_base, p,
                                    )
                                else:
                                    load_weight_cp_async(
                                        BT, SFB, B_shared, sf_dest, expert, w_bx,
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
                                A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                                SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                                loaded, expert, w_bx, tx, p, p, Narrow_flag,
                                code_base, p,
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
                                A_shared, B_shared, SFA_shared, SFB_shared,
                                sf_dest, base_words, a_row, sfa_row, loaded,
                                expert, w_bx, tx, C_local, Narrow_flag, code_base,
                                ko, ko_inner % stages, ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared,
                        B_shared, SFA_shared, SFB_shared, sf_dest, base_words,
                        a_row, sfa_row, loaded, expert, w_bx, tx, C_local,
                        Narrow_flag, code_base, ko, ko % stages,
                        (ko // stages) % 2, (ko + stages - 1) % stages,
                        ko + stages - 1 < k_blocks, ko,
                    )
                if trigger_after_loop:
                    pdl.trigger()
                if fuse_swiglu:
                    T.sync_threads()
                    for i, j in T.Parallel(block_M, block_N):
                        if rows_shared[i] >= 0:
                            C_shared[i, j] = T.cast(C_local[i, j], T.bfloat16)
                    T.sync_threads()
                    row_step = threads // 64
                    has_limit = "true" if swiglu_limit is not None else "false"
                    limit_arg = T.float32(
                        swiglu_limit if swiglu_limit is not None else 0.0
                    )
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
                else:
                    # Only real rows are stored; padding rows of the layout stay untouched.
                    for i, j in T.Parallel(block_M, block_N):
                        if rows_shared[i] >= 0:
                            dest = (
                                Order[t * block_M + i]
                                if route_output
                                else t * block_M + i
                            )
                            C[dest, bx * block_N + j] = C_local[i, j]


    output_rows = T.dynamic("output_rows") if route_output else tiles * block_M
    sfb_spec = (
        T.Tensor((code_rows, block_N // 2), T.uint16)
        if narrow_codes
        else T.Tensor((num_experts * n_blocks * k_blocks, block_N), T.uint16)
        if coded_scales
        else T.Tensor((num_experts, N, sf_words), T.uint32)
    )
    base_spec = T.Tensor((num_experts, N), T.uint8)
    # SFB's bytes (``overlay_byte_codes``): a narrow expert takes one [k_blocks,
    # block_N]-byte unit a tile; a wide expert takes two.
    sfb8_spec = T.Tensor((code_rows, block_N), T.uint8)
    narrow_spec = T.Tensor((num_experts,), T.uint16)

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
                    A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C,
                    SFB8, Narrow, n_block_offset=n_block_offset,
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
                    A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C,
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
                    A, SFA, B, None, SFB, SFBase, Order, TileExpert, C,
                    SFB8, Narrow, n_block_offset=n_block_offset,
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
                    A, SFA, B, None, SFB, SFBase, Order, TileExpert, C,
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
                    A, SFA, B, BT, SFB, None, Order, TileExpert, C,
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
                A, SFA, B, None, SFB, None, Order, TileExpert, C,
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
        self.narrow_codes = (
            (not self.slot_map) if narrow_codes is None else bool(narrow_codes)
        )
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
        mid_min_routes = decode_block_M * num_experts
        prefill_routes_per_expert = (
            max(decode_block_M, block_M * 3 // 4)
            if (not self.slot_map and prefill_block_M > block_M)
            else block_M
        )
        self.prefill_min_routes = prefill_routes_per_expert * num_experts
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
        tall_min_routes = TALL_PREFILL_ROWS * topk
        has_tall = (
            not self.slot_map
            and self.narrow_codes
            and self.block_N == 128
            and self.prefill_block_M == 64
            and self.prefill_block_M > self.block_M
            and self._has_prefill_tiles()
            and self._has_swiglu_fusion()
            and tall_min_routes > prefill_min_routes
            and (max_routes is None or max_routes >= tall_min_routes)
        )
        prefill_max_routes = (
            (
                tall_min_routes - 1
                if max_routes is None
                else min(max_routes, tall_min_routes - 1)
            )
            if has_tall
            else max_routes
        )
        # Stream prefill/tall down-projection + combine across disjoint hidden-column
        # strips when SwiGLU is fused (so gate_up/down BF16 slabs do not alias) and
        # hidden divides evenly into block_N-aligned strips. Decode and mid tiers stay
        # unstripped with zero extra launches or CUDA-graph overhead.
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
        can_strip = (
            req_strips > 1
            and self._has_prefill_tiles()
        )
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
        dispatch_kw = {"slot_map": True} if self.slot_map else {}
        self.decode_dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                decode_block_M,
                hidden,
                dtype,
                out_dtype,
                max_routes=decode_max_routes,
                **dispatch_kw,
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
                **strip_dispatch_kw,
            )
            for dtype in self.idx_dtypes
        }
        self.tall_dispatch = (
            {
                dtype: MoeDispatchV41Plan(
                    num_experts,
                    topk,
                    TALL_BLOCK_M,
                    hidden,
                    dtype,
                    out_dtype,
                    min_routes=tall_min_routes,
                    max_routes=max_routes,
                    route_output=True,
                    **strip_dispatch_kw,
                )
                for dtype in self.idx_dtypes
            }
            if has_tall
            else {}
        )

    def _has_mid_tiles(self) -> bool:
        return self.block_M != self.decode_block_M and (
            self.max_rows is None
            or self.max_rows * self.topk >= self.decode_block_M * self.num_experts
        )

    def _has_prefill_tiles(self) -> bool:
        return self.prefill_block_M != self.block_M and (
            self.max_rows is None
            or self.max_rows * self.topk >= self.prefill_min_routes
        )

    def _has_swiglu_fusion(self) -> bool:
        return (
            self.narrow_codes
            and not self.slot_map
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
        return self.num_strips > 1 and rows * self.topk >= self.prefill_min_routes

    def _dispatches(self) -> tuple[MoeDispatchV41Plan, ...]:
        out = list(self.decode_dispatch.values())
        if self._has_mid_tiles():
            out.extend(self.dispatch.values())
        if self._has_prefill_tiles():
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
        if self._has_prefill_tiles():
            tiers.append(
                ("prefill_", self.prefill_block_M, True, self.prefill_swizzle_panel)
            )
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
            for name in ("gate_up", "down"):
                fn, args, opts = kernels[f"prefill_{name}"]
                assert args[-1] == self.prefill_block_M
                tall_opts = {**opts, "num_stages": 2, "threads": 256}
                if name == "down":
                    tall_opts["route_output"] = True
                kernels[f"tall_{name}"] = prepare.call(
                    fn, *args[:-1], TALL_BLOCK_M, **tall_opts
                )
        return kernels

    def tile_height(self, rows: int) -> int:
        """The tile height of a call of ``rows`` tokens: 128-row ``tall_`` tiles from
        8,192 rows when enabled, ``prefill_block_M`` once ``rows * topk >=
        self.prefill_min_routes`` (1,536 tokens for V4.1's 384 experts at top-6),
        ``block_M`` once ``rows * topk >= decode_block_M * num_experts`` (1,024
        tokens), else ``decode_block_M``. Decode steps and their CUDA graphs stay at
        ``decode_block_M``."""
        routes = rows * self.topk
        if routes >= self.prefill_min_routes:
            if self.tall_dispatch and rows >= TALL_PREFILL_ROWS:
                return TALL_BLOCK_M
            return self.prefill_block_M
        if routes >= self.decode_block_M * self.num_experts:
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
            from spark_ds41.tilelang import columns
            from spark_ds41.tilelang.expert_offload import expert_offload_calls

            out = _calls(self.kernels())
            for dispatch in self._dispatches():
                out.extend(_calls(dispatch.kernels()))
            if self.num_strips > 1 and not self.slot_map:
                for dt in dict.fromkeys((self.out_dtype, torch.bfloat16)):
                    out.append(
                        prepare.call(
                            columns.copy_columns_kernel,
                            *columns.copy_columns_key(self.strip_cols, dt),
                        )
                    )
            out.extend(expert_offload_calls())
            return out

        def bind() -> None:
            for name, kernel in _launch(self.kernels()).items():
                setattr(self, name, kernel)
            for dispatch in self._dispatches():
                dispatch.bind()

        prepare.declare(calls, bind=bind)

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
            codes, codes_2bit, narrow_offsets, base = encode_expert_scale_codes(
                scale, self.block_N
            )
        else:
            packed = pack_expert_scale_codes(scale)
            base = packed.base
            codes = tile_codes(packed.codes, self.block_N)
            codes_2bit = None
            narrow_offsets = None
            del packed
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

        On column-stripped prefill/tall calls, ``down`` and ``combine`` stream
        one ``self.strip_cols``-wide strip at a time so ``down_output`` shrinks
        by ``self.num_strips`` (with a floor covering the peak unstripped mid/decode
        tier so ``workspace_bytes`` stays monotone for ``reserve_profile_scratch``).
        """
        dispatch = self._dispatch_for(rows, idx_dtype)
        layout_rows = dispatch.tiles(rows) * dispatch.block_M
        hidden, inter = self.hidden, self.intermediate
        fused = self._is_fused_rows(rows)
        stripped = self._uses_column_strips(rows)
        if stripped:
            bf16_cols = self.strip_cols if fused else max(self.strip_cols, 2 * inter)
            prev_unstripped_rows = (self.prefill_min_routes - 1) // self.topk
            if prev_unstripped_rows > 0:
                prev_u_dispatch = self._dispatch_for(prev_unstripped_rows, idx_dtype)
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
                prev_dispatch = self.prefill_dispatch[idx_dtype]
                prev_64_rows = (
                    prev_dispatch.tiles(TALL_PREFILL_ROWS - 1) * prev_dispatch.block_M
                )
                bf16_rows = max(rows * self.topk, prev_64_rows, prev_unstripped_equiv)
            else:
                bf16_rows = max(layout_rows, prev_unstripped_equiv)
        else:
            bf16_cols = hidden if fused else max(hidden, 2 * inter)
            bf16_rows = layout_rows
            if dispatch.route_output:
                assert fused
                # Size the BF16 output buffer to also accommodate 8,191-row padded
                # 64-row prefill calls when max_num_tokens sits near the 8,192 tier
                # transition; at >= 12,214 rows this floor vanishes completely.
                prev_dispatch = self.prefill_dispatch[idx_dtype]
                prev_64_rows = (
                    prev_dispatch.tiles(TALL_PREFILL_ROWS - 1) * prev_dispatch.block_M
                )
                bf16_rows = max(rows * self.topk, prev_64_rows)
        specs = [
            *dispatch.workspace_specs(rows),
            ((layout_rows, inter), torch.float8_e4m3fn),  # down input, MXFP8
            ((layout_rows, 4 * scale_words(inter)), torch.uint8),
            ((bf16_rows, bf16_cols), torch.bfloat16),  # down output (aliases gate/up output)
        ]
        return tuple(specs)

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
        defer_out=None,
    ):
        """``out[t] = sum_k w[t, k] * down_e(swiglu(gate_up_e(x[t]))) (+ shared[t])``.

        ``e`` is the token's k-th expert. ``x`` is the tokens' MXFP8 rows, as their
        producer wrote them. ``weights`` comes from ``prepare_weights``;
        ``workspace`` is a byte buffer of at least
        ``workspace_bytes(workspace_specs(rows))``. ``shared`` (BF16 rows) is added
        to the FP32 sum before the one rounding to ``out``'s dtype; a callable
        ``shared`` is called just before the combine launch (it may wait for
        another stream) and returns those rows.

        With ``out`` None the combine is not launched on unstripped calls: the
        result is ``combine(start, stop, rows_out)``, which writes the output's
        rows ``start:stop`` into ``rows_out`` (in the dtype ``out`` would have)
        with the same bits however the rows are split. On column-stripped calls,
        strips stream ``down`` + ``combine`` into ``defer_out`` (when supplied,
        e.g. the caller's already-allocated ``fused_out``) or a staged output
        buffer, and ``combine(start, stop, rows_out)`` copies ``start:stop`` from
        it. ``workspace`` and ``shared`` (a callable one is still called once by
        ``run``) must stay unchanged until the last ``combine`` call.
        """
        rows = topk_ids.shape[0]
        if self._uses_column_strips(rows):
            return self._run_stripped(
                x,
                topk_ids,
                topk_weights,
                weights,
                out,
                workspace=workspace,
                shared=shared,
                expert_to_slot=expert_to_slot,
                wait_w2=wait_w2,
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
        )
        if callable(shared):
            shared = shared()
        if out is not None:
            return dispatch.combine(y, layout, out, shared=shared)

        def combine(start, stop, rows_out):
            dispatch.combine(y, layout, rows_out, shared=shared, start=start, stop=stop)

        return combine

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
        defer_out=None,
    ):
        """Run dispatch + fused gate_up/SwiGLU once, then stream down + combine
        across ``self.num_strips`` disjoint hidden-column strips of width
        ``self.strip_cols``."""
        rows = topk_ids.shape[0]
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=x.values.device
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        layout = (
            dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], expert_to_slot=expert_to_slot
            )
            if self.slot_map
            else dispatch.dispatch(topk_ids, topk_weights, buffers[:count])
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
                *_present(gate_up),
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
            y = y_buf[:y_rows]
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.strip_cols].view(y_rows, self.strip_cols)
            gate_up_kernel(
                x.values, x_words, *_present(gate_up), order, tile_expert, h
            )
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_args = _present(down)
        strip_n_blocks = self.strip_cols // self.block_N
        if out is not None or self.slot_map:
            if out is not None:
                target = out
            elif defer_out is not None:
                target = defer_out
            else:
                target = torch.empty(
                    (rows, self.hidden), dtype=self.out_dtype, device=x.values.device
                )
            for strip_idx in range(self.num_strips):
                col_offset = strip_idx * self.strip_cols
                n_block_offset = strip_idx * strip_n_blocks
                down_kernel(
                    hq,
                    h_words,
                    *down_args,
                    order,
                    tile_expert,
                    y,
                    n_block_offset,
                )
                if strip_idx == 0 and callable(shared):
                    shared = shared()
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

        # Resolve callable shared-expert wait once before returning deferred
        # strip callbacks so moe_runner's finally hook cannot clear combine_addend.
        if callable(shared):
            shared = shared()
        state = {"target": None}
        # Keep workspace alive as long as the deferred strip callbacks live.
        _keep_ws = workspace

        def compute_strip(strip_idx: int) -> None:
            n_block_offset = strip_idx * strip_n_blocks
            down_kernel(
                hq,
                h_words,
                *down_args,
                order,
                tile_expert,
                y,
                n_block_offset,
            )

        def combine_strip(
            strip_idx: int,
            start: int,
            stop: int,
            rows_out: torch.Tensor,
            *,
            packed_out: bool = True,
        ) -> None:
            dispatch.combine(
                y,
                layout,
                rows_out,
                shared=shared,
                start=start,
                stop=stop,
                col_offset=strip_idx * self.strip_cols,
                packed_out=packed_out,
            )

        def combine(start, stop, rows_out):
            target = state["target"]
            if target is None:
                target = (
                    defer_out
                    if defer_out is not None
                    else torch.empty(
                        (rows, self.hidden),
                        dtype=rows_out.dtype,
                        device=x.values.device,
                    )
                )
                for strip_idx in range(self.num_strips):
                    compute_strip(strip_idx)
                    dispatch.combine(
                        y,
                        layout,
                        target,
                        shared=shared,
                        col_offset=strip_idx * self.strip_cols,
                    )
                state["target"] = target
            rows_out.copy_(target[start:stop])

        combine.num_strips = self.num_strips
        combine.strip_cols = self.strip_cols
        combine.compute_strip = compute_strip
        combine.combine_strip = combine_strip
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
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=x.values.device
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        layout = (
            dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], expert_to_slot=expert_to_slot
            )
            if self.slot_map
            else dispatch.dispatch(topk_ids, topk_weights, buffers[:count])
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
                *_present(gate_up),
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
            y = y_buf[:y_rows]
        else:
            flat_hy = y_buf.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: y_rows * self.strip_cols].view(y_rows, self.strip_cols)
            gate_up_kernel(
                x.values, x_words, *_present(gate_up), order, tile_expert, h
            )
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_args = _present(down)
        strip_n_blocks = self.strip_cols // self.block_N
        for strip_idx in range(self.num_strips):
            col_offset = strip_idx * self.strip_cols
            n_block_offset = strip_idx * strip_n_blocks
            down_kernel(
                hq,
                h_words,
                *down_args,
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
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=x.values.device
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        layout = (
            dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], expert_to_slot=expert_to_slot
            )
            if self.slot_map
            else dispatch.dispatch(topk_ids, topk_weights, buffers[:count])
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        # The gather reads the live rows only; padding rows past them are not read.
        x_words = x.scales.view(torch.uint32)
        if swiglu_kernel is None:
            hq, h_sf, y = buffers[count:]
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(
                x.values,
                x_words,
                *_present(gate_up),
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            hq, h_sf, hy = buffers[count:]
            layout_rows = hy.shape[0]
            flat_hy = hy.view(-1)
            h = flat_hy[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = flat_hy[: layout_rows * self.hidden].view(layout_rows, self.hidden)
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(x.values, x_words, *_present(gate_up), order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_kernel(hq, h_words, *_present(down), order, tile_expert, y)
        return dispatch, layout, y


def _present(weights):
    """A GEMM's weight arguments: the tiles, the K tails when it has them, the scale
    codes and the row bases.

    ``prepare_weights`` returns ``(tiles, tails, codes, codes_2bit, narrow, base)``.
    The kernel loads ``codes_2bit`` for an expert whose ``narrow`` flag is 1 and
    ``codes`` otherwise.
    """
    return tuple(w for w in weights if w is not None)
