# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLP steering of the rows a step marks, in one launch a layer.

A layer leaves its write ``x`` and the mixes that fold it into the streams for the
next layer's fused post/pre: ``h[n] = bf16(post[n] x + sum_m comb[m, n] residual[m])``.
For each marked row (``rows[t] != 0``) one block folds the write as ``post_streams``
does (the ranks' unreduced parts of ``x`` first added in rank order, as
``rank_order_sum`` does), projects the folded streams in FP32 according to the
GLP v1–v4 contract:

    h <- h - sum_{j=0}^{rank-1} alphas[j] * phi(probe[j] . h - bias[j]) * direction[j]

where ``phi(x) = x`` (``clamp_relu=False``) or ``max(0, x)`` (``clamp_relu=True``),
and writes the projected streams back as the row's ``residual``, with ``comb`` the
identity and ``post`` zero. The next layer's fold of that row then gives the
projected streams back exactly (``1 * r + 0 * ...`` in FP32 is ``r``; only a
negative zero becomes positive), whichever path reads it: the fused post/pre, an
Engram layer's post, the drafter's auxiliary states or the final collapse.

Four multi-copy stream conventions (GLP v4 ``glp.stream_convention``) are supported:

- ``per_stream`` (width ``H``): each stream computes and clamps its own dot product
  with ``probe[j]`` and subtracts its own update along ``direction[j]``.
- ``mean`` (width ``H``): reduces the mean across streams ``h_bar = mean_n(h[n])``,
  computes and clamps one scalar per direction, and subtracts the same update from
  every stream.
- ``single`` (width ``H``): projects stream 0 only (``h[0]``), leaving streams
  ``1..hc_mult-1`` untouched with their folded values.
- ``concat`` (width ``hc_mult * H``): flattens streams in stream-major order,
  computes and clamps one scalar per direction over all ``hc_mult * H`` elements,
  and subtracts the stream-sliced update from each stream.

A row that is not marked is not read or written: its block returns after loading
its mark, so unsteered rows keep their bits whatever else the step carries.

The kernel is on the decode chain's PDL (``pdl.chain()``): it waits for the layer
before it reads its mark, so a step with no marked row keeps the chain's overlap.

``direction`` ([rank, width], FP32), ``probe`` ([rank, width], FP32; aliases
``direction`` when orthogonal), ``bias`` ([rank], FP32) and ``alphas`` ([rank],
FP32) are GPU buffers so a file's contents never change the traced graph. A block's
320 threads each own sixteen columns of every stream (two loads of eight); every
dot product is reduced in a fixed order (each thread's values in sequence, then the
warp's lanes, then the warps), so a row's result never depends on the batch.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shape must resolve.
from functools import cache

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl, prepare
from spark_ds41.tilelang.collectives import MAX_RANK_ORDER_WORLD

STREAM_CONVENTIONS = ("per_stream", "mean", "single", "concat")
_ZERO_BIASES: dict[tuple[torch.device, int], torch.Tensor] = {}


def _zero_bias(device: torch.device, rank: int) -> torch.Tensor:
    key = (device, rank)
    tensor = _ZERO_BIASES.get(key)
    if tensor is None:
        tensor = torch.zeros((rank,), dtype=torch.float32, device=device)
        _ZERO_BIASES[key] = tensor
    return tensor


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def glp_steer_kernel(
    hc_mult: int,
    hidden: int,
    world: int,
    stream_convention: str = "per_stream",
    rank: int = 1,
    clamp_relu: bool = False,
    threads: int = 320,
    vec: int = 8,
):
    assert hidden % (threads * vec) == 0 and threads % 32 == 0
    assert 1 <= world <= MAX_RANK_ORDER_WORLD
    assert stream_convention in STREAM_CONVENTIONS
    assert rank >= 1
    chunks = hidden // (threads * vec)
    warps = threads // 32
    span = chunks * vec
    dir_width = hc_mult * hidden if stream_convention == "concat" else hidden
    scale_streams = hc_mult if stream_convention == "per_stream" else 1
    scale_total = scale_streams * rank
    scale_iters = (scale_total + threads - 1) // threads
    tokens = T.dynamic("tokens")

    @T.prim_func
    def glp_steer(
        parts: T.Tensor((world, tokens, hidden), T.bfloat16),
        residual: T.Tensor((tokens, hc_mult, hidden), T.bfloat16),
        post: T.Tensor((tokens, hc_mult), T.float32),
        comb: T.Tensor((tokens, hc_mult, hc_mult), T.float32),
        rows: T.Tensor((tokens,), T.int32),
        direction: T.Tensor((rank, dir_width), T.float32),
        probe: T.Tensor((rank, dir_width), T.float32),
        bias: T.Tensor((rank,), T.float32),
        alphas: T.Tensor((rank,), T.float32),
    ):
        with T.Kernel(tokens, threads=threads) as t:
            pdl.chain()
            tx = T.get_thread_binding()
            # The whole block leaves an unmarked row, before any barrier.
            if rows[t] == 0:
                T.thread_return()
            hs = T.alloc_local((hc_mult * span,), T.float32)
            wv = T.alloc_local((vec,), T.float32)
            xs = T.alloc_local((vec,), T.float32)
            rv = T.alloc_local((hc_mult * vec,), T.bfloat16)
            pv = T.alloc_local((world * vec,), T.bfloat16)
            pm = T.alloc_local((hc_mult,), T.float32)
            cm = T.alloc_local((hc_mult * hc_mult,), T.float32)
            acc = T.alloc_local((scale_streams,), T.float32)
            delta = T.alloc_local((scale_streams * vec,), T.float32)
            fold = T.alloc_var(T.float32)
            total = T.alloc_var(T.float32)
            val = T.alloc_var(T.float32)
            sc = T.alloc_var(T.float32)
            partial = T.alloc_shared((scale_streams, rank, warps), T.float32)
            scale = T.alloc_shared((scale_streams, rank), T.float32)

            for n in T.unroll(hc_mult):
                pm[n] = post[t, n]
            for m in T.unroll(hc_mult):
                for n in T.unroll(hc_mult):
                    cm[m * hc_mult + n] = comb[t, m, n]

            # Pass 1: fold parts + residual into hs[hc_mult, span] exactly as post_streams.
            for c in T.serial(chunks):
                for r in T.unroll(world):
                    for v in T.vectorized(vec):
                        pv[r * vec + v] = parts[r, t, (c * threads + tx) * vec + v]
                for m in T.unroll(hc_mult):
                    for v in T.vectorized(vec):
                        rv[m * vec + v] = residual[t, m, (c * threads + tx) * vec + v]
                # rank_order_sum: the first part as is, then the others in order.
                for v in T.unroll(vec):
                    xs[v] = T.Cast(T.float32, pv[v])
                    for r in T.serial(world - 1):
                        xs[v] = xs[v] + T.Cast(T.float32, pv[(r + 1) * vec + v])
                    xs[v] = T.Cast(T.float32, T.Cast(T.bfloat16, xs[v]))
                # post_streams: the first stream's rounded product, then FMAs in order.
                for n in T.unroll(hc_mult):
                    for v in T.unroll(vec):
                        fold = cm[n] * T.Cast(T.float32, rv[v])
                        fold = T.fma(pm[n], xs[v], fold)
                        for m in T.unroll(1, hc_mult):
                            fold = T.fma(
                                cm[m * hc_mult + n],
                                T.Cast(T.float32, rv[m * vec + v]),
                                fold,
                            )
                        hs[n * span + c * vec + v] = T.Cast(
                            T.float32, T.Cast(T.bfloat16, fold)
                        )

            # Pass 2: fixed-order FP32 dot products with probe[j], then bias & clamp.
            if stream_convention == "mean":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            fold = hs[c * vec + v]
                            for n in T.unroll(1, hc_mult):
                                fold = fold + hs[n * span + c * vec + v]
                            acc[0] += (fold / T.float32(hc_mult)) * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            elif stream_convention == "single":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            acc[0] += hs[c * vec + v] * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            elif stream_convention == "concat":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for n in T.unroll(hc_mult):
                            for v in T.vectorized(vec):
                                wv[v] = probe[
                                    j, n * hidden + (c * threads + tx) * vec + v
                                ]
                            for v in T.unroll(vec):
                                acc[0] += hs[n * span + c * vec + v] * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            else:  # per_stream
                for j in T.serial(rank):
                    for n in T.unroll(hc_mult):
                        acc[n] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for n in T.unroll(hc_mult):
                            for v in T.unroll(vec):
                                acc[n] += hs[n * span + c * vec + v] * wv[v]
                    for n in T.unroll(hc_mult):
                        acc[n] = T.warp_reduce_sum(acc[n])
                        if tx % 32 == 0:
                            partial[n, j, tx // 32] = acc[n]

            T.sync_threads()
            for it in T.serial(scale_iters):
                flat = it * threads + tx
                if flat < scale_total:
                    s_idx = flat // rank
                    j_idx = flat % rank
                    total = T.float32(0)
                    for w in T.serial(warps):
                        total += partial[s_idx, j_idx, w]
                    val = total - bias[j_idx]
                    if clamp_relu:
                        val = T.max(T.float32(0), val)
                    scale[s_idx, j_idx] = alphas[j_idx] * val
            T.sync_threads()

            # Pass 3: subtract sum_j scale[s, j] * direction[j] and write residual.
            if stream_convention == "concat":
                for c in T.serial(chunks):
                    for n in T.unroll(hc_mult):
                        for v in T.unroll(vec):
                            delta[v] = T.float32(0)
                        for j in T.serial(rank):
                            sc = scale[0, j]
                            for v in T.vectorized(vec):
                                wv[v] = direction[
                                    j, n * hidden + (c * threads + tx) * vec + v
                                ]
                            for v in T.unroll(vec):
                                delta[v] = delta[v] + sc * wv[v]
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[v],
                            )
            elif stream_convention == "single":
                for c in T.serial(chunks):
                    for v in T.unroll(vec):
                        delta[v] = T.float32(0)
                    for j in T.serial(rank):
                        sc = scale[0, j]
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            delta[v] = delta[v] + sc * wv[v]
                    for v in T.vectorized(vec):
                        residual[t, 0, (c * threads + tx) * vec + v] = T.Cast(
                            T.bfloat16,
                            hs[c * vec + v] - delta[v],
                        )
                    for n in T.unroll(1, hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v],
                            )
            elif stream_convention == "mean":
                for c in T.serial(chunks):
                    for v in T.unroll(vec):
                        delta[v] = T.float32(0)
                    for j in T.serial(rank):
                        sc = scale[0, j]
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            delta[v] = delta[v] + sc * wv[v]
                    for n in T.unroll(hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[v],
                            )
            else:  # per_stream
                for c in T.serial(chunks):
                    for n in T.unroll(hc_mult):
                        for v in T.unroll(vec):
                            delta[n * vec + v] = T.float32(0)
                    for j in T.serial(rank):
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for n in T.unroll(hc_mult):
                            sc = scale[n, j]
                            for v in T.unroll(vec):
                                delta[n * vec + v] = delta[n * vec + v] + sc * wv[v]
                    for n in T.unroll(hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[n * vec + v],
                            )

            if tx < hc_mult * hc_mult:
                comb[t, tx // hc_mult, tx % hc_mult] = T.if_then_else(
                    tx // hc_mult == tx % hc_mult, T.float32(1), T.float32(0)
                )
            if tx < hc_mult:
                post[t, tx] = T.float32(0)

    return glp_steer


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def glp_steer_write_kernel(
    hidden: int,
    world: int,
    rank: int = 1,
    clamp_relu: bool = False,
    threads: int = 320,
    vec: int = 8,
):
    assert hidden % (threads * vec) == 0 and threads % 32 == 0
    assert 1 <= world <= MAX_RANK_ORDER_WORLD
    assert rank >= 1
    chunks = hidden // (threads * vec)
    warps = threads // 32
    span = chunks * vec
    scale_iters = (rank + threads - 1) // threads
    tokens = T.dynamic("tokens")

    @T.prim_func
    def glp_steer_write(
        parts: T.Tensor((world, tokens, hidden), T.bfloat16),
        rows: T.Tensor((tokens,), T.int32),
        direction: T.Tensor((rank, hidden), T.float32),
        probe: T.Tensor((rank, hidden), T.float32),
        bias: T.Tensor((rank,), T.float32),
        alphas: T.Tensor((rank,), T.float32),
    ):
        with T.Kernel(tokens, threads=threads) as t:
            pdl.chain()
            tx = T.get_thread_binding()
            # The whole block leaves an unmarked row, before any barrier.
            if rows[t] == 0:
                T.thread_return()
            hs = T.alloc_local((span,), T.float32)
            wv = T.alloc_local((vec,), T.float32)
            delta = T.alloc_local((vec,), T.float32)
            pv = T.alloc_local((world * vec,), T.bfloat16)
            acc = T.alloc_var(T.float32)
            total = T.alloc_var(T.float32)
            val = T.alloc_var(T.float32)
            sc = T.alloc_var(T.float32)
            partial = T.alloc_shared((rank, warps), T.float32)
            scale = T.alloc_shared((rank,), T.float32)

            for c in T.serial(chunks):
                for r in T.unroll(world):
                    for v in T.vectorized(vec):
                        pv[r * vec + v] = parts[r, t, (c * threads + tx) * vec + v]
                # rank_order_sum: the first part as is, then the others in order.
                for v in T.unroll(vec):
                    total = T.Cast(T.float32, pv[v])
                    for r in T.serial(world - 1):
                        total = total + T.Cast(T.float32, pv[(r + 1) * vec + v])
                    hs[c * vec + v] = T.Cast(T.float32, T.Cast(T.bfloat16, total))

            for j in T.serial(rank):
                acc = T.float32(0)
                for c in T.serial(chunks):
                    for v in T.vectorized(vec):
                        wv[v] = probe[j, (c * threads + tx) * vec + v]
                    for v in T.unroll(vec):
                        acc += hs[c * vec + v] * wv[v]
                acc = T.warp_reduce_sum(acc)
                if tx % 32 == 0:
                    partial[j, tx // 32] = acc

            T.sync_threads()
            for it in T.serial(scale_iters):
                j_idx = it * threads + tx
                if j_idx < rank:
                    total = T.float32(0)
                    for w in T.serial(warps):
                        total += partial[j_idx, w]
                    val = total - bias[j_idx]
                    if clamp_relu:
                        val = T.max(T.float32(0), val)
                    scale[j_idx] = alphas[j_idx] * val
            T.sync_threads()

            for c in T.serial(chunks):
                for v in T.unroll(vec):
                    delta[v] = T.float32(0)
                for j in T.serial(rank):
                    sc = scale[j]
                    for v in T.vectorized(vec):
                        wv[v] = direction[j, (c * threads + tx) * vec + v]
                    for v in T.unroll(vec):
                        delta[v] = delta[v] + sc * wv[v]
                for v in T.vectorized(vec):
                    parts[0, t, (c * threads + tx) * vec + v] = T.Cast(
                        T.bfloat16,
                        hs[c * vec + v] - delta[v],
                    )
                for r in T.unroll(1, world):
                    for v in T.vectorized(vec):
                        parts[r, t, (c * threads + tx) * vec + v] = T.bfloat16(0)

    return glp_steer_write


@cache
def _kernel(
    hc_mult: int,
    hidden: int,
    world: int,
    stream_convention: str = "per_stream",
    rank: int = 1,
    clamp_relu: bool = False,
):
    return glp_steer_kernel(
        hc_mult, hidden, world, stream_convention, rank, clamp_relu
    )


@cache
def _write_kernel(
    hidden: int,
    world: int,
    rank: int = 1,
    clamp_relu: bool = False,
):
    return glp_steer_write_kernel(hidden, world, rank, clamp_relu)


def _as_2d_vectors(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    raise ValueError(f"GLP {name} must be 1-D or 2-D, got {list(tensor.shape)}")


def glp_steer(
    parts: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    rows: torch.Tensor,
    direction: torch.Tensor,
    alpha: torch.Tensor,
    mean_streams: bool = False,
    *,
    probe: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    stream_convention: str | None = None,
    clamp_relu: bool = False,
) -> None:
    """Steer the rows ``rows`` (int32, [T]) marks: fold ``parts`` ([world, T, H],
    BF16, the layer's write or the ranks' unreduced parts of it) into ``residual``
    ([T, hc_mult, H], BF16) with ``post`` ([T, hc_mult]) and ``comb`` ([T, hc_mult,
    hc_mult]), project ``direction`` ([rank, width] or [width]) using read ``probe``
    (defaults to ``direction``), affine ``bias`` ([rank], defaults to zeros),
    optional half-space ReLU clamp, and per-direction ``alpha`` ([rank]) under
    ``stream_convention`` (``per_stream``, ``mean``, ``single``, or ``concat``),
    and leave the result as the row's ``residual`` with ``comb`` the identity and
    ``post`` zero. Unmarked rows are untouched."""
    world, tokens, hidden = parts.shape
    if tokens == 0:
        return
    if stream_convention is None:
        stream_convention = "mean" if mean_streams else "per_stream"
    if stream_convention not in STREAM_CONVENTIONS:
        raise ValueError(f"Unsupported GLP stream_convention {stream_convention!r}")
    dir_2d = _as_2d_vectors(direction, "direction")
    rank, dir_width = dir_2d.shape
    hc_mult = residual.shape[1]
    expected_width = hc_mult * hidden if stream_convention == "concat" else hidden
    if dir_width != expected_width:
        raise ValueError(
            f"GLP direction width {dir_width} does not match {stream_convention!r} "
            f"width {expected_width}"
        )
    probe_2d = dir_2d if probe is None else _as_2d_vectors(probe, "probe")
    if probe_2d.shape != dir_2d.shape:
        raise ValueError(
            f"GLP probe shape {list(probe_2d.shape)} does not match direction shape "
            f"{list(dir_2d.shape)}"
        )
    if alpha.shape != (rank,):
        raise ValueError(
            f"GLP alpha shape {list(alpha.shape)} does not match rank {rank}"
        )
    bias_1d = _zero_bias(dir_2d.device, rank) if bias is None else bias
    if bias_1d.shape != (rank,):
        raise ValueError(
            f"GLP bias shape {list(bias_1d.shape)} does not match rank {rank}"
        )
    _kernel(hc_mult, hidden, world, stream_convention, rank, clamp_relu)(
        parts, residual, post, comb, rows, dir_2d, probe_2d, bias_1d, alpha
    )


def glp_steer_write(
    parts: torch.Tensor,
    rows: torch.Tensor,
    direction: torch.Tensor,
    alpha: torch.Tensor,
    *,
    probe: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    clamp_relu: bool = False,
) -> None:
    """Steer a sublayer write ``parts`` ([world, T, H], BF16) in the rows ``rows``
    (int32, [T]) marks: sum the parts in rank order, project ``direction``
    ([rank, H] or [H]) with read ``probe`` (defaults to ``direction``), affine
    ``bias`` ([rank], defaults to zeros), optional half-space ReLU clamp, and
    ``alpha`` ([rank]), and leave the result in ``parts[0]`` with any remaining
    parts zeroed. Unmarked rows are untouched."""
    world, tokens, hidden = parts.shape
    if tokens == 0:
        return
    dir_2d = _as_2d_vectors(direction, "direction")
    rank, dir_width = dir_2d.shape
    if dir_width != hidden:
        raise ValueError(
            f"GLP write direction width {dir_width} does not match hidden {hidden}"
        )
    probe_2d = dir_2d if probe is None else _as_2d_vectors(probe, "probe")
    if probe_2d.shape != dir_2d.shape:
        raise ValueError(
            f"GLP probe shape {list(probe_2d.shape)} does not match direction shape "
            f"{list(dir_2d.shape)}"
        )
    if alpha.shape != (rank,):
        raise ValueError(
            f"GLP alpha shape {list(alpha.shape)} does not match rank {rank}"
        )
    bias_1d = _zero_bias(dir_2d.device, rank) if bias is None else bias
    if bias_1d.shape != (rank,):
        raise ValueError(
            f"GLP bias shape {list(bias_1d.shape)} does not match rank {rank}"
        )
    _write_kernel(hidden, world, rank, clamp_relu)(
        parts, rows, dir_2d, probe_2d, bias_1d, alpha
    )


def declare(
    hc_mult: int,
    hidden: int,
    worlds: tuple[int, ...],
    *,
    mean_streams: bool = False,
    stream_convention: str | None = None,
    rank: int = 1,
    clamp_relu: bool = False,
    include_write: bool | None = None,
) -> None:
    """Declare the steering of ``hc_mult`` streams of ``hidden`` for a write of
    each of ``worlds`` parts (and, when ``include_write`` is set, the companion
    attention-write projection), and keep them."""
    if stream_convention is None:
        stream_convention = "mean" if mean_streams else "per_stream"
    if stream_convention not in STREAM_CONVENTIONS:
        raise ValueError(f"Unsupported GLP stream_convention {stream_convention!r}")
    if include_write is None:
        include_write = bool(mean_streams)
    if not include_write:
        prepare.declare(
            lambda: [
                prepare.call(
                    glp_steer_kernel,
                    hc_mult,
                    hidden,
                    w,
                    stream_convention,
                    rank,
                    clamp_relu,
                )
                for w in worlds
            ],
            bind=lambda: [
                _kernel(hc_mult, hidden, w, stream_convention, rank, clamp_relu)
                for w in worlds
            ],
        )
        return
    prepare.declare(
        lambda: [
            *(
                prepare.call(
                    glp_steer_kernel,
                    hc_mult,
                    hidden,
                    w,
                    stream_convention,
                    rank,
                    clamp_relu,
                )
                for w in worlds
            ),
            *(
                prepare.call(glp_steer_write_kernel, hidden, w, rank, clamp_relu)
                for w in worlds
            ),
        ],
        bind=lambda: [
            *(
                _kernel(hc_mult, hidden, w, stream_convention, rank, clamp_relu)
                for w in worlds
            ),
            *(_write_kernel(hidden, w, rank, clamp_relu) for w in worlds),
        ],
    )


__all__ = [
    "STREAM_CONVENTIONS",
    "declare",
    "glp_steer",
    "glp_steer_kernel",
    "glp_steer_write",
    "glp_steer_write_kernel",
]
