# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's acceptance-confidence head in one TileLang launch.

For each drafted position the head scores the drafter's head hidden ``h`` (BF16,
``hidden`` wide) and the Markov embedding ``e`` of the token before it (BF16,
``rank`` wide) with one FP32 weight row ``w`` (``hidden + rank``) and returns the
acceptance probability ``sigmoid(w . [h | e])``. vLLM ran it as torch ops: a
concatenation, a widening FP32 copy, ``F.linear`` (a cuBLAS dot product and its
reduction for a few rows, a GEMV for more, so a row's order of summation depended
on how many requests the step drafted for) and ``torch.sigmoid``. This kernel reads
both halves where they are, one block per row:

- every load first: each thread's sixteen-byte pieces of ``h`` and ``e`` and their
  weights (thread ``x`` takes the pieces ``x``, ``x + threads``, ...);
- eight FP32 accumulators a thread, one per lane of a piece, each adding its
  products in piece order, so a value's chain is the thread's pieces (six at
  DS4.1's 5120 + 256 with 128 threads); then the eight lanes in a tree (three
  levels), the warp's lanes by shuffles (five) and the warps in order (three);
- ``1 / (1 + exp(-z))`` in FP32 with IEEE division and the accurate ``expf``,
  the expression ATen's sigmoid evaluates.

The products are of exactly widened BF16 values with FP32 weights, accumulated in
FP32 (fused multiply-adds), so the sum carries at most 17 roundings along any path
(``|z - z_exact| <= 17 * 2^-24 * sum(|h w| + |e w|)`` to first order; 23 without
FMA contraction), and the probability adds the sigmoid's own few roundings. The
order is fixed per row: a row's result does not depend on the batch, and a dot
product that is exact in FP32 gives the torch head's bits.

The calibrated launch adds the draft's own evidence to the head's before the online
calibration: its feature is ``logit(p) + MARGIN_GAIN * log(1 + margin)``, ``margin`` the
gap between the drafted token's logit and the runner-up's, which the greedy draft
steps measure. The margin predicts acceptance better than the head does, and one
term with one constant carries it (experiments/2026-11-17-draft-calibration-sizing:
+1.2% single stream and +1.3% at 16 streams on tp4-ring); the estimator fits its slope
and intercepts on the sum.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shape must resolve.
from functools import cache
import os

import tilelang
import tilelang.language as T
import torch

from vllm.model_executor.models.qwen3_dspark import DSparkConfidenceHead
from spark_ds41.tilelang import prepare

# BF16 values in one sixteen-byte piece; one accumulator per value of a piece.
_VEC = 8

# The gain on ``log(1 + margin)`` in the calibrated feature (acceptance_estimator's
# ``_CONFIDENCE_MARGIN_GAIN``, which its start and its torch form are for).
MARGIN_GAIN = 2.0
# A margin past this adds nothing (log(1 + 64) = 4.2); it also bounds a runner-up
# a shard did not report (-inf, so an infinite margin).
MARGIN_CAP = 64.0


def gcouple_cf_bias() -> float:
    """Optional log-odds bias added to coupled slots' calibrated confidence
    (``SPARK_DS41F_GCOUPLE_CF_BIAS``, default ``0.0``)."""
    raw = os.environ.get("SPARK_DS41F_GCOUPLE_CF_BIAS", "0.0").strip()
    try:
        return float(raw) if raw else 0.0
    except ValueError:
        return 0.0


def _draft_dyn_max_reqs() -> int:
    raw = os.environ.get("SPARK_DS41F_DRAFT_DYN", "0").strip()
    try:
        return max(0, int(raw)) if raw else 0
    except ValueError:
        return 0


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def dspark_confidence_kernel(hidden: int, rank: int, threads: int = 128):
    """``p[m] = sigmoid(sum(h[m] * w[:hidden]) + sum(e[m] * w[hidden:]))``."""
    assert hidden % _VEC == 0 and rank % _VEC == 0 and threads % 32 == 0
    warps = threads // 32
    hidden_pieces = hidden // _VEC
    rank_pieces = rank // _VEC
    hidden_chunks = -(-hidden_pieces // threads)
    rank_chunks = -(-rank_pieces // threads)
    chunks = hidden_chunks + rank_chunks
    rows = T.dynamic("rows")

    @T.prim_func
    def dspark_confidence(
        h: T.Tensor((rows, hidden), T.bfloat16),
        e: T.Tensor((rows, rank), T.bfloat16),
        weight: T.Tensor((hidden + rank,), T.float32),
        out: T.Tensor((rows,), T.float32),
    ):
        with T.Kernel(rows, threads=threads) as m:
            tx = T.get_thread_binding()
            xs = T.alloc_local((chunks * _VEC,), T.bfloat16)
            ws = T.alloc_local((chunks * _VEC,), T.float32)
            acc = T.alloc_local((_VEC,), T.float32)
            total = T.alloc_local((1,), T.float32)
            partial = T.alloc_shared((warps,), T.float32)
            # Every load before any arithmetic; a thread past the last piece of a
            # half holds zeros there, which add nothing.
            for c in T.unroll(hidden_chunks):
                piece = c * threads + tx
                if piece < hidden_pieces:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = h[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + i] = weight[piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + 4 + i] = weight[piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[c * _VEC + i] = T.float32(0)
            for c in T.unroll(rank_chunks):
                piece = c * threads + tx
                k = hidden_chunks + c
                if piece < rank_pieces:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = e[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + i] = weight[hidden + piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + 4 + i] = weight[hidden + piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[k * _VEC + i] = T.float32(0)
            for i in T.unroll(_VEC):
                acc[i] = T.float32(0)
            for c in T.unroll(chunks):
                for i in T.unroll(_VEC):
                    acc[i] += T.cast(xs[c * _VEC + i], T.float32) * ws[c * _VEC + i]
            for i in T.unroll(4):
                acc[i] = acc[i] + acc[i + 4]
            for i in T.unroll(2):
                acc[i] = acc[i] + acc[i + 2]
            acc[0] = acc[0] + acc[1]
            acc[0] = T.warp_reduce_sum(acc[0])
            if tx % 32 == 0:
                partial[tx // 32] = acc[0]
            T.sync_threads()
            if tx == 0:
                total[0] = T.float32(0)
                for warp in T.serial(warps):
                    total[0] += partial[warp]
                out[m] = T.float32(1) / (T.float32(1) + T.exp(-total[0]))

    return dspark_confidence


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def dspark_confidence_calibrate_kernel(
    hidden: int,
    rank: int,
    steps: int = 5,
    threads: int = 128,
    stride_steps: int | None = None,
):
    """``out[m] = sigmoid(slope * feature + intercepts[m % active_steps])`` with ``feature =
    clamp(clamp(logit(clamp(sigmoid(w . [h[m] | e[m]]), eps, 1 - eps)), -40, 40) +
    MARGIN_GAIN * log(1 + clamp(margins[m], 0, MARGIN_CAP)), -40, 40)``, also recording
    ``features[slot, m % active_steps]`` and ``predictions[slot, m % active_steps]`` when
    ``slot = idx_mapping[m] >= 0``.

    When ``active_steps < stride_steps`` (dynamic 5<->7 drafting), writes columns
    ``0:active_steps`` and zeroes inactive tail columns ``active_steps:stride_steps``
    on the final active step for each slot. A NaN margin counts as 0; a zero margin
    leaves the head's own log-odds."""
    active_steps = steps
    stride = steps if stride_steps is None else stride_steps
    assert (
        hidden % _VEC == 0
        and rank % _VEC == 0
        and active_steps > 0
        and stride >= active_steps
        and threads % 32 == 0
    )
    tail_steps = stride - active_steps
    warps = threads // 32
    hidden_pieces = hidden // _VEC
    rank_pieces = rank // _VEC
    hidden_chunks = -(-hidden_pieces // threads)
    rank_chunks = -(-rank_pieces // threads)
    chunks = hidden_chunks + rank_chunks
    rows = T.dynamic("rows")
    slots = T.dynamic("slots")

    @T.prim_func
    def dspark_confidence_calibrate(
        h: T.Tensor((rows, hidden), T.bfloat16),
        e: T.Tensor((rows, rank), T.bfloat16),
        weight: T.Tensor((hidden + rank,), T.float32),
        out: T.Tensor((rows,), T.float32),
        slope: T.Tensor((1,), T.float32),
        intercepts: T.Tensor((stride,), T.float32),
        idx_mapping: T.Tensor((rows,), T.int32),
        features: T.Tensor((slots, stride), T.float32),
        predictions: T.Tensor((slots, stride), T.float32),
        margins: T.Tensor((rows,), T.float32),
    ):
        with T.Kernel(rows, threads=threads) as m:
            tx = T.get_thread_binding()
            xs = T.alloc_local((chunks * _VEC,), T.bfloat16)
            ws = T.alloc_local((chunks * _VEC,), T.float32)
            acc = T.alloc_local((_VEC,), T.float32)
            total = T.alloc_local((1,), T.float32)
            partial = T.alloc_shared((warps,), T.float32)
            for c in T.unroll(hidden_chunks):
                piece = c * threads + tx
                if piece < hidden_pieces:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = h[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + i] = weight[piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + 4 + i] = weight[piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[c * _VEC + i] = T.float32(0)
            for c in T.unroll(rank_chunks):
                piece = c * threads + tx
                k = hidden_chunks + c
                if piece < rank_pieces:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = e[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + i] = weight[hidden + piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + 4 + i] = weight[hidden + piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[k * _VEC + i] = T.float32(0)
            for i in T.unroll(_VEC):
                acc[i] = T.float32(0)
            for c in T.unroll(chunks):
                for i in T.unroll(_VEC):
                    acc[i] += T.cast(xs[c * _VEC + i], T.float32) * ws[c * _VEC + i]
            for i in T.unroll(4):
                acc[i] = acc[i] + acc[i + 4]
            for i in T.unroll(2):
                acc[i] = acc[i] + acc[i + 2]
            acc[0] = acc[0] + acc[1]
            acc[0] = T.warp_reduce_sum(acc[0])
            if tx % 32 == 0:
                partial[tx // 32] = acc[0]
            T.sync_threads()
            if tx == 0:
                total[0] = T.float32(0)
                for warp in T.serial(warps):
                    total[0] += partial[warp]
                raw_prob = T.float32(1) / (T.float32(1) + T.exp(-total[0]))
                clamped = T.min(
                    T.max(raw_prob, T.float32(1e-6)),
                    T.float32(1.0 - 1e-6),
                )
                head_feat = T.min(
                    T.max(
                        T.log(clamped / (T.float32(1.0) - clamped)),
                        T.float32(-40.0),
                    ),
                    T.float32(40.0),
                )
                # ``a > b ? a : b`` with a NaN ``a`` is ``b``: a NaN margin is 0.
                margin = T.min(T.max(margins[m], T.float32(0.0)), T.float32(MARGIN_CAP))
                feat = T.min(
                    T.max(
                        head_feat
                        + T.float32(MARGIN_GAIN) * T.log(T.float32(1.0) + margin),
                        T.float32(-40.0),
                    ),
                    T.float32(40.0),
                )
                step = m % active_steps
                cal = slope[0] * feat + intercepts[step]
                prob = T.float32(1) / (T.float32(1) + T.exp(-cal))
                out[m] = prob
                slot = idx_mapping[m]
                if slot >= 0:
                    features[slot, step] = feat
                    predictions[slot, step] = prob
                    if tail_steps > 0:
                        if step == active_steps - 1:
                            for tk in T.unroll(tail_steps):
                                features[slot, active_steps + tk] = T.float32(0.0)
                                predictions[slot, active_steps + tk] = T.float32(0.0)

    return dspark_confidence_calibrate


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def dspark_confidence_calibrate_coupled_kernel(
    hidden: int,
    rank: int,
    steps: int = 5,
    threads: int = 128,
    stride_steps: int | None = None,
):
    """Variant of ``dspark_confidence_calibrate_kernel`` that adds a scalar
    ``couple_cf_bias`` to ``cal`` for coupled slots (``couple_inv_temp[slot] > 0``)."""
    active_steps = steps
    stride = steps if stride_steps is None else stride_steps
    assert (
        hidden % _VEC == 0
        and rank % _VEC == 0
        and active_steps > 0
        and stride >= active_steps
        and threads % 32 == 0
    )
    tail_steps = stride - active_steps
    warps = threads // 32
    hidden_pieces = hidden // _VEC
    rank_pieces = rank // _VEC
    hidden_chunks = -(-hidden_pieces // threads)
    rank_chunks = -(-rank_pieces // threads)
    chunks = hidden_chunks + rank_chunks
    rows = T.dynamic("rows")
    slots = T.dynamic("slots")
    couple_slots = T.dynamic("couple_slots")

    @T.prim_func
    def dspark_confidence_calibrate_coupled(
        h: T.Tensor((rows, hidden), T.bfloat16),
        e: T.Tensor((rows, rank), T.bfloat16),
        weight: T.Tensor((hidden + rank,), T.float32),
        out: T.Tensor((rows,), T.float32),
        slope: T.Tensor((1,), T.float32),
        intercepts: T.Tensor((stride,), T.float32),
        idx_mapping: T.Tensor((rows,), T.int32),
        features: T.Tensor((slots, stride), T.float32),
        predictions: T.Tensor((slots, stride), T.float32),
        margins: T.Tensor((rows,), T.float32),
        couple_inv_temp: T.Tensor((couple_slots,), T.float32),
        couple_cf_bias: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as m:
            tx = T.get_thread_binding()
            xs = T.alloc_local((chunks * _VEC,), T.bfloat16)
            ws = T.alloc_local((chunks * _VEC,), T.float32)
            acc = T.alloc_local((_VEC,), T.float32)
            total = T.alloc_local((1,), T.float32)
            partial = T.alloc_shared((warps,), T.float32)
            for c in T.unroll(hidden_chunks):
                piece = c * threads + tx
                if piece < hidden_pieces:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = h[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + i] = weight[piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[c * _VEC + 4 + i] = weight[piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[c * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[c * _VEC + i] = T.float32(0)
            for c in T.unroll(rank_chunks):
                piece = c * threads + tx
                k = hidden_chunks + c
                if piece < rank_pieces:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = e[m, piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + i] = weight[hidden + piece * _VEC + i]
                    for i in T.vectorized(4):
                        ws[k * _VEC + 4 + i] = weight[hidden + piece * _VEC + 4 + i]
                else:
                    for i in T.vectorized(_VEC):
                        xs[k * _VEC + i] = T.bfloat16(0)
                    for i in T.vectorized(_VEC):
                        ws[k * _VEC + i] = T.float32(0)
            for i in T.unroll(_VEC):
                acc[i] = T.float32(0)
            for c in T.unroll(chunks):
                for i in T.unroll(_VEC):
                    acc[i] += T.cast(xs[c * _VEC + i], T.float32) * ws[c * _VEC + i]
            for i in T.unroll(4):
                acc[i] = acc[i] + acc[i + 4]
            for i in T.unroll(2):
                acc[i] = acc[i] + acc[i + 2]
            acc[0] = acc[0] + acc[1]
            acc[0] = T.warp_reduce_sum(acc[0])
            if tx % 32 == 0:
                partial[tx // 32] = acc[0]
            T.sync_threads()
            if tx == 0:
                total[0] = T.float32(0)
                for warp in T.serial(warps):
                    total[0] += partial[warp]
                raw_prob = T.float32(1) / (T.float32(1) + T.exp(-total[0]))
                clamped = T.min(
                    T.max(raw_prob, T.float32(1e-6)),
                    T.float32(1.0 - 1e-6),
                )
                head_feat = T.min(
                    T.max(
                        T.log(clamped / (T.float32(1.0) - clamped)),
                        T.float32(-40.0),
                    ),
                    T.float32(40.0),
                )
                margin = T.min(T.max(margins[m], T.float32(0.0)), T.float32(MARGIN_CAP))
                feat = T.min(
                    T.max(
                        head_feat
                        + T.float32(MARGIN_GAIN) * T.log(T.float32(1.0) + margin),
                        T.float32(-40.0),
                    ),
                    T.float32(40.0),
                )
                step = m % active_steps
                slot = idx_mapping[m]
                bias = T.alloc_var(T.float32, init=T.float32(0.0))
                if slot >= 0 and slot < couple_slots:
                    if couple_inv_temp[slot] > T.float32(0.0):
                        bias = couple_cf_bias
                cal = slope[0] * feat + intercepts[step] + bias
                prob = T.float32(1) / (T.float32(1) + T.exp(-cal))
                out[m] = prob
                if slot >= 0:
                    features[slot, step] = feat
                    predictions[slot, step] = prob
                    if tail_steps > 0:
                        if step == active_steps - 1:
                            for tk in T.unroll(tail_steps):
                                features[slot, active_steps + tk] = T.float32(0.0)
                                predictions[slot, active_steps + tk] = T.float32(0.0)

    return dspark_confidence_calibrate_coupled


@cache
def _kernel(hidden: int, rank: int):
    return dspark_confidence_kernel(hidden, rank)


@cache
def _calibrate_kernel(hidden: int, rank: int, steps: int, stride_steps: int):
    return dspark_confidence_calibrate_kernel(
        hidden, rank, steps, stride_steps=stride_steps
    )


@cache
def _calibrate_coupled_kernel(hidden: int, rank: int, steps: int, stride_steps: int):
    return dspark_confidence_calibrate_coupled_kernel(
        hidden, rank, steps, stride_steps=stride_steps
    )


def declare(hidden: int, rank: int, steps: int = 5) -> None:
    """Declare the head over ``hidden``-wide hidden states and ``rank``-wide Markov
    embeddings, and keep it."""
    step_pairs: list[tuple[int, int]] = [(steps, steps)]
    if _draft_dyn_max_reqs() > 0 and steps > 5:
        step_pairs.append((5, steps))
    want_coupled = gcouple_cf_bias() != 0.0

    def _calls():
        calls = [prepare.call(dspark_confidence_kernel, hidden, rank)]
        for active_s, stride_s in step_pairs:
            calls.append(
                prepare.call(
                    dspark_confidence_calibrate_kernel,
                    hidden,
                    rank,
                    active_s,
                    stride_steps=stride_s,
                )
            )
            if want_coupled:
                calls.append(
                    prepare.call(
                        dspark_confidence_calibrate_coupled_kernel,
                        hidden,
                        rank,
                        active_s,
                        stride_steps=stride_s,
                    )
                )
        return calls

    def _bind():
        _kernel(hidden, rank)
        for active_s, stride_s in step_pairs:
            _calibrate_kernel(hidden, rank, active_s, stride_s)
            if want_coupled:
                _calibrate_coupled_kernel(hidden, rank, active_s, stride_s)

    prepare.declare(_calls, bind=_bind)


def dspark_confidence(
    hidden: torch.Tensor,
    markov_embed: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m] = sigmoid(weight . [hidden[m] | markov_embed[m]])`` for BF16 rows
    ``hidden`` ([M, H]) and ``markov_embed`` ([M, R]) and the FP32 head row
    ``weight`` ([H + R]), into ``out`` ([M], FP32)."""
    rows, width = hidden.shape
    rank = markov_embed.shape[-1]
    if (
        hidden.dtype != torch.bfloat16
        or markov_embed.dtype != torch.bfloat16
        or weight.dtype != torch.float32
        or out.dtype != torch.float32
        or markov_embed.shape != (rows, rank)
        or weight.shape != (width + rank,)
        or out.shape != (rows,)
        or not (hidden.is_contiguous() and markov_embed.is_contiguous())
        or not (weight.is_contiguous() and out.is_contiguous())
    ):
        raise ValueError(
            "The TileLang DSpark confidence head needs contiguous BF16 [M, H] hidden "
            "and [M, R] Markov rows, an FP32 [H + R] weight and an FP32 [M] output: "
            f"hidden {tuple(hidden.shape)} {hidden.dtype}, Markov "
            f"{tuple(markov_embed.shape)} {markov_embed.dtype}, weight "
            f"{tuple(weight.shape)} {weight.dtype}, output {tuple(out.shape)} "
            f"{out.dtype}"
        )
    if rows == 0:
        return
    _kernel(width, rank)(hidden, markov_embed, weight, out)


def dspark_confidence_calibrate(
    hidden: torch.Tensor,
    markov_embed: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    slope: torch.Tensor,
    intercepts: torch.Tensor,
    idx_mapping: torch.Tensor,
    features: torch.Tensor,
    predictions: torch.Tensor,
    margins: torch.Tensor | None = None,
    *,
    active_steps: int | None = None,
    couple_inv_temp: torch.Tensor | None = None,
    couple_cf_bias: float | None = None,
) -> None:
    """Fused confidence head projection and online logistic calibration on the head's
    log-odds plus ``MARGIN_GAIN * log(1 + margin)``. ``margins`` (FP32 [M]): each
    row's top-2 draft logit margin; a step that measured none passes ``None``, which
    is a zero margin.

    ``active_steps`` (optional, defaults to ``stride_steps = intercepts.shape[0]``)
    supports dynamic 5<->7 drafting: writes cols ``0:active_steps`` and zeroes
    ``active_steps:stride_steps`` in ``features`` and ``predictions``.
    """
    rows, width = hidden.shape
    rank = markov_embed.shape[-1]
    stride_steps = intercepts.shape[0]
    steps = stride_steps if active_steps is None else int(active_steps)
    if (
        hidden.dtype != torch.bfloat16
        or markov_embed.dtype != torch.bfloat16
        or weight.dtype != torch.float32
        or out.dtype != torch.float32
        or slope.dtype != torch.float32
        or intercepts.dtype != torch.float32
        or idx_mapping.dtype != torch.int32
        or features.dtype != torch.float32
        or predictions.dtype != torch.float32
        or markov_embed.shape != (rows, rank)
        or weight.shape != (width + rank,)
        or out.shape != (rows,)
        or slope.shape != (1,)
        or idx_mapping.shape != (rows,)
        or features.ndim != 2
        or features.shape[1] != stride_steps
        or predictions.shape != features.shape
        or steps <= 0
        or steps > stride_steps
        or rows % steps != 0
        or not (hidden.is_contiguous() and markov_embed.is_contiguous())
        or not (weight.is_contiguous() and out.is_contiguous())
        or not (slope.is_contiguous() and intercepts.is_contiguous())
        or not (idx_mapping.is_contiguous() and features.is_contiguous())
        or not predictions.is_contiguous()
    ):
        raise ValueError(
            "Invalid inputs for fused TileLang DSpark confidence calibration"
        )
    if rows == 0:
        return
    if margins is None:
        margins = torch.zeros(rows, dtype=torch.float32, device=hidden.device)
    elif (
        margins.dtype != torch.float32
        or margins.shape != (rows,)
        or not margins.is_contiguous()
    ):
        raise ValueError(
            "The TileLang DSpark confidence calibration needs a contiguous FP32 [M] "
            f"margin: {tuple(margins.shape)} {margins.dtype}"
        )
    cf_bias = gcouple_cf_bias() if couple_cf_bias is None else float(couple_cf_bias)
    if couple_inv_temp is not None and cf_bias != 0.0:
        if (
            couple_inv_temp.dtype != torch.float32
            or couple_inv_temp.ndim != 1
            or not couple_inv_temp.is_contiguous()
        ):
            raise ValueError(
                "couple_inv_temp must be a contiguous 1D FP32 tensor: "
                f"{tuple(couple_inv_temp.shape)} {couple_inv_temp.dtype}"
            )
        _calibrate_coupled_kernel(width, rank, steps, stride_steps)(
            hidden,
            markov_embed,
            weight,
            out,
            slope,
            intercepts,
            idx_mapping,
            features,
            predictions,
            margins,
            couple_inv_temp,
            float(cf_bias),
        )
        return
    _calibrate_kernel(width, rank, steps, stride_steps)(
        hidden,
        markov_embed,
        weight,
        out,
        slope,
        intercepts,
        idx_mapping,
        features,
        predictions,
        margins,
    )


class TileLangConfidenceHead(DSparkConfidenceHead):
    """``DSparkConfidenceHead`` (its FP32 projection and weight loading) whose
    probability is the one-launch kernel."""

    tp_invariant: bool = True
    # Its calibrated launch reads each row's top-2 draft logit margin.
    takes_margin: bool = True

    def __init__(self, hidden_size: int, markov_rank: int, prefix: str = ""):
        super().__init__(hidden_size + markov_rank, prefix=prefix)
        self.hidden_size = hidden_size
        self.markov_rank = markov_rank

    def declare_kernels(self) -> None:
        declare(
            self.hidden_size,
            self.markov_rank,
            steps=getattr(self, "num_speculative_tokens", 5),
        )

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The TileLang DSpark confidence head returns probabilities: probability()"
        )

    def probability(
        self,
        hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Each row's acceptance probability, into ``out`` (FP32 [rows],
        contiguous) when given."""
        if out is None:
            out = torch.empty(
                hidden.shape[0], dtype=torch.float32, device=hidden.device
            )
        dspark_confidence(hidden, markov_embed, self.proj.weight.view(-1), out)
        return out

    def probability_and_calibrate(
        self,
        hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor | None,
        slope: torch.Tensor,
        intercepts: torch.Tensor,
        idx_mapping: torch.Tensor,
        features: torch.Tensor,
        predictions: torch.Tensor,
        margins: torch.Tensor | None = None,
        *,
        active_steps: int | None = None,
        couple_inv_temp: torch.Tensor | None = None,
        couple_cf_bias: float | None = None,
    ) -> torch.Tensor:
        """Each row's calibrated acceptance probability in one TileLang launch."""
        if out is None:
            out = torch.empty(
                hidden.shape[0], dtype=torch.float32, device=hidden.device
            )
        dspark_confidence_calibrate(
            hidden,
            markov_embed,
            self.proj.weight.view(-1),
            out,
            slope,
            intercepts,
            idx_mapping,
            features,
            predictions,
            margins,
            active_steps=active_steps,
            couple_inv_temp=couple_inv_temp,
            couple_cf_bias=couple_cf_bias,
        )
        return out


__all__ = [
    "MARGIN_CAP",
    "MARGIN_GAIN",
    "TileLangConfidenceHead",
    "declare",
    "dspark_confidence",
    "dspark_confidence_calibrate",
    "dspark_confidence_calibrate_coupled_kernel",
    "dspark_confidence_calibrate_kernel",
    "dspark_confidence_kernel",
    "gcouple_cf_bias",
]
