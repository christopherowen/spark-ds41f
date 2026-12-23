# SPDX-License-Identifier: Apache-2.0
"""The kernels of the mid-model draft cut (``spec_decode.mid_cut``).

- ``stage``, before the forward: the drafter's confidence of each draft as log-odds
  (scaled, plus its position's bias), the log cutoff, and the drafts the step kept.
- ``score``, after the tapped layer, one block a draft. For draft ``j``, whose token
  the row before it (row ``j``) decides, with ``x`` that row's state over its root mean
  square and ``q = P x - offset``: ``z = sum(q[k] * table[token, k]) + table[token, last]
  + q[last] + stage[1 + j]``, the sum over every column but the last. The table is a
  low-rank LM head, so the sum is the draft's logit as seen from this layer; the last
  column of ``P`` is how hard the position looks, whatever the draft. Writes
  ``log(sigmoid(z))``.
- ``apply``: the running sum of those is each draft's survival. The first draft whose
  survival is below the cutoff ends the step's live rows; the rows of it and of every
  draft after it become padding.

Every sum has a fixed order, so ranks holding the same state compute the same bits. A
NaN never drops a row: it compares false with the cutoff.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func annotations
# eagerly, and the symbolic shapes must resolve.
from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl, prepare

_PASS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
# BF16 values in one sixteen-byte load.
_VEC = 8
_THREADS = 256
# Below any cutoff in use: the forward's graph then neither scores nor cuts.
_OFF = -1e30


@tilelang.jit(pass_configs=_PASS)
def mid_cut_stage_kernel(drafts: int):
    steps = T.dynamic("steps")

    @T.prim_func
    def mid_cut_stage(
        confidence: T.Tensor((steps,), T.float32),
        cut: T.Tensor((1,), T.int32),
        bias: T.Tensor((drafts,), T.float32),
        stage: T.Tensor((1 + drafts,), T.float32),
        live: T.Tensor((1,), T.int32),
        num_drafts: T.int32,
        gain: T.float32,
        log_tau: T.float32,
    ):
        with T.Kernel(1, threads=32) as _:
            pdl.chain()
            tx = T.get_thread_binding()
            if tx < num_drafts:
                p = T.min(T.max(confidence[tx], T.float32(1e-6)), T.float32(1.0 - 1e-6))
                stage[1 + tx] = gain * T.log(p / (T.float32(1) - p)) + bias[tx]
            if tx == drafts:
                stage[0] = log_tau
                live[0] = T.min(cut[0], num_drafts)

    return mid_cut_stage


@tilelang.jit(pass_configs=_PASS)
def mid_cut_score_kernel(hidden: int, cols: int, drafts: int):
    assert hidden % _VEC == 0 and cols % 32 == 0 and _THREADS % cols == 0
    pieces = hidden // _VEC
    segments = _THREADS // cols
    assert pieces % segments == 0
    per_segment = pieces // segments
    chunks = -(-pieces // _THREADS)
    warps = _THREADS // 32
    rows = T.dynamic("rows")
    vocab = T.dynamic("vocab")

    @T.prim_func
    def mid_cut_score(
        state: T.Tensor((rows, hidden), T.bfloat16),
        input_ids: T.Tensor((rows,), T.int32),
        projection: T.Tensor((cols, hidden), T.bfloat16),
        offset: T.Tensor((cols,), T.float32),
        table: T.Tensor((vocab, cols), T.bfloat16),
        stage: T.Tensor((1 + drafts,), T.float32),
        live: T.Tensor((1,), T.int32),
        log_accept: T.Tensor((drafts,), T.float32),
    ):
        with T.Kernel(rows - 1, threads=_THREADS) as j:
            pdl.chain()
            tx = T.get_thread_binding()
            x = T.alloc_shared((hidden,), T.float32)
            part = T.alloc_shared((segments, cols), T.float32)
            squares = T.alloc_shared((warps,), T.float32)
            terms = T.alloc_shared((warps,), T.float32)
            piece = T.alloc_local((_VEC,), T.bfloat16)
            acc = T.alloc_local((_VEC,), T.float32)
            total = T.alloc_local((1,), T.float32)
            kept = T.alloc_var(T.int32, init=live[0])
            log_tau = T.alloc_var(T.float32, init=stage[0])
            if j < kept and log_tau > T.float32(_OFF):
                # The row that decides draft j, and its sum of squares.
                total[0] = T.float32(0)
                for c in T.serial(chunks):
                    at = c * _THREADS + tx
                    if at < pieces:
                        for i in T.vectorized(_VEC):
                            piece[i] = state[j, at * _VEC + i]
                        for i in T.unroll(_VEC):
                            value = T.cast(piece[i], T.float32)
                            x[at * _VEC + i] = value
                            total[0] += value * value
                total[0] = T.warp_reduce_sum(total[0])
                if tx % 32 == 0:
                    squares[tx // 32] = total[0]
                T.sync_threads()

                # Column tx % cols of the projection, a segment of the row a thread.
                column = tx % cols
                segment = tx // cols
                for i in T.unroll(_VEC):
                    acc[i] = T.float32(0)
                for c in T.serial(per_segment):
                    at = segment * per_segment + c
                    for i in T.vectorized(_VEC):
                        piece[i] = projection[column, at * _VEC + i]
                    for i in T.unroll(_VEC):
                        acc[i] += T.cast(piece[i], T.float32) * x[at * _VEC + i]
                for i in T.unroll(4):
                    acc[i] = acc[i] + acc[i + 4]
                for i in T.unroll(2):
                    acc[i] = acc[i] + acc[i + 2]
                part[segment, column] = acc[0] + acc[1]
                T.sync_threads()

                total[0] = T.float32(0)
                if tx < cols:
                    norm = T.alloc_var(T.float32, init=T.float32(0))
                    for w in T.serial(warps):
                        norm += squares[w]
                    q = T.alloc_var(T.float32, init=T.float32(0))
                    for s in T.serial(segments):
                        q += part[s, tx]
                    q = q / T.sqrt(norm / T.float32(hidden)) - offset[tx]
                    entry = T.cast(table[input_ids[1 + j], tx], T.float32)
                    if tx < cols - 1:
                        total[0] = q * entry
                    else:
                        total[0] = q + entry
                total[0] = T.warp_reduce_sum(total[0])
                if tx % 32 == 0:
                    terms[tx // 32] = total[0]
                T.sync_threads()
                if tx == 0:
                    z = T.alloc_var(T.float32, init=stage[1 + j])
                    for w in T.serial(cols // 32):
                        z += terms[w]
                    log_accept[j] = -T.log(T.float32(1) + T.exp(-z))

    return mid_cut_score


@tilelang.jit(pass_configs=_PASS)
def mid_cut_apply_kernel(drafts: int):
    rows = T.dynamic("rows")

    @T.prim_func
    def mid_cut_apply(
        is_padding: T.Tensor((rows,), T.uint8),
        stage: T.Tensor((1 + drafts,), T.float32),
        live: T.Tensor((1,), T.int32),
        log_accept: T.Tensor((drafts,), T.float32),
    ):
        with T.Kernel(1, threads=32) as _:
            pdl.chain()
            tx = T.get_thread_binding()
            if tx == 0:
                log_tau = T.alloc_var(T.float32, init=stage[0])
                if log_tau > T.float32(_OFF):
                    before = T.alloc_var(T.int32, init=T.min(live[0], rows - 1))
                    after = T.alloc_var(T.int32, init=before)
                    survival = T.alloc_var(T.float32, init=T.float32(0))
                    for j in T.serial(drafts):
                        if j < after:
                            survival += log_accept[j]
                            if survival < log_tau:
                                after = j
                    for j in T.serial(drafts):
                        if j >= after and j < before:
                            is_padding[1 + j] = T.uint8(1)
                    live[0] = after

    return mid_cut_apply


def calls(hidden: int, cols: int, drafts: int) -> list:
    """Every call the launches below make."""
    return [
        prepare.call(mid_cut_stage_kernel, drafts),
        prepare.call(mid_cut_score_kernel, hidden, cols, drafts),
        prepare.call(mid_cut_apply_kernel, drafts),
    ]


def declare(hidden: int, cols: int, drafts: int) -> None:
    prepare.declare(lambda: calls(hidden, cols, drafts))


_KERNELS: dict[tuple[int, ...], Any] = {}


def _kernel(factory: Any, *key: int) -> Any:
    cache_key = (id(factory), *key)
    kernel = _KERNELS.get(cache_key)
    if kernel is None:
        kernel = factory(*key)
        _KERNELS[cache_key] = kernel
    return kernel


def stage(
    confidence: torch.Tensor,
    cut: torch.Tensor,
    bias: torch.Tensor,
    stage: torch.Tensor,
    live: torch.Tensor,
    num_drafts: int,
    gain: float,
    log_tau: float,
) -> None:
    _kernel(mid_cut_stage_kernel, bias.shape[0])(
        confidence, cut, bias, stage, live, num_drafts, gain, log_tau
    )


def score(
    state: torch.Tensor,
    input_ids: torch.Tensor,
    projection: torch.Tensor,
    offset: torch.Tensor,
    table: torch.Tensor,
    stage: torch.Tensor,
    live: torch.Tensor,
    log_accept: torch.Tensor,
) -> None:
    cols, hidden = projection.shape
    _kernel(mid_cut_score_kernel, hidden, cols, log_accept.shape[0])(
        state, input_ids, projection, offset, table, stage, live, log_accept
    )


def apply(
    is_padding: torch.Tensor,
    stage: torch.Tensor,
    live: torch.Tensor,
    log_accept: torch.Tensor,
) -> None:
    _kernel(mid_cut_apply_kernel, log_accept.shape[0])(
        is_padding.view(torch.uint8), stage, live, log_accept
    )
