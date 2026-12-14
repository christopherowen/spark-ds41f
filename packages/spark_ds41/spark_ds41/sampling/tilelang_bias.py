# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Allowed-token, sparse-bias and minimum-length candidate."""

import torch

from vllm.tilelang_utils import T, tilelang
from spark_ds41.sampling.tilelang_controls import (
    _DTYPES,
    _HEADER,
    _PASS,
    _declare,
)
from spark_ds41.tilelang import pdl

_LOGITS_DTYPES = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def register_bias(
    *,
    vocab_size,
    logits_strides,
    allowed_stride,
    bias_ids_stride,
    bias_stride,
    stop_stride,
    width,
    stop_width=None,
):
    _declare(
        bias_kernel,
        [
            (
                vocab_size,
                stride,
                allowed_stride,
                bias_ids_stride,
                bias_stride,
                stop_stride,
                width,
                restore,
                "int64",
                "int64",
                4 if stride % 4 == 0 else 1,
            )
            for stride in logits_strides
            for restore in (False, True)
        ],
    )
    shard_stop_width = (
        1 << (max(int(stop_stride), 1) - 1).bit_length()
        if stop_width is None
        else int(stop_width)
    )
    _declare(
        shard_min_tokens_mask_kernel,
        [
            (logits_dtype, stop_stride, shard_stop_width, "int64", "int64")
            for logits_dtype in ("bfloat16", "float16", "float32")
        ],
    )


_THREADS = 128
_ROW_TILE = (
    8192  # Triton's LOGITS_BLOCK_SIZE: the row's fill and scan, a tile at a time
)


@tilelang.jit(pass_configs=_PASS)
def bias_kernel(
    vocab: int,
    stride: int,
    allowed_stride: int,
    bias_ids_stride: int,
    bias_stride: int,
    stop_stride: int,
    width: int,
    restore: bool,
    index_dtype: str,
    position_dtype: str,
    run: int,
):
    """``_bias_kernel`` in its tile form: a block a row, each list's ids and values
    loaded (predicated on the list's length) before the gathered logits, and those
    before any store, every masked store predicated. The row's -inf fill and the
    all-masked scan take 8192 columns a tile; only the last, partial tile clamps
    its loads and predicates its stores; with ``run`` 4 (16-byte aligned rows, the
    launch checked) the whole tiles are filled and read as vectors in Triton's
    layout. As Triton's maximum, the scan ignores NaN: a row is alive when some
    logit is above -inf. A row with an allowed list reads back only its allowed ids:
    every other column is the fill's -inf, or -inf or NaN where a bias met it, so
    they decide the scan's answer without the row's second pass."""
    rows, states, allowed_cols, bias_cols, bias_ids_cols, stop_cols = T.dynamic(
        "rows, states, allowed_cols, bias_cols, bias_ids_cols, stop_cols"
    )
    per = max(width // _THREADS, 1)
    row_per = _ROW_TILE // _THREADS
    full = vocab // _ROW_TILE

    def load_if(dtype, address, other, ok):
        helper = (
            "vllm_control_load_if_b32"
            if dtype == "int32"
            else ("vllm_control_load_if_f32")
        )
        return T.call_extern(dtype, helper, address, other, ok)

    def store_if(address, value, ok):
        return T.call_extern("handle", "vllm_control_store_if", address, value, ok)

    @T.macro
    def fill_row(logits, row, tx):
        for tile in T.serial(full):
            for r in T.unroll(row_per // run):
                col0 = tile * _ROW_TILE + r * (_THREADS * run) + run * tx
                for k in T.vectorized(run):
                    logits[row, col0 + k] = -T.infinity("float32")
        if vocab % _ROW_TILE:
            for j in T.unroll(row_per):
                col = full * _ROW_TILE + j * _THREADS + tx
                store_if(
                    T.address_of(logits[row, col]), -T.infinity("float32"), col < vocab
                )

    @T.macro
    def scan_row(logits, row, tx, row_values, alive):
        """Whether some column of the row is above -inf, the block's verdict in every
        thread's ``alive[0]``. Each tile ends with ``__syncthreads_or`` (one barrier
        that ORs the block's flags), and the scan stops at the first tile with a
        live column: the answer cannot change after it. A dead row reads every
        column, as Triton's maximum does."""
        tile = T.alloc_var(T.int32, init=0)
        while (tile < full) & (alive[0] == 0):
            for r in T.unroll(row_per // run):
                col0 = tile * _ROW_TILE + r * (_THREADS * run) + run * tx
                for k in T.vectorized(run):
                    row_values[r * run + k] = logits[row, col0 + k]
            for j in T.unroll(row_per):
                alive[0] = alive[0] | T.cast(
                    row_values[j] > -T.infinity("float32"), "int32"
                )
            alive[0] = T.call_extern("int32", "__syncthreads_or", alive[0])
            tile = tile + 1
        # A trace-time width check around a runtime test: not one condition.
        if vocab % _ROW_TILE:  # noqa: SIM102
            if alive[0] == 0:
                # A repeated last column does not change whether any is alive.
                for j in T.unroll(row_per):
                    col = full * _ROW_TILE + j * _THREADS + tx
                    row_values[j] = logits[row, T.min(col, vocab - 1)]
                for j in T.unroll(row_per):
                    alive[0] = alive[0] | T.cast(
                        row_values[j] > -T.infinity("float32"), "int32"
                    )
                alive[0] = T.call_extern("int32", "__syncthreads_or", alive[0])

    @T.prim_func
    def bias(
        logits: T.StridedTensor((rows, vocab), (stride, 1), "float32"),
        mapping: T.Tensor((rows,), index_dtype),
        positions: T.Tensor((rows,), position_dtype),
        num_allowed: T.Tensor((states,), "int32"),
        allowed: T.StridedTensor((states, allowed_cols), (allowed_stride, 1), "int32"),
        num_bias: T.Tensor((states,), "int32"),
        bias_ids: T.StridedTensor(
            (states, bias_ids_cols), (bias_ids_stride, 1), "int32"
        ),
        biases: T.StridedTensor((states, bias_cols), (bias_stride, 1), "float32"),
        min_lens: T.Tensor((states,), "int32"),
        num_stops: T.Tensor((states,), "int32"),
        restore_row: T.Tensor((states,), "int32"),
        stops: T.StridedTensor((states, stop_cols), (stop_stride, 1), "int32"),
    ):
        with T.Kernel(rows, threads=_THREADS) as block:
            T.import_source(_HEADER)
            tx = T.get_thread_binding()
            row = T.cast(block, "int64")
            req = T.alloc_var(T.int64, init=T.cast(mapping[block], "int64"))
            safe_req = T.max(req, T.int64(0))
            n_allowed = T.alloc_var(
                T.int32, init=T.if_then_else(req >= 0, num_allowed[safe_req], 0)
            )
            n_bias = T.alloc_var(
                T.int32, init=T.if_then_else(req >= 0, num_bias[safe_req], 0)
            )
            n_stops = T.alloc_var(
                T.int32, init=T.if_then_else(req >= 0, num_stops[safe_req], 0)
            )
            position = T.alloc_var(position_dtype, init=positions[block])
            min_len = T.alloc_var(
                T.int32, init=T.if_then_else(req >= 0, min_lens[safe_req], 0)
            )
            # Whether this row restores its stop tokens when nothing else is left.
            keep = T.alloc_var(
                T.int32,
                init=T.if_then_else(req >= 0, restore_row[safe_req], 0)
                if restore
                else 0,
            )
            ids = T.alloc_local((per,), "int32")
            allowed_ids = T.alloc_local((per,), "int32")
            values = T.alloc_local((per,), "float32")
            extra = T.alloc_local((per,), "float32")
            row_values = T.alloc_local((row_per,), "float32")
            alive = T.alloc_local((1,), "int32")
            if n_allowed > 0:
                for k in T.unroll(per):
                    col = k * _THREADS + tx
                    ids[k] = load_if(
                        "int32", T.address_of(allowed[req, col]), 0, col < n_allowed
                    )
                for k in T.unroll(per):
                    allowed_ids[k] = ids[k]
                for k in T.unroll(per):
                    values[k] = load_if(
                        "float32",
                        T.address_of(logits[row, ids[k]]),
                        T.float32(0),
                        k * _THREADS + tx < n_allowed,
                    )
                T.sync_threads()
                fill_row(logits, row, tx)
                T.sync_threads()
                for k in T.unroll(per):
                    store_if(
                        T.address_of(logits[row, ids[k]]),
                        values[k],
                        k * _THREADS + tx < n_allowed,
                    )
                T.sync_threads()
            if n_bias > 0:
                for k in T.unroll(per):
                    col = k * _THREADS + tx
                    ids[k] = load_if(
                        "int32", T.address_of(bias_ids[req, col]), 0, col < n_bias
                    )
                    extra[k] = load_if(
                        "float32",
                        T.address_of(biases[req, col]),
                        T.float32(0),
                        col < n_bias,
                    )
                for k in T.unroll(per):
                    values[k] = load_if(
                        "float32",
                        T.address_of(logits[row, ids[k]]),
                        T.float32(0),
                        k * _THREADS + tx < n_bias,
                    )
                for k in T.unroll(per):
                    store_if(
                        T.address_of(logits[row, ids[k]]),
                        values[k] + extra[k],
                        k * _THREADS + tx < n_bias,
                    )
                T.sync_threads()
            if (n_stops > 0) & (position + 1 < min_len):
                for k in T.unroll(per):
                    col = k * _THREADS + tx
                    ids[k] = load_if(
                        "int32", T.address_of(stops[req, col]), 0, col < n_stops
                    )
                if keep != 0:
                    for k in T.unroll(per):
                        values[k] = load_if(
                            "float32",
                            T.address_of(logits[row, ids[k]]),
                            -T.infinity("float32"),
                            k * _THREADS + tx < n_stops,
                        )
                    T.sync_threads()
                for k in T.unroll(per):
                    store_if(
                        T.address_of(logits[row, ids[k]]),
                        -T.infinity("float32"),
                        k * _THREADS + tx < n_stops,
                    )
                if keep != 0:
                    T.sync_threads()
                    alive[0] = 0
                    if n_allowed > 0:
                        for k in T.unroll(per):
                            seen = load_if(
                                "float32",
                                T.address_of(logits[row, allowed_ids[k]]),
                                -T.infinity("float32"),
                                k * _THREADS + tx < n_allowed,
                            )
                            alive[0] = alive[0] | T.cast(
                                seen > -T.infinity("float32"), "int32"
                            )
                        alive[0] = T.call_extern("int32", "__syncthreads_or", alive[0])
                    else:
                        scan_row(logits, row, tx, row_values, alive)
                    for k in T.unroll(per):
                        store_if(
                            T.address_of(logits[row, ids[k]]),
                            values[k],
                            (alive[0] == 0)
                            & (k * _THREADS + tx < n_stops)
                            & (values[k] > -T.infinity("float32"))
                            & (values[k] < T.infinity("float32")),
                        )

    return bias


def _run(logits) -> int:
    """4 when every row starts 16-byte aligned, else 1."""
    return 4 if logits.data_ptr() % 16 == 0 and logits.stride(0) % 4 == 0 else 1


def apply_logit_bias(
    logits,
    mapping,
    positions,
    num_allowed,
    allowed,
    num_bias,
    bias_ids,
    biases,
    min_lens,
    num_stops,
    restore_row,
    stops,
    check_all_masked_rows=False,
):
    if logits.shape[0]:
        width = (
            1
            << (
                max(allowed.shape[1], bias_ids.shape[1], stops.shape[1]) - 1
            ).bit_length()
        )
        bias_kernel(
            logits.shape[1],
            logits.stride(0),
            allowed.stride(0),
            bias_ids.stride(0),
            biases.stride(0),
            stops.stride(0),
            width,
            check_all_masked_rows,
            _DTYPES[mapping.dtype],
            _DTYPES[positions.dtype],
            _run(logits),
        )(
            logits,
            mapping,
            positions,
            num_allowed,
            allowed,
            num_bias,
            bias_ids,
            biases,
            min_lens,
            num_stops,
            restore_row,
            stops,
        )


@tilelang.jit(pass_configs=_PASS)
def shard_min_tokens_mask_kernel(
    logits_dtype: str,
    stop_stride: int,
    stop_width: int,
    index_dtype: str,
    position_dtype: str,
):
    """Mask ``stops[req, :num_stops[req]]`` to ``-inf`` in place on a TP rank's
    ``[rows, vocab]`` vocabulary shard ``[vocab_start, vocab_start + limit)``
    whenever ``positions[row] + 1 < min_lens[req]``."""
    rows, vocab, logits_stride, states, stop_cols = T.dynamic(
        "rows, vocab, logits_stride, states, stop_cols"
    )
    per = max(stop_width // _THREADS, 1)

    @T.prim_func
    def shard_min_tokens_mask(
        logits: T.StridedTensor((rows, vocab), (logits_stride, 1), logits_dtype),
        mapping: T.Tensor((rows,), index_dtype),
        positions: T.Tensor((rows,), position_dtype),
        min_lens: T.Tensor((states,), "int32"),
        num_stops: T.Tensor((states,), "int32"),
        stops: T.StridedTensor((states, stop_cols), (stop_stride, 1), "int32"),
        vocab_start: T.int64,
        limit: T.int64,
    ):
        with T.Kernel(rows, threads=_THREADS) as block:
            pdl.chain()
            tx = T.get_thread_binding()
            row = T.cast(block, "int64")
            req = T.alloc_var(T.int64, init=T.cast(mapping[block], "int64"))
            if req >= 0:
                n_stops = T.alloc_var(T.int32, init=num_stops[req])
                min_len = T.alloc_var(T.int32, init=min_lens[req])
                position = T.alloc_var(position_dtype, init=positions[block])
                if (n_stops > 0) & (position + 1 < min_len):
                    for k in T.unroll(per):
                        idx = k * _THREADS + tx
                        if idx < n_stops:
                            col = T.cast(stops[req, idx], T.int64) - vocab_start
                            if (col >= 0) & (col < limit):
                                logits[row, col] = -T.infinity(logits_dtype)

    return shard_min_tokens_mask


def apply_shard_min_tokens_mask(
    logits: torch.Tensor,
    mapping: torch.Tensor,
    positions: torch.Tensor,
    min_lens: torch.Tensor,
    num_stops: torch.Tensor,
    stops: torch.Tensor,
    vocab_start: int,
    vocab_cols: int,
) -> None:
    if logits.shape[0] and vocab_cols > 0:
        stop_width = 1 << (max(stops.shape[1], 1) - 1).bit_length()
        shard_min_tokens_mask_kernel(
            _LOGITS_DTYPES[logits.dtype],
            stops.stride(0),
            stop_width,
            _DTYPES[mapping.dtype],
            _DTYPES[positions.dtype],
        )(
            logits,
            mapping,
            positions,
            min_lens,
            num_stops,
            stops,
            int(vocab_start),
            min(int(vocab_cols), int(logits.shape[1])),
        )
