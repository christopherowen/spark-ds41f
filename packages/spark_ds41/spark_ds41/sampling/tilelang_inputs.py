# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang kernels of the V2 model runner's input preparation.

Integer and index bookkeeping launched every step, each the contract of the Triton
kernel it replaces, element for element, including which elements a launch writes
and which it leaves alone (the Triton kernels stay importable as the tests'
reference):

- ``gather_block_tables``: ``block_table._gather_block_tables_kernel``
- ``compute_slot_mappings``: ``block_table._compute_slot_mappings_kernel``
- ``apply_staged_writes``: ``buffer_utils._apply_write_kernel``
- ``zero_kv_blocks``: ``worker.utils._zero_kv_blocks_kernel``
- ``fill_kv_blocks``: ``zero_kv_blocks`` storing a given word (the debug-only
  ``VLLM_KV_CACHE_POISON`` check; it has no Triton original)
- ``prepare_prefill_inputs``: ``input_batch._prepare_prefill_inputs_kernel``
- ``prepare_pos_seq_lens``: ``input_batch._prepare_pos_seq_lens_kernel``
- ``combine_sampled_and_draft_tokens``:
  ``input_batch._combine_sampled_and_draft_tokens_kernel``
- ``expand_idx_mapping``: ``input_batch._expand_idx_mapping_kernel``
- ``post_update``: ``input_batch._post_update_kernel``
- ``post_update_num_computed_tokens``:
  ``input_batch._post_update_num_computed_tokens_kernel``
- ``prepare_dflash_inputs``: ``dflash.speculator._prepare_dflash_inputs_kernel``

Integer arithmetic follows Triton's: C division and remainder (``truncdiv``,
``truncmod``), int32 products where Triton multiplies int32 values, and stores that
truncate to the destination type. Every kernel has a device tensor argument, so it
launches on the caller's stream (graph capture included).

Preparation: every launch is ``_kernel(factory, *key)`` with ``key`` from the same
key function the owner's declaration uses (``*_calls``), so the declared call and the
launched call cannot drift apart. Owners declare their calls through
``prepare.declare`` (DeepSeek V4.1's TileLang preparation, the runner's
``JitWarmupRegistry`` owner ``TILELANG``) where the Triton kernels registered their
warmups. After the kernel cache is frozen, a call that was not declared raises
``KernelNotPreparedError`` at its first launch.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shapes must resolve.
from collections.abc import Callable, Sequence
from typing import NamedTuple, Any
import weakref

import torch

from spark_ds41.tilelang import pdl
from vllm.tilelang_utils import T, tilelang
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
try:
    from vllm.v1.core.boundary_checkpoint import (
        INSTRUCTION_CHECKPOINT_SLOT,
        MAX_BOUNDARY_STOP_TOKENS,
        NUM_BOUNDARY_CHECKPOINT_SLOTS,
        PREFILL_TAIL_CHECKPOINT_SLOT,
        PROMPT_CHECKPOINT_SLOT,
        RESPONSE_CHECKPOINT_SLOT,
    )
except ImportError:
    PROMPT_CHECKPOINT_SLOT = 0
    RESPONSE_CHECKPOINT_SLOT = 1
    INSTRUCTION_CHECKPOINT_SLOT = 2
    PREFILL_TAIL_CHECKPOINT_SLOT = 3
    NUM_BOUNDARY_CHECKPOINT_SLOTS = 4
    MAX_BOUNDARY_STOP_TOKENS = 128

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    # Every access is guarded by the kernel's own masks, as in Triton; buffers
    # reached through pointer tables have no meaningful extent to guard against.
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    # A name bound to a load stays one load: with replay on (TileLang's default),
    # IfStmtBinding re-substitutes binds under each guarded statement, and the
    # combine kernel re-read its request's scalars after every store (47 loads where
    # Triton's has 9).
    "tl.if_stmt_binding_inline_replayable_binds": False,
}
_THREADS = 256
_PER_THREAD = 4
# Stop tokens a request can have cut from its drafts; any past them only save nothing.
STOP_COLUMNS = 8
_CHUNK = _THREADS * _PER_THREAD  # elements a block covers in one pass
_REQUESTS = 32  # requests a block handles, a thread each
_SPAN = 1 << 40  # extent of a buffer reached through a pointer table, elements
_PAD = PAD_SLOT_ID

_DTYPES = {
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float32: "float32",
}

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}


def _kernel(factory: Any, *key: Any) -> Any:
    """``factory(*key)``, resolved once: before the kernel cache freezes it
    compiles on a miss; after, an undeclared key raises by name."""
    kernel = _KERNELS.get((id(factory), key))
    if kernel is None:
        kernel = _KERNELS[(id(factory), key)] = factory(*key)
    return kernel


def _next_power_of_2(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


def _ceil(value: int, unit: int) -> int:
    return -(-value // unit)


def _as(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """An input in the kernel's element type: a conversion is exact where Triton's
    load converts (widening) or its store truncates (narrowing)."""
    return tensor if tensor.dtype == dtype else tensor.to(dtype)


def _local_slot(position, block_id, block_size, cp_rank, cp_size, cp_interleave):
    """``cp_utils.cp_local_slot``: the rank-local KV slot of ``position`` in block
    ``block_id`` (int64), or PAD where another context-parallel rank owns it."""
    offset = T.truncmod(position, block_size * cp_size)
    if cp_size == 1:
        return block_id * block_size + offset
    mine = T.truncmod(T.truncdiv(offset, cp_interleave), cp_size) == cp_rank
    rounds = T.truncdiv(offset, cp_interleave * cp_size)
    local = rounds * cp_interleave + T.truncmod(offset, cp_interleave)
    return T.if_then_else(mine, block_id * block_size + local, T.int64(_PAD))


# --- Block tables -------------------------------------------------------------


@tilelang.jit(pass_configs=_PASS)
def gather_block_tables_kernel(idx_dtype: str, mask_sliding_window: bool = False):
    """Each batch row of every KV cache group's block table: the request's row
    copied up to its block count (with leading blocks wholly below a sliding-window
    group's ``sliding_window_reach`` nulled when ``mask_sliding_window`` is set) and
    zeroed to the row's end; rows from the batch's requests up to ``rows`` (the
    padded count) are zeroed. A block covers 1024 columns of one row of one group:
    ``chunk_groups`` and ``chunk_firsts`` list each group's 1024-column chunks
    (``gather_chunks``), so no block is launched past a narrow group's end. Groups
    whose width is a multiple of four and whose tables are 16-byte aligned move four
    columns a thread in 16-byte loads and stores; the others a column at a time,
    block-strided."""
    num_reqs = T.dynamic("num_reqs")
    groups = T.dynamic("groups")
    counts_reqs = T.dynamic("counts_reqs")
    counts_stride = T.dynamic("counts_stride")
    chunk_count = T.dynamic("chunk_count")

    @T.macro
    def _copy_chunk(
        c,
        row,
        idx_mapping,
        src_ptrs,
        dst_ptrs,
        widths,
        num_blocks,
        chunk_groups,
        chunk_firsts,
        num_computed_tokens,
        sliding_window_reach,
        block_sizes,
    ):
        tx = T.get_thread_binding()
        g = chunk_groups[c]
        first = chunk_firsts[c]
        src = T.make_tensor(src_ptrs[g], (_SPAN,), T.int32)
        dst = T.make_tensor(dst_ptrs[g], (_SPAN,), T.int32)
        width = widths[g]
        live = row < num_reqs
        raw_req = T.if_then_else(live, T.cast(idx_mapping[row], T.int64), T.int64(-1))
        real = raw_req >= T.int64(0)
        req = T.if_then_else(real, raw_req, T.int64(0))
        count = T.if_then_else(
            real, T.cast(num_blocks[g, req], T.int64), T.int64(0)
        )
        num_null = T.alloc_var(T.int64, init=T.int64(0))
        if mask_sliding_window:
            reach = sliding_window_reach[g]
            first_pos = T.if_then_else(real, num_computed_tokens[req], T.int32(0))
            bsize = block_sizes[g]
            if real and reach > 0:
                num_null = T.cast(
                    T.truncdiv(T.max(first_pos - reach, 0), bsize), T.int64
                )
        src_row = req * width
        dst_row = T.cast(row, T.int64) * width
        if (
            T.truncmod(width, 4) == 0
            and T.truncmod(src_ptrs[g], 16) == 0
            and T.truncmod(dst_ptrs[g], 16) == 0
        ):
            col = first + tx * _PER_THREAD
            if col < width:
                live_quad = (col >= num_null) and (col + _PER_THREAD <= count)
                zero_quad = (col + _PER_THREAD <= num_null) or (col >= count)
                if live_quad or zero_quad:
                    # Live columns, or zeros: a predicated-off load reads
                    # zero bits and touches no memory.
                    piece = T.ldg128(src[src_row + col], pred=live_quad)
                    T.stg128(dst[dst_row + col], piece)
                else:
                    for k in T.unroll(_PER_THREAD):
                        dst[dst_row + col + k] = T.if_then_else(
                            (col + k >= num_null) and (col + k < count),
                            src[src_row + col + k],
                            0,
                        )
        else:
            for k in T.unroll(_PER_THREAD):
                col = first + k * _THREADS + tx
                if col < width:
                    dst[dst_row + col] = T.if_then_else(
                        (col >= num_null) and (col < count), src[src_row + col], 0
                    )

    if mask_sliding_window:
        computed_reqs = T.dynamic("computed_reqs")

        @T.prim_func
        def gather_block_tables(
            idx_mapping: T.Tensor((num_reqs,), idx_dtype),
            src_ptrs: T.Tensor((groups,), T.ptr),
            dst_ptrs: T.Tensor((groups,), T.ptr),
            widths: T.Tensor((groups,), T.int64),
            num_blocks: T.StridedTensor(
                (groups, counts_reqs), (counts_stride, 1), T.int32
            ),
            chunk_groups: T.Tensor((chunk_count,), T.int32),
            chunk_firsts: T.Tensor((chunk_count,), T.int64),
            num_computed_tokens: T.Tensor((computed_reqs,), T.int32),
            sliding_window_reach: T.Tensor((groups,), T.int32),
            block_sizes: T.Tensor((groups,), T.int32),
            rows: T.int32,
        ):
            with T.Kernel(chunk_count, rows, threads=_THREADS) as (c, row):
                pdl.chain()
                _copy_chunk(
                    c,
                    row,
                    idx_mapping,
                    src_ptrs,
                    dst_ptrs,
                    widths,
                    num_blocks,
                    chunk_groups,
                    chunk_firsts,
                    num_computed_tokens,
                    sliding_window_reach,
                    block_sizes,
                )

        return gather_block_tables

    @T.prim_func
    def gather_block_tables(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        src_ptrs: T.Tensor((groups,), T.ptr),
        dst_ptrs: T.Tensor((groups,), T.ptr),
        widths: T.Tensor((groups,), T.int64),
        num_blocks: T.StridedTensor((groups, counts_reqs), (counts_stride, 1), T.int32),
        chunk_groups: T.Tensor((chunk_count,), T.int32),
        chunk_firsts: T.Tensor((chunk_count,), T.int64),
        rows: T.int32,
    ):
        with T.Kernel(chunk_count, rows, threads=_THREADS) as (c, row):
            pdl.chain()
            _copy_chunk(
                c,
                row,
                idx_mapping,
                src_ptrs,
                dst_ptrs,
                widths,
                num_blocks,
                chunk_groups,
                chunk_firsts,
                None,
                None,
                None,
            )

    return gather_block_tables


@tilelang.jit(pass_configs=_PASS)
def compute_slot_mappings_kernel(cp_size: int, cp_interleave: int, idx_dtype: str):
    """Each group's slot for every token of the step, and PAD from the step's
    token count to the end of the row; columns before the step's first token are
    left alone. A block covers 1024 columns of one group's row, four a thread; a
    token finds its request by binary search of the query starts (the same small
    array for the whole block), so a long prefill chunk spreads over the row's
    blocks instead of one program."""
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    positions_len = T.dynamic("positions_len")
    groups = T.dynamic("groups")
    counts_reqs = T.dynamic("counts_reqs")
    counts_stride = T.dynamic("counts_stride")
    out_rows = T.dynamic("out_rows")
    cols = T.dynamic("cols")
    out_stride = T.dynamic("out_stride")

    @T.prim_func
    def compute_slot_mappings(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        positions: T.Tensor((positions_len,), T.int64),
        table_ptrs: T.Tensor((groups,), T.ptr),
        table_strides: T.Tensor((groups,), T.int64),
        num_blocks: T.StridedTensor((groups, counts_reqs), (counts_stride, 1), T.int32),
        block_sizes: T.Tensor((groups,), T.int32),
        mapping_enabled: T.Tensor((groups,), T.bool),
        mapping_circular: T.Tensor((groups,), T.bool),
        dcp_sharded: T.Tensor((groups,), T.bool),
        slot_mappings: T.StridedTensor((out_rows, cols), (out_stride, 1), T.int64),
        cp_rank: T.int32,
    ):
        with T.Kernel(T.ceildiv(cols, _CHUNK), groups, threads=_THREADS) as (cx, g):
            pdl.chain()
            tx = T.get_thread_binding()
            lo = T.alloc_var(T.int32)
            hi = T.alloc_var(T.int32)
            first_token = query_start_loc[0]
            # From the step's token count, not the padded count: the gap can hold
            # stale slots of an earlier chunk (CUDA graphs read it).
            end_token = query_start_loc[num_reqs]
            table = T.make_tensor(table_ptrs[g], (_SPAN,), T.int32)
            stride = table_strides[g]
            kv_block = block_sizes[g]
            enabled = mapping_enabled[g]
            circular = mapping_circular[g]
            for k in T.unroll(_PER_THREAD):
                t = cx * _CHUNK + k * _THREADS + tx
                if t < cols:
                    if t >= end_token:
                        slot_mappings[g, t] = T.int64(_PAD)
                    elif t >= first_token:
                        # The request whose rows hold t: the first whose end is
                        # past it.
                        lo = 0
                        hi = num_reqs
                        while lo < hi:
                            mid = (lo + hi) >> 1
                            if query_start_loc[mid + 1] <= t:
                                lo = mid + 1
                            else:
                                hi = mid
                        raw_req = T.cast(idx_mapping[lo], T.int64)
                        real = raw_req >= T.int64(0)
                        req = T.if_then_else(real, raw_req, T.int64(0))
                        count = T.if_then_else(real, num_blocks[g, req], T.int32(0))
                        row = req * stride
                        position = positions[t]
                        if cp_size == 1:
                            index = T.if_then_else(
                                enabled and not circular,
                                T.truncdiv(position, kv_block),
                                T.int64(0),
                            )
                            in_bounds = index < count
                            number = T.if_then_else(in_bounds, table[row + index], 0)
                            valid = in_bounds and ((not circular) or (number != 0))
                            slot = T.cast(number * kv_block, T.int64) + (
                                T.truncmod(position, kv_block)
                            )
                        else:
                            single = circular or (not dcp_sharded[g])
                            virtual = kv_block * cp_size
                            offset = T.truncmod(position, virtual)
                            mine = (
                                T.truncmod(T.truncdiv(offset, cp_interleave), cp_size)
                                == cp_rank
                            )
                            local = T.if_then_else(
                                single,
                                position,
                                T.truncdiv(position, virtual) * kv_block
                                + T.truncdiv(offset, cp_interleave * cp_size)
                                * cp_interleave
                                + T.truncmod(offset, cp_interleave),
                            )
                            is_local = single or mine
                            index = T.if_then_else(
                                enabled and not circular,
                                T.truncdiv(local, kv_block),
                                T.int64(0),
                            )
                            in_bounds = index < count
                            number = T.if_then_else(
                                is_local and in_bounds, table[row + index], 0
                            )
                            valid = in_bounds and ((not circular) or (number != 0))
                            slot = T.if_then_else(
                                is_local,
                                T.cast(number * kv_block, T.int64)
                                + T.truncmod(local, kv_block),
                                T.int64(_PAD),
                            )
                        slot_mappings[g, t] = T.if_then_else(
                            enabled and valid, slot, T.int64(_PAD)
                        )

    return compute_slot_mappings


def gather_block_tables_key(
    idx_dtype: str, mask_sliding_window: bool = False
) -> tuple:
    return (idx_dtype, bool(mask_sliding_window))


def compute_slot_mappings_key(
    cp_size: int, cp_interleave: int, idx_dtype: str
) -> tuple:
    # Without context parallelism the interleave is dead code: one kernel.
    return (cp_size, cp_interleave if cp_size > 1 else 1, idx_dtype)


def gather_chunks(
    widths: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The group and first column of each 1024-column chunk of the groups' rows,
    for ``gather_block_tables``."""
    groups = [g for g, width in enumerate(widths) for _ in range(0, width, _CHUNK)]
    firsts = [first for width in widths for first in range(0, width, _CHUNK)]
    return (
        torch.tensor(groups, dtype=torch.int32, device=device),
        torch.tensor(firsts, dtype=torch.int64, device=device),
    )


# Per-destination pointer-table zero-tail watermark keyed by id(dst_ptrs):
# id(dst_ptrs) -> (data_ptr, (initialized_rows, prev_dirty_rows, captured_floor)).
# Never use WeakKeyDictionary on multi-element Tensors: CPython weakref_richcompare
# invokes Tensor.__eq__ without pointer-identity short-circuiting.
_GATHER_DST_STATE: dict[int, tuple[int, tuple[int, int, int]]] = {}
_GATHER_DST_FINALIZERS: dict[int, weakref.finalize] = {}


def _drop_gather_dst_state(dst_id: int) -> None:
    _GATHER_DST_STATE.pop(dst_id, None)
    _GATHER_DST_FINALIZERS.pop(dst_id, None)


def _get_gather_dst_state(dst_ptrs: torch.Tensor) -> tuple[int, int, int] | None:
    entry = _GATHER_DST_STATE.get(id(dst_ptrs))
    if entry is None:
        return None
    ptr, state = entry
    return state if ptr == int(dst_ptrs.data_ptr()) else None


def _set_gather_dst_state(
    dst_ptrs: torch.Tensor, state: tuple[int, int, int]
) -> None:
    dst_id = id(dst_ptrs)
    if dst_id not in _GATHER_DST_FINALIZERS:
        _GATHER_DST_FINALIZERS[dst_id] = weakref.finalize(
            dst_ptrs, _drop_gather_dst_state, dst_id
        )
    _GATHER_DST_STATE[dst_id] = (int(dst_ptrs.data_ptr()), state)


def invalidate_gather_block_tables(dst_ptrs: torch.Tensor | None = None) -> None:
    """Drop cached zero-tail watermark for ``dst_ptrs`` (or all tables if None)
    after an out-of-band direct write into ``input_block_tables``."""
    if dst_ptrs is None:
        for fin in list(_GATHER_DST_FINALIZERS.values()):
            fin.detach()
        _GATHER_DST_FINALIZERS.clear()
        _GATHER_DST_STATE.clear()
    else:
        dst_id = id(dst_ptrs)
        fin = _GATHER_DST_FINALIZERS.pop(dst_id, None)
        if fin is not None:
            fin.detach()
        _GATHER_DST_STATE.pop(dst_id, None)


def gather_block_tables(
    idx_mapping: torch.Tensor,
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    widths: torch.Tensor,
    num_blocks: torch.Tensor,
    chunks: tuple[torch.Tensor, torch.Tensor],
    rows: int,
    *,
    num_computed_tokens: torch.Tensor | None = None,
    sliding_window_reach: torch.Tensor | None = None,
    block_sizes: torch.Tensor | None = None,
) -> None:
    """``BlockTables.gather_block_tables``' launch: pointer tables as int64, and
    ``chunks`` from ``gather_chunks`` of the groups' widths. When
    ``num_computed_tokens`` is supplied alongside ``sliding_window_reach`` and
    ``block_sizes``, leading blocks wholly below each group's sliding-window
    reach are replaced with zero (the null block)."""
    chunk_groups, chunk_firsts = chunks
    if rows == 0 or chunk_groups.shape[0] == 0:
        return
    num_reqs = int(idx_mapping.shape[0])
    capturing = dst_ptrs.is_cuda and torch.cuda.is_current_stream_capturing()
    state = _get_gather_dst_state(dst_ptrs)
    if capturing:
        launch_rows = rows
        init_rows = max(rows, state[0]) if state is not None else rows
        dirty_rows = max(rows, state[1]) if state is not None else rows
        cap_floor = max(rows, state[2]) if state is not None else rows
        _set_gather_dst_state(dst_ptrs, (init_rows, dirty_rows, cap_floor))
    elif state is not None and rows <= state[0]:
        init_rows, prev_dirty_rows, cap_floor = state
        launch_rows = min(rows, max(num_reqs, prev_dirty_rows, cap_floor))
        if launch_rows >= prev_dirty_rows:
            new_dirty = max(min(num_reqs, launch_rows), cap_floor)
        else:
            new_dirty = prev_dirty_rows
        _set_gather_dst_state(dst_ptrs, (init_rows, new_dirty, cap_floor))
    else:
        launch_rows = rows
        cap_floor = state[2] if state is not None else 0
        _set_gather_dst_state(
            dst_ptrs,
            (
                rows,
                max(min(num_reqs, rows), cap_floor),
                cap_floor,
            ),
        )
    if launch_rows == 0:
        return
    mask_sw = (
        num_computed_tokens is not None
        and sliding_window_reach is not None
        and block_sizes is not None
    )
    key = gather_block_tables_key(_DTYPES[idx_mapping.dtype], mask_sw)
    if mask_sw:
        assert (
            num_computed_tokens is not None
            and sliding_window_reach is not None
            and block_sizes is not None
        )
        _kernel(gather_block_tables_kernel, *key)(
            idx_mapping,
            src_ptrs.view(torch.int64),
            dst_ptrs.view(torch.int64),
            widths,
            num_blocks,
            chunk_groups,
            chunk_firsts,
            _as(num_computed_tokens, torch.int32),
            _as(sliding_window_reach, torch.int32),
            _as(block_sizes, torch.int32),
            launch_rows,
        )
        return
    _kernel(gather_block_tables_kernel, *key)(
        idx_mapping, src_ptrs.view(torch.int64), dst_ptrs.view(torch.int64),
        widths, num_blocks, chunk_groups, chunk_firsts, launch_rows,
    )  # fmt: skip


def compute_slot_mappings(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    table_ptrs: torch.Tensor,
    table_strides: torch.Tensor,
    num_blocks: torch.Tensor,
    block_sizes: torch.Tensor,
    mapping_enabled: torch.Tensor,
    mapping_circular: torch.Tensor,
    dcp_sharded: torch.Tensor,
    slot_mappings: torch.Tensor,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
) -> None:
    """``BlockTables.compute_slot_mappings``' launch: pointer table as int64."""
    if table_ptrs.shape[0] == 0 or slot_mappings.shape[1] == 0:
        return
    key = compute_slot_mappings_key(cp_size, cp_interleave, _DTYPES[idx_mapping.dtype])
    _kernel(compute_slot_mappings_kernel, *key)(
        idx_mapping,
        _as(query_start_loc, torch.int32),
        _as(positions, torch.int64),
        table_ptrs.view(torch.int64),
        table_strides,
        num_blocks,
        block_sizes,
        mapping_enabled,
        mapping_circular,
        dcp_sharded,
        slot_mappings,
        cp_rank,
    )


# --- Staged writes ------------------------------------------------------------


@tilelang.jit(pass_configs=_PASS)
def apply_write_kernel(dtype: str, multi_group: bool):
    """Each staged write's contents into its row from its start column. A block
    covers 1024 elements of one write; ``chunks`` blocks cover the longest. One
    tensor's writes (``multi_group=False``), or int32 writes to the tensors of a
    pointer table, each write to its group's (``FusedStagedWriter``)."""
    writes = T.dynamic("writes")
    starts_len = T.dynamic("starts_len")
    contents_len = T.dynamic("contents_len")
    cu_len = T.dynamic("cu_len")

    if multi_group:
        groups = T.dynamic("groups")
        group_len = T.dynamic("group_len")

        @T.prim_func
        def apply_write(
            output_ptrs: T.Tensor((groups,), T.ptr),
            output_strides: T.Tensor((groups,), T.int64),
            indices: T.Tensor((writes,), T.int32),
            starts: T.Tensor((starts_len,), T.int32),
            contents: T.Tensor((contents_len,), T.int32),
            cu_lens: T.Tensor((cu_len,), T.int32),
            group_ids: T.Tensor((group_len,), T.int32),
            chunks: T.int32,
        ):
            with T.Kernel(writes, chunks, threads=_THREADS) as (w, cx):
                tx = T.get_thread_binding()
                begin = T.if_then_else(w > 0, cu_lens[w - 1], 0)
                length = cu_lens[w] - begin
                group = group_ids[w]
                output = T.make_tensor(output_ptrs[group], (_SPAN,), T.int32)
                base = T.cast(indices[w], T.int64) * output_strides[group] + starts[w]
                for k in T.unroll(_PER_THREAD):
                    j = cx * _CHUNK + k * _THREADS + tx
                    if j < length:
                        output[base + j] = contents[begin + j]

        return apply_write

    out_len = T.dynamic("out_len")

    @T.prim_func
    def apply_write(
        output: T.Tensor((out_len,), dtype),
        output_stride: T.int64,
        indices: T.Tensor((writes,), T.int32),
        starts: T.Tensor((starts_len,), T.int32),
        contents: T.Tensor((contents_len,), dtype),
        cu_lens: T.Tensor((cu_len,), T.int32),
        chunks: T.int32,
    ):
        with T.Kernel(writes, chunks, threads=_THREADS) as (w, cx):
            tx = T.get_thread_binding()
            begin = T.if_then_else(w > 0, cu_lens[w - 1], 0)
            length = cu_lens[w] - begin
            base = T.cast(indices[w], T.int64) * output_stride + starts[w]
            for k in T.unroll(_PER_THREAD):
                j = cx * _CHUNK + k * _THREADS + tx
                if j < length:
                    output[base + j] = contents[begin + j]

    return apply_write


def _longest(cu_lens: Sequence[int]) -> int:
    longest, previous = 0, 0
    for end in cu_lens:
        longest = max(longest, end - previous)
        previous = end
    return longest


def apply_staged_writes(
    output: torch.Tensor,
    output_stride: int,
    indices: torch.Tensor,
    starts: torch.Tensor,
    contents: torch.Tensor,
    cu_lens: torch.Tensor,
    host_cu_lens: Sequence[int],
) -> None:
    """``StagedWriteTensor.apply_write``'s launch; ``output`` is the tensor's flat
    view and ``host_cu_lens`` the host copy of ``cu_lens``."""
    chunks = _ceil(_longest(host_cu_lens), _CHUNK)
    if indices.shape[0] == 0 or chunks == 0:
        return
    _kernel(apply_write_kernel, _DTYPES[output.dtype], False)(
        output, output_stride, indices, starts, contents, cu_lens, chunks
    )


def apply_fused_staged_writes(
    output_ptrs: torch.Tensor,
    output_strides: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    contents: torch.Tensor,
    cu_lens: torch.Tensor,
    group_ids: torch.Tensor,
    host_cu_lens: Sequence[int],
) -> None:
    """``FusedStagedWriter.apply``'s launch: int32 writes through an int64 pointer
    table."""
    chunks = _ceil(_longest(host_cu_lens), _CHUNK)
    if indices.shape[0] == 0 or chunks == 0:
        return
    _kernel(apply_write_kernel, "int32", True)(
        output_ptrs, output_strides, indices, starts, contents, cu_lens, group_ids,
        chunks,
    )  # fmt: skip


# --- KV block zeroing ---------------------------------------------------------


_ZERO_THREADS = 128
_ZERO_PER_THREAD = 8
_ZERO_CHUNK = _ZERO_THREADS * _ZERO_PER_THREAD  # Triton's BLOCK_SIZE cap


@tilelang.jit(pass_configs=_PASS)
def zero_kv_blocks_kernel():
    """Zero every segment's page of each block: a block covers 1024 int32s of one
    segment's page of one KV block, in Triton's form. Only the page size is read
    before the early exit; the block id, stride and address are read together
    after it, and every store is an int32 predicated on the page (``_STORE_IF``),
    each thread's eight 128 apart."""
    segments = T.dynamic("segments")
    stride_len = T.dynamic("stride_len")
    page_len = T.dynamic("page_len")
    num_ids = T.dynamic("num_ids")

    @T.prim_func
    def zero_kv_blocks(
        seg_addrs: T.Tensor((segments,), T.ptr),
        seg_block_strides: T.Tensor((stride_len,), T.int64),
        seg_page_sizes: T.Tensor((page_len,), T.int64),
        block_ids: T.Tensor((num_ids,), T.int64),
        chunks: T.int32,
    ):
        # Blocks on x (up to 2^31 - 1), as Triton's grid has them.
        with T.Kernel(num_ids, segments, chunks, threads=_ZERO_THREADS) as (b, s, cx):
            T.import_source(_STORE_IF)
            tx = T.get_thread_binding()
            page = T.alloc_var(T.int64, init=seg_page_sizes[s])
            first = T.cast(cx, T.int64) * _ZERO_CHUNK
            if first < page:
                stride = T.alloc_var(T.int64, init=seg_block_strides[s])
                block_id = T.alloc_var(T.int64, init=block_ids[b])
                segment = T.make_tensor(seg_addrs[s], (_SPAN,), T.int32)
                base = block_id * stride
                for k in T.unroll(_ZERO_PER_THREAD):
                    col = first + k * _ZERO_THREADS + tx
                    T.call_extern(
                        "handle", "vllm_store_if_b32",
                        T.address_of(segment[base + col]), 0, col < page,
                    )  # fmt: skip

    return zero_kv_blocks


def zero_kv_blocks(
    seg_addrs: torch.Tensor,
    seg_block_strides: torch.Tensor,
    seg_page_sizes: torch.Tensor,
    block_ids: torch.Tensor,
    max_page_size: int,
) -> None:
    """``KVBlockZeroer.zero_block_ids``' launch: segment addresses as int64."""
    chunks = _ceil(max_page_size, _ZERO_CHUNK)
    if chunks == 0 or seg_addrs.shape[0] == 0 or block_ids.shape[0] == 0:
        return
    _kernel(zero_kv_blocks_kernel)(
        seg_addrs, seg_block_strides, seg_page_sizes, block_ids, chunks
    )


@tilelang.jit(pass_configs=_PASS)
def fill_kv_blocks_kernel():
    """``zero_kv_blocks_kernel`` storing ``word`` in place of zero: the same
    segments, pages and predicated int32 stores, so a fill covers exactly what
    zeroing covers."""
    segments = T.dynamic("segments")
    stride_len = T.dynamic("stride_len")
    page_len = T.dynamic("page_len")
    num_ids = T.dynamic("num_ids")

    @T.prim_func
    def fill_kv_blocks(
        seg_addrs: T.Tensor((segments,), T.ptr),
        seg_block_strides: T.Tensor((stride_len,), T.int64),
        seg_page_sizes: T.Tensor((page_len,), T.int64),
        block_ids: T.Tensor((num_ids,), T.int64),
        chunks: T.int32,
        word: T.int32,
    ):
        with T.Kernel(num_ids, segments, chunks, threads=_ZERO_THREADS) as (b, s, cx):
            T.import_source(_STORE_IF)
            tx = T.get_thread_binding()
            page = T.alloc_var(T.int64, init=seg_page_sizes[s])
            first = T.cast(cx, T.int64) * _ZERO_CHUNK
            if first < page:
                stride = T.alloc_var(T.int64, init=seg_block_strides[s])
                block_id = T.alloc_var(T.int64, init=block_ids[b])
                segment = T.make_tensor(seg_addrs[s], (_SPAN,), T.int32)
                base = block_id * stride
                for k in T.unroll(_ZERO_PER_THREAD):
                    col = first + k * _ZERO_THREADS + tx
                    T.call_extern(
                        "handle", "vllm_store_if_b32",
                        T.address_of(segment[base + col]), word, col < page,
                    )  # fmt: skip

    return fill_kv_blocks


def fill_kv_blocks(
    seg_addrs: torch.Tensor,
    seg_block_strides: torch.Tensor,
    seg_page_sizes: torch.Tensor,
    block_ids: torch.Tensor,
    max_page_size: int,
    word: int,
) -> None:
    """``KVBlockZeroer``'s fill under ``VLLM_KV_CACHE_POISON``: ``word`` an int32."""
    chunks = _ceil(max_page_size, _ZERO_CHUNK)
    if chunks == 0 or seg_addrs.shape[0] == 0 or block_ids.shape[0] == 0:
        return
    _kernel(fill_kv_blocks_kernel)(
        seg_addrs, seg_block_strides, seg_page_sizes, block_ids, chunks, word
    )


# --- The logits rows' inputs ------------------------------------------------------

_LOGITS_ROWS_THREADS = 128


@tilelang.jit(pass_configs=_PASS)
def logits_rows_kernel(index_dtype: str):
    """``input_ids[logits_indices]`` and ``positions[logits_indices]``, a thread a
    logits row, a negative index wrapping as torch's indexing does: the step's
    drafts and positions at its logits rows, which the samplers, the sink policy
    and its cut each gathered with torch."""
    num_tokens, num_logits = T.dynamic("num_tokens, num_logits")

    @T.prim_func
    def logits_rows(
        input_ids: T.Tensor((num_tokens,), T.int32),
        positions: T.Tensor((num_tokens,), T.int64),
        logits_indices: T.Tensor((num_logits,), index_dtype),
        ids_out: T.Tensor((num_logits,), T.int32),
        positions_out: T.Tensor((num_logits,), T.int64),
    ):
        with T.Kernel(
            T.ceildiv(num_logits, _LOGITS_ROWS_THREADS), threads=_LOGITS_ROWS_THREADS
        ) as b:
            pdl.chain()
            i = b * _LOGITS_ROWS_THREADS + T.get_thread_binding()
            index = T.alloc_var(
                T.int64,
                init=T.cast(logits_indices[T.min(i, num_logits - 1)], T.int64),
            )
            row = T.alloc_var(
                T.int64, init=T.if_then_else(index < 0, index + num_tokens, index)
            )
            token = T.alloc_var(T.int32, init=input_ids[row])
            position = T.alloc_var(T.int64, init=positions[row])
            if i < num_logits:
                ids_out[i] = token
                positions_out[i] = position

    return logits_rows


def logits_rows_key(index_dtype: torch.dtype) -> tuple:
    return (_DTYPES[index_dtype],)


def logits_rows(
    input_ids: Any,
    positions: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if positions is None and logits_indices is None:
        if hasattr(input_ids, "logits_rows"):
            return input_ids.logits_rows()
        return logits_rows(
            input_ids.input_ids,
            input_ids.positions,
            input_ids.logits_indices,
        )
    """The input ids and positions at the logits rows, as new tensors."""
    num_logits = logits_indices.shape[0]
    ids = torch.empty(num_logits, dtype=input_ids.dtype, device=input_ids.device)
    pos = torch.empty(num_logits, dtype=positions.dtype, device=positions.device)
    if num_logits:
        _kernel(logits_rows_kernel, *logits_rows_key(logits_indices.dtype))(
            input_ids, positions, logits_indices, ids, pos
        )
    return ids, pos


def logits_rows_calls(index_dtype: torch.dtype) -> list:
    return [_call(logits_rows_kernel, *logits_rows_key(index_dtype))]


# --- Rows the heads project ------------------------------------------------------


def gather_hidden_rows(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``source[indices]`` for in-range int64 indices: the hidden rows the LM head
    and the drafter's head project, through the CED decoder's TileLang row copy
    (packed rows, 16-byte pieces)."""
    from spark_ds41.tilelang import ced

    if indices.dtype != torch.int64:
        raise TypeError(
            f"hidden rows are gathered by int64 indices, not {indices.dtype}"
        )
    out = source.new_empty((indices.shape[0], *source.shape[1:]))
    if out.numel():
        ced.copy_rows(source, indices, out, scatter=False)
    return out


def gather_hidden_rows_calls(dtype: torch.dtype, width: int) -> list:
    from spark_ds41.tilelang import ced

    key = ced.packed_copy_rows_key(str(dtype).removeprefix("torch."), (width,), False)
    return [_call(ced.copy_rows_kernel, *key)]


# --- Padding rows -----------------------------------------------------------------

_PADDING_THREADS = 256


@tilelang.jit(pass_configs=_PASS)
def padding_rows_kernel():
    """``is_padding[i] = i >= live`` for ``i < rows``: the rows the MoE routers skip
    (``VLLM_MOE_SKIP_PADDING``), the target's before a step and the drafter's before
    its graph replays, where torch wrote two fills, or a comparison and a copy."""
    length = T.dynamic("length")

    @T.prim_func
    def padding_rows(
        is_padding: T.Tensor((length,), T.bool),
        live: T.int32,
        rows: T.int32,
    ):
        with T.Kernel(T.ceildiv(rows, _PADDING_THREADS), threads=_PADDING_THREADS) as b:
            pdl.chain()
            i = b * _PADDING_THREADS + T.get_thread_binding()
            if i < rows:
                is_padding[i] = i >= live

    return padding_rows


def padding_rows(is_padding: torch.Tensor, live: int, rows: int) -> None:
    """Rows ``live`` to ``rows`` of ``is_padding`` padding, the rows before them not."""
    if rows:
        _kernel(padding_rows_kernel)(is_padding, live, rows)


def padding_rows_calls() -> list:
    return [_call(padding_rows_kernel)]


# --- Verified tokens, one a logits row ----------------------------------------------

_FLATTEN_THREADS = 128


@tilelang.jit(pass_configs=_PASS)
def flatten_sampled_kernel():
    """``rejection_sampler._flatten_sampled_kernel`` and the zeros it wrote into:
    logits row ``cu_num_logits[r] + i`` takes request ``r``'s ``i``-th sampled
    token while ``i < num_sampled[r]``, every other row 0. A thread a row, its
    request found by a search over the request starts."""
    num_logits, num_reqs, cu_len, sampled_rows, width, sampled_stride = T.dynamic(
        "num_logits, num_reqs, cu_len, sampled_rows, width, sampled_stride"
    )

    @T.prim_func
    def flatten_sampled(
        flat: T.Tensor((num_logits,), T.int64),
        sampled: T.StridedTensor((sampled_rows, width), (sampled_stride, 1), T.int64),
        num_sampled: T.Tensor((num_reqs,), T.int32),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
    ):
        with T.Kernel(
            T.ceildiv(num_logits, _FLATTEN_THREADS), threads=_FLATTEN_THREADS
        ) as b:
            pdl.chain()
            row = b * _FLATTEN_THREADS + T.get_thread_binding()
            req = T.alloc_var(T.int32, init=-1)
            for r in T.serial(num_reqs):
                if (cu_num_logits[r] <= row) & (row < cu_num_logits[r + 1]):
                    req = r
            if row < num_logits:
                if req >= 0:
                    i = row - cu_num_logits[req]
                    flat[row] = T.if_then_else(
                        i < num_sampled[req],
                        sampled[req, T.min(i, width - 1)],
                        T.int64(0),
                    )
                else:
                    flat[row] = T.int64(0)

    return flatten_sampled


def flatten_sampled(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
) -> torch.Tensor:
    """Each request's sampled tokens at its logits rows, 0 elsewhere ([num_logits]
    int64)."""
    flat = torch.empty(num_logits, dtype=sampled.dtype, device=sampled.device)
    if num_logits:
        _kernel(flatten_sampled_kernel)(
            flat, sampled, num_sampled, _as(cu_num_logits, torch.int32)
        )
    return flat


def flatten_sampled_calls() -> list:
    return [_call(flatten_sampled_kernel)]


@tilelang.jit(pass_configs=_PASS)
def mask_dead_rows_kernel(idx_dtype: str):
    """Mask expanded_idx_mapping to -1 on dead verification rows
    (row - cu_num_logits[r] > dead_row_cut[r]) and gather each row's
    top_k and top_p with neutral values (vocab_size and 1.0)
    on dead rows."""
    num_logits, num_reqs, cu_len, states = T.dynamic(
        "num_logits, num_reqs, cu_len, states"
    )

    @T.prim_func
    def mask_dead_rows(
        out_idx: T.Tensor((num_logits,), idx_dtype),
        out_k: T.Tensor((num_logits,), T.int32),
        out_p: T.Tensor((num_logits,), T.float32),
        expanded_idx_mapping: T.Tensor((num_logits,), idx_dtype),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        dead_row_cut: T.Tensor((num_reqs,), T.int32),
        top_k_state: T.Tensor((states,), T.int32),
        top_p_state: T.Tensor((states,), T.float32),
        vocab_size: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(num_logits, _FLATTEN_THREADS), threads=_FLATTEN_THREADS
        ) as b:
            pdl.chain()
            row = b * _FLATTEN_THREADS + T.get_thread_binding()
            req = T.alloc_var(T.int32, init=-1)
            for r in T.serial(num_reqs):
                if (cu_num_logits[r] <= row) & (row < cu_num_logits[r + 1]):
                    req = r
            if row < num_logits:
                slot = T.alloc_var(
                    T.int64, init=T.cast(expanded_idx_mapping[row], T.int64)
                )
                live = (
                    (req >= 0)
                    & (slot >= T.int64(0))
                    & (
                        row - cu_num_logits[T.max(req, 0)]
                        <= dead_row_cut[T.max(req, 0)]
                    )
                )
                safe_slot = T.max(slot, T.int64(0))
                out_idx[row] = T.if_then_else(
                    live, expanded_idx_mapping[row], T.cast(-1, idx_dtype)
                )
                out_k[row] = T.if_then_else(
                    live, top_k_state[safe_slot], vocab_size
                )
                out_p[row] = T.if_then_else(
                    live, top_p_state[safe_slot], T.float32(1)
                )

    return mask_dead_rows


def mask_dead_rows_key(idx_dtype: torch.dtype) -> tuple:
    return (_DTYPES[idx_dtype],)


def mask_dead_rows(
    expanded_idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    dead_row_cut: torch.Tensor,
    top_k_state: torch.Tensor,
    top_p_state: torch.Tensor,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (live_idx_mapping, row_top_k, row_top_p) where rows past each
    request's dead_row_cut are masked to -1, vocab_size, and 1.0."""
    num_logits = expanded_idx_mapping.shape[0]
    device = expanded_idx_mapping.device
    out_idx = torch.empty_like(expanded_idx_mapping)
    out_k = torch.empty(num_logits, dtype=torch.int32, device=device)
    out_p = torch.empty(num_logits, dtype=torch.float32, device=device)
    if num_logits:
        num_reqs = dead_row_cut.shape[0]
        _kernel(
            mask_dead_rows_kernel,
            *mask_dead_rows_key(expanded_idx_mapping.dtype),
        )(
            out_idx,
            out_k,
            out_p,
            expanded_idx_mapping.contiguous(),
            _as(cu_num_logits[: num_reqs + 1], torch.int32),
            _as(dead_row_cut, torch.int32),
            top_k_state,
            top_p_state,
            int(vocab_size),
        )
    return out_idx, out_k, out_p


def mask_dead_rows_calls() -> list:
    return [_call(mask_dead_rows_kernel, *mask_dead_rows_key(torch.int64))]


# --- Per-request row scatters ---------------------------------------------------

_SCATTER_THREADS = 128

_SCALARS = {"int32": T.int32, "int64": T.int64, "float32": T.float32}


@tilelang.jit(pass_configs=_PASS)
def fill_rows_kernel(idx_dtype: str, dtype: str):
    """``state[rows] = value``, whole rows, a negative index wrapping as torch's
    indexing does: the new requests' rows reset (the request state's drafts to 0,
    adaptive verification's confidences to 1), where torch filled each request's
    row as it was added. A thread an element."""
    count, state_rows, state_cols, state_stride = T.dynamic(
        "count, state_rows, state_cols, state_stride"
    )
    grid = T.ceildiv(count * state_cols, _SCATTER_THREADS)

    @T.prim_func
    def fill_rows(
        rows: T.Tensor((count,), idx_dtype),
        state: T.StridedTensor((state_rows, state_cols), (state_stride, 1), dtype),
        value: _SCALARS[dtype],
    ):
        with T.Kernel(grid, threads=_SCATTER_THREADS) as b:
            e = b * _SCATTER_THREADS + T.get_thread_binding()
            r = T.min(e // state_cols, count - 1)
            j = e % state_cols
            index = T.alloc_var(T.int64, init=T.cast(rows[r], T.int64))
            if e < count * state_cols:
                state[T.if_then_else(index < 0, index + state_rows, index), j] = value

    return fill_rows


def fill_rows_key(idx_dtype: torch.dtype, dtype: torch.dtype) -> tuple:
    return (_DTYPES[idx_dtype], _DTYPES[dtype])


def fill_rows(rows: torch.Tensor, state: torch.Tensor, value: float) -> None:
    """``state[rows] = value`` for a 2-D ``state`` of contiguous rows."""
    if rows.numel() and state.shape[1]:
        _kernel(fill_rows_kernel, *fill_rows_key(rows.dtype, state.dtype))(
            rows, state, value
        )


def fill_rows_calls(idx_dtype: torch.dtype, dtype: torch.dtype) -> list:
    return [_call(fill_rows_kernel, *fill_rows_key(idx_dtype, dtype))]


@tilelang.jit(pass_configs=_PASS)
def scatter_rows_kernel(idx_dtype: str, dtype: str, gather: bool):
    """``state[idx_mapping] = source`` for the batch's ``[num_reqs, width]`` rows, a
    negative index wrapping as torch's indexing does, and with ``gather`` the rows
    read back (``out = state[idx_mapping, :width]``, which is ``source``): the
    runner's commit of a step's drafts, and adaptive verification's confidences. A
    thread an element, its loads clamped into the batch and issued before its
    guarded stores."""
    num_reqs, width, source_rows, source_stride = T.dynamic(
        "num_reqs, width, source_rows, source_stride"
    )
    state_rows, state_cols, state_stride = T.dynamic(
        "state_rows, state_cols, state_stride"
    )
    grid = T.ceildiv(num_reqs * width, _SCATTER_THREADS)

    if gather:

        @T.prim_func
        def scatter_rows_gather(
            idx_mapping: T.Tensor((num_reqs,), idx_dtype),
            source: T.StridedTensor((source_rows, width), (source_stride, 1), dtype),
            state: T.StridedTensor((state_rows, state_cols), (state_stride, 1), dtype),
            out: T.Tensor((num_reqs, width), dtype),
        ):
            with T.Kernel(grid, threads=_SCATTER_THREADS) as b:
                e = b * _SCATTER_THREADS + T.get_thread_binding()
                r = T.min(e // width, num_reqs - 1)
                j = e % width
                index = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
                value = T.alloc_var(dtype, init=source[r, j])
                if e < num_reqs * width:
                    state[T.if_then_else(index < 0, index + state_rows, index), j] = (
                        value
                    )
                    out[r, j] = value

        return scatter_rows_gather

    @T.prim_func
    def scatter_rows(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        source: T.StridedTensor((source_rows, width), (source_stride, 1), dtype),
        state: T.StridedTensor((state_rows, state_cols), (state_stride, 1), dtype),
    ):
        with T.Kernel(grid, threads=_SCATTER_THREADS) as b:
            e = b * _SCATTER_THREADS + T.get_thread_binding()
            r = T.min(e // width, num_reqs - 1)
            j = e % width
            index = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            value = T.alloc_var(dtype, init=source[r, j])
            if e < num_reqs * width:
                state[T.if_then_else(index < 0, index + state_rows, index), j] = value

    return scatter_rows


def scatter_rows_key(idx_dtype: torch.dtype, dtype: torch.dtype, gather: bool) -> tuple:
    return (_DTYPES[idx_dtype], _DTYPES[dtype], gather)


def scatter_rows(
    idx_mapping: torch.Tensor,
    source: torch.Tensor,
    state: torch.Tensor,
    gather: bool = False,
) -> torch.Tensor | None:
    """``state[idx_mapping, :width] = source[:num_reqs]``; with ``gather``, returns
    the rows read back as a new ``[num_reqs, width]`` tensor."""
    num_reqs = idx_mapping.shape[0]
    source = source[:num_reqs]
    key = scatter_rows_key(idx_mapping.dtype, source.dtype, gather)
    if num_reqs == 0 or source.shape[1] == 0:
        return source.clone() if gather else None
    if not gather:
        _kernel(scatter_rows_kernel, *key)(idx_mapping, source, state)
        return None
    out = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    _kernel(scatter_rows_kernel, *key)(idx_mapping, source, state, out)
    return out


def scatter_rows_calls(
    idx_dtype: torch.dtype, dtype: torch.dtype, gather: bool
) -> list:
    return [_call(scatter_rows_kernel, *scatter_rows_key(idx_dtype, dtype, gather))]


@tilelang.jit(pass_configs=_PASS)
def scatter_rows_pair_kernel(idx_dtype: str, dtype: str):
    """Fused two-table row scatter: ``state_a[idx_mapping] = source_a`` and
    ``state_b[idx_mapping] = source_b`` in one launch (adaptive verification's
    current + planned confidence snapshots)."""
    num_reqs, width = T.dynamic("num_reqs, width")
    src_a_rows, src_a_stride = T.dynamic("src_a_rows, src_a_stride")
    src_b_rows, src_b_stride = T.dynamic("src_b_rows, src_b_stride")
    dst_a_rows, dst_a_cols, dst_a_stride = T.dynamic(
        "dst_a_rows, dst_a_cols, dst_a_stride"
    )
    dst_b_rows, dst_b_cols, dst_b_stride = T.dynamic(
        "dst_b_rows, dst_b_cols, dst_b_stride"
    )
    grid = T.ceildiv(num_reqs * width, _SCATTER_THREADS)

    @T.prim_func
    def scatter_rows_pair(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        source_a: T.StridedTensor((src_a_rows, width), (src_a_stride, 1), dtype),
        state_a: T.StridedTensor((dst_a_rows, dst_a_cols), (dst_a_stride, 1), dtype),
        source_b: T.StridedTensor((src_b_rows, width), (src_b_stride, 1), dtype),
        state_b: T.StridedTensor((dst_b_rows, dst_b_cols), (dst_b_stride, 1), dtype),
    ):
        with T.Kernel(grid, threads=_SCATTER_THREADS) as b:
            pdl.chain()
            e = b * _SCATTER_THREADS + T.get_thread_binding()
            r = T.min(e // width, num_reqs - 1)
            j = e % width
            index = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            val_a = T.alloc_var(dtype, init=source_a[r, j])
            val_b = T.alloc_var(dtype, init=source_b[r, j])
            if e < num_reqs * width:
                row_a = T.if_then_else(index < 0, index + dst_a_rows, index)
                row_b = T.if_then_else(index < 0, index + dst_b_rows, index)
                state_a[row_a, j] = val_a
                state_b[row_b, j] = val_b

    return scatter_rows_pair


def scatter_rows_pair_key(idx_dtype: torch.dtype, dtype: torch.dtype) -> tuple:
    return (_DTYPES[idx_dtype], _DTYPES[dtype])


def scatter_rows_pair(
    idx_mapping: torch.Tensor,
    source_a: torch.Tensor,
    state_a: torch.Tensor,
    source_b: torch.Tensor,
    state_b: torch.Tensor,
) -> None:
    """Fused ``state_a[idx_mapping, :w] = source_a[:n]`` and
    ``state_b[idx_mapping, :w] = source_b[:n]`` in one kernel launch."""
    num_reqs = idx_mapping.shape[0]
    source_a = source_a[:num_reqs]
    source_b = source_b[:num_reqs]
    if num_reqs == 0 or source_a.shape[1] == 0:
        return
    if source_a.shape != source_b.shape or source_a.dtype != source_b.dtype:
        scatter_rows(idx_mapping, source_a, state_a)
        scatter_rows(idx_mapping, source_b, state_b)
        return
    _kernel(
        scatter_rows_pair_kernel,
        *scatter_rows_pair_key(idx_mapping.dtype, source_a.dtype),
    )(idx_mapping, source_a, state_a, source_b, state_b)


def scatter_rows_pair_calls(idx_dtype: torch.dtype, dtype: torch.dtype) -> list:
    return [
        _call(scatter_rows_pair_kernel, *scatter_rows_pair_key(idx_dtype, dtype))
    ]


@tilelang.jit(pass_configs=_PASS)
def gather_rows_kernel(idx_dtype: str, dtype: str):
    """``out = state[idx_mapping, :width]`` for the batch's ``[num_reqs, width]``
    rows, a negative index wrapping as torch's indexing does: the drafts a step's
    inputs consumed, which the async-scheduling hand-off copies to the host. A
    thread an element, its index load clamped into the batch and its store
    guarded."""
    num_reqs, width = T.dynamic("num_reqs, width")
    state_rows, state_cols, state_stride = T.dynamic(
        "state_rows, state_cols, state_stride"
    )
    grid = T.ceildiv(num_reqs * width, _SCATTER_THREADS)

    @T.prim_func
    def gather_rows(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        state: T.StridedTensor((state_rows, state_cols), (state_stride, 1), dtype),
        out: T.Tensor((num_reqs, width), dtype),
    ):
        with T.Kernel(grid, threads=_SCATTER_THREADS) as b:
            pdl.chain()
            e = b * _SCATTER_THREADS + T.get_thread_binding()
            r = T.min(e // width, num_reqs - 1)
            j = e % width
            index = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
            if e < num_reqs * width:
                out[r, j] = state[
                    T.if_then_else(index < 0, index + state_rows, index), j
                ]

    return gather_rows


def gather_rows_key(idx_dtype: torch.dtype, dtype: torch.dtype) -> tuple:
    return (_DTYPES[idx_dtype], _DTYPES[dtype])


def gather_rows(
    idx_mapping: torch.Tensor, state: torch.Tensor, out: torch.Tensor
) -> None:
    """``out[:] = state[idx_mapping, :out.shape[1]]``, into a contiguous ``out`` of
    ``[num_reqs, width]``."""
    if out.numel():
        _kernel(gather_rows_kernel, *gather_rows_key(idx_mapping.dtype, state.dtype))(
            idx_mapping, state, out
        )


def gather_rows_calls(idx_dtype: torch.dtype, dtype: torch.dtype) -> list:
    return [_call(gather_rows_kernel, *gather_rows_key(idx_dtype, dtype))]


# --- Adaptive verification's draft budget -----------------------------------------

_BUDGET_THREADS = 256

_BUDGET_HEADER = r"""
// torch.topk's radix key of an FP32 value: larger keys rank first, every NaN
// above +inf (TopKTypeConfig<float>::convert).
__device__ __forceinline__ unsigned int vllm_topk_key(float v) {
  unsigned int x = __float_as_uint(v);
  unsigned int mask = (x & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return (v == v) ? (x ^ mask) : 0xffffffffu;
}
// A product rounded as torch's scan writes it (no contraction with a neighbour).
__device__ __forceinline__ float vllm_budget_mul(float a, float b) {
  return __fmul_rn(a, b);
}
"""


@tilelang.jit(pass_configs=_PASS)
def assign_draft_budget_kernel(steps: int, idx_dtype: str):
    """``adaptive_verification._assign_draft_token_budget``'s torch chain, one
    block: each request's survival (the running product of its confidences, in
    the order torch's cumprod takes: sequential through CUB for one request, the
    Sklansky scan of ``tensor_kernel_scan_innermost_dim`` for several), -inf
    past its scheduled drafts; the ``draft_budget`` best slots as ``torch.topk``
    picks them (radix keys, NaN highest, ties to the lower slot); and each
    request's admitted count into ``capacities``."""
    num_reqs, prob_rows, prob_stride = T.dynamic("num_reqs, prob_rows, prob_stride")
    scan_threads = 16  # torch's num_threads_x for these rows (at least 2**4)
    while 2 * scan_threads < steps:
        scan_threads *= 2
    scan_levels = scan_threads.bit_length()  # m = 0 .. log2(scan_threads)

    @T.prim_func
    def assign_draft_budget(
        confidence_probs: T.StridedTensor(
            (prob_rows, steps), (prob_stride, 1), T.float32
        ),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        capacities: T.Tensor((num_reqs,), T.int32),
        draft_budget: T.int32,
    ):
        with T.Kernel(1, threads=_BUDGET_THREADS):
            T.import_source(_BUDGET_HEADER)
            pdl.chain()
            tx = T.get_thread_binding()
            slots = num_reqs * steps
            keys = T.alloc_shared((_BUDGET_THREADS * 8,), T.uint32)
            admitted = T.alloc_shared((_BUDGET_THREADS * 8,), T.int32)
            row = T.alloc_local((steps,), T.float32)
            for chunk in T.serial(T.ceildiv(num_reqs, _BUDGET_THREADS)):
                req = chunk * _BUDGET_THREADS + tx
                if req < num_reqs:
                    state = T.cast(idx_mapping[req], T.int64)
                    for j in T.unroll(steps):
                        row[j] = confidence_probs[state, j]
                    if num_reqs == 1:
                        for j in T.unroll(1, steps):
                            row[j] = T.call_extern(
                                "float32", "vllm_budget_mul", row[j - 1], row[j]
                            )
                    else:
                        # tensor_kernel_scan_innermost_dim's Sklansky levels over the
                        # row padded with ones to 2 * scan_threads positions (ones
                        # past the row: their products are exact and none feeds it).
                        for m in T.unroll(scan_levels):
                            for t in T.unroll(scan_threads):
                                a = ((t >> m) << (m + 1)) | (1 << m)
                                if a + t % (1 << m) < steps:
                                    row[a + t % (1 << m)] = T.call_extern(
                                        "float32",
                                        "vllm_budget_mul",
                                        row[a + t % (1 << m)],
                                        row[a - 1],
                                    )
                    limit = capacities[req]
                    for j in T.unroll(steps):
                        keys[req * steps + j] = T.call_extern(
                            "uint32",
                            "vllm_topk_key",
                            T.if_then_else(j >= limit, -T.infinity(T.float32), row[j]),
                        )
            T.sync_threads()
            for chunk in T.serial(T.ceildiv(slots, _BUDGET_THREADS)):
                e = chunk * _BUDGET_THREADS + tx
                if e < slots:
                    key = keys[e]
                    rank = T.alloc_var(T.int32, init=0)
                    for f in T.serial(slots):
                        if (keys[f] > key) | ((keys[f] == key) & (f < e)):
                            rank = rank + 1
                    admitted[e] = T.if_then_else(rank < draft_budget, 1, 0)
            T.sync_threads()
            for chunk in T.serial(T.ceildiv(num_reqs, _BUDGET_THREADS)):
                req = chunk * _BUDGET_THREADS + tx
                if req < num_reqs:
                    count = T.alloc_var(T.int32, init=0)
                    for j in T.unroll(steps):
                        count = count + admitted[req * steps + j]
                    capacities[req] = count

    return assign_draft_budget


def assign_draft_budget_key(steps: int, idx_dtype: torch.dtype) -> tuple:
    return (steps, _DTYPES[idx_dtype])


def assign_draft_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    steps: int,
) -> None:
    """``_assign_draft_token_budget``: ``capacities`` enters holding each
    request's scheduled draft count and leaves holding its admitted count."""
    if idx_mapping.shape[0] * steps > _BUDGET_THREADS * 8:
        raise ValueError(
            f"{idx_mapping.shape[0]} requests of {steps} drafts exceed the draft "
            f"budget kernel's {_BUDGET_THREADS * 8} slots"
        )
    _kernel(
        assign_draft_budget_kernel, *assign_draft_budget_key(steps, idx_mapping.dtype)
    )(confidence_probs, idx_mapping, capacities, draft_budget)


def assign_draft_budget_calls(steps: int) -> list:
    return [
        _call(assign_draft_budget_kernel, *assign_draft_budget_key(steps, torch.int64))
    ]


# --- Adaptive verification's offsets ------------------------------------------

_SCAN = 256  # requests a pass of the offsets' scan


@T.macro
def _scan_step(a, b, tx, offset):
    """One Hillis-Steele step of two inclusive scans in shared memory."""
    left_a = T.alloc_var(T.int32, init=T.if_then_else(tx >= offset, a[tx - offset], 0))
    left_b = T.alloc_var(T.int32, init=T.if_then_else(tx >= offset, b[tx - offset], 0))
    T.sync_threads()
    a[tx] = a[tx] + left_a
    b[tx] = b[tx] + left_b
    T.sync_threads()


@tilelang.jit(pass_configs=_PASS)
def adaptive_offsets_kernel(width: int, idx_dtype: str):
    """``AdaptiveVerificationManager.reallocate_drafts``' offsets in one block, the
    torch chain's values: ``cu_num_logits = [0, cumsum(capacities + bonus)]``,
    ``query_start_loc = [0, cumsum(capacities + non_draft)]``, and every later entry
    of ``query_start_loc`` ``num_tokens``. A step without drafts (``drafted`` 0)
    zeroes ``capacities`` first. The scans take 256 requests a pass, each pass
    carrying the last one's totals.

    With the offsets, each request's logits rows (up to ``width``, the decode
    query length) take its state index and position, ``expand_idx_mapping``'s
    values, which its own launch wrote after this one."""
    num_reqs, non_draft_len, cu_len, starts_len = T.dynamic(
        "num_reqs, non_draft_len, cu_len, starts_len"
    )
    expanded_len, local_len = T.dynamic("expanded_len, local_len")

    @T.prim_func
    def adaptive_offsets(
        capacities: T.Tensor((num_reqs,), T.int32),
        non_draft: T.Tensor((non_draft_len,), T.int32),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        expanded_idx_mapping: T.Tensor((expanded_len,), idx_dtype),
        expanded_local_pos: T.Tensor((local_len,), T.int32),
        bonus: T.int32,
        num_tokens: T.int32,
        drafted: T.int32,
    ):
        with T.Kernel(1, threads=_SCAN):
            pdl.chain()
            tx = T.get_thread_binding()
            a = T.alloc_shared((_SCAN,), T.int32)
            b = T.alloc_shared((_SCAN,), T.int32)
            carry_a = T.alloc_var(T.int32, init=0)
            carry_b = T.alloc_var(T.int32, init=0)
            if tx == 0:
                cu_num_logits[0] = 0
                query_start_loc[0] = 0
            for chunk in T.serial(T.ceildiv(num_reqs, _SCAN)):
                req = chunk * _SCAN + tx
                inside = req < num_reqs
                nd = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(
                        inside,
                        T.max(0, non_draft[T.min(req, num_reqs - 1)]),
                        0,
                    ),
                )
                nb = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(inside, T.max(0, T.min(bonus, nd)), 0),
                )
                capacity = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(
                        inside & (drafted != 0) & (nd > 0),
                        capacities[T.min(req, num_reqs - 1)],
                        0,
                    ),
                )
                if inside & ((drafted == 0) | (nd <= 0)):
                    capacities[req] = 0
                a[tx] = T.if_then_else(inside, capacity + nb, 0)
                b[tx] = T.if_then_else(inside, capacity + nd, 0)
                T.sync_threads()
                _scan_step(a, b, tx, 1)
                _scan_step(a, b, tx, 2)
                _scan_step(a, b, tx, 4)
                _scan_step(a, b, tx, 8)
                _scan_step(a, b, tx, 16)
                _scan_step(a, b, tx, 32)
                _scan_step(a, b, tx, 64)
                _scan_step(a, b, tx, 128)
                if inside:
                    end = carry_a + a[tx]
                    cu_num_logits[req + 1] = end
                    query_start_loc[req + 1] = carry_b + b[tx]
                    state = T.alloc_var(idx_dtype, init=idx_mapping[req])
                    for j in T.serial(width):
                        if j < capacity + nb:
                            expanded_idx_mapping[end - capacity - nb + j] = state
                            expanded_local_pos[end - capacity - nb + j] = j
                carry_a = carry_a + a[_SCAN - 1]
                carry_b = carry_b + b[_SCAN - 1]
                T.sync_threads()
            for chunk in T.serial(T.ceildiv(expanded_len, _SCAN)):
                tail_idx = chunk * _SCAN + tx
                if (tail_idx >= carry_a) & (tail_idx < expanded_len):
                    expanded_idx_mapping[tail_idx] = T.cast(0, idx_dtype)
                    expanded_local_pos[tail_idx] = 0
            for chunk in T.serial(T.ceildiv(starts_len, _SCAN)):
                index = chunk * _SCAN + tx
                if (index > num_reqs) & (index < starts_len):
                    query_start_loc[index] = num_tokens

    return adaptive_offsets


def adaptive_offsets(
    capacities: torch.Tensor,
    non_draft: torch.Tensor,
    cu_num_logits: torch.Tensor,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_logits: int,
    width: int,
    bonus: int,
    num_tokens: int,
    drafted: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``reallocate_drafts``' launch: ``cu_num_logits[: n + 1]`` and all of
    ``query_start_loc`` for the ``n`` requests of ``capacities``, which a step
    without drafts zeroes; returns the expanded state indices and positions of
    the ``num_logits`` logits rows (``expand_idx_mapping``'s)."""
    expanded = idx_mapping.new_empty(num_logits)
    local_pos = torch.empty(num_logits, dtype=torch.int32, device=idx_mapping.device)
    _kernel(adaptive_offsets_kernel, *adaptive_offsets_key(width, idx_mapping.dtype))(
        capacities,
        non_draft,
        cu_num_logits,
        query_start_loc,
        idx_mapping,
        expanded,
        local_pos,
        bonus,
        num_tokens,
        int(drafted),
    )
    return expanded, local_pos


def adaptive_offsets_key(width: int, idx_dtype: torch.dtype) -> tuple:
    return (width, _DTYPES[idx_dtype])


def adaptive_offsets_calls(width: int) -> list:
    return [_call(adaptive_offsets_kernel, *adaptive_offsets_key(width, torch.int64))]


# --- Step inputs --------------------------------------------------------------


_PREFILL_THREADS = 256
_PREFILL_PER_THREAD = 4
_PREFILL_CHUNK = _PREFILL_THREADS * _PREFILL_PER_THREAD  # Triton's BLOCK_SIZE


@tilelang.jit(pass_configs=_PASS)
def prepare_prefill_inputs_kernel(lookahead_block: int, idx_dtype: str):
    """A block a request: a prefilling request's chunk of prompt tokens into the
    input ids, and its next ``num_lookahead`` prefill tokens (0 past the prompt).
    The request's state is read before the prefill check and its query starts
    after it, as in Triton. The lookahead token is loaded with the first pass's
    tokens, and each pass's 1024 tokens before its stores, all predicated
    (``_LOAD_IF``, ``_STORE_IF``). Four-pass groups were 2x Triton on a 16K chunk
    but 0.3 us slower on decode's short chunks (runner round 6)."""
    ids_len = T.dynamic("ids_len")
    lookahead = T.dynamic("lookahead")
    lookahead_cols = T.dynamic("lookahead_cols")
    lookahead_stride = T.dynamic("lookahead_stride")
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    history_rows = T.dynamic("history_rows")
    history_cols = T.dynamic("history_cols")
    history_stride = T.dynamic("history_stride")
    prefill_rows = T.dynamic("prefill_rows")
    counts_len = T.dynamic("counts_len")

    @T.prim_func
    def prepare_prefill_inputs(
        input_ids: T.Tensor((ids_len,), T.int32),
        next_prefill_tokens: T.StridedTensor(
            (lookahead, lookahead_cols), (lookahead_stride, 1), T.int32
        ),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        all_token_ids: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        prefill_len: T.Tensor((prefill_rows,), T.int32),
        num_computed_tokens: T.Tensor((counts_len,), T.int32),
    ):
        with T.Kernel(num_reqs, threads=_PREFILL_THREADS) as b:
            T.import_source(_LOAD_IF + _STORE_IF)
            tx = T.get_thread_binding()
            req = T.cast(idx_mapping[b], T.int64)
            prefill = prefill_len[req]
            computed = num_computed_tokens[req]
            if computed < prefill:
                start = T.alloc_var(T.int32, init=query_start_loc[b])
                length = T.alloc_var(T.int32, init=query_start_loc[b + 1] - start)
                ahead = (tx < lookahead_block) & (tx < lookahead)
                position = computed + length + tx
                next_token = T.alloc_var(
                    T.int32,
                    init=T.call_extern(
                        "int32", "vllm_load_if_b32",
                        T.address_of(all_token_ids[req, position]), 0,
                        ahead & (position < prefill),
                    ),
                )  # fmt: skip
                tokens = T.alloc_local((_PREFILL_PER_THREAD,), T.int32)
                for it in T.serial(T.ceildiv(length, _PREFILL_CHUNK)):
                    for k in T.unroll(_PREFILL_PER_THREAD):
                        j = it * _PREFILL_CHUNK + k * _PREFILL_THREADS + tx
                        tokens[k] = T.call_extern(
                            "int32", "vllm_load_if_b32",
                            T.address_of(all_token_ids[req, computed + j]), 0,
                            j < length,
                        )  # fmt: skip
                    for k in T.unroll(_PREFILL_PER_THREAD):
                        j = it * _PREFILL_CHUNK + k * _PREFILL_THREADS + tx
                        T.call_extern(
                            "handle", "vllm_store_if_b32",
                            T.address_of(input_ids[start + j]), tokens[k], j < length,
                        )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b32",
                    T.address_of(next_prefill_tokens[tx, req]), next_token, ahead,
                )  # fmt: skip

    return prepare_prefill_inputs


@tilelang.jit(pass_configs=_PASS)
def prepare_pos_seq_lens_kernel(idx_dtype: str):
    """A block a request: its sequence length and its tokens' positions; the last
    block zeroes the sequence lengths past the batch (full CUDA graphs read them)."""
    positions_len = T.dynamic("positions_len")
    max_reqs = T.dynamic("max_reqs")
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    counts_len = T.dynamic("counts_len")

    @T.prim_func
    def prepare_pos_seq_lens(
        positions: T.Tensor((positions_len,), T.int64),
        seq_lens: T.Tensor((max_reqs,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        num_computed_tokens: T.Tensor((counts_len,), T.int32),
    ):
        with T.Kernel(num_reqs + 1, threads=_THREADS) as b:
            pdl.chain()
            tx = T.get_thread_binding()
            if b == num_reqs:
                for it in T.serial(T.ceildiv(max_reqs - num_reqs, _THREADS)):
                    i = num_reqs + it * _THREADS + tx
                    if i < max_reqs:
                        seq_lens[i] = 0
            else:
                computed = num_computed_tokens[idx_mapping[b]]
                start = query_start_loc[b]
                length = query_start_loc[b + 1] - start
                if tx == 0:
                    seq_lens[b] = computed + length
                for it in T.serial(T.ceildiv(length, _CHUNK)):
                    for k in T.unroll(_PER_THREAD):
                        j = it * _CHUNK + k * _THREADS + tx
                        if j < length:
                            positions[start + j] = T.cast(computed + j, T.int64)

    return prepare_pos_seq_lens


# The dead-row survival takes logf of the drafts' confidences under nvcc's default
# (non-flush-to-zero) flags: the same libdevice logf, instruction for instruction,
# as Triton's PTX for this kernel (sm_121a, Triton 3.5), subnormal inputs scaled
# by 2^23 before the reduction alike. Triton's polynomial FMAs carry .ftz, nvcc's
# do not; no operand or result of those FMAs is subnormal for any float32 input,
# so the bits agree. -ftz=true would flush subnormal confidences to zero (-inf
# where Triton gives a finite log).
@tilelang.jit(pass_configs=_PASS)
def combine_sampled_and_draft_tokens_kernel(
    drafts: int, num_new: int, dead_rows: bool, idx_dtype: str
):
    """A request's logits indices, and for a decoding request its last sampled
    token and its drafts into the input ids; ``drafts`` is the draft tokens' width
    (Triton's BLOCK_SIZE is the next power of two of ``drafts + num_new``). Every
    scalar the request needs is read up front, so the loads issue together; its
    drafts and confidences are predicated loads of the drafts it has (``_LOAD_IF``).
    With dead rows the drafts' survival is the
    running sum of log confidences in Triton's warp-scan order (Kogge-Stone,
    strides 1, 2, 4, ...), the cut counts the drafts whose survival is at least
    ``log_tau``, and rows of drafts past it become padding. A draft that would end
    the answer (``stops``) is cut with all that follow it: the row before it already
    says whether it comes out, and then nothing after it is read. Once such a token
    did come out, the step already under way for the request keeps no draft: its one
    row reads the experts of the end token, which the next turn's prompt holds.
    Without dead rows a thread takes a request; with them a block does (its first
    thread), which is how the scan's chain of logs and sums ran fastest."""
    block = _next_power_of_2(drafts + num_new)
    if dead_rows and block > 32:
        raise ValueError("dead rows scan at most one warp of drafts")
    ids_len = T.dynamic("ids_len")
    num_reqs = T.dynamic("num_reqs")
    sampled_len = T.dynamic("sampled_len")
    starts_len = T.dynamic("starts_len")
    seq_len = T.dynamic("seq_len")
    prefill_rows = T.dynamic("prefill_rows")
    draft_rows = T.dynamic("draft_rows")
    draft_stride = T.dynamic("draft_stride")
    cu_len = T.dynamic("cu_len")
    logits_len = T.dynamic("logits_len")
    conf_rows = T.dynamic("conf_rows")
    conf_cols = T.dynamic("conf_cols")
    conf_stride = T.dynamic("conf_stride")
    padding_len = T.dynamic("padding_len")
    cut_len = T.dynamic("cut_len")
    cap_len = T.dynamic("cap_len")
    stop_rows = T.dynamic("stop_rows")
    scan_strides = tuple(1 << i for i in range(max(block - 1, 0).bit_length()))

    @T.macro
    def request(
        b, input_ids, idx_mapping, last_sampled, query_start_loc, seq_lens, prefill_len,
        draft_tokens, cu_num_logits, logits_indices, confidence, is_padding, dead_cut,
        log_tau, stops, has_stops,
    ):  # fmt: skip
        req = T.alloc_var(T.int64, init=T.cast(idx_mapping[b], T.int64))
        first = T.alloc_var(T.int32, init=cu_num_logits[b])
        end = T.alloc_var(T.int32, init=cu_num_logits[b + 1])
        query_end = T.alloc_var(T.int32, init=query_start_loc[b + 1])
        seq = T.alloc_var(T.int32, init=seq_lens[b])
        prefill = T.alloc_var(T.int32, init=prefill_len[req])
        last = T.alloc_var(T.int64, init=last_sampled[req])
        num_logits = end - first
        num_drafts = num_logits - num_new
        # Only the drafts there are: a prefill chunk's request waits on none.
        tokens = T.alloc_local((drafts,), T.int64)
        for j in T.unroll(drafts):
            tokens[j] = T.call_extern(
                "int64", "vllm_load_if_b64", T.address_of(draft_tokens[req, j]),
                T.int64(0), j < num_drafts,
            )  # fmt: skip
        if dead_rows:
            confs = T.alloc_local((drafts,), T.float32)
            for j in T.unroll(drafts):
                confs[j] = T.call_extern(
                    "float32", "vllm_load_if_f32", T.address_of(confidence[req, j]),
                    T.float32(1.0), j < num_drafts,
                )  # fmt: skip
        # Every store predicated, as Triton's masked ones: no branch to wait behind.
        for j in T.unroll(block):
            T.call_extern(
                "handle", "vllm_store_if_b64", T.address_of(logits_indices[first + j]),
                T.cast(query_end - num_logits + j, T.int64), j < num_logits,
            )  # fmt: skip
        decoding = seq > prefill
        if num_new > 0:
            # Keep prompt-tail slots; only generated-token slots take it.
            T.call_extern(
                "handle", "vllm_store_if_b32",
                T.address_of(input_ids[query_end - num_logits]), T.cast(last, T.int32),
                decoding & (seq - num_logits >= prefill),
            )  # fmt: skip
        for j in T.unroll(drafts):
            T.call_extern(
                "handle", "vllm_store_if_b32",
                T.address_of(input_ids[query_end - num_drafts + j]),
                T.cast(tokens[j], T.int32), decoding & (j < num_drafts),
            )  # fmt: skip
        if dead_rows:
            # Requests without drafts are never clamped.
            cut = T.alloc_var(T.int32, init=block + 1)
            stop_at = T.alloc_var(T.int32, init=num_drafts)
            if has_stops != 0 and decoding:
                for s in T.unroll(STOP_COLUMNS):
                    stop = T.alloc_var(T.int64, init=T.cast(stops[req, s], T.int64))
                    if stop >= 0:
                        for j in T.unroll(drafts):
                            if j < stop_at and tokens[j] == stop:
                                stop_at = j
                        if stop == last:
                            stop_at = 0
            if seq > prefill and num_drafts > 0:
                survival = T.alloc_local((block,), T.float32)
                for j in tuple(range(block)):
                    if j < drafts:
                        survival[j] = T.log(
                            T.if_then_else(j < num_drafts, confs[j], T.float32(1.0))
                        )
                    else:
                        survival[j] = T.log(T.float32(1.0))
                for stride in scan_strides:
                    # Descending, so each lane adds its neighbour's sum of the
                    # previous stage, as the warp's shuffles do.
                    for j in tuple(range(block - 1, stride - 1, -1)):
                        survival[j] = survival[j - stride] + survival[j]
                cut = 0
                for j in tuple(range(block)):
                    if survival[j] >= log_tau and j < num_drafts:
                        cut = cut + 1
                cut = T.min(cut, stop_at)
                for j in T.unroll(block):
                    if j < num_drafts and j >= cut:
                        is_padding[query_end - num_drafts + j] = T.uint8(1)
            dead_cut[b] = cut

    if not dead_rows:

        @T.prim_func
        def combine_sampled_and_draft_tokens(
            input_ids: T.Tensor((ids_len,), T.int32),
            idx_mapping: T.Tensor((num_reqs,), idx_dtype),
            last_sampled: T.Tensor((sampled_len,), T.int64),
            query_start_loc: T.Tensor((starts_len,), T.int32),
            seq_lens: T.Tensor((seq_len,), T.int32),
            prefill_len: T.Tensor((prefill_rows,), T.int32),
            draft_tokens: T.StridedTensor(
                (draft_rows, drafts), (draft_stride, 1), T.int64
            ),
            cu_num_logits: T.Tensor((cu_len,), T.int32),
            logits_indices: T.Tensor((logits_len,), T.int64),
        ):
            with T.Kernel(T.ceildiv(num_reqs, _REQUESTS), threads=_REQUESTS) as bx:
                T.import_source(_LOAD_IF + _STORE_IF)
                pdl.chain()
                b = bx * _REQUESTS + T.get_thread_binding()
                if b < num_reqs:
                    request(
                        b, input_ids, idx_mapping, last_sampled, query_start_loc,
                        seq_lens, prefill_len, draft_tokens, cu_num_logits,
                        logits_indices, None, None, None, None, None, None,
                    )  # fmt: skip

        return combine_sampled_and_draft_tokens

    @T.prim_func
    def combine_sampled_and_draft_tokens(
        input_ids: T.Tensor((ids_len,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        last_sampled: T.Tensor((sampled_len,), T.int64),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        seq_lens: T.Tensor((seq_len,), T.int32),
        prefill_len: T.Tensor((prefill_rows,), T.int32),
        draft_tokens: T.StridedTensor((draft_rows, drafts), (draft_stride, 1), T.int64),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        logits_indices: T.Tensor((logits_len,), T.int64),
        confidence: T.StridedTensor(
            (conf_rows, conf_cols), (conf_stride, 1), T.float32
        ),
        is_padding: T.Tensor((padding_len,), T.uint8),
        dead_cut: T.Tensor((cut_len,), T.int32),
        capacities: T.Tensor((cap_len,), T.int32),
        stops: T.Tensor((stop_rows, STOP_COLUMNS), T.int32),
        log_tau: T.float32,
        padded_rows: T.int32,
        clamp_capacities: T.int32,
        has_stops: T.int32,
    ):
        with T.Kernel(num_reqs, threads=32) as b:
            T.import_source(_LOAD_IF + _STORE_IF)
            pdl.chain()
            tx = T.get_thread_binding()
            if padded_rows > 0:
                if b == 0:
                    q0 = query_start_loc[0]
                    for t in T.serial(tx, q0, 32):
                        is_padding[t] = T.uint8(0)
                q_start = query_start_loc[b]
                q_end = query_start_loc[b + 1]
                for t in T.serial(q_start + tx, q_end, 32):
                    is_padding[t] = T.uint8(0)
                if b + 1 == num_reqs:
                    for t in T.serial(q_end + tx, padded_rows, 32):
                        is_padding[t] = T.uint8(1)
                T.sync_threads()
            if tx == 0:
                request(
                    b, input_ids, idx_mapping, last_sampled, query_start_loc, seq_lens,
                    prefill_len, draft_tokens, cu_num_logits, logits_indices,
                    confidence, is_padding, dead_cut, log_tau, stops, has_stops,
                )  # fmt: skip
                if clamp_capacities != 0:
                    capacities[b] = T.min(capacities[b], dead_cut[b])

    return combine_sampled_and_draft_tokens


# Triton stores under a mask with predicated instructions. A guarded store written as
# a branch lets ptxas sink the loads that feed it below the branch, behind the loads
# the guard waits for: two round trips to memory where Triton has one. Kernels whose
# loads must issue together store through these helpers instead of branching.
_STORE_IF = r"""
__device__ __forceinline__ void vllm_store_if_b64(void* p, long long v, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q st.global.b64 [%0], %1;\n}"
               :: "l"(p), "l"(v), "r"((int)ok) : "memory");
}
__device__ __forceinline__ void vllm_store_if_b32(void* p, int v, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q st.global.b32 [%0], %1;\n}"
               :: "l"(p), "r"(v), "r"((int)ok) : "memory");
}
__device__ __forceinline__ void vllm_store_if_f32(void* p, float v, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q st.global.f32 [%0], %1;\n}"
               :: "l"(p), "f"(v), "r"((int)ok) : "memory");
}
"""

# Triton's masked loads, likewise: a lane whose mask is off keeps ``other`` and never
# waits on memory.
_LOAD_IF = r"""
__device__ __forceinline__ long long vllm_load_if_b64(const void* p, long long other,
                                                      bool ok) {
  long long v = other;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q ld.global.b64 %0, [%1];\n}"
               : "+l"(v) : "l"(p), "r"((int)ok));
  return v;
}
__device__ __forceinline__ int vllm_load_if_b32(const void* p, int other, bool ok) {
  int v = other;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q ld.global.b32 %0, [%1];\n}"
               : "+r"(v) : "l"(p), "r"((int)ok));
  return v;
}
__device__ __forceinline__ float vllm_load_if_f32(const void* p, float other, bool ok) {
  float v = other;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n"
               " @q ld.global.f32 %0, [%1];\n}"
               : "+f"(v) : "l"(p), "r"((int)ok));
  return v;
}
"""

_STORE_BITS = {"int32": 32, "int64": 64}


@tilelang.jit(pass_configs=_PASS)
def expand_idx_mapping_kernel(block: int, idx_dtype: str):
    """A thread an expanded entry: request ``r``'s ``j``-th logit (``j <
    min(num_logits, block)``) takes the request's state index and ``j``. In
    Triton's form: the request's starts and state index are read together, as
    ordinary loads (the inputs are not ``__restrict__``, which would route them
    through the read-only cache path), and the two guarded stores are predicated
    (``_STORE_IF``)."""
    num_reqs = T.dynamic("num_reqs")
    expanded_len = T.dynamic("expanded_len")
    local_len = T.dynamic("local_len")
    cu_len = T.dynamic("cu_len")
    store_state = f"vllm_store_if_b{_STORE_BITS[idx_dtype]}"

    @T.prim_func
    def expand_idx_mapping(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        expanded_idx_mapping: T.Tensor((expanded_len,), idx_dtype),
        expanded_local_pos: T.Tensor((local_len,), T.int32),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
    ):
        with T.Kernel(T.ceildiv(num_reqs * block, 32), threads=32) as bx:
            T.annotate_restrict_buffers(idx_mapping, cu_num_logits)
            T.import_source(_STORE_IF)
            pdl.chain()
            element = bx * 32 + T.get_thread_binding()
            r = element // block
            j = element % block
            if r < num_reqs:
                start = T.alloc_var(T.int32, init=cu_num_logits[r])
                end = T.alloc_var(T.int32, init=cu_num_logits[r + 1])
                state = T.alloc_var(idx_dtype, init=idx_mapping[r])
                ok = j < end - start
                T.call_extern(
                    "handle",
                    store_state,
                    T.address_of(expanded_idx_mapping[start + j]),
                    state,
                    ok,
                )
                T.call_extern(
                    "handle",
                    "vllm_store_if_b32",
                    T.address_of(expanded_local_pos[start + j]),
                    j,
                    ok,
                )

    return expand_idx_mapping


@tilelang.jit(pass_configs=_PASS)
def post_update_kernel(
    width: int,
    bin_counts: bool,
    has_query: bool,
    boundary: bool,
    idx_dtype: str,
    last_dtype: str,
):
    """A thread a request: commit its ``num_sampled`` tokens (``width`` is the
    sampled tokens' column count): the last one, the token history and its length,
    the output-token counts, and the computed-token count less the rejected rows.
    The counts are read for every distinct token before any is written, then each
    gets its multiplicity: Triton's increments one at a time, without their chain of
    dependent loads. With ``boundary`` (request-boundary checkpoints), the commit
    first stops at a request's first stop token or length bound and records the
    checkpoint captures (``boundary_checkpoint.prepare_boundary_capture``)."""
    num_reqs = T.dynamic("num_reqs")
    computed_len = T.dynamic("computed_len")
    last_len = T.dynamic("last_len")
    bin_rows = T.dynamic("bin_rows")
    bin_cols = T.dynamic("bin_cols")
    bin_stride = T.dynamic("bin_stride")
    sampled_rows = T.dynamic("sampled_rows")
    sampled_stride = T.dynamic("sampled_stride")
    num_sampled_len = T.dynamic("num_sampled_len")
    num_rejected_len = T.dynamic("num_rejected_len")
    starts_len = T.dynamic("starts_len")
    history_rows = T.dynamic("history_rows")
    history_cols = T.dynamic("history_cols")
    history_stride = T.dynamic("history_stride")
    total_len_len = T.dynamic("total_len_len")
    slots = NUM_BOUNDARY_CHECKPOINT_SLOTS

    @T.macro
    def commit(
        r, req, count, rejected, computed, total, query_len, num_computed_tokens,
        last_sampled, output_bin_counts, sampled_tokens, all_token_ids, total_len,
    ):  # fmt: skip
        tokens = T.alloc_local((width,), T.int64)
        for i in tuple(range(width)):
            tokens[i] = T.if_then_else(i < count, sampled_tokens[r, i], T.int64(0))
        if count > 0:
            last_sampled[req] = T.cast(sampled_tokens[r, count - 1], last_dtype)
            total_len[req] = total + count
        for i in tuple(range(width)):
            if i < count:
                all_token_ids[req, total + i] = T.cast(tokens[i], T.int32)
        if bin_counts:
            # Each distinct token's occurrences, at the first column that holds it, and 0
            # in every other column. One comparison a statement: a condition over all
            # the columns took two minutes to compile at 31.
            times = T.alloc_local((width,), T.int32)
            for i in tuple(range(width)):
                times[i] = T.cast(i < count, T.int32)
            for i in tuple(range(width)):
                for j in tuple(range(i + 1, width)):
                    same = T.cast(tokens[j] == tokens[i] and j < count, T.int32)
                    times[i] = times[i] + T.min(times[i], 1) * same
                    times[j] = times[j] * (1 - same)
            counts = T.alloc_local((width,), T.int32)
            for i in tuple(range(width)):
                counts[i] = T.if_then_else(
                    times[i] > 0, output_bin_counts[req, tokens[i]], 0
                )
            for i in tuple(range(width)):
                if times[i] > 0:
                    output_bin_counts[req, tokens[i]] = counts[i] + times[i]
        delta = query_len - rejected
        if delta != 0:
            num_computed_tokens[req] = computed + delta

    if not boundary:

        @T.prim_func
        def post_update(
            idx_mapping: T.Tensor((num_reqs,), idx_dtype),
            num_computed_tokens: T.Tensor((computed_len,), T.int32),
            last_sampled: T.Tensor((last_len,), last_dtype),
            output_bin_counts: T.StridedTensor(
                (bin_rows, bin_cols), (bin_stride, 1), T.int32
            ),
            sampled_tokens: T.StridedTensor(
                (sampled_rows, width), (sampled_stride, 1), T.int64
            ),
            num_sampled: T.Tensor((num_sampled_len,), T.int32),
            num_rejected: T.Tensor((num_rejected_len,), T.int32),
            query_start_loc: T.Tensor((starts_len,), T.int32),
            all_token_ids: T.StridedTensor(
                (history_rows, history_cols), (history_stride, 1), T.int32
            ),
            total_len: T.Tensor((total_len_len,), T.int32),
        ):
            with T.Kernel(T.ceildiv(num_reqs, _REQUESTS), threads=_REQUESTS) as bx:
                pdl.chain()
                r = bx * _REQUESTS + T.get_thread_binding()
                if r < num_reqs:
                    req = T.cast(idx_mapping[r], T.int64)
                    # Rows with negative indices are filtered.
                    if req >= 0:
                        count = num_sampled[r]
                        rejected = num_rejected[r]
                        computed = num_computed_tokens[req]
                        total = total_len[req]
                        if has_query:
                            query_len = query_start_loc[r + 1] - query_start_loc[r]
                        else:
                            query_len = 0
                        commit(
                            r, req, count, rejected, computed, total, query_len,
                            num_computed_tokens, last_sampled, output_bin_counts,
                            sampled_tokens, all_token_ids, total_len,
                        )  # fmt: skip

        return post_update

    metadata_rows = T.dynamic("metadata_rows")
    metadata_cols = T.dynamic("metadata_cols")
    metadata_stride = T.dynamic("metadata_stride")
    stop_rows = T.dynamic("stop_rows")
    stop_cols = T.dynamic("stop_cols")
    stop_stride = T.dynamic("stop_stride")
    seen_rows = T.dynamic("seen_rows")
    seen_stride = T.dynamic("seen_stride")
    capture_rows_len = T.dynamic("capture_rows_len")
    capture_stride = T.dynamic("capture_stride")

    @T.prim_func
    def post_update(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        num_computed_tokens: T.Tensor((computed_len,), T.int32),
        last_sampled: T.Tensor((last_len,), last_dtype),
        output_bin_counts: T.StridedTensor(
            (bin_rows, bin_cols), (bin_stride, 1), T.int32
        ),
        sampled_tokens: T.StridedTensor(
            (sampled_rows, width), (sampled_stride, 1), T.int64
        ),
        num_sampled: T.Tensor((num_sampled_len,), T.int32),
        num_rejected: T.Tensor((num_rejected_len,), T.int32),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        all_token_ids: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        total_len: T.Tensor((total_len_len,), T.int32),
        metadata: T.StridedTensor(
            (metadata_rows, metadata_cols), (metadata_stride, 1), T.int32
        ),
        stop_tokens: T.StridedTensor((stop_rows, stop_cols), (stop_stride, 1), T.int32),
        seen: T.StridedTensor((seen_rows, slots), (seen_stride, 1), T.int32),
        capture_tokens: T.StridedTensor(
            (capture_rows_len, slots), (capture_stride, 1), T.int32
        ),
        capture_bias: T.StridedTensor(
            (capture_rows_len, slots), (capture_stride, 1), T.int32
        ),
        capture_rows: T.StridedTensor(
            (capture_rows_len, slots), (capture_stride, 1), T.int32
        ),
    ):
        with T.Kernel(T.ceildiv(num_reqs, _REQUESTS), threads=_REQUESTS) as bx:
            pdl.chain()
            r = bx * _REQUESTS + T.get_thread_binding()
            if r < num_reqs:
                req = T.cast(idx_mapping[r], T.int64)
                if req < 0:
                    for kind in tuple(range(slots)):
                        capture_tokens[r, kind] = 0
                else:
                    computed = num_computed_tokens[req]
                    total = total_len[req]
                    if has_query:
                        query_start = query_start_loc[r]
                        query_len = query_start_loc[r + 1] - query_start
                    else:
                        query_start = 0
                        query_len = 0
                    count = T.alloc_var(T.int32, init=num_sampled[r])
                    rejected = T.alloc_var(T.int32, init=num_rejected[r])
                    prompt = T.alloc_var(T.int32, init=0)
                    response = T.alloc_var(T.int32, init=0)
                    instruction = T.alloc_var(T.int32, init=0)
                    tail = T.alloc_var(T.int32, init=0)
                    if metadata[req, 0] != 0:
                        prompt_len = metadata[req, 1]
                        instruction_len = metadata[req, 2]
                        min_len = metadata[req, 3]
                        max_len = metadata[req, 4]
                        num_stops = T.min(metadata[req, 5], MAX_BOUNDARY_STOP_TOKENS)
                        tail_len = metadata[req, 6]
                        stopped = T.alloc_var(T.int32, init=0)
                        valid = T.alloc_var(T.int32, init=count)
                        for i in T.serial(count):
                            token = sampled_tokens[r, i]
                            length = total + i + 1
                            hit = T.alloc_var(T.int32, init=0)
                            for s in T.serial(num_stops):
                                if T.cast(stop_tokens[req, s], T.int64) == token:
                                    hit = 1
                            if (
                                stopped == 0
                                and length >= min_len
                                and (hit != 0 or length >= max_len)
                            ):
                                valid = i + 1
                                stopped = 1
                        rejected = rejected + count - valid
                        count = valid
                        after = computed + query_len - rejected
                        if (
                            computed < prompt_len
                            and after == prompt_len
                            and seen[req, PROMPT_CHECKPOINT_SLOT] == 0
                        ):
                            prompt = prompt_len
                            seen[req, PROMPT_CHECKPOINT_SLOT] = 1
                        if (
                            instruction_len > 0
                            and computed < instruction_len
                            and after == instruction_len
                            and seen[req, INSTRUCTION_CHECKPOINT_SLOT] == 0
                        ):
                            instruction = instruction_len
                            seen[req, INSTRUCTION_CHECKPOINT_SLOT] = 1
                        if (
                            tail_len > 0
                            and computed < tail_len
                            and after == tail_len
                            and seen[req, PREFILL_TAIL_CHECKPOINT_SLOT] == 0
                        ):
                            tail = tail_len
                            seen[req, PREFILL_TAIL_CHECKPOINT_SLOT] = 1
                        if stopped != 0 and seen[req, RESPONSE_CHECKPOINT_SLOT] == 0:
                            response = after
                            seen[req, RESPONSE_CHECKPOINT_SLOT] = 1
                    capture_tokens[r, PROMPT_CHECKPOINT_SLOT] = prompt
                    capture_tokens[r, RESPONSE_CHECKPOINT_SLOT] = response
                    capture_tokens[r, INSTRUCTION_CHECKPOINT_SLOT] = instruction
                    capture_tokens[r, PREFILL_TAIL_CHECKPOINT_SLOT] = tail
                    capture_bias[r, PROMPT_CHECKPOINT_SLOT] = 0
                    capture_bias[r, RESPONSE_CHECKPOINT_SLOT] = T.max(count - 1, 0)
                    capture_bias[r, INSTRUCTION_CHECKPOINT_SLOT] = 0
                    capture_bias[r, PREFILL_TAIL_CHECKPOINT_SLOT] = 0
                    capture_rows[r, PREFILL_TAIL_CHECKPOINT_SLOT] = (
                        query_start + tail - computed - 1
                    )
                    capture_rows[r, PROMPT_CHECKPOINT_SLOT] = (
                        query_start + prompt - computed - 1
                    )
                    capture_rows[r, RESPONSE_CHECKPOINT_SLOT] = (
                        query_start + response - computed - 1
                    )
                    capture_rows[r, INSTRUCTION_CHECKPOINT_SLOT] = (
                        query_start + instruction - computed - 1
                    )
                    num_sampled[r] = count
                    num_rejected[r] = rejected
                    commit(
                        r, req, count, rejected, computed, total, query_len,
                        num_computed_tokens, last_sampled, output_bin_counts,
                        sampled_tokens, all_token_ids, total_len,
                    )  # fmt: skip

    return post_update


def prepare_prefill_inputs_key(num_lookahead: int, idx_dtype: str) -> tuple:
    block = _next_power_of_2(num_lookahead)
    if block > _PREFILL_THREADS:
        raise ValueError(f"at most {_PREFILL_THREADS} prefill lookahead tokens")
    return (block, idx_dtype)


def prepare_pos_seq_lens_key(idx_dtype: str) -> tuple:
    return (idx_dtype,)


def combine_key(
    num_speculative_steps: int,
    num_new_sampled_tokens: int,
    dead_rows: bool,
    idx_dtype: str,
) -> tuple:
    # The kernel's Triton BLOCK_SIZE covers the last sampled token and every draft.
    return (num_speculative_steps, num_new_sampled_tokens, dead_rows, idx_dtype)


def expand_idx_mapping_key(max_expand_len: int, idx_dtype: str) -> tuple:
    return (_next_power_of_2(max_expand_len), idx_dtype)


def post_update_key(
    width: int,
    bin_counts: bool,
    has_query: bool,
    boundary: bool,
    idx_dtype: str,
    last_dtype: str = "int64",
) -> tuple:
    return (width, bin_counts, has_query, boundary, idx_dtype, last_dtype)


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    if idx_mapping.shape[0] == 0:
        return
    key = prepare_prefill_inputs_key(
        next_prefill_tokens.shape[0], _DTYPES[idx_mapping.dtype]
    )
    _kernel(prepare_prefill_inputs_kernel, *key)(
        input_ids,
        next_prefill_tokens,
        idx_mapping,
        _as(query_start_loc, torch.int32),
        _as(all_token_ids, torch.int32),
        _as(prefill_len, torch.int32),
        _as(num_computed_tokens, torch.int32),
    )


def prepare_pos_seq_lens(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    key = prepare_pos_seq_lens_key(_DTYPES[idx_mapping.dtype])
    _kernel(prepare_pos_seq_lens_kernel, *key)(
        pos,
        seq_lens,
        idx_mapping,
        _as(query_start_loc, torch.int32),
        _as(num_computed_tokens, torch.int32),
    )


_NO_STOPS: dict[torch.device, torch.Tensor] = {}


def _no_stops(device: torch.device) -> torch.Tensor:
    """What the kernel is given, and does not read, when no request has stop tokens."""
    if device not in _NO_STOPS:
        _NO_STOPS[device] = torch.zeros(
            (1, STOP_COLUMNS), dtype=torch.int32, device=device
        )
    return _NO_STOPS[device]


def combine_sampled_and_draft_tokens(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    logits_indices: torch.Tensor,
    num_new_sampled_tokens: int,
    dead_rows: Any = None,
) -> None:
    """``dead_rows``: ``input_batch.DeadRows`` or None."""
    if idx_mapping.shape[0] == 0:
        return
    key = combine_key(
        draft_tokens.shape[-1], num_new_sampled_tokens, dead_rows is not None,
        _DTYPES[idx_mapping.dtype],
    )  # fmt: skip
    args = [
        input_ids,
        idx_mapping,
        _as(last_sampled_tokens, torch.int64).view(-1),
        _as(query_start_loc, torch.int32),
        _as(seq_lens, torch.int32),
        _as(prefill_len, torch.int32),
        _as(draft_tokens, torch.int64),
        _as(cu_num_logits, torch.int32),
        logits_indices,
    ]
    if dead_rows is not None:
        cap_buf = getattr(dead_rows, "capacities", None)
        stops = getattr(dead_rows, "stops", None)
        args += [
            _as(dead_rows.confidence, torch.float32),
            dead_rows.is_padding.view(torch.uint8),
            dead_rows.cut,
            cap_buf if cap_buf is not None else dead_rows.cut,
            stops if stops is not None else _no_stops(input_ids.device),
            dead_rows.log_tau,
            int(getattr(dead_rows, "padded_rows", 0)),
            1 if cap_buf is not None else 0,
            0 if stops is None else 1,
        ]
    _kernel(combine_sampled_and_draft_tokens_kernel, *key)(*args)


def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> None:
    if idx_mapping.shape[0] == 0:
        return
    key = expand_idx_mapping_key(max_expand_len, _DTYPES[idx_mapping.dtype])
    _kernel(expand_idx_mapping_kernel, *key)(
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        _as(cu_num_logits, torch.int32),
    )


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    boundary_state: Any = None,
    boundary_capture: torch.Tensor | None = None,
) -> None:
    """``input_batch.post_update``'s launch. Absent optional inputs are replaced by
    a tensor of the same kind that the kernel never reads."""
    if idx_mapping.shape[0] == 0:
        return
    if sampled_tokens.dim() == 1:
        sampled_tokens = sampled_tokens.view(-1, 1)
    sampled_tokens = _as(sampled_tokens, torch.int64)
    boundary = boundary_capture is not None
    key = post_update_key(
        sampled_tokens.shape[1], output_bin_counts is not None,
        query_start_loc is not None, boundary, _DTYPES[idx_mapping.dtype],
        _DTYPES[last_sampled_tokens.dtype],
    )  # fmt: skip
    args = [
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens.view(-1),
        output_bin_counts if output_bin_counts is not None else num_sampled.view(-1, 1),
        sampled_tokens,
        num_sampled,
        num_rejected,
        _as(query_start_loc, torch.int32)
        if query_start_loc is not None
        else num_sampled,
        all_token_ids,
        total_len,
    ]
    if boundary:
        assert boundary_state is not None and boundary_capture is not None
        args += [
            boundary_state.metadata,
            boundary_state.stop_tokens,
            boundary_state.seen,
            boundary_capture[0],
            boundary_capture[1],
            boundary_capture[2],
        ]
    _kernel(post_update_kernel, *key)(*args)


@tilelang.jit(pass_configs=_PASS)
def post_update_num_computed_tokens_kernel(idx_dtype: str):
    """``input_batch._post_update_num_computed_tokens_kernel``: for each request in
    the batch, adds its step query length ``query_start_loc[r + 1] -
    query_start_loc[r]`` to ``num_computed_tokens[idx_mapping[r]]``. A block of
    ``_REQUESTS`` threads, one request a thread."""
    num_reqs = T.dynamic("num_reqs")
    counts_len = T.dynamic("counts_len")
    starts_len = T.dynamic("starts_len")

    @T.prim_func
    def post_update_num_computed_tokens(
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        num_computed_tokens: T.Tensor((counts_len,), T.int32),
        query_start_loc: T.Tensor((starts_len,), T.int32),
    ):
        with T.Kernel(T.ceildiv(num_reqs, _REQUESTS), threads=_REQUESTS) as b:
            pdl.chain()
            r = b * _REQUESTS + T.get_thread_binding()
            if r < num_reqs:
                req = T.cast(idx_mapping[r], T.int64)
                query_len = query_start_loc[r + 1] - query_start_loc[r]
                num_computed_tokens[req] = num_computed_tokens[req] + query_len

    return post_update_num_computed_tokens


def post_update_num_computed_tokens_key(idx_dtype: str) -> tuple:
    return (idx_dtype,)


def post_update_num_computed_tokens(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """``input_batch.post_update_num_computed_tokens``'s launch."""
    if idx_mapping.shape[0] == 0:
        return
    key = post_update_num_computed_tokens_key(_DTYPES[idx_mapping.dtype])
    _kernel(post_update_num_computed_tokens_kernel, *key)(
        idx_mapping,
        num_computed_tokens,
        _as(query_start_loc, torch.int32),
    )


def post_update_num_computed_tokens_calls(
    idx_dtype: str = "int64",
) -> list:
    return [
        _call(
            post_update_num_computed_tokens_kernel,
            *post_update_num_computed_tokens_key(idx_dtype),
        )
    ]


# --- DFlash drafting ----------------------------------------------------------

_DFLASH_THREADS = 256  # Triton's BLOCK_SIZE: a thread a context or query row
# Blocks a step (in the last request's row) that pad the query slots past the batch.
_DFLASH_PAD_BLOCKS = 8


@tilelang.jit(pass_configs=_PASS)
def prepare_dflash_inputs_kernel(
    sample_from_anchor: bool,
    cp_size: int,
    cp_interleave: int,
    idx_dtype: str,
    multi_group: bool = False,
):
    """``num_blocks`` blocks of 256 rows a request: the accepted context's
    positions and slots (rejected rows PAD), the 1 + N query rows' ids, positions
    and slots, and their sampling rows; the first block of each request its query
    start, sequence length and sampling state, and the first block of the last
    request pads every per-request buffer to the captured sizes. With
    ``multi_group=True``, writes all draft KV-cache groups' context and query slot
    mappings in one launch."""
    ids_len = T.dynamic("ids_len")
    query_positions_len = T.dynamic("query_positions_len")
    query_starts_len = T.dynamic("query_starts_len")
    seq_lens_len = T.dynamic("seq_lens_len")
    context_positions_len = T.dynamic("context_positions_len")
    context_slots_len = T.dynamic("context_slots_len")
    sample_indices_len = T.dynamic("sample_indices_len")
    sample_pos_len = T.dynamic("sample_pos_len")
    sample_map_len = T.dynamic("sample_map_len")
    temperature_out_len = T.dynamic("temperature_out_len")
    seeds_out_len = T.dynamic("seeds_out_len")
    target_positions_len = T.dynamic("target_positions_len")
    target_starts_len = T.dynamic("target_starts_len")
    idx_len = T.dynamic("idx_len")
    last_len = T.dynamic("last_len")
    next_len = T.dynamic("next_len")
    num_sampled_len = T.dynamic("num_sampled_len")
    num_rejected_len = T.dynamic("num_rejected_len")
    temperature_len = T.dynamic("temperature_len")
    seeds_len = T.dynamic("seeds_len")
    sample_offset = 0 if sample_from_anchor else 1

    if multi_group:
        groups = T.dynamic("groups")
        context_slots_stride = T.dynamic("context_slots_stride")

        @T.prim_func
        def prepare_dflash_inputs(
            out_input_ids: T.Tensor((ids_len,), T.int32),
            out_query_positions: T.Tensor((query_positions_len,), T.int64),
            out_query_start_loc: T.Tensor((query_starts_len,), T.int32),
            out_seq_lens: T.Tensor((seq_lens_len,), T.int32),
            out_query_slot_ptrs: T.Tensor((groups,), T.ptr),
            out_context_positions: T.Tensor((context_positions_len,), T.int64),
            out_context_slot_mappings: T.StridedTensor(
                (groups, context_slots_len), (context_slots_stride, 1), T.int64
            ),
            out_sample_indices: T.Tensor((sample_indices_len,), T.int64),
            out_sample_pos: T.Tensor((sample_pos_len,), T.int64),
            out_sample_idx_mapping: T.Tensor((sample_map_len,), T.int32),
            out_temperature: T.Tensor((temperature_out_len,), T.float32),
            out_seeds: T.Tensor((seeds_out_len,), T.int64),
            target_positions: T.Tensor((target_positions_len,), T.int64),
            target_query_start_loc: T.Tensor((target_starts_len,), T.int32),
            idx_mapping: T.Tensor((idx_len,), idx_dtype),
            last_sampled: T.Tensor((last_len,), T.int64),
            next_prefill_tokens: T.Tensor((next_len,), T.int32),
            num_sampled: T.Tensor((num_sampled_len,), T.int32),
            num_rejected: T.Tensor((num_rejected_len,), T.int32),
            temperature: T.Tensor((temperature_len,), T.float32),
            seeds: T.Tensor((seeds_len,), T.int64),
            table_ptrs: T.Tensor((groups,), T.ptr),
            table_strides: T.Tensor((groups,), T.int64),
            block_sizes: T.Tensor((groups,), T.int32),
            parallel_drafting_token_id: T.int32,
            num_query_per_req: T.int32,
            num_speculative_steps: T.int32,
            max_num_reqs: T.int32,
            max_num_tokens: T.int32,
            max_model_len: T.int32,
            cp_rank: T.int32,
            num_reqs: T.int32,
            num_blocks: T.int32,
        ):
            with T.Kernel(
                num_blocks + _DFLASH_PAD_BLOCKS, num_reqs, threads=_DFLASH_THREADS
            ) as (bk, r):
                T.import_source(_STORE_IF)
                pdl.chain()
                tx = T.get_thread_binding()
                if bk >= num_blocks:
                    if r == num_reqs - 1:
                        query_end = num_reqs * num_query_per_req
                        chunk = T.ceildiv(max_num_tokens - query_end, _DFLASH_PAD_BLOCKS)
                        first = query_end + (bk - num_blocks) * chunk
                        for g in T.serial(groups):
                            out_query_slot = T.make_tensor(
                                out_query_slot_ptrs[g], (_SPAN,), T.int64
                            )
                            for it in T.serial(T.ceildiv(chunk, _DFLASH_THREADS)):
                                i = first + it * _DFLASH_THREADS + tx
                                if (i < first + chunk) and (i < max_num_tokens):
                                    out_query_slot[i] = T.int64(_PAD)
                else:
                    req = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
                    context_start = T.alloc_var(T.int32, init=target_query_start_loc[r])
                    context_end = T.alloc_var(
                        T.int32, init=target_query_start_loc[r + 1]
                    )
                    rejected = T.alloc_var(T.int32, init=num_rejected[r])
                    sampled = T.alloc_var(T.int32, init=num_sampled[r])
                    j = bk * _DFLASH_THREADS + tx
                    rows = context_end - context_start
                    valid_end = context_end - rejected
                    num_valid = valid_end - context_start
                    anchor = T.alloc_var(
                        T.int64,
                        init=target_positions[T.max(valid_end - 1, context_start)],
                    )
                    first = T.alloc_var(T.int64, init=target_positions[context_start])
                    row_position = T.alloc_var(
                        T.int64,
                        init=target_positions[
                            context_start + T.min(j, T.max(rows - 1, 0))
                        ],
                    )
                    last_token = T.alloc_var(T.int64, init=last_sampled[req])
                    next_token = T.alloc_var(T.int32, init=next_prefill_tokens[req])
                    temp = T.alloc_var(T.float32, init=temperature[req])
                    seed = T.alloc_var(T.int64, init=seeds[req])
                    last_valid = T.if_then_else(num_valid > 0, anchor, first - 1)
                    in_context = j < rows
                    live = j < num_valid
                    position = T.if_then_else(live, row_position, T.int64(0))
                    offset = j - num_valid
                    is_query = (j >= num_valid) & (j < num_valid + num_query_per_req)
                    query_position = last_valid + 1 + offset
                    query = r * num_query_per_req + offset
                    input_id = T.if_then_else(
                        offset == 0,
                        T.if_then_else(
                            sampled > 0, T.cast(last_token, T.int32), next_token
                        ),
                        parallel_drafting_token_id,
                    )
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b64",
                        T.address_of(out_context_positions[context_start + j]),
                        position,
                        in_context,
                    )
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b32",
                        T.address_of(out_input_ids[query]),
                        input_id,
                        is_query,
                    )
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b64",
                        T.address_of(out_query_positions[query]),
                        T.min(query_position, T.cast(max_model_len - 1, T.int64)),
                        is_query,
                    )
                    for g in T.serial(groups):
                        g_block_size = block_sizes[g]
                        g_span = g_block_size * cp_size
                        g_stride = table_strides[g]
                        g_last_col = g_stride - 1
                        g_table = T.make_tensor(table_ptrs[g], (_SPAN,), T.int32)
                        g_out_query_slot = T.make_tensor(
                            out_query_slot_ptrs[g], (_SPAN,), T.int64
                        )
                        g_row = T.cast(r, T.int64) * g_stride
                        g_context_block = T.cast(
                            g_table[
                                g_row + T.min(T.truncdiv(position, g_span), g_last_col)
                            ],
                            T.int64,
                        )
                        g_query_block = T.cast(
                            g_table[
                                g_row
                                + T.min(
                                    T.truncdiv(
                                        T.max(query_position, T.int64(0)), g_span
                                    ),
                                    g_last_col,
                                )
                            ],
                            T.int64,
                        )
                        g_context_slot = T.if_then_else(
                            live and g_context_block != 0,
                            _local_slot(
                                position,
                                g_context_block,
                                g_block_size,
                                cp_rank,
                                cp_size,
                                cp_interleave,
                            ),
                            T.int64(_PAD),
                        )
                        T.call_extern(
                            "handle",
                            "vllm_store_if_b64",
                            T.address_of(
                                out_context_slot_mappings[g, context_start + j]
                            ),
                            g_context_slot,
                            in_context,
                        )
                        g_query_slot = T.if_then_else(
                            g_query_block != 0,
                            _local_slot(
                                query_position,
                                g_query_block,
                                g_block_size,
                                cp_rank,
                                cp_size,
                                cp_interleave,
                            ),
                            T.int64(_PAD),
                        )
                        T.call_extern(
                            "handle",
                            "vllm_store_if_b64",
                            T.address_of(g_out_query_slot[query]),
                            g_query_slot,
                            is_query,
                        )
                    is_sample = is_query and offset >= sample_offset
                    sample = r * num_speculative_steps + offset - sample_offset
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b64",
                        T.address_of(out_sample_indices[sample]),
                        T.cast(query, T.int64),
                        is_sample,
                    )
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b64",
                        T.address_of(out_sample_pos[sample]),
                        query_position + 1 - sample_offset,
                        is_sample,
                    )
                    T.call_extern(
                        "handle",
                        "vllm_store_if_b32",
                        T.address_of(out_sample_idx_mapping[sample]),
                        T.cast(req, T.int32),
                        is_sample,
                    )
                    if bk == 0:
                        lead = tx == 0
                        T.call_extern(
                            "handle",
                            "vllm_store_if_b32",
                            T.address_of(out_query_start_loc[r]),
                            r * num_query_per_req,
                            lead,
                        )
                        T.call_extern(
                            "handle",
                            "vllm_store_if_b32",
                            T.address_of(out_seq_lens[r]),
                            T.cast(
                                T.min(
                                    last_valid + 1 + num_query_per_req,
                                    T.cast(max_model_len, T.int64),
                                ),
                                T.int32,
                            ),
                            lead,
                        )
                        T.call_extern(
                            "handle",
                            "vllm_store_if_f32",
                            T.address_of(out_temperature[req]),
                            temp,
                            lead,
                        )
                        T.call_extern(
                            "handle",
                            "vllm_store_if_b64",
                            T.address_of(out_seeds[req]),
                            seed,
                            lead,
                        )
                        if r == num_reqs - 1:
                            last_query_end = num_reqs * num_query_per_req
                            for it in T.serial(
                                T.ceildiv(max_num_reqs + 1 - num_reqs, _DFLASH_THREADS)
                            ):
                                i = num_reqs + it * _DFLASH_THREADS + tx
                                if i < max_num_reqs + 1:
                                    out_query_start_loc[i] = last_query_end
                                if i < max_num_reqs:
                                    out_seq_lens[i] = 0
                            pad_start = num_reqs * num_speculative_steps
                            pad_end = max_num_reqs * num_speculative_steps
                            for it in T.serial(
                                T.ceildiv(pad_end - pad_start, _DFLASH_THREADS)
                            ):
                                i = pad_start + it * _DFLASH_THREADS + tx
                                if i < pad_end:
                                    out_sample_indices[i] = T.int64(0)
                                    out_sample_pos[i] = T.int64(0)
                                    out_sample_idx_mapping[i] = -1

        return prepare_dflash_inputs

    query_slots_len = T.dynamic("query_slots_len")
    table_rows = T.dynamic("table_rows")
    table_cols = T.dynamic("table_cols")
    table_stride = T.dynamic("table_stride")

    @T.prim_func
    def prepare_dflash_inputs(
        out_input_ids: T.Tensor((ids_len,), T.int32),
        out_query_positions: T.Tensor((query_positions_len,), T.int64),
        out_query_start_loc: T.Tensor((query_starts_len,), T.int32),
        out_seq_lens: T.Tensor((seq_lens_len,), T.int32),
        out_query_slot_mapping: T.Tensor((query_slots_len,), T.int64),
        out_context_positions: T.Tensor((context_positions_len,), T.int64),
        out_context_slot_mapping: T.Tensor((context_slots_len,), T.int64),
        out_sample_indices: T.Tensor((sample_indices_len,), T.int64),
        out_sample_pos: T.Tensor((sample_pos_len,), T.int64),
        out_sample_idx_mapping: T.Tensor((sample_map_len,), T.int32),
        out_temperature: T.Tensor((temperature_out_len,), T.float32),
        out_seeds: T.Tensor((seeds_out_len,), T.int64),
        target_positions: T.Tensor((target_positions_len,), T.int64),
        target_query_start_loc: T.Tensor((target_starts_len,), T.int32),
        idx_mapping: T.Tensor((idx_len,), idx_dtype),
        last_sampled: T.Tensor((last_len,), T.int64),
        next_prefill_tokens: T.Tensor((next_len,), T.int32),
        num_sampled: T.Tensor((num_sampled_len,), T.int32),
        num_rejected: T.Tensor((num_rejected_len,), T.int32),
        temperature: T.Tensor((temperature_len,), T.float32),
        seeds: T.Tensor((seeds_len,), T.int64),
        block_table: T.StridedTensor(
            (table_rows, table_cols), (table_stride, 1), T.int32
        ),
        parallel_drafting_token_id: T.int32,
        block_size: T.int32,
        num_query_per_req: T.int32,
        num_speculative_steps: T.int32,
        max_num_reqs: T.int32,
        max_num_tokens: T.int32,
        max_model_len: T.int32,
        cp_rank: T.int32,
        num_reqs: T.int32,
        num_blocks: T.int32,
    ):
        with T.Kernel(
            num_blocks + _DFLASH_PAD_BLOCKS, num_reqs, threads=_DFLASH_THREADS
        ) as (bk, r):
            T.import_source(_STORE_IF)
            pdl.chain()
            tx = T.get_thread_binding()
            if bk >= num_blocks:
                # The last request's extra blocks pad the query slots past the
                # batch, a slice each: a captured graph replayed at a larger size
                # writes no KV for them. (One block writing all of them was the
                # kernel's longest path at decode.)
                if r == num_reqs - 1:
                    query_end = num_reqs * num_query_per_req
                    chunk = T.ceildiv(max_num_tokens - query_end, _DFLASH_PAD_BLOCKS)
                    first = query_end + (bk - num_blocks) * chunk
                    for it in T.serial(T.ceildiv(chunk, _DFLASH_THREADS)):
                        i = first + it * _DFLASH_THREADS + tx
                        if (i < first + chunk) and (i < max_num_tokens):
                            out_query_slot_mapping[i] = T.int64(_PAD)
            else:
                # Triton's form: every load the thread needs is issued up front, at
                # an index that exists whatever the masks say; the masks are
                # selects and the stores predicated (_STORE_IF), so no load waits
                # behind a branch for another.
                req = T.alloc_var(T.int64, init=T.cast(idx_mapping[r], T.int64))
                context_start = T.alloc_var(T.int32, init=target_query_start_loc[r])
                context_end = T.alloc_var(T.int32, init=target_query_start_loc[r + 1])
                rejected = T.alloc_var(T.int32, init=num_rejected[r])
                sampled = T.alloc_var(T.int32, init=num_sampled[r])
                j = bk * _DFLASH_THREADS + tx
                rows = context_end - context_start
                valid_end = context_end - rejected
                num_valid = valid_end - context_start
                anchor = T.alloc_var(
                    T.int64,
                    init=target_positions[T.max(valid_end - 1, context_start)],
                )
                first = T.alloc_var(T.int64, init=target_positions[context_start])
                row_position = T.alloc_var(
                    T.int64,
                    init=target_positions[context_start + T.min(j, T.max(rows - 1, 0))],
                )
                last_token = T.alloc_var(T.int64, init=last_sampled[req])
                next_token = T.alloc_var(T.int32, init=next_prefill_tokens[req])
                temp = T.alloc_var(T.float32, init=temperature[req])
                seed = T.alloc_var(T.int64, init=seeds[req])
                # No valid row: every row was rejected, the first one included (sink
                # rejection replaced draft zero). The anchor takes draft zero's
                # position; the context before it is in the cache already.
                last_valid = T.if_then_else(num_valid > 0, anchor, first - 1)
                span = block_size * cp_size
                last_column = T.cast(table_stride - 1, T.int64)
                in_context = j < rows
                live = j < num_valid
                position = T.if_then_else(live, row_position, T.int64(0))
                offset = j - num_valid
                is_query = (j >= num_valid) & (j < num_valid + num_query_per_req)
                query_position = last_valid + 1 + offset
                context_block = T.alloc_var(
                    T.int64,
                    init=T.cast(
                        block_table[r, T.min(T.truncdiv(position, span), last_column)],
                        T.int64,
                    ),
                )
                query_block = T.alloc_var(
                    T.int64,
                    init=T.cast(
                        block_table[
                            r,
                            T.min(
                                T.truncdiv(T.max(query_position, T.int64(0)), span),
                                last_column,
                            ),
                        ],
                        T.int64,
                    ),
                )
                # Block 0 is the null block: evicted sliding-window positions and
                # rejected rows write no draft KV.
                context_slot = T.if_then_else(
                    live and context_block != 0,
                    _local_slot(
                        position, context_block, block_size, cp_rank, cp_size,
                        cp_interleave,
                    ),
                    T.int64(_PAD),
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_context_positions[context_start + j]), position,
                    in_context,
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_context_slot_mapping[context_start + j]),
                    context_slot, in_context,
                )  # fmt: skip
                query = r * num_query_per_req + offset
                input_id = T.if_then_else(
                    offset == 0,
                    T.if_then_else(
                        sampled > 0, T.cast(last_token, T.int32), next_token
                    ),
                    parallel_drafting_token_id,
                )
                query_slot = T.if_then_else(
                    query_block != 0,
                    _local_slot(
                        query_position, query_block, block_size, cp_rank, cp_size,
                        cp_interleave,
                    ),
                    T.int64(_PAD),
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b32",
                    T.address_of(out_input_ids[query]), input_id, is_query,
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_query_positions[query]),
                    T.min(query_position, T.cast(max_model_len - 1, T.int64)), is_query,
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_query_slot_mapping[query]), query_slot, is_query,
                )  # fmt: skip
                is_sample = is_query and offset >= sample_offset
                sample = r * num_speculative_steps + offset - sample_offset
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_sample_indices[sample]), T.cast(query, T.int64),
                    is_sample,
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b64",
                    T.address_of(out_sample_pos[sample]),
                    query_position + 1 - sample_offset, is_sample,
                )  # fmt: skip
                T.call_extern(
                    "handle", "vllm_store_if_b32",
                    T.address_of(out_sample_idx_mapping[sample]), T.cast(req, T.int32),
                    is_sample,
                )  # fmt: skip
                if bk == 0:
                    lead = tx == 0
                    T.call_extern(
                        "handle", "vllm_store_if_b32",
                        T.address_of(out_query_start_loc[r]), r * num_query_per_req,
                        lead,
                    )  # fmt: skip
                    # The absolute length the draft attention reads up to.
                    T.call_extern(
                        "handle", "vllm_store_if_b32",
                        T.address_of(out_seq_lens[r]),
                        T.cast(
                            T.min(
                                last_valid + 1 + num_query_per_req,
                                T.cast(max_model_len, T.int64),
                            ),
                            T.int32,
                        ),
                        lead,
                    )  # fmt: skip
                    T.call_extern(
                        "handle", "vllm_store_if_f32",
                        T.address_of(out_temperature[req]), temp, lead,
                    )  # fmt: skip
                    T.call_extern(
                        "handle", "vllm_store_if_b64",
                        T.address_of(out_seeds[req]), seed, lead,
                    )  # fmt: skip
                    if r == num_reqs - 1:
                        # Pad the per-request buffers to max_num_reqs for graph replay.
                        last_query_end = num_reqs * num_query_per_req
                        for it in T.serial(
                            T.ceildiv(max_num_reqs + 1 - num_reqs, _DFLASH_THREADS)
                        ):
                            i = num_reqs + it * _DFLASH_THREADS + tx
                            if i < max_num_reqs + 1:
                                out_query_start_loc[i] = last_query_end
                            if i < max_num_reqs:
                                out_seq_lens[i] = 0
                        # Padded sample rows read query row 0 and scatter nowhere.
                        pad_start = num_reqs * num_speculative_steps
                        pad_end = max_num_reqs * num_speculative_steps
                        for it in T.serial(
                            T.ceildiv(pad_end - pad_start, _DFLASH_THREADS)
                        ):
                            i = pad_start + it * _DFLASH_THREADS + tx
                            if i < pad_end:
                                out_sample_indices[i] = T.int64(0)
                                out_sample_pos[i] = T.int64(0)
                                out_sample_idx_mapping[i] = -1
                        # The query slots past the batch: the extra blocks above.

    return prepare_dflash_inputs


def prepare_dflash_inputs_key(
    sample_from_anchor: bool,
    cp_size: int,
    cp_interleave: int,
    idx_dtype: str,
    multi_group: bool = False,
) -> tuple:
    base = (
        sample_from_anchor,
        cp_size,
        cp_interleave if cp_size > 1 else 1,
        idx_dtype,
    )
    return (*base, True) if multi_group else base


def prepare_dflash_inputs(
    out_input_ids: torch.Tensor,
    out_query_positions: torch.Tensor,
    out_query_start_loc: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_query_slot_mapping: torch.Tensor,
    out_context_positions: torch.Tensor,
    out_context_slot_mapping: torch.Tensor,
    out_sample_indices: torch.Tensor,
    out_sample_pos: torch.Tensor,
    out_sample_idx_mapping: torch.Tensor,
    out_temperature: torch.Tensor,
    out_seeds: torch.Tensor,
    target_positions: torch.Tensor,
    target_query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    block_table: torch.Tensor,
    parallel_drafting_token_id: int,
    block_size: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    sample_from_anchor: bool,
    num_reqs: int,
    max_rows: int,
) -> None:
    """``dflash.speculator.prepare_dflash_inputs``' launch for ``num_reqs``
    requests of at most ``max_rows`` context and query rows each."""
    num_blocks = _ceil(max_rows, _DFLASH_THREADS)
    if num_reqs == 0 or num_blocks == 0:
        return
    key = prepare_dflash_inputs_key(
        sample_from_anchor, cp_size, cp_interleave, _DTYPES[idx_mapping.dtype]
    )
    _kernel(prepare_dflash_inputs_kernel, *key)(
        out_input_ids,
        out_query_positions,
        out_query_start_loc,
        out_seq_lens,
        out_query_slot_mapping,
        out_context_positions,
        out_context_slot_mapping,
        out_sample_indices,
        out_sample_pos,
        out_sample_idx_mapping,
        out_temperature,
        out_seeds,
        _as(target_positions, torch.int64),
        _as(target_query_start_loc, torch.int32),
        idx_mapping,
        _as(last_sampled, torch.int64).view(-1),
        _as(next_prefill_tokens, torch.int32).view(-1),
        _as(num_sampled, torch.int32),
        _as(num_rejected, torch.int32),
        _as(temperature, torch.float32),
        _as(seeds, torch.int64),
        _as(block_table, torch.int32),
        parallel_drafting_token_id,
        block_size,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        num_blocks,
    )


def prepare_dflash_inputs_multi_group(
    out_input_ids: torch.Tensor,
    out_query_positions: torch.Tensor,
    out_query_start_loc: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_query_slot_ptrs: torch.Tensor,
    out_context_positions: torch.Tensor,
    out_context_slot_mappings: torch.Tensor,
    out_sample_indices: torch.Tensor,
    out_sample_pos: torch.Tensor,
    out_sample_idx_mapping: torch.Tensor,
    out_temperature: torch.Tensor,
    out_seeds: torch.Tensor,
    target_positions: torch.Tensor,
    target_query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    table_ptrs: torch.Tensor,
    table_strides: torch.Tensor,
    block_sizes: torch.Tensor,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    sample_from_anchor: bool,
    num_reqs: int,
    max_rows: int,
) -> None:
    """Single-launch multi-group ``prepare_dflash_inputs`` for all draft KV-cache
    groups sharing a DCP layout."""
    num_blocks = _ceil(max_rows, _DFLASH_THREADS)
    if num_reqs == 0 or num_blocks == 0 or out_query_slot_ptrs.shape[0] == 0:
        return
    key = prepare_dflash_inputs_key(
        sample_from_anchor,
        cp_size,
        cp_interleave,
        _DTYPES[idx_mapping.dtype],
        multi_group=True,
    )
    _kernel(prepare_dflash_inputs_kernel, *key)(
        out_input_ids,
        out_query_positions,
        out_query_start_loc,
        out_seq_lens,
        out_query_slot_ptrs,
        out_context_positions,
        out_context_slot_mappings,
        out_sample_indices,
        out_sample_pos,
        out_sample_idx_mapping,
        out_temperature,
        out_seeds,
        _as(target_positions, torch.int64),
        _as(target_query_start_loc, torch.int32),
        idx_mapping,
        _as(last_sampled, torch.int64).view(-1),
        _as(next_prefill_tokens, torch.int32).view(-1),
        _as(num_sampled, torch.int32),
        _as(num_rejected, torch.int32),
        _as(temperature, torch.float32),
        _as(seeds, torch.int64),
        table_ptrs,
        table_strides,
        _as(block_sizes, torch.int32),
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        num_blocks,
    )


# --- Preparation --------------------------------------------------------------

# The runner's batch-to-request-state index is ``np.intp``.
RUNNER_IDX_DTYPE = "int64"


def declare(calls: Callable[[], list]) -> None:
    """Declare an owner's calls with the runner's JIT registry: its TileLang owner
    compiles them with the deployment's other TileLang calls before memory
    profiling and the kernel cache freezes. Like a Triton dispatcher's
    ``register_warmup``, a no-op where no registry collects (the first launch then
    compiles, the cache not being frozen)."""
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    if JitWarmupRegistry.active() is None:
        return
    from spark_ds41.tilelang import prepare

    prepare.declare(calls)


def _call(factory: Any, *key: Any) -> tuple:
    from spark_ds41.tilelang import prepare

    return prepare.call(factory, *key)


def block_table_calls(cp_size: int, cp_interleave: int) -> list:
    """``BlockTables``' gather (with and without sliding-window masking) and
    slot mappings for the runner's index."""
    return [
        _call(
            gather_block_tables_kernel,
            *gather_block_tables_key(RUNNER_IDX_DTYPE, False),
        ),
        _call(
            gather_block_tables_kernel,
            *gather_block_tables_key(RUNNER_IDX_DTYPE, True),
        ),
        _call(
            compute_slot_mappings_kernel,
            *compute_slot_mappings_key(cp_size, cp_interleave, RUNNER_IDX_DTYPE),
        ),
    ]


def staged_write_calls(
    dtypes: Sequence[torch.dtype] = tuple(_DTYPES), fused: bool = True
) -> list:
    """``StagedWriteTensor``'s write for each of ``dtypes`` (every element type a
    staged tensor may have, by default) and ``FusedStagedWriter``'s: the key holds
    no shape or stride, so tensors of one element type share a kernel."""
    calls = [_call(apply_write_kernel, _DTYPES[dtype], False) for dtype in dtypes]
    if fused:
        calls.append(_call(apply_write_kernel, "int32", True))
    return calls


def zero_kv_blocks_calls() -> list:
    return [_call(zero_kv_blocks_kernel)]


def fill_kv_blocks_calls() -> list:
    return [_call(fill_kv_blocks_kernel)]


def input_batch_calls(
    *,
    num_lookahead: int,
    num_speculative_steps: int,
    num_new_sampled_tokens: int,
    dead_rows: bool,
    sampled_widths: Sequence[int],
    commits: Sequence[tuple[bool, bool, bool]],
    draft_widths: Sequence[int] = (),
) -> list:
    """The step-input kernels for the runner's buffers: prefill inputs, positions
    and sequence lengths, the draft combine (with its dead-row variant when
    adaptive verification marks dead rows), the logits index expansion when
    drafting, and the commit of ``sampled_widths``-column sampled tokens for each
    ``(bin_counts, has_query, boundary)`` of ``commits``."""
    calls = [
        _call(
            prepare_prefill_inputs_kernel,
            *prepare_prefill_inputs_key(num_lookahead, RUNNER_IDX_DTYPE),
        ),
        _call(prepare_pos_seq_lens_kernel, *prepare_pos_seq_lens_key(RUNNER_IDX_DTYPE)),
    ]
    for steps in dict.fromkeys(draft_widths or (num_speculative_steps,)):
        for dead in (False, True) if dead_rows else (False,):
            calls.append(
                _call(
                    combine_sampled_and_draft_tokens_kernel,
                    *combine_key(
                        steps,
                        num_new_sampled_tokens,
                        dead,
                        RUNNER_IDX_DTYPE,
                    ),
                )
            )
    expand_keys = dict.fromkeys(
        expand_idx_mapping_key(steps + num_new_sampled_tokens, RUNNER_IDX_DTYPE)
        for steps in (draft_widths or (num_speculative_steps,))
        if steps > 0
    )
    for key in expand_keys:
        calls.append(_call(expand_idx_mapping_kernel, *key))
    for width in dict.fromkeys(sampled_widths):
        for bin_counts, has_query, boundary in dict.fromkeys(commits):
            calls.append(
                _call(
                    post_update_kernel,
                    *post_update_key(
                        width, bin_counts, has_query, boundary, RUNNER_IDX_DTYPE
                    ),
                )
            )
    return calls


def dflash_calls(
    sample_from_anchor: bool, cp_layouts: Sequence[tuple[int, int]]
) -> list:
    """The DFlash input preparation for each draft group's ``(cp_size,
    cp_interleave)`` (both single- and multi-group variants when groups share a
    layout)."""
    unique = list(dict.fromkeys(cp_layouts)) or [(1, 1)]
    modes = (False, True) if len(cp_layouts) > 1 and len(unique) == 1 else (False,)
    return [
        _call(
            prepare_dflash_inputs_kernel,
            *prepare_dflash_inputs_key(
                sample_from_anchor,
                cp_size,
                cp_interleave,
                RUNNER_IDX_DTYPE,
                multi_group=multi_group,
            ),
        )
        for cp_size, cp_interleave in unique
        for multi_group in modes
    ]


class DeadRows(NamedTuple):
    """Verification rows to leave out of routed MoE, decided on device."""
    confidence: torch.Tensor
    is_padding: torch.Tensor
    cut: torch.Tensor
    log_tau: float
    padded_rows: int = 0
    capacities: torch.Tensor | None = None
    # Each request slot's stop tokens, STOP_COLUMNS of them, -1 for none.
    stops: torch.Tensor | None = None
