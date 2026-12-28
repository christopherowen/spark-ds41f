# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A reduce-scatter with the one-shot all-reduce's arithmetic.

sparknet's one-shot all-reduce adds the ranks' BF16 partials in FP32 in rank order
(source 0, then 1, 2, ..., world - 1) and rounds once, so a row has the same bits
whatever the message size, the row's position or the rank. NCCL's reduce-scatter,
which prefill sequence parallelism uses from 205 rows, adds a chunk around the ring
starting after its owner and rounds to BF16 after every hop: a row's bits change with
the step's row count. ``reduce_scatter_rank_order`` exchanges the chunks unreduced
(NCCL send/recv on the same communicator, the same bytes) and adds them as the
one-shot all-reduce does, so a row reduces to the same bits on every path.

At four ranks only the neighbours (rank +-1, the cable order sparknet and NCCL use)
exchange, as sparknet's switchless four-node ring needs: each half of the opposite
rank's chunk is relayed through one neighbour, so the four links carry equal bytes.
On a fabric that reaches every peer in one hop (``SPARKNET_ROCE_TOPOLOGY=direct``: a
switch) every rank exchanges with every other directly, in one group
(``ring4_relay``); the bytes and the rank-order sum are the same. Other world sizes
exchange directly.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shape must resolve.
import math
import os
from dataclasses import dataclass
from functools import cache

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl, prepare


def ring4_relay() -> bool:
    """Whether a four-rank exchange relays the opposite rank's rows through a
    neighbour (`SPARKNET_ROCE_TOPOLOGY != "direct"`)."""
    return os.environ.get("SPARKNET_ROCE_TOPOLOGY") != "direct"


def chain3_relay() -> bool:
    """Three-node switchless open chain (1 - 0 - 2): end ranks 1 and 2 relay through middle control rank 0."""
    return os.environ.get("SPARKNET_ROCE_TOPOLOGY") == "chain3"

_VEC = 8  # BF16 per thread: one 16-byte access
MAX_RANK_ORDER_WORLD = 8


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def rank_order_sum_kernel(world: int, threads: int = 256):
    """``out = bf16(((s0 + s1) + s2) + ...)`` in FP32, element by element; the
    first source is taken as is (not added to zero), so signed zeros survive."""
    assert 2 <= world <= MAX_RANK_ORDER_WORLD
    m = T.dynamic("m")  # groups of _VEC elements

    @T.macro
    def load(src, xs, total, row, first):
        for i in T.vectorized(_VEC):
            xs[i] = src[row, i]
        for i in T.unroll(_VEC):
            if first:
                total[i] = T.cast(xs[i], T.float32)
            else:
                total[i] = total[i] + T.cast(xs[i], T.float32)

    @T.macro
    def store(out, xs, total, row):
        for i in T.unroll(_VEC):
            xs[i] = T.cast(total[i], T.bfloat16)
        for i in T.vectorized(_VEC):
            out[row, i] = xs[i]

    @T.macro
    def sum_rows(sources, out):
        with T.Kernel(T.ceildiv(m, threads), threads=threads) as bx:
            pdl.chain()
            row = bx * threads + T.get_thread_binding()
            xs = T.alloc_local((_VEC,), T.bfloat16)
            total = T.alloc_local((_VEC,), T.float32)
            if row < m:
                load(sources[0], xs, total, row, True)
                for src in sources[1:]:
                    load(src, xs, total, row, False)
                store(out, xs, total, row)

    if world == 2:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1), out)

    elif world == 3:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2), out)

    elif world == 4:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            s3: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2, s3), out)

    elif world == 5:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            s3: T.Tensor((m, _VEC), T.bfloat16),
            s4: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2, s3, s4), out)

    elif world == 6:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            s3: T.Tensor((m, _VEC), T.bfloat16),
            s4: T.Tensor((m, _VEC), T.bfloat16),
            s5: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2, s3, s4, s5), out)

    elif world == 7:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            s3: T.Tensor((m, _VEC), T.bfloat16),
            s4: T.Tensor((m, _VEC), T.bfloat16),
            s5: T.Tensor((m, _VEC), T.bfloat16),
            s6: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2, s3, s4, s5, s6), out)

    else:

        @T.prim_func
        def collectives_rank_order_sum(
            s0: T.Tensor((m, _VEC), T.bfloat16),
            s1: T.Tensor((m, _VEC), T.bfloat16),
            s2: T.Tensor((m, _VEC), T.bfloat16),
            s3: T.Tensor((m, _VEC), T.bfloat16),
            s4: T.Tensor((m, _VEC), T.bfloat16),
            s5: T.Tensor((m, _VEC), T.bfloat16),
            s6: T.Tensor((m, _VEC), T.bfloat16),
            s7: T.Tensor((m, _VEC), T.bfloat16),
            out: T.Tensor((m, _VEC), T.bfloat16),
        ):
            sum_rows((s0, s1, s2, s3, s4, s5, s6, s7), out)

    return collectives_rank_order_sum


_RANK_DIMS = 8  # One preparation key covers every model tensor rank.
_RANK_DTYPES = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def rank_order_strided_kernel(
    dtypes: tuple[str, ...], output_dtype: str, dims: int = _RANK_DIMS
):
    """The FP32 rank-order contract for tails, real dtypes and strided views.

    Shape and per-source strides are runtime arguments. Leading size-one views
    normalize model tensors to one rank without copying or allocating GPU data.
    """
    world = len(dtypes)
    assert 1 <= world <= MAX_RANK_ORDER_WORLD
    shape = tuple(T.dynamic(f"dim{i}") for i in range(dims))
    strides = tuple(
        tuple(T.dynamic(f"stride{w}_{i}") for i in range(dims))
        for w in range(world + 1)
    )
    count = T.int64(1)
    for dim in shape:
        count = count * T.cast(dim, T.int64)

    @T.macro
    def sum_elements(sources, output):
        with T.Kernel(T.ceildiv(count, 256), threads=256) as block:
            pdl.chain()
            logical = T.cast(block, T.int64) * 256 + T.get_thread_binding()
            if logical < count:
                remaining = T.alloc_var(T.int64, init=T.cast(logical, T.int64))
                indices = T.alloc_local((dims,), T.int32)
                for axis in tuple(reversed(range(dims))):
                    indices[axis] = T.cast(remaining % shape[axis], T.int32)
                    remaining = remaining // shape[axis]
                total = T.alloc_var(
                    T.float32,
                    init=T.cast(
                        sources[0][tuple(indices[i] for i in range(dims))], T.float32
                    ),
                )
                for source in sources[1:]:
                    total = total + T.cast(
                        source[tuple(indices[i] for i in range(dims))], T.float32
                    )
                output[tuple(indices[i] for i in range(dims))] = T.cast(
                    total, output_dtype
                )

    if world == 1:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0,), output)

    elif world == 2:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1), output)

    elif world == 3:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2), output)

    elif world == 4:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            s3: T.StridedTensor(shape, strides[3], dtypes[3]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2, s3), output)

    elif world == 5:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            s3: T.StridedTensor(shape, strides[3], dtypes[3]),
            s4: T.StridedTensor(shape, strides[4], dtypes[4]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2, s3, s4), output)

    elif world == 6:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            s3: T.StridedTensor(shape, strides[3], dtypes[3]),
            s4: T.StridedTensor(shape, strides[4], dtypes[4]),
            s5: T.StridedTensor(shape, strides[5], dtypes[5]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2, s3, s4, s5), output)

    elif world == 7:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            s3: T.StridedTensor(shape, strides[3], dtypes[3]),
            s4: T.StridedTensor(shape, strides[4], dtypes[4]),
            s5: T.StridedTensor(shape, strides[5], dtypes[5]),
            s6: T.StridedTensor(shape, strides[6], dtypes[6]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2, s3, s4, s5, s6), output)

    elif world == 8:

        @T.prim_func
        def collectives_rank_order_strided(
            s0: T.StridedTensor(shape, strides[0], dtypes[0]),
            s1: T.StridedTensor(shape, strides[1], dtypes[1]),
            s2: T.StridedTensor(shape, strides[2], dtypes[2]),
            s3: T.StridedTensor(shape, strides[3], dtypes[3]),
            s4: T.StridedTensor(shape, strides[4], dtypes[4]),
            s5: T.StridedTensor(shape, strides[5], dtypes[5]),
            s6: T.StridedTensor(shape, strides[6], dtypes[6]),
            s7: T.StridedTensor(shape, strides[7], dtypes[7]),
            output: T.StridedTensor(shape, strides[world], output_dtype),
        ):
            sum_elements((s0, s1, s2, s3, s4, s5, s6, s7), output)

    return collectives_rank_order_strided


def rank_order_sum_calls() -> list[prepare.TileLangCall]:
    """The rank-order sum the TP group's collectives launch, as ``rank_order_sum``
    calls it: one part per rank, when the group's communicator all-reduces and
    reduce-scatters in rank order (DS4.1's TileLang family on the RoCE policy,
    ``rank_order_reduce_scatter``); ``RankOrderParts.sum`` adds as many parts."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    world = group.world_size
    comm = group.device_communicator
    if not 2 <= world <= MAX_RANK_ORDER_WORLD or not getattr(
        comm, "rank_order_reduce_scatter", False
    ):
        return []
    calls = [prepare.call(rank_order_sum_kernel, world)]
    dtypes: tuple[str, ...] = ("bfloat16", "float16", "float32")
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_cfg = get_current_vllm_config_or_none()
        model_dtype = (
            getattr(getattr(vllm_cfg, "model_config", None), "dtype", None)
            if vllm_cfg is not None
            else None
        )
        if model_dtype == torch.bfloat16:
            dtypes = ("bfloat16", "float32")
        elif model_dtype == torch.float16:
            dtypes = ("float16", "float32")
    except Exception:
        pass
    for dtype in dtypes:
        calls.append(
            prepare.call(rank_order_strided_kernel, (dtype,) * world, dtype, _RANK_DIMS)
        )
        # A temporary protects overlapping output/input storage, then copies out.
        calls.append(
            prepare.call(rank_order_strided_kernel, (dtype,), dtype, _RANK_DIMS)
        )
    return calls


_RANK_ROWS_THREADS = 128

_RANK_ROWS_HEADER = r"""
__device__ __forceinline__ void vllm_rank_rows_b128(void* d, const void* s) {
  *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(s);
}
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def rank_rows_kernel():
    """An all-gather's rank-major shards (``world`` blocks of ``rows`` rows) as their
    rows side by side: ``out[r, w * packs + p] = src[w * rows + r, p]`` in 16-byte
    packs, ``packs`` a shard row. Any dtype: both sides are viewed as int32 words,
    four a pack."""
    src_rows, src_words, out_rows, out_words = T.dynamic(
        "src_rows, src_words, out_rows, out_words"
    )
    threads = _RANK_ROWS_THREADS

    @T.prim_func
    def collectives_rank_rows(
        src: T.Tensor((src_rows, src_words), T.int32),
        out: T.Tensor((out_rows, out_words), T.int32),
        world: T.int32,
        rows: T.int32,
        packs: T.int32,
    ):
        # Rows on the grid's x axis: a prefill gather's rows pass the y axis' 65535.
        with T.Kernel(rows, T.ceildiv(world * packs, threads), threads=threads) as (
            r,
            bx,
        ):
            T.import_source(_RANK_ROWS_HEADER)
            pdl.chain()
            p = bx * threads + T.get_thread_binding()
            if p < world * packs:
                T.call_extern(
                    "handle",
                    "vllm_rank_rows_b128",
                    T.address_of(out[r, p * 4]),
                    T.address_of(src[(p // packs) * rows + r, (p % packs) * 4]),
                )

    return collectives_rank_rows


_TAIL_DIV = r"""
__device__ __forceinline__ unsigned vllm_tail_div(
    unsigned n, unsigned d, unsigned magic) {
  if (d == 1) return n;
  unsigned q = __umulhi(n, magic);
  return q - (static_cast<unsigned long long>(q) * d > n);
}
"""


@cache
def _tail_div_magic(divisor: int) -> int:
    return 0 if divisor == 1 else ((1 << 32) + divisor - 1) // divisor


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def rank_rows_bytes_kernel(unit: int = 1):
    """Tail/unaligned rank rows as opaque 1-, 2- or 4-byte payloads."""
    assert unit in (1, 2, 4)
    dtype = {1: T.uint8, 2: T.uint16, 4: T.uint32}[unit]
    source_units, output_units = T.dynamic("source_units, output_units")

    @T.prim_func
    def collectives_rank_rows_bytes(
        src: T.Tensor((source_units,), dtype),
        dst: T.Tensor((output_units,), dtype),
        world: T.int32,
        rows: T.int32,
        row_units: T.int32,
        row_magic: T.uint32,
        span_magic: T.uint32,
    ):
        with T.Kernel(T.ceildiv(output_units, 256), threads=256) as block:
            T.import_source(_TAIL_DIV)
            pdl.chain()
            index = block * 256 + T.get_thread_binding()
            if index < output_units:
                n = T.cast(index, T.uint32)
                unit = T.cast(row_units, T.uint32)
                span = T.cast(world, T.uint32) * unit
                row = T.call_extern("uint32", "vllm_tail_div", n, span, span_magic)
                col = n - row * span
                rank = T.call_extern("uint32", "vllm_tail_div", col, unit, row_magic)
                local = col - rank * unit
                dst[index] = src[(rank * T.cast(rows, T.uint32) + row) * unit + local]

    return collectives_rank_rows_bytes


def _rank_rows_tail(gathered, out, world, rows, row_bytes):
    unit = next(
        n for n in (4, 2, 1) if row_bytes % n == 0 and gathered.data_ptr() % n == 0
    )
    if out.numel() * out.element_size() // unit <= 128:
        out.view(rows, world, -1).copy_(gathered.view(world, rows, -1).movedim(0, 1))
        return
    dtype = {1: torch.uint8, 2: torch.uint16, 4: torch.uint32}[unit]
    rank_rows_bytes_kernel(unit)(
        gathered.view(-1).view(dtype),
        out.view(-1).view(dtype),
        world,
        rows,
        row_bytes // unit,
        _tail_div_magic(row_bytes // unit),
        _tail_div_magic(world * (row_bytes // unit)),
    )


def rank_rows_calls() -> list[prepare.TileLangCall]:
    """The rank-major-to-concatenated launch of the TP group's last-dimension
    all-gathers that NCCL carries (``concat_rank_shards``)."""
    from vllm.distributed import get_tp_group

    return (
        []
        if get_tp_group().world_size < 2
        else [prepare.call(rank_rows_kernel)]
        + [prepare.call(rank_rows_bytes_kernel, unit) for unit in (1, 2, 4)]
    )


def concat_rank_shards(
    gathered: torch.Tensor, world: int, shard_shape: tuple[int, ...]
) -> torch.Tensor | None:
    """An all-gather's rank-major output (``[world * rows, ...]``, each rank's shard
    of ``shard_shape``) as the shards concatenated along their last dimension, in
    one TileLang launch. Whole aligned 16-byte packs retain the vector path;
    tails and unaligned rows use byte copies, including opaque complex payloads.
    CPU callers retain None; rank-one results are views."""
    width = shard_shape[-1]
    row_bytes = width * gathered.element_size()
    if len(shard_shape) < 2 or not gathered.is_cuda:
        return None
    if (
        not gathered.is_contiguous()
        or world < 1
        or gathered.numel() != world * math.prod(shard_shape)
    ):
        raise ValueError("rank shards must be contiguous and match the declared shape")
    rows = math.prod(shard_shape[:-1])
    if world == 1:
        return gathered.view(shard_shape)
    out = gathered.new_empty(*shard_shape[:-1], world * width)
    if rows and width:
        if row_bytes % 16 == 0 and gathered.data_ptr() % 16 == 0:
            rank_rows_kernel()(
                gathered.view(world * rows, width).view(torch.int32),
                out.view(rows, world * width).view(torch.int32),
                world,
                rows,
                row_bytes // 16,
            )
        else:
            _rank_rows_tail(gathered, out, world, rows, row_bytes)
    return out


def _rank_view(tensor: torch.Tensor, dims: int) -> torch.Tensor:
    leading = dims - tensor.ndim
    return tensor.as_strided(
        (1,) * leading + tuple(tensor.shape),
        (0,) * leading + tensor.stride(),
    )


def _rank_order_strided(parts: list[torch.Tensor], out: torch.Tensor) -> None:
    dims = max(_RANK_DIMS, out.ndim)
    key = tuple(_RANK_DTYPES[p.dtype] for p in parts), _RANK_DTYPES[out.dtype]
    rank_order_strided_kernel(*key, dims)(
        *(_rank_view(p, dims) for p in parts), _rank_view(out, dims)
    )


def rank_order_sum(
    parts: list[torch.Tensor], out: torch.Tensor | None = None
) -> torch.Tensor:
    """Equal-shape real tensors added in FP32 in rank order, rounded once.

    CUDA always uses TileLang: the existing packed BF16 path where applicable,
    otherwise a strided kernel. CPU keeps its reference implementation. A
    temporary protects overlapping input/output storage, and groups above eight
    retain FP32 partials so they do not introduce intermediate BF16 rounding.
    """
    if not parts:
        raise ValueError("rank_order_sum needs at least one part")
    first = parts[0]
    if not first.is_cuda:
        if out is None:
            out = torch.empty_like(first)
        total = first.to(torch.float32, copy=True)
        for part in parts[1:]:
            total += part.float()
        return out.copy_(total)
    if any(p.device != first.device or p.shape != first.shape for p in parts):
        raise ValueError("rank-order parts must have the same shape and CUDA device")
    if out is None:
        out = torch.empty_like(first)
    if out.device != first.device or out.shape != first.shape:
        raise ValueError(
            "rank-order output must match the parts' shape and CUDA device"
        )
    if any(p.dtype not in _RANK_DTYPES for p in (*parts, out)):
        raise ValueError("CUDA rank-order sum requires real numeric tensors")
    if torch._debug_has_internal_overlap(out) == 1:
        raise ValueError("rank-order output must not overlap itself")
    if not out.numel():
        return out
    aliases = any(
        out.untyped_storage().data_ptr() == p.untyped_storage().data_ptr()
        for p in parts
    )
    n = first.numel()
    if (
        not aliases
        and all(
            p.dtype == torch.bfloat16 and p.is_contiguous() and p.data_ptr() % 16 == 0
            for p in parts
        )
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
        and 2 <= len(parts) <= MAX_RANK_ORDER_WORLD
        and n % _VEC == 0
    ):
        rank_order_sum_kernel(len(parts))(
            *(p.view(-1, _VEC) for p in parts), out.view(-1, _VEC)
        )
        return out
    target = torch.empty_like(out) if aliases else out
    pending = list(parts)
    while len(pending) > MAX_RANK_ORDER_WORLD:
        partial = torch.empty(first.shape, dtype=torch.float32, device=first.device)
        _rank_order_strided(pending[:MAX_RANK_ORDER_WORLD], partial)
        pending = [partial, *pending[MAX_RANK_ORDER_WORLD:]]
    _rank_order_strided(pending, target)
    if aliases:
        _rank_order_strided([target], out)
    return out


_RING4_RELAY_CACHE: dict[tuple, torch.Tensor] = {}


def _ring4_relay_buf(template: torch.Tensor, tag: int) -> torch.Tensor:
    """Per-(device, stream, tag) reusable CUDA relay buffer for ring4_relay."""
    if not template.is_cuda:
        return torch.empty_like(template)
    nbytes = template.numel() * template.element_size()
    stream_id = torch.cuda.current_stream(template.device).cuda_stream
    key = (template.device, stream_id, tag)
    buf = _RING4_RELAY_CACHE.get(key)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=template.device)
        _RING4_RELAY_CACHE[key] = buf
    return buf[:nbytes].view(template.dtype).view(template.shape)


def exchange_many_into_ring4(
    comm,
    pairs,
    rank: int,
    world: int,
    *,
    phase1_event: torch.cuda.Event | None = None,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Grouped 2-phase ring4_relay for one or more (chunks, parts) pairs.

    Phase 1 delivers parts[prv] and parts[nxt] plus relay halves; if phase1_event
    is provided, it is recorded on ``stream`` right after Phase 1 so the caller
    can consume parts[nxt]/parts[prv] while Phase 2 relays parts[opp].
    """
    assert world == 4
    nxt, prv, opp = (rank + 1) % 4, (rank + 3) % 4, (rank + 2) % 4
    staged = []
    for idx, (chunks, parts) in enumerate(pairs):
        half = -(-chunks.shape[1] // 2)
        opp_a = chunks[opp, :half]
        opp_b = chunks[opp, half:]
        relay_a = _ring4_relay_buf(opp_a, idx * 2)
        relay_b = _ring4_relay_buf(opp_b, idx * 2 + 1)
        staged.append((chunks, parts, opp_a, opp_b, relay_a, relay_b, half))
    comm.group_start()
    for chunks, parts, opp_a, opp_b, relay_a, relay_b, _half in staged:
        _send(comm, chunks[nxt], nxt)
        _send(comm, opp_a, nxt)
        _send(comm, chunks[prv], prv)
        _send(comm, opp_b, prv)
        _recv(comm, parts[prv], prv)
        _recv(comm, relay_a, prv)
        _recv(comm, parts[nxt], nxt)
        _recv(comm, relay_b, nxt)
    comm.group_end()
    if phase1_event is not None:
        if stream is not None:
            phase1_event.record(stream)
        else:
            phase1_event.record()
    comm.group_start()
    for _chunks, parts, _opp_a, _opp_b, relay_a, relay_b, half in staged:
        _send(comm, relay_a, nxt)
        _send(comm, relay_b, prv)
        _recv(comm, parts[opp][:half], prv)
        _recv(comm, parts[opp][half:], nxt)
    comm.group_end()


def exchange_into(
    comm, chunks: torch.Tensor, parts: torch.Tensor, rank: int, world: int
) -> None:
    """Send ``chunks[r]`` to every rank ``r`` and receive its chunk for this rank
    into ``parts[r]``; ``chunks[rank]`` and ``parts[rank]`` are not touched.

    ``chunks`` and ``parts`` are ``(world, L, ...)``, each ``[r]`` contiguous (a
    row range of a larger buffer will do). ``comm`` is the group's PyNCCL
    communicator (``send``, ``recv``, ``group_start``, ``group_end``)."""
    if world == 4 and ring4_relay():
        nxt, prv, opp = (rank + 1) % 4, (rank + 3) % 4, (rank + 2) % 4
        half = -(-chunks.shape[1] // 2)
        # Halves of the opposite rank's chunks, in transit: from the previous rank
        # for the next one (rows :half), from the next rank for the previous one.
        relay_a = torch.empty_like(chunks[0, :half])
        relay_b = torch.empty_like(chunks[0, half:])
        comm.group_start()
        _send(comm, chunks[nxt], nxt)
        _send(comm, chunks[opp, :half], nxt)
        _send(comm, chunks[prv], prv)
        _send(comm, chunks[opp, half:], prv)
        _recv(comm, parts[prv], prv)
        _recv(comm, relay_a, prv)
        _recv(comm, parts[nxt], nxt)
        _recv(comm, relay_b, nxt)
        comm.group_end()
        comm.group_start()
        _send(comm, relay_a, nxt)
        _send(comm, relay_b, prv)
        _recv(comm, parts[opp, :half], prv)
        _recv(comm, parts[opp, half:], nxt)
        comm.group_end()
    elif world == 3 and chain3_relay():
        # Open chain 1 - 0 - 2 (middle control node at rank 0): only neighbours
        # (0<->1 and 0<->2) open QPs. Round 1 delivers direct chunks and stages
        # 1->2 and 2->1 at rank 0; round 2 forwards the staged chunks to the ends.
        if rank == 0:
            relay_1to2 = torch.empty_like(chunks[1])
            relay_2to1 = torch.empty_like(chunks[2])
            comm.group_start()
            _send(comm, chunks[1], 1)
            _send(comm, chunks[2], 2)
            _recv(comm, parts[1], 1)
            _recv(comm, relay_1to2, 1)
            _recv(comm, parts[2], 2)
            _recv(comm, relay_2to1, 2)
            comm.group_end()
            comm.group_start()
            _send(comm, relay_1to2, 2)
            _send(comm, relay_2to1, 1)
            comm.group_end()
        elif rank == 1:
            comm.group_start()
            _send(comm, chunks[0], 0)
            _send(comm, chunks[2], 0)
            _recv(comm, parts[0], 0)
            comm.group_end()
            comm.group_start()
            _recv(comm, parts[2], 0)
            comm.group_end()
        else:  # rank == 2
            comm.group_start()
            _send(comm, chunks[0], 0)
            _send(comm, chunks[1], 0)
            _recv(comm, parts[0], 0)
            comm.group_end()
            comm.group_start()
            _recv(comm, parts[1], 0)
            comm.group_end()
    else:
        comm.group_start()
        for peer in range(world):
            if peer != rank:
                _send(comm, chunks[peer], peer)
                _recv(comm, parts[peer], peer)
        comm.group_end()


def all_gather_chain3(
    comm,
    dst: torch.Tensor,
    src: torch.Tensor,
    rank: int,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Two-round neighbour-only PyNCCL all-gather on a 3-node open chain (1 - 0 - 2).

    Round 1 exchanges direct neighbours (0<->1 and 0<->2); round 2 forwards rank 1's
    shard to rank 2 and rank 2's shard to rank 1 through middle rank 0 so no QP is
    ever opened between end ranks 1 and 2.
    """
    shards = dst.view(3, *src.shape)
    if stream is not None:
        with torch.cuda.stream(stream):
            shards[rank].copy_(src)
    else:
        shards[rank].copy_(src)
    if not src.numel():
        return
    kw = {} if stream is None else {"stream": stream}
    comm.group_start()
    if rank == 0:
        comm.send(src, 1, **kw)
        comm.send(src, 2, **kw)
        comm.recv(shards[1], 1, **kw)
        comm.recv(shards[2], 2, **kw)
    elif rank == 1:
        comm.send(src, 0, **kw)
        comm.recv(shards[0], 0, **kw)
    else:  # rank == 2
        comm.send(src, 0, **kw)
        comm.recv(shards[0], 0, **kw)
    comm.group_end()
    comm.group_start()
    if rank == 0:
        comm.send(shards[1], 2, **kw)
        comm.send(shards[2], 1, **kw)
    elif rank == 1:
        comm.recv(shards[2], 0, **kw)
    else:  # rank == 2
        comm.recv(shards[1], 0, **kw)
    comm.group_end()


def exchange_rank_order(
    comm, input_tensor: torch.Tensor, rank: int, world: int
) -> list[torch.Tensor]:
    """Every rank's chunk ``rank`` of ``input_tensor`` (contiguous, ``world * L``
    rows), unreduced and in rank order; this rank's own is a view of the input."""
    chunks = input_tensor.view(world, -1, *input_tensor.shape[1:])
    parts = torch.empty_like(chunks)
    exchange_into(comm, chunks, parts, rank, world)
    return [chunks[r] if r == rank else parts[r] for r in range(world)]


@dataclass(frozen=True)
class RankOrderParts:
    """This rank's rows of a sum over ranks, not yet added: ``packed[r]`` is rank
    ``r``'s partial, ``(world, L, ...)`` contiguous, or ``(bands, world, L, band_H)``
    when column-banded across ``bands`` bands. A consumer that reads every part
    can add them itself (TileLang mHC's ``post_pre``); ``sum()`` gives the
    rank-order reduce-scatter's result, the same bits."""

    packed: torch.Tensor
    addend: torch.Tensor | None = None
    ready_bands: int = 0
    finish_tail: object | None = None

    def finish(self) -> None:
        """Await any deferred tail band exchange before reading the full tensor."""
        if self.finish_tail is not None:
            self.finish_tail()

    @property
    def bands(self) -> int:
        return int(self.packed.shape[0]) if self.packed.ndim == 4 else 1

    @property
    def world(self) -> int:
        return (
            int(self.packed.shape[1])
            if self.packed.ndim == 4
            else int(self.packed.shape[0])
        )

    @property
    def shape(self) -> torch.Size:
        if self.packed.ndim == 4:
            return torch.Size(
                (self.packed.shape[2], self.packed.shape[0] * self.packed.shape[3])
            )
        return self.packed.shape[1:]

    @property
    def device(self) -> torch.device:
        return self.packed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.packed.dtype

    def sum(self, out: torch.Tensor | None = None) -> torch.Tensor:
        self.finish()
        if self.packed.ndim == 4:
            bands, world, rows, band_h = self.packed.shape
            reduced_bands = rank_order_sum([self.packed[:, r] for r in range(world)])
            reduced = (
                reduced_bands.permute(1, 0, 2)
                .reshape(rows, bands * band_h)
                .contiguous()
            )
            if self.addend is not None:
                reduced = reduced + self.addend
            if out is not None and out.data_ptr() != reduced.data_ptr():
                out.copy_(reduced)
                return out
            return reduced
        reduced = rank_order_sum(list(self.packed.unbind(0)), out)
        if self.addend is not None:
            reduced = reduced + self.addend
            if out is not None and out.data_ptr() != reduced.data_ptr():
                out.copy_(reduced)
                return out
        return reduced


def reduce_scatter_rank_order(
    comm, input_tensor: torch.Tensor, rank: int, world: int
) -> torch.Tensor:
    """Rows ``[rank * L, (rank + 1) * L)`` of the sum over ranks of ``input_tensor``
    (contiguous, ``world * L`` rows), with the one-shot all-reduce's arithmetic: the
    unreduced exchange, then the rank-order sum (this rank's chunk read in place)."""
    return rank_order_sum(exchange_rank_order(comm, input_tensor, rank, world))


def all_reduce_rank_order(
    comm,
    input_tensor: torch.Tensor,
    rank: int,
    world: int,
    roce_comm=None,
) -> torch.Tensor:
    """The sum over ranks of ``input_tensor`` at any size, with the one-shot
    all-reduce's arithmetic: its rows (padded to a multiple of ``world``) are
    reduce-scattered in rank order, then all-gathered, which moves bits without
    arithmetic. A row has the same bits as the one-shot path would give it. The
    padding rows (zeros, TileLang's fill) are summed and gathered like the others,
    then dropped.

    ``roce_comm`` takes both steps where it can, also inside a CUDA graph. ``comm``
    is the PyNCCL fallback; None (the RoCE-only policy) refuses instead."""
    rows = input_tensor.shape[0]
    flat = input_tensor.reshape(rows, -1)
    padded = -(-rows // world) * world
    if padded != rows or not flat.is_contiguous():
        from spark_ds41.tilelang import columns

        buffer = flat.new_empty((padded, flat.shape[1]))
        buffer[:rows].copy_(flat)
        columns.zero_(buffer[rows:])
    else:
        buffer = flat
    should_rs = getattr(roce_comm, "should_reduce_scatter", None)
    if (
        roce_comm is not None
        and not getattr(roce_comm, "disabled", True)
        and callable(should_rs)
        and should_rs(buffer, 0)
    ):
        own = roce_comm.reduce_scatter(buffer, 0)
    elif comm is None:
        raise RuntimeError(
            "SparkNet RoCE-only policy cannot all-reduce "
            f"{tuple(input_tensor.shape)} {input_tensor.dtype}: no RoCE reduce-scatter"
        )
    else:
        own = reduce_scatter_rank_order(comm, buffer, rank, world)
    should_ag = getattr(roce_comm, "should_all_gather", None)
    if (
        roce_comm is not None
        and not getattr(roce_comm, "disabled", True)
        and callable(should_ag)
        and should_ag(own, 0)
    ):
        gathered = roce_comm.all_gather(own, 0)
    elif comm is None:
        raise RuntimeError(
            "SparkNet RoCE-only policy cannot all-reduce "
            f"{tuple(input_tensor.shape)} {input_tensor.dtype}: no RoCE all-gather"
        )
    else:
        gathered = torch.empty_like(buffer)
        if world == 3 and chain3_relay():
            all_gather_chain3(comm, gathered, own, rank)
        else:
            comm.all_gather(gathered, own)
    return gathered[:rows].view(input_tensor.shape)


def _send(comm, tensor: torch.Tensor, peer: int) -> None:
    if tensor.numel():
        comm.send(tensor, peer)


def _recv(comm, tensor: torch.Tensor, peer: int) -> None:
    if tensor.numel():
        comm.recv(tensor, peer)


__all__ = [
    "MAX_RANK_ORDER_WORLD",
    "RankOrderParts",
    "all_gather_chain3",
    "all_reduce_rank_order",
    "chain3_relay",
    "exchange_into",
    "exchange_rank_order",
    "rank_order_sum",
    "rank_order_sum_kernel",
    "reduce_scatter_rank_order",
]
