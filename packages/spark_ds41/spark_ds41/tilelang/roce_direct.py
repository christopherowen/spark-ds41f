# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct-to-SparkNet RDMA producer/consumer fusion helpers in TileLang.

Stage A producers (``wo_b``, ``moe_combine_v41``, and future 1-bit decode MoE
combines) write their BF16 outputs directly into the SparkNet one-shot pinned
``send[seq & 1]`` slot and ring ``roce_doorbell_anygrid`` using hardware
modulo-resetting ``atomicInc(counter, total_ctas - 1)``.

Stage B consumers (``mhc.project_streams_roce``) overlap ``Fn``, ``coef``, and
``R`` loads behind ``roce_wait_peers_anygrid``, read self from ``send[slot]``
and peers from ``recv[peer, slot]`` in strict FP32 rank order ``0..world-1``,
round once to BF16, and publish the next epoch via ``roce_tail_anygrid``.

Every kernel argument from ``SparknetDirectHandle`` is capture-invariant across
the process lifetime; ``seq = counters[0] + 1`` and ``slot = seq & 1`` are
computed dynamically on-device so CUDA graph replays toggle slots safely.

Two steps. In one step every rank sends its whole output to every peer. Where
that is a long transfer (``two_step_pays``) the producer stages the same rows cut
into one block of columns per rank, and the all-reduce takes two operations:

1. an exchange, in which each rank receives its own block from every peer;
2. a gather, in which it sends the reduced block to every peer. A small kernel
   between the producer and the consumer (``roce_block_reduce_kernel``) reduces
   the block straight into the next send slot.

The reduction is the one-step reduction, on the same inputs in the same rank
order with the same single rounding, so every element has the same bits.

The blocks are whole 128-column tiles, ``part_tiles`` to a rank, the last rank's
block the shorter one. ``rows`` rows of a block lie together, ``part_tiles * 128``
columns apart, and block ``p`` begins at ``p * rows * part_tiles * 256`` bytes.

Sliced sends. The fused expert GEMM runs for many waves, and at the end of each a few
more columns are final. It works through the blocks one at a time, the next rank's
first and its own last, and rings for each block as it completes (``sliced``), so most
of the exchange is on the wire while the kernel still runs. The other producers ring
once: their grids fit on the GPU in about one wave, so their blocks finish together.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations eagerly.

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl

# Most 5120-column BF16 rows in a 4 MiB one-shot slot (64 streams x 6 rows + copy drafts).
DIRECT_ROCE_MAX_ROWS = 409
# On 4-node ring4 topologies, 2-hop host-relayed waits use a 1-CTA waiter
# kernel (leaving 47/48 SMs free for L2 prefetch and Sinkhorn during RDMA
# flight) PDL-chained into the full 40-CTA fused consumer, so DirectRocePending
# wins from M=1 upward on both ring4 and switched topologies.
DIRECT_ROCE_RING4_MIN_ROWS = 48
DIRECT_ROCE_RING4_MIN_BYTES = DIRECT_ROCE_RING4_MIN_ROWS * 5120 * 2
_PACK_BYTES = 16

# The consumers read, and the wide producers write, whole tiles of this many columns.
TILE_COLS = 128
# Up to 16 rows the consumer is the fused-norm projection, which reduces in place.
TWO_STEP_MIN_ROWS = 17
# What the second operation must save on the busiest cable (21 us at 200 Gb/s) to
# pay for its extra kernel and its extra trip over the network.
TWO_STEP_MIN_SAVED_BYTES = 512 * 1024

DIRECT_ROCE_MODES = (False, "one-step", "two-step", True)
_MODE: bool | str = True


def configure_direct_roce(mode: bool | str) -> None:
    """Set ``additional_config["direct_roce"]`` for this process, before any kernel
    is declared: ``True`` for everything (sliced sends only where the network library
    has their counters), ``"one-step"`` for direct sends without the two-step
    all-reduce, ``"two-step"`` for two steps without sliced sends, ``False`` for none
    (the model then takes no direct send)."""
    global _MODE
    if mode not in DIRECT_ROCE_MODES:
        raise ValueError(f"direct_roce must be one of {DIRECT_ROCE_MODES}, not {mode!r}")
    _MODE = mode


_DIRECT_ROCE_ALLOWED: ContextVar[bool] = ContextVar(
    "spark_ds41_direct_roce_allowed", default=False
)


@contextlib.contextmanager
def allow_direct_roce(enabled: bool):
    """Mark whether the immediately following consumer supports ``DirectRocePending``."""
    token = _DIRECT_ROCE_ALLOWED.set(bool(enabled))
    try:
        yield
    finally:
        _DIRECT_ROCE_ALLOWED.reset(token)


def is_direct_roce_allowed() -> bool:
    """True when the enclosing layer/model forward expects a fusable consumer next."""
    return _DIRECT_ROCE_ALLOWED.get()


@dataclass(frozen=True)
class DirectRoceSpec:
    """Compile-time specialization key extracted from ``SparknetDirectHandle``."""

    world: int
    rank: int
    lanes: int
    neighbor_lanes: int
    slots: int
    flag_stride: int
    ring4: bool
    single_lane_max_bytes: int
    # Two steps: the 128-column tiles of a row, and how many of them a rank reduces.
    row_tiles: int = 0
    part_tiles: int = 0
    # A producer that rings for each block as it completes.
    sliced: bool = False


@dataclass(frozen=True)
class TwoStepHandle:
    """A ``SparknetDirectHandle`` whose operation takes two steps. It reads as the
    handle does, so producers and consumers take either."""

    base: Any
    row_tiles: int
    part_tiles: int
    sliced: bool = False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.base, name)


def two_step_part_tiles(world: int, hidden: int) -> int:
    """Tiles of a ``hidden``-column row that each rank reduces, or 0 if a row does
    not divide into a nonempty block for every rank."""
    tiles, rest = divmod(int(hidden), TILE_COLS)
    if world < 3 or rest:
        return 0
    part = -(-tiles // world)
    return part if (world - 1) * part < tiles else 0


def two_step_handle(handle: Any, hidden: int) -> TwoStepHandle | None:
    """``handle`` for two-step operations on ``hidden``-column rows, or None where
    they are switched off or impossible."""
    if handle is None or _MODE in (False, "one-step"):
        return None
    part = two_step_part_tiles(int(handle.world), hidden)
    if not part:
        return None
    return TwoStepHandle(
        base=handle,
        row_tiles=int(hidden) // TILE_COLS,
        part_tiles=part,
        sliced=_MODE is True and hasattr(handle, "slice_idx"),
    )


def two_step_saved_bytes(handle: Any, nbytes: int) -> int:
    """Bytes a second step takes off the busiest cable of an ``nbytes`` all-reduce.

    In one step a cable carries the payload once for every peer behind it; on ring4
    twice, the second time half of each opposite rank's. In two steps it carries
    2 / world of that."""
    world = int(handle.world)
    copies = 2 if handle.ring4 else int(getattr(handle, "peers_per_port", 1))
    return copies * int(nbytes) * (world - 2) // world


def two_step_pays(handle: Any, rows: int, hidden: int) -> bool:
    """Whether an all-reduce of ``rows`` rows takes two steps. It depends only on what
    every rank shares."""
    part = two_step_part_tiles(int(handle.world), hidden)
    block = rows * part * TILE_COLS * 2
    return (
        rows >= TWO_STEP_MIN_ROWS
        and part > 0
        and int(handle.world) * block <= int(handle.slot_bytes)
        and two_step_saved_bytes(handle, rows * hidden * 2) >= TWO_STEP_MIN_SAVED_BYTES
    )


def two_step_row_counts(handle: Any, hidden: int) -> list[int]:
    """The row counts whose direct all-reduce takes two steps."""
    if two_step_handle(handle, hidden) is None:
        return []
    return [
        rows
        for rows in range(1, DIRECT_ROCE_MAX_ROWS + 1)
        if two_step_pays(handle, rows, hidden)
    ]


def two_step_spec(handle: Any, hidden: int) -> "DirectRoceSpec | None":
    """The compile-time key of this topology's two-step kernels, or None if no step
    of at most ``DIRECT_ROCE_MAX_ROWS`` rows uses them."""
    if not two_step_row_counts(handle, hidden):
        return None
    return direct_spec_from_handle(two_step_handle(handle, hidden))


def staging_spec(handle: Any) -> DirectRoceSpec:
    """``direct_spec_from_handle`` for a producer that can ring for each block."""
    return replace(
        direct_spec_from_handle(handle), sliced=bool(getattr(handle, "sliced", False))
    )


def two_step_staging_spec(handle: Any, hidden: int) -> DirectRoceSpec | None:
    """``two_step_spec`` for a producer that can ring for each block."""
    if not two_step_row_counts(handle, hidden):
        return None
    return staging_spec(two_step_handle(handle, hidden))


def flag_bytes(handle: Any, rows: int, hidden: int) -> int:
    """Payload of one operation, by which a waiter knows which flags to expect."""
    part_tiles = getattr(handle, "part_tiles", 0)
    return rows * (part_tiles * TILE_COLS if part_tiles else hidden) * 2


def direct_spec_from_handle(handle: Any) -> DirectRoceSpec:
    """Build the hashable compile-time specialization key for ``handle``."""
    return DirectRoceSpec(
        world=int(handle.world),
        rank=int(handle.rank),
        lanes=int(handle.lanes),
        neighbor_lanes=int(handle.neighbor_lanes),
        slots=int(handle.slots),
        flag_stride=int(handle.flag_stride),
        ring4=bool(handle.ring4),
        single_lane_max_bytes=int(handle.single_lane_max_bytes),
        row_tiles=int(getattr(handle, "row_tiles", 0)),
        part_tiles=int(getattr(handle, "part_tiles", 0)),
    )


_ROCE_STAGE_EPILOGUE_HELPER = r"""
static __device__ __forceinline__ uint32_t tl_roce_stage_epilogue_last(
    void* counters_base_v,
    int stage_index,
    int rung_index,
    uint32_t total_ctas,
    int64_t ctrl_addr,
    uint32_t nbytes,
    uint32_t seq) {
  uint32_t* counters = reinterpret_cast<uint32_t*>(counters_base_v);
  uint32_t* stage_counter = counters + stage_index;
  uint32_t* rung = counters + rung_index;
  roce_fence_acq_rel_gpu();
  if (total_ctas > 1u) {
    const uint32_t target = total_ctas - 1u;
    const uint32_t prior = roce_atomic_inc_acq_rel_gpu_u32(stage_counter, target);
    if (prior != target) return 0u;
  }
  roce_doorbell_anygrid(
      stage_counter, 1u, roce_ptr(ctrl_addr), nbytes, seq, rung);
  return 1u;
}
"""


# Two steps: TL_PART_TILES 128-column tiles to a rank, TL_ROW_TILES to a row.
_ROCE_TWO_STEP_HELPER = r"""
// Bytes of one rank's block of ``rows`` rows.
static __device__ __forceinline__ uint32_t tl_roce_block_bytes(int rows) {
  return (uint32_t)rows * (uint32_t)(TL_PART_TILES * 256);
}

// What a producer rings with once every block is staged.
static __device__ __forceinline__ uint32_t tl_roce_exchange_bytes(int rows) {
  return tl_roce_block_bytes(rows) | ROCE_MODE_EXCHANGE;
}

// The last CTA of the block reduce: the exchange ``seq`` is consumed, so the epoch
// moves to it, and the reduced block goes out as the next operation.
static __device__ __forceinline__ uint32_t tl_roce_share_block(
    void* counters_v, int stage_index, int rung_index, uint32_t ctas,
    int64_t ctrl_addr, int rows, uint32_t seq) {
  uint32_t* counters = reinterpret_cast<uint32_t*>(counters_v);
  roce_fence_acq_rel_gpu();
  if (ctas > 1u) {
    const uint32_t prior =
        roce_atomic_inc_acq_rel_gpu_u32(counters + stage_index, ctas - 1u);
    if (prior != ctas - 1u) return 0u;
  }
  roce_st_release_gpu_u32(counters, seq);
  roce_doorbell_anygrid(counters + stage_index, 1u, roce_ptr(ctrl_addr),
                        tl_roce_block_bytes(rows), seq + 1u, counters + rung_index);
  return 1u;
}

// One 16-byte pack of the reduced rows after the gather: this rank's block is in its
// send slot, a peer's in that peer's receive slot.
static __device__ __forceinline__ roce_pack tl_roce_shared_pack(
    const void* send, const void* recv, long long slot_bytes, uint32_t seq,
    int row, int tile, int pack) {
  const int part = tile / TL_PART_TILES;
  const long long slot = (long long)(seq & 1u);
  const long long offset =
      ((long long)row * TL_PART_TILES + (tile - part * TL_PART_TILES)) * 256ll +
      (long long)pack * 16ll;
  if (part == ROCE_RANK) {
    return roce_ld_global_pack((const roce_byte*)send + slot * slot_bytes + offset);
  }
  return roce_ld_relaxed_sys_pack(
      (const roce_byte*)recv + ((long long)part * ROCE_SLOTS + slot) * slot_bytes + offset);
}

// The same rows as a dense ``[rows, hidden]`` tensor: its 16-byte pack ``index``.
static __device__ __forceinline__ void tl_roce_shared_copy(
    const void* send, const void* recv, long long slot_bytes, uint32_t seq,
    void* out, long long index) {
  const int row_packs = TL_ROW_TILES * 16;
  const int row = (int)(index / row_packs);
  const int pack = (int)(index - (long long)row * row_packs);
  roce_st_global_pack(
      (roce_byte*)out + index * 16ll,
      tl_roce_shared_pack(send, recv, slot_bytes, seq, row, pack / 16, pack % 16));
}

// roce_reduce_pair_bf16_shfl8 for rows that are already reduced: 8 lanes read one
// row's 128 columns and end with 16 contiguous elements each.
static __device__ __forceinline__ void tl_roce_shared_pair_shfl8(
    const void* send, const void* recv, long long slot_bytes, uint32_t seq,
    void* out_16bf16, int row, int tile, int lane8, int valid) {
  roce_pack p0 = {{0u, 0u, 0u, 0u}};
  roce_pack p1 = {{0u, 0u, 0u, 0u}};
  if (valid) {
    p0 = tl_roce_shared_pack(send, recv, slot_bytes, seq, row, tile, lane8);
    p1 = tl_roce_shared_pack(send, recv, slot_bytes, seq, row, tile, lane8 + 8);
  }
  const int src0 = (int)(threadIdx.x & 24u) + ((lane8 & 3) * 2);
  const int src1 = src0 + 1;
  roce_u32* dst = (roce_u32*)out_16bf16;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const roce_u32 a0 = __shfl_sync(0xFFFFFFFFu, p0.w[w], src0);
    const roce_u32 a1 = __shfl_sync(0xFFFFFFFFu, p0.w[w], src1);
    const roce_u32 b0 = __shfl_sync(0xFFFFFFFFu, p1.w[w], src0);
    const roce_u32 b1 = __shfl_sync(0xFFFFFFFFu, p1.w[w], src1);
    dst[w] = (lane8 < 4) ? a0 : b0;
    dst[4 + w] = (lane8 < 4) ? a1 : b1;
  }
}
"""


_ROCE_SLICE_HELPER = r"""
// A CTA has staged ``done`` more pieces of column tile ``tile``, which takes
// ``per_tile`` of them. Returns 1 in the one CTA that completes the last block.
static __device__ __forceinline__ uint32_t tl_roce_slice_epilogue(
    void* counters_v, int stage_index, int slice_index, int rung_index, int tile,
    uint32_t done, uint32_t per_tile, int64_t ctrl_addr, int rows, uint32_t seq) {
  uint32_t* counters = reinterpret_cast<uint32_t*>(counters_v);
  const int part = tile / TL_PART_TILES;
  const int rest = TL_ROW_TILES - part * TL_PART_TILES;
  const int tiles = rest < TL_PART_TILES ? rest : TL_PART_TILES;
  return roce_doorbell_sliced(
      counters + slice_index, part, done, per_tile * (uint32_t)tiles,
      counters + stage_index, roce_ptr(ctrl_addr), tl_roce_block_bytes(rows), seq,
      counters + rung_index);
}
"""


def render_direct_source(spec: DirectRoceSpec) -> str:
    """Render SparkNet's one-shot device header for ``spec``."""
    from sparknet.oneshot._device import render_source

    two_step = (
        f"\n#define TL_ROW_TILES {spec.row_tiles}\n"
        f"#define TL_PART_TILES {spec.part_tiles}\n" + _ROCE_TWO_STEP_HELPER
        if spec.part_tiles
        else ""
    )
    return (
        render_source(
            world_size=spec.world,
            rank=spec.rank,
            slots=spec.slots,
            flag_stride=spec.flag_stride,
            hca_count=spec.lanes,
            neighbor_lanes=spec.neighbor_lanes,
            ring4=spec.ring4,
            single_lane_max_bytes=spec.single_lane_max_bytes,
        )
        + "\n"
        + _ROCE_STAGE_EPILOGUE_HELPER
        + two_step
        + (_ROCE_SLICE_HELPER if spec.sliced else "")
    )


def staged_row_cols(spec: DirectRoceSpec, hidden: int) -> int:
    """Columns from one staged row to the next."""
    return spec.part_tiles * TILE_COLS if spec.part_tiles else hidden


def staged_block_shift(spec: DirectRoceSpec, rows, col):
    """What to add to the byte offset ``(row * staged_row_cols + col) * 2`` of a
    staged element: 0 in one step. In two steps column ``col`` belongs to block
    ``p = col // cols``, which begins ``p * rows * cols`` elements in and whose own
    first column is ``p * cols``."""
    if not spec.part_tiles:
        return 0
    cols = spec.part_tiles * TILE_COLS
    return (col // cols) * cols * (rows - 1) * 2


def own_block_row_packs(spec: DirectRoceSpec) -> int:
    """16-byte packs in one row of this rank's block; the last rank's rows are shorter."""
    own_tiles = min(spec.part_tiles, spec.row_tiles - spec.rank * spec.part_tiles)
    return own_tiles * (TILE_COLS // 8)


def own_block_pack(spec: DirectRoceSpec, index):
    """Where the ``index``-th pack this rank reduces lies in its block, in packs."""
    row_packs = own_block_row_packs(spec)
    row_stride = spec.part_tiles * (TILE_COLS // 8)
    return (index // row_packs) * row_stride + index % row_packs


def slice_order_tile(spec: DirectRoceSpec, gx, gy, others):
    """Column tile of CTA ``(gx, gy)`` in a grid of ``row_tiles`` by ``others``. CTAs
    start with ``gx`` fastest. A sliced producer instead finishes a tile's ``others``
    before the next tile, from the next rank's block round to its own."""
    if not spec.sliced:
        return gx
    first = (spec.rank + 1) % spec.world * spec.part_tiles
    return ((gy * spec.row_tiles + gx) // others + first) % spec.row_tiles


def slice_order_other(spec: DirectRoceSpec, gx, gy, others):
    """The other index of CTA ``(gx, gy)``; see ``slice_order_tile``."""
    if not spec.sliced:
        return gy
    return (gy * spec.row_tiles + gx) % others


def staged_ring_bytes(spec: DirectRoceSpec, rows, hidden: int):
    """The size word a producer's doorbell takes once every element is staged."""
    if not spec.part_tiles:
        return T.cast(rows * hidden * 2, T.uint32)
    return T.call_extern("uint32", "tl_roce_exchange_bytes", T.cast(rows, T.int32))


@T.macro
def roce_read_seq(counters):
    """Read the current epoch from ``counters[0]`` and return ``seq = epoch + 1``."""
    epoch = T.alloc_var(T.uint32)
    epoch = T.call_extern(
        "roce_ld_relaxed_gpu_u32", T.address_of(counters[0]), dtype=T.uint32
    )
    seq = T.alloc_var(T.uint32)
    seq = epoch + T.uint32(1)
    return seq


@T.macro
def roce_send_slot_offset(send_off, slot_bytes, seq):
    """Byte offset of ``send[seq & 1]`` within the SparkNet pinned region."""
    slot = T.alloc_var(T.int64)
    slot = T.cast(seq & T.uint32(1), T.int64)
    off = T.alloc_var(T.int64)
    off = T.cast(send_off, T.int64) + slot * T.cast(slot_bytes, T.int64)
    return off


@T.macro
def roce_stage_pack_from_ptr(src_ptr, region_base, send_slot_off, byte_offset):
    """Store one 16-byte pack (8 BF16 elements) from register/smem into ``send[slot]``."""
    T.call_extern(
        "roce_st_pack_from_ptr",
        src_ptr,
        T.call_extern(
            "roce_ptr",
            region_base + send_slot_off + byte_offset,
            dtype="handle",
        ),
        dtype="handle",
    )


@T.macro
def roce_stage_epilogue(
    counters,
    region_base,
    ctrl_off,
    stage_index,
    rung_index,
    total_ctas,
    nbytes,
    seq,
    tx,
):
    """Reusable Stage A epilogue: CTA barrier, GPU-scope arrival counter,
    single final-CTA ``fence.acq_rel.sys`` + NIC doorbell, and final-CTA PDL
    trigger.

    Shared by ``wo_b`` and ``moe_combine_v41`` so every direct producer keeps
    all trailing waves uncontended until the final CTA rings the NIC doorbell
    (``ctrl[0] = seq``, ``rung = seq``) and immediately triggers Stage B.
    """
    T.sync_threads()
    if tx == 0:
        if (
            T.call_extern(
                "tl_roce_stage_epilogue_last",
                T.address_of(counters[0]),
                stage_index,
                rung_index,
                T.cast(total_ctas, T.uint32),
                region_base + T.cast(ctrl_off, T.int64),
                T.cast(nbytes, T.uint32),
                seq,
                dtype=T.uint32,
            )
            != T.uint32(0)
        ):
            pdl.trigger()


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def oneshot_wait_reduce_bf16_kernel(spec: DirectRoceSpec, threads: int = 256):
    """Standalone Stage B fallback: wait for peers, rank-order BF16 reduce from
    ``send[slot]`` + ``recv[peer, slot]`` into ``out`` (in two steps: copy the reduced
    blocks), and advance ``counters[0]`` via ``roce_tail_anygrid``. Guarantees
    ``0-ULP`` parity if a ``DirectRocePending`` ever reaches a non-fused consumer."""
    source = render_direct_source(spec)
    two_step = spec.part_tiles > 0
    n_out, n_counters = T.dynamic("n_out, n_counters")

    @T.prim_func
    def roce_wait_reduce_bf16(
        out: T.Tensor((n_out,), T.int32),
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        size_packs: T.int32,
        nbytes: T.int32,
        recv_off: T.int32,
        flag_off: T.int32,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        tail_index: T.int32,
        rung_index: T.int32,
        arrival_index: T.int32,
        poller_index: T.int32,
        grid_x: T.int32,
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            T.import_source(source)
            pdl.wait()
            tx = T.get_thread_binding()
            s_leader = T.alloc_shared((1,), T.uint32)
            seq = roce_read_seq(counters)
            send_slot_off = roce_send_slot_offset(send_off, slot_bytes, seq)
            T.call_extern(
                "roce_wait_peers_anygrid",
                tx,
                T.address_of(s_leader[0]),
                T.address_of(counters[poller_index]),
                T.cast(grid_x, T.uint32),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(flag_off, T.int64),
                    dtype="handle",
                ),
                seq,
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(ctrl_off, T.int64),
                    dtype="handle",
                ),
                T.address_of(counters[rung_index]),
                T.address_of(counters[arrival_index]),
                T.cast(nbytes, T.uint32),
                dtype="handle",
            )
            T.sync_threads()
            pdl.trigger()
            index = bx * threads + tx
            stride = grid_x * threads
            count = T.max(0, (size_packs - index + stride - 1) // stride)
            for i in T.serial(count):
                pack = index + i * stride
                if two_step:
                    T.call_extern(
                        "tl_roce_shared_copy",
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(send_off, T.int64),
                            dtype="handle",
                        ),
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(recv_off, T.int64),
                            dtype="handle",
                        ),
                        T.cast(slot_bytes, T.int64),
                        seq,
                        T.address_of(out[0]),
                        T.cast(pack, T.int64),
                        dtype="handle",
                    )
                else:
                    T.call_extern(
                        "roce_reduce_pack_bf16",
                        T.call_extern(
                            "roce_ptr",
                            region_base + send_slot_off,
                            dtype="handle",
                        ),
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(recv_off, T.int64),
                            dtype="handle",
                        ),
                        T.cast(slot_bytes, T.int64),
                        seq,
                        T.address_of(out[0]),
                        T.cast(pack, T.int64) * _PACK_BYTES,
                        dtype="handle",
                    )
            T.sync_threads()
            if tx == 0:
                T.call_extern(
                    "roce_tail_anygrid",
                    T.address_of(counters[tail_index]),
                    T.cast(grid_x, T.uint32),
                    T.address_of(counters[0]),
                    seq,
                    dtype=T.uint32,
                )

    return roce_wait_reduce_bf16


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def roce_wait_only_kernel(spec: DirectRoceSpec):
    """Single-CTA Stage-B waiter for 2-hop host-relayed rings: occupies only 1 SM
    while waiting for RDMA peer flags (leaving 47/48 SMs free for L2 prefetch
    and async Sinkhorn), then PDL-triggers the full 40-CTA consumer."""
    source = render_direct_source(spec)
    threads = max(32, ((spec.world * spec.lanes + 31) // 32) * 32)
    n_counters = T.dynamic("n_counters")

    @T.prim_func
    def roce_wait_only(
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        nbytes: T.int32,
        flag_off: T.int32,
        ctrl_off: T.int32,
        rung_index: T.int32,
        arrival_index: T.int32,
        poller_index: T.int32,
    ):
        with T.Kernel(1, threads=threads):
            T.import_source(source)
            pdl.wait()
            tx = T.get_thread_binding()
            s_leader = T.alloc_shared((1,), T.uint32)
            seq = roce_read_seq(counters)
            T.call_extern(
                "roce_wait_peers_anygrid",
                tx,
                T.address_of(s_leader[0]),
                T.address_of(counters[poller_index]),
                T.cast(1, T.uint32),
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(flag_off, T.int64),
                    dtype="handle",
                ),
                seq,
                T.call_extern(
                    "roce_ptr",
                    region_base + T.cast(ctrl_off, T.int64),
                    dtype="handle",
                ),
                T.address_of(counters[rung_index]),
                T.address_of(counters[arrival_index]),
                T.cast(nbytes, T.uint32),
                dtype="handle",
            )
            T.sync_threads()
            pdl.trigger()

    return roce_wait_only


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def roce_block_reduce_kernel(
    spec: DirectRoceSpec, skip_wait: bool = False, threads: int = 256
):
    """Between the two steps: wait for every peer's copy of this rank's block, reduce
    it in rank order straight into the next send slot, and ring for the gather.

    ``skip_wait``: a ``roce_wait_only`` kernel has waited already (ring4)."""
    assert spec.part_tiles
    source = render_direct_source(spec)
    row_packs = own_block_row_packs(spec)
    row_bytes = spec.part_tiles * TILE_COLS * 2
    n_counters = T.dynamic("n_counters")

    @T.prim_func
    def roce_block_reduce(
        counters: T.Tensor((n_counters,), T.int32),
        region_base: T.int64,
        rows: T.int32,
        recv_off: T.int32,
        flag_off: T.int32,
        send_off: T.int32,
        ctrl_off: T.int32,
        slot_bytes: T.int32,
        stage_index: T.int32,
        rung_index: T.int32,
        arrival_index: T.int32,
        poller_index: T.int32,
        grid_x: T.int32,
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            T.import_source(source)
            pdl.wait()
            tx = T.get_thread_binding()
            s_leader = T.alloc_shared((1,), T.uint32)
            seq = roce_read_seq(counters)
            in_off = roce_send_slot_offset(send_off, slot_bytes, seq)
            out_off = roce_send_slot_offset(send_off, slot_bytes, seq + T.uint32(1))
            block_bytes = rows * row_bytes
            if not skip_wait:
                T.call_extern(
                    "roce_wait_peers_anygrid",
                    tx,
                    T.address_of(s_leader[0]),
                    T.address_of(counters[poller_index]),
                    T.cast(grid_x, T.uint32),
                    T.call_extern(
                        "roce_ptr",
                        region_base + T.cast(flag_off, T.int64),
                        dtype="handle",
                    ),
                    seq,
                    T.call_extern(
                        "roce_ptr",
                        region_base + T.cast(ctrl_off, T.int64),
                        dtype="handle",
                    ),
                    T.address_of(counters[rung_index]),
                    T.address_of(counters[arrival_index]),
                    T.cast(block_bytes, T.uint32),
                    dtype="handle",
                )
                T.sync_threads()
            pdl.trigger()
            index = bx * threads + tx
            stride = grid_x * threads
            count = T.max(0, (rows * row_packs - index + stride - 1) // stride)
            for i in T.serial(count):
                offset = own_block_pack(spec, index + i * stride)
                T.call_extern(
                    "roce_reduce_pack_bf16",
                    T.call_extern(
                        "roce_ptr",
                        region_base + in_off + T.cast(block_bytes * spec.rank, T.int64),
                        dtype="handle",
                    ),
                    T.call_extern(
                        "roce_ptr",
                        region_base + T.cast(recv_off, T.int64),
                        dtype="handle",
                    ),
                    T.cast(slot_bytes, T.int64),
                    seq,
                    T.call_extern("roce_ptr", region_base + out_off, dtype="handle"),
                    T.cast(offset, T.int64) * _PACK_BYTES,
                    dtype="handle",
                )
            T.sync_threads()
            if tx == 0:
                T.call_extern(
                    "tl_roce_share_block",
                    T.address_of(counters[0]),
                    stage_index,
                    rung_index,
                    T.cast(grid_x, T.uint32),
                    region_base + T.cast(ctrl_off, T.int64),
                    rows,
                    seq,
                    dtype=T.uint32,
                )

    return roce_block_reduce


@cache
def _wait_reduce_bf16(spec: DirectRoceSpec):
    return oneshot_wait_reduce_bf16_kernel(spec)


@cache
def _wait_only(spec: DirectRoceSpec):
    return roce_wait_only_kernel(spec)


@cache
def _block_reduce(spec: DirectRoceSpec, skip_wait: bool):
    return roce_block_reduce_kernel(spec, skip_wait=skip_wait)


def one_step_spec(spec: DirectRoceSpec) -> DirectRoceSpec:
    """``spec`` without its two-step layout: the key of the kernels that only wait."""
    return replace(spec, row_tiles=0, part_tiles=0, sliced=False)


def bind_one_step(spec: DirectRoceSpec) -> None:
    """Store the one-step wait-reduce kernel ``DirectRocePending`` launches itself."""
    _wait_reduce_bf16(spec)


def bind_two_step(spec: DirectRoceSpec) -> None:
    """Store the kernels ``DirectRocePending`` launches itself, once prepared."""
    if spec.ring4:
        _wait_only(one_step_spec(spec))
    _block_reduce(spec, spec.ring4)
    _wait_reduce_bf16(spec)


def launch_wait_only(handle: Any, nbytes: int) -> None:
    """Wait for every peer's flags of the operation in flight, from one CTA."""
    _wait_only(one_step_spec(direct_spec_from_handle(handle)))(
        handle.counters,
        int(handle.region_base),
        int(nbytes),
        int(handle.flag_off),
        int(handle.ctrl_off),
        int(handle.rung_idx),
        int(handle.arrival_idx),
        int(handle.poller_idx),
    )


def _launch_block_reduce(handle: Any, rows: int, hidden: int) -> None:
    spec = direct_spec_from_handle(handle)
    if spec.ring4:
        # As before the consumer: a two-hop wait holds one SM, not the grid's.
        launch_wait_only(handle, flag_bytes(handle, rows, hidden))
    packs = rows * own_block_row_packs(spec)
    _block_reduce(spec, spec.ring4)(
        handle.counters,
        int(handle.region_base),
        int(rows),
        int(handle.recv_off),
        int(handle.flag_off),
        int(handle.send_off),
        int(handle.ctrl_off),
        int(handle.slot_bytes),
        int(handle.stage_idx),
        int(handle.rung_idx),
        int(handle.arrival_idx),
        int(handle.poller_idx),
        min(48, max(1, (packs + 255) // 256)),
    )


@dataclass(frozen=True)
class DirectRocePending:
    """In-flight direct-to-SparkNet all-reduce staged by a Stage A producer.

    ``mhc.pre`` / ``mhc.post_pre`` consumes this token directly inside
    ``project_streams_roce`` (zero intermediate tensor, RDMA overlapped with
    ``Fn``/``coef``/``R`` loads). Any non-fused consumer can call
    ``materialize()`` to complete the collective bit-identically and advance
    ``counters[0]``.
    """

    handle: Any
    rows: int
    hidden: int
    device: torch.device
    dtype: torch.dtype = torch.bfloat16
    comm: Any = None
    shape: tuple[int, ...] = ()

    @classmethod
    def staged(cls, *, handle: Any, rows: int, hidden: int, **fields: Any):
        """The all-reduce whose producer has just been launched. In two steps this
        launches the block reduce; call it after whatever should start beside the
        exchange (the weight prefetch waits for what the stream holds so far)."""
        if getattr(handle, "part_tiles", 0):
            _launch_block_reduce(handle, rows, hidden)
        return cls(handle=handle, rows=rows, hidden=hidden, **fields)

    @property
    def flag_bytes(self) -> int:
        """Payload of the operation the consumer waits for."""
        return flag_bytes(self.handle, self.rows, self.hidden)

    @property
    def ndim(self) -> int:
        return len(self.shape) if self.shape else 2

    def materialize(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Complete the in-flight direct collective into a contiguous BF16 tensor."""
        target_shape = self.shape if self.shape else (self.rows, self.hidden)
        if out is None:
            out = torch.empty(target_shape, dtype=self.dtype, device=self.device)
        nbytes = self.rows * self.hidden * 2
        size_packs = nbytes // _PACK_BYTES
        grid_x = min(48, max(1, (size_packs + 255) // 256))
        h = self.handle
        spec = direct_spec_from_handle(h)
        _wait_reduce_bf16(spec)(
            out.reshape(-1).view(torch.int32),
            h.counters,
            int(h.region_base),
            int(size_packs),
            int(self.flag_bytes),
            int(h.recv_off),
            int(h.flag_off),
            int(h.send_off),
            int(h.ctrl_off),
            int(h.slot_bytes),
            int(h.tail_idx),
            int(h.rung_idx),
            int(h.arrival_idx),
            int(h.poller_idx),
            int(grid_x),
        )
        if self.comm is not None and hasattr(self.comm, "finish_direct_op"):
            self.comm.finish_direct_op()
        return out


def tp_roce_comm():
    """Return the active TP group's ``SparknetOneShotAllReduce`` adapter, or None."""
    try:
        from vllm.distributed import get_tp_group, model_parallel_is_initialized

        if not model_parallel_is_initialized():
            return None
        group = get_tp_group()
        if group.world_size <= 1:
            return None
        dev_comm = getattr(group, "device_communicator", None)
    except Exception:  # noqa: BLE001
        return None
    if dev_comm is None:
        return None
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", False):
        return None
    return roce_comm


def tp_direct_handle():
    """Return the TP group's capture-invariant ``SparknetDirectHandle``, or None."""
    comm = tp_roce_comm()
    if comm is None:
        return None
    fn = getattr(comm, "direct_handle", None)
    if not callable(fn):
        return None
    return fn()


def prepare_direct_roce(
    rows: int, hidden: int, *, one_step: bool = True
) -> tuple[Any, Any]:
    """Choose one step or two for an all-reduce of ``rows`` BF16 rows and prepare
    stream ordering for it: ``(comm, handle)``, or ``(None, None)`` where it takes no
    direct send. ``one_step=False``: the producer has no one-step kernel this wide."""
    comm = tp_roce_comm()
    if comm is None:
        return None, None
    fn = getattr(comm, "prepare_direct_op", None)
    if not callable(fn):
        return None, None
    nbytes = int(rows) * int(hidden) * 2
    handle_fn = getattr(comm, "direct_handle", None)
    if callable(handle_fn):
        cached = handle_fn()
        if cached is not None:
            two_step = two_step_handle(cached, hidden)
            if two_step is not None and two_step_pays(cached, rows, hidden):
                if fn(flag_bytes(two_step, rows, hidden)) is None:
                    return None, None
                return comm, two_step
            if (
                bool(getattr(cached, "ring4", False))
                and nbytes < DIRECT_ROCE_RING4_MIN_BYTES
            ):
                return None, None
    if not one_step:
        return None, None
    handle = fn(nbytes)
    if handle is None:
        return None, None
    return comm, handle


__all__ = [
    "DIRECT_ROCE_MAX_ROWS",
    "TILE_COLS",
    "DirectRocePending",
    "DirectRoceSpec",
    "TwoStepHandle",
    "allow_direct_roce",
    "bind_one_step",
    "bind_two_step",
    "configure_direct_roce",
    "direct_spec_from_handle",
    "is_direct_roce_allowed",
    "launch_wait_only",
    "one_step_spec",
    "oneshot_wait_reduce_bf16_kernel",
    "prepare_direct_roce",
    "render_direct_source",
    "roce_block_reduce_kernel",
    "roce_read_seq",
    "roce_send_slot_offset",
    "roce_stage_epilogue",
    "roce_stage_pack_from_ptr",
    "roce_wait_only_kernel",
    "slice_order_other",
    "slice_order_tile",
    "staged_block_shift",
    "staged_ring_bytes",
    "staged_row_cols",
    "staging_spec",
    "tp_direct_handle",
    "tp_roce_comm",
    "two_step_handle",
    "two_step_pays",
    "two_step_row_counts",
    "two_step_spec",
    "two_step_staging_spec",
]
