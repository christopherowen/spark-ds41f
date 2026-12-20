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
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations eagerly.

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import pdl

DIRECT_ROCE_MAX_ROWS = 192
# On 4-node ring4 topologies, 2-hop host-relayed waits use a 1-CTA waiter
# kernel (leaving 47/48 SMs free for L2 prefetch and Sinkhorn during RDMA
# flight) PDL-chained into the full 40-CTA fused consumer, so DirectRocePending
# wins from M=1 upward on both ring4 and switched topologies.
DIRECT_ROCE_RING4_MIN_ROWS = 48
DIRECT_ROCE_RING4_MIN_BYTES = DIRECT_ROCE_RING4_MIN_ROWS * 5120 * 2
_PACK_BYTES = 16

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


def render_direct_source(spec: DirectRoceSpec) -> str:
    """Render SparkNet's one-shot device header for ``spec``."""
    from sparknet.oneshot._device import render_source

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
    )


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
    ``send[slot]`` + ``recv[peer, slot]`` into ``out``, and advance ``counters[0]``
    via ``roce_tail_anygrid``. Guarantees ``0-ULP`` parity if a ``DirectRocePending``
    ever reaches a non-fused consumer."""
    source = render_direct_source(spec)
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


@cache
def _wait_reduce_bf16(spec: DirectRoceSpec):
    return oneshot_wait_reduce_bf16_kernel(spec)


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
            int(nbytes),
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


def prepare_direct_roce(nbytes: int) -> tuple[Any, Any]:
    """Validate ``nbytes`` and prepare stream ordering for a fused direct op."""
    comm = tp_roce_comm()
    if comm is None:
        return None, None
    handle_fn = getattr(comm, "direct_handle", None)
    if callable(handle_fn):
        cached = handle_fn()
        if (
            cached is not None
            and bool(getattr(cached, "ring4", False))
            and int(nbytes) < DIRECT_ROCE_RING4_MIN_BYTES
        ):
            return None, None
    fn = getattr(comm, "prepare_direct_op", None)
    if not callable(fn):
        return None, None
    handle = fn(int(nbytes))
    if handle is None:
        return None, None
    return comm, handle


__all__ = [
    "DIRECT_ROCE_MAX_ROWS",
    "DirectRocePending",
    "DirectRoceSpec",
    "allow_direct_roce",
    "direct_spec_from_handle",
    "is_direct_roce_allowed",
    "oneshot_wait_reduce_bf16_kernel",
    "prepare_direct_roce",
    "render_direct_source",
    "roce_read_seq",
    "roce_send_slot_offset",
    "roce_stage_epilogue",
    "roce_stage_pack_from_ptr",
    "roce_wait_only_kernel",
    "tp_direct_handle",
    "tp_roce_comm",
]
