# SPDX-License-Identifier: Apache-2.0
"""Worker-side Gen5 NVMe io_uring KV cache transfer engine.

Wraps the native C99 ``_kv_uring`` extension (``O_DIRECT`` + ``io_uring``
``READ_FIXED``/``WRITE_FIXED`` + ``cudaHostRegister`` 32 MiB pinned bounce ring)
on Linux/DGX Spark, and provides a bit-identical pure-Python ``pread``/``pwrite``
backend with the exact same 64-byte CRC32C integrity trailer for host-only unit
testing on macOS/CPU.
"""

from __future__ import annotations

import array
import ctypes
import os
import struct
import sys
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)

from spark_ds41.kv_offload.end_transfers import END_JOBS, EndTransfers
from spark_ds41.kv_offload.spec import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_READ_QD,
    DEFAULT_WRITE_QD,
    DS41_G0_BLOCK_BYTES,
    DS41_G0_INDEX_PAYLOAD_BYTES,
    DS41_G0_INDEX_SEG0_LEN,
    DS41_G0_INDEX_SEG0_OFF,
    DS41_G0_INDEX_SEG1_LEN,
    DS41_G0_INDEX_SEG1_OFF,
    DS41_G0_INDEX_SLAB_BYTES,
    DS41_G0_MAIN_SEG0_LEN,
    DS41_G0_MAIN_SEG0_OFF,
    DS41_G0_MAIN_SEG1_LEN,
    DS41_G0_MAIN_SEG1_OFF,
    PAGE_ALIGN_BYTES,
    NVMeLoadStoreSpec,
    align_up,
)

MAX_PORTABLE_COALESCE_SLABS = 16
COTENANT_MAX_WRITE_EXTENT_BYTES = 1024 * 1024
DEFAULT_MAX_DEFERRED_STORE_BLOCKS = 128

SEG_MODE_FULL = 0
SEG_MODE_PACKED_2SEG = 1
SEG_MODE_SCATTER_2SEG = 2


def _begin_inflight_store_d2h() -> Any:
    try:
        from vllm.utils.inflight_d2h import begin_inflight_d2h
    except ImportError:
        return None
    return begin_inflight_d2h()


def extract_selected_gpu_block_ids(
    block_table: Any,
    req_id_per_token: Any,
    raw_indices: Any,
    states_per_block: int,
    *,
    row_lo: int = 0,
    row_hi: int | None = None,
) -> list[int]:
    """Compute unique physical Group-0 ``block_table`` IDs referenced by
    ``raw_indices[row_lo:row_hi]`` (e.g. ``topk_indices_buffer`` with
    ``states_per_block=128`` or ``L20._candidates`` with ``states_per_block=32``).

    Works on both PyTorch CUDA/CPU tensors and plain Python/array sequences.
    """
    div = max(1, int(states_per_block))
    if hasattr(raw_indices, "shape") and hasattr(raw_indices, "device"):
        import torch

        hi = int(raw_indices.shape[0]) if row_hi is None else int(row_hi)
        lo = max(0, int(row_lo))
        if hi <= lo or int(block_table.numel()) == 0:
            return []
        idx_slice = raw_indices[lo:hi]
        if int(idx_slice.numel()) == 0:
            return []
        req_rows = req_id_per_token[lo:hi].to(torch.long)
        valid_req = (req_rows >= 0) & (req_rows < block_table.shape[0])
        safe_reqs = torch.where(valid_req, req_rows, 0).unsqueeze(1)
        valid = (idx_slice >= 0) & valid_req.unsqueeze(1)
        if (div & (div - 1)) == 0:
            shift = div.bit_length() - 1
            cols = torch.where(valid, idx_slice >> shift, 0)
        else:
            cols = torch.where(
                valid,
                torch.div(idx_slice, div, rounding_mode="floor"),
                0,
            )
        max_col = int(block_table.shape[1])
        valid = valid & (cols < max_col)
        safe_cols = torch.where(valid, cols, 0).to(torch.long)
        phys = block_table[safe_reqs.expand_as(safe_cols), safe_cols]
        uniq = torch.unique(torch.where(valid, phys, -1))
        return [int(b) for b in uniq.detach().cpu().tolist() if int(b) >= 0]

    hi = len(raw_indices) if row_hi is None else min(len(raw_indices), int(row_hi))
    lo = max(0, int(row_lo))
    selected: set[int] = set()
    num_bt_reqs = len(block_table)
    for r in range(lo, hi):
        req_idx = int(req_id_per_token[r])
        if req_idx < 0 or req_idx >= num_bt_reqs:
            continue
        bt_row = block_table[req_idx]
        row_len = len(bt_row)
        for val in raw_indices[r]:
            iv = int(val)
            if iv < 0:
                continue
            col = iv // div
            if 0 <= col < row_len:
                blk = int(bt_row[col])
                if blk >= 0:
                    selected.add(blk)
    return sorted(selected)


def _if_imported(module: str, name: str) -> Any:
    """``name`` of ``module``, or None as long as nothing has imported the module.

    The two questions below are asked on a transfer's own thread. A module that nobody
    imported has no reads under way, and importing it there can take minutes: the import
    gives up the interpreter's lock at every file it touches, and beside a caller that
    polls without a pause it gets the lock back only after a whole switch interval."""
    return getattr(sys.modules.get(module), name, None)


def _default_expert_io_busy() -> bool:
    """Return True when expert_slots or Disk Engram NVMe demand reads are active."""
    for owner in (
        _if_imported("spark_ds41.expert_slots.cache", "GlobalExpertSlotPool"),
        _if_imported("spark_ds41.engram_rows.rows", "EngramDiskRows"),
    ):
        try:
            fn = getattr(owner, "has_active_demand_io", None)
            if callable(fn) and bool(fn()):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _default_cotenant_active() -> tuple[bool, bool]:
    """Return ``(expert_pool_active, disk_engram_active)`` on this worker rank."""
    pool = _if_imported("spark_ds41.expert_slots.cache", "GlobalExpertSlotPool")
    rows = _if_imported("spark_ds41.engram_rows.rows", "EngramDiskRows")
    try:
        expert_active = pool is not None and pool.get_active_pool() is not None
    except Exception:  # noqa: BLE001
        expert_active = False
    try:
        engram_active = rows is not None and bool(rows.has_active_readers())
    except Exception:  # noqa: BLE001
        engram_active = False
    return expert_active, engram_active


def compute_cotenant_write_limits(
    write_qd: int,
    slab_bytes: int,
    *,
    expert_active: bool,
    engram_active: bool,
    demand_active: bool = False,
    max_extent_slabs_default: int = MAX_PORTABLE_COALESCE_SLABS,
) -> tuple[int, int]:
    """Return ``(effective_write_qd, max_extent_slabs)`` mirroring ``_kv_uring.c``."""
    eff_qd = max(1, int(write_qd))
    max_run = max(1, int(max_extent_slabs_default))
    if expert_active or engram_active or demand_active:
        cap_qd = 1 if ((expert_active and engram_active) or demand_active) else 2
        eff_qd = min(eff_qd, cap_qd)
        extent_slabs = max(1, COTENANT_MAX_WRITE_EXTENT_BYTES // max(1, int(slab_bytes)))
        max_run = min(max_run, extent_slabs)
    return eff_qd, max_run


def _native_expert_demand_flag_ptr() -> int:
    """Return the C address of ``_reader.c``'s atomic demand-I/O flag (0 if unused)."""
    try:
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
    except Exception:  # noqa: BLE001
        return 0
    pool = GlobalExpertSlotPool.get_active_pool()
    if pool is None:
        return 0
    mod = getattr(pool, "_mod", None)
    fn = getattr(mod, "demand_io_flag_ptr", None) if mod is not None else None
    return int(fn()) if callable(fn) else 0


def _native_engram_demand_flag_ptr() -> int:
    """Return the C address of ``engram_rows/_reader.c``'s atomic demand-I/O flag."""
    try:
        from spark_ds41.engram_rows import _native as engram_native
    except Exception:  # noqa: BLE001
        return 0
    try:
        mod = engram_native.load()
    except Exception:  # noqa: BLE001
        return 0
    fn = getattr(mod, "demand_io_flag_ptr", None)
    return int(fn()) if callable(fn) else 0


def _native_engram_active_flag_ptr() -> int:
    """Return the C address of ``engram_rows/_reader.c``'s active-reader count."""
    try:
        from spark_ds41.engram_rows import _native as engram_native
    except Exception:  # noqa: BLE001
        return 0
    try:
        mod = engram_native.load()
    except Exception:  # noqa: BLE001
        return 0
    fn = getattr(mod, "active_readers_flag_ptr", None)
    return int(fn()) if callable(fn) else 0

# 64-byte integrity trailer placed at the end of each 4 KiB-aligned NVMe slab.
# Layout matches ``kv_slab_trailer_t`` in ``_kv_uring.c`` byte-for-byte.
TRAILER_MAGIC = 0x53504B5634315F31  # "SPKV41_1"
TRAILER_STRUCT = struct.Struct("<QQQQIIII16s")
assert TRAILER_STRUCT.size == 64


def pack_slab_trailer(
    boot_epoch: int,
    generation: int,
    key_hash64: int,
    slot_id: int,
    payload_bytes: int,
    crc32_val: int,
    flags: int = 1,
) -> bytes:
    return TRAILER_STRUCT.pack(
        TRAILER_MAGIC,
        boot_epoch & 0xFFFFFFFFFFFFFFFF,
        generation & 0xFFFFFFFFFFFFFFFF,
        key_hash64 & 0xFFFFFFFFFFFFFFFF,
        slot_id & 0xFFFFFFFF,
        payload_bytes & 0xFFFFFFFF,
        crc32_val & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        b"\x00" * 16,
    )


def verify_slab_trailer(
    trailer_bytes: bytes,
    *,
    expected_boot_epoch: int,
    expected_generation: int,
    expected_key_hash64: int,
    expected_slot_id: int,
    expected_payload_bytes: int,
    payload: bytes | memoryview | None = None,
    verify_crc: bool = True,
) -> bool:
    if len(trailer_bytes) != TRAILER_STRUCT.size:
        return False
    (
        magic,
        boot_epoch,
        generation,
        key_hash64,
        slot_id,
        payload_bytes,
        crc32_val,
        flags,
        _reserved,
    ) = TRAILER_STRUCT.unpack(trailer_bytes)
    if (
        magic != TRAILER_MAGIC
        or boot_epoch != (expected_boot_epoch & 0xFFFFFFFFFFFFFFFF)
        or generation != (expected_generation & 0xFFFFFFFFFFFFFFFF)
        or key_hash64 != (expected_key_hash64 & 0xFFFFFFFFFFFFFFFF)
        or slot_id != (expected_slot_id & 0xFFFFFFFF)
        or payload_bytes != (expected_payload_bytes & 0xFFFFFFFF)
    ):
        return False
    if verify_crc:
        if (flags & 1) == 0:
            return False
        if payload is not None:
            actual = zlib.crc32(payload) & 0xFFFFFFFF
            if actual != crc32_val:
                return False
    return True


class _PortableRingEngine:
    """Host-memory fallback backend (macOS / CPU CI) implementing the exact
    same slab layout, trailer format, and async completion semantics as
    ``_kv_uring.c``."""

    def __init__(
        self,
        ring_path: str,
        num_slots: int,
        payload_bytes: int,
        slab_bytes: int,
        boot_epoch: int,
        verify_crc: bool,
        *,
        write_qd: int = DEFAULT_WRITE_QD,
        cotenant_active_fn: Callable[[], tuple[bool, bool]] | None = None,
        demand_active_fn: Callable[[], bool] | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(ring_path)), exist_ok=True)
        self._fd = os.open(ring_path, os.O_RDWR | os.O_CREAT, 0o600)
        os.ftruncate(self._fd, num_slots * slab_bytes)
        self._num_slots = num_slots
        self._payload_bytes = payload_bytes
        self._slab_bytes = slab_bytes
        self._boot_epoch = boot_epoch & 0xFFFFFFFFFFFFFFFF
        self._verify_crc = verify_crc
        self._write_qd = max(1, int(write_qd))
        self._cotenant_active_fn = (
            cotenant_active_fn if cotenant_active_fn is not None else _default_cotenant_active
        )
        self._demand_active_fn = (
            demand_active_fn if demand_active_fn is not None else _default_expert_io_busy
        )
        self._pad_zero = b"\x00" * (slab_bytes - payload_bytes - TRAILER_STRUCT.size)
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kv-nvme-sim")
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[Future[tuple[bool, int]], float]] = {}
        self._completed: deque[TransferResult] = deque()
        self._waiting_callers: int = 0
        self.io_syscalls: int = 0
        self.max_observed_write_extent_bytes: int = 0
        self.last_effective_write_qd: int = self._write_qd

    def effective_write_limits(self) -> tuple[int, int]:
        expert_active, engram_active = self._cotenant_active_fn()
        demand_active = bool(self._demand_active_fn())
        return compute_cotenant_write_limits(
            self._write_qd,
            self._slab_bytes,
            expert_active=expert_active,
            engram_active=engram_active,
            demand_active=demand_active,
            max_extent_slabs_default=MAX_PORTABLE_COALESCE_SLABS,
        )

    def _valid_block_size(
        self,
        sz: int,
        seg_mode: int,
        seg0_off: int,
        seg0_len: int,
        seg1_off: int,
        seg1_len: int,
    ) -> bool:
        if seg_mode == SEG_MODE_FULL:
            return sz == self._payload_bytes
        min_span = seg0_off + seg0_len
        if seg1_len > 0:
            min_span = max(min_span, seg1_off + seg1_len)
        return sz >= min_span

    def submit(
        self,
        job_id: int,
        is_store: bool,
        ptrs: Any,
        sizes: Any,
        slot_ids: Any,
        generations: Any,
        key_hashes: Any,
        *,
        expedited: bool = False,
        cuda_event_handle: int = 0,
        seg_mode: int = SEG_MODE_FULL,
        seg0_off: int = 0,
        seg0_len: int = 0,
        seg1_off: int = 0,
        seg1_len: int = 0,
    ) -> bool:
        del expedited, cuda_event_handle
        seg_mode = int(seg_mode)
        seg0_off = int(seg0_off)
        seg0_len = int(seg0_len)
        seg1_off = int(seg1_off)
        seg1_len = int(seg1_len)
        if seg_mode == SEG_MODE_FULL:
            if (seg0_off, seg0_len, seg1_off, seg1_len) != (0, 0, 0, 0):
                raise ValueError("SEG_MODE_FULL requires zero segment offsets/lengths")
        elif seg_mode == SEG_MODE_PACKED_2SEG:
            if seg0_len < 0 or seg1_len < 0 or seg0_len + seg1_len != self._payload_bytes:
                raise ValueError("SEG_MODE_PACKED_2SEG lengths must sum to payload_bytes")
        elif seg_mode == SEG_MODE_SCATTER_2SEG:
            if (
                is_store
                or (seg0_len <= 0 and seg1_len <= 0)
                or seg0_off < 0
                or seg1_off < 0
                or seg0_off + seg0_len > self._payload_bytes
                or seg1_off + seg1_len > self._payload_bytes
            ):
                raise ValueError("Invalid SEG_MODE_SCATTER_2SEG bounds")
        else:
            raise ValueError(f"Unsupported seg_mode={seg_mode}")

        ptrs_copy = array.array("Q", (int(x) for x in ptrs))
        sizes_copy = array.array("Q", (int(x) for x in sizes))
        slots_copy = array.array("i", (int(x) for x in slot_ids))
        gens_copy = array.array("Q", (int(x) for x in generations))
        hashes_copy = array.array("Q", (int(x) for x in key_hashes))
        start = time.perf_counter()

        def _run() -> tuple[bool, int]:
            total = 0
            count = len(ptrs_copy)
            idx = 0
            syscalls = 0
            max_write_extent = 0
            last_eff_qd = self._write_qd
            try:
                while idx < count:
                    n0 = int(sizes_copy[idx])
                    s0 = int(slots_copy[idx])
                    if (
                        not self._valid_block_size(
                            n0, seg_mode, seg0_off, seg0_len, seg1_off, seg1_len
                        )
                        or s0 < 0
                        or s0 >= self._num_slots
                    ):
                        return False, total
                    max_coalesce = MAX_PORTABLE_COALESCE_SLABS
                    if is_store:
                        with self._lock:
                            has_waiter = self._waiting_callers > 0
                        if not has_waiter and self._demand_active_fn():
                            hold_deadline = time.monotonic() + 0.050
                            while time.monotonic() < hold_deadline:
                                with self._lock:
                                    if self._waiting_callers > 0:
                                        break
                                if not self._demand_active_fn():
                                    break
                                time.sleep(0.0002)
                        eff_qd, max_coalesce = self.effective_write_limits()
                        if not has_waiter and self._demand_active_fn():
                            eff_qd = 1
                            max_coalesce = 1
                        last_eff_qd = eff_qd
                    # Coalesce contiguous forward disk slot runs up to max_coalesce slabs.
                    run = 1
                    while (
                        run < max_coalesce
                        and (idx + run) < count
                        and self._valid_block_size(
                            int(sizes_copy[idx + run]),
                            seg_mode,
                            seg0_off,
                            seg0_len,
                            seg1_off,
                            seg1_len,
                        )
                        and int(slots_copy[idx + run]) == s0 + run
                        and 0 <= (s0 + run) < self._num_slots
                    ):
                        run += 1

                    offset = s0 * self._slab_bytes
                    span_bytes = run * self._slab_bytes
                    if is_store:
                        parts: list[bytes] = []
                        for r in range(run):
                            j = idx + r
                            s = int(slots_copy[j])
                            base_ptr = int(ptrs_copy[j])
                            if seg_mode == SEG_MODE_FULL:
                                buf = ctypes.string_at(base_ptr, self._payload_bytes)
                            else:
                                b0 = (
                                    ctypes.string_at(base_ptr + seg0_off, seg0_len)
                                    if seg0_len > 0
                                    else b""
                                )
                                b1 = (
                                    ctypes.string_at(base_ptr + seg1_off, seg1_len)
                                    if seg1_len > 0
                                    else b""
                                )
                                buf = b0 + b1
                            crc = (
                                (zlib.crc32(buf) & 0xFFFFFFFF)
                                if self._verify_crc
                                else 0
                            )
                            trailer = pack_slab_trailer(
                                self._boot_epoch,
                                int(gens_copy[j]),
                                int(hashes_copy[j]),
                                s,
                                self._payload_bytes,
                                crc,
                                flags=1 if self._verify_crc else 0,
                            )
                            parts.append(buf + self._pad_zero + trailer)
                        extent = b"".join(parts) if run > 1 else parts[0]
                        written = os.pwrite(self._fd, extent, offset)
                        syscalls += 1
                        if span_bytes > max_write_extent:
                            max_write_extent = span_bytes
                        if written != span_bytes:
                            return False, total
                        total += run * self._payload_bytes
                    else:
                        extent = os.pread(self._fd, span_bytes, offset)
                        syscalls += 1
                        if len(extent) != span_bytes:
                            return False, total
                        mv_all = memoryview(extent)
                        for r in range(run):
                            j = idx + r
                            s = int(slots_copy[j])
                            base_ptr = int(ptrs_copy[j])
                            slab_mv = mv_all[
                                r * self._slab_bytes : (r + 1) * self._slab_bytes
                            ]
                            payload = slab_mv[: self._payload_bytes]
                            trailer = bytes(slab_mv[-TRAILER_STRUCT.size :])
                            if not verify_slab_trailer(
                                trailer,
                                expected_boot_epoch=self._boot_epoch,
                                expected_generation=int(gens_copy[j]),
                                expected_key_hash64=int(hashes_copy[j]),
                                expected_slot_id=s,
                                expected_payload_bytes=self._payload_bytes,
                                payload=payload,
                                verify_crc=self._verify_crc,
                            ):
                                return False, total
                            if seg_mode == SEG_MODE_FULL:
                                ctypes.memmove(
                                    base_ptr, bytes(payload), self._payload_bytes
                                )
                                total += self._payload_bytes
                            elif seg_mode == SEG_MODE_PACKED_2SEG:
                                if seg0_len > 0:
                                    ctypes.memmove(
                                        base_ptr + seg0_off,
                                        bytes(payload[:seg0_len]),
                                        seg0_len,
                                    )
                                if seg1_len > 0:
                                    ctypes.memmove(
                                        base_ptr + seg1_off,
                                        bytes(payload[seg0_len : seg0_len + seg1_len]),
                                        seg1_len,
                                    )
                                total += seg0_len + seg1_len
                            else:
                                if seg0_len > 0:
                                    ctypes.memmove(
                                        base_ptr + seg0_off,
                                        bytes(payload[seg0_off : seg0_off + seg0_len]),
                                        seg0_len,
                                    )
                                if seg1_len > 0:
                                    ctypes.memmove(
                                        base_ptr + seg1_off,
                                        bytes(payload[seg1_off : seg1_off + seg1_len]),
                                        seg1_len,
                                    )
                                total += seg0_len + seg1_len
                    idx += run
                return True, total
            except OSError:
                return False, total
            finally:
                with self._lock:
                    self.io_syscalls += syscalls
                    if max_write_extent > self.max_observed_write_extent_bytes:
                        self.max_observed_write_extent_bytes = max_write_extent
                    if is_store:
                        self.last_effective_write_qd = last_eff_qd

        fut = self._pool.submit(_run)
        with self._lock:
            self._pending[job_id] = (fut, start)
        return True

    def poll_finished(self) -> list[TransferResult]:
        done_ids: list[int] = []
        results: list[TransferResult] = []
        with self._lock:
            for job_id, (fut, start) in self._pending.items():
                if fut.done():
                    done_ids.append(job_id)
                    ok, nbytes = fut.result()
                    results.append(
                        TransferResult(
                            job_id=job_id,
                            success=ok,
                            transfer_size=nbytes,
                            transfer_time=time.perf_counter() - start,
                        )
                    )
            for job_id in done_ids:
                del self._pending[job_id]
            while self._completed:
                results.append(self._completed.popleft())
        return results

    def wait(self, job_ids: set[int]) -> None:
        targets: list[tuple[int, Future[tuple[bool, int]], float]] = []
        with self._lock:
            self._waiting_callers += 1
            for jid in job_ids:
                entry = self._pending.pop(jid, None)
                if entry is not None:
                    targets.append((jid, entry[0], entry[1]))
        finished: list[TransferResult] = []
        try:
            for jid, fut, start in targets:
                ok, nbytes = fut.result()
                finished.append(
                    TransferResult(
                        job_id=jid,
                        success=ok,
                        transfer_size=nbytes,
                        transfer_time=time.perf_counter() - start,
                    )
                )
        finally:
            with self._lock:
                self._waiting_callers = max(0, self._waiting_callers - 1)
                if finished:
                    self._completed.extend(finished)

    def close(self) -> None:
        try:
            self._pool.shutdown(wait=True)
        finally:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1


def _as_packed_bytes(values: Any, typecode: str) -> bytes:
    """Return contiguous little-endian bytes for uint64 ('Q') or int32 ('i')."""
    if isinstance(values, array.array) and values.typecode == typecode:
        return values.tobytes()
    try:
        import numpy as np

        dtype = np.uint64 if typecode == "Q" else np.int32
        arr = np.ascontiguousarray(values, dtype=dtype)
        return arr.tobytes()
    except ImportError:
        return array.array(typecode, (int(x) for x in values)).tobytes()


@dataclass(slots=True)
class _NativeEngineAdapter:
    """Thin Python wrapper around the C99 ``_kv_uring`` capsule."""

    module: Any
    handle: Any

    def submit(
        self,
        job_id: int,
        is_store: bool,
        ptrs: Any,
        sizes: Any,
        slot_ids: Any,
        generations: Any,
        key_hashes: Any,
        *,
        expedited: bool = False,
        cuda_event_handle: int = 0,
        seg_mode: int = SEG_MODE_FULL,
        seg0_off: int = 0,
        seg0_len: int = 0,
        seg1_off: int = 0,
        seg1_len: int = 0,
    ) -> bool:
        base_args = (
            self.handle,
            int(job_id),
            bool(is_store),
            _as_packed_bytes(ptrs, "Q"),
            _as_packed_bytes(sizes, "Q"),
            _as_packed_bytes(slot_ids, "i"),
            _as_packed_bytes(generations, "Q"),
            _as_packed_bytes(key_hashes, "Q"),
            bool(expedited),
            int(cuda_event_handle),
        )
        if int(seg_mode) != SEG_MODE_FULL:
            return bool(
                self.module.submit_job(
                    *base_args,
                    int(seg_mode),
                    int(seg0_off),
                    int(seg0_len),
                    int(seg1_off),
                    int(seg1_len),
                )
            )
        return bool(self.module.submit_job(*base_args))

    def poll_finished(self) -> list[TransferResult]:
        raw = self.module.poll_finished(self.handle)
        return [
            TransferResult(
                job_id=int(jid),
                success=bool(ok),
                transfer_size=int(nbytes),
                transfer_time=float(elapsed_ns) * 1e-9,
            )
            for jid, ok, nbytes, elapsed_ns in raw
        ]

    def wait(self, job_ids: set[int]) -> None:
        if job_ids:
            self.module.wait_jobs(self.handle, [int(j) for j in job_ids])

    def set_expert_demand_flag(self, flag_ptr: int) -> bool:
        fn = getattr(self.module, "set_expert_demand_flag", None)
        if not callable(fn):
            return False
        fn(self.handle, int(flag_ptr))
        return True

    def set_engram_demand_flag(self, flag_ptr: int) -> bool:
        fn = getattr(self.module, "set_engram_demand_flag", None)
        if not callable(fn):
            return False
        fn(self.handle, int(flag_ptr))
        return True

    def set_engram_active_flag(self, flag_ptr: int) -> bool:
        fn = getattr(self.module, "set_engram_active_flag", None)
        if not callable(fn):
            return False
        fn(self.handle, int(flag_ptr))
        return True

    def set_cotenant_flags(
        self, expert_active: bool, engram_active: bool
    ) -> bool:
        fn = getattr(self.module, "set_cotenant_flags", None)
        if not callable(fn):
            return False
        fn(self.handle, bool(expert_active), bool(engram_active))
        return True

    def close(self) -> None:
        self.module.close(self.handle)


def stream_handle(stream: Any) -> int:
    """The handle to order a transfer after ``stream``. The default stream's own
    handle is 0, which the engine reads as "nothing to wait for", so name it by
    ``cudaStreamLegacy``."""
    return int(stream.cuda_stream) or 1


@dataclass(slots=True)
class _ColdBlockEntry:
    gpu_block_id: int
    ptr: int
    slot_id: int
    generation: int
    key_hash64: int
    req_id: str | None


@dataclass(slots=True)
class _CompositeTransfer:
    public_job_id: int
    main_sub_id: int | None
    index_sub_id: int | None
    count_index_bytes: bool
    start_time: float
    main_result: TransferResult | None = None
    index_result: TransferResult | None = None


class SparkNVMeOffloadingWorker(OffloadingWorker):
    """Per-rank async GPU <-> local Gen5 NVMe offloading worker.

    Expects DSv4.1 packed ``BLHNC`` ``CanonicalKVCaches`` where each physical
    block ID is one contiguous byte slab (227,840 B on 40-layer TP1..TP8).
    """

    _active_worker: SparkNVMeOffloadingWorker | None = None

    @classmethod
    def get_active_worker(cls) -> SparkNVMeOffloadingWorker | None:
        return cls._active_worker

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        ring_path: str,
        num_slots: int,
        boot_epoch: int,
        *,
        index_ring_path: str | None = None,
        bounce_slots: int = DEFAULT_BOUNCE_SLOTS,
        bounce_slot_bytes: int = DEFAULT_BOUNCE_SLOT_BYTES,
        read_qd: int = DEFAULT_READ_QD,
        write_qd: int = DEFAULT_WRITE_QD,
        verify_crc: bool = True,
        max_deferred_store_blocks: int = DEFAULT_MAX_DEFERRED_STORE_BLOCKS,
        selective_cold_stream_batch: int = 32,
        expert_io_busy_fn: Callable[[], bool] | None = None,
        use_native: bool | None = None,
    ) -> None:
        if not kv_caches.tensors:
            raise ValueError("SparkNVMeOffloadingWorker requires non-empty kv_caches")
        first = kv_caches.tensors[0]
        self._payload_bytes = int(first.page_size_bytes)
        self._slab_bytes = align_up(self._payload_bytes, PAGE_ALIGN_BYTES)
        if self._slab_bytes - self._payload_bytes < TRAILER_STRUCT.size:
            self._slab_bytes += PAGE_ALIGN_BYTES
        self._num_slots = int(num_slots)
        self._boot_epoch = int(boot_epoch) & 0xFFFFFFFFFFFFFFFF
        self._ring_path = ring_path
        self._index_ring_path = (
            index_ring_path
            if (index_ring_path and self._payload_bytes == DS41_G0_BLOCK_BYTES)
            else None
        )
        self._device = first.tensor.device
        self._g0_base_ptr = int(first.tensor.data_ptr())
        self._g0_stride = self._payload_bytes
        self._is_cuda = getattr(self._device, "type", "cpu") == "cuda"
        self._max_deferred_store_blocks = max(0, int(max_deferred_store_blocks))
        self._selective_cold_stream_batch = max(1, int(selective_cold_stream_batch))
        self._has_custom_busy_fn = expert_io_busy_fn is not None
        self._expert_io_busy_fn: Callable[[], bool] = (
            expert_io_busy_fn if expert_io_busy_fn is not None else _default_expert_io_busy
        )
        self._native_demand_flag_wired: bool = False
        self._native_engram_flag_wired: bool = False
        self._native_engram_active_wired: bool = False
        self._deferred_stores: deque[
            tuple[int, DevicePointers, NVMeLoadStoreSpec, int]
        ] = deque()
        self._deferred_store_blocks: int = 0

        self._next_internal_jid: int = -1
        self._composite_jobs: dict[int, _CompositeTransfer] = {}
        self._sub_to_public: dict[int, int] = {}
        self._ready_public_results: deque[TransferResult] = deque()
        self._internal_main_results: dict[int, TransferResult] = {}
        # Finished jobs of saved ends, and whether each could (kv_offload/ends.py).
        self._end_results: dict[int, bool] = {}
        self._inflight_store_d2h: dict[int, Any] = {}
        self._draining_completions: bool = False

        # Selective session recall state (predicted empty in steady-state).
        self._index_only_blocks: dict[int, _ColdBlockEntry] = {}
        self._cold_stream_queue: deque[int] = deque()
        self._inflight_cold_jobs: dict[int, list[int]] = {}
        self._inflight_cold_job_reqs: dict[int, set[str]] = {}
        self._inflight_cold_blocks: dict[int, int] = {}
        self.selective_index_blocks_loaded: int = 0
        self.selective_hot_anchor_blocks_loaded: int = 0
        self.selective_demand_blocks_loaded: int = 0
        self.selective_cold_stream_blocks_loaded: int = 0

        if use_native is None:
            use_native = self._is_cuda

        self._index_engine: _NativeEngineAdapter | _PortableRingEngine | None = None
        if use_native:
            from spark_ds41.kv_offload import _native

            os.makedirs(os.path.dirname(os.path.abspath(ring_path)), exist_ok=True)
            mod = _native.load()
            device_index = int(getattr(self._device, "index", 0) or 0)
            handle = mod.create(
                ring_path,
                self._num_slots,
                self._payload_bytes,
                self._slab_bytes,
                self._boot_epoch,
                device_index,
                int(bounce_slots),
                int(bounce_slot_bytes),
                int(read_qd),
                int(write_qd),
                bool(verify_crc),
            )
            self._engine: _NativeEngineAdapter | _PortableRingEngine = (
                _NativeEngineAdapter(mod, handle)
            )
            if self._index_ring_path is not None:
                os.makedirs(
                    os.path.dirname(os.path.abspath(self._index_ring_path)),
                    exist_ok=True,
                )
                idx_bounce = max(8, int(bounce_slots) // 2)
                idx_handle = mod.create(
                    self._index_ring_path,
                    self._num_slots,
                    DS41_G0_INDEX_PAYLOAD_BYTES,
                    DS41_G0_INDEX_SLAB_BYTES,
                    self._boot_epoch,
                    device_index,
                    idx_bounce,
                    int(bounce_slot_bytes),
                    int(read_qd),
                    int(write_qd),
                    bool(verify_crc),
                )
                self._index_engine = _NativeEngineAdapter(mod, idx_handle)
            self._maybe_bind_native_expert_demand_flag()
        else:
            self._engine = _PortableRingEngine(
                ring_path=ring_path,
                num_slots=self._num_slots,
                payload_bytes=self._payload_bytes,
                slab_bytes=self._slab_bytes,
                boot_epoch=self._boot_epoch,
                verify_crc=verify_crc,
                write_qd=write_qd,
                demand_active_fn=self._expert_io_busy_fn,
            )
            if self._index_ring_path is not None:
                self._index_engine = _PortableRingEngine(
                    ring_path=self._index_ring_path,
                    num_slots=self._num_slots,
                    payload_bytes=DS41_G0_INDEX_PAYLOAD_BYTES,
                    slab_bytes=DS41_G0_INDEX_SLAB_BYTES,
                    boot_epoch=self._boot_epoch,
                    verify_crc=verify_crc,
                    write_qd=write_qd,
                    demand_active_fn=self._expert_io_busy_fn,
                )
        self._closed = False
        type(self)._active_worker = self

    @property
    def payload_bytes(self) -> int:
        return self._payload_bytes

    @property
    def slab_bytes(self) -> int:
        return self._slab_bytes

    @property
    def has_pending_selective_recall(self) -> bool:
        return bool(self._index_only_blocks or self._inflight_cold_blocks)

    @property
    def num_index_only_blocks(self) -> int:
        return len(self._index_only_blocks) + len(self._inflight_cold_blocks)

    def _alloc_internal_jid(self) -> int:
        jid = self._next_internal_jid
        self._next_internal_jid -= 1
        return jid

    def _ptr_to_gpu_block_id(self, ptr: int) -> int:
        delta = int(ptr) - self._g0_base_ptr
        if self._g0_base_ptr <= 0 or delta < 0 or (delta % self._g0_stride) != 0:
            return -1
        return delta // self._g0_stride

    def _current_cuda_stream_handle(self) -> int:
        if not self._is_cuda:
            return 0
        import torch

        return stream_handle(torch.cuda.current_stream(self._device))

    @property
    def num_deferred_stores(self) -> int:
        return len(self._deferred_stores)

    def _maybe_bind_native_expert_demand_flag(self) -> bool:
        if (
            self._has_custom_busy_fn
            or not isinstance(self._engine, _NativeEngineAdapter)
        ):
            return self._native_demand_flag_wired or self._native_engram_flag_wired
        native_engines: list[_NativeEngineAdapter] = [self._engine]
        if isinstance(self._index_engine, _NativeEngineAdapter):
            native_engines.append(self._index_engine)
        if not self._native_engram_flag_wired:
            engram_ptr = _native_engram_demand_flag_ptr()
            if engram_ptr != 0 and all(
                eng.set_engram_demand_flag(engram_ptr) for eng in native_engines
            ):
                self._native_engram_flag_wired = True
        if not self._native_engram_active_wired:
            active_ptr = _native_engram_active_flag_ptr()
            if active_ptr != 0 and all(
                eng.set_engram_active_flag(active_ptr) for eng in native_engines
            ):
                self._native_engram_active_wired = True
        if not self._native_demand_flag_wired:
            flag_ptr = _native_expert_demand_flag_ptr()
            if flag_ptr != 0 and all(
                eng.set_expert_demand_flag(flag_ptr) for eng in native_engines
            ):
                self._native_demand_flag_wired = True
        expert_active, engram_active = _default_cotenant_active()
        for eng in native_engines:
            eng.set_cotenant_flags(expert_active, engram_active)
        return self._native_demand_flag_wired or self._native_engram_flag_wired

    def _check_transfer_args(
        self, device_ptrs: DevicePointers, nvme_spec: LoadStoreSpec
    ) -> tuple[NVMeLoadStoreSpec, int]:
        if not isinstance(nvme_spec, NVMeLoadStoreSpec):
            raise TypeError(
                f"Expected NVMeLoadStoreSpec, got {type(nvme_spec).__name__}"
            )
        if nvme_spec.boot_epoch != self._boot_epoch:
            raise RuntimeError(
                f"NVMe boot_epoch mismatch: spec={nvme_spec.boot_epoch:#x} "
                f"worker={self._boot_epoch:#x}"
            )
        n_ops = len(device_ptrs.ptrs)
        if n_ops != len(nvme_spec.slot_ids):
            raise ValueError(
                f"NVMe transfer block count mismatch: device_ptrs={n_ops} "
                f"nvme_spec={len(nvme_spec.slot_ids)}"
            )
        return nvme_spec, n_ops

    def _register_store_d2h(self, public_job_id: int) -> Any:
        if not self._is_cuda:
            return None
        handle = _begin_inflight_store_d2h()
        if handle is None:
            return None
        jid = int(public_job_id)
        old = self._inflight_store_d2h.pop(jid, None)
        if old is not None:
            old.mark_done()
        self._inflight_store_d2h[jid] = handle
        handle.set_done_check(lambda target=jid: self._poll_store_d2h_done(target))
        return handle

    def _finish_store_d2h(self, public_job_id: int) -> None:
        handle = self._inflight_store_d2h.pop(int(public_job_id), None)
        if handle is not None:
            handle.mark_done()

    def _poll_store_d2h_done(self, public_job_id: int) -> bool:
        jid = int(public_job_id)
        if jid not in self._inflight_store_d2h:
            return True
        if not self._closed:
            self._drain_engine_completions()
        return jid not in self._inflight_store_d2h

    def _route_polled_result(
        self, res: TransferResult, *, from_index_engine: bool
    ) -> None:
        jid = int(res.job_id)
        if jid >= 0:
            self._finish_store_d2h(jid)
            self._ready_public_results.append(res)
            return
        pub_jid = self._sub_to_public.pop(jid, None)
        if pub_jid is not None:
            comp = self._composite_jobs.get(pub_jid)
            if comp is None:
                return
            if from_index_engine:
                comp.index_result = res
            else:
                comp.main_result = res
            main_done = comp.main_sub_id is None or comp.main_result is not None
            idx_done = comp.index_sub_id is None or comp.index_result is not None
            if main_done and idx_done:
                del self._composite_jobs[pub_jid]
                self._finish_store_d2h(pub_jid)
                ok = (
                    (comp.main_result is None or comp.main_result.success)
                    and (comp.index_result is None or comp.index_result.success)
                )
                nbytes = int(
                    (comp.main_result.transfer_size or 0)
                    if comp.main_result is not None
                    else 0
                )
                if comp.count_index_bytes and comp.index_result is not None:
                    nbytes += int(comp.index_result.transfer_size or 0)
                self._ready_public_results.append(
                    TransferResult(
                        job_id=pub_jid,
                        success=ok,
                        transfer_size=nbytes,
                        transfer_time=time.perf_counter() - comp.start_time,
                    )
                )
            return
        cold_blks = self._inflight_cold_jobs.pop(jid, None)
        if cold_blks is not None:
            self._inflight_cold_job_reqs.pop(jid, None)
            for b in cold_blks:
                if self._inflight_cold_blocks.get(b) == jid:
                    del self._inflight_cold_blocks[b]
            if res.success:
                self.selective_cold_stream_blocks_loaded += len(cold_blks)
            self._internal_main_results[jid] = res
            return
        if not from_index_engine:
            self._internal_main_results[jid] = res

    def _drain_engine_completions(self) -> None:
        if self._draining_completions:
            return
        self._draining_completions = True
        try:
            for res in self._engine.poll_finished():
                self._route_polled_result(res, from_index_engine=False)
            if self._index_engine is not None:
                for res in self._index_engine.poll_finished():
                    self._route_polled_result(res, from_index_engine=True)
        finally:
            self._draining_completions = False

    def _wait_internal_main_jobs(self, internal_jids: set[int]) -> list[TransferResult]:
        if not internal_jids:
            return []
        self._engine.wait(internal_jids)
        self._drain_engine_completions()
        out: list[TransferResult] = []
        for jid in internal_jids:
            res = self._internal_main_results.pop(jid, None)
            if res is not None:
                out.append(res)
        return out

    def _prepare_blocks_for_full_overwrite(
        self, ptrs: Any, group_ids: Any | None
    ) -> None:
        if not (self._index_only_blocks or self._inflight_cold_blocks):
            return
        wait_cold: set[int] = set()
        for i, ptr in enumerate(ptrs):
            if group_ids is not None and int(group_ids[i]) != 0:
                continue
            b = self._ptr_to_gpu_block_id(int(ptr))
            if b < 0:
                continue
            self._index_only_blocks.pop(b, None)
            cold_jid = self._inflight_cold_blocks.get(b)
            if cold_jid is not None:
                wait_cold.add(cold_jid)
        if wait_cold:
            _ = self._wait_internal_main_jobs(wait_cold)

    def _submit_transfer_now(
        self,
        job_id: int,
        is_store: bool,
        device_ptrs: DevicePointers,
        checked_spec: NVMeLoadStoreSpec,
        stream_handle: int,
        *,
        expedited: bool,
    ) -> bool:
        n_ops = len(device_ptrs.ptrs)
        group_ids = checked_spec.group_ids

        if is_store:
            self._prepare_blocks_for_full_overwrite(device_ptrs.ptrs, group_ids)
            if n_ops == 0:
                return self._engine.submit(
                    job_id=job_id,
                    is_store=True,
                    ptrs=device_ptrs.ptrs,
                    sizes=device_ptrs.sizes,
                    slot_ids=checked_spec.slot_ids,
                    generations=checked_spec.generations,
                    key_hashes=checked_spec.key_hashes,
                    expedited=False,
                    cuda_event_handle=stream_handle,
                )
            self._register_store_d2h(job_id)
            try:
                if self._index_engine is None:
                    ok = self._engine.submit(
                        job_id=job_id,
                        is_store=True,
                        ptrs=device_ptrs.ptrs,
                        sizes=device_ptrs.sizes,
                        slot_ids=checked_spec.slot_ids,
                        generations=checked_spec.generations,
                        key_hashes=checked_spec.key_hashes,
                        expedited=False,
                        cuda_event_handle=stream_handle,
                    )
                    if not ok:
                        self._finish_store_d2h(job_id)
                    return ok
                g0_indices = (
                    list(range(n_ops))
                    if group_ids is None
                    else [i for i in range(n_ops) if int(group_ids[i]) == 0]
                )
                if not g0_indices:
                    ok = self._engine.submit(
                        job_id=job_id,
                        is_store=True,
                        ptrs=device_ptrs.ptrs,
                        sizes=device_ptrs.sizes,
                        slot_ids=checked_spec.slot_ids,
                        generations=checked_spec.generations,
                        key_hashes=checked_spec.key_hashes,
                        expedited=False,
                        cuda_event_handle=stream_handle,
                    )
                    if not ok:
                        self._finish_store_d2h(job_id)
                    return ok

                sub_main = self._alloc_internal_jid()
                sub_idx = self._alloc_internal_jid()
                comp = _CompositeTransfer(
                    public_job_id=int(job_id),
                    main_sub_id=sub_main,
                    index_sub_id=sub_idx,
                    count_index_bytes=False,
                    start_time=time.perf_counter(),
                )
                self._composite_jobs[int(job_id)] = comp
                self._sub_to_public[sub_main] = int(job_id)
                self._sub_to_public[sub_idx] = int(job_id)

                ok_main = self._engine.submit(
                    job_id=sub_main,
                    is_store=True,
                    ptrs=device_ptrs.ptrs,
                    sizes=device_ptrs.sizes,
                    slot_ids=checked_spec.slot_ids,
                    generations=checked_spec.generations,
                    key_hashes=checked_spec.key_hashes,
                    expedited=False,
                    cuda_event_handle=stream_handle,
                )
                idx_ptrs = array.array("Q", (int(device_ptrs.ptrs[i]) for i in g0_indices))
                idx_sizes = array.array(
                    "Q", (int(device_ptrs.sizes[i]) for i in g0_indices)
                )
                idx_slots = array.array(
                    "i", (int(checked_spec.slot_ids[i]) for i in g0_indices)
                )
                idx_gens = array.array(
                    "Q", (int(checked_spec.generations[i]) for i in g0_indices)
                )
                idx_hashes = array.array(
                    "Q", (int(checked_spec.key_hashes[i]) for i in g0_indices)
                )
                ok_idx = self._index_engine.submit(
                    job_id=sub_idx,
                    is_store=True,
                    ptrs=idx_ptrs,
                    sizes=idx_sizes,
                    slot_ids=idx_slots,
                    generations=idx_gens,
                    key_hashes=idx_hashes,
                    expedited=False,
                    cuda_event_handle=stream_handle,
                    seg_mode=SEG_MODE_PACKED_2SEG,
                    seg0_off=DS41_G0_INDEX_SEG0_OFF,
                    seg0_len=DS41_G0_INDEX_SEG0_LEN,
                    seg1_off=DS41_G0_INDEX_SEG1_OFF,
                    seg1_len=DS41_G0_INDEX_SEG1_LEN,
                )
                if not ok_main:
                    self._sub_to_public.pop(sub_main, None)
                    comp.main_sub_id = None
                if not ok_idx:
                    self._sub_to_public.pop(sub_idx, None)
                    comp.index_sub_id = None
                if not ok_main and not ok_idx:
                    self._composite_jobs.pop(int(job_id), None)
                    self._finish_store_d2h(job_id)
                return ok_main and ok_idx
            except BaseException:
                self._finish_store_d2h(job_id)
                raise

        if not (checked_spec.selective_recall and self._index_engine is not None):
            self._prepare_blocks_for_full_overwrite(device_ptrs.ptrs, group_ids)
            return self._engine.submit(
                job_id=job_id,
                is_store=False,
                ptrs=device_ptrs.ptrs,
                sizes=device_ptrs.sizes,
                slot_ids=checked_spec.slot_ids,
                generations=checked_spec.generations,
                key_hashes=checked_spec.key_hashes,
                expedited=expedited,
                cuda_event_handle=stream_handle,
            )

        # Phase 1 selective session recall: load full 224 KiB slabs for hot
        # anchors (SWA + Group-0 block 0 + trailing Group-0 tail blocks) and
        # load compact 44 KiB index slabs for all remaining Group-0 blocks.
        self._prepare_blocks_for_full_overwrite(device_ptrs.ptrs, group_ids)
        hot_mask = checked_spec.hot_anchor_mask
        hot_ptrs = array.array("Q")
        hot_sizes = array.array("Q")
        hot_slots = array.array("i")
        hot_gens = array.array("Q")
        hot_hashes = array.array("Q")

        idx_ptrs = array.array("Q")
        idx_sizes = array.array("Q")
        idx_slots = array.array("i")
        idx_gens = array.array("Q")
        idx_hashes = array.array("Q")
        cold_entries: list[_ColdBlockEntry] = []

        for i in range(n_ops):
            ptr_i = int(device_ptrs.ptrs[i])
            sz_i = int(device_ptrs.sizes[i])
            slot_i = int(checked_spec.slot_ids[i])
            gen_i = int(checked_spec.generations[i])
            hash_i = int(checked_spec.key_hashes[i])
            gid_i = 0 if group_ids is None else int(group_ids[i])
            is_hot = (gid_i != 0) or (
                hot_mask is not None and int(hot_mask[i]) != 0
            )
            gpu_blk = self._ptr_to_gpu_block_id(ptr_i) if gid_i == 0 else -1
            if is_hot or gpu_blk < 0:
                hot_ptrs.append(ptr_i)
                hot_sizes.append(sz_i)
                hot_slots.append(slot_i)
                hot_gens.append(gen_i)
                hot_hashes.append(hash_i)
            else:
                idx_ptrs.append(ptr_i)
                idx_sizes.append(sz_i)
                idx_slots.append(slot_i)
                idx_gens.append(gen_i)
                idx_hashes.append(hash_i)
                cold_entries.append(
                    _ColdBlockEntry(
                        gpu_block_id=gpu_blk,
                        ptr=ptr_i,
                        slot_id=slot_i,
                        generation=gen_i,
                        key_hash64=hash_i,
                        req_id=checked_spec.req_id,
                    )
                )

        if not idx_ptrs:
            return self._engine.submit(
                job_id=job_id,
                is_store=False,
                ptrs=device_ptrs.ptrs,
                sizes=device_ptrs.sizes,
                slot_ids=checked_spec.slot_ids,
                generations=checked_spec.generations,
                key_hashes=checked_spec.key_hashes,
                expedited=expedited,
                cuda_event_handle=stream_handle,
            )

        sub_main = self._alloc_internal_jid() if hot_ptrs else None
        sub_idx = self._alloc_internal_jid()
        comp = _CompositeTransfer(
            public_job_id=int(job_id),
            main_sub_id=sub_main,
            index_sub_id=sub_idx,
            count_index_bytes=True,
            start_time=time.perf_counter(),
        )
        self._composite_jobs[int(job_id)] = comp
        if sub_main is not None:
            self._sub_to_public[sub_main] = int(job_id)
        self._sub_to_public[sub_idx] = int(job_id)

        ok_main = True
        if sub_main is not None:
            ok_main = self._engine.submit(
                job_id=sub_main,
                is_store=False,
                ptrs=hot_ptrs,
                sizes=hot_sizes,
                slot_ids=hot_slots,
                generations=hot_gens,
                key_hashes=hot_hashes,
                expedited=expedited,
                cuda_event_handle=stream_handle,
            )
        ok_idx = self._index_engine.submit(
            job_id=sub_idx,
            is_store=False,
            ptrs=idx_ptrs,
            sizes=idx_sizes,
            slot_ids=idx_slots,
            generations=idx_gens,
            key_hashes=idx_hashes,
            expedited=expedited,
            cuda_event_handle=stream_handle,
            seg_mode=SEG_MODE_PACKED_2SEG,
            seg0_off=DS41_G0_INDEX_SEG0_OFF,
            seg0_len=DS41_G0_INDEX_SEG0_LEN,
            seg1_off=DS41_G0_INDEX_SEG1_OFF,
            seg1_len=DS41_G0_INDEX_SEG1_LEN,
        )
        if ok_main and ok_idx:
            self.selective_hot_anchor_blocks_loaded += len(hot_ptrs)
            self.selective_index_blocks_loaded += len(idx_ptrs)
            for entry in cold_entries:
                self._index_only_blocks[entry.gpu_block_id] = entry
                self._cold_stream_queue.append(entry.gpu_block_id)
        return ok_main and ok_idx

    def recall_selected_blocks_sync(
        self, selected_gpu_block_ids: Iterable[int]
    ) -> int:
        """Phase 2 selective recall: synchronously scatter main FP4 KV sub-planes
        onto GPU for any selected Group-0 block that is currently INDEX_ONLY."""
        if not (self._index_only_blocks or self._inflight_cold_blocks):
            return 0
        demand_entries: list[_ColdBlockEntry] = []
        wait_cold_jids: set[int] = set()
        seen: set[int] = set()
        for raw_b in selected_gpu_block_ids:
            b = int(raw_b)
            if b < 0 or b in seen:
                continue
            seen.add(b)
            cold_jid = self._inflight_cold_blocks.get(b)
            if cold_jid is not None:
                wait_cold_jids.add(cold_jid)
                continue
            entry = self._index_only_blocks.pop(b, None)
            if entry is not None:
                demand_entries.append(entry)

        if demand_entries:
            demand_entries.sort(key=lambda e: e.slot_id)
            ptrs = array.array("Q", (e.ptr for e in demand_entries))
            sizes = array.array("Q", [self._payload_bytes] * len(demand_entries))
            slots = array.array("i", (e.slot_id for e in demand_entries))
            gens = array.array("Q", (e.generation for e in demand_entries))
            hashes = array.array("Q", (e.key_hash64 for e in demand_entries))
            demand_jid = self._alloc_internal_jid()
            if not self._engine.submit(
                job_id=demand_jid,
                is_store=False,
                ptrs=ptrs,
                sizes=sizes,
                slot_ids=slots,
                generations=gens,
                key_hashes=hashes,
                expedited=True,
                cuda_event_handle=self._current_cuda_stream_handle(),
                seg_mode=SEG_MODE_SCATTER_2SEG,
                seg0_off=DS41_G0_MAIN_SEG0_OFF,
                seg0_len=DS41_G0_MAIN_SEG0_LEN,
                seg1_off=DS41_G0_MAIN_SEG1_OFF,
                seg1_len=DS41_G0_MAIN_SEG1_LEN,
            ):
                raise RuntimeError("Failed to submit expedited selective KV recall")
            results = self._wait_internal_main_jobs({demand_jid})
            if not results or not results[0].success:
                raise RuntimeError(
                    "Selective sparse-KV demand recall failed NVMe CRC32/trailer check"
                )
            self.selective_demand_blocks_loaded += len(demand_entries)

        if wait_cold_jids:
            cold_results = self._wait_internal_main_jobs(wait_cold_jids)
            if any(not r.success for r in cold_results):
                raise RuntimeError(
                    "Background selective sparse-KV cold stream failed CRC32/trailer check"
                )
        return len(demand_entries)

    def recall_for_selected_indices(
        self,
        block_table: Any,
        req_id_per_token: Any,
        raw_indices: Any,
        states_per_block: int,
        *,
        row_lo: int = 0,
        row_hi: int | None = None,
    ) -> int:
        """Extract unique physical Group-0 block IDs selected by ``raw_indices``
        and synchronously recall any that are still INDEX_ONLY."""
        if not (self._index_only_blocks or self._inflight_cold_blocks):
            return 0
        phys_ids = extract_selected_gpu_block_ids(
            block_table,
            req_id_per_token,
            raw_indices,
            states_per_block,
            row_lo=row_lo,
            row_hi=row_hi,
        )
        if not phys_ids:
            return 0
        return self.recall_selected_blocks_sync(phys_ids)

    def pump_background_cold_slabs(self, max_blocks: int | None = None) -> int:
        """Phase 3 selective recall: asynchronously stream one bounded low-priority
        batch of remaining cold main-KV slabs from NVMe onto GPU."""
        self._drain_engine_completions()
        self._internal_main_results.clear()
        if self._inflight_cold_jobs or not self._index_only_blocks:
            return 0
        limit = (
            max(1, int(max_blocks))
            if max_blocks is not None
            else self._selective_cold_stream_batch
        )
        batch: list[_ColdBlockEntry] = []
        while self._cold_stream_queue and len(batch) < limit:
            b = self._cold_stream_queue.popleft()
            entry = self._index_only_blocks.pop(b, None)
            if entry is not None:
                batch.append(entry)
        if not batch:
            return 0
        batch.sort(key=lambda e: e.slot_id)
        ptrs = array.array("Q", (e.ptr for e in batch))
        sizes = array.array("Q", [self._payload_bytes] * len(batch))
        slots = array.array("i", (e.slot_id for e in batch))
        gens = array.array("Q", (e.generation for e in batch))
        hashes = array.array("Q", (e.key_hash64 for e in batch))
        cold_jid = self._alloc_internal_jid()
        blk_ids = [e.gpu_block_id for e in batch]
        self._inflight_cold_jobs[cold_jid] = blk_ids
        self._inflight_cold_job_reqs[cold_jid] = {e.req_id for e in batch}
        for b in blk_ids:
            self._inflight_cold_blocks[b] = cold_jid
        if not self._engine.submit(
            job_id=cold_jid,
            is_store=False,
            ptrs=ptrs,
            sizes=sizes,
            slot_ids=slots,
            generations=gens,
            key_hashes=hashes,
            expedited=False,
            cuda_event_handle=0,
            seg_mode=SEG_MODE_SCATTER_2SEG,
            seg0_off=DS41_G0_MAIN_SEG0_OFF,
            seg0_len=DS41_G0_MAIN_SEG0_LEN,
            seg1_off=DS41_G0_MAIN_SEG1_OFF,
            seg1_len=DS41_G0_MAIN_SEG1_LEN,
        ):
            self._inflight_cold_jobs.pop(cold_jid, None)
            self._inflight_cold_job_reqs.pop(cold_jid, None)
            for b in blk_ids:
                self._inflight_cold_blocks.pop(b, None)
            return 0
        return len(batch)

    def cancel_selective_recall(self, req_ids: Iterable[str]) -> int:
        """Cancel pending cold-slab streaming for finished or preempted requests.

        Also synchronously drains any in-flight background cold-slab DMA jobs
        targeting those requests so freed GPU blocks cannot be reallocated and
        overwritten concurrently by ``copy_stream`` on the next step.
        """
        targets = set(req_ids)
        if not targets:
            return 0
        dropped = 0
        if self._index_only_blocks:
            drop_blocks = [
                b
                for b, entry in self._index_only_blocks.items()
                if entry.req_id in targets
            ]
            for b in drop_blocks:
                self._index_only_blocks.pop(b, None)
            dropped = len(drop_blocks)
        if self._inflight_cold_job_reqs:
            self._drain_engine_completions()
            matching_jids = {
                jid
                for jid, rids in self._inflight_cold_job_reqs.items()
                if not rids.isdisjoint(targets)
            }
            if matching_jids:
                self._wait_internal_main_jobs(matching_jids)
        return dropped

    def on_step_finished(
        self,
        finished_req_ids: Iterable[str] = (),
        preempted_req_ids: Iterable[str] = (),
    ) -> None:
        if self._index_only_blocks or self._inflight_cold_job_reqs:
            if finished_req_ids:
                self.cancel_selective_recall(finished_req_ids)
            if preempted_req_ids:
                self.cancel_selective_recall(preempted_req_ids)
        if self._index_only_blocks or self._inflight_cold_blocks:
            self.pump_background_cold_slabs()

    def _flush_deferred_stores(self, target_job_ids: set[int] | None = None) -> None:
        if not self._deferred_stores:
            return
        if target_job_ids is None:
            while self._deferred_stores:
                jid, dptrs, spec, shandle = self._deferred_stores.popleft()
                self._deferred_store_blocks = max(
                    0, self._deferred_store_blocks - len(dptrs.ptrs)
                )
                self._submit_transfer_now(
                    jid, True, dptrs, spec, shandle, expedited=False
                )
            self._deferred_store_blocks = 0
            return

        kept: deque[tuple[int, DevicePointers, NVMeLoadStoreSpec, int]] = deque()
        kept_blocks = 0
        while self._deferred_stores:
            item = self._deferred_stores.popleft()
            jid, dptrs, spec, shandle = item
            if jid in target_job_ids:
                self._submit_transfer_now(
                    jid, True, dptrs, spec, shandle, expedited=False
                )
            else:
                kept.append(item)
                kept_blocks += len(dptrs.ptrs)
        self._deferred_stores = kept
        self._deferred_store_blocks = kept_blocks

    def _validate_and_submit(
        self,
        job_id: int,
        is_store: bool,
        device_ptrs: DevicePointers,
        nvme_spec: LoadStoreSpec,
        *,
        expedited: bool = False,
    ) -> bool:
        checked_spec, n_ops = self._check_transfer_args(device_ptrs, nvme_spec)
        stream_handle = self._current_cuda_stream_handle() if n_ops > 0 else 0
        if is_store:
            self._maybe_bind_native_expert_demand_flag()
        if (
            is_store
            and not expedited
            and not (self._native_demand_flag_wired or self._native_engram_flag_wired)
            and self._max_deferred_store_blocks > 0
            and self._expert_io_busy_fn()
        ):
            self._deferred_stores.append(
                (int(job_id), device_ptrs, checked_spec, stream_handle)
            )
            self._deferred_store_blocks += n_ops
            while (
                self._deferred_stores
                and self._deferred_store_blocks > self._max_deferred_store_blocks
            ):
                jid, dptrs, spec, shandle = self._deferred_stores.popleft()
                self._deferred_store_blocks = max(
                    0, self._deferred_store_blocks - len(dptrs.ptrs)
                )
                if not self._submit_transfer_now(
                    jid, True, dptrs, spec, shandle, expedited=False
                ):
                    return False
            return True
        return self._submit_transfer_now(
            job_id,
            is_store,
            device_ptrs,
            checked_spec,
            stream_handle,
            expedited=expedited,
        )

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        return self._validate_and_submit(
            job_id, True, device_ptrs, dst_spec, expedited=False
        )

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        return self._validate_and_submit(
            job_id, False, device_ptrs, src_spec, expedited=expedited
        )

    def get_finished(self) -> list[TransferResult]:
        if self._deferred_stores and not self._expert_io_busy_fn():
            self._flush_deferred_stores()
        self._drain_engine_completions()
        out: list[TransferResult] = []
        while self._ready_public_results:
            result = self._ready_public_results.popleft()
            if result.job_id >= END_JOBS:
                self._end_results[int(result.job_id)] = bool(result.success)
            else:
                out.append(result)
        return out

    def _pool_pointers(self, block_ids: list[int]) -> DevicePointers:
        """Whole blocks of the pool that every KV group takes its blocks from."""
        count = len(block_ids)
        return DevicePointers(
            ptrs=array.array(
                "Q", (self._g0_base_ptr + b * self._g0_stride for b in block_ids)
            ),
            sizes=array.array("Q", [self._payload_bytes] * count),
            group_block_counts=(count,),
            group_data_ref_counts=(1,),
            block_indices=(0,),
        )

    def begin_end_transfers(self, ends: EndTransfers) -> None:
        """Start a step's transfers of saved ends, before the step writes any block:
        first the saves, then the wait for those whose blocks the step writes, and the
        loads last, for they write blocks themselves."""
        for job, block_ids, spec in ends.stores:
            if not self.submit_store(job, self._pool_pointers(block_ids), spec):
                self._end_results[job] = False
        if ends.flush:
            self.wait(ends.flush)
        for job, block_ids, spec in ends.loads:
            if not self.submit_load(
                job, spec, self._pool_pointers(block_ids), expedited=True
            ):
                self._end_results[job] = False

    def take_end_results(self) -> dict[int, bool]:
        out, self._end_results = self._end_results, {}
        return out

    def wait(self, job_ids: set[int]) -> None:
        if self._deferred_stores and job_ids:
            self._flush_deferred_stores(job_ids)
        main_wait: set[int] = set()
        idx_wait: set[int] = set()
        for jid in job_ids:
            comp = self._composite_jobs.get(int(jid))
            if comp is not None:
                if comp.main_sub_id is not None and comp.main_result is None:
                    main_wait.add(comp.main_sub_id)
                if comp.index_sub_id is not None and comp.index_result is None:
                    idx_wait.add(comp.index_sub_id)
            else:
                main_wait.add(int(jid))
        if main_wait:
            self._engine.wait(main_wait)
        if idx_wait and self._index_engine is not None:
            self._index_engine.wait(idx_wait)
        self._drain_engine_completions()

    def make_compute_wait(self, job_ids: set[int]) -> None:
        self.wait(job_ids)

    def shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            if type(self)._active_worker is self:
                type(self)._active_worker = None
            self._deferred_stores.clear()
            self._deferred_store_blocks = 0
            self._index_only_blocks.clear()
            self._cold_stream_queue.clear()
            self._inflight_cold_jobs.clear()
            self._inflight_cold_job_reqs.clear()
            self._inflight_cold_blocks.clear()
            for handle in self._inflight_store_d2h.values():
                handle.mark_done()
            self._inflight_store_d2h.clear()
            self._engine.close()
            if self._index_engine is not None:
                self._index_engine.close()
