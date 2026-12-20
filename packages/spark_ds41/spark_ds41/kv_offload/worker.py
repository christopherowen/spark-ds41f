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
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable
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

from spark_ds41.kv_offload.spec import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_DEFER_STORES_DURING_EXPERT_IO,
    DEFAULT_READ_QD,
    DEFAULT_WRITE_QD,
    PAGE_ALIGN_BYTES,
    NVMeLoadStoreSpec,
    align_up,
)

MAX_PORTABLE_COALESCE_SLABS = 16
DEFAULT_MAX_DEFERRED_STORE_BLOCKS = 128


def _default_expert_io_busy() -> bool:
    """Return True when single/dual-Spark routed-expert NVMe demand reads are active."""
    try:
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
    except Exception:  # noqa: BLE001
        return False
    fn = getattr(GlobalExpertSlotPool, "has_active_demand_io", None)
    return bool(fn()) if callable(fn) else False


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
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(ring_path)), exist_ok=True)
        self._fd = os.open(ring_path, os.O_RDWR | os.O_CREAT, 0o600)
        os.ftruncate(self._fd, num_slots * slab_bytes)
        self._num_slots = num_slots
        self._payload_bytes = payload_bytes
        self._slab_bytes = slab_bytes
        self._boot_epoch = boot_epoch & 0xFFFFFFFFFFFFFFFF
        self._verify_crc = verify_crc
        self._pad_zero = b"\x00" * (slab_bytes - payload_bytes - TRAILER_STRUCT.size)
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kv-nvme-sim")
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[Future[tuple[bool, int]], float]] = {}
        self._completed: deque[TransferResult] = deque()
        self.io_syscalls: int = 0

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
    ) -> bool:
        del expedited, cuda_event_handle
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
            try:
                while idx < count:
                    n0 = int(sizes_copy[idx])
                    s0 = int(slots_copy[idx])
                    if n0 != self._payload_bytes or s0 < 0 or s0 >= self._num_slots:
                        return False, total
                    # Coalesce contiguous forward disk slot runs up to 16 slabs.
                    run = 1
                    while (
                        run < MAX_PORTABLE_COALESCE_SLABS
                        and (idx + run) < count
                        and int(sizes_copy[idx + run]) == self._payload_bytes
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
                            n = int(sizes_copy[j])
                            s = int(slots_copy[j])
                            buf = ctypes.string_at(int(ptrs_copy[j]), n)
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
                                n,
                                crc,
                                flags=1 if self._verify_crc else 0,
                            )
                            parts.append(buf + self._pad_zero + trailer)
                        extent = b"".join(parts) if run > 1 else parts[0]
                        written = os.pwrite(self._fd, extent, offset)
                        syscalls += 1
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
                            n = int(sizes_copy[j])
                            s = int(slots_copy[j])
                            slab_mv = mv_all[
                                r * self._slab_bytes : (r + 1) * self._slab_bytes
                            ]
                            payload = slab_mv[:n]
                            trailer = bytes(slab_mv[-TRAILER_STRUCT.size :])
                            if not verify_slab_trailer(
                                trailer,
                                expected_boot_epoch=self._boot_epoch,
                                expected_generation=int(gens_copy[j]),
                                expected_key_hash64=int(hashes_copy[j]),
                                expected_slot_id=s,
                                expected_payload_bytes=n,
                                payload=payload,
                                verify_crc=self._verify_crc,
                            ):
                                return False, total
                            ctypes.memmove(int(ptrs_copy[j]), bytes(payload), n)
                            total += n
                    idx += run
                return True, total
            except OSError:
                return False, total
            finally:
                if syscalls:
                    with self._lock:
                        self.io_syscalls += syscalls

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
            for jid in job_ids:
                entry = self._pending.pop(jid, None)
                if entry is not None:
                    targets.append((jid, entry[0], entry[1]))
        finished: list[TransferResult] = []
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
        if finished:
            with self._lock:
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
    ) -> bool:
        return bool(
            self.module.submit_job(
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
        )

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

    def close(self) -> None:
        self.module.close(self.handle)


class SparkNVMeOffloadingWorker(OffloadingWorker):
    """Per-rank async GPU <-> local Gen5 NVMe offloading worker.

    Expects DSv4.1 packed ``BLHNC`` ``CanonicalKVCaches`` where each physical
    block ID is one contiguous byte slab (227,840 B on 40-layer TP1..TP8).
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        ring_path: str,
        num_slots: int,
        boot_epoch: int,
        *,
        bounce_slots: int = DEFAULT_BOUNCE_SLOTS,
        bounce_slot_bytes: int = DEFAULT_BOUNCE_SLOT_BYTES,
        read_qd: int = DEFAULT_READ_QD,
        write_qd: int = DEFAULT_WRITE_QD,
        verify_crc: bool = True,
        defer_stores_during_expert_io: bool = DEFAULT_DEFER_STORES_DURING_EXPERT_IO,
        max_deferred_store_blocks: int = DEFAULT_MAX_DEFERRED_STORE_BLOCKS,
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
        self._device = first.tensor.device
        self._is_cuda = getattr(self._device, "type", "cpu") == "cuda"
        self._defer_stores_during_expert_io = bool(defer_stores_during_expert_io)
        self._max_deferred_store_blocks = max(0, int(max_deferred_store_blocks))
        self._has_custom_busy_fn = expert_io_busy_fn is not None
        self._expert_io_busy_fn: Callable[[], bool] = (
            expert_io_busy_fn if expert_io_busy_fn is not None else _default_expert_io_busy
        )
        self._native_demand_flag_wired: bool = False
        self._native_engram_flag_wired: bool = False
        self._deferred_stores: deque[
            tuple[int, DevicePointers, NVMeLoadStoreSpec, int]
        ] = deque()
        self._deferred_store_blocks: int = 0

        if use_native is None:
            use_native = self._is_cuda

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
            self._maybe_bind_native_expert_demand_flag()
        else:
            self._engine = _PortableRingEngine(
                ring_path=ring_path,
                num_slots=self._num_slots,
                payload_bytes=self._payload_bytes,
                slab_bytes=self._slab_bytes,
                boot_epoch=self._boot_epoch,
                verify_crc=verify_crc,
            )
        self._closed = False

    @property
    def payload_bytes(self) -> int:
        return self._payload_bytes

    @property
    def slab_bytes(self) -> int:
        return self._slab_bytes

    def _current_cuda_stream_handle(self) -> int:
        if not self._is_cuda:
            return 0
        import torch

        return int(torch.cuda.current_stream(self._device).cuda_stream)

    @property
    def num_deferred_stores(self) -> int:
        return len(self._deferred_stores)

    def _maybe_bind_native_expert_demand_flag(self) -> bool:
        if (
            not self._defer_stores_during_expert_io
            or self._has_custom_busy_fn
            or not isinstance(self._engine, _NativeEngineAdapter)
        ):
            return self._native_demand_flag_wired
        if not self._native_engram_flag_wired:
            engram_ptr = _native_engram_demand_flag_ptr()
            if engram_ptr != 0 and self._engine.set_engram_demand_flag(engram_ptr):
                self._native_engram_flag_wired = True
        if not self._native_demand_flag_wired:
            flag_ptr = _native_expert_demand_flag_ptr()
            if flag_ptr != 0 and self._engine.set_expert_demand_flag(flag_ptr):
                self._native_demand_flag_wired = True
        return self._native_demand_flag_wired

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

    def _flush_deferred_stores(self, target_job_ids: set[int] | None = None) -> None:
        if not self._deferred_stores:
            return
        if target_job_ids is None:
            while self._deferred_stores:
                jid, dptrs, spec, shandle = self._deferred_stores.popleft()
                self._deferred_store_blocks = max(
                    0, self._deferred_store_blocks - len(dptrs.ptrs)
                )
                self._engine.submit(
                    job_id=jid,
                    is_store=True,
                    ptrs=dptrs.ptrs,
                    sizes=dptrs.sizes,
                    slot_ids=spec.slot_ids,
                    generations=spec.generations,
                    key_hashes=spec.key_hashes,
                    expedited=False,
                    cuda_event_handle=shandle,
                )
            self._deferred_store_blocks = 0
            return

        kept: deque[tuple[int, DevicePointers, NVMeLoadStoreSpec, int]] = deque()
        kept_blocks = 0
        while self._deferred_stores:
            item = self._deferred_stores.popleft()
            jid, dptrs, spec, shandle = item
            if jid in target_job_ids:
                self._engine.submit(
                    job_id=jid,
                    is_store=True,
                    ptrs=dptrs.ptrs,
                    sizes=dptrs.sizes,
                    slot_ids=spec.slot_ids,
                    generations=spec.generations,
                    key_hashes=spec.key_hashes,
                    expedited=False,
                    cuda_event_handle=shandle,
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
        if is_store and self._defer_stores_during_expert_io:
            self._maybe_bind_native_expert_demand_flag()
        if (
            is_store
            and not expedited
            and self._defer_stores_during_expert_io
            and not self._native_demand_flag_wired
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
                if not self._engine.submit(
                    job_id=jid,
                    is_store=True,
                    ptrs=dptrs.ptrs,
                    sizes=dptrs.sizes,
                    slot_ids=spec.slot_ids,
                    generations=spec.generations,
                    key_hashes=spec.key_hashes,
                    expedited=False,
                    cuda_event_handle=shandle,
                ):
                    return False
            return True
        return self._engine.submit(
            job_id=job_id,
            is_store=is_store,
            ptrs=device_ptrs.ptrs,
            sizes=device_ptrs.sizes,
            slot_ids=checked_spec.slot_ids,
            generations=checked_spec.generations,
            key_hashes=checked_spec.key_hashes,
            expedited=expedited,
            cuda_event_handle=stream_handle,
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
        return self._engine.poll_finished()

    def wait(self, job_ids: set[int]) -> None:
        if self._deferred_stores and job_ids:
            self._flush_deferred_stores(job_ids)
        self._engine.wait(job_ids)

    def shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            self._deferred_stores.clear()
            self._deferred_store_blocks = 0
            self._engine.close()
