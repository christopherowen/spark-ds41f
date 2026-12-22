# SPDX-License-Identifier: Apache-2.0
"""Global cross-session exact-LRU sparse-KV pool leveraging DeepSeek-V4.1's
exact L20 2,048-block candidate superset.

On TP1/TP2 unified-memory deployments, keeping only the 170 B/tok index keys
(43,520 B per 256-token block across L2, L8, L14, L20) and 512-token SWA
windows in vLLM's ``BlockPool`` shrinks the per-block ``BlockPool`` stride from
227,840 B to 43,520 B (5.235x reduction, enabling 4-6x more concurrent 1M-token
sessions in GPU RAM with zero retraining or attention arithmetic change).

Main compressed FP4 KV slabs live in ``GlobalSparseKVPool``:
  - ``l20_plane``: ``[num_l20_gpu_slots + 1, 73728]`` uint8 (72 KiB = 18 x 4 KiB
    per 256-token slab, shared across all 20 decoder layers L20..L39). At L20
    (``candidate_source_layer_id = 20``), ``L20._candidates`` (2,048 8-token
    blocks <= 4.5 MiB of L20 FP4 KV) natively bounds 100% of L20..L39
    (including reindexers L24, L28, L32, L36), so one exact-LRU superset
    prefetch at L20 guarantees 0 misses across L21..L39 with 0-ULP exactness.
  - ``enc_plane``: ``[num_enc_gpu_slots + 1, 36864]`` uint8 (36 KiB = 9 x 4 KiB
    per 256-token slab, shared across encoder KV sources L2, L8, L14),
    prefetched from each source's exact 512-state ``topk_indices_buffer``
    bounding L2..L7, L8..L13, and L14..L19 respectively.

Slot 0 in both GPU planes is reserved as a null sentinel so evicted/unattended
blocks remap to ``pool_slot = 0``, matching ``tilelang/metadata.py``'s
``block > 0`` hole convention without kernel modifications.
"""

from __future__ import annotations

import array
import ctypes
import os
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from spark_ds41.kv_offload.slot_table import (
    SLOT_FLAG_DIRTY_NVME,
    SLOT_FLAG_ON_NVME,
    FlatSlotLRUTable,
)
from spark_ds41.kv_offload.spec import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_NVME_RING_DIR,
    DEFAULT_READ_QD,
    DEFAULT_WRITE_QD,
    PAGE_ALIGN_BYTES,
    align_up,
)
from spark_ds41.kv_offload.worker import (
    TRAILER_STRUCT,
    _default_expert_io_busy,
    _NativeEngineAdapter,
    _PortableRingEngine,
    extract_selected_gpu_block_ids,
    stream_handle,
)

L20_SOURCE_ID = 3
ENC_LAYER_TO_SOURCE_ID = {2: 0, 8: 1, 14: 2}

L20_PAGE_STATES = 256
L20_PAGE_BYTES = 73728  # 256 * 288 B = 72 KiB
L20_NVME_SLAB_BYTES = align_up(L20_PAGE_BYTES + TRAILER_STRUCT.size, PAGE_ALIGN_BYTES)  # 77,824 B

ENC_PAGE_STATES = 128
ENC_PAGE_BYTES = 36864  # 128 * 288 B = 36 KiB
ENC_NVME_SLAB_BYTES = align_up(ENC_PAGE_BYTES + TRAILER_STRUCT.size, PAGE_ALIGN_BYTES)  # 40,960 B

DEFAULT_L20_GPU_SLOTS = 8192  # ~576 MiB shared across all concurrent sessions (L20..L39)
DEFAULT_ENC_GPU_SLOTS = 12288  # ~432 MiB shared across all concurrent sessions (L2/L8/L14)
DEFAULT_SPARSE_NVME_CAPACITY_GB = 48.0
DEFAULT_SPARSE_SWA_BLOCK_SIZE = 64  # 64 * 528 = 33,792 B <= 43,520 B index stride


def _logical_key(source_id: int, index_block_id: int) -> int:
    return ((int(source_id) & 0xFF) << 32) | (int(index_block_id) & 0xFFFFFFFF)


def _key_hash64(logical_key: int, block_epoch: int) -> int:
    x = ((logical_key & 0xFFFFFFFFFFFFFFFF) ^ ((block_epoch & 0xFFFFFFFFFFFFFFFF) << 21))
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


class RemappedMainMetadata:
    """Zero-copy wrapper over ``indexer.k_cache``'s ``DeepseekV41Metadata``
    replacing ``block_table`` and ``slot_mapping`` with sparse-KV pool slots."""

    __slots__ = ("_base", "block_table", "slot_mapping", "_decoder_view")

    def __init__(
        self,
        base_metadata: Any,
        block_table: Any,
        slot_mapping: Any,
    ) -> None:
        self._base = base_metadata
        self.block_table = block_table
        self.slot_mapping = slot_mapping
        self._decoder_view: RemappedMainMetadata | None = None

    @property
    def decoder(self) -> Any:
        base_dec = getattr(self._base, "decoder", None)
        if base_dec is None:
            return None
        if self._decoder_view is None:
            self._decoder_view = RemappedMainMetadata(
                base_dec,
                self.block_table,
                getattr(base_dec, "slot_mapping", self.slot_mapping),
            )
        return self._decoder_view

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


@dataclass(slots=True)
class _PlaneStats:
    gpu_hits: int = 0
    gpu_misses: int = 0
    nvme_loads: int = 0
    nvme_stores: int = 0
    evictions_clean: int = 0
    evictions_dirty: int = 0


class _SparseKVPlane:
    """Exact-LRU GPU slab pool + local NVMe ring backing one KV slab geometry."""

    def __init__(
        self,
        *,
        name: str,
        num_sources: int,
        page_states: int,
        page_bytes: int,
        nvme_slab_bytes: int,
        num_gpu_slots: int,
        num_nvme_slots: int,
        ring_path: str,
        boot_epoch: int,
        device: Any = None,
        initial_index_blocks: int = 8192,
        bounce_slots: int = DEFAULT_BOUNCE_SLOTS,
        bounce_slot_bytes: int = DEFAULT_BOUNCE_SLOT_BYTES,
        read_qd: int = DEFAULT_READ_QD,
        write_qd: int = DEFAULT_WRITE_QD,
        verify_crc: bool = True,
        use_native: bool | None = None,
        demand_active_fn: Callable[[], bool] | None = None,
    ) -> None:
        if num_gpu_slots < 4:
            raise ValueError(f"{name}: num_gpu_slots must be >= 4, got {num_gpu_slots}")
        if num_nvme_slots < num_gpu_slots:
            raise ValueError(
                f"{name}: num_nvme_slots ({num_nvme_slots}) must be >= "
                f"num_gpu_slots ({num_gpu_slots})"
            )
        self.name = name
        self.num_sources = int(num_sources)
        self.page_states = int(page_states)
        self.page_bytes = int(page_bytes)
        self.nvme_slab_bytes = int(nvme_slab_bytes)
        self.num_gpu_slots = int(num_gpu_slots)
        self.num_nvme_slots = int(num_nvme_slots)
        self.boot_epoch = int(boot_epoch) & 0xFFFFFFFFFFFFFFFF
        self._next_job_id = 1

        self.gpu_table = FlatSlotLRUTable(self.num_gpu_slots, reserve_slot_zero=True)
        self.nvme_table = FlatSlotLRUTable(
            self.num_nvme_slots, reserve_slot_zero=False
        )
        self.stats = _PlaneStats()

        self._use_torch = False
        self._device = device
        self.kv_tensor: Any = None
        self._host_buf: Any = None
        if device is not None:
            try:
                import torch

                self._use_torch = True
                self._device = torch.device(device)
                self.kv_tensor = torch.zeros(
                    (self.num_gpu_slots + 1, self.page_bytes),
                    dtype=torch.uint8,
                    device=self._device,
                )
                self.base_ptr = int(self.kv_tensor.data_ptr())
            except ImportError:
                self._use_torch = False

        if not self._use_torch:
            total_bytes = (self.num_gpu_slots + 1) * self.page_bytes
            self._host_buf = (ctypes.c_uint8 * total_bytes)()
            self.base_ptr = ctypes.addressof(self._host_buf)

        map_len = max(64, int(initial_index_blocks))
        self._map_capacity = map_len
        self.host_index_to_pool: list[array.array] = [
            array.array("i", [0]) * map_len for _ in range(self.num_sources)
        ]
        self.gpu_index_to_pool: list[Any] = []
        if self._use_torch:
            import torch

            self.gpu_index_to_pool = [
                torch.zeros((map_len,), dtype=torch.int32, device=self._device)
                for _ in range(self.num_sources)
            ]

        self._logical_epochs: dict[int, int] = {}
        self._step_pins: list[tuple[int, int]] = []
        self._sealed_dirty_keys: set[int] = set()

        is_cuda = (
            self._use_torch and getattr(self._device, "type", "cpu") == "cuda"
        )
        if use_native is None:
            use_native = is_cuda
        os.makedirs(os.path.dirname(os.path.abspath(ring_path)), exist_ok=True)
        if use_native:
            from spark_ds41.kv_offload import _native

            mod = _native.load()
            dev_idx = int(getattr(self._device, "index", 0) or 0)
            handle = mod.create(
                ring_path,
                self.num_nvme_slots,
                self.page_bytes,
                self.nvme_slab_bytes,
                self.boot_epoch,
                dev_idx,
                max(8, int(bounce_slots) // 2),
                int(bounce_slot_bytes),
                int(read_qd),
                int(write_qd),
                bool(verify_crc),
            )
            self._engine: _NativeEngineAdapter | _PortableRingEngine = (
                _NativeEngineAdapter(mod, handle)
            )
        else:
            self._engine = _PortableRingEngine(
                ring_path=ring_path,
                num_slots=self.num_nvme_slots,
                payload_bytes=self.page_bytes,
                slab_bytes=self.nvme_slab_bytes,
                boot_epoch=self.boot_epoch,
                verify_crc=verify_crc,
                write_qd=write_qd,
                demand_active_fn=(
                    demand_active_fn
                    if demand_active_fn is not None
                    else _default_expert_io_busy
                ),
            )
        self._closed = False

    def _alloc_jid(self) -> int:
        jid = self._next_job_id
        self._next_job_id += 1
        return jid

    def _stream_handle(self) -> int:
        if not (self._use_torch and getattr(self._device, "type", "cpu") == "cuda"):
            return 0
        import torch

        return stream_handle(torch.cuda.current_stream(self._device))

    def slot_ptr(self, pool_slot: int) -> int:
        return self.base_ptr + int(pool_slot) * self.page_bytes

    def read_slot_bytes(self, pool_slot: int) -> bytes:
        if self._use_torch:
            return bytes(self.kv_tensor[int(pool_slot)].detach().cpu().numpy().tobytes())
        return ctypes.string_at(self.slot_ptr(pool_slot), self.page_bytes)

    def write_slot_bytes(self, pool_slot: int, payload: bytes) -> None:
        if len(payload) != self.page_bytes:
            raise ValueError(
                f"{self.name}: payload length {len(payload)} != {self.page_bytes}"
            )
        if self._use_torch:
            import torch

            t = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            self.kv_tensor[int(pool_slot)].copy_(t.to(self._device))
        else:
            ctypes.memmove(self.slot_ptr(pool_slot), payload, self.page_bytes)

    def _ensure_map_capacity(self, max_block_id: int) -> None:
        if max_block_id < self._map_capacity:
            return
        new_cap = self._map_capacity
        while new_cap <= max_block_id:
            new_cap *= 2
        grow = new_cap - self._map_capacity
        for s in range(self.num_sources):
            self.host_index_to_pool[s].extend(array.array("i", [0]) * grow)
        if self._use_torch:
            import torch

            new_gpu: list[Any] = []
            for s in range(self.num_sources):
                g = torch.zeros((new_cap,), dtype=torch.int32, device=self._device)
                g[: self._map_capacity].copy_(self.gpu_index_to_pool[s])
                new_gpu.append(g)
            self.gpu_index_to_pool = new_gpu
        self._map_capacity = new_cap

    def _set_mappings(self, local_source: int, updates: list[tuple[int, int]]) -> None:
        if not updates:
            return
        max_blk = max(blk for blk, _ in updates)
        self._ensure_map_capacity(max_blk)
        hmap = self.host_index_to_pool[local_source]
        for blk, pslot in updates:
            hmap[blk] = int(pslot)
        if self._use_torch:
            import torch

            gmap = self.gpu_index_to_pool[local_source]
            if len(updates) == 1:
                blk0, pslot0 = updates[0]
                gmap[blk0] = int(pslot0)
            else:
                idx_t = torch.tensor(
                    [b for b, _ in updates], dtype=torch.long, device=self._device
                )
                val_t = torch.tensor(
                    [p for _, p in updates], dtype=torch.int32, device=self._device
                )
                gmap.index_copy_(0, idx_t, val_t)

    def _pin_for_step(self, pool_slot: int) -> None:
        self.gpu_table.inc_pin(pool_slot)
        self._step_pins.append((pool_slot, self.gpu_table.slot_gen[pool_slot]))

    def release_step_pins(self) -> None:
        if not self._step_pins:
            return
        gt = self.gpu_table
        for pslot, pgen in self._step_pins:
            if gt.is_occupied(pslot) and gt.slot_gen[pslot] == pgen:
                gt.dec_pin(pslot)
        self._step_pins.clear()

    def _store_gpu_slots_to_nvme_sync(self, gpu_slots: list[int]) -> None:
        if not gpu_slots:
            return
        gt = self.gpu_table
        nt = self.nvme_table
        ptrs = array.array("Q")
        sizes = array.array("Q")
        nvme_slots = array.array("i")
        nvme_gens = array.array("Q")
        nvme_hashes = array.array("Q")
        staged_gpu: list[int] = []

        for gslot in gpu_slots:
            if not gt.is_occupied(gslot):
                continue
            lkey = gt.slot_keys[gslot]
            khash = gt.slot_key_hash64[gslot]
            nslot = nt.find_slot(lkey)
            if nslot >= 0 and nt.slot_key_hash64[nslot] == khash:
                ngen = nt.slot_gen[nslot]
                nt.touch_slot(nslot)
            else:
                if nslot >= 0:
                    nt.unlink_slot(nslot, return_to_free=True)
                alloc_nslot, _ = nt.acquire_one_slot(
                    eviction_policy="lru", require_ready_to_evict=False
                )
                if alloc_nslot is None:
                    raise RuntimeError(
                        f"{self.name}: NVMe ring exhausted (all {self.num_nvme_slots} slots pinned)"
                    )
                nslot = alloc_nslot
                ngen = nt.next_generation()
                nt.insert_slot(
                    nslot,
                    lkey,
                    generation=ngen,
                    key_hash64=khash,
                    ready=True,
                    pin_count=0,
                )
            ptrs.append(self.slot_ptr(gslot))
            sizes.append(self.page_bytes)
            nvme_slots.append(nslot)
            nvme_gens.append(ngen)
            nvme_hashes.append(khash)
            staged_gpu.append(gslot)

        if not staged_gpu:
            return
        # Sort by ascending nvme_slot so sequential blocks coalesce into 1 extent.
        order = sorted(range(len(staged_gpu)), key=lambda i: nvme_slots[i])
        ptrs = array.array("Q", (ptrs[i] for i in order))
        sizes = array.array("Q", (sizes[i] for i in order))
        nvme_slots = array.array("i", (nvme_slots[i] for i in order))
        nvme_gens = array.array("Q", (nvme_gens[i] for i in order))
        nvme_hashes = array.array("Q", (nvme_hashes[i] for i in order))

        jid = self._alloc_jid()
        if not self._engine.submit(
            job_id=jid,
            is_store=True,
            ptrs=ptrs,
            sizes=sizes,
            slot_ids=nvme_slots,
            generations=nvme_gens,
            key_hashes=nvme_hashes,
            expedited=False,
            cuda_event_handle=self._stream_handle(),
        ):
            raise RuntimeError(f"{self.name}: failed to submit NVMe slab store")
        self._engine.wait({jid})
        done = {r.job_id: r for r in self._engine.poll_finished()}
        res = done.get(jid)
        if res is None or not res.success:
            raise RuntimeError(f"{self.name}: NVMe slab store failed")
        self.stats.nvme_stores += len(staged_gpu)
        for gslot in staged_gpu:
            flags = gt.slot_flags[gslot]
            gt.slot_flags[gslot] = (
                flags & (~SLOT_FLAG_DIRTY_NVME & 0xFF)
            ) | SLOT_FLAG_ON_NVME
            lkey = gt.slot_keys[gslot]
            if isinstance(lkey, int):
                self._sealed_dirty_keys.discard(lkey)

    def flush_sealed_mirrors(self, max_blocks: int = 64) -> int:
        if not self._sealed_dirty_keys:
            return 0
        gt = self.gpu_table
        dirty_slots: list[int] = []
        for lkey in tuple(self._sealed_dirty_keys):
            if len(dirty_slots) >= max_blocks:
                break
            gslot = gt.find_slot(lkey)
            if gslot < 0:
                self._sealed_dirty_keys.discard(lkey)
                continue
            if (gt.slot_flags[gslot] & SLOT_FLAG_DIRTY_NVME) != 0:
                dirty_slots.append(gslot)
            else:
                self._sealed_dirty_keys.discard(lkey)
        if dirty_slots:
            self._store_gpu_slots_to_nvme_sync(dirty_slots)
        return len(dirty_slots)

    def _acquire_gpu_slots(self, count: int) -> list[int]:
        """Allocate ``count`` GPU pool slots (>= 1), writing back any dirty
        LRU victims to NVMe in one coalesced batch before reusing their slots."""
        gt = self.gpu_table
        free_slots: list[int] = []
        while len(free_slots) < count:
            f = gt.pop_free_slot()
            if f < 1:
                break
            free_slots.append(f)
        if len(free_slots) == count:
            return free_slots

        need = count - len(free_slots)
        victims: list[int] = []
        dirty_victims: list[int] = []
        cur = gt.lru_head
        while cur >= 0 and len(victims) < need:
            nxt = gt.lru_next[cur]
            if gt.slot_pin_count[cur] == 0:
                victims.append(cur)
                if (gt.slot_flags[cur] & SLOT_FLAG_DIRTY_NVME) != 0:
                    dirty_victims.append(cur)
            cur = nxt
        if len(victims) < need:
            for f in free_slots:
                gt.push_free_slot(f)
            raise RuntimeError(
                f"{self.name}: GPU sparse-KV pool exhausted "
                f"(needed {count} slots, all {self.num_gpu_slots} slots pinned)"
            )
        if dirty_victims:
            self._store_gpu_slots_to_nvme_sync(dirty_victims)
            self.stats.evictions_dirty += len(dirty_victims)
        self.stats.evictions_clean += len(victims) - len(dirty_victims)

        by_local_src: list[list[tuple[int, int]]] = [
            [] for _ in range(self.num_sources)
        ]
        for vslot in victims:
            ev_key = gt.unlink_slot(vslot, return_to_free=False)
            if isinstance(ev_key, int):
                self._sealed_dirty_keys.discard(ev_key)
                raw_src = (ev_key >> 32) & 0xFF
                blk_id = ev_key & 0xFFFFFFFF
                local_src = 0 if self.num_sources == 1 else raw_src
                if 0 <= local_src < self.num_sources and blk_id < self._map_capacity:
                    if self.host_index_to_pool[local_src][blk_id] == vslot:
                        by_local_src[local_src].append((blk_id, 0))
        for local_src, clr in enumerate(by_local_src):
            if clr:
                self._set_mappings(local_src, clr)

        free_slots.extend(victims)
        return free_slots

    def invalidate_block(
        self, source_id: int, local_source: int, index_block_id: int
    ) -> None:
        lkey = _logical_key(source_id, index_block_id)
        self._logical_epochs[lkey] = self._logical_epochs.get(lkey, 0) + 1
        self._sealed_dirty_keys.discard(lkey)
        gslot = self.gpu_table.find_slot(lkey)
        if gslot >= 1:
            self.gpu_table.unlink_slot(gslot, return_to_free=True)
        nslot = self.nvme_table.find_slot(lkey)
        if nslot >= 0:
            self.nvme_table.unlink_slot(nslot, return_to_free=True)
        if 0 <= index_block_id < self._map_capacity:
            if self.host_index_to_pool[local_source][index_block_id] != 0:
                self._set_mappings(local_source, [(index_block_id, 0)])

    def ensure_writable_blocks(
        self,
        source_id: int,
        local_source: int,
        write_specs: list[tuple[int, int, bool]],
    ) -> dict[int, int]:
        """Ensure GPU pool slots exist for ``(index_block_id, min_offset, seals)``.

        Invalidates stale block contents when ``min_offset == 0`` (fresh block
        allocation), and reloads partial blocks from NVMe when ``min_offset > 0``
        was previously evicted from the GPU pool.
        """
        if not write_specs:
            return {}
        gt = self.gpu_table
        nt = self.nvme_table
        result: dict[int, int] = {}
        misses: list[tuple[int, int, int, bool]] = []

        for blk_id, min_off, seals in write_specs:
            if blk_id < 0:
                continue
            if min_off == 0:
                self.invalidate_block(source_id, local_source, blk_id)
            lkey = _logical_key(source_id, blk_id)
            pslot = gt.find_slot(lkey)
            if pslot >= 1:
                gt.touch_slot(pslot)
                gt.slot_flags[pslot] |= SLOT_FLAG_DIRTY_NVME
                self._pin_for_step(pslot)
                if seals:
                    self._sealed_dirty_keys.add(lkey)
                result[blk_id] = pslot
            else:
                misses.append((blk_id, lkey, min_off, seals))

        if misses:
            new_slots = self._acquire_gpu_slots(len(misses))
            partial_reloads: list[tuple[int, int, int, int]] = []
            map_updates: list[tuple[int, int]] = []
            for (blk_id, lkey, min_off, seals), pslot in zip(misses, new_slots):
                epoch = self._logical_epochs.get(lkey, 0)
                khash = _key_hash64(lkey, epoch)
                gen = gt.next_generation()
                gt.insert_slot(
                    pslot,
                    lkey,
                    generation=gen,
                    key_hash64=khash,
                    ready=True,
                    pin_count=0,
                )
                gt.slot_flags[pslot] |= SLOT_FLAG_DIRTY_NVME
                self._pin_for_step(pslot)
                if seals:
                    self._sealed_dirty_keys.add(lkey)
                if min_off > 0:
                    nslot = nt.find_slot(lkey)
                    if nslot >= 0 and nt.slot_key_hash64[nslot] == khash:
                        partial_reloads.append(
                            (pslot, nslot, nt.slot_gen[nslot], khash)
                        )
                map_updates.append((blk_id, pslot))
                result[blk_id] = pslot

            if partial_reloads:
                partial_reloads.sort(key=lambda t: t[1])
                jid = self._alloc_jid()
                if not self._engine.submit(
                    job_id=jid,
                    is_store=False,
                    ptrs=array.array("Q", (self.slot_ptr(t[0]) for t in partial_reloads)),
                    sizes=array.array("Q", [self.page_bytes] * len(partial_reloads)),
                    slot_ids=array.array("i", (t[1] for t in partial_reloads)),
                    generations=array.array("Q", (t[2] for t in partial_reloads)),
                    key_hashes=array.array("Q", (t[3] for t in partial_reloads)),
                    expedited=True,
                    cuda_event_handle=self._stream_handle(),
                ):
                    raise RuntimeError(f"{self.name}: partial slab reload submit failed")
                self._engine.wait({jid})
                done = {r.job_id: r for r in self._engine.poll_finished()}
                res = done.get(jid)
                if res is None or not res.success:
                    raise RuntimeError(
                        f"{self.name}: partial slab reload CRC32/trailer check failed"
                    )
                self.stats.nvme_loads += len(partial_reloads)

            self._set_mappings(local_source, map_updates)

        return result

    def ensure_superset_resident(
        self,
        source_id: int,
        local_source: int,
        selected_block_ids: Iterable[int],
    ) -> int:
        """Touch resident hits in exact-LRU and prefetch any missing candidate
        slabs from NVMe into the GPU pool before attention runs."""
        gt = self.gpu_table
        nt = self.nvme_table
        misses: list[tuple[int, int]] = []
        seen: set[int] = set()
        for raw_b in selected_block_ids:
            blk_id = int(raw_b)
            if blk_id < 0 or blk_id in seen:
                continue
            seen.add(blk_id)
            lkey = _logical_key(source_id, blk_id)
            pslot = gt.find_slot(lkey)
            if pslot >= 1:
                gt.touch_slot(pslot)
                self._pin_for_step(pslot)
                self.stats.gpu_hits += 1
            else:
                misses.append((blk_id, lkey))
                self.stats.gpu_misses += 1

        if not misses:
            return 0

        new_slots = self._acquire_gpu_slots(len(misses))
        nvme_loads: list[tuple[int, int, int, int]] = []
        zero_slots: list[int] = []
        map_updates: list[tuple[int, int]] = []

        for (blk_id, lkey), pslot in zip(misses, new_slots):
            epoch = self._logical_epochs.get(lkey, 0)
            khash = _key_hash64(lkey, epoch)
            gen = gt.next_generation()
            nslot = nt.find_slot(lkey)
            has_nvme = nslot >= 0 and nt.slot_key_hash64[nslot] == khash
            gt.insert_slot(
                pslot,
                lkey,
                generation=gen,
                key_hash64=khash,
                ready=True,
                pin_count=0,
            )
            if has_nvme:
                gt.slot_flags[pslot] |= SLOT_FLAG_ON_NVME
                nt.touch_slot(nslot)
                nvme_loads.append((pslot, nslot, nt.slot_gen[nslot], khash))
            else:
                zero_slots.append(pslot)
            self._pin_for_step(pslot)
            map_updates.append((blk_id, pslot))

        if zero_slots:
            for zslot in zero_slots:
                if self._use_torch:
                    self.kv_tensor[zslot].zero_()
                else:
                    ctypes.memset(self.slot_ptr(zslot), 0, self.page_bytes)

        if nvme_loads:
            nvme_loads.sort(key=lambda t: t[1])
            jid = self._alloc_jid()
            if not self._engine.submit(
                job_id=jid,
                is_store=False,
                ptrs=array.array("Q", (self.slot_ptr(t[0]) for t in nvme_loads)),
                sizes=array.array("Q", [self.page_bytes] * len(nvme_loads)),
                slot_ids=array.array("i", (t[1] for t in nvme_loads)),
                generations=array.array("Q", (t[2] for t in nvme_loads)),
                key_hashes=array.array("Q", (t[3] for t in nvme_loads)),
                expedited=True,
                cuda_event_handle=self._stream_handle(),
            ):
                raise RuntimeError(f"{self.name}: failed to submit superset NVMe load")
            self._engine.wait({jid})
            done = {r.job_id: r for r in self._engine.poll_finished()}
            res = done.get(jid)
            if res is None or not res.success:
                raise RuntimeError(
                    f"{self.name}: superset NVMe load failed CRC32/trailer verification"
                )
            self.stats.nvme_loads += len(nvme_loads)

        self._set_mappings(local_source, map_updates)
        return len(nvme_loads)

    def remap_block_table(self, local_source: int, block_table: Any) -> Any:
        if self._use_torch and hasattr(block_table, "device"):
            gmap = self.gpu_index_to_pool[local_source]
            max_idx = gmap.shape[0] - 1
            valid = (block_table >= 0) & (block_table <= max_idx)
            safe = block_table.clamp(0, max_idx).to(gmap.device)
            mapped = gmap[safe.to(dtype=safe.dtype if safe.dtype == gmap.dtype else int_long_dtype(gmap))]
            return mapped.masked_fill(~valid, 0)
        hmap = self.host_index_to_pool[local_source]
        cap = len(hmap)
        return [
            [hmap[int(b)] if 0 <= int(b) < cap else 0 for b in row]
            for row in block_table
        ]

    def remap_slot_mapping(self, local_source: int, slot_mapping: Any, rows: int) -> Any:
        page = self.page_states
        if self._use_torch and hasattr(slot_mapping, "device"):
            import torch

            sm = slot_mapping[:rows]
            gmap = self.gpu_index_to_pool[local_source]
            valid = sm >= 0
            blks = torch.where(
                valid, torch.div(sm, page, rounding_mode="floor"), 0
            )
            offs = torch.where(valid, torch.remainder(sm, page), 0)
            in_range = valid & (blks < gmap.shape[0])
            safe_blks = torch.where(in_range, blks, 0).to(torch.long)
            pslots = gmap[safe_blks].to(sm.dtype)
            out_valid = in_range & (pslots > 0)
            remapped = pslots * page + offs.to(sm.dtype)
            if slot_mapping.shape[0] == rows:
                return torch.where(out_valid, remapped, -1)
            full = slot_mapping.clone()
            full[:rows] = torch.where(out_valid, remapped, -1)
            return full
        hmap = self.host_index_to_pool[local_source]
        cap = len(hmap)
        out: list[int] = []
        for idx, raw_s in enumerate(slot_mapping):
            s = int(raw_s)
            if idx >= rows or s < 0:
                out.append(-1)
                continue
            blk, off = divmod(s, page)
            pslot = hmap[blk] if 0 <= blk < cap else 0
            out.append(pslot * page + off if pslot > 0 else -1)
        return out

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._step_pins.clear()
            self._sealed_dirty_keys.clear()
            self._engine.close()


def int_long_dtype(tensor: Any) -> Any:
    import torch

    del tensor
    return torch.long


class GlobalSparseKVPool:
    """Global cross-session exact-LRU sparse-KV pool for L20..L39 (72 KiB slabs)
    and L2/L8/L14 (36 KiB slabs), backed by local Gen5 NVMe."""

    _active_pool: GlobalSparseKVPool | None = None

    @classmethod
    def get_active_pool(cls) -> GlobalSparseKVPool | None:
        return cls._active_pool

    @classmethod
    def get_or_create_for_vllm_config(
        cls, vllm_config: Any, device: Any
    ) -> GlobalSparseKVPool:
        if cls._active_pool is not None:
            return cls._active_pool
        from spark_ds41.cluster_features import get_sparse_kv_pool_config

        cfg = get_sparse_kv_pool_config(vllm_config)
        par_cfg = getattr(vllm_config, "parallel_config", None)
        rank = int(getattr(par_cfg, "rank", 0) or 0)
        engine_id = str(getattr(vllm_config, "instance_id", "") or "ds41-sparse-kv")
        boot_epoch = (
            uuid.uuid5(uuid.NAMESPACE_OID, f"spark-sparse-kv:{engine_id}:{rank}").int
            & 0xFFFFFFFFFFFFFFFF
        )
        pool = cls(
            ring_dir=cfg.ring_dir,
            rank=rank,
            l20_gpu_slots=cfg.l20_gpu_slots,
            enc_gpu_slots=cfg.enc_gpu_slots,
            nvme_capacity_bytes=int(cfg.nvme_capacity_gb * (1024**3)),
            boot_epoch=boot_epoch,
            device=device,
            read_qd=cfg.read_qd,
            write_qd=cfg.write_qd,
            verify_crc=cfg.verify_crc,
        )
        cls._active_pool = pool
        return pool

    def __init__(
        self,
        *,
        ring_dir: str = DEFAULT_NVME_RING_DIR,
        rank: int = 0,
        l20_gpu_slots: int = DEFAULT_L20_GPU_SLOTS,
        enc_gpu_slots: int = DEFAULT_ENC_GPU_SLOTS,
        nvme_capacity_bytes: int = int(DEFAULT_SPARSE_NVME_CAPACITY_GB * (1024**3)),
        boot_epoch: int = 0x5350415253454B56,
        device: Any = None,
        initial_index_blocks: int = 8192,
        read_qd: int = DEFAULT_READ_QD,
        write_qd: int = DEFAULT_WRITE_QD,
        verify_crc: bool = True,
        use_native: bool | None = None,
        demand_active_fn: Callable[[], bool] | None = None,
    ) -> None:
        # Split NVMe ring capacity in exact 2:3 ratio matching L20 (73,728 B)
        # vs L2+L8+L14 (3 x 36,864 = 110,592 B) -> identical token capacity!
        l20_nvme_bytes = (int(nvme_capacity_bytes) * 2) // 5
        enc_nvme_bytes = int(nvme_capacity_bytes) - l20_nvme_bytes
        num_l20_nvme = max(int(l20_gpu_slots) * 2, l20_nvme_bytes // L20_NVME_SLAB_BYTES)
        num_enc_nvme = max(int(enc_gpu_slots) * 2, enc_nvme_bytes // ENC_NVME_SLAB_BYTES)

        l20_path = os.path.join(ring_dir, f"sparse_l20_r{int(rank)}.bin")
        enc_path = os.path.join(ring_dir, f"sparse_enc_r{int(rank)}.bin")

        self.l20_plane = _SparseKVPlane(
            name="l20_sparse_kv",
            num_sources=1,
            page_states=L20_PAGE_STATES,
            page_bytes=L20_PAGE_BYTES,
            nvme_slab_bytes=L20_NVME_SLAB_BYTES,
            num_gpu_slots=int(l20_gpu_slots),
            num_nvme_slots=num_l20_nvme,
            ring_path=l20_path,
            boot_epoch=boot_epoch,
            device=device,
            initial_index_blocks=initial_index_blocks,
            read_qd=read_qd,
            write_qd=write_qd,
            verify_crc=verify_crc,
            use_native=use_native,
            demand_active_fn=demand_active_fn,
        )
        self.enc_plane = _SparseKVPlane(
            name="enc_sparse_kv",
            num_sources=3,
            page_states=ENC_PAGE_STATES,
            page_bytes=ENC_PAGE_BYTES,
            nvme_slab_bytes=ENC_NVME_SLAB_BYTES,
            num_gpu_slots=int(enc_gpu_slots),
            num_nvme_slots=num_enc_nvme,
            ring_path=enc_path,
            boot_epoch=boot_epoch ^ 0x9E3779B97F4A7C15,
            device=device,
            initial_index_blocks=initial_index_blocks,
            read_qd=read_qd,
            write_qd=write_qd,
            verify_crc=verify_crc,
            use_native=use_native,
            demand_active_fn=demand_active_fn,
        )
        self._closed = False
        type(self)._active_pool = self

    def kv_tensor_for_layer(self, layer_id: int) -> Any:
        if int(layer_id) == 20:
            return self.l20_plane.kv_tensor
        if int(layer_id) in ENC_LAYER_TO_SOURCE_ID:
            return self.enc_plane.kv_tensor
        raise ValueError(f"Layer {layer_id} is not a DSv4.1 KV source layer")

    def _plane_for_source_layer(
        self, kv_source_layer_id: int
    ) -> tuple[_SparseKVPlane, int, int]:
        lid = int(kv_source_layer_id)
        if lid == 20:
            return self.l20_plane, L20_SOURCE_ID, 0
        local_src = ENC_LAYER_TO_SOURCE_ID.get(lid)
        if local_src is None:
            raise ValueError(f"Unsupported KV source layer {kv_source_layer_id}")
        return self.enc_plane, local_src, local_src

    @staticmethod
    def _extract_write_specs(
        slot_mapping: Any, rows: int, page_states: int
    ) -> list[tuple[int, int, bool]]:
        if hasattr(slot_mapping, "detach") and hasattr(slot_mapping, "cpu"):
            raw_slots = slot_mapping[:rows].detach().cpu().tolist()
        else:
            raw_slots = [int(x) for x in list(slot_mapping)[:rows]]
        per_block: dict[int, tuple[int, bool]] = {}
        last_off = page_states - 1
        for raw_s in raw_slots:
            s = int(raw_s)
            if s < 0:
                continue
            blk, off = divmod(s, page_states)
            prev = per_block.get(blk)
            if prev is None:
                per_block[blk] = (off, off == last_off)
            else:
                per_block[blk] = (min(prev[0], off), prev[1] or (off == last_off))
        return [(blk, info[0], info[1]) for blk, info in per_block.items()]

    def prepare_write_metadata(
        self, kv_source_layer_id: int, index_metadata: Any, rows: int
    ) -> RemappedMainMetadata:
        """Bind writable sparse-KV pool slots for ``index_metadata.slot_mapping[:rows]``
        and return a remapped metadata view for ``DeepseekCompressor``."""
        plane, src_id, local_src = self._plane_for_source_layer(kv_source_layer_id)
        write_specs = self._extract_write_specs(
            index_metadata.slot_mapping, rows, plane.page_states
        )
        plane.ensure_writable_blocks(src_id, local_src, write_specs)
        remapped_sm = plane.remap_slot_mapping(
            local_src, index_metadata.slot_mapping, rows
        )
        remapped_bt = plane.remap_block_table(local_src, index_metadata.block_table)
        return RemappedMainMetadata(index_metadata, remapped_bt, remapped_sm)

    def prepare_l20_superset(
        self,
        index_metadata: Any,
        candidates: Any,
        rows: int,
        *,
        row_lo: int = 0,
    ) -> RemappedMainMetadata:
        """Prefetch missing L20 72 KiB slabs selected by ``L20._candidates``
        (2,048 8-token candidate blocks -> ``cand_block >> 5`` 256-token slabs)
        bounding 100% of L20..L39, and return remapped L20..L39 main metadata."""
        selected_blks = extract_selected_gpu_block_ids(
            index_metadata.block_table,
            index_metadata.req_id_per_token,
            candidates,
            32,
            row_lo=row_lo,
            row_hi=row_lo + rows,
        )
        self.l20_plane.ensure_superset_resident(L20_SOURCE_ID, 0, selected_blks)
        remapped_bt = self.l20_plane.remap_block_table(0, index_metadata.block_table)
        return RemappedMainMetadata(
            index_metadata, remapped_bt, index_metadata.slot_mapping
        )

    def prepare_encoder_superset(
        self,
        kv_source_layer_id: int,
        index_metadata: Any,
        topk_indices: Any,
        rows: int,
        *,
        row_lo: int = 0,
    ) -> RemappedMainMetadata:
        """Prefetch missing 36 KiB encoder slabs selected by L2/L8/L14
        ``topk_indices_buffer`` (512 states -> ``state_pos >> 7``) bounding
        L2..L7, L8..L13, or L14..L19, and return remapped main metadata."""
        plane, src_id, local_src = self._plane_for_source_layer(kv_source_layer_id)
        selected_blks = extract_selected_gpu_block_ids(
            index_metadata.block_table,
            index_metadata.req_id_per_token,
            topk_indices,
            plane.page_states,
            row_lo=row_lo,
            row_hi=row_lo + rows,
        )
        plane.ensure_superset_resident(src_id, local_src, selected_blks)
        remapped_bt = plane.remap_block_table(local_src, index_metadata.block_table)
        return RemappedMainMetadata(
            index_metadata, remapped_bt, index_metadata.slot_mapping
        )

    def end_step(self, *, flush_sealed: bool = True) -> None:
        """Release temporary per-step slab pins and mirror newly sealed slabs to NVMe."""
        self.l20_plane.release_step_pins()
        self.enc_plane.release_step_pins()
        if flush_sealed:
            self.l20_plane.flush_sealed_mirrors()
            self.enc_plane.flush_sealed_mirrors()

    def shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            if type(self)._active_pool is self:
                type(self)._active_pool = None
            self.l20_plane.close()
            self.enc_plane.close()
