# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side bounded LRU slab allocator for local-NVMe KV offloading."""

from __future__ import annotations

import struct
from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from spark_ds41.kv_offload.spec import NVMeLoadStoreSpec


def offload_key_hash64(key: OffloadKey) -> int:
    """Deterministic 64-bit fingerprint embedded in each NVMe slab trailer."""
    raw: bytes
    if isinstance(key, tuple):
        block_hash, group_idx = key
        raw = bytes(block_hash) + struct.pack("<I", int(group_idx) & 0xFFFFFFFF)
    else:
        raw = bytes(key)
    # FNV-1a 64-bit over raw key bytes (fast, deterministic, zero external deps).
    h = 0xCBF29CE484222325
    for b in raw:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


@dataclass(slots=True)
class _SlabEntry:
    key: OffloadKey
    slot_id: int
    generation: int
    key_hash64: int
    ready: bool = False  # False while store is in flight; True once all ranks ack.
    pin_count: int = 0  # Active in-flight stores, committed plans, and loads.


class SparkNVMeOffloadingManager(OffloadingManager):
    """Fixed-capacity LRU ring allocator for local-NVMe KV cache slabs.

    Correctness invariants enforced here:
      1. **Strict pin safety**: A slab is pinned (`pin_count > 0`) while being
         stored, committed for a scheduled load plan, or actively loading.
         Pinned slabs are NEVER evicted. If every slab is pinned, ``prepare_store``
         defers the remaining keys via ``keys_to_retry`` (respecting vLLM's
         per-group cut invariant).
      2. **All-rank readiness**: A slab enters ``ready=False`` during store and
         transitions to ``ready=True`` only when ``on_step_end`` receives a
         successful ``CompletedTransfer`` (which ``OffloadingConnectorScheduler``
         emits only after every TP/PP worker rank acknowledges completion).
      3. **Write-wear gate**: Requests shorter than ``min_offload_tokens`` are
         not written to SSD, preventing throwaway short prompts from churning
         NVMe while keeping prefix continuity intact once a conversation crosses
         the threshold.
      4. **Fail-closed reset**: ``reset_cache()`` invalidates all entries and
         bumps the monotonic generation counter so stale slabs can never match.
    """

    def __init__(
        self,
        num_slots: int,
        slab_bytes: int,
        boot_epoch: int,
        min_offload_tokens: int = 4096,
        ring_dir: str = "",
        capacity_bytes: int | None = None,
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        self.medium = Medium.STORAGE
        self._num_slots = int(num_slots)
        self._slab_bytes = int(slab_bytes)
        self._boot_epoch = int(boot_epoch) & 0xFFFFFFFFFFFFFFFF
        self._min_offload_tokens = int(min_offload_tokens)
        self._ring_dir = str(ring_dir)
        self._capacity_bytes = (
            int(capacity_bytes)
            if capacity_bytes is not None
            else self._num_slots * self._slab_bytes
        )

        self._generation: int = 1
        self._free_slots: list[int] = list(range(self._num_slots - 1, -1, -1))
        # OrderedDict maintains LRU order: oldest at front, MRU at back.
        self._entries: OrderedDict[OffloadKey, _SlabEntry] = OrderedDict()
        # req_id -> keys pinned by commit_hits(), released on prepare_load() or
        # on_schedule_end() if the request was not scheduled.
        self._committed_pins: dict[str, list[OffloadKey]] = {}
        self._pending_events: list[OffloadingEvent] = []

    @property
    def num_slots(self) -> int:
        return self._num_slots

    def config_info(self) -> list[dict[str, str]]:
        return [
            {
                "nvme_ring_dir": self._ring_dir,
                "nvme_capacity_bytes": str(self._capacity_bytes),
                "nvme_num_slots": str(self._num_slots),
            }
        ]

    @property
    def num_resident(self) -> int:
        return sum(1 for e in self._entries.values() if e.ready)

    @property
    def num_pinned(self) -> int:
        return sum(1 for e in self._entries.values() if e.pin_count > 0)

    def _next_generation(self) -> int:
        gen = self._generation
        self._generation = (gen + 1) & 0xFFFFFFFFFFFFFFFF
        if self._generation == 0:
            self._generation = 1
        return gen

    def _acquire_slot(self) -> tuple[int | None, OffloadKey | None]:
        """Allocate a free ring slab, or evict the oldest unpinned LRU slab."""
        if self._free_slots:
            return self._free_slots.pop(), None
        for evict_key, entry in self._entries.items():
            if entry.pin_count == 0 and entry.ready:
                del self._entries[evict_key]
                return entry.slot_id, evict_key
        return None, None

    def _release_committed_pins(self, req_id: str) -> None:
        pinned = self._committed_pins.pop(req_id, None)
        if not pinned:
            return
        for key in pinned:
            entry = self._entries.get(key)
            if entry is not None and entry.pin_count > 0:
                entry.pin_count -= 1

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        del req_context
        return RequestOffloadingContext()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        del req_context
        entry = self._entries.get(key)
        if entry is None:
            return LookupResult.MISS
        if not entry.ready:
            return LookupResult.HIT_PENDING
        self._entries.move_to_end(key)
        return LookupResult.HIT

    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        if not keys:
            return None
        unique_keys = list(dict.fromkeys(keys))
        entries: list[_SlabEntry] = []
        for key in unique_keys:
            entry = self._entries.get(key)
            if entry is None or not entry.ready:
                return None
            entries.append(entry)

        # Release any prior uncommitted plan for this request before pinning anew.
        self._release_committed_pins(req_context.req_id)
        for entry in entries:
            entry.pin_count += 1
            self._entries.move_to_end(entry.key)
        self._committed_pins[req_context.req_id] = unique_keys
        return dict.fromkeys(unique_keys, CacheHitSource.DISK)

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        slot_ids: list[int] = []
        generations: list[int] = []
        key_hashes: list[int] = []
        # Pin every key for the duration of the async load, then release commit pins.
        for key in keys:
            entry = self._entries.get(key)
            if entry is None or not entry.ready:
                raise KeyError(f"NVMe slab missing or unready during prepare_load: {key!r}")
            entry.pin_count += 1
            self._entries.move_to_end(key)
            slot_ids.append(entry.slot_id)
            generations.append(entry.generation)
            key_hashes.append(entry.key_hash64)
        self._release_committed_pins(req_context.req_id)
        return NVMeLoadStoreSpec(
            slot_ids=slot_ids,
            generations=generations,
            key_hashes=key_hashes,
            boot_epoch=self._boot_epoch,
        )

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
    ) -> PrepareStoreOutput | None:
        del trigger
        # Write-wear gate: skip tiny throwaway prompts (< min_offload_tokens).
        # Once a multi-turn conversation crosses min_offload_tokens in its prompt,
        # turn N's prompt is >= min_offload_tokens so chunks 0..M offload cleanly.
        prompt_tokens = req_context.num_prompt_tokens
        if (
            self._min_offload_tokens > 0
            and prompt_tokens is not None
            and prompt_tokens < self._min_offload_tokens
        ):
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=NVMeLoadStoreSpec([], [], [], self._boot_epoch),
                evicted_keys=[],
                keys_to_retry=[],
            )

        keys_to_store: list[OffloadKey] = []
        slot_ids: list[int] = []
        generations: list[int] = []
        key_hashes: list[int] = []
        evicted_keys: list[OffloadKey] = []
        keys_to_retry: list[OffloadKey] = []
        # Per-group cut tracking required by OnComputeStoreHandler: once any key
        # in a group cannot allocate a slab, all remaining offered keys in that
        # group must be placed in keys_to_retry.
        exhausted_groups: set[int] = set()
        seen_in_batch: set[OffloadKey] = set()

        for key in keys:
            gid = get_offload_group_idx(key)
            if gid in exhausted_groups:
                keys_to_retry.append(key)
                continue
            if key in self._entries or key in seen_in_batch:
                if key in self._entries:
                    self._entries.move_to_end(key)
                continue
            slot_id, evicted_key = self._acquire_slot()
            if slot_id is None:
                exhausted_groups.add(gid)
                keys_to_retry.append(key)
                continue
            if evicted_key is not None:
                evicted_keys.append(evicted_key)
            gen = self._next_generation()
            khash = offload_key_hash64(key)
            self._entries[key] = _SlabEntry(
                key=key,
                slot_id=slot_id,
                generation=gen,
                key_hash64=khash,
                ready=False,
                pin_count=1,
            )
            seen_in_batch.add(key)
            keys_to_store.append(key)
            slot_ids.append(slot_id)
            generations.append(gen)
            key_hashes.append(khash)

        if evicted_keys:
            self._pending_events.append(
                OffloadingEvent(
                    keys=list(evicted_keys),
                    medium=self.medium,
                    removed=True,
                )
            )

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=NVMeLoadStoreSpec(
                slot_ids=slot_ids,
                generations=generations,
                key_hashes=key_hashes,
                boot_epoch=self._boot_epoch,
            ),
            evicted_keys=evicted_keys,
            keys_to_retry=keys_to_retry,
        )

    def on_step_end(self, context: StepEndContext) -> StepResult:
        events = self._pending_events
        self._pending_events = []

        for transfer in context.transfers:
            if transfer.trigger is not None:
                # Completed store job (after all TP/PP workers reported).
                stored_ok: list[OffloadKey] = []
                for key in transfer.keys:
                    entry = self._entries.get(key)
                    if entry is None:
                        continue
                    if entry.pin_count > 0:
                        entry.pin_count -= 1
                    if transfer.success:
                        entry.ready = True
                        self._entries.move_to_end(key)
                        stored_ok.append(key)
                    elif not entry.ready and entry.pin_count == 0:
                        del self._entries[key]
                        self._free_slots.append(entry.slot_id)
                if stored_ok:
                    events.append(
                        OffloadingEvent(
                            keys=stored_ok,
                            medium=self.medium,
                            removed=False,
                            req_context=transfer.req_context,
                        )
                    )
            else:
                # Completed load job: unpin every loaded slab.
                for key in transfer.keys:
                    entry = self._entries.get(key)
                    if entry is None:
                        continue
                    if entry.pin_count > 0:
                        entry.pin_count -= 1
                    if not transfer.success and entry.pin_count == 0:
                        # Corrupt/unreadable slab detected by at least one rank:
                        # evict it from the index so future lookups recompute.
                        del self._entries[key]
                        self._free_slots.append(entry.slot_id)
                        events.append(
                            OffloadingEvent(
                                keys=[key],
                                medium=self.medium,
                                removed=True,
                                metadata_only=True,
                            )
                        )

        return StepResult(pending=False, events=events)

    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        live = set(context.live_plan_req_ids)
        stale_reqs = [req_id for req_id in self._committed_pins if req_id not in live]
        for req_id in stale_reqs:
            self._release_committed_pins(req_id)
        return False

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._release_committed_pins(req_context.req_id)

    def reset_cache(self) -> None:
        if self._entries:
            self._pending_events.append(
                OffloadingEvent(
                    keys=list(self._entries.keys()),
                    medium=self.medium,
                    removed=True,
                )
            )
        self._entries.clear()
        self._committed_pins.clear()
        self._free_slots = list(range(self._num_slots - 1, -1, -1))
        self._next_generation()

    def shutdown(self) -> None:
        self._entries.clear()
        self._committed_pins.clear()
        self._pending_events.clear()
