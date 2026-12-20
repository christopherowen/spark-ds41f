# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side bounded LRU slab allocator for local-NVMe KV offloading."""

from __future__ import annotations

import heapq
import struct
from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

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
    parent_key: OffloadKey | None = None
    children: set[OffloadKey] = field(default_factory=set)
    last_touch_tick: int = 0


VALID_EVICTION_POLICIES = ("leaf_first", "lru")


class SparkNVMeOffloadingManager(OffloadingManager):
    """Fixed-capacity slab allocator for local-NVMe KV cache offloading.

    Correctness and performance invariants enforced here:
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
      4. **Causal leaf-first eviction & contiguous extent ordering**: Under
         ``eviction_policy="leaf_first"``, causal prefix chains track parent/child
         successors in O(1) via ``_leaf_lru`` so tail leaves are trimmed first
         (never punching root holes that orphan downstream 1M-context blocks and
         protecting shared multi-branch system-prompt roots), while batch-acquired
         ``slot_id``s are sorted ascending so sequential blocks land contiguously
         on disk for multi-slab coalesced ``io_uring`` reads/writes.
      5. **Fail-closed reset**: ``reset_cache()`` invalidates all entries and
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
        *,
        eviction_policy: str = "lru",
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        if eviction_policy not in VALID_EVICTION_POLICIES:
            raise ValueError(
                f"eviction_policy must be one of {VALID_EVICTION_POLICIES}, "
                f"got {eviction_policy!r}"
            )
        self.medium = Medium.STORAGE
        self._num_slots = int(num_slots)
        self._slab_bytes = int(slab_bytes)
        self._boot_epoch = int(boot_epoch) & 0xFFFFFFFFFFFFFFFF
        self._min_offload_tokens = int(min_offload_tokens)
        self._ring_dir = str(ring_dir)
        self._eviction_policy = eviction_policy
        self._capacity_bytes = (
            int(capacity_bytes)
            if capacity_bytes is not None
            else self._num_slots * self._slab_bytes
        )

        self._generation: int = 1
        self._touch_tick: int = 0
        # Min-heap dispenses lowest-offset contiguous free slots first.
        self._free_heap: list[int] = list(range(self._num_slots))
        # OrderedDict maintains global LRU order: oldest at front, MRU at back.
        self._entries: OrderedDict[OffloadKey, _SlabEntry] = OrderedDict()
        # O(1) secondary LRU of causal leaf entries (len(entry.children) == 0).
        self._leaf_lru: OrderedDict[OffloadKey, None] = OrderedDict()
        # (req_id, group_idx) -> last causal prefix key hit or stored by request.
        self._req_tail_by_group: dict[tuple[str, int], OffloadKey] = {}
        # req_id -> keys pinned by commit_hits(), released on prepare_load() or
        # on_schedule_end() if the request was not scheduled.
        self._committed_pins: dict[str, list[OffloadKey]] = {}
        self._pending_events: list[OffloadingEvent] = []

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def eviction_policy(self) -> str:
        return self._eviction_policy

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

    def _next_touch_tick(self) -> int:
        self._touch_tick += 1
        return self._touch_tick

    def _touch_entry(self, entry: _SlabEntry) -> None:
        entry.last_touch_tick = self._next_touch_tick()
        self._entries.move_to_end(entry.key)
        if entry.key in self._leaf_lru:
            self._leaf_lru.move_to_end(entry.key)

    def _touch_with_ancestors(
        self, entry: _SlabEntry, *, floor_tick: int
    ) -> None:
        """Refresh ``entry`` and any older causal ancestors under ``leaf_first``.

        Handles both split GPU+NVMe hits (where leading GPU-resident blocks are
        skipped by ``commit_hits``/``prepare_load``/``OnComputeStoreHandler``)
        and sparse SWA window recalls (where only the trailing window chunk is
        loaded while intermediate fallback checkpoints remain unqueried).
        """
        if self._eviction_policy == "leaf_first" and entry.parent_key is not None:
            ancestors: list[_SlabEntry] = []
            anc_key = entry.parent_key
            max_hops = len(self._entries)
            while anc_key is not None and len(ancestors) < max_hops:
                anc = self._entries.get(anc_key)
                if anc is None or anc.last_touch_tick >= floor_tick:
                    break
                ancestors.append(anc)
                anc_key = anc.parent_key
            for anc in reversed(ancestors):
                self._touch_entry(anc)
        self._touch_entry(entry)

    def _is_causal_ancestor(
        self, ancestor_key: OffloadKey, descendant_key: OffloadKey
    ) -> bool:
        """Return True if ``ancestor_key`` is an ancestor of ``descendant_key``."""
        cur_key: OffloadKey | None = descendant_key
        max_hops = len(self._entries)
        hops = 0
        while cur_key is not None and hops < max_hops:
            if cur_key == ancestor_key:
                return True
            cur = self._entries.get(cur_key)
            if cur is None:
                return False
            cur_key = cur.parent_key
            hops += 1
        return False

    def _link_causal_parent(
        self, parent_key: OffloadKey | None, child_entry: _SlabEntry
    ) -> None:
        """Link a newly inserted child entry to its immediate causal prefix block.

        Called only on freshly created entries (``len(child_entry.children) == 0``),
        which guarantees the causal graph remains a strict forest with zero cycles.
        """
        if (
            parent_key is None
            or parent_key == child_entry.key
            or child_entry.parent_key is not None
            or child_entry.children
        ):
            return
        parent = self._entries.get(parent_key)
        if parent is None:
            return
        child_entry.parent_key = parent_key
        was_leaf = not parent.children
        parent.children.add(child_entry.key)
        if was_leaf:
            self._leaf_lru.pop(parent_key, None)

    def _unlink_and_remove(
        self, key: OffloadKey, *, promote_parent_front: bool = False
    ) -> _SlabEntry | None:
        """Remove ``key`` from ``_entries``/``_leaf_lru`` and repair causal links."""
        entry = self._entries.pop(key, None)
        if entry is None:
            return None
        self._leaf_lru.pop(key, None)

        parent_key = entry.parent_key
        entry.parent_key = None
        if parent_key is not None:
            parent = self._entries.get(parent_key)
            if parent is not None:
                parent.children.discard(key)
                if not parent.children:
                    self._leaf_lru[parent.key] = None
                    if promote_parent_front and len(self._leaf_lru) > 1:
                        front_key = next(iter(self._leaf_lru))
                        front_entry = self._entries.get(front_key)
                        if (
                            front_entry is not None
                            and parent.last_touch_tick <= front_entry.last_touch_tick
                        ):
                            self._leaf_lru.move_to_end(parent.key, last=False)

        if entry.children:
            for ck in tuple(entry.children):
                child = self._entries.get(ck)
                if child is not None and child.parent_key == key:
                    child.parent_key = None
            entry.children.clear()

        return entry

    def _acquire_one_slot(self) -> tuple[int | None, OffloadKey | None]:
        """Allocate one free ring slab, or evict one unpinned ready slab."""
        if self._free_heap:
            return heapq.heappop(self._free_heap), None

        if self._eviction_policy == "leaf_first":
            for evict_key in self._leaf_lru:
                entry = self._entries.get(evict_key)
                if entry is not None and entry.pin_count == 0 and entry.ready:
                    removed = self._unlink_and_remove(
                        evict_key, promote_parent_front=True
                    )
                    assert removed is not None
                    return removed.slot_id, evict_key

        for evict_key, entry in self._entries.items():
            if entry.pin_count == 0 and entry.ready:
                removed = self._unlink_and_remove(
                    evict_key, promote_parent_front=False
                )
                assert removed is not None
                return removed.slot_id, evict_key
        return None, None

    def _acquire_slots_for_group(
        self, count: int
    ) -> tuple[list[int], list[OffloadKey]]:
        """Acquire up to ``count`` slots and sort their ``slot_id``s ascending so
        sequential blocks in a group land at contiguous forward disk offsets."""
        acquired_slots: list[int] = []
        evicted_keys: list[OffloadKey] = []
        for _ in range(count):
            slot_id, evicted_key = self._acquire_one_slot()
            if slot_id is None:
                break
            acquired_slots.append(slot_id)
            if evicted_key is not None:
                evicted_keys.append(evicted_key)
        if len(acquired_slots) > 1:
            acquired_slots.sort()
        return acquired_slots, evicted_keys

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
        entry = self._entries.get(key)
        if entry is None:
            return LookupResult.MISS
        if not entry.ready:
            return LookupResult.HIT_PENDING
        self._touch_entry(entry)
        if req_context is not None:
            req_id = getattr(req_context, "req_id", None)
            if req_id is not None:
                tail_slot = (req_id, get_offload_group_idx(key))
                prev_tail = self._req_tail_by_group.get(tail_slot)
                # OffloadingConnectorScheduler._sliding_window_lookup probes
                # window chunks backward (end-1, end-2, ...); never regress
                # the recorded causal tail from a deeper descendant to its ancestor.
                if prev_tail is None or not self._is_causal_ancestor(key, prev_tail):
                    self._req_tail_by_group[tail_slot] = key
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
        floor_tick = self._touch_tick + 1
        for entry in entries:
            entry.pin_count += 1
            self._touch_with_ancestors(entry, floor_tick=floor_tick)
            gid = get_offload_group_idx(entry.key)
            self._req_tail_by_group[(req_context.req_id, gid)] = entry.key
        self._committed_pins[req_context.req_id] = unique_keys
        return dict.fromkeys(unique_keys, CacheHitSource.DISK)

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        slot_ids: list[int] = []
        generations: list[int] = []
        key_hashes: list[int] = []
        floor_tick = self._touch_tick + 1
        # Pin every key for the duration of the async load, then release commit pins.
        for key in keys:
            entry = self._entries.get(key)
            if entry is None or not entry.ready:
                raise KeyError(f"NVMe slab missing or unready during prepare_load: {key!r}")
            entry.pin_count += 1
            self._touch_with_ancestors(entry, floor_tick=floor_tick)
            gid = get_offload_group_idx(key)
            self._req_tail_by_group[(req_context.req_id, gid)] = key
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

        # Partition incoming keys in causal order while preserving per-group cut
        # tracking required by OnComputeStoreHandler: once any key in a group
        # cannot allocate a slab, all remaining offered keys in that group must
        # be placed in keys_to_retry.
        exhausted_groups: set[int] = set()
        seen_in_batch: set[OffloadKey] = set()
        candidates_by_group: OrderedDict[int, list[OffloadKey]] = OrderedDict()
        ordered_events: list[tuple[str, int, OffloadKey]] = []

        req_id = req_context.req_id
        floor_tick = self._touch_tick + 1
        for key in keys:
            gid = get_offload_group_idx(key)
            if key in self._entries or key in seen_in_batch:
                existing = self._entries.get(key)
                if existing is not None:
                    # Refresh already-resident prefix slabs BEFORE slot eviction
                    # runs below so a 100%-GPU-hit turn offering [A_0..A_k, A_{k+1}]
                    # updates A_0..A_k to MRU first and never self-evicts A_k.
                    self._touch_with_ancestors(existing, floor_tick=floor_tick)
                ordered_events.append(("existing", gid, key))
                continue
            seen_in_batch.add(key)
            candidates_by_group.setdefault(gid, []).append(key)
            ordered_events.append(("new", gid, key))

        for gid in candidates_by_group:
            prev_key = self._req_tail_by_group.get((req_id, gid))
            if prev_key is not None:
                prev_entry = self._entries.get(prev_key)
                if prev_entry is not None and prev_entry.last_touch_tick < floor_tick:
                    self._touch_with_ancestors(prev_entry, floor_tick=floor_tick)

        # Acquire contiguous-sorted slot batches per group in group encounter order.
        group_allocs: dict[int, list[int]] = {}
        for gid, gkeys in candidates_by_group.items():
            g_slots, g_evicted = self._acquire_slots_for_group(len(gkeys))
            if g_evicted:
                evicted_keys.extend(g_evicted)
            # Reverse so .pop() hands out ascending slot_ids in O(1).
            g_slots.reverse()
            group_allocs[gid] = g_slots

        for kind, gid, key in ordered_events:
            if gid in exhausted_groups:
                keys_to_retry.append(key)
                continue
            if kind == "existing":
                if key in self._entries:
                    self._req_tail_by_group[(req_id, gid)] = key
                continue

            avail = group_allocs.get(gid)
            if not avail:
                exhausted_groups.add(gid)
                keys_to_retry.append(key)
                continue

            prev_key = self._req_tail_by_group.get((req_id, gid))
            if prev_key is not None:
                prev_entry = self._entries.get(prev_key)
                if prev_entry is not None and prev_entry.last_touch_tick < floor_tick:
                    self._touch_with_ancestors(prev_entry, floor_tick=floor_tick)

            slot_id = avail.pop()
            gen = self._next_generation()
            khash = offload_key_hash64(key)
            entry = _SlabEntry(
                key=key,
                slot_id=slot_id,
                generation=gen,
                key_hash64=khash,
                ready=False,
                pin_count=1,
                last_touch_tick=self._next_touch_tick(),
            )
            self._entries[key] = entry
            self._leaf_lru[key] = None
            self._link_causal_parent(prev_key, entry)
            self._req_tail_by_group[(req_id, gid)] = key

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
                        self._touch_entry(entry)
                        stored_ok.append(key)
                    elif not entry.ready and entry.pin_count == 0:
                        removed = self._unlink_and_remove(key)
                        if removed is not None:
                            heapq.heappush(self._free_heap, removed.slot_id)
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
                        removed = self._unlink_and_remove(key)
                        if removed is not None:
                            heapq.heappush(self._free_heap, removed.slot_id)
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
        req_id = req_context.req_id
        self._release_committed_pins(req_id)
        stale_groups = [k for k in self._req_tail_by_group if k[0] == req_id]
        for k in stale_groups:
            del self._req_tail_by_group[k]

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
        self._leaf_lru.clear()
        self._req_tail_by_group.clear()
        self._committed_pins.clear()
        self._free_heap = list(range(self._num_slots))
        self._next_generation()

    def shutdown(self) -> None:
        self._entries.clear()
        self._leaf_lru.clear()
        self._req_tail_by_group.clear()
        self._committed_pins.clear()
        self._pending_events.clear()
