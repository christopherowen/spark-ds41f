# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side bounded LRU slab allocator for local-NVMe KV offloading.

Backed by ``FlatSlotLRUTable`` (contiguous columnar slot descriptors with intrusive
O(1) doubly-linked global and causal-leaf exact-LRU lists) and ``FlatSessionTable``
(256-slot session table with O(1) generation-counter invalidation), plus prefill-tail
selective session recall planning for short multi-turn extensions (``L_ext <= 512``).
"""

from __future__ import annotations

import array
import struct
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping
from typing import Any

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

from spark_ds41.kv_offload.end_transfers import is_end_key
from spark_ds41.kv_offload.saved_slots import SavedSlot, SavedSlots
from spark_ds41.kv_offload.slot_table import (
    DEFAULT_SESSION_SLOTS,
    FlatSessionTable,
    FlatSlotLRUTable,
)
from spark_ds41.kv_offload.spec import (
    DEFAULT_SELECTIVE_RECALL_MAX_EXT_TOKENS,
    DEFAULT_SELECTIVE_RECALL_MIN_BLOCKS,
    DEFAULT_SELECTIVE_RECALL_TAIL_BLOCKS,
    NVMeLoadStoreSpec,
)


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


class SparkNVMeOffloadingManager(OffloadingManager):
    """Fixed-capacity slab allocator for local-NVMe KV cache offloading.

    Correctness and performance invariants enforced here:
      1. **Strict pin safety**: A slab is pinned (`pin_count > 0`) while being
         stored, committed for a scheduled load plan, actively loading, or
         streaming cold slabs in the background during selective session recall.
         Pinned slabs are NEVER evicted. If every slab is pinned, ``prepare_store``
         defers the remaining keys via ``keys_to_retry`` (respecting vLLM's
         per-group cut invariant).
      2. **All-rank readiness**: A slab enters ``ready=False`` during store and
         transitions to ``ready=True`` only when ``on_step_end`` receives a
         successful ``CompletedTransfer`` (which ``OffloadingConnectorScheduler``
         emits only after every TP worker rank acknowledges completion).
      3. **Write-wear gate**: Requests shorter than ``min_offload_tokens`` are
         not written to SSD, preventing throwaway short prompts from churning
         NVMe while keeping prefix continuity intact once a conversation crosses
         the threshold.
      4. **Flat slot descriptor exact-LRU & O(1) session invalidation**: All per-slab
         metadata, causal forest pointers, and intrusive global/leaf LRU links live
         in ``FlatSlotLRUTable`` contiguous C arrays, while per-request causal tails
         live in ``FlatSessionTable`` and invalidate in O(1) via a monotonic
         per-session generation counter on request completion.
      5. **Prefill-tail selective session recall**: When resuming an evicted
         long-context multi-turn session for a short follow-up turn
         (``0 < L_ext <= selective_recall_max_ext_tokens``), ``prepare_load`` emits
         an index-first selective recall plan so the worker loads ``170 B/tok``
         index slabs + SWA/anchor slabs first, recalls only the indexer-selected
         256-token sparse-KV slabs before step 1, and streams cold slabs
         asynchronously while keeping cold NVMe ring slots pinned.
      6. **Fail-closed reset**: ``reset_cache()`` invalidates all entries and
         bumps the monotonic generation counter so stale slabs can never match.
      7. **Restarts**: with ``saved``, every ready slab is also listed in a file and
         a new boot of the same build, model and settings starts from that list. The
         list is a hint: the workers still check each slab's label and checksum, so
         a stale entry costs a recompute.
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
        max_sessions: int = DEFAULT_SESSION_SLOTS,
        tokens_per_block: int = 256,
        selective_recall: bool = False,
        selective_recall_max_ext_tokens: int = DEFAULT_SELECTIVE_RECALL_MAX_EXT_TOKENS,
        selective_recall_min_blocks: int = DEFAULT_SELECTIVE_RECALL_MIN_BLOCKS,
        selective_recall_tail_blocks: int = DEFAULT_SELECTIVE_RECALL_TAIL_BLOCKS,
        selective_recall_pin_ttl_steps: int = 64,
        saved: SavedSlots | None = None,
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
        self._tokens_per_block = max(1, int(tokens_per_block))
        self._selective_recall_enabled = bool(selective_recall)
        self._selective_recall_max_ext_tokens = max(
            0, int(selective_recall_max_ext_tokens)
        )
        self._selective_recall_min_blocks = max(1, int(selective_recall_min_blocks))
        self._selective_recall_tail_blocks = max(0, int(selective_recall_tail_blocks))
        self._selective_recall_pin_ttl_steps = max(
            1, int(selective_recall_pin_ttl_steps)
        )

        self._table = FlatSlotLRUTable(self._num_slots)
        self._sessions = FlatSessionTable(max_sessions)

        # req_id -> (slots_array, slot_gens_array) pinned by commit_hits().
        self._committed_pins: dict[str, tuple[array.array, array.array]] = {}
        # req_id -> (slots_array, slot_gens_array, created_step) pinned while
        # selective-recall cold slabs stream asynchronously in the background.
        self._selective_stream_pins: dict[
            str, tuple[array.array, array.array, int]
        ] = {}
        # (slot_id, slot_gen) invalidated while pinned by an in-flight transfer;
        # hidden from lookups immediately and unlinked once pin_count hits 0.
        self._poisoned_slots: set[tuple[int, int]] = set()
        # Faulted request IDs whose remaining store offers must be ignored until
        # on_request_finished() finalizes their session state.
        self._aborted_store_reqs: set[str] = set()
        self._step_counter: int = 0
        self._pending_events: list[OffloadingEvent] = []
        self.selective_recall_plans: int = 0

        self._saved = saved
        if saved is not None:
            # The clock keeps a slab of an earlier list from having a new one's number.
            self._table.restore(saved.load(), first_generation=time.time_ns())

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def slot_table(self) -> FlatSlotLRUTable:
        return self._table

    @property
    def session_table(self) -> FlatSessionTable:
        return self._sessions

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
        return self._table.num_ready

    @property
    def num_pinned(self) -> int:
        return self._table.num_pinned_slots

    def _acquire_slots_for_group(
        self, count: int
    ) -> tuple[list[int], list[OffloadKey]]:
        """Acquire up to ``count`` slots and sort their ``slot_id``s ascending so
        sequential blocks in a group land at contiguous forward disk offsets."""
        acquired_slots: list[int] = []
        evicted_keys: list[OffloadKey] = []
        table = self._table
        for _ in range(count):
            slot_id, evicted_key = table.acquire_one_slot(
                eviction_policy="leaf_first", require_ready_to_evict=True
            )
            if slot_id is None:
                break
            acquired_slots.append(slot_id)
            if evicted_key is not None:
                evicted_keys.append(evicted_key)
        if evicted_keys and self._saved is not None:
            self._saved.clear(acquired_slots)
        if len(acquired_slots) > 1:
            acquired_slots.sort()
        return acquired_slots, evicted_keys

    def _save_slots(self, slots: list[int]) -> None:
        if self._saved is None:
            return
        table = self._table
        # Only this run's scheduler knows what a saved end's key stands for.
        slots = [slot for slot in slots if not is_end_key(table.slot_keys[slot])]
        if not slots:
            return
        self._saved.put(
            [
                SavedSlot(
                    generation=table.slot_gen[slot],
                    slot=slot,
                    key_hash64=table.slot_key_hash64[slot],
                    parent_slot=table.parent_slot[slot],
                    parent_generation=table.parent_gen[slot],
                    key=table.slot_keys[slot],
                )
                for slot in slots
            ]
        )

    def _is_poisoned(self, slot: int) -> bool:
        return (
            bool(self._poisoned_slots)
            and (slot, self._table.slot_gen[slot]) in self._poisoned_slots
        )

    def _finalize_poisoned_slot(self, slot: int, expected_gen: int) -> None:
        table = self._table
        self._poisoned_slots.discard((slot, expected_gen))
        if table.is_occupied(slot) and table.slot_gen[slot] == expected_gen:
            table.unlink_slot(
                slot, promote_parent_front=False, return_to_free=True
            )
            if self._saved is not None:
                self._saved.clear([slot])

    def invalidate_request_keys(
        self,
        keys: Iterable[OffloadKey],
        *,
        req_id: str | None = None,
    ) -> int:
        """Evict stored or in-flight NVMe slabs for ``keys`` after a fault."""
        if req_id is not None:
            self._aborted_store_reqs.add(req_id)
            self._release_committed_pins(req_id)
            self.release_selective_recall_pins(req_id)

        table = self._table
        cleared_slots: list[int] = []
        removed_keys: list[OffloadKey] = []
        for key in dict.fromkeys(keys):
            slot = table.find_slot(key)
            if slot < 0:
                continue
            sgen = table.slot_gen[slot]
            was_ready = table.is_ready(slot)
            if table.slot_pin_count[slot] == 0:
                self._poisoned_slots.discard((slot, sgen))
                table.unlink_slot(
                    slot, promote_parent_front=False, return_to_free=True
                )
                cleared_slots.append(slot)
                if was_ready:
                    removed_keys.append(key)
            elif (slot, sgen) not in self._poisoned_slots:
                self._poisoned_slots.add((slot, sgen))
                cleared_slots.append(slot)
                if was_ready:
                    removed_keys.append(key)

        if cleared_slots and self._saved is not None:
            self._saved.clear(cleared_slots)
        if removed_keys:
            self._pending_events.append(
                OffloadingEvent(
                    keys=removed_keys,
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )
        return len(cleared_slots)

    def _unpin_slot_batch(
        self, slots_arr: array.array, gens_arr: array.array
    ) -> None:
        table = self._table
        slot_gen = table.slot_gen
        for slot, expected_gen in zip(slots_arr, gens_arr):
            if table.is_occupied(slot) and slot_gen[slot] == expected_gen:
                rem_pin = table.dec_pin(slot)
                if (
                    rem_pin == 0
                    and self._poisoned_slots
                    and (slot, expected_gen) in self._poisoned_slots
                ):
                    self._finalize_poisoned_slot(slot, expected_gen)

    def _release_committed_pins(self, req_id: str) -> None:
        pinned = self._committed_pins.pop(req_id, None)
        if pinned is not None:
            self._unpin_slot_batch(pinned[0], pinned[1])

    def release_selective_recall_pins(self, req_id: str) -> bool:
        """Release background cold-slab pins held for an active selective recall."""
        pinned = self._selective_stream_pins.pop(req_id, None)
        if pinned is None:
            return False
        self._unpin_slot_batch(pinned[0], pinned[1])
        return True

    def _should_use_selective_recall(
        self, num_g0_blocks: int, req_context: ReqContext | None
    ) -> bool:
        if (
            not self._selective_recall_enabled
            or req_context is None
            or num_g0_blocks < self._selective_recall_min_blocks
        ):
            return False
        total_tokens = req_context.num_tokens
        if total_tokens is None:
            total_tokens = req_context.num_prompt_tokens
        if total_tokens is None:
            return False
        req_obj = getattr(req_context, "_request", None) or getattr(
            req_context, "request", None
        )
        gpu_hit_tokens = int(
            getattr(req_obj, "num_computed_tokens", 0)
            if req_obj is not None
            else (getattr(req_context, "num_gpu_computed_tokens", 0) or 0)
        )
        recalled_tokens = gpu_hit_tokens + num_g0_blocks * self._tokens_per_block
        ext_tokens = int(total_tokens) - recalled_tokens
        # Allow ext_tokens == 0 only when exact boundary token is regenerated
        # (e.g. preempted decode resume where 1 trailing token is recomputed),
        # and short follow-up turns 0 <= ext_tokens <= selective_recall_max_ext_tokens.
        return 0 <= ext_tokens <= self._selective_recall_max_ext_tokens

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        if req_context is not None and getattr(req_context, "req_id", None) is not None:
            self._sessions.get_or_assign(req_context.req_id)
        return RequestOffloadingContext()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        table = self._table
        slot = table.find_slot(key)
        if slot < 0 or self._is_poisoned(slot):
            return LookupResult.MISS
        if not table.is_ready(slot):
            return LookupResult.HIT_PENDING
        table.touch_slot(slot)
        if req_context is not None:
            req_id = getattr(req_context, "req_id", None)
            if req_id is not None:
                gid = get_offload_group_idx(key)
                prev_slot, prev_gen = self._sessions.get_group_tail(req_id, gid)
                sgen = table.slot_gen[slot]
                # OffloadingConnectorScheduler._sliding_window_lookup probes
                # window chunks backward (end-1, end-2, ...); never regress
                # the recorded causal tail from a deeper descendant to its ancestor.
                if (
                    prev_slot < 0
                    or not table.is_occupied(prev_slot)
                    or table.slot_gen[prev_slot] != prev_gen
                    or not table.is_causal_ancestor(slot, prev_slot)
                ):
                    self._sessions.set_group_tail(req_id, gid, slot, sgen)
        return LookupResult.HIT

    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        if not keys:
            if (
                req_context is not None
                and getattr(req_context, "req_id", None) is not None
            ):
                self._release_committed_pins(req_context.req_id)
            return None
        table = self._table
        unique_keys = list(dict.fromkeys(keys))
        slots_list: list[int] = []
        for key in unique_keys:
            slot = table.find_slot(key)
            if slot < 0 or not table.is_ready(slot) or self._is_poisoned(slot):
                return None
            slots_list.append(slot)

        req_id = req_context.req_id
        self._release_committed_pins(req_id)
        floor_tick = table.touch_tick + 1
        pin_slots = array.array("i")
        pin_gens = array.array("Q")
        for key, slot in zip(unique_keys, slots_list):
            table.inc_pin(slot)
            sgen = table.slot_gen[slot]
            pin_slots.append(slot)
            pin_gens.append(sgen)
            table.touch_with_ancestors(
                slot, floor_tick=floor_tick
            )
            gid = get_offload_group_idx(key)
            self._sessions.set_group_tail(req_id, gid, slot, sgen)
        self._committed_pins[req_id] = (pin_slots, pin_gens)
        return dict.fromkeys(unique_keys, CacheHitSource.DISK)

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        table = self._table
        req_id = req_context.req_id
        # Replace any older background selective-recall pin set for this req_id.
        self.release_selective_recall_pins(req_id)

        slot_ids: list[int] = []
        generations: list[int] = []
        key_hashes: list[int] = []
        group_ids: list[int] = []
        g0_positions: list[int] = []

        floor_tick = table.touch_tick + 1
        for idx, key in enumerate(keys):
            slot = table.find_slot(key)
            if slot < 0 or not table.is_ready(slot) or self._is_poisoned(slot):
                raise KeyError(
                    f"NVMe slab missing or unready during prepare_load: {key!r}"
                )
            table.inc_pin(slot)
            table.touch_with_ancestors(
                slot, floor_tick=floor_tick
            )
            gid = get_offload_group_idx(key)
            sgen = table.slot_gen[slot]
            self._sessions.set_group_tail(req_id, gid, slot, sgen)
            slot_ids.append(slot)
            generations.append(sgen)
            key_hashes.append(table.slot_key_hash64[slot])
            group_ids.append(gid)
            if gid == 0:
                g0_positions.append(idx)

        self._release_committed_pins(req_id)

        use_selective = self._should_use_selective_recall(
            len(g0_positions), req_context
        )
        hot_anchor_mask: list[int] | None = None
        if use_selective:
            # Mark all non-Group-0 (SWA) blocks + Group-0 block 0 (attention sink)
            # + trailing selective_recall_tail_blocks Group-0 blocks as immediate
            # full-slab hot anchors; remaining Group-0 blocks load 44 KiB index slabs
            # first and recall sparse main KV on demand / background stream.
            hot_anchor_mask = [1 if gid != 0 else 0 for gid in group_ids]
            if g0_positions:
                hot_anchor_mask[g0_positions[0]] = 1
                tail_n = self._selective_recall_tail_blocks
                if tail_n > 0:
                    for pos in g0_positions[-tail_n:]:
                        hot_anchor_mask[pos] = 1

            cold_pin_slots = array.array("i")
            cold_pin_gens = array.array("Q")
            for pos in g0_positions:
                if hot_anchor_mask[pos] == 0:
                    c_slot = slot_ids[pos]
                    table.inc_pin(c_slot)
                    cold_pin_slots.append(c_slot)
                    cold_pin_gens.append(generations[pos])
            if cold_pin_slots:
                self._selective_stream_pins[req_id] = (
                    cold_pin_slots,
                    cold_pin_gens,
                    self._step_counter,
                )
                self.selective_recall_plans += 1
            else:
                use_selective = False
                hot_anchor_mask = None

        return NVMeLoadStoreSpec(
            slot_ids=slot_ids,
            generations=generations,
            key_hashes=key_hashes,
            boot_epoch=self._boot_epoch,
            group_ids=group_ids,
            selective_recall=use_selective,
            req_id=req_id if use_selective else None,
            hot_anchor_mask=hot_anchor_mask,
        )

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        del trigger, drain
        if (
            self._aborted_store_reqs
            and getattr(req_context, "req_id", None) in self._aborted_store_reqs
        ):
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=NVMeLoadStoreSpec([], [], [], self._boot_epoch),
                evicted_keys=[],
                keys_to_retry=[],
            )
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

        table = self._table
        sessions = self._sessions
        req_id = req_context.req_id
        sid, sgen = sessions.get_or_assign(req_id)

        keys_to_store: list[OffloadKey] = []
        slot_ids: list[int] = []
        generations: list[int] = []
        key_hashes: list[int] = []
        group_ids: list[int] = []
        evicted_keys: list[OffloadKey] = []
        keys_to_retry: list[OffloadKey] = []

        exhausted_groups: set[int] = set()
        seen_in_batch: set[OffloadKey] = set()
        candidates_by_group: OrderedDict[int, list[OffloadKey]] = OrderedDict()
        ordered_events: list[tuple[bool, int, OffloadKey]] = []

        floor_tick = table.touch_tick + 1
        for key in keys:
            gid = get_offload_group_idx(key)
            existing_slot = table.find_slot(key)
            if existing_slot >= 0 or key in seen_in_batch:
                if existing_slot >= 0 and not self._is_poisoned(existing_slot):
                    # Refresh already-resident prefix slabs BEFORE slot eviction
                    # runs below so a 100%-GPU-hit turn offering [A_0..A_k, A_{k+1}]
                    # updates A_0..A_k to MRU first and never self-evicts A_k.
                    table.touch_with_ancestors(
                        existing_slot,
                        floor_tick=floor_tick,
                    )
                ordered_events.append((True, gid, key))
                continue
            seen_in_batch.add(key)
            candidates_by_group.setdefault(gid, []).append(key)
            ordered_events.append((False, gid, key))

        for gid in candidates_by_group:
            prev_slot, prev_gen = sessions.get_group_tail(req_id, gid)
            if (
                prev_slot >= 0
                and table.is_occupied(prev_slot)
                and table.slot_gen[prev_slot] == prev_gen
                and table.slot_touch_tick[prev_slot] < floor_tick
            ):
                table.touch_with_ancestors(
                    prev_slot, floor_tick=floor_tick
                )

        group_allocs: dict[int, list[int]] = {}
        for gid, gkeys in candidates_by_group.items():
            g_slots, g_evicted = self._acquire_slots_for_group(len(gkeys))
            if g_evicted:
                evicted_keys.extend(g_evicted)
            g_slots.reverse()
            group_allocs[gid] = g_slots

        for is_existing, gid, key in ordered_events:
            if gid in exhausted_groups:
                keys_to_retry.append(key)
                continue
            if is_existing:
                existing_slot = table.find_slot(key)
                if existing_slot >= 0:
                    if self._is_poisoned(existing_slot):
                        exhausted_groups.add(gid)
                        keys_to_retry.append(key)
                        continue
                    sessions.set_group_tail(
                        req_id, gid, existing_slot, table.slot_gen[existing_slot]
                    )
                continue

            avail = group_allocs.get(gid)
            if not avail:
                exhausted_groups.add(gid)
                keys_to_retry.append(key)
                continue

            prev_slot, prev_gen = sessions.get_group_tail(req_id, gid)
            if (
                prev_slot >= 0
                and table.is_occupied(prev_slot)
                and table.slot_gen[prev_slot] == prev_gen
                and table.slot_touch_tick[prev_slot] < floor_tick
            ):
                table.touch_with_ancestors(
                    prev_slot, floor_tick=floor_tick
                )

            slot_id = avail.pop()
            gen = table.next_generation()
            khash = offload_key_hash64(key)
            table.insert_slot(
                slot_id,
                key,
                generation=gen,
                key_hash64=khash,
                ready=False,
                pin_count=1,
                session_sid=sid,
                session_gen=sgen,
                parent_slot_id=prev_slot,
                expected_parent_gen=prev_gen,
            )
            sessions.set_group_tail(req_id, gid, slot_id, gen)

            keys_to_store.append(key)
            slot_ids.append(slot_id)
            generations.append(gen)
            key_hashes.append(khash)
            group_ids.append(gid)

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
                group_ids=group_ids,
            ),
            evicted_keys=evicted_keys,
            keys_to_retry=keys_to_retry,
        )

    def on_step_end(self, context: StepEndContext) -> StepResult:
        self._step_counter += 1
        events = self._pending_events
        self._pending_events = []
        table = self._table

        if self._selective_stream_pins:
            expired = [
                rid
                for rid, (_, _, created) in self._selective_stream_pins.items()
                if (self._step_counter - created) >= self._selective_recall_pin_ttl_steps
            ]
            for rid in expired:
                self.release_selective_recall_pins(rid)

        for transfer in context.transfers:
            if transfer.trigger is not None:
                stored_ok: list[OffloadKey] = []
                stored_slots: list[int] = []
                for key in transfer.keys:
                    slot = table.find_slot(key)
                    if slot < 0:
                        continue
                    sgen = table.slot_gen[slot]
                    rem_pin = table.dec_pin(slot)
                    if self._poisoned_slots and (slot, sgen) in self._poisoned_slots:
                        if rem_pin == 0:
                            self._finalize_poisoned_slot(slot, sgen)
                        continue
                    if transfer.success:
                        table.mark_ready(slot)
                        table.touch_slot(slot)
                        stored_ok.append(key)
                        stored_slots.append(slot)
                    elif not table.is_ready(slot) and rem_pin == 0:
                        table.unlink_slot(
                            slot, promote_parent_front=False, return_to_free=True
                        )
                self._save_slots(stored_slots)
                if stored_ok:
                    req_ctx = transfer.req_context
                    get_pos = getattr(req_ctx, "get_offload_key_position", None)
                    events.append(
                        OffloadingEvent(
                            keys=stored_ok,
                            medium=self.medium,
                            removed=False,
                            req_id=getattr(req_ctx, "req_id", None),
                            positions=(
                                [get_pos(key) for key in stored_ok]
                                if callable(get_pos)
                                else [None] * len(stored_ok)
                            ),
                        )
                    )
            else:
                if not transfer.success and transfer.req_context is not None:
                    self.release_selective_recall_pins(transfer.req_context.req_id)
                for key in transfer.keys:
                    slot = table.find_slot(key)
                    if slot < 0:
                        continue
                    sgen = table.slot_gen[slot]
                    rem_pin = table.dec_pin(slot)
                    if self._poisoned_slots and (slot, sgen) in self._poisoned_slots:
                        if rem_pin == 0:
                            self._finalize_poisoned_slot(slot, sgen)
                        continue
                    if not transfer.success and rem_pin == 0:
                        table.unlink_slot(
                            slot, promote_parent_front=False, return_to_free=True
                        )
                        if self._saved is not None:
                            self._saved.clear([slot])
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
        if self._committed_pins:
            stale_reqs = [
                req_id for req_id in self._committed_pins if req_id not in live
            ]
            for req_id in stale_reqs:
                self._release_committed_pins(req_id)
        if self._selective_stream_pins:
            aborted_reqs = [
                req_id
                for req_id, (_, _, created) in self._selective_stream_pins.items()
                if created == self._step_counter and req_id not in live
            ]
            for req_id in aborted_reqs:
                self.release_selective_recall_pins(req_id)
            if context.preempted_req_ids:
                for req_id in context.preempted_req_ids:
                    self.release_selective_recall_pins(req_id)
        return False

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        self._aborted_store_reqs.discard(req_id)
        self._release_committed_pins(req_id)
        self.release_selective_recall_pins(req_id)
        self._sessions.invalidate_request(req_id)

    def reset_cache(self) -> None:
        if self._saved is not None:
            self._saved.reset()
        removed_keys = self._table.reset()
        if removed_keys:
            self._pending_events.append(
                OffloadingEvent(
                    keys=removed_keys,
                    medium=self.medium,
                    removed=True,
                )
            )
        self._committed_pins.clear()
        self._selective_stream_pins.clear()
        self._poisoned_slots.clear()
        self._aborted_store_reqs.clear()
        self._sessions.reset()

    def shutdown(self) -> None:
        if self._saved is not None:
            self._saved.close()
        self._table.reset()
        self._committed_pins.clear()
        self._selective_stream_pins.clear()
        self._poisoned_slots.clear()
        self._aborted_store_reqs.clear()
        self._sessions.reset()
        self._pending_events.clear()
