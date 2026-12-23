# SPDX-License-Identifier: Apache-2.0
"""Flat columnar slot descriptor array exact-LRU and O(1) session generation table.

Replaces per-slab Python objects, ``OrderedDict`` nodes, per-slab ``children`` sets,
and causal-chain dictionary walks with contiguous C-typed ``array.array`` columns
(zero-copy buffer-protocol compatible with NumPy and C extensions) and O(1)
per-session generation counter invalidation.
"""

from __future__ import annotations

import array
import heapq
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spark_ds41.kv_offload.saved_slots import SavedSlot

SLOT_FLAG_OCCUPIED = 0x01
SLOT_FLAG_READY = 0x02
SLOT_FLAG_IN_LRU = 0x04
SLOT_FLAG_IN_LEAF_LRU = 0x08
SLOT_FLAG_DIRTY_NVME = 0x10
SLOT_FLAG_ON_NVME = 0x20

DEFAULT_SESSION_SLOTS = 256
INLINE_SESSION_GROUPS = 16

_I32_CODE = "i" if array.array("i").itemsize == 4 else "l"


def _make_i32(length: int, fill: int = 0) -> array.array:
    return array.array(_I32_CODE, [int(fill)]) * int(length)


def _make_u64(length: int, fill: int = 0) -> array.array:
    return array.array("Q", [int(fill) & 0xFFFFFFFFFFFFFFFF]) * int(length)


def _make_u8(length: int, fill: int = 0) -> array.array:
    return array.array("B", [int(fill) & 0xFF]) * int(length)


class FlatSessionTable:
    """Fixed-slot (default 256, power-of-two growable) session table with O(1)
    monotonic generation invalidation on request finish or session eviction."""

    __slots__ = (
        "_capacity",
        "session_gen",
        "session_active",
        "tail_slot",
        "tail_slot_gen",
        "tail_group_gen",
        "_free_sids",
        "_req_to_sid",
        "_sid_to_req",
        "_overflow_tails",
    )

    def __init__(self, initial_capacity: int = DEFAULT_SESSION_SLOTS) -> None:
        cap = max(16, int(initial_capacity))
        self._capacity = cap
        self.session_gen = _make_u64(cap, 1)
        self.session_active = _make_u8(cap, 0)
        self.tail_slot = _make_i32(cap * INLINE_SESSION_GROUPS, -1)
        self.tail_slot_gen = _make_u64(cap * INLINE_SESSION_GROUPS, 0)
        self.tail_group_gen = _make_u64(cap * INLINE_SESSION_GROUPS, 0)
        # Stack reversed so slot 0 is dispensed first.
        self._free_sids: list[int] = list(range(cap - 1, -1, -1))
        self._req_to_sid: dict[str, int] = {}
        self._sid_to_req: list[str | None] = [None] * cap
        self._overflow_tails: dict[tuple[int, int, int], tuple[int, int]] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def num_active_sessions(self) -> int:
        return len(self._req_to_sid)

    def _grow(self) -> None:
        old_cap = self._capacity
        new_cap = old_cap * 2
        self.session_gen.extend(_make_u64(old_cap, 1))
        self.session_active.extend(_make_u8(old_cap, 0))
        self.tail_slot.extend(_make_i32(old_cap * INLINE_SESSION_GROUPS, -1))
        self.tail_slot_gen.extend(_make_u64(old_cap * INLINE_SESSION_GROUPS, 0))
        self.tail_group_gen.extend(_make_u64(old_cap * INLINE_SESSION_GROUPS, 0))
        self._sid_to_req.extend([None] * old_cap)
        self._free_sids.extend(range(new_cap - 1, old_cap - 1, -1))
        self._capacity = new_cap

    def get_or_assign(self, req_id: str) -> tuple[int, int]:
        """Return ``(session_slot, session_gen)`` for ``req_id`` in O(1)."""
        sid = self._req_to_sid.get(req_id)
        if sid is not None:
            return sid, self.session_gen[sid]
        if not self._free_sids:
            self._grow()
        sid = self._free_sids.pop()
        gen = self.session_gen[sid]
        self.session_active[sid] = 1
        self._req_to_sid[req_id] = sid
        self._sid_to_req[sid] = req_id
        return sid, gen

    def lookup_session(self, req_id: str) -> tuple[int, int]:
        """Return ``(session_slot, session_gen)`` if active, else ``(-1, 0)``."""
        sid = self._req_to_sid.get(req_id)
        if sid is None:
            return -1, 0
        return sid, self.session_gen[sid]

    def is_valid(self, sid: int, expected_gen: int) -> bool:
        return (
            0 <= sid < self._capacity
            and self.session_active[sid] != 0
            and self.session_gen[sid] == expected_gen
        )

    def get_group_tail(self, req_id: str, group_idx: int) -> tuple[int, int]:
        """Return ``(slot_id, slot_gen)`` for ``(req_id, group_idx)`` or ``(-1, 0)``."""
        sid = self._req_to_sid.get(req_id)
        if sid is None:
            return -1, 0
        sgen = self.session_gen[sid]
        if 0 <= group_idx < INLINE_SESSION_GROUPS:
            cell = sid * INLINE_SESSION_GROUPS + group_idx
            if self.tail_group_gen[cell] != sgen:
                return -1, 0
            return self.tail_slot[cell], self.tail_slot_gen[cell]
        return self._overflow_tails.get((sid, sgen, group_idx), (-1, 0))

    def set_group_tail(
        self, req_id: str, group_idx: int, slot_id: int, slot_gen: int
    ) -> tuple[int, int]:
        """Record ``(slot_id, slot_gen)`` as the causal tail for ``(req_id, group_idx)``."""
        sid, sgen = self.get_or_assign(req_id)
        if 0 <= group_idx < INLINE_SESSION_GROUPS:
            cell = sid * INLINE_SESSION_GROUPS + group_idx
            self.tail_slot[cell] = int(slot_id)
            self.tail_slot_gen[cell] = int(slot_gen) & 0xFFFFFFFFFFFFFFFF
            self.tail_group_gen[cell] = sgen
        else:
            self._overflow_tails[(sid, sgen, group_idx)] = (
                int(slot_id),
                int(slot_gen) & 0xFFFFFFFFFFFFFFFF,
            )
        return sid, sgen

    def invalidate_request(self, req_id: str) -> bool:
        """O(1) per-session generation counter bump invalidating all session state."""
        sid = self._req_to_sid.pop(req_id, None)
        if sid is None:
            return False
        old_gen = self.session_gen[sid]
        next_gen = (old_gen + 1) & 0xFFFFFFFFFFFFFFFF
        if next_gen == 0:
            next_gen = 1
        self.session_gen[sid] = next_gen
        self.session_active[sid] = 0
        self._sid_to_req[sid] = None
        self._free_sids.append(sid)
        if self._overflow_tails:
            stale = [k for k in self._overflow_tails if k[0] == sid and k[1] == old_gen]
            for k in stale:
                del self._overflow_tails[k]
        return True

    def reset(self) -> None:
        """Invalidate every active session in O(active) generation bumps."""
        for req_id in tuple(self._req_to_sid):
            self.invalidate_request(req_id)
        self._overflow_tails.clear()


class FlatSlotLRUTable:
    """Contiguous columnar slot descriptor array with intrusive O(1) global
    exact-LRU and causal-leaf exact-LRU lists."""

    __slots__ = (
        "_capacity",
        "_first_slot",
        "_num_usable_slots",
        "slot_gen",
        "slot_key_hash64",
        "slot_pin_count",
        "slot_flags",
        "slot_touch_tick",
        "lru_prev",
        "lru_next",
        "leaf_prev",
        "leaf_next",
        "parent_slot",
        "parent_gen",
        "child_count",
        "chain_depth",
        "root_slot",
        "root_gen",
        "session_slot",
        "session_gen_stamp",
        "slot_keys",
        "key_to_slot",
        "lru_head",
        "lru_tail",
        "leaf_head",
        "leaf_tail",
        "num_occupied",
        "num_ready",
        "num_pinned_slots",
        "_next_gen",
        "_touch_tick",
        "_free_cursor",
        "_free_heap",
    )

    def __init__(self, num_slots: int, *, reserve_slot_zero: bool = False) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        self._first_slot = 1 if reserve_slot_zero else 0
        self._num_usable_slots = int(num_slots)
        cap = self._num_usable_slots + self._first_slot
        self._capacity = cap

        self.slot_gen = _make_u64(cap, 0)
        self.slot_key_hash64 = _make_u64(cap, 0)
        self.slot_pin_count = _make_i32(cap, 0)
        self.slot_flags = _make_u8(cap, 0)
        self.slot_touch_tick = _make_u64(cap, 0)

        self.lru_prev = _make_i32(cap, -1)
        self.lru_next = _make_i32(cap, -1)
        self.leaf_prev = _make_i32(cap, -1)
        self.leaf_next = _make_i32(cap, -1)

        self.parent_slot = _make_i32(cap, -1)
        self.parent_gen = _make_u64(cap, 0)
        self.child_count = _make_i32(cap, 0)
        self.chain_depth = _make_i32(cap, 0)
        self.root_slot = _make_i32(cap, -1)
        self.root_gen = _make_u64(cap, 0)

        self.session_slot = _make_i32(cap, -1)
        self.session_gen_stamp = _make_u64(cap, 0)

        self.slot_keys: list[Any] = [None] * cap
        self.key_to_slot: dict[Any, int] = {}

        self.lru_head = -1
        self.lru_tail = -1
        self.leaf_head = -1
        self.leaf_tail = -1

        self.num_occupied = 0
        self.num_ready = 0
        self.num_pinned_slots = 0

        self._next_gen = 1
        self._touch_tick = 0
        self._free_cursor = self._first_slot
        self._free_heap: list[int] = []

    @property
    def num_slots(self) -> int:
        return self._num_usable_slots

    @property
    def array_capacity(self) -> int:
        return self._capacity

    @property
    def touch_tick(self) -> int:
        return self._touch_tick

    def next_generation(self) -> int:
        gen = self._next_gen
        nxt = (gen + 1) & 0xFFFFFFFFFFFFFFFF
        if nxt == 0:
            nxt = 1
        self._next_gen = nxt
        return gen

    def next_touch_tick(self) -> int:
        self._touch_tick += 1
        return self._touch_tick

    def find_slot(self, key: Any) -> int:
        return self.key_to_slot.get(key, -1)

    def is_occupied(self, slot: int) -> bool:
        return 0 <= slot < self._capacity and (
            self.slot_flags[slot] & SLOT_FLAG_OCCUPIED
        ) != 0

    def is_ready(self, slot: int) -> bool:
        return (self.slot_flags[slot] & SLOT_FLAG_READY) != 0

    def inc_pin(self, slot: int) -> int:
        cur = self.slot_pin_count[slot]
        if cur == 0:
            self.num_pinned_slots += 1
        nxt = cur + 1
        self.slot_pin_count[slot] = nxt
        return nxt

    def dec_pin(self, slot: int) -> int:
        cur = self.slot_pin_count[slot]
        if cur <= 0:
            return 0
        nxt = cur - 1
        self.slot_pin_count[slot] = nxt
        if nxt == 0:
            self.num_pinned_slots -= 1
        return nxt

    def mark_ready(self, slot: int) -> None:
        flags = self.slot_flags[slot]
        if (flags & SLOT_FLAG_READY) == 0:
            self.slot_flags[slot] = flags | SLOT_FLAG_READY
            self.num_ready += 1

    # ------------------------------------------------------------------
    # Intrusive O(1) doubly-linked LRU list operations
    # ------------------------------------------------------------------

    def _lru_append(self, slot: int) -> None:
        tail = self.lru_tail
        self.lru_prev[slot] = tail
        self.lru_next[slot] = -1
        if tail >= 0:
            self.lru_next[tail] = slot
        else:
            self.lru_head = slot
        self.lru_tail = slot
        self.slot_flags[slot] |= SLOT_FLAG_IN_LRU

    def _lru_remove(self, slot: int) -> None:
        flags = self.slot_flags[slot]
        if (flags & SLOT_FLAG_IN_LRU) == 0:
            return
        prv = self.lru_prev[slot]
        nxt = self.lru_next[slot]
        if prv >= 0:
            self.lru_next[prv] = nxt
        else:
            self.lru_head = nxt
        if nxt >= 0:
            self.lru_prev[nxt] = prv
        else:
            self.lru_tail = prv
        self.lru_prev[slot] = -1
        self.lru_next[slot] = -1
        self.slot_flags[slot] = flags & (~SLOT_FLAG_IN_LRU & 0xFF)

    def _lru_move_to_tail(self, slot: int) -> None:
        if self.lru_tail == slot:
            return
        self._lru_remove(slot)
        self._lru_append(slot)

    def _leaf_append(self, slot: int) -> None:
        tail = self.leaf_tail
        self.leaf_prev[slot] = tail
        self.leaf_next[slot] = -1
        if tail >= 0:
            self.leaf_next[tail] = slot
        else:
            self.leaf_head = slot
        self.leaf_tail = slot
        self.slot_flags[slot] |= SLOT_FLAG_IN_LEAF_LRU

    def _leaf_prepend(self, slot: int) -> None:
        head = self.leaf_head
        self.leaf_prev[slot] = -1
        self.leaf_next[slot] = head
        if head >= 0:
            self.leaf_prev[head] = slot
        else:
            self.leaf_tail = slot
        self.leaf_head = slot
        self.slot_flags[slot] |= SLOT_FLAG_IN_LEAF_LRU

    def _leaf_remove(self, slot: int) -> None:
        flags = self.slot_flags[slot]
        if (flags & SLOT_FLAG_IN_LEAF_LRU) == 0:
            return
        prv = self.leaf_prev[slot]
        nxt = self.leaf_next[slot]
        if prv >= 0:
            self.leaf_next[prv] = nxt
        else:
            self.leaf_head = nxt
        if nxt >= 0:
            self.leaf_prev[nxt] = prv
        else:
            self.leaf_tail = prv
        self.leaf_prev[slot] = -1
        self.leaf_next[slot] = -1
        self.slot_flags[slot] = flags & (~SLOT_FLAG_IN_LEAF_LRU & 0xFF)

    def _leaf_move_to_tail(self, slot: int) -> None:
        if (self.slot_flags[slot] & SLOT_FLAG_IN_LEAF_LRU) == 0:
            return
        if self.leaf_tail == slot:
            return
        self._leaf_remove(slot)
        self._leaf_append(slot)

    # ------------------------------------------------------------------
    # Touch, causal forest linkage, and ancestor queries
    # ------------------------------------------------------------------

    def touch_slot(self, slot: int) -> int:
        tick = self.next_touch_tick()
        self.slot_touch_tick[slot] = tick
        self._lru_move_to_tail(slot)
        if (self.slot_flags[slot] & SLOT_FLAG_IN_LEAF_LRU) != 0:
            self._leaf_move_to_tail(slot)
        return tick

    def _valid_parent(self, slot: int) -> int:
        p = self.parent_slot[slot]
        if p < 0:
            return -1
        if (
            (self.slot_flags[p] & SLOT_FLAG_OCCUPIED) != 0
            and self.slot_gen[p] == self.parent_gen[slot]
        ):
            return p
        self.parent_slot[slot] = -1
        self.parent_gen[slot] = 0
        return -1

    def touch_with_ancestors(
        self, slot: int, *, floor_tick: int
    ) -> None:
        p = self._valid_parent(slot)
        if p >= 0 and self.slot_touch_tick[p] < floor_tick:
            chain: list[int] = []
            max_hops = self.num_occupied
            while p >= 0 and len(chain) < max_hops:
                if self.slot_touch_tick[p] >= floor_tick:
                    break
                chain.append(p)
                p = self._valid_parent(p)
            for anc in reversed(chain):
                self.touch_slot(anc)
        self.touch_slot(slot)

    def is_causal_ancestor(self, ancestor_slot: int, descendant_slot: int) -> bool:
        """O(1) disjoint-tree/depth rejection, exact integer array walk when same tree."""
        if ancestor_slot < 0 or descendant_slot < 0:
            return False
        if ancestor_slot == descendant_slot:
            return True
        if (
            self.root_slot[ancestor_slot] != self.root_slot[descendant_slot]
            or self.root_gen[ancestor_slot] != self.root_gen[descendant_slot]
        ):
            return False
        anc_depth = self.chain_depth[ancestor_slot]
        cur_depth = self.chain_depth[descendant_slot]
        if anc_depth >= cur_depth:
            return False
        cur = descendant_slot
        max_steps = cur_depth - anc_depth
        steps = 0
        while cur >= 0 and steps < max_steps:
            cur = self._valid_parent(cur)
            if cur < 0:
                return False
            if cur == ancestor_slot:
                return True
            if self.chain_depth[cur] <= anc_depth:
                return False
            steps += 1
        return False

    def link_causal_parent(
        self, parent_slot_id: int, expected_parent_gen: int, child_slot_id: int
    ) -> None:
        """Link freshly inserted leaf ``child_slot_id`` to ``parent_slot_id`` in O(1)."""
        if (
            parent_slot_id < 0
            or parent_slot_id == child_slot_id
            or self.parent_slot[child_slot_id] >= 0
            or self.child_count[child_slot_id] != 0
        ):
            return
        if (
            (self.slot_flags[parent_slot_id] & SLOT_FLAG_OCCUPIED) == 0
            or self.slot_gen[parent_slot_id] != expected_parent_gen
        ):
            return
        self.parent_slot[child_slot_id] = parent_slot_id
        self.parent_gen[child_slot_id] = expected_parent_gen
        self.chain_depth[child_slot_id] = self.chain_depth[parent_slot_id] + 1
        self.root_slot[child_slot_id] = self.root_slot[parent_slot_id]
        self.root_gen[child_slot_id] = self.root_gen[parent_slot_id]

        prev_children = self.child_count[parent_slot_id]
        self.child_count[parent_slot_id] = prev_children + 1
        if prev_children == 0:
            self._leaf_remove(parent_slot_id)

    # ------------------------------------------------------------------
    # Insert, unlink, and O(1) slot acquisition / eviction
    # ------------------------------------------------------------------

    def insert_slot(
        self,
        slot: int,
        key: Any,
        *,
        generation: int,
        key_hash64: int,
        ready: bool,
        pin_count: int,
        session_sid: int = -1,
        session_gen: int = 0,
        parent_slot_id: int = -1,
        expected_parent_gen: int = 0,
    ) -> None:
        gen = int(generation) & 0xFFFFFFFFFFFFFFFF
        tick = self.next_touch_tick()
        flags = SLOT_FLAG_OCCUPIED | (SLOT_FLAG_READY if ready else 0)
        self.slot_gen[slot] = gen
        self.slot_key_hash64[slot] = int(key_hash64) & 0xFFFFFFFFFFFFFFFF
        self.slot_pin_count[slot] = int(pin_count)
        self.slot_flags[slot] = flags
        self.slot_touch_tick[slot] = tick

        self.parent_slot[slot] = -1
        self.parent_gen[slot] = 0
        self.child_count[slot] = 0
        self.chain_depth[slot] = 0
        self.root_slot[slot] = slot
        self.root_gen[slot] = gen

        self.session_slot[slot] = int(session_sid)
        self.session_gen_stamp[slot] = int(session_gen) & 0xFFFFFFFFFFFFFFFF

        self.slot_keys[slot] = key
        self.key_to_slot[key] = slot

        self.num_occupied += 1
        if ready:
            self.num_ready += 1
        if pin_count > 0:
            self.num_pinned_slots += 1

        self._lru_append(slot)
        self._leaf_append(slot)
        if parent_slot_id >= 0:
            self.link_causal_parent(parent_slot_id, expected_parent_gen, slot)

    def unlink_slot(
        self,
        slot: int,
        *,
        promote_parent_front: bool = False,
        return_to_free: bool = False,
    ) -> Any:
        """Remove ``slot`` from indices/LRUs, propagate 1-hop child warmth, and
        optionally recycle ``slot`` into the free min-heap."""
        flags = self.slot_flags[slot]
        if (flags & SLOT_FLAG_OCCUPIED) == 0:
            return None

        key = self.slot_keys[slot]
        self.slot_keys[slot] = None
        if key is not None:
            mapped = self.key_to_slot.get(key)
            if mapped == slot:
                del self.key_to_slot[key]

        self._lru_remove(slot)
        self._leaf_remove(slot)

        if (self.slot_flags[slot] & SLOT_FLAG_READY) != 0:
            self.num_ready -= 1
        if self.slot_pin_count[slot] > 0:
            self.num_pinned_slots -= 1
            self.slot_pin_count[slot] = 0
        self.num_occupied -= 1

        removed_tick = self.slot_touch_tick[slot]
        p = self.parent_slot[slot]
        p_gen = self.parent_gen[slot]

        # Clear descriptor & invalidate slot_gen so stale parent/session refs miss.
        self.slot_flags[slot] = 0
        self.slot_gen[slot] = 0
        self.slot_key_hash64[slot] = 0
        self.slot_touch_tick[slot] = 0
        self.parent_slot[slot] = -1
        self.parent_gen[slot] = 0
        self.child_count[slot] = 0
        self.chain_depth[slot] = 0
        self.root_slot[slot] = -1
        self.root_gen[slot] = 0
        self.session_slot[slot] = -1
        self.session_gen_stamp[slot] = 0

        if (
            p >= 0
            and (self.slot_flags[p] & SLOT_FLAG_OCCUPIED) != 0
            and self.slot_gen[p] == p_gen
        ):
            if removed_tick > self.slot_touch_tick[p]:
                self.slot_touch_tick[p] = removed_tick
            rem_children = self.child_count[p] - 1
            if rem_children <= 0:
                self.child_count[p] = 0
                if (self.slot_flags[p] & SLOT_FLAG_IN_LEAF_LRU) == 0:
                    head = self.leaf_head
                    if (
                        promote_parent_front
                        and head >= 0
                        and self.slot_touch_tick[p] <= self.slot_touch_tick[head]
                    ):
                        self._leaf_prepend(p)
                    else:
                        self._leaf_append(p)
            else:
                self.child_count[p] = rem_children

        if return_to_free:
            heapq.heappush(self._free_heap, slot)
        return key

    def restore(self, blocks: Iterable[SavedSlot], first_generation: int) -> int:
        """Fill an empty table with blocks saved before a restart, oldest first.

        A block is always younger than its parent, so the order also rebuilds the causal
        links; one whose parent is gone becomes a root. New generations start above every
        restored one and at or above ``first_generation``."""
        assert self.num_occupied == 0 and self._free_cursor == self._first_slot
        last_slot = self._first_slot - 1
        for block in blocks:
            slot = block.slot
            if not self._first_slot <= slot < self._capacity or self.is_occupied(slot):
                continue
            self.insert_slot(
                slot,
                block.key,
                generation=block.generation,
                key_hash64=block.key_hash64,
                ready=True,
                pin_count=0,
                parent_slot_id=(
                    block.parent_slot if block.parent_slot < self._capacity else -1
                ),
                expected_parent_gen=block.parent_generation,
            )
            last_slot = max(last_slot, slot)
            first_generation = max(first_generation, block.generation + 1)
        self._free_cursor = last_slot + 1
        # Ascending, so already a heap.
        self._free_heap = [
            slot
            for slot in range(self._first_slot, self._free_cursor)
            if not self.is_occupied(slot)
        ]
        self._next_gen = max(self._next_gen, first_generation)
        return self.num_occupied

    def pop_free_slot(self) -> int:
        if self._free_heap and (
            self._free_cursor >= self._capacity
            or self._free_heap[0] < self._free_cursor
        ):
            return heapq.heappop(self._free_heap)
        if self._free_cursor < self._capacity:
            slot = self._free_cursor
            self._free_cursor += 1
            return slot
        if self._free_heap:
            return heapq.heappop(self._free_heap)
        return -1

    def push_free_slot(self, slot: int) -> None:
        if self._first_slot <= slot < self._capacity:
            heapq.heappush(self._free_heap, int(slot))

    def acquire_one_slot(
        self, *, eviction_policy: str = "lru", require_ready_to_evict: bool = True
    ) -> tuple[int | None, Any]:
        """Pop lowest-offset free slot or evict one unpinned slab in O(1) amortized."""
        free_slot = self.pop_free_slot()
        if free_slot >= 0:
            return free_slot, None

        if eviction_policy == "leaf_first":
            cur = self.leaf_head
            while cur >= 0:
                nxt = self.leaf_next[cur]
                if self.slot_pin_count[cur] == 0 and (
                    not require_ready_to_evict
                    or (self.slot_flags[cur] & SLOT_FLAG_READY) != 0
                ):
                    evicted_key = self.unlink_slot(
                        cur, promote_parent_front=True, return_to_free=False
                    )
                    return cur, evicted_key
                cur = nxt

        cur = self.lru_head
        while cur >= 0:
            nxt = self.lru_next[cur]
            if self.slot_pin_count[cur] == 0 and (
                not require_ready_to_evict
                or (self.slot_flags[cur] & SLOT_FLAG_READY) != 0
            ):
                evicted_key = self.unlink_slot(
                    cur, promote_parent_front=False, return_to_free=False
                )
                return cur, evicted_key
            cur = nxt

        return None, None

    def ordered_occupied_keys(self) -> list[Any]:
        out: list[Any] = []
        cur = self.lru_head
        while cur >= 0:
            key = self.slot_keys[cur]
            if key is not None:
                out.append(key)
            cur = self.lru_next[cur]
        return out

    def reset(self) -> list[Any]:
        """Invalidate all slots, bump generation, and reset free cursor in O(occupied)."""
        removed_keys = self.ordered_occupied_keys()
        cur = self.lru_head
        while cur >= 0:
            nxt = self.lru_next[cur]
            self.slot_flags[cur] = 0
            self.slot_gen[cur] = 0
            self.slot_key_hash64[cur] = 0
            self.slot_pin_count[cur] = 0
            self.slot_touch_tick[cur] = 0
            self.lru_prev[cur] = -1
            self.lru_next[cur] = -1
            self.leaf_prev[cur] = -1
            self.leaf_next[cur] = -1
            self.parent_slot[cur] = -1
            self.parent_gen[cur] = 0
            self.child_count[cur] = 0
            self.chain_depth[cur] = 0
            self.root_slot[cur] = -1
            self.root_gen[cur] = 0
            self.session_slot[cur] = -1
            self.session_gen_stamp[cur] = 0
            self.slot_keys[cur] = None
            cur = nxt

        self.key_to_slot.clear()
        self.lru_head = -1
        self.lru_tail = -1
        self.leaf_head = -1
        self.leaf_tail = -1
        self.num_occupied = 0
        self.num_ready = 0
        self.num_pinned_slots = 0
        self._free_cursor = self._first_slot
        self._free_heap.clear()
        self.next_generation()
        return removed_keys
