# SPDX-License-Identifier: Apache-2.0
"""Continue a cached sequence from where it ended, not from its last whole block.

The prefix cache finds whole blocks, so a prompt whose every token is cached still
recomputed the tokens past its last block boundary, up to 256 of them. The pages of
those tokens exist: a page row is written once for its position, so a donor's partly
filled last block stays valid below the donor's end however far the donor goes on.

This table remembers where prompts and finished answers ended and which blocks hold
the tail past the last hashed one. A hit is the hashed blocks plus that tail. The KV
manager then gives the request its own copy of a partly filled block, with the
copy-on-write it already has for a hit that ends inside a block.

A tail is compared token by token, and every row of every image has the same token.
An end therefore also keeps which images its tail holds and where, and a request
shares it only up to the first image that is not the same one in the same place. The
hashed blocks before the tail have the images in their hashes.

Nothing is pinned. A tail block counts as free as soon as its requests are gone; it
only waits at the end of the eviction queue with the hashed blocks, and the pool says
when it hands the block out again, which forgets every end that used it.

With a drive (``kv_offload/ends.py``) it is not forgotten. The ends of a finished
request are saved there in idle time. An end whose blocks are gone stays in the table,
and the prompt that continues from it waits while they are read back into free blocks,
together with those hashed blocks before them that memory no longer has. All who wait for
one end share one read. An engine with nothing to run starts the reads of every waiting
prompt first and then admits them together (``begin_step``).

A prompt that is cached to its very last token needs no model pass at all. The workers
keep the last row of each remembered prompt (``runner/prompt_rows.py``), which is all
the sampler and the next step read of it. When such a prompt is alone in its step, the
step returns that row in place of running the model.
"""

from __future__ import annotations

import time
from bisect import bisect_left, insort
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

from spark_ds41.kv_offload.end_transfers import end_key
from spark_ds41.model.shared_window import END_SLACK
from spark_ds41.runner.prompt_rows import MAX_ENDS, PromptRow
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    generate_block_hash_extra_keys,
    make_block_hash_with_group_id,
    resolve_block_hashes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.request import RequestStatus

logger = init_logger(__name__)

# A request may still continue from END_SLACK rows below an end. A repeated prompt
# computes its last rows again (MIN_ROWS), and a chat's next turn often differs from
# the last one only in the token or two that opened the answer. Below a prompt's end it is
# a replay more: the same text with another question goes on where the questions part.
# Rows a hit leaves to compute. The last one gives the logits. With only one left the
# scheduler would take the request for a decode and pad it with placeholder drafts.
MIN_ROWS = 2
# A turn may reopen its answer with a different assistant and thinking marker.
# The alignment slack of the saved rows must not also cover a changed question.
ANSWER_OPENING = 2
# The compressor pairs rows. A request that starts on an odd position reads the row
# before it from its donor's ring, which the donor overwrites as it goes on; one that
# starts on an even position reads nothing.
ROW_PAIR = 2
# A step's layer slice when it runs none of them.
NO_LAYERS = (1 << 20, 1 << 20)
# Rows a read from the drive must spare the prompt beyond what memory has of it. A read
# holds the prompt back for a step or two; 82 rows took one Spark three seconds after a long prompt.
WORTH_A_READ = 16
# The longest an idle engine holds back a whole group while ends of some of it are read.
# A read takes 4 to 8 ms. A step without those requests took one Spark 7 to 10 s.
TOGETHER_S = 0.050
# Free blocks that a read leaves for the requests that run.
SPARE_BLOCKS = 64
# Where an image that is not there begins: past every position.
NOWHERE = 1 << 62
# An image's first position, the one past its last, and which image it is.
Image = tuple[int, int, str]
Tail = tuple[tuple[int, ...], tuple[Image, ...]]


@dataclass(eq=False, slots=True)
class SavedEnd:
    """Where one sequence ended. ``tails`` maps a KV group to the index of its first
    kept block and the blocks from there to the end. ``keys`` has the drive's name of
    each of them once they are being saved, ``on_drive`` says that they are, and
    ``away`` that memory has them no more."""

    key: Any
    base: int
    tokens: tuple[int, ...]
    images: tuple[Image, ...]
    low: int
    floor: int
    tails: dict[int, tuple[int, list[Any]]]
    owner: str
    prompt_end: int
    slot: int | None = None
    keys: dict[int, list[Any]] | None = None
    on_drive: bool = False
    away: bool = False

    @property
    def length(self) -> int:
        return self.base + len(self.tokens)


def _ceil_div(value: int, size: int) -> int:
    return -(-value // size)


def _common_prefix(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def _images(request: Any, base: int) -> tuple[Image, ...]:
    """``request``'s images with a row at ``base`` or later, in order."""
    spans = (
        (image.mm_position.offset, image.mm_position.length, image.identifier)
        for image in request.mm_features or ()
    )
    return tuple((at, at + rows, name) for at, rows, name in spans if at + rows > base)


def _first_other_image(left: tuple[Image, ...], right: tuple[Image, ...]) -> int:
    """The first position where one side has an image that the other has not."""
    for a, b in zip_longest(left, right, fillvalue=(NOWHERE, NOWHERE, "")):
        if a != b:
            return min(a[0], b[0])
    return NOWHERE


class SavedEnds:
    """The saved ends of one scheduler's KV cache manager."""

    def __init__(
        self,
        manager: Any,
        decoder_groups: tuple[Any, ...],
        eligible: Any,
        keep_rows: bool = False,
    ):
        self.manager = manager
        self.coordinator = manager.coordinator
        self.eligible = eligible
        self.decoder_groups = decoder_groups
        self.pool = decoder_groups[0].block_pool
        self.unit = decoder_groups[0].scheduler_block_size
        self.replay_tokens = self.coordinator.prefix_replay_tokens
        managers = self.coordinator.single_type_managers
        # Dense groups keep every block, hashed once full; encoder windows and the
        # bounded decoder and draft windows keep the blocks their window reaches.
        self.dense = {
            gid: m for gid, m in enumerate(managers) if type(m) is FullAttentionManager
        }
        self.decoder = {gid: m for gid, m in enumerate(managers) if m in decoder_groups}
        self.windows = {
            gid: m
            for gid, m in enumerate(managers)
            if isinstance(m, SlidingWindowManager) or gid in self.decoder
        }
        self._ends: OrderedDict[int, SavedEnd] = OrderedDict()
        # Within a block prefix, save an identical end by key. Iterating the
        # values still gives partial hits in their original insertion order.
        self._by_key: dict[Any, dict[Tail, SavedEnd]] = {}
        self._short: dict[Any, list[tuple[int, ...]]] = {}
        self._by_block: dict[int, list[SavedEnd]] = {}
        self._by_owner: dict[str, list[SavedEnd]] = {}
        # Running requests whose prompt end was looked at.
        self._past_prompt: set[str] = set()
        self.rings = [
            gid for gid, m in enumerate(managers) if isinstance(m, CircularBufferManager)
        ]
        self._free_slots = list(range(MAX_ENDS - 1, -1, -1)) if keep_rows else []
        # Slots written for prompts whose end is not saved yet.
        self._slots: dict[str, int] = {}
        # Hits that hold every row of their prompt, and where they start.
        self._whole: dict[str, tuple[SavedEnd, int]] = {}
        # The drive, if there is one, the blocks its saves still read, the requests
        # that wait for an end, and those that had their one read.
        self.drive: Any = None
        self._read_by: dict[int, int] = {}
        self._waiting: set[str] = set()
        self._served: set[str] = set()
        # The requests behind each read under way, and since when a group waits whole.
        self._reading: dict[int, list[str]] = {}
        self._together_since: float | None = None
        self._together = False
        self._serial = 0

    @classmethod
    def supports(cls, manager: Any, decoder_groups: tuple[Any, ...]) -> bool:
        """Whether every KV group is one whose blocks this table understands: dense or
        windowed pages of one pool, or a ring that holds no page of a position."""
        managers = manager.coordinator.single_type_managers
        pool = decoder_groups[0].block_pool
        return any(type(m) is FullAttentionManager for m in managers) and all(
            isinstance(m, CircularBufferManager)
            or (
                m.block_pool is pool
                and (
                    type(m) is FullAttentionManager
                    or isinstance(m, SlidingWindowManager)
                    or m in decoder_groups
                )
            )
            for m in managers
        )

    # -- saving ---------------------------------------------------------------

    def _key(self, request: Any, blocks: int) -> Any:
        """What a sequence's first ``blocks`` whole blocks are cached under. Without
        one, what keeps two equal short prompts apart: a salt, an adapter, a model.
        Images are not in it: ``find`` compares those of the tail."""
        if blocks == 0:
            return generate_block_hash_extra_keys(request, 0, 0, 0)[0]
        index = blocks * self.unit // self.pool.hash_block_size - 1
        hashes = request.block_hashes
        return hashes[index] if index < len(hashes) else None

    def _first_row(self, gid: int, start: int, floor: int) -> int:
        """The first row of a window group that a request reads which continues from
        ``start``. No decoder row lies below ``floor``."""
        first = max(0, start - self.windows[gid].num_retained_tokens)
        return max(first, floor) if gid in self.decoder else first

    def _lowest_start(
        self, request_id: str, end: int, slack: int, floor: int
    ) -> int | None:
        """The first position from ``end - slack`` on whose window every group
        still holds, or None when even the end's is gone."""
        spans = []
        for gid, manager in (*self.dense.items(), *self.windows.items()):
            blocks = manager.req_to_blocks.get(request_id, ())
            stop = _ceil_div(end, manager.block_size)
            if stop > len(blocks):
                return None
            first = stop
            while first > 0 and not blocks[first - 1].is_null:
                first -= 1
            spans.append((gid, first * manager.block_size, manager.block_size))
        for start in range(max(1, end - slack), end + 1):
            if all(
                (self._first_row(gid, start, floor) if gid in self.windows else 0)
                // size * size >= held
                for gid, held, size in spans
            ):
                return start
        return None

    def save(self, request: Any, end: int, slack: int = END_SLACK) -> SavedEnd | None:
        """Remember that ``request``'s first ``end`` tokens are in its blocks."""
        request_id = request.request_id
        inherited = self.decoder_groups[0]._restored_floor.get(request_id)
        floor = (
            inherited
            if inherited is not None
            else max(0, request.num_prompt_tokens - self.replay_tokens)
        )
        low = self._lowest_start(request_id, end, slack, floor)
        if low is None:
            return None
        hashed = min(
            m.num_cached_block.get(request_id, 0) * m.block_size
            for m in self.dense.values()
        )
        blocks = min(hashed, low) // self.unit
        key = self._key(request, blocks)
        if key is None and blocks:
            return None
        base = blocks * self.unit
        tokens = tuple(request.all_token_ids[base:end])
        images = _images(request, base)
        bucket = self._by_key.get((blocks, key))
        known = bucket.get((tokens, images)) if bucket else None
        if known is not None:
            if known.away:
                # Memory has it again, in this request's blocks.
                self.forget(known)
            else:
                # The request came from this end, or computed the same one again.
                known.prompt_end = max(known.prompt_end, request.num_prompt_tokens)
                self._ends.move_to_end(id(known))
                return known
        tails = {}
        for gid, manager in (*self.dense.items(), *self.windows.items()):
            size = manager.block_size
            first = (
                self._first_row(gid, low, floor) // size
                if gid in self.windows
                else base // size
            )
            held = manager.req_to_blocks[request_id][first : _ceil_div(end, size)]
            tails[gid] = (first, list(held))
        saved = SavedEnd(
            (blocks, key), base, tokens, images, low, floor, tails, request_id,
            request.num_prompt_tokens,
        )
        self._ends[id(saved)] = saved
        self._by_key.setdefault(saved.key, {})[tokens, images] = saved
        if not blocks:
            insort(self._short.setdefault(saved.key, []), tokens)
        self._by_owner.setdefault(request_id, []).append(saved)
        self._watch(saved)
        while len(self._ends) > MAX_ENDS:
            self.forget(next(iter(self._ends.values())))
        return saved

    def _watch(self, saved: SavedEnd) -> None:
        for _, held in saved.tails.values():
            for block in held:
                users = self._by_block.setdefault(block.block_id, [])
                if saved not in users:
                    users.append(saved)
                self.pool._reuse_watchers[block.block_id] = self._on_reuse

    def _unwatch(self, saved: SavedEnd) -> None:
        for _, held in saved.tails.values():
            for block in held:
                users = self._by_block.get(block.block_id)
                if users is None or saved not in users:
                    continue
                users.remove(saved)
                if not users:
                    del self._by_block[block.block_id]
                    if block.block_id not in self._read_by:
                        self.pool._reuse_watchers.pop(block.block_id, None)

    def _save_prompt(self, request: Any) -> None:
        slack = END_SLACK + self.replay_tokens
        saved = self.save(request, request.num_prompt_tokens, slack)
        if saved is not None and saved.slot is None:
            saved.slot = self._slots.pop(request.request_id, None)
        self._release_slot(request.request_id)

    def _release_slot(self, request_id: str) -> None:
        slot = self._slots.pop(request_id, None)
        if slot is not None:
            self._free_slots.append(slot)

    def forget(self, saved: SavedEnd) -> None:
        if self._ends.pop(id(saved), None) is None:
            return
        if saved.slot is not None:
            self._free_slots.append(saved.slot)
            saved.slot = None
        same = self._by_key[saved.key]
        del same[saved.tokens, saved.images]
        if not same:
            del self._by_key[saved.key]
        if not saved.base:
            short = self._short[saved.key]
            short.pop(bisect_left(short, saved.tokens))
            if not short:
                del self._short[saved.key]
        owned = self._by_owner[saved.owner]
        owned.remove(saved)
        if not owned:
            del self._by_owner[saved.owner]
        self._unwatch(saved)

    def _on_reuse(self, block: Any) -> None:
        job = self._read_by.pop(block.block_id, None)
        if job is not None:
            self.drive.flush(job)
        for saved in tuple(self._by_block.get(block.block_id, ())):
            if saved.keys is None:
                self.forget(saved)
            else:
                self._unwatch(saved)
                saved.away = True

    def forget_request_blocks(
        self, request: Any, evicted_block_ids: Iterable[int] = ()
    ) -> None:
        """Forget every saved end that ``request`` owned, touched, or shares a
        prefix with, and drop any prompt-row slot staged for ``request``."""
        request_id = request.request_id
        self._past_prompt.discard(request_id)
        self._whole.pop(request_id, None)
        self._release_slot(request_id)

        doomed: dict[int, SavedEnd] = {
            id(saved): saved for saved in self._by_owner.get(request_id, ())
        }
        for block_id in evicted_block_ids:
            for saved in self._by_block.get(block_id, ()):
                doomed[id(saved)] = saved

        max_blocks = getattr(request, "num_tokens", 0) // self.unit
        for blocks in range(max_blocks, 0, -1):
            key = self._key(request, blocks)
            if key is None:
                continue
            for saved in self._by_key.get((blocks, key), {}).values():
                doomed[id(saved)] = saved

        zero_key = self._key(request, 0)
        zero_ends = self._by_key.get((0, zero_key))
        if zero_ends:
            all_tokens = getattr(request, "all_token_ids", ())
            req_len = len(all_tokens)
            req_images = _images(request, 0)
            tokens: tuple[int, ...] = ()
            for saved in zero_ends.values():
                if len(tokens) < len(saved.tokens):
                    tokens = tuple(all_tokens[: len(saved.tokens)])
                shared = min(
                    _common_prefix(tokens, saved.tokens),
                    _first_other_image(req_images, saved.images),
                )
                need = max(saved.low, 1)
                if req_len >= MIN_ROWS:
                    need = min(need, req_len)
                if shared >= need:
                    doomed[id(saved)] = saved

        if not doomed:
            return
        # Any sibling end sharing a physical tail page with a doomed end holds
        # the same prefix rows (and if that page was later filled and hashed,
        # any longer end anchored on its hash is now unreachable too).
        pending_ends = list(doomed.values())
        seen_blocks: set[int] = set()
        while pending_ends:
            cur = pending_ends.pop()
            for _, held in () if cur.away else cur.tails.values():
                for blk in held:
                    if getattr(blk, "is_null", True) or blk.block_id in seen_blocks:
                        continue
                    seen_blocks.add(blk.block_id)
                    bhash = getattr(blk, "block_hash", None)
                    bhash_tokens = getattr(blk, "block_hash_num_tokens", None)
                    self.pool._maybe_evict_cached_block(blk)
                    if bhash is not None and bhash_tokens:
                        anchor = (int(bhash_tokens) // self.unit, bytes(bhash)[:-4])
                        for anchored in self._by_key.get(anchor, {}).values():
                            if id(anchored) not in doomed:
                                doomed[id(anchored)] = anchored
                                pending_ends.append(anchored)
                    for other in self._by_block.get(blk.block_id, ()):
                        if id(other) not in doomed:
                            doomed[id(other)] = other
                            pending_ends.append(other)
        for saved in doomed.values():
            self.forget(saved)
        if self._whole:
            for other_id in [
                other_id
                for other_id, (saved, _) in self._whole.items()
                if id(saved) in doomed
            ]:
                self._whole.pop(other_id, None)

    # -- the drive ------------------------------------------------------------

    def use_drive(self, connector: Any) -> None:
        keep = getattr(connector, "keep_ends", None)
        if keep is not None:
            self.drive = keep(self._is_held)

    def _is_held(self, request_id: str) -> bool:
        return self._together or request_id in self._waiting

    def begin_step(self, prompts: Iterable[Any]) -> None:
        """``prompts`` could start in this step, which has nothing else to run. If the
        drive has ends of some of them, all the reads start now and the group waits for
        them: whoever starts first would hold up the others for its whole prompt."""
        self._together = False
        if self.drive is None:
            return
        prompts = list(prompts)
        if len(prompts) > 1:
            for request in prompts:
                if request.request_id in self._served or not self._may_look_up(request):
                    continue
                hit = self.find(request)
                if hit is not None and hit[0] is None:
                    self.manager.get_computed_blocks(request)
            if any(request.request_id in self._waiting for request in prompts):
                now = time.monotonic()
                if self._together_since is None:
                    self._together_since = now
                self._together = now - self._together_since < TOGETHER_S
                return
        self._together_since = None

    def _dense_keys(self, request: Any, stop: int) -> Any:
        """Each dense group's whole blocks below position ``stop``: the group, the
        block's index, its hash and the drive's key."""
        for gid, manager in self.dense.items():
            size = manager.block_size
            hashes = resolve_block_hashes(
                request.block_hashes, self.pool.hash_block_size, size
            )
            for index in range(stop // size):
                yield gid, index, hashes[index], make_offload_key(hashes[index], gid)

    def _save_to_drive(self, request: Any) -> None:
        """Save the ends of a request that gives its blocks back. Of a prompt too short
        for the connector the whole blocks before them go along."""
        request_id = request.request_id
        ends = [
            saved
            for saved in self._by_owner.get(request_id, ())
            if saved.keys is None
        ]
        if not ends:
            return
        self._serial += 1
        blocks: dict[int, Any] = {}
        names: dict[int, Any] = {}
        for saved in ends:
            keys = {}
            for gid, (first, held) in saved.tails.items():
                for index, block in enumerate(held, first):
                    if block.block_id not in names:
                        names[block.block_id] = end_key(self._serial, gid, index)
                        blocks[block.block_id] = block
                keys[gid] = [names[block.block_id] for block in held]
            saved.keys = keys
        sources = {name: block for block, name in names.items()}
        if request.num_prompt_tokens < self.drive.min_prompt_tokens:
            tables = self.coordinator.single_type_managers
            stop = max(saved.base for saved in ends)
            for gid, index, _, key in self._dense_keys(request, stop):
                block = tables[gid].req_to_blocks[request_id][index]
                sources[key] = block.block_id

        def done(ok: bool) -> None:
            for block_id in sources.values():
                if self._read_by.get(block_id) == job:
                    del self._read_by[block_id]
                    if block_id not in self._by_block:
                        self.pool._reuse_watchers.pop(block_id, None)
            for saved in ends:
                saved.on_drive = ok
                if not ok:
                    saved.keys = None
                    if saved.away:
                        self.forget(saved)

        job = self.drive.store(
            request_id, list(sources), list(sources.values()), done
        )
        if job is None:
            for saved in ends:
                saved.keys = None
            return
        for block_id in sources.values():
            self._read_by[block_id] = job
            self.pool._reuse_watchers[block_id] = self._on_reuse

    def _missing(self, request: Any, saved: SavedEnd) -> tuple | None:
        """What a hit on ``saved`` needs that memory lacks, if the drive has it all: the
        dense blocks before the tail with their keys. And the ones memory has."""
        if self.drive is None:
            return None
        if saved.away and not saved.on_drive:
            return None
        missing, present = [], []
        for gid, index, block_hash, key in self._dense_keys(request, saved.base):
            cached = self.pool.get_cached_block(block_hash, [gid])
            if cached:
                present.append(cached[0])
            else:
                missing.append((gid, index, block_hash, key))
        keys = [key for *_, key in missing]
        if saved.away:
            keys += {key: None for held in saved.keys.values() for key in held}
        return (missing, present) if self.drive.holds(keys) else None

    def _read_back(self, request: Any, saved: SavedEnd) -> None:
        """Start reading what ``saved`` lacks. The connector holds ``request`` back
        until it is there; then the plain search finds it in memory."""
        behind = self._reading.get(id(saved))
        if behind is not None:
            # The same end lacks the same blocks for everyone who continues from it.
            behind.append(request.request_id)
            self._waiting.add(request.request_id)
            return
        needed = self._missing(request, saved)
        if needed is None:
            return
        missing, present = needed
        pool, request_id = self.pool, request.request_id
        tail_keys: list[Any] = []
        if saved.away:
            tail_keys = list(
                dict.fromkeys(key for held in saved.keys.values() for key in held)
            )
        else:
            tails = [b for _, held in saved.tails.values() for b in held]
            present += {b.block_id: b for b in tails}.values()
        # The blocks that are there must not be handed out for those that are not.
        pool.touch(present)
        count = len(missing) + len(tail_keys)
        if count + SPARE_BLOCKS > pool.get_num_free_blocks():
            pool.free_blocks(present[::-1])
            return
        blocks = pool.get_new_blocks(count)
        dense, tail = blocks[: len(missing)], blocks[len(missing) :]

        def done(ok: bool) -> None:
            self._waiting.difference_update(self._reading.pop(id(saved)))
            known = id(saved) in self._ends
            if ok and known:
                for (gid, index, block_hash, _), block in zip(missing, dense):
                    pool._insert_block_hash(
                        make_block_hash_with_group_id(block_hash, gid),
                        block,
                        num_tokens=(index + 1) * self.dense[gid].block_size,
                    )
                if tail and saved.away:
                    at = dict(zip(tail_keys, tail))
                    saved.tails = {
                        gid: (first, [at[key] for key in saved.keys[gid]])
                        for gid, (first, _) in saved.tails.items()
                    }
                    saved.away = False
                    self._watch(saved)
            elif known:
                self.forget(saved)
            pool.free_blocks([*tail, *(present + dense)[::-1]])

        self._waiting.add(request_id)
        self._reading[id(saved)] = [request_id]
        self.drive.load(
            request_id,
            [key for *_, key in missing] + tail_keys,
            [block.block_id for block in blocks],
            done,
        )

    # -- finding --------------------------------------------------------------

    def continues(self, request: Any, floor: int, end: int) -> bool:
        """Does an end on this replay show that the request continues the turn?

        A whole block may reach further than a tail hit, or spare a drive read.
        Even an end whose blocks have left memory still identifies its tokens.
        """
        for saved in reversed(self._ends.values()):
            if saved.floor != floor or saved.length < end:
                continue
            through = max(
                end, saved.base, saved.length - END_SLACK,
                saved.prompt_end - ANSWER_OPENING,
            )
            if through > request.num_prompt_tokens:
                continue
            blocks, key = saved.key
            if self._key(request, blocks) != key:
                continue
            tokens = tuple(request.all_token_ids[saved.base:through])
            if tokens != saved.tokens[: through - saved.base]:
                continue
            if _first_other_image(_images(request, saved.base), saved.images) >= through:
                return True
        return False

    def find(self, request: Any, bound: int | None = None) -> tuple | None:
        """The furthest position ``request`` can continue from: its blocks for every
        group, that position, the floor its decoder rows were rebuilt from (None where
        the request rebuilds them itself), and the end it was found in if the workers
        keep that end's last row and it is this very prompt's, to the last token.

        Where the drive has blocks that memory lacks, None stands for the blocks, and
        the last value is the end to read back."""
        length = request.num_prompt_tokens
        cap = min(request.get_max_cache_hit_length(bound), length - MIN_ROWS)
        if not self._ends or cap <= 0:
            return None
        rebuilt_from = self.replay_floor(request)
        usable: list[tuple] = []
        for blocks in range(cap // self.unit, -1, -1):
            key = blocks, self._key(request, blocks)
            known = self._by_key.get(key)
            tokens: tuple[int, ...] = ()
            images = _images(request, blocks * self.unit) if known else ()
            candidates: Iterable[SavedEnd] = known.values() if known else ()
            longest = length
            if known and length <= self.unit:
                # With no block prefix there is only one bucket. A resident
                # exact hit with its last row and the right floor wins even
                # a tie at the highest possible start.
                tokens = tuple(request.all_token_ids[:length])
                exact = known.get((tokens, images))
                if (
                    exact is not None
                    and exact.slot is not None
                    and not exact.away
                    and exact.floor == rebuilt_from
                    and cap - cap % ROW_PAIR >= max(exact.low, 1)
                ):
                    candidates = (exact,)
                elif len(known) > 1:
                    # In token order a prefix is contiguous. One of our two
                    # neighbours therefore shares the longest possible one.
                    # This only bounds the search. Images, floors and equal
                    # hits are still checked in insertion order.
                    short = self._short[key]
                    pos = bisect_left(short, tokens)
                    longest = max(
                        _common_prefix(tokens, other)
                        for other in short[max(0, pos - 1) : pos + 1]
                    )
                    cap = min(cap, longest)
            certain = 0
            for saved in candidates:
                if saved.low > cap:
                    continue
                if len(tokens) < len(saved.tokens) and len(tokens) < length - saved.base:
                    tokens = tuple(
                        request.all_token_ids[
                            saved.base : saved.base + len(saved.tokens)
                        ]
                    )
                # With no hashed blocks a resident hit cannot lose a page in
                # _hit_blocks. To beat it the next end must share another pair.
                # An exact prompt that would win a tie shares that pair too.
                if not blocks and (
                    len(saved.tokens) < certain + ROW_PAIR
                    or len(tokens) < certain + ROW_PAIR
                    or saved.tokens[certain] != tokens[certain]
                    or saved.tokens[certain + 1] != tokens[certain + 1]
                ):
                    continue
                # A hit shares every token below ``low``. The last of them alone rules
                # out nearly every other text, however long an opening they share.
                at = saved.low - saved.base
                if (
                    tokens[at - 1 : at] != saved.tokens[at - 1 : at]
                    or tokens[:at] != saved.tokens[:at]
                ):
                    continue
                shared = min(
                    saved.base + _common_prefix(tokens, saved.tokens),
                    _first_other_image(images, saved.images),
                )
                start = min(shared, cap)
                start -= start % ROW_PAIR
                if start > rebuilt_from and (
                    saved.floor > rebuilt_from
                    or saved.floor < rebuilt_from
                    and (
                        start < saved.length - END_SLACK
                        or shared < saved.prompt_end - ANSWER_OPENING
                    )
                ):
                    # The donor's decoder rows began later than this request's would. Or
                    # earlier, and this is no next turn but another question, whose
                    # answer must not depend on which one came before it.
                    start = rebuilt_from - rebuilt_from % ROW_PAIR
                # Of two equally far, the one whose last row the workers keep.
                same = saved.slot is not None and shared == length == saved.length
                rank = (start, same)
                if start >= max(saved.low, 1):
                    usable.append((*rank, not saved.away, saved))
                    if not blocks and not saved.away and start > certain:
                        certain = start
                        if (same or longest < length) and start == cap - cap % ROW_PAIR:
                            break
            # An end kept under one whole block less may reach further than these.
            above = (blocks + 1) * self.unit if blocks else 0
            ready = [end for end in usable if end[0] >= above]
            usable = [end for end in usable if end[0] < above]
            ready.sort(key=lambda end: end[:3], reverse=True)
            for start, same, _, saved in ready:
                found = None
                if not saved.away:
                    found = self._hit_blocks(
                        request, saved, start, start > rebuilt_from
                    )
                if found is None and (
                    request.request_id in self._served
                    or self._missing(request, saved) is None
                ):
                    continue
                self._ends.move_to_end(id(saved))
                if found is not None:
                    self._refresh(saved)
                floor = saved.floor if start > rebuilt_from else None
                return found, start, floor, saved if same or found is None else None
        return None

    def _refresh(self, saved: SavedEnd) -> None:
        """Put the free blocks of an end that was hit behind all others. A hit takes only
        those it copies. The rest, such as decoder rows that a longer prompt rebuilds,
        would grow old and take the end with them, however often it is used."""
        queue = self.pool.free_block_queue
        free = {
            block.block_id: block
            for _, held in saved.tails.values()
            for block in held
            if block.ref_cnt == 0 and block.prev_free_block is not None
        }
        for block in free.values():
            queue.remove(block)
        queue.append_n(list(free.values()))

    def _holds_every_row(self, request: Any, start: int) -> bool:
        """Whether a hit on this very prompt also holds the rows it leaves to compute:
        its decoder rows came along, and every group's last block, which the request
        gets a copy of, reaches from before ``start`` to the prompt's end."""
        length = request.num_prompt_tokens
        return start > self.replay_floor(request) and all(
            start % m.block_size
            and _ceil_div(start, m.block_size) == _ceil_div(length, m.block_size)
            for m in (*self.dense.values(), *self.windows.values())
        )

    def replay_floor(self, request: Any) -> int:
        return max(0, request.num_prompt_tokens - self.replay_tokens)

    def _hit_blocks(
        self, request: Any, saved: SavedEnd, start: int, decoder_rows: bool
    ) -> tuple[list[Any], ...] | None:
        found: list[list[Any]] = [
            [] for _ in self.coordinator.single_type_managers
        ]
        for gid, manager in self.dense.items():
            size = manager.block_size
            hashes = resolve_block_hashes(
                request.block_hashes, self.pool.hash_block_size, size
            )
            for index in range(saved.base // size):
                cached = self.pool.get_cached_block(hashes[index], [gid])
                if not cached:
                    return None
                found[gid].append(cached[0])
        null = self.pool.null_block
        for gid, (first, held) in saved.tails.items():
            if gid in self.decoder and not decoder_rows:
                continue
            size = (self.dense.get(gid) or self.windows[gid]).block_size
            tail = held[: max(0, _ceil_div(start, size) - first)]
            if gid in self.windows:
                found[gid] = [null] * first
            found[gid] += tail
        return tuple(found)

    # -- the KV cache manager's calls -----------------------------------------

    def _set_floor(self, request_id: str, floor: int | None) -> None:
        for group in self.decoder_groups:
            if floor is None:
                group._restored_floor.pop(request_id, None)
            else:
                group._restored_floor[request_id] = floor

    def _may_look_up(self, request: Any) -> bool:
        return (
            self.manager.prefix_cache_lookup_enabled(request)
            and request.num_tokens == request.num_prompt_tokens
            and self.eligible(request)
        )

    def before_allocation(self, request: Any) -> None:
        """A request asks for its next blocks. The first time after its prompt, the
        prompt's end is complete and no window has slid past it."""
        request_id = request.request_id
        if (
            request.num_computed_tokens != request.num_prompt_tokens
            or request_id in self._past_prompt
        ):
            return
        self._past_prompt.add(request_id)
        if self.eligible(request):
            self._save_prompt(request)

    def after_schedule(self, output: Any, requests: dict[str, Any]) -> None:
        """Tell the workers which prompts' last rows this step computes and in which
        slots to keep them, or that this step needs no model pass."""
        keep = []
        for request_id, count in output.num_scheduled_tokens.items():
            whole = self._whole.pop(request_id, None)
            request = requests.get(request_id)
            if request is None or not self.eligible(request):
                continue
            length = request.num_prompt_tokens
            before = request.num_computed_tokens - count
            if not before < length == request.num_computed_tokens == request.num_tokens:
                continue
            if (
                whole is not None
                and whole[0].slot is not None
                and whole[1] == before
                and len(output.num_scheduled_tokens) == 1
                and getattr(output, "prefill_layer_segment", None) is None
            ):
                output.restored_prompt_row = self._row(request, whole[0].slot)
                output.prefill_layer_segment = NO_LAYERS
                return
            if self._free_slots and request_id not in self._slots:
                self._slots[request_id] = self._free_slots.pop()
                keep.append(self._row(request, self._slots[request_id]))
        if keep:
            output.kept_prompt_rows = keep

    def _row(self, request: Any, slot: int) -> PromptRow:
        length = request.num_prompt_tokens
        rings: tuple[int, ...] = ()
        if length % ROW_PAIR:
            blocks = self.manager.get_block_ids(request.request_id)
            rings = tuple(blocks[gid][0] for gid in self.rings)
        return PromptRow(request.request_id, slot, length - 1, rings)

    def before_free(self, request: Any) -> None:
        """A request gives its blocks back: remember where its answer ended."""
        request_id = request.request_id
        saved_prompt = request_id in self._past_prompt
        self._past_prompt.discard(request_id)
        self._whole.pop(request_id, None)
        self._served.discard(request_id)
        if request.status == RequestStatus.FINISHED_ERROR:
            for saved in tuple(self._by_owner.get(request_id, ())):
                self.forget(saved)
        elif request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ) and self.eligible(request):
            # Rows of steps still in flight are not this answer's.
            written = min(
                request.num_computed_tokens - request.num_in_flight_tokens,
                request.num_tokens,
            )
            prompt = request.num_prompt_tokens
            if not saved_prompt and written >= prompt:
                self._save_prompt(request)
            if written > prompt:
                self.save(request, written)
            if self.drive is not None:
                self._save_to_drive(request)
        self._release_slot(request_id)

    def install(self) -> None:
        """Bind this manager's lookups, allocation and frees. Every other path, and
        every request this table has nothing for, runs as before."""
        manager, pool = self.manager, self.pool
        look_up = manager.get_computed_blocks
        count = manager.get_num_cached_tokens
        allocate = manager.allocate_slots
        free, pop = manager.free, manager.pop_blocks_for_free
        truncate = manager.truncate_computed_blocks
        free_blocks = pool.free_blocks

        def beats_whole_blocks(request, start):
            return start >= (request.num_prompt_tokens - 1) // self.unit * self.unit

        def get_computed_blocks(request, max_cache_hit_length=None):
            self._whole.pop(request.request_id, None)
            hit = (
                self.find(request, max_cache_hit_length)
                if self._may_look_up(request)
                else None
            )
            if hit is None:
                return look_up(request, max_cache_hit_length)
            blocks, start, floor, same = hit
            if blocks is None:
                # One read a request. What memory has is the answer until it is done.
                self._served.add(request.request_id)
                known = get_computed_blocks(request, max_cache_hit_length)
                if start - known[1] >= WORTH_A_READ:
                    self._read_back(request, same)
                return known
            if not beats_whole_blocks(request, start):
                whole = look_up(request, max_cache_hit_length)
                if whole[1] >= start:
                    return whole
            self._set_floor(request.request_id, floor)
            if same is not None and self._holds_every_row(request, start):
                self._whole[request.request_id] = (same, start)
            return manager.create_kv_cache_blocks(blocks), start, 0

        def get_num_cached_tokens(request):
            hit = self.find(request) if self._may_look_up(request) else None
            if hit is None:
                return count(request)
            if hit[0] is None:
                whole = count(request)
                return hit[1] if hit[1] - whole >= WORTH_A_READ else whole
            if beats_whole_blocks(request, hit[1]):
                return hit[1]
            return max(hit[1], count(request))

        def allocate_slots(request, *args, **kwargs):
            self.before_allocation(request)
            if kwargs.get("num_external_computed_tokens"):
                # Loaded pages took the local tail's place, decoder rows included.
                self._set_floor(request.request_id, None)
                self._whole.pop(request.request_id, None)
            return allocate(request, *args, **kwargs)

        def truncate_computed_blocks(blocks, num_computed_tokens):
            # A longer hit in another tier drops the tail. Only a saved end brings
            # blocks for the groups the plain lookup leaves empty.
            kept = tuple(
                [] if gid in self.decoder else group
                for gid, group in enumerate(blocks.blocks)
            )
            return truncate(manager.create_kv_cache_blocks(kept), num_computed_tokens)

        def before(call):
            def run(request):
                self.before_free(request)
                return call(request)

            return run

        def free_tails_last(ordered_blocks, evict_first=False):
            tails, others = [], []
            for block in ordered_blocks:
                is_tail = (
                    block.block_id in self._by_block
                    and not block.is_null
                    and (block.block_hash is None or evict_first)
                )
                (tails if is_tail else others).append(block)
            free_blocks(others, evict_first)
            if tails:
                pool.unpin_blocks(tails, self._on_reuse)

        manager.get_computed_blocks = get_computed_blocks
        manager.get_num_cached_tokens = get_num_cached_tokens
        manager.allocate_slots = allocate_slots
        manager.truncate_computed_blocks = truncate_computed_blocks
        manager.free = before(free)
        manager.pop_blocks_for_free = before(pop)
        pool.free_blocks = free_tails_last


def install_saved_ends(
    manager: Any,
    decoder_groups: tuple[Any, ...],
    eligible: Any,
    keep_rows: bool = False,
    connector: Any = None,
) -> SavedEnds | None:
    if not SavedEnds.supports(manager, decoder_groups):
        logger.info(
            "Cached prompts continue from their last whole block: a KV group keeps "
            "its pages in a way the saved ends do not follow."
        )
        return None
    ends = SavedEnds(manager, decoder_groups, eligible, keep_rows)
    ends.use_drive(connector)
    ends.install()
    return ends
