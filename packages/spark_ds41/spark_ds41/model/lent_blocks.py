# SPDX-License-Identifier: Apache-2.0
"""KV blocks that only a very long context needs, and whose memory the expert slots use until
then (``kv_memory.py``).

They come in parts, and the pool ends before the first part that is lent. When an allocation
fails, the pool gets the next part. Blocks that only the prefix cache still holds are used again
before that: what was in them is on the drive.

Of the blocks in use, those of a prompt chunk (``shared_window.py``) come from the parts
before any other. They are free again after the prompt, while its text stays. A part is lent
again once no request has held a block of it for some steps. What was cached in it is gone
from memory with that.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

logger = init_logger(__name__)

# Steps without a request that holds a block of the last part before the slots get its memory.
QUIET_STEPS = 16
CHECK_EVERY = 4


class LentQueue(FreeKVCacheBlockQueue):
    """The pool's free blocks. Those of the parts are not in line with the others while they
    hold nothing, but in ``spare``. They count as free only while the pool has their part."""

    def __init__(self, blocks: list[KVCacheBlock], ends: list[int]) -> None:
        self.ends = ends
        self.spare: list[list[KVCacheBlock]] = []
        self.parts = 0  # that the pool has
        self.parts_first = False
        super().__init__(blocks[1 : ends[0]])
        for block in blocks[ends[0] :]:
            block.prev_free_block = block.next_free_block = None
        self.spare = [blocks[a:b][::-1] for a, b in zip(ends, ends[1:])]

    @property
    def num_spare(self) -> int:
        return sum(map(len, self.spare[: self.parts]))

    @property
    def num_free_blocks(self) -> int:
        return self._in_line + self.num_spare

    @num_free_blocks.setter
    def num_free_blocks(self, count: int) -> None:
        self._in_line = count - self.num_spare

    def popleft(self) -> KVCacheBlock:
        return self.popleft_n(1)[0]

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        out: list[KVCacheBlock] = []
        if self.parts:
            count = n if self.parts_first else n - self._in_line
            for spare in self.spare[: self.parts]:
                while spare and len(out) < count:
                    out.append(spare.pop())
        return out + super().popleft_n(n - len(out))

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        """Blocks to reuse first, most of which hold nothing."""
        in_line = []
        for block in blocks:
            part = bisect_right(self.ends, block.block_id)
            if part and block.block_hash is None:
                self.spare[part - 1].append(block)
            else:
                in_line.append(block)
        super().prepend_n(in_line)


class LentBlocks:
    """The blocks of ``pool`` from number ``ends[0]`` on. Part n ends before ``ends[n]``."""

    def __init__(self, pool: Any, ends: list[int]) -> None:
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1 == ends[-1] - 1
        self.pool = pool
        self.ends = ends
        self.queue = pool.free_block_queue = LentQueue(pool.blocks, ends)
        pool.num_gpu_blocks = ends[0]
        self._steps = self._quiet = 0

    @classmethod
    def of(cls, pool: Any) -> LentBlocks | None:
        return getattr(pool, "_lent_blocks", None)

    @property
    def parts(self) -> int:
        """How many parts the pool has now."""
        return self.queue.parts

    def _set_parts(self, parts: int) -> None:
        self.queue.parts = parts
        self.pool.num_gpu_blocks = self.ends[parts]
        self._quiet = 0

    def take(self) -> bool:
        """Put the next part into the pool, if there is one."""
        if self.parts == len(self.ends) - 1:
            return False
        self._set_parts(self.parts + 1)
        return True

    def _lend(self) -> None:
        """Take the last part out of the pool."""
        pool, part = self.pool, self.parts - 1
        cached = [
            block
            for block in pool.blocks[self.ends[part] : self.ends[part + 1]]
            if block.prev_free_block is not None
        ]
        for block in cached:
            self.queue.remove(block)
        # Whoever still reads one must stop, as when the pool hands it to another request.
        pool._notify_reuse(cached)
        for block in cached:
            pool._maybe_evict_cached_block(block)
        self.queue.spare[part] += cached
        assert len(self.queue.spare[part]) == self.ends[part + 1] - self.ends[part]
        self._set_parts(part)

    @contextmanager
    def first(self) -> Iterator[None]:
        """Blocks that are handed out inside come from the parts before the others."""
        self.queue.parts_first = True
        try:
            yield
        finally:
            self.queue.parts_first = False

    def step(self) -> int:
        """After a step's allocations: how many parts must have memory for it."""
        parts = self.parts  # it may still read a block that a request of the step before let go
        self._steps += 1
        if parts and self._steps % CHECK_EVERY == 0:
            last = self.pool.blocks[self.ends[parts - 1] : self.ends[parts]]
            if any(block.ref_cnt for block in last):
                self._quiet = 0
            else:
                self._quiet += CHECK_EVERY
                if self._quiet >= QUIET_STEPS:
                    self._lend()
                    self._quiet = QUIET_STEPS  # the next one may have been quiet as long
        return parts


def install_lent_blocks(scheduler: Any, ends: list[int]) -> LentBlocks | None:
    """Lend the blocks of the KV cache past its first ``ends[0]`` bytes, in parts that end at
    the other ``ends``."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    lend = getattr(getattr(scheduler, "connector", None), "lend_blocks", None)
    if len(ends) == 1 or lend is None:
        return None
    coordinator, pool = manager.coordinator, manager.block_pool
    lent = pool._lent_blocks = LentBlocks(
        pool, [end * pool.num_gpu_blocks // ends[-1] for end in ends]
    )
    lend(lent)
    allocate = manager.allocate_slots

    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        blocks = allocate(request, num_new_tokens, *args, **kwargs)
        if blocks is not None:
            return blocks
        hit = kwargs.get("num_new_computed_tokens", 0)
        cached = kwargs.get("new_computed_blocks")
        if (
            hit
            and cached is not None
            and coordinator.has_unmaterialized_hit(
                cached.blocks, request.num_computed_tokens + hit
            )
        ):
            return None  # it waits for the step that writes them, not for blocks
        while blocks is None and lent.take():
            blocks = allocate(request, num_new_tokens, *args, **kwargs)
        return blocks

    manager.allocate_slots = allocate_slots
    logger.info(
        "%d of %d KV blocks are lent to the expert slots until requests need them, in %d parts",
        lent.ends[-1] - lent.ends[0], lent.ends[-1], len(ends) - 1,
    )
    return lent


__all__ = ["LentBlocks", "install_lent_blocks"]
