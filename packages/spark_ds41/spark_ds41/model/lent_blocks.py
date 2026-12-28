# SPDX-License-Identifier: Apache-2.0
"""KV blocks that only a very long context needs, and whose memory the expert slots use until
then (``kv_memory.py``).

While they are lent, the pool ends before them. They come back

- before a request that alone needs more than half of the blocks that stay, so that it does
  not push the ends of other conversations out of the cache first;
- when an allocation fails without them.

Such a long request takes them before any other block, and every other request takes them last,
so that they are free again soon after the long one. They are lent again once no request has
held one for some steps. What was cached in them is gone from memory with that, but not from
the drive.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

logger = init_logger(__name__)

# Steps without a request that holds a lent block before the slots get their memory. Giving it
# back and forth costs about as much as the slots gain in a few dozen steps.
QUIET_STEPS = 64
CHECK_EVERY = 16


class LentQueue(FreeKVCacheBlockQueue):
    """The pool's free blocks. Lent ones that hold nothing are not in line with the others but
    in ``spare``, and count as free only while the pool may use them."""

    def __init__(self, blocks: list[KVCacheBlock], spare: list[KVCacheBlock]) -> None:
        self.spare: list[KVCacheBlock] = []
        self.first_lent = spare[0].block_id
        self.open = False
        self.lent_first = False
        super().__init__(blocks)
        for block in spare:
            block.prev_free_block = block.next_free_block = None
        self.spare = spare[::-1]

    @property
    def num_free_blocks(self) -> int:
        return self._in_line + (len(self.spare) if self.open else 0)

    @num_free_blocks.setter
    def num_free_blocks(self, count: int) -> None:
        self._in_line = count - (len(self.spare) if self.open else 0)

    def popleft(self) -> KVCacheBlock:
        return self.popleft_n(1)[0]

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        out: list[KVCacheBlock] = []
        if self.open:
            count = len(self.spare) if self.lent_first else n - self._in_line
            out = [self.spare.pop() for _ in range(min(n, max(0, count)))]
        return out + super().popleft_n(n - len(out))

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        """Blocks to reuse first, most of which hold nothing."""
        in_line = []
        for block in blocks:
            spare = block.block_id >= self.first_lent and block.block_hash is None
            (self.spare if spare else in_line).append(block)
        super().prepend_n(in_line)


class LentBlocks:
    """The blocks of ``pool`` from number ``kept`` on. A request of at least ``long_from``
    tokens takes them before it takes others."""

    def __init__(self, pool: Any, kept: int, long_from: int) -> None:
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
        self.pool = pool
        self.kept = kept
        self.total = pool.num_gpu_blocks
        self.long_from = long_from
        self.queue = pool.free_block_queue = LentQueue(
            pool.blocks[1:kept], pool.blocks[kept:]
        )
        pool.num_gpu_blocks = kept
        self._steps = self._quiet = 0

    @classmethod
    def of(cls, pool: Any) -> LentBlocks | None:
        return getattr(pool, "_lent_blocks", None)

    @property
    def in_use(self) -> bool:
        return self.queue.open

    def take(self) -> None:
        """Put them into the pool."""
        if not self.in_use:
            self.queue.open = True
            self.pool.num_gpu_blocks = self.total
            self._steps = self._quiet = 0

    def _lend(self) -> None:
        pool = self.pool
        cached = [
            block
            for block in pool.blocks[self.kept :]
            if block.prev_free_block is not None
        ]
        for block in cached:
            self.queue.remove(block)
        # Whoever still reads one must stop, as when the pool hands it to another request.
        pool._notify_reuse(cached)
        for block in cached:
            pool._maybe_evict_cached_block(block)
        self.queue.spare += cached
        assert len(self.queue.spare) == self.total - self.kept
        self.queue.open = False
        pool.num_gpu_blocks = self.kept

    @contextmanager
    def serving(self, request: Any) -> Iterator[None]:
        """Blocks that are handed out inside are for ``request``."""
        if request.num_tokens < self.long_from:
            yield
            return
        if request.num_computed_tokens == 0:
            self.take()
        self.queue.lent_first = True
        try:
            yield
        finally:
            self.queue.lent_first = False

    def step(self) -> bool:
        """After a step's allocations: whether the workers need the memory for this step."""
        if not self.in_use:
            return False
        self._steps += 1
        if self._steps % CHECK_EVERY == 0:
            if any(block.ref_cnt for block in self.pool.blocks[self.kept :]):
                self._quiet = 0
            else:
                self._quiet += CHECK_EVERY
                if self._quiet >= QUIET_STEPS:
                    self._lend()
        # This step may still read one that a request of the step before let go.
        return True


def _need(managers: Any, chunk: int, tokens: int) -> int:
    """The most blocks a request of ``tokens`` tokens holds at once."""
    from spark_ds41.model.shared_window import SharedWindowManager

    count = 0
    for manager in managers:
        if isinstance(manager, SharedWindowManager):
            count += manager._peak_blocks(
                manager.manager_config, manager.block_size, min(2 * chunk, tokens),
                min(chunk, tokens), tokens,
            )
        elif isinstance(manager, FullAttentionManager):
            count += cdiv(tokens, manager.block_size)
        else:
            count += 1  # a ring
    return count


def install_lent_blocks(scheduler: Any, kept_bytes: int) -> LentBlocks | None:
    """Lend the blocks past the first ``kept_bytes`` of the KV cache."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    connector = getattr(scheduler, "connector", None)
    lend = getattr(connector, "lend_blocks", None)
    nbytes = getattr(scheduler.cache_config, "kv_cache_memory_bytes", None)
    if kept_bytes <= 0 or lend is None or not nbytes:
        return None
    coordinator, pool = manager.coordinator, manager.block_pool
    kept = kept_bytes * pool.num_gpu_blocks // nbytes
    if not 1 < kept < pool.num_gpu_blocks:
        return None
    chunk = scheduler.scheduler_config.max_num_batched_tokens
    managers, unit = coordinator.single_type_managers, 256
    long_from = unit
    while _need(managers, chunk, long_from) <= kept // 2:
        long_from += unit
    lent = pool._lent_blocks = LentBlocks(pool, kept, long_from)
    lend(lent)
    allocate = manager.allocate_slots

    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        with lent.serving(request):
            blocks = allocate(request, num_new_tokens, *args, **kwargs)
        if blocks is not None or lent.in_use:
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
        lent.take()
        return allocate(request, num_new_tokens, *args, **kwargs)

    manager.allocate_slots = allocate_slots
    logger.info(
        "%d of %d KV blocks are lent to the expert slots until a request needs them: one of "
        "%d tokens, or several shorter ones",
        lent.total - kept, lent.total, long_from,
    )
    return lent


__all__ = ["LentBlocks", "install_lent_blocks"]
