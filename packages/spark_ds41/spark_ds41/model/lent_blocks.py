# SPDX-License-Identifier: Apache-2.0
"""KV blocks that only a very long context needs, and whose memory the expert slots use until
then (``kv_memory.py``).

While they are lent, the pool ends before them. They come back

- before a request that alone needs more than half of the blocks that stay, so that it does
  not push the ends of other conversations out of the cache first;
- when an allocation fails without them.

They come first in the free queue then. They are lent again once no request has held one of them
for some steps. What was cached in them is gone from memory with that, but not from the drive.
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

logger = init_logger(__name__)

# Steps without a request that holds a lent block before the slots get their memory. Giving it
# back and forth costs about as much as the slots gain in a few dozen steps.
QUIET_STEPS = 64
CHECK_EVERY = 16


class LentBlocks:
    """The blocks of ``pool`` from number ``kept`` on."""

    def __init__(self, pool: Any, kept: int) -> None:
        self.pool = pool
        self.kept = kept
        self.total = pool.num_gpu_blocks
        self.in_use = True
        self._steps = self._quiet = 0
        self._lend()

    @classmethod
    def of(cls, pool: Any) -> LentBlocks | None:
        return getattr(pool, "_lent_blocks", None)

    def take(self) -> bool:
        """Put them into the pool. False if they are there."""
        if self.in_use:
            return False
        self.pool.num_gpu_blocks = self.total
        self.pool.free_block_queue.prepend_n(self.pool.blocks[self.kept :])
        self.in_use = True
        self._steps = self._quiet = 0
        return True

    def _lend(self) -> None:
        pool, ours = self.pool, self.pool.blocks[self.kept :]
        for block in ours:
            pool.free_block_queue.remove(block)
        # Whoever still reads one must stop, as when the pool hands it to another request.
        pool._notify_reuse(ours)
        for block in ours:
            pool._maybe_evict_cached_block(block)
        pool.num_gpu_blocks = self.kept
        self.in_use = False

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


def _need(managers: Any, scheduler: Any, tokens: int) -> int:
    """The most blocks a request of ``tokens`` tokens holds at once."""
    from spark_ds41.model.shared_window import SharedWindowManager

    chunk = scheduler.scheduler_config.max_num_batched_tokens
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
    lent = pool._lent_blocks = LentBlocks(pool, kept)
    lend(lent)
    managers = coordinator.single_type_managers
    allocate = manager.allocate_slots

    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        if (
            not lent.in_use
            and request.num_computed_tokens == 0
            and _need(managers, scheduler, request.num_tokens) > kept // 2
        ):
            lent.take()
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
        "%d of %d KV blocks are lent to the expert slots until a request needs them",
        lent.total - kept, lent.total,
    )
    return lent


__all__ = ["LentBlocks", "install_lent_blocks"]
