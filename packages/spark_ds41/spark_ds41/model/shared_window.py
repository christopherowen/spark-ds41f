# SPDX-License-Identifier: Apache-2.0
"""Window blocks that the layers of a prompt chunk take turns with.

Every group of window layers had its own block for every position of a chunk. A row of
a window cache is read by its own layer, while the chunk runs through that layer, and
later only by

- the next chunk, which reads the last rows before its first one;
- a request that continues from here. The prefix cache keeps one short tail per
  retention interval for it, and the rows before the prompt's end.

The other rows are dead as soon as their layer is done. Layers run one after the other,
and so do steps, so one set of blocks serves every group of window layers, and the next
chunk uses it again. A layer writes all rows of the chunk before it reads any.

Only a window group's own blocks stand in its block table as blocks. A shared one stands
there as a null block that has a block's number: the workers write and read its page, and
everything that frees, caches, copies or saves blocks passes it by as it passes by every
null block. The blocks themselves belong to the request, in ``SharedBlocks``, until the
last chunk of its prompt is done.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from math import ceil
from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import ManagerConfig

from spark_ds41.model.lent_blocks import LentBlocks

# How far below a prompt's or an answer's end a request may still continue from it
# (``saved_ends``).
END_SLACK = 4


@dataclass(frozen=True, slots=True)
class Chunk:
    """The rows one step computes for one request, and where its prompt may be
    continued from later."""

    request_id: str
    start: int
    end: int
    prompt: int
    is_last: bool
    retention_interval: int | None
    boundaries: tuple[int, ...]


@dataclass(slots=True)
class _Held:
    blocks: list[KVCacheBlock]
    until: int = 0
    is_last: bool = False


def resume_boundaries(coordinator: Any, request: Any) -> tuple[int, ...]:
    """The positions whose tails ``KVCacheCoordinator.cache_blocks`` keeps for a
    prompt, besides one for every retention interval."""
    prompt = request.num_prompt_tokens
    replay = max(
        (m.prefix_replay_tokens(m.manager_config) for m in coordinator.single_type_managers),
        default=0,
    )
    # The coordinator leaves one out where both have the same tail.
    boundaries = (max(prompt - max(replay, 1), 0), max(prompt - 1, 0), prompt)
    if request.shared_prefix_boundary:
        boundaries += (request.shared_prefix_boundary,)
    return boundaries


class SharedBlocks:
    """The shared blocks of one block pool's requests."""

    def __init__(self, pool: Any):
        self.pool = pool
        self.managers: list[SharedWindowManager] = []
        # The step being allocated. Without one every position gets its own blocks.
        self.chunk: Chunk | None = None
        self._held: dict[str, _Held] = {}

    @classmethod
    def of(cls, pool: Any) -> SharedBlocks:
        shared = getattr(pool, "_shared_window_blocks", None)
        if shared is None:
            shared = pool._shared_window_blocks = cls(pool)
        return shared

    @property
    def num_held(self) -> int:
        return sum(len(held.blocks) for held in self._held.values())

    def span(self, request_id: str, size: int) -> tuple[int, int, int, int] | None:
        """The block positions of this step that groups may share, ``low`` to ``high``,
        and those among them that stay out of it because the prompt's end needs them."""
        chunk = self.chunk
        if chunk is None or chunk.request_id != request_id:
            return None
        reach = max(m.num_retained_tokens for m in self.managers) + END_SLACK
        replay = max(m.prefix_replay_tokens(m.manager_config) for m in self.managers)
        low = cdiv(chunk.start, size)
        high = (chunk.end - reach) // size
        end_low = max(0, chunk.prompt - reach - replay) // size
        end_high = cdiv(chunk.prompt, size)
        if end_low < high <= end_high:
            high = end_low
        return (low, high, end_low, end_high) if high > low else None

    def missing(self, request_id: str, count: int) -> int:
        held = self._held.get(request_id)
        return max(0, count - (len(held.blocks) if held is not None else 0))

    def take(self, request_id: str, count: int) -> list[KVCacheBlock]:
        """``request_id``'s shared blocks, at least ``count`` of them. The chunk before
        this one may still be running in them: this one's layers run after it."""
        held = self._held.get(request_id)
        if held is None:
            held = self._held[request_id] = _Held([])
        if (short := count - len(held.blocks)) > 0:
            lent = LentBlocks.of(self.pool)
            with nullcontext() if lent is None else lent.first():
                held.blocks += self.pool.get_new_blocks(short)
        chunk = self.chunk
        assert chunk is not None
        held.until, held.is_last = chunk.end, chunk.is_last
        return held.blocks

    def release(self, request_id: str, processed_tokens: int) -> None:
        """Give the blocks back once the prompt's last chunk is done."""
        held = self._held.get(request_id)
        if held is not None and held.is_last and processed_tokens >= held.until:
            del self._held[request_id]
            self.pool.free_blocks(held.blocks)

    def pop(self, request_id: str) -> list[KVCacheBlock]:
        held = self._held.pop(request_id, None)
        return held.blocks if held is not None else []


class SharedWindowManager(SlidingWindowManager):
    """A window group that takes the blocks only one layer at a time needs from the
    request's shared ones."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Params(SlidingWindowManager.Params):
        layer_share: float = field(default=0.0, compare=False)
        """This layer's part of all window layers, and once merged this group's: the
        part of the shared blocks counted for it when the pool is sized. Groups that
        differ in nothing else are still looked up together."""
        resume_interval: int | None = None
        """The prefix cache's retention interval. None: every position is kept."""

    @classmethod
    def merge_manager_configs(
        cls, configs: Sequence[ManagerConfig]
    ) -> ManagerConfig | None:
        merged = super().merge_manager_configs(configs)
        if merged is None:
            return None
        return merged.replace_params(
            layer_share=sum(c.params.layer_share for c in configs)
        )

    @classmethod
    def _peak_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        in_flight_tokens: int,
        chunk_tokens: int,
        max_model_len: int,
    ) -> int:
        """The most blocks one request holds in this group: its own, and the group's
        part of the shared ones."""
        params = config.params
        assert isinstance(params, cls.Params)
        alone = super().max_admission_blocks(
            config, block_size, in_flight_tokens, max_model_len
        )
        reach = cls.sliding_window_reach(config) + END_SLACK
        # The window under the first row in flight, the end of each chunk in flight,
        # and the prompt's end.
        chunks = cdiv(in_flight_tokens, max(chunk_tokens, 1))
        own = (chunks + 1) * (cdiv(reach, block_size) + 1)
        own += cdiv(reach + cls.prefix_replay_tokens(config), block_size) + 1
        if cls.prefix_cacheable(config):
            if params.resume_interval is None:
                return alone
            tail = cdiv(params.sliding_window - 1, block_size)
            # A tail an interval, and one for each other position to continue from.
            tails = 3
            if params.resume_interval:
                tails += cdiv(in_flight_tokens, params.resume_interval) + 1
            own += tail * tails
        shared = cdiv(min(chunk_tokens, max_model_len), block_size)
        return min(alone, own + ceil(shared * params.layer_share - 1e-6))

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        return cls._peak_blocks(
            config, block_size, max_in_flight_tokens, max_in_flight_tokens, max_model_len
        )

    @classmethod
    def max_allocated_blocks_per_request(
        cls, config: ManagerConfig, block_size: int, dcp_sharded: bool, vllm_config: Any
    ) -> int:
        in_flight = vllm_config.max_in_flight_tokens
        chunk = getattr(
            getattr(vllm_config, "scheduler_config", None),
            "max_num_batched_tokens",
            None,
        )
        return cls._peak_blocks(
            config,
            block_size,
            in_flight,
            min(chunk or in_flight, in_flight),
            vllm_config.model_config.max_model_len,
        )

    @classmethod
    def max_capacity_blocks(
        cls, config: ManagerConfig, block_size: int, dcp_sharded: bool, vllm_config: Any
    ) -> tuple[float, float]:
        per_request, shared = super().max_capacity_blocks(
            config, block_size, dcp_sharded, vllm_config
        )
        peak = cls.max_allocated_blocks_per_request(
            config, block_size, dcp_sharded, vllm_config
        )
        return min(per_request, peak), min(shared, max(0.0, peak - per_request))

    def __init__(self, kv_cache_group: Any, **kwargs: Any) -> None:
        super().__init__(kv_cache_group, **kwargs)
        # Every block below this position is null already.
        self._first_live: dict[str, int] = {}
        self.shared = SharedBlocks.of(self.block_pool)
        self.shared.managers.append(self)

    def _own_mask(self, first: int, last: int) -> list[bool]:
        """Which of the positions the prefix cache keeps for later requests."""
        count = last - first
        if not self.enable_caching or not self.prefix_cacheable(self.manager_config):
            return [False] * count
        chunk = self.shared.chunk
        assert chunk is not None
        boundaries = chunk.boundaries
        if chunk.end > chunk.prompt:
            # Tokens after the prompt: a preempted answer that is computed again.
            boundaries += self._resolve_decode_frontier_boundaries(
                chunk.end, self.cache_hit_alignment_tokens
            )
        mask = self.reachable_block_mask(
            start_block=first,
            end_block=last,
            alignment_tokens=self.cache_hit_alignment_tokens,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            retention_interval=chunk.retention_interval,
            reachable_boundaries=boundaries,
            dcp_world_size=self.dcp_world_size,
        )
        return [True] * count if mask is None else mask

    def _shared_positions(self, request_id: str, first: int) -> tuple[list[int], int]:
        """The positions from ``first`` on that take shared blocks, and the first
        position of the chunk that may. A position's shared block is the same in every
        group: the one as far into the request's blocks as it is into the chunk."""
        span = self.shared.span(request_id, self.block_size)
        if span is None:
            return [], 0
        low, high, end_low, end_high = span
        first = max(first, low)
        if first >= high:
            return [], low
        mask = self._own_mask(first, high)
        return [
            i
            for i, own in enumerate(mask, first)
            if not own and not end_low <= i < end_high
        ], low

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        count = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        if apply_admission_cap or count > self.block_pool.num_gpu_blocks:
            return count
        positions, _ = self._shared_positions(
            request_id, len(self.req_to_blocks.get(request_id, ()))
        )
        count -= len(positions)
        if self is self.shared.managers[0]:
            span = self.shared.span(request_id, self.block_size)
            if span is not None:
                count += self.shared.missing(request_id, span[1] - span[0])
        return max(count, 0)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        positions, low = self._shared_positions(request_id, len(req_blocks))
        if not positions:
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
        # A hit that ends inside a block gets its copy first.
        new = super().allocate_new_blocks(
            request_id, len(req_blocks) * self.block_size, 0
        )
        first, last = len(req_blocks), cdiv(num_tokens, self.block_size)
        blocks = self.shared.take(request_id, positions[-1] + 1 - low)
        shared = {
            i: KVCacheBlock(blocks[i - low].block_id, is_null=True) for i in positions
        }
        own = self.block_pool.get_new_blocks(last - first - len(shared))
        if self._record_new_block_ids:
            self.new_block_ids.extend(b.block_id for b in own)
        rest = iter(own)
        added = [shared.get(i) or next(rest) for i in range(first, last)]
        req_blocks.extend(added)
        return new + added

    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        """The blocks of a group are no longer one run: walk every position once."""
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return
        null = self._null_block
        first = max(first_block, self._first_live.get(request_id, 0))
        last = min(last_block, len(blocks))
        if first >= last:
            return
        freed = []
        for i in range(last - 1, first - 1, -1):
            block = blocks[i]
            if block is not null:
                blocks[i] = null
                if not block.is_null:
                    freed.append(block)
        self._first_live[request_id] = last
        if freed:
            self.block_pool.free_blocks(freed)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )
        self.shared.release(request_id, processed_computed_tokens)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        first = self._first_live.pop(request_id, 0)
        blocks = self.req_to_blocks.get(request_id)
        if blocks:
            null = self._null_block
            for i in range(first, len(blocks)):
                if blocks[i].is_null:
                    blocks[i] = null
        return [*super().pop_blocks_for_free(request_id), *self.shared.pop(request_id)]


def install_shared_windows(scheduler: Any) -> None:
    """Tell the window groups which rows each step computes. Allocation itself, and
    every request without a prompt chunk of some length, runs as before."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(manager, "coordinator", None)
    windows = [
        m
        for m in getattr(coordinator, "single_type_managers", ())
        if isinstance(m, SharedWindowManager)
    ]
    if not windows or len({m.block_size for m in windows}) != 1:
        return
    shared = windows[0].shared
    if (config := getattr(scheduler, "vllm_config", None)) is not None:
        for m in windows:  # as the pool is sized, which knows how long a chunk is
            m.max_admission_blocks_per_request = m.max_allocated_blocks_per_request(
                m.manager_config, m.block_size, False, config
            )
    allocate = manager.allocate_slots

    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        start = (
            request.num_computed_tokens
            + kwargs.get("num_new_computed_tokens", 0)
            + kwargs.get("num_external_computed_tokens", 0)
        )
        end = min(start + num_new_tokens, request.num_tokens)
        shared.chunk = Chunk(
            request.request_id,
            start,
            end,
            request.num_prompt_tokens,
            end >= max(request.num_prompt_tokens, request.num_tokens - 1),
            coordinator.retention_interval,
            resume_boundaries(coordinator, request),
        )
        try:
            return allocate(request, num_new_tokens, *args, **kwargs)
        finally:
            shared.chunk = None

    manager.allocate_slots = allocate_slots


__all__ = [
    "END_SLACK",
    "Chunk",
    "SharedBlocks",
    "SharedWindowManager",
    "install_shared_windows",
    "resume_boundaries",
]
