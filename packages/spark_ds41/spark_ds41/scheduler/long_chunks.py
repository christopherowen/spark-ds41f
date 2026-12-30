# SPDX-License-Identifier: Apache-2.0
"""Consecutive long chunks for a prompt alone in the engine.

When the entire long chunk fits, each layer reads experts once for all its
rows. A cached start ends the next non-final chunk on the row grid. Only
one long chunk can hold the KV blocks at a time. When the full width is
unavailable the final chunk can still take a shorter remainder.

A chunk with more tokens than a usual one always pauses between layers. A request that arrives
meanwhile runs in the pauses, if it may pass the long prompt at all, so it waits for a few
layers and not for the rest of the chunk. From then on the chunk pauses after every layer.

A chunk keeps the KV blocks of its whole length until its output is back, in every layer with a
window. The cache has room for two usual chunks, or for the longest one. So the last chunk may
have to wait until the one before it is back, and while it runs other prompts get what the free
blocks can take.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spark_ds41.cluster_features import LONG_CHUNK_GRID, ChunkSizes, get_chunk_sizes

if TYPE_CHECKING:
    from vllm.v1.request import Request

# KV blocks left over for the decodes when the next chunk is chosen.
_SPARE_BLOCKS = 256


class LongChunks:
    """When a prompt gets a longer chunk, and what others may do beside it."""

    def __init__(self, sizes: ChunkSizes) -> None:
        self.sizes = sizes
        self.longest = 0  # the most tokens a chunk may have in this step, or 0
        self.running: Request | None = None  # whose long chunk runs, or is paused
        self.beside = 0  # tokens of another prompt's chunk while a long one runs, at most
        # The prompt with this many tokens done gets no chunk now.
        self._waits_at = -1

    def begin_step(self, scheduler: Any) -> int:
        """Choose what chunks this step may have; returns its token budget."""
        self.longest = 0
        self._waits_at = -1
        request = self.running
        if request is not None:
            paused = self._is_paused(scheduler, request)
            if paused or self._is_in_flight(scheduler, request):
                if not paused:
                    self._waits_at = request.num_computed_tokens
                self.beside = self._room(scheduler, self.sizes.usual)
                return self.sizes.usual_rows
            self.running = None
        if len(scheduler.requests) == 1:
            (request,) = scheduler.requests.values()
            if self._may_run_long(request):
                self.longest = self._room(scheduler, self.sizes.long)
                left = request.num_tokens - request.num_computed_tokens
                if (
                    request.num_in_flight_tokens > 0
                    and self.longest < min(left, self.sizes.long)
                    and self.sizes.leaves_a_rest(request.num_computed_tokens, left)
                ):  # the blocks of the chunk before it are free once that is back
                    self._waits_at = request.num_computed_tokens
                return self.sizes.most_rows
        return self.sizes.usual_rows

    def _is_paused(self, scheduler: Any, request: Request) -> bool:
        paused = scheduler._paused_prefill
        return (
            paused is not None
            and paused.req_id == request.request_id
            and self.is_long(paused.chunk_tokens)
        )

    def _is_in_flight(self, scheduler: Any, request: Request) -> bool:
        """Whether all layers of the long chunk are scheduled and its output is not back."""
        return (
            scheduler.requests.get(request.request_id) is request
            and request.num_in_flight_tokens > self.sizes.usual
        )

    @staticmethod
    def _may_run_long(request: Request) -> bool:
        params = request.sampling_params
        return (
            not request.has_encoder_inputs
            and params is not None
            and params.prompt_logprobs is None
        )

    @staticmethod
    def blocks_for(manager: Any, tokens: int) -> int:
        """The KV blocks that a chunk of ``tokens`` tokens takes, at most."""
        from spark_ds41.model.shared_window import SharedWindowManager
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

        count = 0
        for group in manager.coordinator.single_type_managers:
            if isinstance(group, SharedWindowManager):  # these take turns with one set of blocks
                count += group.max_admission_blocks(
                    group.manager_config, group.block_size, tokens, manager.max_model_len
                )
            elif isinstance(group, CircularBufferManager):
                # The compressor reuses a single ring block for the request's
                # lifetime. Its block size is the ring depth, not a page stride.
                count += 1
            else:
                count += -(-tokens // group.block_size) + 1
        return count

    def _room(self, scheduler: Any, most: int) -> int:
        """The longest chunk of up to ``most`` tokens that the free KV blocks can take."""
        manager = scheduler.kv_cache_manager
        free = manager.block_pool.get_num_free_blocks() - _SPARE_BLOCKS
        for tokens in range(most, 0, -LONG_CHUNK_GRID):
            if self.blocks_for(manager, tokens) <= free:
                return tokens
        return 0

    @property
    def threshold(self) -> int:
        """More than any chunk of this step, so that ``chunk`` sees what is left of the prompt."""
        return self.longest and max(self.longest, self.sizes.usual) + 1

    def chunk(self, computed: int, remaining: int, usual: int) -> int | None:
        """The next chunk of a prompt with ``computed`` tokens done, or None for a usual one of
        up to ``usual`` tokens. ``remaining`` counts up to ``threshold``.

        More than the step's budget means that the prompt gets no chunk in this step."""
        if computed == self._waits_at:
            return self.sizes.most_rows + 1
        if self.longest:
            if self.longest == self.sizes.long:
                return self.sizes.next_chunk(computed, remaining, alone=True)
            if remaining <= self.longest and self.sizes.leaves_a_rest(computed, remaining):
                return remaining
            return min(remaining, self.sizes.usual - computed % self.sizes.usual)
        if self.running is None:
            return None
        if self.beside == 0:
            return self.sizes.most_rows + 1
        limit = min(self.beside, usual)
        return min(remaining, limit - computed % LONG_CHUNK_GRID)

    def is_long(self, chunk_tokens: int) -> bool:
        return chunk_tokens > self.sizes.usual

    @classmethod
    def for_engine(cls, vllm_config: Any) -> LongChunks | None:
        sizes = get_chunk_sizes(vllm_config)
        return cls(sizes) if sizes.long else None


def install_in_flight_limit() -> None:
    """Let ``VllmConfig.max_in_flight_tokens`` count one long chunk, not one a batch.

    The KV cache's admission limit and its size check at the start go by it."""
    from vllm.config import VllmConfig

    counted = VllmConfig.max_in_flight_tokens
    if getattr(counted.fget, "_spark_long_chunks", False):
        return

    def max_in_flight_tokens(self: Any) -> int:
        sizes = get_chunk_sizes(self)
        if not sizes.long:
            return counted.fget(self)
        return max(self.max_concurrent_batches * sizes.usual_rows, sizes.most_rows)

    max_in_flight_tokens._spark_long_chunks = True  # type: ignore[attr-defined]
    VllmConfig.max_in_flight_tokens = property(max_in_flight_tokens)  # type: ignore[assignment]
