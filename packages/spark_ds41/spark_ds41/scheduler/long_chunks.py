# SPDX-License-Identifier: Apache-2.0
"""Long prompt chunks, for a prompt that is alone in the engine.

A layer's experts are read, and its weights passed over, once a chunk. On one Spark, which
reads most experts from its drive, a chunk of twice the usual length saves a pass and a set of
reads in every layer. Its memory is taken from the expert slots only while it runs
(``GlobalExpertSlotPool.prepare_memory``).

Such a chunk always pauses between layers. A request that arrives meanwhile runs in the pauses,
if it may pass the long prompt at all, so it waits for a few layers and not for the rest of a
chunk.

A chunk keeps the KV blocks of its whole length until its output is back, in every layer with a
window. The cache has room for two usual chunks, or for one long one. So nothing else of the
prompt is scheduled while a long chunk runs, and other prompts get what the free blocks can take.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spark_ds41.cluster_features import LONG_CHUNK_GRID, ChunkSizes, get_chunk_sizes

if TYPE_CHECKING:
    from vllm.v1.request import Request

# Steps that other requests get in each pause of a long chunk: about what they get beside
# chunks of 8,192 tokens in the same time.
PAUSE_STEPS = 4
# KV blocks left over for the decodes when the next chunk is chosen.
_SPARE_BLOCKS = 256


class LongChunks:
    """When the next chunk is a long one, and what the other requests may do beside it."""

    def __init__(self, sizes: ChunkSizes) -> None:
        self.sizes = sizes
        self.next_chunk = 0  # tokens of the next chunk if it is a long one, or 0
        self.running: Request | None = None  # whose long chunk runs, or is paused
        self.beside = 0  # tokens of another prompt's chunk while a long one runs, at most
        # The prompt with this many tokens done gets no chunk now.
        self._waits_at = -1

    def begin_step(self, scheduler: Any) -> int:
        """Choose this step's kind of chunk; returns the step's token budget."""
        self.next_chunk = 0
        self._waits_at = -1
        request = self.running
        if request is not None:
            paused = self._is_paused(scheduler, request)
            if paused or self._is_in_flight(scheduler, request):
                self.beside = self._room(scheduler) // LONG_CHUNK_GRID * LONG_CHUNK_GRID
                if not paused:  # the scheduler itself passes over a paused one
                    self._waits_at = request.num_computed_tokens
                return self.sizes.usual_rows
            self.running = None
        if len(scheduler.requests) == 1:
            (request,) = scheduler.requests.values()
            if self._may_run_long(request):
                if self._room(scheduler) >= self.sizes.long:
                    self.next_chunk = self.sizes.long
                    return self.sizes.most_rows
                if request.num_in_flight_tokens > 0:  # its blocks are free after that chunk
                    self._waits_at = request.num_computed_tokens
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

    def _may_run_long(self, request: Request) -> bool:
        params = request.sampling_params
        return (
            request.num_tokens - request.num_computed_tokens > self.sizes.usual
            and not request.has_encoder_inputs
            and params is not None
            and params.prompt_logprobs is None
        )

    @staticmethod
    def _room(scheduler: Any) -> int:
        """The tokens that the free KV blocks can take."""
        manager = scheduler.kv_cache_manager
        blocks = manager.block_pool.get_num_free_blocks() - _SPARE_BLOCKS
        per_block = sum(1 / m.block_size for m in manager.coordinator.single_type_managers)
        return max(0, int(blocks / per_block))

    def chunk(self, computed: int, remaining: int, usual: int) -> int | None:
        """The next chunk of a prompt with ``computed`` tokens done, or None for a usual one of
        up to ``usual`` tokens.

        More than the step's budget means that the prompt gets no chunk in this step."""
        if self.next_chunk:
            return min(remaining, self.next_chunk - computed % LONG_CHUNK_GRID)
        if computed == self._waits_at:
            return self.sizes.most_rows + 1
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
