# SPDX-License-Identifier: Apache-2.0
"""Keep the CED prompt replay budget separate from physical SWA retention."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.v1.core.kv_cache_utils import resolve_block_hashes
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import ManagerConfig
from vllm.v1.request import RequestStatus

from spark_ds41.direct_io import loop_endpoint


class CEDWindowManager(SlidingWindowManager):
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Params(SlidingWindowManager.Params):
        replay_tokens: int

    @classmethod
    def prefix_replay_tokens(cls, config: ManagerConfig) -> int:
        params = config.params
        assert isinstance(params, cls.Params)
        if not params.bounded_replay:
            return 0
        return max(params.sliding_window, params.replay_tokens)

    # A bounded group is normally absent from native prefix lookup. A local
    # scheduler can reuse it only when every required group covers the same
    # boundary. One tag per physical slot, no references to live requests.
    _sealed: dict[int, tuple[bytes, int]] | None = None

    def reset_prefix_cache(self) -> None:
        super().reset_prefix_cache()
        if self._sealed is not None:
            self._sealed.clear()

    def _range(self, end: int) -> tuple[int, int]:
        first = max(0, end - self.num_retained_tokens) // self.block_size
        return first, end // self.block_size

    def cache_blocks_on_free(self, request) -> None:
        if self._sealed is None or request.status not in (
            RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED
        ):
            return
        length = request.num_prompt_tokens
        end = (length - 1) // self.scheduler_block_size * self.scheduler_block_size
        if (
            end <= max(0, length - self.manager_config.params.replay_tokens)
            or end % self.block_size
            or request.num_computed_tokens < end
            or end > len(request.block_hashes) * self.block_pool.hash_block_size
            or not _eligible(request)
        ):
            return
        blocks = self.req_to_blocks.get(request.request_id, ())
        first, stop = self._range(end)
        if stop > len(blocks):
            return
        tail = blocks[first:stop]
        if not tail or any(b.is_null or b.block_hash is not None for b in tail):
            return
        self.block_pool.cache_full_blocks(
            request, blocks, first, stop, self.block_size, self.kv_cache_group_id
        )
        for block in tail:
            if block.block_hash is not None:
                self._sealed[block.block_id] = (block.block_hash, length)

    def restore_tail(self, request, end: int):
        if not self._sealed or end % self.block_size:
            return None
        first, stop = self._range(end)
        hashes = resolve_block_hashes(
            request.block_hashes, self.block_pool.hash_block_size, self.block_size
        )
        if stop > len(hashes):
            return None
        tail = []
        for i in range(first, stop):
            found = self.block_pool.get_cached_block(hashes[i], [self.kv_cache_group_id])
            if not found:
                return None
            block = found[0]
            key, length = self._sealed.get(block.block_id, (None, 0))
            # An equal digest after eviction is not the same allocation. Even
            # identical prefix tokens can have different reconstruction floors
            # if one prompt is longer. Reject either change.
            if (
                key is None or block.block_hash is not key
                or request.num_prompt_tokens != length
            ):
                return None
            tail.append(block)
        return [self.block_pool.null_block] * first + tail


def _eligible(request) -> bool:
    params = request.sampling_params
    return (
        params is not None
        and params.prompt_logprobs is None
        and getattr(params, "prompt_logprob_token_ids", None) is None
        and not request.num_preemptions
        and not getattr(request, "resumable", False)
        and getattr(request, "streaming_queue", None) is None
        and getattr(request, "prompt_embeds", None) is None
        and getattr(request, "lora_request", None) is None
        and not getattr(request, "mm_features", None)
        and not loop_endpoint.is_marked(params)
    )


def install_prefix_restore(scheduler) -> None:
    """Extend just this scheduler's two local lookups. Leave allocation,
    eviction, external KV, event reporting and miss handling with vLLM.
    """
    manager = getattr(scheduler, "kv_cache_manager", None)
    if (
        manager is None or scheduler.connector is not None
        or not manager.enable_caching or manager.enable_kv_cache_events
    ):
        return
    coord = manager.coordinator
    groups = tuple(m for m in coord.single_type_managers if isinstance(m, CEDWindowManager))
    if (
        not groups or not coord.prefix_replay_tokens or groups[0]._sealed is not None
        or any(
            getattr(m.manager_config.params, "rebuilt_by_replay", False)
            for m in coord.single_type_managers
        )
    ):
        return
    for group in groups:
        group._sealed = {}
    normal = manager.get_computed_blocks
    normal_count = manager.get_num_cached_tokens
    alignment = groups[0].scheduler_block_size

    def probe(request, bound=None):
        if (
            not groups[0]._sealed or not manager.prefix_cache_lookup_enabled(request)
            or request.num_tokens != request.num_prompt_tokens or not _eligible(request)
        ):
            return None
        length = request.num_prompt_tokens
        end = (length - 1) // alignment * alignment
        if (
            end <= max(0, length - coord.prefix_replay_tokens)
            or end > request.get_max_cache_hit_length(bound)
        ):
            return None
        # Probe one group before walking the encoder. On an ordinary miss the
        # encoder is still looked up just once, by the original implementation.
        first = groups[0].restore_tail(request, end)
        if not first:
            return None
        blocks, hit, gap = coord.find_longest_cache_hit(request.block_hashes, end, length)
        if hit != end:
            return None
        combined = list(blocks)
        for group in groups:
            tail = first if group is groups[0] else group.restore_tail(request, end)
            if not tail:
                return None
            combined[group.kv_cache_group_id] = tail
        return manager.create_kv_cache_blocks(tuple(combined)), end, (end + gap if gap else 0)

    def lookup(request, max_cache_hit_length=None):
        return probe(request, max_cache_hit_length) or normal(request, max_cache_hit_length)

    def count(request):
        result = probe(request)
        return result[1] if result is not None else normal_count(request)

    # vLLM constructs this manager internally. Bind only the two matching
    # local prefix probes, without changing other schedulers or decode steps.
    manager.get_computed_blocks = lookup
    manager.get_num_cached_tokens = count
