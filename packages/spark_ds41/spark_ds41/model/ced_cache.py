# SPDX-License-Identifier: Apache-2.0
"""Keep the CED prompt replay budget separate from physical SWA retention."""

from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import resolve_block_hashes

from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import ManagerConfig


logger = init_logger(__name__)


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

    def reset_prefix_cache(self):
        super().reset_prefix_cache()
        self._ced_valid = {}

    def _range(self, end):
        params = self.manager_config.params
        rows = params.sliding_window - 1 + params.extra_retained_tokens
        return max(0, end - rows) // self.block_size, end // self.block_size

    def cache_blocks_on_free(self, request):
        # Only seal a completed, aligned tail. Never publish speculative slots.
        if not getattr(self, "_ced_installed", False):
            return
        if request.status.name not in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"):
            return
        if not _eligible(request):
            return
        p = request.num_prompt_tokens
        end = (p - 1) // self.scheduler_block_size * self.scheduler_block_size
        if not end or end <= p - self.manager_config.params.replay_tokens:
            return
        if request.num_computed_tokens < end or end > len(request.block_hashes) * self.block_pool.hash_block_size:
            return
        blocks = self.req_to_blocks.get(request.request_id, ())
        first, stop = self._range(end)
        if stop > len(blocks) or end % self.block_size:
            return
        tail = blocks[first:stop]
        if not tail or any(b.is_null or b.block_hash is not None for b in tail):
            return
        self.block_pool.cache_full_blocks(
            request, blocks, first, stop, self.block_size, self.kv_cache_group_id
        )
        # A truncated tail is valid for this prompt and extensions. An earlier
        # ending can require rows preceding the donor's reconstruction floor.
        # Key on physical slot and hash object identity to detect recycling.
        for b in tail:
            if b.block_hash is not None:
                self._ced_valid[b.block_id] = (b.block_hash, p)
        if not self._ced_announced:
            self._ced_announced = True
            logger.info("CED retained group=%d block=%d end=%d prompt=%d",
                        self.kv_cache_group_id, self.block_size, end, p)

    def restore_tail(self, request, end):
        if end % self.block_size:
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
            b = found[0]
            key, minimum = self._ced_valid.get(b.block_id, (None, 0))
            if key is None or b.block_hash is not key or request.num_prompt_tokens < minimum:
                return None
            tail.append(b)
        return [self.block_pool.null_block] * first + tail


def _eligible(request):
    from spark_ds41.direct_io import loop_endpoint

    params = request.sampling_params
    return (
        params is not None and params.prompt_logprobs is None
        and not request.num_preemptions
        and getattr(request, "streaming_queue", None) is None
        and not getattr(request, "mm_features", None)
        and not loop_endpoint.is_marked(params)
    )


def install_prefix_restore(scheduler):
    """Keep normal encoder lookup on misses and validate every required page on hits."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    if (manager is None or scheduler.connector is not None
            or not manager.enable_caching or manager.enable_kv_cache_events):
        return
    coord = manager.coordinator
    groups = tuple(m for m in coord.single_type_managers if isinstance(m, CEDWindowManager))
    if not groups or not coord.prefix_replay_tokens:
        return
    for m in groups:
        m._ced_installed = True
        m._ced_valid = {}
        m._ced_announced = False
    normal = manager.get_computed_blocks
    normal_count = manager.get_num_cached_tokens
    announced = False

    def probe(request, bound=None):
        nonlocal announced
        if (not manager.prefix_cache_lookup_enabled(request)
                or request.num_tokens != request.num_prompt_tokens
                or not _eligible(request) or not groups[0]._ced_valid):
            return None
        p = request.num_prompt_tokens
        limit = request.get_max_cache_hit_length(bound)
        alignment = groups[0].scheduler_block_size
        end = limit // alignment * alignment
        floor = max(0, p - coord.prefix_replay_tokens)
        if end <= floor:
            return None
        # Probe one group before attempting a second lookup of the encoder.
        first = groups[0].restore_tail(request, end)
        if not first:
            return None
        blocks, hit, gap = coord.find_longest_cache_hit(request.block_hashes, end, p)
        if hit != end:
            return None
        combined = list(blocks)
        for group in groups:
            tail = first if group is groups[0] else group.restore_tail(request, end)
            if not tail:
                return None
            combined[group.kv_cache_group_id] = tail
        if not announced:
            logger.info("CED restored all %d groups at %d, suffix=%d", len(groups), end, p-end)
            announced = True
        return manager.create_kv_cache_blocks(tuple(combined)), end, (end + gap if gap else 0)

    def lookup(request, max_cache_hit_length=None):
        return probe(request, max_cache_hit_length) or normal(request, max_cache_hit_length)

    def count(request):
        result = probe(request)
        return result[1] if result is not None else normal_count(request)

    manager.get_computed_blocks = lookup
    manager.get_num_cached_tokens = count
    logger.info("CED prefix restore enabled for %d window groups", len(groups))
