# SPDX-License-Identifier: Apache-2.0
"""Keep the CED prompt replay budget separate from physical SWA retention."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.v1.core.kv_cache_utils import resolve_block_hashes
from vllm.v1.kv_cache_interface import ManagerConfig
from vllm.v1.request import RequestStatus

from spark_ds41.model.saved_ends import install_saved_ends
from spark_ds41.model.shared_window import SharedWindowManager


class CEDWindowManager(SharedWindowManager):
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Params(SharedWindowManager.Params):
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
    _restored_floor: dict[str, int] | None = None

    def reset_prefix_cache(self) -> None:
        super().reset_prefix_cache()
        if self._sealed is not None:
            self._sealed.clear()
        if self._restored_floor is not None:
            self._restored_floor.clear()

    def pop_blocks_for_free(self, request_id: str):
        if self._restored_floor is not None:
            self._restored_floor.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def _range(self, end: int) -> tuple[int, int]:
        first = max(0, end - self.num_retained_tokens) // self.block_size
        return first, end // self.block_size

    def _seal_boundaries(
        self, request, num_tokens: int, *, eff_floor: int, materialized: bool = False
    ) -> None:
        length = request.num_prompt_tokens
        hashed_tokens = len(request.block_hashes) * self.block_pool.hash_block_size
        blocks = self.req_to_blocks.get(request.request_id, ())

        def _seal_at(end: int) -> None:
            if (
                end <= eff_floor
                or end % self.block_size
                or num_tokens < end
                or end > hashed_tokens
            ):
                return
            first, stop = self._range(end)
            if stop > len(blocks):
                return
            tail = blocks[first:stop]
            if not tail or any(b.is_null or b.block_hash is not None for b in tail):
                return
            self.block_pool.cache_full_blocks(
                request,
                blocks,
                first,
                stop,
                self.block_size,
                self.kv_cache_group_id,
                materialized=materialized,
            )
            for block in tail:
                if block.block_hash is not None:
                    self._sealed[block.block_id] = (block.block_hash, eff_floor)

        end_prompt = (
            (length - 1) // self.scheduler_block_size * self.scheduler_block_size
        )
        end_decoded = (
            min(num_tokens, hashed_tokens)
            // self.scheduler_block_size
            * self.scheduler_block_size
        )
        for boundary in dict.fromkeys((end_decoded, end_prompt)):
            _seal_at(boundary)

    def cache_blocks(self, request, num_tokens: int, *args, **kwargs) -> None:
        del args, kwargs
        if self._sealed is None or not _eligible(request):
            return
        inherited = (
            self._restored_floor.get(request.request_id)
            if self._restored_floor is not None
            else None
        )
        eff_floor = (
            inherited
            if inherited is not None
            else max(0, request.num_prompt_tokens - self.manager_config.params.replay_tokens)
        )
        self._seal_boundaries(request, num_tokens, eff_floor=eff_floor)

    def cache_blocks_on_free(self, request) -> None:
        inherited = (
            self._restored_floor.pop(request.request_id, None)
            if self._restored_floor is not None
            else None
        )
        if self._sealed is None or request.status not in (
            RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED
        ):
            return
        if not _eligible(request):
            return
        eff_floor = (
            inherited
            if inherited is not None
            else max(0, request.num_prompt_tokens - self.manager_config.params.replay_tokens)
        )
        self._seal_boundaries(
            request,
            request.num_computed_tokens,
            eff_floor=eff_floor,
            materialized=True,
        )

    def restore_tail(
        self,
        request,
        end: int,
        *,
        hashes=None,
    ):
        if not self._sealed or end % self.block_size:
            return None
        first, stop = self._range(end)
        if hashes is None:
            hashes = resolve_block_hashes(
                request.block_hashes, self.block_pool.hash_block_size, self.block_size
            )
        if stop > len(hashes):
            return None
        req_floor = max(
            0, request.num_prompt_tokens - self.manager_config.params.replay_tokens
        )
        expected_floor: int | None = None
        tail = []
        for i in range(first, stop):
            found = self.block_pool.get_cached_block(hashes[i], [self.kv_cache_group_id])
            if not found:
                return None
            block = found[0]
            key, donor_floor = self._sealed.get(block.block_id, (None, -1))
            # An equal digest after eviction is not the same allocation. Even
            # identical prefix tokens can have different reconstruction floors
            # if one prompt is longer. Take only a donor with equal or earlier
            # causal history.
            if key is None or block.block_hash is not key:
                return None
            if donor_floor > req_floor:
                return None
            if expected_floor is None:
                expected_floor = donor_floor
            elif donor_floor != expected_floor:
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
    )


def _model_pass_can_be_skipped(scheduler) -> bool:
    """Whether nothing but the sampler and this package's drafter reads a prompt's rows
    from the model pass that ends it."""
    config = getattr(scheduler, "vllm_config", None)
    speculative = getattr(config, "speculative_config", None)
    return (
        config is not None
        and not getattr(config.model_config, "enable_return_routed_experts", False)
        and (speculative is None or speculative.method in ("dspark", "dflash"))
    )


def tell_decoder_rows(scheduler, output) -> None:
    """Tell the workers from where on the cached decoder rows of a new request were
    computed, if it continues from such rows. Its own rows then see the same window
    wherever in the cached rows it starts."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    if manager is None:
        return
    for group in manager.coordinator.single_type_managers:
        floors = getattr(group, "_restored_floor", None)
        if floors is not None:
            for new in output.scheduled_new_reqs:
                new.decoder_rows_from = floors.get(new.req_id)
            return


def install_prefix_restore(scheduler) -> None:
    """Extend just this scheduler's two local lookups. Leave allocation,
    eviction, external KV, event reporting and miss handling with vLLM.
    """
    manager = getattr(scheduler, "kv_cache_manager", None)
    if (
        manager is None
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
    connector = getattr(scheduler, "connector", None)
    if connector is not None and not getattr(
        connector, "allows_local_ced_prefix_restore", False
    ):
        return
    for group in groups:
        group._sealed = {}
        group._restored_floor = {}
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
        floor = max(0, length - coord.prefix_replay_tokens)
        cap = request.get_max_cache_hit_length(bound)
        resolved_hashes: dict[tuple[int, int], object] = {}

        def hashes_for(group: CEDWindowManager):
            hkey = (group.block_pool.hash_block_size, group.block_size)
            cached = resolved_hashes.get(hkey)
            if cached is None:
                cached = resolved_hashes[hkey] = resolve_block_hashes(
                    request.block_hashes, hkey[0], hkey[1]
                )
            return cached

        def restore_at(target_end: int, encoder_hit=None):
            first = groups[0].restore_tail(
                request,
                target_end,
                hashes=hashes_for(groups[0]),
            )
            if not first:
                return None
            donor_floor = groups[0]._sealed[first[-1].block_id][1]
            # Saved ends recognize a continued turn from its tail. A whole
            # block alone proves only that the prefix matches. Taking an
            # earlier replay here can undo the new question's own start.
            if (
                saved_ends is not None
                and donor_floor != floor
                and not saved_ends.continues(request, donor_floor, target_end)
            ):
                return None
            if encoder_hit is None:
                blocks, hit, gap = coord.find_longest_cache_hit(
                    request.block_hashes, target_end, length
                )
                if hit != target_end:
                    return None
            else:
                blocks, hit, gap = encoder_hit
            combined = list(blocks)
            for group in groups:
                tail = (
                    first
                    if group is groups[0]
                    else group.restore_tail(
                        request,
                        target_end,
                        hashes=hashes_for(group),
                    )
                )
                if not tail or group._sealed[tail[-1].block_id][1] != donor_floor:
                    return None
                combined[group.kv_cache_group_id] = tail
            return (
                manager.create_kv_cache_blocks(tuple(combined)),
                target_end,
                (target_end + gap if gap else 0),
                donor_floor,
            )

        end = (length - 1) // alignment * alignment
        if floor < end <= cap:
            # Probe one group before walking the encoder. On an ordinary miss the
            # encoder is still looked up just once, by the original implementation.
            exact = restore_at(end)
            if exact is not None:
                return exact

        max_hit = min(length - 1, cap) // alignment * alignment
        if max_hit <= floor:
            return None
        blocks, hit, gap = coord.find_longest_cache_hit(
            request.block_hashes, max_hit, length
        )
        hit_aligned = hit // alignment * alignment
        for candidate in range(hit_aligned, floor, -alignment):
            if candidate == end and floor < end <= cap:
                continue
            enc = (blocks, hit, gap) if candidate == hit else None
            restored = restore_at(candidate, encoder_hit=enc)
            if restored is not None:
                return restored
        return None

    def lookup(request, max_cache_hit_length=None):
        res = probe(request, max_cache_hit_length)
        if res is not None:
            kv_blocks, hit, replay_gap, donor_floor = res
            for group in groups:
                if group._restored_floor is not None:
                    group._restored_floor[request.request_id] = donor_floor
            return kv_blocks, hit, replay_gap
        for group in groups:
            if group._restored_floor is not None:
                group._restored_floor.pop(request.request_id, None)
        return normal(request, max_cache_hit_length)

    def count(request):
        result = probe(request)
        return result[1] if result is not None else normal_count(request)

    # vLLM constructs this manager internally. Bind only the two matching
    # local prefix probes, without changing other schedulers or decode steps.
    manager.get_computed_blocks = lookup
    manager.get_num_cached_tokens = count
    # Past the last whole block, a hit goes on to where the cached sequence ended.
    saved_ends = install_saved_ends(
        manager,
        groups,
        _eligible,
        keep_rows=_model_pass_can_be_skipped(scheduler),
        connector=connector,
    )
    scheduler._saved_ends = saved_ends
