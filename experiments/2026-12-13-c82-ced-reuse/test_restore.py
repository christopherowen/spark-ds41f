"""Tests for native CED page sealing, eligibility, and miss fallback."""
from types import SimpleNamespace as NS

import pytest

from spark_ds41.model.ced_cache import CEDWindowManager, install_prefix_restore
from spark_ds41.direct_io import loop_endpoint


class Pool:
    hash_block_size = 128
    null_block = object()

    def __init__(self):
        self.items = {}

    def cache_full_blocks(self, request, blocks, first, stop, size, group):
        assert size == self.hash_block_size
        for index in range(first, stop):
            b = blocks[index]
            assert not b.is_null and b.block_hash is None
            self.items[request.block_hashes[index], group] = b
            b.block_hash = object()

    def get_cached_block(self, digest, groups):
        b = self.items.get((digest, groups[0]))
        return [b] if b else None


def request(n=4101):
    return NS(
        request_id="donor", num_prompt_tokens=n, num_tokens=n, num_computed_tokens=n,
        block_hashes=[str(i).encode() for i in range(n//128)],
        status=NS(name="FINISHED_LENGTH_CAPPED"), num_preemptions=0,
        sampling_params=NS(prompt_logprobs=None),
        get_max_cache_hit_length=lambda cap: min(n - 1, n if cap is None else cap),
    )


def setup_pages(window=128):
    pool = Pool()
    groups = []
    for i in (0, 1):
        m = object.__new__(CEDWindowManager)
        m.scheduler_block_size, m.block_size = 256, 128
        m.num_retained_tokens = 127 + i
        m.manager_config = NS(params=NS(sliding_window=128, extra_retained_tokens=i, replay_tokens=window))
        m.kv_cache_group_id = i
        m.block_pool = pool
        m.req_to_blocks = {"donor": [NS(is_null=False, block_id=j, block_hash=None) for j in range(33)]}
        groups.append(m)
    coord = NS(single_type_managers=groups, prefix_replay_tokens=window,
               find_longest_cache_hit=lambda hashes, end, n: (([], [], ["encoder"]), end, 0))
    manager = NS(coordinator=coord, enable_caching=True, enable_kv_cache_events=False,
                 prefix_cache_lookup_enabled=lambda r: True,
                 create_kv_cache_blocks=lambda t: t,
                 get_num_cached_tokens=lambda r: 0,
                 get_computed_blocks=lambda r,bound=None: (None, 0, 0))
    install_prefix_restore(NS(kv_cache_manager=manager, connector=None))
    return groups, manager


@pytest.mark.parametrize("window", [128, 2560])
def test_restore(window):
    groups, manager = setup_pages(window)
    q = request()
    for g in groups:
        g.cache_blocks_on_free(q)
    blocks, end, gap = manager.get_computed_blocks(q)
    assert end == 4096 and gap == 0 and blocks[2] == ["encoder"]
    for i, g in enumerate(groups):
        assert blocks[i][-1] is g.req_to_blocks[q.request_id][31]
        assert all(b is g.block_pool.null_block for b in blocks[i][:-1])
    assert manager.get_num_cached_tokens(request(4150)) == 0
    assert manager.get_num_cached_tokens(request(4100)) == 0
    assert manager.get_computed_blocks(q, 2000)[1] == 0


@pytest.mark.parametrize("reason", [
    "lost", "incomplete", "corrupt", "preempted", "recycled", "unhashed",
    "partial", "diverge", "stream", "logprobs", "loop", "encoder", "no_read", "score", "lora", "resume", "embed", "short",
])
def test_miss(reason):
    groups, manager = setup_pages()
    q = request()
    if reason == "corrupt":
        q.status.name = "FINISHED_ERROR"
    if reason == "incomplete":
        q.num_computed_tokens = 4095
    if reason == "unhashed":
        q.block_hashes.pop()
    if reason == "partial":
        groups[-1].req_to_blocks["donor"][31].is_null = True
    for g in groups:
        g.cache_blocks_on_free(q)
    q = request()
    if reason == "lost":
        groups[-1]._sealed.clear()
    if reason == "preempted":
        q.num_preemptions += 1
    if reason == "recycled":
        groups[-1].req_to_blocks["donor"][31].block_hash = object()
    if reason == "diverge":
        q.block_hashes[31] = b"other"
    if reason == "stream":
        q.streaming_queue = []
    if reason == "logprobs":
        q.sampling_params.prompt_logprobs = 1
    if reason == "loop":
        q.sampling_params.extra_args = {loop_endpoint.EXTRA_ARGS_KEY: True}
    if reason == "score":
        q.sampling_params.prompt_logprob_token_ids = [7]
    if reason == "lora":
        q.lora_request = object()
    if reason == "resume":
        q.resumable = True
    if reason == "embed":
        q.prompt_embeds = object()
    if reason == "short":
        q = request(4096)
    if reason == "encoder":
        manager.coordinator.find_longest_cache_hit = lambda *a: (([], [], []), 1024, 0)
    if reason == "no_read":
        manager.prefix_cache_lookup_enabled = lambda r: False
    assert manager.get_num_cached_tokens(q) == 0
    assert manager.get_computed_blocks(q) == (None, 0, 0)
