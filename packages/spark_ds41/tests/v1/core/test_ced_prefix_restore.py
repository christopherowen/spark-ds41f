# SPDX-License-Identifier: Apache-2.0
"""Tests for native CED page sealing, eligibility, and miss fallback."""
from types import SimpleNamespace as NS

import pytest

from vllm.v1.request import RequestStatus

from spark_ds41.model.ced_cache import CEDWindowManager, install_prefix_restore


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
        block_hashes=[str(i).encode() for i in range(n // 128)],
        status=RequestStatus.FINISHED_LENGTH_CAPPED, num_preemptions=0,
        sampling_params=NS(prompt_logprobs=None),
        get_max_cache_hit_length=lambda cap: min(n - 1, n if cap is None else cap),
    )


def setup_pages(window=128, *, install=True, prefix_extend=False):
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
                 get_computed_blocks=lambda r, bound=None: (None, 0, 0))
    if install:
        vllm_cfg = NS(additional_config={"ced": {"prefix_extend": prefix_extend}})
        install_prefix_restore(
            NS(kv_cache_manager=manager, connector=None, vllm_config=vllm_cfg)
        )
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
    "partial", "diverge", "stream", "logprobs", "encoder", "no_read", "score", "lora", "resume", "embed", "short",
])
def test_miss(reason):
    groups, manager = setup_pages()
    q = request()
    if reason == "corrupt":
        q.status = RequestStatus.FINISHED_ERROR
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


@pytest.mark.parametrize("reason", ["disabled", "connector", "events", "rebuilt"])
def test_preserve_native_lookup(reason):
    groups, manager = setup_pages(install=False)
    if reason == "disabled":
        manager.enable_caching = False
    if reason == "events":
        manager.enable_kv_cache_events = True
    if reason == "rebuilt":
        manager.coordinator.single_type_managers.append(
            NS(manager_config=NS(params=NS(rebuilt_by_replay=True)))
        )
    native = manager.get_computed_blocks, manager.get_num_cached_tokens
    install_prefix_restore(
        NS(kv_cache_manager=manager, connector=object() if reason == "connector" else None)
    )
    assert native == (manager.get_computed_blocks, manager.get_num_cached_tokens)
    assert groups[0]._sealed is None


def test_allows_local_ced_prefix_restore_connector():
    groups, manager = setup_pages(install=False)
    vllm_cfg = NS(additional_config={"ced": {"prefix_extend": False}})
    connector = NS(allows_local_ced_prefix_restore=True)
    install_prefix_restore(
        NS(kv_cache_manager=manager, connector=connector, vllm_config=vllm_cfg)
    )
    assert groups[0]._sealed is not None
    q = request()
    for g in groups:
        g.cache_blocks_on_free(q)
    blocks, end, gap = manager.get_computed_blocks(q)
    assert end == 4096 and gap == 0 and blocks[2] == ["encoder"]

    # Prefix-extend is also supported on local-GPU hits with opt-in connectors
    # (e.g. SparkNVMeKVConnector); any GPU-evicted miss still falls through to
    # vLLM + NVMe recall with standard 128-token CED replay.
    groups2, manager2 = setup_pages(install=False)
    vllm_cfg_ext = NS(additional_config={"ced": {"prefix_extend": True}})
    install_prefix_restore(
        NS(kv_cache_manager=manager2, connector=connector, vllm_config=vllm_cfg_ext)
    )
    assert groups2[0]._sealed is not None
    assert groups2[0]._prefix_extend is True

    # Unknown connectors without explicit opt-in still back off.
    groups3, manager3 = setup_pages(install=False)
    install_prefix_restore(
        NS(kv_cache_manager=manager3, connector=object(), vllm_config=vllm_cfg_ext)
    )
    assert groups3[0]._sealed is None


def test_repeat_after_reset_and_eviction(monkeypatch):
    groups, manager = setup_pages()
    q = request()
    for group in groups:
        group.cache_blocks_on_free(q)
    assert manager.get_num_cached_tokens(q) == 4096
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    monkeypatch.setattr(SlidingWindowManager, "reset_prefix_cache", lambda self: None)
    for group in groups:
        group.reset_prefix_cache()
    assert manager.get_num_cached_tokens(q) == 0
    assert manager.get_computed_blocks(q) == (None, 0, 0)


def test_seal_whole_draft_lookback():
    groups, manager = setup_pages()
    groups[-1].num_retained_tokens = 129
    q = request()
    for group in groups:
        group.cache_blocks_on_free(q)
    blocks, end, _ = manager.get_computed_blocks(q)
    assert end == 4096
    assert blocks[1][-2:] == groups[1].req_to_blocks["donor"][30:32]
    groups[-1].req_to_blocks["donor"][30].block_hash = None
    assert manager.get_num_cached_tokens(q) == 0


def test_probe_hoists_resolve_block_hashes(monkeypatch):
    import spark_ds41.model.ced_cache as ced_cache_mod

    pool = Pool()
    groups = []
    for i in range(6):
        m = object.__new__(CEDWindowManager)
        m.scheduler_block_size, m.block_size = 256, 128
        m.num_retained_tokens = 127 + (i % 2)
        m.manager_config = NS(
            params=NS(sliding_window=128, extra_retained_tokens=i % 2, replay_tokens=128)
        )
        m.kv_cache_group_id = i
        m.block_pool = pool
        m.req_to_blocks = {
            "donor": [NS(is_null=False, block_id=100 * i + j, block_hash=None) for j in range(33)]
        }
        groups.append(m)
    coord = NS(
        single_type_managers=groups,
        prefix_replay_tokens=128,
        find_longest_cache_hit=lambda hashes, end, n: (
            [[] for _ in range(6)] + [["encoder"]],
            end,
            0,
        ),
    )
    manager = NS(
        coordinator=coord,
        enable_caching=True,
        enable_kv_cache_events=False,
        prefix_cache_lookup_enabled=lambda r: True,
        create_kv_cache_blocks=lambda t: t,
        get_num_cached_tokens=lambda r: 0,
        get_computed_blocks=lambda r, bound=None: (None, 0, 0),
    )
    install_prefix_restore(NS(kv_cache_manager=manager, connector=None))
    q = request()
    for g in groups:
        g.cache_blocks_on_free(q)

    calls = []
    orig_resolve = ced_cache_mod.resolve_block_hashes

    def counted_resolve(block_hashes, hash_block_size, block_size):
        calls.append((hash_block_size, block_size))
        return orig_resolve(block_hashes, hash_block_size, block_size)

    monkeypatch.setattr(ced_cache_mod, "resolve_block_hashes", counted_resolve)
    blocks, end, gap = manager.get_computed_blocks(q)
    assert end == 4096 and gap == 0 and blocks[6] == ["encoder"]
    assert calls == [(128, 128)]


def test_multiturn_post_decode_prefix_extension():
    groups, manager = setup_pages(window=2560, prefix_extend=True)

    # Simulate realistic encoder prefix lookup capped at what prior turns cached.
    cached_encoder_end = [0]
    manager.coordinator.find_longest_cache_hit = lambda hashes, max_end, n: (
        ([], [], ["encoder"]),
        min(max_end, cached_encoder_end[0]),
        0,
    )

    def make_turn_req(req_id: str, prompt_n: int, total_n: int):
        return NS(
            request_id=req_id,
            num_prompt_tokens=prompt_n,
            num_tokens=total_n,
            num_computed_tokens=total_n,
            block_hashes=[str(i).encode() for i in range(total_n // 128)],
            status=RequestStatus.FINISHED_STOPPED,
            num_preemptions=0,
            sampling_params=NS(prompt_logprobs=None),
            get_max_cache_hit_length=lambda cap: min(
                prompt_n - 1, prompt_n if cap is None else cap
            ),
        )

    # Turn 1: prompt 2000, decoded to 2310 (eff_floor = max(0, 2000 - 2560) = 0).
    # Earlier prompt-end blocks (0..16) were already nulled as the SWA window slid;
    # only the post-decode tail at 2304 (block 17) remains retained.
    t1 = make_turn_req("turn1", prompt_n=2000, total_n=2310)
    for i, g in enumerate(groups):
        g.req_to_blocks["turn1"] = [
            NS(is_null=(j < 17), block_id=200 + 50 * i + j, block_hash=None)
            for j in range(19)
        ]
        g.cache_blocks_on_free(t1)
    cached_encoder_end[0] = 2304

    # Turn 2 arrives with prompt 2600 (Turn 1 prompt+decode + tool output).
    t2 = make_turn_req("turn2", prompt_n=2600, total_n=2600)
    t2.num_computed_tokens = 0
    assert manager.get_num_cached_tokens(t2) == 2304
    blocks2, hit2, gap2 = manager.get_computed_blocks(t2)
    assert hit2 == 2304 and gap2 == 0 and blocks2[2] == ["encoder"]
    for i, g in enumerate(groups):
        assert blocks2[i][-1] is g.req_to_blocks["turn1"][17]
        assert g._restored_floor["turn2"] == 0

    # Turn 2 finishes prefill and decodes to 2900 -> seals at 2816 (block 21),
    # propagating Turn 1's eff_floor = 0 rather than max(0, 2600 - 2560) = 40.
    t2.num_tokens = 2900
    t2.num_computed_tokens = 2900
    t2.block_hashes = [str(i).encode() for i in range(2900 // 128)]
    for i, g in enumerate(groups):
        g.req_to_blocks["turn2"] = [
            NS(is_null=(j < 21), block_id=400 + 50 * i + j, block_hash=None)
            for j in range(23)
        ]
        g.cache_blocks_on_free(t2)
        assert "turn2" not in g._restored_floor
        assert g._sealed[g.req_to_blocks["turn2"][21].block_id][1] == 0
    cached_encoder_end[0] = 2816

    # Turn 3 arrives with prompt 3200 -> restores 2816 with eff_floor = 0.
    t3 = make_turn_req("turn3", prompt_n=3200, total_n=3200)
    t3.num_computed_tokens = 0
    blocks3, hit3, gap3 = manager.get_computed_blocks(t3)
    assert hit3 == 2816 and gap3 == 0
    for i, g in enumerate(groups):
        assert blocks3[i][-1] is g.req_to_blocks["turn2"][21]
        assert g._restored_floor["turn3"] == 0

    # Safety: a donor with higher floor (prompt 3000 -> floor 440, sealed at 2816)
    # cannot be reused by a shorter request requiring deeper causal history (prompt 2900 -> floor 340).
    groups_hi, manager_hi = setup_pages(window=2560, prefix_extend=True)
    manager_hi.coordinator.find_longest_cache_hit = lambda hashes, max_end, n: (
        ([], [], ["encoder"]),
        min(max_end, 2816),
        0,
    )
    donor_hi = make_turn_req("donor_hi", prompt_n=3000, total_n=3000)
    for i, g in enumerate(groups_hi):
        g.req_to_blocks["donor_hi"] = [
            NS(is_null=False, block_id=700 + 50 * i + j, block_hash=None)
            for j in range(25)
        ]
        g.cache_blocks_on_free(donor_hi)
    shorter = make_turn_req("shorter", prompt_n=2900, total_n=2900)
    shorter.num_computed_tokens = 0
    assert manager_hi.get_num_cached_tokens(shorter) == 0


@pytest.mark.parametrize("window,prompt_n", [(128, 4150), (2560, 4300)])
def test_cache_blocks_seals_prompt_before_sliding_window_skips_tail(window, prompt_n):
    """Sealing during cache_blocks preserves end_prompt even after long decode
    retires the prompt's blocks via remove_skipped_blocks."""
    groups, manager = setup_pages(window=window, prefix_extend=True)
    donor = request(prompt_n)
    donor.status = RequestStatus.RUNNING
    donor.num_computed_tokens = 0
    for i, g in enumerate(groups):
        g.req_to_blocks["donor"] = [
            NS(is_null=False, block_id=900 + 50 * i + j, block_hash=None)
            for j in range(36)
        ]
        # allocate_slots calls cache_blocks(donor, prompt_n) while num_computed_tokens is 0.
        g.cache_blocks(donor, prompt_n, None, replay_boundaries=())
    sealed_block_31 = [g.req_to_blocks["donor"][31] for g in groups]

    # Simulate decode advancing to 4600 and remove_skipped_blocks replacing 0..34 with null_block.
    donor.num_tokens = 4600
    donor.num_computed_tokens = 4600
    donor.block_hashes = [str(i).encode() for i in range(4600 // 128)]
    donor.status = RequestStatus.FINISHED_STOPPED
    for g in groups:
        for idx in range(35):
            g.req_to_blocks["donor"][idx] = NS(is_null=True, block_id=-1, block_hash=None)
        g.cache_blocks_on_free(donor)

    repeat = request(prompt_n)
    repeat.request_id = "repeat"
    repeat.num_computed_tokens = 0
    assert manager.get_num_cached_tokens(repeat) == 4096
    blocks, hit, gap = manager.get_computed_blocks(repeat)
    assert hit == 4096 and gap == 0 and blocks[2] == ["encoder"]
    for i in (0, 1):
        assert blocks[i][-1] is sealed_block_31[i]
