# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache seams for DeepSeek-V4.1, CED bounded replay, compressor rings, SWA capacity, null-block reservation, written-slot zeroing, and weightless block hashes."""

from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.v1.core.kv_cache_planning as kv_cache_planning
import vllm.v1.core.kv_cache_utils as kv_cache_utils
from spark_ds41.direct_io import weightless
from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    full_layer,
    get_kv_cache_configs,
    new_kv_cache_group,
    new_kv_cache_spec,
    new_mla_spec,
    sliding_window_layer,
)
from vllm import envs
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_bytes_per_block,
    _pool_bytes_per_block,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_block_hash_extra_keys,
    get_kv_cache_capacity,
    get_max_concurrency_for_kv_cache_config,
    init_none_hash,
)


def generate_scheduler_kv_cache_config(
    kv_cache_configs: list[KVCacheConfig],
) -> KVCacheConfig:
    """Build the scheduler's unified KVCacheConfig from per-worker configs (v0.36+)."""
    first = kv_cache_configs[0]
    merged_groups: list[KVCacheGroup] = []
    seen_specs: dict[int, set[str]] = {}
    for cfg in kv_cache_configs:
        for idx, group in enumerate(cfg.kv_cache_groups):
            if idx >= len(merged_groups):
                merged_groups.append(copy.deepcopy(group))
                seen_specs[idx] = set(group.layer_names)
            else:
                extra = [n for n in group.layer_names if n not in seen_specs[idx]]
                if extra:
                    seen_specs[idx].update(extra)
                    merged_specs = dict(merged_groups[idx].kv_cache_specs)
                    for n in extra:
                        merged_specs[n] = group.kv_cache_specs[n]
                    merged_groups[idx] = KVCacheGroup.from_layers(merged_specs)
    sched = KVCacheConfig(
        num_blocks=min(cfg.num_blocks for cfg in kv_cache_configs),
        kv_cache_tensors=[],
        kv_cache_groups=merged_groups,
        prefix_cache_retention_interval=first.prefix_cache_retention_interval,
    )
    sched.kv_cache_layout = first.kv_cache_layout
    sched.kv_tp_replicas = first.kv_tp_replicas
    sched.global_kv_cache_groups = first.global_kv_cache_groups or tuple(merged_groups)
    sched.pipeline_stages = first.pipeline_stages
    sched.needs_kv_cache_zeroing = any(
        cfg.needs_kv_cache_zeroing
        or cfg.has_mamba_layers
        or (
            cfg.has_mixed_precision_kv_cache
            and not cfg.attention_uses_only_written_slots
        )
        for cfg in kv_cache_configs
    )
    return sched
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache


@pytest.fixture(autouse=True)
def _initialize_hashes():
    init_none_hash(sha256)


def _mla(head_size: int, block_size: int = 64) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=head_size, dtype=torch.uint8
    )


def _uniform_group(specs: dict[str, AttentionSpec]) -> KVCacheGroup:
    return KVCacheGroup.from_layers(
        {name: full_layer(spec) for name, spec in specs.items()}
    )


def _mock_vllm_config(layout: str | None):
    config = MagicMock()
    config.cache_config = CacheConfig()
    config.cache_config.num_gpu_blocks_override = None
    config.cache_config.kv_cache_layout = layout
    config.attention_config.hisparse_config = None
    return config


def _bind(config: KVCacheConfig, layout: str):
    return allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout[layout], None)


# ============================================================================
# Contiguous KV packing & V4.1 mixed-page / ring layout seams
# ============================================================================


@pytest.mark.parametrize("draft_head_size", [128, 192])
def test_layout_resolution_handles_target_and_draft_page_sizes(
    monkeypatch, draft_head_size
):
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", None)
    config = _mock_vllm_config(None)
    config.kv_transfer_config = None
    target = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=192,
        head_size_v=128,
        dtype=torch.bfloat16,
    )
    draft = replace(target, head_size=draft_head_size, dcp_sharded=False)
    layout = resolve_kv_cache_layout(
        config, [["LBHNC", "BLHNC"]], [full_layer(target), full_layer(draft)]
    )
    expected = KVCacheLayout.BLHNC if draft_head_size != 192 else KVCacheLayout.LBHNC
    assert layout == expected
    config.cache_config.kv_cache_layout = layout.name
    groups = [
        new_kv_cache_group(["target"], target),
        new_kv_cache_group(["draft"], draft),
    ]
    cache = get_kv_cache_config_from_groups(config, groups, num_blocks=8)
    views = _bind(cache, layout.name)
    views["target"][0].fill_(1)
    views["draft"][1].fill_(2)
    assert (views["target"][0] == 1).all()
    assert (views["draft"][1] == 2).all()


def test_layout_resolution_keeps_block_compact_layout_for_one_mixed_group(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", None)
    config = _mock_vllm_config(None)
    config.kv_transfer_config = None
    specs = {"mla.0": _mla(512), "mla.1": _mla(512), "idx.0": _mla(128)}
    layout = resolve_kv_cache_layout(
        config, [["LBNHC"]], [full_layer(s) for s in specs.values()]
    )
    assert layout == KVCacheLayout.LBNHC
    config.cache_config.kv_cache_layout = layout.name
    cache = get_kv_cache_config_from_groups(
        config, [_uniform_group(specs)], num_blocks=8
    )
    views = _bind(cache, layout.name)
    views["mla.0"][0].fill_(1)
    views["idx.0"][0].fill_(2)
    assert (views["mla.0"][0] == 1).all()
    assert (views["idx.0"][0] == 2).all()


def test_v41_mixed_cache_pages_preserve_request_partial_states(monkeypatch):
    from spark_ds41.model.compressor import CompressorBackend, CompressorStateCache
    from spark_ds41.model.sparse_mla import DeepseekV41Backend

    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", None)
    vllm_config = _mock_vllm_config(None)
    vllm_config.kv_transfer_config = None
    vllm_config.compilation_config.static_forward_context = {}
    vllm_config.speculative_config = None
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.max_num_batched_tokens = 1024
    vllm_config.max_in_flight_tokens = 1024
    vllm_config.model_config.max_model_len = 32768
    vllm_config.parallel_config.decode_context_parallel_size = 1
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    partial = CompressorStateCache(vllm_config, "partial.0")
    partial_cfg = partial.get_kv_cache_config(vllm_config)
    specs: dict[str, KVCacheLayerConfig] = {
        "swa": SlidingWindowManager.layer_config(
            MLAAttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=512,
                state_content_bytes=528,
                dtype=torch.uint8,
                alignment=None,
            ),
            sliding_window=128,
        ),
        "index": full_layer(
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=68,
                state_content_bytes=68,
                dtype=torch.uint8,
                alignment=None,
            )
        ),
        "main2": full_layer(
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=512,
                state_content_bytes=288,
                dtype=torch.uint8,
                tokens_per_state=2,
                alignment=None,
            )
        ),
        "main1": full_layer(
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=512,
                state_content_bytes=288,
                dtype=torch.uint8,
                alignment=None,
            )
        ),
        "partial.0": partial_cfg,
        "partial.1": partial_cfg,
    }
    supported = get_supported_kv_cache_layouts(
        [DeepseekV41Backend, CompressorBackend]
    )
    layout = resolve_kv_cache_layout(
        vllm_config, [[item.name for item in supported]], list(specs.values())
    )
    vllm_config.cache_config.kv_cache_layout = layout.name
    groups = get_kv_cache_groups(vllm_config, specs)
    config = get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=16)
    views = _bind(config, layout.name)
    blocks = {
        name: group_id + 1
        for group_id, group in enumerate(groups)
        for name in group.layer_names
    }
    for view in views.values():
        assert view.data_ptr() % 16 == 0
        assert view.stride(0) * view.element_size() % 16 == 0
    partial.bind_kv_cache(views["partial.0"])
    partial_block = blocks["partial.0"]
    partial.kv_cache[partial_block].fill_(4)
    views["partial.1"][blocks["partial.1"]].fill_(5)
    partial.kv_cache[partial_block, 1024:2048].fill_(7)
    views["swa"][blocks["swa"]].fill_(17)
    views["index"][blocks["index"]].fill_(23)
    views["main2"][blocks["main2"]].fill_(31)
    assert (partial.kv_cache[partial_block, :1024] == 4).all()
    assert (partial.kv_cache[partial_block, 1024:2048] == 7).all()
    assert (partial.kv_cache[partial_block, 2048:] == 4).all()
    assert (views["partial.1"][blocks["partial.1"]] == 5).all()
    assert (views["swa"][blocks["swa"]] == 17).all()
    assert (views["index"][blocks["index"]] == 23).all()


@pytest.mark.parametrize("swa_size", [None, 32, 64, 128])
def test_v41_full_context_packs_shared_global_cache_without_page_inflation(swa_size):
    from spark_ds41.model.attention import DeepseekV4Attention, _Cache
    from spark_ds41.model.compressor import CompressorStateCache

    config = _mock_vllm_config("BLHNC")
    config.cache_config.block_size = 256
    object.__setattr__(config.cache_config, "swa_block_size", swa_size)
    config.kv_transfer_config = None
    config.compilation_config.static_forward_context = {}
    config.speculative_config = None
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.scheduler_config.max_num_batched_tokens = 4096
    config.max_in_flight_tokens = 8192
    config.max_concurrent_batches = 2
    config.num_lookahead_tokens = 0
    config.model_config.max_model_len = 1048576
    config.model_config.hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        compress_ratios=[2 if i < 20 else 1 for i in range(40)],
    )
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = 1

    specs: dict[str, KVCacheLayerConfig] = {}
    global_names: list[str] = []
    for layer in range(43):
        prefix = f"model.layers.{layer}.self_attn"
        swa = _Cache(
            config, prefix + ".swa_cache", kind="swa", window=128, draft=layer >= 40
        )
        specs[swa.prefix] = swa.get_kv_cache_config(config)
        assert specs[swa.prefix].spec.block_size == (
            128 if swa_size is None else swa_size
        )
        if layer not in (2, 8, 14, 20):
            continue
        ratio = 1 if layer == 20 else 2
        attn_spec = DeepseekV4Attention.get_kv_cache_spec(
            SimpleNamespace(is_kv_source=True, compress_ratio=ratio), config
        )
        assert attn_spec is not None
        specs[prefix] = FullAttentionManager.layer_config(attn_spec)
        index = _Cache(config, prefix + ".indexer.k_cache", kind="index", ratio=ratio)
        specs[index.prefix] = index.get_kv_cache_config(config)
        global_names.extend((prefix, index.prefix))
        if ratio == 2:
            state = CompressorStateCache(config, prefix + ".compressor.state_cache")
            specs[state.prefix] = state.get_kv_cache_config(config)

    groups = get_kv_cache_groups(config, specs)
    block_bytes = _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC)
    required = sum(
        block_bytes * group.max_allocated_blocks_per_request(config)
        for group in groups
    )
    assert required < 2 * 1024**3
    global_groups = [
        group for group in groups if set(group.layer_names).intersection(global_names)
    ]
    charged_global_bytes = sum(
        block_bytes * ((1048576 + group.block_size - 1) // group.block_size)
        for group in global_groups
    )
    assert charged_global_bytes == 890 * 1024**2

    allocation = get_kv_cache_config_from_groups(config, groups, num_blocks=16)
    views = _bind(allocation, "BLHNC")
    for value, name in enumerate(global_names, 1):
        views[name][1].fill_(value)
    for value, name in enumerate(global_names, 1):
        assert (views[name][1] == value).all()


# ============================================================================
# CircularBufferManager privacy & VLLM_KV_CACHE_POISON seams
# ============================================================================


def test_circular_state_stays_private_until_request_release():
    spec = CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=1026,
            state_content_bytes=4104,
            dtype=torch.float32,
        )
    )
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=32)
    manager = CircularBufferManager(
        new_kv_cache_group(["ring"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=32,
    )
    first = manager.allocate_new_blocks("a", 1, 1)[0]
    second = manager.allocate_new_blocks("b", 1, 1)[0]
    assert first.block_id != second.block_id
    manager.remove_skipped_blocks("a", 10000)
    assert manager.allocate_new_blocks("a", 10001, 10001) == []
    assert manager.req_to_blocks["a"] == [first]
    assert first.ref_cnt == 1
    manager.free("a")
    assert first.ref_cnt == 0
    assert second.ref_cnt == 1
    replacement = manager.allocate_new_blocks("c", 20000, 20000)
    assert replacement == [first]


@pytest.mark.parametrize("poison", [False, True])
def test_kv_cache_poison_records_the_circular_buffer_block(monkeypatch, poison):
    """A ring's block is never zeroed; under ``VLLM_KV_CACHE_POISON`` its new
    block goes to the worker's fill with the other groups' blocks."""
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_POISON", poison)
    spec = CircularBufferManager.layer_config(
        AttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
    )
    block_pool = BlockPool(num_gpu_blocks=10, enable_caching=True, hash_block_size=4)
    manager = CircularBufferManager(
        new_kv_cache_group(["ring"], spec),
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        needs_kv_cache_zeroing=True,
        max_admission_blocks_per_request=1,
    )
    blocks = manager.allocate_new_blocks(
        "r", num_tokens=128, num_tokens_main_model=128
    )
    assert manager.records_new_block_ids == poison
    assert manager.take_new_block_ids() == ([blocks[0].block_id] if poison else [])
    assert manager.allocate_new_blocks("r", 256, 256) == []
    assert manager.take_new_block_ids() == []


# ============================================================================
# CED bounded replay & private decoder SWA prefix-caching seams
# ============================================================================


def _make_ced_kv_cache_config(
    *,
    ced: bool = True,
    global_block_size: int = 128,
    window_block_size: int = 32,
    retention_interval: int | None = 0,
) -> KVCacheConfig:
    global_spec = MLAAttentionSpec(
        block_size=global_block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    window_mla = MLAAttentionSpec(
        block_size=window_block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    encoder_cfg = SlidingWindowManager.layer_config(window_mla, sliding_window=128)
    decoder_cfg = SlidingWindowManager.layer_config(
        window_mla, sliding_window=128, bounded_replay=ced
    )
    draft_cfg = SlidingWindowManager.layer_config(
        window_mla,
        sliding_window=128,
        bounded_replay=ced,
        extra_retained_tokens=1,
    )
    return KVCacheConfig(
        num_blocks=1024,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["global"], global_spec),
            new_kv_cache_group(["encoder"], encoder_cfg),
            new_kv_cache_group(["decoder"], decoder_cfg),
            new_kv_cache_group(["draft"], draft_cfg),
        ],
        prefix_cache_retention_interval=retention_interval,
    )


def test_ced_private_swa_never_publishes_unwritten_prefix():
    manager = make_kv_cache_manager(
        _make_ced_kv_cache_config(), max_model_len=8192, hash_block_size=32
    )
    tokens = list(range(4160))
    producer = make_request("producer", tokens, 32, sha256)
    allocated = manager.allocate_slots(producer, len(tokens))
    assert allocated is not None

    pool = manager.block_pool
    for block_hash in producer.block_hashes:
        for group_id in (2, 3):
            assert pool.get_cached_block(block_hash, [group_id]) is None
    for group_id in (2, 3):
        assert all(block.block_hash is None for block in allocated.blocks[group_id])

    consumer = make_request("consumer", tokens, 32, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == 3968
    assert len(hits.blocks[0]) == 31
    assert [i for i, block in enumerate(hits.blocks[1]) if not block.is_null] == list(
        range(120, 124)
    )
    assert not hits.blocks[2] and not hits.blocks[3]

    producer_private_ids = {
        block.block_id for group_id in (2, 3) for block in allocated.blocks[group_id]
    }
    free_before = pool.get_num_free_blocks()
    fresh = manager.allocate_slots(consumer, len(tokens) - hit_tokens, hit_tokens, hits)
    assert fresh is not None
    assert free_before - pool.get_num_free_blocks() == sum(
        len(blocks) for blocks in fresh.blocks
    )
    for group_id in (2, 3):
        blocks = manager.coordinator.single_type_managers[group_id].req_to_blocks[
            consumer.request_id
        ]
        assert all(not block.is_null for block in blocks[hit_tokens // 32 :])
        assert producer_private_ids.isdisjoint(
            block.block_id for block in blocks if not block.is_null
        )
        assert all(block.block_hash is None for block in blocks if not block.is_null)

    consumer.num_computed_tokens = len(tokens)
    consumer.append_output_token_ids(7)
    previous_tail = [
        manager.coordinator.single_type_managers[gid].req_to_blocks[
            consumer.request_id
        ][-1]
        for gid in (2, 3)
    ]
    assert manager.allocate_slots(consumer, 1) is not None
    for group_id, tail in zip((2, 3), previous_tail):
        blocks = manager.coordinator.single_type_managers[group_id].req_to_blocks[
            consumer.request_id
        ]
        assert blocks[len(tokens) // 32 - 1] is tail
        assert tail.ref_cnt == 1
        assert tail.block_hash is None


@pytest.mark.parametrize(
    ("prompt_length", "expected_hit"), [(96, 0), (128, 0), (256, 128)]
)
def test_ced_prefix_replays_short_prompt_boundary(prompt_length, expected_hit):
    manager = make_kv_cache_manager(
        _make_ced_kv_cache_config(), max_model_len=8192, hash_block_size=32
    )
    tokens = list(range(prompt_length))
    producer = make_request("producer", tokens, 32, sha256)
    assert manager.allocate_slots(producer, len(tokens)) is not None
    manager.free(producer)
    consumer = make_request("consumer", tokens, 32, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == expected_hit
    assert not hits.blocks[2] and not hits.blocks[3]
    assert (
        manager.allocate_slots(consumer, prompt_length - hit_tokens, hit_tokens, hits)
        is not None
    )


@pytest.mark.parametrize("retention_interval", [0, 512])
@pytest.mark.parametrize("prompt_length", [4351, 4352, 4353, 4479, 4480, 4608])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("producer_live", [False, True])
def test_ced_retains_encoder_endpoint_for_extended_prompt(
    retention_interval, prompt_length, chunked, producer_live
):
    config = _make_ced_kv_cache_config(
        global_block_size=256,
        window_block_size=128,
        retention_interval=retention_interval,
    )
    manager = make_kv_cache_manager(config, max_model_len=8192, hash_block_size=128)
    tokens = list(range(prompt_length))
    producer = make_request("producer", tokens, 128, sha256)
    first = prompt_length - 257 if chunked else prompt_length
    assert manager.allocate_slots(producer, first) is not None
    producer.num_computed_tokens = first
    if chunked:
        assert manager.allocate_slots(producer, prompt_length - first) is not None
        producer.num_computed_tokens = prompt_length
    if not producer_live:
        manager.free(producer)

    pool = manager.block_pool
    scratch_count = sum(
        block.block_hash is None
        for block in pool.free_block_queue.get_all_free_blocks()
    )
    pressure = pool.get_new_blocks(scratch_count)
    assert all(block.block_hash is None for block in pressure)
    free_before = pool.get_num_free_blocks()

    consumer = make_request("extension", tokens + [9000] * 129, 128, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == prompt_length // 256 * 256
    assert not hits.blocks[2] and not hits.blocks[3]
    assert pool.get_num_free_blocks() == free_before

    resend = make_request("resend", tokens, 128, sha256)
    _, resend_tokens, _ = manager.get_computed_blocks(resend)
    assert resend_tokens == (prompt_length - 128) // 256 * 256

    changed = make_request("changed", [9001] + tokens[1:] + [9000] * 129, 128, sha256)
    _, changed_tokens, _ = manager.get_computed_blocks(changed)
    assert changed_tokens == 0
    pool.free_blocks(pressure)
    if producer_live:
        original_private = {
            block.block_id
            for group_id in (2, 3)
            for block in manager.coordinator.single_type_managers[
                group_id
            ].req_to_blocks[producer.request_id]
            if not block.is_null
        }
        allocated = manager.allocate_slots(
            consumer, consumer.num_tokens - hit_tokens, hit_tokens, hits
        )
        assert allocated is not None
        for group_id in (2, 3):
            private = manager.coordinator.single_type_managers[group_id].req_to_blocks[
                consumer.request_id
            ]
            assert original_private.isdisjoint(
                block.block_id for block in private if not block.is_null
            )
            assert all(
                block.block_hash is None for block in private if not block.is_null
            )
        manager.free(consumer)
        manager.free(producer)
    assert pool.get_num_free_blocks() == config.num_blocks - 1


@pytest.mark.parametrize("cancelled", [False, True])
def test_ced_endpoint_retention_respects_completion_and_eviction(cancelled):
    manager = make_kv_cache_manager(
        _make_ced_kv_cache_config(), max_model_len=8192, hash_block_size=32
    )
    tokens = list(range(4224))
    producer = make_request("producer", tokens, 32, sha256)
    computed = 4096 if cancelled else len(tokens)
    assert manager.allocate_slots(producer, computed) is not None
    producer.num_computed_tokens = computed
    producer.status = (
        RequestStatus.FINISHED_ABORTED if cancelled else RequestStatus.FINISHED_STOPPED
    )
    manager.free(producer)
    consumer = make_request("extension", tokens + [9000] * 129, 32, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == computed
    assert not hits.blocks[2] and not hits.blocks[3]
    if not cancelled:
        manager.block_pool.evict_blocks({hits.blocks[1][-1].block_id})
        _, hit_tokens, _ = manager.get_computed_blocks(consumer)
        assert hit_tokens == 4096
    assert manager.block_pool.get_num_free_blocks() == 1023


def test_default_mla_prefix_keeps_one_token_replay():
    manager = make_kv_cache_manager(
        _make_ced_kv_cache_config(ced=False),
        max_model_len=8192,
        hash_block_size=32,
    )
    tokens = list(range(4160))
    producer = make_request("producer", tokens, 32, sha256)
    assert manager.allocate_slots(producer, len(tokens)) is not None
    manager.free(producer)
    consumer = make_request("consumer", tokens, 32, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == 4096
    for group_id in (1, 2, 3):
        assert any(not block.is_null for block in hits.blocks[group_id])


@pytest.mark.parametrize("with_global", [False, True])
def test_ced_lookup_without_encoder_group(with_global):
    config = _make_ced_kv_cache_config()
    config.kv_cache_groups = [
        *([config.kv_cache_groups[0]] if with_global else []),
        config.kv_cache_groups[2],
    ]
    manager = make_kv_cache_manager(config, max_model_len=8192, hash_block_size=32)
    tokens = list(range(512))
    producer = make_request("producer", tokens, 32, sha256)
    assert manager.allocate_slots(producer, len(tokens)) is not None
    manager.free(producer)
    consumer = make_request("consumer", tokens, 32, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == (384 if with_global else 0)
    assert not hits.blocks[-1]
    assert (
        manager.allocate_slots(consumer, len(tokens) - hit_tokens, hit_tokens, hits)
        is not None
    )


@pytest.mark.parametrize(
    "incompatible",
    [
        {"bounded_replay": False},
        {"extra_retained_tokens": 1},
    ],
)
def test_ced_mla_refuses_incompatible_prefix_policy_merge(incompatible):
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.float32
    )
    private = SlidingWindowManager.layer_config(
        spec, sliding_window=128, bounded_replay=True
    )
    other = SlidingWindowManager.layer_config(
        spec,
        sliding_window=128,
        bounded_replay=incompatible.get("bounded_replay", True),
        extra_retained_tokens=incompatible.get("extra_retained_tokens", 0),
    )
    assert private.manager_config != other.manager_config


def test_ced_packed_groups_preserve_encoder_reuse_and_private_replay():
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1024, dtype=torch.float32
    )
    encoder = SlidingWindowManager.layer_config(mla, sliding_window=128)
    decoder = SlidingWindowManager.layer_config(
        mla, sliding_window=128, bounded_replay=True
    )
    config = _mock_vllm_config("BLNHC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    worker_groups = get_kv_cache_groups(
        config,
        {
            "global": full_layer(new_mla_spec()),
            "encoder": encoder,
            "decoder.0": decoder,
            "decoder.1": decoder,
        },
    )
    scheduler_config = generate_scheduler_kv_cache_config(
        [
            KVCacheConfig(
                num_blocks=256,
                kv_cache_tensors=[],
                kv_cache_groups=worker_groups,
                prefix_cache_retention_interval=0,
            )
        ]
    )
    manager = KVCacheManager(
        scheduler_config,
        max_model_len=1024,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    tokens = list(range(512))
    producer = make_request("producer", tokens, 16, sha256)
    assert manager.allocate_slots(producer, len(tokens)) is not None
    manager.free(producer)
    consumer = make_request("consumer", tokens, 16, sha256)
    hits, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == 384
    for group_id, group in enumerate(scheduler_config.kv_cache_groups):
        if any(name.startswith("decoder.") for name in group.layer_names):
            assert not hits.blocks[group_id]
            assert all(
                manager.block_pool.get_cached_block(block_hash, [group_id]) is None
                for block_hash in producer.block_hashes
            )
        else:
            assert any(not block.is_null for block in hits.blocks[group_id])


# ============================================================================
# DS4.1 TP4 ring & async SWA capacity seams
# ============================================================================


def _ds41_ring_config(max_num_batched_tokens: int) -> SimpleNamespace:
    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "BLHNC"
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1048576),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens,
            async_scheduling=True,
        ),
        cache_config=cache_config,
        max_in_flight_tokens=2 * max_num_batched_tokens,
        max_concurrent_batches=2,
        num_lookahead_tokens=5,
    )


def _ds41_cache_groups() -> list[KVCacheGroup]:
    def compressed(head_size: int, content: int, ratio: int) -> KVCacheLayerConfig:
        return full_layer(
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=head_size,
                state_content_bytes=content,
                dtype=torch.uint8,
                tokens_per_state=ratio,
                cache_dtype_str="dsv41",
            )
        )

    full_specs: dict[str, KVCacheLayerConfig] = {}
    for layer, ratio in {2: 2, 8: 2, 14: 2, 20: 1}.items():
        full_specs[f"layers.{layer}.attn"] = compressed(512, 288, ratio)
        full_specs[f"layers.{layer}.indexer"] = compressed(68, 68, ratio)
    window = SlidingWindowManager.layer_config(
        MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=512,
            state_content_bytes=528,
            dtype=torch.uint8,
            cache_dtype_str="dsv41",
        ),
        sliding_window=128,
    )
    ring = CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=1024,
            head_size_v=0,
            dtype=torch.float32,
        )
    )
    groups = [KVCacheGroup.from_layers(full_specs)]
    groups += [
        KVCacheGroup.from_layers({f"window.{g}.{i}": window for i in range(3)})
        for g in range(15)
    ]
    groups.append(
        KVCacheGroup.from_layers({f"ring.{layer}": ring for layer in (2, 8, 14)})
    )
    return groups


@pytest.mark.parametrize(
    ("max_num_batched_tokens", "per_request_figure", "figure"),
    [(8192, 8.18, 11.48), (16384, 6.21, 11.02)],
)
def test_ds41_ring_capacity_charges_unsettled_tokens_once(
    max_num_batched_tokens, per_request_figure, figure
):
    """The ring's 10.5 GiB pool holds 11 full 1M contexts at either budget."""
    config = _ds41_ring_config(max_num_batched_tokens)
    groups = _ds41_cache_groups()
    assert _pool_bytes_per_block(config, groups) == 227_840
    num_blocks = 11_274_289_152 // 227_840
    assert num_blocks == 49_483
    pool = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )

    peak = groups[1].max_allocated_blocks_per_request(config)
    assert peak == 1 + cdiv(127 + 2 * max_num_batched_tokens, 128)
    peak_blocks = 4096 + 15 * peak + 1
    assert num_blocks / peak_blocks == pytest.approx(per_request_figure, abs=0.005)

    per_request = (127 + 5 - 2) / 128 + 2
    shared = 2 * max_num_batched_tokens / 128
    concurrency = get_max_concurrency_for_kv_cache_config(config, pool)
    assert concurrency == pytest.approx(
        (num_blocks - 15 * shared) / (4096 + 15 * per_request + 1)
    )
    assert concurrency == pytest.approx(figure, abs=0.005)
    num_tokens, _ = get_kv_cache_capacity(config, pool)
    assert num_tokens == int(concurrency * 1048576)
    scheduler_pool = generate_scheduler_kv_cache_config([copy.deepcopy(pool)])
    assert get_max_concurrency_for_kv_cache_config(
        config, scheduler_pool
    ) == pytest.approx(concurrency)


def test_swa_capacity_bounds_blocks_held_under_async_chunked_prefill():
    budget, block_size = 64, 16
    layer = sliding_window_layer(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
        sliding_window=32,
    )
    scheduler = create_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=budget,
        block_size=block_size,
        max_model_len=1024,
        num_blocks=1000,
        async_scheduling=True,
        kv_cache_layer_config=layer,
    )
    per_request = (31 - 2) / block_size + 2
    shared = 2 * budget / block_size
    peak = 1 + cdiv(31 + 2 * budget, block_size)
    for request in create_requests(
        num_requests=4,
        num_tokens=300,
        max_tokens=64,
        ignore_eos=True,
        block_size=block_size,
    ):
        scheduler.add_request(request)
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    block_pool = scheduler.kv_cache_manager.block_pool
    most_held = most_running = 0

    def schedule():
        nonlocal most_held, most_running
        output = scheduler.schedule()
        partial = {
            req_id
            for req_id in output.num_scheduled_tokens
            if scheduler.requests[req_id].is_prefill_chunk
        }
        used = block_pool.num_gpu_blocks - 1 - block_pool.get_num_free_blocks()
        assert used <= len(scheduler.running) * per_request + shared
        for request in scheduler.running:
            blocks = manager.req_to_blocks.get(request.request_id, ())
            most_held = max(most_held, sum(not block.is_null for block in blocks))
        most_running = max(most_running, len(scheduler.running))
        return output, partial

    def runner_output(output, partial) -> ModelRunnerOutput:
        req_ids = list(output.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[] if r in partial else [0] for r in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    in_flight = schedule()
    for _ in range(400):
        if not scheduler.has_unfinished_requests():
            break
        scheduled = schedule()
        scheduler.update_from_output(in_flight[0], runner_output(*in_flight))
        in_flight = scheduled
    else:
        pytest.fail("requests did not finish")

    assert most_running == 4
    assert most_held == peak
    assert 4 * per_request + shared < 4 * peak


# ============================================================================
# Retention preservation, DFlash/DCP grouping, null-block & block-hash seams
# ============================================================================


def test_get_kv_cache_configs_preserves_model_sliding_window_retention():
    model_config = ModelConfig(max_model_len=4096)
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.cache_config.prefix_cache_retention_interval = None
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )
    layer = SlidingWindowManager.layer_config(
        spec, sliding_window=2048, extra_retained_tokens=2048
    )

    configs = get_kv_cache_configs(
        vllm_config,
        [{"draft": layer}],
        [spec.page_size_bytes * 1024],
    )

    params = configs[0].kv_cache_groups[0].manager_config.params
    assert params.extra_retained_tokens == 2048


def test_group_dcp_replicated_dflash_draft():
    target = new_mla_spec()
    draft_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        dcp_sharded=False,
    )
    draft = sliding_window_layer(draft_spec, 2048)
    assert target.page_size_bytes != draft_spec.page_size_bytes

    config = _mock_vllm_config("LBNHC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 2
    groups = get_kv_cache_groups(
        config, {"model.layers.0": full_layer(target), "draft.layers.0": draft}
    )
    draft_group = next(g for g in groups if "draft.layers.0" in g.layer_names)
    assert all(g.block_size == 16 for g in groups)
    assert draft_group.kv_cache_specs["draft.layers.0"].dcp_sharded is False


def test_group_dcp_replicated_dflash_with_hybrid_mla_target():
    target_full = full_layer(new_mla_spec(block_size=16))
    target_swa = sliding_window_layer(
        MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
        ),
        2048,
    )
    draft = sliding_window_layer(
        AttentionSpec(
            block_size=256,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        ),
        2048,
    )
    config = _mock_vllm_config("BLHNC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 2
    groups = get_kv_cache_groups(
        config,
        {"target.full": target_full, "target.swa": target_swa, "draft": draft},
    )

    assert len(groups) == 3
    assert [group.layer_names for group in groups] == [
        ["target.full"],
        ["target.swa"],
        ["draft"],
    ]
    assert groups[-1].kv_cache_specs["draft"].dcp_sharded is False


def test_disable_hybrid_manager_skips_dflash_partition():
    target = full_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
        )
    )
    draft = sliding_window_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
        ),
        64,
    )
    config = _mock_vllm_config("LBNHC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    config.speculative_config = SimpleNamespace(method="dflash")
    config.model_config.get_num_layers.return_value = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    specs = {
        "model.layers.0.self_attn": target,
        "model.layers.1.self_attn": draft,
    }

    groups = get_kv_cache_groups(config, specs)

    assert len(groups) == 1
    assert set(groups[0].layer_names) == set(specs)


@pytest.mark.parametrize("container", [list, tuple])
def test_block_hash_view_reads_sequences_without_materializing(container):
    hashes = container(BlockHash(bytes([i])) for i in range(8))
    view = kv_cache_utils.BlockHashListWithBlockSize(hashes, 2, 4)
    assert view.block_hashes is hashes
    assert len(view) == 4
    assert view[1] == hashes[3]
    assert view[1::2] == [hashes[3], hashes[7]]
    assert list(view) == [hashes[i] for i in (1, 3, 5, 7)]


@pytest.mark.parametrize("use_override", [True, False])
def test_kv_cache_reserves_null_block_for_max_model_len(use_override):
    block_size = 16
    max_model_len = 512
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=max_model_len))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec(block_size=block_size)

    if use_override:
        vllm_config.cache_config.num_gpu_blocks_override = 32
        available_memory = [spec.page_size_bytes * 1024]
    else:
        available_memory = [spec.page_size_bytes * 32]

    with pytest.raises(ValueError, match="max seq len"):
        get_kv_cache_configs(
            vllm_config, [{"layer1": full_layer(spec)}], available_memory
        )


def test_auto_fit_max_model_len_reserves_null_block():
    block_size = 16
    model_config = ModelConfig(max_model_len=1024)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec(block_size=block_size)

    available_memory = [spec.page_size_bytes * 64]

    get_kv_cache_configs(vllm_config, [{"layer1": full_layer(spec)}], available_memory)

    assert vllm_config.model_config.max_model_len == 63 * block_size


def test_check_enough_kv_cache_memory_reserves_null_block():
    check_enough = getattr(
        kv_cache_planning, "check_enough_kv_cache_memory", None
    ) or getattr(kv_cache_utils, "check_enough_kv_cache_memory")
    block_size = 16
    max_model_len = 512
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=max_model_len))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec(block_size=block_size)

    with pytest.raises(ValueError, match="max seq len"):
        check_enough(
            vllm_config, {"layer1": full_layer(spec)}, spec.page_size_bytes * 32
        )

    check_enough(vllm_config, {"layer1": full_layer(spec)}, spec.page_size_bytes * 33)


# ============================================================================
# Written-slot zeroing elision, VLLM_KV_CACHE_POISON, DS4.1 drafter window,
# and weightless steering block-hash seams
# ============================================================================


def _zeroing_config(**layers: KVCacheLayerConfig | MambaSpec) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([name], layer) for name, layer in layers.items()
        ],
    )


def test_ds41_shaped_cache_zeroing_comes_from_the_fp32_compressor_ring():
    common = dict(num_kv_heads=1, head_size=1)
    window = SlidingWindowManager.layer_config(
        MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common),
        sliding_window=8,
    )
    compressed = full_layer(MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common))
    ring = CircularBufferManager.layer_config(
        AttentionSpec(block_size=4, dtype=torch.float32, **common)
    )

    assert not _zeroing_config(
        window=window, compressed=compressed
    ).needs_kv_cache_zeroing
    assert _zeroing_config(
        window=window, compressed=compressed, ring=ring
    ).needs_kv_cache_zeroing


def test_caches_using_only_written_slots_skip_per_allocation_zeroing(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_POISON", False)
    common = dict(num_kv_heads=1, head_size=1, uses_only_written_slots=True)
    window = SlidingWindowManager.layer_config(
        MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common),
        sliding_window=8,
    )
    compressed = full_layer(MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common))
    ring_spec = AttentionSpec(block_size=4, dtype=torch.float32, **common)
    ring = CircularBufferManager.layer_config(ring_spec)
    bounded = _zeroing_config(window=window, compressed=compressed, ring=ring)
    assert bounded.has_mixed_precision_kv_cache
    assert bounded.attention_uses_only_written_slots
    assert not bounded.needs_kv_cache_zeroing

    unbounded = CircularBufferManager.layer_config(
        replace(ring_spec, uses_only_written_slots=False)
    )
    assert _zeroing_config(
        window=window, compressed=compressed, ring=unbounded
    ).needs_kv_cache_zeroing
    mamba = MambaSpec(block_size=4, shapes=((4, 1),), dtypes=(torch.float32,))
    assert _zeroing_config(window=window, ring=ring, mamba=mamba).needs_kv_cache_zeroing
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_POISON", True)
    assert bounded.needs_kv_cache_zeroing


@pytest.mark.parametrize("bounded", [False, True])
def test_written_slot_declaration_survives_group_merges(bounded):
    common = dict(num_kv_heads=1, head_size=1, uses_only_written_slots=bounded)
    for layer in (
        SlidingWindowManager.layer_config(
            MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common),
            sliding_window=8,
        ),
        full_layer(MLAAttentionSpec(block_size=4, dtype=torch.uint8, **common)),
        full_layer(AttentionSpec(block_size=4, dtype=torch.bfloat16, **common)),
    ):
        group = KVCacheGroup.from_layers({"a": layer, "b": layer})
        assert all(
            s.uses_only_written_slots == bounded for s in group.kv_cache_specs.values()
        )
        sched = generate_scheduler_kv_cache_config(
            [KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])]
        )
        assert sched.attention_uses_only_written_slots == bounded


def test_kv_cache_poison_forces_the_fill(monkeypatch):
    spec = full_layer(
        AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_POISON", False)
    assert not _zeroing_config(full=spec).needs_kv_cache_zeroing
    monkeypatch.setattr(envs, "VLLM_KV_CACHE_POISON", True)
    assert _zeroing_config(full=spec).needs_kv_cache_zeroing


def _ds41_layer_configs() -> dict[str, KVCacheLayerConfig]:
    ratios = {2: 2, 8: 2, 14: 2, 20: 1}

    def compressed(head_size: int, content: int, ratio: int) -> KVCacheLayerConfig:
        return full_layer(
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=head_size,
                state_content_bytes=content,
                dtype=torch.uint8,
                tokens_per_state=ratio,
                cache_dtype_str="dsv41",
            )
        )

    specs: dict[str, KVCacheLayerConfig] = {}
    for layer in range(43):
        prefix = f"model.layers.{layer}.self_attn"
        draft = layer >= 40
        bounded = draft or layer >= 20
        if layer in ratios:
            specs[prefix] = compressed(512, 288, ratios[layer])
        specs[f"{prefix}.swa_cache"] = SlidingWindowManager.layer_config(
            MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                state_content_bytes=528,
                dtype=torch.uint8,
                cache_dtype_str="dsv41",
            ),
            sliding_window=128,
            extra_retained_tokens=int(draft),
            bounded_replay=bounded,
        )
        if ratios.get(layer) == 2:
            specs[f"{prefix}.compressor.state_cache"] = (
                CircularBufferManager.layer_config(
                    AttentionSpec(
                        block_size=8,
                        num_kv_heads=1,
                        head_size=1024,
                        head_size_v=0,
                        dtype=torch.float32,
                    )
                )
            )
        if layer in ratios:
            specs[f"{prefix}.indexer.k_cache"] = compressed(68, 68, ratios[layer])
    return specs


def _ds41_scheduler_groups() -> tuple[list[KVCacheGroup], KVCacheConfig]:
    config = _mock_vllm_config("BLHNC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v41")
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.speculative_config = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        ),
        use_eagle=lambda: True,
        use_eagle_block_drop=lambda: False,
    )
    groups = get_kv_cache_groups(config, _ds41_layer_configs())
    scheduler = generate_scheduler_kv_cache_config(
        [KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)]
    )
    return groups, scheduler


def _layer_index(name: str) -> int:
    return int(name.split(".")[2])


def test_ds41_scheduler_window_groups_retain_the_drafters_token():
    groups, scheduler = _ds41_scheduler_groups()
    assert [g.block_size for g in groups] == [128] * 7 + [256, 8] + [128] * 8
    drafter_groups = [
        i
        for i, group in enumerate(groups)
        if any(_layer_index(name) >= 40 for name in group.layer_names)
    ]
    assert len(drafter_groups) == 3
    for i in drafter_groups:
        assert scheduler.kv_cache_groups[i].manager_config.params.extra_retained_tokens == 1


def test_ds41_drafter_window_survives_a_step_whose_rows_are_all_rejected():
    groups, scheduler = _ds41_scheduler_groups()
    drafter = next(
        i
        for i, group in enumerate(groups)
        if any(_layer_index(name) >= 40 for name in group.layer_names)
    )
    group = scheduler.kv_cache_groups[drafter]
    pool = BlockPool(num_gpu_blocks=8, enable_caching=False, hash_block_size=128)
    manager = SlidingWindowManager(
        group,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=drafter,
        scheduler_block_size=group.block_size,
        max_admission_blocks_per_request=10**9,
    )
    q0 = 3 * 128 + 127
    blocks = pool.get_new_blocks((q0 + 6) // 128 + 1)
    manager.req_to_blocks["r"] = list(blocks)
    manager.remove_skipped_blocks("r", processed_computed_tokens=q0)
    held = manager.req_to_blocks["r"]
    assert held[:2] == [pool.null_block] * 2
    assert held[(q0 - 128) // 128] is blocks[(q0 - 128) // 128]


def test_generate_block_hash_extra_keys_weightless_marks_first_block_only():
    steered_sp = SamplingParams(extra_args=weightless.mark(None, steered=True))
    unsteered_sp = SamplingParams()

    steered_req = make_request(
        "steered", list(range(16)), 4, sha256, sampling_params=steered_sp
    )
    unsteered_req = make_request(
        "unsteered", list(range(16)), 4, sha256, sampling_params=unsteered_sp
    )

    first_keys, _ = generate_block_hash_extra_keys(steered_req, 0, 4, 0)
    second_keys, _ = generate_block_hash_extra_keys(steered_req, 4, 8, 0)
    plain_keys, _ = generate_block_hash_extra_keys(unsteered_req, 0, 4, 0)

    assert first_keys == (weightless.BLOCK_HASH_KEY,)
    assert second_keys is None
    assert plain_keys is None
    assert steered_req.block_hashes[0] != unsteered_req.block_hashes[0]
