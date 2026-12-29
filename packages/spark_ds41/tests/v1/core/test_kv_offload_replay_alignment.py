# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for aligned external KV offload bounds under sliding-window
and prefix-replay constraints.

When ``num_prompt_tokens % 256 == 127`` (for example ``32,895`` with
``prefix_replay_tokens = 128``) or ``num_prompt_tokens % 256 == 0`` with
sliding-window groups and ``prefix_replay_tokens = 0`` (for example ``32,768``),
an unaligned load cap ``32,767`` causes ``OffloadingConnectorScheduler`` to
probe only the odd SWA chunk ``255`` (``[32640, 32768)``) while vLLM's
``Scheduler`` subsequently floors external hits to ``alignment_tokens = 256``
(``32,512``), requesting uncommitted SWA chunk ``253`` during ``prepare_load``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spark_ds41.kv_offload.connector import SparkNVMeKVConnector

pytestmark = pytest.mark.cpu_test


def _make_connector(*, prefix_replay_tokens: int, group_chunks: tuple[int, ...], has_swa: bool):
    connector = SparkNVMeKVConnector.__new__(SparkNVMeKVConnector)
    connector._prefix_replay_tokens = prefix_replay_tokens
    connector._load_alignment_tokens = 1
    connector._ends_waiting = None
    connector._bounding_group_ids = ()
    connector.connector_scheduler = SimpleNamespace(
        config=SimpleNamespace(
            alignment_tokens=256,
            supports_partial_tail=False,
            kv_group_configs=tuple(
                SimpleNamespace(tokens_per_chunk=tpc) for tpc in group_chunks
            ),
        ),
        _sliding_window_groups=(0,) if has_swa else (),
    )
    return connector


@pytest.mark.parametrize(
    ("num_prompt_tokens", "num_computed_tokens", "expected"),
    [
        (32_895, 0, 32_512),
        (32_896, 0, 32_768),
        (33_023, 0, 32_768),
        (32_895, 1_024, 31_488),
        (384, 0, 256),
        (383, 0, 0),
    ],
)
def test_max_loadable_tokens_floors_replay_cap_to_group_alignment(
    num_prompt_tokens: int, num_computed_tokens: int, expected: int
):
    connector = _make_connector(
        prefix_replay_tokens=128, group_chunks=(128, 256), has_swa=True
    )
    req = SimpleNamespace(
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=num_prompt_tokens,
        streaming_queue=None,
    )
    bound = connector._max_loadable_tokens(req, num_computed_tokens)
    assert bound == expected
    assert (num_computed_tokens + bound) % 256 == 0


def test_max_loadable_tokens_aligns_sliding_window_minus_one_when_no_prefix_replay():
    connector = _make_connector(
        prefix_replay_tokens=0, group_chunks=(128, 256), has_swa=True
    )
    req_exact = SimpleNamespace(
        num_prompt_tokens=32_768, num_tokens=32_768, streaming_queue=None
    )
    assert connector._max_loadable_tokens(req_exact, 0) == 32_512

    req_plus_one = SimpleNamespace(
        num_prompt_tokens=32_769, num_tokens=32_769, streaming_queue=None
    )
    assert connector._max_loadable_tokens(req_plus_one, 0) is None


@pytest.mark.parametrize("extra_even_swa_chunk", [None, 200])
def test_end_to_end_offloading_scheduler_prepare_load_on_32895_sparse_prefix(
    extra_even_swa_chunk: int | None,
):
    """Reproduces the 32,895-token sparse-retention crash (and even-SWA-chunk
    hit variant) end to end through ``OffloadingConnectorScheduler`` and
    ``SparkNVMeOffloadingManager``."""
    torch = pytest.importorskip("torch")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
        OffloadingConnectorStats,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        GroupOffloadConfig,
        SchedulerOffloadConfig,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.kv_offload.base import (
        CompletedTransfer,
        OffloadAccessMode,
        StepEndContext,
        StoreTrigger,
        make_offload_key,
    )

    from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager

    prompt_len = 32_895  # 128 * 256 + 127 -> unaligned replay_cap = 32,767
    mgr = SparkNVMeOffloadingManager(
        num_slots=2048, slab_bytes=229376, boot_epoch=1, min_offload_tokens=4096
    )
    num_hashes = prompt_len // 128
    hashes = [f"blk_{i:04d}".encode().ljust(32, b"x") for i in range(num_hashes)]
    req1_ctx = SimpleNamespace(
        req_id="req1", num_prompt_tokens=prompt_len, num_tokens=prompt_len
    )

    swa_chunks = list(range(63, num_hashes, 64))
    if extra_even_swa_chunk is not None:
        swa_chunks.append(extra_even_swa_chunk)
        swa_chunks.sort()

    store_keys = [
        make_offload_key(hashes[2 * i + 1], 1) for i in range(num_hashes // 2)
    ] + [make_offload_key(hashes[c], 0) for c in swa_chunks]
    out = mgr.prepare_store(store_keys, req1_ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None
    mgr.on_step_end(
        StepEndContext(
            transfers=[
                CompletedTransfer(
                    keys=out.keys_to_store,
                    req_context=req1_ctx,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=True,
                )
            ]
        )
    )

    swa_cfg = SlidingWindowManager.layer_config(
        MLAAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=512, dtype=torch.uint8
        ),
        sliding_window=128,
    ).manager_config
    fa_cfg = FullAttentionManager.layer_config(
        MLAAttentionSpec(
            block_size=256, num_kv_heads=1, head_size=512, dtype=torch.uint8
        )
    ).manager_config
    g0 = GroupOffloadConfig(0, 128, 128, 1, MagicMock(), 1, 128, swa_cfg, False)
    g1 = GroupOffloadConfig(1, 256, 256, 2, MagicMock(), None, 256, fa_cfg, False)
    sched_cfg = SchedulerOffloadConfig(
        kv_group_configs=(g0, g1),
        blocks_per_chunk=1,
        scheduler_block_size=128,
        tokens_per_hash=128,
        num_workers=3,
        offload_prompt_only=False,
        supports_partial_tail=False,
        alignment_tokens=256,
        retention_interval=8192,
        dcp_world_size=1,
        sync_load_budget_bytes=0,
        kv_bytes_per_token=1000,
        num_hash_lookahead_tokens=0,
        cache_hit_alignment_tokens=256,
        prefix_replay_tokens=128,
    )

    osch = object.__new__(OffloadingConnectorScheduler)
    osch.config = sched_cfg
    osch._group_configs_by_id = {0: g0, 1: g1}
    osch._groups_sharing_offload_pool = frozenset({0, 1})
    osch.manager = mgr
    osch._offloading_enabled = True
    osch._ready_ranks = {0, 1, 2}
    osch.access_mode = OffloadAccessMode.READWRITE
    osch._connector_stats = OffloadingConnectorStats()
    osch._manager_results = MagicMock()
    osch.num_hash_lookahead_tokens = 0
    osch._info_sent = True
    osch._full_attention_groups = (1,)
    osch._sliding_window_groups = (0,)
    osch._core_block_ids = None
    osch._lookup_groups = (1, 0)
    osch._mamba_align_size = None
    osch._req_status = {}
    osch._current_batch_load_jobs = {}
    osch._current_batch_sync_loads = set()
    osch._current_batch_sync_load_bytes = 0
    osch._current_batch_jobs_to_flush = set()
    osch._current_batch_write_candidate_block_ids = set()
    osch._chunks_being_loaded = set()
    osch._job_counter = 0
    osch._stale_job_threshold = 0
    osch._reset_fence = {}
    osch._job_statuses = {}
    osch._block_id_to_pending_jobs = {}
    osch._store_handlers = {}
    osch._events_tracker = MagicMock()
    osch._step_region = None

    connector = SparkNVMeKVConnector.__new__(SparkNVMeKVConnector)
    connector.connector_scheduler = osch
    connector.connector_worker = None
    connector._ends = None
    connector._ends_waiting = None
    connector._bounding_group_ids = ()
    connector._prefix_replay_tokens = 128
    connector._load_alignment_tokens = 256

    req2 = SimpleNamespace(
        request_id="req2",
        block_hashes=hashes,
        num_tokens=prompt_len,
        num_prompt_tokens=prompt_len,
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        resumable=False,
        kv_transfer_params=None,
        skip_reading_external_kv=False,
        shared_prefix_boundary=0,
        streaming_queue=None,
        kv_hints=None,
        session_id=None,
        lora_request=None,
        cache_salt=None,
        arrival_time=0.0,
        priority=0,
    )
    osch.on_new_request(req2)

    ext_tokens, _ = connector.get_num_new_matched_tokens(req2, 0)
    assert ext_tokens == 24_576
    ext_after_round = ext_tokens - (ext_tokens % 256)
    assert ext_after_round == ext_tokens

    null_blk = SimpleNamespace(block_id=0, is_null=True, block_hash=None)
    g0_blocks = [null_blk] * (ext_after_round // 128 - 1) + [
        SimpleNamespace(block_id=9001, is_null=False, block_hash=None)
    ]
    g1_blocks = [
        SimpleNamespace(block_id=1000 + i, is_null=False, block_hash=None)
        for i in range(ext_after_round // 256)
    ]
    osch.update_state_after_alloc(
        req2, SimpleNamespace(blocks=(g0_blocks, g1_blocks)), ext_after_round
    )
