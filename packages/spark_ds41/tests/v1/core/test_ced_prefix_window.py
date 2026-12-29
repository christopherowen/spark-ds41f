# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual V4.1 layer policy through the scheduler prefix cap."""

from types import SimpleNamespace

import pytest

from spark_ds41.model import ced
from spark_ds41.model.attention import _Cache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheGroup


def _group(layer, *, draft=False):
    hf = SimpleNamespace(
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        cache_config=SimpleNamespace(prefix_cache_retention_interval=1024),
    )
    cache = SimpleNamespace(
        kind="swa",
        block_size=128,
        ratio=1,
        window=128,
        draft=draft,
        prefix=f"model.layers.{layer}.self_attn.swa",
    )
    policy = _Cache.get_kv_cache_config(cache, config)
    return KVCacheGroup.from_layers({cache.prefix: policy})


@pytest.mark.parametrize("window,expected", [(128, 128), (2560, 2560)])
def test_hit_leaves_room_for_complete_replay(monkeypatch, window, expected):
    monkeypatch.setenv("VLLM_DS41_CED_REPLAY_WINDOW", str(window))
    monkeypatch.setattr(ced, "PROMPT_REPLAY", ced.PromptReplay.from_environment())
    encoder, decoder, draft = _group(19), _group(20), _group(0, draft=True)
    assert encoder.prefix_replay_tokens == 0
    assert decoder.prefix_replay_tokens == draft.prefix_replay_tokens == expected
    assert encoder.sliding_window_reach == decoder.sliding_window_reach == 127
    assert draft.sliding_window_reach == 128
    manager = SimpleNamespace(coordinator=decoder)
    for length in (expected - 1, expected, expected + 256, 1048575):
        req = SimpleNamespace(
            num_prompt_tokens=length,
            num_tokens=length + 31,
            get_max_cache_hit_length=lambda limit: limit,
        )
        cap = KVCacheManager._max_prefix_hit_length(manager, req)
        assert cap == max(0, length - expected)
        assert KVCacheManager._max_prefix_hit_length(manager, req, 64) == min(cap, 64)


def test_same_replay_budget_reaches_mixed_prefill_and_cache(monkeypatch):
    from spark_ds41.model.model_state import DeepseekV41ModelState

    monkeypatch.setenv("VLLM_DS41_CED_REPLAY_WINDOW", "2560")
    monkeypatch.setattr(ced, "PROMPT_REPLAY", ced.PromptReplay.from_environment())
    # Changing the process environment later cannot split the two policies.
    monkeypatch.setenv("VLLM_DS41_CED_REPLAY_WINDOW", "512")
    reserve = _group(20).prefix_replay_tokens
    assert reserve == 2560 and ced.CED_CUDAGRAPH_QUERY_LEN == 128
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state._ced_prefix_start = dict.fromkeys(("stock", "glp"), 4096 - reserve)
    state._ced_prompt_logprobs = set()
    state._ced_recovery_prompt_end = {}
    batch = SimpleNamespace(
        req_ids=["stock", "glp"],
        num_scheduled_tokens=[reserve + 512] * 2,
        num_computed_prefill_tokens_np=[4096 - reserve] * 2,
        prefill_len_np=[4096] * 2,
    )
    full, floors, limits = state._ced_rows(batch)
    assert floors == [1536, 1536]
    assert limits == [2560, 2560]
    plan = ced.plan_ced(batch.num_scheduled_tokens, full, (8192,), limits)
    assert plan.num_tokens == 5120 and plan.capacity == 8192


def test_a_continued_request_sees_its_whole_window():
    """Rows after cached decoder rows are not cut at the request's own replay floor:
    they get the bounds of decoded rows. Every other request keeps its floor."""
    bounds = dict(
        query_lengths=[15, 15, 5],
        computed=[6048, 6048, 6063],
        prefill_lens=[6063] * 3,
        prefix_start=[5920] * 3,
        keep_full=[False] * 3,
    )
    floors, limits = ced.replay_rows(**bounds)
    assert floors == [6063 - 128, 6063 - 128, 5920]
    floors, limits = ced.replay_rows(**bounds, continued=[True, False, False])
    assert floors == [5920, 6063 - 128, 5920] and limits == [128, 128, 128]


@pytest.mark.parametrize("value", ["not-a-count", "64", "-1", "1.5"])
def test_invalid_replay_names_the_setting_and_value(monkeypatch, value):
    name = "VLLM_DS41_CED_REPLAY_WINDOW"
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as error:
        ced.PromptReplay.from_environment()
    assert name in str(error.value) and value in str(error.value)
