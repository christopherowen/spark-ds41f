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
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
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


@pytest.mark.parametrize(
    "window,loop,expected",
    [(128, "", 128), (2560, "", 2560), (128, "512", 512), (2560, "512", 2560)],
)
def test_hit_leaves_room_for_complete_replay(monkeypatch, window, loop, expected):
    monkeypatch.setattr(ced, "CED_WINDOW", window)
    monkeypatch.setenv("VLLM_DS41_LOOP_CED_REPLAY_WINDOW", loop)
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
