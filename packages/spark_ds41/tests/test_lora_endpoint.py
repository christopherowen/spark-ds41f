# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for spark_ds41.direct_io.lora_endpoint."""

from types import SimpleNamespace

import pytest

from spark_ds41 import lite
from spark_ds41.direct_io import lora_endpoint, weightless
from vllm.sampling_params import SamplingParams

STOCK = "ds41"
STEERED = "ds41-weightless"
LITE = "ds41-lite"
LORA = "ds41-ultra"


@pytest.fixture(autouse=True)
def _lora_env(monkeypatch):
    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", LORA)
    monkeypatch.setenv("VLLM_DS41_LORA_DIR", "/tmp/ds41-lora-adapter")
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", STEERED)
    monkeypatch.delenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", raising=False)


def test_constants_and_mark_set_and_scrub():
    assert lora_endpoint.EXTRA_ARGS_KEY == "ds41_lora"
    assert lora_endpoint.BLOCK_HASH_KEY == ("ds41_lora",)

    assert lora_endpoint.mark(None, True) == {"ds41_lora": True}
    assert lora_endpoint.mark(None, False) is None
    assert lora_endpoint.mark({"ds41_lora": True}, False) is None
    assert lora_endpoint.mark({"a": 1, "ds41_lora": True}, False) == {"a": 1}

    # Caller input dictionary must not be mutated in place.
    caller_extra = {"user_tag": "x", "ds41_lora": True}
    scrubbed = lora_endpoint.mark(caller_extra, False)
    assert scrubbed == {"user_tag": "x"}
    assert caller_extra == {"user_tag": "x", "ds41_lora": True}

    assert lora_endpoint.is_marked(SamplingParams(extra_args={"ds41_lora": True}))
    assert not lora_endpoint.is_marked(SamplingParams(extra_args={"ds41_lora": False}))
    assert not lora_endpoint.is_marked(SamplingParams())
    assert not lora_endpoint.is_marked(None)


def test_orthogonality_with_weightless():
    both = lora_endpoint.mark(weightless.mark(None, True), True)
    assert both == {"weightless_steer": True, "ds41_lora": True}

    sp_both = SamplingParams(extra_args=both)
    assert lora_endpoint.is_marked(sp_both)
    assert weightless.is_marked(sp_both)

    # Anti-spoofing scrub of LoRA mark preserves weightless_steer.
    only_weightless = lora_endpoint.mark(both, False)
    assert only_weightless == {"weightless_steer": True}
    assert weightless.is_marked(SamplingParams(extra_args=only_weightless))
    assert not lora_endpoint.is_marked(SamplingParams(extra_args=only_weightless))

    # Scrub of weightless mark preserves ds41_lora.
    only_lora = weightless.mark(both, False)
    assert only_lora == {"ds41_lora": True}
    assert lora_endpoint.is_marked(SamplingParams(extra_args=only_lora))
    assert not weightless.is_marked(SamplingParams(extra_args=only_lora))


def test_orthogonality_with_lite():
    assert lora_endpoint.BLOCK_HASH_KEY != lite.BLOCK_HASH_KEY
    assert lora_endpoint.BLOCK_HASH_KEY != weightless.BLOCK_HASH_KEY
    assert lora_endpoint.EXTRA_ARGS_KEY != lite.EXTRA_ARGS_KEY

    spoofed_all = {"spark_lite": True, "weightless_steer": True, "ds41_lora": True}
    # Marking ultra and scrubbing lite + weightless isolates ultra exclusively.
    ultra_only = lite.mark(weightless.mark(lora_endpoint.mark(spoofed_all, True), False), False)
    assert ultra_only == {"ds41_lora": True}
    sp_ultra = SamplingParams(extra_args=ultra_only)
    assert lora_endpoint.is_marked(sp_ultra)
    assert not lite.is_marked(sp_ultra)
    assert not weightless.is_marked(sp_ultra)

    # Marking lite and scrubbing ultra + weightless isolates lite exclusively.
    lite_only = lora_endpoint.mark(weightless.mark(lite.mark(spoofed_all, True), False), False)
    assert lite_only == {"spark_lite": True}
    sp_lite = SamplingParams(extra_args=lite_only)
    assert lite.is_marked(sp_lite)
    assert not lora_endpoint.is_marked(sp_lite)
    assert not weightless.is_marked(sp_lite)


def test_lora_model_and_dir_detection_with_standalone_env_fallback(monkeypatch):
    assert lora_endpoint.lora_model() == LORA
    assert lora_endpoint.lora_dir() == "/tmp/ds41-lora-adapter"
    assert lora_endpoint.is_lora_model(LORA)
    assert not lora_endpoint.is_lora_model(STOCK)
    assert not lora_endpoint.is_lora_model(STEERED)
    assert not lora_endpoint.is_lora_model(None)

    # Simulate vllm.envs lacking VLLM_DS41_LORA_* in standalone tests.
    monkeypatch.setattr(lora_endpoint, "envs", SimpleNamespace())
    assert lora_endpoint.lora_model() == LORA
    assert lora_endpoint.lora_dir() == "/tmp/ds41-lora-adapter"
    assert lora_endpoint.is_lora_model(LORA)

    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", "   ")
    monkeypatch.setenv("VLLM_DS41_LORA_DIR", "")
    assert lora_endpoint.lora_model() is None
    assert lora_endpoint.lora_dir() is None
    assert not lora_endpoint.is_lora_model(LORA)
    assert not lora_endpoint.is_lora_model("")


def test_generation_and_sampling_defaults(monkeypatch):
    base = {"temperature": 0.6, "top_p": 0.95, "top_k": 40}
    assert lora_endpoint.generation_defaults() == {}
    out_default = lora_endpoint.sampling_defaults(LORA, base)
    assert out_default is base

    monkeypatch.setenv(
        "VLLM_DS41_LORA_GENERATION_DEFAULTS",
        '{"temperature": 0.2, "top_k": 16, "min_p": 0.05}',
    )
    assert lora_endpoint.generation_defaults() == {
        "temperature": 0.2,
        "top_k": 16,
        "min_p": 0.05,
    }
    merged = lora_endpoint.sampling_defaults(LORA, base)
    assert merged == {
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 16,
        "min_p": 0.05,
    }
    assert merged is not base
    # Stock and weightless models do not receive LoRA generation defaults.
    assert lora_endpoint.sampling_defaults(STOCK, base) == base
    assert lora_endpoint.sampling_defaults(STEERED, base) == base
    assert base == {"temperature": 0.6, "top_p": 0.95, "top_k": 40}


@pytest.mark.parametrize(
    "bad_raw",
    [
        "{bad json",
        "[1, 2, 3]",
        '{"unknown_key": 1.0}',
        '{"temperature": "warm"}',
        '{"temperature": true}',
        '{"temperature": -0.1}',
        '{"top_p": 0.0}',
        '{"top_p": 1.5}',
        '{"min_p": -0.1}',
        '{"min_p": 1.1}',
        '{"top_k": 1.5}',
        '{"top_k": false}',
        '{"top_k": -2}',
    ],
)
def test_generation_defaults_rejects_invalid_specs(monkeypatch, bad_raw):
    monkeypatch.setenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", bad_raw)
    with pytest.raises(ValueError):
        lora_endpoint.generation_defaults()


def test_vllm_four_endpoint_isolation_and_kv_block_hash(monkeypatch):
    pytest.importorskip("vllm")
    import asyncio
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.entrypoints.serve.engine.serving import BaseServing
    from vllm.sampling_params import BeamSearchParams, SamplingParams
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys
    from spark_ds41 import cluster_features, lite

    stock_name = "deepseek-v4.1-flash"
    steered_name = "deepseek-v4.1-flash-weightless"
    lite_name = "deepseek-v4.1-flash-lite"
    ultra_name = "deepseek-v4.1-flash-ultra"

    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", steered_name)
    monkeypatch.setenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS", '{"temperature": 0.4}')
    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", ultra_name)
    monkeypatch.delenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", raising=False)

    cfg = SimpleNamespace(
        additional_config={"lite": {"enabled": True, "served_model_name": lite_name}}
    )
    cluster_features.configure_cluster_features(cfg)
    try:
        class _Models:
            lora_requests: dict = {}

            def is_base_model(self, name: str | None) -> bool:
                return name in (stock_name, steered_name, lite_name, ultra_name)

            def model_name(self, lora_request=None) -> str:
                return stock_name if lora_request is None else lora_request.lora_name

        srv = BaseServing(_Models(), model_config=None)
        srv.serves_steered_model = True
        srv.default_sampling_params = {"temperature": 1.0, "top_p": 0.95}

        # 1. Ultra request: marked exclusively with ds41_lora, strips spoofed lite/weightless marks,
        # keeps stock T=1.0 & high reasoning defaults (never inherits lite T=0.0 or effort="low").
        u_params = SamplingParams(
            extra_args={
                "caller_tag": 7,
                lite.EXTRA_ARGS_KEY: True,
                weightless.EXTRA_ARGS_KEY: True,
            }
        )
        req_ultra = SimpleNamespace(model=ultra_name, n=1)
        srv._mark_steering(req_ultra, u_params)
        assert lora_endpoint.is_marked(u_params) is True
        assert lite.is_marked(u_params) is False
        assert weightless.is_marked(u_params) is False
        assert u_params.extra_args == {"caller_tag": 7, lora_endpoint.EXTRA_ARGS_KEY: True}
        assert srv._served_model_name(req_ultra, None) == ultra_name
        assert srv._default_sampling_params_for(req_ultra) == {"temperature": 1.0, "top_p": 0.95}

        # Optional ultra generation_defaults only affects ultra, never stock/steered/lite.
        monkeypatch.setenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", '{"temperature": 0.8}')
        assert srv._default_sampling_params_for(req_ultra) == {"temperature": 0.8, "top_p": 0.95}
        assert srv._default_sampling_params_for(SimpleNamespace(model=stock_name, n=1)) == {
            "temperature": 1.0,
            "top_p": 0.95,
        }
        assert srv._default_sampling_params_for(SimpleNamespace(model=steered_name, n=1)) == {
            "temperature": 0.4,
            "top_p": 0.95,
        }
        assert srv._default_sampling_params_for(SimpleNamespace(model=lite_name, n=1)) == {
            "temperature": 0.0,
            "top_p": 0.95,
        }

        # 2. Stock, steered, and lite requests strip caller-spoofed ds41_lora mark.
        for other_model, expect_lite, expect_steer in (
            (stock_name, False, False),
            (steered_name, False, True),
            (lite_name, True, False),
        ):
            p = SamplingParams(extra_args={lora_endpoint.EXTRA_ARGS_KEY: True})
            srv._mark_steering(SimpleNamespace(model=other_model, n=1), p)
            assert lora_endpoint.is_marked(p) is False
            assert lite.is_marked(p) is expect_lite
            assert weightless.is_marked(p) is expect_steer

        # 3. Chat & Responses protocols leave ultra reasoning_effort untouched (None -> stock 75/high),
        # while lite reduces default reasoning_effort to "low".
        ultra_chat = ChatCompletionRequest(
            model=ultra_name,
            messages=[{"role": "user", "content": "Solve this"}],
        )
        assert ultra_chat.build_chat_params().reasoning_effort is None
        ultra_resp = ResponsesRequest(model=ultra_name, input="Solve this")
        assert ultra_resp.build_chat_params().reasoning_effort is None

        # 4. Pooling servers and beam search reject ultra cleanly.
        pooling_srv = BaseServing(_Models(), model_config=None)
        pooling_srv.serves_steered_model = False
        assert asyncio.run(pooling_srv._check_model(req_ultra)) is not None
        assert (
            asyncio.run(srv._check_model(SimpleNamespace(model=ultra_name, use_beam_search=True)))
            is not None
        )
        beam_params = BeamSearchParams(beam_width=2, max_tokens=4)
        srv._mark_steering(req_ultra, beam_params)

        # 5. KV block-hash extra keys isolate all 4 endpoints and string cache_salt on block 0.
        def _kv_req(params: SamplingParams, cache_salt: str | None = None) -> SimpleNamespace:
            return SimpleNamespace(
                sampling_params=params,
                cache_salt=cache_salt,
                mm_features=[],
                lora_request=None,
                prompt_embeds=None,
            )

        k_stock, _ = generate_block_hash_extra_keys(_kv_req(SamplingParams()), 0, 16, 0)
        k_steer, _ = generate_block_hash_extra_keys(
            _kv_req(SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True})), 0, 16, 0
        )
        k_lite, _ = generate_block_hash_extra_keys(
            _kv_req(SamplingParams(extra_args={lite.EXTRA_ARGS_KEY: True})), 0, 16, 0
        )
        k_ultra, _ = generate_block_hash_extra_keys(
            _kv_req(SamplingParams(extra_args={lora_endpoint.EXTRA_ARGS_KEY: True})), 0, 16, 0
        )
        k_salt, _ = generate_block_hash_extra_keys(
            _kv_req(SamplingParams(), cache_salt="ds41_lora"), 0, 16, 0
        )
        assert k_stock is None
        assert len({k_stock, k_steer, k_lite, k_ultra, k_salt}) == 5
        assert k_ultra == (lora_endpoint.BLOCK_HASH_KEY,)
        # Block > 0 adds no redundant per-block key (chained from block 0).
        assert generate_block_hash_extra_keys(
            _kv_req(SamplingParams(extra_args={lora_endpoint.EXTRA_ARGS_KEY: True})), 16, 32, 0
        ) == (None, 0)
    finally:
        cluster_features.configure_cluster_features(SimpleNamespace(additional_config=None))


def test_multi_lora_env_parsing_defaults_and_five_endpoint_kv_isolation(monkeypatch):
    import json

    monkeypatch.delenv("VLLM_DS41_LORA_MODEL", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_DIR", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", raising=False)

    ultra_name = "deepseek-v4.1-flash-ultra"
    uncens_name = "deepseek-v4.1-flash-uncensored"
    monkeypatch.setenv(
        "VLLM_DS41_LORAS",
        json.dumps(
            [
                {"model": ultra_name, "dir": "/lora/0", "generation_defaults": {"temperature": 0.7}},
                {"model": uncens_name, "dir": "/lora/1"},
            ]
        ),
    )

    assert lora_endpoint.lora_models() == (ultra_name, uncens_name)
    assert lora_endpoint.is_lora_model(ultra_name)
    assert lora_endpoint.is_lora_model(uncens_name)
    assert not lora_endpoint.is_lora_model("deepseek-v4.1-flash")
    assert lora_endpoint.generation_defaults(ultra_name) == {"temperature": 0.7}
    assert lora_endpoint.generation_defaults(uncens_name) == {}
    base = {"temperature": 1.0, "top_p": 1.0}
    assert lora_endpoint.sampling_defaults(ultra_name, base) == {"temperature": 0.7, "top_p": 1.0}
    assert lora_endpoint.sampling_defaults(uncens_name, base) is base

    # Named marks and per-adapter block-hash keys stay distinct across all adapters.
    m_ultra = lora_endpoint.mark(None, ultra_name)
    m_uncens = lora_endpoint.mark(None, uncens_name)
    assert m_ultra == {"ds41_lora": ultra_name}
    assert m_uncens == {"ds41_lora": uncens_name}
    sp_ultra = SamplingParams(extra_args=m_ultra)
    sp_uncens = SamplingParams(extra_args=m_uncens)
    assert lora_endpoint.is_marked(sp_ultra)
    assert lora_endpoint.is_marked(sp_uncens)
    assert lora_endpoint.marked_model(sp_ultra) == ultra_name
    assert lora_endpoint.marked_model(sp_uncens) == uncens_name
    k_ultra = lora_endpoint.block_hash_key(sp_ultra)
    k_uncens = lora_endpoint.block_hash_key(sp_uncens)
    assert k_ultra == ("ds41_lora", ultra_name)
    assert k_uncens == ("ds41_lora", uncens_name)
    assert len({k_ultra, k_uncens, lora_endpoint.BLOCK_HASH_KEY, lite.BLOCK_HASH_KEY, weightless.BLOCK_HASH_KEY}) == 5

    # Rejects mixing VLLM_DS41_LORAS with legacy single-LoRA env vars.
    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", ultra_name)
    with pytest.raises(ValueError, match="cannot be combined"):
        lora_endpoint.lora_entries()
    monkeypatch.delenv("VLLM_DS41_LORA_MODEL")

    # Rejects duplicate model names.
    monkeypatch.setenv(
        "VLLM_DS41_LORAS",
        json.dumps([{"model": ultra_name, "dir": "/lora/0"}, {"model": ultra_name, "dir": "/lora/1"}]),
    )
    with pytest.raises(ValueError, match="repeats model name"):
        lora_endpoint.lora_entries()


def test_vllm_five_endpoint_multi_lora_isolation_and_kv_block_hash(monkeypatch):
    pytest.importorskip("vllm")
    import json
    from vllm.entrypoints.serve.engine.serving import BaseServing
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys
    from spark_ds41 import cluster_features, lite

    stock_name = "deepseek-v4.1-flash"
    steered_name = "deepseek-v4.1-flash-weightless"
    lite_name = "deepseek-v4.1-flash-lite"
    ultra_name = "deepseek-v4.1-flash-ultra"
    uncens_name = "deepseek-v4.1-flash-uncensored"

    monkeypatch.delenv("VLLM_DS41_LORA_MODEL", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_DIR", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", raising=False)
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", steered_name)
    monkeypatch.setenv(
        "VLLM_DS41_LORAS",
        json.dumps(
            [
                {"model": ultra_name, "dir": "/lora/0", "generation_defaults": {"temperature": 0.7}},
                {"model": uncens_name, "dir": "/lora/1"},
            ]
        ),
    )
    cfg = SimpleNamespace(
        additional_config={"lite": {"enabled": True, "served_model_name": lite_name}}
    )
    cluster_features.configure_cluster_features(cfg)
    try:
        class _Models:
            lora_requests: dict = {}

            def is_base_model(self, name: str | None) -> bool:
                return name in (stock_name, steered_name, lite_name, ultra_name, uncens_name)

            def model_name(self, lora_request=None) -> str:
                return stock_name if lora_request is None else lora_request.lora_name

        srv = BaseServing(_Models(), model_config=None)
        srv.serves_steered_model = True
        srv.default_sampling_params = {"temperature": 1.0, "top_p": 1.0}

        keys = {}
        for name in (stock_name, steered_name, lite_name, ultra_name, uncens_name):
            # Inject spoofed marks from every other endpoint; server must overwrite/scrub.
            p = SamplingParams(
                extra_args={
                    lora_endpoint.EXTRA_ARGS_KEY: "spoofed-adapter",
                    lite.EXTRA_ARGS_KEY: True,
                    weightless.EXTRA_ARGS_KEY: True,
                }
            )
            req = SimpleNamespace(model=name, n=1)
            srv._mark_steering(req, p)
            assert srv._served_model_name(req, None) == name
            kv_req = SimpleNamespace(
                sampling_params=p,
                cache_salt=None,
                mm_features=[],
                lora_request=None,
                prompt_embeds=None,
            )
            k, _ = generate_block_hash_extra_keys(kv_req, 0, 16, 0)
            keys[name] = k

        assert keys[stock_name] is None
        assert keys[ultra_name] == (("ds41_lora", ultra_name),)
        assert keys[uncens_name] == (("ds41_lora", uncens_name),)
        assert len(set(keys.values())) == 5
        assert srv._default_sampling_params_for(SimpleNamespace(model=ultra_name, n=1)) == {
            "temperature": 0.7,
            "top_p": 1.0,
        }
        assert srv._default_sampling_params_for(SimpleNamespace(model=uncens_name, n=1)) == {
            "temperature": 1.0,
            "top_p": 1.0,
        }
    finally:
        cluster_features.configure_cluster_features(SimpleNamespace(additional_config=None))
