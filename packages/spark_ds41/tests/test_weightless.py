# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests to the steered model name: the server's mark, the response's model
name, the servers that refuse the name, and the prefix cache's key."""

import asyncio
from types import SimpleNamespace

import pytest

from spark_ds41.direct_io import weightless
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

STOCK, STEERED = "model", "model-weightless"


@pytest.fixture(autouse=True)
def steered_name(monkeypatch):
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", STEERED)


class _Models:
    lora_requests: dict = {}

    def is_base_model(self, name):
        return name in (STOCK, STEERED)

    def model_name(self, lora_request=None):
        return STOCK if lora_request is None else lora_request.lora_name


def _server(serves_steered_model: bool) -> BaseServing:
    server = BaseServing(_Models(), model_config=None)
    server.serves_steered_model = serves_steered_model
    return server


def _request(model, **fields):
    return SimpleNamespace(model=model, **fields)


def test_marks_set_and_clear():
    assert weightless.mark(None, True) == {weightless.EXTRA_ARGS_KEY: True}
    assert weightless.mark({"a": 1, weightless.EXTRA_ARGS_KEY: True}, False) == {"a": 1}
    assert weightless.mark({weightless.EXTRA_ARGS_KEY: True}, False) is None
    assert weightless.is_marked(SamplingParams(extra_args={"weightless_steer": True}))
    assert not weightless.is_marked(SamplingParams())
    assert not weightless.is_marked(None)


def test_no_steered_name_means_no_model_is_steered(monkeypatch):
    monkeypatch.delenv("WEIGHTLESS_STEER_MODEL")
    assert not weightless.is_steered_model(STEERED)
    assert not weightless.is_steered_model(None)
    params = SamplingParams(extra_args={"a": 1})
    _server(True)._mark_steering(_request(STEERED), params)
    assert params.extra_args == {"a": 1}


def test_a_request_to_the_steered_name_is_marked():
    params = SamplingParams(extra_args={"a": 1})
    _server(True)._mark_steering(_request(STEERED), params)
    assert params.extra_args == {"a": 1, weightless.EXTRA_ARGS_KEY: True}


def test_a_callers_mark_on_the_model_is_cleared():
    params = SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True})
    _server(True)._mark_steering(_request(STOCK), params)
    assert not weightless.is_marked(params)


def test_beam_search_parameters_are_never_marked():
    params = BeamSearchParams(beam_width=2, max_tokens=4)
    _server(True)._mark_steering(_request(STEERED), params)
    assert not hasattr(params, "extra_args") or not params.extra_args


def test_a_response_reports_the_name_it_was_asked_for():
    server = _server(True)
    assert server._served_model_name(_request(STEERED), None) == STEERED
    assert server._served_model_name(_request(STOCK), None) == STOCK
    assert server._served_model_name(_request(None), None) == STOCK
    lora = SimpleNamespace(lora_name="adapter")
    assert server._served_model_name(_request(STEERED), lora) == "adapter"


def test_servers_that_cannot_mark_refuse_the_steered_name():
    refused = asyncio.run(_server(False)._check_model(_request(STEERED)))
    assert refused is not None and refused.error.param == "model"
    assert asyncio.run(_server(False)._check_model(_request(STOCK))) is None
    assert asyncio.run(_server(True)._check_model(_request(STEERED))) is None


def test_beam_search_refuses_the_steered_name():
    server = _server(True)
    beam = _request(STEERED, use_beam_search=True)
    assert asyncio.run(server._check_model(beam)) is not None
    stock = _request(STOCK, use_beam_search=True)
    assert asyncio.run(server._check_model(stock)) is None


def _cached_request(params, cache_salt=None):
    return SimpleNamespace(
        sampling_params=params,
        cache_salt=cache_salt,
        mm_features=[],
        lora_request=None,
        prompt_embeds=None,
    )


def test_a_steered_prefix_is_cached_apart():
    steered = _cached_request(SamplingParams(extra_args={"weightless_steer": True}))
    stock = _cached_request(SamplingParams())
    assert generate_block_hash_extra_keys(stock, 0, 16, 0) == (None, 0)
    keys, _ = generate_block_hash_extra_keys(steered, 0, 16, 0)
    assert keys == (weightless.BLOCK_HASH_KEY,)
    # The first block keys the chain, as a cache salt does.
    assert generate_block_hash_extra_keys(steered, 16, 32, 0) == (None, 0)


def test_no_cache_salt_takes_the_steered_key():
    salted = _cached_request(SamplingParams(), cache_salt="weightless_steer")
    steered = _cached_request(SamplingParams(extra_args={"weightless_steer": True}))
    assert (
        generate_block_hash_extra_keys(salted, 0, 16, 0)[0]
        != generate_block_hash_extra_keys(steered, 0, 16, 0)[0]
    )
class _SteeredDefaultModels:
    lora_requests: dict = {}

    def is_base_model(self, name):
        return name in (STEERED, STOCK)

    def model_name(self, lora_request=None):
        return STEERED if lora_request is None else lora_request.lora_name


def _steered_default_server(serves_steered_model: bool) -> BaseServing:
    server = BaseServing(_SteeredDefaultModels(), model_config=None)
    server.serves_steered_model = serves_steered_model
    server.default_sampling_params = {"temperature": 1.0, "top_p": 1.0}
    return server


def test_default_steered_model_marks_omitted_model_and_clears_explicit_stock():
    server = _steered_default_server(True)
    for req_model in (None, "", STEERED):
        params = SamplingParams(extra_args={"a": 1})
        server._mark_steering(_request(req_model), params)
        assert params.extra_args == {"a": 1, weightless.EXTRA_ARGS_KEY: True}
        assert server._served_model_name(_request(req_model), None) == STEERED

    stock_params = SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True})
    server._mark_steering(_request(STOCK), stock_params)
    assert not weightless.is_marked(stock_params)
    assert server._served_model_name(_request(STOCK), None) == STOCK


def test_default_steered_model_applies_sampling_defaults_and_guards_on_omitted_model(
    monkeypatch,
):
    monkeypatch.setenv(
        "WEIGHTLESS_STEER_GENERATION_DEFAULTS",
        '{"temperature": 0.3, "top_p": 0.95}',
    )
    server = _steered_default_server(True)
    assert server._default_sampling_params_for(_request(None)) == {
        "temperature": 0.3,
        "top_p": 0.95,
    }
    assert server._default_sampling_params_for(_request("")) == {
        "temperature": 0.3,
        "top_p": 0.95,
    }
    assert server._default_sampling_params_for(_request(STOCK)) == {
        "temperature": 1.0,
        "top_p": 1.0,
    }

    no_steer = _steered_default_server(False)
    for req_model in (None, ""):
        refused = asyncio.run(no_steer._check_model(_request(req_model)))
        assert refused is not None and refused.error.param == "model"
        assert STEERED in refused.error.message
        assert "None" not in refused.error.message
    assert asyncio.run(no_steer._check_model(_request(STOCK))) is None

    beam_refused = asyncio.run(
        server._check_model(_request(None, use_beam_search=True))
    )
    assert beam_refused is not None and beam_refused.error.param == "model"
    assert STEERED in beam_refused.error.message
    assert asyncio.run(server._check_model(_request(STOCK, use_beam_search=True))) is None


def test_combined_weightless_lite_predicate_and_disabled_lite_guard(monkeypatch):
    from spark_ds41 import lite

    def _vcfg(raw):
        return SimpleNamespace(additional_config={} if raw is None else {"lite": raw})

    combined = f"{STEERED}-lite"
    assert weightless.combined_lite_model() == combined

    # When lite is disabled, the combined alias is neither steered nor lite.
    lite.configure_from_vllm_config(_vcfg(None))
    assert not weightless.is_steered_model(combined)
    assert not lite.is_lite_model(combined)

    # When both GLP steering and lite are enabled, the combined alias selects both
    # while leaving pure weightless, pure lite, and stock untouched.
    lite.configure_from_vllm_config(
        _vcfg({"enabled": True, "served_model_name": "model-lite"})
    )
    try:
        assert weightless.is_steered_model(combined)
        assert lite.is_lite_model(combined)
        assert weightless.is_steered_model(STEERED)
        assert not lite.is_lite_model(STEERED)
        assert not weightless.is_steered_model("model-lite")
        assert lite.is_lite_model("model-lite")
        assert not weightless.is_steered_model(STOCK)
        assert not lite.is_lite_model(STOCK)

        # Combined KV block-hash extra keys stay disjoint from stock, weightless, and lite.
        comb_req = _cached_request(
            SamplingParams(
                extra_args={
                    weightless.EXTRA_ARGS_KEY: True,
                    lite.EXTRA_ARGS_KEY: True,
                }
            )
        )
        steered_req = _cached_request(
            SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True})
        )
        lite_req = _cached_request(
            SamplingParams(extra_args={lite.EXTRA_ARGS_KEY: True})
        )
        comb_keys, _ = generate_block_hash_extra_keys(comb_req, 0, 16, 0)
        steered_keys, _ = generate_block_hash_extra_keys(steered_req, 0, 16, 0)
        lite_keys, _ = generate_block_hash_extra_keys(lite_req, 0, 16, 0)
        assert comb_keys == (weightless.BLOCK_HASH_KEY, lite.BLOCK_HASH_KEY)
        assert len({comb_keys, steered_keys, lite_keys, None}) == 4
        assert generate_block_hash_extra_keys(comb_req, 16, 32, 0) == (None, 0)

        # Unsetting WEIGHTLESS_STEER_MODEL disables the combined alias on both predicates.
        monkeypatch.delenv("WEIGHTLESS_STEER_MODEL")
        assert weightless.combined_lite_model() is None
        assert not weightless.is_steered_model(combined)
        assert not lite.is_lite_model(combined)
    finally:
        lite.configure_from_vllm_config(_vcfg(None))
