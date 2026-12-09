# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for spark_ds41.direct_io.loop_endpoint."""

from types import SimpleNamespace

import pytest

from spark_ds41.direct_io import loop_endpoint, weightless
from vllm.sampling_params import SamplingParams

STOCK = "ds41"
STEERED = "ds41-weightless"
LOOP = "ds41-loop"


@pytest.fixture(autouse=True)
def _loop_env(monkeypatch):
    monkeypatch.setenv("VLLM_DS41_LOOP_MODEL", LOOP)
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", STEERED)
    monkeypatch.delenv("VLLM_DS41_LOOP_GENERATION_DEFAULTS", raising=False)


def test_constants_and_mark_set_and_scrub():
    assert loop_endpoint.EXTRA_ARGS_KEY == "ds41_loop"
    assert loop_endpoint.BLOCK_HASH_KEY == ("ds41_loop",)

    assert loop_endpoint.mark(None, True) == {"ds41_loop": True}
    assert loop_endpoint.mark(None, False) is None
    assert loop_endpoint.mark({"ds41_loop": True}, False) is None
    assert loop_endpoint.mark({"a": 1, "ds41_loop": True}, False) == {"a": 1}

    # Caller input dictionary must not be mutated in place.
    caller_extra = {"user_tag": "x", "ds41_loop": True}
    scrubbed = loop_endpoint.mark(caller_extra, False)
    assert scrubbed == {"user_tag": "x"}
    assert caller_extra == {"user_tag": "x", "ds41_loop": True}

    assert loop_endpoint.is_marked(SamplingParams(extra_args={"ds41_loop": True}))
    assert not loop_endpoint.is_marked(SamplingParams(extra_args={"ds41_loop": False}))
    assert not loop_endpoint.is_marked(SamplingParams())
    assert not loop_endpoint.is_marked(None)


def test_orthogonality_with_weightless():
    both = loop_endpoint.mark(weightless.mark(None, True), True)
    assert both == {"weightless_steer": True, "ds41_loop": True}

    sp_both = SamplingParams(extra_args=both)
    assert loop_endpoint.is_marked(sp_both)
    assert weightless.is_marked(sp_both)

    # Anti-spoofing scrub of loop mark preserves weightless_steer.
    only_weightless = loop_endpoint.mark(both, False)
    assert only_weightless == {"weightless_steer": True}
    assert weightless.is_marked(SamplingParams(extra_args=only_weightless))
    assert not loop_endpoint.is_marked(SamplingParams(extra_args=only_weightless))

    # Scrub of weightless mark preserves ds41_loop.
    only_loop = weightless.mark(both, False)
    assert only_loop == {"ds41_loop": True}
    assert loop_endpoint.is_marked(SamplingParams(extra_args=only_loop))
    assert not weightless.is_marked(SamplingParams(extra_args=only_loop))


def test_loop_model_detection_and_standalone_env_fallback(monkeypatch):
    assert loop_endpoint.loop_model() == LOOP
    assert loop_endpoint.is_loop_model(LOOP)
    assert not loop_endpoint.is_loop_model(STOCK)
    assert not loop_endpoint.is_loop_model(STEERED)
    assert not loop_endpoint.is_loop_model(None)

    # Simulate vllm.envs lacking VLLM_DS41_LOOP_MODEL in standalone tests.
    monkeypatch.setattr(loop_endpoint, "envs", SimpleNamespace())
    assert loop_endpoint.loop_model() == LOOP
    assert loop_endpoint.is_loop_model(LOOP)

    monkeypatch.setenv("VLLM_DS41_LOOP_MODEL", "")
    assert loop_endpoint.loop_model() is None
    assert not loop_endpoint.is_loop_model(LOOP)
    assert not loop_endpoint.is_loop_model("")


def test_generation_and_sampling_defaults(monkeypatch):
    base = {"temperature": 0.6, "top_p": 0.95, "top_k": 40}
    assert loop_endpoint.generation_defaults() == {}
    out_default = loop_endpoint.sampling_defaults(LOOP, base)
    assert out_default is base

    monkeypatch.setenv(
        "VLLM_DS41_LOOP_GENERATION_DEFAULTS",
        '{"temperature": 0.2, "top_k": 16, "min_p": 0.05}',
    )
    assert loop_endpoint.generation_defaults() == {
        "temperature": 0.2,
        "top_k": 16,
        "min_p": 0.05,
    }
    merged = loop_endpoint.sampling_defaults(LOOP, base)
    assert merged == {
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 16,
        "min_p": 0.05,
    }
    assert merged is not base
    # Stock and weightless models do not receive loop generation defaults.
    assert loop_endpoint.sampling_defaults(STOCK, base) == base
    assert loop_endpoint.sampling_defaults(STEERED, base) == base
    assert base == {"temperature": 0.6, "top_p": 0.95, "top_k": 40}


@pytest.mark.parametrize(
    "bad_raw",
    [
        "{bad json",
        "[1, 2, 3]",
        '{"unknown_key": 1.0}',
        '{"temperature": "warm"}',
        '{"temperature": true}',
        '{"top_k": 1.5}',
        '{"top_k": false}',
    ],
)
def test_generation_defaults_rejects_invalid_specs(monkeypatch, bad_raw):
    monkeypatch.setenv("VLLM_DS41_LOOP_GENERATION_DEFAULTS", bad_raw)
    with pytest.raises(ValueError):
        loop_endpoint.generation_defaults()
