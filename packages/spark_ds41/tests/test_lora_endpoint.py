# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for spark_ds41.direct_io.lora_endpoint."""

from types import SimpleNamespace

import pytest

from spark_ds41.direct_io import lora_endpoint, weightless
from vllm.sampling_params import SamplingParams

STOCK = "ds41"
STEERED = "ds41-weightless"
LORA = "ds41-lora"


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
