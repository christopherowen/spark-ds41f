# SPDX-License-Identifier: Apache-2.0
"""What vLLM's Rust API server is told about the served names, and what the engine does not take from it."""

from types import SimpleNamespace

import pytest

from spark_ds41 import cluster_features, lite
from spark_ds41.direct_io import lora_endpoint, weightless
from spark_ds41.model_variants import model_variants

NAMES = {"weightless": "m-weightless", "lite": "m-lite", "ultra": "m-ultra"}


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", NAMES["weightless"])
    monkeypatch.setenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS", '{"temperature": 0.6, "top_p": 0.95}')
    monkeypatch.setenv("VLLM_DS41_LORA_MODEL", NAMES["ultra"])
    monkeypatch.setenv("VLLM_DS41_LORA_GENERATION_DEFAULTS", '{"temperature": 1.0, "top_k": -1}')
    config = SimpleNamespace(additional_config={"lite": {"enabled": True, "served_model_name": NAMES["lite"]}})
    cluster_features.configure_cluster_features(config)
    yield config
    cluster_features.configure_cluster_features(SimpleNamespace(additional_config=None))


def test_every_served_name_has_its_mark_and_defaults(config):
    settings = lite.get_lite_config(config)
    assert model_variants(config) == {
        NAMES["weightless"]: {
            "mark": weightless.EXTRA_ARGS_KEY,
            "sampling_defaults": {"temperature": 0.6, "top_p": 0.95},
        },
        NAMES["lite"]: {
            "mark": lite.EXTRA_ARGS_KEY,
            "sampling_defaults": settings.generation_defaults_dict,
            "reasoning_effort": settings.reasoning_effort,
        },
        NAMES["ultra"]: {
            "mark": lora_endpoint.EXTRA_ARGS_KEY,
            "sampling_defaults": {"temperature": 1.0, "top_k": 0},
        },
    }


def test_no_names_no_table(monkeypatch):
    monkeypatch.delenv("WEIGHTLESS_STEER_MODEL", raising=False)
    monkeypatch.delenv("VLLM_DS41_LORA_MODEL", raising=False)
    assert model_variants(SimpleNamespace(additional_config={})) == {}


def test_the_engine_hashes_the_prompts_of_marked_requests_itself():
    from vllm import SamplingParams
    from vllm.v1.core.kv_cache_utils import frontend_block_hashes
    from vllm.v1.engine import PrefixHashConfig

    hashing = PrefixHashConfig(hash_algo="sha256", hash_block_size=4, none_hash=b"0", num_lookahead_tokens=0)
    hashes = [b"a", b"b"]

    def taken(extra_args):
        request = SimpleNamespace(
            block_hashes=hashes,
            prompt_token_ids=list(range(8)),
            sampling_params=SamplingParams(extra_args=extra_args),
        )
        return frontend_block_hashes(request, hashing)

    assert taken(None) == hashes
    for module in (weightless, lite, lora_endpoint):
        assert taken({module.EXTRA_ARGS_KEY: True}) is None
