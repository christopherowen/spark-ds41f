# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import pytest
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.dspark.utils import _get_dspark_parallel_config


@dataclass
class _FakeEPLBConfig:
    num_redundant_experts: int = 0
    initial_placement: object = None


@dataclass
class _FakeParallelConfig:
    pipeline_parallel_size: int = 2
    tensor_parallel_size: int = 8
    data_parallel_index: int = 0
    enable_eplb: bool = True
    eplb_config: _FakeEPLBConfig = field(
        default_factory=lambda: _FakeEPLBConfig(num_redundant_experts=32)
    )
    enable_elastic_ep: bool = True

    def __post_init__(self) -> None:
        if not self.enable_eplb and self.eplb_config.num_redundant_experts:
            raise ValueError("redundant experts require EPLB")
        if self.enable_elastic_ep and not self.enable_eplb:
            raise ValueError("elastic EP requires EPLB")


def test_dspark_parallel_config_disables_eplb_atomically():
    target_config = _FakeParallelConfig()
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3", num_hidden_layers=1)
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=draft_model_config,
        draft_enable_eplb=False,
    )

    assert target_config.pipeline_parallel_size == 2
    assert target_config.tensor_parallel_size == 8
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32
    assert target_config.enable_elastic_ep

    assert draft_config is not target_config
    assert draft_config.pipeline_parallel_size == 1
    assert draft_config.tensor_parallel_size == 4
    assert not draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 0
    assert not draft_config.enable_elastic_ep
    assert draft_config.eplb_config is not target_config.eplb_config


@pytest.mark.parametrize("draft_format", [None, "auto", "safetensors"])
def test_dspark_selects_explicit_draft_loader(monkeypatch, draft_format):
    """A CPU-backed draft loader must not inherit target GPU staging buffers."""
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        KernelConfig,
        LoadConfig,
        SpeculativeConfig,
    )
    from vllm.model_executor import model_loader
    from vllm.model_executor.models import utils as model_utils
    from vllm.v1.worker.gpu.spec_decode import utils as spec_utils
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    @dataclass
    class Config:
        speculative_config: object
        parallel_config: object
        kernel_config: object
        attention_config: object
        cache_config: object
        load_config: object
        model_config: object
        quant_config: object | None = None

    target_load = LoadConfig(load_format="instanttensor")
    draft_load = LoadConfig(load_format=draft_format) if draft_format else None
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3", num_hidden_layers=1),
        get_vocab_size=lambda: 32,
    )
    spec = SimpleNamespace(
        draft_model_config=model_config,
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=4),
        attention_backend=None,
        moe_backend=None,
        kv_cache_dtype=None,
        draft_enable_eplb=False,
        resolved_draft_num_redundant_experts=None,
        draft_load_config=draft_load,
        draft_lm_head_quantization=None,
    )
    if hasattr(SpeculativeConfig, "apply_draft_overrides"):
        spec.apply_draft_overrides = partial(
            SpeculativeConfig.apply_draft_overrides, spec
        )
    if hasattr(SpeculativeConfig, "_apply_draft_eplb_override"):
        spec._apply_draft_eplb_override = partial(
            SpeculativeConfig._apply_draft_eplb_override, spec
        )
    if hasattr(SpeculativeConfig, "apply_draft_eplb_overrides"):
        spec.apply_draft_eplb_overrides = partial(
            SpeculativeConfig.apply_draft_eplb_overrides, spec
        )
    config = Config(
        speculative_config=spec,
        parallel_config=_FakeParallelConfig(),
        kernel_config=KernelConfig(),
        attention_config=AttentionConfig(),
        cache_config=CacheConfig(),
        load_config=target_load,
        model_config=model_config,
    )
    target, draft = nn.Module(), nn.Module()
    target.model, draft.model = nn.Module(), nn.Module()
    selected_loaders = []

    def select_loader(load_config):
        selected_loaders.append(load_config)
        return SimpleNamespace(load_model=lambda **kwargs: draft)

    monkeypatch.setattr(model_loader, "get_model_loader", select_loader)
    monkeypatch.setattr(model_utils, "get_draft_quant_config", lambda config: None)
    if hasattr(spec_utils, "get_pp_group"):
        monkeypatch.setattr(
            spec_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1)
        )
    if hasattr(eagle_utils, "get_pp_group"):
        monkeypatch.setattr(
            eagle_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1)
        )
    assert load_dspark_model(target, config) is draft
    assert selected_loaders == [draft_load or target_load]
    assert config.load_config is target_load
    assert config.load_config.load_format == "instanttensor"
