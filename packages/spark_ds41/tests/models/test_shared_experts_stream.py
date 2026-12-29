# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for per-device shared-experts overlap stream caching."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import spark_ds41.model.moe as ds41_moe


class _FakeStream:
    def __init__(self, device=None, priority: int = 0) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", 0)
        )
        self.priority = priority


class _FakeExpertsModule(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.routed_experts = SimpleNamespace(local_num_experts=64)
        self._shared_experts = SimpleNamespace(
            _stream=_FakeStream(device=device, priority=0)
        )


def test_shared_experts_high_priority_stream_caches_one_stream_per_device(
    monkeypatch,
) -> None:
    """All MoE layers on the same CUDA device share one ``priority=-1`` stream
    (including indexless ``cuda`` and ``None``), while distinct devices receive
    distinct streams."""
    created: list[_FakeStream] = []

    def fake_stream_ctor(device=None, priority: int = 0) -> _FakeStream:
        s = _FakeStream(device=device, priority=priority)
        created.append(s)
        return s

    monkeypatch.setattr(ds41_moe, "_SHARED_EXPERTS_HI_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", fake_stream_ctor)

    # Simulate 41 MoE layers (40 target + 1 draft) initializing on cuda:0.
    layer_streams = [
        ds41_moe._shared_experts_high_priority_stream(torch.device("cuda", 0))
        for _ in range(41)
    ]
    assert len(created) == 1
    assert created[0].device == torch.device("cuda", 0)
    assert created[0].priority == -1
    assert all(s is created[0] for s in layer_streams)

    # Indexless "cuda" and None normalize to current_device() (cuda:0) and hit cache.
    assert (
        ds41_moe._shared_experts_high_priority_stream(torch.device("cuda"))
        is created[0]
    )
    assert ds41_moe._shared_experts_high_priority_stream("cuda") is created[0]
    assert ds41_moe._shared_experts_high_priority_stream(None) is created[0]
    assert len(created) == 1

    # A second device gets its own cached high-priority stream.
    dev1_stream = ds41_moe._shared_experts_high_priority_stream(
        torch.device("cuda", 1)
    )
    assert dev1_stream is not created[0]
    assert dev1_stream.device == torch.device("cuda", 1)
    assert dev1_stream.priority == -1
    assert ds41_moe._shared_experts_high_priority_stream("cuda:1") is dev1_stream
    assert len(created) == 2


def test_deepseek_v4_moe_reuses_cached_shared_experts_stream(monkeypatch) -> None:
    """Two ``DeepseekV4MoE`` instances bind the identical cached high-priority
    stream onto ``experts._shared_experts._stream`` instead of allocating one
    stream per layer."""
    created: list[_FakeStream] = []

    def fake_stream_ctor(device=None, priority: int = 0) -> _FakeStream:
        s = _FakeStream(device=device, priority=priority)
        created.append(s)
        return s

    monkeypatch.setattr(ds41_moe, "_SHARED_EXPERTS_HI_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", fake_stream_ctor)
    monkeypatch.setattr(ds41_moe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        ds41_moe,
        "FusedMoEFactory",
        lambda **kwargs: _FakeExpertsModule(torch.device("cuda", 0)),
    )

    def make_stub_moe(layer_idx: int) -> ds41_moe.DeepseekV4MoE:
        moe = ds41_moe.DeepseekV4MoE.__new__(ds41_moe.DeepseekV4MoE)
        nn.Module.__init__(moe)
        moe.routed_scaling_factor = 1.0
        moe.n_routed_experts = 256
        moe.n_activated_experts = 8
        moe.router_cls = None
        moe.shared_experts = None
        moe.scoring_func = "sigmoid"
        moe.gate = SimpleNamespace(
            e_score_correction_bias=None,
            tid2eid=None,
            bias_vl=None,
        )
        moe.image_sentinel_lo = None
        moe.swiglu_limit = None
        moe.use_sequence_parallel = False
        moe.tp_size = 1
        cfg = SimpleNamespace(
            hidden_size=5120,
            moe_intermediate_size=1536,
            n_shared_experts=1,
            norm_topk_prob=True,
        )
        vllm_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_eplb=False,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            )
        )
        moe._init_fused_moe_experts(
            vllm_config=vllm_cfg,
            config=cfg,
            quant_config=None,
            prefix=f"model.layers.{layer_idx}.mlp",
        )
        return moe

    moe0 = make_stub_moe(0)
    moe1 = make_stub_moe(1)
    assert len(created) == 1
    assert moe0.experts._shared_experts._stream is created[0]
    assert moe1.experts._shared_experts._stream is created[0]
    assert moe0.experts._shared_experts._stream.priority == -1


@pytest.mark.parametrize(
    "decode_tokens, recording, expected",
    [((0, 0), False, True), ((0, 3), False, False), ((), False, False), ((0, 0), True, False)],
)
def test_a_step_without_answering_rows_is_a_prompt_alone(
    monkeypatch, decode_tokens, recording, expected
) -> None:
    """Every layer of a step gets one answer from its attention metadata: a prompt alone
    has no decode rows. While a graph is recorded no step counts as one."""
    metadata = {
        f"layers.{i}": SimpleNamespace(num_decode_tokens=n) for i, n in enumerate(decode_tokens)
    }
    context = SimpleNamespace(attn_metadata=metadata)
    monkeypatch.setattr(ds41_moe, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(ds41_moe, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording)
    assert ds41_moe.step_is_prompt_only() is expected
    if not recording:
        metadata.clear()  # the next layers do not ask the metadata again
        assert ds41_moe.step_is_prompt_only() is expected
    monkeypatch.setattr(ds41_moe, "is_forward_context_available", lambda: False)
    assert ds41_moe.step_is_prompt_only() is False
