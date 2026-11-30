# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Removed serving choices fail before model construction or GPU work."""

from types import SimpleNamespace

import pytest

from vllm import envs
from vllm.model_executor.models.config import DeepseekV41ForCausalLMConfig

RETIRED = (
    "VLLM_DS41_ENGRAM_OVERLAP",
    "VLLM_DS41_MARKOV_NVFP4",
    "VLLM_DS41_DRAFT_NVFP4_HEAD",
)


@pytest.mark.parametrize("name", RETIRED)
@pytest.mark.parametrize("value", ["0", "1"])
def test_retired_setting_is_rejected_before_model_setup(monkeypatch, name, value):
    for setting in RETIRED:
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        DeepseekV41ForCausalLMConfig.verify_and_update_config(SimpleNamespace())


@pytest.mark.parametrize("name", RETIRED)
def test_retired_setting_is_not_an_environment_option(name):
    assert name not in envs.environment_variables


def test_dspark_uses_the_targets_vocabulary_head(monkeypatch):
    from torch import nn

    from spark_ds41.model import dspark

    monkeypatch.setattr(dspark, "DSparkDeepseekV4Model", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(dspark, "_linear_scale_param_name", lambda *args: "scale")
    monkeypatch.setattr(dspark, "LogitsProcessor", lambda size: SimpleNamespace(size=size))
    hf_config = SimpleNamespace(vocab_size=128, expert_dtype="fp4")
    config = SimpleNamespace(
        quant_config=None,
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_config)
        ),
    )
    draft = dspark.DSparkDeepseekV4ForCausalLM(vllm_config=config)
    assert draft.lm_head is None  # load_dspark_model aliases the target after loading
    assert not draft.has_own_lm_head
    assert draft.checkpoint_weight_name_prefixes == ("mtp.",)


def test_reserve_profile_scratch_sizes_moe_workspace_before_lock():
    import pytest
    import torch
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from spark_ds41.tilelang.moe import (
        MoeExpertsV41Plan,
        workspace_bytes,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for WorkspaceManager reservation test")

    class FakeExperts:
        def __init__(self, plan):
            self._plan = plan
            self.output_dtype = torch.bfloat16
            self.quant_dtype = None
            self.expects_unquantized_inputs = True

        def workspace_dtype(self, in_dtype):
            return in_dtype

        def finalize_weight_and_reduce_impl(self):
            return None

        def workspace_shapes(self, M, N, K, topk, g_exp, l_exp, meta, act):
            nbytes = workspace_bytes(self._plan.workspace_specs(M))
            return (0,), ((nbytes + 1) // 2,), (M, K)

    class FakeImpl(mk.FusedMoEKernelModularImpl):
        def __init__(self, experts):
            self.fused_experts = experts
            self.prepare_finalize = SimpleNamespace(
                allocate_fused_expert_output=lambda *a, **kw: None
            )

    init_workspace_manager(torch.device("cuda:0"), num_ubatches=1, num_lanes=1)
    plan = MoeExpertsV41Plan(num_experts=384, topk=6, hidden=5120, intermediate=1152)
    impl = FakeImpl(FakeExperts(plan))

    class FakeMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(impl=impl))
            self._shared_experts = SimpleNamespace(
                workspace_size=lambda x: x.shape[0] * 5120 * 2
            )
            self.moe_config = SimpleNamespace(
                in_dtype=torch.bfloat16,
                hidden_dim=5120,
                intermediate_size_per_partition=1152,
                experts_per_token=6,
                num_experts=384,
                num_local_experts=384,
                activation=MoEActivation.SILU,
            )

        reserve_profile_scratch = MoERunner.reserve_profile_scratch

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = FakeMoE()

    fake_model = FakeModel()
    fake_runner = SimpleNamespace(
        get_model=lambda: fake_model,
        get_draft_model=lambda: None,
        _draft_workspace_lane=0,
        max_num_tokens=4096,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    GPUModelRunner._reserve_profile_scratch(fake_runner)
    wm = current_workspace_manager()
    wm.lock()
    for rows in (1, 192, 1023, 2047, 4096):
        _, _, buf, _ = impl._allocate_buffers(
            torch.bfloat16,
            torch.device("cuda:0"),
            rows,
            rows,
            1152,
            5120,
            6,
            384,
            384,
            None,
            MoEActivation.SILU,
        )
        assert buf.shape == (rows, 5120)
