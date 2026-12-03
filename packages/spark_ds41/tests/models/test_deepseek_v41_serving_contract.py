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
    import torch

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


@pytest.mark.parametrize("single_pp,expect_own_embed", [(True, True), (False, False)])
def test_dspark_owns_embed_tokens_inside_single_pp_stage(
    monkeypatch, single_pp, expect_own_embed
):
    from torch import nn
    import torch

    from spark_ds41.model import dspark

    created_embeds: list[tuple[int, int]] = []

    class FakeEmbed(nn.Module):
        def __init__(self, vocab_size, hidden_size, **kwargs):
            super().__init__()
            created_embeds.append((vocab_size, hidden_size))

    class FakeLayer(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.attn = SimpleNamespace(compress_ratio=0)
            self.ffn = SimpleNamespace(experts=SimpleNamespace(router=None))

    class FakeMarkovHead(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.markov_w2 = SimpleNamespace()

    current_cfg = SimpleNamespace(
        quant_config=None,
        kernel_config=SimpleNamespace(linear_backend="native"),
    )
    monkeypatch.setattr(dspark, "in_single_pp_stage", lambda: single_pp)
    monkeypatch.setattr(
        dspark,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=1, is_first_rank=True),
    )
    monkeypatch.setattr(dspark, "VocabParallelEmbedding", FakeEmbed)
    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(dspark, "get_current_vllm_config", lambda: current_cfg)
    monkeypatch.setattr(dspark, "ReplicatedLinear", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(dspark.kernels, "rms_norm", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(dspark, "DeepseekV4DecoderLayer", FakeLayer)
    monkeypatch.setattr(dspark, "DSparkMarkovHead", FakeMarkovHead)
    monkeypatch.setattr(dspark, "_linear_scale_param_name", lambda *args: "scale")
    monkeypatch.setattr(dspark, "LogitsProcessor", lambda size: SimpleNamespace(size=size))

    hf_config = SimpleNamespace(
        vocab_size=128,
        hidden_size=128,
        hc_mult=4,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        n_mtp_layers=1,
        num_hidden_layers=4,
        dspark_target_layer_ids=(1, 2, 3),
        dspark_markov_rank=16,
        enable_confidence_head=False,
        expert_dtype="fp4",
    )
    config = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(hf_config=hf_config, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_config),
            eagle_aux_hidden_state_layer_ids=[1, 2, 3],
            num_speculative_tokens=3,
        ),
    )
    draft = dspark.DSparkDeepseekV4ForCausalLM(vllm_config=config)
    if expect_own_embed:
        assert created_embeds == [(128, 128)]
        assert draft.has_own_embed_tokens is True
        assert draft.checkpoint_weight_name_prefixes == ("mtp.", "embed.")
        assert draft._remap_dspark_name("embed.weight") == "model.embed_tokens.weight"
    else:
        assert created_embeds == []
        assert draft.has_own_embed_tokens is False
        assert draft.checkpoint_weight_name_prefixes == ("mtp.",)
        assert draft._remap_dspark_name("embed.weight") is None


def test_declare_modules_skips_stage_missing_layer():
    from torch import nn
    from vllm.model_executor.models.utils import StageMissingLayer

    from spark_ds41.tilelang import prepare

    called: list[str] = []

    class DummyTower(nn.Module):
        def declare_kernels(self) -> None:
            called.append("tower")

    class DummyActive(nn.Module):
        def declare_kernels(self) -> None:
            called.append("active")

    class DummyRoot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = StageMissingLayer("image_tower", DummyTower())
            self.active = DummyActive()

    prepare.declare_modules(DummyRoot())
    assert called == ["active"]


def test_align_prefill_chunks_disables_pp_microbatch_cap():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from spark_ds41.model.config import update_deepseek_v41_vllm_config

    vllm_config = SimpleNamespace(
        model_config=None,
        attention_config=SimpleNamespace(backend=AttentionBackendEnum.TILELANG),
        kernel_config=SimpleNamespace(linear_backend="tilelang", moe_backend="tilelang"),
        scheduler_config=SimpleNamespace(
            align_prefill_chunks=False,
            pp_microbatch_min_tokens=4096,
        ),
        speculative_config=None,
        parallel_config=None,
    )
    update_deepseek_v41_vllm_config(vllm_config, known_v41=True)
    assert vllm_config.scheduler_config.align_prefill_chunks is True
    assert vllm_config.scheduler_config.pp_microbatch_min_tokens == 0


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
