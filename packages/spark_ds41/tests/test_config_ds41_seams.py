# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration validation seams for DeepSeek-V4.1, SWA block geometry, MoE backend defaults, DSpark adaptive verification / copy drafts, and Engram."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

import vllm.config.vllm as vllm_config_module
import vllm.envs as envs
from spark_ds41.model import config as ds41_config
from vllm.config import CacheConfig, CompilationConfig, ParallelConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.engram import EngramConfig
from vllm.config.kernel import KernelConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.config.speculative import CopyDraftsConfig, SpeculativeConfig


@pytest.mark.parametrize("swa_size,prefix_unit", [(None, 256), (32, 64), (128, 96)])
def test_swa_page_size_rejects_incompatible_prefix_matching(swa_size, prefix_unit):
    config = SimpleNamespace(
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        speculative_config=None,
        cache_config=CacheConfig(
            swa_block_size=swa_size, prefix_match_unit=prefix_unit
        ),
    )
    with pytest.raises(ValueError, match="must be divisible by --prefix-match-unit"):
        VllmConfig.validate_swa_block_size(config)
    config.cache_config.prefix_match_unit = 32
    VllmConfig.validate_swa_block_size(config)


def test_swa_page_size_is_scoped_to_v41_target_and_draft():
    target = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
    draft = SimpleNamespace(architecture="DSparkV41DraftModel")
    config = SimpleNamespace(
        model_config=draft,
        speculative_config=SimpleNamespace(
            target_model_config=target, draft_model_config=draft
        ),
        cache_config=CacheConfig(swa_block_size=128, prefix_match_unit=32),
    )
    VllmConfig.validate_swa_block_size(config)
    target.architecture = "DeepseekV4ForCausalLM"
    with pytest.raises(ValueError, match="only supported by native DeepSeek V4.1"):
        VllmConfig.validate_swa_block_size(config)
    config.cache_config.swa_block_size = None
    VllmConfig.validate_swa_block_size(config)


@pytest.mark.parametrize(
    "main,swa,expected,warning",
    [
        (None, None, (256, 128), False),
        (256, 128, (256, 128), False),
        (128, 64, (128, 64), False),
        (128, None, (128, 128), True),
        (128, 128, (128, 128), True),
        (256, 64, (256, 64), True),
        (256, 32, (256, 32), True),
    ],
)
def test_swa_geometry_defaults_and_capacity_warning(main, swa, expected, warning):
    config = SimpleNamespace(
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        speculative_config=None,
        cache_config=CacheConfig(
            block_size=main, swa_block_size=swa, prefix_match_unit=32
        ),
    )
    with patch.object(vllm_config_module.logger, "warning_once") as warn:
        VllmConfig.validate_swa_block_size(config)
    assert config.cache_config.block_size == expected[0]
    assert (config.cache_config.swa_block_size or 128) == expected[1]
    assert config.cache_config.swa_block_size == swa
    assert config.cache_config.user_specified_block_size == (main is not None)
    if warning:
        warn.assert_called_once()
        message, *sizes = warn.call_args.args
        assert tuple(sizes) == expected
        assert "--block-size 256 --swa-block-size 128" in message
        assert "--block-size 128 --swa-block-size 64" in message
    else:
        warn.assert_not_called()


@pytest.mark.parametrize(
    "configured,expected",
    [
        (None, "auto"),
        ("tilelang", "tilelang"),
        ("FLASHINFER-CUTLASS", "flashinfer_cutlass"),
    ],
)
def test_moe_backend_deployment_default(monkeypatch, configured, expected):
    monkeypatch.delenv("VLLM_DEFAULT_MOE_BACKEND", raising=False)
    if configured is not None:
        monkeypatch.setenv("VLLM_DEFAULT_MOE_BACKEND", configured)
    assert KernelConfig().moe_backend == expected


@pytest.mark.parametrize(
    "backend", ["auto", "tilelang", "flashinfer_cutlass"]
)
def test_explicit_moe_backend_overrides_deployment_default(monkeypatch, backend):
    monkeypatch.setenv("VLLM_DEFAULT_MOE_BACKEND", "flashinfer_cutlass")
    assert KernelConfig(moe_backend=backend).moe_backend == backend


def test_invalid_moe_backend_deployment_default_fails_validation(monkeypatch):
    monkeypatch.setenv("VLLM_DEFAULT_MOE_BACKEND", "not_a_backend")
    with pytest.raises(ValidationError, match="moe_backend"):
        KernelConfig()


@pytest.mark.parametrize(
    "graph_mode",
    [
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
    ],
)
def test_adaptive_verification_allows_all_cudagraph_modes(graph_mode):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(enable_adaptive_verification=True),
        lora_config=None,
        compilation_config=CompilationConfig(cudagraph_mode=graph_mode),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        kv_transfer_config=None,
    )
    VllmConfig._validate_adaptive_verification(config)


@pytest.mark.parametrize(
    ("value", "expected"), [(None, True), ("0", False), ("1", True)]
)
def test_engram_cpu_offload_environment_default(monkeypatch, value, expected):
    monkeypatch.delenv("VLLM_PLE_CPU_OFFLOAD", raising=False)
    if value is not None:
        monkeypatch.setenv("VLLM_PLE_CPU_OFFLOAD", value)
    assert EngramConfig().cpu_offload is expected
    assert EngramConfig(cpu_offload=False).cpu_offload is False
    assert EngramConfig(cpu_offload=True).cpu_offload is True


def test_engram_table_memory_and_disk_resident_scales_validation(monkeypatch):
    from vllm.model_executor.model_loader import weight_utils
    from vllm.platforms import current_platform

    with pytest.raises(ValidationError, match="disk_resident_scales was removed"):
        EngramConfig(disk_resident_scales=True)

    cfg = EngramConfig(table_memory="ram", projection_tp=True)
    assert cfg.table_memory == "ram"
    assert cfg.projection_tp is True

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model_config = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=SimpleNamespace(
            engram_layer_ids=[2],
            engram_num_embeddings=[1024],
        ),
    )
    monkeypatch.setattr(weight_utils, "_get_available_ram_bytes", lambda: 1 << 30)
    with pytest.raises(ValueError, match="Insufficient RAM for table_memory='ram'"):
        cfg.verify_model_config(model_config, tp_size=3)

    monkeypatch.setattr(weight_utils, "_get_available_ram_bytes", lambda: 16 << 30)
    cfg.verify_model_config(model_config, tp_size=3)


def test_dspark_adaptive_verification_tuning_and_copy_drafts_validation():
    with pytest.raises(ValidationError, match="requires DSpark adaptive verification"):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=4,
            adaptive_verification_row_cost=0.05,
        )

    copy_cfg = CopyDraftsConfig()
    assert copy_cfg.levels() == (16, 32, 64, 128, 256)
    assert copy_cfg.max_drafts == 16
    assert copy_cfg.initial_drafts == 8
    assert copy_cfg.compute_hash()


def test_vllm_config_copy_drafts_widens_batched_tokens_and_cudagraph_sizes():
    scheduler = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=4096 + 4 * 5,
        max_num_scheduled_tokens=4096 + 4 * 5,
        max_model_len=8192,
        is_encoder_decoder=False,
        long_prefill_token_threshold=4096,
        align_prefill_chunks=True,
    )
    compilation = CompilationConfig(
        cudagraph_capture_sizes=[5, 10, 15, 20],
        max_cudagraph_capture_size=20,
    )
    dummy = SimpleNamespace(
        scheduler_config=scheduler,
        compilation_config=compilation,
        uniform_decode_query_len=5,
        max_decode_rows=32,
    )

    VllmConfig._fit_copy_decode_rows(dummy)
    assert scheduler.max_num_batched_tokens == 4096 + 32
    assert scheduler.max_num_scheduled_tokens == 4096 + 32

    VllmConfig._fit_copy_capture_sizes(dummy)
    assert compilation.max_cudagraph_capture_size == 32
    assert compilation.max_decode_cudagraph_capture_tokens == 32
    assert compilation.cudagraph_capture_sizes == [5, 10, 15, 20, 24, 32]


def test_vllm_config_copy_drafts_clamps_cudagraph_widening_to_one_shot_capacity(
    monkeypatch,
):
    import torch

    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    monkeypatch.setenv("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES", "2097152")

    model = SimpleNamespace(get_hidden_size=lambda: 5120, dtype=torch.bfloat16)

    def _run(tp_size: int, max_seqs: int, max_decode_rows: int) -> CompilationConfig:
        uniform = max_seqs * 6
        compilation = CompilationConfig(
            cudagraph_capture_sizes=[1, 8, 32, 64, 128, uniform],
            max_cudagraph_capture_size=uniform,
        )
        cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
            compilation_config=compilation,
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            model_config=model,
            uniform_decode_query_len=6,
            max_decode_rows=max_decode_rows,
        )
        cfg._one_shot_collective_max_rows = (
            lambda: VllmConfig._one_shot_collective_max_rows(cfg)
        )
        VllmConfig._fit_copy_capture_sizes(cfg)
        return compilation

    # TP4 at 2 MiB (204 rows): 192 -> 217 clamps to 204 ([..., 192, 200, 204]).
    c_tp4 = _run(tp_size=4, max_seqs=32, max_decode_rows=217)
    assert c_tp4.max_cudagraph_capture_size == 204
    assert c_tp4.max_decode_cudagraph_capture_tokens == 204
    assert c_tp4.cudagraph_capture_sizes[-3:] == [192, 200, 204]

    # TP8 at 2 MiB (padded multiple of 8 <= 204 is 200 rows): clamps to 200 without duplicates.
    c_tp8 = _run(tp_size=8, max_seqs=32, max_decode_rows=217)
    assert c_tp8.max_cudagraph_capture_size == 200
    assert c_tp8.cudagraph_capture_sizes[-2:] == [192, 200]

    # TP1 (local, no multi-node one-shot ceiling): widens to full max_decode_rows.
    c_tp1 = _run(tp_size=1, max_seqs=4, max_decode_rows=39)
    assert c_tp1.max_cudagraph_capture_size == 39

    # 4 MiB one-shot capacity (408 rows on TP4 >= 217): widens to full 217.
    monkeypatch.setenv("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES", "4MB")
    c_4mb = _run(tp_size=4, max_seqs=32, max_decode_rows=217)
    assert c_4mb.max_cudagraph_capture_size == 217
    assert c_4mb.cudagraph_capture_sizes[-5:] == [192, 200, 208, 216, 217]


@pytest.mark.parametrize(
    "retired_var",
    [
        "VLLM_DS41_ENGRAM_OVERLAP",
        "VLLM_DS41_MARKOV_NVFP4",
        "VLLM_DS41_DRAFT_NVFP4_HEAD",
    ],
)
def test_deepseek_v41_rejects_retired_env_options_and_sets_fp32_head_dtype(
    monkeypatch, retired_var
):
    monkeypatch.setattr(ds41_config, "_is_sm120", lambda: True)

    hf_cfg = SimpleNamespace(head_dtype=None)
    model_cfg = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
    )
    ds41_config.update_deepseek_v41_model_config(model_cfg)
    assert hf_cfg.head_dtype == "float32"

    explicit_hf_cfg = SimpleNamespace(head_dtype="bfloat16")
    explicit_model_cfg = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_config=explicit_hf_cfg,
        hf_text_config=explicit_hf_cfg,
    )
    ds41_config.update_deepseek_v41_model_config(explicit_model_cfg)
    assert explicit_hf_cfg.head_dtype == "bfloat16"

    vllm_cfg = SimpleNamespace(
        model_config=model_cfg,
        attention_config=SimpleNamespace(backend=None),
        kernel_config=SimpleNamespace(linear_backend="auto", moe_backend="auto"),
        scheduler_config=SimpleNamespace(align_prefill_chunks=False),
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        speculative_config=None,
    )
    monkeypatch.setenv(retired_var, "1")
    with pytest.raises(ValueError, match="no longer accepts these retired settings"):
        ds41_config.update_deepseek_v41_vllm_config(vllm_cfg)
