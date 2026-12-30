"""DeepSeek-V4.1 model configuration hooks (FP32 head_dtype, TP padding, TileLang enforcement)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

from spark_ds41.cluster_features import (
    configure_cluster_features,
    make_room_for_long_chunks,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig

logger = init_logger(__name__)

_DS41_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLM", "DSparkV41DraftModel"})
_RETIRED_OPTIONS = (
    "VLLM_DS41_ENGRAM_OVERLAP",
    "VLLM_DS41_MARKOV_NVFP4",
    "VLLM_DS41_DRAFT_NVFP4_HEAD",
)


def _is_sm120() -> bool:
    from vllm.platforms import current_platform

    return bool(
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _is_deepseek_v41_sm120(model_config: ModelConfig | None) -> bool:
    if model_config is None or not _is_sm120():
        return False
    arch = getattr(model_config, "architecture", None)
    if arch in _DS41_ARCHITECTURES:
        return True
    hf_cfg = getattr(model_config, "hf_config", None)
    if getattr(hf_cfg, "model_type", None) == "deepseek_v41":
        return True
    hf_text = getattr(model_config, "hf_text_config", None)
    return getattr(hf_text, "model_type", None) == "deepseek_v41"


def update_deepseek_v41_model_config(
    model_config: ModelConfig, *, known_v41: bool = False
) -> None:
    if not (_is_sm120() if known_v41 else _is_deepseek_v41_sm120(model_config)):
        return
    # DeepSeek's reference head computes FP32 logits; a BF16 head rounds
    # them to steps of up to 1/8. An explicit head_dtype override wins.
    if getattr(model_config.hf_config, "head_dtype", None) is None:
        model_config.hf_config.head_dtype = "float32"


def _pad_for_tp(model_config: ModelConfig, tp_size: int) -> None:
    if tp_size <= 1:
        return
    text_config = getattr(
        model_config,
        "hf_text_config",
        getattr(model_config.hf_config, "text_config", model_config.hf_config),
    )
    original_heads = getattr(
        text_config,
        "original_num_attention_heads",
        getattr(text_config, "num_attention_heads", None),
    )
    original_groups = getattr(
        text_config,
        "original_o_groups",
        getattr(text_config, "o_groups", None),
    )
    if original_heads is not None and original_groups:
        if original_heads % original_groups:
            raise ValueError(
                "DeepSeek V4.1 attention heads must be divisible by output groups."
            )
        padded_groups: int | None = round_up(original_groups, tp_size)
        padded_heads: int | None = padded_groups * (original_heads // original_groups)
    else:
        padded_groups = original_groups
        padded_heads = original_heads

    original_moe_intermediate = getattr(
        text_config,
        "original_moe_intermediate_size",
        getattr(text_config, "moe_intermediate_size", None),
    )
    padded_moe_intermediate = (
        round_up(original_moe_intermediate, tp_size * 64)
        if original_moe_intermediate is not None
        else None
    )
    if (
        padded_groups == original_groups
        and padded_moe_intermediate == original_moe_intermediate
    ):
        return

    seen: set[int] = set()
    for cfg in (
        model_config.hf_config,
        getattr(model_config, "hf_text_config", None),
        text_config,
        getattr(model_config, "model_arch_config", None),
    ):
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        cfg_any: Any = cfg
        if padded_groups is not None and padded_groups != original_groups:
            if hasattr(cfg, "num_attention_heads"):
                cfg_any.original_num_attention_heads = original_heads
                cfg.num_attention_heads = padded_heads
            if hasattr(cfg, "o_groups"):
                cfg_any.original_o_groups = original_groups
                cfg.o_groups = padded_groups
        if (
            padded_moe_intermediate is not None
            and padded_moe_intermediate != original_moe_intermediate
            and hasattr(cfg, "moe_intermediate_size")
        ):
            cfg_any.original_moe_intermediate_size = original_moe_intermediate
            cfg.moe_intermediate_size = padded_moe_intermediate

    if hasattr(model_config, "get_model_arch_config"):
        model_config.model_arch_config = model_config.get_model_arch_config()
    if padded_groups is not None and padded_groups != original_groups:
        logger.warning(
            "Padded DeepSeek V4.1 attention for TP%d: heads %d -> %d, "
            "output groups %d -> %d.",
            tp_size,
            original_heads,
            padded_heads,
            original_groups,
            padded_groups,
        )
    if (
        padded_moe_intermediate is not None
        and padded_moe_intermediate != original_moe_intermediate
    ):
        logger.warning(
            "Padded DeepSeek V4.1 MoE intermediate size for TP%d: "
            "%d -> %d (%d per rank).",
            tp_size,
            original_moe_intermediate,
            padded_moe_intermediate,
            padded_moe_intermediate // tp_size,
        )


def update_deepseek_v41_parallel_config(
    model_config: ModelConfig,
    parallel_config: ParallelConfig,
    *,
    known_v41: bool = False,
) -> None:
    if not (_is_sm120() if known_v41 else _is_deepseek_v41_sm120(model_config)):
        return
    _pad_for_tp(model_config, parallel_config.tensor_parallel_size)


def update_deepseek_v41_vllm_config(
    vllm_config: VllmConfig, *, known_v41: bool = False
) -> None:
    model_config = getattr(vllm_config, "model_config", None)
    if not (_is_sm120() if known_v41 else _is_deepseek_v41_sm120(model_config)):
        return
    supplied = [name for name in _RETIRED_OPTIONS if name in os.environ]
    if supplied:
        raise ValueError(
            "DeepSeek V4.1 no longer accepts these retired settings: "
            + ", ".join(supplied)
        )
    configure_cluster_features(vllm_config)

    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    # TileLang's kernels run the whole model, drafter included; explicit
    # per-component backends must name them.
    backend = AttentionBackendEnum.TILELANG
    requested = {"attention backend": vllm_config.attention_config.backend}
    kernel = vllm_config.kernel_config
    components = {
        "linear backend": kernel.linear_backend,
        "MoE backend": kernel.moe_backend,
    }
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is not None:
        requested["speculative attention backend"] = spec.attention_backend
        components["speculative MoE backend"] = spec.moe_backend
    for name, value in requested.items():
        if value not in (None, backend):
            raise ValueError(
                f"DeepSeek V4.1 requires the {backend.name} {name}, "
                f"got {value.name}."
            )
    for name, value in components.items():
        if value not in (None, "auto", "tilelang"):
            raise ValueError(
                f"DeepSeek V4.1 requires the tilelang {name}, got {value}."
            )
    vllm_config.attention_config.backend = backend
    kernel.linear_backend = kernel.moe_backend = "tilelang"
    # Prefill chunks end at absolute multiples of long_prefill_token_threshold
    # (temperature-0 determinism), whatever else the step holds.
    vllm_config.scheduler_config.align_prefill_chunks = True
    make_room_for_long_chunks(vllm_config)

    parallel_config = getattr(vllm_config, "parallel_config", None)
    # vLLM's class for this model declares pipeline support; this one has none.
    stages = getattr(parallel_config, "pipeline_parallel_size", 1)
    if stages != 1:
        raise ValueError(
            "DeepSeek V4.1 runs as one tensor-parallel group without pipeline "
            f"stages: pipeline_parallel_size must be 1, got {stages}."
        )
    if model_config is not None and parallel_config is not None:
        tp_size = parallel_config.tensor_parallel_size
        _pad_for_tp(model_config, tp_size)
        if spec is not None and spec.draft_model_config is not None:
            draft_tp = spec.draft_tensor_parallel_size or tp_size
            update_deepseek_v41_model_config(spec.draft_model_config, known_v41=True)
            _pad_for_tp(spec.draft_model_config, draft_tp)
