# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point for spark_ds41."""

from __future__ import annotations


def register() -> None:
    """Register Spark DS4.1 loaders and SM120-family model backends with vLLM."""
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        register_quantization_config,
    )
    from vllm.model_executor.model_loader import (
        _LOAD_FORMAT_TO_MODEL_LOADER,
        register_model_loader,
    )
    from vllm.model_executor.models import ModelRegistry

    from spark_ds41 import is_sm120_family
    from spark_ds41.direct_io.direct_loader import DirectModelLoader
    from spark_ds41.model.quant_config import DeepseekV41FP8Config

    if "direct" not in _LOAD_FORMAT_TO_MODEL_LOADER:
        register_model_loader("direct")(DirectModelLoader)
    if "deepseek_v41_fp8" not in QUANTIZATION_METHODS:
        register_quantization_config("deepseek_v41_fp8")(DeepseekV41FP8Config)

    if is_sm120_family():
        from spark_ds41.tilelang.l2_prefetch_base import (
            install_breakable_cudagraph_l2_join,
        )

        install_breakable_cudagraph_l2_join()
        ModelRegistry.register_model(
            "DeepseekV41ForCausalLM",
            "spark_ds41.model.vl_model:DeepseekV41ForCausalLM",
        )
        ModelRegistry.register_model(
            "DSparkDeepseekV4ForCausalLM",
            "spark_ds41.model.dspark:DSparkDeepseekV4ForCausalLM",
        )
