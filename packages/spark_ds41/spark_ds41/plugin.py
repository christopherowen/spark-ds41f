# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point for spark_ds41."""

from __future__ import annotations


def register() -> None:
    """Register Spark DS4.1 loaders and SM120-family model backends with vLLM."""
    from vllm.model_executor.model_loader import (
        _LOAD_FORMAT_TO_MODEL_LOADER,
        register_model_loader,
    )
    from vllm.model_executor.models import ModelRegistry

    from spark_ds41 import is_sm120_family
    from spark_ds41.direct_io.direct_loader import DirectModelLoader

    if "direct" not in _LOAD_FORMAT_TO_MODEL_LOADER:
        register_model_loader("direct")(DirectModelLoader)

    if is_sm120_family():
        ModelRegistry.register_model(
            "DeepseekV41ForCausalLM",
            "spark_ds41.model.vl_model:DeepseekV41ForCausalLM",
        )
        ModelRegistry.register_model(
            "DSparkDeepseekV4ForCausalLM",
            "spark_ds41.model.dspark:DSparkDeepseekV4ForCausalLM",
        )
