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
        ModelRegistry.register_model(
            "DeepseekV41ForCausalLM",
            "spark_ds41.model.vl_model:DeepseekV41ForCausalLM",
        )
        ModelRegistry.register_model(
            "DSparkDeepseekV4ForCausalLM",
            "spark_ds41.model.dspark:DSparkDeepseekV4ForCausalLM",
        )

    from spark_ds41.scheduler.long_chunks import install_in_flight_limit

    install_in_flight_limit()

    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    if "SparkNVMeKVConnector" not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(
            "SparkNVMeKVConnector",
            "spark_ds41.kv_offload.connector",
            "SparkNVMeKVConnector",
        )
    if "SparkNVMeOffloadingSpec" not in OffloadingSpecFactory._registry:
        OffloadingSpecFactory.register_spec(
            "SparkNVMeOffloadingSpec",
            "spark_ds41.kv_offload.spec",
            "SparkNVMeOffloadingSpec",
        )
