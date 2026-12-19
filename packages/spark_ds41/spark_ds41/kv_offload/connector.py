# SPDX-License-Identifier: Apache-2.0
"""vLLM V1 KV connector for DeepSeek-V4.1-Flash Gen5 NVMe offloading on DGX Spark.

Closes the two compatibility gaps in stock ``OffloadingConnector`` with zero
changes to core vLLM:
  1. Declares ``BLHNC`` (block-outermost packed KV layout) required by
     ``DeepseekV41Backend``, instead of stock ``OffloadingConnector``'s
     hardcoded ``LBHNC``.
  2. Forces every rank to act as a local NVMe writer (``_is_store_writer=True``)
     since each DGX Spark node writes to and reads from its own local Gen5 SSD
     with zero cross-node RoCE traffic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

_SPEC_NAME = "SparkNVMeOffloadingSpec"
_SPEC_MODULE = "spark_ds41.kv_offload.spec"


class SparkNVMeKVConnector(OffloadingConnector):
    """Lossless local-NVMe io_uring KV cache offloading connector for DSv4.1."""

    # OffloadingConnector.start_load_kv reads only OffloadingConnectorMetadata
    # block IDs and never inspects attn_metadata, so FULL CUDA-graph decode
    # steps can stay on the fast stage_full_cudagraph_attn path.
    skips_attn_metadata_for_full_cg: bool = True

    # Exact prompt-end local CED tail restoration matches only when every full
    # prompt block is already GPU-resident (0 external NVMe blocks to load),
    # preserving 0-ULP cold-vs-local-hit parity while GPU-evicted prefixes fall
    # through to Gen5 NVMe recall.
    allows_local_ced_prefix_restore: bool = True

    # Transfers copy via cudaMemcpyAsync through a host-pinned bounce ring and
    # never pin or RDMA-register GPU KV pages (no ibv_reg_mr / GPUDirect), so
    # PyTorch CUDA VMM expandable_segments:True is safe on 4 KiB kernels.
    supports_expandable_segments: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is None:
            raise ValueError("SparkNVMeKVConnector requires kv_transfer_config")
        extra = kv_transfer_config.kv_connector_extra_config
        extra.setdefault("spec_name", _SPEC_NAME)
        extra.setdefault("spec_module_path", _SPEC_MODULE)
        extra.setdefault("blocks_per_chunk", 1)
        extra.setdefault("offload_prompt_only", False)

        super().__init__(vllm_config, role, kv_cache_config)

        # Every Spark node owns a local NVMe ring file; never suppress writers.
        if self.connector_worker is not None:
            self.connector_worker._is_store_writer = True

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """Preserve DeepSeek-V4.1's packed block-outermost (BLHNC) layout."""
        del vllm_config
        return "BLHNC"

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """All NVMe transfers run outside the forward pass (pre/post_forward),
        so FULL CUDA graphs stay intact with zero decode-step overhead."""
        del extra_config
        return False
