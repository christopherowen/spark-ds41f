# SPDX-License-Identifier: Apache-2.0
"""Gen5 NVMe io_uring KV cache offloading for DeepSeek-V4.1-Flash on DGX Spark."""

from spark_ds41.kv_offload.connector import SparkNVMeKVConnector
from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager
from spark_ds41.kv_offload.slot_table import FlatSessionTable, FlatSlotLRUTable
from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool
from spark_ds41.kv_offload.spec import NVMeLoadStoreSpec, SparkNVMeOffloadingSpec
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

__all__ = [
    "FlatSessionTable",
    "FlatSlotLRUTable",
    "GlobalSparseKVPool",
    "NVMeLoadStoreSpec",
    "SparkNVMeKVConnector",
    "SparkNVMeOffloadingManager",
    "SparkNVMeOffloadingSpec",
    "SparkNVMeOffloadingWorker",
]
