# SPDX-License-Identifier: Apache-2.0
"""NVMe OffloadingSpec and LoadStoreSpec for DeepSeek-V4.1-Flash on DGX Spark."""

from __future__ import annotations

import array
import os
import uuid
from typing import TYPE_CHECKING, Any, ClassVar

try:
    import numpy as _np
except ImportError:  # pragma: no cover - host-only Mac unit test fallback
    _np = None  # type: ignore[assignment]

from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
)

if TYPE_CHECKING:
    from spark_ds41.kv_offload.saved_slots import SavedSlots
    from vllm.v1.kv_offload.config import OffloadingConfig

# Zero-knob production defaults tuned for Samsung Gen5 NVMe on DGX Spark:
# - 64 GiB ring file holds ~60 full 1M contexts or ~240 256K sessions per node.
# - 4,096-token minimum prompt gate prevents SSD churn on tiny throwaway prompts.
# - 32 x 1 MiB pinned host bounce ring (32 MiB total) saturates 14.2 GB/s NVMe
#   with zero KV-pool RAM bloat and zero CUDA VMM O_DIRECT restrictions.
DEFAULT_NVME_RING_DIR = "/cache/ds41_kv_nvme"
DEFAULT_NVME_CAPACITY_BYTES = 64 * 1024 * 1024 * 1024  # 64 GiB
DEFAULT_MIN_OFFLOAD_TOKENS = 4096
DEFAULT_BOUNCE_SLOTS = 32
DEFAULT_BOUNCE_SLOT_BYTES = 1024 * 1024  # 1 MiB (fits 4 x 224 KiB slabs)
DEFAULT_READ_QD = 64
DEFAULT_WRITE_QD = 4  # Low write QD protects TP1/TP2 expert_slots read tail latency.
# Former settings, and the only value each has now.
_SETTLED = {
    "offload_prompt_only": False,
    "nvme_verify_crc": True,
    "nvme_eviction_policy": "leaf_first",
    "nvme_defer_stores_during_expert_io": True,
}
PAGE_ALIGN_BYTES = 4096


def align_up(value: int, alignment: int = PAGE_ALIGN_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class NVMeLoadStoreSpec(BlockIDsLoadStoreSpec):
    """Per-transfer NVMe ring slot coordinates passed from scheduler to workers.

    Each entry corresponds 1:1 with the logical block keys of a transfer job:
      - ``block_ids`` (inherited int32 ndarray): ring slab slot index ``[0, num_slots)``
      - ``generations`` (uint64 ndarray): monotonic slab generation counter
      - ``key_hashes`` (uint64 ndarray): low 64 bits of each ``OffloadKey``
      - ``boot_epoch`` (uint64): the stamp the scheduler and every worker share (see
        ``SparkNVMeOffloadingSpec``); mismatches fail closed.
    """

    def __init__(
        self,
        slot_ids: list[int],
        generations: list[int],
        key_hashes: list[int],
        boot_epoch: int,
    ) -> None:
        super().__init__(slot_ids)
        if _np is not None:
            self.generations = _np.asarray(generations, dtype=_np.uint64)
            self.key_hashes = _np.asarray(key_hashes, dtype=_np.uint64)
        else:
            self.generations = array.array("Q", generations)
            self.key_hashes = array.array("Q", key_hashes)
        self.boot_epoch = int(boot_epoch)
        n = len(self.block_ids)
        if not (n == len(self.generations) == len(self.key_hashes)):
            raise ValueError(
                "NVMeLoadStoreSpec length mismatch: "
                f"slots={n} gens={len(self.generations)} "
                f"hashes={len(self.key_hashes)}"
            )

    @property
    def slot_ids(self) -> Any:
        return self.block_ids


class SparkNVMeOffloadingSpec(OffloadingSpec):
    """OffloadingSpec for local-NVMe io_uring KV cache eviction/restoration.

    Every TP rank writes to and reads from its own local Gen5 NVMe ring file
    so zero cross-node network traffic is introduced. The scheduler assigns a
    deterministic ``slot_id`` and ``generation`` for each ``OffloadKey`` and
    verifies completion across every worker rank before marking keys readable.
    """

    supports_canonical_layout: ClassVar[bool] = False
    extra_config_keys: ClassVar[frozenset[str]] = getattr(
        OffloadingSpec, "extra_config_keys", frozenset()
    ) | frozenset(
        {
            "min_offload_tokens",
            "nvme_bounce_slot_bytes",
            "nvme_bounce_slots",
            "nvme_capacity_bytes",
            "nvme_capacity_gb",
            "nvme_defer_stores_during_expert_io",
            "nvme_eviction_policy",
            "nvme_identity_paths",
            "nvme_profile_digest",
            "nvme_read_qd",
            "nvme_ring_dir",
            "nvme_verify_crc",
            "nvme_write_qd",
        }
    )

    def __init__(self, config: OffloadingConfig) -> None:
        super().__init__(config)
        # Override base default (True): offload both prefill and completed decode
        # blocks so mid-decode preemptions recover from NVMe without re-prefill.
        self.offload_prompt_only = False
        for name, only in _SETTLED.items():
            if self.extra_config.get(name, only) != only:
                raise ValueError(
                    f"{name} is {self.extra_config[name]!r}, and this runtime only "
                    f"has {only!r}"
                )
        # Every rank owns its local NVMe SSD; never suppress non-zero writers.
        self.replicated_layout = False

        if self.blocks_per_chunk != 1:
            raise ValueError(
                "SparkNVMeOffloadingSpec requires blocks_per_chunk=1 so every "
                "DSv4.1 packed block (222.5 KiB) maps 1:1 to one 224 KiB NVMe slab "
                f"(got blocks_per_chunk={self.blocks_per_chunk})."
            )

        self.ring_dir: str = str(
            self.extra_config.get("nvme_ring_dir", DEFAULT_NVME_RING_DIR)
        )
        if "nvme_capacity_gb" in self.extra_config:
            self.capacity_bytes: int = int(
                float(self.extra_config["nvme_capacity_gb"]) * (1024**3)
            )
        else:
            self.capacity_bytes = int(
                self.extra_config.get(
                    "nvme_capacity_bytes", DEFAULT_NVME_CAPACITY_BYTES
                )
            )
        if self.capacity_bytes <= 0:
            raise ValueError(
                f"nvme_capacity_bytes must be positive, got {self.capacity_bytes}"
            )

        self.min_offload_tokens: int = int(
            self.extra_config.get("min_offload_tokens", DEFAULT_MIN_OFFLOAD_TOKENS)
        )
        if self.min_offload_tokens < 0:
            raise ValueError(
                f"min_offload_tokens must be >= 0, got {self.min_offload_tokens}"
            )

        self.bounce_slots: int = int(
            self.extra_config.get("nvme_bounce_slots", DEFAULT_BOUNCE_SLOTS)
        )
        self.bounce_slot_bytes: int = align_up(
            int(
                self.extra_config.get(
                    "nvme_bounce_slot_bytes", DEFAULT_BOUNCE_SLOT_BYTES
                )
            ),
            PAGE_ALIGN_BYTES,
        )
        self.read_qd: int = int(
            self.extra_config.get("nvme_read_qd", DEFAULT_READ_QD)
        )
        self.write_qd: int = int(
            self.extra_config.get("nvme_write_qd", DEFAULT_WRITE_QD)
        )

        # Worker block stride is sized by the largest stage block in config.
        bytes_per_block = int(config.worker_kv_bytes_per_block)
        if bytes_per_block <= 0:
            raise ValueError(
                "SparkNVMeOffloadingSpec requires worker_kv_bytes_per_block > 0, "
                f"got {bytes_per_block}"
            )
        self.slab_bytes: int = align_up(bytes_per_block, PAGE_ALIGN_BYTES)
        # Ensure at least 64 bytes of trailing metadata room in every 4 KiB-aligned slab.
        if self.slab_bytes - bytes_per_block < 64:
            self.slab_bytes += PAGE_ALIGN_BYTES
        self.num_slots: int = self.capacity_bytes // self.slab_bytes
        if self.num_slots < 64:
            raise ValueError(
                f"NVMe ring capacity ({self.capacity_bytes} B) holds only "
                f"{self.num_slots} slabs of {self.slab_bytes} B; need at least 64."
            )

        # The stamp in every block's label. The recipe's digest of the profile gives every
        # rank and every boot of that profile the same one, so blocks outlive a restart.
        # Without it (vLLM started by hand), the stamp is engine_id's: vLLM shares it
        # between the ranks and draws a new one each boot, so nothing old is readable.
        self.profile_digest: str | None = self.extra_config.get("nvme_profile_digest")
        self.identity_paths: list[str] = list(
            self.extra_config.get("nvme_identity_paths", ())
        )
        self.boot_epoch: int = (
            uuid.uuid5(
                uuid.NAMESPACE_OID,
                f"spark-nvme-kv:{self.profile_digest or config.engine_id}",
            ).int
            & 0xFFFFFFFFFFFFFFFF
        )

        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    def get_ring_file_path(self, rank: int | None = None) -> str:
        r = self.config.parallel.rank if rank is None else int(rank)
        return os.path.join(self.ring_dir, f"kv_ring_r{r}.bin")

    def get_saved_slots(self) -> SavedSlots | None:
        """The scheduler's file of what the ring holds, when blocks outlive a restart."""
        if not self.profile_digest:
            return None
        from spark_ds41.kv_offload.saved_slots import (
            FILE_NAME,
            SavedSlots,
            identity_digest,
        )

        return SavedSlots(
            os.path.join(self.ring_dir, FILE_NAME),
            num_slots=self.num_slots,
            slab_bytes=self.slab_bytes,
            identity=identity_digest(self.profile_digest, self.identity_paths),
        )

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager

            self._manager = SparkNVMeOffloadingManager(
                num_slots=self.num_slots,
                slab_bytes=self.slab_bytes,
                boot_epoch=self.boot_epoch,
                min_offload_tokens=self.min_offload_tokens,
                ring_dir=self.ring_dir,
                capacity_bytes=self.capacity_bytes,
                saved=self.get_saved_slots(),
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

            self._worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=self.get_ring_file_path(),
                num_slots=self.num_slots,
                boot_epoch=self.boot_epoch,
                bounce_slots=self.bounce_slots,
                bounce_slot_bytes=self.bounce_slot_bytes,
                read_qd=self.read_qd,
                write_qd=self.write_qd,
            )
        return self._worker

    @classmethod
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        del extra_config
        return ("nvme_ring_dir", "nvme_capacity_bytes", "nvme_num_slots")
