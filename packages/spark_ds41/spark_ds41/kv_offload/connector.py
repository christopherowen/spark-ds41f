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

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingWorkerMetadata,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from spark_ds41.kv_offload.ends import EndsOnDrive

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

    # Bound external hits by the CED prompt replay window before allocation so
    # encoder sliding-window groups keep their loaded boundary block without a
    # post-load rewind past their retained tail.
    pre_capped_for_prefix_replay: bool = True

    # Saved ends on the drive (scheduler role), once the table of ends asks for them.
    _ends: EndsOnDrive | None = None
    _ends_waiting: Callable[[str], bool] | None = None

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
        self._prefix_replay_tokens: int = max(
            (
                getattr(g, "prefix_replay_tokens", 0)
                for g in (getattr(kv_cache_config, "kv_cache_groups", None) or ())
            ),
            default=0,
        )
        block_sizes = [
            int(bs)
            for g in (getattr(kv_cache_config, "kv_cache_groups", None) or ())
            if (bs := getattr(getattr(g, "kv_cache_spec", None), "block_size", 0))
            and int(bs) > 0
        ]
        self._load_alignment_tokens: int = (
            math.lcm(*block_sizes) if block_sizes else 1
        )

        # Every Spark node owns a local NVMe ring file; never suppress writers.
        if self.connector_worker is not None:
            self.connector_worker._is_store_writer = True
        # The step's metadata until its saves are queued (worker role).
        self._unsaved_metadata: KVConnectorMetadata | None = None

    def keep_ends(self, waiting: Callable[[str], bool]) -> EndsOnDrive | None:
        """Give the scheduler's table of saved ends a place on the drive. ``waiting``
        tells whether a request's end, or one of its group's, is being read, until when
        it is not admitted."""
        if self.connector_scheduler is None:
            return None
        from spark_ds41.kv_offload.ends import EndsOnDrive

        self._ends = EndsOnDrive(self.connector_scheduler)
        self._ends_waiting = waiting
        return self._ends

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self._ends_waiting is not None and self._ends_waiting(request.request_id):
            return None, False
        ext_tokens, async_load = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        sched = getattr(self, "connector_scheduler", None)
        cfg = getattr(sched, "config", None)
        if (
            ext_tokens
            and sched is not None
            and not getattr(self, "supports_partial_tail", False)
            and not getattr(cfg, "supports_partial_tail", False)
        ):
            align = self._effective_load_alignment_tokens()
            while (
                ext_tokens
                and align > 1
                and (num_computed_tokens + ext_tokens) % align != 0
            ):
                req_id = request.request_id
                if req_id in getattr(sched, "_current_batch_sync_loads", ()):
                    sched._current_batch_sync_loads.discard(req_id)
                    kv_bpt = int(getattr(cfg, "kv_bytes_per_token", 0) or 0)
                    sched._current_batch_sync_load_bytes = max(
                        0,
                        int(getattr(sched, "_current_batch_sync_load_bytes", 0))
                        - ext_tokens * kv_bpt,
                    )
                aligned_total = ((num_computed_tokens + ext_tokens) // align) * align
                cap_new = max(0, aligned_total - num_computed_tokens)
                if cap_new == 0:
                    req_status = getattr(sched, "_req_status", {}).get(req_id)
                    if req_status is not None and hasattr(sched, "_release_plan"):
                        sched._release_plan(req_status)
                    return 0, False
                ext_tokens, async_load = sched.get_num_new_matched_tokens(
                    request,
                    num_computed_tokens,
                    max_num_new_tokens=cap_new,
                )
        return ext_tokens, async_load

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        meta = super().build_connector_meta(scheduler_output)
        if self._ends is not None:
            meta.ends = self._ends.take()
        return meta

    def has_pending_push_work(self) -> bool:
        return super().has_pending_push_work() or (
            self._ends is not None and self._ends.pending
        )

    def update_connector_output(self, connector_output: Any) -> None:
        super().update_connector_output(connector_output)
        meta = connector_output.kv_connector_worker_meta
        if self._ends is not None and getattr(meta, "ends", None):
            self._ends.answers(meta.ends)

    def reset_cache(self) -> bool | None:
        done = super().reset_cache()
        if self._ends is not None:
            self._ends.reset()
        return done

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        meta = super().build_connector_worker_meta()
        worker = getattr(self.connector_worker, "worker", None)
        done = worker.take_end_results() if worker is not None else {}
        if meta is None and not done:
            return None
        from spark_ds41.kv_offload.ends import WorkerMetadata

        return WorkerMetadata.of(meta, {job: (1, ok) for job, ok in done.items()})

    def _effective_load_alignment_tokens(self) -> int:
        align = int(getattr(self, "_load_alignment_tokens", 1) or 1)
        sched = getattr(self, "connector_scheduler", None)
        cfg = getattr(sched, "config", None)
        cfg_align = int(getattr(cfg, "alignment_tokens", 0) or 0)
        if cfg_align > 0:
            align = math.lcm(align, cfg_align)
        group_cfgs = getattr(cfg, "kv_group_configs", None) or ()
        chunk_sizes = [
            int(tpc)
            for gc in group_cfgs
            if (tpc := getattr(gc, "tokens_per_chunk", 0)) and int(tpc) > 0
        ]
        if chunk_sizes:
            align = math.lcm(align, *chunk_sizes)
        return align

    def _max_loadable_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> int | None:
        parent = getattr(super(), "_max_loadable_tokens", None)
        bound = parent(request, num_computed_tokens) if callable(parent) else None
        prefix_replay = int(getattr(self, "_prefix_replay_tokens", 0) or 0)
        if prefix_replay > 0:
            fixed_prompt = getattr(request, "streaming_queue", None) is None
            replay_end = (
                request.num_prompt_tokens if fixed_prompt else request.num_tokens
            )
            replay_cap = max(0, replay_end - prefix_replay)
            cap_new = max(0, replay_cap - num_computed_tokens)
            bound = cap_new if bound is None else min(bound, cap_new)
        if not getattr(self, "supports_partial_tail", False):
            align = self._effective_load_alignment_tokens()
            if align > 1:
                sched = getattr(self, "connector_scheduler", None)
                has_swa = bool(getattr(sched, "_sliding_window_groups", None))
                if bound is not None:
                    target_end = num_computed_tokens + bound
                    aligned_end = (max(0, target_end) // align) * align
                    bound = max(0, aligned_end - num_computed_tokens)
                elif has_swa:
                    target_end = max(0, int(request.num_tokens) - 1)
                    if target_end % align != 0:
                        aligned_end = (target_end // align) * align
                        bound = max(0, aligned_end - num_computed_tokens)
        return bound

    def get_loaded_kv_cache_group_ids(self, request: Any) -> tuple[int, ...]:
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
                get_offloading_group_ids,
            )
        except ImportError:
            return super().get_loaded_kv_cache_group_ids(request)
        return get_offloading_group_ids(self._kv_cache_config)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        super().handle_preemptions(kv_connector_metadata)
        self._unsaved_metadata = kv_connector_metadata
        ends = getattr(kv_connector_metadata, "ends", None)
        if ends:
            # Nothing of this step has written a block yet, and the blocks of the ends
            # were written by steps before it.
            assert self.connector_worker is not None
            self.connector_worker.worker.begin_end_transfers(ends)

    def wait_for_save(self) -> None:
        super().wait_for_save()
        self._unsaved_metadata = None

    def clear_connector_metadata(self) -> None:
        """Queue the step's saves before its metadata goes, if nothing did yet.

        The non-final pieces of a layer-segmented prefill end here without the
        ``wait_for_save()`` of a whole step. The scheduler counts every save it
        issued as running, so one dropped here would keep its blocks and its
        request forever. Like any save, these are submitted before the next step's
        forward, or earlier when a step is about to reuse their blocks.
        """
        unsaved, self._unsaved_metadata = self._unsaved_metadata, None
        if unsaved is not None and getattr(unsaved, "store_jobs", None):
            assert self.connector_worker is not None
            self.connector_worker.prepare_store_kv(unsaved)
        super().clear_connector_metadata()

    def evict_corrupted_request(self, request: Any) -> int:
        """Evict every offloaded or in-flight NVMe slab for ``request``."""
        return evict_request_from_offload_connector(self, request)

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


def evict_request_from_offload_connector(connector: Any, request: Any) -> int:
    """Drop every offloaded or in-flight KV slab belonging to a faulted request."""
    if connector is None:
        return 0
    sub_connectors = getattr(connector, "_connectors", None)
    if sub_connectors:
        return sum(
            evict_request_from_offload_connector(sub, request)
            for sub in sub_connectors
        )
    sched = getattr(connector, "connector_scheduler", None)
    if (
        sched is None
        and hasattr(connector, "manager")
        and hasattr(connector, "_req_status")
    ):
        sched = connector
    if sched is None:
        return 0
    mgr = getattr(sched, "manager", None)
    invalidate = getattr(mgr, "invalidate_request_keys", None)
    req_id = request.request_id
    req_status = (getattr(sched, "_req_status", None) or {}).get(req_id)
    if req_status is not None:
        req_status.max_offload_tokens = 0
        req_status.load_failed = True
    if not callable(invalidate):
        return 0

    from vllm.v1.kv_offload.base import make_offload_key

    keys: list[Any] = []
    cfg = getattr(sched, "config", None)
    group_configs = getattr(cfg, "kv_group_configs", None) or ()
    block_hashes = tuple(getattr(request, "block_hashes", ()) or ())
    if block_hashes and group_configs:
        for group_cfg in group_configs:
            gid = group_cfg.group_idx
            for bhash in block_hashes:
                keys.append(make_offload_key(bhash, gid))
    if req_status is not None:
        for group_state in getattr(req_status, "group_states", ()) or ():
            keys.extend(getattr(group_state, "offload_keys", ()) or ())
        keys.extend(getattr(req_status, "load_sources", ()) or ())
        job_statuses = getattr(sched, "_job_statuses", None) or {}
        for job_id in getattr(req_status, "transfer_jobs", ()) or ():
            job = job_statuses.get(job_id)
            if job is not None:
                keys.extend(getattr(job, "keys", ()) or ())

    lock_cm = getattr(sched, "_manager_locked", None)
    if callable(lock_cm):
        with lock_cm():
            return int(invalidate(keys, req_id=req_id))
    mgr_lock = getattr(mgr, "lock", None)
    if mgr_lock is not None:
        with mgr_lock:
            return int(invalidate(keys, req_id=req_id))
    return int(invalidate(keys, req_id=req_id))
