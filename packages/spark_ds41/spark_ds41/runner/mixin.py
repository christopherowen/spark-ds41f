# SPDX-License-Identifier: Apache-2.0
"""Spark GB10 GPUModelRunner mixin: step-kernel declarations, engine_grid,
sharded/greedy TileLang verification, and sink decoding helpers."""

from __future__ import annotations

import gc
import inspect
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from spark_ds41.runner.step_kernels import (
    dead_rows_enabled,
    declare_block_table_kernels,
    declare_input_batch_kernels,
    declare_staged_write_kernels,
    declare_zero_kv_blocks_kernel,
    register_drafting_warmups,
    register_input_batch_warmups,
    select_kernel_block_sizes,
)
from spark_ds41.sampling import tilelang_inputs
from spark_ds41.sampling.gpu_sink import SinkAlternates, SinkSampler, SinkStepOutput
from spark_ds41.sampling.greedy_verification import (
    greedy_rejection_sample,
    greedy_rejection_sample_fused,
    register_coupled_verification_warmups,
    register_greedy_verification_warmups,
    register_sampled_verification_warmups,
    sample_tokens_and_alternates_from_shards,
    sample_tokens_from_shards,
    sampled_rejection_sample_and_alternates_from_shards,
    sampled_rejection_sample_from_shards,
    vocab_parallel_coupled_pairs,
    vocab_parallel_coupled_pairs_from_head,
    vocab_parallel_pairs,
    vocab_parallel_pairs_from_head,
    vocab_parallel_topk_from_head,
)
from spark_ds41.sampling.sink import (
    NUM_SINK_EVENT_FIELDS,
    RUNAWAY_RESIDUAL_THRESHOLD,
    SinkConfig,
)
from spark_ds41.sampling.tilelang_inputs import logits_rows
from vllm import envs
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    get_block_table_width,
)
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.cudagraph_utils import (
    _init_minimal_kv_cache_for_profiling,
    _teardown_profiling_state,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from spark_ds41.sampling.rejection_sampler import (
    RejectionSampler as SparkRejectionSampler,
)
from spark_ds41.spec_decode.dflash import DFlashSpeculator, DraftBlockTableLayout
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace
from vllm.v1.worker.workspace import current_workspace_manager, use_workspace_lane

logger = init_logger(__name__)


class SparkModelRunnerMixin:
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_needs = cls.__dict__.get("needs_cudagraph_capture")
        if callable(orig_needs) and not getattr(orig_needs, "_spark_wrapped", False):

            def _wrapped_needs_cudagraph_capture(self) -> bool:
                return bool(
                    orig_needs(self)
                    or SparkModelRunnerMixin._speculator_needs_cudagraph_capture(self)
                )

            _wrapped_needs_cudagraph_capture._spark_wrapped = True  # type: ignore[attr-defined]
            cls.needs_cudagraph_capture = _wrapped_needs_cudagraph_capture  # type: ignore[assignment]

        orig_capture = cls.__dict__.get("capture_model")
        if callable(orig_capture) and not getattr(orig_capture, "_spark_wrapped", False):

            @torch.inference_mode()
            def _wrapped_capture_model(self, *, profile_only: bool = False) -> int:
                if orig_needs is not None and orig_needs(self):
                    return orig_capture(self, profile_only=profile_only)
                if not SparkModelRunnerMixin._speculator_needs_cudagraph_capture(self):
                    return orig_capture(self, profile_only=profile_only)
                return SparkModelRunnerMixin._capture_speculator_only(
                    self, profile_only=profile_only
                )

            _wrapped_capture_model._spark_wrapped = True  # type: ignore[attr-defined]
            cls.capture_model = _wrapped_capture_model  # type: ignore[assignment]

        orig_profile_av = cls.__dict__.get("profile_adaptive_verification")
        if callable(orig_profile_av) and not getattr(
            orig_profile_av, "_spark_wrapped", False
        ):

            @torch.inference_mode()
            def _wrapped_profile_adaptive_verification(self) -> None:
                if getattr(self, "adaptive_verification", None) is not None:
                    self._bind_dynamic_draft_depth_provider()
                return orig_profile_av(self)

            _wrapped_profile_adaptive_verification._spark_wrapped = True  # type: ignore[attr-defined]
            cls.profile_adaptive_verification = (  # type: ignore[assignment]
                _wrapped_profile_adaptive_verification
            )

        orig_prepare_inputs = cls.__dict__.get("prepare_inputs")
        if callable(orig_prepare_inputs) and not getattr(
            orig_prepare_inputs, "_spark_wrapped", False
        ):

            def _wrapped_prepare_inputs(self, *args: Any, **kwargs: Any) -> InputBatch:
                input_batch = orig_prepare_inputs(self, *args, **kwargs)
                return SparkModelRunnerMixin._mark_contiguous_logits_rows(
                    self, input_batch
                )

            _wrapped_prepare_inputs._spark_wrapped = True  # type: ignore[attr-defined]
            cls.prepare_inputs = _wrapped_prepare_inputs  # type: ignore[assignment]

        orig_sample_tokens = cls.__dict__.get("sample_tokens")
        if callable(orig_sample_tokens) and not getattr(
            orig_sample_tokens, "_spark_wrapped", False
        ):

            def _wrapped_sample_tokens(self, grammar_output: GrammarOutput | None):
                return SparkModelRunnerMixin._run_spark_sample_tokens(
                    self, orig_sample_tokens, grammar_output
                )

            _wrapped_sample_tokens._spark_wrapped = True  # type: ignore[attr-defined]
            _wrapped_sample_tokens.__wrapped__ = orig_sample_tokens  # type: ignore[attr-defined]
            cls.sample_tokens = _wrapped_sample_tokens  # type: ignore[assignment]

        orig_execute_model = cls.__dict__.get("execute_model")
        if callable(orig_execute_model) and not getattr(
            orig_execute_model, "_spark_wrapped", False
        ):

            def _wrapped_execute_model(
                self, scheduler_output: SchedulerOutput, *args: Any, **kwargs: Any
            ):
                from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

                kv_worker = SparkNVMeOffloadingWorker.get_active_worker()
                if kv_worker is not None and kv_worker.has_pending_selective_recall:
                    finished = getattr(scheduler_output, "finished_req_ids", None) or ()
                    preempted = (
                        getattr(scheduler_output, "preempted_req_ids", None) or ()
                    )
                    if finished or preempted:
                        kv_worker.cancel_selective_recall(
                            (*finished, *preempted)
                        )
                out = orig_execute_model(self, scheduler_output, *args, **kwargs)
                if kv_worker is not None and kv_worker.has_pending_selective_recall:
                    kv_worker.pump_background_cold_slabs()
                return out

            _wrapped_execute_model._spark_wrapped = True  # type: ignore[attr-defined]
            _wrapped_execute_model.__wrapped__ = orig_execute_model  # type: ignore[attr-defined]
            cls.execute_model = _wrapped_execute_model  # type: ignore[assignment]

    _REAL_CONTEXT_ALIGN = 256
    _REAL_CONTEXT_CHUNK = 4096
    _filling_real_context: bool = False
    _greedy_verification: bool | None = None
    _sampled_verification: bool | None = None
    _real_context_depths: list[int] | None = None
    _real_context_max_len: int = 0
    _real_context_ring_offsets: dict[int, int] | None = None
    _real_context_ring_snapshots: dict[int, Any] | None = None
    _real_dummy_block_counts: Any = None
    _real_dummy_token_ids: Any = None
    _real_ring_prepared: bool = False
    _sink_decoding: Any = None
    copy_drafter: Any = None
    routed_experts_capturer: Any = None
    sink: Any = None

    def init_routed_experts_capturer(self) -> None:
        """Initialize target-model capture on every participating worker."""
        self.routed_experts_capturer = RoutedExpertsCapturer(
            max_num_batched_tokens=self.max_num_tokens,
            vllm_config=self.vllm_config,
        )
        bind_routed_experts_capturer(self.model, self.routed_experts_capturer)

    def _spark_invalidate_segment_prep_cache(self) -> None:
        """Drop any cached prefill-segment input/attention preparation."""
        if getattr(self, "_spark_cached_segment_prep", None) is not None:
            self._spark_cached_segment_prep = None

    def _spark_segment_prep_cache_key(
        self,
        scheduler_output: SchedulerOutput,
        batch_desc: Any,
        num_active_loras: int,
    ) -> tuple[Any, ...] | None:
        """Build a strict invariance key for reusing segment 0's prepared
        ``input_batch``, ``block_tables``, ``slot_mappings``, and
        ``attn_metadata`` across consecutive segments of the same chunk."""
        seg = getattr(scheduler_output, "prefill_layer_segment", None)
        if seg is None:
            return None
        if (
            getattr(self, "dcp_size", 1) != 1
            or getattr(self, "pcp_manager", None) is not None
            or getattr(batch_desc, "num_ubatches", 1) != 1
            or (bool(getattr(self, "lora_config", None)) and int(num_active_loras) > 0)
        ):
            return None
        req_ids = list(scheduler_output.num_scheduled_tokens.keys())
        if len(req_ids) != 1:
            return None
        req_id = req_ids[0]
        num_tokens = int(scheduler_output.num_scheduled_tokens[req_id])
        req_states = getattr(self, "req_states", None)
        req_idx = (
            req_states.req_id_to_index.get(req_id)
            if req_states is not None
            else None
        )
        if req_idx is None:
            return None
        num_computed_np = getattr(req_states, "num_computed_tokens_np", None)
        if num_computed_np is None:
            return None
        num_computed = int(num_computed_np[req_idx])
        return (
            req_id,
            req_idx,
            num_tokens,
            num_computed,
            batch_desc,
            int(num_active_loras),
        )

    def _spark_try_reuse_segment_prep(
        self,
        scheduler_output: SchedulerOutput,
        batch_desc: Any,
        num_active_loras: int,
    ) -> tuple[Any, Any, Any, Any, Any] | None:
        """Return cached ``(input_batch, block_tables, slot_mappings,
        slot_mappings_by_layer, attn_metadata)`` when resuming a paused
        prefill chunk with no intervening step or state mutation."""
        cached = getattr(self, "_spark_cached_segment_prep", None)
        if cached is None:
            return None
        seg = getattr(scheduler_output, "prefill_layer_segment", None)
        if (
            seg is None
            or seg[0] <= 0
            or scheduler_output.finished_req_ids
            or getattr(scheduler_output, "preempted_req_ids", None)
            or scheduler_output.scheduled_new_reqs
            or scheduler_output.scheduled_encoder_inputs
            or getattr(scheduler_output, "encoder_input_updates", None)
        ):
            self._spark_cached_segment_prep = None
            return None
        key = self._spark_segment_prep_cache_key(
            scheduler_output, batch_desc, num_active_loras
        )
        if key is None or cached[0] != key:
            self._spark_cached_segment_prep = None
            return None
        return cached[1]

    def _spark_store_segment_prep(
        self,
        scheduler_output: SchedulerOutput,
        batch_desc: Any,
        num_active_loras: int,
        prep: tuple[Any, Any, Any, Any, Any],
    ) -> None:
        """Cache prepared segment state for consecutive resumed segments."""
        if getattr(scheduler_output, "prefill_segment_final", True):
            self._spark_cached_segment_prep = None
            return
        key = self._spark_segment_prep_cache_key(
            scheduler_output, batch_desc, num_active_loras
        )
        if key is None:
            self._spark_cached_segment_prep = None
            return
        self._spark_cached_segment_prep = (key, prep)

    def _spark_clear_paused_prefill(self, req_ids: Any) -> None:
        """Drop any GPU carry held for finished or preempted paused prefills."""
        if not req_ids:
            return
        self._spark_invalidate_segment_prep_cache()
        clear_fn = getattr(getattr(self, "model", None), "clear_paused_prefill", None)
        if callable(clear_fn):
            clear_fn(req_ids)
        self._spark_retire_inflight_prefills(req_ids)

    # Smaller prefills leave too little cached to be worth a stall.
    _POST_PREFILL_FLUSH_MIN_TOKENS = 4096
    _prefill_peak_tokens = 0
    _inflight_prefill_reqs: set[str] | None = None

    def _spark_inflight_prefills(self) -> set[str]:
        inflight = self.__dict__.get("_inflight_prefill_reqs")
        if inflight is None:
            inflight = set()
            self._inflight_prefill_reqs = inflight
        return inflight

    def _spark_retire_inflight_prefills(self, req_ids: Any) -> None:
        """Release deferred prefill allocator blocks if the last in-flight
        chunked prefill finishes early (abort or preemption)."""
        inflight = self.__dict__.get("_inflight_prefill_reqs")
        if not inflight:
            return
        inflight.difference_update(req_ids)
        if inflight:
            return
        peak, self._prefill_peak_tokens = self._prefill_peak_tokens, 0
        if peak <= self._POST_PREFILL_FLUSH_MIN_TOKENS:
            return
        req_map = getattr(getattr(self, "req_states", None), "req_id_to_index", None)
        has_remaining_active = bool(
            req_map and any(rid not in req_ids for rid in req_map)
        )
        if has_remaining_active:
            self._pending_post_prefill_cache_flush = True
        else:
            from spark_ds41.worker.mem_utils import reclaim_uma_memory

            self._pending_post_prefill_cache_flush = False
            reclaim_uma_memory(getattr(self, "device", None), synchronize=False)

    def _spark_post_prefill_flush_due(
        self, state: Any, num_tokens: int, min_tokens: int
    ) -> bool:
        """Whether this eager prefill step should release the allocator cache.

        A prompt's next chunk reuses the cached blocks, so wait until every
        in-flight chunked prefill finishes (including across ``prefill_yield``
        short-request interleaving), then judge by the largest step since the
        previous flush."""
        self._prefill_peak_tokens = max(self._prefill_peak_tokens, num_tokens)
        if state is not None:
            unfinished = (
                state.num_computed_prefill_tokens_np + state.num_scheduled_tokens
                < state.prefill_len_np
            )
            req_ids = getattr(state, "req_ids", None)
            if req_ids is not None:
                inflight = self._spark_inflight_prefills()
                for rid, is_unfinished in zip(req_ids, unfinished):
                    if bool(is_unfinished):
                        inflight.add(rid)
                    else:
                        inflight.discard(rid)
                if inflight:
                    return False
            elif bool(unfinished.any()):
                return False
        elif self.__dict__.get("_inflight_prefill_reqs"):
            return False
        peak, self._prefill_peak_tokens = self._prefill_peak_tokens, 0
        return peak > max(min_tokens, self._POST_PREFILL_FLUSH_MIN_TOKENS)

    def _spark_begin_prefill_layer_segment(
        self, scheduler_output: SchedulerOutput
    ) -> bool:
        """Configure the model's active half-open layer slice before forward."""
        seg = getattr(scheduler_output, "prefill_layer_segment", None)
        if seg is None:
            return False
        req_ids = list(scheduler_output.num_scheduled_tokens.keys())
        if len(req_ids) != 1:
            raise ValueError(
                "prefill_layer_segment requires a single scheduled prefill "
                f"request, got {len(req_ids)}: {req_ids}"
            )
        set_seg = getattr(self.model, "set_prefill_layer_segment", None)
        if not callable(set_seg):
            raise RuntimeError(
                f"Model {type(self.model).__name__} does not implement "
                "set_prefill_layer_segment"
            )
        set_seg(
            req_ids[0],
            seg,
            is_final=bool(getattr(scheduler_output, "prefill_segment_final", True)),
        )
        return True


    # get_kv_cache_spec is provided by canonical GPUModelRunner

    def _block_table_max_model_len(self) -> int:
        """The longest sequence a block-table row must index."""
        if not self.is_encoder_decoder:
            return self.max_model_len
        # Cross-attention block tables need to index encoder tokens, which
        # can exceed the decoder's max_model_len.
        return max(
            self.max_model_len,
            self.scheduler_config.max_num_encoder_input_tokens,
            getattr(self.model_config.hf_config, "max_source_positions", 0),
        )

    def _block_table_width(self, group_or_spec, max_len: int) -> int:
        if hasattr(group_or_spec, "block_table_width"):
            return group_or_spec.block_table_width(self.vllm_config, max_len)
        return get_block_table_width(
            cdiv(max_len, group_or_spec.block_size),
            group_or_spec.block_size,
        )

    def _group_cp_size(self, layer_spec: KVCacheSpec) -> int:
        return self.dcp_size if getattr(layer_spec, "dcp_sharded", True) else 1

    def _ring_kv_groups(self) -> list[bool]:
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

        cfg = getattr(self, "kv_cache_config", None)
        if cfg is None:
            return []
        return [
            isinstance(g.manager_cls, type)
            and issubclass(g.manager_cls, CircularBufferManager)
            for g in cfg.kv_cache_groups
        ]

    @torch.inference_mode()
    def engine_grid(self, spec: dict) -> dict:
        """Time dummy steps at fixed shapes: the engine cost grid servebench reads.

        ``spec`` holds ``shapes`` (each ``num_tokens``, optional ``num_reqs``,
        ``context_len`` and ``prefill`` for a single request's chunk), ``replays``,
        ``warmup`` and ``settle``. Every shape runs ``warmup`` times untimed, then
        ``replays`` timed rounds alternate the shape order, as the cost profile does,
        so drift spreads over every shape. Each timed run follows ``settle`` untimed
        runs of the same shape (default 1): switching shapes rebuilds the dummy
        metadata (an 11 ms step after a jump between 1M and no context), which is the
        harness's cost, not the engine's. Returns each shape's whole-step
        milliseconds (events around the dummy run) and, when every run reached the
        drafter, the target forward and drafter split, step by step.

        The steps are the cost profile's dummy runs: identical work on every build,
        with no text, acceptance or scheduling in them. Run only on an idle server,
        and reset the prefix cache afterwards, since dummy steps write KV slots.

        A dummy row is a padding row with no cache slot: the MoE routers skip it
        and it sees no compressed context, whatever ``context_len`` is. A shape
        with ``real_rows`` runs its rows as real ones instead (``_real_dummy_rows``):
        they route, and they read ``context_len`` of context that real-row prefill
        chunks wrote before the first timed step (``_fill_real_context``, about
        the time of a real prefill of the longest such context; a spec with
        ``fill_real_context`` false skips it, for a call that follows one which
        filled the same context on a server idle since). The answer repeats
        ``real_rows`` for each shape that ran so.
        """
        shapes = spec["shapes"]
        replays = int(spec.get("replays", 30))
        warmup = int(spec.get("warmup", 2))
        settle = int(spec.get("settle", 1))
        fill_real_context = bool(spec.get("fill_real_context", True))
        real_depths = sorted(
            {
                int(shape.get("context_len", 0))
                for shape in shapes
                if shape.get("real_rows")
            }
        )
        if not fill_real_context and real_depths:
            saved_depths = getattr(self, "_real_context_depths", set())
            missing = [d for d in real_depths if d not in saved_depths]
            if missing:
                raise ValueError(
                    "fill_real_context=False requires prior real-context "
                    f"initialization for depths {missing}"
                )
        if (
            getattr(self, "kv_block_zeroer", None) is not None
            and getattr(self, "kv_cache_config", None) is not None
            and self.kv_cache_config.num_blocks > 0
        ):
            # Zero null block and circular SWA dummy-block slices once so
            # prior target traffic cannot leave NaN in dummy drafter blocks.
            # Preserve saved per-depth ring snapshots when fill_real_context=False.
            bt = self.block_tables
            num_groups = len(bt.input_block_tables)
            usable = self.kv_cache_config.num_blocks - 1
            preserved: set[int] = set()
            if not fill_real_context:
                for group_snaps in getattr(
                    self, "_real_context_ring_snapshots", {}
                ).values():
                    preserved.update(group_snaps.values())
            ring_blocks: set[int] = {0}
            if num_groups > 0 and usable >= 1:
                usable_pool, share = self._real_context_pool_layout()
                for group, is_ring in enumerate(self._ring_kv_groups()):
                    if is_ring:
                        g_share = self._real_context_group_share(group, share)
                        for off in range(g_share):
                            bid = self._real_context_pool_block(
                                group, off, usable_pool, share
                            )
                            if bid not in preserved:
                                ring_blocks.add(bid)
            self.kv_block_zeroer._fill_block_ids(sorted(ring_blocks), 0)
        if fill_real_context:
            if real_depths:
                self._fill_real_context(max(real_depths), depths=real_depths)
            else:
                self._fill_real_context(0)

        def prepare_ring(shape: dict) -> bool:
            if not shape.get("real_rows"):
                return False
            prep = getattr(self, "_prepare_real_row_ring_blocks", None)
            if prep is None:
                return False
            n_reqs = (
                1
                if shape.get("prefill")
                else int(shape.get("num_reqs") or 1)
            )
            ctx = int(shape.get("context_len", 0))
            prep([ctx] * n_reqs)
            return True

        def run(shape: dict, *, ring_prepared: bool = False) -> None:
            kwargs: dict[str, Any] = {
                "num_tokens": int(shape["num_tokens"]),
                "context_len": int(shape.get("context_len", 0)),
            }
            if shape.get("prefill"):
                kwargs["single_request_prefill"] = True
            elif shape.get("num_reqs") is not None:
                kwargs["profile_num_reqs"] = int(shape["num_reqs"])
            if shape.get("real_rows"):
                kwargs["real_rows"] = True
            if ring_prepared:
                self._real_ring_prepared = True
            try:
                self._dummy_run(**kwargs)
            finally:
                if ring_prepared:
                    self._real_ring_prepared = False

        for shape in shapes:
            for _ in range(warmup):
                run(shape)
        torch.cuda.synchronize()
        gc.collect()
        if (
            get_tensor_model_parallel_world_size() > 1
            and torch.distributed.is_initialized()
        ):
            tp_group = get_tp_group()
            cpu_group = getattr(tp_group, "cpu_group", None)
            if cpu_group is not None:
                torch.distributed.barrier(group=cpu_group)
        order: list[int] = []
        events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with self.step_timing.collect() as timings:
                for replay in range(replays):
                    indices = range(len(shapes))
                    for index in indices if replay % 2 == 0 else reversed(indices):
                        for _ in range(settle):
                            run(shapes[index])
                        ring_ready = prepare_ring(shapes[index])
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        run(shapes[index], ring_prepared=ring_ready)
                        end.record()
                        events.append((start, end))
                        order.append(index)
            torch.cuda.synchronize()
        finally:
            if gc_was_enabled:
                gc.enable()
        results = [
            {
                "shape": shape,
                "real_rows": bool(shape.get("real_rows")),
                "step_ms": [],
                "forward_ms": [],
                "drafter_ms": [],
                "modes": [],
            }
            for shape in shapes
        ]
        for index, (start, end) in zip(order, events):
            # The whole dummy run on the stream: target, drafter and every gap
            # between their kernels.
            results[index]["step_ms"].append(start.elapsed_time(end))
        # The target/drafter split exists only when every run reached the drafter;
        # each timed run's sample follows its settle runs' samples.
        if len(timings) == len(order) * (settle + 1):
            for index, sample in zip(order, timings[settle :: settle + 1]):
                results[index]["forward_ms"].append(sample.forward_ms)
                results[index]["drafter_ms"].append(sample.drafter_ms)
                results[index]["modes"].append(
                    [sample.full_cudagraph, sample.num_target_tokens, sample.num_reqs]
                )
        return {
            "replays": replays,
            "warmup": warmup,
            "settle": settle,
            "shapes": results,
        }

    def _group_blocks_per_kv(self) -> list[int]:
        bt = self.block_tables
        num_groups = len(bt.input_block_tables)
        if num_groups == 0:
            return []
        cfg = getattr(self, "kv_cache_config", None)
        num_blocks = int(getattr(cfg, "num_blocks", 0) or 0)
        groups = getattr(cfg, "kv_cache_groups", None) or ()
        sfc = (
            getattr(
                getattr(self, "compilation_config", None),
                "static_forward_context",
                None,
            )
            or {}
        )
        block_sizes = list(getattr(bt, "block_sizes", ()) or ())
        lcm_bs = math.lcm(*block_sizes) if block_sizes and all(bs > 0 for bs in block_sizes) else 0
        out: list[int] = []
        for idx in range(num_groups):
            bpk = 0
            if num_blocks > 0 and idx < len(groups):
                for lname in getattr(groups[idx], "layer_names", ()) or ():
                    layer = sfc.get(lname)
                    cache = getattr(layer, "kv_cache", None)
                    if (
                        cache is not None
                        and getattr(cache, "ndim", 0) >= 1
                        and cache.shape[0] >= num_blocks
                        and cache.shape[0] % num_blocks == 0
                    ):
                        bpk = int(cache.shape[0] // num_blocks)
                        break
            if bpk <= 0:
                if lcm_bs > 0 and idx < len(block_sizes) and len(set(block_sizes)) > 1:
                    bpk = max(lcm_bs // int(block_sizes[idx]), 1)
                else:
                    bpk = 1
            out.append(bpk)
        return out

    def _group_sliding_window_reach(self) -> list[int]:
        bt = self.block_tables
        num_groups = len(bt.input_block_tables)
        reach = list(getattr(bt, "_sliding_window_reach", ()) or ())
        if len(reach) == num_groups:
            return [max(int(r), 0) for r in reach]
        return [0] * num_groups

    def _swa_real_context_geometry(
        self, block_size: int, bpk: int, reach: int
    ) -> tuple[int, int, int, list[tuple[int, int, int]]]:
        win_kblocks = cdiv(reach, block_size) + 2
        chunk_kblocks = cdiv(self._REAL_CONTEXT_CHUNK, block_size) + 2
        win_kv = cdiv(win_kblocks, bpk) + 1
        scratch_kv = cdiv(win_kblocks + chunk_kblocks, bpk) + 1
        depths = sorted(
            int(d)
            for d in (getattr(self, "_real_context_depths", None) or ())
            if int(d) > 0
        )
        windows: list[tuple[int, int, int]] = []
        for d_idx, td in enumerate(depths):
            shared_td = td // block_size
            first_td = max(0, shared_td - win_kblocks)
            kv_lo = first_td // bpk
            kv_hi = cdiv(shared_td, bpk)
            if kv_hi > kv_lo:
                windows.append((kv_lo, kv_hi, scratch_kv + d_idx * win_kv))
        return win_kblocks, win_kv, scratch_kv, windows

    @staticmethod
    def _swa_kv_col_offset(
        kv_col: int, scratch_kv: int, windows: list[tuple[int, int, int]]
    ) -> int:
        for kv_lo, kv_hi, snap_base in windows:
            if kv_lo <= kv_col < kv_hi:
                return snap_base + (kv_col - kv_lo)
        return kv_col % scratch_kv

    def _real_context_pool_layout(
        self,
    ) -> tuple[int, int | tuple[tuple[int, int], ...]]:
        bt = self.block_tables
        num_groups = len(bt.input_block_tables)
        usable = self.kv_cache_config.num_blocks - 1
        if usable < 1 or num_groups < 1:
            raise ValueError(
                "real_rows requires at least one KV cache group and non-null block"
            )
        equal_share = max(usable // num_groups, 1)
        ring_fn = getattr(self, "_ring_kv_groups", None)
        ring_groups = (
            ring_fn()
            if callable(ring_fn)
            else list(getattr(bt, "_slot_mapping_circular", ()) or ())
        )
        if len(ring_groups) != num_groups:
            ring_groups = [False] * num_groups
        bpk_list = self._group_blocks_per_kv()
        sw_reach = self._group_sliding_window_reach()
        block_sizes = list(getattr(bt, "block_sizes", ()) or [1] * num_groups)
        max_reqs = max(int(getattr(bt, "max_num_reqs", 32) or 32), 1)
        ring_cap = max(64, 1 + 32 + max_reqs)
        num_depths_cap = max(
            len(getattr(self, "_real_context_depths", None) or ()), 16
        )

        fixed_caps: list[int | None] = []
        paged_weights: list[int] = []
        for idx, (table, bs, bpk, is_ring, reach) in enumerate(
            zip(bt.input_block_tables, block_sizes, bpk_list, ring_groups, sw_reach)
        ):
            if is_ring:
                fixed_caps.append(ring_cap)
                paged_weights.append(0)
            elif reach > 0:
                win_k = cdiv(reach, bs) + 2
                chunk_k = cdiv(self._REAL_CONTEXT_CHUNK, bs) + 2
                win_kv = cdiv(win_k, bpk) + 1
                scratch_kv = cdiv(win_k + chunk_k, bpk) + 1
                swa_cap = scratch_kv + num_depths_cap * win_kv + 2 * max_reqs + 4
                fixed_caps.append(swa_cap)
                paged_weights.append(0)
            else:
                fixed_caps.append(None)
                full_kv = cdiv(int(table.shape[1]), bpk) + 2 * max_reqs + 2
                paged_weights.append(max(full_kv, 1))

        total_fixed = sum(c for c in fixed_caps if c is not None)
        total_weight = sum(paged_weights)
        if total_weight == 0 or usable <= total_fixed + num_groups:
            # Fallback to demand-proportional across all groups when pool is small
            all_weights = [
                (c if c is not None else w)
                for c, w in zip(fixed_caps, paged_weights)
            ]
            w_sum = sum(all_weights)
            if w_sum <= 0 or len(set(all_weights)) <= 1:
                return usable, equal_share
            shares = [max(1, (usable * w) // w_sum) for w in all_weights]
        else:
            rem_pool = usable - total_fixed
            shares = [
                (
                    c
                    if c is not None
                    else max(1, (rem_pool * w) // total_weight)
                )
                for c, w in zip(fixed_caps, paged_weights)
            ]
        # Keep sum(shares) <= usable
        while sum(shares) > usable:
            widest = max(range(num_groups), key=shares.__getitem__)
            if shares[widest] <= 1:
                return usable, equal_share
            shares[widest] -= 1

        spans: list[tuple[int, int]] = []
        base = 0
        for g_share in shares:
            spans.append((base, g_share))
            base += g_share
        return usable, tuple(spans)

    @staticmethod
    def _real_context_group_share(
        group: int, share: int | tuple[tuple[int, int], ...]
    ) -> int:
        if isinstance(share, tuple):
            return share[group][1]
        return share

    @staticmethod
    def _real_context_pool_block(
        group: int,
        off: int,
        usable: int,
        share: int | tuple[tuple[int, int], ...],
    ) -> int:
        if isinstance(share, tuple):
            base, g_share = share[group]
            if off < 0 or off >= g_share:
                raise ValueError(
                    f"real_rows KV block offset {off} exceeds group {group} share {g_share}"
                )
            return (base + off) % usable + 1
        if off < 0 or off >= share:
            raise ValueError(
                f"real_rows KV block offset {off} exceeds group {group} share {share}"
            )
        return (group * share + off) % usable + 1

    def _snapshot_real_context_ring(self, depth: int) -> None:
        bt = getattr(self, "block_tables", None)
        if bt is None or getattr(self, "kv_cache_config", None) is None:
            return
        usable, share = self._real_context_pool_layout()
        snapshots: dict[int, dict[int, int]] = getattr(
            self, "_real_context_ring_snapshots", {}
        )
        offsets: dict[int, int] = getattr(self, "_real_context_ring_offsets", {})
        if depth in offsets:
            snap_off = offsets[depth]
        else:
            snap_off = 1 + len(offsets)
            offsets[depth] = snap_off
        group_map: dict[int, int] = {}
        copies: list[tuple[int, int]] = []
        for group, is_ring in enumerate(self._ring_kv_groups()):
            if not is_ring:
                continue
            src = self._real_context_pool_block(group, 0, usable, share)
            dst = self._real_context_pool_block(group, snap_off, usable, share)
            group_map[group] = dst
            copies.append((src, dst))
        if copies and getattr(self, "kv_caches", None):
            copy_kv_cache_blocks_inplace(
                self.kv_caches, self.kv_cache_config.num_blocks, copies
            )
        snapshots[depth] = group_map
        self._real_context_ring_snapshots = snapshots
        self._real_context_ring_offsets = offsets

    def _prepare_real_row_ring_blocks(
        self, depths: list[int] | tuple[int, ...]
    ) -> None:
        bt = getattr(self, "block_tables", None)
        if bt is None or getattr(self, "kv_cache_config", None) is None:
            return
        snapshots: dict[int, dict[int, int]] = getattr(
            self, "_real_context_ring_snapshots", {}
        )
        if not snapshots:
            return
        usable, share = self._real_context_pool_layout()
        num_snapshots = len(snapshots)
        copies: list[tuple[int, int]] = []
        for group, is_ring in enumerate(self._ring_kv_groups()):
            if not is_ring:
                continue
            for req, depth in enumerate(depths):
                snap = snapshots.get(int(depth), {}).get(group)
                if snap is None:
                    continue
                dst = self._real_context_pool_block(
                    group, 1 + num_snapshots + req, usable, share
                )
                copies.append((snap, dst))
        if copies and getattr(self, "kv_caches", None):
            copy_kv_cache_blocks_inplace(
                self.kv_caches, self.kv_cache_config.num_blocks, copies
            )

    def _fill_real_context(
        self,
        context_len: int,
        *,
        depths: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """Write real-row prefix context up to ``context_len`` and snapshot ring
        KV state at every requested depth in ``depths``.

        Non-ring (paged) groups store immutable history in group offsets
        ``0 .. history_kv_blocks - 1``. Circular ring groups fill into offset
        ``0`` and snapshot each requested depth into its own read-only block
        (offsets ``1 .. len(depths)``) so every subsequent decode/grid step
        copies from the depth's immutable snapshot into per-request writable
        ring blocks (offsets ``1 + len(depths) + req``)."""
        target_depths = sorted(
            {
                int(d)
                for d in (
                    depths
                    if depths is not None
                    else ([context_len] if context_len > 0 else [])
                )
            }
        )
        if context_len < 0 or context_len % self._REAL_CONTEXT_ALIGN:
            raise ValueError(
                f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                f"blocks, not {context_len}"
            )
        for d in target_depths:
            if d < 0 or d % self._REAL_CONTEXT_ALIGN:
                raise ValueError(
                    f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                    f"blocks, not {d}"
                )
        max_len = max([context_len, *target_depths], default=0)
        self._real_context_max_len = max_len
        self._real_context_depths = set(target_depths)
        self._real_context_ring_snapshots = {}
        self._real_context_ring_offsets = {}

        if 0 in target_depths:
            self._snapshot_real_context_ring(0)

        offset = 0
        self._filling_real_context = True
        try:
            while offset < max_len:
                next_targets = [d for d in target_depths if d > offset]
                stop = next_targets[0] if next_targets else max_len
                step = min(self._REAL_CONTEXT_CHUNK, stop - offset)
                self._dummy_run(
                    num_tokens=step,
                    context_len=offset,
                    single_request_prefill=True,
                    real_rows=True,
                )
                offset += step
                if offset in target_depths:
                    self._snapshot_real_context_ring(offset)
        finally:
            self._filling_real_context = False

    def _real_dummy_rows(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        context_len: int | list[int] | tuple[int, ...],
    ) -> torch.Tensor:
        """Make a dummy batch's rows real, for the engine grid's ``real_rows``
        shapes, and return their slot mappings.

        Every request reads its depth's immutable paged history (offsets
        ``0 .. history_kv_blocks - 1``) and writes new tokens into strictly
        disjoint per-request tail blocks (offsets ``>= history_kv_blocks``) and
        its own isolated writable ring block (copied from the depth's snapshot),
        so concurrent requests and mixed-depth steps never clobber each other or
        corrupt saved history across ``fill_real_context=False`` repeats."""
        if self.pcp_manager is not None:
            raise ValueError("real_rows is not supported with context parallelism")
        bt = self.block_tables
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        query_lens = [int(x) for x in input_batch.num_scheduled_tokens[:num_reqs]]
        query_len = input_batch.max_query_len or max(query_lens)
        if isinstance(context_len, (list, tuple)):
            if len(context_len) != num_reqs:
                raise ValueError(
                    f"context_len list length {len(context_len)} != num_reqs {num_reqs}"
                )
            req_depths = [
                max(min(int(d), self.max_model_len - q), 0)
                for d, q in zip(context_len, query_lens)
            ]
        else:
            clamped = max(min(int(context_len), self.max_model_len - query_len), 0)
            req_depths = [clamped] * num_reqs

        for d in req_depths:
            if d % self._REAL_CONTEXT_ALIGN:
                raise ValueError(
                    f"real_rows needs a context of whole {self._REAL_CONTEXT_ALIGN}-token "
                    f"blocks, not {d}"
                )

        filling = bool(getattr(self, "_filling_real_context", False))
        if not any(req_depths) or len(set(req_depths)) > 1:
            local_pos = np.arange(num_tokens, dtype=np.int64) - np.repeat(
                input_batch.query_start_loc_np[:num_reqs],
                input_batch.num_scheduled_tokens[:num_reqs],
            )
            depth_per_tok = np.repeat(
                np.asarray(req_depths, dtype=np.int64),
                input_batch.num_scheduled_tokens[:num_reqs],
            )
            input_batch.positions[:num_tokens].copy_(
                torch.from_numpy(depth_per_tok + local_pos)
            )

        usable, share = self._real_context_pool_layout()
        ring_groups = self._ring_kv_groups()
        if not ring_groups:
            ring_groups = [False] * len(block_tables)
        table_block_sizes = bt.block_sizes
        blocks_per_kv = self._group_blocks_per_kv()
        sw_reach = self._group_sliding_window_reach()
        if filling:
            assert num_reqs == 1
            d0 = req_depths[0]
            q0 = query_lens[0]
            for group, (table, block_size, bpk, ring, reach) in enumerate(
                zip(
                    block_tables,
                    table_block_sizes,
                    blocks_per_kv,
                    ring_groups,
                    sw_reach,
                )
            ):
                device = table.device
                if ring:
                    pool_id = self._real_context_pool_block(group, 0, usable, share)
                    k_ids = torch.arange(bpk, dtype=table.dtype, device=device) + (
                        pool_id * bpk
                    )
                    cols = min(bpk, table.shape[1])
                    table[0, :cols] = k_ids[:cols]
                elif reach > 0:
                    total_blocks = min(cdiv(d0 + q0, block_size), table.shape[1])
                    win_kblocks, _win_kv, scratch_kv, windows = (
                        self._swa_real_context_geometry(block_size, bpk, reach)
                    )
                    first_col = max(0, d0 // block_size - win_kblocks)
                    if first_col > 0:
                        table[0, :first_col].zero_()
                    kv_lo = first_col // bpk
                    kv_hi = cdiv(total_blocks, bpk)
                    if kv_hi > kv_lo:
                        g_share = self._real_context_group_share(group, share)
                        kv_ids_list = []
                        for kv_c in range(kv_lo, kv_hi):
                            off = self._swa_kv_col_offset(kv_c, scratch_kv, windows)
                            if off >= g_share:
                                raise ValueError(
                                    f"real_rows SWA fill offset {off} >= group {group} share {g_share}"
                                )
                            kv_ids_list.append(
                                self._real_context_pool_block(group, off, usable, share)
                            )
                        kv_ids = torch.tensor(
                            kv_ids_list, dtype=torch.int64, device=device
                        )
                        kernel_ids = (
                            kv_ids.unsqueeze(1) * bpk
                            + torch.arange(bpk, dtype=torch.int64, device=device)
                        ).reshape(-1)
                        k_start = kv_lo * bpk
                        k_count = total_blocks - k_start
                        table[0, k_start:total_blocks] = kernel_ids[:k_count].to(
                            table.dtype
                        )
                else:
                    total_blocks = min(cdiv(d0 + q0, block_size), table.shape[1])
                    kv_blocks = cdiv(total_blocks, bpk)
                    g_share = self._real_context_group_share(group, share)
                    if kv_blocks > g_share:
                        raise ValueError(
                            f"real_rows fill needs {kv_blocks} blocks > group {group} share {g_share}"
                        )
                    kv_ids = torch.tensor(
                        [
                            self._real_context_pool_block(group, off, usable, share)
                            for off in range(kv_blocks)
                        ],
                        dtype=torch.int64,
                        device=device,
                    )
                    kernel_ids = (
                        kv_ids.unsqueeze(1) * bpk
                        + torch.arange(bpk, dtype=torch.int64, device=device)
                    ).reshape(-1)
                    table[0, :total_blocks] = kernel_ids[:total_blocks].to(table.dtype)
        else:
            if not getattr(self, "_real_ring_prepared", False):
                self._prepare_real_row_ring_blocks(req_depths)
            num_snapshots = len(getattr(self, "_real_context_ring_snapshots", {}))
            max_hist_len = max(
                getattr(self, "_real_context_max_len", 0),
                max(req_depths, default=0),
            )
            for group, (table, block_size, bpk, ring, reach) in enumerate(
                zip(
                    block_tables,
                    table_block_sizes,
                    blocks_per_kv,
                    ring_groups,
                    sw_reach,
                )
            ):
                device = table.device
                if ring:
                    g_share = self._real_context_group_share(group, share)
                    if 1 + num_snapshots + num_reqs > g_share:
                        raise ValueError(
                            f"real_rows needs {1 + num_snapshots + num_reqs} ring blocks "
                            f"in group {group}, only {g_share} available"
                        )
                    cols = min(bpk, table.shape[1])
                    for req in range(num_reqs):
                        pool_id = self._real_context_pool_block(
                            group, 1 + num_snapshots + req, usable, share
                        )
                        k_ids = torch.arange(bpk, dtype=table.dtype, device=device) + (
                            pool_id * bpk
                        )
                        table[req, :cols] = k_ids[:cols]
                elif reach > 0:
                    win_kblocks, win_kv, scratch_kv, windows = (
                        self._swa_real_context_geometry(block_size, bpk, reach)
                    )
                    next_off = scratch_kv + len(windows) * win_kv
                    g_share = self._real_context_group_share(group, share)
                    for req, (d, q) in enumerate(zip(req_depths, query_lens)):
                        if d % block_size:
                            raise ValueError(
                                f"real_rows context {d} splits a {block_size}-token block"
                            )
                        shared = min(d // block_size, table.shape[1])
                        total_blocks = min(cdiv(d + q, block_size), table.shape[1])
                        tail_blocks = max(total_blocks - shared, 0)
                        if shared > 0:
                            first_col = max(0, shared - win_kblocks)
                            if first_col > 0:
                                table[req, :first_col].zero_()
                            kv_lo = first_col // bpk
                            kv_hi = cdiv(shared, bpk)
                            if kv_hi > kv_lo:
                                hist_ids = torch.tensor(
                                    [
                                        self._real_context_pool_block(
                                            group,
                                            self._swa_kv_col_offset(
                                                kv_c, scratch_kv, windows
                                            ),
                                            usable,
                                            share,
                                        )
                                        for kv_c in range(kv_lo, kv_hi)
                                    ],
                                    dtype=torch.int64,
                                    device=device,
                                )
                                hist_k = (
                                    hist_ids.unsqueeze(1) * bpk
                                    + torch.arange(bpk, dtype=torch.int64, device=device)
                                ).reshape(-1)
                                k_start = kv_lo * bpk
                                skip = first_col - k_start
                                count = shared - first_col
                                table[req, first_col:shared] = hist_k[
                                    skip : skip + count
                                ].to(table.dtype)
                        if tail_blocks > 0:
                            tail_kv = cdiv(tail_blocks, bpk)
                            if next_off + tail_kv > g_share:
                                raise ValueError(
                                    f"real_rows needs {next_off + tail_kv} SWA blocks "
                                    f"in group {group}, only {g_share} available"
                                )
                            tail_ids = torch.tensor(
                                [
                                    self._real_context_pool_block(
                                        group, next_off + k, usable, share
                                    )
                                    for k in range(tail_kv)
                                ],
                                dtype=torch.int64,
                                device=device,
                            )
                            tail_k = (
                                tail_ids.unsqueeze(1) * bpk
                                + torch.arange(bpk, dtype=torch.int64, device=device)
                            ).reshape(-1)
                            table[req, shared : shared + tail_blocks] = tail_k[
                                :tail_blocks
                            ].to(table.dtype)
                            next_off += tail_kv
                else:
                    hist_blocks = min(max_hist_len // block_size, table.shape[1])
                    hist_kv_blocks = cdiv(hist_blocks, bpk)
                    next_off = hist_kv_blocks
                    for req, (d, q) in enumerate(zip(req_depths, query_lens)):
                        if d % block_size:
                            raise ValueError(
                                f"real_rows context {d} splits a {block_size}-token block"
                            )
                        shared = min(d // block_size, table.shape[1])
                        total_blocks = min(cdiv(d + q, block_size), table.shape[1])
                        tail_blocks = max(total_blocks - shared, 0)
                        if shared > 0:
                            shared_kv = cdiv(shared, bpk)
                            hist_ids = torch.tensor(
                                [
                                    self._real_context_pool_block(
                                        group, off, usable, share
                                    )
                                    for off in range(shared_kv)
                                ],
                                dtype=torch.int64,
                                device=device,
                            )
                            hist_k = (
                                hist_ids.unsqueeze(1) * bpk
                                + torch.arange(bpk, dtype=torch.int64, device=device)
                            ).reshape(-1)
                            table[req, :shared] = hist_k[:shared].to(table.dtype)
                        if tail_blocks > 0:
                            tail_kv = cdiv(tail_blocks, bpk)
                            g_share = self._real_context_group_share(group, share)
                            if next_off + tail_kv > g_share:
                                raise ValueError(
                                    f"real_rows needs {next_off + tail_kv} paged blocks "
                                    f"in group {group}, only {g_share} available"
                                )
                            tail_ids = torch.tensor(
                                [
                                    self._real_context_pool_block(
                                        group, next_off + k, usable, share
                                    )
                                    for k in range(tail_kv)
                                ],
                                dtype=torch.int64,
                                device=device,
                            )
                            tail_k = (
                                tail_ids.unsqueeze(1) * bpk
                                + torch.arange(bpk, dtype=torch.int64, device=device)
                            ).reshape(-1)
                            table[req, shared : shared + tail_blocks] = tail_k[
                                :tail_blocks
                            ].to(table.dtype)
                            next_off += tail_kv

        ids = getattr(self, "_real_dummy_token_ids", None)
        if ids is None:
            span = 1 << 20
            generator = torch.Generator().manual_seed(0)
            ids = torch.randint(
                1000,
                min(self.vocab_size, 100000),
                (span + self.input_buffers.input_ids.shape[0],),
                generator=generator,
                dtype=torch.int32,
            ).to(self.device)
            self._real_dummy_token_ids = ids
            self._real_dummy_block_counts = torch.tensor(
                [[table.shape[1]] * bt.max_num_reqs for table in bt.input_block_tables],
                dtype=torch.int32,
                device=self.device,
            )
        max_span = ids.shape[0] - self.input_buffers.input_ids.shape[0]
        if len(set(req_depths)) == 1 and num_reqs == 1:
            start = req_depths[0] % max_span
            input_batch.input_ids[:num_tokens].copy_(ids[start : start + num_tokens])
        else:
            q_starts = input_batch.query_start_loc_np
            for req, (d, q) in enumerate(zip(req_depths, query_lens)):
                s_dst = int(q_starts[req])
                s_src = d % max_span
                input_batch.input_ids[s_dst : s_dst + q].copy_(
                    ids[s_src : s_src + q]
                )
        input_batch.is_padding.fill_(False)
        tilelang_inputs.invalidate_gather_block_tables(bt.input_block_table_ptrs)

        tilelang_inputs.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            bt.input_block_table_ptrs,
            bt.block_table_strides,
            self._real_dummy_block_counts,
            bt.block_sizes_tensor,
            bt.slot_mapping_enabled,
            bt.slot_mapping_circular,
            bt.dcp_sharded,
            bt.slot_mappings,
            bt.cp_rank,
            bt.cp_size,
            bt.cp_interleave,
        )
        return bt.slot_mappings[:, : input_batch.num_tokens_after_padding]

    def _reserve_profile_scratch(self) -> None:
        from spark_ds41.expert_slots import GlobalExpertSlotPool

        active_pool = GlobalExpertSlotPool.get_active_pool()
        if active_pool is not None and not active_pool._allocated:
            active_pool.finalize_allocation()
            from spark_ds41.worker.mem_utils import reclaim_uma_memory

            reclaim_uma_memory(self.device, synchronize=False)
        model_lanes: dict[int, set[int]] = {}
        lane_modules: list[tuple[torch.nn.Module, int]] = []
        for model, lane in (
            (self.get_model(), 0),
            (self.get_draft_model(), getattr(self, "_draft_workspace_lane", 0)),
        ):
            if model is not None:
                for module in model.modules():
                    model_lanes.setdefault(id(module), set()).add(lane)
                    if hasattr(module, "reserve_profile_scratch"):
                        lane_modules.append((module, lane))
        seen: set[tuple[int, int]] = set()
        candidates: list[tuple[object, int]] = [
            (module, lane)
            for module in getattr(
                getattr(self, "compilation_config", None),
                "static_forward_context",
                {},
            ).values()
            for lane in sorted(model_lanes.get(id(module), {0}))
        ]
        candidates.extend(lane_modules)
        for module, lane in candidates:
            key = (id(module), lane)
            if key in seen:
                continue
            seen.add(key)
            reserve = getattr(module, "reserve_profile_scratch", None)
            if reserve is not None:
                with use_workspace_lane(lane):
                    if inspect.signature(reserve).parameters:
                        reserve(self.max_num_tokens)
                    else:
                        reserve()
        target_model = self.get_model()
        lora_rt = None
        for cand in (
            target_model,
            getattr(target_model, "model", None),
            getattr(getattr(target_model, "language_model", None), "model", None),
        ):
            lora_rt = getattr(cand, "lora_runtime", None) if cand is not None else None
            if lora_rt is not None:
                break
        if lora_rt is None:
            from spark_ds41.model import lora as lora_mod

            lora_rt = lora_mod.get_active_lora_runtime()
        if lora_rt is not None:
            lora_rt.reserve_profile_scratch(self.max_num_tokens)
        try:
            mgr = current_workspace_manager()
        except AssertionError:
            mgr = None
        if mgr is not None and hasattr(mgr, "reserve_by_lane"):
            mgr.reserve_by_lane()

    @torch.inference_mode()
    def _profile_deepseek_v4_attention(
        self, prepare_profile_state: Callable[[], None] | None = None
    ) -> None:
        """Include the maximum DeepSeek V4 prefill peak in KV admission.

        The generic profile omits attention and distributes its token budget
        across requests. DeepSeek V4 can execute the complete scheduler token
        budget as one prefill, where query projection and auxiliary-stream
        indexer work overlap. Run that reachable shape while multimodal encoder
        outputs from ``profile_run`` remain resident. A minimal temporary cache
        makes attention executable without reserving the production KV pool.
        """
        if getattr(getattr(self, "model_config", None), "architecture", None) not in {
            "DeepseekV4ForCausalLM",
            "DeepseekV4ForConditionalGeneration",
            "DeepseekV41ForCausalLM",
        }:
            return

        from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups

        # One block per KV cache group besides the null block: the groups
        # overlay the same memory, so a block shared by every group would let
        # one group read another's writes in its own format.
        groups = get_global_kv_cache_groups(
            self.vllm_config, [self.get_kv_cache_layer_configs()]
        )
        try:
            _init_minimal_kv_cache_for_profiling(self, num_blocks=1 + len(groups))
            if prepare_profile_state is not None:
                prepare_profile_state()
            self._dummy_run(
                self.max_num_tokens,
                skip_eplb=True,
                is_profile=True,
                single_request_prefill=True,
                profile_all_kv_cache_groups=True,
            )
            torch.accelerator.synchronize()
        finally:
            _teardown_profiling_state(self)

    def post_kv_cache_wake_up(self) -> None:
        self.block_tables.init_block_table_layout_tensors()

    def _speculator_needs_cudagraph_capture(self) -> bool:
        spec = getattr(self, "speculator", None)
        if spec is None:
            return False
        query_cg = getattr(spec, "query_cudagraph_manager", None)
        if query_cg is not None and query_cg.needs_capture():
            return True
        wants_ctx = getattr(spec, "wants_context_cudagraph_capture", None)
        return bool(callable(wants_ctx) and wants_ctx())

    def needs_cudagraph_capture(self) -> bool:
        return (
            super().needs_cudagraph_capture()
            or self._speculator_needs_cudagraph_capture()
        )

    @torch.inference_mode()
    def _capture_speculator_only(self, *, profile_only: bool = False) -> int:
        from vllm.compilation.counter import compilation_counter
        from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
        from vllm.v1.worker.workspace import lock_workspace
        from spark_ds41.worker.mem_utils import trim_host_heap

        compilation_counter.num_gpu_runner_capture_triggers += 1
        start_time = time.perf_counter()
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            trim_host_heap()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]
            with self.maybe_setup_dummy_loras(self.lora_config):
                if self.speculator is not None:
                    torch.accelerator.empty_cache()
                    trim_host_heap()
                    with self.draft_context():
                        self.speculator.capture()
                    torch.accelerator.empty_cache()
                    trim_host_heap()
                self.kv_connector.reset_capture_state()

        if self.adaptive_verification is not None and not profile_only:
            with self.maybe_setup_dummy_loras(self.lora_config):
                self.profile_adaptive_verification()
            gc.collect()

        torch.accelerator.empty_cache()
        trim_host_heap()
        end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            lock_workspace()
            from spark_ds41.worker import display_carveout

            display_carveout.start_checks()

        elapsed_time = time.perf_counter() - start_time
        cuda_graph_size = max(0, start_free_gpu_memory - end_free_gpu_memory)
        logger.info(
            "Speculator graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        if super().needs_cudagraph_capture() or not self._speculator_needs_cudagraph_capture():
            return super().capture_model(profile_only=profile_only)
        return self._capture_speculator_only(profile_only=profile_only)

    def _bind_dynamic_draft_depth_provider(self) -> None:
        av = getattr(self, "adaptive_verification", None)
        spec = getattr(self, "speculator", None)
        if av is None:
            return
        ms = getattr(self, "model_state", None)
        if ms is not None and getattr(ms, "_lite_req_ids", None) is not None:
            av._lite_req_ids = ms._lite_req_ids
        if (
            spec is not None
            and getattr(av, "_draft_depth_provider", None) is None
        ):
            supports = getattr(spec, "_supports_dynamic_draft_depth", None)
            provider = getattr(spec, "get_slot_draft_depths", None)
            if callable(supports) and supports() and callable(provider):
                av._draft_depth_provider = provider
        cg_mgr = getattr(self, "cudagraph_manager", None)
        if (
            cg_mgr is not None
            and hasattr(cg_mgr, "dispatch")
            and not getattr(cg_mgr, "_spark_av_mql_wrapped", False)
        ):
            orig_dispatch = cg_mgr.dispatch

            def _wrapped_dispatch(
                num_reqs,
                num_tokens,
                uniform_token_count,
                num_active_loras,
                max_query_len=None,
                num_ubatches=1,
            ):
                av_mql = getattr(av, "_batch_max_query_len", None)
                av._batch_max_query_len = None
                if (
                    av_mql is not None
                    and av_mql > 0
                    and max_query_len is not None
                    and av_mql < max_query_len
                ):
                    max_query_len = av_mql
                return orig_dispatch(
                    num_reqs,
                    num_tokens,
                    uniform_token_count,
                    num_active_loras,
                    max_query_len=max_query_len,
                    num_ubatches=num_ubatches,
                )

            cg_mgr.dispatch = _wrapped_dispatch
            cg_mgr._spark_av_mql_wrapped = True

    def profile_adaptive_verification(self) -> None:
        if self.adaptive_verification is None:
            return
        self._bind_dynamic_draft_depth_provider()
        if hasattr(self.adaptive_verification, "warm_tail_shapes"):
            assert self.cudagraph_manager is not None
            self.adaptive_verification.warm_tail_shapes(
                self._dummy_run,
                self.cudagraph_manager.captured_token_counts(),
            )
            self.adaptive_verification.load_draft_budget_kernels()
            return
        super().profile_adaptive_verification()

    def _build_moe_prefill_metadata(
        self, input_batch: InputBatch
    ) -> MoEPrefillMetadata | None:
        del input_batch
        return None

    def _language_model(self) -> nn.Module:
        """The model that owns the LM head (a multimodal wrapper delegates to it)."""
        model = self.model
        while getattr(model, "lm_head", None) is None and hasattr(
            model, "language_model"
        ):
            model = model.language_model
        return model

    def _greedy_verification_available(self) -> bool:
        if self._greedy_verification is None:
            language_model = self._language_model()
            processor = getattr(language_model, "logits_processor", None)
            head = getattr(language_model, "lm_head", None)
            self._greedy_verification = bool(
                type(self.rejection_sampler)
                in (RejectionSampler, SparkRejectionSampler)
                and self.rejection_sampler.watermark_key is None
                and self.rejection_sampler.synthetic_conditional_rates is None
                and self.sampler is not None
                and not isinstance(self.sampler, GPUWatermarkSampler)
                and not self.sampler.compute_nans
                and not self.sampler.return_sampling_mask
                and self.sampler.trace_replay_state is None
                and self.batch_sharder is None
                and hasattr(self.model, "compute_logits_local")
                and hasattr(getattr(head, "shard_indices", None), "num_org_elements")
                and processor is not None
                and processor.scale == 1.0
                and processor.soft_cap is None
            )
            logger.info(
                "Greedy verification from vocabulary shards: %s",
                "on" if self._greedy_verification else "off",
            )
        return self._greedy_verification

    def _sampled_verification_available(self) -> bool:
        if self._sampled_verification is None:
            self._sampled_verification = bool(
                self._greedy_verification_available()
                and self.rejection_sampler is not None
                and self.rejection_sampler.use_block_verification
                and getattr(self.speculator, "draft_logits", None) is None
                and self.sampler is not None
                and not getattr(self.sampler, "use_fp64_gumbel", False)
            )
            logger.info(
                "Sampled verification from vocabulary shards: %s",
                "on" if self._sampled_verification else "off",
            )
        return self._sampled_verification

    def _coupled_verification_available(self) -> bool:
        cached = getattr(self, "_coupled_verification", None)
        if cached is None:
            from spark_ds41.tilelang.vocab import is_cert_sampled_enabled

            cached = bool(
                self._greedy_verification_available()
                and self.rejection_sampler is not None
                and hasattr(self.speculator, "_coupled_temperature")
                and getattr(self.speculator, "draft_logits", None) is None
                and self.sampler is not None
                and not getattr(self.sampler, "use_fp64_gumbel", False)
            )
            self._coupled_verification = cached
            logger.info(
                "Coupled Gumbel-Max verification from vocabulary shards (CERT=2=%s): %s",
                "on" if is_cert_sampled_enabled() else "off",
                "on" if cached else "off",
            )
        return cached

    def declare_step_kernels(self) -> None:
        """Declare the kernels that input preparation, sampling, greedy
        verification and the drafter launch: for the runner's buffers, the loaded
        LM head's dtype and vocabulary shards, and the block tables of the KV cache
        groups its spec gives (the KV cache does not exist yet). Input preparation
        and the commit of sampled tokens (TileLang) run on every rank; a stage
        before the last commits the last stage's tokens without query starts or
        output-token counts. Sampling and verification run on the last.

        The worker calls this while preparing kernels, after the engine core set
        the KV cache layout the groups depend on.
        """
        from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups

        kv_cache_groups = get_global_kv_cache_groups(
            self.vllm_config, [self.get_kv_cache_layer_configs()]
        )
        add_kv_sharing_layers_to_kv_cache_groups(
            get_shared_kv_cache_layers(self.vllm_config), kv_cache_groups
        )
        kernel_block_sizes = select_kernel_block_sizes(
            kv_cache_groups, self.vllm_config
        )
        self._register_kv_cache_warmups(kv_cache_groups, kernel_block_sizes)
        # The manager is built with the KV cache, after preparation; the
        # speculator's flag is what decides it exists.
        spec_cfg = getattr(self, "speculative_config", None)
        adaptive = bool(
            getattr(self.speculator, "enable_adaptive_verification", False)
            if getattr(self, "is_last_pp_rank", True)
            else (
                spec_cfg is not None
                and spec_cfg.enable_adaptive_verification
            )
        )
        dead_rows = (
            adaptive
            and dead_rows_enabled(self.vllm_config)
            and self.batch_sharder is None
        )
        samples = self.is_last_pp_rank and not self.is_pooling_model
        if not samples:
            # A stage before the last commits what the last stage sampled.
            commits = () if self.is_pooling_model else ((False, False, False),)
        elif getattr(self.vllm_config, "use_request_boundary_checkpoints", False):
            # With boundary captures, and logits-only steps without query starts.
            commits = ((True, True, True), (True, False, False), (True, True, False))
        else:
            commits = ((True, True, False),)
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        declare_input_batch_kernels(
            num_lookahead=self.req_states.next_prefill_tokens.shape[0],
            num_speculative_steps=self.req_states.draft_tokens.shape[-1],
            num_new_sampled_tokens=self.model_state.num_new_sampled_tokens_per_step,
            dead_rows=dead_rows,
            draft_widths=(
                (num_draft_steps, self.req_states.draft_tokens.shape[-1])
                if 0 < num_draft_steps < self.req_states.draft_tokens.shape[-1]
                else ()
            ),
            # The sampler's one column, and verification's num_speculative_steps + 1.
            sampled_widths=tuple(
                dict.fromkeys(
                    (1,)
                    + (
                        (num_draft_steps + 1,)
                        if num_draft_steps
                        and num_draft_steps != self.num_speculative_steps
                        else ()
                    )
                    + (
                        (self.num_speculative_steps + 1,)
                        if self.num_speculative_steps
                        else ()
                    )
                )
            ),
            commits=commits,
        )
        if self.num_speculative_steps:
            draft_dtype = self.req_states.draft_tokens.dtype
            if self.speculator is not None:
                # The commit of a step's drafts (sample_tokens), and of a boundary
                # checkpoint's replayed drafts.
                tilelang_inputs.declare(
                    lambda: tilelang_inputs.scatter_rows_calls(
                        torch.int64,
                        draft_dtype,
                        gather=not getattr(getattr(self, "draft_tokens_handler", None), "track_consumed_drafts", False),
                    )
                    + (
                        tilelang_inputs.scatter_rows_calls(
                            torch.int64, draft_dtype, gather=False
                        )
                        if getattr(self.vllm_config, "use_request_boundary_checkpoints", False)
                        and not getattr(getattr(self, "draft_tokens_handler", None), "track_consumed_drafts", False)
                        else []
                    )
                )
            if getattr(getattr(self, "draft_tokens_handler", None), "track_consumed_drafts", False):
                # The drafts a step's inputs consumed, handed back to the
                # scheduler for grammar validation (set_consumed_draft_tokens).
                # Runs on every PP rank, including non-last ranks where self.speculator is None.
                tilelang_inputs.declare(
                    lambda: tilelang_inputs.gather_rows_calls(torch.int64, draft_dtype)
                )
        if envs.VLLM_MOE_SKIP_PADDING:
            # The target's padding rows (prepare_inputs).
            tilelang_inputs.declare(tilelang_inputs.padding_rows_calls)
        if adaptive:
            step_widths = tuple(
                dict.fromkeys(
                    (num_draft_steps, self.num_speculative_steps)
                    if num_draft_steps > 0
                    else (self.num_speculative_steps,)
                )
            )
            tilelang_inputs.declare(
                lambda: [
                    call
                    for steps in step_widths
                    for call in (
                        tilelang_inputs.adaptive_offsets_calls(
                            steps + self.model_state.num_new_sampled_tokens_per_step
                        )
                        + tilelang_inputs.assign_draft_budget_calls(steps)
                    )
                ]
                + tilelang_inputs.scatter_rows_calls(
                    torch.int64, torch.float32, gather=False
                )
                + tilelang_inputs.scatter_rows_pair_calls(torch.int64, torch.float32)
                # The new requests' confidences (apply_staged_writes).
                + tilelang_inputs.fill_rows_calls(torch.int64, torch.float32)
            )
        self.req_states.register_warmups()
        if getattr(self, "copy_drafter", None) is not None:
            self.copy_drafter.register_warmups()
        if self.is_pooling_model or not self.is_last_pp_rank:
            tilelang_inputs.declare(
                tilelang_inputs.post_update_num_computed_tokens_calls
            )
        if not samples:
            return
        assert self.sampler is not None
        register_input_batch_warmups(dead_rows=dead_rows)
        # The hidden rows the LM head projects (gather_hidden_rows).
        hidden_size = self.model_config.get_hidden_size()
        tilelang_inputs.declare(
            lambda: tilelang_inputs.gather_hidden_rows_calls(self.dtype, hidden_size)
        )
        # The logits rows' inputs (InputBatch.logits_rows): every batch's logits
        # indices are int64, a dummy's too.
        tilelang_inputs.declare(
            lambda: tilelang_inputs.logits_rows_calls(torch.int32)
            + tilelang_inputs.logits_rows_calls(torch.int64)
        )

        language_model = self._language_model()
        head = getattr(language_model, "lm_head", None)
        processor = getattr(language_model, "logits_processor", None)
        if isinstance(head, VocabParallelEmbedding) and isinstance(
            processor, LogitsProcessor
        ):
            if hasattr(processor, "declare_kernels"):
                processor.declare_kernels()
            vocab_size = processor.org_vocab_size
            # compute_logits gathers the padded vocabulary shards and drops the
            # padding columns. Logits processing copies them to FP32 densely: rows
            # vocab_size apart, or as gathered when there is a single row.
            head_dtype = processor.head_dtype or head.weight.dtype
            logits = ((head_dtype, head.num_embeddings_padded),)
            processed_strides = tuple(
                dict.fromkeys((vocab_size, head.num_embeddings_padded))
            )
            if hasattr(self.sampler, "register_warmups"):
                self.sampler.register_warmups(
                    logits=logits,
                    processed_logits_strides=processed_strides,
                    vocab_size=vocab_size,
                )
            if hasattr(self.rejection_sampler, "register_warmups"):
                self.rejection_sampler.shared_noise_drafts = hasattr(
                    self.speculator, "_coupled_temperature"
                )
                for _rej_steps in dict.fromkeys(
                    (num_draft_steps, self.num_speculative_steps)
                    if num_draft_steps > 0
                    else (self.num_speculative_steps,)
                ):
                    self.rejection_sampler.register_warmups(
                        logits=logits,
                        vocab_size=vocab_size,
                        num_speculative_steps=_rej_steps,
                        dead_rows=dead_rows,
                    )
            if self.prompt_logprobs_worker is not None:
                self.prompt_logprobs_worker.register_warmups(
                    logits=logits,
                    vocab_size=vocab_size,
                    all_token_ids_stride=self.req_states.all_token_ids.gpu.stride(0),
                )
            if self.structured_outputs_worker is not None:
                self.structured_outputs_worker.register_warmups(
                    logits=logits,
                    vocab_size=vocab_size,
                    invalid_spec_tokens=self.speculative_config is not None,
                )
            if getattr(self, "sink", None) is not None:
                self.sink.register_warmups(
                    logits=logits,
                    processed_logits_strides=processed_strides,
                    sampled_widths=tuple(
                        dict.fromkeys(
                            (1,)
                            + (
                                (num_draft_steps + 1,)
                                if num_draft_steps > 0
                                and num_draft_steps != self.num_speculative_steps
                                else ()
                            )
                            + (
                                (self.num_speculative_steps + 1,)
                                if self.num_speculative_steps > 0
                                else ()
                            )
                        )
                    ),
                    bin_counts_stride=self.sampler.penalties_state.output_bin_counts.stride(
                        0
                    ),
                    vocab_size=vocab_size,
                    logits_mode=self.sampler.logprobs_mode
                    in ("raw_logits", "processed_logits"),
                    hidden_dtypes=(self.dtype,),
                )
            elif getattr(self, "_use_spark_tilelang", False):
                from spark_ds41.sampling import tilelang_sampling

                tilelang_sampling.declare(
                    lambda: tilelang_sampling.quarantine_calls(
                        NUM_SINK_EVENT_FIELDS, (self.dtype,)
                    )
                )
        if self.rejection_sampler is not None and self._greedy_verification_available():
            assert head is not None and processor is not None
            shard = head.shard_indices
            sink_obj = getattr(self, "sink", None)
            greedy_num_alts = (
                int(sink_obj.num_alternates)
                if sink_obj is not None and getattr(sink_obj, "rejection", False)
                else 0
            )
            greedy_step_widths = tuple(
                dict.fromkeys(
                    (
                        num_draft_steps,
                        self.rejection_sampler.num_speculative_steps,
                    )
                    if num_draft_steps > 0
                    else (self.rejection_sampler.num_speculative_steps,)
                )
            )
            register_greedy_verification_warmups(
                logits_dtype=(processor.head_dtype or head.weight.dtype),
                logits_stride=head.num_embeddings_per_partition,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=get_tensor_model_parallel_world_size(),
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                step_widths=greedy_step_widths,
                num_alternates=greedy_num_alts,
            )
            from spark_ds41.lite import get_lite_config

            tcfg = get_lite_config(getattr(self, "vllm_config", None))
            if (
                tcfg.enabled
                and tcfg.speculative.relax_acceptance
                and hasattr(head, "packed_bf16_exponent_base")
            ):
                from spark_ds41.sampling.lite_greedy import (
                    declare_lite_greedy_kernels,
                )

                lite_top_k = max(
                    int(tcfg.speculative.relax_top_k),
                    int(sink_obj.num_candidates)
                    if sink_obj is not None and getattr(sink_obj, "rejection", False)
                    else 2,
                )
                declare_lite_greedy_kernels(
                    step_widths=greedy_step_widths,
                    tp_size=get_tensor_model_parallel_world_size(),
                    k=lite_top_k,
                    num_alternates=greedy_num_alts,
                )
            if self._coupled_verification_available():
                coupled_top_ks: list[int] = [1]
                if sink_obj is not None and getattr(sink_obj, "rejection", False):
                    coupled_top_ks.append(int(sink_obj.num_candidates))
                if tcfg.enabled and tcfg.speculative.relax_acceptance:
                    coupled_top_ks.append(
                        max(
                            int(tcfg.speculative.relax_top_k),
                            int(sink_obj.num_candidates)
                            if sink_obj is not None
                            and getattr(sink_obj, "rejection", False)
                            else 2,
                        )
                    )
                register_coupled_verification_warmups(
                    logits_dtype=(processor.head_dtype or head.weight.dtype),
                    tp_size=get_tensor_model_parallel_world_size(),
                    num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                    step_widths=greedy_step_widths,
                    top_ks=tuple(dict.fromkeys(coupled_top_ks)),
                )
        if (
            self.rejection_sampler is not None
            and getattr(self, "_sampled_verification_available", lambda: False)()
        ):
            assert head is not None and processor is not None
            sink_obj = getattr(self, "sink", None)
            sink_num_alternates = (
                int(sink_obj.num_alternates)
                if sink_obj is not None and getattr(sink_obj, "rejection", False)
                else 0
            )
            register_sampled_verification_warmups(
                logits_dtype=(processor.head_dtype or head.weight.dtype),
                shard_vocab_size=head.num_embeddings_per_partition,
                tp_size=get_tensor_model_parallel_world_size(),
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                step_widths=tuple(
                    dict.fromkeys(
                        (
                            num_draft_steps,
                            self.rejection_sampler.num_speculative_steps,
                        )
                        if num_draft_steps > 0
                        else (self.rejection_sampler.num_speculative_steps,)
                    )
                ),
                dead_rows=dead_rows,
                num_alternates=sink_num_alternates,
            )
        if isinstance(self.speculator, DFlashSpeculator):
            self.speculator.register_warmups(
                self._draft_block_table_layouts(kv_cache_groups, kernel_block_sizes)
            )
        draft_logits = getattr(self.speculator, "draft_logits", None)
        if draft_logits is not None:
            # Probabilistic drafting samples the draft logits with the logits
            # cache: the head's dtype, or the cache's when it scatters into it.
            head_dtype = getattr(processor, "head_dtype", None)
            register_drafting_warmups(
                logits_dtypes=tuple(
                    dtype
                    for dtype in (head_dtype, draft_logits.dtype, torch.float32)
                    if dtype is not None
                ),
                cache_dtype=draft_logits.dtype,
                vocab_size=draft_logits.shape[-1],
                use_fp64=self.model_config.use_fp64_gumbel,
            )

    def _register_kv_cache_warmups(
        self, kv_cache_groups: list[KVCacheGroup], kernel_block_sizes: list[int]
    ) -> None:
        """Declare the staged writes, the block-table kernels and KV block zeroing
        for the KV cache groups ``initialize_kv_cache`` will receive (their layout
        does not depend on the number of blocks)."""
        # Every staged tensor's write (request and sampling states, block
        # tables): the kernels are keyed by element type alone.
        declare_staged_write_kernels()
        if not kv_cache_groups:
            return
        declare_block_table_kernels(
            cp_size=self.dcp_size,
            cp_interleave=self.parallel_config.cp_kv_cache_interleave_size,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=0, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        )
        if not getattr(kv_cache_config, "needs_kv_cache_zeroing", False):
            return
        # KVBlockZeroer clears each attention layer's kernel-block page.
        page_sizes = [
            layer_spec.page_size_bytes
            // (layer_spec.block_size // kernel_block_sizes[group_id])
            for group_id, group in enumerate(kv_cache_groups)
            if group_id < len(kernel_block_sizes)
            for layer_spec in group.kv_cache_specs.values()
            if isinstance(layer_spec, AttentionSpec)
        ]
        if page_sizes:
            declare_zero_kv_blocks_kernel()

    def _draft_block_table_layouts(
        self, kv_cache_groups: list[KVCacheGroup], kernel_block_sizes: list[int]
    ) -> list[DraftBlockTableLayout]:
        """The block table of each KV cache group the drafter attends through, as
        ``initialize_kv_cache`` lays it out for memory profiling's minimal KV
        cache and for serving's."""
        assert isinstance(self.speculator, DraftModelSpeculator)
        max_len = self._block_table_max_model_len()
        layouts = []
        for group_id, group in enumerate(kv_cache_groups):
            if self.speculator.draft_attn_layer_names.isdisjoint(group.layer_names):
                continue
            layer_spec = next(iter(group.kv_cache_specs.values()))
            cp_size = self._group_cp_size(layer_spec)
            layouts.append(
                DraftBlockTableLayout(
                    group_id=group_id,
                    width=group.block_table_width(self.vllm_config, max_len),
                    kernel_block_size=group.block_size,
                    cp_rank=self.dcp_rank if cp_size > 1 else 0,
                    cp_size=cp_size,
                    cp_interleave=(
                        self.parallel_config.cp_kv_cache_interleave_size
                        if cp_size > 1
                        else 1
                    ),
                )
            )
        return layouts

    def _batch_verifies_greedily(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        num_draft_tokens: int,
        has_structured_output: bool,
    ) -> bool:
        if (
            has_structured_output
            or num_reqs == 0
            or num_draft_tokens == 0
            or not self._greedy_verification_available()
        ):
            return False
        assert self.sampler is not None
        states = self.sampler.sampling_states
        any_full_vocab = getattr(
            self.sampler, "any_full_vocab_logits_processing", None
        )
        needs_full_vocab = (
            any_full_vocab(idx_mapping_np)
            if callable(any_full_vocab)
            else bool(np.any(self.sampler.needs_logits_processing[idx_mapping_np]))
        )
        # No logprobs: neither top logprobs nor logprob_token_ids.
        return bool(
            np.all(states.temperature.np[idx_mapping_np] == 0.0)
            and not needs_full_vocab
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _verifies_greedily(
        self, input_batch: InputBatch, grammar_output: GrammarOutput | None
    ) -> bool:
        """An all-greedy verification step that nothing else reads the logits of."""
        return self._batch_verifies_greedily(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            input_batch.num_draft_tokens,
            grammar_output is not None,
        )

    def _lite_special_token_ids(self) -> tuple[int, int, int, int, int]:
        from spark_ds41.sampling.lite_greedy import (
            DEFAULT_DSML_TOKEN_ID,
            DEFAULT_EOS_TOKEN_ID,
            DEFAULT_SPECIAL_ID_FLOOR,
            DEFAULT_THINK_END_ID,
            DEFAULT_THINK_START_ID,
        )

        cached = getattr(self, "_cached_lite_special_ids", None)
        if cached is not None:
            return cached
        rcfg = getattr(getattr(self, "vllm_config", None), "reasoning_config", None)
        start_ids = getattr(rcfg, "reasoning_start_token_ids", None) or ()
        nat_end_ids = getattr(rcfg, "natural_reasoning_end_token_ids", None) or ()
        end_ids = getattr(rcfg, "reasoning_end_token_ids", None) or ()
        think_start = int(start_ids[0]) if start_ids else DEFAULT_THINK_START_ID
        if nat_end_ids:
            think_end = int(nat_end_ids[-1])
        elif DEFAULT_THINK_END_ID in end_ids:
            think_end = DEFAULT_THINK_END_ID
        elif end_ids:
            think_end = int(end_ids[-1])
        else:
            think_end = DEFAULT_THINK_END_ID
        hf_cfg = getattr(getattr(self, "model_config", None), "hf_config", None)
        raw_eos = getattr(hf_cfg, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple)):
            eos_id = int(raw_eos[0]) if raw_eos else DEFAULT_EOS_TOKEN_ID
        elif isinstance(raw_eos, int):
            eos_id = int(raw_eos)
        else:
            eos_id = DEFAULT_EOS_TOKEN_ID
        special_floor = min(think_start, DEFAULT_SPECIAL_ID_FLOOR)
        ids = (
            think_start,
            think_end,
            DEFAULT_DSML_TOKEN_ID,
            eos_id,
            special_floor,
        )
        self._cached_lite_special_ids = ids
        return ids

    def _lite_thinking_pulse_steps(self, sampler: Any) -> int:
        tbs = getattr(sampler, "thinking_budget_state", None)
        end_ids_obj = getattr(tbs, "reasoning_end_token_ids", None)
        if end_ids_obj is not None and hasattr(end_ids_obj, "numel"):
            return max(2, int(end_ids_obj.numel()))
        if isinstance(end_ids_obj, (list, tuple)):
            return max(2, len(end_ids_obj))
        rcfg = getattr(getattr(self, "vllm_config", None), "reasoning_config", None)
        rcfg_end = getattr(rcfg, "reasoning_end_token_ids", None) or ()
        return max(2, len(rcfg_end))

    def _sync_lite_thinking_budget(self, input_batch: InputBatch) -> None:
        """Pulse ``sampler.set_forced_thinking_end`` for ``max(2, len(end_ids))`` decode
        steps when a ``lite`` slot reaches ``lite.thinking_token_budget`` without an
        explicit budget."""
        ms = getattr(self, "model_state", None)
        sampler = getattr(self, "sampler", None)
        if ms is None or sampler is None:
            return
        auto_slots = getattr(ms, "_lite_auto_budget_slots", None)
        pulse_steps = getattr(ms, "_lite_budget_pulse_steps", None)
        if not auto_slots and not pulse_steps:
            return
        tcfg = getattr(ms, "_lite_cfg", None)
        budget = getattr(tcfg, "thinking_token_budget", None) if tcfg is not None else None
        if budget is None or budget <= 0:
            if pulse_steps:
                pulse_steps.clear()
                sampler.set_forced_thinking_end(set())
            return
        done_slots = ms._lite_budget_done_slots
        req_states = getattr(self, "req_states", None)
        if req_states is None:
            return
        computed_np = getattr(req_states, "num_computed_tokens_np", None)
        prompt_len_obj = getattr(req_states, "prompt_len", None)
        prompt_np = getattr(prompt_len_obj, "np", None)
        if computed_np is None or prompt_np is None:
            return

        pulse_fn = getattr(self, "_lite_thinking_pulse_steps", None)
        pulse_len = (
            pulse_fn(sampler)
            if callable(pulse_fn)
            else SparkModelRunnerMixin._lite_thinking_pulse_steps(self, sampler)
        )
        active_forced: set[int] = set()
        batch_slots = input_batch.idx_mapping_np[: input_batch.num_reqs]
        prefilled = getattr(input_batch, "num_computed_prefill_tokens_np", None)
        prefill_len = getattr(input_batch, "prefill_len_np", None)
        for row, raw_slot in enumerate(batch_slots):
            slot = int(raw_slot)
            if slot not in auto_slots or slot in done_slots:
                continue
            # A resumed request's prefill chunk emits nothing, so a pulse spent on
            # it would never reach a token.
            if (
                prefilled is not None
                and prefill_len is not None
                and prefilled[row] + input_batch.num_scheduled_tokens[row]
                < prefill_len[row]
            ):
                continue
            gen_tokens = int(computed_np[slot]) - int(prompt_np[slot])
            if gen_tokens < budget:
                continue
            step_num = int(pulse_steps.get(slot, 0))
            if step_num < pulse_len:
                active_forced.add(slot)
                pulse_steps[slot] = step_num + 1
            else:
                pulse_steps.pop(slot, None)
                done_slots.add(slot)

        # Preserve any non-scheduled slot mid-pulse until its next decode step.
        batch_slot_set = {int(s) for s in batch_slots}
        for slot, step_num in list(pulse_steps.items()):
            if (
                slot not in batch_slot_set
                and 0 < step_num < pulse_len
                and slot in auto_slots
            ):
                active_forced.add(slot)

        if active_forced or getattr(
            sampler.thinking_budget_state, "_forced_reqs", None
        ):
            sampler.set_forced_thinking_end(active_forced)

    def _verify_greedily(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None = None,
        *,
        cut_cols: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """The rejection sampler's output for an all-greedy step, without the
        logits all-gather: exact argmax for stock requests, and guarded near-tie
        top-K acceptance for marked ``lite`` requests."""
        assert self.rejection_sampler is not None and self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        drafts, pos = logits_rows(input_batch)
        rejection = self.sink is not None and self.sink.rejection
        any_min_tokens = getattr(self.sampler, "any_shard_min_tokens_mask", None)
        has_min_tokens = bool(
            callable(any_min_tokens) and any_min_tokens(input_batch.idx_mapping_np)
        )
        ms = getattr(self, "model_state", None)
        tcfg = getattr(ms, "_lite_cfg", None)
        lite_ids = getattr(ms, "_lite_req_ids", None)
        lite_reqs_buf = getattr(ms, "lite_requests", None)
        has_lite_relax = bool(
            tcfg is not None
            and tcfg.enabled
            and tcfg.speculative.relax_acceptance
            and lite_ids
            and lite_reqs_buf is not None
            and not lite_ids.isdisjoint(input_batch.req_ids)
            and not has_min_tokens
            and hasattr(head, "tilelang_vocab_greedy")
            and hasattr(head, "packed_bf16_exponent_base")
            and (not rejection or self.sink.num_candidates <= 16)
        )
        local_logits: torch.Tensor | None = None
        row_topk: torch.Tensor | None = None
        pairs: torch.Tensor | None = None
        lite_top_k: int = 0
        if has_lite_relax:
            assert tcfg is not None
            lite_top_k = max(
                int(tcfg.speculative.relax_top_k),
                int(self.sink.num_candidates) if rejection and self.sink is not None else 2,
            )
            if rejection:
                assert self.sink is not None and sink_flags is not None
                if cut_cols is None:
                    cut_cols = self.sink.cut_cols(
                        sink_flags,
                        drafts,
                        input_batch.cu_num_logits,
                        input_batch.num_reqs,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                    )
            row_topk = vocab_parallel_topk_from_head(
                head,
                sample_hidden_states,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
                cut_cols=cut_cols if rejection else None,
                top_k=lite_top_k,
            )
        elif (
            not has_min_tokens
            and hasattr(head, "tilelang_vocab_greedy")
            and (
                not rejection
                or (
                    hasattr(head, "packed_bf16_exponent_base")
                    and self.sink.num_candidates <= 16
                )
            )
        ):
            if rejection:
                assert self.sink is not None and sink_flags is not None
                logger.info_once(
                    "Using certified W_q screened greedy verification under sink rejection (top_k=%d)",
                    self.sink.num_candidates,
                )
                if cut_cols is None:
                    cut_cols = self.sink.cut_cols(
                        sink_flags,
                        drafts,
                        input_batch.cu_num_logits,
                        input_batch.num_reqs,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                    )
                row_topk = vocab_parallel_topk_from_head(
                    head,
                    sample_hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    cut_cols=cut_cols,
                    top_k=self.sink.num_candidates,
                )
            else:
                pairs = vocab_parallel_pairs_from_head(
                    head,
                    sample_hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                )
        else:
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            if has_min_tokens:
                if hasattr(input_batch, "ensure_expanded_idx_mapping"):
                    input_batch.ensure_expanded_idx_mapping(self.input_buffers)
                self.sampler.apply_shard_min_tokens_mask(
                    local_logits,
                    input_batch.expanded_idx_mapping,
                    input_batch.idx_mapping_np,
                    pos,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            if rejection:
                assert self.sink is not None and sink_flags is not None
                # The rank that holds a sunk draft's column masks it.
                self.sink.cut(
                    local_logits,
                    sink_flags,
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            pairs = vocab_parallel_pairs(
                local_logits,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
            )
        greedy_steps = min(
            getattr(
                self,
                "_step_draft_steps",
                self.rejection_sampler.num_speculative_steps,
            ),
            self.rejection_sampler.num_speculative_steps,
        )
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        fused_alts: torch.Tensor | None = None
        if has_lite_relax and row_topk is not None:
            from spark_ds41.sampling.lite_greedy import (
                lite_greedy_rejection_sample_fused,
            )

            assert tcfg is not None and lite_reqs_buf is not None
            ts_id, te_id, dsml_id, eos_id, sp_floor = self._lite_special_token_ids()
            sampled, num_sampled, num_rejected, fused_alts = (
                lite_greedy_rejection_sample_fused(
                    row_topk,
                    drafts,
                    input_batch.cu_num_logits,
                    greedy_steps,
                    input_batch.seq_lens,
                    input_batch.idx_mapping,
                    self.sampler.req_states.prefill_len.gpu,
                    lite_reqs_buf.gpu,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.total_len.gpu,
                    k=lite_top_k,
                    relax_top_k=tcfg.speculative.relax_top_k,
                    relax_max_gap=tcfg.speculative.relax_max_gap,
                    think_relax_max_gap=tcfg.speculative.think_relax_max_gap,
                    anti_repeat_window=tcfg.speculative.anti_repeat_window,
                    think_start_id=ts_id,
                    think_end_id=te_id,
                    dsml_token_id=dsml_id,
                    eos_token_id=eos_id,
                    special_id_floor=sp_floor,
                    dead_row_cut=dead_row_cut,
                    num_alternates=(
                        int(self.sink.num_alternates)
                        if rejection and self.sink is not None
                        else 0
                    ),
                )
            )
        elif row_topk is not None:
            assert self.sink is not None
            sampled, num_sampled, num_rejected, fused_alts = (
                greedy_rejection_sample_fused(
                    row_topk,
                    drafts,
                    input_batch.cu_num_logits,
                    greedy_steps,
                    input_batch.seq_lens,
                    input_batch.idx_mapping,
                    self.sampler.req_states.prefill_len.gpu,
                    dead_row_cut=dead_row_cut,
                    pair_width=2 * self.sink.num_candidates,
                    idx_offset=self.sink.num_candidates,
                    k=self.sink.num_candidates,
                    num_alternates=self.sink.num_alternates,
                )
            )
        else:
            assert pairs is not None
            sampled, num_sampled, num_rejected, _ = greedy_rejection_sample_fused(
                pairs,
                drafts,
                input_batch.cu_num_logits,
                greedy_steps,
                input_batch.seq_lens,
                input_batch.idx_mapping,
                self.sampler.req_states.prefill_len.gpu,
                dead_row_cut=dead_row_cut,
            )
        output = SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
        if rejection:
            assert self.sink is not None
            if self.sink.num_alternates == 0:
                output.sink_alternates = SinkAlternates(
                    torch.empty(
                        (input_batch.num_reqs, 0),
                        dtype=torch.int64,
                        device=sample_hidden_states.device,
                    )
                )
            elif fused_alts is not None:
                output.sink_alternates = SinkAlternates(fused_alts)
            elif row_topk is not None:
                output.sink_alternates = SinkAlternates(
                    self.sink.alternates_of_greedy_top_candidates(
                        row_topk,
                        input_batch.cu_num_logits,
                        num_sampled,
                        sampled,
                        tp_size,
                    )
                )
            else:
                assert local_logits is not None
                output.sink_alternates = SinkAlternates(
                    self.sink.alternates_of_greedy_shards(
                        local_logits,
                        input_batch.cu_num_logits,
                        num_sampled,
                        sampled,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                        tp_size,
                    )
                )
        return output

    def _batch_verifies_coupled(
        self,
        idx_mapping_np: np.ndarray,
        req_ids: list[str] | tuple[str, ...],
        num_reqs: int,
        num_draft_tokens: int,
        has_structured_output: bool,
    ) -> bool:
        """Whether a batch routes through Coupled Gumbel-Max verification
        (lossless scale=1.0, CERT=2, relax=False for stock T > 0 batches;
        lite T > 0 uses configured gcouple_scale while lite T == 0 in mixed
        batches retains guarded near-tie relaxation; requires no top_p/top_k/
        penalties, grammar, or logprobs)."""
        if (
            has_structured_output
            or num_reqs == 0
            or num_draft_tokens == 0
            or not self._coupled_verification_available()
        ):
            return False
        assert self.sampler is not None
        any_full_vocab = getattr(
            self.sampler, "any_full_vocab_logits_processing", None
        )
        needs_full_vocab = (
            any_full_vocab(idx_mapping_np)
            if callable(any_full_vocab)
            else bool(np.any(self.sampler.needs_logits_processing[idx_mapping_np]))
        )
        if needs_full_vocab or self.sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return False
        states = self.sampler.sampling_states
        return bool(np.any(states.temperature.np[idx_mapping_np[:num_reqs]] > 0.0))

    def _verifies_coupled(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> bool:
        return self._batch_verifies_coupled(
            input_batch.idx_mapping_np,
            input_batch.req_ids,
            input_batch.num_reqs,
            input_batch.num_draft_tokens,
            grammar_output is not None,
        )

    def _coupled_lite_greedy_mask(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        lite_np: np.ndarray,
        temps_np: np.ndarray,
    ) -> tuple[bool, torch.Tensor | None]:
        """Build a CUDA-graph-safe per-slot int32 mask that is ``1`` ONLY on
        ``(lite == 1 and T == 0.0)`` slots so ``T == 0`` lite requests keep
        guarded near-tie relaxation in mixed ``T > 0`` batches while all ``T > 0``
        requests and all stock requests verify with 0-ULP exactness."""
        batch_slots = idx_mapping_np[:num_reqs]
        has_greedy_lite = False
        for raw_slot in batch_slots:
            s = int(raw_slot)
            if 0 <= s < len(lite_np) and lite_np[s] != 0 and float(temps_np[s]) == 0.0:
                has_greedy_lite = True
                break
        if not has_greedy_lite:
            return False, None
        cap = int(len(lite_np))
        gpu_buf = getattr(self, "_coupled_lite_greedy_gpu", None)
        if gpu_buf is None or gpu_buf.shape[0] < cap or gpu_buf.device != self.device:
            gpu_buf = torch.zeros(cap, dtype=torch.int32, device=self.device)
            self._coupled_lite_greedy_gpu = gpu_buf
        if gpu_buf.is_cuda:
            ring = getattr(self, "_coupled_lite_greedy_ring", None)
            if ring is None or ring.shape[1] < cap:
                ring = torch.zeros((4, cap), dtype=torch.int32, pin_memory=True)
                self._coupled_lite_greedy_ring = ring
                self._coupled_lite_greedy_ring_idx = 0
            rslot = (getattr(self, "_coupled_lite_greedy_ring_idx", 0) + 1) & 3
            self._coupled_lite_greedy_ring_idx = rslot
            host_np = ring.numpy()[rslot, :cap]
            host_np.fill(0)
        else:
            host_np = np.zeros(cap, dtype=np.int32)
        for raw_slot in batch_slots:
            s = int(raw_slot)
            if 0 <= s < cap and lite_np[s] != 0 and float(temps_np[s]) == 0.0:
                host_np[s] = 1
        if gpu_buf.is_cuda:
            ring = self._coupled_lite_greedy_ring
            gpu_buf[:cap].copy_(ring[self._coupled_lite_greedy_ring_idx, :cap], non_blocking=True)
        else:
            gpu_buf[:cap].copy_(torch.from_numpy(host_np))
        return True, gpu_buf

    def _verify_coupled(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """Exact Coupled Gumbel-Max verification across mixed ``T == 0`` and
        ``T > 0`` batches containing ``lite`` requests, using lossless ``CERT=2``
        ``W_q`` Cauchy-Schwarz screening when ``rows <= cert_max_rows()``, while
        preserving guarded near-tie top-K relaxation on ``T == 0`` lite rows."""
        from spark_ds41.tilelang.vocab import cert_max_rows, is_cert_sampled_enabled

        assert self.rejection_sampler is not None and self.sampler is not None
        if hasattr(input_batch, "ensure_expanded_idx_mapping"):
            input_batch.ensure_expanded_idx_mapping(self.input_buffers)
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        drafts, pos = logits_rows(input_batch)
        rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        any_min_tokens = getattr(self.sampler, "any_shard_min_tokens_mask", None)
        has_min_tokens = bool(
            callable(any_min_tokens) and any_min_tokens(input_batch.idx_mapping_np)
        )
        ms = getattr(self, "model_state", None)
        tcfg = getattr(ms, "_lite_cfg", None)
        lite_reqs_buf = getattr(ms, "lite_requests", None)
        has_lite_greedy_relax = False
        coupled_lite_mask_gpu: torch.Tensor | None = None
        if (
            tcfg is not None
            and tcfg.enabled
            and tcfg.speculative.relax_acceptance
            and lite_reqs_buf is not None
            and not has_min_tokens
            and hasattr(head, "packed_bf16_exponent_base")
            and (not rejection or self.sink.num_candidates <= 16)
        ):
            has_lite_greedy_relax, coupled_lite_mask_gpu = (
                self._coupled_lite_greedy_mask(
                    input_batch.idx_mapping_np,
                    input_batch.num_reqs,
                    lite_reqs_buf.np,
                    self.sampler.sampling_states.temperature.np,
                )
            )

        if has_lite_greedy_relax:
            assert tcfg is not None
            top_k = max(
                int(tcfg.speculative.relax_top_k),
                int(self.sink.num_candidates) if rejection and self.sink is not None else 2,
            )
        elif rejection and self.sink is not None:
            top_k = int(self.sink.num_candidates)
        else:
            top_k = 1

        num_rows = int(sample_hidden_states.shape[0])
        use_cert = (
            is_cert_sampled_enabled()
            and num_rows <= cert_max_rows()
            and not has_min_tokens
            and hasattr(head, "packed_bf16_exponent_base")
            and top_k <= 16
        )
        row_topk: torch.Tensor | None = None
        if use_cert:
            cut_cols = None
            if rejection:
                assert self.sink is not None and sink_flags is not None
                cut_cols = self.sink.cut_cols(
                    sink_flags,
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            out = vocab_parallel_coupled_pairs_from_head(
                head,
                sample_hidden_states,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
                input_batch.expanded_idx_mapping,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                pos,
                cut_cols=cut_cols,
                top_k=top_k,
            )
            if top_k > 1:
                pairs, row_topk = out
            else:
                pairs = out
        else:
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            if has_min_tokens:
                self.sampler.apply_shard_min_tokens_mask(
                    local_logits,
                    input_batch.expanded_idx_mapping,
                    input_batch.idx_mapping_np,
                    pos,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            if rejection:
                assert self.sink is not None and sink_flags is not None
                self.sink.cut(
                    local_logits,
                    sink_flags,
                    drafts,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            out = vocab_parallel_coupled_pairs(
                local_logits,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
                input_batch.expanded_idx_mapping,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                pos,
                top_k=top_k,
            )
            if top_k > 1:
                pairs, row_topk = out
            else:
                pairs = out

        verify_steps = min(
            getattr(
                self,
                "_step_draft_steps",
                self.rejection_sampler.num_speculative_steps,
            ),
            self.rejection_sampler.num_speculative_steps,
        )
        drafts_per_req = input_batch.num_draft_tokens_per_req
        if verify_steps < self.rejection_sampler.num_speculative_steps and not (
            drafts_per_req is None
            or min(int(drafts_per_req.max(initial=0)), input_batch.num_draft_tokens)
            <= verify_steps
        ):
            verify_steps = self.rejection_sampler.num_speculative_steps

        dead_row_cut = getattr(self, "_dead_row_cut", None)
        fused_alts: torch.Tensor | None = None
        if has_lite_greedy_relax:
            from spark_ds41.sampling.lite_greedy import (
                lite_greedy_rejection_sample_fused,
            )

            assert (
                tcfg is not None
                and row_topk is not None
                and coupled_lite_mask_gpu is not None
            )
            think_start, think_end, dsml_id, eos_id, special_floor = (
                self._lite_special_token_ids()
            )
            sampled, num_sampled, num_rejected, fused_alts = (
                lite_greedy_rejection_sample_fused(
                    row_topk,
                    drafts,
                    input_batch.cu_num_logits,
                    verify_steps,
                    input_batch.seq_lens,
                    input_batch.idx_mapping,
                    self.sampler.req_states.prefill_len.gpu,
                    coupled_lite_mask_gpu,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.total_len.gpu,
                    k=top_k,
                    relax_top_k=tcfg.speculative.relax_top_k,
                    relax_max_gap=tcfg.speculative.relax_max_gap,
                    think_relax_max_gap=tcfg.speculative.think_relax_max_gap,
                    anti_repeat_window=tcfg.speculative.anti_repeat_window,
                    think_start_id=think_start,
                    think_end_id=think_end,
                    dsml_token_id=dsml_id,
                    eos_token_id=eos_id,
                    special_id_floor=special_floor,
                    dead_row_cut=dead_row_cut,
                    num_alternates=(
                        int(self.sink.num_alternates)
                        if rejection and self.sink is not None
                        else 0
                    ),
                )
            )
        elif (
            rejection
            and self.sink is not None
            and row_topk is not None
            and self.sink.num_alternates > 0
        ):
            sampled, num_sampled, num_rejected, fused_alts = (
                greedy_rejection_sample_fused(
                    row_topk,
                    drafts,
                    input_batch.cu_num_logits,
                    verify_steps,
                    input_batch.seq_lens,
                    input_batch.idx_mapping,
                    self.sampler.req_states.prefill_len.gpu,
                    dead_row_cut=dead_row_cut,
                    pair_width=2 * self.sink.num_candidates,
                    idx_offset=self.sink.num_candidates,
                    k=self.sink.num_candidates,
                    num_alternates=self.sink.num_alternates,
                )
            )
        else:
            sampled, num_sampled, num_rejected, _ = greedy_rejection_sample_fused(
                pairs,
                drafts,
                input_batch.cu_num_logits,
                verify_steps,
                input_batch.seq_lens,
                input_batch.idx_mapping,
                self.sampler.req_states.prefill_len.gpu,
                dead_row_cut=dead_row_cut,
            )

        output = SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
        if rejection:
            assert self.sink is not None
            if self.sink.num_alternates == 0:
                output.sink_alternates = SinkAlternates(
                    torch.empty(
                        (input_batch.num_reqs, 0),
                        dtype=torch.int64,
                        device=sample_hidden_states.device,
                    )
                )
            elif fused_alts is not None:
                output.sink_alternates = SinkAlternates(fused_alts)
            elif row_topk is not None:
                output.sink_alternates = SinkAlternates(
                    self.sink.alternates_of_greedy_top_candidates(
                        row_topk,
                        input_batch.cu_num_logits,
                        num_sampled,
                        sampled,
                        tp_size,
                    )
                )
            else:
                output.sink_alternates = SinkAlternates(
                    torch.empty(
                        (input_batch.num_reqs, 0),
                        dtype=torch.int64,
                        device=sample_hidden_states.device,
                    )
                )
        return output

    def _sink_alternates_from_shards(
        self,
        local_logits: torch.Tensor,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        draft_sampled: torch.Tensor | None,
        vocab: int,
        vocab_start: int,
        tp_size: int,
        apply_temperature: bool,
        mask_rejected_draft: bool,
        dead_row_cut: torch.Tensor | None = None,
    ) -> SinkAlternates:
        """Compute each request's ``num_alternates`` Gumbel/greedy without-replacement
        alternates from the last sampled row of its vocabulary shard in a single
        collective round-trip, matching ``SinkSampler.alternates_of`` bit for bit."""
        del expanded_idx_mapping
        assert self.sink is not None and self.sampler is not None
        device = local_logits.device
        num_reqs = int(idx_mapping.shape[0])
        num_alternates = self.sink.num_alternates
        if num_reqs == 0 or num_alternates == 0:
            return SinkAlternates(
                torch.empty(
                    (num_reqs, num_alternates), dtype=torch.int64, device=device
                )
            )
        sampled_2d = sampled.view(num_reqs, -1)
        alternates = self.sink.alternates_of_sampled_shards(
            local_logits=local_logits,
            cu_num_logits=cu_num_logits,
            num_sampled=num_sampled,
            sampled=sampled_2d,
            drafts=draft_sampled,
            idx_mapping=idx_mapping,
            temperature=self.sampler.sampling_states.temperature.gpu,
            seeds=self.sampler.sampling_states.seeds.gpu,
            pos=pos,
            vocab_start=vocab_start,
            vocab_cols=vocab,
            tp_size=tp_size,
            apply_temperature=apply_temperature,
            mask_rejected_draft=mask_rejected_draft,
            dead_cut=dead_row_cut,
        )
        return SinkAlternates(alternates)

    def _batch_verifies_from_shards(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        num_draft_tokens: int,
        has_structured_output: bool,
        has_sink_rejection: bool = False,
    ) -> bool:
        del has_sink_rejection
        if (
            has_structured_output
            or num_reqs == 0
            or num_draft_tokens == 0
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        return bool(
            not self.sampler.any_full_vocab_logits_processing(idx_mapping_np)
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _verifies_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """A speculative verification step with temperature >= 0 that needs no
        non-temperature logits processing or logprobs."""
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        return self._batch_verifies_from_shards(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            input_batch.num_draft_tokens,
            grammar_output is not None,
            has_sink_rejection,
        )

    def _verify_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """Shard-local block verification and resampling without all-gathering
        the full vocabulary logits across tensor-parallel ranks."""
        assert self.rejection_sampler is not None and self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        draft_sampled, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        self.sampler.apply_shard_min_tokens_mask(
            local_logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping_np,
            pos,
            shard.org_vocab_start_index,
            shard.num_org_elements,
        )
        rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        if rejection:
            assert self.sink is not None and sink_flags is not None
            self.sink.cut(
                local_logits,
                sink_flags,
                draft_sampled,
                input_batch.cu_num_logits,
                input_batch.num_reqs,
                shard.org_vocab_start_index,
                shard.num_org_elements,
            )
        kernel_steps = None
        drafts_per_req = input_batch.num_draft_tokens_per_req
        step_draft_steps = min(
            getattr(
                self,
                "_step_draft_steps",
                self.rejection_sampler.num_draft_steps,
            ),
            self.rejection_sampler.num_speculative_steps,
        )
        if step_draft_steps < self.rejection_sampler.num_speculative_steps and (
            drafts_per_req is None
            or min(int(drafts_per_req.max(initial=0)), input_batch.num_draft_tokens)
            <= step_draft_steps
        ):
            kernel_steps = step_draft_steps
        apply_temperature = self.sampler.any_shard_temperature(
            input_batch.idx_mapping_np
        )
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        coupled = hasattr(self.speculator, "_coupled_temperature")
        sink_alternates = None
        if rejection and self.sink is not None and self.sink.num_alternates > 0:
            sampled, num_sampled, alt_tokens = (
                sampled_rejection_sample_and_alternates_from_shards(
                    local_logits=local_logits,
                    draft_sampled=draft_sampled,
                    cu_num_logits=input_batch.cu_num_logits,
                    pos=pos,
                    idx_mapping=input_batch.idx_mapping,
                    expanded_idx_mapping=input_batch.expanded_idx_mapping,
                    expanded_local_pos=input_batch.expanded_local_pos,
                    temperature=self.sampler.sampling_states.temperature.gpu,
                    seed=self.sampler.sampling_states.seeds.gpu,
                    num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                    vocab=shard.num_org_elements,
                    vocab_start=shard.org_vocab_start_index,
                    vocab_size=self.vocab_size,
                    tp_size=tp_size,
                    num_alternates=self.sink.num_alternates,
                    dead_row_cut=dead_row_cut,
                    kernel_steps=kernel_steps,
                    apply_temperature=apply_temperature,
                    coupled=coupled,
                )
            )
            sink_alternates = SinkAlternates(alt_tokens)
        else:
            sampled, num_sampled = sampled_rejection_sample_from_shards(
                local_logits=local_logits,
                draft_sampled=draft_sampled,
                cu_num_logits=input_batch.cu_num_logits,
                pos=pos,
                idx_mapping=input_batch.idx_mapping,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                expanded_local_pos=input_batch.expanded_local_pos,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                vocab_size=self.vocab_size,
                tp_size=tp_size,
                dead_row_cut=dead_row_cut,
                kernel_steps=kernel_steps,
                apply_temperature=apply_temperature,
                coupled=coupled,
            )
            if rejection:
                assert self.sink is not None
                sink_alternates = SinkAlternates(
                    torch.empty(
                        (input_batch.num_reqs, 0),
                        dtype=torch.int64,
                        device=local_logits.device,
                    )
                )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sink_alternates=sink_alternates,
        )

    def _samples_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """A 1-token-per-request step (e.g. prefill bonus token or non-draft
        step) with at least one sampled stream and no non-temperature logits
        processing or logprobs."""
        del sink_flags
        if (
            grammar_output is not None
            or input_batch.num_reqs == 0
            or input_batch.num_draft_tokens != 0
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        idx_mapping_np = input_batch.idx_mapping_np
        return bool(
            not self.sampler.any_full_vocab_logits_processing(idx_mapping_np)
            and self.sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def _sample_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None = None,
    ) -> SamplerOutput:
        """Shard-local Gumbel/greedy token sampling for 1-token-per-request
        steps without all-gathering the full vocabulary logits."""
        assert self.sampler is not None
        head = self._language_model().lm_head
        shard = head.shard_indices
        tp_size = get_tensor_model_parallel_world_size()
        _, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        self.sampler.apply_shard_min_tokens_mask(
            local_logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping_np,
            pos,
            shard.org_vocab_start_index,
            shard.num_org_elements,
        )
        apply_temperature = self.sampler.any_shard_temperature(
            input_batch.idx_mapping_np
        )
        rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        sink_alternates = None
        if rejection and self.sink is not None and self.sink.num_alternates > 0:
            sampled, alt_tokens = sample_tokens_and_alternates_from_shards(
                local_logits=local_logits,
                cu_num_logits=input_batch.cu_num_logits,
                pos=pos,
                idx_mapping=input_batch.idx_mapping,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=tp_size,
                num_alternates=self.sink.num_alternates,
                apply_temperature=apply_temperature,
            )
            sink_alternates = SinkAlternates(alt_tokens)
        else:
            sampled = sample_tokens_from_shards(
                local_logits=local_logits,
                cu_num_logits=input_batch.cu_num_logits,
                pos=pos,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=tp_size,
                apply_temperature=apply_temperature,
            )
            if rejection:
                assert self.sink is not None
                sink_alternates = SinkAlternates(
                    torch.empty(
                        (input_batch.num_reqs, 0),
                        dtype=torch.int64,
                        device=local_logits.device,
                    )
                )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            None
            if input_batch.seq_lens.is_cuda
            else torch.ones(
                input_batch.num_reqs, dtype=torch.int32, device=sampled.device
            ),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sink_alternates=sink_alternates,
        )

    def _samples_split_from_shards(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        sink_flags: torch.Tensor | None = None,
    ) -> bool:
        """Mixed batch where some requests are temperature-only/greedy (eligible
        for shard-local sampling/verification) and others require non-temperature
        logits controls (top_p, top_k, min_p, penalties, logit_bias, bad_words,
        thinking_budget). Partitioning per request keeps the fast subset off the
        full-vocab all-gather, FP32 logit copy, and top-k/top-p kernels, while
        giving the control subset full SM parallelism sized to its active rows."""
        has_sink_rejection = (
            sink_flags is not None
            and self.sink is not None
            and self.sink.rejection
        )
        if (
            grammar_output is not None
            or has_sink_rejection
            or input_batch.num_reqs < 2
            or not getattr(self, "_cu_num_logits_np_exact", True)
            or not self._sampled_verification_available()
        ):
            return False
        assert self.sampler is not None
        idx_mapping_np = input_batch.idx_mapping_np
        if self.sampler.get_logprobs_dims(idx_mapping_np) is not None:
            return False
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1:
            processor = getattr(self._language_model(), "logits_processor", None)
            if processor is None or not getattr(processor, "use_all_gather", False):
                return False
        ctrl_flags = getattr(
            self.sampler,
            "needs_full_vocab_logits_processing",
            self.sampler.needs_non_temperature_logits_processing,
        )
        ctrl_mask = ctrl_flags[idx_mapping_np]
        return bool(ctrl_mask.any() and not ctrl_mask.all())

    def _sample_split_from_shards(
        self,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Execute a mixed sampling/verification batch by routing temperature-only
        and greedy requests through the shard-local path and gathering/processing
        full-vocabulary logits only for requests with non-temperature controls."""
        from dataclasses import replace

        assert self.sampler is not None
        device = sample_hidden_states.device
        lm = self._language_model()
        head = lm.lm_head
        shard = head.shard_indices
        processor = lm.logits_processor
        tp_size = get_tensor_model_parallel_world_size()

        idx_mapping_np = input_batch.idx_mapping_np
        ctrl_flags = getattr(
            self.sampler,
            "needs_full_vocab_logits_processing",
            self.sampler.needs_non_temperature_logits_processing,
        )
        ctrl_mask = ctrl_flags[idx_mapping_np]
        counts = np.diff(input_batch.cu_num_logits_np)

        fast_req_np = np.flatnonzero(~ctrl_mask)
        ctrl_req_np = np.flatnonzero(ctrl_mask)
        row_is_ctrl = np.repeat(ctrl_mask, counts)
        fast_row_np = np.flatnonzero(~row_is_ctrl)
        ctrl_row_np = np.flatnonzero(row_is_ctrl)

        fast_cu_np = np.zeros(fast_req_np.shape[0] + 1, dtype=np.int32)
        np.cumsum(counts[fast_req_np], out=fast_cu_np[1:])
        ctrl_cu_np = np.zeros(ctrl_req_np.shape[0] + 1, dtype=np.int32)
        np.cumsum(counts[ctrl_req_np], out=ctrl_cu_np[1:])

        fast_req_idx = async_tensor_h2d(fast_req_np.astype(np.int64), device=device)
        ctrl_req_idx = async_tensor_h2d(ctrl_req_np.astype(np.int64), device=device)
        fast_row_idx = async_tensor_h2d(fast_row_np.astype(np.int64), device=device)
        ctrl_row_idx = async_tensor_h2d(ctrl_row_np.astype(np.int64), device=device)
        fast_cu = async_tensor_h2d(fast_cu_np, device=device)
        ctrl_cu = async_tensor_h2d(ctrl_cu_np, device=device)

        draft_sampled, pos = logits_rows(input_batch)
        local_logits = self.model.compute_logits_local(sample_hidden_states)

        # 1. Fast subset: shard-local greedy / temperature-only verification or sampling.
        fast_local = local_logits.index_select(0, fast_row_idx)
        fast_idx_mapping = input_batch.idx_mapping.index_select(0, fast_req_idx)
        fast_idx_mapping_np = idx_mapping_np[fast_req_np]
        fast_exp_idx = input_batch.expanded_idx_mapping.index_select(0, fast_row_idx)
        fast_exp_lpos = input_batch.expanded_local_pos.index_select(0, fast_row_idx)
        fast_seq_lens = input_batch.seq_lens.index_select(0, fast_req_idx)
        fast_pos = pos.index_select(0, fast_row_idx)
        self.sampler.apply_shard_min_tokens_mask(
            fast_local,
            fast_exp_idx,
            fast_idx_mapping_np,
            fast_pos,
            shard.org_vocab_start_index,
            shard.num_org_elements,
        )
        fast_apply_temp = self.sampler.any_shard_temperature(fast_idx_mapping_np)
        dead_row_cut = getattr(self, "_dead_row_cut", None)
        prefill_len = self.sampler.req_states.prefill_len.gpu

        use_rejection = (
            input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        )
        if use_rejection:
            assert self.rejection_sampler is not None
            fast_draft_sampled = draft_sampled.index_select(0, fast_row_idx)
            fast_dead_cut = (
                None
                if dead_row_cut is None
                else dead_row_cut.index_select(0, fast_req_idx)
            )
            kernel_steps = None
            drafts_per_req = input_batch.num_draft_tokens_per_req
            fast_drafts_per_req = (
                None if drafts_per_req is None else drafts_per_req[fast_req_np]
            )
            step_draft_steps = min(
                getattr(
                    self,
                    "_step_draft_steps",
                    self.rejection_sampler.num_draft_steps,
                ),
                self.rejection_sampler.num_speculative_steps,
            )
            if step_draft_steps < self.rejection_sampler.num_speculative_steps and (
                fast_drafts_per_req is None
                or min(
                    int(fast_drafts_per_req.max(initial=0)),
                    input_batch.num_draft_tokens,
                )
                <= step_draft_steps
            ):
                kernel_steps = step_draft_steps
            fast_coupled = hasattr(self.speculator, "_coupled_temperature")
            fast_sampled, fast_num_sampled = sampled_rejection_sample_from_shards(
                local_logits=fast_local,
                draft_sampled=fast_draft_sampled,
                cu_num_logits=fast_cu,
                pos=fast_pos,
                idx_mapping=fast_idx_mapping,
                expanded_idx_mapping=fast_exp_idx,
                expanded_local_pos=fast_exp_lpos,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                num_speculative_steps=self.rejection_sampler.num_speculative_steps,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                vocab_size=self.vocab_size,
                tp_size=tp_size,
                dead_row_cut=fast_dead_cut,
                kernel_steps=kernel_steps,
                apply_temperature=fast_apply_temp,
                coupled=fast_coupled,
            )
            fast_num_sampled, fast_num_rejected = get_num_sampled_and_rejected(
                fast_num_sampled,
                fast_seq_lens,
                fast_cu,
                fast_idx_mapping,
                prefill_len,
                dead_row_cut=fast_dead_cut,
            )
        else:
            fast_sampled = sample_tokens_from_shards(
                local_logits=fast_local,
                cu_num_logits=fast_cu,
                pos=fast_pos,
                expanded_idx_mapping=fast_exp_idx,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seed=self.sampler.sampling_states.seeds.gpu,
                vocab=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                tp_size=tp_size,
                apply_temperature=fast_apply_temp,
            )
            fast_num_sampled, fast_num_rejected = get_num_sampled_and_rejected(
                None
                if fast_seq_lens.is_cuda
                else torch.ones(
                    fast_req_np.shape[0], dtype=torch.int32, device=device
                ),
                fast_seq_lens,
                fast_cu,
                fast_idx_mapping,
                prefill_len,
            )

        # 2. Control subset: gather full vocabulary only for non-temperature rows.
        ctrl_local = local_logits.index_select(0, ctrl_row_idx)
        ctrl_logits = processor._gather_logits(ctrl_local) if tp_size > 1 else ctrl_local
        ctrl_logits = ctrl_logits[:, : self.vocab_size]
        ctrl_idx_mapping = input_batch.idx_mapping.index_select(0, ctrl_req_idx)
        ctrl_idx_mapping_np = idx_mapping_np[ctrl_req_np]
        ctrl_exp_idx = input_batch.expanded_idx_mapping.index_select(0, ctrl_row_idx)
        ctrl_exp_lpos = input_batch.expanded_local_pos.index_select(0, ctrl_row_idx)
        ctrl_seq_lens = input_batch.seq_lens.index_select(0, ctrl_req_idx)
        ctrl_drafts_per_req = (
            None
            if input_batch.num_draft_tokens_per_req is None
            else input_batch.num_draft_tokens_per_req[ctrl_req_np]
        )
        ctrl_batch = replace(
            input_batch,
            req_ids=[input_batch.req_ids[i] for i in ctrl_req_np],
            num_reqs=int(ctrl_req_np.shape[0]),
            num_reqs_after_padding=int(ctrl_req_np.shape[0]),
            idx_mapping=ctrl_idx_mapping,
            idx_mapping_np=ctrl_idx_mapping_np,
            expanded_idx_mapping=ctrl_exp_idx,
            expanded_local_pos=ctrl_exp_lpos,
            num_scheduled_tokens=input_batch.num_scheduled_tokens[ctrl_req_np],
            num_draft_tokens=(
                int(ctrl_cu_np[-1] - ctrl_req_np.shape[0])
                if not use_rejection
                else input_batch.num_draft_tokens
            ),
            num_draft_tokens_per_req=ctrl_drafts_per_req,
            seq_lens=ctrl_seq_lens,
            logits_indices=input_batch.logits_indices.index_select(0, ctrl_row_idx),
            cu_num_logits=ctrl_cu,
            cu_num_logits_np=ctrl_cu_np,
        )
        ctrl_batch._logits_rows = (
            draft_sampled.index_select(0, ctrl_row_idx),
            pos.index_select(0, ctrl_row_idx),
        )
        if use_rejection:
            assert self.rejection_sampler is not None
            ctrl_dead_cut = (
                None
                if dead_row_cut is None
                else dead_row_cut.index_select(0, ctrl_req_idx)
            )
            ctrl_out = self.rejection_sampler(
                ctrl_logits,
                ctrl_batch,
                None,
                dead_row_cut=ctrl_dead_cut,
                sink_flags=None,
            )
        else:
            ctrl_out = self.sampler(ctrl_logits, ctrl_batch)

        # 3. Merge fast and control outputs back into batch order.
        ctrl_sampled = ctrl_out.sampled_token_ids
        if fast_sampled.ndim == 1 and ctrl_sampled.ndim == 2:
            fast_sampled = fast_sampled.view(-1, 1)
        elif ctrl_sampled.ndim == 1 and fast_sampled.ndim == 2:
            ctrl_sampled = ctrl_sampled.view(-1, 1)
        merged_sampled = torch.empty(
            (input_batch.num_reqs, *ctrl_sampled.shape[1:]),
            dtype=ctrl_sampled.dtype,
            device=device,
        )
        merged_sampled.index_copy_(0, fast_req_idx, fast_sampled.to(ctrl_sampled.dtype))
        merged_sampled.index_copy_(0, ctrl_req_idx, ctrl_sampled)

        assert ctrl_out.num_sampled is not None and ctrl_out.num_rejected is not None
        merged_num_sampled = torch.empty(
            (input_batch.num_reqs,), dtype=ctrl_out.num_sampled.dtype, device=device
        )
        merged_num_sampled.index_copy_(
            0, fast_req_idx, fast_num_sampled.to(ctrl_out.num_sampled.dtype)
        )
        merged_num_sampled.index_copy_(0, ctrl_req_idx, ctrl_out.num_sampled)

        merged_num_rejected = torch.empty(
            (input_batch.num_reqs,), dtype=ctrl_out.num_rejected.dtype, device=device
        )
        merged_num_rejected.index_copy_(
            0, fast_req_idx, fast_num_rejected.to(ctrl_out.num_rejected.dtype)
        )
        merged_num_rejected.index_copy_(0, ctrl_req_idx, ctrl_out.num_rejected)

        return SamplerOutput(
            sampled_token_ids=merged_sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=merged_num_sampled,
            num_rejected=merged_num_rejected,
        )

    def _init_sink(
        self, config: SinkConfig | None = None, custom_sampler: bool = False
    ) -> None:
        """Builds the sink detector's sampling state, after the samplers, and
        refuses the configurations it does not handle."""
        if config is None:
            config = getattr(self, "sink_config", None)
        if config is None:
            return
        parallel = self.parallel_config
        unsupported = [
            ("batch-sharded sampling", self.batch_sharder is not None),
            ("prefill context parallelism", parallel.prefill_context_parallel_size > 1),
            (
                "dual-batch overlap",
                parallel.use_ubatching and parallel.data_parallel_size > 1,
            ),
        ]
        if config.rejection:
            spec = self.speculative_config
            unsupported += [
                ("a model-specific sampler", custom_sampler),
                (
                    "drafters other than DSpark and DFlash",
                    spec is not None and spec.method not in ("dspark", "dflash"),
                ),
                (
                    "probabilistic drafts",
                    getattr(self.speculator, "draft_logits", None) is not None,
                ),
                ("watermarking", self.vllm_config.watermark_config is not None),
                ("sampling masks", self.model_config.return_sampling_mask),
                ("trace replay", self.model_config.enable_trace_replay),
                (
                    "routed experts",
                    getattr(
                        getattr(self.vllm_config, "aux_output_config", None),
                        "enable_return_routed_experts",
                        False,
                    ),
                ),
                (
                    "KV transfer",
                    self.vllm_config.kv_transfer_config is not None
                    and self.vllm_config.kv_transfer_config.kv_connector
                    != "SparkNVMeKVConnector",
                ),
                (
                    "request boundary checkpoints",
                    getattr(self.vllm_config, "use_request_boundary_checkpoints", False),
                ),
            ]
        names = [name for name, present in unsupported if present]
        if names:
            raise ValueError(
                f"The sink detector{' and rejection' if config.rejection else ''} "
                f"(spark_ds41.sampling.sink) do not support {', '.join(names)}."
            )
        get_columns = getattr(self.model, "get_sink_residual_columns", None)
        if get_columns is None or get_columns() is None:
            raise ValueError(
                "The sink detector needs the model to keep its residual column "
                "(get_sink_residual_columns); DeepSeek V4.1 on SM120 does."
            )
        assert self.sampler is not None
        self.sink = SinkSampler(
            config,
            self.max_num_reqs,
            self.model_config.get_hidden_size(),
            self.vocab_size,
            self.num_speculative_steps,
            self.device,
            self.model_config.use_fp64_gumbel,
        )
        if config.rejection:
            # A draw's alternates are the next of its Gumbel scores, which
            # FlashInfer's sampler does not expose.
            self.sampler.use_flashinfer = False
            self.sampler.sink = self.sink
            if self.rejection_sampler is not None:
                self.rejection_sampler.sink = self.sink
        logger.info(
            "Sink detector: residual column %d, threshold %g, rejection %s "
            "(%d alternates per provisional token)",
            config.column,
            config.threshold,
            "on" if config.rejection else "off",
            config.num_alternates,
        )

    def _drafter_spec_tokens(
        self, scheduler_output: SchedulerOutput
    ) -> dict[str, list[int]]:
        """The scheduled drafter tokens per request. Draft zero (sink
        rejection) is not one: it is the request's last sampled token, the
        input of its first row, which the request state already holds."""
        cached = getattr(self, "_cached_drafter_spec_tokens", None)
        if cached is not None and cached[0] is scheduler_output:
            return cached[1]
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        draft_zero = scheduler_output.sink_draft_zero_req_ids
        if not draft_zero:
            result = spec_tokens
        else:
            result = {
                req_id: tokens[1:] if req_id in draft_zero else tokens
                for req_id, tokens in spec_tokens.items()
                if req_id not in draft_zero or len(tokens) > 1
            }
        self._cached_drafter_spec_tokens = (scheduler_output, result)
        return result

    def _set_sink_decoding(
        self, scheduler_output: SchedulerOutput, batch_req_state: "BatchReqState"
    ) -> None:
        """Marks the requests that are decoding (not finishing a prefill): the
        rows the detector counts as draft zero. With rejection on these are
        exactly the requests the scheduler gave a draft zero."""
        assert self.sink is not None
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)
        if not batch_req_state.has_prefill:
            if self.sink.rejection:
                draft_zero = scheduler_output.sink_draft_zero_req_ids or set()
                if len(draft_zero) < num_reqs or not draft_zero.issuperset(req_ids):
                    decoding = ~batch_req_state.is_prefilling_np
                    for req_id, is_decoding in zip(req_ids, decoding):
                        assert (req_id in draft_zero) == bool(is_decoding), (
                            f"{req_id}: scheduler draft zero {req_id in draft_zero}, "
                            f"decoding {bool(is_decoding)}"
                        )
            ones_prefix = getattr(self, "_sink_decoding_ones_prefix", 0)
            if ones_prefix >= num_reqs:
                return
            sink_dec = self._sink_decoding
            if sink_dec.is_cuda:
                ring = getattr(self, "_sink_decoding_host_ring", None)
                cap = int(sink_dec.shape[0])
                if ring is None or ring.shape[1] < cap:
                    ring = torch.empty((4, cap), dtype=torch.int8, pin_memory=True)
                    self._sink_decoding_host_ring = ring
                    self._sink_decoding_ring_idx = 0
                slot = (getattr(self, "_sink_decoding_ring_idx", 0) + 1) & 3
                self._sink_decoding_ring_idx = slot
                ring.numpy()[slot, ones_prefix:num_reqs] = 1
                sink_dec[ones_prefix:num_reqs].copy_(
                    ring[slot, ones_prefix:num_reqs], non_blocking=True
                )
            else:
                sink_dec[ones_prefix:num_reqs].fill_(1)
            self._sink_decoding_ones_prefix = num_reqs
            return

        decoding = ~batch_req_state.is_prefilling_np
        if self.sink.rejection:
            draft_zero = scheduler_output.sink_draft_zero_req_ids or set()
            for req_id, is_decoding in zip(req_ids, decoding):
                assert (req_id in draft_zero) == bool(is_decoding), (
                    f"{req_id}: scheduler draft zero {req_id in draft_zero}, "
                    f"decoding {bool(is_decoding)}"
                )
        decoding_i8 = decoding.astype(np.int8)
        sink_dec = self._sink_decoding
        if sink_dec.is_cuda:
            ring = getattr(self, "_sink_decoding_host_ring", None)
            cap = int(sink_dec.shape[0])
            if ring is None or ring.shape[1] < cap:
                ring = torch.empty((4, cap), dtype=torch.int8, pin_memory=True)
                self._sink_decoding_host_ring = ring
                self._sink_decoding_ring_idx = 0
            slot = (getattr(self, "_sink_decoding_ring_idx", 0) + 1) & 3
            self._sink_decoding_ring_idx = slot
            ring.numpy()[slot, :num_reqs] = decoding_i8
            sink_dec[:num_reqs].copy_(ring[slot, :num_reqs], non_blocking=True)
        else:
            async_tensor_h2d(decoding_i8, out=sink_dec[:num_reqs])
        # Leading all-ones prefix remains valid for subsequent decode steps.
        first_zero = int(np.argmin(decoding)) if not decoding.all() else num_reqs
        self._sink_decoding_ones_prefix = first_zero

    def _sink_flags(
        self,
        input_batch: InputBatch,
        sample_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.sink is not None
        columns = self.model.get_sink_residual_columns()
        get_bos = getattr(self.model, "get_sink_bos_hidden", None)
        bos_hidden = (
            get_bos()
            if self.sink.config.has_secondary_gate and callable(get_bos)
            else None
        )
        flags = self.sink.flags(
            columns,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            input_batch.num_reqs,
            getattr(self, "_dead_row_cut", None),
            sample_hidden_states=sample_hidden_states,
            bos_hidden=bos_hidden,
        )
        return flags

    def _sink_flags_and_cut_cols(
        self, input_batch: InputBatch, vocab_start: int, vocab_cols: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.sink is not None
        columns = self.model.get_sink_residual_columns()
        drafts, _ = logits_rows(input_batch)
        return self.sink.flags_and_cut_cols(
            columns,
            input_batch.logits_indices,
            drafts,
            input_batch.cu_num_logits,
            input_batch.num_reqs,
            getattr(self, "_dead_row_cut", None),
            vocab_start=vocab_start,
            vocab_cols=vocab_cols,
        )

    @staticmethod
    def _check_sink_flags_across_ranks(flags: torch.Tensor) -> None:
        """Lab check: every tensor-parallel rank flagged the same rows."""
        if get_tensor_model_parallel_world_size() == 1:
            return
        gathered = tensor_model_parallel_all_gather(flags[None], dim=0)
        if not bool((gathered == flags[None]).all()):
            raise RuntimeError(
                "Sink detector flags differ across tensor-parallel ranks: "
                f"{gathered.tolist()}"
            )

    def _apply_sink(
        self,
        sampler_output: SamplerOutput,
        input_batch: InputBatch,
        sink_flags: torch.Tensor,
        *,
        sample_hidden_states: torch.Tensor | None = None,
        columns: torch.Tensor | None = None,
        logits_indices: torch.Tensor | None = None,
        runaway_threshold: float = RUNAWAY_RESIDUAL_THRESHOLD,
    ) -> bool:
        """The draft-zero policy and the step's sink events, on the device.
        Returns True when numerical fault quarantine was fused into the same
        kernel launch."""
        assert self.sink is not None and self.sampler is not None
        assert sampler_output.num_sampled is not None
        assert sampler_output.num_rejected is not None
        num_reqs = input_batch.num_reqs
        fused_quarantine = (
            sample_hidden_states is not None
            and getattr(self.sink, "supports_fused_quarantine", False)
        )
        if fused_quarantine:
            sampler_output.sink = self.sink.apply(
                sampler_output.sampled_token_ids,
                sampler_output.num_sampled,
                sampler_output.num_rejected,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self._sink_decoding[:num_reqs],
                sink_flags,
                logits_rows(input_batch)[0],
                sampler_output.sink_alternates,
                self.req_states.total_len.gpu,
                self.sampler.penalties_state.output_bin_counts,
                sample_hidden_states=sample_hidden_states,
                columns=columns,
                logits_indices=logits_indices,
                runaway_threshold=runaway_threshold,
            )
            return True
        sampler_output.sink = self.sink.apply(
            sampler_output.sampled_token_ids,
            sampler_output.num_sampled,
            sampler_output.num_rejected,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self._sink_decoding[:num_reqs],
            sink_flags,
            logits_rows(input_batch)[0],
            sampler_output.sink_alternates,
            self.req_states.total_len.gpu,
            self.sampler.penalties_state.output_bin_counts,
        )
        return False


    @property
    def _use_spark_tilelang(self) -> bool:
        return (
            getattr(getattr(self, "model_config", None), "architecture", None)
            == "DeepseekV41ForCausalLM"
        )

    def _spark_dummy_sampler_run(
        self, hidden_states: torch.Tensor, dummy_input_batch: InputBatch
    ) -> None:
        num_reqs = hidden_states.shape[0]
        if self._greedy_verification_available():
            assert self.rejection_sampler is not None
            head = self._language_model().lm_head
            shard = head.shard_indices
            tp_size = get_tensor_model_parallel_world_size()
            pairs = vocab_parallel_pairs(
                self.model.compute_logits_local(hidden_states),
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
            )
            if hasattr(head, "tilelang_vocab_greedy"):
                pairs = vocab_parallel_pairs_from_head(
                    head,
                    hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                )
                if (
                    self.sink is not None
                    and self.sink.rejection
                    and hasattr(head, "packed_bf16_exponent_base")
                    and self.sink.num_candidates <= 16
                ):
                    dummy_drafts = self.input_buffers.input_ids[:num_reqs]
                    dummy_flags = torch.zeros(
                        num_reqs, dtype=torch.int8, device=self.device
                    )
                    cut_cols = self.sink.cut_cols(
                        dummy_flags,
                        dummy_drafts,
                        dummy_input_batch.cu_num_logits,
                        num_reqs,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                    )
                    dummy_topk = vocab_parallel_topk_from_head(
                        head,
                        hidden_states,
                        shard.num_org_elements,
                        shard.org_vocab_start_index,
                        tp_size,
                        cut_cols=cut_cols,
                        top_k=self.sink.num_candidates,
                    )
                    if self.sampler is not None:
                        greedy_rejection_sample_fused(
                            dummy_topk,
                            dummy_drafts,
                            dummy_input_batch.cu_num_logits,
                            self.rejection_sampler.num_speculative_steps,
                            dummy_input_batch.seq_lens,
                            dummy_input_batch.idx_mapping,
                            self.sampler.req_states.prefill_len.gpu,
                            pair_width=2 * self.sink.num_candidates,
                            idx_offset=self.sink.num_candidates,
                            k=self.sink.num_candidates,
                            num_alternates=self.sink.num_alternates,
                        )
            num_draft_steps = getattr(
                self, "num_draft_steps", self.rejection_sampler.num_speculative_steps
            )
            for steps in dict.fromkeys(
                (num_draft_steps, self.rejection_sampler.num_speculative_steps)
                if num_draft_steps > 0
                else (self.rejection_sampler.num_speculative_steps,)
            ):
                greedy_rejection_sample(
                    pairs,
                    self.input_buffers.input_ids[:num_reqs],
                    dummy_input_batch.cu_num_logits,
                    steps,
                )
                if self.sampler is not None:
                    greedy_rejection_sample_fused(
                        pairs,
                        self.input_buffers.input_ids[:num_reqs],
                        dummy_input_batch.cu_num_logits,
                        steps,
                        dummy_input_batch.seq_lens,
                        dummy_input_batch.idx_mapping,
                        self.sampler.req_states.prefill_len.gpu,
                    )
            from spark_ds41.lite import get_lite_config

            tcfg_warm = get_lite_config(getattr(self, "vllm_config", None))
            ms_warm = getattr(self, "model_state", None)
            lite_buf_warm = getattr(ms_warm, "lite_requests", None)
            if (
                tcfg_warm.enabled
                and tcfg_warm.speculative.relax_acceptance
                and self.sampler is not None
                and lite_buf_warm is not None
                and hasattr(head, "tilelang_vocab_greedy")
                and hasattr(head, "packed_bf16_exponent_base")
                and (
                    self.sink is None
                    or not self.sink.rejection
                    or self.sink.num_candidates <= 16
                )
            ):
                from spark_ds41.sampling.lite_greedy import (
                    lite_greedy_rejection_sample_fused,
                )

                warm_top_k = max(
                    int(tcfg_warm.speculative.relax_top_k),
                    int(self.sink.num_candidates)
                    if self.sink is not None and self.sink.rejection
                    else 2,
                )
                warm_topk = vocab_parallel_topk_from_head(
                    head,
                    hidden_states,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    top_k=warm_top_k,
                )
                warm_alts = (
                    int(self.sink.num_alternates)
                    if self.sink is not None and self.sink.rejection
                    else 0
                )
                for steps in dict.fromkeys(
                    (num_draft_steps, self.rejection_sampler.num_speculative_steps)
                    if num_draft_steps > 0
                    else (self.rejection_sampler.num_speculative_steps,)
                ):
                    lite_greedy_rejection_sample_fused(
                        warm_topk,
                        self.input_buffers.input_ids[:num_reqs],
                        dummy_input_batch.cu_num_logits,
                        steps,
                        dummy_input_batch.seq_lens,
                        dummy_input_batch.idx_mapping,
                        self.sampler.req_states.prefill_len.gpu,
                        lite_buf_warm.gpu,
                        self.req_states.all_token_ids.gpu,
                        self.req_states.total_len.gpu,
                        k=warm_top_k,
                        relax_top_k=tcfg_warm.speculative.relax_top_k,
                        relax_max_gap=tcfg_warm.speculative.relax_max_gap,
                        think_relax_max_gap=tcfg_warm.speculative.think_relax_max_gap,
                        anti_repeat_window=tcfg_warm.speculative.anti_repeat_window,
                        num_alternates=warm_alts,
                    )
            if self._coupled_verification_available() and self.sampler is not None:
                from spark_ds41.tilelang.vocab import (
                    cert_max_rows,
                    is_cert_sampled_enabled,
                )

                dummy_input_batch.ensure_expanded_idx_mapping(self.input_buffers)
                _, c_pos = logits_rows(dummy_input_batch)
                c_logits = self.model.compute_logits_local(hidden_states)
                c_top_ks: list[int] = [1]
                if self.sink is not None and self.sink.rejection:
                    c_top_ks.append(int(self.sink.num_candidates))
                if tcfg_warm.enabled and tcfg_warm.speculative.relax_acceptance:
                    c_top_ks.append(
                        max(
                            int(tcfg_warm.speculative.relax_top_k),
                            int(self.sink.num_candidates)
                            if self.sink is not None and self.sink.rejection
                            else 2,
                        )
                    )
                for c_tk in dict.fromkeys(c_top_ks):
                    vocab_parallel_coupled_pairs(
                        c_logits,
                        shard.num_org_elements,
                        shard.org_vocab_start_index,
                        tp_size,
                        dummy_input_batch.expanded_idx_mapping,
                        self.sampler.sampling_states.temperature.gpu,
                        self.sampler.sampling_states.seeds.gpu,
                        c_pos,
                        top_k=c_tk,
                    )
                    if (
                        is_cert_sampled_enabled()
                        and hidden_states.shape[0] <= cert_max_rows()
                        and hasattr(head, "packed_bf16_exponent_base")
                        and c_tk <= 16
                    ):
                        vocab_parallel_coupled_pairs_from_head(
                            head,
                            hidden_states,
                            shard.num_org_elements,
                            shard.org_vocab_start_index,
                            tp_size,
                            dummy_input_batch.expanded_idx_mapping,
                            self.sampler.sampling_states.temperature.gpu,
                            self.sampler.sampling_states.seeds.gpu,
                            c_pos,
                            top_k=c_tk,
                        )
        if self._sampled_verification_available():
            assert self.rejection_sampler is not None and self.sampler is not None
            head = self._language_model().lm_head
            shard = head.shard_indices
            tp_size = get_tensor_model_parallel_world_size()
            local_logits = self.model.compute_logits_local(hidden_states)
            dummy_input_batch.ensure_expanded_idx_mapping(self.input_buffers)
            draft_sampled, pos = logits_rows(dummy_input_batch)
            lbs = getattr(self.sampler, "logit_bias_state", None)
            if lbs is not None and hasattr(lbs, "stop_token_ids"):
                from spark_ds41.sampling import tilelang_bias

                tilelang_bias.apply_shard_min_tokens_mask(
                    local_logits,
                    dummy_input_batch.expanded_idx_mapping,
                    pos,
                    lbs.min_lens.gpu,
                    lbs.num_stop_token_ids.gpu,
                    lbs.stop_token_ids.gpu,
                    shard.org_vocab_start_index,
                    shard.num_org_elements,
                )
            num_draft_steps = getattr(
                self, "num_draft_steps", self.rejection_sampler.num_speculative_steps
            )
            sink_obj = getattr(self, "sink", None)
            sink_alts = (
                int(sink_obj.num_alternates)
                if sink_obj is not None and getattr(sink_obj, "rejection", False)
                else 0
            )
            dummy_coupled = hasattr(self.speculator, "_coupled_temperature")
            for steps in dict.fromkeys(
                (num_draft_steps, self.rejection_sampler.num_speculative_steps)
                if num_draft_steps > 0
                else (self.rejection_sampler.num_speculative_steps,)
            ):
                sampled_rejection_sample_from_shards(
                    local_logits,
                    draft_sampled,
                    dummy_input_batch.cu_num_logits,
                    pos,
                    dummy_input_batch.idx_mapping,
                    dummy_input_batch.expanded_idx_mapping,
                    dummy_input_batch.expanded_local_pos,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    self.rejection_sampler.num_speculative_steps,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    self.vocab_size,
                    tp_size,
                    kernel_steps=steps,
                    apply_temperature=True,
                    coupled=dummy_coupled,
                )
                if sink_alts > 0:
                    sampled_rejection_sample_and_alternates_from_shards(
                        local_logits,
                        draft_sampled,
                        dummy_input_batch.cu_num_logits,
                        pos,
                        dummy_input_batch.idx_mapping,
                        dummy_input_batch.expanded_idx_mapping,
                        dummy_input_batch.expanded_local_pos,
                        self.sampler.sampling_states.temperature.gpu,
                        self.sampler.sampling_states.seeds.gpu,
                        self.rejection_sampler.num_speculative_steps,
                        shard.num_org_elements,
                        shard.org_vocab_start_index,
                        self.vocab_size,
                        tp_size,
                        num_alternates=sink_alts,
                        kernel_steps=steps,
                        apply_temperature=True,
                        coupled=dummy_coupled,
                    )
            sample_tokens_from_shards(
                local_logits,
                dummy_input_batch.cu_num_logits,
                pos,
                dummy_input_batch.expanded_idx_mapping,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                shard.num_org_elements,
                shard.org_vocab_start_index,
                tp_size,
                apply_temperature=True,
            )
            if sink_alts > 0:
                sample_tokens_and_alternates_from_shards(
                    local_logits,
                    dummy_input_batch.cu_num_logits,
                    pos,
                    dummy_input_batch.idx_mapping,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    shard.num_org_elements,
                    shard.org_vocab_start_index,
                    tp_size,
                    num_alternates=sink_alts,
                    apply_temperature=True,
                )
        from spark_ds41.sampling import tilelang_sampling

        batch_reqs = min(
            int(getattr(dummy_input_batch, "num_reqs", num_reqs)),
            max(0, int(dummy_input_batch.cu_num_logits.shape[0]) - 1),
        )
        if batch_reqs > 0 and hidden_states.shape[0] > 0:
            dummy_sampled_counts = torch.ones(
                batch_reqs, dtype=torch.int32, device=self.device
            )
            dummy_indices = torch.arange(
                hidden_states.shape[0], dtype=torch.int64, device=self.device
            )
            get_columns = getattr(self.model, "get_sink_residual_columns", None)
            dummy_cols = get_columns() if callable(get_columns) else None
            if dummy_cols is not None and dummy_cols.shape[0] < hidden_states.shape[0]:
                dummy_cols = None
            dummy_events = tilelang_sampling.quarantine_corrupt_requests(
                hidden_states,
                dummy_cols,
                dummy_indices,
                dummy_input_batch.cu_num_logits,
                dummy_sampled_counts,
                batch_reqs,
                None,
                runaway_threshold=RUNAWAY_RESIDUAL_THRESHOLD,
                num_event_fields=NUM_SINK_EVENT_FIELDS,
            )
            tilelang_sampling.quarantine_corrupt_requests(
                hidden_states,
                dummy_cols,
                dummy_indices,
                dummy_input_batch.cu_num_logits,
                dummy_sampled_counts,
                batch_reqs,
                dummy_events,
                runaway_threshold=RUNAWAY_RESIDUAL_THRESHOLD,
                num_event_fields=NUM_SINK_EVENT_FIELDS,
            )

    def _finalize_spark_sample(
        self,
        output: SamplerOutput,
        sample_hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sink_flags: torch.Tensor | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        get_columns = getattr(self.model, "get_sink_residual_columns", None)
        columns = get_columns() if callable(get_columns) else None
        if sink_flags is not None:
            fused = self._apply_sink(
                output,
                input_batch,
                sink_flags,
                sample_hidden_states=sample_hidden_states,
                columns=columns,
                logits_indices=input_batch.logits_indices,
                runaway_threshold=RUNAWAY_RESIDUAL_THRESHOLD,
            )
            assert output.num_sampled is not None and output.num_rejected is not None
            if fused:
                from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

                _pool = GlobalExpertSlotPool.get_active_pool()
                if _pool is not None and _pool.has_pending_step_heat_journal():
                    _pool.schedule_rejected_draft_rollback_gpu(
                        output.num_rejected, input_batch
                    )
                return output, output.num_sampled, output.num_rejected
        assert output.num_sampled is not None and output.num_rejected is not None
        from spark_ds41.sampling import tilelang_sampling

        existing_events = output.sink.events if output.sink is not None else None
        out_events: torch.Tensor | None = None
        if existing_events is None and sample_hidden_states.is_cuda:
            q_ring = getattr(self, "_quarantine_events_ring", None)
            max_reqs = max(int(getattr(self, "max_num_reqs", 0)), input_batch.num_reqs, 1)
            if (
                q_ring is None
                or q_ring.device != sample_hidden_states.device
                or q_ring.shape[1] < max_reqs
            ):
                q_ring = torch.empty(
                    (4, max_reqs, NUM_SINK_EVENT_FIELDS),
                    dtype=torch.int32,
                    device=sample_hidden_states.device,
                )
                self._quarantine_events_ring = q_ring
                self._quarantine_events_idx = 0
            q_slot = (getattr(self, "_quarantine_events_idx", 0) + 1) & 3
            self._quarantine_events_idx = q_slot
            out_events = q_ring[q_slot, : input_batch.num_reqs]
        events = tilelang_sampling.quarantine_corrupt_requests(
            sample_hidden_states,
            columns,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            output.num_sampled,
            input_batch.num_reqs,
            existing_events,
            runaway_threshold=RUNAWAY_RESIDUAL_THRESHOLD,
            num_event_fields=NUM_SINK_EVENT_FIELDS,
            out=out_events,
        )
        if output.sink is None:
            output.sink = SinkStepOutput(events)
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

        _pool = GlobalExpertSlotPool.get_active_pool()
        if _pool is not None and _pool.has_pending_step_heat_journal():
            _pool.schedule_rejected_draft_rollback_gpu(
                output.num_rejected, input_batch
            )
        return output, output.num_sampled, output.num_rejected

    def _mark_contiguous_logits_rows(self, input_batch: InputBatch) -> InputBatch:
        # Under adaptive verification, pure-decode steps (bonus=1, no prefill,
        # no PCP, total_num_logits == num_tokens) have cu_num_logits ==
        # query_start_loc for every request, so logits_indices[i] == i and we
        # can skip gather_hidden_rows + tilelang_inputs.logits_rows cleanly.
        if (
            not getattr(input_batch, "_logits_rows_contiguous", False)
            and getattr(self, "pcp_manager", None) is None
            and getattr(
                getattr(self, "model_state", None),
                "num_new_sampled_tokens_per_step",
                1,
            )
            == 1
            and not getattr(input_batch, "has_prefill", True)
            and input_batch.logits_indices.shape[0] == input_batch.num_tokens
        ):
            input_batch._logits_rows_contiguous = True
        return input_batch

    def prepare_inputs(self, *args: Any, **kwargs: Any) -> InputBatch:
        return self._mark_contiguous_logits_rows(
            super().prepare_inputs(*args, **kwargs)
        )

    def _spark_try_sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor] | None:
        if not self._use_spark_tilelang or self.batch_sharder is not None:
            return None
        if input_batch.num_reqs == 0:
            return None
        self._sync_lite_thinking_budget(input_batch)
        # Skip throwaway LM-head projection and vocab all-gather on pure
        # intermediate prefill chunks where every request still has remaining
        # prompt tokens to process (zero sampled tokens will be emitted).
        if (
            input_batch.has_prefill
            and input_batch.num_draft_tokens == 0
            and grammar_output is None
            and self.sampler is not None
            and getattr(input_batch, "num_computed_prefill_tokens_np", None) is not None
            and getattr(input_batch, "prefill_len_np", None) is not None
            and bool(
                np.all(
                    input_batch.num_computed_prefill_tokens_np
                    + input_batch.num_scheduled_tokens
                    < input_batch.prefill_len_np
                )
            )
            and self.sampler.get_logprobs_dims(input_batch.idx_mapping_np) is None
        ):
            if getattr(input_batch, "_logits_rows_contiguous", False):
                sample_hidden_states = hidden_states[
                    : input_batch.logits_indices.shape[0]
                ]
            else:
                sample_hidden_states = tilelang_inputs.gather_hidden_rows(
                    hidden_states, input_batch.logits_indices
                )
            sink_flags = (
                self._sink_flags(input_batch) if self.sink is not None else None
            )
            num_reqs = input_batch.num_reqs
            dev = sample_hidden_states.device
            sampled = torch.zeros((num_reqs, 1), dtype=torch.int64, device=dev)
            num_sampled = torch.zeros((num_reqs,), dtype=torch.int32, device=dev)
            num_rejected = torch.zeros((num_reqs,), dtype=torch.int32, device=dev)
            sink_alternates = (
                SinkAlternates(torch.empty((num_reqs, 0), dtype=torch.int64, device=dev))
                if (self.sink is not None and self.sink.rejection)
                else None
            )
            output = SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sink_alternates=sink_alternates,
            )
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        if getattr(input_batch, "_logits_rows_contiguous", False):
            sample_hidden_states = hidden_states[: input_batch.logits_indices.shape[0]]
        else:
            sample_hidden_states = tilelang_inputs.gather_hidden_rows(
                hidden_states, input_batch.logits_indices
            )
        if self._verifies_greedily(input_batch, grammar_output):
            sink_flags: torch.Tensor | None = None
            cut_cols: torch.Tensor | None = None
            if self.sink is not None:
                head = self._language_model().lm_head
                any_min_tokens = getattr(
                    self.sampler, "any_shard_min_tokens_mask", None
                )
                has_min_tokens = bool(
                    callable(any_min_tokens)
                    and any_min_tokens(input_batch.idx_mapping_np)
                )
                if (
                    self.sink.rejection
                    and not self.sink.config.has_secondary_gate
                    and not has_min_tokens
                    and hasattr(head, "tilelang_vocab_greedy")
                    and hasattr(head, "packed_bf16_exponent_base")
                    and self.sink.num_candidates <= 16
                    and hasattr(self.sink, "flags_and_cut_cols")
                ):
                    shard = head.shard_indices
                    sink_flags, cut_cols = self._sink_flags_and_cut_cols(
                        input_batch,
                        shard.org_vocab_start_index,
                        shard.num_org_elements,
                    )
                else:
                    sink_flags = self._sink_flags(input_batch, sample_hidden_states)
            output = self._verify_greedily(
                sample_hidden_states, input_batch, sink_flags, cut_cols=cut_cols
            )
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        sink_flags = (
            self._sink_flags(input_batch, sample_hidden_states)
            if self.sink is not None
            else None
        )
        if hasattr(input_batch, "ensure_expanded_idx_mapping"):
            input_batch.ensure_expanded_idx_mapping(self.input_buffers)
        if self._verifies_coupled(input_batch, grammar_output):
            output = self._verify_coupled(
                sample_hidden_states, input_batch, sink_flags
            )
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        if self._verifies_from_shards(input_batch, grammar_output, sink_flags):
            output = self._verify_from_shards(
                sample_hidden_states, input_batch, sink_flags
            )
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        if self._samples_from_shards(input_batch, grammar_output, sink_flags):
            output = self._sample_from_shards(
                sample_hidden_states, input_batch, sink_flags
            )
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        if self._samples_split_from_shards(input_batch, grammar_output, sink_flags):
            output = self._sample_split_from_shards(sample_hidden_states, input_batch)
            return self._finalize_spark_sample(
                output, sample_hidden_states, input_batch, sink_flags
            )
        logits = self.model_state.compute_sample_logits(sample_hidden_states)
        if self.masked_token_ids is not None:
            logits.index_fill_(-1, self.masked_token_ids, float("-inf"))
        if grammar_output is not None and logits.shape[0] > 0:
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
                getattr(grammar_output, "num_invalid_spec_tokens", None),
            )
        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            output = self.sampler(logits, input_batch)
        else:
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            output = self.rejection_sampler(
                logits,
                input_batch,
                self.speculator.draft_logits,
                dead_row_cut=getattr(self, "_dead_row_cut", None),
                sink_flags=sink_flags,
            )
        return self._finalize_spark_sample(
            output, sample_hidden_states, input_batch, sink_flags
        )

    def _run_spark_sample_tokens(
        self,
        orig_sample_tokens: Callable[[Any, GrammarOutput | None], Any],
        grammar_output: GrammarOutput | None,
    ):
        self._bind_dynamic_draft_depth_provider()
        state = getattr(self, "execute_model_state", None)
        started_context = False
        if (
            state is not None
            and getattr(self, "is_last_pp_rank", True)
            and getattr(self, "pcp_manager", None) is None
            and state.aux_hidden_states
            and getattr(self, "speculator", None) is not None
        ):
            start_context = getattr(
                self.speculator, "start_async_context_projection", None
            )
            if callable(start_context):
                with self.draft_context():
                    started_context = bool(
                        start_context(
                            state.aux_hidden_states,
                            state.input_batch.num_tokens,
                        )
                    )
        try:
            return orig_sample_tokens(self, grammar_output)
        finally:
            if started_context:
                finish_context = getattr(
                    self.speculator, "finish_async_context_projection", None
                )
                if callable(finish_context):
                    finish_context()

    def sample_tokens(self, grammar_output: GrammarOutput | None):
        return self._run_spark_sample_tokens(
            lambda _self, g: super(SparkModelRunnerMixin, _self).sample_tokens(g),
            grammar_output,
        )
