# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from spark_ds41 import lite, prompt_memory
from spark_ds41.cluster_features import get_chunk_sizes, get_expert_offload_config
from spark_ds41.direct_io import lora_endpoint, weightless
from spark_ds41.direct_io.position_table import PositionLock
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from spark_ds41.model import ced
from spark_ds41.model.ced import (
    CED_CUDAGRAPH_QUERY_LEN,
    CEDState,
    ced_decoder_start,
    replay_rows,
)

logger = init_logger(__name__)
from spark_ds41.model.sparse_mla import DeepseekV41Metadata
from spark_ds41.tilelang import ced as ced_kernels
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start (see ``common/engram.py``). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    With disk Engram tables, the host also keeps each request's prefill tokens
    and hashes the rows of a step's prefill chunks when it prepares the step,
    a step before the GPU runs it, so the reader can read them while the
    previous step computes (``engram_rows/host_hash.py``). Rows of tokens the
    GPU samples are hashed on the GPU as before; one step can hold both.
    """

    _ced_streaming_prefix_start: tuple[str, int] | None = None
    # Requests whose cached decoder rows reach past their own replay floor.
    _ced_continued: frozenset[str] = frozenset()
    supports_captured_full_attn_metadata: bool = True
    mm_prefix_ranges: dict[str, Any] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        # Where experts are read from the drive, the memory of graphs that hold one kind of
        # secondary kernels only is worth more as expert slots. In the graphs with both kinds
        # a LoRA batch has a few more kernels, which find no marked row. On several Sparks
        # another batch would lose more there: a step with LoRA kernels sends its attention
        # output the slower way (``_o_proj``, ``has_wo_lora``).
        self._lora_graphs_hold_both: bool = get_expert_offload_config(
            vllm_config
        ).reads_into_slots
        self._one_secondary_graph: bool = (
            self._lora_graphs_hold_both
            and vllm_config.parallel_config.tensor_parallel_size == 1
        )
        runner = getattr(self, "encoder_runner", None)
        embeds = getattr(runner, "inputs_embeds", None)
        if embeds is not None and prompt_memory.enabled():
            shape, dtype = embeds.shape, embeds.dtype
            runner.inputs_embeds = embeds = None  # two of them would not fit side by side
            runner.inputs_embeds = prompt_memory.chunk_buffer(*shape, dtype=dtype, device=device)
        self.ced_state: CEDState | None = None
        self._ced_prompt_logprobs: set[str] = set()
        self._ced_prefix_start: dict[str, int] = {}
        self._ced_recovery_prompt_end: dict[str, int] = {}
        self._ced_batch: InputBatch | None = None
        self.max_cudagraph_query_len: int | None = None
        self._prompt_replay = ced.configure_from_vllm_config(vllm_config)
        if ced_decoder_start(self.model_config.hf_config) is not None:
            replay = self._prompt_replay
            self.max_cudagraph_query_len = CED_CUDAGRAPH_QUERY_LEN
            logger.info(
                "CED prompt replay tokens=%d, prefix reserve=%d, "
                "max_cudagraph_query_len=%d",
                replay.standard_tokens,
                replay.prefix_reserve,
                self.max_cudagraph_query_len,
            )
            # Every graph and prompt mode needs a capacity for each request
            # count, capped at the scheduler's total token budget.
            sizes = {self.max_num_tokens}
            for rows in {
                self.max_cudagraph_query_len,
                replay.standard_tokens,
            }:
                upper = min(self.max_num_tokens, self.max_num_reqs * rows)
                sizes.add(upper)
                sizes.update(range(rows, upper + 1, rows))
            sizes.update(
                n for n in (vllm_config.compilation_config.cudagraph_capture_sizes or ())
                if 0 < n <= self.max_num_tokens
            )
            capacities = tuple(sorted(sizes))
            self.ced_state = CEDState(
                self.max_num_reqs, self.max_num_tokens, capacities, device
            )
            hf = self.model_config.hf_config
            parallel = vllm_config.parallel_config
            self.ced_state.warmup(
                hf.hidden_size,
                hf.hc_mult,
                sink_columns=model.get_sink_residual_columns() is not None,
            )
            # The drafter (loaded before the model state) keeps context only for
            # the decoder's kept rows: its windows start at the same replay bound,
            # read from the buffer its captured graphs were recorded with.
            from spark_ds41.model.attention import DeepseekV4Attention

            for layer in get_layers_from_vllm_config(
                vllm_config, DeepseekV4Attention
            ).values():
                if layer.is_draft:
                    layer.bind_draft_replay_start(self.ced_state.replay_start)
            if (
                is_breakable_cudagraph_enabled()
                and self.max_num_tokens == 4096
                and parallel.decode_context_parallel_size == 1
                and parallel.data_parallel_size == 1
                and vllm_config.lora_config is None
            ):
                self.single_request_prefill_cudagraph_tokens = 4096
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (self.max_num_reqs, depth), -1, dtype=torch.int32, device=device
            )
            # Rows of every batch size share one kernel; the runner's
            # batch-to-request-state index is int64 (np.intp).
            from spark_ds41.tilelang import lookback, prepare

            prepare.declare(
                lambda: [
                    prepare.call(
                        lookback.gather_lookback_kernel,
                        *lookback.gather_lookback_key(depth, "int64"),
                    )
                ]
            )
        from .model import DeepseekV4Model

        # The runner can stage even plain text in a persistent embeddings
        # buffer. Trust that buffer only when no other input can populate it.
        for module in model.modules():
            if isinstance(module, DeepseekV4Model) and module._embedding_mix_mode:
                mm = self.model_config.multimodal_config
                logger.info("[entry-check] runner=%s state=%s prompt=%s mm=%s image=%s",
                            runner is not None, hasattr(self, "inputs_embeds"),
                            self.model_config.enable_prompt_embeds, mm and mm.enable_mm_embeds,
                            mm and mm.get_limit_per_prompt("image"))
                if self.model_config.enable_prompt_embeds or (
                    mm is not None
                    and (mm.enable_mm_embeds or mm.get_limit_per_prompt("image") != 0)
                ):
                    raise ValueError("The embedding mix requires unmodified text inputs")
                module._text_embedding_buffer = getattr(runner, "inputs_embeds", None)

        # Position tables in host memory: the rows of long requests are locked first.
        tables = {
            id(table): table
            for module in model.modules()
            if (table := getattr(module, "position_table", None)) is not None
        }
        self._position_lock = PositionLock(tables.values()) if tables else None

        self.disk_engram_models = tuple(
            module
            for module in model.modules()
            if isinstance(module, DeepseekV4Model) and module.disk_engram
        )
        self.ced_models = tuple(
            module
            for module in model.modules()
            if isinstance(module, DeepseekV4Model)
            and module.ced_decoder_start is not None
        )
        # Disk Engram: each live request's prefill tokens (prompt, and on resumption
        # the outputs it recomputes), for the host's hash of its prefill chunks.
        self._prefill_tokens: dict[str, np.ndarray] = {}
        self._host_engram_hash = None
        self._prefetched_engram_ids: tuple[tuple[Any, ...], np.ndarray] | None = None
        self._mm_admit_in_step: bool = False
        self._mm_admit_drain_before_stage: bool = False
        # GLP steering of the requests made to the steered model name: each
        # request state's mark, and the steering whose rows a step marks from them.
        self.steering = next(
            (
                module.glp
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and module.glp is not None
            ),
            None,
        )
        self._steering_has_local_layers: bool = bool(
            self.steering is not None
            and any(
                module.start_layer <= layer < module.end_layer
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and module.glp is not None
                for layer in module.glp.layers
            )
        )
        self.steered_requests: UvaBackedTensor | None = None
        self._steered_req_ids: set[str] = set()
        self._steering_rows_dirty_len: int = 0
        if self.steering is not None:
            self.steered_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            from spark_ds41.tilelang import glp_rows, prepare

            prepare.declare(lambda: [prepare.call(glp_rows.mark_rows_kernel, "int64")])

        self.lora_runtime = next(
            (
                module.lora_runtime
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lora_runtime", None) is not None
            ),
            None,
        )
        self._lora_has_local_layers: bool = bool(
            self.lora_runtime is not None
            and any(
                module.lora_runtime.has_local_layers(
                    module.start_layer, module.end_layer
                )
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lora_runtime", None) is not None
            )
        )
        self.lora_requests: UvaBackedTensor | None = None
        self._lora_req_ids: set[str] = set()
        self._lora_rows_dirty_len: int = 0
        if self.lora_runtime is not None:
            self.lora_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            self.lora_requests.np.fill(0)
            self.lora_requests.copy_to_uva()
            if self.steering is None:
                from spark_ds41.tilelang import glp_rows, prepare

                prepare.declare(
                    lambda: [prepare.call(glp_rows.mark_rows_kernel, "int64")]
                )

        self._lite_cfg = lite.get_lite_config(vllm_config)
        rcfg = getattr(vllm_config, "reasoning_config", None)
        r_starts = getattr(rcfg, "reasoning_start_token_ids", None) or ()
        r_nat_ends = getattr(rcfg, "natural_reasoning_end_token_ids", None) or ()
        r_ends = getattr(rcfg, "reasoning_end_token_ids", None) or ()
        self._think_start_id: int = int(r_starts[0]) if r_starts else 128798
        if r_nat_ends:
            self._think_end_id: int = int(r_nat_ends[-1])
        elif 128799 in r_ends:
            self._think_end_id = 128799
        elif r_ends:
            self._think_end_id = int(r_ends[-1])
        else:
            self._think_end_id = 128799
        self.lite_moe = next(
            (
                module.lite_moe
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lite_moe", None) is not None
            ),
            None,
        )
        self._lite_moe_has_local_layers: bool = bool(
            self.lite_moe is not None
            and any(
                module.start_layer <= layer < module.end_layer
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lite_moe", None) is not None
                for layer in module.lite_moe.layers
            )
        )
        self.lite_requests: UvaBackedTensor | None = None
        self._lite_requests_dirty: bool = False
        self._lite_req_ids: set[str] = set()
        self._lite_req_id_to_slot: dict[str, int] = {}
        self._lite_rows_dirty_len: int = 0
        self._lite_auto_budget_slots: set[int] = set()
        self._lite_budget_pulse_steps: dict[int, int] = {}
        self._lite_budget_done_slots: set[int] = set()
        if self._lite_cfg.enabled or self.lite_moe is not None:
            self.lite_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            self.lite_requests.np.fill(0)
            self.lite_requests.copy_to_uva()

    def prepare_streaming_update(self, req_id: str) -> None:
        """Keep decoder history when the runner refreshes a live request."""
        self._ced_streaming_prefix_start = (
            req_id,
            self._ced_prefix_start.get(req_id, 0),
        )

    def _ensure_host_engram_hash(self, model):
        if self._host_engram_hash is None:
            engram_hash = getattr(model, "engram_hash", None)
            if engram_hash is None:
                return None
            from spark_ds41.engram_rows.host_hash import HostEngramHash

            layout = engram_hash.layout
            geometry = layout.geometry
            self._host_engram_hash = HostEngramHash(
                layout.token_map,
                geometry.multipliers,
                geometry.primes,
                geometry.offsets,
            )
        return self._host_engram_hash

    def _long_chunk_rows(self, done: int, left: int) -> int | None:
        """The rows of a prompt's next chunk where the last one may be longer than the usual
        ones, else None. ``done`` tokens are done, and ``left`` to go."""
        sizes = get_chunk_sizes(getattr(self, "vllm_config", None))
        if not sizes.long:
            return None
        return sizes.next_chunk(done, left, alone=len(self.__dict__.get("_live_requests", ())) == 1)

    def _long_chunk_follows(self, done: int, left: int) -> bool:
        """Whether the Engram rows of a chunk that is longer than the usual ones are read ahead
        now. ``done`` tokens of its prompt are done after this step, and ``left`` to go."""
        if left <= 0 or not self.disk_engram_models:
            return False
        rows = self._long_chunk_rows(done, left)
        return rows is not None and rows > get_chunk_sizes(getattr(self, "vllm_config", None)).usual

    def _prefetch_chunk0_engram(
        self, tokens: np.ndarray, num_computed_tokens: int
    ) -> None:
        start = max(int(num_computed_tokens), 0)
        remaining = len(tokens) - start
        if remaining <= 0:
            return
        for model in self.disk_engram_models:
            layout = getattr(model, "engram_layout", None)
            if layout is None or not getattr(layout, "caps", None):
                continue
            host_hash = self._ensure_host_engram_hash(model)
            if host_hash is None:
                continue
            engram_0 = next(
                (
                    layer.engram
                    for layer in model.layers[model.start_layer : model.end_layer]
                    if getattr(layer, "engram", None) is not None
                    and getattr(layer.engram, "layer_hash_index", -1) == 0
                    and getattr(layer.engram.embed_tokens, "disk_rows", None) is not None
                ),
                None,
            )
            if engram_0 is None:
                continue
            max_tokens = getattr(self, "max_num_tokens", layout.caps[0].max_tokens)
            chunk_rows = min(remaining, layout.caps[0].max_tokens, max_tokens)
            if (long := self._long_chunk_rows(start, remaining)) is not None:
                chunk_rows = min(chunk_rows, long)
            if chunk_rows <= 0:
                continue
            positions = np.arange(start, start + chunk_rows, dtype=np.int64)
            ids_0 = host_hash.step_ids(
                chunk_rows,
                ((0, chunk_rows, tokens, positions),),
                columns=self._engram_host_columns(model),
                layer=0,
            )
            engram_0.embed_tokens.disk_rows.prefetch(ids_0)

    def _should_auto_budget_lite_request(
        self, prefill_ids: Any, reasoning_effort: str | None
    ) -> bool:
        """Auto-budget a ``lite`` request only when its prompt leaves an open
        ``<think>`` span or when ``reasoning_effort != "none"`` without an
        already-closed trailing ``<think>...</think>`` assistant prefix."""
        if prefill_ids is not None:
            start_id = self._think_start_id
            end_id = self._think_end_id
            n = len(prefill_ids)
            for idx in range(n - 1, -1, -1):
                tok = int(prefill_ids[idx])
                if tok == start_id:
                    return True
                if tok == end_id:
                    if n - 1 - idx <= 8:
                        return False
                    return reasoning_effort != "none"
        return reasoning_effort != "none"

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self.__dict__.setdefault("_live_requests", set()).add(new_req_data.req_id)
        if self.disk_engram_models:
            if new_req_data.prefill_token_ids is not None:
                tokens = np.asarray(new_req_data.prefill_token_ids, dtype=np.int32)
                self._prefill_tokens[new_req_data.req_id] = tokens
                if not getattr(self, "_skip_engram_prefetch", False):
                    self._prefetch_chunk0_engram(
                        tokens, new_req_data.num_computed_tokens
                    )
            if getattr(new_req_data, "mm_features", None):
                self._mm_admit_in_step = True
        sampling = new_req_data.sampling_params
        if self.steered_requests is not None:
            steered = weightless.is_marked(sampling)
            self.steered_requests.np[req_index] = steered
            steered_ids = getattr(self, "_steered_req_ids", None)
            if steered_ids is not None:
                if steered:
                    steered_ids.add(new_req_data.req_id)
                else:
                    steered_ids.discard(new_req_data.req_id)
        lora_reqs = getattr(self, "lora_requests", None)
        if lora_reqs is not None:
            lora_marked = lora_endpoint.is_marked(sampling)
            lora_reqs.np[req_index] = 1 if lora_marked else 0
            lora_ids = getattr(self, "_lora_req_ids", None)
            if lora_ids is not None:
                if lora_marked:
                    lora_ids.add(new_req_data.req_id)
                else:
                    lora_ids.discard(new_req_data.req_id)
        if getattr(self, "lite_requests", None) is not None:
            is_lite = lite.is_marked(sampling)
            self.lite_requests.np[req_index] = 1 if is_lite else 0
            self._lite_requests_dirty = True
            lite_ids = getattr(self, "_lite_req_ids", None)
            if lite_ids is not None:
                if is_lite:
                    lite_ids.add(new_req_data.req_id)
                    self._lite_req_id_to_slot[new_req_data.req_id] = req_index
                else:
                    lite_ids.discard(new_req_data.req_id)
                    self._lite_req_id_to_slot.pop(new_req_data.req_id, None)
            self._lite_budget_pulse_steps.pop(req_index, None)
            self._lite_budget_done_slots.discard(req_index)
            tcfg = getattr(self, "_lite_cfg", None)
            if (
                is_lite
                and tcfg is not None
                and tcfg.thinking_token_budget is not None
                and (sampling is None or sampling.thinking_token_budget is None)
                and self._should_auto_budget_lite_request(
                    getattr(new_req_data, "prefill_token_ids", None),
                    tcfg.reasoning_effort,
                )
            ):
                self._lite_auto_budget_slots.add(req_index)
            else:
                self._lite_auto_budget_slots.discard(req_index)
        if sampling is not None and sampling.prompt_logprobs is not None:
            self._ced_prompt_logprobs.add(new_req_data.req_id)
        else:
            self._ced_prompt_logprobs.discard(new_req_data.req_id)
        # Fresh decoder pages lack cached history; streaming updates retain
        # the live request's private pages and therefore its original boundary.
        pending = self._ced_streaming_prefix_start
        streaming = pending is not None and pending[0] == new_req_data.req_id
        prefix_start = pending[1] if streaming else new_req_data.num_computed_tokens
        # Only the local, all-group lookup can cross the reconstruction floor, and it
        # says from where on the cached decoder rows were computed. The new rows read
        # the window before them from the cached pages.
        cached_from = getattr(new_req_data, "decoder_rows_from", None)
        if cached_from is not None and not streaming:
            window = int(self.model_config.hf_config.sliding_window)
            prefix_start = max(cached_from, prefix_start - window)
            self._ced_continued |= {new_req_data.req_id}
        else:
            self._ced_continued -= {new_req_data.req_id}
        self._ced_streaming_prefix_start = None
        self._ced_prefix_start[new_req_data.req_id] = prefix_start
        prefill_ids = new_req_data.prefill_token_ids
        if (
            prefill_ids is not None
            and len(prefill_ids) > new_req_data.prompt_len
            and not getattr(new_req_data, "is_streaming_input", False)
        ):
            self._ced_recovery_prompt_end[new_req_data.req_id] = new_req_data.prompt_len
        else:
            self._ced_recovery_prompt_end.pop(new_req_data.req_id, None)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.__dict__.setdefault("_live_requests", set()).discard(req_id)
        if getattr(self, "_position_lock", None) is not None:
            self._position_lock.drop(req_id)
        self._prefill_tokens.pop(req_id, None)
        cached = getattr(self, "_prefetched_engram_ids", None)
        if cached is not None and any(req[0] == req_id for req in cached[0][2]):
            self._prefetched_engram_ids = None
        self._ced_prompt_logprobs.discard(req_id)
        self._ced_prefix_start.pop(req_id, None)
        self._ced_recovery_prompt_end.pop(req_id, None)
        self._ced_continued -= {req_id}
        steered_ids = getattr(self, "_steered_req_ids", None)
        if steered_ids is not None:
            steered_ids.discard(req_id)
        lora_ids = getattr(self, "_lora_req_ids", None)
        if lora_ids is not None:
            lora_ids.discard(req_id)
        lite_ids = getattr(self, "_lite_req_ids", None)
        if lite_ids is not None:
            lite_ids.discard(req_id)
        slot_map = getattr(self, "_lite_req_id_to_slot", None)
        if slot_map is not None:
            old_slot = slot_map.pop(req_id, None)
            if old_slot is not None:
                self._lite_auto_budget_slots.discard(old_slot)
                self._lite_budget_pulse_steps.pop(old_slot, None)
                self._lite_budget_done_slots.discard(old_slot)
        clear_paused = getattr(
            getattr(self, "model", None), "clear_paused_prefill", None
        )
        if callable(clear_paused):
            clear_paused((req_id,))

    def compacts_short_queries(self, batch) -> bool:
        """Whether CED compacts a request whose chunk fits the graphs' query bound
        (``max_cudagraph_query_len``): a prefill chunk of at most that many rows
        that keeps fewer, such as the first chunk after a prefix hit just before a
        chunk boundary. A compacted step runs eagerly; ``batch`` is the runner's
        request state before dispatch."""
        if self.ced_state is None or batch is None or not batch.has_prefill:
            return False
        keep_full, _, limits = self._ced_rows(batch)
        return any(
            not full and limit < q <= CED_CUDAGRAPH_QUERY_LEN
            for q, full, limit in zip(batch.num_scheduled_tokens, keep_full, limits)
        )

    def can_use_single_request_prefill_graph(self, num_reqs, num_tokens, req_ids):
        lora_ids = getattr(self, "_lora_req_ids", None)
        if lora_ids and not lora_ids.isdisjoint(req_ids):
            return False
        return (
            self.single_request_prefill_cudagraph_tokens > 0
            and num_reqs == 1
            and num_tokens == self.single_request_prefill_cudagraph_tokens
            and not any(req in self._ced_prompt_logprobs for req in req_ids)
            and not any(req in self._ced_recovery_prompt_end for req in req_ids)
        )

    def finalize_cudagraph_inputs(self, model_inputs, cg_mode):
        if cg_mode == CUDAGraphMode.PIECEWISE:
            # prepare_attn stages CED after prepare_dummy_inputs. Capture the
            # same compact branch and persistent index buffer used by serving.
            model_inputs["ced_indices"] = self.get_ced_indices()

    def get_ced_indices(self) -> torch.Tensor | None:
        return None if self.ced_state is None else self.ced_state.get_indices()

    def _ced_rows(self, batch) -> tuple[list[bool], list[int], list[int]]:
        """Full-row flags, replay floors and row limits for an ``InputBatch``, or the
        runner's request state before dispatch (the same fields)."""
        req_ids = batch.req_ids
        nr = len(req_ids)
        keep_full = [req_id in self._ced_prompt_logprobs for req_id in req_ids]
        floors, limits = replay_rows(
            batch.num_scheduled_tokens[:nr],
            batch.num_computed_prefill_tokens_np[:nr],
            batch.prefill_len_np[:nr],
            [self._ced_prefix_start.get(req_id, 0) for req_id in req_ids],
            keep_full,
            (
                [
                    self._ced_recovery_prompt_end.get(req_id, total)
                    for req_id, total in zip(req_ids, batch.prefill_len_np[:nr])
                ]
                if self._ced_recovery_prompt_end
                else None
            ),
            [req_id in self._ced_continued for req_id in req_ids],
        )
        return keep_full, floors, limits

    def _stage_ced(self, input_batch: InputBatch, *, force_full: bool = False) -> None:
        state = self.ced_state
        if state is None:
            return
        nr = input_batch.num_reqs
        if force_full:
            keep_full, floors, limits = [True] * nr, [0] * nr, None
        else:
            keep_full, floors, limits = self._ced_rows(input_batch)
        state.stage(
            input_batch.query_start_loc,
            input_batch.seq_lens,
            input_batch.num_scheduled_tokens[:nr],
            keep_full,
            floors,
            limits,
        )
        encoder_only = (
            not force_full
            and nr > 0
            and all(
                not keep_full[i]
                and int(input_batch.num_computed_prefill_tokens_np[i])
                < int(input_batch.prefill_len_np[i])
                and int(input_batch.num_computed_prefill_tokens_np[i])
                + int(input_batch.num_scheduled_tokens[i])
                <= floors[i]
                for i in range(nr)
            )
        )
        state.encoder_only = encoder_only
        if not force_full:
            self._prepare_slot_memory(input_batch)
            if getattr(self, "_position_lock", None) is not None:
                self._position_lock.before_step(input_batch)
        self._plan_expert_slots(input_batch, encoder_only)
        for m in getattr(self, "ced_models", ()):
            m._ced_encoder_only = encoder_only
        self._ced_batch = input_batch

    def _prepare_slot_memory(self, batch) -> None:
        """Tell the expert slots how large the step is, and whether a prompt is under way."""
        from spark_ds41.expert_slots.cache import IDLE_PROMPT_ROWS, GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is None:
            return
        pool.pause_first_fill()
        n = batch.num_reqs
        rows = np.asarray(batch.num_scheduled_tokens[:n], dtype=np.int64)
        starts = np.asarray(batch.num_computed_prefill_tokens_np[:n], dtype=np.int64)
        ends = starts + rows
        live = self.__dict__.get("_live_requests", ())
        served = all(req_id in live for req_id in batch.req_ids[:n])  # else the warm-up's
        in_prompt = starts < np.asarray(batch.prefill_len_np[:n])
        # ``num_scheduled_tokens`` still has the drafts that the step's budget left out.
        run = np.diff(np.asarray(batch.query_start_loc_np[: n + 1], dtype=np.int64))
        pool.set_step_requests(batch.req_ids[:n] if served else (), run if served else run[:0])
        if pool.copied is not None:
            pool.copied.begin_step(batch.req_ids[:n] if served else (), run, starts, in_prompt)
        pool.counts_prompt = bool(
            n > 0
            and served
            and rows.sum() <= IDLE_PROMPT_ROWS
            and in_prompt.all()
        )
        pool.runs_prompt = False
        if in_prompt.any():
            _, _, limits = self._ced_rows(batch)
            pool.start_prompt(
                (tuple(batch.req_ids[:n]), tuple(starts.tolist())),
                run,
                min(int(m.ced_decoder_start) for m in self.ced_models),
                np.minimum(run, limits),
                answering=not in_prompt.all() or any(r not in batch.req_ids[:n] for r in live),
            )
        if pool.memory_slots == 0:
            return
        paused = getattr(self.model, "paused_prefill_rows", None)
        paused_rows = int(paused()) if callable(paused) else 0
        pool.prepare_memory(
            int(rows.sum()),
            prompt_under_way=bool((ends < np.asarray(batch.prefill_len_np[:n])).any())
            or paused_rows > 0,
            paused_rows=paused_rows,
            long_chunk_next=n == 1
            and self._long_chunk_follows(int(ends[0]), int(batch.prefill_len_np[0]) - int(ends[0])),
            prompt=bool(in_prompt.any()),
        )

    def _plan_expert_slots(self, batch, encoder_only: bool) -> None:
        """Tell the expert slots which layers the rest of a long prompt runs.

        A chunk that ends at or before the replay floor runs only the layers before the
        decoder's first, so until the prompt's last chunk no other layer needs experts.
        """
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is None:
            return
        layers = tokens_left = 0
        pool.whole_layers = min((int(m.ced_decoder_start) for m in self.ced_models), default=0)
        if encoder_only and batch.num_reqs == 1:
            end = int(batch.num_computed_prefill_tokens_np[0]) + int(
                batch.num_scheduled_tokens[0]
            )
            layers = pool.whole_layers
            tokens_left = int(batch.prefill_len_np[0]) - end
        if batch.num_reqs > 0 and batch.has_prefill:
            widest = int(np.argmax(batch.num_scheduled_tokens[: batch.num_reqs]))
            pool.start_chunk(
                batch.req_ids[widest], int(batch.num_computed_prefill_tokens_np[widest])
            )
        pool.plan_prefill(
            batch.req_ids[0] if layers else None,
            layers,
            tokens_left,
            alone=len(self.__dict__.get("_live_requests", ())) == 1,
        )

    def stage_full_cudagraph_attn(self, input_batch: InputBatch) -> None:
        state = self.ced_state
        if state is None:
            return
        _, floors, _ = self._ced_rows(input_batch)
        state.stage_floors(floors)
        self._ced_batch = input_batch

    def prepare_cudagraph_replay(
        self, input_buffers: Any, num_reqs: int, num_tokens: int
    ) -> None:
        state = self.ced_state
        if state is not None:
            state.prepare_cudagraph_replay(
                input_buffers.query_start_loc,
                input_buffers.seq_lens,
                num_reqs,
            )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        # Runtime prepares attention before model inputs. Capture does the reverse;
        # both paths populate the same persistent packing buffers.
        self._stage_ced(input_batch, force_full=for_capture)
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
        )
        state = self.ced_state
        if state is not None:
            # The decoder's rows are the step's rows gathered by CED's indices.
            # Adaptive verification marks dead rows inside the batch, and the
            # plan's CPU upper bound leaves -1 indices at its end, so the
            # step's padding mask is gathered, not truncated. The mask is a new
            # tensor each step: CED steps must not replay a CUDA graph.
            indices = state.get_indices()
            routing_mask = None
            if indices is not None:
                if cudagraph_mode != CUDAGraphMode.NONE:
                    raise RuntimeError("CED decoder routing requires eager execution")
                routing_mask = ced_kernels.routing_mask(indices, input_batch.is_padding)
            seen: set[int] = set()
            for value in metadata.values():
                if isinstance(value, DeepseekV41Metadata) and id(value) not in seen:
                    seen.add(id(value))
                    value.swa_replay_start = state.replay_start
                    if state.plan is not None:
                        value.decoder = state.decoder_metadata(value)
                        value.decoder.routing_mask = routing_mask
        return metadata

    def _disk_engram_readers(self) -> list[Any]:
        readers: list[Any] = []
        for model in getattr(self, "disk_engram_models", ()):
            for layer in model.layers[model.start_layer : model.end_layer]:
                engram = getattr(layer, "engram", None)
                if engram is None:
                    continue
                embed_tokens = getattr(engram, "embed_tokens", None)
                disk_rows = getattr(embed_tokens, "disk_rows", None)
                if disk_rows is not None:
                    readers.append(disk_rows)
        return readers

    @contextmanager
    def _suspend_disk_engram_timeouts(self):
        readers = self._disk_engram_readers()
        paused = []
        try:
            for reader in readers:
                pause = getattr(reader, "pause_timeout", None)
                if callable(pause):
                    pause()
                    paused.append(reader)
            yield
        finally:
            for reader in reversed(paused):
                resume = getattr(reader, "resume_timeout", None)
                if callable(resume):
                    resume()

    def _sync_pre_embed_sp_gates(self, input_batch: InputBatch) -> None:
        """Synchronize ``lora_runtime.step_active`` and ``_step_ced_has_indices``
        before ``vl_model.embed_input_ids`` decides whether ``inputs_embeds`` can
        populate only this rank's local SP slice."""
        if self.ced_state is not None and self._ced_batch is not input_batch:
            self._stage_ced(input_batch)
        ced_has_indices = (
            self.get_ced_indices() is not None if self.ced_state is not None else False
        )
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            num_reqs = input_batch.num_reqs
            lora_ids = self._lora_req_ids
            lora_rt.step_active = bool(lora_ids) and not lora_ids.isdisjoint(
                input_batch.req_ids[:num_reqs]
            )
        lm = getattr(self.model, "language_model", None)
        inner = (
            getattr(lm, "model", None)
            if lm is not None
            else getattr(self.model, "model", None)
        )
        if inner is not None:
            inner._step_ced_has_indices = ced_has_indices

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        self._sync_pre_embed_sp_gates(input_batch)
        if not getattr(self, "disk_engram_models", ()) or not scheduled_encoder_inputs:
            return super().prepare_inputs_embeds(
                scheduled_encoder_inputs, input_batch, req_states
            )
        with self._suspend_disk_engram_timeouts():
            inputs_embeds = super().prepare_inputs_embeds(
                scheduled_encoder_inputs, input_batch, req_states
            )
            # Retire vision-encoder GPU work (and any in-flight prior-step
            # Engram gather) before prepare_inputs stages this step's Engram
            # rows, so multi-image ViT execution is never charged against the
            # reader's inter-step gather timeout (#1419).
            if (
                torch.cuda.is_initialized()
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.cuda.current_stream(getattr(self, "device", None)).synchronize()
            return inputs_embeds

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        window = self.lookback_token_ids
        if window is not None:
            from spark_ds41.tilelang.lookback import gather_lookback

            # When a prior step admitted a new multimodal request, drain its
            # forward before staging the next step's Engram rows so slow peer
            # payload delivery cannot trip the reader's inter-step gather bound.
            if getattr(self, "_mm_admit_drain_before_stage", False):
                self._mm_admit_drain_before_stage = False
                if (
                    self.disk_engram_models
                    and torch.cuda.is_initialized()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    with self._suspend_disk_engram_timeouts():
                        torch.cuda.current_stream(
                            getattr(self, "device", None)
                        ).synchronize()
            if getattr(self, "_mm_admit_in_step", False):
                self._mm_admit_in_step = False
                self._mm_admit_drain_before_stage = True

            # Queue disk Engram reads before super().prepare_inputs so NVMe I/O
            # overlaps host input prep and Layer 0. On segmented prefill steps
            # whose layer slice contains no Engram layer (e.g. [2, 8), [8, 14),
            # [20, 40)), skip the GPU lookback gather completely.
            per_model_seg_layers: list[tuple[Any, tuple[int, ...] | None, bool]] = []
            needs_engram_lookback = not self.disk_engram_models
            for model in self.disk_engram_models:
                seg_engram_layers = (
                    model.active_segment_engram_layer_indices()
                    if hasattr(model, "active_segment_engram_layer_indices")
                    else None
                )
                active_segment = getattr(model, "_active_prefill_segment", None)
                seg_is_final = (
                    True if active_segment is None else bool(active_segment[2])
                )
                per_model_seg_layers.append((model, seg_engram_layers, seg_is_final))
                if seg_engram_layers is None or seg_engram_layers:
                    needs_engram_lookback = True
            if needs_engram_lookback:
                gather_lookback(
                    window,
                    input_batch.idx_mapping,
                    req_states.num_computed_tokens.gpu,
                    req_states.all_token_ids.gpu,
                )
            for model, seg_engram_layers, seg_is_final in per_model_seg_layers:
                active_segment = getattr(model, "_active_prefill_segment", None)
                can_prefetch_next = self._segment_has_post_engram_window(
                    model, active_segment, seg_is_final
                )
                if seg_engram_layers is not None and not seg_engram_layers:
                    model._pending_engram_prefetch = (
                        self._make_engram_prefetch(model, input_batch)
                        if can_prefetch_next
                        else None
                    )
                    continue
                carry = getattr(model, "_paused_prefill_carry", None)
                has_saved_l14 = bool(
                    seg_engram_layers == (1,)
                    and carry is not None
                    and any(
                        idx in carry.saved_engram_early
                        and carry.saved_engram_early[idx] is not None
                        for idx, layer in enumerate(
                            model.layers[model.start_layer : model.end_layer],
                            start=model.start_layer,
                        )
                        if getattr(layer, "engram", None) is not None
                        and getattr(layer.engram, "layer_hash_index", -1) == 1
                    )
                )
                early = (
                    None
                    if has_saved_l14
                    else self._early_engram_ids(
                        model, input_batch, active_layers=seg_engram_layers
                    )
                )
                raw_has_prefill = getattr(input_batch, "has_prefill", None)
                model.prepare_disk_engram(
                    input_batch.input_ids,
                    input_batch.query_start_loc,
                    window,
                    early,
                    is_prefill=None
                    if raw_has_prefill is None
                    else bool(raw_has_prefill),
                )
                if seg_engram_layers is None or can_prefetch_next:
                    model._pending_engram_prefetch = self._make_engram_prefetch(
                        model, input_batch
                    )
                else:
                    model._pending_engram_prefetch = None
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.ced_state is not None:
            if self._ced_batch is not input_batch:
                self._stage_ced(input_batch)
            model_inputs["ced_indices"] = self.get_ced_indices()
        if self.steering is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            # Membership follows add/remove, unlike the per-slot marks which
            # can outlive a removed request until its slot is reused.
            steered_ids = self._steered_req_ids
            has_steered = bool(steered_ids) and not steered_ids.isdisjoint(
                input_batch.req_ids
            )
            self.steering.step_active = has_steered
            if has_steered:
                from spark_ds41.tilelang.glp_rows import mark_rows

                # The step's rows of steered requests; padding rows unmarked.
                mark_rows(
                    self.steering.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.steered_requests.copy_to_uva(),
                )
                self._steering_rows_dirty_len = max(
                    getattr(self, "_steering_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                dirty_len = getattr(self, "_steering_rows_dirty_len", 0)
                if dirty_len > 0:
                    self.steering.rows[:dirty_len].zero_()
                    self._steering_rows_dirty_len = 0
        if getattr(self, "lite_requests", None) is not None and getattr(
            self, "_lite_requests_dirty", False
        ):
            self.lite_requests.copy_to_uva()
            self._lite_requests_dirty = False
        if getattr(self, "lite_moe", None) is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            lite_ids = self._lite_req_ids
            has_lite = bool(lite_ids) and not lite_ids.isdisjoint(
                input_batch.req_ids
            )
            self.lite_moe.step_active = has_lite
            if has_lite:
                from spark_ds41.tilelang.lite_moe import mark_lite_rows

                assert self.lite_requests is not None
                mark_lite_rows(
                    self.lite_moe.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.lite_requests.gpu,
                    req_states.num_computed_tokens.gpu,
                    req_states.prefill_len.gpu,
                    input_batch.input_ids[:num_tokens_padded],
                )
                self._lite_rows_dirty_len = max(
                    getattr(self, "_lite_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                t_dirty = getattr(self, "_lite_rows_dirty_len", 0)
                if t_dirty > 0:
                    self.lite_moe.rows[:t_dirty].zero_()
                    self._lite_rows_dirty_len = 0
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            lora_ids = self._lora_req_ids
            has_lora = bool(lora_ids) and not lora_ids.isdisjoint(
                input_batch.req_ids[:num_reqs]
            )
            lora_rt.step_active = has_lora
            if has_lora:
                from spark_ds41.tilelang.glp_rows import mark_rows

                assert self.lora_requests is not None
                mark_rows(
                    lora_rt.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.lora_requests.copy_to_uva(),
                )
                self._lora_rows_dirty_len = max(
                    getattr(self, "_lora_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                l_dirty = getattr(self, "_lora_rows_dirty_len", 0)
                if l_dirty > 0:
                    lora_rt.rows[:l_dirty].zero_()
                    self._lora_rows_dirty_len = 0
        if window is not None:
            model_inputs["lookback_token_ids"] = window
        return model_inputs

    def _engram_host_columns(self, model) -> int:
        from spark_ds41.model import engram as engram_module
        from spark_ds41.engram_rows.host_hash import ALL_COLUMNS

        columns = ALL_COLUMNS
        if not engram_module.ENGRAM_CHECK_EARLY_IDS:
            masks = {
                layer.engram.embed_tokens.column_mask
                for layer in model.layers[model.start_layer : model.end_layer]
                if getattr(layer, "engram", None) is not None
            }
            check_early = any(
                layer.engram.embed_tokens.disk_rows is not None
                and layer.engram.embed_tokens.disk_rows.check_early
                for layer in model.layers[model.start_layer : model.end_layer]
                if getattr(layer, "engram", None) is not None
            )
            if len(masks) == 1 and not check_early:
                columns = next(iter(masks))
        return columns

    @staticmethod
    def _max_disk_engram_layer_idx(model) -> int:
        max_idx = -1
        for idx, layer in enumerate(
            model.layers[model.start_layer : model.end_layer],
            start=model.start_layer,
        ):
            engram = getattr(layer, "engram", None)
            if (
                engram is not None
                and getattr(getattr(engram, "embed_tokens", None), "disk_rows", None)
                is not None
            ):
                max_idx = idx
        return max_idx

    @classmethod
    def _segment_has_post_engram_window(
        cls, model, active_segment: Any, seg_is_final: bool
    ) -> bool:
        if active_segment is None or seg_is_final:
            return True
        try:
            _, (_, seg_end), _ = active_segment
        except Exception:  # noqa: BLE001
            return seg_is_final
        last_idx = cls._max_disk_engram_layer_idx(model)
        return last_idx >= 0 and int(seg_end) > last_idx + 1

    def _early_engram_ids(
        self,
        model,
        input_batch: InputBatch,
        *,
        active_layers: tuple[int, ...] | None = None,
    ):
        """The step's Engram row IDs the host can hash now, ``[tokens, layers, 24]``
        or ``(early_0, early_1_or_fn)`` (``host_hash.UNKNOWN`` for rows of tokens the
        GPU samples, -1 for padding), or None when the step has no prefill chunk to
        hash."""
        if not input_batch.has_prefill:
            return None
        if active_layers is not None and not active_layers:
            return None
        from spark_ds41.engram_rows.host_hash import (
            HostEngramHash,
            placed_by_host,
        )

        host_hash = self._ensure_host_engram_hash(model)
        columns = self._engram_host_columns(model)
        starts = input_batch.query_start_loc_np
        drafts = input_batch.num_draft_tokens_per_req
        num_tokens = int(input_batch.input_ids.shape[0])
        if active_layers != (1,):
            cached = getattr(self, "_prefetched_engram_ids", None)
            self._prefetched_engram_ids = None
        else:
            cached = None
        if cached is not None:
            cached_key, cached_ids = cached
            cur_reqs = []
            match = columns == cached_key[0]
            if match:
                for i, req_id in enumerate(input_batch.req_ids):
                    if not input_batch.is_prefilling_np[i] or (
                        drafts is not None and int(drafts[i]) != 0
                    ):
                        match = False
                        break
                    tokens = self._prefill_tokens.get(req_id)
                    if tokens is None:
                        match = False
                        break
                    first = int(starts[i])
                    rows = int(input_batch.num_scheduled_tokens[i])
                    start = int(input_batch.num_computed_prefill_tokens_np[i])
                    stop = min(start + rows, len(tokens))
                    if start >= stop:
                        match = False
                        break
                    cur_reqs.append((req_id, first, rows, start, stop))
            used_ids = None
            if match and tuple(cur_reqs) == cached_key[2] and num_tokens >= cached_key[1]:
                used_ids = cached_ids
            elif (
                match
                and len(cur_reqs) == len(cached_key[2])
                and len(cur_reqs) > 0
            ):
                prefix_ok = True
                used_rows = 0
                for req_idx, (actual_req, cached_req) in enumerate(
                    zip(cur_reqs, cached_key[2])
                ):
                    a_id, a_first, a_rows, a_start, a_stop = actual_req
                    c_id, c_first, c_rows, c_start, c_stop = cached_req
                    is_last = req_idx == len(cur_reqs) - 1
                    rows_ok = (
                        (0 < a_rows <= c_rows and a_stop <= c_stop)
                        if is_last
                        else (a_rows == c_rows and a_stop == c_stop)
                    )
                    if (
                        a_id != c_id
                        or a_first != c_first
                        or a_start != c_start
                        or not rows_ok
                    ):
                        prefix_ok = False
                        break
                    used_rows = a_first + a_rows
                if prefix_ok and 0 < used_rows <= cached_ids.shape[0] and num_tokens >= used_rows:
                    used_ids = cached_ids[:used_rows]
            if used_ids is not None:
                def _pad_plane(plane: np.ndarray, total_rows: int) -> np.ndarray:
                    if plane.shape[0] >= total_rows:
                        return plane
                    out = np.full((total_rows, plane.shape[1]), -1, dtype=plane.dtype)
                    out[: plane.shape[0]] = plane
                    return out

                if used_ids.shape[1] == 2:
                    early_0 = _pad_plane(used_ids[:, 0], num_tokens)
                    early_1 = used_ids[:, 1]
                    if active_layers == (0,):
                        return (early_0, lambda: _pad_plane(early_1, num_tokens))
                    return (early_0, _pad_plane(early_1, num_tokens))
                if used_ids.shape[0] < num_tokens:
                    padded_planes = np.full(
                        (used_ids.shape[1], num_tokens, used_ids.shape[2]),
                        -1,
                        dtype=used_ids.dtype,
                    )
                    padded_planes[:, : used_ids.shape[0], :] = used_ids.transpose(
                        1, 0, 2
                    )
                    used_ids = padded_planes.transpose(1, 0, 2)
                return used_ids
        requests = []
        for i, req_id in enumerate(input_batch.req_ids):
            first, rows = int(starts[i]), int(input_batch.num_scheduled_tokens[i])
            tokens = self._prefill_tokens.get(req_id)
            positions = np.empty(0, dtype=np.int64)
            if tokens is not None and input_batch.is_prefilling_np[i]:
                start = int(input_batch.num_computed_prefill_tokens_np[i])
                positions = np.arange(
                    start, min(start + rows, len(tokens)), dtype=np.int64
                )
            requests.append((first, rows, tokens, positions))
        requests = placed_by_host(requests, drafts)
        if not any(len(positions) for *_, positions in requests):
            return None
        if active_layers == (1,) and self._host_engram_hash.layers == 2:
            early_1 = self._host_engram_hash.step_ids(
                num_tokens,
                requests,
                columns=columns,
                layer=1,
            )
            return (None, early_1)
        if (num_tokens > 1024 or active_layers == (0,)) and self._host_engram_hash.layers == 2:
            early_0 = self._host_engram_hash.step_ids(
                num_tokens,
                requests,
                columns=columns,
                layer=0,
            )

            def _stage_layer1():
                return self._host_engram_hash.step_ids(
                    num_tokens,
                    requests,
                    columns=columns,
                    layer=1,
                )

            return (early_0, _stage_layer1)
        return self._host_engram_hash.step_ids(
            num_tokens,
            requests,
            columns=columns,
        )

    def _make_engram_prefetch(self, model, input_batch: InputBatch):
        """Return a closure that warms the Engram user-space row cache for the
        next prefill chunk while the current chunk finishes executing on GPU."""
        if not input_batch.has_prefill or self._host_engram_hash is None:
            return None
        max_tokens = model.engram_layout.caps[0].max_tokens
        sched_cfg = getattr(
            getattr(self, "vllm_config", None), "scheduler_config", None
        )
        base_threshold = (
            int(getattr(sched_cfg, "long_prefill_token_threshold", 0) or 0)
            if sched_cfg is not None
            else 0
        )
        align_chunks = bool(
            getattr(sched_cfg, "align_prefill_chunks", False)
            if sched_cfg is not None
            else False
        )
        next_requests = []
        next_key_reqs = []
        total_next_rows = 0
        drafts = input_batch.num_draft_tokens_per_req
        for i, req_id in enumerate(input_batch.req_ids):
            if not input_batch.is_prefilling_np[i]:
                continue
            if drafts is not None and int(drafts[i]) != 0:
                continue
            tokens = self._prefill_tokens.get(req_id)
            if tokens is None:
                continue
            rows = int(input_batch.num_scheduled_tokens[i])
            next_start = int(input_batch.num_computed_prefill_tokens_np[i]) + rows
            if next_start >= len(tokens):
                continue
            budget = max_tokens - total_next_rows
            if budget <= 0:
                break
            if base_threshold > 0:
                if align_chunks:
                    chunk_cap = base_threshold - (next_start % base_threshold)
                else:
                    chunk_cap = max(rows, base_threshold)
            else:
                chunk_cap = rows
            if (long := self._long_chunk_rows(next_start, len(tokens) - next_start)) is not None:
                chunk_cap = long
            next_rows = min(chunk_cap, len(tokens) - next_start, budget)
            next_positions = np.arange(
                next_start, next_start + next_rows, dtype=np.int64
            )
            next_requests.append((total_next_rows, next_rows, tokens, next_positions))
            next_key_reqs.append(
                (req_id, total_next_rows, next_rows, next_start, next_start + next_rows)
            )
            total_next_rows += next_rows
        if not next_requests or total_next_rows <= 0:
            return None
        columns = self._engram_host_columns(model)
        engram_layers = tuple(
            layer.engram
            for layer in model.layers[model.start_layer : model.end_layer]
            if getattr(layer, "engram", None) is not None
            and getattr(layer.engram.embed_tokens, "disk_rows", None) is not None
        )
        if not engram_layers:
            return None
        host_hash = self._host_engram_hash
        next_key = (columns, total_next_rows, tuple(next_key_reqs))
        existing_prefetch = getattr(self, "_prefetched_engram_ids", None)
        if existing_prefetch is not None and existing_prefetch[0] == next_key:
            return None

        def _prefetch() -> None:
            next_ids = host_hash.step_ids(
                total_next_rows, next_requests, columns=columns
            )
            self._prefetched_engram_ids = (next_key, next_ids)
            for engram in engram_layers:
                engram.embed_tokens.disk_rows.prefetch(
                    next_ids[:, engram.layer_hash_index]
                )

        return _prefetch

    _STEERED_SECONDARY_TOKENS = frozenset(
        (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384)
    )

    def _has_local_steering(self) -> bool:
        return bool(
            self.steering is not None
            and getattr(self, "_steering_has_local_layers", True)
        )

    def _has_local_lite_moe(self) -> bool:
        return bool(
            getattr(self, "lite_moe", None) is not None
            and getattr(self, "_lite_moe_has_local_layers", True)
        )

    def _has_local_lora(self) -> bool:
        return bool(
            getattr(self, "lora_runtime", None) is not None
            and getattr(self, "_lora_has_local_layers", True)
        )

    def _decode_cudagraph_case(self, case_id: int) -> tuple[bool, bool]:
        """Decode ``case_id`` into ``(steer_or_lite_on, lora_on)`` so pure stock (0),
        steered/lite-only, and LoRA/ultra-only batches each run without launching
        unrelated secondary kernels."""
        has_st = self._has_local_steering() or self._has_local_lite_moe()
        has_lora = self._has_local_lora()
        if has_st and has_lora:
            return bool(case_id & 1), bool(case_id & 2)
        if has_st:
            return bool(case_id > 0), False
        if has_lora:
            return False, bool(case_id > 0)
        return False, False

    @property
    def cudagraph_capture_cases(self) -> list[int]:
        """Capture pure-stock (0) and isolated secondary CUDA graphs for local
        GLP/lite and/or TileLang LoRA combinations on this rank. With expert slots a LoRA
        batch runs the graphs that hold both kinds (3), on one Spark every secondary batch:
        the kernels of the other kind find no marked row and change nothing."""
        has_st = self._has_local_steering() or self._has_local_lite_moe()
        has_lora = self._has_local_lora()
        if has_st and has_lora:
            if getattr(self, "_one_secondary_graph", False):
                return [0, 3]
            if getattr(self, "_lora_graphs_hold_both", False):
                return [0, 1, 3]
            return [0, 1, 2, 3]
        if has_st or has_lora:
            return [0, 1]
        return [0]

    def filter_secondary_cudagraph_sizes(
        self, sizes: list[int], case_id: int
    ) -> list[int]:
        """Keep all exact sizes for unsteered stock graphs (case 0) and a
        compact geometric ladder covering ``1..max(sizes)`` for secondary graphs."""
        if case_id <= 0 or len(sizes) <= 2:
            return sizes
        allowed = self._STEERED_SECONDARY_TOKENS
        first, last = sizes[0], sizes[-1]
        return [s for s in sizes if s in allowed or s == first or s == last]

    def cudagraph_capture_hook(
        self, case_id: int, num_reqs: int, num_tokens: int
    ) -> None:
        del num_reqs, num_tokens
        st_on, lora_on = self._decode_cudagraph_case(case_id)
        if self.steering is not None:
            self.steering.capture_enabled = st_on
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.capture_enabled = st_on
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            lora_rt.capture_enabled = lora_on

    def reset_cudagraph_capture_hook(self) -> None:
        if self.steering is not None:
            self.steering.capture_enabled = None
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.capture_enabled = None
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            lora_rt.capture_enabled = None

    def cudagraph_dispatch_case(self, batch_req_state: Any) -> int:
        if batch_req_state is None:
            return 0
        has_steer = self._has_local_steering()
        has_lite = self._has_local_lite_moe()
        has_st = has_steer or has_lite
        has_lora = self._has_local_lora()
        if not has_st and not has_lora:
            return 0
        req_ids = getattr(batch_req_state, "req_ids", ())
        st_active = False
        if has_steer:
            steered_ids = getattr(self, "_steered_req_ids", None)
            if steered_ids and not steered_ids.isdisjoint(req_ids):
                st_active = True
        if not st_active and has_lite:
            lite_ids = getattr(self, "_lite_req_ids", None)
            if lite_ids and not lite_ids.isdisjoint(req_ids):
                st_active = True
        lora_active = False
        if has_lora:
            lora_ids = getattr(self, "_lora_req_ids", None)
            if lora_ids and not lora_ids.isdisjoint(req_ids):
                lora_active = True
        if has_st and has_lora:
            if getattr(self, "_one_secondary_graph", False):
                return 3 if st_active or lora_active else 0
            if getattr(self, "_lora_graphs_hold_both", False) and lora_active:
                return 3
            return int(st_active) | (int(lora_active) << 1)
        if has_st:
            return int(st_active)
        return int(lora_active)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.ced_state is not None:
            # FULL descriptors may pad a short request far beyond128 rows.
            # Capture their noncompact branch, regardless of dummy split;
            # long real queries are forced off FULL graphs by the runner.
            self.ced_state.plan = None
            self.ced_state.encoder_only = False
            for m in getattr(self, "ced_models", ()):
                m._ced_encoder_only = False
            self.ced_state.replay_start.zero_()
            self._ced_batch = None
            model_inputs["ced_indices"] = None
        if self.steering is not None:
            # Captured unmarked; a replay reads the step's marks in place.
            self.steering.rows.zero_()
            cap = self.steering.capture_enabled
            self.steering.step_active = True if cap is None else bool(cap)
            self._steering_rows_dirty_len = 0
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.rows.zero_()
            tcap = self.lite_moe.capture_enabled
            self.lite_moe.step_active = True if tcap is None else bool(tcap)
            self._lite_rows_dirty_len = 0
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            # Captured unmarked; a replay reads the step's marks in place.
            lora_rt.rows.zero_()
            lcap = lora_rt.capture_enabled
            lora_rt.step_active = True if lcap is None else bool(lcap)
            self._lora_rows_dirty_len = 0
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        self._prefetched_engram_ids = None
        self._mm_admit_in_step = False
        self._mm_admit_drain_before_stage = False
        for model in self.disk_engram_models:
            model.prepare_dummy_engram(num_tokens)
        return model_inputs
