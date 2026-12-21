# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4.1 (semi-autoregressive speculative decoding).

See: qwen3_dspark.py for base architecture. This one is specialized to the
DSV4.1 DSpark, which reuses the target model's architecture similarly to MTP.
Its weights ship in the target checkpoint under the ``mtp.{0,1,2}.*`` prefix.

To implement non-causal attention, we leverage the sparse attention implementation to
include the future query tokens in the top-k indices for each query token.
"""

import copy
import json
from collections.abc import Iterable
from pathlib import Path

import regex as re
import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    in_single_pp_stage,
    tensor_model_parallel_all_gather,
)
from vllm.utils.torch_utils import aux_stream
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import (
    LogitsProcessor,
    _is_packed_head,
    _is_plain_bf16_head,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from spark_ds41.model.dspark_markov import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from spark_ds41.direct_io.weight_transfer import copy_weight
from spark_ds41.model.engram import _PaddedColumnParallelLinear
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.cudagraph_utils import (
    CudaGraphManager,
    dense_varlen_decode_shapes,
)

from spark_ds41.model import kernels, l2_prefetch
from spark_ds41.tilelang import columns, dspark_context, prepare
from spark_ds41.model.model import (
    DeepseekV4DecoderLayer,
    _linear_scale_param_name,
    build_l2_prefetch_plans,
)

logger = init_logger(__name__)


def _vocab_parallel_greedy() -> bool:
    """Use the fused vocabulary-shard path at every TP size.

    One rank owns the full vocabulary and its pair gather is a view. It still
    needs fused Markov selection/embedding and the final confidence layout.
    """
    return True


def _load_dspark_router_biases(
    model_path: str | Path | None,
    num_layers: int,
    num_experts: int,
) -> list[torch.Tensor]:
    """Pre-read ``mtp.{i}.ffn.gate.bias`` from safetensors before online MoE packing."""
    biases: dict[int, torch.Tensor] = {}
    model_dir = Path(model_path) if model_path else None
    if model_dir is not None and model_dir.is_dir():
        index_path = model_dir / "model.safetensors.index.json"
        candidates: list[tuple[int, str]] = []
        for idx in range(num_layers):
            for key in (
                f"mtp.{idx}.ffn.gate.bias",
                f"language_model.mtp.{idx}.ffn.gate.bias",
                f"mtp.{idx}.ffn.gate.e_score_correction_bias",
                f"language_model.mtp.{idx}.ffn.gate.e_score_correction_bias",
            ):
                candidates.append((idx, key))

        shard_to_reqs: dict[Path, list[tuple[int, str]]] = {}
        if index_path.is_file():
            try:
                weight_map: dict[str, str] = json.loads(index_path.read_text()).get(
                    "weight_map", {}
                )
                for idx, key in candidates:
                    if idx in biases:
                        continue
                    rel = weight_map.get(key)
                    if rel:
                        shard_to_reqs.setdefault(model_dir / rel, []).append(
                            (idx, key)
                        )
            except Exception as exc:
                logger.warning(
                    "Failed reading %s for DSpark router biases: %s", index_path, exc
                )
        else:
            single = model_dir / "model.safetensors"
            if single.is_file():
                shard_to_reqs[single] = candidates

        if shard_to_reqs:
            from safetensors import safe_open

            for shard_path, reqs in shard_to_reqs.items():
                if not shard_path.is_file():
                    continue
                try:
                    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                        available = set(f.keys())
                        for idx, key in reqs:
                            if idx not in biases and key in available:
                                t = f.get_tensor(key)
                                if t.numel() == num_experts:
                                    biases[idx] = (
                                        t.detach().to(torch.float32).cpu().clone()
                                    )
                except Exception as exc:
                    logger.warning(
                        "Failed reading DSpark router biases from %s: %s",
                        shard_path,
                        exc,
                    )
    return [
        biases.get(idx, torch.zeros(num_experts, dtype=torch.float32))
        for idx in range(num_layers)
    ]


# MoE expert scale suffix differs by expert dtype (mirrors deepseek_v4 loaders):
# fp4 experts register ``.weight_scale``; block-fp8 experts ``.weight_scale_inv``.
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


def _context_kv_projection(attn: nn.Module):
    """The KV rows of ``attn``'s fused Q-A/KV weight as one projection."""
    from spark_ds41.tilelang.linear import TileLangBlock32Rows

    projection = TileLangBlock32Rows(attn.fused_wqa_wkv, attn.q_lora_rank)
    projection.tilelang_mxfp8_input = True
    return projection


def _grouped_context_kv_projection(projections: list):
    """Combine homogeneous CUDA context-KV projections into one stacked GEMM."""
    from spark_ds41.tilelang.linear import TileLangBlock32Rows, TileLangGroupedBlock32Rows

    if len(projections) < 2 or not all(
        type(p) is TileLangBlock32Rows and p.weight.is_cuda for p in projections
    ):
        return None
    shapes = {p.weight.shape for p in projections}
    if len(shapes) != 1:
        return None
    return TileLangGroupedBlock32Rows(projections)


def _context_capture_sizes(vllm_config: VllmConfig, limit: int) -> list[int]:
    """The context graphs' row counts: the target's decode graph sizes up to ``limit``.

    A context graph runs at the target step's live row count. The target captures
    its FULL decode graphs at the capture ladder and at every exact low-concurrency
    and full-depth speculative total (``dense_varlen_decode_shapes`` at one
    request's verification width), so these sizes pad the context no further than
    the target pads itself: a full-depth step keeps its 6, 24 or 48 rows through
    main_proj, its gather and the draft layers' KV front instead of 8, 32 or 64.
    The count is the target's own decode graph count below ``limit``, which is
    always captured: the largest decode step.
    """
    if limit <= 0:
        return []
    decode_query_len = 1 + vllm_config.num_verification_tokens
    sizes = {limit}
    sizes.update(
        num_tokens
        for _, num_tokens in dense_varlen_decode_shapes(
            vllm_config.scheduler_config.max_num_seqs,
            decode_query_len,
            limit,
            vllm_config.uniform_decode_query_len,
        )
    )
    sizes.update(
        size
        for size in vllm_config.compilation_config.cudagraph_capture_sizes or ()
        if size <= limit
    )
    return sorted(sizes)


_DSPARK_CONTEXT_EVENTS: dict[
    torch.device, tuple[torch.cuda.Event, torch.cuda.Event]
] = {}


def _dspark_context_events(
    device: torch.device,
) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and device.index is None
        else device
    )
    pair = _DSPARK_CONTEXT_EVENTS.get(dev)
    if pair is None:
        with torch.cuda.device(dev):
            pair = (torch.cuda.Event(), torch.cuda.Event())
        _DSPARK_CONTEXT_EVENTS[dev] = pair
    return pair


class DSparkContextCudaGraphs:
    """Draft-workspace-lane owner for auxiliary projection and KV prep.

    Only bounded decode capacities are captured. Live source tensors are copied,
    never retained by a graph; rejected rows keep their caller-provided PAD slots.
    Larger prefills continue through the eager hooks with their actual row count.

    When the model exposes ``project_aux_hidden_states_local`` and
    ``finish_combine_hidden_states``, capture splits into two CUDA graphs:
    - ``local_manager``: pure-local ``main_proj`` shard GEMM (plus ``main_norm``
      at TP == 1) with ZERO collectives, safe to overlap on ``aux_stream``
      behind target ``lm_head`` / rejection sampling in the draft workspace lane.
    - ``manager``: the tail (``main_proj`` all-gather + ``main_norm`` at TP > 1,
      and ``precompute_and_store_context_kv``), replayed on the main stream so
      every RoCE collective stays strictly ordered on the main stream.
    """

    def __init__(
        self,
        model: nn.Module,
        vllm_config: VllmConfig,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        slot_mappings: torch.Tensor,
        layer_group_idx: list[int] | None,
        max_decode_tokens: int,
    ) -> None:
        self.model = model
        self.hidden_states = hidden_states
        self.positions = positions
        self.slot_mappings = slot_mappings
        self.layer_group_idx = layer_group_idx
        self.width = model.config.hidden_size
        self.num_aux = len(model.config.dspark_target_layer_ids)
        limit = min(
            max_decode_tokens,
            hidden_states.shape[0],
            vllm_config.compilation_config.max_cudagraph_capture_size,
        )
        capacities = _context_capture_sizes(vllm_config, limit)
        self.aux = torch.zeros(
            (limit, self.width * self.num_aux),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        config = copy.copy(vllm_config)
        config.compilation_config = copy.copy(vllm_config.compilation_config)
        config.compilation_config.cudagraph_capture_sizes = capacities
        config.compilation_config.max_cudagraph_capture_size = limit
        config.compilation_config.prefill_cudagraph_capture_token_sizes = capacities
        config.compilation_config.decode_cudagraph_capture_request_sizes = []
        self.manager = CudaGraphManager(
            config,
            hidden_states.device,
            CUDAGraphMode.FULL,
            decode_query_lens={1: config.scheduler_config.max_num_seqs},
        )
        inner = getattr(model, "model", model)
        main_proj = getattr(inner, "main_proj", None)
        self._split_tp_main_proj = (
            isinstance(main_proj, _PaddedColumnParallelLinear)
            and bool(getattr(main_proj, "gather_output", False))
            and int(getattr(main_proj, "tp_size", 1)) > 1
        )
        self._supports_split_overlap = (
            hidden_states.is_cuda
            and callable(getattr(model, "project_aux_hidden_states_local", None))
            and callable(getattr(model, "finish_combine_hidden_states", None))
        )
        self.local_proj: torch.Tensor | None = None
        self.local_manager: CudaGraphManager | None = None
        self._pending_local: tuple[object, int, torch.cuda.Event] | None = None
        if self._supports_split_overlap:
            if self._split_tp_main_proj:
                self.local_proj = torch.zeros(
                    (limit, main_proj.output_size_per_partition),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            self.local_manager = CudaGraphManager(
                config,
                hidden_states.device,
                CUDAGraphMode.FULL,
                decode_query_lens={1: config.scheduler_config.max_num_seqs},
            )

    def _slots_for(self, capacity: int):
        return (
            self.slot_mappings[0, :capacity]
            if self.layer_group_idx is None
            else [self.slot_mappings[i, :capacity] for i in self.layer_group_idx]
        )

    def _forward(self, capacity: int) -> None:
        # The norm writes the combined rows into the context buffer itself: no
        # copy between it and the context KV projections.
        self.model.combine_hidden_states(
            self.aux[:capacity], out=self.hidden_states[:capacity]
        )
        self.model.precompute_and_store_context_kv(
            self.hidden_states[:capacity],
            self.positions[:capacity],
            self._slots_for(capacity),
        )

    def _forward_local(self, capacity: int) -> None:
        if self._split_tp_main_proj:
            assert self.local_proj is not None
            self.model.project_aux_hidden_states_local(
                self.aux[:capacity], out=self.local_proj[:capacity]
            )
        else:
            self.model.project_aux_hidden_states_local(
                self.aux[:capacity], out=self.hidden_states[:capacity]
            )

    def _forward_tail(self, capacity: int) -> None:
        if self._split_tp_main_proj:
            assert self.local_proj is not None
            self.model.finish_combine_hidden_states(
                self.local_proj[:capacity], out=self.hidden_states[:capacity]
            )
        self.model.precompute_and_store_context_kv(
            self.hidden_states[:capacity],
            self.positions[:capacity],
            self._slots_for(capacity),
        )

    def capture(self) -> None:
        self.positions.zero_()
        self.slot_mappings.fill_(PAD_SLOT_ID)
        # Reserve all native scratch and resolve every planned capacity BEFORE
        # the first graph. Never unlock a serving workspace to make capture fit.
        if self.local_manager is not None:
            for capacity in reversed(
                self.manager.compilation_config.cudagraph_capture_sizes
            ):
                self._forward_local(capacity)
                self._forward_tail(capacity)
            self.model._context_main_cast = None
            if torch.cuda.is_available():
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

            def create_local_fn(desc, warmup):
                return lambda mode: self._forward_local(desc.num_tokens)

            def create_tail_fn(desc, warmup):
                return lambda mode: self._forward_tail(desc.num_tokens)

            self.local_manager.capture(
                create_local_fn,
                progress_bar_desc="Capturing DSpark context local CUDA graphs",
            )
            self.manager.capture(
                create_tail_fn,
                progress_bar_desc="Capturing DSpark context CUDA graphs",
            )
            return

        for capacity in reversed(
            self.manager.compilation_config.cudagraph_capture_sizes
        ):
            self._forward(capacity)
        self.model._context_main_cast = None
        if torch.cuda.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

        def create_forward_fn(desc, warmup):
            return lambda mode: self._forward(desc.num_tokens)

        self.manager.capture(
            create_forward_fn, progress_bar_desc="Capturing DSpark context CUDA graphs"
        )

    def can_run(self, num_tokens: int) -> bool:
        desc = self.manager.dispatch(1, num_tokens, None, 0)
        if desc not in self.manager.graphs:
            return False
        if self.local_manager is not None and desc not in self.local_manager.graphs:
            return False
        return True

    def _validate_aux(
        self, aux_hidden_states: list[torch.Tensor], num_tokens: int
    ) -> None:
        if len(aux_hidden_states) != self.num_aux or any(
            x.ndim != 2 or x.shape[0] < num_tokens or x.shape[1] != self.width
            for x in aux_hidden_states
        ):
            raise ValueError("DSpark context auxiliary states have invalid dimensions")

    def start_local_projection(
        self,
        aux_hidden_states: list[torch.Tensor],
        num_tokens: int,
    ) -> bool:
        """Launch pure-local ``main_proj`` (and ``main_norm`` at TP == 1) on
        ``aux_stream`` behind target ``lm_head`` / rejection sampling.

        Executes zero collectives and runs inside the draft workspace lane,
        preserving strict RoCE proxy ordering on the main stream.
        """
        if self.local_manager is None or num_tokens <= 0:
            return False
        stream = aux_stream()
        if stream is None:
            return False
        desc = self.manager.dispatch(1, num_tokens, None, 0)
        if desc not in self.manager.graphs or desc not in self.local_manager.graphs:
            return False
        if len(aux_hidden_states) != self.num_aux or any(
            x.ndim != 2 or x.shape[0] < num_tokens or x.shape[1] != self.width
            for x in aux_hidden_states
        ):
            return False
        self.finish_local_projection()
        device = self.hidden_states.device
        main_stream = torch.cuda.current_stream(device)
        fork_ev, done_ev = _dspark_context_events(device)
        fork_ev.record(main_stream)
        for src in aux_hidden_states:
            src.record_stream(stream)
        stream.wait_event(fork_ev)
        with torch.cuda.stream(stream):
            dspark_context.context_inputs(
                self.aux,
                aux_hidden_states,
                self.positions,
                self.slot_mappings,
                num_tokens,
                desc.num_tokens,
            )
            self.local_manager.run_fullgraph(desc)
            done_ev.record(stream)
        self._pending_local = (desc, num_tokens, done_ev)
        return True

    def finish_local_projection(self) -> None:
        """Join any in-flight async local projection onto the current stream."""
        pending = getattr(self, "_pending_local", None)
        if pending is None:
            return
        self._pending_local = None
        _, _, done_ev = pending
        torch.cuda.current_stream(self.hidden_states.device).wait_event(done_ev)

    def run(
        self,
        aux_hidden_states: list[torch.Tensor],
        num_tokens: int,
        *,
        context_kv_is_restored: bool = False,
    ) -> None:
        if context_kv_is_restored:
            self.finish_local_projection()
            return
        desc = self.manager.dispatch(1, num_tokens, None, 0)
        if desc not in self.manager.graphs or (
            self.local_manager is not None and desc not in self.local_manager.graphs
        ):
            self.finish_local_projection()
            raise ValueError("DSpark context rows exceed captured decode capacities")
        self._validate_aux(aux_hidden_states, num_tokens)
        pending = getattr(self, "_pending_local", None)
        if pending is not None and pending[0] == desc and pending[1] == num_tokens:
            self.finish_local_projection()
            self.manager.run_fullgraph(desc)
            return
        self.finish_local_projection()
        # The sources side by side in aux. Context input preparation initializes
        # rejected rows, but not rows beyond the target batch: the same launch
        # scrubs that tail on EVERY replay, including transitions from a larger
        # batch to a smaller one.
        dspark_context.context_inputs(
            self.aux,
            aux_hidden_states,
            self.positions,
            self.slot_mappings,
            num_tokens,
            desc.num_tokens,
        )
        if self.local_manager is not None:
            self.local_manager.run_fullgraph(desc)
        self.manager.run_fullgraph(desc)

    def close(self) -> None:
        """Destroy context graphs before their prepared executions are released."""
        self.finish_local_projection()
        if getattr(self, "local_manager", None) is not None:
            self.local_manager.reset_graphs()
            self.local_manager.graphs.clear()
            self.local_manager.graph_capture_resources.clear()
        self.manager.reset_graphs()
        self.manager.graphs.clear()
        self.manager.graph_capture_resources.clear()


class DSparkDeepseekV4Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        # The context graphs' input launch (DSparkContextCudaGraphs.run).
        context_key = dspark_context.context_inputs_key(
            self.hidden_size, vllm_config.model_config.dtype
        )
        # combine_aux_hidden_states_into: the eager context step's join.
        join_widths = (self.hidden_size,) * len(self.target_layer_ids)
        join_key = columns.split_columns_key(
            join_widths,
            vllm_config.model_config.dtype,
            join=True,
        )
        calls = [
            prepare.call(dspark_context.context_inputs_kernel, *context_key),
            prepare.call(columns.split_columns_kernel, *join_key),
        ]
        if (
            vllm_config.model_config.dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
        ):
            join_cast_key = columns.join_columns_and_cast_mxfp8_key(join_widths)
            calls.append(
                prepare.call(
                    columns.join_columns_and_cast_mxfp8_kernel, *join_cast_key
                )
            )
        prepare.declare(lambda: calls)
        self._context_kv_projections: list = []
        self._grouped_context_kv_projection = None
        self._mask_token_id: int | None = None
        self._cached_mask_embed: torch.Tensor | None = None

        self.num_dspark_layers = (
            getattr(config, "n_mtp_layers", None)
            or getattr(config, "num_nextn_predict_layers", None)
            or 3
        )

        from spark_ds41.model.quant_config import DeepseekV41FP8Config
        for _cfg in (vllm_config, get_current_vllm_config()):
            _qc = getattr(_cfg, "quant_config", None)
            if _qc is not None and not isinstance(_qc, DeepseekV41FP8Config) and _qc.get_name() in ("deepseek_v4_fp8", "deepseek_v41_fp8"):
                _raw_qc = getattr(getattr(_cfg.model_config, "hf_config", None), "quantization_config", None) or {}
                _cfg.quant_config = DeepseekV41FP8Config.from_config(_raw_qc)

        # Bound from the loaded target, as in K3DSparkModel. When the target's
        # embed_tokens lives on an earlier PP stage, own and load it here.
        # Under PP > 1 the speculator loads inside `single_pp_stage()`, which
        # temporarily swaps `get_pp_group()` to a 1-rank group; `in_single_pp_stage()`
        # identifies that PP > 1 draft load on the last stage.
        if in_single_pp_stage() or (
            get_pp_group().world_size > 1 and not get_pp_group().is_first_rank
        ):
            self.embed_tokens: nn.Module | None = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "embed_tokens"),
                disable_tp=get_tensor_model_parallel_world_size() >= 4,
            )
        else:
            self.embed_tokens = None

        # Column-shard the projection of the target's auxiliary hidden states when
        # TP > 1 and gather the output: same arithmetic.
        main_proj_tp = get_tensor_model_parallel_world_size() > 1
        main_proj_cls = (
            _PaddedColumnParallelLinear if main_proj_tp else ReplicatedLinear
        )
        self.main_proj = main_proj_cls(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
            **({"gather_output": True} if main_proj_tp else {}),
        )
        self.main_norm = kernels.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        if hasattr(self.main_norm, "with_cast"):
            self.main_norm.with_cast = True

        current_vllm_config = get_current_vllm_config()
        l2_prefetch.configure_from_vllm_config(vllm_config)
        self._l2pf_ready = False
        self.layers = nn.ModuleList(
            [
                DeepseekV4DecoderLayer(
                    current_vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{self.num_hidden_layers + i}"),
                )
                for i in range(self.num_dspark_layers)
            ]
        )
        # The drafter's layers attend to their window only (compress ratio 0): no
        # indexed attention reads a top-k buffer, so none is allocated for them.
        if any(layer.attn.compress_ratio for layer in self.layers):
            raise ValueError(
                "DSpark draft layers must be window-only (compress ratio 0)"
            )
        # A draft forward routes one query block per request, as DSparkSpeculator
        # lays it out: the speculative tokens, plus the anchor unless the drafter
        # predicts from it.
        query_rows = vllm_config.speculative_config.num_speculative_tokens + (
            0 if getattr(config, "sample_from_anchor", True) else 1
        )
        draft_max_rows = vllm_config.scheduler_config.max_num_seqs * query_rows
        for i, layer in enumerate(self.layers):
            router = getattr(layer.ffn.experts, "router", None)
            if hasattr(router, "max_rows"):
                router.max_rows = draft_max_rows
            routed = getattr(layer.ffn.experts, "routed_experts", None)
            if routed is not None:
                routed._router_max_rows = draft_max_rows

        from spark_ds41.cluster_features import get_expert_offload_config

        eo = get_expert_offload_config(vllm_config)
        if eo.offload_dspark:
            from spark_ds41.expert_slots import GlobalExpertSlotPool

            pool = GlobalExpertSlotPool.get_active_pool()
            if pool is not None and pool.cache_dir is not None:
                dspark_slots = eo.dspark_slots
                model_path_str = str(
                    getattr(vllm_config.model_config, "model", "") or ""
                )
                dspark_biases = _load_dspark_router_biases(
                    model_path_str,
                    len(self.layers),
                    int(getattr(config, "dspark_n_routed_experts", 128)),
                )
                for i, layer in enumerate(self.layers):
                    routed = getattr(layer.ffn.experts, "routed_experts", None)
                    if routed is None:
                        continue
                    routed.slot_cache_config = {
                        "global_pool": pool,
                        "pack_path": str(pool.cache_dir / f"dspark_layer_{i:03d}.bin"),
                        "disk_cache": pool.disk_cache,
                        "checkpoint_key": (
                            f"{pool.model_tag}:{pool.revision}:"
                            f"tp{pool.tp_size}:r{pool.tp_rank}:dspark{i}"
                        ),
                        "router_bias": dspark_biases[i],
                        "gate_module": getattr(layer.ffn, "gate", None),
                        "initial_slot_count": min(
                            dspark_slots, int(getattr(routed, "num_experts", 128))
                        ),
                        "nowait_decode": True,
                        "background_write": True,
                    }
                logger.info(
                    "Configured DSpark %d routed MoE layers to share GlobalExpertSlotPool "
                    "(nowait_decode=True, dir=%s)",
                    len(self.layers),
                    pool.cache_dir,
                )

        # Heads: final norm, and the Markov + confidence heads.
        # Loaded from the "final" MTP layer weights (mtp.*) in the target
        # checkpoint. v4.1 has no learned hc_head: the hc copies are
        # collapsed with a pre-mix derived from the last layer's hc_ffn
        # projection at the end of forward().
        self.norm = kernels.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        draft_vocab_size = (
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        from spark_ds41.worker.packed_bf16 import (
            packed_bf16_supported,
        )

        markov_quantization = (
            "packed_bf16"
            if current_vllm_config.kernel_config.linear_backend == "tilelang"
            and packed_bf16_supported(
                config.dspark_markov_rank, torch.get_default_dtype()
            )
            else None
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            # Pack the native BF16 transition head losslessly into 12 bits
            # per weight (75% of BF16 bytes) on the supported TileLang path.
            lm_head_quantization=markov_quantization,
            vocab_parallel=_vocab_parallel_greedy(),
        )
        # Each sequential Markov step projects one row per request.
        self.markov_head.markov_w2.tilelang_max_rows = (
            vllm_config.scheduler_config.max_num_seqs
        )
        self.markov_head.markov_w2.tilelang_markov_head = True
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", True):
            self.confidence_head = kernels.dspark_confidence_head(
                config.hidden_size,
                config.dspark_markov_rank,
                prefix=maybe_prefix(prefix, "confidence_head"),
            )
            spec_tokens = getattr(
                getattr(vllm_config, "speculative_config", None),
                "num_speculative_tokens",
                None,
            )
            if spec_tokens:
                self.confidence_head.num_speculative_tokens = int(spec_tokens)

    def declare_kernels(self) -> None:
        """Declare the context KV projections' TileLang kernels (built after loading).

        The draft layers' modules declare their own kernels, WO included, and the
        Markov head's are declared by the logits processor it is registered with.
        """
        from spark_ds41.tilelang.linear import _warm_casts

        grouped = getattr(self, "_grouped_context_kv_projection", None)
        if grouped is not None:
            grouped.declare_kernels()
        else:
            for projection in self._context_kv_projections:
                projection.declare_kernels()
        if self._context_kv_projections:
            if hasattr(self.main_norm, "with_cast"):
                self.main_norm.with_cast = True
            prepare.declare(warm=lambda: _warm_casts(self.hidden_size))
        elif hasattr(self.main_norm, "with_cast"):
            self.main_norm.with_cast = False

    def set_mask_token_id(self, token_id: int | None) -> None:
        self._mask_token_id = None if token_id is None else int(token_id)
        self._cached_mask_embed = None

    def cache_mask_embed(self, token_id: int | None = None) -> None:
        """Precompute and cache the ``[1, hidden_size]`` embedding for DSpark's
        repeated parallel-drafting mask token once post-load."""
        if token_id is not None:
            self._mask_token_id = int(token_id)
        if self._mask_token_id is None or self.embed_tokens is None:
            self._cached_mask_embed = None
            return
        weight = getattr(self.embed_tokens, "weight", None)
        if weight is None or weight.device.type == "meta":
            return
        with torch.inference_mode():
            mask_id = torch.tensor(
                [self._mask_token_id], dtype=torch.int32, device=weight.device
            )
            self._cached_mask_embed = (
                self.embed_tokens(mask_id).detach().clone().contiguous()
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def embed_query_block(
        self, input_ids: torch.Tensor, num_query_per_req: int
    ) -> torch.Tensor:
        """Embed a ``[num_reqs * num_query_per_req]`` DSpark/DFlash query block
        where offset 0 is each request's anchor token and offsets ``1..Q-1`` are
        the constant ``parallel_drafting_token_id``.

        Embeds and all-reduces only the ``num_reqs`` anchor tokens (e.g. 10 KiB
        instead of 50 KiB at C1), then fills the repeated mask rows from the
        cached ``[1, hidden_size]`` embedding (bit-exact / 0-ULP).
        """
        if (
            self._cached_mask_embed is None
            and self._mask_token_id is not None
            and input_ids.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.cache_mask_embed()
        if (
            self._cached_mask_embed is None
            or num_query_per_req <= 1
            or input_ids.ndim != 1
            or input_ids.shape[0] == 0
            or input_ids.shape[0] % num_query_per_req != 0
        ):
            return self.embed_input_ids(input_ids)
        num_tokens = input_ids.shape[0]
        num_reqs = num_tokens // num_query_per_req
        anchor_ids = (
            input_ids[:1]
            if num_reqs == 1
            else input_ids.view(num_reqs, num_query_per_req)[:, 0].contiguous()
        )
        anchor_embeds = self.embed_input_ids(anchor_ids)
        hidden_size = anchor_embeds.shape[-1]
        out = torch.empty(
            (num_reqs, num_query_per_req, hidden_size),
            dtype=anchor_embeds.dtype,
            device=anchor_embeds.device,
        )
        out[:, 0, :].copy_(anchor_embeds)
        out[:, 1:, :].copy_(self._cached_mask_embed.unsqueeze(0))
        return out.view(num_tokens, hidden_size)

    def project_aux_hidden_states_local(
        self, aux_hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pure-local ``main_proj`` shard GEMM (zero collectives).

        At TP > 1 writes this rank's column block via ``local_product``; at
        TP == 1 runs ``main_proj`` + ``main_norm`` directly into ``out``.
        """
        if (
            isinstance(self.main_proj, _PaddedColumnParallelLinear)
            and self.main_proj.gather_output
            and self.main_proj.tp_size > 1
        ):
            return self.main_proj.local_product(aux_hidden_states, out=out)
        projected = self.main_proj(aux_hidden_states)
        self._context_main_cast = None
        return self.main_norm(projected, out=out)

    def finish_combine_hidden_states(
        self, local_projected: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Complete ``combine_hidden_states`` on the main stream after
        ``project_aux_hidden_states_local``: TP all-gather + ``main_norm``."""
        if (
            isinstance(self.main_proj, _PaddedColumnParallelLinear)
            and self.main_proj.gather_output
            and self.main_proj.tp_size > 1
        ):
            projected = tensor_model_parallel_all_gather(local_projected)
            if (
                self.main_proj.padded_output_size
                != self.main_proj.logical_output_size
            ):
                projected = (
                    projected[..., : self.main_proj.logical_output_size]
                    .contiguous()
                    .view(
                        *projected.shape[:-1],
                        self.main_proj.logical_output_size,
                    )
                )
            if _casts_context_main_x(self) and hasattr(
                self.main_norm, "forward_with_cast"
            ):
                cast = self.main_norm.forward_with_cast(projected, out=out)
                self._context_main_cast = cast
                return cast.rows
            self._context_main_cast = None
            return self.main_norm(projected, out=out)
        return out if out is not None else local_projected

    def combine_hidden_states(
        self, aux_hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states)).

        ``aux_hidden_states`` is [T, hidden_size * len(target_layer_ids)]. With
        ``out`` (contiguous, [T, hidden_size]), the norm writes main_x there; when
        the context KV projections read a producer's MXFP8 cast, ``main_norm``
        also emits ``main_x``'s MXFP8 cast in the same launch.
        """
        projected = self.main_proj(aux_hidden_states)
        if _casts_context_main_x(self) and hasattr(
            self.main_norm, "forward_with_cast"
        ):
            cast = self.main_norm.forward_with_cast(projected, out=out)
            self._context_main_cast = cast
            return cast.rows
        self._context_main_cast = None
        return self.main_norm(projected, out=out)

    def combine_aux_hidden_states_into(
        self, aux_hidden_states: list[torch.Tensor], out: torch.Tensor
    ) -> None:
        """``combine_hidden_states`` of the target aux hidden states' first
        ``out.shape[0]`` rows, written into ``out``: the states joined side by side
        in one TileLang launch and the norm writing ``out`` (torch's cat, and the
        speculator's copy into its context buffer, gone)."""
        rows = out.shape[0]
        joined = out.new_empty(rows, len(aux_hidden_states) * self.hidden_size)
        parts = [aux[:rows] for aux in aux_hidden_states]
        if (
            joined.dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
            and _casts_main_proj_input(self)
        ):
            joined_cast = columns.join_columns_and_cast_mxfp8(parts, joined)
            with kernels.mxfp8_inputs(joined_cast):
                self.combine_hidden_states(joined, out=out)
            return
        columns.join_columns(parts, joined)
        self.combine_hidden_states(joined, out=out)

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Insert the sliding-window context KV for every draft layer.

        Mirrors the reference DSparkAttention: each layer derives its context KV
        from the SAME projected target hidden ``main_x``, via that layer's own
        ``wkv`` + ``kv_norm`` + RoPE + quant, then writes it at the
        layer's context slots.

        ``context_slot_mappings`` is either common to all layers or a per-layer
        list (each entry is the mapping for that layer's kv-cache group).
        ``None`` (or a ``None`` entry) runs the projection to reserve workspace
        but writes nothing (profiling).
        """
        cached_cast = getattr(self, "_context_main_cast", None)
        self._context_main_cast = None
        if not self._context_kv_projections:
            return
        if (
            cached_cast is not None
            and cached_cast.rows.data_ptr() == main_x.data_ptr()
            and cached_cast.rows.shape == main_x.shape
        ):
            main_cast = cached_cast
        elif _casts_context_main_x(self):
            main_cast = kernels.cast_mxfp8(main_x)
        else:
            main_cast = None
        grouped = getattr(self, "_grouped_context_kv_projection", None)
        with kernels.mxfp8_inputs(main_cast):
            kv_raws = (
                grouped(main_x)
                if grouped is not None
                else [proj(main_x) for proj in self._context_kv_projections]
            )
        slot_list = [
            context_slot_mappings
            if context_slot_mappings is None
            or isinstance(context_slot_mappings, torch.Tensor)
            else context_slot_mappings[i]
            for i in range(len(self.layers))
        ]
        if (
            len(self.layers) == 3
            and len(kv_raws) == 3
            and all(
                getattr(layer.attn, "n_local_heads", 1) > 0 for layer in self.layers
            )
            and all(s is not None and s.dtype == slot_list[0].dtype for s in slot_list)
            and all(
                hasattr(layer.attn, "insert_raw_context_kv")
                and getattr(layer.attn, "_ready", False)
                for layer in self.layers
            )
        ):
            a0, a1, a2 = (layer.attn for layer in self.layers)
            c0, c1, c2 = (
                a0.swa_cache_layer.kv_cache,
                a1.swa_cache_layer.kv_cache,
                a2.swa_cache_layer.kv_cache,
            )
            if (
                kv_raws[0].stride() == kv_raws[1].stride() == kv_raws[2].stride()
                and kv_raws[0].shape == kv_raws[1].shape == kv_raws[2].shape
                and a0.kv_norm.variance_epsilon
                == a1.kv_norm.variance_epsilon
                == a2.kv_norm.variance_epsilon
                and a0.swa_cache_layer.block_size
                == a1.swa_cache_layer.block_size
                == a2.swa_cache_layer.block_size
                and a0.rotary_emb.cos_sin_cache
                is a1.rotary_emb.cos_sin_cache
                is a2.rotary_emb.cos_sin_cache
                and c0.shape == c1.shape == c2.shape
                and c0.stride() == c1.stride() == c2.stride()
                and slot_list[0].shape == slot_list[1].shape == slot_list[2].shape
                and all(s.is_contiguous() for s in slot_list)
            ):
                from spark_ds41.tilelang.front import context_kv_front_3layer

                context_kv_front_3layer(
                    kv_raws,
                    [a0.kv_norm.weight, a1.kv_norm.weight, a2.kv_norm.weight],
                    a0.kv_norm.variance_epsilon,
                    context_positions,
                    a0.rotary_emb.cos_sin_cache,
                    [c0, c1, c2],
                    slot_list,
                    a0.swa_cache_layer.block_size,
                )
                return
        active_indices = getattr(
            self,
            "_context_kv_layer_indices",
            tuple(range(len(self.layers))),
        )
        for idx, kv_raw in zip(active_indices, kv_raws):
            slot_mapping = slot_list[idx]
            if slot_mapping is None:
                continue
            attn = self.layers[idx].attn
            if getattr(attn, "n_local_heads", 1) <= 0:
                continue
            if hasattr(attn, "insert_raw_context_kv"):
                attn.insert_raw_context_kv(kv_raw, context_positions, slot_mapping)
            else:
                _insert_context_kv(
                    attn, attn.kv_norm(kv_raw), context_positions, slot_mapping
                )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        # The first layer's post-load broadcast weights consume [T, H] directly.
        hidden_states = inputs_embeds

        residual = post_mix = res_mix = pre_mix = None
        if l2_prefetch.ENABLED and not self._l2pf_ready:
            self._l2pf_ready = build_l2_prefetch_plans(
                list(self.layers), self.config.num_hidden_layers
            )
        use_async_sinkhorn = bool(
            self.layers
            and getattr(
                getattr(self.layers[0], "mhc", None), "supports_async_sinkhorn", False
            )
        )
        with kernels.async_sinkhorn(use_async_sinkhorn):
            for layer in self.layers:
                hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                )
        l2_prefetch.join()
        assert pre_mix is not None
        if hasattr(layer.mhc, "post_collapse"):
            return layer.mhc.post_collapse(
                hidden_states, residual, post_mix, res_mix, pre_mix
            )
        hidden_states = layer.mhc.post(hidden_states, residual, post_mix, res_mix)
        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference forward_head applies (hc_pre with the
        # last block's ffn pre-mix). Return the PRE-norm head hidden;
        # compute_logits applies self.norm.
        hidden_states = layer.mhc.collapse(hidden_states, pre_mix)
        return hidden_states


def _casts_main_proj_input(model: object) -> bool:
    main_proj = getattr(model, "main_proj", None)
    if getattr(main_proj, "tilelang_mxfp8_input", False):
        return True
    quant_method = getattr(main_proj, "quant_method", None)
    return type(quant_method).__name__ == "TileLangFP8LinearMethod"


def _casts_context_main_x(model: object) -> bool:
    return any(
        getattr(proj, "tilelang_mxfp8_input", False)
        for proj in getattr(model, "_context_kv_projections", ())
    )


def _insert_context_kv(
    attn: nn.Module,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    attn.insert_context_kv(kv, positions, slot_mapping)


class DSparkDeepseekV4ForCausalLM(nn.Module):
    # Draft weights ship in the target checkpoint (mtp.*) without embed/head, so
    # load_dspark_model always aliases the target's.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no remapping needed.
    draft_id_to_target_id = None
    checkpoint_weight_name_prefixes: tuple[str, ...] = ("mtp.",)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.linear_scale_name = _linear_scale_param_name(
            vllm_config, getattr(self.config, "expert_dtype", "fp4")
        )
        self.model = DSparkDeepseekV4Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if getattr(self.model, "embed_tokens", None) is not None:
            self.has_own_embed_tokens = True
            self.checkpoint_weight_name_prefixes = (
                *self.checkpoint_weight_name_prefixes,
                "embed.",
            )
        # Bound by load_dspark_model after loading. An unused online-quantized
        # head otherwise remains on meta and cannot be natively precompiled.
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    # --- Hooks used by the speculator -------------------------------------

    def set_mask_token_id(self, token_id: int | None) -> None:
        self.model.set_mask_token_id(token_id)

    def cache_mask_embed(self, token_id: int | None = None) -> None:
        self.model.cache_mask_embed(token_id)

    def refresh_derived_weights(self) -> None:
        self.model.cache_mask_embed()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def embed_query_block(
        self, input_ids: torch.Tensor, num_query_per_req: int
    ) -> torch.Tensor:
        return self.model.embed_query_block(input_ids, num_query_per_req)

    def project_aux_hidden_states_local(
        self, aux_hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model.project_aux_hidden_states_local(aux_hidden_states, out)

    def finish_combine_hidden_states(
        self, local_projected: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model.finish_combine_hidden_states(local_projected, out)

    def combine_hidden_states(
        self, aux_hidden_states: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states, out)

    def combine_aux_hidden_states_into(
        self, aux_hidden_states: list[torch.Tensor], out: torch.Tensor
    ) -> None:
        self.model.combine_aux_hidden_states_into(aux_hidden_states, out)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # DSV4 MLA path: each draft layer's sliding-window cache is a separate
        # layer, named by its prefix.
        return [layer.attn.swa_cache_layer.prefix for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def capture_context_preparation(
        self,
        vllm_config: VllmConfig,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        slot_mappings: torch.Tensor,
        layer_group_idx: list[int] | None,
        max_decode_tokens: int,
    ) -> DSparkContextCudaGraphs:
        context = DSparkContextCudaGraphs(
            self,
            vllm_config,
            hidden_states,
            positions,
            slot_mappings,
            layer_group_idx,
            max_decode_tokens,
        )
        context.capture()
        return context

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Returns the pre-norm collapsed head hidden ([T, hidden_size]).
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        assert self.lm_head is not None
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_embed_table(self) -> torch.Tensor | None:
        """``markov_embed``'s table when W1 is a replicated ``nn.Embedding`` (the
        speculator's kernels then look rows up themselves), else None."""
        w1 = self.model.markov_head.markov_w1
        return w1.weight if type(w1) is nn.Embedding else None

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    # --- Vocabulary-parallel greedy drafting ---
    # Each rank keeps its vocabulary shard of the draft logits and Markov bias
    # and reduces only (max, index) pairs across ranks: exact greedy drafts
    # without the draft-logits all-gather or a replicated Markov projection.

    @property
    def vocab_parallel_greedy(self) -> bool:
        return not self.model.markov_head.markov_w2.disable_tp

    @property
    def draft_vocab_shard(self) -> tuple[int, int]:
        """(first global vocabulary index, real entries) of this rank's shard.

        The draft head is bound only after loading, so the check that it and
        the Markov projection share one partition runs here, on first use.
        """
        assert self.lm_head is not None
        head = self.lm_head.shard_indices
        markov = self.model.markov_head.markov_w2.shard_indices
        shard = head.org_vocab_start_index, head.num_org_elements
        if shard != (markov.org_vocab_start_index, markov.num_org_elements):
            raise RuntimeError(
                "Vocabulary-parallel greedy drafting needs the draft head and Markov "
                f"projection sharded alike: {head} != {markov}"
            )
        return shard

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
        return self.logits_processor(
            self.lm_head, self.model.norm(hidden_states), skip_gather=True
        )

    def markov_bias_local(self, markov_embed: torch.Tensor) -> torch.Tensor:
        w2 = self.model.markov_head.markov_w2
        if (
            self.logits_processor.use_tilelang_vocab_projection
            and hasattr(w2, "tilelang_vocab")
            and self.logits_processor.soft_cap is None
            and self.logits_processor.scale == 1.0
        ):
            from spark_ds41.tilelang.vocab import project_head

            n = int(w2.weight.shape[0])
            rows = markov_embed.shape[0]
            dtype = getattr(w2, "tilelang_vocab_dtype", torch.bfloat16)
            scratch = getattr(w2, "_tilelang_vocab_bias_scratch", None)
            if (
                scratch is None
                or scratch.device != markov_embed.device
                or scratch.dtype != dtype
                or scratch.shape[0] < rows
                or scratch.shape[1] != n
            ):
                cap = max(rows, getattr(w2, "tilelang_max_rows", rows) or rows)
                scratch = torch.empty(
                    (cap, n), dtype=dtype, device=markov_embed.device
                )
                w2._tilelang_vocab_bias_scratch = scratch
            return project_head(w2, markov_embed, out=scratch[:rows])
        return self.logits_processor(
            w2, markov_embed, skip_gather=True
        )

    @property
    def draft_logits_local_layout(self) -> tuple[torch.dtype, int, int]:
        """(dtype, draft logits row width, Markov bias row width) of the fresh
        tensors ``compute_draft_logits_local`` and ``markov_bias_local`` return:
        both heads write the head dtype, one padded vocabulary shard per row."""
        assert self.lm_head is not None
        return (
            self.logits_processor.head_dtype,
            self.lm_head.num_embeddings_per_partition,
            self.model.markov_head.markov_w2.num_embeddings_per_partition,
        )

    @property
    def fuses_markov_greedy(self) -> bool:
        """Whether ``markov_greedy_pairs_local`` can run: a TileLang packed or
        BF16 Markov head declares the fused projection (an NVFP4 one does not),
        and nothing scales or caps the bias."""
        w2 = self.model.markov_head.markov_w2
        processor = self.logits_processor
        return (
            processor.use_tilelang_vocab_projection
            and processor.scale == 1.0
            and processor.soft_cap is None
            and (_is_packed_head(w2) or _is_plain_bf16_head(w2))
        )

    def markov_greedy_pairs_local(
        self,
        markov_embed: torch.Tensor,
        base_logits: torch.Tensor,
        pairs: torch.Tensor,
        *,
        top2: bool = False,
    ) -> None:
        """Each row's ``(max, global index)`` of this rank's shard of
        ``base_logits`` ([requests, padded shard], any row stride) plus the Markov
        bias of ``markov_embed``, into the first two columns of ``pairs`` (with
        ``top2``, the runner-up ``greedy_markov_shard_pair`` reports into the
        other two), without the bias tensor: the Markov projection adds the base
        logits and reduces each vocabulary tile in its epilogue."""
        from spark_ds41.tilelang.vocab import project_head_markov_greedy_pairs

        vocab_start, shard_vocab = self.draft_vocab_shard
        project_head_markov_greedy_pairs(
            self.model.markov_head.markov_w2,
            markov_embed,
            base_logits,
            vocab=shard_vocab,
            vocab_start=vocab_start,
            out=pairs,
            top2=top2,
        )

    @property
    def fuses_screened_markov_greedy(self) -> bool:
        """Whether single-stream draft steps can replace dense base-logit
        materialization with the certified 8-bit base screen and per-step Markov
        refinement."""
        w2 = self.model.markov_head.markov_w2
        return (
            self.fuses_markov_greedy
            and self.lm_head is not None
            and hasattr(self.lm_head, "tilelang_vocab_markov_refine")
            and hasattr(w2, "tilelang_vocab_markov_screen")
            and getattr(self.lm_head, "tilelang_vocab_dtype", None)
            == getattr(w2, "tilelang_vocab_dtype", None)
        )

    def screen_draft_logits_local(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Norm ``hidden_states`` and compute the 8-bit certified upper bounds
        for sequential Markov screening."""
        assert self.lm_head is not None
        from spark_ds41.tilelang.vocab import screen_head_base

        _, shard_vocab = self.draft_vocab_shard
        normed = self.model.norm(hidden_states)
        u_base, x_norm = screen_head_base(self.lm_head, normed, vocab=shard_vocab)
        return normed, u_base, x_norm

    def screened_markov_greedy_pairs_local(
        self,
        markov_embed: torch.Tensor,
        x_step: torch.Tensor,
        u_base_step: torch.Tensor,
        x_norm_step: torch.Tensor,
        pairs: torch.Tensor,
        *,
        top2: bool = False,
        reverse: bool = False,
    ) -> None:
        """Each row's certified ``(max, global index)`` pair (and runner-up with
        ``top2``) of ``x_step @ lm_head^T + markov_embed @ markov_w2^T``."""
        assert self.lm_head is not None
        from spark_ds41.tilelang.vocab import project_head_screened_markov_greedy_pairs

        vocab_start, shard_vocab = self.draft_vocab_shard
        project_head_screened_markov_greedy_pairs(
            self.lm_head,
            self.model.markov_head.markov_w2,
            x_step,
            u_base_step,
            x_norm_step,
            markov_embed,
            vocab=shard_vocab,
            vocab_start=vocab_start,
            out=pairs,
            top2=top2,
            reverse=reverse,
        )

    def prepare_drafter_accelerated_heads(self) -> bool:
        """Prepare drafter-only MXFP4 ``lm_head`` + MXFP8 ``markov_w2`` screening
        weights and Dual-Exact Top-16 rescore kernels on ``markov_w2``.

        Target ``self.lm_head`` remains untouched 12-bit packed BF16 (0-ULP).
        Gated by ``speculative.draft_quantization`` (default ``True``).
        """
        from spark_ds41.cluster_features import draft_quantization_enabled

        if not (
            draft_quantization_enabled()
            and self.fuses_markov_greedy
            and self.vocab_parallel_greedy
            and self.lm_head is not None
        ):
            return False
        from spark_ds41.tilelang.vocab import prepare_drafter_accelerated_heads

        return prepare_drafter_accelerated_heads(
            self.lm_head, self.model.markov_head.markov_w2
        )

    @property
    def fuses_accelerated_markov_greedy(self) -> bool:
        """Whether vocabulary-parallel greedy drafts can run the drafter-only
        MXFP4 base + MXFP8 Markov + Dual-Exact Top-16 packed-BF16 rescore path."""
        w2 = self.model.markov_head.markov_w2
        return (
            self.fuses_markov_greedy
            and self.lm_head is not None
            and hasattr(w2, "tilelang_drafter_mxfp4_lm")
            and hasattr(w2, "tilelang_drafter_mxfp8_mw")
            and hasattr(w2, "tilelang_drafter_select_top16")
            and hasattr(w2, "tilelang_drafter_rescore_cand")
            and hasattr(w2, "tilelang_drafter_pick_top2")
        )

    def accelerated_draft_base_local(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Norm ``hidden_states`` and compute drafter-only MXFP4 approximate base
        logits for all draft positions in one pass."""
        assert self.lm_head is not None
        from spark_ds41.tilelang.vocab import drafter_mxfp4_project_base

        normed = self.model.norm(hidden_states)
        approx_base = drafter_mxfp4_project_base(
            self.model.markov_head.markov_w2, normed
        )
        return normed, approx_base

    def accelerated_markov_greedy_pairs_local(
        self,
        markov_embed: torch.Tensor,
        x_step: torch.Tensor,
        approx_base_step: torch.Tensor,
        pairs: torch.Tensor,
        *,
        top2: bool = False,
        reverse: bool = False,
        idx_map: torch.Tensor | None = None,
        sample_pos: torch.Tensor | None = None,
        temperature: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
    ) -> None:
        """Screen ``approx_base_step + markov_embed @ mxfp8(markov_w2)^T`` and
        dual-exact rescore top-16 candidates against 12-bit packed BF16
        ``lm_head`` + ``markov_w2`` into ``pairs``. When sampling state is
        supplied, nonzero-temperature requests use coupled keyed Gumbel-Max."""
        assert self.lm_head is not None
        from spark_ds41.tilelang.vocab import (
            drafter_mxfp8_markov_rescore_greedy_pairs,
        )

        vocab_start, shard_vocab = self.draft_vocab_shard
        drafter_mxfp8_markov_rescore_greedy_pairs(
            self.lm_head,
            self.model.markov_head.markov_w2,
            markov_embed,
            x_step,
            approx_base_step,
            vocab=shard_vocab,
            vocab_start=vocab_start,
            out=pairs,
            top2=top2,
            reverse=reverse,
            idx_map=idx_map,
            sample_pos=sample_pos,
            temperature=temperature,
            seeds=seeds,
        )

    def apply_markov_bias_topk(
        self,
        markov_embed: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``values + markov_bias`` ([num_reqs, k]) on the top-k candidates
        without scattering into a full-vocabulary buffer."""
        w2 = self.model.markov_head.markov_w2
        if hasattr(w2, "packed_bf16_exponent_base"):
            from spark_ds41.tilelang.embedding import vocab_embedding_packed

            flat_index = index.reshape(-1).contiguous()
            in_features = w2.packed_bf16_in_features
            weight = torch.empty(
                (flat_index.shape[0], in_features),
                dtype=torch.bfloat16,
                device=w2.weight.device,
            )
            shard = w2.shard_indices
            vocab_embedding_packed(
                flat_index,
                w2.weight,
                w2.weight_exception_entries,
                w2.weight_row_offsets,
                in_features,
                w2.packed_bf16_exponent_base,
                weight,
                shard.org_vocab_start_index,
                shard.org_vocab_end_index,
                shard.num_org_vocab_padding,
                shard.added_vocab_start_index,
                shard.added_vocab_end_index,
            )
            weight = weight.view(*index.shape, in_features)
        else:
            weight = w2.weight[index]
        bias = torch.bmm(weight, markov_embed.to(weight.dtype).unsqueeze(-1))
        bias = bias.squeeze(-1).to(values.dtype)
        if self.logits_processor.scale != 1.0:
            bias = bias * self.logits_processor.scale
        return values + bias

    def apply_markov_bias_gathered(
        self,
        markov_embed: torch.Tensor,
        logits: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        """Add the Markov bias to the top-k base-logit candidates only.

        Reads k rows of the replicated ``markov_w2`` per request instead of
        the whole vocabulary projection at every draft position. ``logits``
        is the caller's ``-inf``-filled buffer; the corrected candidates are
        scattered into it. The target still verifies every draft, so this
        can change acceptance but not the output.
        """
        cand = self.apply_markov_bias_topk(markov_embed, values, index)
        return logits.scatter_(1, index, cand.to(logits.dtype))

    def compute_confidence(
        self,
        head_hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token, into
        ``out`` when given."""
        assert self.model.confidence_head is not None
        return self.model.confidence_head.probability(head_hidden, markov_embed, out)

    @property
    def confidence_takes_margin(self) -> bool:
        """Whether the confidence head calibrates on each draft's top-2 logit margin
        beside its own probability (``TileLangConfidenceHead``)."""
        return bool(getattr(self.model.confidence_head, "takes_margin", False))

    def compute_and_calibrate_confidence(
        self,
        head_hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor,
        estimator: object,
        idx_mapping: torch.Tensor,
        margins: torch.Tensor | None = None,
        *,
        active_steps: int | None = None,
    ) -> torch.Tensor:
        """Per-position acceptance probability calibrated online by ``estimator``;
        with ``margins`` (each row's top-2 draft logit margin, which a head that
        ``confidence_takes_margin`` is handed), calibrated on the head's log-odds plus
        the margin term."""
        if not self.confidence_takes_margin:
            margins = None
        assert self.model.confidence_head is not None
        head = self.model.confidence_head
        if (
            estimator is not None
            and hasattr(head, "probability_and_calibrate")
            and head_hidden.is_cuda
            and idx_mapping.dtype == torch.int32
            and idx_mapping.is_contiguous()
            and idx_mapping.numel() == head_hidden.shape[0]
        ):
            # The margin only to a head that takes one: without it the call is the
            # one every confidence head takes.
            num_steps = int(estimator.intercepts.shape[0])
            kwargs = {}
            if active_steps is not None and active_steps < num_steps:
                kwargs["active_steps"] = int(active_steps)
            return head.probability_and_calibrate(
                head_hidden,
                markov_embed,
                out,
                estimator.slope,
                estimator.intercepts,
                idx_mapping,
                estimator.features,
                estimator.predictions,
                *(() if margins is None else (margins,)),
                **kwargs,
            )
        if (
            estimator is not None
            and active_steps is not None
            and active_steps < int(estimator.intercepts.shape[0])
        ):
            num_steps = int(estimator.intercepts.shape[0])
            num_reqs = head_hidden.shape[0] // active_steps
            active_probs = self.compute_confidence(head_hidden, markov_embed)
            if margins is not None:
                from spark_ds41.spec_decode.acceptance_estimator import (
                    add_margin_to_confidence_probs,
                )

                add_margin_to_confidence_probs(active_probs, margins)
            out_2d = out.view(num_reqs, num_steps)
            out_2d.zero_()
            out_2d[:, :active_steps].copy_(active_probs.view(num_reqs, active_steps))
            full_idx = torch.full(
                (num_reqs, num_steps),
                -1,
                dtype=idx_mapping.dtype,
                device=idx_mapping.device,
            )
            full_idx[:, :active_steps].copy_(idx_mapping.view(num_reqs, active_steps))
            estimator.calibrate_confidence_probs(out_2d, full_idx.reshape(-1))
            return out
        probs = self.compute_confidence(head_hidden, markov_embed, out=out)
        if margins is not None:
            from spark_ds41.spec_decode.acceptance_estimator import (
                add_margin_to_confidence_probs,
            )

            add_margin_to_confidence_probs(probs, margins)
        if estimator is not None:
            num_steps = estimator.num_speculative_steps
            estimator.calibrate_confidence_probs(
                probs.view(-1, num_steps), idx_mapping
            )
        return probs

    # --- Weight loading ----------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the ``mtp.{0,1,2}.*`` draft weights from the target checkpoint.

        Non-mtp weights (embed/head/main layers) belong to the target model and
        are skipped here. ``embed_tokens``/``lm_head`` are aliased from the target.
        """
        # Draft MoE layers use the dspark_* expert counts, not the
        # backbone's (see DeepseekV4MoE and the reference
        # ModelArgs.get_moe_config).
        n_draft_experts = (
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=n_draft_experts,
        )
        expert_mapping_by_key: dict[str, list[tuple[str, str, int, str]]] = {}
        for mapping in expert_mapping:
            expert_mapping_by_key.setdefault(mapping[1], []).append(mapping)
        expert_scale_suffix = (
            ".weight_scale"
            if getattr(self.config, "expert_dtype", "fp4") == "fp4"
            else ".weight_scale_inv"
        )

        # (param_name, ckpt_shard_name, shard_id) for non-expert stacked params.
        stacked_params_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_confidence_head = False

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_local_head = self.config.num_attention_heads // tp_size
        attn_sink_shard_ranks = {
            f"{mod_name}.attn_sink": getattr(mod, "_attn_shard_rank", tp_rank)
            for mod_name, mod in self.named_modules()
            if hasattr(mod, "_attn_shard_rank")
        }

        for name, loaded_weight in weights:
            mapped = self._remap_dspark_name(name)
            if mapped is None:
                continue
            name = mapped
            if "confidence_head." in name:
                loaded_confidence_head = True

            # ``.scale`` -> per-method scale suffix.
            if name.endswith(".scale"):
                suffix = (
                    expert_scale_suffix
                    if _EXPERT_SCALE_RE.search(name)
                    else f".{self.linear_scale_name}"
                )
                name = name.removesuffix(".scale") + suffix
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")

            # E8M0 expert scales: keep raw exponent bytes.
            if ".experts." in name:
                if (
                    "weight_scale" in name
                    and loaded_weight.dtype == torch.float8_e8m0fnu
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                _, _, rest = name.partition(".experts.")
                d1 = rest.find(".")
                d2 = rest.find(".", d1 + 1) if d1 != -1 else -1
                candidates = (
                    expert_mapping_by_key.get(f"experts.{rest[: d2 + 1]}")
                    if d2 != -1
                    else None
                )
                for param_name, weight_name, expert_id, shard_id in (
                    candidates if candidates is not None else expert_mapping
                ):
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                continue

            # Stacked rules only apply to decoder-layer weights. Head-stack params
            # (main_proj/norm/markov_head/confidence_head) load directly —
            # otherwise e.g. "markov_w1" would collide with the "w1" shard rule.
            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if "attn_sink" in name:
                    sink_rank = attn_sink_shard_ranks.get(name, tp_rank)
                    sink_start = n_local_head * sink_rank
                    sink_end = n_local_head * (sink_rank + 1)
                    narrow = loaded_weight[sink_start:sink_end]
                    copy_weight(params_dict[name][: narrow.shape[0]], narrow)
                    loaded_params.add(name)
                    continue
                if name.endswith(".ffn.gate.bias"):
                    name = name.replace(
                        ".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        if self.has_own_embed_tokens and "model.embed_tokens.weight" not in loaded_params:
            raise RuntimeError("The DSpark input embedding was not loaded")
        if self.has_own_lm_head and "lm_head.weight" not in loaded_params:
            raise RuntimeError("The DSpark NVFP4 draft head was not loaded")
        if self.model.confidence_head is not None and not loaded_confidence_head:
            self.model.confidence_head = None
        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def process_weights_after_loading(self) -> None:
        w2 = self.model.markov_head.markov_w2
        self.logits_processor.prepare_vocab_projection(w2)
        if hasattr(w2, "tilelang_vocab") and hasattr(w2, "weight"):
            cap = int(getattr(w2, "tilelang_max_rows", 16) or 16)
            n = int(w2.weight.shape[0])
            dtype = getattr(w2, "tilelang_vocab_dtype", torch.bfloat16)
            w2._tilelang_vocab_bias_scratch = torch.empty(
                (cap, n), dtype=dtype, device=w2.weight.device
            )
        for layer in self.model.layers:
            layer.attn.setup_wo_projection()
            if hasattr(layer.ffn, "trim_padded_moe"):
                layer.ffn.trim_padded_moe()
        active_kv_layers = [
            (idx, _context_kv_projection(layer.attn))
            for idx, layer in enumerate(self.model.layers)
        ]
        self.model._context_kv_layer_indices = tuple(
            idx for idx, _ in active_kv_layers
        )
        self.model._context_kv_projections = [
            proj for _, proj in active_kv_layers
        ]
        self.model._grouped_context_kv_projection = _grouped_context_kv_projection(
            self.model._context_kv_projections
        )
        first_layer = self.model.layers[0]
        broadcast = (
            first_layer.hc_attn_fn.detach()
            .view(-1, first_layer.hc_mult, first_layer.hidden_size)
            .sum(dim=1)
        )
        if first_layer.hc_attn_fn_broadcast is None:
            first_layer.hc_attn_fn_broadcast = broadcast
        else:
            first_layer.hc_attn_fn_broadcast.copy_(broadcast)
        from spark_ds41.expert_slots import GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is not None and pool.disk_cache is not None:
            pool.disk_cache.loading_done()

    def _remap_dspark_name(self, name: str) -> str | None:
        """Map a checkpoint ``mtp.{i}.*`` name to this model's parameter path.

        Returns None for non-mtp weights (owned by the target model).
        """
        if name == "embed.weight":
            return "model.embed_tokens.weight" if self.has_own_embed_tokens else None
        if name == "head.weight":
            return "lm_head.weight" if self.has_own_lm_head else None
        m = re.match(r"mtp\.(\d+)\.(.*)", name)
        if m is None:
            return None
        stage = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("confidence_head.") and self.model.confidence_head is None:
            return None
        # The checkpoint calls the Markov head's factors ``embed``/``head``;
        # DSparkMarkovHead registers them as ``markov_w1``/``markov_w2``.
        if rest.startswith("markov_head.embed."):
            return "model.markov_head.markov_w1." + rest.removeprefix(
                "markov_head.embed."
            )
        if rest.startswith("markov_head.head."):
            return "model.markov_head.markov_w2." + rest.removeprefix(
                "markov_head.head."
            )
        # Head-stack params live at model level (mtp.last), context combiner at
        # model level (mtp.0); everything else is a per-layer decoder block.
        head_prefixes = (
            "norm.",
            "markov_head.",
            "confidence_head.",
        )
        if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(
            head_prefixes
        ):
            return f"model.{rest}"
        return f"model.layers.{stage}.{rest}"
