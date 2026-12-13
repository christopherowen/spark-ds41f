# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
import copy
import inspect
import json
import os
import typing
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.model_executor.models.utils import maybe_prefix
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
)
from vllm.model_executor.utils import set_weight_attrs
from spark_ds41.direct_io.weight_transfer import copy_weight
from spark_ds41.model.moe import DeepseekV4MoE
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV4MixtureOfExperts as DeepseekV4MixtureOfExperts,
)
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV41LLMForCausalLM as UpstreamDeepseekV41LLMForCausalLM,
)
from vllm.models.deepseek_v41.nvidia.model import (
    _make_deepseek_v4_weights_mapper as _make_deepseek_v4_weights_mapper,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from spark_ds41.sampling.sink import SinkConfig
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from spark_ds41.model import kernels, l2_prefetch, loop as loop_mod, sp_prefill
from spark_ds41.tilelang import loop as tilelang_loop
from spark_ds41.model.attention import DeepseekV4Attention
from spark_ds41.model.ced import (
    PROMPT_REPLAY, can_ring_tail, ced_decoder_start, gather_rows, gather_sp_rows,
    replay_width, scatter_rows,
)
from spark_ds41.model.engram import Engram, EngramLayout, NgramHashState
from spark_ds41.engram_rows import host_hash
from spark_ds41.model.glp import glp_steering

if typing.TYPE_CHECKING:
    pass

logger = init_logger(__name__)
_COLD = os.getenv("SPARK_COLD_VARIANT", "").split("+")


def _mhc_accepts_write_bf16(mhc: object) -> bool:
    cached = getattr(mhc, "_accepts_write_bf16", None)
    if cached is None:
        pre = getattr(mhc, "pre", None)
        try:
            cached = callable(pre) and "write_bf16" in inspect.signature(pre).parameters
        except (TypeError, ValueError):
            cached = False
        try:
            object.__setattr__(mhc, "_accepts_write_bf16", cached)
        except Exception:
            pass
    return cached


def _select_dsv4_attn_cls(vllm_config):
    if vllm_config.attention_config.backend not in (
        None,
        AttentionBackendEnum.TILELANG,
    ):
        raise ValueError("DeepSeek V4.1 requires the TILELANG attention backend")
    from spark_ds41.tilelang.attention import DeepseekV41TileLangAttention

    return DeepseekV41TileLangAttention


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        engram_layout: EngramLayout | None = None,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                self.engram = Engram(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    prefix=f"{prefix}.engram",
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )
        if config.scoring_func != "sqrtsoftplus" or not config.norm_topk_prob:
            raise ValueError("V4.1 requires normalized sqrtsoftplus routing")
        if getattr(config, "gate_temp", 1.0) != 1.0:
            raise ValueError("V4.1 requires gate_temp=1")
        is_draft = extract_layer_index(prefix) >= config.num_hidden_layers
        moe_config = vllm_config
        if is_draft:
            # Only the expert counts differ; use the same DSV4 TP implementation.
            moe_config = copy.copy(vllm_config)
            moe_config.model_config = copy.copy(vllm_config.model_config)
            moe_config.model_config.hf_config = copy.copy(config)
            moe_config.model_config.hf_config.n_routed_experts = (
                config.dspark_n_routed_experts
            )
            moe_config.model_config.hf_config.num_experts_per_tok = (
                config.dspark_num_experts_per_tok
            )
        gate = ReplicatedLinear(
            config.hidden_size,
            moe_config.model_config.hf_config.n_routed_experts,
            bias=False,
            prefix=f"{prefix}.ffn.gate",
        )
        gate.quant_method = kernels.linear_method()
        gate.out_dtype = torch.float32
        self.ffn = DeepseekV4MoE(
            moe_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=False,
            gate=gate,
            image_sentinel_lo=0 if is_draft else 129264,
            image_sentinel_count=1,
            router_cls=kernels.moe_router_class(),
        )

        shared = getattr(self.ffn, "shared_experts", None)
        shared_mxfp8 = False
        if shared is not None:
            shared_width = shared.gate_up_proj.output_size_per_partition // 2
            shared_mxfp8 = (
                shared_width % 32 == 0
                and kernels.is_native_linear_method(shared.down_proj.quant_method)
            )
            shared.act_fn = kernels.shared_expert_activation(
                shared.act_fn, shared_width, mxfp8_output=shared_mxfp8
            )
            if (
                getattr(
                    config,
                    "original_moe_intermediate_size",
                    config.moe_intermediate_size,
                )
                != config.moe_intermediate_size
            ):
                for proj in (shared.gate_up_proj, shared.down_proj):
                    for param in proj.parameters():
                        set_weight_attrs(param, {"allow_tp_padding": True})
        # The mHC entries write these projections' MXFP8 input (the routed
        # experts' too): ``forward`` hands it over and they cast nothing.
        self.attn.fused_wqa_wkv.tilelang_mxfp8_input = True
        if shared is not None:
            shared.gate_up_proj.tilelang_mxfp8_input = True
            shared.down_proj.tilelang_mxfp8_input = shared_mxfp8

        # A CED decoder layer routes the compact decoder rows, whose padding
        # mask differs from the step's. Tag its router by layer, never by the
        # row count, which an encoder forward can share.
        router = getattr(self.ffn.experts, "router", None)
        if router is not None:
            router._ds41_is_ced_decoder = self.attn.is_ced_decoder

        self.attn_norm = kernels.rms_norm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = kernels.rms_norm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        self.mhc = kernels.mhc(config)
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

    def declare_kernels(self) -> None:
        """Declare the MoE router's kernels (a router is not a module) and the MXFP8
        cast of the rows a forward regroups after the mHC entry that cast them
        (CED's compact rows, prefill SP's gathered rows)."""
        from spark_ds41.tilelang import prepare
        from spark_ds41.tilelang.linear import _warm_casts

        router = getattr(self.ffn.experts, "router", None)
        declare = getattr(router, "declare_kernels", None)
        if declare is not None:
            declare()
        hidden_size = self.hidden_size
        prepare.declare(warm=lambda: _warm_casts(hidden_size))
        if getattr(self, "_loop_needs_shexp_cast", False):
            shared = getattr(self.ffn, "shared_experts", None)
            if shared is not None:
                shared_width = shared.gate_up_proj.output_size_per_partition // 2
                prepare.declare(warm=lambda w=shared_width: _warm_casts(w))

    def build_l2_prefetch(self, nxt: "DeepseekV4DecoderLayer | None") -> str:
        """Install this layer's L2 prefetch windows; see ``l2_prefetch``."""
        attn, device = self.attn, self.hc_attn_fn.device
        # The WO projection names the bytes it reads.
        wo = attn._wo_projection_weights.l2_segments()
        attn._l2pf_wo = l2_prefetch.make_wo_plan(wo, device)
        ffn = l2_prefetch.param_segments(
            "mhc", self, ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
        )
        ffn += l2_prefetch.param_segments("ffn_norm", self.ffn_norm, ("weight",))
        if not getattr(self.ffn, "_zero_ffn_shard", False):
            ffn += l2_prefetch.linear_segments("gate", self.ffn.gate)
            shared = getattr(self.ffn, "shared_experts", None)
            for name in ("gate_up_proj", "down_proj"):
                ffn += l2_prefetch.linear_segments(name, getattr(shared, name, None))
        attn._l2pf_ffn = l2_prefetch.make_plan(ffn, l2_prefetch.BUDGET_FFN, device)
        if attn.compressor is not None:
            # COMP: the compressor's projection, the first weight an owner layer
            # reads after Q-B.
            comp = l2_prefetch.linear_segments(
                "compressor", attn.compressor.fused_wkv_wgate
            )
            attn._l2pf_comp = l2_prefetch.make_wo_plan(comp, device)
        plan_next = None
        if nxt is not None:
            segments = l2_prefetch.param_segments(
                "mhc",
                nxt,
                ("hc_attn_fn_broadcast", "hc_attn_fn", "hc_attn_scale", "hc_attn_base"),
            )
            segments += l2_prefetch.param_segments(
                "attn_norm", nxt.attn_norm, ("weight",)
            )
            skip_wqa = getattr(nxt.attn, "_skips_local_decode_wqa_wkv", None)
            if not (callable(skip_wqa) and skip_wqa()):
                segments += l2_prefetch.linear_segments(
                    "wqa_wkv", nxt.attn.fused_wqa_wkv
                )
            if getattr(nxt.attn, "n_local_heads", 1) > 0:
                segments += l2_prefetch.linear_segments("wq_b", nxt.attn.wq_b)
            indexer = getattr(nxt.attn, "indexer", None)
            for name in ("wq_b", "weights_proj"):
                segments += l2_prefetch.linear_segments(
                    f"indexer.{name}", getattr(indexer, name, None)
                )
            plan_next = l2_prefetch.make_plan(segments, l2_prefetch.BUDGET_NEXT, device)
        plan_engram = None
        engram = getattr(nxt, "engram", None)
        if plan_next is not None and engram is not None:
            # The next layer runs its Engram projection before anything NEXT holds,
            # and NEXT's lines would not survive it: that layer issues NEXT between
            # the projection and its all-gather, and this window prefetches the
            # projection's first bytes over the latency-bound work before it.
            plan_engram = l2_prefetch.make_plan(
                l2_prefetch.linear_segments("engram.wkv", engram.wkv),
                l2_prefetch.BUDGET_NEXT,
                device,
            )
            engram.l2_prefetch_after_projection = (
                lambda n, p=plan_next: l2_prefetch.issue(p, n)
            )
        hooked = plan_engram if plan_engram is not None else plan_next
        if hooked is not None:
            object.__setattr__(
                self.ffn.experts,
                "_l2_prefetch_pre_reduce_hook",
                lambda n, p=hooked: l2_prefetch.issue(p, n),
            )
        return " | ".join(
            f"{label} {plan.describe() if plan else '-'}"
            for label, plan in (
                ("WO", attn._l2pf_wo),
                ("COMP", attn._l2pf_comp),
                ("FFN", attn._l2pf_ffn),
                ("NEXT", plan_next),
                ("ENGRAM", plan_engram),
            )
        )

    def forward(
        self,
        x: torch.Tensor | list[torch.Tensor | None],
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
        sp_rows: sp_prefill.SPRows | None = None,
        *,
        ced_positions: torch.Tensor | None = None,
        ced_input_ids: torch.Tensor | None = None,
        aux_out: torch.Tensor | None = None,
        glp=None,
        layer_idx: int = 0,
        steer_rows: torch.Tensor | None = None,
        encoder_only: bool = False,
        retain_partition: bool = False,
        tail_sp=None,
        tail_rows: int = 0,
        query_sp=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(x, list):
            # Pop the caller's carry list in place so nn.Module.__call__'s *args
            # tuple does not pin the previous layer's residual and hidden state
            # across attention, post_pre, and FFN.
            x, pre_mix, post_mix, res_mix, residual = (
                x.pop(),
                x.pop(),
                x.pop(),
                x.pop(),
                x.pop(),
            )
        tick = getattr(self.attn, "_stage_event", None)
        previous_output = x if residual is not None else None
        apply_engram = self.engram is not None and engram_hashes is not None
        if residual is None:
            residual = x
        if apply_engram:
            fuse_engram_post = (
                previous_output is not None
                and residual.ndim == 3
                and getattr(self.engram, "supports_fused_post", False)
            )
            if previous_output is not None and not fuse_engram_post:
                # Fallback when Engram is a mock or 2D residual.
                residual = self.mhc.post(x, residual, post_mix, res_mix)
                previous_output = None
            if residual.ndim == 2:
                residual = (
                    residual[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
                )
            engram_kwargs = {"sp_rows": sp_rows}
            if fuse_engram_post:
                if residual.is_cuda:
                    kernels.wait_sinkhorn(residual.device)
                engram_kwargs.update(
                    previous_output=previous_output,
                    post_mix=post_mix,
                    res_mix=res_mix,
                )
                previous_output = None
            residual = self.engram(
                residual,
                engram_hashes[:, self.engram.layer_hash_index],
                engram_mask,
                **engram_kwargs,
            )
        fn = self.hc_attn_fn_broadcast if residual.ndim == 2 else self.hc_attn_fn
        pre_kwargs: dict[str, typing.Any] = {}
        if aux_out is not None:
            pre_kwargs["aux_out"] = aux_out
        if (
            ced_indices is None
            and sp_rows is None
            and not (
                getattr(self.attn, "_dsv41_lora_active", False)
                and getattr(self, "_loop_needs_bf16_attn_in", False)
            )
            and isinstance(self.attn, DeepseekV4Attention)
            and self.attn.compressor is None
            and self.attn.indexer is None
            and getattr(self.attn.fused_wqa_wkv, "tilelang_mxfp8_input", False)
            and kernels.is_native_linear_method(
                getattr(self.attn.fused_wqa_wkv, "quant_method", None)
            )
            and _mhc_accepts_write_bf16(self.mhc)
        ):
            pre_kwargs["write_bf16"] = False
        # x_q: x's MXFP8 cast for the sublayer's projections.
        residual, post_mix, res_mix, x, attn_pre, x_q = self.mhc.pre(
            residual,
            fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.attn_norm.weight,
            pre_mix,
            previous_output=previous_output,
            previous_post=post_mix if previous_output is not None else None,
            previous_comb=res_mix if previous_output is not None else None,
            **pre_kwargs,
        )
        if tick is not None:
            tick("pre")
        del previous_output, pre_mix
        if ced_indices is not None:
            # Decoder global KV needs every encoder row, but decoder queries,
            # residual updates and experts only need the selected replay rows.
            del x_q
            if encoder_only:
                self.attn.prepare_global_kv(positions, x, sp_rows=sp_rows)
                del x, residual, post_mix, res_mix, attn_pre
                return None, None, None, None, None
            if sp_rows is not None:
                # Global KV projects local rows and gathers its narrow latent.
                # Decoder queries and residual updates only need replay rows.
                self.attn.prepare_global_kv(positions, x, sp_rows=sp_rows)
                if residual.is_cuda:
                    kernels.wait_sinkhorn(residual.device)
                if tail_sp is not None:
                    from .ced import ring_tail
                    x, residual, post_mix, res_mix, attn_pre = ring_tail(
                        sp_rows, tail_sp, tail_rows, x, residual, post_mix, res_mix, attn_pre
                    )
                    sp_rows = tail_sp
                elif not retain_partition:
                    x, residual, post_mix, res_mix, attn_pre = gather_sp_rows(
                        sp_rows, ced_indices, x, residual, post_mix, res_mix, attn_pre
                    )
                    sp_rows = None
            else:
                self.attn.prepare_global_kv(positions, x)
                if residual.is_cuda:
                    kernels.wait_sinkhorn(residual.device)
                x = gather_rows(x, ced_indices)
                residual = gather_rows(residual, ced_indices)
                post_mix = gather_rows(post_mix, ced_indices)
                res_mix = gather_rows(res_mix, ced_indices)
                attn_pre = gather_rows(attn_pre, ced_indices)
            x_q = self.mhc.cast_rows(x)
            positions = (
                gather_rows(positions, ced_indices)
                if ced_positions is None
                else ced_positions
            )
            if input_ids is not None:
                input_ids = (
                    gather_rows(input_ids, ced_indices)
                    if ced_input_ids is None
                    else ced_input_ids
                )
        if tick is not None:
            tick("global")
        if sp_rows is None:
            with kernels.mxfp8_inputs(x_q):
                x = self.attn(positions, x, None)
        else:
            # SP: attention gathers every row and reduce-scatters its output.
            with sp_prefill.activate(sp_rows), kernels.mxfp8_inputs(x_q):
                if query_sp is None:
                    x = self.attn(positions, x, None)
                else:
                    x = self.attn(positions, x, None, query_sp=query_sp)
            if query_sp is not None:
                # The keys and values were written on the original partition.
                # WO has already exchanged the live suffix. Move only the
                # residual streams and mixes once, ahead of the FFN.
                from .ced import transfer_suffix
                kernels.wait_sinkhorn(residual.device)
                residual, post_mix, res_mix, attn_pre = transfer_suffix(
                    sp_rows, query_sp, residual, post_mix, res_mix, attn_pre
                )
                sp_rows = query_sp
                if input_ids is not None:
                    input_ids = input_ids[-sp_rows.num_tokens:]
            if sp_rows.unreduced:
                x = sp_prefill.unreduced_parts(x)
        del x_q
        if tick is not None:
            tick("wo")
        if glp is not None:
            glp.steer_attn(layer_idx, x, steer_rows)
        residual, post_mix, res_mix, x, ffn_pre, x_q = self.mhc.post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.ffn_norm.weight,
            attn_pre,
        )
        if tick is not None:
            tick("post")
        del attn_pre
        if sp_rows is None:
            with kernels.mxfp8_inputs(x_q):
                x = self.ffn(x, input_ids)
            del x_q
        else:
            # SP: route local rows, gather MXFP8 + routes, and reduce-scatter.
            with (
                sp_prefill.activate(sp_rows),
                kernels.sp_moe_inputs(
                    sp_rows, x, x_q, self.ffn, input_ids
                ) as rows,
            ):
                if tick is not None:
                    tick("inputs")
                del x, x_q
                x = self.ffn(
                    rows,
                    input_ids,
                    reduce_scatter_rows=sp_rows.padded_rows,
                )
            del rows
            if sp_rows.unreduced:
                x = sp_prefill.unreduced_parts(x)
        if tick is not None:
            tick("combine")
        return x, residual, post_mix, res_mix, ffn_pre


def build_l2_prefetch_plans(layers: list, first_layer: int = 0) -> bool:
    """Install L2 prefetch windows on consecutive decoder layers.

    Plans own device tables, so they are built on an eager pass before any
    graph capture, once the WO weights have been packed. Returns whether the
    layers need no further attempt.
    """
    if torch.cuda.is_current_stream_capturing():
        return False
    if any(layer.attn._wo_projection_weights is None for layer in layers):
        return False
    if not l2_prefetch.warmup():
        return True
    for index, layer in enumerate(layers):
        nxt = layers[index + 1] if index + 1 < len(layers) else None
        summary = layer.build_l2_prefetch(nxt)
        if index in (0, len(layers) - 1):
            logger.info("[l2_prefetch] layer %d %s", first_layer + index, summary)
    return True


def _load_checkpoint_router_biases(
    model_path: str | Path | None,
    layer_indices: list[int],
    num_experts: int,
) -> list[torch.Tensor]:
    """Load ``ffn.gate.bias`` per layer from safetensors before weights load.

    Checkpoint shards visit ``layers.L.ffn.experts.*`` before
    ``layers.L.ffn.gate.bias``, so MoE layers finalizing online need their
    router biases pre-read for hot-expert ranking and entropy slot budgeting.
    """
    biases: dict[int, torch.Tensor] = {}
    model_dir = Path(model_path) if model_path else None
    if model_dir is not None and model_dir.is_dir():
        index_path = model_dir / "model.safetensors.index.json"
        candidates: list[tuple[int, str]] = []
        for idx in layer_indices:
            for key in (
                f"layers.{idx}.ffn.gate.bias",
                f"model.layers.{idx}.ffn.gate.bias",
                f"language_model.layers.{idx}.ffn.gate.bias",
                f"language_model.model.layers.{idx}.ffn.gate.bias",
                f"layers.{idx}.ffn.gate.e_score_correction_bias",
                f"model.layers.{idx}.ffn.gate.e_score_correction_bias",
                f"language_model.layers.{idx}.ffn.gate.e_score_correction_bias",
                f"language_model.model.layers.{idx}.ffn.gate.e_score_correction_bias",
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
                        shard_to_reqs.setdefault(model_dir / rel, []).append((idx, key))
            except Exception as exc:
                logger.warning("Failed reading %s for router biases: %s", index_path, exc)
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
                                    biases[idx] = t.detach().to(torch.float32).cpu().clone()
                except Exception as exc:
                    logger.warning(
                        "Failed reading router biases from %s: %s", shard_path, exc
                    )

    return [
        biases.get(idx, torch.zeros(num_experts, dtype=torch.float32))
        for idx in layer_indices
    ]


class DeepseekV4Model(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp: typing.ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.ced_decoder_start = ced_decoder_start(config)
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        # Per-forward prefill sequence parallelism (0 = off); see sp_prefill.
        self.prefill_sp_min_rows = sp_prefill.resolve_min_rows(vllm_config)
        if vllm_config.parallel_config.use_ubatching:
            raise ValueError(
                "V4.1 fixed native layer buffers require ubatching/DBO disabled"
            )
        if vllm_config.lora_config is not None:
            raise ValueError("V4.1 native kernels do not support LoRA adapters")
        if quant_config is not None and quant_config.get_name() == "deepseek_v4_fp8":
            from spark_ds41.model.quant_config import DeepseekV41FP8Config
            hf_qcfg = getattr(config, "quantization_config", None) or {}
            quant_config = DeepseekV41FP8Config.from_config(hf_qcfg)
            self.quant_config = quant_config
            vllm_config.quant_config = quant_config
        if quant_config is None or quant_config.get_name() not in (
            "deepseek_v41_fp8",
            "deepseek_v4_fp8",
            "mxfp4_csf",
        ):
            raise ValueError("V4.1 requires its native block32 quantization config")
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        aux_stream_list = None

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        # Two-level candidate filtering needs no buffer here: the attention of
        # candidate_source_layer_id keeps the candidates it publishes for the
        # later ratio-1 indexers (24/28/32/36) in its own staging (_candidates).

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)

        self._l2pf_ready = False
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                engram_layout=self.engram_layout,
            ),
            prefix=f"{prefix}.layers",
        )
        # SP results stay unreduced for mHC to add (see sp_prefill).
        self.prefill_sp_unreduced = (
            bool(self.prefill_sp_min_rows) and sp_prefill.unreduced_enabled()
        )
        if self.prefill_sp_unreduced:
            for layer in islice(self.layers, self.start_layer, self.end_layer):
                object.__setattr__(
                    layer.ffn.experts,
                    "_sp_project_reduce_scatter_hook",
                    sp_prefill.project_reduce_scatter_current,
                )
        # Under SP prefill an Engram layer gates this rank's rows (its blocked gate).
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if getattr(layer, "engram", None) is not None:
                layer.engram.prefill_sp_min_rows = self.prefill_sp_min_rows
        self._expert_disk_cache = self._configure_expert_slot_cache(vllm_config)
        self.column_gathers = None

        # Hashing reads the runner's accepted-only lookback, never KV slot state.
        self.engram_hash: NgramHashState | None = None
        self.engram_swa_prefix: str | None = None
        local_engram = False
        if self.engram_layout is not None:
            local_engram = any(
                isinstance(layer, DeepseekV4DecoderLayer) and layer.engram is not None
                for layer in islice(self.layers, self.start_layer, self.end_layer)
            )
            if local_engram:
                first_layer = next(
                    iter(islice(self.layers, self.start_layer, self.end_layer))
                )
                swa_cache_module = first_layer.attn.swa_cache_layer
                self.engram_hash = NgramHashState(
                    vllm_config, self.engram_layout, swa_cache_module
                )
                self.engram_swa_prefix = swa_cache_module.prefix
        self.disk_engram = (
            local_engram
            and self.engram_layout is not None
            and self.engram_layout.table_memory == "disk"
        )
        self.file_backed_engram = (
            self.engram_layout is not None
            and self.engram_layout.table_memory in ("ram", "disk")
        )
        if self.disk_engram or self.engram_hash is not None:
            self.register_engram_hashes()

        if get_pp_group().is_last_rank:
            self.norm = kernels.rms_norm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        # The attention-sink detector (spark_ds41.sampling.sink) watches one column
        # of the pre-norm residual: each forward keeps that column of every
        # residual stream, [tokens, hc_mult] (float32), for every token.
        sink_config = SinkConfig.for_model(vllm_config)
        self._sink_column = sink_config.column if sink_config is not None else -1
        self._sink_columns: torch.Tensor | None = None
        if get_pp_group().is_last_rank and sink_config is not None:
            self._sink_columns = torch.zeros(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_mult,
                dtype=torch.float32,
            )
        self._ced_encoder_only: bool = False
        self._ced_boundary_event: torch.cuda.Event | None = None
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        self._encoder_only_zeros: torch.Tensor | None = None
        self._max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        # GLP steering (glp.py) when WEIGHTLESS_STEER_PATH and WEIGHTLESS_STEER_MODEL
        # are set; None otherwise, which leaves the forward as it is.
        self.glp = glp_steering(
            config.num_hidden_layers,
            config.hidden_size,
            config.hc_mult,
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        # Per-request row-masked recurrent-depth loop adapter (loop.py): None when
        # unconfigured or on PP=2 Stage 0 ([0, 20)), leaving pure stock and
        # weightless steps on the unmodified forward path.
        raw_loop_runtime = loop_mod.create_loop_runtime(
            config.hidden_size,
            config.hc_mult,
            vllm_config.scheduler_config.max_num_batched_tokens,
            logger=logger,
        )
        self._loop_tp_verified: bool = False
        self._loop_tp_signature: tuple[typing.Any, ...] = ("inert",)
        self.loop_runtime: loop_mod.LoopRuntime | None = None
        loop_mod.set_active_loop_runtime(None)
        if raw_loop_runtime is not None:
            lcfg = raw_loop_runtime.cfg
            lbundle = raw_loop_runtime.bundle
            stage_role = loop_mod.classify_pp_stage(
                self.start_layer, self.end_layer, lbundle
            )
            self._loop_tp_signature = loop_mod.loop_tp_signature(
                raw_loop_runtime, stage_role=stage_role
            )
            if stage_role == "prelude_only":
                logger.info(
                    "spark_ds41 loop stage [%d, %d) precedes core_start=%d: "
                    "keeping stock prelude stage (0 weights, 0 kernels).",
                    self.start_layer,
                    self.end_layer,
                    lbundle.core_start,
                )
            else:
                self.loop_runtime = raw_loop_runtime
                loop_mod.set_active_loop_runtime(self.loop_runtime)
                if (
                    self.ced_decoder_start is not None
                    and lbundle.core_start <= self.ced_decoder_start
                ):
                    raise NotImplementedError(
                        f"spark_ds41 loop requires core_start ({lbundle.core_start}) "
                        f"> ced_decoder_start ({self.ced_decoder_start})"
                    )
                cand_src = getattr(
                    self.layers[lbundle.core_start].attn, "candidate_source_layer", -1
                )
                if cand_src >= lbundle.core_start:
                    raise NotImplementedError(
                        f"spark_ds41 loop requires candidate_source_layer ({cand_src}) "
                        f"< core_start ({lbundle.core_start})"
                    )
                if cand_src >= 0 and self.start_layer > cand_src:
                    raise ValueError(
                        f"spark_ds41 loop stage [{self.start_layer}, {self.end_layer}) "
                        f"starts after candidate_source_layer={cand_src}"
                    )
                for lid in range(lbundle.core_start, lbundle.core_end):
                    layer = self.layers[lid]
                    if not self.loop_runtime.is_1pass_anchor:
                        layer.attn.register_loop_swa_caches(vllm_config, lcfg.depth)
                    raw_lora = lbundle.core_lora.get(lid)
                    layer._loop_adapted = raw_lora is not None
                    layer._loop_needs_shexp_cast = raw_lora is not None and (
                        raw_lora.w1 is not None or raw_lora.w3 is not None
                    )
                    layer._loop_needs_bf16_attn_in = raw_lora is not None and (
                        raw_lora.wq_a is not None or raw_lora.wkv is not None
                    )
                    layer.attn._loop_adapted = raw_lora is not None
                    layer.attn._loop_needs_bf16_wo_a = (
                        raw_lora is not None and raw_lora.wo_a is not None
                    )
                for lid in range(
                    max(lbundle.core_end, self.start_layer), self.end_layer
                ):
                    if lid in lbundle.coda_lora:
                        layer = self.layers[lid]
                        raw_lora = lbundle.coda_lora[lid]
                        layer._loop_adapted = True
                        layer._loop_needs_shexp_cast = (
                            raw_lora.w1 is not None or raw_lora.w3 is not None
                        )
                        layer._loop_needs_bf16_attn_in = (
                            raw_lora.wq_a is not None or raw_lora.wkv is not None
                        )
                        layer.attn._loop_adapted = True
                        layer.attn._loop_needs_bf16_wo_a = raw_lora.wo_a is not None
        # A captured forward's outputs, written in place: the hidden states and one
        # row block per auxiliary layer (set with them), for the CUDA graph sizes.
        # The graph manager adopts them rather than copying every replay's outputs.
        graph_rows = (
            vllm_config.compilation_config.max_cudagraph_capture_size or 0
            if get_pp_group().is_last_rank
            else 0
        )
        self._graph_outputs: tuple[torch.Tensor, list[torch.Tensor]] | None = (
            (
                torch.empty(
                    graph_rows,
                    config.hidden_size,
                    dtype=vllm_config.model_config.dtype,
                ),
                [],
            )
            if graph_rows
            else None
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        super()._set_aux_hidden_state_layers(layers)
        if self._graph_outputs is not None:
            hidden = self._graph_outputs[0]
            self._graph_outputs = (
                hidden,
                [torch.empty_like(hidden) for _ in self.aux_hidden_state_layers],
            )

    def bind_loop_weights(self) -> None:
        tp_world = get_tensor_model_parallel_world_size()
        sync_tp = tp_world > 1 and torch.distributed.is_initialized()
        if not getattr(self, "_loop_tp_verified", False):
            if sync_tp:
                from vllm.distributed import get_tp_group

                cpu_group = getattr(get_tp_group(), "cpu_group", None)
                if cpu_group is not None:
                    gathered: list[typing.Any] = [None] * tp_world
                    torch.distributed.all_gather_object(
                        gathered,
                        getattr(self, "_loop_tp_signature", None),
                        group=cpu_group,
                    )
                    loop_mod.validate_tp_signatures(gathered)
            self._loop_tp_verified = True
        loop_rt = getattr(self, "loop_runtime", None)
        if loop_rt is None or loop_rt.weights_bound:
            return
        if sync_tp:
            from vllm.distributed import get_tp_group

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cpu_group = getattr(get_tp_group(), "cpu_group", None)
            if cpu_group is not None:
                torch.distributed.barrier(group=cpu_group)
        msg = self.loop_runtime.bind_to_model(
            self,
            get_tensor_model_parallel_rank(),
            tp_world,
        )
        if msg:
            logger.info("%s", msg)
        if sync_tp:
            from vllm.distributed import get_tp_group

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cpu_group = getattr(get_tp_group(), "cpu_group", None)
            if cpu_group is not None:
                torch.distributed.barrier(group=cpu_group)

    def _mask_core_pass_slot_mappings(
        self,
        core_start: int,
        core_end: int,
        full_loop_rows: torch.Tensor,
        compact_loop_rows: torch.Tensor,
    ) -> list[tuple[typing.Any, torch.Tensor]]:
        if not is_forward_context_available():
            return []
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, list):
            attn_metadata = attn_metadata[dbo_current_ubatch_id()]
        if not isinstance(attn_metadata, dict):
            return []
        prefixes: list[str] = []
        for lid in range(core_start, core_end):
            attn = getattr(self.layers[lid], "attn", None)
            if attn is None:
                continue
            swa_layer = getattr(attn, "swa_cache_layer", None)
            if swa_layer is not None and getattr(swa_layer, "prefix", None):
                prefixes.append(swa_layer.prefix)
            indexer = getattr(attn, "indexer", None)
            if indexer is not None and getattr(indexer, "k_cache", None) is not None:
                prefixes.append(indexer.k_cache.prefix)
            if getattr(attn, "compress_ratio", 0) and getattr(attn, "prefix", None):
                prefixes.append(attn.prefix)

        saved: list[tuple[typing.Any, torch.Tensor]] = []
        seen_objs: set[int] = set()
        masked_cache: dict[tuple[int, tuple[int, ...], int], torch.Tensor] = {}

        def _apply_mask(target: typing.Any, rows_mask: torch.Tensor) -> None:
            if target is None or id(target) in seen_objs:
                return
            orig_slots = getattr(target, "slot_mapping", None)
            if not isinstance(orig_slots, torch.Tensor):
                return
            seen_objs.add(id(target))
            saved.append((target, orig_slots))
            cache_key = (
                int(orig_slots.data_ptr()),
                tuple(orig_slots.shape),
                int(rows_mask.shape[0]),
            )
            masked = masked_cache.get(cache_key)
            if masked is None:
                masked = tilelang_loop.loop_mask_slots(orig_slots, rows_mask)
                masked_cache[cache_key] = masked
            target.slot_mapping = masked

        for prefix in prefixes:
            meta = attn_metadata.get(prefix)
            if meta is None:
                continue
            dec = getattr(meta, "decoder", None)
            if dec is not None:
                _apply_mask(meta, full_loop_rows)
                _apply_mask(dec, compact_loop_rows)
            else:
                _apply_mask(meta, compact_loop_rows)
        return saved

    @staticmethod
    def _get_layer_fused_experts(layer: nn.Module) -> typing.Any:
        experts = getattr(getattr(layer, "ffn", None), "experts", None)
        routed = getattr(experts, "routed_experts", None) or experts
        qm = getattr(routed, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None)
        impl = getattr(mk, "impl", mk)
        return getattr(impl, "fused_experts", None) or getattr(
            mk, "fused_experts", None
        )

    def _graph_out(self, index: int | None, rows: int) -> torch.Tensor | None:
        """Rows of a captured forward's output buffer (``index`` None: the hidden
        states, else that auxiliary layer's), or None outside capture."""
        if self._graph_outputs is None or not torch.cuda.is_current_stream_capturing():
            return None
        hidden, aux = self._graph_outputs
        buffer = hidden if index is None else aux[index]
        return buffer[:rows] if rows <= buffer.shape[0] else None

    def register_engram_hashes(self) -> None:
        """The step's disk Engram row IDs, ``prepared_engram_hashes`` [max_tokens,
        layers, 24]: a view of a layer-major buffer whose planes are the local disk
        Engram layers' own IDs, the hash writing them (and the live token count) in
        place for every layer's reader and gather."""
        caps = self.engram_layout.caps[0]
        planes = torch.full(
            (len(self.engram_layout.layer_ids), caps.max_tokens, 24),
            -1,
            dtype=torch.int64,
            device=caps.device,
        )
        self.register_buffer(
            "prepared_engram_hashes", planes.permute(1, 0, 2), persistent=False
        )
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            engram = getattr(layer, "engram", None)
            if engram is not None:
                engram.embed_tokens.share_hashes(
                    planes[engram.layer_hash_index], self.engram_hash.num_tokens
                )

    def prepare_disk_engram(
        self, input_ids, query_start_loc, lookback_token_ids, early=None
    ):
        """Hash this step's tokens and queue each disk Engram table's rows; each
        Engram layer's forward gathers them. ``early`` ([tokens, layers, 24] int64 on
        the host, or None) holds the row IDs the host hashed for the tokens it knows,
        ``host_hash.UNKNOWN`` elsewhere: the reader reads those rows before the GPU
        reaches the step."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Disk Engram preparation must run outside compile/capture"
            )
        engrams = tuple(
            layer.engram
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if getattr(layer, "engram", None) is not None
        )
        self._pending_engram_stage = None
        if self.engram_hash is None:
            raise RuntimeError("Disk Engram requires initialized hash state")
        tokens = input_ids.shape[0]
        # Each layer's IDs land in its own plane; the hash finds the image sentinel
        # in the ids itself.
        self.engram_hash.run_native(
            input_ids,
            query_start_loc,
            lookback_token_ids,
            self.prepared_engram_hashes[:tokens],
        )
        stream = torch.cuda.current_stream()
        if isinstance(early, tuple) and len(early) == 2 and len(engrams) == 2:
            early_0, early_1_or_fn = early
            early_has_unknown = bool((early_0 == host_hash.UNKNOWN).any())
            if not early_has_unknown and (
                engrams[0].layer_hash_index == 0 and engrams[1].layer_hash_index == 1
            ):
                engrams[0].stage_rows(tokens, stream, early_0)
                if callable(early_1_or_fn):

                    def _stage_remaining() -> None:
                        engrams[1].stage_rows(
                            tokens, torch.cuda.current_stream(), early_1_or_fn()
                        )

                    self._pending_engram_stage = _stage_remaining
                    return
                if not bool((early_1_or_fn == host_hash.UNKNOWN).any()):
                    engrams[1].stage_rows(tokens, stream, early_1_or_fn)
                    return
            early_1 = early_1_or_fn() if callable(early_1_or_fn) else early_1_or_fn
            by_layer = (early_0, early_1)
            for engram in engrams:
                engram.stage_rows(
                    tokens,
                    stream,
                    by_layer[engram.layer_hash_index],
                )
            return
        if isinstance(early, tuple) and len(early) == 2:
            early_0, early_1_or_fn = early
            for engram in engrams:
                idx = engram.layer_hash_index
                layer_early = (
                    early_0
                    if idx == 0
                    else (early_1_or_fn() if callable(early_1_or_fn) else early_1_or_fn)
                )
                engram.stage_rows(tokens, stream, layer_early)
            return
        for engram in engrams:
            engram.stage_rows(
                tokens,
                stream,
                None if early is None else early[:, engram.layer_hash_index],
            )

    def prepare_dummy_engram(self, num_tokens):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Disk Engram preparation must run outside compile/capture"
            )
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        self.prepared_engram_hashes.fill_(-1)
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if getattr(layer, "engram", None) is not None:
                layer.engram.prepare_dummy_output(num_tokens)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # PP intermediate tensors carry the multi-stream hidden_states
        # of shape (num_tokens, hc_mult, hidden_size) — V4 expands the
        # token embedding to hc_mult streams before the first decoder
        # layer and keeps that shape until the final hc collapse — plus the
        # (num_tokens, hc_mult) pre-mix the next rank's first layer needs
        # for its attention collapse.
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
                "pre_mix": torch.zeros(
                    (batch_size, self.hc_mult),
                    dtype=torch.float32,
                    device=device,
                ),
            }
        )

    def declare_kernels(self) -> None:
        """Declare the TileLang kernels the forward reaches outside its modules: the
        rank-order sum and the NCCL all-gathers' concatenation of the TP group's
        collectives, prefill SP's pad-row zeros, the L2 prefetch and the last
        collapse's sink-column variant."""
        from spark_ds41.tilelang import collectives, columns, prepare
        from spark_ds41.tilelang.mhc import TileKernelsMHC

        # The last collapse with the sink detector's column (forward).
        collapse = (
            TileKernelsMHC.collapse_column_calls(
                self.config.hidden_size, self._sink_column, self.rms_norm_eps
            )
            if self._sink_columns is not None
            else []
        )
        def _warm_model_runtime() -> None:
            if l2_prefetch.ENABLED and not self._l2pf_ready:
                self._build_l2_prefetch()
            if self.prefill_sp_min_rows and torch.cuda.is_available():
                first_param = next(self.parameters(), None)
                if first_param is not None and first_param.is_cuda:
                    sp_prefill._side_stream(first_param.device)

        prepare.declare(
            lambda: [
                *collectives.rank_order_sum_calls(),
                *collectives.rank_rows_calls(),
                # Prefill SP's and the rank-order all-reduce's pad rows.
                prepare.call(columns.zero_packs_kernel),
                *l2_prefetch.kernel_calls(),
                *collapse,
            ],
            warm=_warm_model_runtime,
        )

    def _build_l2_prefetch(self) -> None:
        layers = list(islice(self.layers, self.start_layer, self.end_layer))
        self._l2pf_ready = build_l2_prefetch_plans(layers, self.start_layer)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        sp = None
        # With CED the encoder layers (before ced_decoder_start) still run on
        # every row; the boundary gathers global KV latents and compact carries.
        sp_layers_available = ced_indices is None or (
            self.ced_decoder_start is not None
            and self.start_layer < self.ced_decoder_start
        )
        if self.prefill_sp_min_rows and sp_layers_available:
            sp = sp_prefill.plan_rows(
                positions.shape[0],
                self.prefill_sp_min_rows,
                get_tensor_model_parallel_world_size(),
                get_tensor_model_parallel_rank(),
                unreduced=self.prefill_sp_unreduced,
            )
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = (
                    inputs_embeds if sp is None else sp.local_slice(inputs_embeds)
                )
            elif sp is not None:
                # One vocabulary shard owns each token: the reduce-scatter is
                # exact and leaves this rank's rows.
                hidden_states = self.embed_tokens.forward_reduce_scatter(
                    input_ids, sp.padded_rows
                )
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if sp is not None:
                hidden_states = sp.local_slice(hidden_states)

        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if self.disk_engram and input_ids is not None:
            engram_hashes = self.prepared_engram_hashes[: input_ids.shape[0]]
            # The gate takes the ids: the image sentinel's rows pass.
            engram_mask = input_ids
        elif self.engram_hash is not None and input_ids is not None:
            attn_metadata = (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict):
                swa_metadata = attn_metadata[self.engram_swa_prefix]
                query_start_loc = swa_metadata.query_start_loc
                if lookback_token_ids is None:
                    raise ValueError(
                        "V4.1 Engram requires accepted-only lookback_token_ids"
                    )
            else:
                # Profiling must exercise the same native hash/lookup/projection
                # and gate kernels, not silently omit the Engram layers.
                query_start_loc = torch.zeros(
                    2, dtype=torch.int32, device=input_ids.device
                )
                query_start_loc[1] = input_ids.shape[0]
                lookback_token_ids = input_ids.new_full((1, 3), -1)
            engram_mask = input_ids
            engram_hashes = self.prepared_engram_hashes[: input_ids.shape[0]]
            self.engram_hash.run_native(
                input_ids,
                query_start_loc,
                lookback_token_ids,
                engram_hashes,
            )
            for layer in islice(self.layers, self.start_layer, self.end_layer):
                engram = getattr(layer, "engram", None)
                if engram is not None:
                    engram.prepare_embeddings(engram_hashes[:, engram.layer_hash_index])

        full_num_tokens = positions.shape[0]
        l2_prefetch.maybe_reset_persisting_l2(full_num_tokens)
        # GLP steering's row marks for the rows the layers hold: this rank's under
        # sequence parallelism, the decoder's once CED compacts the step.
        steer_rows: torch.Tensor | None = None
        if self.glp is not None:
            steer_rows = self.glp.step_rows(full_num_tokens)
            if sp is not None:
                steer_rows = sp.local_slice(steer_rows)

        residual, post_mix, res_mix = None, None, None
        pre_mix: torch.Tensor | None = None
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
            if sp is not None:
                pre_mix = sp.local_slice(pre_mix)
        decoder_compacted = False
        if (
            ced_indices is not None
            and self.ced_decoder_start is not None
            and self.start_layer > self.ced_decoder_start
        ):
            # Pipeline transport keeps its original full-row ABI. A decoder
            # stage gathers only the rows materialized by the preceding stage.
            hidden_states = gather_rows(hidden_states, ced_indices)
            pre_mix = gather_rows(pre_mix, ced_indices)
            positions = gather_rows(positions, ced_indices)
            if input_ids is not None:
                input_ids = gather_rows(input_ids, ced_indices)
            if steer_rows is not None:
                steer_rows = gather_rows(
                    self.glp.step_rows(full_num_tokens), ced_indices
                )
            decoder_compacted = True
        aux_hidden_states: list[torch.Tensor] = []
        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call
        pending_aux_out: torch.Tensor | None = None
        if l2_prefetch.ENABLED and not self._l2pf_ready:
            self._build_l2_prefetch()
        encoder_only = (
            getattr(self, "_ced_encoder_only", False)
            and get_pp_group().is_last_rank
            and not torch.cuda.is_current_stream_capturing()
        )
        first_layer = (
            self.layers[self.start_layer] if self.start_layer < self.end_layer else None
        )
        use_async_sinkhorn = bool(
            first_layer is not None
            and getattr(
                getattr(first_layer, "mhc", None), "supports_async_sinkhorn", False
            )
        )
        ced_boundary_event = None
        raw_boundary_sync = os.environ.get("VLLM_DS41_CED_BOUNDARY_SYNC", "1").strip()
        if raw_boundary_sync and raw_boundary_sync != "0":
            min_boundary_tokens = (
                2048
                if raw_boundary_sync.lower() in ("1", "true", "yes", "on")
                else max(1, int(raw_boundary_sync))
            )
            if (
                full_num_tokens >= min_boundary_tokens
                and not encoder_only
                and positions.is_cuda
                and self.ced_decoder_start is not None
                and self.start_layer <= self.ced_decoder_start - 2
                and self.ced_decoder_start < self.end_layer
                and not torch.cuda.is_current_stream_capturing()
            ):
                ced_boundary_event = getattr(self, "_ced_boundary_event", None)
                if ced_boundary_event is None:
                    ced_boundary_event = torch.cuda.Event(blocking=True)
                    self._ced_boundary_event = ced_boundary_event
        suppress_l2pf = (
            l2_prefetch.ENABLED
            and full_num_tokens > l2_prefetch._l2pf._MAX_TOKENS
            and not torch.cuda.is_current_stream_capturing()
        )
        if suppress_l2pf:
            l2_prefetch.maybe_reset_persisting_l2(full_num_tokens)
        with (
            kernels.async_sinkhorn(use_async_sinkhorn),
            l2_prefetch.suppress_for_step(suppress_l2pf),
            (
                sp_prefill.screen(self._ced_final_rows)
                if "study" in _COLD and getattr(self, "_ced_narrow", False)
                else nullcontext()
            ),
        ):
            loop_rt = getattr(self, "loop_runtime", None)
            if loop_rt is None or not loop_rt.step_active:
                count_routes = (
                    ("count" in _COLD or "count_all" in _COLD) and getattr(self, "_ced_narrow", False)
                    and self._ced_final_rows == PROMPT_REPLAY.standard_tokens
                    and not getattr(self, "_routes_counted", False)
                )
                if count_routes:
                    self._routes_counted = True
                timing = count_routes or ("trace" in _COLD and getattr(self, "_ced_narrow", False))
                detailed = "stages" in _COLD and getattr(self, "_ced_narrow", False)
                if detailed:
                    from time import perf_counter_ns
                    from spark_ds41.tilelang import moe as trace_moe
                    stamps = []
                    def stamp(label):
                        event = torch.cuda.Event(enable_timing=True)
                        event.record()
                        stamps.append((idx, label, event, perf_counter_ns()))
                    idx = -1
                    stamp("begin")
                    trace_moe._PHASE = stamp
                    if "waits" in _COLD:
                        sp_prefill._wait_tick = stamp
                if timing:
                    from spark_ds41.tilelang import moe as trace_moe
                    trace_moe._TIMING = []
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(41)]
                    events[0].record()
                layer = None
                for idx, layer in enumerate(
                    islice(self.layers, self.start_layer, self.end_layer),
                    start=self.start_layer,
                ):
                    if (
                        decoder_compacted and getattr(self, "_ced_narrow", False)
                        and ("line" in _COLD or idx == self.ced_decoder_start + 1
                             or idx in self.config.index_source_layer_ids)
                    ):
                        # Partition once after the boundary. Regroup only
                        # when the next layer needs a shorter suffix.
                        first = idx == self.ced_decoder_start + 1
                        before = positions.shape[0]
                        width = before if first and "line" not in _COLD else replay_width(
                            before, self.end_layer - idx, self.config.sliding_window
                        )
                        if (first and sp is None) or width < before:
                            if residual is not None and residual.is_cuda:
                                kernels.wait_sinkhorn(residual.device)
                            old_sp = sp
                            if width < before:
                                from .ced import narrow_metadata
                                narrow_metadata(
                                    get_forward_context(), width,
                                    new_source=idx in self.config.index_source_layer_ids
                                )
                                positions = positions[-width:]
                                if input_ids is not None:
                                    input_ids = input_ids[-width:]
                                ced_indices = ced_indices[-width:]
                            sp = sp_prefill.plan_rows(
                                width, self.prefill_sp_min_rows,
                                get_tensor_model_parallel_world_size(),
                                get_tensor_model_parallel_rank(),
                                unreduced=self.prefill_sp_unreduced,
                            )
                            def take_rows(t):
                                return t[-width:] if sp is None else sp.local_slice(t[-width:])
                            fields = (hidden_states, residual, post_mix, res_mix, pre_mix)
                            if "move" in _COLD and old_sp is not None and sp is not None:
                                from .ced import transfer_suffix
                                fields = transfer_suffix(old_sp, sp, *fields)
                            else:
                                if old_sp is not None:
                                    fields = old_sp.gather_many(*fields)
                                fields = tuple(take_rows(t) for t in fields)
                            hidden_states, residual, post_mix, res_mix, pre_mix = fields
                            del fields
                            if steer_rows is not None:
                                steer_rows = take_rows(gather_rows(self.glp.step_rows(full_num_tokens), ced_indices))
                            if pending_aux_out is not None:
                                n_out = width if sp is None else sp.local_rows
                                pending_aux_out = pending_aux_out.new_empty((n_out, self.config.hidden_size))
                            if first and not getattr(self, "_reported_narrow", False):
                                logger.info("CED distributed rows=%d local=%d", width, sp.local_rows if sp else width)
                                self._reported_narrow = True
                    query_sp = None
                    if (
                        decoder_compacted and getattr(self, "_ced_narrow", False)
                        and ("line" in _COLD or "mask" in _COLD)
                    ):
                        # Attention still writes this layer's full KV. On the
                        # per-layer plan, route precisely the suffix that survives
                        # the next trim, retaining every auxiliary output row.
                        width = positions.shape[0]
                        next_layer = idx
                        if (
                            "line" in _COLD
                            and idx + 1 not in self.aux_hidden_state_layers
                            and "count_all" not in _COLD  # Unpruned diagnostic control.
                        ):
                            next_layer += 1
                        keep = replay_width(
                            width, self.end_layer - next_layer, self.config.sliding_window
                        )
                        ctx = get_forward_context()
                        ctx._ds41_ced_routing_masks = None
                        if keep < width:
                            from spark_ds41.tilelang.router import _ced_routing_mask
                            valid = _ced_routing_mask(ctx, width, True)
                            if (
                                "suffix" in _COLD and "line" in _COLD
                                and sp is not None and sp.world_size == 4 and sp.unreduced
                                and pending_aux_out is None
                                and not layer.attn._dsv41_lora_active
                                and not getattr(getattr(self, "loop_runtime", None), "step_active", False)
                                and layer.attn._tilelang().mla.kernel_for(keep) == "extend"
                            ):
                                query_sp = sp_prefill.plan_rows(
                                    keep, self.prefill_sp_min_rows, sp.world_size, sp.rank,
                                    unreduced=sp.unreduced,
                                )
                            if query_sp is not None:
                                ctx._ds41_ced_routing_masks = {keep: valid[-keep:]}
                                if steer_rows is not None:
                                    steer_rows = query_sp.local_slice(gather_rows(
                                        self.glp.step_rows(full_num_tokens), ced_indices[-keep:]
                                    ))
                            else:
                                valid = valid.clone()
                                valid[:width-keep].zero_()
                                ctx._ds41_ced_routing_masks = {width: valid}
                    boundary_indices = ced_indices if idx == self.ced_decoder_start else None
                    boundary_encoder_only = boundary_indices is not None and encoder_only
                    retain_partition = (
                        "stay" in _COLD and getattr(self, "_ced_narrow", False)
                        and sp is not None and boundary_indices is not None
                        and not boundary_encoder_only and pending_aux_out is None
                        and boundary_indices.numel() == sp.num_tokens
                    )
                    tail_sp = None
                    tail_rows = 0
                    if (
                        "edge" in _COLD and boundary_indices is not None
                        and not boundary_encoder_only and getattr(self, "_ced_narrow", False)
                        and sp is not None and pending_aux_out is None
                        and can_ring_tail(sp, self._ced_final_rows, boundary_indices.numel())
                        and sp_prefill._tp_pynccl_comm() is not None
                    ):
                        tail_rows = self._ced_final_rows
                        tail_sp = sp_prefill.plan_rows(
                            boundary_indices.numel(), self.prefill_sp_min_rows, sp.world_size, sp.rank,
                            unreduced=self.prefill_sp_unreduced,
                        )
                        if tail_sp is not None and not getattr(self, "_reported_edge", False):
                            logger.info("CED ring tail rows=%d selected=%d", tail_rows, tail_sp.num_tokens)
                            self._reported_edge = True
                    if boundary_indices is not None and (retain_partition or tail_sp is not None):
                        get_forward_context()._ced_reassign_candidates = True
                    if (
                        sp is not None and not retain_partition and tail_sp is None
                        and boundary_indices is not None
                        and not boundary_encoder_only
                        and not layer.attn.ced_sp_saves_bytes(
                            sp, boundary_indices.numel(), layer.hc_mult
                        )
                    ):
                        # Dense replay or a replicated compressor can erase the payload
                        # saving. Include the narrow projection gather before choosing SP.
                        if residual is not None and residual.is_cuda:
                            kernels.wait_sinkhorn(residual.device)
                        hidden_states, residual, post_mix, res_mix, pre_mix = (
                            None if t is None else sp.gather(t)
                            for t in (hidden_states, residual, post_mix, res_mix, pre_mix)
                        )
                        sp = None
                    ced_positions = (
                        gather_rows(positions, boundary_indices)
                        if boundary_indices is not None and not boundary_encoder_only
                        else None
                    )
                    ced_input_ids = (
                        gather_rows(input_ids, boundary_indices)
                        if boundary_indices is not None
                        and not boundary_encoder_only
                        and input_ids is not None
                        else None
                    )
                    if boundary_indices is not None and steer_rows is not None:
                        steer_rows = gather_rows(
                            self.glp.step_rows(full_num_tokens), boundary_indices
                        )
                        if tail_sp is not None:
                            steer_rows = tail_sp.local_slice(steer_rows)
                        elif retain_partition:
                            steer_rows = sp.local_slice(steer_rows)
                    if detailed:
                        layer.attn._stage_event = stamp
                        stamp("move")
                    carry = [residual, res_mix, post_mix, pre_mix, hidden_states]
                    hidden_states = pre_mix = post_mix = res_mix = residual = None
                    hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                        carry,
                        positions,
                        input_ids,
                        None,
                        None,
                        None,
                        None,
                        engram_hashes,
                        engram_mask,
                        ced_indices=boundary_indices,
                        sp_rows=sp,
                        ced_positions=ced_positions,
                        ced_input_ids=ced_input_ids,
                        aux_out=pending_aux_out,
                        glp=self.glp,
                        layer_idx=idx,
                        steer_rows=steer_rows,
                        encoder_only=boundary_encoder_only,
                        retain_partition=retain_partition,
                        tail_sp=tail_sp,
                        tail_rows=tail_rows,
                        query_sp=query_sp,
                    )
                    if query_sp is not None:
                        # Commit exactly the metadata change the next iteration
                        # would make. Never advance the index source twice.
                        from .ced import narrow_metadata
                        assert pending_aux_out is None and boundary_indices is None
                        sp = query_sp
                        width = sp.num_tokens
                        narrow_metadata(
                            get_forward_context(), width, new_source=idx + 1 in self.config.index_source_layer_ids
                        )
                        positions = positions[-width:]
                        ced_indices = ced_indices[-width:]
                        if input_ids is not None:
                            input_ids = input_ids[-width:]
                        if not getattr(self, "_reported_query_suffix", False):
                            logger.info("CED query suffix layer=%d rows=%d kept=%d", idx, valid.numel(), width)
                            self._reported_query_suffix = True
                    if getattr(layer, "engram", None) is not None:
                        if self._pending_engram_stage is not None:
                            stage_fn = self._pending_engram_stage
                            self._pending_engram_stage = None
                            stage_fn()
                        elif (
                            getattr(layer.engram, "layer_hash_index", 0) == 1
                            and self._pending_engram_prefetch is not None
                        ):
                            prefetch_fn = self._pending_engram_prefetch
                            self._pending_engram_prefetch = None
                            prefetch_fn()
                    if boundary_indices is not None and not retain_partition:
                        sp = tail_sp
                    if pending_aux_out is not None:
                        aux_hidden_state = pending_aux_out
                        pending_aux_out = None
                        if sp is not None:
                            aux_hidden_state = sp.gather(aux_hidden_state)
                        if decoder_compacted:
                            aux_hidden_state = scatter_rows(
                                aux_hidden_state, ced_indices, full_num_tokens
                            )
                        aux_hidden_states.append(aux_hidden_state)
                    if boundary_encoder_only:
                        l2_prefetch.join()
                        if self._sink_columns is not None:
                            from spark_ds41.tilelang import columns as columns_mod

                            columns_mod.zero_(self._sink_columns[:full_num_tokens])
                        zeros = getattr(self, "_encoder_only_zeros", None)
                        if (
                            zeros is None
                            or zeros.shape[0] < full_num_tokens
                            or zeros.device != positions.device
                        ):
                            cap = max(
                                full_num_tokens,
                                getattr(self, "_max_num_batched_tokens", full_num_tokens),
                            )
                            zeros = torch.zeros(
                                (cap, self.config.hidden_size),
                                dtype=layer.attn_norm.weight.dtype,
                                device=positions.device,
                            )
                            self._encoder_only_zeros = zeros
                        out_hidden = zeros[:full_num_tokens]
                        self._pending_engram_stage = None
                        self._pending_engram_prefetch = None
                        if len(self.aux_hidden_state_layers) > 0:
                            return out_hidden, [
                                out_hidden for _ in self.aux_hidden_state_layers
                            ]
                        return out_hidden
                    if boundary_indices is not None:
                        assert ced_positions is not None
                        positions = ced_positions
                        input_ids = ced_input_ids
                        decoder_compacted = True
                    if self.glp is not None:
                        glp_layers = getattr(self.glp, "layers", None)
                        if glp_layers is None or idx in glp_layers:
                            if residual is not None and residual.is_cuda:
                                kernels.wait_sinkhorn(residual.device)
                            self.glp.steer(
                                idx, hidden_states, residual, post_mix, res_mix, steer_rows
                            )
                    if idx + 1 in self.aux_hidden_state_layers:
                        # Reconstruct the aux hidden state for draft models
                        aux_out = (
                            self._graph_out(
                                getattr(self, "_aux_slot_base_cached", 0) + len(aux_hidden_states),
                                full_num_tokens,
                            )
                            if sp is None and not decoder_compacted
                            else None
                        )
                        next_layer = (
                            self.layers[idx + 1] if idx + 1 < self.end_layer else None
                        )
                        can_fuse_into_next_pre = (
                            next_layer is not None
                            and getattr(next_layer.mhc, "supports_fused_aux", False)
                            and (
                                getattr(next_layer, "engram", None) is None
                                or engram_hashes is None
                            )
                            and (
                                ced_indices is None
                                or idx + 1 != self.ced_decoder_start
                            )
                        )
                        if can_fuse_into_next_pre:
                            if aux_out is None:
                                aux_out = torch.empty(
                                    (residual.shape[0], self.config.hidden_size),
                                    dtype=residual.dtype,
                                    device=residual.device,
                                )
                            pending_aux_out = aux_out
                        else:
                            if idx + 1 != self.end_layer and callable(
                                getattr(layer.mhc, "post_collapse", None)
                            ):
                                aux_hidden_state = layer.mhc.post_collapse(
                                    hidden_states, residual, post_mix, res_mix, out=aux_out
                                )
                            else:
                                aux_recon = layer.mhc.post(
                                    hidden_states, residual, post_mix, res_mix
                                )
                                aux_hidden_state = (
                                    layer.mhc.collapse(aux_recon)
                                    if aux_out is None
                                    else layer.mhc.collapse(aux_recon, out=aux_out)
                                )
                                if idx + 1 == self.end_layer:
                                    final_aux_recon = aux_recon
                                del aux_recon
                            if sp is not None:
                                aux_hidden_state = sp.gather(aux_hidden_state)
                            if decoder_compacted:
                                aux_hidden_state = scatter_rows(
                                    aux_hidden_state, ced_indices, full_num_tokens
                                )
                            aux_hidden_states.append(aux_hidden_state)
                    if detailed:
                        stamp("tail")
                        del layer.attn._stage_event
                    if timing:
                        events[idx+1].record()
                    if ced_boundary_event is not None:
                        if idx == self.ced_decoder_start - 2:
                            ced_boundary_event.record()
                        elif idx == self.ced_decoder_start - 1:
                            # Drain through encoder layer N-2 before launching the
                            # decoder layers, L2 prefetch, and sampling tail so the
                            # CUDA launch queue does not overflow during a long
                            # prefill/mixed chunk. Layer N-1 stays queued on the GPU
                            # to hide the remaining host launch latency.
                            with gpu_sync_allowed():
                                ced_boundary_event.synchronize()
                if detailed:
                    trace_moe._PHASE = None
                    if "waits" in _COLD:
                        sp_prefill._wait_tick = None
                    with gpu_sync_allowed():
                        stamps[-1][2].synchronize()
                        lines = [[] for _ in range(40)]
                        for prev, cur in zip(stamps, stamps[1:]):
                            i, label, event, cpu = cur
                            gpu_us = prev[2].elapsed_time(event) * 1000
                            lines[i].append(f"{label}={gpu_us:.2f},{(cpu-prev[3])/1000:.2f}")
                        for i, line in enumerate(lines):
                            logger.info("C82STAGE %d %d %d %s", full_num_tokens,
                                        get_tensor_model_parallel_rank(), i, " ".join(line))
                if timing:
                    records = trace_moe._TIMING
                    trace_moe._TIMING = None
                    with gpu_sync_allowed():
                        events[-1].synchronize()
                        for i, (n, tile, ids, begin, end) in enumerate(records):
                            data = ids.long().flatten().cpu()
                            counts = torch.bincount(data[data >= 0], minlength=384)
                            num = int((counts > 0).sum())
                            blocks = int(((counts + tile - 1) // tile).sum())
                            if count_routes:
                                logger.info("C82ROUTES %d %d %d %d %d %d", i, n, tile,
                                            int(counts.sum()), blocks, num)
                            logger.info(
                                "C82TRACE %d %d %d %d %d %d %.4f %.4f", full_num_tokens,
                                i, n, tile, num, blocks, begin.elapsed_time(end),
                                events[i].elapsed_time(events[i+1]) if i < 40 else -1.0,
                            )
            else:
                if not self.loop_runtime.weights_bound:
                    self.bind_loop_weights()
                lcfg = self.loop_runtime.cfg
                lbundle = self.loop_runtime.bundle
                core_start = lbundle.core_start
                core_end = lbundle.core_end
                coda_end = int(lbundle.coda_end or core_end)
                full_loop_rows = self.loop_runtime.step_rows(full_num_tokens)
                loop_rows = (
                    gather_rows(full_loop_rows, ced_indices)
                    if decoder_compacted and ced_indices is not None
                    else full_loop_rows
                )
                layer = None

                def _run_layer_block(
                    layer_ids: range,
                    h_in,
                    res_in,
                    pm_in,
                    rm_in,
                    pre_in,
                    *,
                    allow_aux: bool,
                    stop_aux_fusion_at: tuple[int, ...] = (),
                ):
                    nonlocal sp, positions, input_ids, decoder_compacted
                    nonlocal steer_rows, loop_rows, pending_aux_out, final_aux_recon, layer
                    cur_h, cur_res, cur_pm, cur_rm, cur_pre = (
                        h_in,
                        res_in,
                        pm_in,
                        rm_in,
                        pre_in,
                    )
                    for idx in layer_ids:
                        layer = self.layers[idx]
                        boundary_indices = (
                            ced_indices if idx == self.ced_decoder_start else None
                        )
                        boundary_encoder_only = (
                            boundary_indices is not None and encoder_only
                        )
                        cand_src = getattr(layer.attn, "candidate_source_layer", -1)
                        if (
                            sp is not None
                            and not boundary_encoder_only
                            and (
                                (
                                    boundary_indices is not None
                                    and not layer.attn.ced_sp_saves_bytes(
                                        sp, boundary_indices.numel(), layer.hc_mult
                                    )
                                )
                                or (
                                    boundary_indices is None
                                    and idx in (self.ced_decoder_start, cand_src)
                                )
                            )
                        ):
                            if cur_res is not None and cur_res.is_cuda:
                                kernels.wait_sinkhorn(cur_res.device)
                            cur_h, cur_res, cur_pm, cur_rm, cur_pre = (
                                None if t is None else sp.gather(t)
                                for t in (cur_h, cur_res, cur_pm, cur_rm, cur_pre)
                            )
                            if boundary_indices is None and steer_rows is not None:
                                steer_rows = sp.gather(steer_rows)
                            sp = None
                        ced_positions = (
                            gather_rows(positions, boundary_indices)
                            if boundary_indices is not None and not boundary_encoder_only
                            else None
                        )
                        ced_input_ids = (
                            gather_rows(input_ids, boundary_indices)
                            if boundary_indices is not None
                            and not boundary_encoder_only
                            and input_ids is not None
                            else None
                        )
                        if boundary_indices is not None and not boundary_encoder_only:
                            if steer_rows is not None:
                                steer_rows = gather_rows(
                                    self.glp.step_rows(full_num_tokens),
                                    boundary_indices,
                                )
                            loop_rows = gather_rows(full_loop_rows, boundary_indices)
                            self.loop_runtime._active_rows = loop_rows
                        carry = [cur_res, cur_rm, cur_pm, cur_pre, cur_h]
                        cur_h = cur_pre = cur_pm = cur_rm = cur_res = None
                        cur_h, cur_res, cur_pm, cur_rm, cur_pre = layer(
                            carry,
                            positions,
                            input_ids,
                            None,
                            None,
                            None,
                            None,
                            engram_hashes,
                            engram_mask,
                            ced_indices=boundary_indices,
                            sp_rows=sp,
                            ced_positions=ced_positions,
                            ced_input_ids=ced_input_ids,
                            aux_out=pending_aux_out if allow_aux else None,
                            glp=self.glp,
                            layer_idx=idx,
                            steer_rows=steer_rows,
                            encoder_only=boundary_encoder_only,
                        )
                        if getattr(layer, "engram", None) is not None:
                            if self._pending_engram_stage is not None:
                                stage_fn = self._pending_engram_stage
                                self._pending_engram_stage = None
                                stage_fn()
                            elif (
                                getattr(layer.engram, "layer_hash_index", 0) == 1
                                and self._pending_engram_prefetch is not None
                            ):
                                prefetch_fn = self._pending_engram_prefetch
                                self._pending_engram_prefetch = None
                                prefetch_fn()
                        if boundary_indices is not None:
                            sp = None
                        if allow_aux and pending_aux_out is not None:
                            aux_hidden_state = pending_aux_out
                            pending_aux_out = None
                            if sp is not None:
                                aux_hidden_state = sp.gather(aux_hidden_state)
                            if decoder_compacted:
                                aux_hidden_state = scatter_rows(
                                    aux_hidden_state, ced_indices, full_num_tokens
                                )
                            aux_hidden_states.append(aux_hidden_state)
                        if boundary_encoder_only:
                            return (None, None, None, None, None, True)
                        if boundary_indices is not None:
                            assert ced_positions is not None
                            positions = ced_positions
                            input_ids = ced_input_ids
                            decoder_compacted = True
                        if self.glp is not None:
                            glp_layers = getattr(self.glp, "layers", None)
                            if glp_layers is None or idx in glp_layers:
                                if cur_res is not None and cur_res.is_cuda:
                                    kernels.wait_sinkhorn(cur_res.device)
                                self.glp.steer(
                                    idx, cur_h, cur_res, cur_pm, cur_rm, steer_rows
                                )
                        if allow_aux and idx + 1 in self.aux_hidden_state_layers:
                            aux_out = (
                                self._graph_out(
                                    getattr(self, "_aux_slot_base_cached", 0)
                                    + len(aux_hidden_states),
                                    full_num_tokens,
                                )
                                if sp is None and not decoder_compacted
                                else None
                            )
                            next_layer = (
                                self.layers[idx + 1]
                                if idx + 1 < self.end_layer
                                else None
                            )
                            can_fuse_into_next_pre = (
                                next_layer is not None
                                and (idx + 1) not in stop_aux_fusion_at
                                and getattr(next_layer.mhc, "supports_fused_aux", False)
                                and (
                                    getattr(next_layer, "engram", None) is None
                                    or engram_hashes is None
                                )
                                and (
                                    ced_indices is None
                                    or idx + 1 != self.ced_decoder_start
                                )
                            )
                            if can_fuse_into_next_pre:
                                if aux_out is None:
                                    aux_out = torch.empty(
                                        (cur_res.shape[0], self.config.hidden_size),
                                        dtype=cur_res.dtype,
                                        device=cur_res.device,
                                    )
                                pending_aux_out = aux_out
                            else:
                                if idx + 1 != self.end_layer and callable(
                                    getattr(layer.mhc, "post_collapse", None)
                                ):
                                    aux_hidden_state = layer.mhc.post_collapse(
                                        cur_h, cur_res, cur_pm, cur_rm, out=aux_out
                                    )
                                else:
                                    aux_recon = layer.mhc.post(
                                        cur_h, cur_res, cur_pm, cur_rm
                                    )
                                    aux_hidden_state = (
                                        layer.mhc.collapse(aux_recon)
                                        if aux_out is None
                                        else layer.mhc.collapse(aux_recon, out=aux_out)
                                    )
                                    if idx + 1 == self.end_layer:
                                        final_aux_recon = aux_recon
                                    del aux_recon
                                if sp is not None:
                                    aux_hidden_state = sp.gather(aux_hidden_state)
                                if decoder_compacted:
                                    aux_hidden_state = scatter_rows(
                                        aux_hidden_state, ced_indices, full_num_tokens
                                    )
                                aux_hidden_states.append(aux_hidden_state)
                        if ced_boundary_event is not None:
                            if idx == self.ced_decoder_start - 2:
                                ced_boundary_event.record()
                            elif idx == self.ced_decoder_start - 1:
                                with gpu_sync_allowed():
                                    ced_boundary_event.synchronize()
                    return (cur_h, cur_res, cur_pm, cur_rm, cur_pre, False)

                self.loop_runtime._active_rows = loop_rows
                try:
                    # 1. Prelude: [start_layer, core_start), stock.
                    stop_boundaries = (
                        (core_start,)
                        if self.loop_runtime.is_1pass_anchor
                        else (core_start, core_end)
                    )
                    (
                        hidden_states,
                        residual,
                        post_mix,
                        res_mix,
                        pre_mix,
                        early_enc_only,
                    ) = _run_layer_block(
                        range(self.start_layer, core_start),
                        hidden_states,
                        residual,
                        post_mix,
                        res_mix,
                        pre_mix,
                        allow_aux=True,
                        stop_aux_fusion_at=stop_boundaries,
                    )
                    if early_enc_only:
                        l2_prefetch.join()
                        if self._sink_columns is not None:
                            from spark_ds41.tilelang import columns as columns_mod

                            columns_mod.zero_(self._sink_columns[:full_num_tokens])
                        zeros = getattr(self, "_encoder_only_zeros", None)
                        if (
                            zeros is None
                            or zeros.shape[0] < full_num_tokens
                            or zeros.device != positions.device
                        ):
                            cap = max(
                                full_num_tokens,
                                getattr(
                                    self, "_max_num_batched_tokens", full_num_tokens
                                ),
                            )
                            zeros = torch.zeros(
                                (cap, self.config.hidden_size),
                                dtype=self.layers[
                                    self.ced_decoder_start
                                ].attn_norm.weight.dtype,
                                device=positions.device,
                            )
                            self._encoder_only_zeros = zeros
                        out_hidden = zeros[:full_num_tokens]
                        self._pending_engram_stage = None
                        self._pending_engram_prefetch = None
                        if len(self.aux_hidden_state_layers) > 0:
                            return out_hidden, [
                                out_hidden for _ in self.aux_hidden_state_layers
                            ]
                        return out_hidden

                    # Ensure L24..37 always operate on full non-SP rows matching loop_rows.
                    if sp is not None:
                        if residual is not None and residual.is_cuda:
                            kernels.wait_sinkhorn(residual.device)
                        hidden_states, residual, post_mix, res_mix, pre_mix = (
                            None if t is None else sp.gather(t)
                            for t in (
                                hidden_states,
                                residual,
                                post_mix,
                                res_mix,
                                pre_mix,
                            )
                        )
                        if steer_rows is not None:
                            steer_rows = sp.gather(steer_rows)
                        sp = None

                    if residual is None:
                        anchor_h = hidden_states
                    else:
                        if residual.is_cuda:
                            kernels.wait_sinkhorn(residual.device)
                        anchor_h = self.layers[core_start - 1].mhc.post(
                            hidden_states, residual, post_mix, res_mix
                        )
                    del hidden_states, residual, post_mix, res_mix
                    anchor_pre = pre_mix

                    if self.loop_runtime.is_1pass_anchor:
                        # 1-Pass Anchor-Only: apply row-masked WorkspaceEntry (anchor_only=True)
                        # before L24, then run L24..35 (Core LoRA) + L36..37 (Coda LoRA) +
                        # L38..39 (frozen) in one pass using _base_swa_cache_layer.
                        ew = self.loop_runtime.entry_for_pass(1)
                        if not ew.is_zero:
                            anchor_h = loop_mod.entry_apply_with_weights(
                                anchor_h,
                                anchor_h,
                                ew,
                                loop_rows,
                                anchor_only=True,
                                out=anchor_h,
                            )
                        active_end = min(coda_end, self.end_layer)
                        try:
                            for lid in range(core_start, active_end):
                                loop_mod.set_layer_swa_pass(self.layers[lid], 0)
                                loop_mod.set_layer_lora_active(self.layers[lid], True)
                            for lid in range(active_end, self.end_layer):
                                loop_mod.set_layer_lora_active(self.layers[lid], False)
                            (
                                hidden_states,
                                residual,
                                post_mix,
                                res_mix,
                                pre_mix,
                                _,
                            ) = _run_layer_block(
                                range(core_start, self.end_layer),
                                anchor_h,
                                None,
                                None,
                                None,
                                anchor_pre,
                                allow_aux=True,
                            )
                        finally:
                            for lid in range(core_start, self.end_layer):
                                loop_mod.set_layer_lora_active(self.layers[lid], False)
                    else:
                        # 2-Pass (depth >= 2) recurrent core [core_start, core_end),
                        # followed by optional LoopCD and Coda [core_end, end_layer).
                        saved_topk: torch.Tensor | None = None
                        if (
                            lcfg.depth > 1
                            and self.topk_indices_buffer is not None
                            and not getattr(
                                self.layers[core_start].attn, "is_index_source", True
                            )
                        ):
                            saved_topk = self.topk_indices_buffer[
                                : positions.shape[0]
                            ].clone()

                        l35_fe = self._get_layer_fused_experts(
                            self.layers[core_end - 1]
                        )
                        saved_l35_lookahead = (
                            getattr(l35_fe, "_next_lookahead", None)
                            if l35_fe is not None
                            else None
                        )
                        is_mixed_batch = not self.loop_runtime.step_all_loop

                        s_first: torch.Tensor | None = None
                        s_prev: torch.Tensor | None = None
                        s_curr: torch.Tensor | None = None
                        s_pre_curr: torch.Tensor | None = None
                        s_pass0: torch.Tensor | None = None
                        s_pre_pass0: torch.Tensor | None = None
                        try:
                            for p in range(lcfg.depth):
                                if p > 0 and saved_topk is not None:
                                    self.topk_indices_buffer[
                                        : positions.shape[0]
                                    ].copy_(saved_topk)
                                if p == 0:
                                    pass_in = anchor_h
                                else:
                                    ew = self.loop_runtime.entry_for_pass(p)
                                    if ew.is_zero:
                                        pass_in = anchor_h
                                    else:
                                        assert s_curr is not None
                                        pass_in = loop_mod.entry_apply_with_weights(
                                            anchor_h,
                                            s_curr,
                                            ew,
                                            loop_rows,
                                            anchor_only=lcfg.anchor_only,
                                        )
                                lora_on = (p >= 1) or lbundle.control
                                is_final_pass = p == (lcfg.depth - 1)
                                if l35_fe is not None and saved_l35_lookahead is not None:
                                    l35_fe._next_lookahead = (
                                        saved_l35_lookahead if is_final_pass else None
                                    )
                                for lid in range(core_start, core_end):
                                    loop_mod.set_layer_swa_pass(self.layers[lid], p)
                                    loop_mod.set_layer_lora_active(
                                        self.layers[lid], lora_on
                                    )
                                    self.layers[lid]._skip_late_admission_record = (
                                        not is_final_pass
                                    )

                                saved_slots: list[tuple[typing.Any, torch.Tensor]] = []
                                if p >= 1 and is_mixed_batch:
                                    saved_slots = self._mask_core_pass_slot_mappings(
                                        core_start,
                                        core_end,
                                        full_loop_rows,
                                        loop_rows,
                                    )
                                try:
                                    p_x, p_res, p_post, p_rmix, p_pre, _ = (
                                        _run_layer_block(
                                            range(core_start, core_end),
                                            pass_in,
                                            None,
                                            None,
                                            None,
                                            anchor_pre,
                                            allow_aux=is_final_pass,
                                            stop_aux_fusion_at=stop_boundaries,
                                        )
                                    )
                                finally:
                                    for target_obj, orig_slots in reversed(saved_slots):
                                        target_obj.slot_mapping = orig_slots

                                if p_res is not None and p_res.is_cuda:
                                    kernels.wait_sinkhorn(p_res.device)
                                s_next = self.layers[core_end - 1].mhc.post(
                                    p_x, p_res, p_post, p_rmix
                                )
                                del p_x, p_res, p_post, p_rmix
                                if p == 0:
                                    s_first = s_next
                                    if is_mixed_batch and lcfg.depth > 1:
                                        s_pass0 = s_next.clone()
                                        assert p_pre is not None
                                        s_pre_pass0 = p_pre.clone()
                                s_prev = s_curr
                                s_curr = s_next
                                s_pre_curr = p_pre
                        finally:
                            if l35_fe is not None and saved_l35_lookahead is not None:
                                l35_fe._next_lookahead = saved_l35_lookahead
                            for lid in range(core_start, core_end):
                                loop_mod.set_layer_swa_pass(self.layers[lid], 0)
                                loop_mod.set_layer_lora_active(self.layers[lid], False)
                                self.layers[lid]._skip_late_admission_record = False

                        assert s_curr is not None and s_pre_curr is not None
                        if s_pass0 is not None and s_pre_pass0 is not None:
                            tilelang_loop.loop_restore_unmarked_rows_inplace(
                                s_curr, s_pass0, loop_rows
                            )
                            tilelang_loop.loop_restore_unmarked_rows_inplace(
                                s_pre_curr, s_pre_pass0, loop_rows
                            )

                        coda_in = s_curr
                        if lcfg.depth >= 2 and lcfg.cd_omega != 0.0:
                            ref = s_prev if lcfg.cd_ref == "prev" else s_first
                            assert ref is not None
                            coda_in = loop_mod.loop_cd(
                                coda_in, ref, lcfg.cd_omega, loop_rows
                            )

                        coda_lora_on = (lcfg.depth > 1) or lbundle.control
                        active_coda_end = min(coda_end, self.end_layer)
                        try:
                            for lid in range(core_end, active_coda_end):
                                loop_mod.set_layer_lora_active(
                                    self.layers[lid], coda_lora_on
                                )
                            for lid in range(active_coda_end, self.end_layer):
                                loop_mod.set_layer_lora_active(self.layers[lid], False)
                            (
                                hidden_states,
                                residual,
                                post_mix,
                                res_mix,
                                pre_mix,
                                _,
                            ) = _run_layer_block(
                                range(core_end, self.end_layer),
                                coda_in,
                                None,
                                None,
                                None,
                                s_pre_curr,
                                allow_aux=True,
                            )
                        finally:
                            for lid in range(core_end, self.end_layer):
                                loop_mod.set_layer_lora_active(self.layers[lid], False)
                finally:
                    self.loop_runtime._active_rows = None
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        l2_prefetch.join()
        last_rank = get_pp_group().is_last_rank
        rows_here = sp is None and not decoder_compacted
        columns: torch.Tensor | None = None
        if last_rank and self._sink_columns is not None:
            local_tokens = (
                residual.shape[0]
                if residual is not None
                else hidden_states.shape[0]
            )
            columns = (
                self._sink_columns[:full_num_tokens]
                if rows_here
                else torch.empty(
                    (local_tokens, self.hc_mult),
                    dtype=torch.float32,
                    device=residual.device
                    if residual is not None
                    else hidden_states.device,
                )
            )
        fused_final_collapse_norm = (
            layer is not None
            and last_rank
            and self.end_layer not in self.aux_hidden_state_layers
            and callable(getattr(layer.mhc, "post_collapse_norm", None))
        )
        fused_final_collapse = (
            not fused_final_collapse_norm
            and layer is not None
            and last_rank
            and self.end_layer not in self.aux_hidden_state_layers
            and self._sink_columns is None
            and callable(getattr(layer.mhc, "post_collapse", None))
        )
        out = self._graph_out(None, full_num_tokens) if last_rank and rows_here else None
        if fused_final_collapse_norm:
            hidden_states = layer.mhc.post_collapse_norm(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.norm.weight,
                self.rms_norm_eps,
                columns=columns,
                column=self._sink_column,
                out=out,
            )
            del final_aux_recon, residual, post_mix, res_mix, pre_mix
        elif fused_final_collapse:
            hidden_states = layer.mhc.post_collapse(
                hidden_states, residual, post_mix, res_mix, pre_mix
            )
            del final_aux_recon, residual, post_mix, res_mix, pre_mix
        elif layer is not None:
            # Reuse if the last layer was captured as an aux hidden state
            if self.end_layer in self.aux_hidden_state_layers:
                hidden_states = final_aux_recon
            else:
                hidden_states = layer.mhc.post(
                    hidden_states, residual, post_mix, res_mix
                )
            del final_aux_recon, residual, post_mix, res_mix

        if not last_rank:
            if sp is not None:
                hidden_states, pre_mix = sp.gather_many(hidden_states, pre_mix)
            if decoder_compacted:
                hidden_states = scatter_rows(
                    hidden_states, ced_indices, full_num_tokens
                )
                pre_mix = scatter_rows(pre_mix, ced_indices, full_num_tokens)
            tensors = {"hidden_states": hidden_states, "pre_mix": pre_mix}
            tensors.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(tensors)

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        if not fused_final_collapse_norm and not fused_final_collapse:
            hidden_states = (
                layer.mhc.collapse(hidden_states, pre_mix)
                if columns is None
                else layer.mhc.collapse(
                    hidden_states, pre_mix, columns=columns, column=self._sink_column
                )
            )
        if columns is not None and not rows_here:
            # A gather of hc_mult values per token under sequence parallelism.
            if sp is not None:
                columns = sp.gather(columns)
            if decoder_compacted:
                columns = scatter_rows(columns, ced_indices, full_num_tokens)
            self._sink_columns[:full_num_tokens].copy_(columns)
        if not fused_final_collapse_norm:
            hidden_states = (
                self.norm(hidden_states)
                if out is None
                else self.norm(hidden_states, out)
            )
        if sp is not None:
            hidden_states = sp.gather(hidden_states)
        if decoder_compacted:
            hidden_states = scatter_rows(hidden_states, ced_indices, full_num_tokens)
        if not get_pp_group().is_first_rank:
            remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
            if remote_aux:
                aux_hidden_states = remote_aux + aux_hidden_states
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # TP for attention
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_head = self.config.num_attention_heads
        n_local_head = n_head // tp_size
        attn_sink_shard_ranks = {
            f"{mod_name}.attn_sink": getattr(mod, "_attn_shard_rank", tp_rank)
            for mod_name, mod in self.named_modules()
            if hasattr(mod, "_attn_shard_rank")
        }

        # Pre-compute expert mapping ONCE and index by weight_name for O(1) lookup.
        expert_mapping = self.get_expert_mapping()
        expert_mapping_by_key: dict[str, list[tuple[str, str, int, str]]] = {}
        for mapping in expert_mapping:
            expert_mapping_by_key.setdefault(mapping[1], []).append(mapping)

        for name, loaded_weight in weights:
            if name.startswith(("vision.", "aligner.", "image_")):
                # Vision weights are loaded by the outer multimodal wrapper.
                logger.warning_once("Skipping non-text weight: %s", name)
                continue
            if ".engram.embed_tokens." in name:
                if is_pp_missing_parameter(name, self):
                    continue
                module_name, _, leaf = name.rpartition(".")
                embedding = self.get_submodule(module_name)
                loaded_params.update(
                    f"{module_name}.{loaded}"
                    for loaded in embedding.load_weights(((leaf, loaded_weight),))
                )
                continue
            if ".experts." in name:
                # E8M0 scales are stored as float8_e8m0fnu in
                # checkpoints but the MoE param is uint8. copy_()
                # would do a numeric conversion (e.g. 2^-7 → 0),
                # destroying the raw exponent bytes.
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
                for mapping in (
                    candidates if candidates is not None else expert_mapping
                ):
                    param_name, weight_name, expert_id, expert_shard_id = mapping
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    # We should ask the weight loader to return success or not
                    # here since otherwise we may skip experts with other
                    # available replicas.
                    weight_loader = typing.cast(
                        Callable[..., bool], param.weight_loader
                    )
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=expert_shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                loaded_params.add(name_mapped)
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                if is_pp_missing_parameter(name, self):
                    break
                if name not in params_dict:
                    head, _, leaf = name.rpartition(".")
                    suffixed = f"{head}.base_layer.{leaf}"
                    if suffixed in params_dict:
                        name = suffixed
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if "attn_sink" in name:
                    if is_pp_missing_parameter(name, self):
                        continue
                    sink_rank = attn_sink_shard_ranks.get(name, tp_rank)
                    sink_start = n_local_head * sink_rank
                    sink_end = n_local_head * (sink_rank + 1)
                    narrow_weight = loaded_weight[sink_start:sink_end]
                    n = narrow_weight.shape[0]
                    copy_weight(params_dict[name][:n], narrow_weight)
                    loaded_params.add(name)
                    continue
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Non-LoRA params on a LoRA-wrapped module live at
                    # ``<head>.base_layer.<leaf>``; the checkpoint is plain.
                    if name not in params_dict:
                        head, _, leaf = name.rpartition(".")
                        suffixed = f"{head}.base_layer.{leaf}"
                        if suffixed in params_dict:
                            name = suffixed
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

        return loaded_params

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
        )

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        if isinstance(layer, DeepseekV4DecoderLayer):
            broadcast = (
                layer.hc_attn_fn.detach()
                .view(-1, layer.hc_mult, layer.hidden_size)
                .sum(dim=1)
            )
            if layer.hc_attn_fn_broadcast is None:
                layer.hc_attn_fn_broadcast = broadcast
            else:
                layer.hc_attn_fn_broadcast.copy_(broadcast)

    def _iter_slot_cached_moe_layers(self):
        for layer_idx in range(self.start_layer, self.end_layer):
            layer = self.layers[layer_idx]
            ffn = getattr(layer, "ffn", None)
            runner = getattr(ffn, "experts", None)
            routed = getattr(runner, "routed_experts", None)
            qm = getattr(routed, "quant_method", None)
            if routed is not None and qm is not None and getattr(qm, "uses_meta_device", False):
                yield layer_idx, layer, routed, qm

    def _configure_expert_slot_cache(self, vllm_config: VllmConfig):
        slot_target = int(envs.VLLM_DS41_EXPERT_SLOTS)
        if slot_target == 0:
            return None
        moe_entries = list(self._iter_slot_cached_moe_layers())
        if not moe_entries:
            return None

        _, _, routed0, qm0 = moe_entries[0]
        num_experts = int(getattr(routed0, "num_experts", self.config.n_routed_experts))
        if slot_target > 0 and slot_target >= num_experts:
            return None

        from spark_ds41.expert_slots.hotlist import (
            load_expert_hotlist,
        )
        from spark_ds41.expert_slots import (
            ExpertDiskCache,
            ExpertPackMeta,
            GlobalExpertSlotPool,
            compute_uma_slot_budget,
            plan_layer_slot_budgets,
            rank_experts_by_router_bias,
        )

        meta_template = ExpertPackMeta.from_plan(
            SimpleNamespace(
                num_experts=num_experts,
                hidden=int(qm0.hidden_size),
                intermediate=int(qm0.intermediate_size),
                block_N=128,
            )
        )
        expert_bytes = meta_template.expert_stride

        layer_indices = [idx for idx, _, _, _ in moe_entries]
        model_path_str = str(getattr(vllm_config.model_config, "model", "") or "")
        layer_biases = _load_checkpoint_router_biases(
            model_path_str, layer_indices, num_experts
        )

        if slot_target > 0:
            avg_slots = min(slot_target, num_experts)
            total_slot_budget = avg_slots * len(moe_entries)
        else:
            non_routed_bytes = sum(
                p.numel() * p.element_size()
                for p in self.parameters()
                if not p.is_meta
            )
            avg_slots = compute_uma_slot_budget(
                num_layers=len(moe_entries),
                expert_bytes=expert_bytes,
                non_routed_bytes=non_routed_bytes,
                kv_reserve_bytes=16 * (1 << 30),
                system_reserve_bytes=12 * (1 << 30),
                min_slots=min(64, num_experts),
                max_slots=num_experts,
            )
            total_slot_budget = avg_slots * len(moe_entries)

        dynamic_req = max(0, int(envs.VLLM_DS41_EXPERT_DYNAMIC_SLOTS))
        static_override = int(envs.VLLM_DS41_EXPERT_STATIC_SLOTS)
        budgets = plan_layer_slot_budgets(
            layer_biases,
            total_slot_budget,
            min_slots_per_layer=min(64, num_experts),
            max_slots_per_layer=num_experts,
            dynamic_slots_per_layer=dynamic_req,
        )

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        model_tag = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            (Path(model_path_str).name if model_path_str else "deepseek-v4.1")
            or "deepseek-v4.1",
        )
        revision = str(getattr(vllm_config.model_config, "revision", None) or "local")
        cache_root = (
            Path(envs.VLLM_DS41_EXPERT_CACHE_DIR)
            if envs.VLLM_DS41_EXPERT_CACHE_DIR
            else (Path.home() / ".cache" / "vllm" / "ds41_expert_slots")
        )
        cache_dir = cache_root / model_tag / f"tp{tp_size}-rank{tp_rank}"
        disk_cache = ExpertDiskCache(cache_dir)

        half_life = float(envs.VLLM_DS41_EXPERT_HALF_LIFE)
        protect_rows = int(envs.VLLM_DS41_EXPERT_PREFILL_PROTECT_ROWS)

        hotlist_spec = os.getenv("VLLM_DS41_EXPERT_HOTLIST", "").strip()
        hotlist_mode = os.getenv("VLLM_DS41_EXPERT_HOTLIST_MODE", "pure").strip().lower()
        hotlist_by_layer = (
            load_expert_hotlist(hotlist_spec, num_experts) if hotlist_spec else {}
        )
        if hotlist_by_layer:
            logger.info(
                "Loaded DS4.1 expert hotlist %r (%d/%d layers, mode=%s)",
                hotlist_spec,
                len(hotlist_by_layer),
                len(moe_entries),
                hotlist_mode,
            )

        use_global_pool = os.getenv(
            "VLLM_DS41_EXPERT_GLOBAL_POOL", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        global_slots_override = int(
            os.getenv("VLLM_DS41_EXPERT_GLOBAL_SLOTS", "0") or 0
        )
        offload_dspark = os.getenv(
            "VLLM_DS41_OFFLOAD_DSPARK", "0"
        ).strip().lower() in ("1", "true", "yes", "on")

        pool = None
        if use_global_pool:
            pool_total_slots = (
                global_slots_override if global_slots_override > 0 else total_slot_budget
            )
            dspark_slots = max(
                8, int(os.getenv("VLLM_DS41_DSPARK_SLOTS", "48") or 48)
            )
            dspark_reserve = (
                min(pool_total_slots // 6, 3 * dspark_slots) if offload_dspark else 0
            )
            init_target_budget = max(len(moe_entries), pool_total_slots - dspark_reserve)
            budgets = plan_layer_slot_budgets(
                layer_biases,
                init_target_budget,
                min_slots_per_layer=min(32, num_experts),
                max_slots_per_layer=num_experts,
                dynamic_slots_per_layer=dynamic_req,
            )
            pool = GlobalExpertSlotPool(
                meta_template,
                total_slots=pool_total_slots,
                half_life_steps=half_life,
                prefill_protect_rows=protect_rows,
                disk_cache=disk_cache,
                cache_dir=cache_dir,
                model_tag=model_tag,
                revision=revision,
                tp_size=tp_size,
                tp_rank=tp_rank,
                allocate_on_init=False,
                defer_allocation=True,
            )
            GlobalExpertSlotPool.set_active_pool(pool)
        else:
            GlobalExpertSlotPool.set_active_pool(None)

        from vllm.compilation.breakable_cudagraph import (
            is_breakable_cudagraph_enabled,
        )

        breakable_cg = is_breakable_cudagraph_enabled(vllm_config.compilation_config)

        def _install_deferred_slot_cache_shared(se) -> None:
            if getattr(se, "_slot_cache_deferred_installed", False):
                return
            orig_forward = se.forward
            se._slot_cache_deferred_installed = True
            se._deferred_input = None

            def _run_deferred_now() -> torch.Tensor:
                inp = se._deferred_input
                se._deferred_input = None
                idx = se._output_idx
                if inp is None:
                    out = se._output[idx]
                    assert out is not None
                    return out
                out = se._layer(inp)
                se._output[idx] = out
                return out

            _run_deferred_now._is_deferred_shared_fn = True  # type: ignore[attr-defined]
            _run_deferred_now._shared_experts = se  # type: ignore[attr-defined]
            se.run_deferred_now = _run_deferred_now

            def _lazy_forward(shared_experts_input: torch.Tensor, order):
                if os.environ.get(
                    "VLLM_DS41_EXPERT_DEFER_SHARED_PASS0", "1"
                ).strip().lower() in ("0", "false", "no", "off"):
                    return orig_forward(shared_experts_input, order)
                experts_order = se._determine_shared_experts_order(shared_experts_input)
                if order != experts_order:
                    return None
                assert se._output[se._output_idx] is None
                se._deferred_input = shared_experts_input
                return None

            def _lazy_peek_output():
                if se._deferred_input is not None:
                    return _run_deferred_now
                return se._output[se._output_idx]

            se.forward = _lazy_forward
            se.peek_output = _lazy_peek_output

        for (layer_idx, layer, routed, _), bias, (num_slots, static_slots) in zip(
            moe_entries, layer_biases, budgets
        ):
            if breakable_cg:
                se = getattr(getattr(layer.ffn, "experts", None), "_shared_experts", None)
                if se is not None:
                    if getattr(se, "_stream", None) is not None:
                        se._stream = None
                    _install_deferred_slot_cache_shared(se)
            if static_override >= 0:
                static_slots = min(num_slots, static_override)
            hl_counts = hotlist_by_layer.get(layer_idx)
            if hl_counts is not None and hotlist_mode == "pure":
                initial_experts = [
                    idx
                    for idx, _ in sorted(
                        enumerate(hl_counts.tolist()),
                        key=lambda item: (-item[1], item[0]),
                    )
                ][:num_slots]
            else:
                initial_experts = rank_experts_by_router_bias(bias)[:num_slots]
            routed.slot_cache_config = {
                "global_pool": pool,
                "initial_slot_count": int(num_slots),
                "num_slots": int(num_slots),
                "static_slots": int(static_slots),
                "initial_experts": initial_experts,
                "router_bias": bias,
                "gate_weight": None,
                "half_life_steps": half_life,
                "prefill_protect_rows": protect_rows,
                "pack_path": str(cache_dir / f"layer_{layer_idx:03d}.bin"),
                "disk_cache": disk_cache,
                "checkpoint_key": f"{model_tag}:{revision}:tp{tp_size}:r{tp_rank}:layer{layer_idx}",
                "background_write": True,
            }

        slot_counts = [n for n, _ in budgets]
        logger.info(
            "Configured DS4.1 expert slot cache across %d MoE layers (E=%d, tp=%d/%d, "
            "mode=%s, total_slots=%d, init_min=%d, init_max=%d, dynamic_req=%d, dir=%s)",
            len(moe_entries),
            num_experts,
            tp_rank,
            tp_size,
            "global_pool" if pool is not None else "per_layer",
            pool.total_slots if pool is not None else sum(slot_counts),
            min(slot_counts),
            max(slot_counts),
            dynamic_req,
            cache_dir,
        )
        return disk_cache

    def finalize_expert_slot_cache(self) -> None:
        disk_cache = getattr(self, "_expert_disk_cache", None)
        if disk_cache is not None:
            stats = disk_cache.loading_done()
            logger.info("DS4.1 expert disk cache stats: %s", stats)

        from spark_ds41.direct_io.weight_transfer import is_weight_transfer_active
        from spark_ds41.expert_slots import GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is not None and not is_weight_transfer_active():
            pool.finalize_allocation()

        if os.getenv("VLLM_DS41_EXPERT_LOOKAHEAD", "0") != "1":
            return

        moe_entries = list(self._iter_slot_cached_moe_layers())
        if len(moe_entries) < 2:
            return

        from spark_ds41.expert_slots import RouterLookaheadPredictor

        protect_rows = int(envs.VLLM_DS41_EXPERT_PREFILL_PROTECT_ROWS)
        use_norm_ratio = (
            os.getenv("VLLM_DS41_EXPERT_LOOKAHEAD_NORM_RATIO", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        linked = 0
        for (_, prev_layer, prev_routed, prev_qm), (
            _,
            next_layer,
            next_routed,
            next_qm,
        ) in zip(
            moe_entries[:-1], moe_entries[1:]
        ):
            prev_kernel = getattr(prev_qm, "moe_kernel", None)
            next_kernel = getattr(next_qm, "moe_kernel", None)
            prev_fused = getattr(prev_kernel, "fused_experts", None)
            next_fused = getattr(next_kernel, "fused_experts", None)
            next_cache = getattr(next_fused, "_slot_cache", None)
            if prev_fused is None or next_cache is None or next_cache.dynamic_slots <= 0:
                continue

            next_gate = getattr(next_layer.ffn, "gate", None)
            if getattr(next_gate, "tid2eid", None) is not None:
                continue
            gate_w = getattr(next_gate, "weight", None)
            if gate_w is None or gate_w.is_meta:
                continue
            if hasattr(next_gate, "packed_bf16_exponent_base"):
                from spark_ds41.tilelang.linear import unpack_bf16_layer

                gate_w = unpack_bf16_layer(next_gate)
            prev_nw = getattr(getattr(prev_layer, "ffn_norm", None), "weight", None)
            next_nw = getattr(getattr(next_layer, "ffn_norm", None), "weight", None)
            if (
                use_norm_ratio
                and prev_nw is not None
                and next_nw is not None
                and not prev_nw.is_meta
                and not next_nw.is_meta
                and prev_nw.shape == next_nw.shape
                and prev_nw.numel() == gate_w.shape[-1]
            ):
                p_f = prev_nw.detach().to(torch.float32)
                n_f = next_nw.detach().to(torch.float32)
                ratio = torch.where(
                    p_f.abs() >= 1e-3, (n_f / p_f).clamp(-8.0, 8.0), torch.ones_like(n_f)
                )
                gate_w = (
                    gate_w.detach().to(torch.float32) * ratio.unsqueeze(0)
                ).to(gate_w.dtype)
            default_la_topk = int(
                os.getenv("VLLM_DS41_EXPERT_LOOKAHEAD_TOPK", "6") or 6
            )
            top_k = max(1, min(8, default_la_topk))
            bias = getattr(next_gate, "e_score_correction_bias", None)
            predictor = RouterLookaheadPredictor(
                gate_w,
                bias,
                top_k=top_k,
                max_rows=max(int(protect_rows), 64),
            )
            prev_fused._next_lookahead = (predictor, next_cache)
            linked += 1

        if linked:
            logger.info(
                "Wired RouterLookaheadPredictor across %d adjacent DS4.1 MoE layers",
                linked,
            )


def _linear_scale_param_name(vllm_config: VllmConfig, expert_dtype: str) -> str:
    """Native block32 linears retain the checkpoint-compatible scale name."""
    return "weight_scale_inv"


class DeepseekV41LLMForCausalLM(UpstreamDeepseekV41LLMForCausalLM):
    model_cls = DeepseekV4Model

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_config
        self.config = config
        self.specialized_decode_config = None
        self.specialized_decode = None
        self.records_decode_metadata = False
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
                lm_head_quantization=(
                    "packed_bf16" if envs.VLLM_DS41_PACKED_BF16_LM_HEAD else None
                ),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.num_moe_layers = self.config.num_hidden_layers
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers: list[DeepseekV4MoE] = []
        example_moe: DeepseekV4MoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if not isinstance(layer, DeepseekV4DecoderLayer):
                continue
            if isinstance(layer.ffn, DeepseekV4MoE):
                example_moe = layer.ffn
                self.moe_mlp_layers.append(layer.ffn)
                self.moe_layers.append(layer.ffn.experts)

        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def checkpoint_file_weight_filter(self, name: str) -> bool:
        return (
            self.model.file_backed_engram
            and re.fullmatch(r"layers\.\d+\.engram\.embed\.(?:weight|scale)", name)
            is not None
        )

    @staticmethod
    def get_model_state_cls():
        from .model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    requires_accepted_token_lookback = True

    def get_sink_residual_columns(self) -> torch.Tensor | None:
        """The attention-sink detector's column of each pre-norm residual
        stream, (max_num_batched_tokens, hc_mult) float32, for every token of
        the last forward; None without the detector (spark_ds41.sampling.sink)."""
        return self.model._sink_columns

    def get_graph_output_buffers(
        self,
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        """The buffers a captured forward writes its hidden states and auxiliary
        hidden states into (rows: the largest CUDA graph); None without graphs."""
        return self.model._graph_outputs

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            ced_indices=ced_indices,
        )
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if (
            getattr(self.model, "_expert_disk_cache", None) is not None
            and hasattr(self, "_direct_buddy_sponge")
        ):
            from spark_ds41.direct_io.direct_loader import (
                release_weight_arena_sponge,
            )

            release_weight_arena_sponge(
                self, torch.device("cuda", torch.cuda.current_device())
            )
        loader = AutoWeightsLoader(self)
        # AutoWeightsLoader may revisit this child for another contiguous
        # prefix group. Finalize only in the root model's post-load hook.
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV4Attention):
                module.setup_wo_projection()
            if isinstance(module, DeepseekV4MoE):
                module.trim_padded_moe()
            if isinstance(module, Engram):
                module.process_weights_after_loading()
        self.model.bind_loop_weights()
        self.model.finalize_expert_slot_cache()
