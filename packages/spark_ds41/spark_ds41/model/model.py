# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
from dataclasses import dataclass, field
import inspect
import json
import typing
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import regex as re
import torch
import torch.nn as nn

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
from vllm.v1.worker.workspace import current_workspace_manager

from spark_ds41.model import kernels, l2_prefetch, lora as lora_mod, sp_prefill
from spark_ds41.tilelang.roce_direct import (
    DIRECT_ROCE_MAX_ROWS,
    DirectRocePending,
    allow_direct_roce,
    configure_direct_roce,
)
from spark_ds41.model.attention import DeepseekV4Attention
from spark_ds41.model.ced import ced_decoder_start, gather_rows, gather_sp_rows, scatter_rows
from spark_ds41.model.engram import Engram, EngramLayout, NgramHashState
from spark_ds41.engram_rows import host_hash
from spark_ds41.model.glp import glp_steering

if typing.TYPE_CHECKING:
    pass

logger = init_logger(__name__)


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


def _glp_should_launch(glp: object | None) -> bool:
    if glp is None:
        return False
    should_launch = getattr(glp, "_should_launch", None)
    if callable(should_launch):
        return bool(should_launch())
    return bool(getattr(glp, "step_active", True))


def _glp_steers_layer(
    glp: object | None, layer_idx: int, *, attn: bool = False
) -> bool:
    if not _glp_should_launch(glp):
        return False
    if attn and not bool(getattr(glp, "steer_attn_enabled", True)):
        return False
    layers = getattr(glp, "layers", None)
    return layers is None or layer_idx in layers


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

        from spark_ds41.cluster_features import get_additional_config

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        # Disable only the fused producer/consumer path when comparing
        # against regular SparkNet collectives. Keep the same transport.
        # Set before this layer declares its kernels: every kernel owner and
        # every call reads the mode from roce_direct.
        self._direct_roce = get_additional_config(vllm_config).get("direct_roce", True)
        configure_direct_roce(self._direct_roce)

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
        if getattr(self, "_lora_needs_shexp_cast", False):
            shared = getattr(self.ffn, "shared_experts", None)
            if shared is None and hasattr(self.ffn, "gate_up_proj"):
                shared = self.ffn
            if shared is not None:
                shared_width = shared.gate_up_proj.output_size_per_partition // 2
                prepare.declare(warm=lambda w=shared_width: _warm_casts(w))

    def build_l2_prefetch(self, nxt: "DeepseekV4DecoderLayer | None") -> str:
        """Install this layer's L2 prefetch windows; see ``l2_prefetch``."""
        attn, device = self.attn, self.hc_attn_fn.device
        # The WO projection names the bytes it reads (WO-A + WO-B). Prefetching
        # both with grid=2, delay=0 lifts WO-A and WO-B together in decode.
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
        direct_roce_ffn: bool = False,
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
        previous_output = x if residual is not None else None
        apply_engram = self.engram is not None and engram_hashes is not None
        if residual is None:
            residual = x
        if apply_engram:
            if isinstance(previous_output, DirectRocePending):
                previous_output = previous_output.materialize()
            fuse_engram_post = (
                previous_output is not None
                and residual.ndim == 3
                and getattr(self.engram, "supports_fused_post", False)
            )
            if previous_output is not None and sp_rows is not None and not fuse_engram_post:
                from spark_ds41.tilelang.collectives import RankOrderParts

                if (
                    isinstance(previous_output, RankOrderParts)
                    and previous_output.packed.ndim == 4
                ):
                    previous_output = previous_output.sum()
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
            and isinstance(self.attn, DeepseekV4Attention)
            and not (
                getattr(self.attn, "_dsv41_lora_active", False)
                and getattr(self, "_lora_needs_bf16_attn_in", False)
                and getattr(
                    getattr(self.attn, "_dsv41_lora_runtime", None),
                    "step_active",
                    False,
                )
            )
            and (
                sp_rows is None
                or getattr(self.attn.fused_wqa_wkv, "replicated_sp_prefill", False)
            )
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
        ab_enabled = (
            sp_rows is not None
            # A loaded vector steers nothing on a step without a steered request.
            and not _glp_should_launch(glp)
            and kernels.can_ab_ffn_sp(sp_rows, self.mhc, self.ffn, residual)
        )
        deferred_wob = None
        if sp_rows is None:
            allow_attn_direct = (
                getattr(self, "_direct_roce", True)
                and not encoder_only
                and getattr(self.mhc, "supports_direct_roce", False)
                and not _glp_steers_layer(glp, layer_idx, attn=True)
                and int(residual.shape[0]) <= DIRECT_ROCE_MAX_ROWS
            )
            with kernels.mxfp8_inputs(x_q), allow_direct_roce(allow_attn_direct):
                x = self.attn(positions, x, None)
        elif ab_enabled:
            from spark_ds41.tilelang.wo import defer_sp_full_wob_half

            with (
                sp_prefill.activate(sp_rows),
                kernels.mxfp8_inputs(x_q),
                defer_sp_full_wob_half() as _dwob,
            ):
                x = self.attn(positions, x, None)
            deferred_wob = _dwob[0] if _dwob else None
            if sp_rows.unreduced and x.ndim == 3:
                x = sp_prefill.unreduced_parts(x)
        else:
            # SP: attention gathers every row and reduce-scatters its output.
            with sp_prefill.activate(sp_rows), kernels.mxfp8_inputs(x_q):
                x = self.attn(positions, x, None)
            if sp_rows.unreduced and x.ndim == 3:
                x = sp_prefill.unreduced_parts(x)
        del x_q
        if _glp_steers_layer(glp, layer_idx, attn=True):
            if isinstance(x, DirectRocePending):
                x = x.materialize()
            glp.steer_attn(layer_idx, x, steer_rows)
        if ab_enabled and isinstance(x, torch.Tensor) and x.ndim == 2:
            x, residual, post_mix, res_mix, ffn_pre = kernels.run_ab_ffn_sp(
                sp_rows,
                x,
                residual,
                post_mix,
                res_mix,
                attn_pre,
                self.mhc,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.ffn_norm.weight,
                self.ffn,
                input_ids,
                run_wob_half_b=deferred_wob,
            )
            del attn_pre
            return x, residual, post_mix, res_mix, ffn_pre
        if deferred_wob is not None:
            deferred_wob()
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
        del attn_pre
        if sp_rows is None:
            allow_ffn_direct = (
                getattr(self, "_direct_roce", True)
                and direct_roce_ffn
                and not (glp is not None and getattr(glp, "step_active", True))
                and int(residual.shape[0]) <= DIRECT_ROCE_MAX_ROWS
            )
            with kernels.mxfp8_inputs(x_q), allow_direct_roce(allow_ffn_direct):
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
                del x, x_q
                x = self.ffn(
                    rows,
                    input_ids,
                    reduce_scatter_rows=sp_rows.padded_rows,
                )
            del rows
            from . import moe as moe_mod

            addend = moe_mod.take_local_sp_shared(
                getattr(self.ffn, "shared_experts", None)
            )
            if sp_rows.unreduced and x.ndim in (3, 4):
                x = sp_prefill.unreduced_parts(x, addend=addend)
            elif addend is not None:
                x = x + addend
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


CED_BOUNDARY_SYNC_MIN_TOKENS = 8192
EXPERT_DYNAMIC_SLOTS = 48


@dataclass
class PausedPrefillCarry:
    """Unfolded mHC + runtime carry saved across prefill layer-segment boundaries."""

    req_id: str
    next_layer: int
    full_num_tokens: int
    residual: torch.Tensor
    hidden_states: torch.Tensor
    post_mix: torch.Tensor
    res_mix: torch.Tensor
    pre_mix: torch.Tensor
    is_unreduced_parts: bool = False
    parts_cls: type | None = None
    sp_rows: sp_prefill.SPRows | None = None
    decoder_compacted: bool = False
    encoder_only: bool = False
    aux_hidden_states: list[torch.Tensor] = field(default_factory=list)
    pending_aux_out: torch.Tensor | None = None
    saved_engram_early: dict[int, typing.Any] = field(default_factory=dict)
    saved_engram_hashes: dict[int, torch.Tensor] = field(default_factory=dict)
    glp_step_active: bool = False
    glp_full_rows: torch.Tensor | None = None
    lora_step_active: bool = False
    lora_full_rows: torch.Tensor | None = None
    saved_topk_indices: torch.Tensor | None = None
    saved_topk_source_layer: int | None = None


def _is_rank_order_parts(x: object) -> bool:
    return (
        x is not None
        and not isinstance(x, torch.Tensor)
        and isinstance(getattr(x, "packed", None), torch.Tensor)
    )


def _iter_buffer_tensors(obj: object) -> Iterable[torch.Tensor]:
    if obj is None:
        return
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_buffer_tensors(val)
    elif isinstance(obj, (list, tuple, set)):
        for val in obj:
            yield from _iter_buffer_tensors(val)


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    elem_size = tensor.element_size()
    ptr = tensor.data_ptr()
    if ptr == 0:
        return None
    if tensor.is_contiguous():
        return ptr, ptr + tensor.numel() * elem_size
    min_off = 0
    max_off = 0
    for dim, stride in zip(tensor.shape, tensor.stride()):
        span = (dim - 1) * stride
        if span < 0:
            min_off += span
        else:
            max_off += span
    return ptr + min_off * elem_size, ptr + (max_off + 1) * elem_size


def _reusable_buffer_ranges(
    model: object | None = None,
) -> dict[torch.device, list[tuple[int, int]]]:
    buffers: list[torch.Tensor] = []
    try:
        mgr = current_workspace_manager()
    except (AssertionError, RuntimeError):
        mgr = None
    if mgr is not None:
        for attr in ("_current_workspaces", "_moe_output_buffers"):
            buffers.extend(_iter_buffer_tensors(getattr(mgr, attr, None)))
    try:
        mesh = sp_prefill._tp_direct_mesh()
    except Exception:
        mesh = None
    if mesh is not None:
        slab = getattr(mesh, "slab_tensor", None)
        if isinstance(slab, torch.Tensor):
            buffers.append(slab)
    if model is not None:
        for attr in (
            "_encoder_only_zeros",
            "_graph_outputs",
            "_sink_columns",
            "topk_indices_buffer",
            "prepared_engram_hashes",
        ):
            buffers.extend(_iter_buffer_tensors(getattr(model, attr, None)))
    ranges: dict[torch.device, list[tuple[int, int]]] = {}
    for buf in buffers:
        span = _tensor_byte_range(buf)
        if span is not None:
            ranges.setdefault(buf.device, []).append(span)
    return ranges


def _clone_if_workspace_backed(
    tensor: torch.Tensor,
    model: object | None = None,
    *,
    _ranges: dict[torch.device, list[tuple[int, int]]] | None = None,
) -> torch.Tensor:
    """Clone ``tensor`` only when its memory aliases a reusable workspace or
    static buffer; otherwise keep the freshly allocated tensor directly."""
    span = _tensor_byte_range(tensor)
    if span is None:
        return tensor
    t_lo, t_hi = span
    ranges = _reusable_buffer_ranges(model) if _ranges is None else _ranges
    for b_lo, b_hi in ranges.get(tensor.device, ()):
        if t_lo < b_hi and b_lo < t_hi:
            return tensor.clone()
    return tensor


def _prefetch_deferred_engrams(
    targets: list[tuple[int, typing.Any]],
    saved_engram_early: dict[int, typing.Any],
) -> None:
    """Warm deferred disk Engram layers (e.g. L14) in the background on segment 0
    and cache the materialized host row IDs for the later segment."""
    if not targets:
        return
    for deferred_idx, disk_rows in targets:
        early_val = saved_engram_early.get(deferred_idx)
        early_ids = early_val() if callable(early_val) else early_val
        if early_ids is not None:
            saved_engram_early[deferred_idx] = early_ids
            disk_rows.prefetch(early_ids)
    targets.clear()


def _local_engrams_with_layer_idx(model: object) -> tuple[tuple[int, typing.Any], ...]:
    start_layer = getattr(model, "start_layer", 0)
    end_layer = getattr(model, "end_layer", 0)
    layers = getattr(model, "layers", ())
    return tuple(
        (idx, layer.engram)
        for idx, layer in enumerate(
            islice(layers, start_layer, end_layer),
            start=start_layer,
        )
        if getattr(layer, "engram", None) is not None
    )


def _extract_early_for_layer(
    early: typing.Any, layer_hash_idx: int, *, evaluate: bool
) -> typing.Any:
    if early is None:
        return None
    if isinstance(early, tuple) and len(early) == 2:
        val = early[0] if layer_hash_idx == 0 else early[1]
        return val() if (evaluate and callable(val)) else val
    return early[:, layer_hash_idx]


def _resolve_engram_query_start_loc(
    model: object,
    input_ids: torch.Tensor,
    lookback_token_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    attn_metadata = (
        get_forward_context().attn_metadata
        if is_forward_context_available()
        else None
    )
    if isinstance(attn_metadata, list):
        attn_metadata = attn_metadata[dbo_current_ubatch_id()]
    if isinstance(attn_metadata, dict):
        swa_metadata = attn_metadata[model.engram_swa_prefix]
        query_start_loc = swa_metadata.query_start_loc
        if lookback_token_ids is None:
            raise ValueError(
                "V4.1 Engram requires accepted-only lookback_token_ids"
            )
        return query_start_loc, lookback_token_ids
    # Profiling must exercise the same native hash/lookup/projection
    # and gate kernels, not silently omit the Engram layers.
    query_start_loc = torch.zeros(2, dtype=torch.int32, device=input_ids.device)
    query_start_loc[1] = input_ids.shape[0]
    if lookback_token_ids is None:
        lookback_token_ids = input_ids.new_full((1, 3), -1)
    return query_start_loc, lookback_token_ids


def _dummy_segment_output(
    model: object,
    full_num_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
    if not get_pp_group().is_last_rank:
        return model.make_empty_intermediate_tensors(full_num_tokens, dtype, device)
    zeros = getattr(model, "_encoder_only_zeros", None)
    if (
        zeros is None
        or zeros.shape[0] < full_num_tokens
        or zeros.device != device
        or zeros.dtype != dtype
    ):
        cap = max(
            full_num_tokens,
            getattr(model, "_max_num_batched_tokens", full_num_tokens),
        )
        zeros = torch.zeros(
            (cap, model.config.hidden_size),
            dtype=dtype,
            device=device,
        )
        model._encoder_only_zeros = zeros
    out_hidden = zeros[:full_num_tokens]
    aux_layers = getattr(model, "aux_hidden_state_layers", ())
    if len(aux_layers) > 0:
        return out_hidden, [out_hidden for _ in aux_layers]
    return out_hidden


class DeepseekV4Model(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp: typing.ClassVar[bool] = True
    _ced_boundary_sync_min_tokens: int = CED_BOUNDARY_SYNC_MIN_TOKENS

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from spark_ds41.cluster_features import configure_cluster_features

        self._vllm_config = vllm_config
        configure_cluster_features(vllm_config)
        l2_prefetch.configure_from_vllm_config(vllm_config)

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
            # Replicate packed BF16 embed_tokens on TP>=4 (~744 MiB extra per
            # rank): eliminates 75%-zero reduce_scatter_embedding RDMA (~9.3 ms/
            # chunk) in SP prefill and both target/draft embed AllReduces in
            # decode with 0-ULP bit-exact output.
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
                disable_tp=get_tensor_model_parallel_world_size() >= 4,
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
        self._sink_bos_hidden: torch.Tensor | None = None
        self._sink_bos_captured: bool = True
        self._sink_bos_token_id: int = int(getattr(config, "bos_token_id", 0) or 0)
        if get_pp_group().is_last_rank and sink_config is not None:
            self._sink_columns = torch.zeros(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_mult,
                dtype=torch.float32,
            )
            if sink_config.has_secondary_gate:
                self._sink_bos_hidden = torch.zeros(
                    config.hidden_size,
                    dtype=torch.float32,
                )
                self._sink_bos_captured = False
        self._ced_encoder_only: bool = False
        self._ced_boundary_event: torch.cuda.Event | None = None
        self._ced_boundary_sync_min_tokens: int = CED_BOUNDARY_SYNC_MIN_TOKENS
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        self._active_prefill_segment: tuple[str, tuple[int, int], bool] | None = None
        self._paused_prefill_carry: PausedPrefillCarry | None = None
        self._staged_engram_layers_for_step: set[int] | None = None
        self._deferred_engram_early: dict[int, typing.Any] = {}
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
        # Per-request row-masked TileLang LoRA adapter (lora.py): None when
        # unconfigured, leaving stock, weightless, and lite forward passes unchanged.
        self.lora_runtime: lora_mod.LoRARuntime | None = lora_mod.create_lora_runtime(
            config.num_hidden_layers,
            config.hidden_size,
            vllm_config.scheduler_config.max_num_batched_tokens,
            logger=logger,
        )
        self._lora_tp_verified: bool = False
        self._lora_tp_signature: tuple[typing.Any, ...] = lora_mod.lora_tp_signature(
            self.lora_runtime
        )
        lora_mod.set_active_lora_runtime(self.lora_runtime)
        if self.lora_runtime is not None:
            for lid, raw_lora in self.lora_runtime.bundle.layers.items():
                if self.start_layer <= lid < self.end_layer:
                    layer = self.layers[lid]
                    layer._lora_adapted = True
                    layer._lora_needs_shexp_cast = (
                        raw_lora.w1 is not None or raw_lora.w3 is not None
                    )
                    layer._lora_needs_bf16_attn_in = (
                        raw_lora.wq_a is not None or raw_lora.wkv is not None
                    )
                    layer.attn._lora_adapted = raw_lora.has_attn_lora()
                    layer.attn._lora_needs_bf16_wo_a = raw_lora.wo_a is not None
        from spark_ds41.model.lite_moe import build_lite_moe_pruning

        moe_layer_indices = [
            idx
            for idx in range(config.num_hidden_layers)
            if idx < len(self.layers)
            and hasattr(getattr(self.layers[idx], "ffn", None), "experts")
        ]
        self.lite_moe = build_lite_moe_pruning(
            num_layers=config.num_hidden_layers,
            moe_layer_indices=moe_layer_indices,
            max_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            top_k=int(getattr(config, "num_experts_per_tok", 6)),
            vllm_config=vllm_config,
        )
        if self.lite_moe is not None:
            for idx in range(self.start_layer, self.end_layer):
                if idx in self.lite_moe.layers:
                    ffn = getattr(self.layers[idx], "ffn", None)
                    experts = getattr(ffn, "experts", None)
                    router = getattr(experts, "router", None)
                    if router is not None:
                        object.__setattr__(
                            router, "_lite_moe", (self.lite_moe, idx)
                        )
        # Drops drafts the target already disagrees with half way through (or records
        # the states that is fitted on); None unless ``mid_cut`` is configured.
        from spark_ds41.spec_decode import mid_cut

        self.mid_cut = mid_cut.build(
            vllm_config,
            start=self.start_layer,
            end=self.end_layer,
            blocked=self._mid_cut_blocked(),
        )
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

    def _mid_cut_blocked(self) -> dict[int, str]:
        """The layers whose first kernel cannot write out the state it reads."""
        blocked: dict[int, str] = {}
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            if getattr(layer, "engram", None) is not None:
                blocked[idx] = "Engram rows are added on the way in"
            elif idx == self.ced_decoder_start:
                blocked[idx] = "the decoder starts there"
            elif not getattr(getattr(layer, "mhc", None), "supports_fused_aux", False):
                blocked[idx] = "its mHC kernel writes no second state"
        return blocked

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        cut = getattr(self, "mid_cut", None)
        if cut is not None and set(cut.layers) & set(layers):
            raise ValueError(
                f"mid_cut: the drafter already reads the state entering one of {cut.layers}"
            )
        super()._set_aux_hidden_state_layers(layers)
        if self._graph_outputs is not None:
            hidden = self._graph_outputs[0]
            self._graph_outputs = (
                hidden,
                [torch.empty_like(hidden) for _ in self.aux_hidden_state_layers],
            )

    def bind_lora_weights(self) -> None:
        tp_world = get_tensor_model_parallel_world_size()
        sync_tp = tp_world > 1 and torch.distributed.is_initialized()
        if not getattr(self, "_lora_tp_verified", False):
            if sync_tp:
                from vllm.distributed import get_tp_group

                cpu_group = getattr(get_tp_group(), "cpu_group", None)
                if cpu_group is not None:
                    gathered: list[typing.Any] = [None] * tp_world
                    torch.distributed.all_gather_object(
                        gathered,
                        getattr(self, "_lora_tp_signature", None),
                        group=cpu_group,
                    )
                    lora_mod.validate_tp_signatures(gathered)
            self._lora_tp_verified = True
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is None or lora_rt.weights_bound:
            return
        if sync_tp:
            from vllm.distributed import get_tp_group

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cpu_group = getattr(get_tp_group(), "cpu_group", None)
            if cpu_group is not None:
                torch.distributed.barrier(group=cpu_group)
        msg = lora_rt.bind_to_model(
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

    def set_prefill_layer_segment(
        self,
        req_id: str | None,
        segment: tuple[int, int] | None,
        *,
        is_final: bool = True,
    ) -> None:
        """Configure layer-segment execution bounds for the next ``forward()``."""
        if segment is None:
            self._active_prefill_segment = None
            return
        if not isinstance(req_id, str) or not req_id:
            raise ValueError(
                f"Prefill layer segment requires a non-empty req_id, got {req_id!r}"
            )
        if not isinstance(segment, (tuple, list)) or len(segment) != 2:
            raise ValueError(
                f"Prefill layer segment must be a (start_layer, end_layer) pair, got {segment!r}"
            )
        start_layer, end_layer = segment
        if (
            isinstance(start_layer, bool)
            or isinstance(end_layer, bool)
            or not isinstance(start_layer, int)
            or not isinstance(end_layer, int)
            or start_layer < 0
            or end_layer <= start_layer
        ):
            raise ValueError(
                f"Invalid prefill layer segment bounds: ({start_layer!r}, {end_layer!r})"
            )
        self._active_prefill_segment = (req_id, (start_layer, end_layer), bool(is_final))

    def clear_paused_prefill(
        self, req_ids: Iterable[str] | None = None
    ) -> bool:
        """Clear saved paused-prefill carry (optionally restricted to ``req_ids``)."""
        carry = getattr(self, "_paused_prefill_carry", None)
        if carry is None:
            return False
        if req_ids is None:
            self._paused_prefill_carry = None
            return True
        matched = (
            carry.req_id == req_ids
            if isinstance(req_ids, str)
            else carry.req_id in req_ids
        )
        if matched:
            self._paused_prefill_carry = None
            return True
        return False

    def has_paused_prefill(self) -> bool:
        """Return whether an unfolded paused-prefill carry is currently held."""
        return getattr(self, "_paused_prefill_carry", None) is not None

    def active_segment_engram_layer_indices(self) -> tuple[int, ...] | None:
        """Return ``layer_hash_index`` values of Engram layers inside the active
        prefill layer segment, or ``None`` when no segment is active."""
        active_segment = getattr(self, "_active_prefill_segment", None)
        if active_segment is None:
            return None
        _req_id, (seg_start, seg_end), _is_final = active_segment
        loop_start = max(seg_start, self.start_layer)
        loop_end = min(seg_end, self.end_layer)
        return tuple(
            engram.layer_hash_index
            for idx, engram in _local_engrams_with_layer_idx(self)
            if loop_start <= idx < loop_end
        )

    def _segment_topk_source_layer(self, next_layer: int) -> int | None:
        """Return the index-source layer whose ``topk_indices_buffer`` entries
        must survive across a segment cut at ``next_layer``, or ``None`` when
        ``next_layer`` starts a fresh indexer group (or has no indexer)."""
        if getattr(self, "topk_indices_buffer", None) is None:
            return None
        if not (self.start_layer <= next_layer < self.end_layer):
            return None
        layer = self.layers[next_layer]
        attn = getattr(layer, "attn", None)
        src = getattr(attn, "index_source_layer_id", None)
        if src is None or src >= next_layer:
            return None
        return int(src)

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
        all_engrams = _local_engrams_with_layer_idx(self)
        self._pending_engram_stage = None
        staged_for_step: set[int] = set()
        deferred_early: dict[int, typing.Any] = {}
        self._staged_engram_layers_for_step = staged_for_step
        self._deferred_engram_early = deferred_early

        active_segment = getattr(self, "_active_prefill_segment", None)
        if active_segment is not None:
            _req_id, (seg_start, seg_end), _is_final = active_segment
            loop_start = max(seg_start, self.start_layer)
            loop_end = min(seg_end, self.end_layer)
            in_seg = tuple(
                (idx, engram)
                for idx, engram in all_engrams
                if loop_start <= idx < loop_end
            )
            for idx, engram in all_engrams:
                if idx >= loop_end:
                    saved_val = _extract_early_for_layer(
                        early, engram.layer_hash_index, evaluate=False
                    )
                    if saved_val is not None:
                        deferred_early[idx] = saved_val
            if not in_seg:
                return
            if self.engram_hash is None:
                raise RuntimeError("Disk Engram requires initialized hash state")
            tokens = input_ids.shape[0]
            self.engram_hash.run_native(
                input_ids,
                query_start_loc,
                lookback_token_ids,
                self.prepared_engram_hashes[:tokens],
            )
            stream = (
                torch.cuda.current_stream(input_ids.device)
                if input_ids.is_cuda
                else None
            )
            if (
                isinstance(early, tuple)
                and len(early) == 2
                and len(in_seg) == 2
                and in_seg[0][1].layer_hash_index == 0
                and in_seg[1][1].layer_hash_index == 1
            ):
                early_0, early_1_or_fn = early
                early_has_unknown = (
                    early_0 is None or bool((early_0 == host_hash.UNKNOWN).any())
                )
                if not early_has_unknown:
                    in_seg[0][1].stage_rows(tokens, stream, early_0)
                    staged_for_step.add(in_seg[0][0])
                    if callable(early_1_or_fn):
                        deferred_early[in_seg[1][0]] = early_1_or_fn

                        def _stage_remaining_seg() -> None:
                            s = (
                                torch.cuda.current_stream(input_ids.device)
                                if input_ids.is_cuda
                                else None
                            )
                            in_seg[1][1].stage_rows(tokens, s, early_1_or_fn())

                        self._pending_engram_stage = _stage_remaining_seg
                        return
                    if early_1_or_fn is not None and not bool(
                        (early_1_or_fn == host_hash.UNKNOWN).any()
                    ):
                        in_seg[1][1].stage_rows(tokens, stream, early_1_or_fn)
                        staged_for_step.add(in_seg[1][0])
                        return
            carry = getattr(self, "_paused_prefill_carry", None)
            for idx, engram in in_seg:
                layer_early = _extract_early_for_layer(
                    early, engram.layer_hash_index, evaluate=True
                )
                if (
                    layer_early is None
                    and carry is not None
                    and idx in carry.saved_engram_early
                ):
                    saved_val = carry.saved_engram_early[idx]
                    layer_early = saved_val() if callable(saved_val) else saved_val
                engram.stage_rows(tokens, stream, layer_early)
                staged_for_step.add(idx)
            return

        engrams = tuple(engram for _idx, engram in all_engrams)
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
        stream = (
            torch.cuda.current_stream(input_ids.device)
            if input_ids.is_cuda
            else None
        )
        if isinstance(early, tuple) and len(early) == 2 and len(engrams) == 2:
            early_0, early_1_or_fn = early
            early_has_unknown = (
                early_0 is None or bool((early_0 == host_hash.UNKNOWN).any())
            )
            if not early_has_unknown and (
                engrams[0].layer_hash_index == 0 and engrams[1].layer_hash_index == 1
            ):
                engrams[0].stage_rows(tokens, stream, early_0)
                staged_for_step.add(all_engrams[0][0])
                if callable(early_1_or_fn):
                    deferred_early[all_engrams[1][0]] = early_1_or_fn

                    def _stage_remaining() -> None:
                        s = (
                            torch.cuda.current_stream(input_ids.device)
                            if input_ids.is_cuda
                            else None
                        )
                        engrams[1].stage_rows(tokens, s, early_1_or_fn())

                    self._pending_engram_stage = _stage_remaining
                    return
                if early_1_or_fn is not None and not bool(
                    (early_1_or_fn == host_hash.UNKNOWN).any()
                ):
                    engrams[1].stage_rows(tokens, stream, early_1_or_fn)
                    staged_for_step.add(all_engrams[1][0])
                    return
            early_1 = early_1_or_fn() if callable(early_1_or_fn) else early_1_or_fn
            by_layer = (early_0, early_1)
            for idx, engram in all_engrams:
                engram.stage_rows(
                    tokens,
                    stream,
                    by_layer[engram.layer_hash_index],
                )
                staged_for_step.add(idx)
            return
        if isinstance(early, tuple) and len(early) == 2:
            early_0, early_1_or_fn = early
            for idx, engram in all_engrams:
                h_idx = engram.layer_hash_index
                layer_early = (
                    early_0
                    if h_idx == 0
                    else (early_1_or_fn() if callable(early_1_or_fn) else early_1_or_fn)
                )
                engram.stage_rows(tokens, stream, layer_early)
                staged_for_step.add(idx)
            return
        for idx, engram in all_engrams:
            engram.stage_rows(
                tokens,
                stream,
                None if early is None else early[:, engram.layer_hash_index],
            )
            staged_for_step.add(idx)

    def prepare_dummy_engram(self, num_tokens):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Disk Engram preparation must run outside compile/capture"
            )
        self._pending_engram_stage = None
        self._pending_engram_prefetch = None
        self._staged_engram_layers_for_step = None
        self._deferred_engram_early = {}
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
        from spark_ds41.tilelang.mhc import TileLangMHC

        # The last collapse with the sink detector's column (forward).
        collapse = (
            TileLangMHC.collapse_column_calls(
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

    def will_use_sp_prefill(self, full_num_tokens: int) -> bool:
        """Return True only when ``forward`` is guaranteed to enter ``sp != None``
        for a fresh ``full_num_tokens``-row text step starting at ``start_layer``."""
        if (
            not self.prefill_sp_min_rows
            or full_num_tokens < self.prefill_sp_min_rows
            or self.start_layer != 0
            or not get_pp_group().is_first_rank
            or get_tensor_model_parallel_world_size() <= 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        ced_has_indices = getattr(self, "_step_ced_has_indices", None)
        if ced_has_indices is True and (
            self.ced_decoder_start is None or self.start_layer >= self.ced_decoder_start
        ):
            return False
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None and lora_rt.step_active:
            first_lora_layer = lora_rt.first_adapted_layer
            if (
                first_lora_layer is None
                or self.start_layer >= first_lora_layer
                or ced_has_indices is not True
                or self.ced_decoder_start is None
                or self.ced_decoder_start > first_lora_layer
            ):
                return False
        return True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        active_segment = getattr(self, "_active_prefill_segment", None)
        lora_rt = getattr(self, "lora_runtime", None)
        try:
            full_num_tokens = positions.shape[0]
            seg_req_id: str | None = None
            seg_is_final = True
            loop_start = self.start_layer
            loop_end = self.end_layer
            is_resume = False
            is_non_final_exit = False
            if active_segment is not None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Prefill layer segments require eager execution"
                    )
                seg_req_id, (seg_start, seg_end), seg_is_final = active_segment
                loop_start = max(seg_start, self.start_layer)
                loop_end = min(seg_end, self.end_layer)
                if loop_start >= loop_end:
                    raise ValueError(
                        f"Empty prefill layer segment [{seg_start}, {seg_end}) "
                        f"for local layers [{self.start_layer}, {self.end_layer})"
                    )
                is_resume = loop_start > self.start_layer
                is_non_final_exit = not seg_is_final and loop_end < self.end_layer

            staged_for_step: set[int] = set(
                getattr(self, "_staged_engram_layers_for_step", None) or ()
            )
            deferred_engram_early: dict[int, typing.Any] = dict(
                getattr(self, "_deferred_engram_early", None) or {}
            )
            all_engrams = _local_engrams_with_layer_idx(self)
            max_engram_idx = max((idx for idx, _ in all_engrams), default=-1)
            post_engram_prefetch_idx = (
                max(loop_start, max_engram_idx + 1)
                if max_engram_idx >= 0
                else loop_start
            )
            seg_engrams = tuple(
                (idx, engram)
                for idx, engram in all_engrams
                if loop_start <= idx < loop_end
            )
            saved_engram_early: dict[int, typing.Any] = {}
            saved_engram_hashes: dict[int, torch.Tensor] = {}

            engram_hashes: torch.Tensor | None = None
            engram_mask: torch.Tensor | None = None
            steer_rows: torch.Tensor | None = None
            full_steer_rows: torch.Tensor | None = None
            full_lora_rows: torch.Tensor | None = None
            final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call
            carried_topk_indices: torch.Tensor | None = None
            carried_topk_source_layer: int | None = None

            if is_resume:
                carry = getattr(self, "_paused_prefill_carry", None)
                if carry is None:
                    raise RuntimeError(
                        f"Cannot resume prefill layer segment [{loop_start}, {loop_end}) "
                        f"for req_id={seg_req_id!r}: no paused prefill carry"
                    )
                if carry.req_id != seg_req_id:
                    raise RuntimeError(
                        f"Paused prefill carry req_id mismatch: expected "
                        f"{carry.req_id!r}, got {seg_req_id!r}"
                    )
                if carry.next_layer != loop_start:
                    raise RuntimeError(
                        f"Paused prefill carry layer mismatch: expected "
                        f"next_layer={carry.next_layer}, got start_layer={loop_start}"
                    )
                if carry.full_num_tokens != full_num_tokens:
                    raise RuntimeError(
                        f"Paused prefill carry token count mismatch: expected "
                        f"{carry.full_num_tokens}, got {full_num_tokens}"
                    )
                self._paused_prefill_carry = None
                if (
                    carry.saved_topk_indices is not None
                    and getattr(self, "topk_indices_buffer", None) is not None
                ):
                    self.topk_indices_buffer[:full_num_tokens].copy_(
                        carry.saved_topk_indices
                    )
                    if (
                        is_non_final_exit
                        and self._segment_topk_source_layer(loop_end)
                        == carry.saved_topk_source_layer
                    ):
                        carried_topk_indices = carry.saved_topk_indices
                        carried_topk_source_layer = carry.saved_topk_source_layer
                residual = carry.residual
                if carry.is_unreduced_parts:
                    hidden_states = (
                        carry.parts_cls(carry.hidden_states)
                        if carry.parts_cls is not None
                        else sp_prefill.unreduced_parts(carry.hidden_states)
                    )
                else:
                    hidden_states = carry.hidden_states
                post_mix = carry.post_mix
                res_mix = carry.res_mix
                pre_mix = carry.pre_mix
                decoder_compacted = carry.decoder_compacted
                aux_hidden_states = list(carry.aux_hidden_states)
                pending_aux_out = carry.pending_aux_out
                encoder_only = (
                    carry.encoder_only
                    and get_pp_group().is_last_rank
                    and not torch.cuda.is_current_stream_capturing()
                )
                lora_step_active = carry.lora_step_active
                first_lora_layer = (
                    lora_rt.first_adapted_layer
                    if (lora_step_active and lora_rt is not None)
                    else None
                )
                sp = carry.sp_rows
                if sp is not None:
                    expected_sp = sp_prefill.plan_rows(
                        full_num_tokens,
                        self.prefill_sp_min_rows,
                        get_tensor_model_parallel_world_size(),
                        get_tensor_model_parallel_rank(),
                        unreduced=self.prefill_sp_unreduced,
                    )
                    if expected_sp != sp:
                        raise RuntimeError(
                            f"Paused prefill SP layout mismatch: saved {sp}, "
                            f"current {expected_sp}"
                        )
                if decoder_compacted and ced_indices is not None:
                    positions = gather_rows(positions, ced_indices)
                    if input_ids is not None:
                        input_ids = gather_rows(input_ids, ced_indices)
                l2_prefetch.maybe_reset_persisting_l2(full_num_tokens)
                if self.glp is not None:
                    if carry.glp_full_rows is not None:
                        self.glp.step_active = carry.glp_step_active
                        full_steer_rows = carry.glp_full_rows
                    else:
                        full_steer_rows = self.glp.step_rows(full_num_tokens)
                    if decoder_compacted and ced_indices is not None:
                        steer_rows = gather_rows(full_steer_rows, ced_indices)
                    elif sp is not None:
                        steer_rows = sp.local_slice(full_steer_rows)
                    else:
                        steer_rows = full_steer_rows
                if lora_step_active:
                    assert lora_rt is not None
                    if not lora_rt.weights_bound:
                        self.bind_lora_weights()
                    lora_rt.step_active = True
                    full_lora_rows = (
                        carry.lora_full_rows
                        if carry.lora_full_rows is not None
                        else lora_rt.step_rows(full_num_tokens)
                    )
                    lora_rt._active_rows = (
                        gather_rows(full_lora_rows, ced_indices)
                        if decoder_compacted and ced_indices is not None
                        else full_lora_rows
                    )
                lite_moe = getattr(self, "lite_moe", None)
                if (
                    lite_moe is not None
                    and decoder_compacted
                    and ced_indices is not None
                    and lite_moe.should_launch()
                ):
                    lite_moe.set_active_rows(
                        gather_rows(
                            lite_moe.step_rows(full_num_tokens),
                            ced_indices,
                        )
                    )
                saved_engram_early = {
                    idx: val
                    for idx, val in carry.saved_engram_early.items()
                    if idx >= loop_end
                }
                for idx, val in deferred_engram_early.items():
                    if idx >= loop_end and idx not in saved_engram_early:
                        saved_engram_early[idx] = val
                saved_engram_hashes = {
                    idx: val
                    for idx, val in carry.saved_engram_hashes.items()
                    if idx >= loop_end
                }
                if any(idx >= loop_end for idx, _ in all_engrams):
                    self._pending_engram_stage = None
                if seg_engrams and input_ids is not None and not decoder_compacted:
                    engram_mask = input_ids
                    engram_hashes = self.prepared_engram_hashes[:full_num_tokens]
                    if self.disk_engram:
                        unstaged = [
                            (idx, engram)
                            for idx, engram in seg_engrams
                            if idx not in staged_for_step
                        ]
                        if unstaged:
                            if all(
                                idx in carry.saved_engram_hashes
                                for idx, _ in unstaged
                            ):
                                for idx, engram in unstaged:
                                    plane = engram_hashes[:, engram.layer_hash_index]
                                    plane.copy_(carry.saved_engram_hashes[idx])
                                    embed_hashes = getattr(
                                        getattr(engram, "embed_tokens", None),
                                        "hashes",
                                        None,
                                    )
                                    if (
                                        embed_hashes is not None
                                        and embed_hashes.data_ptr() != plane.data_ptr()
                                    ):
                                        embed_hashes[:full_num_tokens].copy_(plane)
                                if (
                                    getattr(
                                        getattr(self, "engram_hash", None),
                                        "num_tokens",
                                        None,
                                    )
                                    is not None
                                ):
                                    self.engram_hash.num_tokens.fill_(full_num_tokens)
                            else:
                                query_start_loc, lookback_ids = (
                                    _resolve_engram_query_start_loc(
                                        self, input_ids, lookback_token_ids
                                    )
                                )
                                self.engram_hash.run_native(
                                    input_ids,
                                    query_start_loc,
                                    lookback_ids,
                                    engram_hashes,
                                )
                            stream = (
                                torch.cuda.current_stream(input_ids.device)
                                if input_ids.is_cuda
                                else None
                            )
                            for idx, engram in unstaged:
                                saved_val = carry.saved_engram_early.get(idx)
                                layer_early = (
                                    saved_val() if callable(saved_val) else saved_val
                                )
                                engram.stage_rows(full_num_tokens, stream, layer_early)
                    elif self.engram_hash is not None:
                        if all(
                            idx in carry.saved_engram_hashes
                            for idx, _ in seg_engrams
                        ):
                            for idx, engram in seg_engrams:
                                engram_hashes[:, engram.layer_hash_index].copy_(
                                    carry.saved_engram_hashes[idx]
                                )
                            # The lookup writes zeros past this count, and a decode
                            # step between the segments left its own row count here.
                            self.engram_hash.num_tokens.fill_(full_num_tokens)
                        else:
                            query_start_loc, lookback_ids = (
                                _resolve_engram_query_start_loc(
                                    self, input_ids, lookback_token_ids
                                )
                            )
                            self.engram_hash.run_native(
                                input_ids,
                                query_start_loc,
                                lookback_ids,
                                engram_hashes,
                            )
                        for _idx, engram in seg_engrams:
                            engram.prepare_embeddings(
                                engram_hashes[:, engram.layer_hash_index]
                            )
            else:
                if active_segment is not None:
                    self._paused_prefill_carry = None
                lora_step_active = bool(lora_rt is not None and lora_rt.step_active)
                first_lora_layer = (
                    lora_rt.first_adapted_layer
                    if (lora_step_active and lora_rt is not None)
                    else None
                )
                sp = None
                # With CED the encoder layers (before ced_decoder_start) still run on
                # every row; the boundary gathers global KV latents and compact carries.
                # Late-layer LoRAs (e.g. L30-37) keep SP prefill across frozen prefix
                # layers L0..first_lora_layer-1 when CED compacts before first_lora_layer
                # (ced_decoder_start <= first_lora_layer). Non-CED prefills (such as
                # prompt_logprobs) run replicated across all layers so layer-20 indexer
                # topk_indices_buffer covers every row.
                sp_layers_available = ced_indices is None or (
                    self.ced_decoder_start is not None
                    and self.start_layer < self.ced_decoder_start
                )
                lora_allows_sp = not lora_step_active or (
                    first_lora_layer is not None
                    and loop_start < first_lora_layer
                    and ced_indices is not None
                    and self.ced_decoder_start is not None
                    and self.ced_decoder_start <= first_lora_layer
                )
                if (
                    self.prefill_sp_min_rows
                    and sp_layers_available
                    and lora_allows_sp
                ):
                    sp = sp_prefill.plan_rows(
                        full_num_tokens,
                        self.prefill_sp_min_rows,
                        get_tensor_model_parallel_world_size(),
                        get_tensor_model_parallel_rank(),
                        unreduced=self.prefill_sp_unreduced,
                    )
                engram_prepared = False

                def _prepare_non_disk_engram() -> None:
                    nonlocal engram_hashes, engram_mask, engram_prepared
                    if (
                        engram_prepared
                        or self.engram_hash is None
                        or input_ids is None
                        or not (active_segment is None or seg_engrams)
                    ):
                        return
                    engram_prepared = True
                    query_start_loc, lookback_ids = (
                        _resolve_engram_query_start_loc(
                            self, input_ids, lookback_token_ids
                        )
                    )
                    engram_mask = input_ids
                    engram_hashes = self.prepared_engram_hashes[
                        : input_ids.shape[0]
                    ]
                    self.engram_hash.run_native(
                        input_ids,
                        query_start_loc,
                        lookback_ids,
                        engram_hashes,
                    )
                    for _idx, engram in seg_engrams:
                        engram.prepare_embeddings(
                            engram_hashes[:, engram.layer_hash_index]
                        )
                    if active_segment is not None:
                        for idx, engram in all_engrams:
                            if idx >= loop_end:
                                saved_engram_hashes[idx] = (
                                    engram_hashes[:, engram.layer_hash_index].clone()
                                )

                if get_pp_group().is_first_rank:
                    if inputs_embeds is not None:
                        hidden_states = (
                            inputs_embeds
                            if sp is None
                            else sp.local_slice(inputs_embeds)
                        )
                    elif sp is not None:
                        if int(getattr(self.embed_tokens, "tp_size", 0)) == 1:
                            # Replicated embed_tokens: look up only this rank's local SP
                            # slice directly (zero RoCE traffic, 0-ULP bit-exact).
                            real = sp.real_rows
                            if real == sp.local_rows:
                                hidden_states = self.embed_tokens(
                                    input_ids[sp.start : sp.start + real]
                                )
                            elif real > 0:
                                hidden_states = torch.empty(
                                    (sp.local_rows, self.config.hidden_size),
                                    dtype=torch.bfloat16,
                                    device=input_ids.device,
                                )
                                hidden_states[:real] = self.embed_tokens(
                                    input_ids[sp.start : sp.start + real]
                                )
                                hidden_states[real:].zero_()
                            else:
                                hidden_states = torch.zeros(
                                    (sp.local_rows, self.config.hidden_size),
                                    dtype=torch.bfloat16,
                                    device=input_ids.device,
                                )
                        else:
                            overlap_engram = (
                                _prepare_non_disk_engram
                                if (
                                    not self.disk_engram
                                    and self.engram_hash is not None
                                    and input_ids is not None
                                    and (active_segment is None or seg_engrams)
                                )
                                else None
                            )
                            hidden_states = sp_prefill.reduce_scatter_embedding(
                                self.embed_tokens,
                                input_ids,
                                sp.padded_rows,
                                on_launched=overlap_engram,
                            )
                            if hidden_states is None:
                                hidden_states = (
                                    self.embed_tokens.forward_reduce_scatter(
                                        input_ids, sp.padded_rows
                                    )
                                )
                    else:
                        hidden_states = self.embed_input_ids(input_ids)
                else:
                    assert intermediate_tensors is not None
                    hidden_states = intermediate_tensors["hidden_states"]
                    if sp is not None:
                        hidden_states = sp.local_slice(hidden_states)

                if self.disk_engram and input_ids is not None:
                    engram_hashes_computed = bool(staged_for_step)
                    if active_segment is not None:
                        if any(idx >= loop_end for idx, _ in all_engrams):
                            self._pending_engram_stage = None
                            saved_engram_early = {
                                idx: val
                                for idx, val in deferred_engram_early.items()
                                if idx >= loop_end
                            }
                            if (
                                engram_hashes_computed
                                and getattr(self, "prepared_engram_hashes", None)
                                is not None
                            ):
                                for idx, engram in all_engrams:
                                    if idx >= loop_end:
                                        saved_engram_hashes[idx] = (
                                            self.prepared_engram_hashes[
                                                : input_ids.shape[0],
                                                engram.layer_hash_index,
                                            ].clone()
                                        )
                    if active_segment is None or seg_engrams:
                        engram_hashes = self.prepared_engram_hashes[
                            : input_ids.shape[0]
                        ]
                        # The gate takes the ids: the image sentinel's rows pass.
                        engram_mask = input_ids
                elif (
                    not engram_prepared
                    and self.engram_hash is not None
                    and input_ids is not None
                ):
                    _prepare_non_disk_engram()

                l2_prefetch.maybe_reset_persisting_l2(full_num_tokens)
                # GLP steering's row marks for the rows the layers hold: this rank's
                # under sequence parallelism, the decoder's once CED compacts the step.
                if self.glp is not None:
                    full_steer_rows = self.glp.step_rows(full_num_tokens)
                    steer_rows = (
                        sp.local_slice(full_steer_rows)
                        if sp is not None
                        else full_steer_rows
                    )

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
                    if steer_rows is not None and full_steer_rows is not None:
                        steer_rows = gather_rows(full_steer_rows, ced_indices)
                    lite_moe = getattr(self, "lite_moe", None)
                    if lite_moe is not None and lite_moe.should_launch():
                        lite_moe.set_active_rows(
                            gather_rows(
                                lite_moe.step_rows(full_num_tokens),
                                ced_indices,
                            )
                        )
                    decoder_compacted = True
                aux_hidden_states: list[torch.Tensor] = []
                pending_aux_out: torch.Tensor | None = None
                encoder_only = (
                    getattr(self, "_ced_encoder_only", False)
                    and get_pp_group().is_last_rank
                    and not torch.cuda.is_current_stream_capturing()
                )
                if lora_step_active:
                    assert lora_rt is not None
                    if not lora_rt.weights_bound:
                        self.bind_lora_weights()
                    full_lora_rows = lora_rt.step_rows(full_num_tokens)
                    lora_rt._active_rows = (
                        gather_rows(full_lora_rows, ced_indices)
                        if decoder_compacted and ced_indices is not None
                        else full_lora_rows
                    )
                lite_moe = getattr(self, "lite_moe", None)
                if (
                    lite_moe is not None
                    and decoder_compacted
                    and ced_indices is not None
                    and lite_moe.should_launch()
                ):
                    lite_moe.set_active_rows(
                        gather_rows(
                            lite_moe.step_rows(full_num_tokens),
                            ced_indices,
                        )
                    )

            deferred_engram_prefetch_targets: list[tuple[int, typing.Any]] = []
            if (
                self.disk_engram
                and active_segment is not None
                and deferred_engram_early
            ):
                for idx, engram in all_engrams:
                    if idx >= loop_end and idx in saved_engram_early:
                        disk_rows = getattr(
                            getattr(engram, "embed_tokens", None),
                            "disk_rows",
                            None,
                        )
                        if disk_rows is not None and callable(
                            getattr(disk_rows, "prefetch", None)
                        ):
                            deferred_engram_prefetch_targets.append((idx, disk_rows))

            if l2_prefetch.ENABLED and not self._l2pf_ready:
                self._build_l2_prefetch()
            first_layer = (
                self.layers[loop_start] if loop_start < loop_end else None
            )
            use_async_sinkhorn = bool(
                first_layer is not None
                and getattr(
                    getattr(first_layer, "mhc", None),
                    "supports_async_sinkhorn",
                    False,
                )
            )
            ced_boundary_event = None
            min_boundary_tokens = int(
                getattr(
                    self,
                    "_ced_boundary_sync_min_tokens",
                    CED_BOUNDARY_SYNC_MIN_TOKENS,
                )
            )
            if (
                min_boundary_tokens > 0
                and full_num_tokens >= min_boundary_tokens
                and not encoder_only
                and positions.is_cuda
                and self.ced_decoder_start is not None
                and loop_start <= self.ced_decoder_start - 2
                and self.ced_decoder_start < loop_end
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
            mhc_l2_ctx = contextlib.nullcontext()
            mhc_local_rows = full_num_tokens if sp is None else sp.local_rows
            _hs_for_dev = (
                hidden_states.packed
                if _is_rank_order_parts(hidden_states)
                else hidden_states
            )
            if (
                (mhc_local_rows >= 512 or full_num_tokens >= 4096)
                and _hs_for_dev is not None
                and _hs_for_dev.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                from spark_ds41.tilelang import mhc as tilelang_mhc

                mhc_l2_ctx = tilelang_mhc.l2_persist_scope(_hs_for_dev.device)

            with (
                kernels.async_sinkhorn(use_async_sinkhorn),
                l2_prefetch.suppress_for_step(suppress_l2pf),
                mhc_l2_ctx,
            ):
                layer = None
                for idx, layer in enumerate(
                    islice(self.layers, loop_start, loop_end),
                    start=loop_start,
                ):
                    boundary_indices = (
                        ced_indices if idx == self.ced_decoder_start else None
                    )
                    boundary_encoder_only = (
                        boundary_indices is not None and encoder_only
                    )
                    if (
                        sp is not None
                        and first_lora_layer is not None
                        and idx >= first_lora_layer
                    ):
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
                        if steer_rows is not None and full_steer_rows is not None:
                            steer_rows = full_steer_rows
                        sp = None
                    if (
                        sp is not None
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
                            for t in (
                                hidden_states,
                                residual,
                                post_mix,
                                res_mix,
                                pre_mix,
                            )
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
                    if (
                        boundary_indices is not None
                        and steer_rows is not None
                        and full_steer_rows is not None
                    ):
                        steer_rows = gather_rows(full_steer_rows, boundary_indices)
                    if (
                        boundary_indices is not None
                        and not boundary_encoder_only
                        and lora_step_active
                        and full_lora_rows is not None
                    ):
                        assert lora_rt is not None
                        lora_rt._active_rows = gather_rows(
                            full_lora_rows, boundary_indices
                        )
                    carry_list = [residual, res_mix, post_mix, pre_mix, hidden_states]
                    hidden_states = pre_mix = post_mix = res_mix = residual = None
                    _nxt_engram = (
                        getattr(self.layers[idx + 1], "engram", None)
                        if (
                            sp is not None
                            and sp.world_size >= 2
                            and engram_hashes is not None
                            and idx + 1 < loop_end
                            and not torch.cuda.is_current_stream_capturing()
                        )
                        else None
                    )
                    if _nxt_engram is not None:
                        _pf_toks = engram_hashes.shape[0]
                        sp_prefill.set_engram_prefetch(
                            lambda _ms, _ss, _e=_nxt_engram, _sp=sp, _nt=_pf_toks: _e.prefetch_sp_rows_async(
                                _sp, _nt, _ms, _ss
                            )
                        )
                    _next_layer = (
                        self.layers[idx + 1] if idx + 1 < loop_end else None
                    )
                    _glp_active = _glp_steers_layer(self.glp, idx)
                    _next_is_engram = (
                        _next_layer is not None
                        and getattr(_next_layer, "engram", None) is not None
                        and engram_hashes is not None
                    )
                    _next_is_ced = (
                        ced_indices is not None and idx + 1 == self.ced_decoder_start
                    )
                    _next_exits_sp_for_lora = (
                        sp is not None
                        and first_lora_layer is not None
                        and idx + 1 == first_lora_layer
                    )
                    _aux_ok = (idx + 1 not in self.aux_hidden_state_layers) or (
                        _next_layer is not None
                        and getattr(_next_layer.mhc, "supports_fused_aux", False)
                    )
                    _ffn_rows = (
                        int(boundary_indices.numel())
                        if boundary_indices is not None and not boundary_encoder_only
                        else (
                            int(carry_list[0].shape[0])
                            if carry_list[0] is not None
                            else full_num_tokens
                        )
                    )
                    _ffn_replicated = sp is None or (
                        boundary_indices is not None and not boundary_encoder_only
                    )
                    _direct_roce_ffn = (
                        _ffn_replicated
                        and not boundary_encoder_only
                        and _next_layer is not None
                        and isinstance(_next_layer, DeepseekV4DecoderLayer)
                        and getattr(_next_layer.mhc, "supports_direct_roce", False)
                        and not _glp_active
                        and not _next_is_engram
                        and not _next_is_ced
                        and not _next_exits_sp_for_lora
                        and _aux_ok
                        and _ffn_rows <= DIRECT_ROCE_MAX_ROWS
                    )
                    # One stream's decode rows, whole and in order, are what the draft
                    # cut scores; a request's prompt or a gathered step is neither.
                    tap_out = (
                        self.mid_cut.tap(idx, full_num_tokens)
                        if getattr(self, "mid_cut", None) is not None
                        and pending_aux_out is None
                        and sp is None
                        and ced_indices is None
                        and input_ids is not None
                        else None
                    )
                    try:
                        hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                            carry_list,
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
                            aux_out=pending_aux_out if tap_out is None else tap_out,
                            glp=self.glp,
                            layer_idx=idx,
                            steer_rows=steer_rows,
                            encoder_only=boundary_encoder_only,
                            direct_roce_ffn=_direct_roce_ffn,
                        )
                    finally:
                        if _nxt_engram is not None:
                            sp_prefill.pop_engram_prefetch()
                    if tap_out is not None:
                        # While this layer's last exchange is on the wire.
                        self.mid_cut.launch(tap_out, input_ids)
                    if getattr(layer, "engram", None) is not None:
                        if getattr(self, "_pending_engram_stage", None) is not None:
                            stage_fn = self._pending_engram_stage
                            self._pending_engram_stage = None
                            stage_fn()
                        elif (
                            getattr(layer.engram, "layer_hash_index", 0) == 0
                            and deferred_engram_prefetch_targets
                        ):
                            _prefetch_deferred_engrams(
                                deferred_engram_prefetch_targets,
                                saved_engram_early,
                            )
                    if (
                        idx >= post_engram_prefetch_idx
                        and getattr(self, "_pending_engram_prefetch", None) is not None
                    ):
                        prefetch_fn = self._pending_engram_prefetch
                        self._pending_engram_prefetch = None
                        prefetch_fn()
                    if boundary_indices is not None:
                        sp = None  # The boundary returns replicated compact decoder rows.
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
                        if (
                            getattr(self, "_pending_engram_prefetch", None)
                            is not None
                        ):
                            prefetch_fn = self._pending_engram_prefetch
                            self._pending_engram_prefetch = None
                            prefetch_fn()
                        if active_segment is not None:
                            self._paused_prefill_carry = None
                        l2_prefetch.join()
                        if self._sink_columns is not None:
                            from spark_ds41.tilelang import columns as columns_mod

                            columns_mod.zero_(self._sink_columns[:full_num_tokens])
                        return _dummy_segment_output(
                            self,
                            full_num_tokens,
                            layer.attn_norm.weight.dtype,
                            positions.device,
                        )
                    if boundary_indices is not None:
                        assert ced_positions is not None
                        positions = ced_positions
                        input_ids = ced_input_ids
                        decoder_compacted = True
                        lite_moe = getattr(self, "lite_moe", None)
                        if lite_moe is not None and lite_moe.should_launch():
                            lite_moe.set_active_rows(
                                gather_rows(
                                    lite_moe.step_rows(full_num_tokens),
                                    boundary_indices,
                                )
                            )
                    if _glp_active:
                        # Only a steered step reads the write here: finish() and
                        # sum() on an idle one cost a pass over every rank's parts.
                        if isinstance(hidden_states, DirectRocePending):
                            hidden_states = hidden_states.materialize()
                        if residual is not None and residual.is_cuda:
                            kernels.wait_sinkhorn(residual.device)
                        self.glp.steer(
                            idx,
                            hidden_states,
                            residual,
                            post_mix,
                            res_mix,
                            steer_rows,
                        )
                    if idx + 1 in self.aux_hidden_state_layers:
                        # Reconstruct the aux hidden state for draft models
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
                            self.layers[idx + 1] if idx + 1 < self.end_layer else None
                        )
                        can_fuse_into_next_pre = (
                            next_layer is not None
                            and getattr(next_layer.mhc, "supports_fused_aux", False)
                            and (
                                getattr(next_layer, "engram", None) is None
                                or (
                                    engram_hashes is None
                                    and not (
                                        self.disk_engram
                                        or self.engram_hash is not None
                                    )
                                )
                            )
                            and (
                                ced_indices is None
                                or idx + 1 != self.ced_decoder_start
                            )
                            and (
                                sp is None
                                or first_lora_layer is None
                                or idx + 1 != first_lora_layer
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
                                    hidden_states,
                                    residual,
                                    post_mix,
                                    res_mix,
                                    out=aux_out,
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

            if deferred_engram_prefetch_targets:
                _prefetch_deferred_engrams(
                    deferred_engram_prefetch_targets,
                    saved_engram_early,
                )
            if getattr(self, "_pending_engram_prefetch", None) is not None:
                prefetch_fn = self._pending_engram_prefetch
                self._pending_engram_prefetch = None
                prefetch_fn()
            if (
                not is_non_final_exit
                and not torch.cuda.is_current_stream_capturing()
            ):
                from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool
                from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

                _sparse_pool = GlobalSparseKVPool.get_active_pool()
                if _sparse_pool is not None:
                    _sparse_pool.end_step()
                _kv_worker = SparkNVMeOffloadingWorker.get_active_worker()
                if _kv_worker is not None and _kv_worker.has_pending_selective_recall:
                    _kv_worker.pump_background_cold_slabs()

            if is_non_final_exit:
                if isinstance(hidden_states, DirectRocePending):
                    hidden_states = hidden_states.materialize()
                if residual is not None and residual.is_cuda:
                    kernels.wait_sinkhorn(residual.device)
                l2_prefetch.join()
                assert seg_req_id is not None
                assert residual is not None
                assert post_mix is not None
                assert res_mix is not None
                assert pre_mix is not None
                is_unreduced = _is_rank_order_parts(hidden_states)
                if is_unreduced:
                    finish_fn = getattr(hidden_states, "finish", None)
                    if callable(finish_fn):
                        finish_fn()
                reusable_ranges = _reusable_buffer_ranges(self)
                saved_hidden = _clone_if_workspace_backed(
                    hidden_states.packed if is_unreduced else hidden_states,
                    self,
                    _ranges=reusable_ranges,
                )
                saved_residual = _clone_if_workspace_backed(
                    residual,
                    self,
                    _ranges=reusable_ranges,
                )
                saved_post_mix = _clone_if_workspace_backed(
                    post_mix,
                    self,
                    _ranges=reusable_ranges,
                )
                saved_res_mix = _clone_if_workspace_backed(
                    res_mix,
                    self,
                    _ranges=reusable_ranges,
                )
                saved_pre_mix = _clone_if_workspace_backed(
                    pre_mix,
                    self,
                    _ranges=reusable_ranges,
                )
                saved_glp_active = bool(
                    self.glp is not None and getattr(self.glp, "step_active", False)
                )
                saved_glp_rows = (
                    full_steer_rows.clone()
                    if saved_glp_active and full_steer_rows is not None
                    else None
                )
                saved_lora_rows = (
                    full_lora_rows.clone()
                    if lora_step_active and full_lora_rows is not None
                    else None
                )
                next_topk_src = self._segment_topk_source_layer(loop_end)
                if next_topk_src is not None:
                    if (
                        carried_topk_indices is not None
                        and carried_topk_source_layer == next_topk_src
                    ):
                        saved_topk_indices = carried_topk_indices
                    else:
                        saved_topk_indices = self.topk_indices_buffer[
                            :full_num_tokens
                        ].clone()
                    saved_topk_source_layer: int | None = next_topk_src
                else:
                    saved_topk_indices = None
                    saved_topk_source_layer = None
                self._paused_prefill_carry = PausedPrefillCarry(
                    req_id=seg_req_id,
                    next_layer=loop_end,
                    full_num_tokens=full_num_tokens,
                    residual=saved_residual,
                    hidden_states=saved_hidden,
                    post_mix=saved_post_mix,
                    res_mix=saved_res_mix,
                    pre_mix=saved_pre_mix,
                    is_unreduced_parts=is_unreduced,
                    parts_cls=type(hidden_states) if is_unreduced else None,
                    sp_rows=sp,
                    decoder_compacted=decoder_compacted,
                    encoder_only=encoder_only,
                    aux_hidden_states=aux_hidden_states,
                    pending_aux_out=pending_aux_out,
                    saved_engram_early=saved_engram_early,
                    saved_engram_hashes=saved_engram_hashes,
                    glp_step_active=saved_glp_active,
                    glp_full_rows=saved_glp_rows,
                    lora_step_active=lora_step_active,
                    lora_full_rows=saved_lora_rows,
                    saved_topk_indices=saved_topk_indices,
                    saved_topk_source_layer=saved_topk_source_layer,
                )
                return _dummy_segment_output(
                    self,
                    full_num_tokens,
                    saved_residual.dtype,
                    positions.device,
                )

            if active_segment is not None:
                self._paused_prefill_carry = None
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
            out = (
                self._graph_out(None, full_num_tokens)
                if last_rank and rows_here
                else None
            )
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
                        hidden_states,
                        pre_mix,
                        columns=columns,
                        column=self._sink_column,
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
                hidden_states = scatter_rows(
                    hidden_states, ced_indices, full_num_tokens
                )
            if (
                not getattr(self, "_sink_bos_captured", True)
                and self._sink_bos_hidden is not None
                and last_rank
                and input_ids is not None
                and positions is not None
                and positions.shape[0] > 0
                and hidden_states.shape[0] > 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                if (
                    int(input_ids[0].item()) == self._sink_bos_token_id
                    and int(positions[0].item()) == 0
                ):
                    h0 = hidden_states[0].float()
                    self._sink_bos_hidden.copy_(h0 / h0.norm().clamp_min(1e-12))
                    self._sink_bos_captured = True
            if not get_pp_group().is_first_rank:
                remote_aux = self.collect_remote_aux_hidden_states(
                    intermediate_tensors
                )
                if remote_aux:
                    aux_hidden_states = remote_aux + aux_hidden_states
            if len(aux_hidden_states) > 0:
                return hidden_states, aux_hidden_states
            return hidden_states
        finally:
            if lora_rt is not None:
                lora_rt._active_rows = None
            if getattr(self, "lite_moe", None) is not None:
                self.lite_moe.set_active_rows(None)
            if hasattr(self, "_active_prefill_segment"):
                self._active_prefill_segment = None
            if hasattr(self, "_staged_engram_layers_for_step"):
                self._staged_engram_layers_for_step = None
            if hasattr(self, "_deferred_engram_early"):
                self._deferred_engram_early = {}
            if hasattr(self, "_step_ced_has_indices"):
                self._step_ced_has_indices = None
            self._pending_engram_stage = None
            self._pending_engram_prefetch = None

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
        from spark_ds41.cluster_features import configure_expert_offload

        eo = configure_expert_offload(vllm_config)
        slot_target = eo.slots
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

        dynamic_req = EXPERT_DYNAMIC_SLOTS
        static_override = eo.static_slots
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
            Path(eo.cache_dir)
            if eo.cache_dir
            else (Path.home() / ".cache" / "vllm" / "ds41_expert_slots")
        )
        cache_dir = cache_root / model_tag / f"tp{tp_size}-rank{tp_rank}"
        disk_cache = ExpertDiskCache(cache_dir)

        half_life = eo.half_life
        protect_rows = eo.prefill_protect_rows

        hotlist_spec = eo.hotlist
        hotlist_mode = eo.hotlist_mode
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

        use_global_pool = eo.global_pool
        global_slots_override = eo.global_slots
        offload_dspark = eo.offload_dspark

        pool = None
        if use_global_pool:
            pool_total_slots = (
                global_slots_override if global_slots_override > 0 else total_slot_budget
            )
            dspark_slots = eo.dspark_slots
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
                lookahead_cap=eo.lookahead_cap,
                lru_window_frac=eo.lru_window_frac,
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

        from spark_ds41.cluster_features import get_expert_offload_config

        eo = get_expert_offload_config(getattr(self, "_vllm_config", None))
        if not eo.lookahead:
            return

        moe_entries = list(self._iter_slot_cached_moe_layers())
        if len(moe_entries) < 2:
            return

        from spark_ds41.expert_slots import RouterLookaheadPredictor

        protect_rows = eo.prefill_protect_rows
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
                prev_nw is not None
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
            top_k = max(1, min(8, eo.lookahead_topk))
            bias = getattr(next_gate, "e_score_correction_bias", None)
            predictor = RouterLookaheadPredictor(
                gate_w,
                bias,
                top_k=top_k,
                max_rows=max(int(protect_rows), 128),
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
            from spark_ds41.worker.packed_bf16 import packed_bf16_supported

            params_dtype = getattr(
                getattr(vllm_config, "model_config", None),
                "dtype",
                torch.get_default_dtype(),
            )
            use_packed_lm_head = (
                getattr(
                    getattr(vllm_config, "kernel_config", None),
                    "linear_backend",
                    None,
                )
                == "tilelang"
                and packed_bf16_supported(config.hidden_size, params_dtype)
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
                lm_head_quantization="packed_bf16" if use_packed_lm_head else None,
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

    def get_sink_bos_hidden(self) -> torch.Tensor | None:
        """Unit-normalized post-final-RMSNorm hidden vector of position-0 BOS,
        captured once during eager warmup for the secondary BOS-cosine sink gate."""
        if (
            self.model._sink_bos_hidden is not None
            and self.model._sink_bos_captured
        ):
            return self.model._sink_bos_hidden
        return None

    def get_graph_output_buffers(
        self,
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        """The buffers a captured forward writes its hidden states and auxiliary
        hidden states into (rows: the largest CUDA graph); None without graphs."""
        return self.model._graph_outputs

    def set_prefill_layer_segment(
        self,
        req_id: str | None,
        segment: tuple[int, int] | None,
        *,
        is_final: bool = True,
    ) -> None:
        self.model.set_prefill_layer_segment(req_id, segment, is_final=is_final)

    def clear_paused_prefill(
        self, req_ids: Iterable[str] | None = None
    ) -> bool:
        return self.model.clear_paused_prefill(req_ids)

    def has_paused_prefill(self) -> bool:
        return self.model.has_paused_prefill()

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
        if getattr(self, "_already_called_process_weights_after_loading", False):
            return
        self.model.finalize_mhc_broadcast_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV4Attention):
                module.setup_wo_projection()
            if isinstance(module, DeepseekV4MoE):
                module.trim_padded_moe()
            if isinstance(module, Engram):
                module.process_weights_after_loading()
        self.model.finalize_expert_slot_cache()
        self.model.bind_lora_weights()
        self._already_called_process_weights_after_loading = True
