# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 Full/Reindex/Reuse topology: caches, metadata and ownership. The TileLang
layer (``tilelang/attention.py``) runs the indexer and sparse MLA kernels."""

import contextlib
from dataclasses import dataclass
from typing import Any, cast

import regex as re
import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
    is_breakable_cudagraph_enabled,
)
from vllm.config import CacheConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    model_parallel_is_initialized,
    tensor_model_parallel_all_gather,
)
import vllm.envs as envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers import linear as linear_layers
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearMethodBase,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.parameter import BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs
from spark_ds41.direct_io.weight_transfer import copy_weight
from spark_ds41.model import ced, kernels, l2_prefetch, sp_prefill
from spark_ds41.model.compressor import DeepseekCompressor
from spark_ds41.model.quant_config import Block32FP8LinearMethod
from spark_ds41.model.sparse_mla import (
    SLOT_DTYPE,
    DeepseekV41Backend,
    DeepseekV41Metadata,
    tilelang_builder_kernels,
)
from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.gemm import DECODE_ROWS
from spark_ds41.tilelang.indexer import CANDIDATE_BLOCKS


@dataclass(slots=True)
class _QueryInputs:
    """Query projection inputs carried through deferred and tiled extend paths.

    ``wq_b_mid`` is the pre-gathered BF16 down-projection (``local_qr @ A``)
    used by Path B sharded-head SP so ``wq_b`` LoRA never touches uninitialized
    ``q_cast.rows`` or lossy MXFP8 activations. ``qr_valid`` is False whenever
    ``qr`` is an uninitialized ``MXFP8Rows.rows`` placeholder.
    """

    qr: torch.Tensor
    q_cast: Any
    wq_b_mid: torch.Tensor | dict[int, torch.Tensor] | None = None
    qr_valid: bool = True


def _active_loras_of(attn: Any) -> tuple[tuple[Any, Any], ...]:
    """Return active ``(sharded_lora, lora_runtime)`` pairs bound to ``attn``."""
    if not getattr(attn, "_dsv41_lora_active", False):
        return ()
    loras = getattr(attn, "_dsv41_loras", ())
    if loras:
        return tuple(
            (lora, rt)
            for lora, rt in loras
            if lora is not None and rt is not None and rt.step_active
        )
    active_fn = getattr(attn, "_active_lora", None)
    if callable(active_fn):
        lora, lora_rt = active_fn()
        if lora is not None and lora_rt is not None:
            return ((lora, lora_rt),)
        return ()
    lora_rt = getattr(attn, "_dsv41_lora_runtime", None)
    lora = getattr(attn, "_dsv41_lora", None)
    if lora is not None and lora_rt is not None and lora_rt.step_active:
        return ((lora, lora_rt),)
    return ()
from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import aux_stream
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
    retain_cuda_graph_capture_resource,
    use_preallocated_workspace,
)

logger = init_logger(__name__)

# Validation only: under a sequence-parallel indexer split, every rank also runs
# the full-row indexer twice and compares its own rows with the split result.
_INDEX_SPLIT_CHECK = False

_WQA_OVERLAP_EVENTS: dict[torch.device, tuple[torch.cuda.Event, torch.cuda.Event]] = {}


def _wqa_overlap_events(
    device: torch.device,
) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and device.index is None
        else device
    )
    pair = _WQA_OVERLAP_EVENTS.get(dev)
    if pair is None:
        with torch.cuda.device(dev):
            pair = (torch.cuda.Event(), torch.cuda.Event())
        _WQA_OVERLAP_EVENTS[dev] = pair
    return pair


def _source(prefix, layer):
    return re.sub(r"(layers\.)\d+", rf"\g<1>{layer}", prefix)


def _has_active_selective_recall() -> bool:
    from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

    worker = SparkNVMeOffloadingWorker.get_active_worker()
    return worker is not None and worker.has_pending_selective_recall


def _has_nvme_selective_recall_configured() -> bool:
    """TP-consistent static check: True iff the active NVMe offload worker was
    configured with an index ring for selective recall (uniform across all ranks,
    unlike rank-local ``has_pending_selective_recall``)."""
    from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

    worker = SparkNVMeOffloadingWorker.get_active_worker()
    return worker is not None and getattr(worker, "_index_engine", None) is not None


def _native_linear(layer):
    method = layer.quant_method
    if kernels.is_native_linear_method(method):
        return
    if type(method) is UnquantizedLinearMethod:
        layer.quant_method = kernels.linear_method()
        return
    raise ValueError("V4.1 attention only supports native linear methods")


class _Cache(nn.Module, AttentionLayerBase):
    def __init__(self, config, prefix, *, kind, ratio=1, window=0, draft=False):
        super().__init__()
        self.prefix, self.kind, self.ratio, self.window = prefix, kind, ratio, window
        self.draft = draft
        if kind == "swa":
            explicit_swa = getattr(config.cache_config, "swa_block_size", None)
            if explicit_swa:
                self.block_size = explicit_swa
            else:
                from spark_ds41.cluster_features import get_sparse_kv_pool_config

                sp_cfg = get_sparse_kv_pool_config(config)
                self.block_size = (
                    sp_cfg.swa_block_size
                    if sp_cfg.enabled
                    else getattr(CacheConfig, "DEFAULT_DS41_SWA_BLOCK_SIZE", 128)
                )
        else:
            self.block_size = config.cache_config.block_size
        self.kv_cache = torch.tensor([])
        context = config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate V4.1 cache {prefix}")
        context[prefix] = self

    def bind_kv_cache(self, cache):
        # Keep allocator page stride: padding belongs to the allocator, not the ABI.
        self.kv_cache = cache.view(cache.shape[0], -1)

    def get_kv_cache_spec(self, config):
        # No V4.1 kernel uses a slot its block's owner has not written, as in
        # DeepSeek's reference: windows start at the request's replay start, the
        # sparse MLA never loads a masked entry, the indexer reads no key past the
        # visible positions, and the compressor reads only a slot it wrote.
        # Reused blocks need no zeros.
        common = dict(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512 if self.kind == "swa" else 68,
            state_content_bytes=(
                528
                if self.kind == "swa"
                else 68
            ),
            dtype=torch.uint8,
            tokens_per_state=self.ratio,
            cache_dtype_str="dsv41",
            alignment=None,
            uses_only_written_slots=True,
        )
        return MLAAttentionSpec(**common)

    def get_kv_cache_config(self, config):
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )
        common = dict(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512 if self.kind == "swa" else 68,
            state_content_bytes=(
                528
                if self.kind == "swa"
                else 68
            ),
            dtype=torch.uint8,
            tokens_per_state=self.ratio,
            cache_dtype_str="dsv41",
            alignment=None,
            uses_only_written_slots=True,
        )
        if self.kind == "swa":
            boundary = ced.ced_decoder_start(config.model_config.hf_config)
            layer_id = int(re.search(r"layers\.(\d+)", self.prefix).group(1))
            bounded_replay = self.draft or (
                boundary is not None and layer_id >= boundary
            )
            spec = MLAAttentionSpec(**common)
            if not bounded_replay:
                return SlidingWindowManager.layer_config(
                    spec, sliding_window=self.window
                )
            from spark_ds41.model.ced_cache import CEDWindowManager

            # The scheduler shares a single prefix limit across decoder and
            # draft groups. Leave enough prompt for the longest replay.
            return CEDWindowManager.layer_config(
                spec,
                sliding_window=self.window,
                extra_retained_tokens=int(self.draft),
                bounded_replay=True,
                replay_tokens=ced.PromptReplay.from_vllm_config(config).prefix_reserve,
            )
        return FullAttentionManager.layer_config(MLAAttentionSpec(**common))

    def get_attn_backend(self):
        return DeepseekV41Backend

    def forward(self):
        raise RuntimeError("V4.1 caches are consumed by their owning attention layer")


class _WOProjectionWeightMethod(LinearMethodBase):
    """Keep checkpoint FP8 tensors unmodified for the fused WO projection."""

    def __init__(self, original):
        if not isinstance(original, Block32FP8LinearMethod):
            raise ValueError("V4.1 output projection requires block32 FP8 weights")
        self.original = original

    def create_weights(self, *args, **kwargs):
        return self.original.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer):
        if layer.weight.dtype != torch.float8_e4m3fn:
            raise ValueError("V4.1 output projection requires FP8 checkpoint weights")
        if not hasattr(layer, "weight_scale_inv"):
            raise ValueError("V4.1 output projection requires checkpoint scales")
        if layer.weight_scale_inv.dtype != torch.float8_e8m0fnu:
            raise ValueError("V4.1 output projection requires UE8M0 checkpoint scales")

    def apply(self, layer, x, bias=None):
        raise RuntimeError("V4.1 WO weights are consumed only by the fused projection")


class _PaddedMergedColumnParallelLinear(ColumnParallelLinear):
    """Hybrid merged projection: TP-sharded at decode, replicated at prefill/SP.

    Stacks ``output_sizes`` into one logical ``sum(output_sizes)``-row weight padded
    to a multiple of ``tp_size * 32`` (with zero weights and unit scales in any
    trailing pad rows). Because the weight is row-major, both the full logical
    ``[:logical_output_size]`` view and this rank's contiguous TP decode shard
    ``[r * part : (r + 1) * part]`` are zero-copy views of ``self.weight``:
    - Decode (``rows <= DECODE_ROWS`` outside SP prefill) projects this rank's
      ``part_output_size`` shard and ``all_gather(dim=-1)``s back to
      ``logical_output_size`` columns (prefetching only the TP shard into L2).
    - Prefill, wide decode (``rows > DECODE_ROWS``) and SP prefill project the
      full ``logical_output_size`` view locally without any TP all-gather.
    """

    replicated_sp_prefill = True

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        gather_output: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config=None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        if bias:
            raise ValueError("_PaddedMergedColumnParallelLinear does not support bias")
        if any(size % 32 != 0 for size in output_sizes):
            raise ValueError(
                f"merged output_sizes {output_sizes} must be multiples of 32"
            )
        self.logical_output_sizes = list(output_sizes)
        self.logical_output_size = sum(output_sizes)
        world_size = (
            1
            if disable_tp
            else (
                tp_size
                if tp_size is not None
                else get_tensor_model_parallel_world_size()
            )
        )
        rank = (
            0
            if disable_tp
            else (
                tp_rank
                if tp_rank is not None
                else get_tensor_model_parallel_rank()
            )
        )
        block = world_size * 32
        padded_output_size = cdiv(self.logical_output_size, block) * block
        self.part_output_size = padded_output_size // world_size
        super().__init__(
            input_size=input_size,
            output_size=padded_output_size,
            bias=False,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=True,
        )
        self.tp_rank = rank
        self.tp_size = world_size
        self.gather_output = gather_output
        self.output_size_per_partition = self.part_output_size
        self._init_pad_rows()
        self._refresh_views()

    def _refresh_views(self) -> None:
        r0 = self.tp_rank * self.part_output_size
        r1 = r0 + self.part_output_size
        w = getattr(self, "weight", None)
        if w is not None:
            self.full_weight = w[: self.logical_output_size]
            self.shard_weight = w[r0:r1]
        s = getattr(self, "weight_scale_inv", None)
        if s is not None:
            block_n = getattr(self, "weight_block_size", [32, 32])[0]
            self.full_weight_scale_inv = s[: self.logical_output_size // block_n]
            self.shard_weight_scale_inv = s[r0 // block_n : r1 // block_n]

    def _init_pad_rows(self, param: nn.Parameter | None = None) -> None:
        if self.output_size <= self.logical_output_size:
            return
        pad_start = self.logical_output_size
        targets = (
            (param,)
            if param is not None
            else tuple(
                p
                for p in (
                    getattr(self, "weight", None),
                    getattr(self, "weight_scale_inv", None),
                )
                if p is not None
            )
        )
        for p in targets:
            if p.data.device.type == "meta":
                continue
            if isinstance(p, BlockQuantScaleParameter) or p is getattr(
                self, "weight_scale_inv", None
            ):
                block_n = getattr(self, "weight_block_size", [32, 32])[0]
                row0 = pad_start // block_n
                if p.dtype == torch.float8_e8m0fnu:
                    p.data.view(torch.uint8)[row0:].fill_(0x7F)
                else:
                    p.data[row0:].fill_(1.0)
            else:
                p.data[pad_start:].zero_()

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        if loaded_shard_id is None:
            logical_start = 0
            logical_size = self.logical_output_size
        else:
            if not (
                isinstance(loaded_shard_id, int)
                and 0 <= loaded_shard_id < len(self.logical_output_sizes)
            ):
                raise ValueError(
                    f"Shard id should be between 0 and {len(self.logical_output_sizes) - 1}. "
                    f"Got shard id {loaded_shard_id}."
                )
            logical_start = sum(self.logical_output_sizes[:loaded_shard_id])
            logical_size = self.logical_output_sizes[loaded_shard_id]
        logical_end = logical_start + logical_size
        output_dim = getattr(param, "output_dim", 0)
        is_scale = isinstance(param, BlockQuantScaleParameter) or param is getattr(
            self, "weight_scale_inv", None
        )
        block_n = getattr(self, "weight_block_size", [32, 32])[0] if is_scale else 1
        shard_start = logical_start // block_n
        shard_end = logical_end // block_n
        if loaded_weight.shape[output_dim] != shard_end - shard_start:
            raise ValueError(
                f"Expected shard {loaded_shard_id} output size "
                f"{shard_end - shard_start}, got {loaded_weight.shape[output_dim]}"
            )
        dst = param.data.narrow(output_dim, shard_start, shard_end - shard_start)
        copy_weight(dst, loaded_weight)
        if self.output_size > self.logical_output_size:
            self._init_pad_rows(param)
        self._refresh_views()

    weight_loader_v2 = weight_loader

    def _uses_decode_shard(self, rows: int) -> bool:
        return (
            self.tp_size > 1
            and self.gather_output
            and rows <= DECODE_ROWS
            and sp_prefill.current() is None
        )

    def _project_local(self, input_: torch.Tensor) -> torch.Tensor:
        from spark_ds41.tilelang.linear import (
            TileLangFP8LinearMethod,
            _apply_block32,
        )

        if isinstance(self.quant_method, TileLangFP8LinearMethod):
            return _apply_block32(self, input_, out_cols=self.part_output_size)
        return self.quant_method.apply(self, input_)

    def _gather_local(self, local_out: torch.Tensor) -> torch.Tensor:
        return linear_layers.tensor_model_parallel_all_gather(local_out)[
            ..., : self.logical_output_size
        ]

    def forward(self, input_):
        from spark_ds41.tilelang.linear import (
            TileLangFP8LinearMethod,
            _apply_block32,
        )

        rows = (
            input_.shape[0]
            if input_.ndim == 2
            else input_.numel() // self.input_size
        )
        if self._uses_decode_shard(rows):
            output = self._gather_local(self._project_local(input_))
        else:
            if isinstance(self.quant_method, TileLangFP8LinearMethod):
                output = _apply_block32(
                    self, input_, out_cols=self.logical_output_size
                )
            else:
                output = self.quant_method.apply(self, input_)[
                    ..., : self.logical_output_size
                ]
        return (output, None) if self.return_bias else output


class DeepseekV4Indexer(nn.Module):
    def __init__(self, config, prefix, *, owns_k, k_cache, ratio):
        super().__init__()
        hf = config.model_config.hf_config
        self.prefix, self.owns_k, self.k_cache = prefix, owns_k, k_cache
        # Replicating the small indexer avoids reducing a rows-by-context score
        # matrix across TP ranks. Every rank selects from all index heads.
        self.heads = hf.index_n_heads
        self.wq_b = ReplicatedLinear(
            hf.q_lora_rank,
            hf.index_n_heads * 128,
            bias=False,
            return_bias=False,
            quant_config=config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        _native_linear(self.wq_b)
        # Indexer Q-B reads the normalized q latent's MXFP8 cast alongside attention Q-B.
        self.wq_b.tilelang_mxfp8_input = True
        self.wq_b.tilelang_rope_mxfp4 = (128, hf.qk_rope_head_dim)
        self.weights_proj = ReplicatedLinear(
            hf.hidden_size,
            hf.index_n_heads,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        from spark_ds41.tilelang.linear import (
            TileLangScaledLinearMethod,
        )

        # DeepSeek scales the head weights by (heads * head_dim) ** -0.5, a
        # power of two folded exactly into the projection.
        self.weights_proj.quant_method = TileLangScaledLinearMethod(
            (hf.index_n_heads * 128) ** -0.5
        )
        if owns_k:
            self.wk = ReplicatedLinear(
                512,
                128,
                bias=False,
                return_bias=False,
                quant_config=None,
                prefix=f"{prefix}.wk",
            )
            self.wk.quant_method = kernels.linear_method()
            self.k_norm = kernels.rms_norm(128, hf.rms_norm_eps)
            # _write_index_keys fuses k_norm with RoPE and MXFP4 quantization.
            self.k_norm.declare_kernels = lambda: None
        self.ratio = ratio


class DeepseekV4Attention(nn.Module, AttentionLayerBase):
    """The V4.1 attention layer: caches, metadata, projections and ownership. Its
    kernels are the TileLang layer's (``DeepseekV41TileLangAttention``), which
    defines ``_check_attention_rows``, ``_attention_scratch_specs``,
    ``_quantize_index_query``, ``_write_index_keys``, ``_index_chunk`` and
    ``_attend``."""

    backend_cls = DeepseekV41Backend
    # Index scores need bounded row scratch; extend attention tiles above
    # EXTEND_TILE so Q, attention output, and Lane 0 metadata stay bounded
    # independently of max_num_batched_tokens.
    INDEX_CHUNK = 256
    DECODE_CHUNK = 64
    EXTEND_TILE = 8192
    _l2pf_wo = None
    _l2pf_comp = None

    @classmethod
    def get_padded_num_q_heads(cls, num_heads):
        return num_heads

    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer=None,
        aux_stream_list=None,
    ):
        super().__init__()
        self.config = vllm_config
        hf = vllm_config.model_config.hf_config
        self.prefix = prefix
        layer_match = re.search(r"layers\.(\d+)", prefix)
        if layer_match is None:
            raise ValueError("V4.1 attention prefix must contain a layer index")
        self.layer_id = int(layer_match.group(1))
        self.hidden_size, self.head_dim = hf.hidden_size, hf.head_dim
        self.rope_head_dim = hf.qk_rope_head_dim
        tp = get_tensor_model_parallel_world_size()
        self.n_heads = hf.num_attention_heads
        self.n_local_heads = hf.num_attention_heads // tp
        self.n_local_groups = hf.o_groups // tp
        self.n_groups, self.o_lora_rank = hf.o_groups, hf.o_lora_rank
        self.q_lora_rank, self.window_size = hf.q_lora_rank, hf.sliding_window
        spec = vllm_config.speculative_config
        self.is_draft = (
            self.layer_id >= hf.num_hidden_layers
            and spec is not None
            and spec.use_dspark()
        )
        boundary = ced.ced_decoder_start(hf)
        self.is_ced_decoder = (
            not self.is_draft and boundary is not None and self.layer_id >= boundary
        )
        # With a CED decoder the drafter's context rows are its kept rows, so a
        # draft window starts at CED's replay start (bind_draft_replay_start).
        self._draft_replays = self.is_draft and boundary is not None
        self._draft_replay_start: torch.Tensor | None = None
        self.swa_width = self.window_size
        if self.is_draft:
            from vllm.v1.attention.backends.mla.compressor_utils import (
                get_dspark_swa_index_width,
            )

            self.swa_width = get_dspark_swa_index_width(
                self.window_size, spec.num_speculative_tokens
            )
        self.capacity = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.compress_ratio = (
            hf.compress_ratios[self.layer_id]
            if self.layer_id < len(hf.compress_ratios)
            else 0
        )
        self._main_page = vllm_config.cache_config.block_size // max(
            self.compress_ratio, 1
        )
        self._main_width = (
            self.max_model_len + vllm_config.cache_config.block_size - 1
        ) // vllm_config.cache_config.block_size
        self._index_page, self._index_width = self._main_page, self._main_width
        self.is_kv_source = self.layer_id in hf.kv_source_layer_ids
        self.is_index_source = self.layer_id in hf.index_source_layer_ids
        self.kv_source_layer_id = (
            max(s for s in hf.kv_source_layer_ids if s <= self.layer_id)
            if self.compress_ratio
            else None
        )
        self.index_source_layer_id = (
            max(s for s in hf.index_source_layer_ids if s <= self.layer_id)
            if self.compress_ratio
            else None
        )
        self.candidate_source_layer = hf.candidate_source_layer_id
        if (
            self.head_dim != 512
            or self.rope_head_dim != 64
            or self.compress_ratio not in (0, 1, 2)
        ):
            raise ValueError("unsupported V4.1 native attention geometry")
        if (
            vllm_config.parallel_config.decode_context_parallel_size != 1
            or vllm_config.parallel_config.prefill_context_parallel_size != 1
        ):
            raise ValueError(
                "V4.1 TP shards heads, not context; context parallel is unsupported"
            )
        self._context = vllm_config.compilation_config.static_forward_context
        if prefix in self._context:
            raise ValueError(f"Duplicate attention layer {prefix}")
        self._context[prefix] = self
        self.kv_cache = torch.tensor([])
        self.attn_sink = nn.Parameter(
            torch.full((self.n_local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        self.fused_wqa_wkv = _PaddedMergedColumnParallelLinear(
            hf.hidden_size,
            [hf.q_lora_rank, 512],
            bias=False,
            gather_output=True,
            quant_config=vllm_config.quant_config,
            disable_tp=False,
            prefix=f"{prefix}.fused_wqa_wkv",
        )
        self.q_norm = kernels.rms_norm(hf.q_lora_rank, hf.rms_norm_eps)
        self.kv_norm = kernels.rms_norm(512, hf.rms_norm_eps)
        self.wq_b = ColumnParallelLinear(
            hf.q_lora_rank,
            hf.num_attention_heads * 512,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wo_a = ColumnParallelLinear(
            hf.num_attention_heads * 512 // hf.o_groups,
            hf.o_groups * hf.o_lora_rank,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wo_a",
        )
        self.wo_a.is_bmm, self.wo_a.bmm_batch_size = True, self.n_local_groups
        self.wo_a.quant_method = _WOProjectionWeightMethod(self.wo_a.quant_method)
        self.wo_b = RowParallelLinear(
            hf.o_groups * hf.o_lora_rank,
            hf.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wo_b",
            reduce_results=False,
        )
        self.wo_b.quant_method = _WOProjectionWeightMethod(self.wo_b.quant_method)
        from spark_ds41.model.placement import resolve_attention_shard_rank

        phys_tp_rank = get_tensor_model_parallel_rank() if tp > 1 else 0
        self._attn_shard_rank = resolve_attention_shard_rank(
            hf, self.layer_id, tp, phys_tp_rank
        )
        if self._attn_shard_rank != phys_tp_rank:
            for linear in (self.wq_b, self.wo_a, self.wo_b):
                linear.tp_rank = self._attn_shard_rank
                for param in linear.parameters():
                    param.tp_rank = self._attn_shard_rank
        if getattr(hf, "original_num_attention_heads", hf.num_attention_heads) != (
            hf.num_attention_heads
        ):
            for linear in (self.wq_b, self.wo_a, self.wo_b):
                for param in linear.parameters():
                    set_weight_attrs(param, {"allow_tp_padding": True})
        self._wo_projection_weights = None
        self._l2pf_wo = None
        self._l2pf_ffn = None
        self._l2pf_comp = None
        self._sp_wq_b_weight = None
        self._sp_wq_b_sf = None
        self._sp_wq_b_gemm = None
        self._sp_wq_b_gemm_small = None
        self._sp_attn_sink = None
        for linear in (self.fused_wqa_wkv, self.wq_b):
            _native_linear(linear)
        # Q-B reads its input's MXFP8 cast from the input's producer: the front's one
        # kernel at decode sizes (``_front``), the per-token cast otherwise.
        self.wq_b.tilelang_mxfp8_input = True
        self.rotary_emb = build_deepseek_v4_rope(
            hf,
            head_dim=512,
            rope_head_dim=64,
            max_position_embeddings=hf.max_position_embeddings,
            compress_ratio=self.compress_ratio,
        )
        max_model_len = int(
            getattr(getattr(vllm_config, "model_config", None), "max_model_len", 0) or 0
        )
        cache_buf = getattr(self.rotary_emb, "cos_sin_cache", None)
        if (
            max_model_len > 0
            and isinstance(cache_buf, torch.Tensor)
            and cache_buf.ndim >= 1
        ):
            needed_pos = max(4096, max_model_len + 1024)
            if cache_buf.shape[0] > needed_pos:
                # A prefix slice of a contiguous 1M-position table is already
                # contiguous, so `.contiguous()` returns a view that keeps the
                # full 256 MiB backing storage alive; `.clone()` releases it.
                trimmed = cache_buf[:needed_pos].clone()
                if (
                    isinstance(self.rotary_emb, nn.Module)
                    and "cos_sin_cache" in self.rotary_emb._buffers
                ):
                    self.rotary_emb.register_buffer(
                        "cos_sin_cache", trimmed, persistent=False
                    )
                else:
                    self.rotary_emb.cos_sin_cache = trimmed
        self.swa_cache_layer = _Cache(
            vllm_config,
            f"{prefix}.swa_cache",
            kind="swa",
            window=self.window_size,
            draft=self.is_draft,
        )
        self._lora_adapted = False
        self._lora_needs_bf16_wo_a = False
        self._dsv41_lora_active = False
        self._dsv41_lora = None
        self._dsv41_lora_runtime = None
        self._dsv41_loras: tuple[tuple[Any, Any], ...] = ()
        self.compressor = (
            DeepseekCompressor(
                vllm_config,
                self.compress_ratio,
                hf.hidden_size,
                512,
                prefix=f"{prefix}.compressor",
            )
            if self.is_kv_source
            else None
        )
        self.indexer = None
        if self.is_index_source:
            if self.is_kv_source:
                k_cache = _Cache(
                    vllm_config,
                    f"{prefix}.indexer.k_cache",
                    kind="index",
                    ratio=self.compress_ratio,
                )
            else:
                k_cache = self._context[
                    f"{_source(prefix, self.kv_source_layer_id)}.indexer.k_cache"
                ]
            self.indexer = DeepseekV4Indexer(
                vllm_config,
                f"{prefix}.indexer",
                owns_k=self.is_kv_source,
                k_cache=k_cache,
                ratio=self.compress_ratio,
            )
        from spark_ds41.cluster_features import get_sparse_kv_pool_config

        self._sparse_kv_pool_cfg = get_sparse_kv_pool_config(vllm_config)
        self._uses_sparse_kv_pool = bool(
            self._sparse_kv_pool_cfg.enabled
            and not self.is_draft
            and self.compress_ratio
        )
        self.topk_indices_buffer = topk_indices_buffer
        self._ready = False

    def get_attn_backend(self):
        return self.backend_cls

    def get_kv_cache_config(self, config):
        spec = self.get_kv_cache_spec(config)
        if spec is None:
            return None
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        return FullAttentionManager.layer_config(spec)

    def get_kv_cache_spec(self, config):
        if not self.is_kv_source or getattr(self, "_uses_sparse_kv_pool", False):
            return None
        return MLAAttentionSpec(
            block_size=config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            state_content_bytes=288,
            dtype=torch.uint8,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str="dsv41",
            alignment=None,
            uses_only_written_slots=True,
        )

    def bind_kv_cache(self, cache):
        self.kv_cache = cache.view(cache.shape[0], -1)

    def _owner(self):
        return self._context[_source(self.prefix, self.kv_source_layer_id)]

    def _attention_geometry(self) -> None:
        """The metadata arena of each attention mode and the staging this layer
        owns, from configuration alone."""
        # Page geometry stays as computed at construction, from the block size
        # the caches were allocated with. The engine later lowers
        # cache_config.block_size to its smallest prefix-cacheable group (the
        # SWA block); re-reading it here would plan half-size main pages
        # whenever the worker shares the engine's config (the uniproc executor).
        spec = self.config.speculative_config
        # Every request at or below the backend's reorder threshold is a decode
        # row, short prefills included, so the decode arena holds max_num_seqs of
        # the widest: two draft spans (parallel drafting's verifier profiling) or
        # a copying request's verification (copy drafts).
        query_width = (
            max(
                1 + (2 if spec.parallel_drafting else 1) * spec.num_speculative_tokens,
                1 + spec.num_verification_tokens,
            )
            if spec is not None
            else 1
        )
        decode_rows = self.config.scheduler_config.max_num_seqs * query_width
        # Graph buffers include padding beyond the live decode-token bound.
        decode_rows = max(
            decode_rows,
            self.config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._attention_workspace_specs = {}
        self._decode_capacity = min(self.capacity, decode_rows)
        if getattr(self, "is_draft", False) and self._decode_capacity > 0:
            self._extend_capacity = self._decode_capacity
        else:
            local_heads = int(getattr(self, "n_local_heads", 16) or 16)
            if local_heads > 16:
                # Keep Q/O working set bounded on TP1 (64 heads -> 2048 rows)
                # and TP2 (32 heads -> 4096 rows) to match TP4's 16-head budget.
                head_tile = max(2048, (self.EXTEND_TILE * 16) // local_heads)
                head_tile = max(2048, (head_tile // 256) * 256)
                extend_tile = min(self.EXTEND_TILE, head_tile)
            else:
                extend_tile = self.EXTEND_TILE
            self._extend_capacity = min(
                self.capacity, max(extend_tile, self._decode_capacity)
            )
        for mode, capacity in (
            ("decode", self._decode_capacity),
            ("extend", self._extend_capacity),
        ):
            metadata_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
                ((capacity, self.swa_width), torch.int32),
                ((capacity,), torch.int32),
                ((capacity,), torch.int32),
            )
            if self.compress_ratio:
                metadata_specs += (((capacity, self._main_width), torch.int32),)
            self._attention_workspace_specs[mode] = metadata_specs
        if not hasattr(self, "_owns_topk_indices"):
            self._owns_topk_indices = (
                self.topk_indices_buffer is None and self.is_index_source
            )
        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = []
        if self._owns_topk_indices:
            specs.append(("topk_indices_buffer", (self.capacity, 512), torch.int32))
        if self.indexer is not None:
            specs.extend(
                (
                    (
                        "_index_pages",
                        (self.INDEX_CHUNK, self._index_width),
                        torch.int32,
                    ),
                    ("_active", (1,), torch.int32),
                )
            )
            if self.layer_id == self.candidate_source_layer:
                specs.extend(
                    (
                        # The block ids the candidate source publishes, a row.
                        ("_candidates", (self.capacity, CANDIDATE_BLOCKS), torch.int32),
                        ("_candidate_lens", (self.capacity,), torch.int32),
                    )
                )
        self._short_index_shape = None
        if (
            self.indexer is not None
            and not self.is_ced_decoder
            and self.capacity > self.INDEX_CHUNK
            and self.layer_id < self.candidate_source_layer
        ):
            short_rows = min(1024, self.capacity)
            short_width = min(self._index_width, cdiv(16384, self._index_page))
            self._short_index_shape = (short_rows, short_width)
            specs.append(("_short_index_pages", self._short_index_shape, torch.int32))
        self._staging_specs = tuple(specs)

    def _sp_full_heads_count(self) -> int:
        """Full head count for complete-query local SP prefill, or 0 when disabled.

        Enabled on even-sharded encoder layers at TP>=4 where ``fused_wqa_wkv`` is
        replicated (and any compressor projects SP rows locally). TP2/TP3 and
        padded or permuted shapes keep sharded-head SP.
        """
        fused = getattr(self, "fused_wqa_wkv", None)
        if fused is None or not hasattr(self, "config"):
            return 0
        hf = getattr(getattr(self.config, "model_config", None), "hf_config", None)
        total_heads = getattr(self, "n_heads", getattr(hf, "num_attention_heads", 0))
        orig_heads = getattr(hf, "original_num_attention_heads", total_heads)
        if total_heads <= 0 or orig_heads != total_heads:
            return 0
        if not (
            getattr(fused, "tp_size", 1) == 1
            or getattr(fused, "replicated_sp_prefill", False)
        ):
            return 0
        if self.compressor is not None and not getattr(
            self.compressor, "_sp_enabled", False
        ):
            return 0
        wq_b = getattr(self, "wq_b", None)
        wq_w = getattr(wq_b, "weight", None)
        if not isinstance(wq_w, torch.Tensor) or wq_w.dtype != torch.float8_e4m3fn:
            return 0
        rank_groups = self._sp_wo_rank_groups()
        world = len(rank_groups)
        if world < 4 or len(set(rank_groups)) != 1 or rank_groups[0] <= 0:
            return 0
        if self.n_local_heads <= 0 or self.n_local_heads * world != total_heads:
            return 0
        if (
            getattr(self, "layer_id", -1) >= 0
            and self.layer_id == getattr(self, "candidate_source_layer", -1)
        ):
            return 0
        if getattr(self, "_attn_shard_rank", None) is not None and (
            self._attn_shard_rank != get_tensor_model_parallel_rank()
        ):
            return 0
        return total_heads

    def declare_kernels(self) -> None:
        """Declare every TileLang kernel this layer can launch, its WO projection's
        included (the worker calls this after loading, before any distributed
        work)."""
        from spark_ds41.tilelang.linear import _warm_casts

        self._attention_geometry()
        calls = self._tilelang_calls()
        q_lora_rank = self.q_lora_rank
        # Q-B's input cast where the front's one kernel does not write it.
        prepare.declare(lambda: calls, warm=lambda: _warm_casts(q_lora_rank))
        sp_heads = self._sp_full_heads_count()
        if sp_heads > 0:
            from spark_ds41.tilelang.gemm import (
                mxfp8_gemm_prefill_wide,
                unpack_weight_tiles,
            )
            from spark_ds41.tilelang.linear import _block32_scale_words

            full_q_rows = sp_heads * self.head_dim
            sp_q_call = prepare.call(
                mxfp8_gemm_prefill_wide,
                full_q_rows,
                self.q_lora_rank,
            )
            sp_q_small_call = prepare.call(
                mxfp8_gemm_prefill_wide,
                full_q_rows,
                self.q_lora_rank,
                block_M=128,
                block_N=128,
                block_K=128,
                num_stages=2,
                threads=256,
                m_tiles_per_cta=1,
            )

            def bind_sp_full_heads() -> None:
                w = self.wq_b.weight
                if getattr(self.wq_b, "tilelang_weight_packed", False):
                    w = unpack_weight_tiles(
                        self.wq_b.tilelang_weight, *self.wq_b.weight.shape
                    )
                sf = getattr(self.wq_b, "tilelang_weight_sf", None)
                if sf is None:
                    _block32_scale_words(self.wq_b)
                    sf = self.wq_b.tilelang_weight_sf
                if (
                    torch.distributed.is_initialized()
                    and model_parallel_is_initialized()
                ):
                    torch.distributed.barrier(group=get_tp_group().cpu_group)
                self._sp_wq_b_weight = tensor_model_parallel_all_gather(
                    w.contiguous(), dim=0
                ).contiguous()
                self._sp_wq_b_sf = tensor_model_parallel_all_gather(
                    sf.contiguous(), dim=0
                ).contiguous()
                self._sp_attn_sink = tensor_model_parallel_all_gather(
                    self.attn_sink.detach().contiguous(), dim=0
                ).contiguous()
                self._sp_wq_b_gemm = prepare.launch(sp_q_call)
                self._sp_wq_b_gemm_small = prepare.launch(sp_q_small_call)
                if getattr(self, "layer_id", -1) in (0, 2, 19):
                    logger.info(
                        "[sp_full_heads] layer %d bound: heads=%d, wq_b=%s",
                        self.layer_id,
                        sp_heads,
                        tuple(self._sp_wq_b_weight.shape),
                    )

            prepare.declare(lambda: [sp_q_call, sp_q_small_call], bind=bind_sp_full_heads)
        declare_wo = getattr(self._wo_projection_weights, "declare_kernels", None)
        if declare_wo is not None:
            declare_wo()

    def _owned_caches(self) -> list:
        """The cache layers this layer allocates: one per KV-cache group it joins."""
        caches = [self.swa_cache_layer]
        if self.is_kv_source and not getattr(self, "_uses_sparse_kv_pool", False):
            caches.append(self)
        if self.indexer is not None and self.indexer.owns_k:
            caches.append(self.indexer.k_cache)
        if self.compressor is not None and self.compressor.state_cache is not None:
            caches.append(self.compressor.state_cache)
        return caches

    def _tilelang_calls(self) -> list:
        """The TileLang kernels of the shared layer paths, as ``prepare.call``s:
        window metadata and index page tables, the metadata builders of the cache
        groups this layer joins, the RoPE of every role and the cache writers, each
        in its call site's call form."""
        from spark_ds41.tilelang import metadata as tl_metadata
        from spark_ds41.tilelang.cache_writer import (
            swa_records_call,
            writer_call,
        )
        from spark_ds41.tilelang.front import (
            context_kv_front_3layer_call,
            context_kv_front_call,
            front_call,
            sp_front_call,
        )
        from spark_ds41.tilelang.rope import rope_call

        calls = []
        # _write_decode_metadata: the window metadata, with the main page table in
        # the same launch on compressed layers. A CED decoder's rows start no
        # earlier than their request's replay start when the step has one; a
        # drafter's beside a CED decoder always do.
        replays = (
            (True,)
            if self._draft_replays
            else (False, True)
            if self.is_ced_decoder
            else (False,)
        )
        pads = (False, True) if not self.is_draft and not self.is_ced_decoder else (False,)
        for replay in replays:
            for pad in pads:
                args = (
                    self.swa_cache_layer.block_size,
                    self.window_size,
                    self.swa_width,
                    self.is_draft,
                    replay,
                )
                if self.compress_ratio:
                    calls.append(
                        prepare.call(
                            tl_metadata.decode_metadata_kernel,
                            *args,
                            self._main_width,
                            self._main_page,
                            pad,
                        )
                    )
                else:
                    calls.append(prepare.call(tl_metadata.chunk_kernel, *args, pad))
        if self.indexer is not None and not self.is_draft and not self.is_ced_decoder:
            calls.append(prepare.call(tl_metadata.mask_lengths_kernel))
        # forward_mqa: the page tables of the index chunks, full or short.
        if self.indexer is not None:
            widths = {self._index_width}
            if self._short_index_shape is not None:
                widths.add(self._short_index_shape[1])
            calls.extend(
                prepare.call(tl_metadata.pages_kernel, width, self._index_page)
                for width in widths
            )
        # Each group's metadata builder: its spec as the KV-cache spec code makes
        # it, for the scheduler's requests.
        requests = self.config.scheduler_config.max_num_seqs
        for cache in self._owned_caches():
            calls.extend(
                tilelang_builder_kernels(cache.get_kv_cache_spec(self.config), requests)
            )
        # _rope (heads, columns, ratio) by role (WO's input is rotated back in the
        # attention kernels' output store).
        table_width = self.rotary_emb.cos_sin_cache.shape[1]
        roles = [(1, 512, 1, False)]  # kv
        if self.n_local_heads > 0:
            roles.insert(0, (self.n_local_heads, self.head_dim, 1, False))  # q
        sp_heads = self._sp_full_heads_count()
        if sp_heads > 0 and sp_heads != self.n_local_heads:
            roles.insert(0, (sp_heads, self.head_dim, 1, False))  # sp full-head q
        calls.extend(
            rope_call(heads, dim, table_width, ratio, inverse)
            for heads, dim, ratio, inverse in roles
        )
        # _write_v41_cache: SWA records of every layer, indexed records of the
        # compressor's latents (rotated in registers), at the builders' (and
        # compressor's) slot dtype.
        calls.append(writer_call("swa", self.swa_cache_layer.block_size, SLOT_DTYPE))
        # _front: the decode front's one kernel.
        calls.append(
            front_call(
                self.q_norm.variance_epsilon,
                self.swa_cache_layer.block_size,
                SLOT_DTYPE,
            )
        )
        if self.is_draft:
            calls.append(
                context_kv_front_call(
                    self.kv_norm.variance_epsilon,
                    self.swa_cache_layer.block_size,
                    SLOT_DTYPE,
                )
            )
            calls.append(
                context_kv_front_3layer_call(
                    self.kv_norm.variance_epsilon,
                    self.swa_cache_layer.block_size,
                    SLOT_DTYPE,
                )
            )
        if self.compressor is not None:
            calls.append(
                writer_call(
                    "indexed",
                    self._main_page,
                    SLOT_DTYPE,
                    rope_dim=table_width,
                    ratio=self.compress_ratio,
                )
            )
        if self.compressor is None or getattr(self.compressor, "_sp_enabled", False):
            # _sp_front: prefill SP's local q MXFP8 cast + SWA record front and the
            # gathered SWA record writer (a compressor layer's too when its
            # compressor projects local rows).
            calls.append(sp_front_call(self.q_norm.variance_epsilon))
            calls.append(
                swa_records_call(self.swa_cache_layer.block_size, SLOT_DTYPE)
            )
        return calls

    def _prepare(self, device):
        """Materialize admitted integration-owned metadata, never launch choices."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("V4.1 metadata must be prepared before graph capture")
        if not hasattr(self, "_staging_specs"):
            self._attention_geometry()
        for name, shape, dtype in self._staging_specs:
            tensor = getattr(self, name, None)
            if tensor is None or tuple(tensor.shape) != shape or tensor.dtype != dtype:
                setattr(self, name, torch.empty(shape, dtype=dtype, device=device))
        if self.indexer is not None:
            self._active.fill_(self._index_width * self._index_page)
        if torch.device(device).type == "cuda":
            aux_stream()
        if getattr(self, "_uses_sparse_kv_pool", False) and self.is_kv_source:
            from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool

            pool = GlobalSparseKVPool.get_or_create_for_vllm_config(
                self.config, device
            )
            self.kv_cache = pool.kv_tensor_for_layer(self.layer_id)
        self._ready = True

    def _rope(self, x, positions, role: str):
        """``x`` rotated at ``positions``, in place."""
        from spark_ds41.tilelang.rope import rope_

        table = self.rotary_emb.cos_sin_cache
        compressed = role in ("index_key", "latent")
        rope_(x, positions, table, self.compress_ratio if compressed else 1, False)
        return x

    def _write_v41_cache(
        self, x, cache, slots, *, page_size, cache_kind, positions=None
    ):
        """Write ``x``'s V4.1 records (``cache_kind`` swa or indexed) at ``slots``."""
        from spark_ds41.tilelang.cache_writer import write_cache

        if positions is None:
            write_cache(x, cache, slots, page_size=page_size, cache_kind=cache_kind)
            return
        write_cache(
            x,
            cache,
            slots,
            page_size=page_size,
            cache_kind=cache_kind,
            positions=positions,
            cos_sin=self.rotary_emb.cos_sin_cache,
            ratio=self.compress_ratio if cache_kind == "indexed" else 1,
        )

    def insert_context_kv(self, kv, positions, slot_mapping):
        if not self._ready:
            raise RuntimeError("V4.1 attention metadata is not prepared")
        rotated = self._rope(kv, positions, "kv")
        self._write_v41_cache(
            rotated,
            self.swa_cache_layer.kv_cache,
            slot_mapping,
            page_size=self.swa_cache_layer.block_size,
            cache_kind="swa",
        )

    def insert_raw_context_kv(self, kv_raw, positions, slot_mapping):
        if not self._ready:
            raise RuntimeError("V4.1 attention metadata is not prepared")
        from spark_ds41.tilelang.front import context_kv_front

        context_kv_front(
            kv_raw,
            self.kv_norm.weight,
            self.kv_norm.variance_epsilon,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.swa_cache_layer.kv_cache,
            slot_mapping,
            self.swa_cache_layer.block_size,
        )

    def _query_metadata(self, metadata):
        if self.is_ced_decoder and metadata.decoder is not None:
            return metadata.decoder
        return metadata

    @eager_break_during_capture
    def _cache_context_kv(self, kv, positions):
        # Resolve live request metadata inside the eager segment. A captured
        # slot-mapping argument could refer to a previous request's cache pages.
        metadata = get_forward_context().attn_metadata
        swa = self._query_metadata(metadata[self.swa_cache_layer.prefix])
        self.insert_context_kv(kv, positions, swa.slot_mapping[: kv.shape[0]])

    def ced_sp_saves_bytes(self, sp_rows, replay_rows, hc_mult):
        """Keep the compact boundary only when its gathered payload is smaller.

        TP3's compressor already holds the full weight, so a new row gather must
        also earn back its cost. Aligned TP replaces an existing column gather.
        Include SP padding and every replicated compact slot in both estimates.
        """
        compressor = self.compressor
        if type(compressor) is not DeepseekCompressor or compressor.compress_ratio != 1:
            return False
        # Native carries: BF16 hidden/residual, FP32 pre/post/residual mixes.
        carry_bytes = 2 * self.hidden_size * (hc_mult + 1)
        carry_bytes += 4 * (hc_mult * hc_mult + 2 * hc_mult)
        latent_bytes = 512 * 2
        before = sp_rows.padded_rows * carry_bytes
        if compressor.fused_wkv_wgate.tp_size > 1:
            before += sp_rows.num_tokens * latent_bytes
        after = replay_rows * sp_rows.world_size * carry_bytes
        after += sp_rows.padded_rows * latent_bytes
        return after < before

    def prepare_global_kv(self, positions, hidden_states, *, sp_rows=None):
        """Build full-row global KV before the CED boundary gathers decoder rows."""
        if self.compressor is None or hidden_states.shape[0] == 0:
            return
        self._prepare_global_kv(positions, hidden_states, sp_rows=sp_rows)

    @eager_break_during_capture
    def _prepare_global_kv(self, positions, hidden_states, *, sp_rows=None):
        if not self._ready:
            raise RuntimeError("V4.1 attention metadata is not prepared")
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or self.compressor is None:
            return
        indexer = self.indexer
        if indexer is None:
            raise RuntimeError("V4.1 global KV source requires an indexer")
        if sp_rows is not None and (
            type(self.compressor) is not DeepseekCompressor
            or self.compressor.compress_ratio not in (1, 2)
        ):
            hidden_states = sp_rows.gather(hidden_states)
            sp_rows = None
        rows = hidden_states.shape[0] if sp_rows is None else sp_rows.num_tokens
        sp_kwargs = {} if sp_rows is None else {"sp_rows": sp_rows}
        # These are deliberately original metadata, never the decoder views.
        if getattr(self, "_uses_sparse_kv_pool", False):
            from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool

            pool = GlobalSparseKVPool.get_active_pool()
            if pool is None:
                raise RuntimeError(
                    "GlobalSparseKVPool must be initialized before _prepare_global_kv"
                )
            main = pool.prepare_write_metadata(
                self.layer_id, metadata[indexer.k_cache.prefix], rows
            )
        else:
            main = metadata[self._owner().prefix]
        state = (
            metadata[self.compressor.state_cache.prefix]
            if self.compressor.state_cache is not None
            else None
        )
        fuse_kv_write = DeepseekV4Attention._fuse_compressor_kv_write(self)
        if fuse_kv_write:
            latent, slots = self.compressor(
                hidden_states,
                main,
                state,
                kv_cache=self.kv_cache,
                token_positions=positions,
                cos_sin=self.rotary_emb.cos_sin_cache,
                kv_page_size=self._main_page,
                **sp_kwargs,
            )
        else:
            latent, slots = self.compressor(hidden_states, main, state, **sp_kwargs)
        DeepseekV4Attention._write_compressed_index_keys(
            self, positions, rows, metadata, latent, slots, fuse_kv_write
        )

    def _fuse_compressor_kv_write(self) -> bool:
        return (
            type(self.compressor) is DeepseekCompressor
            and "_write_v41_cache" not in self.__dict__
            and self.kv_cache.ndim == 2
            and self.kv_cache.dtype == torch.uint8
            and self.kv_cache.shape[1] >= self._main_page * 288
        )

    def _write_compressed_index_keys(
        self,
        positions,
        rows: int,
        metadata,
        latent: torch.Tensor,
        slots: torch.Tensor,
        fuse_kv_write: bool,
        *,
        compressor_preprojected: bool = False,
    ) -> None:
        indexer = self.indexer
        assert indexer is not None
        self._issue_wo_prefetch(
            rows,
            after="compressor",
            compressor_preprojected=compressor_preprojected,
        )
        # Index K consumes the ordinary-normalized PRE-RoPE latent; norm, RoPE
        # and the paged MXFP4 write run in one kernel. At decode sizes, wk's
        # split-K FP32 partials are reduced in registers inside _write_index_keys.
        if (
            hasattr(indexer.wk, "tilelang_partials")
            and "_write_index_keys" not in self.__dict__
        ):
            from spark_ds41.tilelang.linear import (
                project_bf16_partials,
            )

            key = project_bf16_partials(indexer.wk, latent)
        else:
            key = indexer.wk(latent)
        index_meta = cast(DeepseekV41Metadata, metadata[indexer.k_cache.prefix])
        self._write_index_keys(key, index_meta.slot_mapping[:rows], positions=positions)
        if not fuse_kv_write:
            self._write_v41_cache(
                latent,
                self.kv_cache,
                slots,
                page_size=self._main_page,
                cache_kind="indexed",
                positions=positions,
            )

    @staticmethod
    def _layer_workspace_bytes(layer: nn.Module | None, rows: int) -> int:
        method = getattr(layer, "quant_method", None)
        fn = getattr(method, "get_workspace_size", None)
        return int(fn(layer, rows)) if callable(fn) else 0

    def _wqa_overlap_workspace_specs(
        self, rows: int, *, overlap_weights: bool, overlap_compressor: bool
    ):
        main_bytes = (
            self._layer_workspace_bytes(self.wq_b, rows)
            if getattr(self, "n_local_heads", 1) > 0
            else 0
        )
        aux_bytes = max(
            self._layer_workspace_bytes(self.indexer.weights_proj, rows)
            if overlap_weights
            else 0,
            self._layer_workspace_bytes(self.compressor.fused_wkv_wgate, rows)
            if overlap_compressor
            else 0,
        )
        return (
            ((max(256, main_bytes),), torch.uint8),
            ((max(256, aux_bytes),), torch.uint8),
        )

    def _can_overlap_wqa_gather(
        self, swa, original_swa, sp_rows, rows: int, hidden_states: torch.Tensor
    ) -> tuple[bool, bool]:
        """Whether ``indexer.weights_proj`` and/or replicated ``compressor._project_local``
        can run on ``aux_stream`` behind ``fused_wqa_wkv``'s decode ``all_gather``."""
        if (
            sp_rows is not None
            or swa is None
            or rows == 0
            or not hidden_states.is_cuda
            or is_breakable_cudagraph_enabled()
            or self._has_active_wqa_wkv_lora()
            or not isinstance(self.fused_wqa_wkv, _PaddedMergedColumnParallelLinear)
            or not self.fused_wqa_wkv._uses_decode_shard(rows)
            or not is_workspace_manager_initialized()
            or aux_stream() is None
        ):
            return False, False
        overlap_weights = self.indexer is not None
        will_front_write_kv = not (
            getattr(self, "n_local_heads", 1) == 0
            and rows > getattr(self, "DECODE_CHUNK", 128)
        )
        # Only overlap compressor._project_local when its projection is replicated
        # (tp_size <= 1, true up through TP4) so aux_stream launches zero collectives.
        overlap_compressor = (
            self.compressor is not None
            and swa is original_swa
            and type(self.compressor) is DeepseekCompressor
            and self.compressor._values is not None
            and int(
                getattr(
                    getattr(self.compressor, "fused_wkv_wgate", None), "tp_size", 1
                )
            )
            <= 1
            and "_project_local" not in self.compressor.__dict__
            and self._can_overlap_decode(swa, sp_rows, will_front_write_kv, rows)
        )
        return overlap_weights, overlap_compressor

    def _decode_overlap_workspace_specs(self, rows: int):
        if self.indexer is None:
            return ()
        main_bytes = (
            self._layer_workspace_bytes(self.indexer.wk, rows)
            if self.compressor is not None
            else self._layer_workspace_bytes(self.indexer.wq_b, rows)
        )
        aux_bytes = max(
            self._layer_workspace_bytes(self.indexer.weights_proj, rows),
            self._layer_workspace_bytes(self.indexer.wq_b, rows)
            if self.compressor is not None
            else 0,
        )
        return (
            ((max(256, main_bytes),), torch.uint8),
            ((max(256, aux_bytes),), torch.uint8),
        )

    def _can_overlap_decode(
        self, swa, sp_rows, front_wrote_kv: bool, rows: int
    ) -> bool:
        if (
            not getattr(swa, "is_decode", False)
            or sp_rows is not None
            or not front_wrote_kv
            or self.indexer is None
            or rows == 0
            or rows > self.DECODE_CHUNK
            or is_breakable_cudagraph_enabled()
            or getattr(self, "_uses_sparse_kv_pool", False)
            or not self.rotary_emb.cos_sin_cache.is_cuda
        ):
            return False
        if any(
            name in self.__dict__
            for name in (
                "_prepare_global_kv",
                "_index_query",
                "forward_mqa",
                "_rope",
                "_write_v41_cache",
                "_write_index_keys",
                "_quantize_index_query",
            )
        ):
            return False
        if self.compressor is not None and (
            type(self.compressor) is not DeepseekCompressor
            or "_forward_tilelang" in self.compressor.__dict__
            or "_project" in self.compressor.__dict__
        ):
            return False
        return aux_stream() is not None

    def _needs_full_candidate_index(self) -> bool:
        """Whether L20 candidate generation must run full-row across all ranks
        so sparse KV pool / selective recall never read ungathered ``_candidates``.

        Uses only TP-consistent configuration state (never rank-local mutable
        recall progress) so every rank executes the exact same collective sequence.
        """
        return self.layer_id == getattr(self, "candidate_source_layer", -1) and (
            getattr(self, "_uses_sparse_kv_pool", False)
            or _has_nvme_selective_recall_configured()
        )

    def _decode_index_split(self, swa, sp_rows, rows, metadata):
        """Split target decode indexing across TP ranks when profitable.

        At static small-batch CUDA graph captures (``rows < 24`` under short
        context), the 8 synchronous RoCE ``all_gather``s cost more than full-row
        scoring; split whenever ``rows >= 24`` or eager long-context decode
        exceeds 16K tokens, preserving identical splits across all index layers.
        """
        if sp_rows is not None and not swa.is_decode:
            if self._needs_full_candidate_index():
                return None
            return sp_rows
        if sp_rows is None and (
            getattr(self, "_uses_sparse_kv_pool", False)
            or _has_nvme_selective_recall_configured()
        ):
            return None
        if (
            sp_rows is None
            and swa is not None
            and swa.is_decode
            and not getattr(self, "is_draft", False)
        ):
            tp_size = (
                get_tensor_model_parallel_world_size()
                if model_parallel_is_initialized()
                else int(getattr(self, "tp_size", 1))
            )
            if tp_size > 1 and rows >= tp_size:
                im_meta = (
                    metadata.get(self.indexer.k_cache.prefix)
                    if isinstance(metadata, dict) and self.indexer is not None
                    else None
                )
                im = self._query_metadata(im_meta) if im_meta is not None else None
                eager_long = (
                    not torch.cuda.is_current_stream_capturing()
                    and int(getattr(im, "max_seq_len", 0) or 0) >= 16384
                )
                if rows >= 24 or eager_long:
                    tp_rank = (
                        get_tensor_model_parallel_rank()
                        if model_parallel_is_initialized()
                        else int(getattr(self, "tp_rank", 0))
                    )
                    return sp_prefill.SPRows(rows, tp_size, tp_rank)
        return None

    def _forward_decode_overlapped(
        self,
        q: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        rows: int,
        metadata: dict[str, DeepseekV41Metadata],
        swa: DeepseekV41Metadata,
        original_swa: DeepseekV41Metadata,
        q_cast,
        *,
        compressor_preprojected: bool = False,
    ):
        stream = aux_stream()
        assert stream is not None and self.indexer is not None
        main_stream = torch.cuda.current_stream(q.device)
        main_scratch, aux_scratch = current_workspace_manager().get_simultaneous(
            *self._decode_overlap_workspace_specs(rows)
        )
        retain_cuda_graph_capture_resource(main_scratch)
        for tensor in (
            qr,
            hidden_states,
            index_weights,
            getattr(q_cast, "values", None),
            getattr(q_cast, "scales", None),
        ):
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(stream)
        if (
            self.compressor is not None
            and swa is original_swa
            and hidden_states is not None
        ):
            if self.compressor._values is None:
                raise RuntimeError(
                    "compressor kernels must be bound before forwarding"
                )
            gathered = (
                None
                if compressor_preprojected
                else self.compressor._project_local(hidden_states)
            )
            stream.wait_stream(main_stream)
            with (
                torch.cuda.stream(stream),
                use_preallocated_workspace(aux_scratch),
            ):
                split = self._decode_index_split(swa, None, rows, metadata)
                first = split.start if split is not None else 0
                last = first + split.real_rows if split is not None else rows
                query = self._index_query(
                    qr,
                    positions,
                    hidden_states,
                    index_weights,
                    first,
                    last,
                    swa,
                    q_cast,
                )
            for tensor in query:
                tensor.record_stream(main_stream)
            main = metadata[self._owner().prefix]
            state = (
                metadata[self.compressor.state_cache.prefix]
                if self.compressor.state_cache is not None
                else None
            )
            fuse_kv_write = DeepseekV4Attention._fuse_compressor_kv_write(self)
            with use_preallocated_workspace(main_scratch):
                self.compressor._finish_project(gathered, rows)
                self.compressor._forward_tilelang(
                    rows,
                    main,
                    state,
                    kv_cache=self.kv_cache if fuse_kv_write else None,
                    token_positions=positions if fuse_kv_write else None,
                    cos_sin=self.rotary_emb.cos_sin_cache if fuse_kv_write else None,
                    kv_page_size=self._main_page if fuse_kv_write else None,
                )
                latent = self.compressor._latent[:rows]
                slots = self.compressor._slots[:rows]
                self._write_compressed_index_keys(
                    positions,
                    rows,
                    metadata,
                    latent,
                    slots,
                    fuse_kv_write,
                    compressor_preprojected=compressor_preprojected,
                )
            del q_cast
            self._pending_decode_aux = stream
            return (*query, split, None)

        q.record_stream(stream)
        stream.wait_stream(main_stream)
        with (
            torch.cuda.stream(stream),
            use_preallocated_workspace(aux_scratch),
        ):
            if self.n_local_heads > 0:
                self._rope(q, positions, "q")
            weights = (
                index_weights[:rows]
                if index_weights is not None
                else self.indexer.weights_proj(hidden_states)[:rows]
            )
        weights.record_stream(main_stream)
        split = self._decode_index_split(swa, None, rows, metadata)
        first = split.start if split is not None else 0
        last = first + split.real_rows if split is not None else rows
        with use_preallocated_workspace(main_scratch):
            iq_data, iq_scale, split_weights = self._index_query(
                qr,
                positions,
                hidden_states,
                weights,
                first,
                last,
                swa,
                q_cast,
            )
        del q_cast
        main_stream.wait_stream(stream)
        return (iq_data, iq_scale, split_weights, split, None)

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        if hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states)
        return self._forward(positions, hidden_states)

    def _sp_front(self, sp_rows, hidden_states, qr_kv, positions):
        """Sequence-parallel prefill's local attention front when ``fused_wqa_wkv`` is
        replicated: ``indexer.weights_proj`` stays rank-local (unless
        ``_INDEX_SPLIT_CHECK`` gathers it), and with SWA cache pages ``sp_attention_front``
        casts ``qr`` to MXFP8 and packs 528-byte SWA records on this rank's real rows
        before one grouped ``gather_mxfp8`` (1,848 B/row) and ``write_swa_records``.

        The head weights stay local only where ``_forward`` splits the indexer by
        rank: a step with prefill rows. A decode step, every request within the
        decode threshold (the warm-up's eager token counts past the capture limit,
        or a step of short requests), scores every row, as does the split check's
        reference, so there the head weights of every row are gathered. The index
        queries and their head weights then reach the scorer with one row count."""
        metadata = get_forward_context().attn_metadata
        swa = (
            self._query_metadata(metadata[self.swa_cache_layer.prefix])
            if isinstance(metadata, dict)
            else None
        )
        index_weights = None
        swa_cache = getattr(self.swa_cache_layer, "kv_cache", None)
        if (
            not is_breakable_cudagraph_enabled()
            and swa is not None
            and swa_cache is not None
            and swa_cache.numel() > 0
            and getattr(swa, "slot_mapping", None) is not None
        ):
            from spark_ds41.tilelang.cache_writer import (
                RECORD_BYTES,
                write_swa_records,
            )
            from spark_ds41.tilelang.front import (
                sp_attention_front,
            )
            from spark_ds41.tilelang.linear import empty_mxfp8

            local_rows = sp_rows.local_rows
            real = sp_rows.real_rows
            local_qr = torch.empty(
                (local_rows, self.q_lora_rank),
                dtype=qr_kv.dtype,
                device=qr_kv.device,
            )
            local_q_cast = empty_mxfp8(local_qr)
            local_records = torch.empty(
                (local_rows, RECORD_BYTES["swa"]),
                dtype=torch.uint8,
                device=qr_kv.device,
            )
            wq_b_a_loras = tuple(
                (lora, lora_rt)
                for lora, lora_rt in _active_loras_of(self)
                if lora.wq_b_a is not None
            )
            needs_full_index = self._needs_full_candidate_index()
            can_async = hasattr(
                sp_rows, "can_gather_mxfp8_async"
            ) and sp_rows.can_gather_mxfp8_async(qr_kv.device)
            overlap_index = (
                can_async
                and self.indexer is not None
                and not _INDEX_SPLIT_CHECK
                and not swa.is_decode
                and not needs_full_index
            )
            comp_sp = (
                can_async
                and self.compressor is not None
                and type(self.compressor) is DeepseekCompressor
                and getattr(self.compressor, "_sp_kernel", None) is not None
                and self.compressor.compress_ratio in (1, 2)
            )
            comp_locals: tuple[torch.Tensor, ...] = ()
            comp_gathered: tuple[torch.Tensor, ...] = ()
            wait_comp = None
            if comp_sp:
                self.compressor._prefetched_sp_gathered = None
                comp_locals = self.compressor.project_sp_local(
                    hidden_states, sp_rows
                )
                if overlap_index and comp_locals:
                    comp_gathered, wait_comp = sp_rows.gather_many_async(*comp_locals)
            if not overlap_index and self.indexer is not None:
                index_weights = self.indexer.weights_proj(hidden_states)
                if _INDEX_SPLIT_CHECK or swa.is_decode or needs_full_index:
                    index_weights = sp_rows.gather(index_weights)
                else:
                    index_weights = index_weights[:real]
            local_wq_b_mids: list[torch.Tensor] = [
                torch.zeros(
                    (local_rows, lora.wq_b_a.shape[1]),
                    dtype=torch.bfloat16,
                    device=qr_kv.device,
                )
                for lora, _ in wq_b_a_loras
            ]
            if real > 0:
                sp_attention_front(
                    qr_kv[:real],
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    self.q_norm.variance_epsilon,
                    positions[sp_rows.start : sp_rows.start + real],
                    self.rotary_emb.cos_sin_cache,
                    local_q_cast.values[:real],
                    local_q_cast.scales[:real],
                    local_records[:real],
                )
                if local_wq_b_mids:
                    from spark_ds41.model.lora import apply_bf16_lora_down_reduce

                    self.q_norm(
                        qr_kv[:real, : self.q_lora_rank], out=local_qr[:real]
                    )
                    for (lora, lora_rt), local_mid in zip(wq_b_a_loras, local_wq_b_mids):
                        local_lr = lora_rt.local_rows(sp_rows)
                        assert local_lr is not None
                        apply_bf16_lora_down_reduce(
                            local_qr[:real],
                            lora.wq_b_a,
                            local_lr,
                            out=local_mid[:real],
                        )
            pre_index_query = None
            finish_front = None
            wq_b_mid: torch.Tensor | dict[int, torch.Tensor] | None = None
            n_mids = len(local_wq_b_mids)
            if overlap_index:
                if local_wq_b_mids:
                    gathered_front, wait_front = sp_rows.gather_mxfp8_async(
                        local_q_cast, local_records, *local_wq_b_mids
                    )
                    q_cast, swa_records = gathered_front[0], gathered_front[1]
                    gathered_mids = gathered_front[2 : 2 + n_mids]
                    wq_b_mid = (
                        gathered_mids[0]
                        if n_mids == 1
                        else {
                            id(lora): mid
                            for (lora, _), mid in zip(wq_b_a_loras, gathered_mids)
                        }
                    )
                else:
                    (q_cast, swa_records), wait_front = sp_rows.gather_mxfp8_async(
                        local_q_cast, local_records
                    )
                index_weights = self.indexer.weights_proj(hidden_states)[:real]
                if real > 0:
                    local_pos = positions[sp_rows.start : sp_rows.start + real]
                    pre_index_query = self._index_query(
                        local_qr,
                        local_pos,
                        hidden_states,
                        index_weights,
                        0,
                        real,
                        swa,
                        local_q_cast,
                    )
                if wait_comp is not None:
                    wait_comp()

                def finish_front() -> None:
                    wait_front()
                    engram_pf = sp_prefill.pop_engram_prefetch()
                    if engram_pf is not None:
                        dev = swa_records.device
                        engram_pf(
                            torch.cuda.current_stream(dev),
                            sp_prefill._side_stream(dev),
                        )
                    if getattr(self, "n_local_heads", 1) > 0:
                        write_swa_records(
                            swa_records,
                            swa_cache,
                            swa.slot_mapping[: sp_rows.num_tokens],
                            page_size=self.swa_cache_layer.block_size,
                        )
            else:
                if local_wq_b_mids:
                    q_cast, swa_records, *rest_gathered = sp_rows.gather_mxfp8(
                        local_q_cast,
                        local_records,
                        *local_wq_b_mids,
                        *comp_locals,
                    )
                    gathered_mids = rest_gathered[:n_mids]
                    comp_gathered = tuple(rest_gathered[n_mids:])
                    wq_b_mid = (
                        gathered_mids[0]
                        if n_mids == 1
                        else {
                            id(lora): mid
                            for (lora, _), mid in zip(wq_b_a_loras, gathered_mids)
                        }
                    )
                else:
                    q_cast, swa_records, *comp_gathered_list = sp_rows.gather_mxfp8(
                        local_q_cast, local_records, *comp_locals
                    )
                    comp_gathered = tuple(comp_gathered_list)
                if getattr(self, "n_local_heads", 1) > 0:
                    write_swa_records(
                        swa_records,
                        swa_cache,
                        swa.slot_mapping[: sp_rows.num_tokens],
                        page_size=self.swa_cache_layer.block_size,
                    )
            if comp_gathered:
                self.compressor._prefetched_sp_gathered = comp_gathered
            return (
                (q_cast.rows, None, q_cast),
                None,
                None,
                None,
                wq_b_mid,
                index_weights,
                pre_index_query,
                finish_front,
            )
        wq_b_a_loras = tuple(
            (lora, lora_rt)
            for lora, lora_rt in _active_loras_of(self)
            if lora.wq_b_a is not None
        )
        needs_full_index = self._needs_full_candidate_index()
        if self.indexer is not None:
            index_weights = self.indexer.weights_proj(hidden_states)
            if (
                _INDEX_SPLIT_CHECK
                or (swa is not None and swa.is_decode)
                or needs_full_index
            ):
                index_weights = sp_rows.gather(index_weights)
            else:
                index_weights = index_weights[: sp_rows.real_rows]
        qr, kv = qr_kv.split((self.q_lora_rank, 512), dim=-1)
        qr, kv = self.q_norm(qr), self.kv_norm(kv)
        wq_b_mid = None
        # Keep collective arity identical across TP ranks even when trailing
        # ranks trim local heads to 0 after padding.
        if getattr(self, "n_groups", self.n_local_heads) > 0 or self.indexer is not None:
            local_q_cast = kernels.cast_mxfp8(qr)
            if wq_b_a_loras:
                from spark_ds41.model.lora import apply_bf16_lora_down_reduce

                local_wq_b_mids = [
                    torch.zeros(
                        (sp_rows.local_rows, lora.wq_b_a.shape[1]),
                        dtype=torch.bfloat16,
                        device=qr.device,
                    )
                    for lora, _ in wq_b_a_loras
                ]
                if sp_rows.real_rows > 0:
                    for (lora, lora_rt), local_mid in zip(wq_b_a_loras, local_wq_b_mids):
                        local_lr = lora_rt.local_rows(sp_rows)
                        assert local_lr is not None
                        apply_bf16_lora_down_reduce(
                            qr[: sp_rows.real_rows],
                            lora.wq_b_a,
                            local_lr,
                            out=local_mid[: sp_rows.real_rows],
                        )
                q_cast, kv, *gathered_mids = sp_rows.gather_mxfp8(
                    local_q_cast, kv, *local_wq_b_mids
                )
                wq_b_mid = (
                    gathered_mids[0]
                    if len(gathered_mids) == 1
                    else {
                        id(lora): mid
                        for (lora, _), mid in zip(wq_b_a_loras, gathered_mids)
                    }
                )
            else:
                q_cast, kv = sp_rows.gather_mxfp8(local_q_cast, kv)
            qr = q_cast.rows
        else:
            qr, kv = sp_rows.gather_many(qr, kv)
            q_cast = None
        return None, qr, kv, q_cast, wq_b_mid, index_weights, None, None

    def _front(self, qr_kv, positions, sp_rows=None):
        """The front after the fused projection in one launch (``tilelang.front``):
        the normalized q latent and its MXFP8 cast, and the normalized kv latent
        rotated, with its SWA record written. None where the separate kernels run:
        memory profiling (no cache pages) and breakable graphs, which write the
        record from live metadata in an eager segment (``_cache_context_kv``)."""
        from spark_ds41.tilelang.front import attention_front
        from spark_ds41.tilelang.linear import empty_mxfp8

        rows = qr_kv.shape[0]
        if (
            rows == 0
            or is_breakable_cudagraph_enabled()
            or (
                getattr(self, "n_local_heads", 1) == 0
                and rows > getattr(self, "DECODE_CHUNK", 128)
            )
        ):
            return None
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return None
        swa = self._query_metadata(metadata[self.swa_cache_layer.prefix])
        qr = torch.empty(
            (rows, self.q_lora_rank), dtype=qr_kv.dtype, device=qr_kv.device
        )
        kv = torch.empty((rows, 512), dtype=qr_kv.dtype, device=qr_kv.device)
        q_cast = empty_mxfp8(qr)
        attention_front(
            qr_kv,
            self.q_norm.weight,
            self.kv_norm.weight,
            self.q_norm.variance_epsilon,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.swa_cache_layer.kv_cache,
            swa.slot_mapping[:rows],
            self.swa_cache_layer.block_size,
            qr,
            q_cast.values,
            q_cast.scales,
            kv,
        )
        return qr, kv, q_cast

    def _skips_local_decode_wqa_wkv(self) -> bool:
        """Whether a 0-head pure-SWA layer skips fused_wqa_wkv at decode rows."""
        return (
            getattr(self, "n_local_heads", 1) == 0
            and self.indexer is None
            and self.compressor is None
            and (
                getattr(self.fused_wqa_wkv, "tp_size", 1) <= 1
                or not getattr(self.fused_wqa_wkv, "gather_output", False)
            )
        )

    def _active_loras(self) -> tuple[tuple[Any, Any], ...]:
        """Return active ``(sharded_lora, lora_runtime)`` pairs for this step."""
        return _active_loras_of(self)

    def _active_lora(self):
        """Return the first active ``(sharded_lora, lora_runtime)`` pair, or ``(None, None)``."""
        if not getattr(self, "_dsv41_lora_active", False):
            return None, None
        loras = getattr(self, "_dsv41_loras", ())
        if loras:
            for lora, rt in loras:
                if lora is not None and rt is not None and rt.step_active:
                    return lora, rt
            return None, None
        lora_rt = self._dsv41_lora_runtime
        if lora_rt is None or not lora_rt.step_active:
            return None, None
        lora = self._dsv41_lora
        if lora is None:
            return None, None
        return lora, lora_rt

    def _has_active_wqa_wkv_lora(self) -> bool:
        return any(lora.has_wqa_wkv_lora for lora, _ in _active_loras_of(self))

    def _apply_wq_b_lora_inplace(
        self,
        q_in: _QueryInputs,
        q_proj: torch.Tensor,
        lora_rows: torch.Tensor | None = None,
        *,
        lo: int = 0,
        hi: int | None = None,
        total_rows: int | None = None,
    ) -> None:
        active_wq_b = tuple(
            (lora, lora_rt)
            for lora, lora_rt in _active_loras_of(self)
            if lora.wq_b is not None
        )
        if not active_wq_b:
            return
        from spark_ds41.model.lora import (
            apply_bf16_lora_inplace,
            apply_bf16_lora_up_inplace,
        )

        for lora, lora_rt in active_wq_b:
            if lora_rows is not None and len(active_wq_b) == 1:
                lr = lora_rows
            else:
                n_rows = (
                    int(total_rows)
                    if total_rows is not None
                    else int(q_in.qr.shape[0])
                )
                full_lr = lora_rt.current_rows(n_rows)
                lr = full_lr if (lo == 0 and hi is None) else full_lr[lo:hi]
            mid_src = (
                q_in.wq_b_mid.get(id(lora))
                if isinstance(q_in.wq_b_mid, dict)
                else q_in.wq_b_mid
            )
            if mid_src is not None:
                mid = mid_src if (lo == 0 and hi is None) else mid_src[lo:hi]
                apply_bf16_lora_up_inplace(mid, lora.wq_b[1], lr, q_proj)
                continue
            if not q_in.qr_valid:
                raise RuntimeError(
                    "Path B SP wq_b LoRA requires pre-gathered BF16 wq_b_mid when "
                    "qr is an uninitialized MXFP8Rows placeholder"
                )
            qr_slice = q_in.qr if (lo == 0 and hi is None) else q_in.qr[lo:hi]
            apply_bf16_lora_inplace(qr_slice, lora.wq_b[0], lora.wq_b[1], lr, q_proj)

    def _can_use_sp_full_heads(self, sp_rows, swa) -> bool:
        """Whether this forward step can run complete-query local SP attention."""
        if (
            sp_rows is None
            or swa is None
            or swa.is_decode
            or min(getattr(swa, "num_decode_tokens", 0), sp_rows.num_tokens) != 0
            or _INDEX_SPLIT_CHECK
            or is_breakable_cudagraph_enabled()
            or getattr(self, "_uses_sparse_kv_pool", False)
            or _has_nvme_selective_recall_configured()
        ):
            return False
        active_loras = _active_loras_of(self)
        needs_wo_b_shards = False
        for lora, _ in active_loras:
            if lora.wo_a is not None:
                return False
            if lora.wq_b is not None and lora.wq_b_full is None:
                return False
            if lora.has_local_wo_lora and not lora.has_sp_wo_b_lora:
                return False
            if lora.has_sp_wo_b_lora:
                needs_wo_b_shards = True
        if (
            self.__dict__.get("_sp_wq_b_weight") is None
            or self.__dict__.get("_sp_wq_b_sf") is None
            or self.__dict__.get("_sp_wq_b_gemm") is None
            or self.__dict__.get("_sp_attn_sink") is None
        ):
            return False
        if self.compressor is not None and not (
            type(self.compressor) is DeepseekCompressor
            and getattr(self.compressor, "_sp_kernel", None) is not None
            and self.compressor.compress_ratio in (1, 2)
        ):
            return False
        swa_cache = getattr(self.swa_cache_layer, "kv_cache", None)
        if (
            swa_cache is None
            or swa_cache.numel() == 0
            or getattr(swa, "slot_mapping", None) is None
        ):
            return False
        wo = getattr(self, "_wo_projection_weights", None)
        can_wo = getattr(wo, "can_project_sp_full_heads", None)
        if can_wo is None:
            return False
        if needs_wo_b_shards:
            try:
                return bool(can_wo(sp_rows, with_wo_b_lora=True))
            except TypeError:
                return False
        return bool(can_wo(sp_rows))

    def _project_sp_full_q(
        self, local_q_cast, real: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        full_heads = self._sp_full_heads_count()
        q = torch.empty((real, full_heads, self.head_dim), dtype=dtype, device=device)
        if real > 0:
            small_gemm = getattr(self, "_sp_wq_b_gemm_small", None)
            gemm = small_gemm if (real <= 512 and small_gemm is not None) else self._sp_wq_b_gemm
            gemm(
                local_q_cast.values[:real],
                self._sp_wq_b_weight,
                local_q_cast.scales[:real].view(torch.uint32),
                self._sp_wq_b_sf,
                q.view(real, full_heads * self.head_dim),
            )
        return q

    def _forward_sp_full_heads(
        self, sp_rows, positions, hidden_states, swa, original_swa, metadata
    ):
        """Complete-query sequence-parallel prefill on an encoder layer.

        Each rank computes full-head ``q``, local indexing, full-head sparse MLA,
        and full WO-A/WO-B locally on its own ``real`` rows while asynchronously
        all-gathering only the compact 528 B/row SWA records (and compressor
        projections on KV-source layers) behind local ``q`` projection and RoPE.
        """
        from spark_ds41.tilelang.cache_writer import RECORD_BYTES, write_swa_records
        from spark_ds41.tilelang.front import sp_attention_front
        from spark_ds41.tilelang.linear import empty_mxfp8

        local_rows = sp_rows.local_rows
        real = sp_rows.real_rows
        start = sp_rows.start
        num_tokens = sp_rows.num_tokens
        active_loras = tuple(
            (lora, lora_rt.local_rows(sp_rows))
            for lora, lora_rt in _active_loras_of(self)
        )
        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
        if any(
            lora.has_wqa_wkv_lora and local_lr is not None
            for lora, local_lr in active_loras
        ):
            from spark_ds41.model.lora import apply_wqa_wkv_lora_inplace

            for lora, local_lr in active_loras:
                if lora.has_wqa_wkv_lora and local_lr is not None:
                    apply_wqa_wkv_lora_inplace(
                        hidden_states[:real],
                        qr_kv[:real],
                        self.q_lora_rank,
                        lora,
                        local_lr,
                    )
        local_qr = torch.empty(
            (local_rows, self.q_lora_rank), dtype=qr_kv.dtype, device=qr_kv.device
        )
        local_q_cast = empty_mxfp8(local_qr)
        local_records = torch.empty(
            (local_rows, RECORD_BYTES["swa"]), dtype=torch.uint8, device=qr_kv.device
        )
        comp_locals: tuple[torch.Tensor, ...] = ()
        if self.compressor is not None:
            self.compressor._prefetched_sp_gathered = None
            comp_locals = self.compressor.project_sp_local(hidden_states, sp_rows)
        wq_b_full_loras = tuple(
            (lora, local_lr)
            for lora, local_lr in active_loras
            if lora.wq_b_full is not None and local_lr is not None
        )
        if real > 0:
            sp_attention_front(
                qr_kv[:real],
                self.q_norm.weight,
                self.kv_norm.weight,
                self.q_norm.variance_epsilon,
                positions[start : start + real],
                self.rotary_emb.cos_sin_cache,
                local_q_cast.values[:real],
                local_q_cast.scales[:real],
                local_records[:real],
            )
            if wq_b_full_loras:
                # Populate local_qr in exact BF16 (0-ULP match to attention_front)
                # directly from strided qr_kv so full-head wq_b LoRA preserves
                # non-SP BF16 precision without extra network bytes.
                self.q_norm(qr_kv[:real, : self.q_lora_rank], out=local_qr[:real])
        dtype = qr_kv.dtype
        device = qr_kv.device
        del qr_kv
        if hasattr(sp_rows, "can_gather_async") and sp_rows.can_gather_async(device):
            gathered, wait_front = sp_rows.gather_many_async(
                local_records, *comp_locals
            )
        else:
            gathered = sp_rows.gather_many(local_records, *comp_locals)
            wait_front = None
        swa_records = gathered[0]
        comp_gathered = tuple(gathered[1:])
        index_query = None
        if self.indexer is not None:
            index_weights = self.indexer.weights_proj(hidden_states)[:real]
            if real > 0:
                query = self._index_query(
                    local_qr,
                    positions[start : start + real],
                    hidden_states,
                    index_weights,
                    0,
                    real,
                    swa,
                    local_q_cast,
                )
            else:
                h = self.indexer.heads
                query = (
                    torch.empty((0, h, 64), dtype=torch.uint8, device=device),
                    torch.empty((0, h, 4), dtype=torch.uint8, device=device),
                    index_weights[:0],
                )
            del index_weights
            index_query = (*query, sp_rows, None)
        q = self._project_sp_full_q(local_q_cast, real, dtype, device)
        if wq_b_full_loras:
            from spark_ds41.model.lora import apply_bf16_lora_inplace

            full_heads = self._sp_full_heads_count()
            q_2d = q.view(real, full_heads * self.head_dim)
            for lora, local_lr in wq_b_full_loras:
                apply_bf16_lora_inplace(
                    local_qr[:real],
                    lora.wq_b_full[0],
                    lora.wq_b_full[1],
                    local_lr,
                    q_2d,
                )
        del local_qr, local_q_cast
        if real > 0 and not getattr(self, "_sp_mla_fuses_q_rope", False):
            q = self._rope(q, positions[start : start + real], "q")
        self._issue_wo_prefetch(real, after="q-b")
        if wait_front is not None:
            wait_front()
        engram_pf = sp_prefill.pop_engram_prefetch()
        if engram_pf is not None:
            engram_pf(
                torch.cuda.current_stream(device),
                sp_prefill._side_stream(device),
            )
        write_swa_records(
            swa_records,
            self.swa_cache_layer.kv_cache,
            swa.slot_mapping[:num_tokens],
            page_size=self.swa_cache_layer.block_size,
        )
        del swa_records
        if comp_gathered:
            self.compressor._prefetched_sp_gathered = comp_gathered
        if self.compressor is not None and swa is original_swa:
            self._prepare_global_kv(positions, hidden_states, sp_rows=sp_rows)
        if self.compressor is not None and hasattr(
            self.compressor, "_prefetched_sp_gathered"
        ):
            self.compressor._prefetched_sp_gathered = None
        del hidden_states
        output = self._alloc_mqa_output(q)
        self.forward_mqa(
            q,
            None,
            positions,
            output,
            index_query=index_query,
            sp_full_heads_rows=sp_rows,
        )
        del q, index_query
        then = lambda: l2_prefetch.issue(self._l2pf_ffn, num_tokens)
        sp_wo_b_loras = tuple(
            (lora.wo_b_sp_shards, local_lr)
            for lora, local_lr in active_loras
            if lora.has_sp_wo_b_lora and local_lr is not None
        )
        if len(sp_wo_b_loras) == 1:
            return self._wo_projection_weights.project_sp_full_heads(
                output,
                sp_rows,
                then=then,
                wo_b_sp_shards=sp_wo_b_loras[0][0],
                lora_rows=sp_wo_b_loras[0][1],
            )
        if len(sp_wo_b_loras) > 1:
            return self._wo_projection_weights.project_sp_full_heads(
                output,
                sp_rows,
                then=then,
                sp_wo_b_loras=sp_wo_b_loras,
            )
        return self._wo_projection_weights.project_sp_full_heads(
            output, sp_rows, then=then
        )

    def _forward(self, positions, hidden_states):
        if not self._ready:
            raise RuntimeError("V4.1 attention metadata is not prepared")
        sp_rows = sp_prefill.current()
        if sp_rows is not None:
            metadata = get_forward_context().attn_metadata
            original_swa = (
                metadata[self.swa_cache_layer.prefix]
                if isinstance(metadata, dict)
                else None
            )
            swa = (
                self._query_metadata(original_swa)
                if original_swa is not None
                else None
            )
            if self._can_use_sp_full_heads(sp_rows, swa):
                return self._forward_sp_full_heads(
                    sp_rows, positions, hidden_states, swa, original_swa, metadata
                )
        if (
            sp_rows is None
            and getattr(self, "n_local_heads", 1) == 0
            and self.indexer is None
            and self.compressor is None
        ):
            from spark_ds41.tilelang.gemm import DECODE_ROWS

            rows = hidden_states.shape[0]
            in_dtype, in_device = hidden_states.dtype, hidden_states.device
            wqa = self.fused_wqa_wkv
            needs_wqa_collective = (
                getattr(wqa, "tp_size", 1) > 1
                and getattr(wqa, "gather_output", False)
                and (
                    not isinstance(wqa, _PaddedMergedColumnParallelLinear)
                    or rows <= DECODE_ROWS
                )
            )
            if needs_wqa_collective:
                _ = wqa(hidden_states)
            del hidden_states
            output = torch.empty((rows, 0, 512), dtype=in_dtype, device=in_device)
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict) and self.swa_cache_layer.prefix in metadata:
                self.forward_mqa(output, None, positions, output)
            return self._o_proj(output, sp_rows=None)
        index_weights = None
        pre_index_query = None
        finish_front = None
        front = None
        q_cast = None
        wq_b_mid = None
        qr_valid = True
        local_hidden = None
        wqa_aux_done = None
        wqa_main_scratch = None
        compressor_preprojected = False
        if sp_rows is not None and (
            self.compressor is None
            or (
                type(self.compressor) is DeepseekCompressor
                and getattr(self.compressor, "_sp_kernel", None) is not None
            )
        ):
            if self.compressor is not None:
                # The compressor projects this rank's rows itself and gathers its
                # values (and gates at ratio two): _prepare_global_kv below.
                local_hidden = hidden_states
            wqa_wkv_loras = tuple(
                (lora, lora_rt)
                for lora, lora_rt in _active_loras_of(self)
                if lora.has_wqa_wkv_lora
            )
            has_wqa_wkv_lora = bool(wqa_wkv_loras)
            if getattr(self.fused_wqa_wkv, "tp_size", 1) == 1 or getattr(
                self.fused_wqa_wkv, "replicated_sp_prefill", False
            ):
                # Sequence-parallel prefill without a compressor, or with one that
                # projects local rows, when fused_wqa_wkv is replicated: the row-wise
                # front (projection, q norm + MXFP8 cast, kv norm + RoPE + SWA record
                # packing, local index weights) runs on this rank's rows; only the
                # MXFP8 q cast and SWA records (plus narrow wq_b LoRA mid if active)
                # are gathered.
                qr_kv, _ = self.fused_wqa_wkv(hidden_states)
                if has_wqa_wkv_lora and sp_rows.real_rows > 0:
                    from spark_ds41.model.lora import apply_wqa_wkv_lora_inplace

                    for lora, lora_rt in wqa_wkv_loras:
                        local_lr = lora_rt.local_rows(sp_rows)
                        assert local_lr is not None
                        apply_wqa_wkv_lora_inplace(
                            hidden_states[: sp_rows.real_rows],
                            qr_kv[: sp_rows.real_rows],
                            self.q_lora_rank,
                            lora,
                            local_lr,
                        )
                (
                    front,
                    qr,
                    kv,
                    q_cast,
                    wq_b_mid,
                    index_weights,
                    pre_index_query,
                    finish_front,
                ) = self._sp_front(sp_rows, hidden_states, qr_kv, positions)
                qr_valid = front is None and q_cast is None
                del qr_kv
                hidden_states = None
                rows = sp_rows.num_tokens
            else:
                # Column-sharded fused_wqa_wkv: gather the local MXFP8 rows (and
                # local index head weights) in one grouped collective, run the
                # sharded projection across TP, and release the hidden state.
                local_q = (
                    None
                    if has_wqa_wkv_lora
                    else kernels.try_provided_mxfp8(hidden_states)
                )
                extra = (
                    (self.indexer.weights_proj(hidden_states),)
                    if self.indexer is not None
                    else ()
                )
                if local_q is not None:
                    gathered, *rest = sp_rows.gather_mxfp8(local_q, *extra)
                    hidden_states = gathered.rows
                elif extra:
                    hidden_states, *rest = sp_rows.gather_many(hidden_states, *extra)
                    gathered = kernels.cast_mxfp8(hidden_states)
                else:
                    hidden_states = sp_rows.gather(hidden_states)
                    gathered = kernels.cast_mxfp8(hidden_states)
                    rest = []
                if rest:
                    (index_weights,) = rest
                rows = hidden_states.shape[0]
                with kernels.mxfp8_inputs(gathered):
                    qr_kv, _ = self.fused_wqa_wkv(hidden_states)
                if has_wqa_wkv_lora:
                    from spark_ds41.model.lora import apply_wqa_wkv_lora_inplace

                    for lora, lora_rt in wqa_wkv_loras:
                        apply_wqa_wkv_lora_inplace(
                            hidden_states,
                            qr_kv,
                            self.q_lora_rank,
                            lora,
                            lora_rt.current_rows(rows),
                        )
                del gathered
                hidden_states = None
                if getattr(self, "n_local_heads", 1) > 0:
                    qr, kv = qr_kv.split((self.q_lora_rank, 512), dim=-1)
                    del qr_kv
                    qr, kv = self.q_norm(qr), self.kv_norm(kv)
                else:
                    qr = self.q_norm(qr_kv[:, : self.q_lora_rank])
                    kv = None
                    del qr_kv
        else:
            gathered = None
            if sp_rows is not None:
                # Sequence-parallel prefill: attention runs on every row, and the
                # projection reads the gathered rows' MXFP8 cast.
                hidden_states = sp_rows.gather(hidden_states)
                gathered = kernels.cast_mxfp8(hidden_states)
            rows = hidden_states.shape[0]
            pre_metadata = (
                cast(
                    dict[str, DeepseekV41Metadata] | None,
                    get_forward_context().attn_metadata,
                )
                if sp_rows is None
                else None
            )
            pre_original_swa = (
                pre_metadata[self.swa_cache_layer.prefix]
                if isinstance(pre_metadata, dict)
                else None
            )
            pre_swa = (
                self._query_metadata(pre_original_swa)
                if pre_original_swa is not None
                else None
            )
            overlap_weights, overlap_compressor = self._can_overlap_wqa_gather(
                pre_swa, pre_original_swa, sp_rows, rows, hidden_states
            )
            if overlap_weights or overlap_compressor:
                stream = aux_stream()
                assert stream is not None
                main_stream = torch.cuda.current_stream(hidden_states.device)
                fork_ev, done_ev = _wqa_overlap_events(hidden_states.device)
                with kernels.mxfp8_inputs(gathered):
                    local_out = self.fused_wqa_wkv._project_local(hidden_states)
                del gathered
                fork_ev.record(main_stream)
                qr_kv = self.fused_wqa_wkv._gather_local(local_out)
                del local_out
                wqa_main_scratch, wqa_aux_scratch = (
                    current_workspace_manager().get_simultaneous(
                        *self._wqa_overlap_workspace_specs(
                            rows,
                            overlap_weights=overlap_weights,
                            overlap_compressor=overlap_compressor,
                        )
                    )
                )
                retain_cuda_graph_capture_resource(wqa_main_scratch)
                hidden_states.record_stream(stream)
                stream.wait_event(fork_ev)
                with (
                    torch.cuda.stream(stream),
                    use_preallocated_workspace(wqa_aux_scratch),
                ):
                    if overlap_weights:
                        index_weights = self.indexer.weights_proj(hidden_states)
                    if overlap_compressor:
                        self.compressor._project_local(hidden_states)
                        compressor_preprojected = True
                    done_ev.record(stream)
                if index_weights is not None:
                    index_weights.record_stream(main_stream)
                wqa_aux_done = done_ev
            else:
                with kernels.mxfp8_inputs(gathered):
                    qr_kv, _ = self.fused_wqa_wkv(hidden_states)
                del gathered
            wqa_wkv_loras = tuple(
                (lora, lora_rt)
                for lora, lora_rt in _active_loras_of(self)
                if lora.has_wqa_wkv_lora
            )
            if wqa_wkv_loras:
                from spark_ds41.model.lora import apply_wqa_wkv_lora_inplace

                for lora, lora_rt in wqa_wkv_loras:
                    apply_wqa_wkv_lora_inplace(
                        hidden_states,
                        qr_kv,
                        self.q_lora_rank,
                        lora,
                        lora_rt.current_rows(rows),
                    )
            front = self._front(qr_kv, positions)
            if front is None:
                if getattr(self, "n_local_heads", 1) > 0:
                    qr, kv = qr_kv.split((self.q_lora_rank, 512), dim=-1)
                    del qr_kv
                    qr, kv = self.q_norm(qr), self.kv_norm(kv)
                else:
                    qr = self.q_norm(qr_kv[:, : self.q_lora_rank])
                    kv = None
                    del qr_kv
            else:
                del qr_kv
        if front is None:
            if q_cast is None and (
                self.n_local_heads > 0 or self.indexer is not None
            ):
                q_cast = kernels.cast_mxfp8(qr)
            front_wrote_kv = False
        else:
            qr, kv, q_cast = front
            front = None
            front_wrote_kv = True
        metadata = cast(
            dict[str, DeepseekV41Metadata] | None,
            get_forward_context().attn_metadata,
        )
        original_swa = (
            metadata[self.swa_cache_layer.prefix]
            if isinstance(metadata, dict)
            else None
        )
        swa = self._query_metadata(original_swa) if original_swa is not None else None
        overlap_decode = (
            self._can_overlap_decode(swa, sp_rows, front_wrote_kv, rows)
            if swa is not None
            else False
        )
        extend_tile = self._extend_tile_limit()
        tile_extend = (
            not overlap_decode
            and self.n_local_heads > 0
            and rows > extend_tile
            and (swa is None or not swa.is_decode)
            and not BreakableCUDAGraphCapture.is_active()
            and not torch.cuda.is_current_stream_capturing()
            and "forward_mqa" not in self.__dict__
        )
        defer_q = tile_extend or (
            swa is not None
            and not overlap_decode
            and self.n_local_heads > 0
            and self.indexer is not None
            and sp_rows is not None
            and pre_index_query is not None
            and not _INDEX_SPLIT_CHECK
            and not swa.is_decode
            and min(getattr(swa, "num_decode_tokens", 0), rows) == 0
        )
        if not defer_q and finish_front is not None:
            finish_front()
            finish_front = None
        if defer_q:
            q = None
        elif self.n_local_heads > 0:
            ws_ctx = (
                use_preallocated_workspace(wqa_main_scratch)
                if wqa_main_scratch is not None
                else contextlib.nullcontext()
            )
            with ws_ctx, kernels.mxfp8_inputs(q_cast):
                q_proj = self.wq_b(qr)
            if any(lora.wq_b is not None for lora, _ in _active_loras_of(self)):
                self._apply_wq_b_lora_inplace(
                    _QueryInputs(qr, q_cast, wq_b_mid, qr_valid=qr_valid),
                    q_proj,
                    total_rows=rows,
                )
            q = q_proj.view(rows, self.n_local_heads, 512)
            del q_proj
        else:
            q = torch.empty((rows, 0, 512), dtype=qr.dtype, device=qr.device)
        defer_wo_prefetch = (
            not defer_q
            and swa is not None
            and BreakableCUDAGraphCapture.is_active()
            and (compressor_preprojected or self.compressor is None)
        )
        if not defer_q:
            if self.indexer is None:
                del q_cast
            if not defer_wo_prefetch:
                self._issue_wo_prefetch(
                    rows, after="q-b", compressor_preprojected=compressor_preprojected
                )
        if wqa_aux_done is not None:
            torch.cuda.current_stream(q.device).wait_event(wqa_aux_done)
            wqa_aux_done = None
            wqa_main_scratch = None
        if swa is None:
            # Memory profiling has no cache pages; serving does not use this branch.
            if tile_extend:
                if finish_front is not None:
                    finish_front()
                    finish_front = None
                tiled_inputs = [_QueryInputs(qr, q_cast, wq_b_mid, qr_valid=qr_valid)]
                del qr, q_cast, wq_b_mid, kv, hidden_states, local_hidden, index_weights
                return self._forward_tiled_extend_profile(
                    tiled_inputs,
                    positions,
                    rows,
                    sp_rows=sp_rows,
                )
            if self.n_local_heads > 0:
                q = self._rope(q, positions, "q")
            q_cast = None
            del qr, wq_b_mid, kv, hidden_states, local_hidden, index_weights, q_cast
            output = torch.zeros_like(q)
            del q
        else:
            if not overlap_decode and not defer_q and self.n_local_heads > 0:
                q = self._rope(q, positions, "q")
            if not front_wrote_kv and getattr(self, "n_local_heads", 1) > 0:
                self._cache_context_kv(kv, positions)
            if overlap_decode:
                index_query = self._forward_decode_overlapped(
                    q,
                    qr,
                    positions,
                    hidden_states,
                    index_weights,
                    rows,
                    metadata,
                    swa,
                    original_swa,
                    q_cast,
                    compressor_preprojected=compressor_preprojected,
                )
                del q_cast, qr, hidden_states, index_weights
                output = self._alloc_mqa_output(q)
                self.forward_mqa(
                    q,
                    kv,
                    positions,
                    output,
                    index_query=index_query,
                    defer_wo_prefetch=defer_wo_prefetch,
                )
                del q, kv, index_query
            else:
                if swa is original_swa:
                    if hidden_states is not None:
                        self._prepare_global_kv(positions, hidden_states)
                    elif local_hidden is not None:
                        self._prepare_global_kv(
                            positions, local_hidden, sp_rows=sp_rows
                        )
                if self.compressor is not None and hasattr(
                    self.compressor, "_prefetched_sp_gathered"
                ):
                    self.compressor._prefetched_sp_gathered = None
                del local_hidden
                index_query = None
                if self.indexer is not None:
                    # Sequence-parallel prefill: the indexer is replicated, so each
                    # rank scores and selects only its own rows, and forward_mqa
                    # gathers the selected positions. Every row is independent.
                    split = self._decode_index_split(swa, sp_rows, rows, metadata)
                    if pre_index_query is not None and split is not None and not _INDEX_SPLIT_CHECK:
                        query = pre_index_query
                        reference = None
                    else:
                        first = split.start if split is not None else 0
                        last = first + split.real_rows if split is not None else rows
                        query = self._index_query(
                            qr,
                            positions,
                            hidden_states,
                            index_weights,
                            first,
                            last,
                            swa,
                            q_cast,
                        )
                        reference = None
                        if split is not None and _INDEX_SPLIT_CHECK:
                            reference = self._index_query(
                                qr,
                                positions,
                                hidden_states,
                                index_weights,
                                0,
                                rows,
                                swa,
                                q_cast,
                            )
                    if not defer_q:
                        del q_cast
                    index_query = (*query, split, reference)
                if tile_extend:
                    tiled_inputs = [_QueryInputs(qr, q_cast, wq_b_mid, qr_valid=qr_valid)]
                    del qr, q_cast, wq_b_mid, kv, hidden_states, index_weights
                    return self._forward_tiled_extend(
                        tiled_inputs,
                        positions,
                        rows,
                        swa,
                        metadata,
                        index_query=index_query,
                        finish_front=finish_front,
                        sp_rows=sp_rows,
                    )
                if defer_q:
                    deferred_q = _QueryInputs(qr, q_cast, wq_b_mid, qr_valid=qr_valid)
                    output = None
                    del qr, q_cast, wq_b_mid, hidden_states, index_weights
                else:
                    deferred_q = None
                    del qr, wq_b_mid, hidden_states, index_weights
                    output = self._alloc_mqa_output(q)
                if deferred_q is not None:
                    output = self.forward_mqa(
                        q,
                        kv,
                        positions,
                        output,
                        index_query=index_query,
                        deferred_q=deferred_q,
                        finish_front=finish_front,
                    )
                else:
                    if finish_front is not None:
                        finish_front()
                    self.forward_mqa(
                        q,
                        kv,
                        positions,
                        output,
                        index_query=index_query,
                        defer_wo_prefetch=defer_wo_prefetch,
                    )
                del q, kv, index_query, deferred_q
        return self._o_proj(output, sp_rows=sp_rows)

    def _issue_wo_prefetch(
        self, rows, *, after, compressor_preprojected: bool = False
    ):
        """Issue the WO window's L2 prefetch at its point in this layer's forward
        (``l2_prefetch``): after Q-B, or right after the compressor in a layer that
        owns one. There the compressor's projection between Q-B and WO-A would evict
        WO's lines; the COMP window, the compressor's own weight, takes WO's place
        after Q-B, and WO's fill queues behind it."""
        if compressor_preprojected:
            if after == "q-b":
                l2_prefetch.issue(self._l2pf_wo, rows)
            return
        if after == ("q-b" if self.compressor is None else "compressor"):
            l2_prefetch.issue(self._l2pf_wo, rows)
        if after == "q-b":
            l2_prefetch.issue(self._l2pf_comp, rows)

    def _index_query(
        self,
        qr,
        positions,
        hidden_states,
        index_weights,
        first,
        last,
        swa,
        q_cast=None,
    ):
        """MXFP4 index queries and scaled head weights for rows [first, last)."""
        rows = last - first
        h = self.indexer.heads
        iq_data = torch.empty((rows, h, 64), dtype=torch.uint8, device=qr.device)
        iq_scale = torch.empty((rows, h, 4), dtype=torch.uint8, device=qr.device)
        if rows > 0:
            qr_rows = qr if (first == 0 and last == qr.shape[0]) else qr[first:last]
            cast_rows = (
                kernels.cast_mxfp8(qr_rows)
                if q_cast is None
                else kernels.slice_mxfp8(q_cast, first, last)
            )
            pos_rows = positions[first:last]
            if (
                rows <= getattr(self.indexer.wq_b, "tilelang_decode_rows", 0)
                and hasattr(self.indexer.wq_b, "tilelang_decode_rope_mxfp4")
                and "_quantize_index_query" not in self.__dict__
            ):
                from spark_ds41.tilelang.linear import (
                    project_block32_rope_mxfp4_decode,
                )

                with kernels.mxfp8_inputs(cast_rows):
                    project_block32_rope_mxfp4_decode(
                        self.indexer.wq_b,
                        qr_rows,
                        pos_rows,
                        self.rotary_emb.cos_sin_cache,
                        iq_data,
                        iq_scale,
                    )
                del cast_rows, q_cast
            else:
                with kernels.mxfp8_inputs(cast_rows):
                    iq = self.indexer.wq_b(qr_rows).view(rows, h, 128)
                del cast_rows, q_cast
                self._quantize_index_query(
                    "decode" if swa.is_decode else "prefill",
                    iq,
                    iq_data,
                    iq_scale,
                    positions=pos_rows,
                )
                del iq
        else:
            del q_cast
        # The BF16 head-weight projection runs on every row: its GEMV rounds
        # differently at another row count, which would move top-k selections.
        # The FP8 wq_b quantizes per row and does not depend on the row count.
        weights = (
            (
                index_weights[:rows]
                if index_weights.shape[0] == rows
                else index_weights[first:last]
            )
            if index_weights is not None
            else self.indexer.weights_proj(hidden_states)[first:last]
        )
        return iq_data, iq_scale, weights  # the projection applied the scale

    @staticmethod
    def _selection_spread(actual, expected):
        """Rows whose selected positions differ, and positions absent from `expected`.

        Unused slots (-1) are ignored; only real positions count.
        """
        actual = actual.sort(dim=-1).values
        expected = expected.sort(dim=-1).values
        where = torch.searchsorted(expected, actual).clamp_max(expected.shape[-1] - 1)
        missing = ((expected.gather(-1, where) != actual) & (actual >= 0)).sum(dim=-1)
        return (
            int((missing > 0).sum()),
            int(missing.sum()),
            int(missing.max()) if missing.numel() else 0,
        )

    def _check_index_split(
        self, split, selected, expected, repeat, expected_candidates
    ):
        """Compare this rank's split selection with the full-row indexer.

        The radix top-k keeps an arbitrary subset of the positions tied at its
        threshold, so two full-row runs can differ; `repeat` is a second run
        and measures that spread. The split passes when it differs from the
        first run no more than that, writes every row, and leaves the
        candidate lists unchanged.
        """
        real = split.real_rows
        rows = slice(split.start, split.start + real)
        actual = selected[:real]
        unwritten = int((actual == -2).any(dim=-1).sum())
        split_rows, split_positions, split_max = self._selection_spread(
            actual, expected
        )
        repeat_rows, repeat_positions, repeat_max = self._selection_spread(
            repeat, expected
        )
        bad_candidates = 0
        if expected_candidates is not None:
            candidates, lengths = expected_candidates
            bad_candidates = int(
                (
                    (self._candidates[rows] != candidates).any(dim=-1)
                    | (self._candidate_lens[rows] != lengths)
                ).sum()
            )
        log = logger.warning if unwritten or bad_candidates else logger.info
        log(
            "DeepSeek V4.1 indexer split check: layer %d rank %d rows %d-%d of %d: "
            "split vs full %d rows, %d positions (max %d); full vs full %d rows, "
            "%d positions (max %d); %d unwritten rows; %d candidate rows differ",
            self.layer_id,
            split.rank,
            rows.start,
            rows.stop,
            split.num_tokens,
            split_rows,
            split_positions,
            split_max,
            repeat_rows,
            repeat_positions,
            repeat_max,
            unwritten,
            bad_candidates,
        )

    def _launch_pending_decode_aux(
        self,
        aux_stream,
        q,
        positions,
        swa,
        metadata,
        rows,
        decode_rows,
        pad_mask,
    ):
        """Issue the overlapped decode path's deferred ``q`` RoPE and shared
        decode metadata on ``aux_stream`` after synchronizing the current stream
        with the prior aux-stream index-query work.

        Must run once per overlapped decode forward before joining
        ``aux_stream``, even when a rank-split index step deals this rank no
        rows so ``select_rows`` scores no chunk.
        """
        main_stream = torch.cuda.current_stream(q.device)
        main_stream.wait_stream(aux_stream)
        if self.n_local_heads <= 0:
            return
        main_meta = (
            self._query_metadata(metadata[self._owner().prefix])
            if self.compress_ratio
            else None
        )
        decode_specs = self._attention_workspace_specs["decode"]
        q.record_stream(aux_stream)
        with torch.cuda.stream(aux_stream):
            self._rope(q, positions, "q")
            if not decode_rows:
                meta_bufs = self._shared_decode_metadata(
                    swa,
                    main_meta,
                    rows,
                    decode_specs,
                    q.device,
                    is_padding=pad_mask,
                )
            else:
                meta_bufs = ()
        for buf in meta_bufs:
            buf.record_stream(main_stream)

    def _alloc_mqa_output(self, q: torch.Tensor):
        if getattr(self, "_mqa_emits_mxfp8", False):
            rows, heads, dim = q.shape
            return (
                torch.empty((rows, heads, dim), dtype=torch.float8_e4m3fn, device=q.device),
                torch.empty((rows, heads, dim // 32), dtype=torch.uint8, device=q.device),
            )
        return torch.empty_like(q)

    @staticmethod
    def _slice_mqa_output(output, lo: int, hi: int):
        if isinstance(output, tuple):
            return (output[0][lo:hi], output[1][lo:hi])
        return output[lo:hi]

    @eager_break_during_capture
    def forward_mqa(
        self,
        q,
        kv,
        positions,
        output,
        *,
        index_query=None,
        deferred_q=None,
        finish_front=None,
        sp_full_heads_rows=None,
        defer_wo_prefetch: bool = False,
    ):
        pending_aux = self.__dict__.pop("_pending_decode_aux", None)
        if (
            getattr(self, "n_local_heads", 1) == 0
            and self.indexer is None
            and pending_aux is None
        ):
            if finish_front is not None:
                finish_front()
            return output
        metadata = get_forward_context().attn_metadata
        swa = self._query_metadata(metadata[self.swa_cache_layer.prefix])
        mode = "decode" if swa.is_decode else "extend"
        sp_full = sp_full_heads_rows is not None
        out_first = output[0] if isinstance(output, tuple) else output
        if sp_full:
            rows = sp_full_heads_rows.num_tokens
            local_start = sp_full_heads_rows.start
            local_real = sp_full_heads_rows.real_rows
            device = out_first.device
            self._check_attention_rows(mode, local_real, sp_full_heads=True)
        else:
            if out_first is not None:
                rows = out_first.shape[0]
                device = out_first.device
            else:
                assert deferred_q is not None
                q_ref = (
                    deferred_q.qr
                    if isinstance(deferred_q, _QueryInputs)
                    else deferred_q[0]
                )
                rows = q_ref.shape[0]
                device = q_ref.device
            local_start = 0
            local_real = rows
            self._check_attention_rows(mode, rows)
        if defer_wo_prefetch:
            self._issue_wo_prefetch(rows, after="q-b", compressor_preprojected=True)
        gathered_selected = None
        wait_selected = None
        # A mixed step's decode requests, its leading rows (the batch is reordered
        # decode-first), keep the decode plan and the decode index mode: a row's
        # arithmetic must not depend on whether a prefill shares its step.
        decode_rows = 0
        if mode == "extend":
            decode_rows = min(getattr(swa, "num_decode_tokens", 0), rows)
            if decode_rows:
                self._check_attention_rows("decode", decode_rows)

        # Only the score matrix needs row chunking. All selected positions
        # survive in the source-owned buffer until their reuse interval ends.
        pad_mask = self._decode_is_padding(swa, rows)
        pending_aux_to_issue = pending_aux

        def issue_pending_aux():
            nonlocal pending_aux_to_issue
            aux = pending_aux_to_issue
            if aux is None:
                return
            pending_aux_to_issue = None
            self._launch_pending_decode_aux(
                aux, q, positions, swa, metadata, rows, decode_rows, pad_mask
            )

        if self.indexer is not None:
            index_mode = "decode" if mode == "decode" else "prefill"
            *query, split, reference = index_query
            im = self._query_metadata(metadata[self.indexer.k_cache.prefix])
            im_lengths = (
                self._masked_cache_lengths(im.cache_lengths, pad_mask, rows)
                if pad_mask is not None
                else im.cache_lengths
            )
            score_width = None
            if (
                mode == "extend"
                and self.layer_id <= self.candidate_source_layer
                and not torch.cuda.is_current_stream_capturing()
            ):
                score_width = min(
                    self._index_width * self._index_page,
                    max(1, cdiv(im.max_seq_len, self.compress_ratio or 1)),
                )
            chunk_rows = self.DECODE_CHUNK if mode == "decode" else self.INDEX_CHUNK
            index_pages = self._index_pages
            if (
                mode == "extend"
                and score_width is not None
                and score_width <= 16384
                and self._short_index_shape is not None
            ):
                index_mode = "prefill_short"
                chunk_rows = self._short_index_shape[0]
                index_pages = self._short_index_pages
            rest = (index_mode, chunk_rows, index_pages, score_width)
            decode = ("decode", self.DECODE_CHUNK, self._index_pages, None)

            def select(query, first, selected):
                # Decode requests' rows (global rows below decode_rows) take the
                # decode index mode, as in a step of decode requests alone.
                count = query[0].shape[0]
                cut = min(max(decode_rows - first, 0), count)
                if cut:
                    keep = (
                        cut == count
                        or rest[2] is not decode[2]
                        or first + count <= decode[2].shape[0]
                    )
                    select_rows(
                        [t[:cut] for t in query],
                        first,
                        selected[:cut],
                        decode,
                        keep=keep,
                    )
                if cut < count:
                    select_rows(
                        [t[cut:] for t in query],
                        first + cut,
                        selected[cut:],
                        rest,
                    )

            def select_rows(query, first, selected, params, keep=True):
                # Query rows start at global row `first`; metadata and
                # candidates are indexed by global row, `selected` by query row.
                index_mode, chunk_rows, index_pages, score_width = params
                index_width = index_pages.shape[1]
                iq_data, iq_scale, iw = query
                index_rows = iq_data.shape[0]
                buf = (
                    index_pages[first:]
                    if first and first + index_rows <= index_pages.shape[0]
                    else index_pages
                )
                for offset in range(0, index_rows, chunk_rows):
                    end = min(offset + chunk_rows, index_rows)
                    count = end - offset
                    row, row_end = first + offset, first + end
                    from spark_ds41.tilelang import (
                        metadata as tl_metadata,
                    )

                    page_table = None
                    cacheable = (
                        index_rows <= chunk_rows
                        and first + index_rows <= index_pages.shape[0]
                        and reference is None
                    )
                    if cacheable:
                        key = (id(im), row, count, index_width, self._index_page)
                        shared = get_forward_context().__dict__.setdefault(
                            "_ds41_index_pages", {}
                        )
                        entry = shared.get(key)
                        if entry is not None and entry[0] is im:
                            page_table = entry[1]
                    if page_table is None:
                        tl_metadata.pages(
                            im.req_id_per_token,
                            im_lengths,
                            im.block_table,
                            buf,
                            row,
                            count,
                            min(im.block_table.shape[1], index_width),
                            page=self._index_page,
                        )
                        page_table = buf[:count]
                        if cacheable and keep:
                            shared[key] = (im, page_table)
                    candidate_args = {}
                    if self.layer_id == self.candidate_source_layer:
                        candidate_args = dict(
                            candidate_output=self._candidates[row:row_end],
                            candidate_output_lengths=self._candidate_lens[row:row_end],
                        )
                    elif self.layer_id > self.candidate_source_layer:
                        source = self._context[
                            _source(self.prefix, self.candidate_source_layer)
                        ]
                        candidate_args = dict(
                            candidate_indices=source._candidates[row:row_end],
                            candidate_lengths=source._candidate_lens[row:row_end],
                        )
                    issue_pending_aux()
                    self._index_chunk(
                        index_mode,
                        count,
                        q_mxfp4=iq_data[offset:end],
                        q_scales=iq_scale[offset:end],
                        query_weights=iw[offset:end],
                        page_table=page_table,
                        cache_lengths=im_lengths[row:row_end],
                        score_width=score_width,
                        output_indices=selected[offset:end],
                        **candidate_args,
                    )

            if split is None:
                select(query, 0, self.topk_indices_buffer)
                issue_pending_aux()
                if pending_aux is not None:
                    torch.cuda.current_stream(device).wait_stream(pending_aux)
                    pending_aux = None
            elif sp_full:
                # Encoder SP full-head steps keep top-k strictly rank-local:
                # downstream encoder layers sharing this index source read only
                # their own [local_start, local_start + local_real) rows.
                select(
                    query,
                    local_start,
                    self.topk_indices_buffer[local_start : local_start + local_real],
                )
                issue_pending_aux()
            else:
                real = split.real_rows
                local = slice(split.start, split.start + real)
                selected = torch.empty(
                    (split.local_rows, 512), dtype=torch.int32, device=device
                )
                owns_candidates = self.layer_id == self.candidate_source_layer
                expected = repeat = expected_candidates = None
                if reference is not None:
                    # Sentinels make unwritten rows visible to the comparison.
                    self.topk_indices_buffer[:rows].fill_(-2)
                    if owns_candidates:
                        self._candidates[:rows].fill_(-2)
                        self._candidate_lens[:rows].fill_(-2)
                    select(reference, 0, self.topk_indices_buffer)
                    expected = self.topk_indices_buffer[local].clone()
                    if owns_candidates:
                        expected_candidates = (
                            self._candidates[local].clone(),
                            self._candidate_lens[local].clone(),
                        )
                    # A second full-row run measures the top-k's own spread.
                    repeat = torch.full(
                        (rows, 512), -2, dtype=torch.int32, device=device
                    )
                    select(reference, 0, repeat)
                    repeat = repeat[local]
                    selected.fill_(-2)
                    if owns_candidates:
                        self._candidates[local].fill_(-2)
                        self._candidate_lens[local].fill_(-2)
                select(query, split.start, selected)
                issue_pending_aux()
                if reference is not None:
                    self._check_index_split(
                        split, selected, expected, repeat, expected_candidates
                    )
                    self.topk_indices_buffer[:rows].copy_(split.gather(selected))
                elif hasattr(split, "gather_many_async") and getattr(
                    split, "can_gather_async", lambda *_: False
                )(device):
                    (gathered_selected,), wait_selected = split.gather_many_async(
                        selected
                    )
                else:
                    self.topk_indices_buffer[:rows].copy_(split.gather(selected))

        if pending_aux is not None:
            issue_pending_aux()
            torch.cuda.current_stream(device).wait_stream(pending_aux)
        if getattr(self, "n_local_heads", 1) == 0:
            if wait_selected is not None:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                del gathered_selected
            if finish_front is not None:
                finish_front()
            # A zero-head rank on a KV-source layer (e.g. L20 on TP5/6/7) can
            # still own attention heads on downstream reuse layers (L21..), so
            # complete demand recall before returning early.
            if self.is_kv_source and self.compress_ratio and _has_active_selective_recall():
                owner = self._context[_source(self.prefix, self.index_source_layer_id)]
                main = (
                    self._resolve_sparse_pool_main_metadata(
                        metadata, owner, rows=local_real, row_lo=local_start
                    )
                    if getattr(self, "_uses_sparse_kv_pool", False)
                    else self._query_metadata(metadata[self._owner().prefix])
                )
                if main is not None:
                    self._maybe_recall_selective_kv(
                        main, owner, local_real, row_lo=local_start
                    )
            return
        owner = (
            self._context[_source(self.prefix, self.index_source_layer_id)]
            if self.compress_ratio
            else self
        )
        if getattr(self, "_uses_sparse_kv_pool", False):
            if wait_selected is not None and self.is_kv_source:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                del gathered_selected
                wait_selected = None
            main = self._resolve_sparse_pool_main_metadata(
                metadata, owner, rows=local_real, row_lo=local_start
            )
        else:
            main = (
                self._query_metadata(metadata[self._owner().prefix])
                if self.compress_ratio
                else None
            )
        if main is not None and self.is_kv_source and _has_active_selective_recall():
            if wait_selected is not None:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                del gathered_selected
                wait_selected = None
            self._maybe_recall_selective_kv(
                main, owner, local_real, row_lo=local_start
            )
        if decode_rows:
            if wait_selected is not None:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                del gathered_selected
            if finish_front is not None:
                finish_front()
                finish_front = None
            if deferred_q is not None:
                q_in = (
                    deferred_q
                    if isinstance(deferred_q, _QueryInputs)
                    else _QueryInputs(deferred_q[0], deferred_q[1])
                )
                deferred_q = None
                with kernels.mxfp8_inputs(q_in.q_cast):
                    q_proj = self.wq_b(q_in.qr)
                if any(lora.wq_b is not None for lora, _ in _active_loras_of(self)):
                    self._apply_wq_b_lora_inplace(q_in, q_proj, total_rows=rows)
                q = q_proj.view(rows, self.n_local_heads, 512)
                del q_proj, q_in
                self._issue_wo_prefetch(rows, after="q-b")
                q = self._rope(q, positions, "q")
            if output is None:
                output = self._alloc_mqa_output(q)
            pad_kw = {"is_padding": pad_mask} if pad_mask is not None else {}
            self._attend_split(
                q, output, positions, swa, main, owner, rows, decode_rows,
                **pad_kw,
            )
            return output
        if finish_front is not None:
            finish_front()
            finish_front = None
        extend_tile = self._extend_tile_limit()
        if mode == "extend" and rows > extend_tile and not sp_full:
            q_in = None
            if deferred_q is not None:
                q_in = (
                    deferred_q
                    if isinstance(deferred_q, _QueryInputs)
                    else _QueryInputs(deferred_q[0], deferred_q[1])
                )
                deferred_q = None
            prefetched = False
            for lo, hi in self._extend_tile_ranges(rows, extend_tile):
                if q_in is not None:
                    q_tile = self._project_q_tile(q_in, positions, lo, hi, rows)
                else:
                    q_tile = q[lo:hi]
                if not prefetched:
                    prefetched = True
                    if q_in is not None:
                        self._issue_wo_prefetch(rows, after="q-b")
                    if wait_selected is not None:
                        wait_selected()
                        self.topk_indices_buffer[:rows].copy_(gathered_selected)
                        del gathered_selected
                        wait_selected = None
                if output is None:
                    q_shape_stub = torch.empty(
                        (rows, self.n_local_heads, 512),
                        dtype=q_tile.dtype,
                        device="meta",
                    )
                    output = self._alloc_attn_out(q_shape_stub, device=q_tile.device)
                self._attend_extend_tile(
                    q_tile,
                    self._slice_mqa_output(output, lo, hi),
                    positions[lo:hi],
                    swa,
                    main,
                    owner,
                    lo,
                    hi,
                    pad_mask=pad_mask,
                )
                del q_tile
            return output
        if deferred_q is not None:
            q_in = (
                deferred_q
                if isinstance(deferred_q, _QueryInputs)
                else _QueryInputs(deferred_q[0], deferred_q[1])
            )
            deferred_q = None
            with kernels.mxfp8_inputs(q_in.q_cast):
                q_proj = self.wq_b(q_in.qr)
            if any(lora.wq_b is not None for lora, _ in _active_loras_of(self)):
                self._apply_wq_b_lora_inplace(q_in, q_proj, total_rows=rows)
            q = q_proj.view(rows, self.n_local_heads, 512)
            del q_proj, q_in
            self._issue_wo_prefetch(rows, after="q-b")
            q = self._rope(q, positions, "q")
        if sp_full and local_real == 0:
            return output
        if output is None:
            output = self._alloc_mqa_output(q)
        # Reuse the shared arena only after indexing completes. Keep full-batch
        # metadata beside, not overlapping, the native attention scratch.
        metadata_specs = self._attention_workspace_specs[mode]
        scratch_specs = (
            self._attention_scratch_specs(mode, local_real, sp_full_heads=True)
            if sp_full
            else self._attention_scratch_specs(mode, rows)
        )
        pad_kw = {"is_padding": pad_mask} if pad_mask is not None else {}
        offset_kw = {"offset": local_start} if local_start else {}
        # Layers sharing cache groups map identical pages, so the first layer of
        # each group keeps its metadata for the rest of the forward on decode and
        # decode-sized extend steps. Every replay rewrites it before use, so it
        # is an ordinary graph-pool activation: retaining it would pin one copy
        # per captured graph.
        if mode == "decode" or local_real <= self._decode_capacity:
            shared_specs = (
                metadata_specs
                if (mode == "decode" and not sp_full)
                else tuple(
                    ((local_real, *shape[1:]), dtype) for shape, dtype in metadata_specs
                )
            )
            metadata_buffers = self._shared_decode_metadata(
                swa, main, local_real, shared_specs, device, **offset_kw, **pad_kw
            )
            arena = current_workspace_manager().get_simultaneous(*scratch_specs)
            scratch = list(arena)
        elif not torch.cuda.is_current_stream_capturing():
            extend_specs = tuple(
                ((local_real, *shape[1:]), dtype) for shape, dtype in metadata_specs
            )
            metadata_buffers = self._shared_extend_metadata(
                swa, main, local_real, extend_specs, device, **offset_kw, **pad_kw
            )
            arena = current_workspace_manager().get_simultaneous(*scratch_specs)
            scratch = list(arena)
        else:
            arena = current_workspace_manager().get_simultaneous(
                *metadata_specs, *scratch_specs
            )
            metadata_count = len(metadata_specs)
            self._write_decode_metadata(
                arena, swa, main, local_real, **offset_kw, **pad_kw
            )
            metadata_buffers = arena[:metadata_count]
            scratch = arena[metadata_count:]
        if wait_selected is not None:
            wait_selected()
            self.topk_indices_buffer[:rows].copy_(gathered_selected)
            del gathered_selected
        swa_indices, swa_lengths, top_lengths = metadata_buffers[:3]
        kwargs = {}
        if main is not None:
            kwargs = dict(
                indexed_indices=owner.topk_indices_buffer[
                    local_start : local_start + local_real
                ],
                indexed_lengths=top_lengths[:local_real],
                indexed_page_table=metadata_buffers[3][:local_real],
            )
        # Keep the borrowed arena, not aliases of the transient query storage.
        retain_cuda_graph_capture_resource(arena)
        attend_kw = {"sp_full_heads": True} if sp_full else {}
        pos_slice = (
            positions[local_start : local_start + local_real]
            if sp_full
            else positions
        )
        self._attend(
            mode,
            q,
            output,
            scratch=scratch,
            positions=pos_slice,
            swa_indices=swa_indices[:local_real],
            swa_lengths=swa_lengths[:local_real],
            **attend_kw,
            **kwargs,
        )
        return output

    def _extend_tile_limit(self) -> int:
        return int(
            getattr(self, "_extend_capacity", self.EXTEND_TILE) or self.EXTEND_TILE
        )

    @staticmethod
    def _extend_tile_ranges(
        total_rows: int, max_tile: int
    ) -> tuple[tuple[int, int], ...]:
        """Split ``total_rows`` into balanced contiguous ``(lo, hi)`` slices of
        at most ``max_tile`` rows each."""
        if total_rows <= 0:
            return ()
        if max_tile <= 0 or total_rows <= max_tile:
            return ((0, total_rows),)
        num_tiles = cdiv(total_rows, max_tile)
        base, rem = divmod(total_rows, num_tiles)
        ranges = []
        lo = 0
        for i in range(num_tiles):
            hi = lo + base + (1 if i < rem else 0)
            ranges.append((lo, hi))
            lo = hi
        return tuple(ranges)

    def _run_indexer(
        self,
        mode: str,
        rows: int,
        decode_rows: int,
        device: torch.device,
        metadata,
        index_query,
        pad_mask,
        pending_aux,
        issue_pending_aux,
    ):
        gathered_selected = None
        wait_selected = None
        index_mode = "decode" if mode == "decode" else "prefill"
        *query, split, reference = index_query
        im = self._query_metadata(metadata[self.indexer.k_cache.prefix])
        im_lengths = (
            self._masked_cache_lengths(im.cache_lengths, pad_mask, rows)
            if pad_mask is not None
            else im.cache_lengths
        )
        score_width = None
        if (
            mode == "extend"
            and self.layer_id <= self.candidate_source_layer
            and not torch.cuda.is_current_stream_capturing()
        ):
            score_width = min(
                self._index_width * self._index_page,
                max(1, cdiv(im.max_seq_len, self.compress_ratio or 1)),
            )
        chunk_rows = self.DECODE_CHUNK if mode == "decode" else self.INDEX_CHUNK
        index_pages = self._index_pages
        if (
            mode == "extend"
            and score_width is not None
            and score_width <= 16384
            and self._short_index_shape is not None
        ):
            index_mode = "prefill_short"
            chunk_rows = self._short_index_shape[0]
            index_pages = self._short_index_pages
        rest = (index_mode, chunk_rows, index_pages, score_width)
        decode = ("decode", self.DECODE_CHUNK, self._index_pages, None)

        def select(query, first, selected):
            # Decode requests' rows (global rows below decode_rows) take the
            # decode index mode, as in a step of decode requests alone.
            count = query[0].shape[0]
            cut = min(max(decode_rows - first, 0), count)
            if cut:
                keep = (
                    cut == count
                    or rest[2] is not decode[2]
                    or first + count <= decode[2].shape[0]
                )
                select_rows(
                    [t[:cut] for t in query],
                    first,
                    selected[:cut],
                    decode,
                    keep=keep,
                )
            if cut < count:
                select_rows(
                    [t[cut:] for t in query],
                    first + cut,
                    selected[cut:],
                    rest,
                )

        def select_rows(query, first, selected, params, keep=True):
            # Query rows start at global row `first`; metadata and
            # candidates are indexed by global row, `selected` by query row.
            index_mode, chunk_rows, index_pages, score_width = params
            index_width = index_pages.shape[1]
            iq_data, iq_scale, iw = query
            index_rows = iq_data.shape[0]
            buf = (
                index_pages[first:]
                if first and first + index_rows <= index_pages.shape[0]
                else index_pages
            )
            for offset in range(0, index_rows, chunk_rows):
                end = min(offset + chunk_rows, index_rows)
                count = end - offset
                row, row_end = first + offset, first + end
                from spark_ds41.tilelang import (
                    metadata as tl_metadata,
                )

                page_table = None
                cacheable = (
                    index_rows <= chunk_rows
                    and first + index_rows <= index_pages.shape[0]
                    and reference is None
                )
                if cacheable:
                    key = (id(im), row, count, index_width, self._index_page)
                    shared = get_forward_context().__dict__.setdefault(
                        "_ds41_index_pages", {}
                    )
                    entry = shared.get(key)
                    if entry is not None and entry[0] is im:
                        page_table = entry[1]
                if page_table is None:
                    tl_metadata.pages(
                        im.req_id_per_token,
                        im_lengths,
                        im.block_table,
                        buf,
                        row,
                        count,
                        min(im.block_table.shape[1], index_width),
                        page=self._index_page,
                    )
                    page_table = buf[:count]
                    if cacheable and keep:
                        shared[key] = (im, page_table)
                candidate_args = {}
                if self.layer_id == self.candidate_source_layer:
                    candidate_args = dict(
                        candidate_output=self._candidates[row:row_end],
                        candidate_output_lengths=self._candidate_lens[row:row_end],
                    )
                elif self.layer_id > self.candidate_source_layer:
                    source = self._context[
                        _source(self.prefix, self.candidate_source_layer)
                    ]
                    candidate_args = dict(
                        candidate_indices=source._candidates[row:row_end],
                        candidate_lengths=source._candidate_lens[row:row_end],
                    )
                issue_pending_aux()
                self._index_chunk(
                    index_mode,
                    count,
                    q_mxfp4=iq_data[offset:end],
                    q_scales=iq_scale[offset:end],
                    query_weights=iw[offset:end],
                    page_table=page_table,
                    cache_lengths=im_lengths[row:row_end],
                    score_width=score_width,
                    output_indices=selected[offset:end],
                    **candidate_args,
                )

        if split is None:
            select(query, 0, self.topk_indices_buffer)
            issue_pending_aux()
            if pending_aux is not None:
                torch.cuda.current_stream(device).wait_stream(pending_aux)
                pending_aux = None
        else:
            real = split.real_rows
            local = slice(split.start, split.start + real)
            selected = torch.empty(
                (split.local_rows, 512), dtype=torch.int32, device=device
            )
            owns_candidates = self.layer_id == self.candidate_source_layer
            expected = repeat = expected_candidates = None
            if reference is not None:
                # Sentinels make unwritten rows visible to the comparison.
                self.topk_indices_buffer[:rows].fill_(-2)
                if owns_candidates:
                    self._candidates[:rows].fill_(-2)
                    self._candidate_lens[:rows].fill_(-2)
                select(reference, 0, self.topk_indices_buffer)
                expected = self.topk_indices_buffer[local].clone()
                if owns_candidates:
                    expected_candidates = (
                        self._candidates[local].clone(),
                        self._candidate_lens[local].clone(),
                    )
                # A second full-row run measures the top-k's own spread.
                repeat = torch.full(
                    (rows, 512), -2, dtype=torch.int32, device=device
                )
                select(reference, 0, repeat)
                repeat = repeat[local]
                selected.fill_(-2)
                if owns_candidates:
                    self._candidates[local].fill_(-2)
                    self._candidate_lens[local].fill_(-2)
            select(query, split.start, selected)
            issue_pending_aux()
            if reference is not None:
                self._check_index_split(
                    split, selected, expected, repeat, expected_candidates
                )
                self.topk_indices_buffer[:rows].copy_(split.gather(selected))
            elif hasattr(split, "gather_many_async") and getattr(
                split, "can_gather_async", lambda *_: False
            )(device):
                (gathered_selected,), wait_selected = split.gather_many_async(
                    selected
                )
            else:
                self.topk_indices_buffer[:rows].copy_(split.gather(selected))
        return gathered_selected, wait_selected, pending_aux

    def _project_q_tile(
        self,
        q_in: _QueryInputs,
        positions: torch.Tensor,
        lo: int,
        hi: int,
        total_rows: int,
    ) -> torch.Tensor:
        tile_rows = hi - lo
        full_range = lo == 0 and hi == total_rows
        qr_tile = q_in.qr if full_range else q_in.qr[lo:hi]
        q_cast_tile = (
            None
            if q_in.q_cast is None
            else (
                q_in.q_cast
                if full_range
                else kernels.slice_mxfp8(q_in.q_cast, lo, hi)
            )
        )
        with kernels.mxfp8_inputs(q_cast_tile):
            q_proj = self.wq_b(qr_tile)
        if any(lora.wq_b is not None for lora, _ in _active_loras_of(self)):
            self._apply_wq_b_lora_inplace(
                q_in,
                q_proj,
                lo=0 if full_range else lo,
                hi=None if full_range else hi,
                total_rows=total_rows,
            )
        q_tile = q_proj.view(tile_rows, self.n_local_heads, 512)
        del q_proj
        return self._rope(q_tile, positions[lo:hi], "q")

    def _attend_extend_tile(
        self,
        q_tile: torch.Tensor,
        o_tile,
        positions_tile: torch.Tensor,
        swa,
        main,
        owner,
        lo: int,
        hi: int,
        *,
        pad_mask=None,
    ) -> None:
        tile_rows = hi - lo
        metadata_specs = self._attention_workspace_specs["extend"]
        scratch_specs = self._attention_scratch_specs("extend", tile_rows)
        pad_kw = {"is_padding": pad_mask} if pad_mask is not None else {}
        offset_kw = {"offset": lo} if lo else {}
        if lo == 0 and tile_rows <= self._decode_capacity:
            shared_specs = tuple(
                ((tile_rows, *shape[1:]), dtype) for shape, dtype in metadata_specs
            )
            metadata_buffers = self._shared_decode_metadata(
                swa, main, tile_rows, shared_specs, q_tile.device, **pad_kw
            )
            arena = current_workspace_manager().get_simultaneous(*scratch_specs)
            scratch = list(arena)
        else:
            arena = current_workspace_manager().get_simultaneous(
                *metadata_specs, *scratch_specs
            )
            metadata_count = len(metadata_specs)
            self._write_decode_metadata(
                arena, swa, main, tile_rows, **offset_kw, **pad_kw
            )
            metadata_buffers = arena[:metadata_count]
            scratch = arena[metadata_count:]
        swa_indices, swa_lengths, top_lengths = metadata_buffers[:3]
        kwargs = {}
        if main is not None:
            kwargs = dict(
                indexed_indices=owner.topk_indices_buffer[lo:hi],
                indexed_lengths=top_lengths[:tile_rows],
                indexed_page_table=metadata_buffers[3][:tile_rows],
            )
        retain_cuda_graph_capture_resource(arena)
        self._attend(
            "extend",
            q_tile,
            o_tile,
            scratch=scratch,
            positions=positions_tile,
            swa_indices=swa_indices[:tile_rows],
            swa_lengths=swa_lengths[:tile_rows],
            **kwargs,
        )

    def _attend_tile_range(
        self,
        q_tile: torch.Tensor,
        o_tile,
        positions: torch.Tensor,
        swa,
        main,
        owner,
        lo: int,
        hi: int,
        decode_rows: int,
        *,
        pad_mask=None,
    ) -> None:
        if decode_rows > lo:
            dec_hi = min(hi, decode_rows)
            dec_end = dec_hi - lo
            decode_specs = self._attention_workspace_specs["decode"]
            pad_kw = {"is_padding": pad_mask} if pad_mask is not None else {}
            dec_meta = self._shared_decode_metadata(
                swa, main, decode_rows, decode_specs, q_tile.device, **pad_kw
            )
            dec_scratch = current_workspace_manager().get_simultaneous(
                *self._attention_scratch_specs("decode", dec_hi - lo)
            )
            swa_indices, swa_lengths, top_lengths = dec_meta[:3]
            kwargs = {}
            if main is not None:
                kwargs = dict(
                    indexed_indices=owner.topk_indices_buffer[lo:dec_hi],
                    indexed_lengths=top_lengths[lo:dec_hi],
                    indexed_page_table=dec_meta[3][lo:dec_hi],
                )
            self._attend(
                "decode",
                q_tile[:dec_end],
                self._slice_mqa_output(o_tile, 0, dec_end),
                scratch=list(dec_scratch),
                positions=positions[lo:dec_hi],
                swa_indices=swa_indices[lo:dec_hi],
                swa_lengths=swa_lengths[lo:dec_hi],
                **kwargs,
            )
            if dec_hi < hi:
                self._attend_extend_tile(
                    q_tile[dec_end:],
                    self._slice_mqa_output(o_tile, dec_end, hi - lo),
                    positions[dec_hi:hi],
                    swa,
                    main,
                    owner,
                    dec_hi,
                    hi,
                    pad_mask=pad_mask,
                )
            return
        self._attend_extend_tile(
            q_tile,
            o_tile,
            positions[lo:hi],
            swa,
            main,
            owner,
            lo,
            hi,
            pad_mask=pad_mask,
        )

    def _forward_tiled_extend_profile(
        self,
        tiled_inputs: list,
        positions: torch.Tensor,
        rows: int,
        *,
        sp_rows=None,
    ) -> torch.Tensor:
        device = tiled_inputs[0].qr.device
        prefetched = False

        def attend_tile(lo: int, hi: int):
            nonlocal prefetched
            (q_in,) = tiled_inputs
            q_tile = self._project_q_tile(q_in, positions, lo, hi, rows)
            if not prefetched:
                prefetched = True
                self._issue_wo_prefetch(rows, after="q-b")
            o_tile = self._alloc_attn_out(q_tile, zeros=True)
            del q_tile
            return o_tile

        return self._o_proj_tiled(
            attend_tile,
            rows,
            device,
            sp_rows=sp_rows,
            release_inputs=tiled_inputs.clear,
        )

    def _forward_tiled_extend(
        self,
        tiled_inputs: list,
        positions: torch.Tensor,
        rows: int,
        swa,
        metadata,
        *,
        index_query=None,
        finish_front=None,
        sp_rows=None,
    ) -> torch.Tensor:
        device = tiled_inputs[0].qr.device
        self._check_attention_rows("extend", rows)
        decode_rows = min(getattr(swa, "num_decode_tokens", 0), rows)
        if decode_rows:
            self._check_attention_rows("decode", decode_rows)
        pad_mask = self._decode_is_padding(swa, rows)
        gathered_selected = None
        wait_selected = None
        if self.indexer is not None:
            gathered_selected, wait_selected, _ = self._run_indexer(
                "extend",
                rows,
                decode_rows,
                device,
                metadata,
                index_query,
                pad_mask,
                None,
                lambda: None,
            )
        if finish_front is not None:
            finish_front()
            finish_front = None
        owner = (
            self._context[_source(self.prefix, self.index_source_layer_id)]
            if self.compress_ratio
            else self
        )
        if getattr(self, "_uses_sparse_kv_pool", False):
            if wait_selected is not None and self.is_kv_source:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                gathered_selected = None
                wait_selected = None
            main = self._resolve_sparse_pool_main_metadata(
                metadata, owner, rows=rows, row_lo=0
            )
        else:
            main = (
                self._query_metadata(metadata[self._owner().prefix])
                if self.compress_ratio
                else None
            )
        if main is not None and self.is_kv_source and _has_active_selective_recall():
            if wait_selected is not None:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                gathered_selected = None
                wait_selected = None
            self._maybe_recall_selective_kv(main, owner, rows, row_lo=0)
        prefetched = False

        def attend_tile(lo: int, hi: int):
            nonlocal prefetched, wait_selected, gathered_selected
            (q_in,) = tiled_inputs
            q_tile = self._project_q_tile(q_in, positions, lo, hi, rows)
            if not prefetched:
                prefetched = True
                self._issue_wo_prefetch(rows, after="q-b")
            if wait_selected is not None:
                wait_selected()
                self.topk_indices_buffer[:rows].copy_(gathered_selected)
                gathered_selected = None
                wait_selected = None
            o_tile = self._alloc_attn_out(q_tile)
            self._attend_tile_range(
                q_tile,
                o_tile,
                positions,
                swa,
                main,
                owner,
                lo,
                hi,
                decode_rows,
                pad_mask=pad_mask,
            )
            del q_tile
            return o_tile

        out = self._o_proj_tiled(
            attend_tile,
            rows,
            device,
            sp_rows=sp_rows,
            release_inputs=tiled_inputs.clear,
        )
        if wait_selected is not None:
            wait_selected()
            self.topk_indices_buffer[:rows].copy_(gathered_selected)
        return out

    def _o_proj_tiled(
        self,
        attend_tile,
        rows: int,
        device: torch.device,
        *,
        sp_rows=None,
        release_inputs=None,
    ) -> torch.Tensor:
        """Tile ``wq_b -> RoPE -> SparseMLA -> WO`` in bounded query tiles."""
        extend_tile = self._extend_tile_limit()
        wo = self._wo_projection_weights
        active_loras = _active_loras_of(self)
        has_local_wo_lora = any(lora.has_local_wo_lora for lora, _ in active_loras)
        has_wo_a_lora = any(lora.wo_a is not None for lora, _ in active_loras)
        if sp_rows is not None:
            if rows != sp_rows.num_tokens:
                raise ValueError(f"V4.1 SP WO expects {sp_rows.num_tokens} rows")
            then = lambda: l2_prefetch.issue(self._l2pf_ffn, rows)
            can_project_sp = getattr(wo, "can_project_sp", None)
            sp_lora_ok = not has_wo_a_lora and all(
                not lora.has_local_wo_lora or lora.has_sp_wo_b_lora
                for lora, _ in active_loras
            )
            if (
                can_project_sp is not None
                and can_project_sp(sp_rows)
                and sp_lora_ok
            ):
                sp_wo_b_loras = tuple(
                    (lora.wo_b_sp_shards, local_lr)
                    for lora, lora_rt in active_loras
                    if lora.has_sp_wo_b_lora
                    and (local_lr := lora_rt.local_rows(sp_rows)) is not None
                )
                if (
                    hasattr(wo, "a")
                    and hasattr(wo, "_project_sp_shard")
                    and getattr(wo, "sp_shards", None) is not None
                ):
                    return self._o_proj_tiled_sp(
                        attend_tile,
                        rows,
                        device,
                        sp_rows,
                        then=then,
                        release_inputs=release_inputs,
                        wo_b_sp_shards=(
                            sp_wo_b_loras[0][0] if len(sp_wo_b_loras) == 1 else None
                        ),
                        lora_rows=(
                            sp_wo_b_loras[0][1] if len(sp_wo_b_loras) == 1 else None
                        ),
                        sp_wo_b_loras=(
                            sp_wo_b_loras if len(sp_wo_b_loras) > 1 else None
                        ),
                    )
                # Custom/mock projection implementing project_sp without exposing
                # internal WO-A/WO-B shards: collect attention outputs per tile.
                out_full = None
                for lo, hi in self._extend_tile_ranges(rows, extend_tile):
                    o_tile = attend_tile(lo, hi)
                    if out_full is None:
                        stub = torch.empty(
                            (rows, self.n_local_heads, 512),
                            dtype=(
                                o_tile.dtype
                                if isinstance(o_tile, torch.Tensor)
                                else torch.bfloat16
                            ),
                            device="meta",
                        )
                        out_full = self._alloc_attn_out(stub, device=device)
                    if isinstance(out_full, torch.Tensor):
                        out_full[lo:hi].copy_(o_tile)
                    elif isinstance(out_full, tuple):
                        out_full[0][lo:hi].copy_(o_tile[0])
                        out_full[1][lo:hi].copy_(o_tile[1])
                    else:
                        out_full.values[lo:hi].copy_(o_tile.values)
                        out_full.scales[lo:hi].copy_(o_tile.scales)
                    del o_tile
                if release_inputs is not None:
                    release_inputs()
                if len(sp_wo_b_loras) == 1:
                    return wo.project_sp(
                        out_full,
                        sp_rows,
                        then=then,
                        wo_b_sp_shards=sp_wo_b_loras[0][0],
                        lora_rows=sp_wo_b_loras[0][1],
                    )
                if len(sp_wo_b_loras) > 1:
                    return wo.project_sp(
                        out_full,
                        sp_rows,
                        then=then,
                        sp_wo_b_loras=sp_wo_b_loras,
                    )
                return wo.project_sp(out_full, sp_rows, then=then)

            local_wo_loras = tuple(
                (lora, lora_rt.current_rows(rows))
                for lora, lora_rt in active_loras
                if lora.has_local_wo_lora
            )

            def project(start: int, stop: int, out: torch.Tensor) -> None:
                for sub_lo, sub_hi in self._extend_tile_ranges(
                    stop - start, extend_tile
                ):
                    o_tile = attend_tile(start + sub_lo, start + sub_hi)
                    if len(local_wo_loras) == 1:
                        lora_0, lr_0 = local_wo_loras[0]
                        wo.project_with_lora(
                            o_tile,
                            out[sub_lo:sub_hi],
                            lora_0,
                            lr_0[start + sub_lo : start + sub_hi],
                        )
                    elif len(local_wo_loras) > 1:
                        wo.project_with_loras(
                            o_tile,
                            out[sub_lo:sub_hi],
                            tuple(
                                (lora_i, lr_i[start + sub_lo : start + sub_hi])
                                for lora_i, lr_i in local_wo_loras
                            ),
                        )
                    else:
                        wo(o_tile, out[sub_lo:sub_hi])
                    del o_tile

            result = sp_rows.project_reduce_scatter(
                project,
                (self.hidden_size,),
                torch.bfloat16,
                device,
                slices=sp_prefill.wo_slices(rows),
                then=then,
            )
            if release_inputs is not None:
                release_inputs()
            return result

        local = torch.empty(
            (rows, self.hidden_size), dtype=torch.bfloat16, device=device
        )
        local_wo_loras = tuple(
            (lora, lora_rt.current_rows(rows))
            for lora, lora_rt in active_loras
            if lora.has_local_wo_lora
        )
        for lo, hi in self._extend_tile_ranges(rows, extend_tile):
            o_tile = attend_tile(lo, hi)
            if len(local_wo_loras) == 1:
                lora_0, lr_0 = local_wo_loras[0]
                wo.project_with_lora(o_tile, local[lo:hi], lora_0, lr_0[lo:hi])
            elif len(local_wo_loras) > 1:
                wo.project_with_loras(
                    o_tile,
                    local[lo:hi],
                    tuple((lora_i, lr_i[lo:hi]) for lora_i, lr_i in local_wo_loras),
                )
            else:
                wo(o_tile, local[lo:hi])
            del o_tile
        if release_inputs is not None:
            release_inputs()
        l2_prefetch.issue(self._l2pf_ffn, rows)
        if get_tensor_model_parallel_world_size() > 1:
            local = get_tp_group().all_reduce(local)
        return local

    def _o_proj_tiled_sp(
        self,
        attend_tile,
        rows: int,
        device: torch.device,
        sp_rows,
        *,
        then=None,
        release_inputs=None,
        wo_b_sp_shards=None,
        lora_rows: torch.Tensor | None = None,
        sp_wo_b_loras=None,
    ) -> torch.Tensor:
        """Tiled encoder SP projection: run ``wq_b -> RoPE -> SparseMLA -> WO-A``
        in bounded query tiles directly into the narrow MXFP8 ``(xq_send, sf_send)``
        buffers, then exchange and project WO-B shards identically to
        ``TileLangWOProjection.project_sp``."""
        from spark_ds41.tilelang import collectives, columns
        from spark_ds41.tilelang.gemm import scale_words
        from spark_ds41.tilelang.linear import _scratch

        wo = self._wo_projection_weights
        extend_tile = self._extend_tile_limit()
        world, rank = sp_rows.world_size, sp_rows.rank
        local, padded = sp_rows.local_rows, sp_rows.padded_rows
        real = sp_rows.real_rows
        cols_r = wo.a.columns
        sf_bytes_r = 4 * scale_words(cols_r)
        xq_send = torch.empty(
            (world, local, cols_r), dtype=torch.float8_e4m3fn, device=device
        )
        sf_send = torch.empty(
            (world, local, sf_bytes_r), dtype=torch.uint8, device=device
        )
        xq_flat = xq_send.view(padded, cols_r)
        sf_flat = sf_send.view(padded, sf_bytes_r)

        def _alloc_recv():
            if len(set(wo.sp_rank_groups)) == 1:
                return torch.empty_like(xq_send), torch.empty_like(sf_send)
            xq_recv = [
                xq_send[rank]
                if peer == rank
                else torch.empty(
                    (local, wo.sp_shards[peer].weight.shape[1]),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                for peer in range(world)
            ]
            sf_recv = [
                sf_send[rank]
                if peer == rank
                else torch.empty(
                    (local, 4 * scale_words(wo.sp_shards[peer].weight.shape[1])),
                    dtype=torch.uint8,
                    device=device,
                )
                for peer in range(world)
            ]
            return xq_recv, sf_recv

        def _run_span(span_lo: int, span_hi: int) -> None:
            if span_hi <= span_lo:
                return
            for sub_lo, sub_hi in self._extend_tile_ranges(
                span_hi - span_lo, extend_tile
            ):
                a, b = span_lo + sub_lo, span_lo + sub_hi
                o_tile = attend_tile(a, b)
                if cols_r:
                    partial_specs = wo.a.partial_specs(b - a)
                    partials = (
                        _scratch(partial_specs, current_preallocated_workspace())[0]
                        if partial_specs
                        else None
                    )
                    wo.a(
                        o_tile
                        if not isinstance(o_tile, torch.Tensor)
                        else o_tile.view(b - a, -1),
                        xq_flat[a:b],
                        sf_flat[a:b],
                        partials,
                    )
                del o_tile

        def _span_needs_partials(span_lo: int, span_hi: int) -> bool:
            if span_hi <= span_lo:
                return False
            return any(
                bool(wo.a.partial_specs(sub_hi - sub_lo))
                for sub_lo, sub_hi in self._extend_tile_ranges(
                    span_hi - span_lo, extend_tile
                )
            )

        wo_sp_overlap = (
            device.type == "cuda"
            and cols_r > 0
            and rows >= 512
            and all(
                not _span_needs_partials(0, min(r * local, rows))
                and not _span_needs_partials(min(r * local + local, rows), rows)
                and not _span_needs_partials(r * local, min(r * local + local, rows))
                for r in range(world)
            )
        )

        active_sp_wo_loras = (
            tuple(
                (shards, lr)
                for shards, lr in sp_wo_b_loras
                if shards is not None and lr is not None
            )
            if sp_wo_b_loras is not None
            else (
                ((wo_b_sp_shards, lora_rows),)
                if (wo_b_sp_shards is not None and lora_rows is not None)
                else ()
            )
        )

        def _proj_shard(peer_idx: int, xq_p, sf_p, out_p) -> None:
            if len(active_sp_wo_loras) == 1:
                shards_0, lr_0 = active_sp_wo_loras[0]
                wo._project_sp_shard(
                    peer_idx,
                    xq_p,
                    sf_p,
                    out_p,
                    real,
                    local,
                    wo_b_lora=shards_0[peer_idx],
                    lora_rows=lr_0,
                )
            elif len(active_sp_wo_loras) > 1:
                peer_loras = [
                    (shards_i[peer_idx], lr_i)
                    for shards_i, lr_i in active_sp_wo_loras
                    if shards_i[peer_idx] is not None
                ]
                wo._project_sp_shard(
                    peer_idx,
                    xq_p,
                    sf_p,
                    out_p,
                    real,
                    local,
                    wo_b_loras=peer_loras or None,
                )
            else:
                wo._project_sp_shard(peer_idx, xq_p, sf_p, out_p, real, local)

        if wo_sp_overlap:
            own_lo = rank * local
            own_hi = min(own_lo + local, rows)
            _run_span(0, min(own_lo, rows))
            _run_span(own_hi, rows)
            if rows < padded:
                columns.zero_(xq_flat[rows:])
                columns.zero_(sf_flat[rows:])
            xq_recv, sf_recv = _alloc_recv()
            main_stream = torch.cuda.current_stream(device)
            side = sp_prefill._side_stream(device)
            side.wait_stream(main_stream)
            joined = False
            try:
                ev_p1 = sp_rows.exchange_many_ring4_phased(
                    side, (xq_send, xq_recv), (sf_send, sf_recv)
                )
                if ev_p1 is not None:
                    _run_span(own_lo, own_hi)
                    if release_inputs is not None:
                        release_inputs()
                    parts = torch.empty(
                        (world, local, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
                    main_stream.wait_event(ev_p1)
                    nxt, prv, opp = (rank + 1) % 4, (rank + 3) % 4, (rank + 2) % 4
                    _proj_shard(nxt, xq_recv[nxt], sf_recv[nxt], parts[nxt])
                    _proj_shard(prv, xq_recv[prv], sf_recv[prv], parts[prv])
                    main_stream.wait_stream(side)
                    joined = True
                    _proj_shard(opp, xq_recv[opp], sf_recv[opp], parts[opp])
                else:
                    with torch.cuda.stream(side):
                        sp_rows.exchange_many_into(
                            (xq_send, xq_recv), (sf_send, sf_recv)
                        )
                    _run_span(own_lo, own_hi)
                    if release_inputs is not None:
                        release_inputs()
                    parts = torch.empty(
                        (world, local, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
                    main_stream.wait_stream(side)
                    joined = True
                    for peer in range(world):
                        if peer != rank:
                            _proj_shard(
                                peer, xq_recv[peer], sf_recv[peer], parts[peer]
                            )
            finally:
                if not joined:
                    main_stream.wait_stream(side)
        else:
            _run_span(0, rows)
            if cols_r and rows < padded:
                columns.zero_(xq_flat[rows:])
                columns.zero_(sf_flat[rows:])
            if release_inputs is not None:
                release_inputs()
            xq_recv, sf_recv = _alloc_recv()
            parts = torch.empty(
                (world, local, self.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            if device.type == "cuda":
                main_stream = torch.cuda.current_stream(device)
                side = sp_prefill._side_stream(device)
                side.wait_stream(main_stream)
                with torch.cuda.stream(side):
                    sp_rows.exchange_many_into(
                        (xq_send, xq_recv), (sf_send, sf_recv)
                    )
                _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
                main_stream.wait_stream(side)
            else:
                sp_rows.exchange_many_into((xq_send, xq_recv), (sf_send, sf_recv))
                _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
            for peer in range(world):
                if peer != rank:
                    _proj_shard(peer, xq_recv[peer], sf_recv[peer], parts[peer])

        if then is not None:
            then()
        if sp_rows.unreduced:
            return parts
        return collectives.rank_order_sum(list(parts.unbind(0)))

    def _decode_is_padding(self, swa, rows: int) -> torch.Tensor | None:
        if (
            getattr(self, "is_draft", False)
            or getattr(self, "is_ced_decoder", False)
            or getattr(swa, "routing_mask", None) is not None
            or not envs.VLLM_MOE_SKIP_PADDING
            or not is_forward_context_available()
        ):
            return None
        context = get_forward_context()
        is_padding = getattr(context, "is_padding", None)
        if is_padding is None:
            return None
        if getattr(context, "num_tokens", None) not in (None, rows):
            return None
        if is_padding.shape[0] < rows:
            return None
        return is_padding

    @staticmethod
    def _masked_cache_lengths(
        cache_lengths: torch.Tensor, is_padding: torch.Tensor, rows: int
    ) -> torch.Tensor:
        context = get_forward_context()
        cache = context.__dict__.setdefault("_ds41_masked_lengths", {})
        key = (id(cache_lengths), id(is_padding), rows)
        entry = cache.get(key)
        if entry is not None and entry[0] is cache_lengths and entry[1] is is_padding:
            return entry[2]
        from spark_ds41.tilelang import metadata as tl_metadata

        masked = tl_metadata.mask_lengths(cache_lengths, is_padding, rows)
        cache[key] = (cache_lengths, is_padding, masked)
        return masked

    def _shared_decode_metadata(
        self, swa, main, rows, specs, device, *, offset=0, is_padding=None
    ):
        replay = self._replay_start(swa)
        is_draft = getattr(self, "is_draft", False)
        is_ced_decoder = getattr(self, "is_ced_decoder", False)
        key = (
            id(swa),
            id(main),
            id(replay),
            is_draft,
            is_ced_decoder,
            offset,
            rows,
            specs,
            id(is_padding) if is_padding is not None else None,
        )
        context = get_forward_context()
        shared = context.__dict__.setdefault("_ds41_decode_metadata", {})
        entry = shared.get(key)
        if (
            entry is None
            or entry[0] is not swa
            or entry[1] is not main
            or entry[2] is not replay
            or entry[3] is not is_padding
        ):
            metadata_buffers = tuple(
                torch.empty(shape, dtype=dtype, device=device)
                for shape, dtype in specs
            )
            offset_kw = {"offset": offset} if offset else {}
            if is_padding is None:
                self._write_decode_metadata(
                    metadata_buffers, swa, main, rows, **offset_kw
                )
            else:
                self._write_decode_metadata(
                    metadata_buffers,
                    swa,
                    main,
                    rows,
                    is_padding=is_padding,
                    **offset_kw,
                )
            entry = shared[key] = (swa, main, replay, is_padding, metadata_buffers)
        return entry[4]

    def _shared_extend_metadata(
        self, swa, main, rows, specs, device, *, offset=0, is_padding=None
    ):
        """Share eager extend metadata across contiguous layers of the same
        cache group, reusing one allocation in place when the cache group changes."""
        replay = self._replay_start(swa)
        is_draft = getattr(self, "is_draft", False)
        is_ced_decoder = getattr(self, "is_ced_decoder", False)
        key = (
            id(swa),
            id(main),
            id(replay),
            is_draft,
            is_ced_decoder,
            self.swa_cache_layer.block_size,
            self.window_size,
            self._main_page if main is not None else 0,
            offset,
            rows,
            specs,
            device,
            id(is_padding) if is_padding is not None else None,
        )
        context = get_forward_context()
        entry = context.__dict__.get("_ds41_extend_metadata")
        if (
            entry is None
            or entry[0] != key
            or entry[1] is not swa
            or entry[2] is not main
            or entry[3] is not replay
            or entry[4] is not is_padding
        ):
            if entry is not None and entry[5] == (specs, device):
                metadata_buffers = entry[6]
            else:
                metadata_buffers = tuple(
                    torch.empty(shape, dtype=dtype, device=device)
                    for shape, dtype in specs
                )
            offset_kw = {"offset": offset} if offset else {}
            if is_padding is None:
                self._write_decode_metadata(
                    metadata_buffers, swa, main, rows, **offset_kw
                )
            else:
                self._write_decode_metadata(
                    metadata_buffers,
                    swa,
                    main,
                    rows,
                    is_padding=is_padding,
                    **offset_kw,
                )
            entry = context.__dict__["_ds41_extend_metadata"] = (
                key,
                swa,
                main,
                replay,
                is_padding,
                (specs, device),
                metadata_buffers,
            )
        return entry[6]

    def _attend_split(
        self, q, output, positions, swa, main, owner, rows, decode_rows, *, is_padding=None
    ):
        """A mixed step's attention: its decode requests' rows on the decode plan,
        the rest on the extend plan. Mixed steps run eagerly, so decode-sized
        steps share per-row metadata across contiguous layers of the same cache
        group while larger steps tile extend metadata through Lane 0."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("V4.1 mixed-step attention is never captured")
        if rows > self._decode_capacity:
            decode_specs = self._attention_workspace_specs["decode"]
            pad_kw = {"is_padding": is_padding} if is_padding is not None else {}
            dec_meta = self._shared_decode_metadata(
                swa, main, decode_rows, decode_specs, q.device, **pad_kw
            )
            dec_scratch = current_workspace_manager().get_simultaneous(
                *self._attention_scratch_specs("decode", decode_rows)
            )
            swa_indices, swa_lengths, top_lengths = dec_meta[:3]
            kwargs = {}
            if main is not None:
                kwargs = dict(
                    indexed_indices=owner.topk_indices_buffer[:decode_rows],
                    indexed_lengths=top_lengths[:decode_rows],
                    indexed_page_table=dec_meta[3][:decode_rows],
                )
            self._attend(
                "decode",
                q[:decode_rows],
                self._slice_mqa_output(output, 0, decode_rows),
                scratch=list(dec_scratch),
                positions=positions[:decode_rows],
                swa_indices=swa_indices[:decode_rows],
                swa_lengths=swa_lengths[:decode_rows],
                **kwargs,
            )
            extend_rows = rows - decode_rows
            if extend_rows > 0:
                extend_tile = self._extend_tile_limit()
                for sub_lo, sub_hi in self._extend_tile_ranges(
                    extend_rows, extend_tile
                ):
                    lo, hi = decode_rows + sub_lo, decode_rows + sub_hi
                    self._attend_extend_tile(
                        q[lo:hi],
                        self._slice_mqa_output(output, lo, hi),
                        positions[lo:hi],
                        swa,
                        main,
                        owner,
                        lo,
                        hi,
                        pad_mask=is_padding,
                    )
            return
        extend_specs = tuple(
            ((rows, *shape[1:]), dtype)
            for shape, dtype in self._attention_workspace_specs["extend"]
        )
        replay = self._replay_start(swa)
        key = (
            id(swa),
            id(main),
            id(replay),
            getattr(self, "is_draft", False),
            getattr(self, "is_ced_decoder", False),
            rows,
            extend_specs,
        )
        context = get_forward_context()
        entry = context.__dict__.get("_ds41_split_metadata")
        if (
            entry is None
            or entry[0] != key
            or entry[1] is not swa
            or entry[2] is not main
            or entry[3] is not replay
        ):
            if entry is not None and entry[4] == extend_specs:
                metadata = entry[5]
            else:
                metadata = tuple(
                    torch.empty(shape, dtype=dtype, device=q.device)
                    for shape, dtype in extend_specs
                )
            self._write_decode_metadata(metadata, swa, main, rows, is_padding=is_padding)
            entry = context.__dict__["_ds41_split_metadata"] = (
                key,
                swa,
                main,
                replay,
                extend_specs,
                metadata,
            )
        metadata = entry[5]
        swa_indices, swa_lengths, top_lengths = metadata[:3]
        for mode, lo, hi in (("decode", 0, decode_rows), ("extend", decode_rows, rows)):
            if hi == lo:
                continue
            scratch = current_workspace_manager().get_simultaneous(
                *self._attention_scratch_specs(mode, hi - lo)
            )
            kwargs = {}
            if main is not None:
                kwargs = dict(
                    indexed_indices=owner.topk_indices_buffer[lo:hi],
                    indexed_lengths=top_lengths[lo:hi],
                    indexed_page_table=metadata[3][lo:hi],
                )
            self._attend(
                mode,
                q[lo:hi],
                self._slice_mqa_output(output, lo, hi),
                scratch=list(scratch),
                positions=positions[lo:hi],
                swa_indices=swa_indices[lo:hi],
                swa_lengths=swa_lengths[lo:hi],
                **kwargs,
            )

    def bind_draft_replay_start(self, replay_start: torch.Tensor) -> None:
        """A drafter layer's window bound: CED's per-request replay start (the
        model state's persistent buffer, rewritten every step before the drafter
        runs). Before it, the request's draft window was never written: the
        decoder kept no rows there, or they precede a prefix hit."""
        assert self._draft_replays
        self._draft_replay_start = replay_start

    def _replay_start(self, swa):
        if getattr(self, "is_ced_decoder", False):
            return swa.swa_replay_start
        if getattr(self, "_draft_replays", False):
            return self._draft_replay_start
        return None

    def _resolve_sparse_pool_main_metadata(
        self, metadata, owner, *, rows: int, row_lo: int = 0
    ):
        if not self.compress_ratio:
            return None
        from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool

        pool = GlobalSparseKVPool.get_active_pool()
        if pool is None:
            raise RuntimeError(
                "GlobalSparseKVPool must be initialized when sparse_kv_pool is enabled"
            )
        kv_owner = self._owner()
        cache = get_forward_context().__dict__.setdefault(
            "_ds41_sparse_read_meta", {}
        )
        if not self.is_kv_source:
            cached = cache.get(kv_owner.prefix)
            if cached is not None:
                return cached
        q_idx_meta = self._query_metadata(metadata[kv_owner.indexer.k_cache.prefix])
        if kv_owner.layer_id == self.candidate_source_layer and hasattr(
            kv_owner, "_candidates"
        ):
            remapped = pool.prepare_l20_superset(
                q_idx_meta, kv_owner._candidates, rows, row_lo=row_lo
            )
        else:
            remapped = pool.prepare_encoder_superset(
                kv_owner.layer_id,
                q_idx_meta,
                owner.topk_indices_buffer,
                rows,
                row_lo=row_lo,
            )
        cache[kv_owner.prefix] = remapped
        return remapped

    def _maybe_recall_selective_kv(
        self, main, owner, rows: int, *, row_lo: int = 0
    ) -> None:
        if main is None or rows <= 0 or not self.is_kv_source:
            return
        from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

        worker = SparkNVMeOffloadingWorker.get_active_worker()
        if worker is None or not worker.has_pending_selective_recall:
            return
        row_hi = row_lo + rows
        if self.layer_id == self.candidate_source_layer and hasattr(
            self, "_candidates"
        ):
            worker.recall_for_selected_indices(
                main.block_table,
                main.req_id_per_token,
                self._candidates,
                32,
                row_lo=row_lo,
                row_hi=row_hi,
            )
        else:
            worker.recall_for_selected_indices(
                main.block_table,
                main.req_id_per_token,
                owner.topk_indices_buffer,
                self._main_page,
                row_lo=row_lo,
                row_hi=row_hi,
            )

    def _write_decode_metadata(
        self, buffers, swa, main, rows, *, offset: int = 0, is_padding=None
    ):
        from spark_ds41.tilelang import metadata as tl_metadata

        swa_indices, swa_lengths, top_lengths = buffers[:3]
        visible = main.cache_lengths if main is not None else swa.cache_lengths
        window = dict(
            page=self.swa_cache_layer.block_size,
            window=self.window_size,
            draft=getattr(self, "is_draft", False),
            replay_start=self._replay_start(swa),
        )
        common = (
            swa.positions,
            swa.req_id_per_token,
            swa.block_table,
            swa_indices,
            swa_lengths,
            top_lengths,
            visible,
            swa.query_start_loc,
            swa.request_positions,
        )
        if main is None:
            tl_metadata.chunk(*common, offset, rows, is_padding=is_padding, **window)
        else:
            # The window metadata and the main page table in one launch.
            tl_metadata.decode_metadata(
                *common,
                main.req_id_per_token,
                main.block_table,
                buffers[3],
                offset,
                rows,
                main.block_table.shape[1],
                main_page=self._main_page,
                is_padding=is_padding,
                **window,
            )

    def _trim_padded_groups(self) -> None:
        """Drop trailing TP-padded output groups whose loaded weights are all zero."""
        hf = getattr(getattr(self.config, "model_config", None), "hf_config", None)
        orig_groups = getattr(hf, "original_o_groups", self.n_groups)
        if orig_groups >= self.n_groups:
            return
        tp_size = get_tensor_model_parallel_world_size()
        shard_rank = getattr(
            self, "_attn_shard_rank", get_tensor_model_parallel_rank()
        )
        padded_groups = self.n_groups // tp_size
        real_groups = max(
            0, min(orig_groups - shard_rank * padded_groups, padded_groups)
        )
        groups = self.n_local_groups
        if groups > 0:
            self._heads_per_group = self.n_local_heads // groups
            self._padded_local_groups = groups
        if not 0 <= real_groups < groups:
            return
        heads_per_group = self._heads_per_group
        real_heads = real_groups * heads_per_group
        q_rows = real_heads * self.head_dim
        wo_rows = real_groups * self.o_lora_rank
        from spark_ds41.tilelang.gemm import (
            TILE_CONTIGUOUS_FP8,
            TILE_WEIGHT_K,
            TILE_WEIGHT_N,
            pack_scale_words,
            unpack_weight_tiles,
        )
        from spark_ds41.tilelang.linear import _block32_scale_words

        k_q = int(self.wq_b.weight.shape[1])
        self.wq_b.weight_scale_inv = nn.Parameter(
            self.wq_b.weight_scale_inv[: q_rows // 32].contiguous(),
            requires_grad=False,
        )
        self.wq_b.output_size_per_partition = q_rows
        if (
            getattr(self.wq_b, "tilelang_weight_packed", False)
            and q_rows % TILE_WEIGHT_N == 0
            and (q_rows, k_q) in TILE_CONTIGUOUS_FP8
        ):
            packed_q = self.wq_b.tilelang_weight[
                : q_rows * (k_q // TILE_WEIGHT_K)
            ].contiguous()
            self.wq_b.weight = nn.Parameter(
                packed_q.view(q_rows, k_q), requires_grad=False
            )
            self.wq_b.tilelang_weight = packed_q
            if hasattr(self.wq_b, "tilelang_weight_sf"):
                self.wq_b.tilelang_weight_sf = pack_scale_words(
                    self.wq_b.weight_scale_inv
                )
        else:
            if getattr(self.wq_b, "tilelang_weight_packed", False):
                w_q = unpack_weight_tiles(
                    self.wq_b.tilelang_weight, *self.wq_b.weight.shape
                )
                self.wq_b.tilelang_weight_packed = False
            else:
                w_q = self.wq_b.weight
            self.wq_b.weight = nn.Parameter(
                w_q[:q_rows].contiguous(), requires_grad=False
            )
            if hasattr(self.wq_b, "tilelang_weight_sf"):
                _block32_scale_words(self.wq_b)

        self.attn_sink = nn.Parameter(
            self.attn_sink[:real_heads].contiguous(), requires_grad=False
        )
        self.wo_a.weight = nn.Parameter(
            self.wo_a.weight[:wo_rows].contiguous(), requires_grad=False
        )
        self.wo_a.weight_scale_inv = nn.Parameter(
            self.wo_a.weight_scale_inv[: wo_rows // 32].contiguous(),
            requires_grad=False,
        )
        self.wo_a.bmm_batch_size = real_groups
        self.wo_a.output_size_per_partition = wo_rows

        self.wo_b.weight = nn.Parameter(
            self.wo_b.weight[:, :wo_rows].contiguous(), requires_grad=False
        )
        self.wo_b.weight_scale_inv = nn.Parameter(
            self.wo_b.weight_scale_inv[:, : wo_rows // 32].contiguous(),
            requires_grad=False,
        )
        self.wo_b.input_size_per_partition = wo_rows

        self.n_local_groups = real_groups
        self.n_local_heads = real_heads
        if self.wq_b.weight.is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _sp_wo_rank_groups(self) -> tuple[int, ...]:
        """Trimmed WO group counts per TP rank on SP-capable attention layers."""
        tp_size = get_tensor_model_parallel_world_size()
        if (
            tp_size <= 1
            or getattr(self, "is_draft", False)
            or getattr(self, "is_ced_decoder", False)
        ):
            return ()
        if tp_size == 2:
            from spark_ds41.cluster_features import get_expert_offload_config

            if get_expert_offload_config().enabled:
                return ()
        n_groups = getattr(
            self,
            "n_groups",
            getattr(self, "_padded_local_groups", self.n_local_groups) * tp_size,
        )
        hf = getattr(getattr(self.config, "model_config", None), "hf_config", None)
        orig_groups = getattr(hf, "original_o_groups", n_groups)
        padded_groups = n_groups // tp_size
        if orig_groups >= n_groups:
            return (self.n_local_groups,) * tp_size
        if hasattr(self, "_attn_shard_rank"):
            from spark_ds41.model.placement import attention_layer_permutation

            perm = attention_layer_permutation(
                hf, getattr(self, "layer_id", -1), tp_size
            )
        else:
            perm = tuple(range(tp_size))
        return tuple(
            max(0, min(orig_groups - perm[r] * padded_groups, padded_groups))
            for r in range(tp_size)
        )

    def _sp_lora_layout(self):
        """Canonical immutable SP geometry descriptor consumed by LoRA binding."""
        from spark_ds41.model.lora import SPLoRALayout

        tp_size = get_tensor_model_parallel_world_size()
        wo_proj = getattr(self, "_wo_projection_weights", None)
        if wo_proj is not None and getattr(wo_proj, "sp_rank_groups", ()):
            rank_groups = tuple(int(g) for g in wo_proj.sp_rank_groups)
            full_heads = bool(getattr(wo_proj, "sp_full_heads", False))
        else:
            rank_groups = self._sp_wo_rank_groups()
            full_heads = self._sp_full_heads_count() > 0
        n_groups = int(
            getattr(
                self,
                "n_groups",
                getattr(self, "_padded_local_groups", self.n_local_groups)
                * max(1, tp_size),
            )
        )
        hf = getattr(getattr(self.config, "model_config", None), "hf_config", None)
        orig_groups = int(getattr(hf, "original_o_groups", n_groups))
        total_heads = int(
            getattr(self, "n_heads", getattr(hf, "num_attention_heads", 0))
        )
        padded_groups = int(
            getattr(
                self,
                "_padded_local_groups",
                n_groups // tp_size if tp_size > 0 else self.n_local_groups,
            )
        )
        perm: tuple[int, ...] = ()
        if rank_groups:
            if hasattr(self, "_attn_shard_rank") and hf is not None:
                from spark_ds41.model.placement import attention_layer_permutation

                perm = tuple(
                    int(p)
                    for p in attention_layer_permutation(
                        hf, int(getattr(self, "layer_id", -1)), tp_size
                    )
                )
            else:
                perm = tuple(range(len(rank_groups)))
        return SPLoRALayout(
            rank_groups=rank_groups,
            full_heads=full_heads,
            attn_perm=perm,
            padded_groups=padded_groups,
            total_heads=total_heads,
            total_groups=orig_groups,
        )

    def setup_wo_projection(self):
        self._trim_padded_groups()
        groups = self.n_local_groups
        heads_per_group = getattr(
            self,
            "_heads_per_group",
            self.n_local_heads // groups if groups else 8,
        )
        group_width = heads_per_group * self.head_dim
        rank = self.o_lora_rank
        hidden = self.hidden_size
        expected = (
            ("WO-A weight", self.wo_a.weight, (groups * rank, group_width)),
            (
                "WO-A scale",
                self.wo_a.weight_scale_inv,
                (groups * (rank // 32), group_width // 32),
            ),
            ("WO-B weight", self.wo_b.weight, (hidden, groups * rank)),
            (
                "WO-B scale",
                self.wo_b.weight_scale_inv,
                (hidden // 32, groups * rank // 32),
            ),
        )
        for name, tensor, shape in expected:
            if tuple(tensor.shape) != shape:
                raise RuntimeError(
                    f"V4.1 {name} shape mismatch: expected {shape}, "
                    f"got {tuple(tensor.shape)}"
                )
        from spark_ds41.tilelang.wo import TileLangWOProjection

        # The checkpoint tensors in place, no packing.
        self.wo_a.o_lora_rank = rank
        wo_kwargs = (
            {"use_mxfp8": False, "enable_bf16_wo_a": True}
            if getattr(self, "_lora_needs_bf16_wo_a", False)
            else {}
        )
        self._wo_projection_weights = TileLangWOProjection(
            self.wo_a, self.wo_b, groups=groups, **wo_kwargs
        )
        enable_sp = getattr(self._wo_projection_weights, "enable_sp", None)
        if enable_sp is not None:
            enable_sp(
                self._sp_wo_rank_groups(),
                full_heads=self._sp_full_heads_count() > 0,
            )

    def _alloc_attn_out(
        self, q: torch.Tensor, *, zeros: bool = False, device=None
    ):
        dev = q.device if device is None else device
        if (
            getattr(self, "_mqa_emits_mxfp8", False)
            and not getattr(self, "_lora_needs_bf16_wo_a", False)
            and q.shape[1] > 0
        ):
            rows, heads, d = q.shape
            if zeros:
                v = torch.zeros((rows, heads, d), dtype=torch.float8_e4m3fn, device=dev)
                s = torch.full((rows, heads, d // 32), 127, dtype=torch.uint8, device=dev)
            else:
                v = torch.empty((rows, heads, d), dtype=torch.float8_e4m3fn, device=dev)
                s = torch.empty((rows, heads, d // 32), dtype=torch.uint8, device=dev)
            return (v, s)
        wo = getattr(self, "_wo_projection_weights", None)
        if getattr(wo, "accepts_mxfp8", False) and q.shape[1] > 0:
            rows, heads, d = q.shape
            if zeros:
                v = torch.zeros((rows, heads, d), dtype=torch.float8_e4m3fn, device=dev)
                s = torch.full((rows, heads, d // 32), 127, dtype=torch.uint8, device=dev)
            else:
                v = torch.empty((rows, heads, d), dtype=torch.float8_e4m3fn, device=dev)
                s = torch.empty((rows, heads, d // 32), dtype=torch.uint8, device=dev)
            return _Mxfp8AttnOut(v, s)
        return (
            torch.zeros(q.shape, dtype=q.dtype, device=dev)
            if zeros
            else torch.empty(q.shape, dtype=q.dtype, device=dev)
        )

    def _o_proj(self, o, sp_rows=None):
        """The TileLang WO projection of WO-A's input ``o``, which the attention
        kernels store already rotated back and through ``act_quant``.

        A sequence-parallel step on an encoder layer exchanges WO-A's native MXFP8
        ``o_lora`` output and projects each rank's WO-B shard on local rows into
        rank-order parts; layers without bound SP shards fall back to
        ``project_reduce_scatter``."""
        o_first = o[0] if isinstance(o, tuple) else o
        rows, hidden = o_first.shape[0], self.hidden_size
        active_loras = _active_loras_of(self)
        has_local_wo_lora = any(lora.has_local_wo_lora for lora, _ in active_loras)
        has_wo_a_lora = any(lora.wo_a is not None for lora, _ in active_loras)
        if sp_rows is not None:
            if rows != sp_rows.num_tokens:
                raise ValueError(f"V4.1 SP WO expects {sp_rows.num_tokens} rows")
            then = lambda: l2_prefetch.issue(self._l2pf_ffn, rows)
            can_project_sp = getattr(
                self._wo_projection_weights, "can_project_sp", None
            )
            sp_lora_ok = not has_wo_a_lora and all(
                not lora.has_local_wo_lora or lora.has_sp_wo_b_lora
                for lora, _ in active_loras
            )
            if (
                can_project_sp is not None
                and can_project_sp(sp_rows)
                and sp_lora_ok
            ):
                sp_wo_b_loras = tuple(
                    (lora.wo_b_sp_shards, local_lr)
                    for lora, lora_rt in active_loras
                    if lora.has_sp_wo_b_lora
                    and (local_lr := lora_rt.local_rows(sp_rows)) is not None
                )
                if len(sp_wo_b_loras) == 1:
                    return self._wo_projection_weights.project_sp(
                        o,
                        sp_rows,
                        then=then,
                        wo_b_sp_shards=sp_wo_b_loras[0][0],
                        lora_rows=sp_wo_b_loras[0][1],
                    )
                if len(sp_wo_b_loras) > 1:
                    return self._wo_projection_weights.project_sp(
                        o,
                        sp_rows,
                        then=then,
                        sp_wo_b_loras=sp_wo_b_loras,
                    )
                return self._wo_projection_weights.project_sp(
                    o, sp_rows, then=then
                )

            local_wo_loras = tuple(
                (lora, lora_rt.current_rows(rows))
                for lora, lora_rt in active_loras
                if lora.has_local_wo_lora
            )

            def project(start, stop, out):
                o_slice = self._slice_mqa_output(o, start, stop)
                if len(local_wo_loras) == 1:
                    lora_0, lr_0 = local_wo_loras[0]
                    self._wo_projection_weights.project_with_lora(
                        o_slice, out, lora_0, lr_0[start:stop]
                    )
                elif len(local_wo_loras) > 1:
                    self._wo_projection_weights.project_with_loras(
                        o_slice,
                        out,
                        tuple(
                            (lora_i, lr_i[start:stop])
                            for lora_i, lr_i in local_wo_loras
                        ),
                    )
                else:
                    self._wo_projection_weights(o_slice, out)

            return sp_rows.project_reduce_scatter(
                project,
                (hidden,),
                torch.bfloat16,
                o_first.device,
                slices=sp_prefill.wo_slices(rows),
                then=then,
            )
        if (
            not has_local_wo_lora
            and rows > 0
            and get_tensor_model_parallel_world_size() > 1
            and self._wo_projection_weights.a.columns > 0
        ):
            from spark_ds41.tilelang import roce_direct

            if (
                roce_direct.is_direct_roce_allowed()
                and rows <= roce_direct.DIRECT_ROCE_MAX_ROWS
                and rows <= self._wo_projection_weights.b.tilelang_decode_rows
            ):
                comm, handle = roce_direct.prepare_direct_roce(rows * hidden * 2)
                if handle is not None:
                    self._wo_projection_weights(o, None, direct_roce=handle)
                    l2_prefetch.issue(self._l2pf_ffn, rows)
                    return roce_direct.DirectRocePending(
                        handle=handle,
                        rows=rows,
                        hidden=hidden,
                        device=o_first.device,
                        dtype=torch.bfloat16,
                        comm=comm,
                        shape=(rows, hidden),
                    )
        local = torch.empty((rows, hidden), dtype=torch.bfloat16, device=o_first.device)
        local_wo_loras = tuple(
            (lora, lora_rt.current_rows(rows))
            for lora, lora_rt in active_loras
            if lora.has_local_wo_lora
        )
        if len(local_wo_loras) == 1:
            self._wo_projection_weights.project_with_lora(
                o, local, local_wo_loras[0][0], local_wo_loras[0][1]
            )
        elif len(local_wo_loras) > 1:
            self._wo_projection_weights.project_with_loras(o, local, local_wo_loras)
        else:
            self._wo_projection_weights(o, local)
        l2_prefetch.issue(self._l2pf_ffn, rows)
        if get_tensor_model_parallel_world_size() > 1:
            local = get_tp_group().all_reduce(local)
        return local
