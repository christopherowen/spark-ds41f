# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 DeepSeek V4.1 with native vision and streaming checkpoint loading."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.interfaces import _require_is_multimodal
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
)
from vllm.models.deepseek_v41.nvidia.vl_model import (
    DeepseekV4VLImagePixelInputs,
)
from vllm.models.deepseek_v41.nvidia.vl_model import (
    DeepseekV41ForCausalLM as UpstreamDeepseekV41ForCausalLM,
)
from vllm.models.deepseek_v41.nvidia.vl_model import (
    _make_deepseek_v4_vl_weights_mapper as _make_deepseek_v4_vl_weights_mapper,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.torch_utils import async_tensor_h2d

def __getattr__(name: str):
    if name in ("DeepseekV41LLMForCausalLM", "_linear_scale_param_name"):
        from . import model as _model

        return getattr(_model, name)
    if name == "ced_kernels":
        from spark_ds41.tilelang import ced as _ced

        return _ced
    if name == "prepare":
        from spark_ds41.tilelang import prepare as _prepare

        return _prepare
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _vision_tower():
    """The TileLang ViT, aligner, packed batch encoder and data-parallel image
    runner, over the checkpoint's parameter tree."""
    from .tilelang_vision import (
        DeepseekV4Aligner,
        DeepseekV4ViT,
        encode_images,
        run_dp_sharded_vision_tower,
    )

    return (
        DeepseekV4ViT,
        DeepseekV4Aligner,
        run_dp_sharded_vision_tower,
        encode_images,
    )


@MULTIMODAL_REGISTRY.register_processor(
    DeepseekV4VLMultiModalProcessor,
    info=DeepseekV4VLProcessingInfo,
    dummy_inputs=DeepseekV4VLDummyInputsBuilder,
)
class DeepseekV41ForCausalLM(UpstreamDeepseekV41ForCausalLM):
    """Multimodal entry point for DeepSeek-V4.1 checkpoints with a vision tower.

    ``SupportsEagle3`` (aux hidden-state plumbing for MTP/DSpark drafters)
    delegates through ``language_model`` via the protocol defaults.
    """

    supports_encoder_tp_data = True

    # The MoE router applies bias_vl to raw image-span token IDs.
    requires_raw_input_tokens = True

    # configure_quant_config reads the class's mapper before any layer is built,
    # to rename the modules a quantization config lists (its ignored layers) into
    # this wrapper's namespace.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "layers.": "language_model.model.layers.",
            "embed.": "language_model.model.embed.",
            "norm.": "language_model.model.norm.",
            "hc_head": "language_model.model.hc_head",
            "mtp.": "language_model.model.mtp.",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
        },
    )

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        # The embeddings' dtype: the image spans' rows and delimiters take it.
        self.embed_dtype = model_config.dtype
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        # The tower is always built; _mark_tower_model stubs it out
        # (StageMissingLayer, weights skipped) when the image limit is 0.
        (
            vit,
            aligner,
            self._run_dp_sharded_vision_tower,
            self._encode_images,
        ) = _vision_tower()
        with self._mark_tower_model(vllm_config, {"image"}):
            self.use_data_parallel = (
                self.multimodal_config.mm_encoder_tp_mode == "data"
                or is_vit_use_data_parallel()
            )
            self.vision = vit(config, use_data_parallel=self.use_data_parallel)
            self.aligner = aligner(config, use_data_parallel=self.use_data_parallel)
            from spark_ds41.cluster_features import get_expert_offload_config

            if get_expert_offload_config(vllm_config).enabled:
                for _vis_mod in (self.vision, self.aligner):
                    for _vis_param in _vis_mod.parameters():
                        _vis_param._direct_offload_arena = True
            self.image_start = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_end = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_newline = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )

        from .model import DeepseekV41LLMForCausalLM, _linear_scale_param_name

        with self._mark_language_model(vllm_config):
            self.language_model = DeepseekV41LLMForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        # The outer mapper (see load_weights) fully resolves HF names into
        # this wrapper's namespace before AutoWeightsLoader strips the
        # "language_model." prefix and delegates to the child's load_weights,
        # so the child's own mapper must be a no-op. Its suffix rules are not
        # idempotent (e.g. "lm_head.weight".endswith("head.weight") would
        # re-fire "head.weight" -> "lm_head.weight").
        self.language_model.hf_to_vllm_mapper = WeightsMapper()

        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )

    def _process_image_input(
        self,
        image_input: DeepseekV4VLImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
        patches = image_input.patches
        patches_is_cuda = patches.is_cuda
        patches_device = patches.device
        target_dtype = self.aligner.w1.weight.dtype
        if patches.dtype == torch.uint8:
            # Upstream DeepseekV41ForCausalLM advertises
            # supports_mm_device_do_normalize=True, so mm_preprocess skips CPU
            # normalization when mm_device_do_normalize is enabled and passes
            # raw uint8 [0..255] pixels. Rescale to [-1, 1] in 4096-row slices
            # (0-ULP identical) so multi-image turns do not allocate ~600 MiB
            # of full-batch FP32 temporaries on tight UMA budgets (tp2).
            flat = patches.reshape(-1, patches.shape[-1])
            rescaled = torch.empty(
                patches.shape, dtype=target_dtype, device=patches_device
            )
            out_flat = rescaled.reshape(-1, patches.shape[-1])
            for start in range(0, flat.shape[0], 4096):
                stop = min(start + 4096, flat.shape[0])
                out_flat[start:stop].copy_(
                    ((flat[start:stop].to(torch.float32) / 255.0 - 0.5) / 0.5).to(
                        target_dtype
                    )
                )
            patches = rescaled
            del flat, out_flat, rescaled
        else:
            patches = patches.to(target_dtype)
        vit_grid = image_input.vit_grid.tolist()

        import contextlib

        offloader = getattr(self, "_vision_offload", None)
        ctx = offloader.materialize() if offloader is not None else contextlib.nullcontext()
        image_embeds_list: list[torch.Tensor]
        with ctx:
            if self.use_data_parallel and get_tensor_model_parallel_world_size() > 1:
                # Data-parallel ViT: shard images across TP ranks and all-gather
                # the per-image embeddings (weights are replicated on every rank).
                image_embeds_list = self._run_dp_sharded_vision_tower(
                    self.vision, self.aligner, patches, vit_grid
                )
            else:
                image_embeds_list = self._encode_images(
                    self.vision, self.aligner, patches, vit_grid
                )
            del patches

        embeds: list[torch.Tensor] = []
        span_offset = 0
        for image_embeds, (n_llm_h, n_llm_w) in zip(
            image_embeds_list, image_input.llm_grid.tolist(), strict=True
        ):
            span_len = n_llm_h * (n_llm_w + 1) + 2
            embeds.append(
                self._build_image_span(
                    image_embeds,
                    image_input.types[span_offset : span_offset + span_len],
                )
            )
            span_offset += span_len
        if patches_is_cuda and not torch.cuda.is_current_stream_capturing():
            # Drain vision-encoder work on the stream before GPUModelRunner calls
            # model_state.prepare_inputs() and queues Disk Engram's step() clock
            # (#1419: 20+-image turns exceed Engram's 60 s ids_timeout_s if queued
            # ahead of uncompleted ViT GPU work). Zero cost on text-only steps.
            torch.cuda.current_stream(patches_device).synchronize()
        return tuple(embeds)

    # The span's delimiter rows, in the order _build_image_span indexes them.
    _DELIMITERS = (IMAGE_START, IMAGE_END, IMAGE_NEW_LINE)

    def _build_image_span(
        self, image_embeds: torch.Tensor, types: torch.Tensor
    ) -> torch.Tensor:
        """Full image span: aligner rows at IMAGE slots, the learned delimiter
        vectors at IMAGE_START/IMAGE_NEW_LINE/IMAGE_END, by CED's TileLang row copy:
        the delimiters gathered from their table (an IMAGE slot's index is invalid
        and reads zero), then the aligner rows scattered over the IMAGE slots. The
        processor keeps ``types`` on the host, so the slots are found without a
        device sync (torch's masked assignments synced once a role)."""
        if types.is_cuda:
            raise ValueError("image span roles are host data")
        kinds = types.tolist()
        rows = {kind: row for row, kind in enumerate(self._DELIMITERS)}
        delimiter_rows = [rows.get(kind, -1) for kind in kinds]
        image_slots = [slot for slot, kind in enumerate(kinds) if kind == IMAGE]
        if len(image_slots) != image_embeds.shape[0]:
            raise ValueError(
                f"{image_embeds.shape[0]} aligner rows for {len(image_slots)} image "
                "slots"
            )
        from spark_ds41.tilelang import ced as ced_kernels

        device = image_embeds.device
        span = image_embeds.new_empty(len(kinds), image_embeds.shape[-1])
        ced_kernels.copy_rows(
            self._image_delimiters,
            async_tensor_h2d(delimiter_rows, device=device, dtype=torch.int64),
            span,
            scatter=False,
        )
        ced_kernels.copy_rows(
            image_embeds,
            async_tensor_h2d(image_slots, device=device, dtype=torch.int64),
            span,
            scatter=True,
        )
        return span

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The token embeddings with each image span's rows at its slots, scattered
        by CED's TileLang row copy, a span at a time. The mask is host data (the
        runner's pinned mask), so the slots are found without a device sync
        (torch's index_put of the flattened spans before)."""
        lm = self.get_language_model()
        text_only_step = (
            (multimodal_embeddings is None or len(multimodal_embeddings) == 0)
            and (
                is_multimodal is None
                or (not is_multimodal.is_cuda and not bool(is_multimodal.any()))
            )
        )

        def _embed_text(text_ids: torch.Tensor) -> torch.Tensor:
            if (
                text_only_step
                and text_ids.ndim == 1
                and text_ids.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                inner = getattr(lm, "model", None)
                embed_mod = getattr(inner, "embed_tokens", None)
                sp_min = int(getattr(inner, "prefill_sp_min_rows", 0))
                rows = int(text_ids.shape[0])
                from vllm.distributed import (
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )

                tp_world = int(get_tensor_model_parallel_world_size())
                tp_size = int(getattr(embed_mod, "tp_size", 1))
                can_sp = (
                    bool(inner.will_use_sp_prefill(rows))
                    if callable(getattr(inner, "will_use_sp_prefill", None))
                    else (
                        tp_world > 1
                        and sp_min > 0
                        and rows >= sp_min
                        and getattr(inner, "start_layer", 0) == 0
                    )
                )
                if embed_mod is not None and can_sp:
                    padded = -(-rows // tp_world) * tp_world
                    local = padded // tp_world
                    rank = int(get_tensor_model_parallel_rank())
                    start = rank * local
                    real = max(0, min(local, rows - start))
                    if tp_size == 1:
                        # Replicated embed_tokens: compute only this rank's
                        # local SP slice (zero RoCE traffic, 0-ULP bit-exact).
                        hidden_dim = int(
                            getattr(
                                embed_mod,
                                "packed_bf16_in_features",
                                embed_mod.weight.shape[1],
                            )
                        )
                        dtype = (
                            torch.bfloat16
                            if hasattr(embed_mod, "packed_bf16_exponent_base")
                            else embed_mod.weight.dtype
                        )
                        buf = torch.empty(
                            (rows, hidden_dim),
                            dtype=dtype,
                            device=text_ids.device,
                        )
                        if real > 0:
                            buf[start : start + real].copy_(
                                embed_mod(text_ids[start : start + real])
                            )
                        return buf
                    if callable(getattr(embed_mod, "forward_reduce_scatter", None)):
                        # Text-only SP prefill immediately slices inputs_embeds
                        # to this rank's local quarter: reduce-scatter directly
                        # and skip the wasted full-sequence AllGather.
                        from spark_ds41.model import sp_prefill

                        local_emb = sp_prefill.reduce_scatter_embedding(
                            embed_mod, text_ids, padded
                        )
                        if local_emb is None:
                            local_emb = embed_mod.forward_reduce_scatter(
                                text_ids, padded
                            )
                        buf = torch.empty(
                            (rows, local_emb.shape[-1]),
                            dtype=local_emb.dtype,
                            device=local_emb.device,
                        )
                        if real > 0:
                            buf[start : start + real].copy_(local_emb[:real])
                        return buf
            return lm.embed_input_ids(text_ids)

        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            _embed_text,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        mask = _require_is_multimodal(is_multimodal)
        if mask.is_cuda:
            raise ValueError("the image slot mask is host data")
        slots = mask.nonzero().flatten().tolist()
        spans = list(multimodal_embeddings)
        if sum(span.shape[0] for span in spans) != len(slots):
            raise ValueError(
                f"{sum(span.shape[0] for span in spans)} image embeddings for "
                f"{len(slots)} placeholders"
            )
        from spark_ds41.tilelang import ced as ced_kernels

        offset = 0
        for span in spans:
            if span.dim() != 2 or span.dtype != inputs_embeds.dtype:
                raise ValueError("image spans are rows of the embeddings' dtype")
            rows = span.shape[0]
            ced_kernels.copy_rows(
                span,
                async_tensor_h2d(
                    slots[offset : offset + rows],
                    device=inputs_embeds.device,
                    dtype=torch.int64,
                ),
                inputs_embeds,
                scatter=True,
            )
            offset += rows
        return inputs_embeds

    def declare_kernels(self) -> None:
        """Declare the image path's row copies: the span's delimiter gather and image
        scatter, and the spans' scatter into the embeddings."""
        if self.image_start.is_meta:
            return
        from spark_ds41.tilelang import ced as ced_kernels
        from spark_ds41.tilelang import prepare

        hidden = self.config.hidden_size
        key = (str(self.embed_dtype).removeprefix("torch."), (hidden,))
        prepare.declare(
            lambda: [
                prepare.call(
                    ced_kernels.copy_rows_kernel,
                    *ced_kernels.packed_copy_rows_key(*key, scatter),
                )
                for scatter in (False, True)
            ]
        )

    def get_sink_residual_columns(self) -> torch.Tensor | None:
        """The attention-sink detector's residual column per stream."""
        return self.language_model.get_sink_residual_columns()

    def get_sink_redo_rows(self) -> torch.Tensor | None:
        """The language model's rows that go through again this step."""
        return self.language_model.get_sink_redo_rows()

    def get_sink_bos_hidden(self) -> torch.Tensor | None:
        """Unit-normalized post-final-RMSNorm position-0 BOS vector."""
        get_bos = getattr(self.language_model, "get_sink_bos_hidden", None)
        return get_bos() if callable(get_bos) else None

    def get_graph_output_buffers(
        self,
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        return self.language_model.get_graph_output_buffers()

    def set_prefill_layer_segment(
        self,
        req_id: str | None,
        segment: tuple[int, int] | None,
        *,
        is_final: bool = True,
    ) -> None:
        self.language_model.set_prefill_layer_segment(
            req_id, segment, is_final=is_final
        )

    def clear_paused_prefill(
        self, req_ids: Iterable[str] | None = None
    ) -> bool:
        return self.language_model.clear_paused_prefill(req_ids)

    def has_paused_prefill(self) -> bool:
        return self.language_model.has_paused_prefill()

    def paused_prefill_rows(self) -> int:
        return self.language_model.paused_prefill_rows()

    @staticmethod
    def get_model_state_cls():
        from .model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    requires_accepted_token_lookback = True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        ced_indices: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            ced_indices=ced_indices,
        )

    def checkpoint_file_weight_filter(self, name: str) -> bool:
        return self.language_model.checkpoint_file_weight_filter(name)

    def adopt_prepared_experts(self, weight_map, read) -> frozenset[str]:
        return self.language_model.adopt_prepared_experts(weight_map, read)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if (
            getattr(
                getattr(self.language_model, "model", None),
                "_expert_disk_cache",
                None,
            )
            is not None
            and hasattr(self, "_direct_buddy_sponge")
        ):
            from spark_ds41.direct_io.direct_loader import (
                release_weight_arena_sponge,
            )

            release_weight_arena_sponge(
                self, torch.device("cuda", torch.cuda.current_device())
            )
        # Prefix groups may recur across checkpoint files. Consume each tensor
        # immediately; sorting payloads retains the entire checkpoint on device.
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )

    def process_weights_after_loading(self) -> None:
        # Native vision and aligner declarations are collected from their loaded
        # owners by the worker preparation registry.
        self.language_model.process_weights_after_loading()
        # The span's delimiter rows in the aligner's dtype, stacked once (the
        # learned vectors are FP32 parameters; a span casts them as torch did).
        # A stubbed tower (no images allowed) has none.
        if self.image_start.is_meta:
            return
        self._image_delimiters = torch.stack(
            [
                getattr(self, name).to(self.embed_dtype)
                for name in ("image_start", "image_end", "image_newline")
            ]
        )
        self._maybe_offload_vision_tower()

    def _maybe_offload_vision_tower(self) -> None:
        from pathlib import Path
        from vllm.distributed import get_tensor_model_parallel_rank
        from spark_ds41.cluster_features import get_expert_offload_config
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
        from spark_ds41.expert_slots.vision_offload import VisionTowerOffloader

        pool = GlobalExpertSlotPool.get_active_pool()
        eo = get_expert_offload_config()
        if pool is None and not eo.enabled:
            return
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank() if tp_size > 1 else 0
        if pool is not None and getattr(pool, "cache_dir", None) is not None:
            cache_dir = Path(pool.cache_dir)
            ckpt_key = f"{getattr(pool, 'model_tag', '')}:{getattr(pool, 'revision', '')}"
        elif eo.cache_dir:
            cache_dir = Path(eo.cache_dir)
            ckpt_key = str(getattr(self.config, "_name_or_path", ""))
        else:
            return
        offloader = VisionTowerOffloader(
            self.vision,
            self.aligner,
            cache_dir=cache_dir,
            tp_size=tp_size,
            tp_rank=tp_rank,
            checkpoint_key=ckpt_key,
        )
        offloader.offload_to_disk()
        self._vision_offload = offloader
