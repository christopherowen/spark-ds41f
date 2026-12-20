# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang MXFP4 x MXFP8 routed experts for SM12x (``--moe-backend tilelang``).

One layer runs, all from the modular kernel's workspace:

1. dispatch: routes grouped by expert in the contiguous grouped-GEMM layout;
2. grouped gate/up GEMM over the dispatched rows, gathering the tokens' MXFP8
   rows with ``cp.async`` from tile-major expert weights; the kernel that produced
   the tokens wrote that cast (the mHC entry, ``linear.MXFP8Rows``) and hands it
   over for the call (``linear.provide_mxfp8``);
3. SwiGLU with DeepSeek's clamp, the route weight and the MXFP8 cast of the
   down projection's input, fused (DeepSeek's reference arithmetic);
4. grouped down GEMM;
5. combine: each token's expert outputs summed in slot order in FP32.

Route weights are applied before the down projection, as DeepSeek does. No
step uses atomics on results, so a token's output does not depend on the
rest of the batch.
"""

from collections.abc import Callable
from pathlib import Path

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from spark_ds41.direct_io.weight_transfer import rebind_parameter as replace_parameter
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_tilelang

# Output columns come in 128-wide tiles; K blocks are multiples of 64.
_BLOCK_N = 128
_K_ALIGN = 64


def _kernels():
    from spark_ds41.tilelang import moe

    return moe


def _provided_mxfp8(hidden_states: torch.Tensor):
    from spark_ds41.tilelang.linear import provided_mxfp8

    return provided_mxfp8(hidden_states)


@eager_break_during_capture
def _run_breakable_slot_cache(
    slot_cache,
    plan,
    x_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    shared: torch.Tensor | None,
    deferred_se,
    next_lookahead,
    lookahead_hidden: torch.Tensor,
    pre_staged_topk: int = 0,
    pre_staged_la_rows: int = 0,
    direct_roce=None,
) -> None:
    from spark_ds41.tilelang.linear import MXFP8Rows, provide_mxfp8

    x_mxfp8 = MXFP8Rows(x_tuple[0], x_tuple[1], x_tuple[2])
    shared_arg = shared
    if deferred_se is not None:
        deferred_se._deferred_input = lookahead_hidden
        shared_arg = deferred_se.run_deferred_now
    try:
        with provide_mxfp8(x_mxfp8):
            slot_cache.run(
                plan,
                x_mxfp8,
                topk_ids,
                topk_weights,
                output,
                workspace,
                shared_arg,
                next_lookahead=next_lookahead,
                lookahead_hidden=lookahead_hidden,
                pre_staged_topk=bool(pre_staged_topk),
                pre_staged_la_rows=int(pre_staged_la_rows),
                **({"direct_roce": direct_roce} if direct_roce is not None else {}),
            )
    finally:
        if deferred_se is not None:
            deferred_se._deferred_input = None
            if not BreakableCUDAGraphCapture.is_active():
                deferred_se._output[deferred_se._output_idx] = None


def _output_dtype() -> torch.dtype:
    from spark_ds41.model.kernels import moe_output_dtype

    return moe_output_dtype()


class TileLangExperts(mk.FusedMoEExpertsModular):
    """MXFP4 experts with MXFP8 activations, in TileLang."""

    def __init__(
        self,
        moe_config: mk.FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self._plan = None
        self._is_zero_shard = False
        # The 64-wide K tails of each GEMM's tile-major weights (None without one).
        self._tails: tuple[torch.Tensor | None, ...] = (None, None)
        # 2-bit scale codes (contiguous uint8, tile order) and the per-expert
        # uint8 flag (1 = 2-bit). The GEMM loads these when the flag is 1 and
        # the 4-bit codes otherwise.
        self._codes_2bit: tuple[torch.Tensor | None, ...] = (None, None)
        self._narrow: tuple[torch.Tensor | None, ...] = (None, None)
        self._slot_cache = None
        self._next_lookahead = None

    # -- support --------------------------------------------------------

    @staticmethod
    def _supports_current_device() -> bool:
        return (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and has_tilelang()
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_ep
            and moe_parallel_config.ep_size == 1
            and not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        )

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: mk.FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.has_bias:
            return False, "kernel does not support expert biases"
        if moe_config.in_dtype != torch.bfloat16:
            return False, f"kernel does not support {moe_config.in_dtype} activations"
        intermediate = moe_config.intermediate_size_per_partition
        # Hidden is the down projection's N; the gate/up N is 2 * intermediate.
        if moe_config.hidden_dim % _BLOCK_N or intermediate % _K_ALIGN:
            reason = (
                f"hidden size must be a multiple of {_BLOCK_N} and per-rank "
                f"intermediate size a multiple of {_K_ALIGN}"
            )
            return False, reason
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    # Set by the MoE runner around one call whose shared expert runs before the
    # routed experts, or beside them on the aux stream: the combine adds
    # ``combine_addend`` (the shared expert's output, or a callable that waits for
    # it and returns it) to the FP32 sum and rounds the rank's partial once, in
    # BF16 out.
    fold_shared: bool = False
    combine_addend: torch.Tensor | Callable[[], torch.Tensor] | None = None
    # The plan resolves a callable addend just before its combine launch, so an
    # aux-stream shared expert overlaps the routed experts' GEMMs.
    folds_deferred_shared_output: bool = True
    # Set by the MoE runner around one folded call whose output goes straight into
    # a sequence-parallel exchange: ``apply`` leaves ``output`` unwritten and keeps
    # the combine as ``deferred_combine(start, stop, out)``, which writes the
    # output's rows ``start:stop`` into ``out`` (the exchange's blocks).
    defer_combine: bool = False
    deferred_combine: Callable[[int, int, torch.Tensor], None] | None = None
    separate_shared_reduce: bool = False
    _last_shared_out: torch.Tensor | None = None
    _direct_roce_handle = None
    _direct_roce_fired: bool = False
    _is_zero_shard: bool = False
    _slot_cache = None
    _next_lookahead = None

    @property
    def folds_shared_output(self) -> bool:
        """Whether the combine can add the shared expert's output itself: when it
        would otherwise write an FP32 partial for the runner to add and round."""
        return _output_dtype() == torch.float32

    @property
    def output_dtype(self) -> torch.dtype:
        """FP32 under the MoE FP32 combine switch: the runner adds the shared
        expert in FP32 and rounds the rank's partial once before the reduction.
        With the shared output folded into the combine, the layer's dtype."""
        return self.moe_config.in_dtype if self.fold_shared else _output_dtype()

    # -- weights ----------------------------------------------------------

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.apply_router_weight_on_input:
            raise ValueError("TileLang MoE applies route weights inside the experts")
        moe = _kernels()
        w13, w2 = layer.w13_weight, layer.w2_weight  # [E, 2I, H/2], [E, H, I/2]
        slot_cfg = getattr(layer, "slot_cache_config", None)
        real_inter = getattr(layer, "_real_intermediate_size", None)
        padded_inter = int(w2.shape[2] * 2)
        if real_inter is not None and 0 <= int(real_inter) < padded_inter:
            real_inter = int(real_inter)
            if real_inter == 0:
                device = torch.device("cpu") if w13.is_meta else w13.device
                w13_dt = w13.dtype
                s13_dt = layer.w13_weight_scale.dtype
                w2_dt = w2.dtype
                s2_dt = layer.w2_weight_scale.dtype
                num_e = int(w13.shape[0])
                hidden = int(w2.shape[1])
                del w13, w2
                layer.slot_cache_config = None
                self._is_zero_shard = True
                self._plan = None
                self._slot_cache = None
                self._tails = (None, None)
                self._bases = (None, None)
                self._codes_2bit = (None, None)
                self._narrow = (None, None)
                self.moe_config.intermediate_size_per_partition = 0
                replace_parameter(
                    layer,
                    "w13_weight",
                    torch.empty((num_e, 0, hidden // 2), dtype=w13_dt, device=device),
                )
                replace_parameter(
                    layer,
                    "w13_weight_scale",
                    torch.empty((num_e, 0, hidden // 32), dtype=s13_dt, device=device),
                )
                replace_parameter(
                    layer,
                    "w2_weight",
                    torch.empty((num_e, hidden, 0), dtype=w2_dt, device=device),
                )
                replace_parameter(
                    layer,
                    "w2_weight_scale",
                    torch.empty((num_e, hidden, 0), dtype=s2_dt, device=device),
                )
                self.quant_config._w1.scale = layer.w13_weight_scale
                self.quant_config._w2.scale = layer.w2_weight_scale
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return
            # _grouped_fp8_fp4_gemm requires down-GEMM K >= 128 and divisible by 64.
            trimmed_inter = max(
                2 * _K_ALIGN, ((real_inter + _K_ALIGN - 1) // _K_ALIGN) * _K_ALIGN
            )
            if trimmed_inter < padded_inter and slot_cfg is None and not w13.is_meta:
                s13 = layer.w13_weight_scale
                s2 = layer.w2_weight_scale
                w13_trim = torch.cat(
                    (
                        w13[:, :trimmed_inter],
                        w13[:, padded_inter : padded_inter + trimmed_inter],
                    ),
                    dim=1,
                ).contiguous()
                s13_trim = torch.cat(
                    (
                        s13[:, :trimmed_inter],
                        s13[:, padded_inter : padded_inter + trimmed_inter],
                    ),
                    dim=1,
                ).contiguous()
                w2_trim = w2[:, :, : trimmed_inter // 2].contiguous()
                s2_trim = s2[:, :, : trimmed_inter // 32].contiguous()
                del w13, w2, s13, s2
                replace_parameter(layer, "w13_weight", w13_trim)
                replace_parameter(layer, "w13_weight_scale", s13_trim)
                replace_parameter(layer, "w2_weight", w2_trim)
                replace_parameter(layer, "w2_weight_scale", s2_trim)
                self.moe_config.intermediate_size_per_partition = trimmed_inter
                w13, w2 = layer.w13_weight, layer.w2_weight
                del w13_trim, s13_trim, w2_trim, s2_trim
                if w13.is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        limit = self.quant_config.gemm1_clamp_limit
        router = getattr(layer, "router", None) or getattr(layer, "_router_ref", None)
        idx_dtype = getattr(router, "indices_dtype", None)
        if idx_dtype is None:
            idx_dtype = getattr(layer, "_router_indices_dtype", None)
        max_rows = getattr(router, "max_rows", None)
        if max_rows is None:
            max_rows = getattr(layer, "_router_max_rows", None)
        global_pool = slot_cfg.get("global_pool") if slot_cfg is not None else None
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            tp_world_size = int(get_tensor_model_parallel_world_size())
        except Exception:
            tp_world_size = None
        plan_kw = (
            {
                "num_slots": int(
                    global_pool.total_slots
                    if global_pool is not None
                    else slot_cfg["num_slots"]
                ),
                "slot_map": True,
            }
            if slot_cfg is not None
            else {}
        )
        # The plan's geometry; its kernels are declared when the worker prepares
        # kernels (``declare_kernels``).
        self._plan = moe.MoeExpertsV41Plan(
            w13.shape[0],
            self.moe_config.experts_per_token,
            w2.shape[1],
            w2.shape[2] * 2,
            swiglu_limit=self.moe_config.swiglu_limit if limit is None else limit,
            out_dtype=self.output_dtype,
            idx_dtypes=(idx_dtype,)
            if idx_dtype is not None
            else (torch.int32, torch.int64),
            max_rows=max_rows,
            world_size=tp_world_size,
            **plan_kw,
        )
        if slot_cfg is not None:
            from spark_ds41.expert_slots import (
                PACK_HEADER_BYTES,
                ExpertDiskCache,
                ExpertPackMeta,
                ExpertSlotCache,
                rank_experts_by_router_bias,
            )

            meta = ExpertPackMeta.from_plan(self._plan)
            pack_path = Path(slot_cfg["pack_path"])
            router_bias = slot_cfg.get("router_bias")
            if router_bias is None:
                gate_mod = slot_cfg.get("gate_module")
                if gate_mod is not None:
                    router_bias = getattr(gate_mod, "e_score_correction_bias", None)
                if router_bias is None:
                    router_bias = getattr(layer, "e_score_correction_bias", None)
            disk_cache = slot_cfg.get("disk_cache")
            if global_pool is not None:
                init_exps = slot_cfg.get("initial_experts")
                init_cnt = int(slot_cfg.get("initial_slot_count", 0))
                if init_exps is None and router_bias is not None and init_cnt > 0:
                    init_exps = rank_experts_by_router_bias(router_bias)[:init_cnt]
                own_disk_cache = disk_cache is None
                if own_disk_cache:
                    disk_cache = ExpertDiskCache(pack_path.parent)
                was_cpu = w13.device.type == "cpu"
                self._slot_cache = disk_cache.build_or_load_pooled_layer(
                    global_pool,
                    str(pack_path),
                    meta,
                    self._plan,
                    w13,
                    layer.w13_weight_scale,
                    w2,
                    layer.w2_weight_scale,
                    initial_experts=init_exps,
                    initial_slot_count=init_cnt,
                    nowait_decode=bool(slot_cfg.get("nowait_decode", False)),
                    checkpoint_key=str(slot_cfg.get("checkpoint_key", "")),
                    spot_check_seed=slot_cfg.get("spot_check_seed"),
                    background_write=bool(
                        slot_cfg.get("background_write", not own_disk_cache)
                    ),
                )
                del w13, w2
                if own_disk_cache:
                    disk_cache.loading_done()

                def _bind_pooled_slot_params() -> None:
                    replace_parameter(layer, "w13_weight", self._slot_cache.w13_tiles)
                    replace_parameter(
                        layer, "w13_weight_scale", self._slot_cache.w13_codes
                    )
                    replace_parameter(layer, "w2_weight", self._slot_cache.w2_tiles)
                    replace_parameter(
                        layer, "w2_weight_scale", self._slot_cache.w2_codes
                    )
                    self._tails = (
                        self._slot_cache.w13_tails,
                        self._slot_cache.w2_tails,
                    )
                    self._bases = (self._slot_cache.w13_base, self._slot_cache.w2_base)
                    self._codes_2bit = (
                        self._slot_cache.w13_exc_ptr,
                        self._slot_cache.w2_exc_ptr,
                    )
                    self._narrow = (
                        self._slot_cache.w13_exc_data,
                        self._slot_cache.w2_exc_data,
                    )
                    self.quant_config._w1.scale = layer.w13_weight_scale
                    self.quant_config._w2.scale = layer.w2_weight_scale

                if global_pool._allocated:
                    _bind_pooled_slot_params()
                else:
                    empty_u8 = torch.empty(
                        (0,), dtype=torch.uint8, device=global_pool.device
                    )
                    replace_parameter(layer, "w13_weight", empty_u8)
                    replace_parameter(layer, "w13_weight_scale", empty_u8)
                    replace_parameter(layer, "w2_weight", empty_u8)
                    replace_parameter(layer, "w2_weight_scale", empty_u8)
                    self._tails = (None, None)
                    self._bases = (None, None)
                    self._codes_2bit = (None, None)
                    self._narrow = (None, None)
                    self.quant_config._w1.scale = layer.w13_weight_scale
                    self.quant_config._w2.scale = layer.w2_weight_scale
                    global_pool.add_on_allocated_callback(_bind_pooled_slot_params)
                torch.cuda.empty_cache()
                if was_cpu:
                    import gc
                    from spark_ds41.worker.mem_utils import trim_host_heap

                    gc.collect()
                    trim_host_heap()
                return
            is_legacy_headerless = (
                pack_path.is_file()
                and pack_path.stat().st_size == meta.num_experts * meta.expert_stride
                and disk_cache is None
                and not slot_cfg.get("spot_check", False)
            )
            if is_legacy_headerless:
                device = w13.device
                del w13, w2
                self._slot_cache = ExpertSlotCache(
                    meta,
                    pack_path,
                    num_slots=int(slot_cfg["num_slots"]),
                    static_slots=int(slot_cfg["static_slots"]),
                    initial_experts=slot_cfg.get("initial_experts"),
                    router_bias=router_bias,
                    gate_weight=slot_cfg.get("gate_weight"),
                    hotlist_counts=slot_cfg.get("hotlist_counts"),
                    half_life_steps=float(slot_cfg.get("half_life_steps", 64.0)),
                    prefill_protect_rows=int(slot_cfg.get("prefill_protect_rows", 24)),
                    device=device,
                )
            else:
                own_disk_cache = disk_cache is None
                if own_disk_cache:
                    disk_cache = ExpertDiskCache(
                        pack_path.parent,
                        min_free_bytes=int(
                            slot_cfg.get("min_free_bytes", 8 * (1 << 30))
                        ),
                        chunk_experts=int(slot_cfg.get("chunk_experts", 64)),
                    )
                self._slot_cache = disk_cache.build_or_load_layer(
                    str(pack_path),
                    meta,
                    self._plan,
                    w13,
                    layer.w13_weight_scale,
                    w2,
                    layer.w2_weight_scale,
                    num_slots=int(slot_cfg["num_slots"]),
                    static_slots=int(slot_cfg["static_slots"]),
                    initial_experts=slot_cfg.get("initial_experts"),
                    router_bias=router_bias,
                    gate_weight=slot_cfg.get("gate_weight"),
                    hotlist_counts=slot_cfg.get("hotlist_counts"),
                    half_life_steps=float(slot_cfg.get("half_life_steps", 64.0)),
                    prefill_protect_rows=int(slot_cfg.get("prefill_protect_rows", 24)),
                    device=w13.device,
                    checkpoint_key=str(slot_cfg.get("checkpoint_key", "")),
                    spot_check_seed=slot_cfg.get("spot_check_seed"),
                    static_only_on_cached_start=bool(
                        slot_cfg.get("static_only_on_cached_start", False)
                    ),
                    background_write=bool(
                        slot_cfg.get("background_write", not own_disk_cache)
                    ),
                )
                del w13, w2
                if own_disk_cache:
                    disk_cache.loading_done()
            replace_parameter(layer, "w13_weight", self._slot_cache.w13_tiles)
            replace_parameter(layer, "w13_weight_scale", self._slot_cache.w13_codes)
            replace_parameter(layer, "w2_weight", self._slot_cache.w2_tiles)
            replace_parameter(layer, "w2_weight_scale", self._slot_cache.w2_codes)
            self._tails = (self._slot_cache.w13_tails, self._slot_cache.w2_tails)
            self._bases = (self._slot_cache.w13_base, self._slot_cache.w2_base)
            self._codes_2bit = (
                self._slot_cache.w13_exc_ptr,
                self._slot_cache.w2_exc_ptr,
            )
            self._narrow = (
                self._slot_cache.w13_exc_data,
                self._slot_cache.w2_exc_data,
            )
            self.quant_config._w1.scale = layer.w13_weight_scale
            self.quant_config._w2.scale = layer.w2_weight_scale
            torch.cuda.empty_cache()
            return
        # Tile-major copies replace the checkpoint layout, so each GEMM tile's
        # weights and scale codes are contiguous. A K that ends 64 past a multiple
        # of 128 (TP4's 576-wide rows) keeps its last 64 columns as compact tails.
        # ``codes`` and ``byte`` are uint16 and uint8 views of one compact buffer
        # where narrow experts (``narrow & 1`` = 1) take one ``block_N``-byte unit
        # a tile row (2-bit codes) and wide experts take two (4-bit codes);
        # ``narrow >> 1`` is each expert's starting unit in that buffer.
        # With the display carve-out on, a decode-only plan's slabs (a row cap
        # below the mid tiles: DSpark's draft layers, which read each active
        # expert's slab at most once a step) move into it. Off the carve-out the
        # preparation is unchanged and asks nothing more of the plan.
        from spark_ds41.worker import display_carveout

        decode_only = display_carveout.required() and (
            self._plan.max_rows is not None and not self._plan._has_mid_tiles()
        )
        t13, tail13, codes13, byte13, narrow13, base13 = self._plan.prepare_weight(
            w13, layer.w13_weight_scale
        )
        del w13
        if decode_only:
            t13 = display_carveout.move(t13)
        replace_parameter(layer, "w13_weight", t13)
        replace_parameter(layer, "w13_weight_scale", codes13)
        del t13, codes13
        t2, tail2, codes2, byte2, narrow2, base2 = self._plan.prepare_weight(
            w2, layer.w2_weight_scale
        )
        del w2
        if decode_only:
            t2 = display_carveout.move(t2)
        replace_parameter(layer, "w2_weight", t2)
        replace_parameter(layer, "w2_weight_scale", codes2)
        del t2, codes2
        self._tails = (tail13, tail2)
        self._bases = (base13, base2)
        self._codes_2bit = (byte13, byte2)
        self._narrow = (narrow13, narrow2)
        self.quant_config._w1.scale = layer.w13_weight_scale
        self.quant_config._w2.scale = layer.w2_weight_scale

    def declare_kernels(self) -> None:
        """Declare the plan's kernels (the layer's MoE method calls this after
        loading, when the worker prepares kernels)."""
        if getattr(self, "_is_zero_shard", False):
            from spark_ds41.tilelang import columns, prepare

            prepare.declare(lambda: [prepare.call(columns.zero_packs_kernel)])
            return
        self._plan.declare_kernels()

    # -- execution ----------------------------------------------------------

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # The weights are tile-major; report the logical geometry.
        tokens = int(a1.shape[0] if a1.ndim == 2 else a1.shape[1])
        if getattr(self, "_is_zero_shard", False):
            return (
                int(self.moe_config.num_experts),
                tokens,
                0,
                int(self.moe_config.hidden_dim),
                int(topk_ids.shape[1]),
            )
        plan = self._plan
        return (
            plan.num_experts,
            tokens,
            2 * plan.intermediate,
            plan.hidden,
            int(topk_ids.shape[1]),
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del N, global_num_experts, local_num_experts, expert_tokens_meta
        if getattr(self, "_is_zero_shard", False):
            return (0,), (1,), (M, K)
        nbytes = _kernels().workspace_bytes(self._plan.workspace_specs(M))
        sc = getattr(self, "_slot_cache", None)
        if sc is not None and not getattr(sc, "nowait_decode", False):
            sc_pool = getattr(sc, "pool", None)
            prot_rows = int(
                getattr(
                    sc,
                    "prefill_protect_rows",
                    getattr(sc_pool, "prefill_protect_rows", 24),
                )
            )
            if M > prot_rows:
                aligned_off = (nbytes + 255) // 256 * 256
                hidden = int(self._plan.hidden)
                # Always size trailing per-route BF16 staging space so multi-wave
                # prefills reduce routes in exact k=0..topk-1 slot order (0-ULP
                # bit-identical across cache residency and wave splits) while
                # keeping plan.workspace_specs 2-stripped.
                trailing_bytes = M * int(topk) * hidden * torch.bfloat16.itemsize
                nbytes = aligned_off + trailing_bytes
        itemsize = self.workspace_dtype(self.output_dtype).itemsize
        return (0,), ((nbytes + itemsize - 1) // itemsize,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        del global_num_experts, a1q_scale, a2_scale, workspace13, expert_tokens_meta
        if expert_map is not None:
            raise ValueError("TileLang TP MoE does not support expert maps")
        if apply_router_weight_on_input:
            raise ValueError("TileLang MoE applies route weights inside the experts")
        if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
            raise TypeError("TileLang MoE topk_weights must be contiguous float32")
        if not topk_ids.is_contiguous():
            raise TypeError("TileLang MoE topk_ids must be contiguous")
        if getattr(self, "_is_zero_shard", False):
            from spark_ds41.tilelang import columns

            shared = self.combine_addend if self.fold_shared else None
            if callable(shared):
                shared = shared()
            if self.defer_combine:
                assert shared is not None

                def _zero_combine(start: int, stop: int, rows_out: torch.Tensor) -> None:
                    rows_out.copy_(shared[start:stop].to(rows_out.dtype))

                self.deferred_combine = _zero_combine
            elif shared is not None:
                output.copy_(shared.to(output.dtype))
            else:
                columns.zero_(output)
            return
        tail13, tail2 = self._tails
        base13, base2 = self._bases
        byte13, byte2 = self._codes_2bit
        narrow13, narrow2 = self._narrow
        weights = (
            (w1, tail13, self.w1_scale, byte13, narrow13, base13),
            (w2, tail2, self.w2_scale, byte2, narrow2, base2),
        )
        workspace = workspace2.view(-1).view(torch.uint8)
        shared = None
        if self.fold_shared:
            assert self.combine_addend is not None, "the shared output must be given"
            shared = self.combine_addend
        if self.defer_combine:
            assert self.fold_shared, "only a folded combine is deferred"
        slot_cache = getattr(self, "_slot_cache", None)
        if slot_cache is not None:
            direct_handle = getattr(self, "_direct_roce_handle", None)
            use_direct_roce = (
                direct_handle is not None
                and not self.defer_combine
                and not getattr(slot_cache, "nowait_decode", False)
            )
            if (
                not self.defer_combine
                and not getattr(slot_cache, "nowait_decode", False)
                and BreakableCUDAGraphCapture.is_active()
            ):
                deferred_se = None
                if callable(shared):
                    if getattr(shared, "_is_deferred_shared_fn", False):
                        deferred_se = shared._shared_experts
                        deferred_se._deferred_input = None
                        shared = None
                    else:
                        shared = shared()
                xm = _provided_mxfp8(hidden_states)
                next_la = getattr(self, "_next_lookahead", None)
                stage_fn = getattr(slot_cache, "stage_topk_pre_sync_gpu", None)
                pre_staged_topk = (
                    1 if (callable(stage_fn) and stage_fn(topk_ids)) else 0
                )
                pre_staged_la_rows = 0
                if (
                    pre_staged_topk
                    and next_la is not None
                    and getattr(slot_cache.pool, "lookahead_cap", 0) > 0
                ):
                    enq_cap = getattr(next_la[0], "enqueue_captured_gpu", None)
                    if callable(enq_cap):
                        la_max_rows = max(
                            24,
                            int(getattr(slot_cache.pool, "prefill_protect_rows", 24)),
                        )
                        pre_staged_la_rows = int(
                            enq_cap(hidden_states, max_pred_rows=la_max_rows)
                        )
                _run_breakable_slot_cache(
                    slot_cache,
                    self._plan,
                    (xm.rows, xm.values, xm.scales),
                    topk_ids,
                    topk_weights,
                    output,
                    workspace,
                    shared,
                    deferred_se,
                    next_la,
                    hidden_states,
                    pre_staged_topk,
                    pre_staged_la_rows,
                    direct_handle if use_direct_roce else None,
                )
                if use_direct_roce:
                    self._direct_roce_fired = True
                combine = None
            else:
                use_banded_slot = False
                if self.defer_combine:
                    from spark_ds41.model import sp_prefill

                    from spark_ds41.tilelang.moe import DECODE_1BIT_MAX_ROWS

                    bands_s = _kernels().default_moe_bands(int(output.shape[-1]))
                    rows_s = int(topk_ids.shape[0])
                    hidden_s = int(output.shape[-1])
                    prefer_1bit_s = (
                        bool(getattr(self._plan, "has_decode_1bit", False))
                        and rows_s <= DECODE_1BIT_MAX_ROWS
                        and hasattr(self._plan, "decode_w13_1bit")
                    )
                    use_banded_slot = (
                        not prefer_1bit_s
                        and sp_prefill.can_project_exchange_banded_current(
                            bands_s, hidden_s, output.dtype
                        )
                        and bool(
                            getattr(self._plan, "can_run_banded", lambda *_: False)(
                                rows_s, bands_s
                            )
                        )
                    )
                combine = slot_cache.run(
                    self._plan,
                    _provided_mxfp8(hidden_states),
                    topk_ids,
                    topk_weights,
                    None if self.defer_combine else output,
                    workspace,
                    shared,
                    next_lookahead=getattr(self, "_next_lookahead", None),
                    lookahead_hidden=hidden_states,
                    allow_banded=use_banded_slot,
                    **({"direct_roce": direct_handle} if use_direct_roce else {}),
                )
                if use_banded_slot and hasattr(combine, "_sp_banded_direct"):
                    run_band_slot = combine

                    def _banded_combine_slot(start, stop, rows_out):
                        raise RuntimeError(
                            "banded deferred combine must run through project_exchange_banded"
                        )

                    _banded_combine_slot._sp_banded_run = run_band_slot
                    _banded_combine_slot._sp_banded_count = bands_s
                    combine = _banded_combine_slot
                if use_direct_roce:
                    self._direct_roce_fired = True
        else:
            separate = bool(getattr(self, "separate_shared_reduce", False))
            use_banded = False
            bands = _kernels().default_moe_bands(int(output.shape[-1]))
            if self.defer_combine:
                from spark_ds41.model import sp_prefill

                from spark_ds41.tilelang.moe import DECODE_1BIT_MAX_ROWS

                rows = int(topk_ids.shape[0])
                hidden = int(output.shape[-1])
                prefer_1bit = (
                    bool(getattr(self._plan, "has_decode_1bit", False))
                    and rows <= DECODE_1BIT_MAX_ROWS
                    and hasattr(self._plan, "decode_w13_1bit")
                )
                use_banded = (
                    not prefer_1bit
                    and sp_prefill.can_project_exchange_banded_current(
                        bands, hidden, output.dtype
                    )
                    and bool(
                        getattr(self._plan, "can_run_banded", lambda *_: False)(
                            rows, bands
                        )
                    )
                )
            if use_banded:
                run_band = self._plan.run_banded(
                    _provided_mxfp8(hidden_states),
                    topk_ids,
                    topk_weights,
                    weights,
                    workspace,
                    bands=bands,
                    shared=None if separate else shared,
                )

                def _banded_combine(start, stop, rows_out):
                    raise RuntimeError(
                        "banded deferred combine must run through project_exchange_banded"
                    )

                _banded_combine._sp_banded_run = run_band
                _banded_combine._sp_banded_count = bands
                combine = _banded_combine
            elif separate:
                combine = self._plan.run(
                    _provided_mxfp8(hidden_states),
                    topk_ids,
                    topk_weights,
                    weights,
                    None if self.defer_combine else output,
                    workspace,
                    None,
                    skip_shared=True,
                    defer_out=output if self.defer_combine else None,
                )
            else:
                direct_handle = getattr(self, "_direct_roce_handle", None)
                if (
                    direct_handle is not None
                    and not self.defer_combine
                    and output.dtype == torch.bfloat16
                ):
                    combine = self._plan.run(
                        _provided_mxfp8(hidden_states),
                        topk_ids,
                        topk_weights,
                        weights,
                        output,
                        workspace,
                        shared,
                        direct_roce=direct_handle,
                    )
                    self._direct_roce_fired = True
                elif (
                    not self.defer_combine
                    and output.dtype == torch.bfloat16
                    and getattr(
                        self._plan, "can_run_l2_ticket_direct", lambda *_: False
                    )(int(topk_ids.shape[0]))
                ):
                    combine = self._plan.run_l2_ticket_direct(
                        _provided_mxfp8(hidden_states),
                        topk_ids,
                        topk_weights,
                        weights,
                        output,
                        workspace,
                        shared,
                    )
                else:
                    combine = self._plan.run(
                        _provided_mxfp8(hidden_states),
                        topk_ids,
                        topk_weights,
                        weights,
                        None if self.defer_combine else output,
                        workspace,
                        shared,
                        defer_out=output if self.defer_combine else None,
                    )
        if getattr(self, "separate_shared_reduce", False) and not self.defer_combine:
            self._last_shared_out = shared() if callable(shared) else shared
        if self.defer_combine:
            self.deferred_combine = combine

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        raise NotImplementedError("LoRA is not supported for TileLangExperts")
