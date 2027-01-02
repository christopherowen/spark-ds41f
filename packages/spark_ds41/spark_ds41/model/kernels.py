# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek V4.1 kernel family: TileLang.

One family runs the whole model, drafter included; ``DeepseekV41ForCausalLMConfig``
checks that explicit attention, linear and MoE backends name it. Model code asks
this module for the implementation of each component instead of naming it.
"""

import contextlib
from contextvars import ContextVar

import torch
from torch import nn

_AB_FFN_STATE: ContextVar[tuple[int, object | None]] = ContextVar(
    "spark_ds41_ab_ffn_state", default=(0, None)
)
_AB_SCRATCH: dict[int, dict[str, torch.Tensor | int]] = {}
_AB_EVENTS: dict[int, torch.cuda.Event] = {}
_AB_BG_STREAMS: dict[int, torch.cuda.Stream] = {}
_AB_FFN_LOGGED: list[bool] = []
# The rows of one mHC launch (tilelang/mhc.py, _L2_CHUNK_ROWS).
_MHC_CHUNK_ROWS = 512


def ab_ffn_split(local_rows: int) -> int:
    """Local-row count Qa for Half A of AB_FFN (Half B gets ``local_rows - Qa``).

    From 2048 rows, Half A takes about 5/8 of the rows when ``local_rows`` is
    divisible by 1024 and about 4/7 otherwise, so ``shared_experts(A)`` covers
    ``AG(B)`` while ``WO-B(B) + mHC(B) + route(B)`` covers ``AG(A)``. Whole mHC
    chunks stay whole: when ``local_rows`` is a multiple of the 512-row chunk both
    halves are too (``2560 / 1536`` at ``local=4096``, ``3072 / 1536`` at
    ``local=4608``), so the halves launch as many chunks as the full rows would.
    Other row counts keep a 64-aligned Half A (``2304 / 1728`` at ``local=4032``).
    """
    if local_rows == 4608:
        return 3072
    if local_rows >= 2048:
        if (local_rows % 1024) == 0:
            qa = (local_rows * 5) // 8
        else:
            qa = ((local_rows * 4 // 7) + 32) & ~63
        if (local_rows % _MHC_CHUNK_ROWS) == 0:
            # Nearest chunk boundary, the lower of two equally near.
            half = _MHC_CHUNK_ROWS // 2
            qa = (qa + half - 1) // _MHC_CHUNK_ROWS * _MHC_CHUNK_ROWS
        if 64 <= qa <= local_rows - 64:
            return qa
    return (local_rows // 2) & ~15 if local_rows >= 32 else local_rows // 2


def ab_ffn_sub_splits(local_rows: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return (sub_a, sub_b) row counts summing to (Qa, Qb) for 3-split pipelined AG with 1-call WO-B."""
    qa = ab_ffn_split(local_rows)
    qb = local_rows - qa
    if local_rows == 4608 and qa == 3072 and qb == 1536:
        return (1536, 1536), (1536,)
    if local_rows == 4096 and qa == 2560 and qb == 1536:
        return (1536, 1024), (1536,)
    if local_rows >= 3072 and qa >= 2048 and qb >= 512 and (qa % 512 == 0) and (qb % 512 == 0):
        q1 = ((qa // 2) // 512) * 512
        if q1 >= 512 and (qa - q1) >= 512:
            return (q1, qa - q1), (qb,)
    return (qa,), (qb,)


def attention_head_rows(local_rows: int, world_size: int) -> int:
    """Rows of a rank's prompt attention that run before the rest, else 0.

    The expert input of Half A leaves for the other ranks as soon as Half A's rows are
    through attention, WO, mHC and the router. Computing all rows of attention first
    delays that send by the whole of Half B, and past four ranks the work that should
    hide the transfer is too short: at eight ranks each layer of a 29k chunk waits for
    this input for about 1.5 ms. With this split Half B's attention hides most of it.

    Every row's attention, WO-A and WO-B read that row's inputs only, so the output bits
    do not depend on the split. Up to four ranks nothing changes.
    """
    if world_size <= 4 or local_rows < 2048:
        return 0
    return ab_ffn_split(local_rows)


def current_ab_ffn_state() -> tuple[int, object | None]:
    """Return ``(ab_split_q, wait_sh_b)`` for the active AB_FFN layer, else ``(0, None)``."""
    return _AB_FFN_STATE.get()


def _get_ab_scratch(
    device: torch.device,
    M: int,
    Qh: int,
    hidden: int,
    top_k: int,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor | int]:
    idx = device.index or 0
    entry = _AB_SCRATCH.get(idx)
    if (
        entry is None
        or int(entry["cap_M"]) < M
        or int(entry["cap_Qh"]) < Qh
        or int(entry["hidden"]) != hidden
        or int(entry["top_k"]) != top_k
        or entry["dtype"] != dtype
    ):
        cap_M = max(M, int(entry["cap_M"]) if entry is not None else 0)
        cap_Qh = max(Qh, int(entry["cap_Qh"]) if entry is not None else 0)
        entry = {
            "cap_M": cap_M,
            "cap_Qh": cap_Qh,
            "hidden": hidden,
            "top_k": top_k,
            "dtype": dtype,
            "y_half": torch.empty((cap_Qh, hidden), dtype=dtype, device=device),
            "val_half": torch.empty(
                (cap_Qh, hidden), dtype=torch.float8_e4m3fn, device=device
            ),
            "sf_half": torch.empty(
                (cap_Qh, hidden // 32), dtype=torch.uint8, device=device
            ),
            "val_all": torch.empty(
                (cap_M, hidden), dtype=torch.float8_e4m3fn, device=device
            ),
            "sf_all": torch.empty(
                (cap_M, hidden // 32), dtype=torch.uint8, device=device
            ),
            "rwts_all": torch.empty((cap_M, top_k), dtype=torch.float32, device=device),
            "ridx_all": torch.empty((cap_M, top_k), dtype=torch.int64, device=device),
            "shared_out": torch.empty((cap_M, hidden), dtype=dtype, device=device),
            "rows_stub": torch.empty((cap_M, hidden), dtype=dtype, device=device),
        }
        _AB_SCRATCH[idx] = entry
    return entry


def _get_ab_shb_event(device: torch.device) -> torch.cuda.Event:
    idx = device.index or 0
    ev = _AB_EVENTS.get(idx)
    if ev is None:
        with torch.cuda.device(device):
            ev = torch.cuda.Event()
        _AB_EVENTS[idx] = ev
    return ev


def _get_ab_bg_stream(device: torch.device) -> torch.cuda.Stream:
    """Normal-priority stream for overlapped Half-B shared_experts so its GEMM
    does not preempt main-stream moe_dispatch (unlike sp_prefill's high-priority
    RoCE side stream)."""
    idx = device.index or 0
    st = _AB_BG_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device, priority=0)
        _AB_BG_STREAMS[idx] = st
    return st


class _HalfSPRows:
    """View of one slice (Half A or Half B) of a rank's local SP rows for ``router.route_local``."""

    __slots__ = (
        "num_tokens",
        "world_size",
        "rank",
        "local_rows",
        "padded_rows",
        "start",
        "real_rows",
    )

    def __init__(
        self,
        num_tokens: int,
        world_size: int,
        rank: int,
        start: int,
        rows: int,
        padded_rows: int | None = None,
    ) -> None:
        self.num_tokens = num_tokens
        self.world_size = world_size
        self.rank = rank
        self.local_rows = rows
        self.padded_rows = num_tokens if padded_rows is None else padded_rows
        self.start = start
        self.real_rows = max(0, min(rows, num_tokens - start))

    def local_slice(self, x: torch.Tensor) -> torch.Tensor:
        """This sub-split's ``local_rows`` rows of a T-row tensor; pad rows are zero."""
        if x.shape[0] != self.num_tokens:
            raise ValueError(f"SP slice expects {self.num_tokens} rows, got {x.shape}")
        real = self.real_rows
        rows = x[self.start : self.start + real]
        if real == self.local_rows:
            return rows
        local = x.new_zeros((self.local_rows, *x.shape[1:]))
        if real:
            local[:real].copy_(rows)
        return local


def can_ab_ffn_sp(sp_rows, mhc_mod, ffn: nn.Module, residual: torch.Tensor) -> bool:
    """Whether this SP layer can run Half-A / Half-B overlapped FFN + DirectMesh AG."""
    if (
        sp_rows is None
        or sp_rows.world_size < 2
        or sp_rows.local_rows < 512
    ):
        return False
    if (
        not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.ndim != 3
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if getattr(ffn, "_zero_ffn_shard", False) or getattr(ffn, "use_mega_moe", False):
        return False
    if getattr(ffn, "_sp_local_shared_enabled", False):
        return False
    from . import sp_prefill

    mesh = sp_prefill._tp_direct_mesh()
    if mesh is None:
        return False
    experts = getattr(ffn, "experts", None)
    router = getattr(experts, "router", None)
    if not callable(getattr(router, "route_local", None)):
        return False
    se = getattr(experts, "_shared_experts", None)
    se_layer = getattr(se, "_layer", None) if se is not None else None
    if (
        se is None
        or se_layer is None
        or (
            getattr(se_layer, "_dsv41_lora_active", False)
            and getattr(
                getattr(se_layer, "_dsv41_lora_runtime", None), "step_active", False
            )
        )
        or getattr(se, "_deferred_input", None) is not None
        or getattr(se, "_output", [None])[getattr(se, "_output_idx", 0)] is not None
        or not hasattr(se_layer, "gate_up_proj")
        or not hasattr(se_layer, "down_proj")
        or getattr(se_layer.down_proj, "reduce_results", True)
    ):
        return False
    down = se_layer.down_proj
    if not (
        callable(getattr(getattr(down, "quant_method", None), "apply_into", None))
        and callable(getattr(se_layer.act_fn, "forward_mxfp8", None))
        and getattr(down, "tilelang_mxfp8_input", False)
    ):
        return False
    hidden = int(residual.shape[-1])
    qa = ab_ffn_split(sp_rows.local_rows)
    qb = sp_rows.local_rows - qa
    ma = sp_rows.world_size * max(qa, qb)
    top_k = int(router.top_k)
    # Verify the larger Half AllGather fits the DirectMesh cyclic AG arena cleanly.
    ag_bytes = (
        ((ma * hidden + 4095) & ~4095)
        + ((ma * (hidden // 32) + 4095) & ~4095)
        + ((ma * top_k * 4 + 4095) & ~4095)
        + ((ma * top_k * 8 + 4095) & ~4095)
    )
    if ag_bytes > mesh._ag_end // 2:
        return False
    return True


def run_ab_ffn_sp(
    sp_rows,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    attn_pre: torch.Tensor,
    mhc_mod,
    hc_ffn_fn: torch.Tensor,
    hc_ffn_scale: torch.Tensor,
    hc_ffn_base: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    ffn: nn.Module,
    input_ids: torch.Tensor | None,
    *,
    run_wob_half_b=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overlapped Half-A / Half-B FFN pipeline in pure TileLang + Zero-SM DirectMesh:
      1. Half A: mHC.post_pre -> route -> launch Zero-SM DirectMesh AG(A)
      2. Half B: [deferred WO-B(B)] -> mHC.post_pre -> route on main (hides AG(A)!)
      3. Enqueue Zero-SM DirectMesh AG(B) -> await AG(A) -> shared_experts(A) on main (hides AG(B)!)
      4. Await AG(B) -> launch shared_experts(B) on side overlapped with full-M TileLang
         MoE dispatch + W1/W3 + W2 -> await shared_experts(B) -> AB-remapped combine + RS.
    """
    from . import sp_prefill
    from spark_ds41.tilelang.gemm import scale_words
    from spark_ds41.tilelang.linear import MXFP8Rows, mxfp8_rows, provide_mxfp8
    from spark_ds41.tilelang.mhc import MULT
    from spark_ds41.tilelang.router import provide_routes
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExpertsOrder,
    )

    device = residual.device
    mesh = sp_prefill._tp_direct_mesh()
    assert mesh is not None
    M = sp_rows.padded_rows
    num_tokens = sp_rows.num_tokens
    local = sp_rows.local_rows
    world = sp_rows.world_size
    rank = sp_rows.rank
    Qa = ab_ffn_split(local)
    Qb = local - Qa
    Ma = world * Qa
    Mb = world * Qb
    hidden = int(residual.shape[-1])
    dtype = residual.dtype

    experts = ffn.experts
    router = experts.router
    se = experts._shared_experts
    se_layer = se._layer
    down = se_layer.down_proj
    down_apply_into = down.quant_method.apply_into
    forward_mxfp8 = se_layer.act_fn.forward_mxfp8
    top_k = int(router.top_k)

    residual_out = torch.empty((local, MULT, hidden), dtype=dtype, device=device)
    post_out = torch.empty((local, MULT), dtype=torch.float32, device=device)
    comb_out = torch.empty((local, MULT, MULT), dtype=torch.float32, device=device)
    ffn_pre = torch.empty((local, MULT), dtype=torch.float32, device=device)

    sc = _get_ab_scratch(device, M, max(Qa, Qb), hidden, top_k, dtype)
    y_a = sc["y_half"][:Qa]
    y_b = sc["y_half"][:Qb]
    shared_out = sc["shared_out"][:M]
    rows_stub = sc["rows_stub"][:M]

    # Zero-copy DirectMesh AB_FFN AllGather: allocate one contiguous (M, ...)
    # region inside DirectMesh's cyclic L2-cached UMA AG arena so mHC writes
    # directly into this rank's send slice (0 Memcpy DtoH for x_fp8/x_sf) and
    # Half A/B AllGather populates val_all/sf_all/rwts_all/ridx_all in place
    # (0 Memcpy HtoD before shared_experts and full-M MoE).
    sub_a, sub_b = ab_ffn_sub_splits(local)
    use_sub_pipe = len(sub_a) > 1 or len(sub_b) > 1
    sf_cols = 4 * scale_words(hidden)
    val_a_bytes = Ma * hidden
    sf_a_bytes = Ma * sf_cols
    rw_a_bytes = Ma * top_k * 4
    ri_a_bytes = Ma * top_k * 8
    val_alloc = (M * hidden + 4095) & ~4095
    sf_alloc = (M * sf_cols + 4095) & ~4095
    rw_alloc = (M * top_k * 4 + 4095) & ~4095
    ri_pad_rows = Qb if use_sub_pipe else 0
    ri_alloc = ((M + ri_pad_rows) * top_k * 8 + 4095) & ~4095
    total_zc_bytes = val_alloc + sf_alloc + rw_alloc + ri_alloc
    use_zero_copy_ag = (
        Qa > 0
        and Qb > 0
        and mxfp8_rows(Qa) == Qa
        and mxfp8_rows(Qb) == Qb
        and all(mxfp8_rows(q) == q for q in (*sub_a, *sub_b))
        and total_zc_bytes <= mesh.allgather_arena_bytes // 2
    )

    def _run_log_once() -> None:
        if not _AB_FFN_LOGGED:
            _AB_FFN_LOGGED.append(True)
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "[ab_ffn] active on SP prefill M=%d local=%d Qa=%d Qb=%d defer_wob=%s zero_copy_ag=%s",
                M,
                local,
                Qa,
                Qb,
                run_wob_half_b is not None,
                use_zero_copy_ag,
            )

    _run_log_once()
    main = torch.cuda.current_stream(device)
    side = _get_ab_bg_stream(device)
    ev_shb = _get_ab_shb_event(device)
    rank_start = rank * local

    if use_zero_copy_ag:
        base_off = mesh._alloc_ag_block(total_zc_bytes)
        off_val = base_off
        off_sf = off_val + val_alloc
        off_rw = off_sf + sf_alloc
        off_ri = off_rw + rw_alloc
        val_all = mesh.view(off_val, (M, hidden), torch.float8_e4m3fn)
        sf_all = mesh.view(off_sf, (M, sf_cols), torch.uint8)
        rwts_all = mesh.view(off_rw, (M, top_k), torch.float32)
        ridx_all = mesh.view(off_ri, (M, top_k), torch.int64)

        rw_row_bytes = top_k * 4
        ri_row_bytes = top_k * 8
        val_st_a = Qa * hidden
        sf_st_a = Qa * sf_cols
        rw_st_a = Qa * rw_row_bytes
        ri_st_a = Qa * ri_row_bytes
        val_st_b = Qb * hidden
        sf_st_b = Qb * sf_cols
        rw_st_b = Qb * rw_row_bytes
        ri_st_b = Qb * ri_row_bytes

        # 1. Half A sub-splits: 3-split pipelined mHC+route+AG (0 ms exposed AG, 1-call WO-B)
        waits_a = []
        off_a = 0
        for qk in sub_a:
            lo, hi = off_a, off_a + qk
            r0 = rank * Qa + off_a
            r1 = r0 + qk
            y_s = sc["y_half"][:qk]
            xq_s = MXFP8Rows(y_s, val_all[r0:r1], sf_all[r0:r1])
            mhc_mod.post_pre(
                x[lo:hi],
                residual[lo:hi],
                post_mix[lo:hi],
                res_mix[lo:hi],
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm_w,
                None if attn_pre is None else attn_pre[lo:hi],
                out_buffers=(
                    residual_out[lo:hi],
                    post_out[lo:hi],
                    comb_out[lo:hi],
                    y_s,
                    ffn_pre[lo:hi],
                    xq_s,
                ),
            )
            w_s, i_s = router.route_local(
                y_s,
                _HalfSPRows(num_tokens, world, rank, rank_start + lo, qk, padded_rows=M),
                input_ids=input_ids,
            )
            rwts_all[r0:r1].copy_(w_s, non_blocking=True)
            ridx_all[r0:r1].copy_(i_s, non_blocking=True)
            del w_s, i_s
            waits_a.append(
                mesh.allgather_async(
                    (
                        (off_val + off_a * hidden, off_val + off_a * hidden, qk * hidden, val_st_a),
                        (off_sf + off_a * sf_cols, off_sf + off_a * sf_cols, qk * sf_cols, sf_st_a),
                        (off_rw + off_a * rw_row_bytes, off_rw + off_a * rw_row_bytes, qk * rw_row_bytes, rw_st_a),
                        (off_ri + off_a * ri_row_bytes, off_ri + off_a * ri_row_bytes, qk * ri_row_bytes, ri_st_a),
                    ),
                    stream=main,
                )
            )
            off_a = hi

        # 2. Half B: overlaps final AG(A) slice; AG(B) hidden behind contiguous Shared(A)
        if run_wob_half_b is not None:
            run_wob_half_b()
        waits_b = []
        off_b = 0
        for qk in sub_b:
            lo, hi = Qa + off_b, Qa + off_b + qk
            r0 = Ma + rank * Qb + off_b
            r1 = r0 + qk
            y_s = sc["y_half"][:qk]
            xq_s = MXFP8Rows(y_s, val_all[r0:r1], sf_all[r0:r1])
            mhc_mod.post_pre(
                x[lo:hi],
                residual[lo:hi],
                post_mix[lo:hi],
                res_mix[lo:hi],
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm_w,
                None if attn_pre is None else attn_pre[lo:hi],
                out_buffers=(
                    residual_out[lo:hi],
                    post_out[lo:hi],
                    comb_out[lo:hi],
                    y_s,
                    ffn_pre[lo:hi],
                    xq_s,
                ),
            )
            w_s, i_s = router.route_local(
                y_s,
                _HalfSPRows(num_tokens, world, rank, rank_start + lo, qk, padded_rows=M),
                input_ids=input_ids,
            )
            rwts_all[r0:r1].copy_(w_s, non_blocking=True)
            ridx_all[r0:r1].copy_(i_s, non_blocking=True)
            del w_s, i_s
            waits_b.append(
                mesh.allgather_async(
                    (
                        (off_val + val_a_bytes + off_b * hidden, off_val + val_a_bytes + off_b * hidden, qk * hidden, val_st_b),
                        (off_sf + sf_a_bytes + off_b * sf_cols, off_sf + sf_a_bytes + off_b * sf_cols, qk * sf_cols, sf_st_b),
                        (off_rw + rw_a_bytes + off_b * rw_row_bytes, off_rw + rw_a_bytes + off_b * rw_row_bytes, qk * rw_row_bytes, rw_st_b),
                        (off_ri + ri_a_bytes + off_b * ri_row_bytes, off_ri + ri_a_bytes + off_b * ri_row_bytes, qk * ri_row_bytes, ri_st_b),
                    ),
                    stream=main,
                )
            )
            off_b += qk

        # 3. Await AG(A) -> zero-copy shared_experts(Half A) on main (hides AG(B))
        for w_ag in waits_a:
            w_ag(main)
        sub_q_a = MXFP8Rows(rows_stub[:Ma], val_all[:Ma], sf_all[:Ma])
        with provide_mxfp8(sub_q_a):
            gate_up_a, _ = se_layer.gate_up_proj(sub_q_a.rows)
            act_q_a = forward_mxfp8(gate_up_a)
            del gate_up_a
            with provide_mxfp8(act_q_a):
                down_apply_into(down, act_q_a.rows, shared_out[:Ma])
            del act_q_a
        del sub_q_a

        # 4. Await AG(B) -> zero-copy shared_experts(Half B) on side overlapped with full-M MoE
        for w_ag in waits_b:
            w_ag(main)
    else:
        val_a = sc["val_half"][:Qa]
        sf_a = sc["sf_half"][:Qa]
        val_b = sc["val_half"][:Qb]
        sf_b = sc["sf_half"][:Qb]
        val_all = sc["val_all"][:M]
        sf_all = sc["sf_all"][:M]
        rwts_all = sc["rwts_all"][:M]
        ridx_all = sc["ridx_all"][:M]
        xq_a = MXFP8Rows(y_a, val_a, sf_a)
        xq_b = MXFP8Rows(y_b, val_b, sf_b)

        # 1. Half A: TileLang mHC.post_pre + route -> launch Zero-SM DirectMesh AG(A)
        mhc_mod.post_pre(
            x[:Qa],
            residual[:Qa],
            post_mix[:Qa],
            res_mix[:Qa],
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            ffn_norm_w,
            None if attn_pre is None else attn_pre[:Qa],
            out_buffers=(
                residual_out[:Qa],
                post_out[:Qa],
                comb_out[:Qa],
                y_a,
                ffn_pre[:Qa],
                xq_a,
            ),
        )
        w_a, i_a = router.route_local(
            y_a,
            _HalfSPRows(num_tokens, world, rank, rank_start, Qa, padded_rows=M),
            input_ids=input_ids,
        )
        outs_a, wait_ag_a = mesh.allgather_many_async(
            (val_a, sf_a, w_a, i_a), out_rows=(Ma, Ma, Ma, Ma), stream=main
        )

        # 2. Half B: [deferred WO-B(B)] + TileLang mHC.post_pre + route on main (hides AG(A)!)
        if run_wob_half_b is not None:
            run_wob_half_b()
        mhc_mod.post_pre(
            x[Qa:local],
            residual[Qa:local],
            post_mix[Qa:local],
            res_mix[Qa:local],
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            ffn_norm_w,
            None if attn_pre is None else attn_pre[Qa:local],
            out_buffers=(
                residual_out[Qa:local],
                post_out[Qa:local],
                comb_out[Qa:local],
                y_b,
                ffn_pre[Qa:local],
                xq_b,
            ),
        )
        w_b, i_b = router.route_local(
            y_b,
            _HalfSPRows(num_tokens, world, rank, rank_start + Qa, Qb, padded_rows=M),
            input_ids=input_ids,
        )
        outs_b, wait_ag_b = mesh.allgather_many_async(
            (val_b, sf_b, w_b, i_b), out_rows=(Mb, Mb, Mb, Mb), stream=main
        )

        # 3. Await AG(A) -> copy to contiguous AB buffer -> shared_experts(Half A) on main (hides AG(B)!)
        wait_ag_a(main)
        val_all[:Ma].copy_(outs_a[0], non_blocking=True)
        sf_all[:Ma].copy_(outs_a[1], non_blocking=True)
        rwts_all[:Ma].copy_(outs_a[2], non_blocking=True)
        ridx_all[:Ma].copy_(outs_a[3], non_blocking=True)
        del outs_a, w_a, i_a

        sub_q_a = MXFP8Rows(rows_stub[:Ma], val_all[:Ma], sf_all[:Ma])
        with provide_mxfp8(sub_q_a):
            gate_up_a, _ = se_layer.gate_up_proj(sub_q_a.rows)
            act_q_a = forward_mxfp8(gate_up_a)
            del gate_up_a
            with provide_mxfp8(act_q_a):
                down_apply_into(down, act_q_a.rows, shared_out[:Ma])
            del act_q_a
        del sub_q_a

        # 4. Await AG(B) -> copy to AB buffer -> shared_experts(Half B) on side overlapped with full-M MoE!
        wait_ag_b(main)
        val_all[Ma:M].copy_(outs_b[0], non_blocking=True)
        sf_all[Ma:M].copy_(outs_b[1], non_blocking=True)
        rwts_all[Ma:M].copy_(outs_b[2], non_blocking=True)
        ridx_all[Ma:M].copy_(outs_b[3], non_blocking=True)
        del outs_b, w_b, i_b

    side.wait_stream(main)
    held_sh_b: list = []
    with torch.cuda.stream(side):
        sub_q_b = MXFP8Rows(rows_stub[Ma:M], val_all[Ma:M], sf_all[Ma:M])
        with provide_mxfp8(sub_q_b):
            gate_up_b, _ = se_layer.gate_up_proj(sub_q_b.rows)
            act_q_b = forward_mxfp8(gate_up_b)
            with provide_mxfp8(act_q_b):
                down_apply_into(down, act_q_b.rows, shared_out[Ma:M])
        held_sh_b.extend((gate_up_b, act_q_b, sub_q_b))
        ev_shb.record(side)

    sh_b_waited = False

    def _wait_sh_b() -> None:
        nonlocal sh_b_waited
        if not sh_b_waited:
            sh_b_waited = True
            main.wait_event(ev_shb)
            held_sh_b.clear()

    gathered_q = MXFP8Rows(rows_stub, val_all, sf_all)
    orig_se_forward = se.forward
    orig_se_order = se._determine_shared_experts_order

    def _precomputed_se_order(hidden_states_in: torch.Tensor):
        if hidden_states_in is rows_stub:
            return SharedExpertsOrder.NO_OVERLAP
        return orig_se_order(hidden_states_in)

    def _precomputed_se_forward(shared_experts_input: torch.Tensor, order):
        if (
            shared_experts_input is rows_stub
            and order == SharedExpertsOrder.NO_OVERLAP
        ):
            se._output[se._output_idx] = shared_out
            return None
        return orig_se_forward(shared_experts_input, order)

    se._determine_shared_experts_order = _precomputed_se_order
    se.forward = _precomputed_se_forward
    ab_tok = _AB_FFN_STATE.set((Qa, _wait_sh_b))
    try:
        with (
            sp_prefill.activate(sp_rows),
            provide_mxfp8(gathered_q),
            provide_routes(rows_stub, rwts_all, ridx_all),
        ):
            x_out = ffn(
                rows_stub,
                input_ids,
                reduce_scatter_rows=sp_rows.padded_rows,
            )
    finally:
        _AB_FFN_STATE.reset(ab_tok)
        _wait_sh_b()
        se.forward = orig_se_forward
        se._determine_shared_experts_order = orig_se_order

    if sp_rows.unreduced and x_out.ndim in (3, 4):
        x_out = sp_prefill.unreduced_parts(x_out)
    return x_out, residual_out, post_out, comb_out, ffn_pre


def linear_method():
    """Method for an unquantized (BF16) projection."""
    from spark_ds41.tilelang.linear import TileLangLinearMethod

    return TileLangLinearMethod()


def block_fp8_linear_method(quant_config):
    """Method for a checkpoint block-32 FP8 projection."""
    from spark_ds41.tilelang.linear import TileLangFP8LinearMethod

    return TileLangFP8LinearMethod(quant_config)


def embedding_method():
    from spark_ds41.tilelang.embedding import TileLangEmbeddingMethod

    return TileLangEmbeddingMethod()


def moe_output_dtype() -> torch.dtype:
    """The routed experts' output. FP32 keeps the routes' combined sum unrounded,
    so the rank's partial (shared expert added in FP32) rounds once before the
    cross-rank sum, as DeepSeek's row-parallel linears round theirs."""
    return torch.float32


def shared_expert_activation(
    act_fn: nn.Module, width: int, *, mxfp8_output: bool = False
) -> nn.Module:
    """The shared expert's clamped SwiGLU on ``width``-wide gate and up halves,
    at the reference's FP32 product (one BF16 rounding) where vLLM's rounds
    ``silu(gate)`` first."""
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    if isinstance(act_fn, SiluAndMulWithClamp):
        from spark_ds41.tilelang.activation import SiluAndMulClampFP32

        return SiluAndMulClampFP32(
            act_fn.swiglu_limit, width, mxfp8_output=mxfp8_output
        )
    return act_fn


def moe_router_class():
    """Router class for the MoE layers."""
    from spark_ds41.tilelang.router import TileLangGateRouter

    return TileLangGateRouter


def mhc(config) -> nn.Module:
    """A decoder layer's lagged mHC: pre, post_pre, post and collapse."""
    from spark_ds41.tilelang.mhc import TileLangMHC

    return TileLangMHC(config)


def async_sinkhorn(enabled: bool = True) -> contextlib.AbstractContextManager:
    """Split mHC finalize into critical-path norm and off-critical-path Sinkhorn."""
    if not enabled:
        return contextlib.nullcontext()
    from spark_ds41.tilelang.mhc import async_sinkhorn as _async_sinkhorn

    return _async_sinkhorn(True)


def wait_sinkhorn(device: torch.device | None = None) -> None:
    """Join any pending async mHC Sinkhorn launch onto the current stream."""
    from spark_ds41.tilelang.mhc import wait_sinkhorn as _wait_sinkhorn

    _wait_sinkhorn(device)


def cast_mxfp8(rows: torch.Tensor):
    """The MXFP8 cast of rows regrouped after their producer (``linear.MXFP8Rows``),
    for projections that read their input's cast."""
    from spark_ds41.tilelang.linear import cast_mxfp8

    return cast_mxfp8(rows)


def slice_mxfp8(rows, first: int, last: int):
    """Rows ``[first, last)`` of ``rows`` (``linear.MXFP8Rows``) for a split consumer."""
    if rows is None:
        return None
    from spark_ds41.tilelang.linear import slice_mxfp8

    return slice_mxfp8(rows, first, last)


def mxfp8_inputs(rows) -> contextlib.AbstractContextManager:
    """Hand a sublayer's projections their input's MXFP8 cast (``linear.MXFP8Rows``,
    from the mHC entry or ``cast_mxfp8``) for the calls inside; nothing for None
    (the model tests' mHC stand-ins return no cast)."""
    if rows is None:
        return contextlib.nullcontext()
    from spark_ds41.tilelang.linear import provide_mxfp8

    return provide_mxfp8(rows)


def try_provided_mxfp8(rows: torch.Tensor):
    """The handed-over MXFP8 cast of ``rows`` if active, else None."""
    from spark_ds41.tilelang.linear import try_provided_mxfp8

    return try_provided_mxfp8(rows)


@contextlib.contextmanager
def sp_moe_inputs(
    sp_rows,
    x: torch.Tensor,
    x_q,
    ffn: nn.Module,
    input_ids: torch.Tensor | None,
):
    """Route local rows and gather their producer's MXFP8 cast with the routes.

    The mHC entry supplies the cast and the TileLang MoE router supplies
    ``route_local``. Missing either is an invalid serving contract, rather than
    a request to gather BF16 rows or route the whole gathered batch again.
    """
    if x_q is None:
        raise ValueError("DS4.1 SP MoE requires producer-provided MXFP8 rows")
    router = getattr(getattr(ffn, "experts", None), "router", None)
    route_local = getattr(router, "route_local", None)
    if not callable(route_local):
        raise ValueError("DS4.1 SP MoE requires a router with route_local")

    from . import moe as moe_mod
    from spark_ds41.tilelang.linear import provide_mxfp8
    from spark_ds41.tilelang.router import provide_routes

    shared_mod = getattr(ffn, "shared_experts", None)
    use_local_shared = bool(
        getattr(sp_rows, "unreduced", False)
        and shared_mod is not None
        and getattr(shared_mod, "has_sp_local_weights", False)
        and not getattr(ffn, "_zero_ffn_shard", False)
    )
    local_shared = None
    can_async = hasattr(
        sp_rows, "can_gather_mxfp8_async"
    ) and sp_rows.can_gather_mxfp8_async(x_q.rows.device)
    if can_async:
        (gathered_q,), wait_xq = sp_rows.gather_mxfp8_async(x_q)
        weights, ids = route_local(x, sp_rows, input_ids=input_ids)
        # Enqueue route gather before waiting for x_q so all_gather(weights, ids)
        # runs on _side_stream while local shared_experts runs on the compute stream.
        (weights, ids), wait_routes = sp_rows.gather_many_async(weights, ids)
        if use_local_shared:
            local_shared = shared_mod.forward_sp_local(
                x_q, sp_rows.real_rows, sp_rows.local_rows
            )
        wait_xq()
    else:
        weights, ids = route_local(x, sp_rows, input_ids=input_ids)
        gathered_q, weights, ids = sp_rows.gather_mxfp8(x_q, weights, ids)
        wait_routes = None
        if use_local_shared:
            local_shared = shared_mod.forward_sp_local(
                x_q, sp_rows.real_rows, sp_rows.local_rows
            )
    if use_local_shared and local_shared is not None:
        shared_mod._pending_sp_addend = local_shared
    shared_ctx = (
        moe_mod.provide_local_sp_shared(
            shared_mod,
            local_shared,
            sp_rows.start,
            sp_rows.start + sp_rows.real_rows,
        )
        if use_local_shared and local_shared is not None
        else contextlib.nullcontext()
    )
    try:
        with (
            provide_mxfp8(gathered_q),
            provide_routes(gathered_q.rows, weights, ids, wait=wait_routes),
            shared_ctx,
        ):
            yield gathered_q.rows
    except BaseException:
        if use_local_shared and shared_mod is not None:
            shared_mod._pending_sp_addend = None
        raise



def rms_norm(hidden_size: int, eps: float = 1e-6) -> nn.Module:
    from spark_ds41.tilelang.norm import TileLangRMSNorm

    return TileLangRMSNorm(hidden_size, eps)


def is_native_linear_method(method) -> bool:
    from spark_ds41.tilelang.linear import TileLangFP8LinearMethod, TileLangLinearMethod

    return isinstance(method, (TileLangFP8LinearMethod, TileLangLinearMethod))


def dspark_confidence_head(hidden_size: int, markov_rank: int, prefix: str):
    """DSpark's acceptance-confidence head over the drafter's head hidden and the
    Markov embedding of the token before each draft."""
    from spark_ds41.tilelang.confidence import TileLangConfidenceHead

    return TileLangConfidenceHead(hidden_size, markov_rank, prefix=prefix)
