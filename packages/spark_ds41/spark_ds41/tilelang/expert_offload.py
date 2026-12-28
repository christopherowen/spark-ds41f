# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TileLang helper kernels for zero-copy MoE expert slot offloading:
128-bit vectorized route scatter and fused router lookahead top-k."""

# No `from __future__ import annotations`: TileLang inspects prim_func type
# annotations eagerly.
from typing import Any

import torch

from spark_ds41.tilelang import prepare
from vllm.tilelang_utils import T, tilelang

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    "tl.if_stmt_binding_inline_replayable_binds": False,
}

_DTYPES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}


def _kernel(factory: Any, *key: Any) -> Any:
    kernel = _KERNELS.get((id(factory), key))
    if kernel is None:
        kernel = _KERNELS[(id(factory), key)] = factory(*key)
    return kernel


@tilelang.jit(pass_configs=_PASS)
def copy_valid_routes_kernel(dtype: str = "bfloat16"):
    """Scatter valid per-route rows ``y_src[route_pos[r]]`` into ``y_dst[r]``
    when ``route_pos[r] >= 0``, using 128-bit vector loads/stores when aligned."""
    src_rows, dst_rows, n_elem, hidden = T.dynamic(
        "src_rows, dst_rows, n_elem, hidden"
    )
    vec = 8 if dtype in ("bfloat16", "float16") else 4

    @T.prim_func
    def copy_valid_routes(
        y_src: T.Tensor((src_rows, hidden), dtype),
        route_pos: T.Tensor((n_elem,), T.int32),
        y_dst: T.Tensor((dst_rows, hidden), dtype),
        aligned: T.int32,
    ):
        with T.Kernel(n_elem, threads=256) as r:
            tx = T.get_thread_binding()
            pos = route_pos[r]
            if pos >= 0:
                if aligned != 0:
                    # Four vectors are read before the first is stored: a load after a store
                    # waits for L2 behind the load before that store.
                    step = 256 * vec
                    for col in T.serial(tx * vec, hidden, 4 * step):
                        piece0 = T.ldg128(y_src[pos, col])
                        piece1 = T.ldg128(y_src[pos, col + step], pred=col + step < hidden)
                        piece2 = T.ldg128(
                            y_src[pos, col + 2 * step], pred=col + 2 * step < hidden
                        )
                        piece3 = T.ldg128(
                            y_src[pos, col + 3 * step], pred=col + 3 * step < hidden
                        )
                        T.stg128(y_dst[r, col], piece0)
                        if col + step < hidden:
                            T.stg128(y_dst[r, col + step], piece1)
                        if col + 2 * step < hidden:
                            T.stg128(y_dst[r, col + 2 * step], piece2)
                        if col + 3 * step < hidden:
                            T.stg128(y_dst[r, col + 3 * step], piece3)
                else:
                    for col in T.serial(tx, hidden, 256):
                        y_dst[r, col] = y_src[pos, col]

    return copy_valid_routes


@tilelang.jit(pass_configs=_PASS)
def router_lookahead_topk_kernel(logits_dtype: str, top_k: int):
    """Fused ``sqrt(softplus(z)) + bias`` top-k expert selection for cross-layer
    router lookahead (up to 1024 experts per row)."""
    rows, num_experts, stride_lr = T.dynamic("rows, num_experts, stride_lr")
    bias_len = T.dynamic("bias_len")
    out_rows = T.dynamic("out_rows")

    @T.prim_func
    def router_lookahead_topk(
        logits: T.StridedTensor((rows, num_experts), (stride_lr, 1), logits_dtype),
        bias: T.Tensor((bias_len,), T.float32),
        out_topk: T.Tensor((out_rows, top_k), T.int32),
        has_bias: T.int32,
    ):
        with T.Kernel(rows, threads=256) as r:
            tx = T.get_thread_binding()
            s_val = T.alloc_shared((256,), T.float32)
            s_idx = T.alloc_shared((256,), T.int32)
            sc_loc = T.alloc_local((4,), T.float32)

            for i in T.unroll(4):
                col = tx + i * 256
                if col < num_experts:
                    z = T.cast(logits[r, col], T.float32)
                    sp = T.if_then_else(
                        z > T.float32(20.0),
                        z,
                        T.log(T.float32(1.0) + T.exp(z)),
                    )
                    sc = T.alloc_var(
                        T.float32, init=T.sqrt(T.max(sp, T.float32(0.0)))
                    )
                    if has_bias != 0:
                        sc = sc + bias[col]
                    sc_loc[i] = sc
                else:
                    sc_loc[i] = T.float32(-1e30)

            for k_idx in T.unroll(top_k):
                best_v = T.alloc_var(T.float32, init=sc_loc[0])
                best_i = T.alloc_var(T.int32, init=tx)
                for i in T.unroll(3):
                    cand_v = sc_loc[i + 1]
                    cand_i = tx + (i + 1) * 256
                    if (cand_v > best_v) | ((cand_v == best_v) & (cand_i < best_i)):
                        best_v = cand_v
                        best_i = cand_i
                # Within a warp the best goes through registers, without a barrier a stage.
                for stride in (16, 8, 4, 2, 1):
                    lane_v = T.shfl_xor(best_v, stride)
                    lane_i = T.shfl_xor(best_i, stride)
                    if (lane_v > best_v) | ((lane_v == best_v) & (lane_i < best_i)):
                        best_v = lane_v
                        best_i = lane_i
                s_val[tx] = best_v
                s_idx[tx] = best_i
                T.sync_threads()

                for stride in (128, 64, 32):
                    if tx < stride:
                        ov = s_val[tx + stride]
                        oi = s_idx[tx + stride]
                        cv = s_val[tx]
                        ci = s_idx[tx]
                        if (ov > cv) | ((ov == cv) & (oi < ci)):
                            s_val[tx] = ov
                            s_idx[tx] = oi
                    T.sync_threads()

                chosen = s_idx[0]
                if tx == 0:
                    out_topk[r, k_idx] = chosen
                for i in T.unroll(4):
                    if (tx + i * 256) == chosen:
                        sc_loc[i] = T.float32(-1e30)
                T.sync_threads()

    return router_lookahead_topk


def copy_valid_routes(
    y_src: torch.Tensor,
    route_pos: torch.Tensor,
    y_dst: torch.Tensor,
    hidden: int,
) -> None:
    n_elem = int(route_pos.numel())
    if n_elem <= 0:
        return
    src_2d = y_src.reshape(-1, hidden)
    dst_2d = y_dst.reshape(-1, hidden)
    pos_1d = route_pos.reshape(-1)
    if not src_2d.is_contiguous():
        src_2d = src_2d.contiguous()
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    if not dst_2d.is_contiguous():
        raise ValueError("y_dst must be contiguous")
    vec = 16 // src_2d.element_size()
    aligned = (
        1
        if (
            hidden % vec == 0
            and src_2d.data_ptr() % 16 == 0
            and dst_2d.data_ptr() % 16 == 0
        )
        else 0
    )
    _kernel(copy_valid_routes_kernel, _DTYPES[src_2d.dtype])(
        src_2d,
        pos_1d,
        dst_2d,
        aligned,
    )


def router_lookahead_topk(
    logits: torch.Tensor,
    bias_f32_1d: torch.Tensor | None,
    out_topk: torch.Tensor,
    top_k: int,
) -> None:
    rows = int(logits.shape[0])
    if rows <= 0:
        return
    dummy_bias = out_topk.view(-1).view(torch.float32)
    _kernel(router_lookahead_topk_kernel, _DTYPES[logits.dtype], int(top_k))(
        logits,
        bias_f32_1d if bias_f32_1d is not None else dummy_bias,
        out_topk,
        1 if bias_f32_1d is not None else 0,
    )


def expert_offload_calls(
    top_ks: tuple[int, ...] = (6, 8),
) -> list[prepare.TileLangCall]:
    calls: list[prepare.TileLangCall] = [
        prepare.call(copy_valid_routes_kernel, "bfloat16"),
    ]
    for dt in ("bfloat16", "float32"):
        for k in dict.fromkeys(top_ks):
            if 1 <= k <= 8:
                calls.append(prepare.call(router_lookahead_topk_kernel, dt, int(k)))
    return calls
