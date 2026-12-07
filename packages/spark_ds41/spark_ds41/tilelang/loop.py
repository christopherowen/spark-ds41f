# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native TileLang kernels for DeepSeek-V4.1 recurrent-depth loop execution:
block-32 MXFP8 dequantization (with OCP UE8M0 0xFF and E4M3 NaN guards),
overflow-safe WorkspaceEntry RMS normalization and residual combination, and
gain-bounded LoopCD-Hidden contrastive extrapolation."""

from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import prepare

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

_DTYPES: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}


def _kernel(factory: Any, *key: Any) -> Any:
    kernel = _KERNELS.get((id(factory), key))
    if kernel is None:
        kernel = _KERNELS[(id(factory), key)] = factory(*key)
    return kernel


_MXFP8_HEADER = """
#include <cuda_fp8.h>
__device__ __forceinline__ float ds41_e4m3_to_f32_clean(unsigned char raw) {
  if ((raw & 0x7Fu) == 0x7Fu) {
    return 0.0f;
  }
  __nv_fp8_e4m3 v;
  *reinterpret_cast<unsigned char*>(&v) = raw;
  return static_cast<float>(v);
}
__device__ __forceinline__ float ds41_ue8m0_to_f32_clamped(unsigned char e) {
  unsigned int clamped = (e > 254u) ? 254u : static_cast<unsigned int>(e);
  unsigned int bits = (clamped == 0u) ? 0x00400000u : (clamped << 23);
  return __uint_as_float(bits);
}
"""


@tilelang.jit(pass_configs=_PASS)
def loop_dequant_mxfp8_kernel():
    rows, k, n_blocks = T.dynamic("rows, k, n_blocks")
    val_stride, scale_stride = T.dynamic("val_stride, scale_stride", "int64")
    threads = 128

    @T.prim_func
    def dequant_mxfp8(
        values: T.StridedTensor((rows, k), (val_stride, 1), T.uint8),
        scales: T.StridedTensor((rows, n_blocks), (scale_stride, 1), T.uint8),
        out: T.Tensor((rows, k), T.float32),
    ):
        with T.Kernel(T.ceildiv(k, threads), rows, threads=threads) as (bx, row):
            T.import_source(_MXFP8_HEADER)
            tx = T.get_thread_binding()
            col = bx * threads + tx
            if col < k:
                blk = col // 32
                s = T.call_extern(
                    "float32", "ds41_ue8m0_to_f32_clamped", scales[row, blk]
                )
                v = T.call_extern("float32", "ds41_e4m3_to_f32_clean", values[row, col])
                out[row, col] = v * s

    return dequant_mxfp8


@T.macro
def _block_reduce_max(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = T.max(smem[tx], smem[tx + stride])
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@T.macro
def _block_reduce_sum(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = smem[tx] + smem[tx + stride]
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@tilelang.jit(pass_configs=_PASS)
def loop_entry_norm_cat_kernel(dtype: str, hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def entry_norm_cat(
        anchor: T.Tensor((rows, hidden), dtype),
        state: T.Tensor((rows, hidden), dtype),
        pair: T.Tensor((rows, 2 * hidden), T.float32),
        s_scale: T.Tensor((rows,), T.float32),
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((threads,), T.float32)
            af = T.alloc_local((per_thread,), T.float32)
            sf = T.alloc_local((per_thread,), T.float32)

            max_a = T.alloc_var(T.float32, init=0.0)
            max_s = T.alloc_var(T.float32, init=0.0)
            sum_a2 = T.alloc_var(T.float32, init=0.0)
            sum_s2 = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    a_val = T.cast(anchor[row, c], T.float32)
                    s_val = T.cast(state[row, c], T.float32)
                    af[i] = a_val
                    sf[i] = s_val
                    max_a = T.max(max_a, T.abs(a_val))
                    max_s = T.max(max_s, T.abs(s_val))
                    sum_a2 += a_val * a_val
                    sum_s2 += s_val * s_val
                else:
                    af[i] = 0.0
                    sf[i] = 0.0

            peak_a = _block_reduce_max(max_a, smem, tx, threads)
            rms_a = T.alloc_var(T.float32)
            if T.isfinite(peak_a) and peak_a > 1.0e18:
                sa_scaled = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qa = af[i] / peak_a
                        sa_scaled += qa * qa
                rms_a = peak_a * T.sqrt(
                    _block_reduce_sum(sa_scaled, smem, tx, threads) * inv_d
                )
            else:
                rms_a = T.sqrt(
                    _block_reduce_sum(sum_a2, smem, tx, threads) * inv_d + eps
                )

            peak_s = _block_reduce_max(max_s, smem, tx, threads)
            rms_s = T.alloc_var(T.float32)
            if T.isfinite(peak_s) and peak_s > 1.0e18:
                ss_scaled = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qs = sf[i] / peak_s
                        ss_scaled += qs * qs
                rms_s = peak_s * T.sqrt(
                    _block_reduce_sum(ss_scaled, smem, tx, threads) * inv_d
                )
            else:
                rms_s = T.sqrt(
                    _block_reduce_sum(sum_s2, smem, tx, threads) * inv_d + eps
                )

            sum_ns2 = T.alloc_var(T.float32, init=0.0)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    ns_v = sf[i] / rms_s
                    na_v = af[i] / rms_a
                    ns_clean = T.if_then_else(T.isfinite(ns_v), ns_v, 0.0)
                    na_clean = T.if_then_else(T.isfinite(na_v), na_v, 0.0)
                    sum_ns2 += ns_clean * ns_clean
                    pair[row, c] = ns_clean
                    pair[row, hidden + c] = na_clean

            rms_ns = T.sqrt(
                _block_reduce_sum(sum_ns2, smem, tx, threads) * inv_d + eps
            )
            if tx == 0:
                s_scale[row] = rms_a / rms_ns

    return entry_norm_cat


@tilelang.jit(pass_configs=_PASS)
def loop_entry_combine_kernel(dtype: str, hidden: int):
    rows, hc = T.dynamic("rows, hc")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)

    @T.prim_func
    def entry_combine(
        anchor: T.Tensor((rows, hidden), dtype),
        pair: T.Tensor((rows, 2 * hidden), T.float32),
        s_scale: T.Tensor((rows,), T.float32),
        gs: T.Tensor((hc, hidden), T.float32),
        gm: T.Tensor((hc, hidden), T.float32),
        delta: T.Tensor((rows, hidden), T.float32),
        out: T.Tensor((rows, hidden), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            h = row % hc
            scale = s_scale[row]
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    af = T.cast(anchor[row, c], T.float32)
                    ns = pair[row, c]
                    s_hat_raw = ns * scale
                    s_hat = T.if_then_else(T.isfinite(s_hat_raw), s_hat_raw, af)
                    dl_raw = delta[row, c]
                    dl = T.if_then_else(T.isfinite(dl_raw), dl_raw, 0.0)
                    res = af + T.tanh(gs[h, c]) * (s_hat - af) + gm[h, c] * dl
                    out[row, c] = T.cast(
                        T.if_then_else(T.isfinite(res), res, af), dtype
                    )

    return entry_combine


@tilelang.jit(pass_configs=_PASS)
def loop_cd_kernel(dtype: str, hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def loop_cd_fn(
        final_t: T.Tensor((rows, hidden), dtype),
        ref_t: T.Tensor((rows, hidden), dtype),
        out: T.Tensor((rows, hidden), dtype),
        omega: T.float32,
        max_gain: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((threads,), T.float32)
            mf = T.alloc_local((per_thread,), T.float32)
            pushed = T.alloc_local((per_thread,), T.float32)

            max_m = T.alloc_var(T.float32, init=0.0)
            max_p = T.alloc_var(T.float32, init=0.0)
            sum_m2 = T.alloc_var(T.float32, init=0.0)
            sum_p2 = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    m_v = T.cast(final_t[row, c], T.float32)
                    r_v = T.cast(ref_t[row, c], T.float32)
                    p_v = m_v + omega * (m_v - r_v)
                    mf[i] = m_v
                    pushed[i] = p_v
                    max_m = T.max(max_m, T.abs(m_v))
                    max_p = T.max(max_p, T.abs(p_v))
                    sum_m2 += m_v * m_v
                    sum_p2 += p_v * p_v
                else:
                    mf[i] = 0.0
                    pushed[i] = 0.0

            peak_m = _block_reduce_max(max_m, smem, tx, threads)
            rms_m = T.alloc_var(T.float32)
            if T.isfinite(peak_m) and peak_m > 1.0e18:
                sm_sc = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qm = mf[i] / peak_m
                        sm_sc += qm * qm
                rms_m = peak_m * T.sqrt(
                    _block_reduce_sum(sm_sc, smem, tx, threads) * inv_d
                )
            else:
                rms_m = T.sqrt(
                    _block_reduce_sum(sum_m2, smem, tx, threads) * inv_d + eps
                )

            peak_p = _block_reduce_max(max_p, smem, tx, threads)
            rms_p = T.alloc_var(T.float32)
            if T.isfinite(peak_p) and peak_p > 1.0e18:
                sp_sc = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qp = pushed[i] / peak_p
                        sp_sc += qp * qp
                rms_p = peak_p * T.sqrt(
                    _block_reduce_sum(sp_sc, smem, tx, threads) * inv_d
                )
            else:
                rms_p = T.sqrt(
                    _block_reduce_sum(sum_p2, smem, tx, threads) * inv_d + eps
                )

            gain = T.min(rms_m / rms_p, max_gain)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    res = pushed[i] * gain
                    out[row, c] = T.cast(
                        T.if_then_else(T.isfinite(res), res, mf[i]), dtype
                    )

    return loop_cd_fn


def dequant_mxfp8_f32_cuda(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    k = values.shape[1]
    n_blocks = k // 32
    out = torch.empty((rows, k), dtype=torch.float32, device=values.device)
    if rows == 0:
        return out
    val_u8 = values[:rows].view(torch.uint8)
    if val_u8.stride(-1) != 1:
        val_u8 = val_u8.contiguous()
    sc_u8 = scales[:rows, :n_blocks].view(torch.uint8)
    if sc_u8.stride(-1) != 1:
        sc_u8 = sc_u8.contiguous()
    _kernel(loop_dequant_mxfp8_kernel)(val_u8, sc_u8, out)
    return out


def entry_apply_chunk_cuda(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    t, hc, d = anchor.shape
    rows = t * hc
    if rows == 0:
        return anchor.clone()
    dtype_name = _DTYPES[anchor.dtype]
    ac = anchor.contiguous().view(rows, d)
    sc = s.to(dtype=anchor.dtype).contiguous().view(rows, d)
    pair = torch.empty((rows, 2 * d), dtype=torch.float32, device=anchor.device)
    s_scale = torch.empty((rows,), dtype=torch.float32, device=anchor.device)
    _kernel(loop_entry_norm_cat_kernel, dtype_name, d)(ac, sc, pair, s_scale, float(eps))
    delta = torch.matmul(torch.matmul(pair, a), b)
    out = torch.empty_like(ac)
    _kernel(loop_entry_combine_kernel, dtype_name, d)(
        ac,
        pair,
        s_scale,
        gs.contiguous(),
        gm.contiguous(),
        delta.contiguous(),
        out,
    )
    return out.view(t, hc, d)


def loop_cd_cuda(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    max_gain: float,
    eps: float,
) -> torch.Tensor:
    t, hc, d = final.shape
    rows = t * hc
    if rows == 0:
        return final.clone()
    dtype_name = _DTYPES[final.dtype]
    fc = final.contiguous().view(rows, d)
    rc = ref.to(dtype=final.dtype).contiguous().view(rows, d)
    out = torch.empty_like(fc)
    _kernel(loop_cd_kernel, dtype_name, d)(
        fc, rc, out, float(omega), float(max_gain), float(eps)
    )
    return out.view(t, hc, d)


def kernel_calls(hidden_size: int) -> list[prepare.TileLangCall]:
    calls: list[prepare.TileLangCall] = [prepare.call(loop_dequant_mxfp8_kernel)]
    for dtype_name in ("bfloat16", "float16", "float32"):
        calls.append(prepare.call(loop_entry_norm_cat_kernel, dtype_name, hidden_size))
        calls.append(prepare.call(loop_entry_combine_kernel, dtype_name, hidden_size))
        calls.append(prepare.call(loop_cd_kernel, dtype_name, hidden_size))
    return calls
