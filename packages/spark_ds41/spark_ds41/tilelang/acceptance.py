# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TileLang kernels for OnlineAcceptanceEstimator (Newton-IRLS calibration
and logit/confidence-head acceptance prediction)."""

# No `from __future__ import annotations`: TileLang inspects prim_func type
# annotations eagerly.
from collections.abc import Sequence
from typing import Any

import torch

from spark_ds41.sampling.sink import SinkOutcome
from spark_ds41.tilelang import pdl, prepare
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.tilelang_utils import T, tilelang

_SINK_OUTCOME_REJECTED = int(SinkOutcome.REJECTED)
VOCAB_BLOCK_SIZE = 4096

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    "tl.if_stmt_binding_inline_replayable_binds": False,
}

_DTYPES = {
    torch.int32: "int32",
    torch.int64: "int64",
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


def _next_power_of_2(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


@tilelang.jit(pass_configs=_PASS)
def accumulate_kernel(num_steps: int, idx_dtype: str):
    """Accumulate one step's graded drafts into per-position Newton-IRLS
    normal-equation statistics (info, grad, counts) with deterministic 32-lane
    tree reduction (TP-invariant across ranks)."""
    num_reqs = T.dynamic("num_reqs")
    sampled_len = T.dynamic("sampled_len")
    rejected_len = T.dynamic("rejected_len")
    cut_len = T.dynamic("cut_len")
    copy_rows, copy_cols, copy_stride = T.dynamic("copy_rows, copy_cols, copy_stride")
    sink_rows, sink_cols, sink_stride = T.dynamic("sink_rows, sink_cols, sink_stride")
    feat_rows, feat_stride = T.dynamic("feat_rows, feat_stride")
    pred_rows, pred_stride = T.dynamic("pred_rows, pred_stride")

    @T.prim_func
    def accumulate(
        info: T.Tensor((num_steps, 3), T.float32),
        grad: T.Tensor((num_steps, 2), T.float32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        num_sampled: T.Tensor((sampled_len,), T.int32),
        num_rejected: T.Tensor((rejected_len,), T.int32),
        dead_row_cut: T.Tensor((cut_len,), T.int32),
        copy_int_state: T.StridedTensor(
            (copy_rows, copy_cols), (copy_stride, 1), T.int32
        ),
        sink_events: T.StridedTensor(
            (sink_rows, sink_cols), (sink_stride, 1), T.int32
        ),
        features: T.StridedTensor(
            (feat_rows, num_steps), (feat_stride, 1), T.float32
        ),
        predictions: T.StridedTensor(
            (pred_rows, num_steps), (pred_stride, 1), T.float32
        ),
        counts: T.Tensor((num_steps,), T.float32),
        has_dead_row_cut: T.int32,
        has_copy_state: T.int32,
        has_sink_events: T.int32,
    ):
        with T.Kernel(num_steps, threads=32) as step:
            pdl.chain()
            tx = T.get_thread_binding()
            s_vals = T.alloc_shared((6, 32), T.float32)

            a_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            b_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            c_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            g0_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            g1_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            cnt_acc = T.alloc_var(T.float32, init=T.float32(0.0))
            st64 = T.cast(step, T.int64)

            for r in T.serial(tx, num_reqs, 32):
                req_state = T.cast(idx_mapping[r], T.int64)
                valid = T.alloc_var(T.bool, init=req_state >= T.int64(0))
                safe_req = T.if_then_else(valid, req_state, T.int64(0))
                if has_copy_state != 0:
                    if valid:
                        valid = copy_int_state[safe_req, 1] <= 0
                if valid:
                    n_samp = T.cast(num_sampled[r], T.int64)
                    n_acc = T.max(n_samp - T.int64(1), T.int64(0))
                    n_rej = T.alloc_var(T.int64, init=T.cast(num_rejected[r], T.int64))
                    if has_sink_events != 0:
                        if sink_events[r, 0] == _SINK_OUTCOME_REJECTED:
                            n_rej = T.int64(0)
                    if has_dead_row_cut != 0:
                        d_cut = T.cast(dead_row_cut[r], T.int64)
                        live_rej = T.max(d_cut - n_acc, T.int64(0))
                        n_rej = T.min(n_rej, live_rej)
                    n_adm = n_acc + n_rej
                    if (st64 <= n_acc) and (st64 < n_adm):
                        feat = features[safe_req, step]
                        pr = predictions[safe_req, step]
                        lbl = T.if_then_else(
                            st64 < n_acc, T.float32(1.0), T.float32(0.0)
                        )
                        w = pr * (T.float32(1.0) - pr)
                        res = lbl - pr
                        a_acc = a_acc + w * feat * feat
                        b_acc = b_acc + w * feat
                        c_acc = c_acc + w
                        g0_acc = g0_acc + res * feat
                        g1_acc = g1_acc + res
                        cnt_acc = cnt_acc + T.float32(1.0)

            s_vals[0, tx] = a_acc
            s_vals[1, tx] = b_acc
            s_vals[2, tx] = c_acc
            s_vals[3, tx] = g0_acc
            s_vals[4, tx] = g1_acc
            s_vals[5, tx] = cnt_acc
            T.sync_threads()
            for stride in (16, 8, 4, 2, 1):
                if tx < stride:
                    for ch in T.unroll(6):
                        s_vals[ch, tx] = s_vals[ch, tx] + s_vals[ch, tx + stride]
                T.sync_threads()
            if tx == 0:
                info[step, 0] = info[step, 0] + s_vals[0, 0]
                info[step, 1] = info[step, 1] + s_vals[1, 0]
                info[step, 2] = info[step, 2] + s_vals[2, 0]
                grad[step, 0] = grad[step, 0] + s_vals[3, 0]
                grad[step, 1] = grad[step, 1] + s_vals[4, 0]
                counts[step] = counts[step] + s_vals[5, 0]

    return accumulate


@tilelang.jit(pass_configs=_PASS)
def refit_kernel(num_steps: int, slope_steps: int | None = None):
    """Solve the arrowhead Newton-IRLS normal equations (X^T W X + lambda I) dtheta = X^T r
    for the shared slope and per-position intercepts, retaining decayed Fisher curvature.

    When ``slope_steps < num_steps`` (e.g. a 5-token trained block extended to 7 drafts
    on high-acceptance bursts), only the trained positions ``0 .. slope_steps - 1`` enter
    the shared slope solve so selection-biased tail drafts cannot tilt the trained block,
    while every position ``0 .. num_steps - 1`` still updates its own intercept.
    """
    n_slope = num_steps if slope_steps is None else int(slope_steps)
    assert 0 < n_slope <= num_steps
    threads = max(32, _next_power_of_2(num_steps))
    strides = tuple(threads >> (i + 1) for i in range(threads.bit_length() - 1))
    info_stride = T.dynamic("info_stride")
    grad_stride = T.dynamic("grad_stride")

    @T.prim_func
    def refit(
        slope: T.Tensor((1,), T.float32),
        intercepts: T.Tensor((num_steps,), T.float32),
        info: T.StridedTensor((num_steps, 3), (info_stride, 1), T.float32),
        grad: T.StridedTensor((num_steps, 2), (grad_stride, 1), T.float32),
        counts: T.Tensor((num_steps,), T.float32),
        l2: T.float32,
        damping: T.float32,
        max_step: T.float32,
        max_slope: T.float32,
        max_abs_intercept: T.float32,
        info_retention: T.float32,
    ):
        with T.Kernel(1, threads=threads) as _:
            pdl.chain()
            tx = T.get_thread_binding()
            s_red = T.alloc_shared((5, threads), T.float32)
            active = tx < num_steps
            in_slope = tx < n_slope

            a_k = T.if_then_else(active, info[tx, 0], T.float32(0.0))
            b_k = T.if_then_else(active, info[tx, 1], T.float32(0.0))
            c_raw = T.if_then_else(active, info[tx, 2], T.float32(0.0))
            c_k = c_raw + l2
            g0_k = T.if_then_else(active, grad[tx, 0], T.float32(0.0))
            g1_k = T.if_then_else(active, grad[tx, 1], T.float32(0.0))
            n_k = T.if_then_else(active, counts[tx], T.float32(0.0))

            s_red[0, tx] = T.if_then_else(in_slope, a_k, T.float32(0.0))
            s_red[1, tx] = T.if_then_else(in_slope, g0_k, T.float32(0.0))
            s_red[2, tx] = T.if_then_else(in_slope, b_k * b_k / c_k, T.float32(0.0))
            s_red[3, tx] = T.if_then_else(in_slope, b_k * g1_k / c_k, T.float32(0.0))
            s_red[4, tx] = T.if_then_else(in_slope, n_k, T.float32(0.0))
            T.sync_threads()

            for stride in strides:
                if tx < stride:
                    for ch in T.unroll(5):
                        s_red[ch, tx] = s_red[ch, tx] + s_red[ch, tx + stride]
                T.sync_threads()

            a = s_red[0, 0] + l2
            g0 = s_red[1, 0]
            sum_shrink = s_red[2, 0]
            sum_coupling = s_red[3, 0]
            total_n = s_red[4, 0]

            w = slope[0]
            raw_step_w = ((g0 - sum_coupling) / (a - sum_shrink)) * (
                total_n / (total_n + damping)
            )
            step_w = T.alloc_var(
                T.float32,
                init=T.if_then_else(
                    (raw_step_w == raw_step_w) & (w + raw_step_w >= T.float32(0.0)),
                    raw_step_w,
                    T.float32(0.0),
                ),
            )
            step_w = T.min(T.max(step_w, -max_step), max_step)
            new_w = T.min(w + step_w, max_slope)

            if active:
                bias_k = intercepts[tx]
                raw_step_b = ((g1_k - b_k * step_w) / c_k) * (n_k / (n_k + damping))
                step_b = T.alloc_var(
                    T.float32,
                    init=T.if_then_else(
                        raw_step_b == raw_step_b, raw_step_b, T.float32(0.0)
                    ),
                )
                step_b = T.min(T.max(step_b, -max_step), max_step)
                new_b = T.min(
                    T.max(bias_k + step_b, -max_abs_intercept), max_abs_intercept
                )
                intercepts[tx] = new_b
                info[tx, 0] = a_k * info_retention
                info[tx, 1] = b_k * info_retention
                info[tx, 2] = c_raw * info_retention
                grad[tx, 0] = T.float32(0.0)
                grad[tx, 1] = T.float32(0.0)
                counts[tx] = n_k * info_retention

            if tx == 0:
                slope[0] = new_w

    return refit


@tilelang.jit(pass_configs=_PASS)
def calibrate_confidence_kernel(num_steps: int, conf_dtype: str, idx_dtype: str):
    """Calibrate scalar confidence-head probabilities in place and store features
    and predictions in persistent request-state slots."""
    feat_rows, feat_stride = T.dynamic("feat_rows, feat_stride")
    pred_rows, pred_stride = T.dynamic("pred_rows, pred_stride")
    conf_rows, conf_stride = T.dynamic("conf_rows, conf_stride")
    idx_len, idx_stride = T.dynamic("idx_len, idx_stride")

    @T.prim_func
    def calibrate_confidence(
        features: T.StridedTensor(
            (feat_rows, num_steps), (feat_stride, 1), T.float32
        ),
        predictions: T.StridedTensor(
            (pred_rows, num_steps), (pred_stride, 1), T.float32
        ),
        conf: T.StridedTensor((conf_rows, num_steps), (conf_stride, 1), conf_dtype),
        slope: T.Tensor((1,), T.float32),
        intercepts: T.Tensor((num_steps,), T.float32),
        idx_mapping: T.StridedTensor((idx_len,), (idx_stride,), idx_dtype),
        num_tokens: T.int32,
        max_log_odds: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, 128), threads=128) as bx:
            token_idx = bx * 128 + T.get_thread_binding()
            if token_idx < num_tokens:
                batch_idx = T.truncdiv(token_idx, num_steps)
                step = T.truncmod(token_idx, num_steps)
                raw_prob = T.cast(conf[batch_idx, step], T.float32)
                if raw_prob <= T.float32(0.0):
                    conf[batch_idx, step] = T.cast(T.float32(0.0), conf_dtype)
                else:
                    eps = T.float32(1e-6)
                    clamped = T.min(T.max(raw_prob, eps), T.float32(1.0) - eps)
                    feat = T.min(
                        T.max(
                            T.log(clamped / (T.float32(1.0) - clamped)),
                            -max_log_odds,
                        ),
                        max_log_odds,
                    )
                    weight = slope[0]
                    bias = intercepts[step]
                    prob = T.float32(1.0) / (
                        T.float32(1.0) + T.exp(-(weight * feat + bias))
                    )
                    conf[batch_idx, step] = T.cast(prob, conf_dtype)
                    req_state_idx = T.cast(idx_mapping[token_idx], T.int64)
                    if req_state_idx >= T.int64(0):
                        features[req_state_idx, step] = feat
                        predictions[req_state_idx, step] = prob

    return calibrate_confidence


@tilelang.jit(pass_configs=_PASS)
def local_max_sumexp_kernel(
    logits_dtype: str, idx_dtype: str, block_size: int = VOCAB_BLOCK_SIZE
):
    """Per-(token, vocab_block) temperature-scaled max and sumexp partials."""
    num_tokens, num_blocks = T.dynamic("num_tokens, num_blocks")
    max_stride, sum_stride = T.dynamic("max_stride, sum_stride")
    vocab_size, logits_stride = T.dynamic("vocab_size, logits_stride")
    idx_len, idx_stride = T.dynamic("idx_len, idx_stride")
    temp_len = T.dynamic("temp_len")

    @T.prim_func
    def local_max_sumexp(
        local_max: T.StridedTensor(
            (num_tokens, num_blocks), (max_stride, 1), T.float32
        ),
        local_sumexp: T.StridedTensor(
            (num_tokens, num_blocks), (sum_stride, 1), T.float32
        ),
        logits: T.StridedTensor(
            (num_tokens, vocab_size), (logits_stride, 1), logits_dtype
        ),
        idx_mapping: T.StridedTensor((idx_len,), (idx_stride,), idx_dtype),
        temperature: T.Tensor((temp_len,), T.float32),
    ):
        with T.Kernel(num_blocks, num_tokens, threads=256) as (block_idx, token_idx):
            tx = T.get_thread_binding()
            s_max = T.alloc_shared((256,), T.float32)
            s_sum = T.alloc_shared((256,), T.float32)
            req_state = T.cast(idx_mapping[token_idx], T.int64)
            if req_state < T.int64(0):
                if tx == 0:
                    local_max[token_idx, block_idx] = -T.infinity(T.float32)
                    local_sumexp[token_idx, block_idx] = T.float32(0.0)
            else:
                raw_temp = temperature[req_state]
                inv_temp = T.float32(1.0) / T.if_then_else(
                    raw_temp > T.float32(0.0), raw_temp, T.float32(1.0)
                )
                start = block_idx * block_size
                stop = T.min(start + block_size, vocab_size)
                m_loc = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                sum_loc = T.alloc_var(T.float32, init=T.float32(0.0))
                for col in T.serial(start + tx, stop, 256):
                    val = T.cast(logits[token_idx, col], T.float32) * inv_temp
                    if val > -T.infinity(T.float32):
                        if val > m_loc:
                            sum_loc = (
                                T.if_then_else(
                                    m_loc > -T.infinity(T.float32),
                                    sum_loc * T.exp(m_loc - val),
                                    T.float32(0.0),
                                )
                                + T.float32(1.0)
                            )
                            m_loc = val
                        else:
                            sum_loc = sum_loc + T.exp(val - m_loc)
                s_max[tx] = m_loc
                s_sum[tx] = sum_loc
                T.sync_threads()
                for stride in (128, 64, 32, 16, 8, 4, 2, 1):
                    if tx < stride:
                        m_a = s_max[tx]
                        m_b = s_max[tx + stride]
                        m_hi = T.max(m_a, m_b)
                        if m_hi > -T.infinity(T.float32):
                            sa = T.if_then_else(
                                m_a > -T.infinity(T.float32),
                                s_sum[tx] * T.exp(m_a - m_hi),
                                T.float32(0.0),
                            )
                            sb = T.if_then_else(
                                m_b > -T.infinity(T.float32),
                                s_sum[tx + stride] * T.exp(m_b - m_hi),
                                T.float32(0.0),
                            )
                            s_max[tx] = m_hi
                            s_sum[tx] = sa + sb
                        else:
                            s_max[tx] = m_hi
                            s_sum[tx] = T.float32(0.0)
                    T.sync_threads()
                if tx == 0:
                    local_max[token_idx, block_idx] = s_max[0]
                    local_sumexp[token_idx, block_idx] = s_sum[0]

    return local_max_sumexp


@tilelang.jit(pass_configs=_PASS)
def predict_kernel(
    num_steps: int,
    conf_dtype: str,
    idx_dtype: str,
    step_dtype: str,
    per_token_step: bool,
):
    """Combine vocab-block max/sumexp partials into logit(q_max) and predict
    per-position acceptance probabilities in both slot and batch order."""
    feat_rows, feat_stride = T.dynamic("feat_rows, feat_stride")
    pred_rows, pred_stride = T.dynamic("pred_rows, pred_stride")
    conf_rows, conf_cols, conf_stride = T.dynamic("conf_rows, conf_cols, conf_stride")
    num_tokens, num_blocks = T.dynamic("num_tokens, num_blocks")
    max_stride, sum_stride = T.dynamic("max_stride, sum_stride")
    idx_len, idx_stride = T.dynamic("idx_len, idx_stride")
    step_len = T.dynamic("step_len")

    @T.prim_func
    def predict(
        features: T.StridedTensor(
            (feat_rows, num_steps), (feat_stride, 1), T.float32
        ),
        predictions: T.StridedTensor(
            (pred_rows, num_steps), (pred_stride, 1), T.float32
        ),
        conf: T.StridedTensor((conf_rows, conf_cols), (conf_stride, 1), conf_dtype),
        slope: T.Tensor((1,), T.float32),
        intercepts: T.Tensor((num_steps,), T.float32),
        local_max: T.StridedTensor(
            (num_tokens, num_blocks), (max_stride, 1), T.float32
        ),
        local_sumexp: T.StridedTensor(
            (num_tokens, num_blocks), (sum_stride, 1), T.float32
        ),
        idx_mapping: T.StridedTensor((idx_len,), (idx_stride,), idx_dtype),
        step_buf: T.Tensor((step_len,), step_dtype),
        max_log_odds: T.float32,
    ):
        with T.Kernel(num_tokens, threads=64) as token_idx:
            tx = T.get_thread_binding()
            s_val = T.alloc_shared((64,), T.float32)
            req_state = T.cast(idx_mapping[token_idx], T.int64)
            if req_state >= T.int64(0):
                m_loc = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                for b in T.serial(tx, num_blocks, 64):
                    m_loc = T.max(m_loc, local_max[token_idx, b])
                s_val[tx] = m_loc
                T.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tx < stride:
                        s_val[tx] = T.max(s_val[tx], s_val[tx + stride])
                    T.sync_threads()
                g_max = s_val[0]
                T.sync_threads()

                sum_loc = T.alloc_var(T.float32, init=T.float32(0.0))
                if g_max > -T.infinity(T.float32):
                    for b in T.serial(tx, num_blocks, 64):
                        mb = local_max[token_idx, b]
                        if mb > -T.infinity(T.float32):
                            sum_loc = sum_loc + local_sumexp[token_idx, b] * T.exp(
                                mb - g_max
                            )
                s_val[tx] = sum_loc
                T.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tx < stride:
                        s_val[tx] = s_val[tx] + s_val[tx + stride]
                    T.sync_threads()

                if tx == 0:
                    if per_token_step:
                        st = T.cast(step_buf[token_idx], T.int64)
                        batch_idx = T.truncdiv(
                            T.cast(token_idx, T.int64), T.int64(num_steps)
                        )
                    else:
                        st = T.cast(step_buf[0], T.int64)
                        batch_idx = T.cast(token_idx, T.int64)
                    comp = T.max(s_val[0] - T.float32(1.0), T.float32(0.0))
                    raw_feat = T.if_then_else(
                        comp > T.float32(0.0), -T.log(comp), max_log_odds
                    )
                    feat = T.min(T.max(raw_feat, -max_log_odds), max_log_odds)
                    features[req_state, st] = feat
                    prob = T.float32(1.0) / (
                        T.float32(1.0) + T.exp(-(slope[0] * feat + intercepts[st]))
                    )
                    predictions[req_state, st] = prob
                    conf[batch_idx, st] = T.cast(prob, conf_dtype)

    return predict


def launch_accumulate(
    info: torch.Tensor,
    grad: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    dead_row_cut: torch.Tensor | None,
    copy_int_state: torch.Tensor | None,
    sink_events: torch.Tensor | None,
    features: torch.Tensor,
    predictions: torch.Tensor,
    counts: torch.Tensor,
    num_steps: int,
) -> None:
    dummy_1d = num_rejected
    dummy_2d = num_rejected.view(-1, 1)
    _kernel(accumulate_kernel, num_steps, _DTYPES[idx_mapping.dtype])(
        info,
        grad,
        idx_mapping,
        num_sampled,
        num_rejected,
        dead_row_cut if dead_row_cut is not None else dummy_1d,
        copy_int_state if copy_int_state is not None else dummy_2d,
        sink_events if sink_events is not None else dummy_2d,
        features,
        predictions,
        counts,
        1 if dead_row_cut is not None else 0,
        1 if copy_int_state is not None else 0,
        1 if sink_events is not None else 0,
    )


def launch_refit(
    slope: torch.Tensor,
    intercepts: torch.Tensor,
    info: torch.Tensor,
    grad: torch.Tensor,
    counts: torch.Tensor,
    *,
    num_steps: int,
    slope_steps: int | None = None,
    l2: float,
    damping: float,
    max_step: float,
    max_slope: float,
    max_abs_intercept: float,
    info_retention: float,
) -> None:
    refit_args = (
        (num_steps,)
        if slope_steps is None or int(slope_steps) == num_steps
        else (num_steps, int(slope_steps))
    )
    _kernel(refit_kernel, *refit_args)(
        slope,
        intercepts,
        info,
        grad,
        counts,
        float(l2),
        float(damping),
        float(max_step),
        float(max_slope),
        float(max_abs_intercept),
        float(info_retention),
    )


def launch_calibrate_confidence(
    features: torch.Tensor,
    predictions: torch.Tensor,
    confidence_probs: torch.Tensor,
    slope: torch.Tensor,
    intercepts: torch.Tensor,
    token_idx_mapping: torch.Tensor,
    *,
    num_steps: int,
    max_log_odds: float,
) -> None:
    num_tokens = int(confidence_probs.shape[0] * num_steps)
    if num_tokens <= 0:
        return
    _kernel(
        calibrate_confidence_kernel,
        num_steps,
        _DTYPES[confidence_probs.dtype],
        _DTYPES[token_idx_mapping.dtype],
    )(
        features,
        predictions,
        confidence_probs,
        slope,
        intercepts,
        token_idx_mapping,
        num_tokens,
        float(max_log_odds),
    )


def launch_local_max_sumexp(
    local_max: torch.Tensor,
    local_sumexp: torch.Tensor,
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    if logits.shape[0] <= 0:
        return
    _kernel(
        local_max_sumexp_kernel,
        _DTYPES[logits.dtype],
        _DTYPES[idx_mapping.dtype],
        VOCAB_BLOCK_SIZE,
    )(
        local_max,
        local_sumexp,
        logits,
        idx_mapping,
        temperature,
    )


def launch_predict_from_stats(
    features: torch.Tensor,
    predictions: torch.Tensor,
    confidence_probs: torch.Tensor,
    slope: torch.Tensor,
    intercepts: torch.Tensor,
    local_max: torch.Tensor,
    local_sumexp: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_step: torch.Tensor,
    *,
    num_steps: int,
    max_log_odds: float,
) -> None:
    if local_max.shape[0] <= 0:
        return
    per_token = draft_step.dim() > 0
    step_1d = draft_step.view(-1)
    _kernel(
        predict_kernel,
        num_steps,
        _DTYPES[confidence_probs.dtype],
        _DTYPES[idx_mapping.dtype],
        _DTYPES[step_1d.dtype],
        per_token,
    )(
        features,
        predictions,
        confidence_probs,
        slope,
        intercepts,
        local_max,
        local_sumexp,
        idx_mapping,
        step_1d,
        float(max_log_odds),
    )


def acceptance_calls(
    num_steps: int,
    *,
    needs_logits: bool = False,
    logits_dtypes: Sequence[torch.dtype] = (torch.bfloat16, torch.float32),
) -> list[prepare.TileLangCall]:
    calls: list[prepare.TileLangCall] = [
        prepare.call(refit_kernel, num_steps),
    ]
    if num_steps > 5:
        calls.append(prepare.call(refit_kernel, num_steps, 5))
    for idx_dt in ("int32", "int64"):
        calls.append(prepare.call(accumulate_kernel, num_steps, idx_dt))
        calls.append(
            prepare.call(calibrate_confidence_kernel, num_steps, "float32", idx_dt)
        )
    if needs_logits:
        seen_logits = tuple(dict.fromkeys(_DTYPES[dt] for dt in logits_dtypes))
        for idx_dt in ("int32", "int64"):
            for l_dt in seen_logits:
                calls.append(
                    prepare.call(
                        local_max_sumexp_kernel, l_dt, idx_dt, VOCAB_BLOCK_SIZE
                    )
                )
            for st_dt in ("int32", "int64"):
                for per_tok in (False, True):
                    calls.append(
                        prepare.call(
                            predict_kernel, num_steps, "float32", idx_dt, st_dt, per_tok
                        )
                    )
    return calls


def declare_acceptance_kernels(
    num_steps: int,
    *,
    needs_logits: bool = False,
    logits_dtypes: Sequence[torch.dtype] = (torch.bfloat16, torch.float32),
) -> None:
    if JitWarmupRegistry.active() is None:
        return
    prepare.declare(
        lambda: acceptance_calls(
            num_steps, needs_logits=needs_logits, logits_dtypes=logits_dtypes
        )
    )
