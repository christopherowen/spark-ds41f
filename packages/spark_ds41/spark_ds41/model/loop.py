# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-depth loop adapter & LoopCD-Hidden runtime for spark_ds41.

Ported for the SM120/SM121 TileLang DeepSeek-V4.1 package (`spark_ds41`),
preserving FULL CUDA graph capture, CED bounded replay, and TP=3 trimmed
output-group sharding.

Environment variables (all optional; completely inert when disabled):
    VLLM_DS41_LOOP_DIR         (fallback: DSV41_LOOP_DIR)
        Path to adapter dir (`sushi-dsv41-loop-v1` with `loop.json`, or raw
        trainer dir with `loop_config.json`). Empty = disabled.
    VLLM_DS41_LOOP_DEPTH       (fallback: DSV41_LOOP_DEPTH, default: "1")
        Total core passes T >= 1. At 1 (and control=False), runtime is inert
        and model execution is bitwise identical to stock.
    VLLM_DS41_LOOP_ZERO        (fallback: DSV41_LOOP_ZERO, default: "0")
        "1" zeroes all WorkspaceEntry gates (gs, gm) and LoRA-B weights so
        T=2 must reproduce T=1 bitwise (Gate B verification).
    VLLM_DS41_LOOP_CD_OMEGA    (fallback: DSV41_LOOP_CD_OMEGA, default: "0.0")
        LoopCD-Hidden strength omega (0.0 = off; 0.3 = on).
    VLLM_DS41_LOOP_CD_REF      (fallback: DSV41_LOOP_CD_REF, default: "prev")
        Reference pass for LoopCD-Hidden: "prev" (s_{T-2}) or "first" (s_0).
    VLLM_DS41_LOOP_ANCHOR_ONLY (fallback: DSV41_LOOP_ANCHOR_ONLY, default: "0")
        "1" zeroes gs and state-reading a[:D] for the anchor-only ablation.
    VLLM_DS41_LOOP_MTP_DELTA   (fallback: DSV41_LOOP_MTP_DELTA, default: "")
        Optional path to a zero-KL DSpark `mtp.0.main_proj` low-rank sidecar delta
        (`.safetensors` with `mtp_main_proj_a` and `mtp_main_proj_b`), or `"0"`/`"off"`
        to disable auto-discovery of `mtp_main_proj_delta_t{depth}.safetensors` /
        `mtp_main_proj_delta.safetensors` inside `VLLM_DS41_LOOP_DIR`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

ENTRY_EPS: float = 1e-6
# Above 1e16 (well below sqrt(FLT_MAX / 5120) ~= 2.578e17), a full 5120-wide row
# sum of `x * x` in FP32 can approach FLT_MAX (3.40e38); max-scale only in that
# extreme regime so all normal/sink values remain 0-ULP bitwise identical.
_RMS_SCALE_THRESHOLD: float = 1.0e16
# Bound contrastive LoopCD-Hidden RMS rescaling when `mf` and `rf` cancel on a
# dominant attention-sink channel (e.g. column 2455 at deep context).
LOOP_CD_MAX_GAIN: float = float(
    os.environ.get("VLLM_DS41_LOOP_CD_MAX_GAIN", "4.0")
)


def _env_get(primary: str, fallback: str, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None and val.strip() != "":
        return val.strip()
    val = os.environ.get(fallback)
    if val is not None and val.strip() != "":
        return val.strip()
    return default


def _env_bool(primary: str, fallback: str) -> bool:
    return _env_get(primary, fallback, "0").lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool

    @classmethod
    def from_env(cls) -> LoopRuntimeConfig | None:
        loop_dir = _env_get("VLLM_DS41_LOOP_DIR", "DSV41_LOOP_DIR", "")
        depth_raw = _env_get("VLLM_DS41_LOOP_DEPTH", "DSV41_LOOP_DEPTH", "1")
        depth = int(depth_raw)
        if depth < 1:
            raise ValueError(f"VLLM_DS41_LOOP_DEPTH must be >= 1, got {depth}")
        if not loop_dir:
            if depth > 1:
                raise ValueError(
                    f"VLLM_DS41_LOOP_DEPTH={depth} requires VLLM_DS41_LOOP_DIR to be set"
                )
            return None
        zero = _env_bool("VLLM_DS41_LOOP_ZERO", "DSV41_LOOP_ZERO")
        cd_omega = float(
            _env_get("VLLM_DS41_LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA", "0.0")
        )
        cd_ref = _env_get(
            "VLLM_DS41_LOOP_CD_REF", "DSV41_LOOP_CD_REF", "prev"
        ).lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(
                f"VLLM_DS41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}"
            )
        anchor_only = _env_bool(
            "VLLM_DS41_LOOP_ANCHOR_ONLY", "DSV41_LOOP_ANCHOR_ONLY"
        )
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
        )


def _rms(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe RMS along last dimension in fp32 with epsilon=1e-6.

    Preserves exact 0-ULP arithmetic whenever ``max(|x|) <= 1e16``, and switches
    to max-magnitude scaling above ``1e16`` so large finite BF16/FP32 values
    (including multi-column 5120-wide rows in ``(2.58e17, 3.39e38]``) never
    overflow ``sum(x * x)`` to ``+Inf``.
    """
    normal = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)
    peak = x.abs().amax(dim=-1, keepdim=True)
    need_scale = torch.isfinite(peak) & (peak > _RMS_SCALE_THRESHOLD)
    safe_peak = torch.where(need_scale, peak, torch.ones_like(peak))
    xs = x / safe_peak
    scaled = safe_peak * torch.sqrt(torch.mean(xs * xs, dim=-1, keepdim=True))
    return torch.where(need_scale, scaled, normal)


ENTRY_CHUNK_TOKENS: int = 256
LORA_CHUNK_TOKENS: int = 512


def _entry_apply_chunk(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    if anchor.is_cuda and anchor.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        from spark_ds41.tilelang.loop import entry_apply_chunk_cuda

        return entry_apply_chunk_cuda(anchor, s, gs, gm, a, b, ENTRY_EPS)
    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = torch.nan_to_num(sf / rms_sf, nan=0.0, posinf=0.0, neginf=0.0)
    na = torch.nan_to_num(af / rms_af, nan=0.0, posinf=0.0, neginf=0.0)
    s_hat = ns * (rms_af / _rms(ns))
    s_hat = torch.where(torch.isfinite(s_hat), s_hat, af)
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
    out = torch.where(torch.isfinite(out), out, af)
    return out.to(anchor.dtype)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream (`fp32` inside, rounded once).

    Args:
        anchor: `[T, hc, D]` (typically bf16)
        s: `[T, hc, D]` (previous pass core output)
        gs, gm: `[hc, D]` fp32
        a: `[2*D, r]` fp32
        b: `[r, D]` fp32
        zero_short_circuit: offline/test check; hot runtime uses `ew.is_zero`
            so no GPU->CPU sync occurs (CUDA-graph safe).
    """
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if (
        zero_short_circuit
        and torch.count_nonzero(gs) == 0
        and torch.count_nonzero(gm) == 0
    ):
        return anchor

    t = anchor.shape[0]
    if t <= ENTRY_CHUNK_TOKENS:
        return _entry_apply_chunk(anchor, s, gs, gm, a, b)
    out = torch.empty_like(anchor)
    for start in range(0, t, ENTRY_CHUNK_TOKENS):
        end = min(start + ENTRY_CHUNK_TOKENS, t)
        out[start:end] = _entry_apply_chunk(
            anchor[start:end], s[start:end], gs, gm, a, b
        )
    return out


def _loop_cd_chunk(
    final_chunk: torch.Tensor,
    ref_chunk: torch.Tensor,
    omega: float,
    max_gain: float,
) -> torch.Tensor:
    mf = final_chunk.to(torch.float32)
    rf = ref_chunk.to(torch.float32)
    pushed = mf + float(omega) * (mf - rf)
    gain = (_rms(mf) / _rms(pushed)).clamp(max=max_gain)
    out = pushed * gain
    out = torch.where(torch.isfinite(out), out, mf)
    return out.to(final_chunk.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    *,
    max_gain: float | None = None,
) -> torch.Tensor:
    """LoopCD-Hidden (arXiv:2610.02185), fp32 inside, single round to final.dtype."""
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    gain_cap = LOOP_CD_MAX_GAIN if max_gain is None else float(max_gain)
    if final.is_cuda and final.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        from spark_ds41.tilelang.loop import loop_cd_cuda

        return loop_cd_cuda(final, ref, omega, gain_cap, ENTRY_EPS)
    t = final.shape[0]
    if t <= ENTRY_CHUNK_TOKENS:
        return _loop_cd_chunk(final, ref, omega, gain_cap)
    out = torch.empty_like(final)
    for start in range(0, t, ENTRY_CHUNK_TOKENS):
        end = min(start + ENTRY_CHUNK_TOKENS, t)
        out[start:end] = _loop_cd_chunk(
            final[start:end], ref[start:end], omega, gain_cap
        )
    return out


def lora_delta_f32(
    x_f32: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute `(scale * ((x_f32 @ a) @ b)).to(out_dtype)` from fp32 `x_f32`."""
    z = torch.matmul(torch.matmul(x_f32, a), b)
    if scale != 1.0:
        z = z * float(scale)
    return z.to(out_dtype)


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute `(scale * ((x_f32 @ a) @ b)).to(out_dtype)` with fp32 intermediates."""
    if x.ndim == 2 and x.shape[0] > LORA_CHUNK_TOKENS:
        t = x.shape[0]
        out = torch.empty((t, b.shape[1]), dtype=out_dtype, device=x.device)
        for start in range(0, t, LORA_CHUNK_TOKENS):
            end = min(start + LORA_CHUNK_TOKENS, t)
            out[start:end] = lora_delta_f32(
                x[start:end].to(torch.float32), a, b, scale, out_dtype
            )
        return out
    return lora_delta_f32(x.to(torch.float32), a, b, scale, out_dtype)


def dequant_mxfp8_f32(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """Dequantize block-32 MXFP8 `(values[:rows], scales[:rows])` to fp32 `[rows, K]`.

    Matches TileKernels' `per_token_cast(..., "e4m3", 32, use_packed_ue8m0=True)`:
    each row of `scales` starts with `K // 32` UE8M0 bytes encoding `2^(e - 127)`.
    """
    k = values.shape[1]
    if k % 32 != 0:
        raise ValueError(f"MXFP8 dequant requires K divisible by 32, got {k}")
    if values.is_cuda:
        from spark_ds41.tilelang.loop import dequant_mxfp8_f32_cuda

        return dequant_mxfp8_f32_cuda(values, scales, rows)
    n_blocks = k // 32
    v = torch.nan_to_num(
        values[:rows].to(torch.float32), nan=0.0, posinf=448.0, neginf=-448.0
    ).view(rows, n_blocks, 32)
    # Clamp OCP UE8M0 NaN/overflow code 0xFF (255) to 254 (2^127 = 0x7F000000)
    # so `0.0 * (+Inf)` on zero E4M3 lanes never produces NaN; e in 0..254 is exact.
    s_i32 = scales[:rows, :n_blocks].to(torch.int32).clamp(max=254)
    # UE8M0 byte e -> 2^(e - 127) in IEEE 754 fp32 (e == 0 -> subnormal 2^-127 = 0x00400000).
    s_bits = torch.where(s_i32 == 0, 0x00400000, s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (v * s_f32.unsqueeze(-1)).view(rows, k)


def lora_delta_mxfp8(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute LoRA delta directly from MXFP8 `(values, scales)` without unfusing producer kernels."""
    if rows <= LORA_CHUNK_TOKENS:
        x_f32 = dequant_mxfp8_f32(values, scales, rows)
        return lora_delta_f32(x_f32, a, b, scale, out_dtype)
    out = torch.empty((rows, b.shape[1]), dtype=out_dtype, device=values.device)
    for start in range(0, rows, LORA_CHUNK_TOKENS):
        end = min(start + LORA_CHUNK_TOKENS, rows)
        x_f32 = dequant_mxfp8_f32(values[start:end], scales[start:end], end - start)
        out[start:end] = lora_delta_f32(x_f32, a, b, scale, out_dtype)
    return out


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Grouped `wo_a` LoRA delta over local attention head groups.

    Args:
        x_groups: `[T, G_local, group_in]` (bf16 inverse-rotated attention outputs)
        a_groups: `[G_local, group_in, r]` fp32
        b_groups: `[G_local, r, group_out]` fp32
    Returns:
        `[T, G_local, group_out]` in `out_dtype`.
    """
    t = x_groups.shape[0]
    if t > LORA_CHUNK_TOKENS:
        out = torch.empty(
            (t, x_groups.shape[1], b_groups.shape[2]),
            dtype=out_dtype,
            device=x_groups.device,
        )
        for start in range(0, t, LORA_CHUNK_TOKENS):
            end = min(start + LORA_CHUNK_TOKENS, t)
            xt = x_groups[start:end].to(torch.float32).transpose(0, 1)
            mid = torch.bmm(xt, a_groups)
            res = torch.bmm(mid, b_groups).transpose(0, 1)
            if scale != 1.0:
                res = res * float(scale)
            out[start:end] = res.to(out_dtype)
        return out
    xf = x_groups.to(torch.float32)
    xt = xf.transpose(0, 1)  # [G_local, T, group_in]
    mid = torch.bmm(xt, a_groups)  # [G_local, T, r]
    res = torch.bmm(mid, b_groups).transpose(0, 1)  # [T, G_local, group_out]
    if scale != 1.0:
        res = res * float(scale)
    return res.to(out_dtype)


def slice_column_range(b: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Slice `b: [r, out_total]` along columns `[start:end)`, zero-padding if `end > out_total`."""
    if start < 0 or end < start:
        raise ValueError(f"invalid column range [{start}, {end})")
    if end == start:
        return b.new_zeros((b.shape[0], 0))
    if end > b.shape[1]:
        pad = b.new_zeros((b.shape[0], end - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    return b[:, start:end].contiguous()


def slice_row_range(a: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Slice `a: [in_total, r]` along rows `[start:end)`, zero-padding if `end > in_total`."""
    if start < 0 or end < start:
        raise ValueError(f"invalid row range [{start}, {end})")
    if end == start:
        return a.new_zeros((0, a.shape[1]))
    if end > a.shape[0]:
        pad = a.new_zeros((end - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    return a[start:end, :].contiguous()


def pad_and_slice_column(
    b: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `b: [r, out_total]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*partition_size={total_padded}"
        )
    start = tp_rank * partition_size
    return slice_column_range(b, start, start + partition_size)


def pad_and_slice_row(
    a: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `a: [in_total, r]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*partition_size={total_padded}"
        )
    start = tp_rank * partition_size
    return slice_row_range(a, start, start + partition_size)


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        def _mv_cpu_clone(t: torch.Tensor) -> torch.Tensor:
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        return WorkspaceEntryWeights(
            gs=_mv_cpu_clone(self.gs),
            gm=_mv_cpu_clone(self.gm),
            a=_mv_cpu_clone(self.a),
            b=_mv_cpu_clone(self.b),
            is_zero=self.is_zero,
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        """Zero `gs` and state-reading `a[:D]`, matching `anchor_only_loop`."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        is_zero = bool(torch.count_nonzero(self.gm) == 0)
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=self.gm.clone(),
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
        )


@dataclass
class LayerLoRA:
    """Per-layer LoRA tensors in trainer layout (`A: [in, r]`, `B: [r, out]`, fp32).

    `wo_a` stores stacked `[n_groups, 4096, r]` and `[n_groups, r, 1024]`.
    """

    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int  # exclusive
    passes: int    # trained pass count (entries 1..passes-1)
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]
    core_lora: dict[int, LayerLoRA]
    coda_lora: dict[int, LayerLoRA]

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def zeroed(self) -> LoopAdapterBundle:
        """Return a bitwise-identity zero-gate + zero-LoRA-B copy for Gate B."""
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
        )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    n_groups: int = 8,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if ka in tensors and kb in tensors:
                setattr(
                    ll,
                    site,
                    (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32)),
                )
        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"].to(torch.float32)
                for g in range(n_groups)
            ]
            b_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"].to(torch.float32)
                for g in range(n_groups)
            ]
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        out[layer_id] = ll
    return out


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def _extract_layer_lora_from_sushi_adapter(adapter_dir: Path) -> dict[int, LayerLoRA]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_safetensors(str(adapter_dir / "adapter.safetensors"))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v
            for k, v in tensors.items()
            if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir}"
            )

        def find_pair(
            patterns: tuple[str, ...],
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight")
                        or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight")
                        or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if ka is not None and kb is not None:
                    a = layer_keys[ka].to(torch.float32)
                    b = layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(
            ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1")
        )
        ll.w3 = find_pair(
            ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3")
        )
        ll.w2 = find_pair(
            ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2")
        )

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair(
                    (f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}")
                )
                if gp is None:
                    raise ValueError(
                        f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                    )
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(
                    f"expected LoRA target {tgt!r} missing for layer {layer_id} in {adapter_dir}"
                )
        out[layer_id] = ll
    return out


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    """Load either a trainer dir (`loop_config.json`) or a sushi export dir (`loop.json`)."""
    p = Path(path)
    if (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    elif (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    else:
        raise FileNotFoundError(
            f"{p}: expected loop_config.json, loop/loop_config.json, or loop.json"
        )
    return bundle.zeroed() if zero else bundle


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(
            f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}"
        )
    tensors = load_safetensors(str(loop_dir / "loop.safetensors"))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    hc_mult, hidden_size = entries[1].gs.shape
    entry_rank = int(entries[1].a.shape[1])

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(tensors, "core", core_layers)
    coda_lora = _extract_layer_lora_from_loop_tensors(tensors, "coda", coda_layers)

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=int(spec["lora_rank"]),
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    et = load_safetensors(str(export_dir / "entry.safetensors"))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    core_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "core")
        if (export_dir / "core" / "adapter_config.json").is_file()
        else {}
    )
    coda_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "coda")
        if (export_dir / "coda" / "adapter_config.json").is_file()
        else {}
    )

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(meta["hidden"]),
        hc_mult=int(meta["hc_mult"]),
        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


class ShardedLayerLoRA:
    """TP-sharded, device-resident LoRA weights for one adapted DeepSeek-V4.1 layer.

    Handles both evenly divisible TP sizes (1, 2, 4, 8) and padded/trimmed TP
    geometries such as TP=3 (`o_groups: 8 -> 9`, ranks own `[0:3]`, `[3:6]`, `[6:8]`).
    """

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        group_start: int,
        group_count: int,
        heads_per_group: int,
        head_dim: int,
        o_lora_rank: int,
        shexp_local_inter: int | None,
        device: torch.device,
    ) -> None:
        # Pre-fold `scale` into B at load time to eliminate a per-site elementwise
        # multiply kernel inside captured CUDA graphs (exact 0-ULP for power-of-2 scales).
        scale_f = float(scale)
        self.scale = 1.0
        self.raw_scale = scale_f

        def mv(t: torch.Tensor) -> torch.Tensor:
            # Copy out of file-backed safetensors mmap into anonymous RAM before H2D
            # (prevents GB10 64K-page unified-memory DMA stall on mmap slices).
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            out = t.to(device=device, dtype=torch.float32)
            if scale_f != 1.0:
                out = out * scale_f
            return out.contiguous()

        self.wq_a = None if raw.wq_a is None else (mv(raw.wq_a[0]), mv_b(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv(raw.wkv[0]), mv_b(raw.wkv[1]))

        g0 = group_start
        g1 = group_start + group_count

        if raw.wq_b is not None and group_count > 0:
            q0 = g0 * heads_per_group * head_dim
            q1 = g1 * heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv(raw.wq_b[0]),
                mv_b(slice_column_range(raw.wq_b[1], q0, q1)),
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None and group_count > 0:
            a_g, b_g = raw.wo_a
            if g1 > a_g.shape[0]:
                pad_g = g1 - a_g.shape[0]
                a_g = torch.cat(
                    (a_g, a_g.new_zeros((pad_g, a_g.shape[1], a_g.shape[2]))), dim=0
                )
                b_g = torch.cat(
                    (b_g, b_g.new_zeros((pad_g, b_g.shape[1], b_g.shape[2]))), dim=0
                )
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv(a_g[g0:g1]),
                mv_b(b_g[g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and group_count > 0:
            o0 = g0 * o_lora_rank
            o1 = g1 * o_lora_rank
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv(slice_row_range(raw.wo_b[0], o0, o1)),
                mv_b(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

        self.w1 = None
        self.w3 = None
        self.w2 = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has shared_experts weights, but shared_experts module is absent."
            )
        if shexp_local_inter is not None:
            if raw.w1 is not None:
                self.w1 = (
                    mv(raw.w1[0]),
                    mv_b(pad_and_slice_column(raw.w1[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv(raw.w3[0]),
                    mv_b(pad_and_slice_column(raw.w3[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv(pad_and_slice_row(raw.w2[0], tp_rank, tp_size, shexp_local_inter)),
                    mv_b(raw.w2[1]),
                )


def classify_pp_stage(
    bundle: LoopAdapterBundle, start_layer: int, end_layer: int
) -> str:
    """Classify a pipeline-parallel stage `[start_layer, end_layer)` for loop execution.

    Returns:
        - `"prelude_only"`: stage precedes `core_start` and all adapted layers
          (e.g. `PP=2` Stage 0 `[0, 20)` for `core=[24, 36)`), so it can run on
          the stock encoder path with zero loop overhead.
        - `"active"`: stage owns the entire recurrent core `[core_start, core_end)`
          and any adapted coda layers (e.g. `PP=1` `[0, 40)` or `PP=2` Stage 1 `[20, 40)`).

    Raises:
        ValueError: if the stage splits `[core_start, core_end)` or separates
            adapted coda layers across pipeline stages.
    """
    first_loop_layer = min(
        [bundle.core_start, *bundle.core_lora.keys(), *bundle.coda_lora.keys()]
    )
    active_end = max(
        [bundle.core_end, *(lid + 1 for lid in bundle.coda_lora.keys())]
    )
    if end_layer <= first_loop_layer:
        return "prelude_only"
    if start_layer <= bundle.core_start and end_layer >= active_end:
        return "active"
    raise ValueError(
        f"spark_ds41 loop requires recurrent core [{bundle.core_start}, {bundle.core_end}) "
        f"and adapted coda layers (up to {active_end}) on a single PP stage; "
        f"got stage [{start_layer}, {end_layer}). "
        f"Supported layouts include PP=1 [0, 40) and PP=2 [0, 20) + [20, 40)."
    )


def loop_tp_signature(
    runtime: LoopRuntime | None, *, stage_role: str = "inert"
) -> tuple[Any, ...]:
    """Build a compact per-rank signature to catch multi-node TP env/weight drift at startup."""
    if runtime is None:
        return ("inert",)
    cfg = runtime.cfg
    bundle = runtime.bundle
    mtp_env = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    entry_digests = tuple(
        (
            q,
            round(float(ew.gs.abs().sum().item()), 4),
            round(float(ew.gm.abs().sum().item()), 4),
        )
        for q, ew in sorted(bundle.entries.items())
    )
    return (
        stage_role,
        cfg.depth,
        cfg.zero,
        round(cfg.cd_omega, 6),
        cfg.cd_ref,
        cfg.anchor_only,
        bundle.core_start,
        bundle.core_end,
        bundle.passes,
        round(bundle.lora_scale, 6),
        bundle.control,
        tuple(sorted(bundle.core_lora.keys())),
        tuple(sorted(bundle.coda_lora.keys())),
        entry_digests,
        mtp_env,
    )


def validate_tp_signatures(signatures: list[tuple[Any, ...]]) -> None:
    """Verify every TP rank reported the exact same loop configuration & adapter weights."""
    if len(signatures) <= 1:
        return
    ref = signatures[0]
    for rank, sig in enumerate(signatures[1:], start=1):
        if sig != ref:
            raise RuntimeError(
                f"spark_ds41 loop TP configuration mismatch between tp_rank=0 {ref} "
                f"and tp_rank={rank} {sig}. Ensure all VLLM_DS41_LOOP_* environment "
                f"variables and adapter files match across every worker node."
            )


def _read_loop_control_flag(loop_dir: Path) -> bool:
    if (loop_dir / "loop.json").is_file():
        meta = json.loads((loop_dir / "loop.json").read_text())
        return bool(meta.get("control", False))
    cfg_path = (
        loop_dir / "loop_config.json"
        if (loop_dir / "loop_config.json").is_file()
        else loop_dir / "loop" / "loop_config.json"
    )
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        tcfg = (cfg.get("training") or {}).get("cfg") or {}
        return bool(tcfg.get("control", False))
    return False


def resolve_optional_mtp_delta_path(
    cfg: LoopRuntimeConfig | None, *, control: bool = False
) -> Path | None:
    """Resolve optional DSpark `mtp.0.main_proj` sidecar delta path, or None when inert."""
    if cfg is None or cfg.zero:
        return None
    if cfg.depth == 1 and not control:
        return None
    explicit = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    base = Path(cfg.loop_dir)
    if explicit:
        if explicit.lower() in ("0", "false", "no", "off", "none"):
            return None
        cand = Path(explicit)
        if not cand.is_file() and not cand.is_absolute():
            cand = base / cand
        if not cand.is_file():
            raise FileNotFoundError(
                f"VLLM_DS41_LOOP_MTP_DELTA file not found: {explicit!r}"
            )
        return cand
    candidates: list[Path] = []
    if cfg.cd_omega != 0.0:
        candidates.append(base / f"mtp_main_proj_delta_t{cfg.depth}_cd.safetensors")
    candidates.append(base / f"mtp_main_proj_delta_t{cfg.depth}.safetensors")
    candidates.append(base / "mtp_main_proj_delta.safetensors")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_optional_mtp_delta(
    in_features: int,
    out_features: int,
    device: torch.device,
    logger: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load optional zero-KL DSpark `mtp.0.main_proj` low-rank sidecar `(a_t, b_t)` in fp32.

    Supports both `refit_mtp_main_proj.py` SVD layout (`a: [r, in]`, `b: [out, r]`)
    and trainer LoRA layout (`a: [in, r]`, `b: [r, out]`), returning contiguous
    device-resident `(a_t: [in_features, r], b_t: [r, out_features])` in `float32`.
    """
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None or cfg.zero:
        return None
    control = _read_loop_control_flag(Path(cfg.loop_dir)) if cfg.depth == 1 else False
    delta_path = resolve_optional_mtp_delta_path(cfg, control=control)
    if delta_path is None:
        return None

    tensors = load_safetensors(str(delta_path))
    a = (
        tensors["mtp_main_proj_a"]
        if "mtp_main_proj_a" in tensors
        else tensors.get("lora_a")
    )
    b = (
        tensors["mtp_main_proj_b"]
        if "mtp_main_proj_b" in tensors
        else tensors.get("lora_b")
    )
    if a is None or b is None:
        raise ValueError(
            f"{delta_path}: expected ('mtp_main_proj_a', 'mtp_main_proj_b') "
            f"or ('lora_a', 'lora_b'), got {sorted(tensors.keys())}"
        )
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"{delta_path}: expected 2D factors, got a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    if (
        a.shape[1] == in_features
        and b.shape[0] == out_features
        and a.shape[0] == b.shape[1]
    ):
        a_t = a.to(dtype=torch.float32).t()
        b_t = b.to(dtype=torch.float32).t()
    elif (
        a.shape[0] == in_features
        and b.shape[1] == out_features
        and a.shape[1] == b.shape[0]
    ):
        a_t = a.to(dtype=torch.float32)
        b_t = b.to(dtype=torch.float32)
    else:
        raise ValueError(
            f"{delta_path}: factor shapes a={tuple(a.shape)}, b={tuple(b.shape)} "
            f"incompatible with main_proj (in={in_features}, out={out_features})"
        )
    rank = int(a_t.shape[1])
    # Copy out of safetensors mmap into anonymous RAM before H2D transfer.
    a_dev = a_t.clone().contiguous().to(device=device)
    b_dev = b_t.clone().contiguous().to(device=device)
    if logger is not None:
        logger.info(
            "spark_ds41 DSpark mtp.0.main_proj sidecar delta loaded: path=%s rank=%d "
            "shape=%dx%d device=%s",
            delta_path,
            rank,
            in_features,
            out_features,
            device,
        )
    return (a_dev, b_dev)


class LoopRuntime:
    """Holds parsed config, loaded adapter bundle, and device-resident entry weights."""

    def __init__(self, cfg: LoopRuntimeConfig, bundle: LoopAdapterBundle) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.device_entries: dict[int, WorkspaceEntryWeights] = {}
        self.weights_bound: bool = False

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        slot = min(pass_idx, self.bundle.passes - 1)
        return self.device_entries[slot]

    def bind_to_model(self, model: Any, tp_rank: int, tp_size: int) -> str:
        """Bind sharded LoRA and entry weights onto `model.layers` after group trimming."""
        if self.weights_bound:
            return ""
        bundle = self.bundle
        cfg = self.cfg
        stage_role = classify_pp_stage(bundle, model.start_layer, model.end_layer)
        if stage_role == "prelude_only":
            self.weights_bound = True
            return ""
        sample_layer = model.layers[bundle.core_start]
        device = sample_layer.attn_norm.weight.device

        self.device_entries = {
            q: (ew.anchor_only() if cfg.anchor_only else ew).to(device)
            for q, ew in bundle.entries.items()
        }

        def bind_layer(lid: int, raw: LayerLoRA) -> None:
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            if attn is None:
                return
            padded_groups = getattr(attn, "_padded_local_groups", attn.n_local_groups)
            group_start = tp_rank * padded_groups
            group_count = attn.n_local_groups
            heads_per_group = getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // group_count if group_count else 8,
            )
            shexp = getattr(layer.ffn, "shared_experts", None)
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            sharded = ShardedLayerLoRA(
                raw,
                scale=bundle.lora_scale,
                tp_rank=tp_rank,
                tp_size=tp_size,
                group_start=group_start,
                group_count=group_count,
                heads_per_group=heads_per_group,
                head_dim=attn.head_dim,
                o_lora_rank=attn.o_lora_rank,
                shexp_local_inter=shexp_local_inter,
                device=device,
            )
            attn._dsv41_lora = sharded
            if shexp is not None:
                shexp._dsv41_lora = sharded

        for lid, raw in bundle.core_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)
        for lid, raw in bundle.coda_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)

        self.weights_bound = True
        return (
            f"spark_ds41 loop bound on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} "
            f"cd_ref={cfg.cd_ref} anchor_only={cfg.anchor_only} "
            f"core=[{bundle.core_start},{bundle.core_end}) "
            f"entries={len(self.device_entries)} core_lora={len(bundle.core_lora)} "
            f"coda_lora={len(bundle.coda_lora)})"
        )


def create_loop_runtime(
    hidden_size: int, hc_mult: int, logger: Any = None
) -> LoopRuntime | None:
    """Create `LoopRuntime` from environment, or return `None` when inert."""
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None:
        return None
    bundle = load_loop_bundle(cfg.loop_dir, zero=cfg.zero)
    if bundle.hidden_size != hidden_size or bundle.hc_mult != hc_mult:
        raise ValueError(
            f"loop adapter geometry (hidden={bundle.hidden_size}, hc_mult={bundle.hc_mult}) "
            f"does not match model (hidden={hidden_size}, hc_mult={hc_mult})"
        )
    if cfg.depth == 1 and not bundle.control:
        if logger is not None:
            logger.info(
                "spark_ds41 loop depth=1 (stock mode, dir=%s): staying inert for bitwise identity.",
                cfg.loop_dir,
            )
        return None
    if logger is not None:
        logger.info(
            "spark_ds41 loop enabled: dir=%s depth=%d zero=%s cd_omega=%.3f "
            "cd_ref=%s anchor_only=%s core=[%d,%d) trained_passes=%d scale=%.3f control=%s",
            cfg.loop_dir,
            cfg.depth,
            cfg.zero,
            cfg.cd_omega,
            cfg.cd_ref,
            cfg.anchor_only,
            bundle.core_start,
            bundle.core_end,
            bundle.passes,
            bundle.lora_scale,
            bundle.control,
        )
    return LoopRuntime(cfg, bundle)


def set_layer_lora_active(layer: Any, active: bool) -> None:
    if hasattr(layer.attn, "_dsv41_lora_active"):
        layer.attn._dsv41_lora_active = active
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        shexp._dsv41_lora_active = active


def set_layer_swa_pass(layer: Any, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]
