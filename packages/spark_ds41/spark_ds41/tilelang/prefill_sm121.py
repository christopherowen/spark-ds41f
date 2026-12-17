# SPDX-License-Identifier: Apache-2.0
"""Native sm_121a (GB10) prefill kernels compiled into spark_ds41.

Provides high-throughput prefill-only CUDA kernels that read spark_ds41's exact
prepared weight and KV-cache layouts with zero weight repacking and zero knobs:
  - 64-head shared-KV sparse MLA with fused Q-RoPE, inverse O-RoPE, and direct
    MXFP8 (E4M3 + UE8M0) output;
  - group-outer MXFP8 x MXFP8 WO-A writing row-major [M, 8192] activations;
  - warp-specialized 96x384x128 packed-FP4 3D-TMA MoE W1/W3 with clamped SwiGLU;
  - persistent 48-SM 128x256 L2-resident ordered-ticket MoE W2 + shared add,
    scattering directly into Zero-SM DirectMesh send/recv band buffers.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LIB = None
_LIB_TRIED = False
_SM12X_CHECKED: dict[int, bool] = {}

_MOE_META: dict[int, dict[str, torch.Tensor | int]] = {}
_MOE_BAND_FP32: dict[int, torch.Tensor] = {}

_MOE_W2_SLICE_CAP = 16384


def _is_sm12x(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    idx = (
        torch.cuda.current_device()
        if device is None or device.type != "cuda" or device.index is None
        else int(device.index)
    )
    ok = _SM12X_CHECKED.get(idx)
    if ok is None:
        major, _minor = torch.cuda.get_device_capability(idx)
        ok = major >= 12
        _SM12X_CHECKED[idx] = ok
    return ok


def get_lib():
    """Load spark_ds41/_prefill_sm121.so once and bind C signatures; None if unavailable."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    so_path = Path(__file__).resolve().parents[1] / "_prefill_sm121.so"
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError as exc:
        logger.warning(
            "[prefill_sm121] failed to load %s (%s); using TileLang prefill",
            so_path,
            exc,
        )
        return None

    lib.vllm_sparse_attn_p64_fp8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.vllm_sparse_attn_p64_fp8.restype = ctypes.c_int

    lib.vllm_woa_mxfp8_pq.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.vllm_woa_mxfp8_pq.restype = ctypes.c_int

    lib.vllm_moe_prep.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.vllm_moe_prep.restype = ctypes.c_int

    lib.vllm_moe_w1w3_ws96.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.vllm_moe_w1w3_ws96.restype = ctypes.c_int

    lib.vllm_moe_w2_band.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.vllm_moe_w2_band.restype = ctypes.c_int

    _LIB = lib
    logger.info("[prefill_sm121] loaded %s", so_path)
    return _LIB


def is_available(device: torch.device | None = None) -> bool:
    """Whether the SM121a native prefill kernels can run on ``device``."""
    return (
        _is_sm12x(device)
        and not torch.cuda.is_current_stream_capturing()
        and get_lib() is not None
    )


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"prefill_sm121.{name} failed with status {rc}")


def _get_moe_meta(device: torch.device, M: int, E: int) -> dict[str, torch.Tensor | int]:
    idx = device.index or 0
    entry = _MOE_META.get(idx)
    if entry is None or int(entry["cap_M"]) < M or int(entry["cap_E"]) < E:
        cap_M = max(M, int(entry["cap_M"]) if entry is not None else 0, 16384)
        cap_E = max(E, int(entry["cap_E"]) if entry is not None else 0, 512)
        cap_P = cap_M * 6
        max_t96 = cap_E + (cap_P + 95) // 96 + 1
        max_t128 = 4 * cap_E + (cap_P + 127) // 128 + 4
        entry = {
            "cap_M": cap_M,
            "cap_E": cap_E,
            "off": torch.empty(cap_E + 1, dtype=torch.int32, device=device),
            "cursor": torch.empty(4 * cap_E, dtype=torch.int32, device=device),
            "tiles96": torch.empty((max_t96, 4), dtype=torch.int32, device=device),
            "ntiles96": torch.empty(1, dtype=torch.int32, device=device),
            "tiles128": torch.empty((max_t128, 4), dtype=torch.int32, device=device),
            "ntiles128": torch.empty(5, dtype=torch.int32, device=device),
            "work_ctrs": torch.zeros(80, dtype=torch.uint32, device=device),
            "perm_tok": torch.empty(cap_P, dtype=torch.int32, device=device),
            "perm_w": torch.empty(cap_P, dtype=torch.float32, device=device),
            "perm_slot": torch.empty(cap_P, dtype=torch.uint8, device=device),
            "tickets": torch.zeros(cap_M * 4, dtype=torch.uint32, device=device),
        }
        _MOE_META[idx] = entry
    return entry


def _get_band_fp32(device: torch.device, max_sub: int) -> torch.Tensor:
    idx = device.index or 0
    need = max(max_sub * 256, 4 * 1024 * 1024)
    buf = _MOE_BAND_FP32.get(idx)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.float32, device=device)
        _MOE_BAND_FP32[idx] = buf
    return buf[:need]


def sparse_attn_p64_fp8(
    q_local: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_page_size: int,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    sink64: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    *,
    idx_cache: torch.Tensor | None = None,
    idx_page_size: int = 0,
    idx_indices: torch.Tensor | None = None,
    idx_lengths: torch.Tensor | None = None,
    idx_page_table: torch.Tensor | None = None,
    apply_q_rope: bool = True,
) -> None:
    """Run 64-head shared-KV sparse MLA with fused Q-RoPE + inv-RoPE -> MXFP8."""
    lib = get_lib()
    assert lib is not None
    rows = int(q_local.shape[0])
    if rows == 0:
        return
    device = q_local.device
    q_c = q_local.contiguous()
    swa_i = swa_indices.contiguous()
    swa_l = swa_lengths.contiguous()
    pos_i64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)
    pos_i64 = pos_i64.contiguous()
    cs_f32 = cos_sin if cos_sin.dtype == torch.float32 else cos_sin.to(torch.float32)
    cs_f32 = cs_f32.contiguous()
    sink_f32 = sink64 if sink64.dtype == torch.float32 else sink64.to(torch.float32)
    sink_f32 = sink_f32.contiguous()

    has_idx = (
        idx_cache is not None
        and idx_indices is not None
        and idx_lengths is not None
        and idx_page_table is not None
    )
    if has_idx:
        idx_i = idx_indices.contiguous()
        idx_l = idx_lengths.contiguous()
        idx_pt = idx_page_table
        idx_pt_stride = int(idx_pt.stride(0))
        idx_width = int(idx_i.shape[1])
        idx_ptr = idx_cache.data_ptr()
        idx_stride = int(idx_cache.stride(0)) * idx_cache.element_size()
        idx_i_ptr = idx_i.data_ptr()
        idx_l_ptr = idx_l.data_ptr()
        idx_pt_ptr = idx_pt.data_ptr()
    else:
        idx_ptr = idx_i_ptr = idx_l_ptr = idx_pt_ptr = 0
        idx_stride = idx_page_size = idx_width = idx_pt_stride = 0

    st = torch.cuda.current_stream(device).cuda_stream
    rc = lib.vllm_sparse_attn_p64_fp8(
        q_c.data_ptr(),
        swa_cache.data_ptr(),
        int(swa_cache.stride(0)) * swa_cache.element_size(),
        int(swa_page_size),
        swa_i.data_ptr(),
        swa_l.data_ptr(),
        int(swa_i.shape[1]),
        idx_ptr,
        idx_stride,
        int(idx_page_size),
        idx_i_ptr,
        idx_l_ptr,
        idx_pt_ptr,
        idx_width,
        idx_pt_stride,
        sink_f32.data_ptr(),
        pos_i64.data_ptr(),
        cs_f32.data_ptr(),
        rows,
        1 if apply_q_rope else 0,
        out_q.data_ptr(),
        out_s.data_ptr(),
        0,
        st,
    )
    _check(rc, "vllm_sparse_attn_p64_fp8")


def woa_mxfp8_rowmajor(
    o_q: torch.Tensor,
    o_s: torch.Tensor,
    woa_weight: torch.Tensor,
    woa_sf: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    *,
    groups: int = 8,
) -> None:
    """Group-outer MXFP8 x MXFP8 WO-A writing row-major [M, groups * N_g] activations."""
    lib = get_lib()
    assert lib is not None
    M = int(o_q.shape[0])
    if M == 0:
        return
    total_n, K_per_group = int(woa_weight.shape[0]), int(woa_weight.shape[1])
    N_per_group = total_n // groups
    st = torch.cuda.current_stream(o_q.device).cuda_stream
    rc = lib.vllm_woa_mxfp8_pq(
        o_q.data_ptr(),
        o_s.data_ptr(),
        woa_weight.data_ptr(),
        woa_sf.data_ptr(),
        out_q.data_ptr(),
        out_s.data_ptr(),
        M,
        N_per_group,
        K_per_group,
        groups,
        1,  # world=1 writes contiguous row-major [M, groups * N_per_group]
        st,
    )
    _check(rc, "vllm_woa_mxfp8_pq")


def can_run_moe(
    rows: int,
    plan,
    *,
    hidden: int,
    intermediate: int,
    topk: int,
    num_experts: int,
    bands: int,
    device: torch.device,
) -> bool:
    """Whether the SM121a prefill MoE path matches this layer's TP shape and weights."""
    return (
        rows >= 512
        and hidden == 5120
        and intermediate == 576
        and topk == 6
        and num_experts == 384
        and bands == 4
        and bool(getattr(plan, "narrow_codes", False))
        and bool(getattr(plan, "_has_swiglu_fusion", lambda: False)())
        and is_available(device)
    )


def moe_prep_and_w1w3(
    x_values: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_tiles: torch.Tensor,
    sfb8_13: torch.Tensor,
    narrow_13: torch.Tensor,
    base_13: torch.Tensor,
    *,
    num_experts: int,
    swiglu_limit: float,
    n_bands: int = 4,
) -> tuple[dict[str, torch.Tensor | int], torch.Tensor, torch.Tensor]:
    """Run MoE dispatch prep + warp-specialized 96x384x128 W1/W3 -> (meta, hq, hs)."""
    lib = get_lib()
    assert lib is not None
    M = int(topk_ids.shape[0])
    P = M * 6
    device = x_values.device
    meta = _get_moe_meta(device, M, num_experts)
    hq = torch.empty((P, 576), dtype=torch.uint8, device=device)
    hs = torch.empty((P, 18), dtype=torch.uint8, device=device)
    st = torch.cuda.current_stream(device).cuda_stream
    ids_is_int64 = 1 if topk_ids.dtype == torch.int64 else 0

    rc = lib.vllm_moe_prep(
        topk_ids.data_ptr(),
        ids_is_int64,
        topk_weights.data_ptr(),
        M,
        num_experts,
        meta["off"].data_ptr(),
        meta["cursor"].data_ptr(),
        meta["tiles96"].data_ptr(),
        meta["ntiles96"].data_ptr(),
        meta["tiles128"].data_ptr(),
        meta["ntiles128"].data_ptr(),
        meta["work_ctrs"].data_ptr(),
        max(42, 4 * n_bands),
        meta["perm_tok"].data_ptr(),
        meta["perm_w"].data_ptr(),
        meta["perm_slot"].data_ptr(),
        _MOE_W2_SLICE_CAP,
        st,
    )
    _check(rc, "vllm_moe_prep")

    max_t96 = num_experts + (P + 95) // 96 + 1
    rc = lib.vllm_moe_w1w3_ws96(
        x_values.data_ptr(),
        x_scales.data_ptr(),
        w13_tiles.data_ptr(),
        sfb8_13.data_ptr(),
        narrow_13.data_ptr(),
        base_13.data_ptr(),
        meta["perm_tok"].data_ptr(),
        meta["perm_w"].data_ptr(),
        meta["tiles96"].data_ptr(),
        meta["ntiles96"].data_ptr(),
        max_t96,
        hq.data_ptr(),
        hs.data_ptr(),
        num_experts,
        float(swiglu_limit if swiglu_limit is not None else 0.0),
        st,
    )
    _check(rc, "vllm_moe_w1w3_ws96")
    return meta, hq, hs


def moe_w2_band_direct(
    meta: dict[str, torch.Tensor | int],
    hq: torch.Tensor,
    hs: torch.Tensor,
    w2_tiles: torch.Tensor,
    w2_tails: torch.Tensor,
    sfb8_2: torch.Tensor,
    narrow_2: torch.Tensor,
    base_2: torch.Tensor,
    shared: torch.Tensor | None,
    send_band: torch.Tensor,
    recv_self: torch.Tensor,
    *,
    M: int,
    num_experts: int,
    local: int,
    rank: int,
    world: int,
    band_idx: int,
    cb256_0: int,
    ncb256: int,
    ab_remap: bool,
) -> None:
    """Run one 48-SM persistent W2 band + L2 ordered combine directly into DirectMesh buffers."""
    lib = get_lib()
    assert lib is not None
    device = hq.device
    max_sub = min(M, _MOE_W2_SLICE_CAP)
    band_fp32 = _get_band_fp32(device, max_sub)
    st = torch.cuda.current_stream(device).cuda_stream
    wctr_ptr = meta["work_ctrs"].data_ptr() + band_idx * 16
    rc = lib.vllm_moe_w2_band(
        hq.data_ptr(),
        hs.data_ptr(),
        w2_tiles.data_ptr(),
        w2_tails.data_ptr(),
        sfb8_2.data_ptr(),
        narrow_2.data_ptr(),
        base_2.data_ptr(),
        meta["perm_tok"].data_ptr(),
        meta["perm_slot"].data_ptr(),
        meta["tiles128"].data_ptr(),
        meta["ntiles128"].data_ptr(),
        wctr_ptr,
        band_fp32.data_ptr(),
        meta["tickets"].data_ptr(),
        shared.data_ptr() if shared is not None else 0,
        send_band.data_ptr(),
        recv_self.data_ptr(),
        0,
        M,
        num_experts,
        local,
        rank,
        world,
        cb256_0,
        ncb256,
        _MOE_W2_SLICE_CAP,
        1 if ab_remap else 0,
        st,
    )
    _check(rc, "vllm_moe_w2_band")
