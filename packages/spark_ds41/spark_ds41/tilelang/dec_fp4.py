# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode MXFP4 dense projections (DEC_FP4) and FP8 router gate (DEC_GATE) for SM121.

All paths default OFF (``SPARK_DS41F_DEC_FP4=0``, ``SPARK_DS41F_DEC_GATE=0``) so
``profile=exact`` allocates zero extra weights, declares zero extra kernels, and
executes bit-identically to stock.

Bitmask ``SPARK_DS41F_DEC_FP4`` (0..15):
  - bit 0 (1): shared expert ``gate_up_proj`` and ``down_proj``
  - bit 1 (2): attention ``wo_b``
  - bit 2 (4): attention ``wo_a`` (fused MXFP8 epilogue, no BF16 round-trip)
  - bit 3 (8): attention ``wq_b`` (never ``indexer.wq_b``)

Only target decoder layers ``skip <= layer_idx < num_hidden_layers - 1`` (default
``skip=2`` -> ``L2..L38``, 37 layers; never draft layers ``is_draft=True``) attach
decode MXFP4 weights. Original FP8/BF16 weights are never mutated so prefill and
rows above ``dec_fp4_max_rows`` stay exact.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations
# eagerly so symbolic tensor shapes resolve at trace time.
import os
from typing import Optional

import tilelang
import tilelang.language as T
import torch
from vllm.logger import init_logger

from . import pdl
from .gemm import (
    SF_BLOCK,
    SF_WORD_K,
    bf16_shards,
    block_scale_words,
    scale_words,
    unpack_weight_tiles,
)
from .moe import FP4_TMA_K, tile_expert_weights

logger = init_logger(__name__)

DEC_FP4_SHARED = 1
DEC_FP4_WO_B = 2
DEC_FP4_WO_A = 4
DEC_FP4_WQ_B = 8

_FP8_MAX_INV = 1.0 / 448.0
_FP8_AMAX_FLOOR = 1e-4
_E2M1_MAX_INV = 1.0 / 6.0
_E2M1_AMAX_FLOOR = 6.0 * (2.0**-126)
_E2M1_POS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw, 0)
    except ValueError:
        logger.warning("[dec_fp4] ignoring invalid %s=%r (default %d)", name, raw, default)
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    logger.warning("[dec_fp4] ignoring invalid %s=%r (default %s)", name, raw, default)
    return default


def dec_fp4_mask() -> int:
    """Bitmask of dense projections quantized to MXFP4 for decode (0..15, default 0)."""
    val = _env_int("SPARK_DS41F_DEC_FP4", 0)
    return max(0, val) & 0xF


def dec_fp4_skip() -> int:
    """Leading target layers skipped by DEC_FP4 (default 2 -> L2..L38)."""
    return max(0, _env_int("SPARK_DS41F_DEC_FP4_SKIP", 2))


def dec_fp4_max_rows() -> int:
    """Maximum decode row count dispatched to MXFP4 kernels (default 16)."""
    return max(1, _env_int("SPARK_DS41F_DEC_FP4_MAX_ROWS", 16))


def dec_gate_enabled() -> bool:
    """Whether the target router gate uses row-wise MXFP8 partials (default False)."""
    return _env_bool("SPARK_DS41F_DEC_GATE", False)


def dec_gate_max_rows() -> int:
    """Maximum decode row count dispatched to FP8 router gate (default 256)."""
    return max(1, _env_int("SPARK_DS41F_DEC_GATE_MAX_ROWS", 256))


def dec_fp4_block_config(n: int, k: int) -> tuple[int, int]:
    """Select ``(block_N, threads)`` for ``mxfp8_mxfp4_gemv_decode``."""
    if n <= 2048 or n % 64 != 0:
        return 32, 64
    return 64, 128


def _e2m1_mag_round_nearest_even(av: torch.Tensor) -> torch.Tensor:
    """Round non-negative FP32 values to E2M1 magnitude codes ``0..7`` (nearest-even)."""
    return (
        (av > 0.25).to(torch.uint8)
        + (av >= 0.75).to(torch.uint8)
        + (av > 1.25).to(torch.uint8)
        + (av >= 1.75).to(torch.uint8)
        + (av > 2.5).to(torch.uint8)
        + (av >= 3.5).to(torch.uint8)
        + (av > 5.0).to(torch.uint8)
    )


def _quantize_fp32_slice_mxfp4_mse(
    x: torch.Tensor,
    pos_lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized ``{e0, e0 - 1}`` MSE-optimal E2M1 + UE8M0 quantization on ``[R, G, 32]`` FP32.

    Returns ``(packed_u8 [R, G * 16], exp_u8 [R, G])``.
    """
    r, k_groups, _ = x.shape
    ax = x.abs()
    amax = ax.amax(dim=-1)
    is_zero = amax == 0.0
    clamped = torch.clamp(amax, min=_E2M1_AMAX_FLOOR)
    raw = clamped * _E2M1_MAX_INV
    bits = raw.view(torch.int32)
    e0 = (((bits - 1) >> 23) + 1).clamp(0, 254)
    e0 = torch.where(is_zero, torch.full_like(e0, 127), e0)
    e1 = (e0 - 1).clamp(min=0)

    # Candidate e0 (exact range, no clipping)
    ax_s0 = torch.ldexp(ax, (127 - e0).unsqueeze(-1))
    mag0 = _e2m1_mag_round_nearest_even(ax_s0)
    dq0 = torch.ldexp(pos_lut[mag0.to(torch.long)], (e0 - 127).unsqueeze(-1))
    mse0 = ((ax - dq0) ** 2).sum(dim=-1)
    del ax_s0, dq0

    # Candidate e0 - 1 (doubles resolution on non-outliers at slight outlier clip)
    ax_s1 = torch.ldexp(ax, (127 - e1).unsqueeze(-1))
    mag1 = _e2m1_mag_round_nearest_even(ax_s1)
    dq1 = torch.ldexp(pos_lut[mag1.to(torch.long)], (e1 - 127).unsqueeze(-1))
    mse1 = ((ax - dq1) ** 2).sum(dim=-1)
    del ax_s1, dq1, ax

    use_e1 = (~is_zero) & (mse1 < mse0)
    e_best = torch.where(use_e1, e1, e0).to(torch.uint8)
    mag_best = torch.where(use_e1.unsqueeze(-1), mag1, mag0)
    del mag0, mag1, mse0, mse1

    sign_bit = ((x < 0.0) & (mag_best != 0)).to(torch.uint8) << 3
    nibbles = (sign_bit | mag_best).view(r, k_groups * 16, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed, e_best


@torch.no_grad()
def quantize_fp8_to_mxfp4_mse(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_N: int = 64,
    *,
    tilelang_weight: Optional[torch.Tensor] = None,
    tilelang_weight_packed: bool = False,
    max_slice_rows: int = 2048,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Quantize a block-32 FP8 weight to tiled MXFP4 using ``{e0, e0 - 1}`` MSE search.

    Handles both row-major and ``TILE_CONTIGUOUS_FP8`` packed weights without ever
    mutating the source tensors. Processes rows in bounded slices (``<= 2048`` rows
    and ``< 35 MiB`` temporary GPU RAM), then tiles with ``tile_expert_weights``.

    Returns ``(w4_tiles, w4_tails, w4_sf)``:
      - ``w4_tiles``: ``[N // block_N * (K // 128), block_N, 64]`` ``torch.int8``
      - ``w4_tails``: ``[N // block_N, block_N, 32]`` ``torch.uint8`` if ``K % 128 == 64`` else ``None``
      - ``w4_sf``: ``[N, ceil(K / 128)]`` ``torch.uint32`` (trailing bytes zero-padded)
    """
    n, k = map(int, weight.shape)
    if n % block_N != 0:
        raise ValueError(f"N={n} must be a multiple of block_N={block_N}")
    if k < 128 or k % 64 != 0:
        raise ValueError(f"K={k} must be a multiple of 64 and at least 128")

    device = weight.device
    if tilelang_weight_packed:
        packed_src = tilelang_weight if tilelang_weight is not None else weight
        w_rm = unpack_weight_tiles(packed_src, n, k)
    else:
        w_rm = weight

    scales_u8 = weight_scale_inv.detach().view(torch.uint8)
    k_groups = k // SF_BLOCK
    if scales_u8.ndim != 2 or scales_u8.shape[1] != k_groups:
        raise ValueError(
            f"weight_scale_inv shape {tuple(scales_u8.shape)} incompatible with ({n}, {k})"
        )
    block32_rows = scales_u8.shape[0] * 32 == n
    if not block32_rows and scales_u8.shape[0] != n:
        raise ValueError(
            f"weight_scale_inv rows {scales_u8.shape[0]} must be N ({n}) or N//32 ({n // 32})"
        )

    # Cap temporary working set well under 35 MiB even for K=5120 (~1.5M FP32 elems = 6 MiB).
    mem_rows = max(32, ((1536 * 1024) // k) // 32 * 32)
    step = min(max_slice_rows, mem_rows, n)
    if step < n and step % 32 != 0:
        step = max(32, (step // 32) * 32)

    sf_words = scale_words(k)
    w4_packed = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    # Zero-initialized so trailing bytes (e.g. K=576 -> 18 of 20 bytes) are zero-padded.
    sf_bytes = torch.zeros((n, 4 * sf_words), dtype=torch.uint8, device=device)
    pos_lut = torch.tensor(_E2M1_POS_VALUES, dtype=torch.float32, device=device)
    ones_cache: dict[int, torch.Tensor] = {}

    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        r = r1 - r0
        wf = w_rm[r0:r1].to(torch.float32).view(r, k_groups, SF_BLOCK)
        if block32_rows:
            sb0 = r0 // 32
            sb1 = (r1 + 31) // 32
            exp_slice = scales_u8[sb0:sb1].repeat_interleave(32, dim=0)
            off = r0 - sb0 * 32
            exp_slice = exp_slice[off : off + r]
        else:
            exp_slice = scales_u8[r0:r1]
        ones = ones_cache.get(r)
        if ones is None:
            ones = torch.ones((r, k_groups), dtype=torch.float32, device=device)
            ones_cache[r] = ones
        scale_f32 = torch.ldexp(ones, exp_slice.to(torch.int32) - 127)
        x = wf * scale_f32.unsqueeze(-1)
        del wf, scale_f32
        packed, exp_best = _quantize_fp32_slice_mxfp4_mse(x, pos_lut)
        del x
        w4_packed[r0:r1] = packed
        sf_bytes[r0:r1, :k_groups] = exp_best
        del packed, exp_best

    if tilelang_weight_packed:
        del w_rm

    w4_tiles, w4_tails = tile_expert_weights(
        w4_packed.view(torch.int8).unsqueeze(0), block_N
    )
    del w4_packed
    w4_sf = sf_bytes.contiguous().view(torch.uint32)
    return w4_tiles, w4_tails, w4_sf


@torch.no_grad()
def quantize_bf16_to_mxfp8_rowwise(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, K]`` BF16 weight to per-row 1x32 MXFP8 ``(w_fp8, w_sf_u32)``.

    Never mutates ``weight``.
    """
    n, k = map(int, weight.shape)
    if k % SF_BLOCK != 0:
        raise ValueError(f"K={k} must be divisible by {SF_BLOCK}")
    device = weight.device
    k_groups = k // SF_BLOCK
    sf_words = scale_words(k)

    wf = weight.detach().to(torch.float32).view(n, k_groups, SF_BLOCK)
    amax = wf.abs().amax(dim=-1)
    floored = torch.clamp(amax, min=_FP8_AMAX_FLOOR)
    raw = floored * _FP8_MAX_INV
    bits = raw.view(torch.int32)
    exp_i32 = (((bits - 1) >> 23) + 1).clamp(0, 254)
    inv_scale = torch.ldexp(
        torch.ones_like(amax),
        127 - exp_i32,
    )
    w_fp8 = (wf * inv_scale.unsqueeze(-1)).reshape(n, k).to(torch.float8_e4m3fn).contiguous()

    sf_bytes = torch.zeros((n, 4 * sf_words), dtype=torch.uint8, device=device)
    sf_bytes[:, :k_groups] = exp_i32.to(torch.uint8)
    w_sf = sf_bytes.contiguous().view(torch.uint32)
    return w_fp8, w_sf


# ---------------------------------------------------------------------------
# SM121 TileLang Kernels (T.mma_gemm_blockscaled, shards=1, zero _scratch)
# ---------------------------------------------------------------------------


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def mxfp8_mxfp4_gemv_decode(
    N: int,
    K: int,
    block_N: int = 64,
    num_stages: int = 3,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """Single-launch decode GEMM ``C[M, N] = (A * SFA) @ (B * SFB)^T`` (MXFP8 x MXFP4).

    Handles both ``K % 128 == 0`` (e.g. ``wq_b (8192,1280)``, ``wo_b (5120,2048)``,
    ``shared.gate_up (1152,5120)``) and ``K % 128 == 64`` (e.g. ``shared.down (5120,576)``)
    via a 64-col ``cp.async`` tail into ``B_shared``. Uses ``block_M = 16`` with
    clamped row loads ``T.min(by * 16 + i, M - 1)``, ``pdl.chain()``, and
    ``eviction_policy="evict_first"`` on TMA weight loads.
    """
    if isinstance(out_dtype, str):
        out_dtype = getattr(T, out_dtype)
    block_M = 16
    block_K = FP4_TMA_K
    k_full, tail = divmod(K, block_K)
    assert tail in (0, 64) and k_full >= 1, "K must be a multiple of 64, at least 128"
    assert N % block_N == 0, "N must be a multiple of block_N"
    assert threads >= 32 and threads % 32 == 0
    stages = num_stages
    assert stages >= 2

    k_blocks = k_full + (1 if tail else 0)
    n_blocks = N // block_N
    sf_words = scale_words(K)
    row_segments = block_K // 16
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    sfb_copies = tilelang.cdiv(block_N, threads)
    tail_groups = tail // 16
    bt_copies = tilelang.cdiv(block_N * tail_groups, threads) if tail else 0

    M = T.dynamic("M")
    Mp = T.dynamic("Mp")
    b_shape = (n_blocks * k_full, block_N, block_K)
    bt_shape = (n_blocks, block_N, tail // 2)

    @T.macro
    def load_k_tile(A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, ko, s, max_ko):  # fmt: skip
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if always_full:
            tile = bx * k_full + ko
            T.tma_copy(
                B[tile : tile + 1, 0:block_N, 0:block_K],
                B_shared[s : s + 1, :, :],
                barrier=loaded[s],
                eviction_policy="evict_first",
            )
            if tx < 32:
                T.barrier_arrive(loaded[s])
        else:
            if ko < k_full:
                tile = bx * k_full + ko
                T.tma_copy(
                    B[tile : tile + 1, 0:block_N, 0:block_K],
                    B_shared[s : s + 1, :, :],
                    barrier=loaded[s],
                    eviction_policy="evict_first",
                )
                if tx < 32:
                    T.barrier_arrive(loaded[s])
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    for c in T.unroll(bt_copies):
                        e = c * threads + tx
                        if e < block_N * tail_groups:
                            n = e // tail_groups
                            g = e % tail_groups
                            T.ptx_cp_async(
                                T.access_ptr(B_shared[s, n, g * 16], "w", 8),
                                T.access_ptr(BT[bx, n, g * 8], "r", 8),
                                8,
                            )
        for c in T.unroll(sfb_copies):
            j = c * threads + tx
            if j < block_N:
                T.ptx_cp_async(
                    T.access_ptr(SFB_shared[s, j, 0], "w", 1),
                    T.access_ptr(SFB[bx * block_N + j, ko], "r", 1),
                    1,
                )
        columns = (
            row_segments
            if always_full
            else T.if_then_else(ko < k_full, row_segments, tail_groups)
        )
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments and e % row_segments < columns:
                r = e // row_segments
                seg = e % row_segments
                src_row = T.min(by * block_M + r, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(A_shared[s, r, seg * 16], "w", 16),
                    T.access_ptr(A[src_row, ko * block_K + seg * 16], "r", 16),
                    16,
                )
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                src_row = T.min(by * block_M + i, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[src_row, ko], "r", 1),
                    1,
                )
        T.ptx_commit_group()

    @T.macro
    def k_step(A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
               loaded, bx, by, tx, C_local, ko, s, phase, nxt_s, do_load, max_ko):  # fmt: skip
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, nxt, nxt_s, max_nxt,
                )
            elif nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, nxt, nxt_s, max_nxt,
                )
        if max_ko < k_full:
            T.barrier_wait(loaded[s], phase)
        elif ko < k_full:
            T.barrier_wait(loaded[s], phase)
        if do_load:
            if max_nxt < k_blocks:
                T.ptx_wait_group(stages - 1)
            elif nxt < k_blocks:
                T.ptx_wait_group(stages - 1)
            else:
                T.ptx_wait_group(k_blocks - 1 - max_ko)
        else:
            T.ptx_wait_group(k_blocks - 1 - max_ko)
        T.sync_threads()
        if max_ko < k_full:
            T.mma_gemm_blockscaled(
                A_shared[s, :, :],
                B_shared[s, :, :],
                C_local,
                SFA_shared[s, :, :],
                SFB_shared[s, :, :],
                transpose_B=True,
                k_start=0,
                sf_a_granularity_k=SF_BLOCK,
                sf_b_granularity_k=SF_BLOCK,
            )
        else:
            if ko < k_full:
                T.mma_gemm_blockscaled(
                    A_shared[s, :, :],
                    B_shared[s, :, :],
                    C_local,
                    SFA_shared[s, :, :],
                    SFB_shared[s, :, :],
                    transpose_B=True,
                    k_start=0,
                    sf_a_granularity_k=SF_BLOCK,
                    sf_b_granularity_k=SF_BLOCK,
                )
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    T.mma_gemm_blockscaled(
                        A_shared[s, :, 0:tail],
                        B_shared[s, :, 0:tail],
                        C_local,
                        SFA_shared[s, :, :],
                        SFB_shared[s, :, :],
                        transpose_B=True,
                        k_start=0,
                        sf_a_granularity_k=SF_BLOCK,
                        sf_b_granularity_k=SF_BLOCK,
                    )

    @T.macro
    def body(A, SFA, B, BT, SFB, C):
        with T.Kernel(n_blocks, T.ceildiv(M, block_M), threads=threads) as (bx, by):
            pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K), T.float4_e2m1_unpacked
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()
            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                T.clear(C_local)
                for p in T.unroll(stages - 1):
                    if p < k_blocks:
                        load_k_tile(
                            A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared,
                            SFB_shared, loaded, bx, by, tx, p, p, p,
                        )
                period = 2 * stages
                full_groups = k_blocks // period
                rem = k_blocks % period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            max_ko = (full_groups - 1) * period + ko_inner
                            k_step(
                                A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared,
                                SFB_shared, loaded, bx, by, tx, C_local, ko,
                                ko_inner % stages, ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, BT, SFB, A_shared, B_shared, SFA_shared,
                        SFB_shared, loaded, bx, by, tx, C_local, ko,
                        ko % stages, (ko // stages) % 2,
                        (ko + stages - 1) % stages, ko + stages - 1 < k_blocks, ko,
                    )
                for i, j in T.Parallel(block_M, block_N):
                    if by * block_M + i < M:
                        C[by * block_M + i, bx * block_N + j] = T.cast(
                            C_local[i, j], out_dtype
                        )

    if tail:

        @T.prim_func
        def dec_fp4_gemv_tail(
            A: T.Tensor((Mp, K), T.float8_e4m3fn),
            SFA: T.Tensor((Mp, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: T.Tensor((N, sf_words), T.uint32),
            C: T.Tensor((M, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, C)

        return dec_fp4_gemv_tail

    @T.prim_func
    def dec_fp4_gemv(
        A: T.Tensor((Mp, K), T.float8_e4m3fn),
        SFA: T.Tensor((Mp, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB: T.Tensor((N, sf_words), T.uint32),
        C: T.Tensor((M, N), out_dtype),
    ):
        body(A, SFA, B, None, SFB, C)

    return dec_fp4_gemv


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def mxfp8_mxfp4_woa_cast_decode(
    N_part: int = 1024,
    K_part: int = 4096,
    groups: int = 2,
    block_N: int = 32,
    num_stages: int = 3,
    threads: int = 64,
):
    """Grouped decode WO-A MXFP8 x MXFP4 GEMM with fused MXFP8 epilogue.

    Directly writes ``(Q [M, groups * N_part] E4M3, S [M, groups * N_part // 32] uint8)``
    for ``wo_b`` with no intermediate BF16 round-trip or split-K partials.
    """
    block_M = 16
    block_K = FP4_TMA_K
    assert K_part >= block_K and K_part % block_K == 0
    assert N_part % block_N == 0 and block_N % SF_BLOCK == 0
    assert groups >= 1
    assert threads >= 32 and threads % 32 == 0
    num_warps = threads // 32
    assert block_M % num_warps == 0
    stages = num_stages
    assert stages >= 2

    k_blocks = K_part // block_K
    n_tiles_per_group = N_part // block_N
    total_N = groups * N_part
    total_K = groups * K_part
    total_n_blocks = groups * n_tiles_per_group
    sf_words = scale_words(K_part)
    total_sf_words = groups * sf_words
    row_segments = block_K // 16
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    sfb_copies = tilelang.cdiv(block_N, threads)
    row_iters = block_M // num_warps
    g32_count = block_N // SF_BLOCK

    M = T.dynamic("M")
    Mp = T.dynamic("Mp")
    b_shape = (total_n_blocks * k_blocks, block_N, block_K)

    @T.macro
    def load_k_tile(A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, a_k0, a_sf0, ko, s):  # fmt: skip
        tile = bx * k_blocks + ko
        T.tma_copy(
            B[tile : tile + 1, 0:block_N, 0:block_K],
            B_shared[s : s + 1, :, :],
            barrier=loaded[s],
            eviction_policy="evict_first",
        )
        if tx < 32:
            T.barrier_arrive(loaded[s])
        for c in T.unroll(sfb_copies):
            j = c * threads + tx
            if j < block_N:
                T.ptx_cp_async(
                    T.access_ptr(SFB_shared[s, j, 0], "w", 1),
                    T.access_ptr(SFB[bx * block_N + j, ko], "r", 1),
                    1,
                )
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments:
                r = e // row_segments
                seg = e % row_segments
                src_row = T.min(by * block_M + r, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(A_shared[s, r, seg * 16], "w", 16),
                    T.access_ptr(A[src_row, a_k0 + ko * block_K + seg * 16], "r", 16),
                    16,
                )
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                src_row = T.min(by * block_M + i, M - 1)
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[src_row, a_sf0 + ko], "r", 1),
                    1,
                )
        T.ptx_commit_group()

    @T.macro
    def k_step(A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
               loaded, bx, by, tx, a_k0, a_sf0, C_local, ko, s, phase, nxt_s,
               do_load, max_ko):  # fmt: skip
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, a_k0, a_sf0, nxt, nxt_s,
                )
            elif nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, SFB, A_shared, B_shared, SFA_shared, SFB_shared,
                    loaded, bx, by, tx, a_k0, a_sf0, nxt, nxt_s,
                )
        T.barrier_wait(loaded[s], phase)
        if do_load:
            if max_nxt < k_blocks:
                T.ptx_wait_group(stages - 1)
            elif nxt < k_blocks:
                T.ptx_wait_group(stages - 1)
            else:
                T.ptx_wait_group(k_blocks - 1 - max_ko)
        else:
            T.ptx_wait_group(k_blocks - 1 - max_ko)
        T.sync_threads()
        T.mma_gemm_blockscaled(
            A_shared[s, :, :],
            B_shared[s, :, :],
            C_local,
            SFA_shared[s, :, :],
            SFB_shared[s, :, :],
            transpose_B=True,
            k_start=0,
            sf_a_granularity_k=SF_BLOCK,
            sf_b_granularity_k=SF_BLOCK,
        )

    @T.prim_func
    def dec_fp4_woa_cast(
        A: T.Tensor((Mp, total_K), T.float8_e4m3fn),
        SFA: T.Tensor((Mp, total_sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB: T.Tensor((total_N, sf_words), T.uint32),
        Q: T.Tensor((M, total_N), T.float8_e4m3fn),
        S: T.Tensor((M, total_N // SF_BLOCK), T.uint8),
    ):
        with T.Kernel(total_n_blocks, T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            pdl.chain()
            g = bx // n_tiles_per_group
            a_k0 = g * K_part
            a_sf0 = g * sf_words
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K), T.float4_e2m1_unpacked
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            C_shared = T.alloc_shared((block_M, block_N), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            tx = T.get_thread_binding()
            with T.sblock("gemm"):
                loaded = T.alloc_barrier([32] * stages)
                T.clear(C_local)
                for p in T.unroll(stages - 1):
                    if p < k_blocks:
                        load_k_tile(
                            A, SFA, B, SFB, A_shared, B_shared, SFA_shared,
                            SFB_shared, loaded, bx, by, tx, a_k0, a_sf0, p, p,
                        )
                period = 2 * stages
                full_groups = k_blocks // period
                rem = k_blocks % period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            max_ko = (full_groups - 1) * period + ko_inner
                            k_step(
                                A, SFA, B, SFB, A_shared, B_shared, SFA_shared,
                                SFB_shared, loaded, bx, by, tx, a_k0, a_sf0,
                                C_local, ko, ko_inner % stages,
                                ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, SFB, A_shared, B_shared, SFA_shared,
                        SFB_shared, loaded, bx, by, tx, a_k0, a_sf0, C_local,
                        ko, ko % stages, (ko // stages) % 2,
                        (ko + stages - 1) % stages, ko + stages - 1 < k_blocks, ko,
                    )
                T.sync_threads()
                for i, j in T.Parallel(block_M, block_N):
                    C_shared[i, j] = C_local[i, j]
                T.sync_threads()

                warp = tx // 32
                lane = tx % 32
                val = T.alloc_var(T.float32)
                amax = T.alloc_var(T.float32)
                for r_it in T.unroll(row_iters):
                    row_local = r_it * num_warps + warp
                    m = by * block_M + row_local
                    if m < M:
                        for g32 in T.unroll(g32_count):
                            val = C_shared[row_local, g32 * SF_BLOCK + lane]
                            amax = T.abs(val)
                            for sh in T.unroll(5):
                                amax = T.max(amax, T.shfl_xor(amax, 1 << (4 - sh)))
                            floored = T.max(amax, T.float32(_FP8_AMAX_FLOOR))
                            bits = T.reinterpret(
                                floored * T.float32(_FP8_MAX_INV), T.uint32
                            )
                            biased_exp = T.min(
                                ((bits - T.uint32(1)) >> 23) + T.uint32(1),
                                T.uint32(254),
                            )
                            sf_inv = T.reinterpret(
                                (T.uint32(254) - biased_exp) << 23, T.float32
                            )
                            Q[m, bx * block_N + g32 * SF_BLOCK + lane] = T.cast(
                                val * sf_inv, T.float8_e4m3fn
                            )
                            if lane == 0:
                                S[m, (bx * block_N + g32 * SF_BLOCK) // SF_BLOCK] = (
                                    T.cast(biased_exp, T.uint8)
                                )

    return dec_fp4_woa_cast


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
)
def mxfp8_gate_partials(
    N: int = 384,
    K: int = 5120,
    shards: int = 8,
    block_M: int = 16,
    block_N: int = 64,
    block_K: int = 128,
    num_stages: int = 3,
    threads: int = 128,
):
    """Split-K MXFP8 router gate partials with per-row 1x32 UE8M0 weight scales.

    For ``N=384, K=5120, shards=8, block_N=64, block_K=128`` this launches exact
    ``6 * 8 = 48`` CTAs per M-tile on GB10, matching ``bf16_gemm_partials``'s
    ``P[shards, M, N]`` FP32 partials layout for direct consumption by ``route_partials``.
    """
    assert K % block_K == 0 and block_K % 64 == 0 and (K // block_K) % shards == 0
    shard_blocks = K // block_K // shards
    M = T.dynamic("M")
    Mp = T.dynamic("Mp")
    in_dtype = T.float8_e4m3fn
    sf_words = scale_words(K)
    block_words = block_scale_words(block_K)

    @T.prim_func
    def gate_mxfp8_partials(
        A: T.Tensor((Mp, K), in_dtype),
        B: T.Tensor((N, K), in_dtype),
        SFA: T.Tensor((Mp, sf_words), T.uint32),
        SFB: T.Tensor((N, sf_words), T.uint32),
        P: T.Tensor((shards, M, N), T.float32),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), shards, T.ceildiv(M, block_M), threads=threads
        ) as (bx, s, by):
            pdl.chain()
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared((block_N, block_K), in_dtype)
            SFA_shared = T.alloc_shared((block_M, block_words), T.uint32)
            SFB_shared = T.alloc_shared((block_N, block_words), T.uint32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for kb in T.Pipelined(shard_blocks, num_stages=num_stages):
                ko = s * shard_blocks + kb
                for i, k in T.Parallel(block_M, block_K):
                    A_shared[i, k] = A[
                        T.min(by * block_M + i, M - 1), ko * block_K + k
                    ]
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                word0 = ko * block_K // SF_WORD_K
                for i, w in T.Parallel(block_M, block_words):
                    SFA_shared[i, w] = SFA[
                        T.min(by * block_M + i, M - 1),
                        T.min(word0 + w, sf_words - 1),
                    ]
                for j, w in T.Parallel(block_N, block_words):
                    row = T.min(bx * block_N + j, N - 1)
                    SFB_shared[j, w] = SFB[
                        row,
                        T.min(word0 + w, sf_words - 1),
                    ]
                T.mma_gemm_blockscaled(
                    A_shared,
                    B_shared,
                    C_local,
                    SFA_shared,
                    SFB_shared,
                    transpose_B=True,
                    k_start=ko * block_K % SF_WORD_K,
                    sf_a_granularity_k=SF_BLOCK,
                    sf_b_granularity_k=SF_BLOCK,
                )
            T.copy(C_local, P[s, by * block_M, bx * block_N])

    return gate_mxfp8_partials


# ---------------------------------------------------------------------------
# Load-time Attachment Hook
# ---------------------------------------------------------------------------


def _attach_linear_dec_fp4(layer, max_rows: int) -> bool:
    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale_inv", None)
    if (
        weight is None
        or scale is None
        or weight.is_meta
        or weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
    ):
        return False
    n, k = map(int, weight.shape)
    if n == 0 or k < 128 or k % 64 != 0:
        return False
    block_n, threads = dec_fp4_block_config(n, k)
    if n % block_n != 0:
        return False
    tiles, tails, sf = quantize_fp8_to_mxfp4_mse(
        weight,
        scale,
        block_N=block_n,
        tilelang_weight=getattr(layer, "tilelang_weight", None),
        tilelang_weight_packed=bool(getattr(layer, "tilelang_weight_packed", False)),
    )
    layer.dec_fp4_tiles = tiles
    layer.dec_fp4_tails = tails
    layer.dec_fp4_sf = sf
    layer.dec_fp4_config = {
        "N": n,
        "K": k,
        "block_N": block_n,
        "num_stages": 3,
        "threads": threads,
    }
    layer.dec_fp4_max_rows = max_rows
    return True


def _attach_woa_dec_fp4(wo_a, max_rows: int) -> bool:
    weight = getattr(wo_a, "weight", None)
    scale = getattr(wo_a, "tilelang_weight_sf", None)
    groups = int(getattr(wo_a, "groups", 0))
    if (
        weight is None
        or scale is None
        or weight.is_meta
        or weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
        or groups <= 0
    ):
        return False
    n_total, k_part = map(int, weight.shape)
    if n_total == 0 or n_total % groups != 0 or k_part < 128 or k_part % 128 != 0:
        return False
    n_part = n_total // groups
    block_n = 32
    if n_part % block_n != 0:
        return False
    tiles, tails, sf = quantize_fp8_to_mxfp4_mse(
        weight,
        scale,
        block_N=block_n,
        tilelang_weight_packed=False,
    )
    assert tails is None
    wo_a.dec_fp4_tiles = tiles
    wo_a.dec_fp4_sf = sf
    wo_a.dec_fp4_config = {
        "N_part": n_part,
        "K_part": k_part,
        "groups": groups,
        "block_N": block_n,
        "num_stages": 3,
        "threads": 64,
    }
    wo_a.dec_fp4_max_rows = max_rows
    return True


def _attach_gate_fp8(gate, max_rows: int) -> bool:
    weight = getattr(gate, "weight", None)
    if (
        weight is None
        or weight.is_meta
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
    ):
        return False
    n, k = map(int, weight.shape)
    if n == 0 or n % 64 != 0 or k < 128 or k % 128 != 0:
        return False
    shards = bf16_shards(n, k)
    if shards <= 1 or (k // 128) % shards != 0:
        return False
    w_fp8, w_sf = quantize_bf16_to_mxfp8_rowwise(weight)
    gate.dec_gate_fp8_weight = w_fp8
    gate.dec_gate_fp8_sf = w_sf
    gate.dec_gate_max_rows = max_rows
    gate.dec_gate_shards = shards
    return True


def attach_dec_fp4_weights(model) -> dict[str, int]:
    """Attach decode MXFP4 and/or FP8 router gate shadow weights after loading.

    Strict eligibility:
      - No-op when ``SPARK_DS41F_DEC_FP4=0`` and ``SPARK_DS41F_DEC_GATE=0``.
      - Never attaches to draft layers (``is_draft=True``).
      - Never attaches to ``indexer.wq_b``.
      - ``DEC_FP4`` targets strictly ``skip <= layer_idx < num_hidden_layers - 1``
        (default ``skip=2`` -> ``L2..L38`` = 37 layers on 40-layer DeepSeek-V4.1).
      - ``DEC_GATE`` targets all non-draft target MoE gates (``[384, 5120]``).
    """
    mask = dec_fp4_mask()
    gate_on = dec_gate_enabled()
    counts = {"shared": 0, "wo_b": 0, "wo_a": 0, "wq_b": 0, "gate": 0}
    if mask == 0 and not gate_on:
        return counts

    skip = dec_fp4_skip()
    fp4_max_rows = dec_fp4_max_rows()
    gate_max_rows = dec_gate_max_rows()

    inner = getattr(model, "model", model)
    config = getattr(inner, "config", getattr(model, "config", None))
    num_layers = int(getattr(config, "num_hidden_layers", 40))
    layers = getattr(inner, "layers", None)
    if layers is None:
        return counts

    start_layer = int(getattr(inner, "start_layer", 0))
    end_layer = int(getattr(inner, "end_layer", len(layers)))

    for layer_idx in range(start_layer, end_layer):
        layer = layers[layer_idx]
        attn = getattr(layer, "attn", None)
        ffn = getattr(layer, "ffn", None)
        if attn is None or ffn is None:
            continue
        is_draft = bool(
            getattr(layer, "_is_draft", False)
            or getattr(attn, "is_draft", False)
            or layer_idx >= num_layers
        )
        if is_draft:
            continue

        if gate_on:
            gate = getattr(ffn, "gate", None)
            if gate is not None and _attach_gate_fp8(gate, gate_max_rows):
                counts["gate"] += 1

        # DEC_FP4 applies strictly to L[skip .. num_layers - 2] (default L2..L38 = 37 layers).
        if mask == 0 or layer_idx < skip or layer_idx >= num_layers - 1:
            continue

        if mask & DEC_FP4_SHARED:
            shared = getattr(ffn, "shared_experts", None)
            if shared is not None and not getattr(ffn, "_zero_ffn_shard", False):
                gu = getattr(shared, "gate_up_proj", None)
                dn = getattr(shared, "down_proj", None)
                ok_gu = gu is not None and _attach_linear_dec_fp4(gu, fp4_max_rows)
                ok_dn = dn is not None and _attach_linear_dec_fp4(dn, fp4_max_rows)
                if ok_gu or ok_dn:
                    counts["shared"] += 1

        wo = getattr(attn, "_wo_projection_weights", None)
        if wo is not None:
            if (mask & DEC_FP4_WO_B) and _attach_linear_dec_fp4(wo.b, fp4_max_rows):
                counts["wo_b"] += 1
            if (mask & DEC_FP4_WO_A) and _attach_woa_dec_fp4(wo.a, fp4_max_rows):
                counts["wo_a"] += 1

        if mask & DEC_FP4_WQ_B:
            # Strictly attention wq_b, NEVER indexer.wq_b!
            wq_b = getattr(attn, "wq_b", None)
            if wq_b is not None and getattr(attn, "n_local_heads", 1) > 0:
                if _attach_linear_dec_fp4(wq_b, fp4_max_rows):
                    counts["wq_b"] += 1

    if any(counts.values()):
        logger.info(
            "[dec_fp4] attached decode weights (mask=%d skip=%d max_rows=%d "
            "gate=%s gate_max_rows=%d): shared=%d wo_b=%d wo_a=%d wq_b=%d gate=%d",
            mask,
            skip,
            fp4_max_rows,
            gate_on,
            gate_max_rows,
            counts["shared"],
            counts["wo_b"],
            counts["wo_a"],
            counts["wq_b"],
            counts["gate"],
        )
    return counts


__all__ = [
    "DEC_FP4_SHARED",
    "DEC_FP4_WO_A",
    "DEC_FP4_WO_B",
    "DEC_FP4_WQ_B",
    "attach_dec_fp4_weights",
    "dec_fp4_block_config",
    "dec_fp4_mask",
    "dec_fp4_max_rows",
    "dec_fp4_skip",
    "dec_gate_enabled",
    "dec_gate_max_rows",
    "mxfp8_gate_partials",
    "mxfp8_mxfp4_gemv_decode",
    "mxfp8_mxfp4_woa_cast_decode",
    "quantize_bf16_to_mxfp8_rowwise",
    "quantize_fp8_to_mxfp4_mse",
]
