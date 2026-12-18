#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU + SM121 TileLang GPU unit tests for decode MXFP4, FP8 router gate, and OEA.

Covers:
  1. py_compile & clean imports + profile=exact default-OFF invariants.
  2. quantize_fp8_to_mxfp4_mse (row-major + TILE_CONTIGUOUS_FP8 unpack, non-mutation,
     bit-for-bit match vs brute-force {e0, e0-1}, strictly lower MSE vs naive e0,
     zero-padded tail scales for K=576).
  3. quantize_bf16_to_mxfp8_rowwise (non-mutation, exact on exact inputs, high fidelity).
  4. mxfp8_mxfp4_gemv_decode on all 4 shapes: (8192,1280), (5120,2048), (1152,5120),
     and tail-64 (5120,576) across M in (1, 5, 16) with NaN-poisoned padded rows.
  5. mxfp8_mxfp4_woa_cast_decode (G=2, N_part=1024, K_part=4096, M in (1, 6, 16))
     + TileLangWOProjection end-to-end wiring.
  6. mxfp8_gate_partials (384, 5120, shards=8, M in (1, 16, 64)) + TileLangGateRouter wiring
     with provided_mxfp8 & BF16 fallback.
  7. prepare.py TILELANG_PREPARE_EXECUTOR=process (spawn) pickle compilation of FP4 kernels
     + safe matching for unloaded draft_head_quant.
  8. attach_dec_fp4_weights strict L2..L38 filtering (never L0/L1/L39/is_draft/indexer.wq_b)
     + band-aware RowBandPlans in build_l2_prefetch.
  9. OEA route_partials_oea_small (M=9,16,32) & route_partials_oea_pass1+pass2 (M=48,96):
     100% bit-identical to stock when meta[0]==0; 100% bit-identical to pure-Python ref
     when meta[0]==1 (in_dsml, in_think <=16 vs >16, vision 129264, padding, NaN/Inf).
 10. OEAState incremental token scanner + single CUDA Graph capture & replay serving
     both solo (meta[0]==0) and multi-session (meta[0]==1).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import py_compile
import tempfile
from types import SimpleNamespace
import unittest

import torch

if torch.cuda.is_available():
    # Acquire CUDA primary context before TileLang/TVM/vLLM allocate host heaps
    # on UMA systems where contiguous 2 MiB pages are scarce.
    torch.cuda.init()
    _cuda_warmup = torch.empty(1, device="cuda")
    del _cuda_warmup

from spark_ds41.tilelang import dec_fp4, linear, oea, prepare, router, wo
from spark_ds41.tilelang.gemm import pack_scale_words, pack_weight_tiles, scale_words
from spark_ds41.tilelang.quant_common import per_token_cast, unpack_from_e2m1fn_x2


_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _check_mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 999.0


def _untile_mxfp4_to_fp32(
    tiles: torch.Tensor,
    tails: torch.Tensor | None,
    sf_u32: torch.Tensor,
    n: int,
    k: int,
    block_n: int,
) -> torch.Tensor:
    """Reconstruct dense FP32 ``[N, K]`` from tiled MXFP4 ``(tiles, tails, sf_u32)``."""
    k_full, tail = divmod(k, 128)
    n_blocks = n // block_n
    # tiles: [n_blocks * k_full, block_n, 64] int8 -> [n_blocks, k_full, block_n, 64]
    t_u8 = tiles.view(torch.uint8).view(n_blocks, k_full, block_n, 64)
    full_packed = t_u8.permute(0, 2, 1, 3).contiguous().view(n, k_full * 64)
    if tail:
        assert tails is not None
        tail_packed = tails.view(n_blocks, block_n, tail // 2).reshape(n, tail // 2)
        packed = torch.cat([full_packed, tail_packed], dim=-1)
    else:
        packed = full_packed
    vals = unpack_from_e2m1fn_x2(packed, out_dtype=torch.float32)  # [N, K]
    k_groups = k // 32
    sf_u8 = sf_u32.view(torch.uint8)[:, :k_groups]
    scales = torch.ldexp(
        torch.ones(sf_u8.shape, dtype=torch.float32, device=sf_u8.device),
        sf_u8.to(torch.int32) - 127,
    )
    return (vals.view(n, k_groups, 32) * scales.unsqueeze(-1)).reshape(n, k)


def _dequant_mxfp8(x_fp8: torch.Tensor, sf_u32: torch.Tensor) -> torch.Tensor:
    m, k = x_fp8.shape
    k_groups = k // 32
    sf_u8 = sf_u32.view(torch.uint8)[:, :k_groups]
    scales = torch.ldexp(
        torch.ones(sf_u8.shape, dtype=torch.float32, device=sf_u8.device),
        sf_u8.to(torch.int32) - 127,
    )
    return (x_fp8.to(torch.float32).view(m, k_groups, 32) * scales.unsqueeze(-1)).reshape(
        m, k
    )


def _bruteforce_mxfp4_mse_block(vec: list[float]) -> tuple[int, list[int]]:
    """Scalar brute-force {e0, e0-1} E2M1 + UE8M0 reference on 32 floats."""
    amax = max(abs(v) for v in vec)
    if amax == 0.0:
        return 127, [0] * 32
    clamped = max(amax, 6.0 * (2.0**-126))
    raw = clamped * (1.0 / 6.0)
    # Match exact FP32 bit ceil(log2(raw))
    import struct

    raw_f32 = struct.unpack("<f", struct.pack("<f", raw))[0]
    bits = struct.unpack("<i", struct.pack("<f", raw_f32))[0]
    e0 = max(0, min(254, ((bits - 1) >> 23) + 1))
    e1 = max(0, e0 - 1)

    def quant_cand(e: int) -> tuple[float, list[int]]:
        scale = math.ldexp(1.0, e - 127)
        inv = math.ldexp(1.0, 127 - e)
        nibs: list[int] = []
        mse = 0.0
        for v in vec:
            av = abs(v) * inv
            # Nearest-even to _E2M1_POS
            best_c = 0
            best_d = float("inf")
            for c, p in enumerate(_E2M1_POS):
                d = abs(av - p)
                if d < best_d or (d == best_d and (c % 2 == 0)):
                    best_d = d
                    best_c = c
            dq = math.ldexp(_E2M1_POS[best_c], e - 127)
            err = abs(v) - dq
            mse += err * err
            sign = 8 if (v < 0.0 and best_c != 0) else 0
            nibs.append(sign | best_c)
        return mse, nibs

    mse0, n0 = quant_cand(e0)
    mse1, n1 = quant_cand(e1)
    if mse1 < mse0:
        return e1, n1
    return e0, n0


def _sqrt_softplus_f32(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.where(x > 20.0, x, torch.log1p(torch.exp(x))))


def _oea_python_reference(
    partials: torch.Tensor,
    bias: torch.Tensor,
    image_bias: torch.Tensor | None,
    image_ids: torch.Tensor | None,
    route_mask: torch.Tensor | None,
    row_flags: torch.Tensor,
    meta: torch.Tensor,
    routed_scaling_factor: float,
    *,
    k0: int = 2,
    kp: int = 24,
    dsml_exact: bool = True,
    think_max_rows: int = 16,
    image_lo: int = 129264,
    image_count: int = 1,
    padding: bool = True,
    num_topk: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-Python/PyTorch reference matching route_partials_oea_{small,pass1+pass2}."""
    shards, rows, num_experts = partials.shape
    device = partials.device

    # Sum partials in exact shard order (shard 0 + shard 1 + ... in FP32)
    logits = partials[0].clone()
    for s in range(1, shards):
        logits = logits + partials[s]

    oea_active = int(meta[0].item())
    live_rows = int(meta[1].item())

    topk_idx = torch.full((rows, num_topk), -1, dtype=torch.int64, device=device)
    topk_weights = torch.zeros((rows, num_topk), dtype=torch.float32, device=device)

    row_valid = [True] * rows
    row_exact = [True] * rows
    unbiased_all = torch.zeros((rows, num_experts), dtype=torch.float32, device=device)
    biased_all = torch.zeros((rows, num_experts), dtype=torch.float32, device=device)

    for r in range(rows):
        if route_mask is not None and bool(route_mask[r].item()) == padding:
            row_valid[r] = False
            continue
        if not bool(torch.isfinite(logits[r]).all().item()):
            row_valid[r] = False
            continue
        u = _sqrt_softplus_f32(logits[r])
        unbiased_all[r] = u
        is_img = False
        if image_bias is not None and image_ids is not None:
            if image_ids.dtype == torch.bool:
                is_img = bool(image_ids[r].item())
            else:
                tid = int(image_ids[r].item())
                is_img = image_lo <= tid < image_lo + image_count
        b = image_bias if is_img else bias
        biased_all[r] = u + b
        if oea_active == 0:
            row_exact[r] = True
        else:
            fl = int(row_flags[r].item())
            is_dsml = (fl & oea.OEA_FLAG_IN_DSML) != 0
            is_think = (fl & oea.OEA_FLAG_IN_THINK) != 0
            row_exact[r] = (dsml_exact and is_dsml) or (
                think_max_rows > 0 and is_think and live_rows <= think_max_rows
            )

    def sorted_experts(r: int) -> list[int]:
        sc = biased_all[r].cpu().tolist()
        # Descending biased score, lowest expert ID on ties
        return sorted(range(num_experts), key=lambda e: (-sc[e], e))

    def finish_row(r: int, chosen: list[int]) -> None:
        # Exact 32-lane shfl_xor(16, 8, 4, 2, 1) FP32 butterfly reduction order
        # matching router.py:1079-1088 and oea._write_renormalized bit-for-bit.
        lanes = torch.zeros(32, dtype=torch.float32, device=device)
        for slot, e in enumerate(chosen):
            lanes[slot] = unbiased_all[r, e]
        for step in (16, 8, 4, 2, 1):
            lanes = lanes + lanes[torch.arange(32, device=device) ^ step]
        eps = torch.tensor(1e-20, dtype=torch.float32, device=device)
        scale = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=device)
        total = lanes[:num_topk] + eps
        for slot, e in enumerate(chosen):
            topk_idx[r, slot] = e
            topk_weights[r, slot] = unbiased_all[r, e] / total[slot] * scale

    # Pass 1: build consensus mask & route exact rows
    cmask: set[int] = set()
    rankings: dict[int, list[int]] = {}
    for r in range(rows):
        if not row_valid[r]:
            continue
        order = sorted_experts(r)
        rankings[r] = order
        if row_exact[r]:
            chosen = order[:num_topk]
            finish_row(r, chosen)
            if oea_active != 0:
                cmask.update(chosen)
        else:
            cmask.update(order[:k0])

    # Pass 2: route pooled rows
    for r in range(rows):
        if not row_valid[r] or row_exact[r]:
            continue
        order = rankings[r]
        chosen = list(order[:k0])
        fallback: list[int] = []
        for e in order[k0:kp]:
            if len(chosen) >= num_topk:
                break
            if e in cmask:
                chosen.append(e)
            elif len(fallback) < num_topk - k0:
                fallback.append(e)
        for e in fallback:
            if len(chosen) >= num_topk:
                break
            chosen.append(e)
        finish_row(r, chosen)

    return topk_idx, topk_weights


class TestTurboV2Part2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if cls.device.type == "cuda":
            avail = _check_mem_available_gib()
            assert avail >= 8.0, f"MemAvailable too low for GPU test: {avail:.2f} GiB"

    def tearDown(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_01_py_compile_and_default_off(self) -> None:
        import spark_ds41

        pkg = Path(spark_ds41.__file__).resolve().parent
        owned = [
            pkg / "tilelang" / "dec_fp4.py",
            pkg / "tilelang" / "oea.py",
            pkg / "tilelang" / "prepare.py",
            pkg / "tilelang" / "linear.py",
            pkg / "tilelang" / "wo.py",
            pkg / "tilelang" / "router.py",
            pkg / "model" / "model.py",
            pkg / "model" / "model_state.py",
        ]
        with tempfile.TemporaryDirectory() as pyc_dir:
            for idx, path in enumerate(owned):
                self.assertTrue(path.is_file(), f"missing owned file {path}")
                py_compile.compile(str(path), cfile=os.path.join(pyc_dir, f"p2_{idx}.pyc"), doraise=True)

        # Clean imports of all 8 modules
        import spark_ds41.model.model as _m1  # noqa: F401
        import spark_ds41.model.model_state as _m2  # noqa: F401

        # Default OFF checks (profile=exact)
        saved = {
            k: os.environ.pop(k, None)
            for k in (
                "SPARK_DS41F_DEC_FP4",
                "SPARK_DS41F_DEC_FP4_SKIP",
                "SPARK_DS41F_DEC_FP4_MAX_ROWS",
                "SPARK_DS41F_DEC_GATE",
                "SPARK_DS41F_DEC_GATE_MAX_ROWS",
                "SPARK_DS41F_OEA",
                "SPARK_DS41F_OEA_DSML_EXACT",
                "SPARK_DS41F_OEA_THINK_MAX_ROWS",
            )
        }
        try:
            self.assertEqual(dec_fp4.dec_fp4_mask(), 0)
            self.assertEqual(dec_fp4.dec_fp4_skip(), 2)
            self.assertEqual(dec_fp4.dec_fp4_max_rows(), 16)
            self.assertFalse(dec_fp4.dec_gate_enabled())
            self.assertEqual(dec_fp4.dec_gate_max_rows(), 256)
            self.assertIsNone(oea.oea_config())
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_02_quantize_fp8_to_mxfp4_mse_and_tile_contiguous(self) -> None:
        torch.manual_seed(42)
        dev = self.device

        # 1) Row-major tail-64 shape (128, 576) with Gaussian + outlier values
        n, k = 128, 576
        w_f32 = torch.randn((n, k), dtype=torch.float32, device=dev) * 0.5
        # Inject outliers so {e0, e0-1} MSE search genuinely beats naive e0
        w_f32[:, 0::32] *= 5.5
        w_fp8 = w_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        scale_u8 = torch.randint(122, 130, (n // 32, k // 32), dtype=torch.uint8, device=dev)
        w_orig = w_fp8.clone()
        s_orig = scale_u8.clone()

        tiles, tails, sf_u32 = dec_fp4.quantize_fp8_to_mxfp4_mse(
            w_fp8, scale_u8, block_N=64, tilelang_weight_packed=False
        )
        # Non-mutation check
        self.assertTrue(torch.equal(w_fp8.view(torch.uint8), w_orig.view(torch.uint8)))
        self.assertTrue(torch.equal(scale_u8, s_orig))
        # Shapes & dtypes
        self.assertEqual(tiles.dtype, torch.int8)
        self.assertEqual(tuple(tiles.shape), ((n // 64) * (k // 128), 64, 64))
        self.assertIsNotNone(tails)
        assert tails is not None
        self.assertEqual(tails.dtype, torch.uint8)
        self.assertEqual(tuple(tails.shape), (n // 64, 64, 32))
        self.assertEqual(sf_u32.dtype, torch.uint32)
        self.assertEqual(tuple(sf_u32.shape), (n, scale_words(k)))
        # Trailing 2 scale bytes for K=576 (18 of 20 bytes) MUST be zero-padded
        sf_bytes = sf_u32.view(torch.uint8)
        self.assertTrue(bool((sf_bytes[:, 18:] == 0).all().item()))

        # Reconstruct true FP8*scale values and verify MSE beats naive e0
        scales_full = torch.ldexp(
            torch.ones((n, k // 32), dtype=torch.float32, device=dev),
            scale_u8.repeat_interleave(32, dim=0).to(torch.int32) - 127,
        )
        true_x = (w_fp8.to(torch.float32).view(n, k // 32, 32) * scales_full.unsqueeze(-1)).reshape(n, k)
        dq_mse = _untile_mxfp4_to_fp32(tiles, tails, sf_u32, n, k, 64)
        mse_opt = float(((true_x - dq_mse) ** 2).mean().item())

        # Compute naive e0-only MSE
        ax = true_x.abs().view(n, k // 32, 32)
        amax = ax.amax(dim=-1).clamp(min=6.0 * (2.0**-126))
        e0 = ((((amax * (1.0 / 6.0)).view(torch.int32) - 1) >> 23) + 1).clamp(0, 254)
        pos_lut = torch.tensor(_E2M1_POS, dtype=torch.float32, device=dev)
        mag0 = dec_fp4._e2m1_mag_round_nearest_even(torch.ldexp(ax, (127 - e0).unsqueeze(-1)))
        dq_e0 = torch.ldexp(pos_lut[mag0.to(torch.long)], (e0 - 127).unsqueeze(-1))
        mse_naive = float(((ax - dq_e0) ** 2).mean().item())
        self.assertLess(
            mse_opt,
            mse_naive * 0.92,
            f"MSE-optimal ({mse_opt:.6e}) did not cleanly beat naive e0 ({mse_naive:.6e})",
        )

        # Verify bit-for-bit match against brute-force Python {e0, e0-1} on a subset of blocks
        true_cpu = true_x[:4].cpu().tolist()
        sf_cpu = sf_bytes[:4, : k // 32].cpu().tolist()
        # Re-extract packed bytes for rows 0..3
        t_u8 = tiles.view(torch.uint8).view(n // 64, k // 128, 64, 64)
        full_p = t_u8.permute(0, 2, 1, 3).contiguous().view(n, (k // 128) * 64)
        tail_p = tails.view(n // 64, 64, 32).reshape(n, 32)
        packed_cpu = torch.cat([full_p, tail_p], dim=-1)[:4].cpu().tolist()
        for r in range(4):
            for g in range(k // 32):
                exp_ref, nibs_ref = _bruteforce_mxfp4_mse_block(
                    true_cpu[r][g * 32 : (g + 1) * 32]
                )
                self.assertEqual(sf_cpu[r][g], exp_ref, f"exp mismatch at row={r}, g={g}")
                for j in range(16):
                    expected_byte = nibs_ref[2 * j] | (nibs_ref[2 * j + 1] << 4)
                    self.assertEqual(
                        packed_cpu[r][g * 16 + j],
                        expected_byte,
                        f"nibble byte mismatch at row={r}, g={g}, j={j}",
                    )

        # 2) TILE_CONTIGUOUS_FP8 unpack check (bit-identical to row-major!)
        n2, k2 = 256, 256
        w2 = (torch.randn((n2, k2), device=dev) * 0.4).to(torch.float8_e4m3fn)
        s2 = torch.randint(123, 129, (n2 // 32, k2 // 32), dtype=torch.uint8, device=dev)
        w2_packed = pack_weight_tiles(w2)
        w2_view = w2_packed.view(n2, k2)
        w2_packed_before = w2_packed.clone()

        t_rm, tail_rm, sf_rm = dec_fp4.quantize_fp8_to_mxfp4_mse(
            w2, s2, block_N=64, tilelang_weight_packed=False
        )
        t_pk, tail_pk, sf_pk = dec_fp4.quantize_fp8_to_mxfp4_mse(
            w2_view,
            s2,
            block_N=64,
            tilelang_weight=w2_packed,
            tilelang_weight_packed=True,
        )
        self.assertIsNone(tail_rm)
        self.assertIsNone(tail_pk)
        self.assertTrue(torch.equal(t_rm, t_pk))
        self.assertTrue(torch.equal(sf_rm, sf_pk))
        self.assertTrue(
            torch.equal(w2_packed.view(torch.uint8), w2_packed_before.view(torch.uint8))
        )

    def test_03_quantize_bf16_to_mxfp8_rowwise(self) -> None:
        torch.manual_seed(7)
        dev = self.device
        w = (torch.randn((384, 5120), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        w_orig = w.clone()
        w_fp8, w_sf = dec_fp4.quantize_bf16_to_mxfp8_rowwise(w)
        self.assertTrue(torch.equal(w, w_orig))
        self.assertEqual(w_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(w_fp8.shape), (384, 5120))
        self.assertEqual(w_sf.dtype, torch.uint32)
        self.assertEqual(tuple(w_sf.shape), (384, 40))

        dq = _dequant_mxfp8(w_fp8, w_sf)
        cos = torch.nn.functional.cosine_similarity(
            w.to(torch.float32).flatten(), dq.flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.9995, f"MXFP8 rowwise cos_sim too low: {cos}")

        # Exact on integer values representable in E4M3 with scale=1
        w_exact = torch.randint(-8, 9, (384, 5120), device=dev).to(torch.bfloat16)
        wf, sf = dec_fp4.quantize_bf16_to_mxfp8_rowwise(w_exact)
        self.assertEqual(
            float((_dequant_mxfp8(wf, sf) - w_exact.to(torch.float32)).abs().max().item()),
            0.0,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_04_mxfp8_mxfp4_gemv_decode_all_4_shapes(self) -> None:
        torch.manual_seed(101)
        dev = self.device
        shapes = [
            (8192, 1280, 64, 128),  # wq_b
            (5120, 2048, 64, 128),  # wo_b
            (1152, 5120, 32, 64),   # sh.gate_up
            (5120, 576, 64, 128),   # sh.down (tail-64!)
        ]
        for n, k, block_n, threads in shapes:
            with self.subTest(shape=(n, k)):
                # Integer-scaled exact E4M3 x E2M1 inputs (zero rounding error!)
                w_int = torch.randint(-3, 4, (n, k), device=dev, dtype=torch.int8).to(
                    torch.float8_e4m3fn
                )
                # Use power-of-two scales so dequantized values are exact integers * 2^s
                s_w = torch.full((n // 32, k // 32), 127, dtype=torch.uint8, device=dev)
                tiles, tails, w_sf = dec_fp4.quantize_fp8_to_mxfp4_mse(
                    w_int, s_w, block_N=block_n
                )
                w_ref = _untile_mxfp4_to_fp32(tiles, tails, w_sf, n, k, block_n)
                kernel = dec_fp4.mxfp8_mxfp4_gemv_decode(
                    n, k, block_N=block_n, num_stages=3, threads=threads, out_dtype="bfloat16"
                )
                sf_w = scale_words(k)
                for m in (1, 5, 16):
                    mp = 16
                    # Build exact integer E4M3 activations with scale=1 (exp=127),
                    # and poison padded rows [m:mp] with NaN/255 to verify clamping!
                    a_int = torch.randint(-2, 3, (m, k), device=dev, dtype=torch.int8).to(
                        torch.float8_e4m3fn
                    )
                    a_pad = torch.full(
                        (mp, k), float("nan"), dtype=torch.float32, device=dev
                    ).to(torch.float8_e4m3fn)
                    a_pad[:m] = a_int
                    sfa_bytes = torch.full((mp, 4 * sf_w), 255, dtype=torch.uint8, device=dev)
                    sfa_bytes[:m, : k // 32] = 127
                    sfa_bytes[:m, k // 32 :] = 0
                    sfa_u32 = sfa_bytes.view(torch.uint32)

                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    if tails is not None:
                        kernel(a_pad, sfa_u32, tiles, tails, w_sf, out)
                    else:
                        kernel(a_pad, sfa_u32, tiles, w_sf, out)
                    ref = (a_int.to(torch.float32) @ w_ref.T).to(torch.bfloat16)
                    err = float((out.to(torch.float32) - ref.to(torch.float32)).abs().max().item())
                    self.assertEqual(
                        err,
                        0.0,
                        f"exact integer GEMV mismatch for ({n},{k}) M={m}: max_err={err}",
                    )
                del w_int, s_w, tiles, tails, w_sf, w_ref
                torch.cuda.empty_cache()

        # Verify linear._block32_linear with provide_mxfp8 (aux_stream safe: zero _scratch!)
        n, k = 1152, 5120
        layer = torch.nn.Module()
        w_f = (torch.randn((n, k), device=dev) * 0.2).to(torch.float8_e4m3fn)
        s_f = torch.full((n // 32, k // 32), 127, dtype=torch.uint8, device=dev)
        layer.weight = torch.nn.Parameter(w_f, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(s_f, requires_grad=False)
        layer.tilelang_mxfp8_input = True
        linear._block32_scale_words(layer)
        dec_fp4._attach_linear_dec_fp4(layer, max_rows=16)
        linear._declare_block32(layer, cast=False)

        x_bf16 = torch.randn((5, k), dtype=torch.bfloat16, device=dev) * 0.5
        x_q = linear.cast_mxfp8(x_bf16)
        out = torch.empty((5, n), dtype=torch.bfloat16, device=dev)
        with linear.provide_mxfp8(x_q):
            linear._block32_linear(layer, x_bf16, out, scratch=None)
        w_ref = _untile_mxfp4_to_fp32(
            layer.dec_fp4_tiles, layer.dec_fp4_tails, layer.dec_fp4_sf, n, k, 32
        )
        a_ref = _dequant_mxfp8(x_q.values[:5], x_q.scales[:5].view(torch.uint32))
        ref = (a_ref @ w_ref.T).to(torch.bfloat16)
        rel = float(
            (out.float() - ref.float()).abs().max().item()
            / (ref.float().abs().max().item() + 1e-6)
        )
        self.assertLess(rel, 2e-2, f"wired _block32_linear MXFP4 rel err too high: {rel}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_05_mxfp8_mxfp4_woa_cast_decode_and_wo_wiring(self) -> None:
        torch.manual_seed(202)
        dev = self.device
        groups, n_part, k_part = 2, 1024, 4096
        total_n, total_k = groups * n_part, groups * k_part
        # Exact small integer values so product fits exact E4M3 range cleanly
        w_int = torch.randint(-2, 3, (total_n, k_part), device=dev, dtype=torch.int8).to(
            torch.float8_e4m3fn
        )
        s_w = torch.full((total_n // 32, k_part // 32), 127, dtype=torch.uint8, device=dev)
        tiles, tails, w_sf = dec_fp4.quantize_fp8_to_mxfp4_mse(w_int, s_w, block_N=32)
        self.assertIsNone(tails)
        w_ref = _untile_mxfp4_to_fp32(tiles, None, w_sf, total_n, k_part, 32)
        kernel = dec_fp4.mxfp8_mxfp4_woa_cast_decode(
            N_part=n_part, K_part=k_part, groups=groups, block_N=32, num_stages=3, threads=64
        )
        sf_words_total = groups * scale_words(k_part)

        for m in (1, 6, 16):
            mp = 16
            a_int = torch.randint(-1, 2, (m, total_k), device=dev, dtype=torch.int8).to(
                torch.float8_e4m3fn
            )
            a_pad = torch.full(
                (mp, total_k), float("nan"), dtype=torch.float32, device=dev
            ).to(torch.float8_e4m3fn)
            a_pad[:m] = a_int
            sfa_bytes = torch.full(
                (mp, 4 * sf_words_total), 255, dtype=torch.uint8, device=dev
            )
            sfa_bytes[:m] = 127
            sfa_u32 = sfa_bytes.view(torch.uint32)

            q_out = torch.empty((mp, total_n), dtype=torch.float8_e4m3fn, device=dev)
            s_out = torch.empty((mp, total_n // 32), dtype=torch.uint8, device=dev)
            kernel(a_pad, sfa_u32, tiles, w_sf, q_out[:m], s_out[:m])

            # Reference grouped matmul -> per_token_cast MXFP8
            ref_parts = []
            a_f = a_int.to(torch.float32)
            for g in range(groups):
                ref_parts.append(
                    a_f[:, g * k_part : (g + 1) * k_part]
                    @ w_ref[g * n_part : (g + 1) * n_part].T
                )
            ref_f32 = torch.cat(ref_parts, dim=-1)
            q_ref, s_ref = per_token_cast(
                ref_f32, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
            )
            self.assertTrue(
                torch.equal(s_out[:m], s_ref.view(torch.uint8)),
                f"WO-A cast scale mismatch at M={m}",
            )
            self.assertTrue(
                torch.equal(q_out[:m].view(torch.uint8), q_ref.view(torch.uint8)),
                f"WO-A cast E4M3 mismatch at M={m}",
            )

        # End-to-end TileLangWOProjection wiring (both wo_a and wo_b in MXFP4)
        wo_a_mod = SimpleNamespace(
            weight=w_int,
            weight_scale_inv=s_w,
            o_lora_rank=n_part,
        )
        wo_b_w = (torch.randn((5120, total_n), device=dev) * 0.2).to(torch.float8_e4m3fn)
        wo_b_s = torch.full((5120 // 32, total_n // 32), 127, dtype=torch.uint8, device=dev)
        wo_b_mod = SimpleNamespace(weight=wo_b_w, weight_scale_inv=wo_b_s)
        proj = wo.TileLangWOProjection(wo_a_mod, wo_b_mod, groups=groups)
        self.assertTrue(dec_fp4._attach_woa_dec_fp4(proj.a, max_rows=16))
        self.assertTrue(dec_fp4._attach_linear_dec_fp4(proj.b, max_rows=16))
        # Verify l2_segments(dec_fp4=True) byte size (~9.56 MiB for TP4 WO-A + WO-B)
        segs_fp4 = proj.l2_segments(dec_fp4=True)
        total_bytes = sum(seg[2] for seg in segs_fp4)
        self.assertEqual(total_bytes, (4096 * 2048 // 2 + 2048 * 32 * 4) + (2048 * 5120 // 2 + 5120 * 16 * 4))
        self.assertAlmostEqual(total_bytes / (1024 * 1024), 9.5625, places=4)

        # Declare & run on M=6 with preallocated workspace scratch
        from vllm.v1.worker.workspace import use_preallocated_workspace

        proj.a.declare_kernels()
        proj.b.declare_kernels()
        o_in = torch.randn((6, groups, k_part), dtype=torch.bfloat16, device=dev) * 0.25
        out_bf16 = torch.empty((6, 5120), dtype=torch.bfloat16, device=dev)
        ws = torch.empty((4 * 1024 * 1024,), dtype=torch.uint8, device=dev)
        with use_preallocated_workspace(ws):
            proj(o_in, out_bf16)
        self.assertTrue(bool(torch.isfinite(out_bf16).all().item()))
        del w_int, s_w, tiles, w_sf, w_ref, wo_b_w, wo_b_s, proj, ws
        torch.cuda.empty_cache()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_06_mxfp8_gate_partials_and_router_wiring(self) -> None:
        torch.manual_seed(303)
        dev = self.device
        n, k, shards = 384, 5120, 8
        # Exact small integers so BF16 -> MXFP8 is exact (0.0 quantization error)
        w_bf16 = torch.randint(-4, 5, (n, k), device=dev).to(torch.bfloat16)
        w_fp8, w_sf = dec_fp4.quantize_bf16_to_mxfp8_rowwise(w_bf16)
        w_f32 = w_bf16.to(torch.float32)

        for m, block_m in ((1, 16), (16, 16), (64, 64)):
            kernel = dec_fp4.mxfp8_gate_partials(
                N=n, K=k, shards=shards, block_M=block_m, block_N=64, block_K=128,
                num_stages=3, threads=128,
            )
            mp = max(m, block_m)
            a_int = torch.randint(-2, 3, (m, k), device=dev, dtype=torch.int8).to(
                torch.float8_e4m3fn
            )
            a_pad = torch.full((mp, k), float("nan"), dtype=torch.float32, device=dev).to(
                torch.float8_e4m3fn
            )
            a_pad[:m] = a_int
            sfa_bytes = torch.full((mp, 4 * 40), 255, dtype=torch.uint8, device=dev)
            sfa_bytes[:m] = 127
            partials = torch.empty((shards, m, n), dtype=torch.float32, device=dev)
            kernel(a_pad, w_fp8, sfa_bytes.view(torch.uint32), w_sf, partials)

            # Check every shard matches exact slice dot product with 0.0 error
            a_f32 = a_int.to(torch.float32)
            shard_k = k // shards
            for s in range(shards):
                ref_s = a_f32[:, s * shard_k : (s + 1) * shard_k] @ w_f32[:, s * shard_k : (s + 1) * shard_k].T
                max_err = float((partials[s] - ref_s).abs().max().item())
                self.assertEqual(
                    max_err, 0.0, f"gate_partials shard={s} M={m} err={max_err}"
                )

        # Verify TileLangGateRouter wiring: uses gate_fp8 when provided_mxfp8 is active,
        # falls back cleanly to BF16 when optional_provided_mxfp8 returns None.
        gate_layer = torch.nn.Module()
        gate_layer.weight = torch.nn.Parameter(w_bf16, requires_grad=False)
        gate_layer.out_dtype = torch.float32
        self.assertTrue(dec_fp4._attach_gate_fp8(gate_layer, max_rows=256))

        bias = torch.randn(n, dtype=torch.float32, device=dev) * 0.05
        rt = router.TileLangGateRouter(
            top_k=6,
            global_num_experts=n,
            e_score_correction_bias=bias,
            scoring_func="sqrtsoftplus",
            renormalize=True,
            routed_scaling_factor=1.5,
            gate=gate_layer,
        )
        rt._mask_variants = (False,)
        lm = linear.TileLangLinearMethod()
        lm.declare_layer_kernels(gate_layer)
        rt.declare_kernels()
        self.assertTrue(hasattr(gate_layer, "tilelang_gate_fp8_partials"))

        from vllm.v1.worker.workspace import use_preallocated_workspace

        x_bf16 = torch.randint(-2, 3, (12, k), device=dev).to(torch.bfloat16)
        x_q = linear.cast_mxfp8(x_bf16)
        ws = torch.empty((4 * 1024 * 1024,), dtype=torch.uint8, device=dev)
        with use_preallocated_workspace(ws):
            w_bf16_path, id_bf16_path = rt._compute_routing(x_bf16, x_bf16, torch.int64)
            with linear.provide_mxfp8(x_q):
                w_fp8_path, id_fp8_path = rt._compute_routing(x_bf16, x_bf16, torch.int64)
        # Since inputs & weights are exact small integers, FP8 gate & BF16 gate match bit-for-bit!
        self.assertTrue(torch.equal(id_bf16_path, id_fp8_path))
        self.assertTrue(torch.equal(w_bf16_path, w_fp8_path))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_07_prepare_process_spawn_pickle_check(self) -> None:
        # 1) Verify _match_rebuilt_target works safely even if draft_head_quant is NOT imported
        import sys

        self.assertNotIn("spark_ds41.tilelang.draft_head_quant", sys.modules)
        self.assertEqual(
            prepare._match_rebuilt_target(dec_fp4.mxfp8_mxfp4_gemv_decode),
            ("spark_ds41.tilelang.dec_fp4", "mxfp8_mxfp4_gemv_decode"),
        )
        self.assertEqual(
            prepare._match_rebuilt_target(dec_fp4.mxfp8_mxfp4_woa_cast_decode),
            ("spark_ds41.tilelang.dec_fp4", "mxfp8_mxfp4_woa_cast_decode"),
        )
        # Simulate an unloaded draft_head_quant JIT wrapper by __module__/__name__
        fake_fn = SimpleNamespace(
            __module__="spark_ds41.tilelang.draft_head_quant",
            __name__="mxfp4_draft_lm_head_kernel",
        )
        fake_impl = SimpleNamespace(func=SimpleNamespace(orig_func=fake_fn))
        self.assertEqual(
            prepare._match_rebuilt_target(fake_impl),
            ("spark_ds41.tilelang.draft_head_quant", "mxfp4_draft_lm_head_kernel"),
        )

        # 2) Real spawn-process compilation via _prepare_misses_in_processes
        # Use small test shapes & 1 worker to keep RAM footprint tiny!
        calls = [
            prepare.call(
                dec_fp4.mxfp8_mxfp4_gemv_decode,
                128,
                256,
                block_N=64,
                num_stages=2,
                threads=128,
                out_dtype="bfloat16",
            ),
            prepare.call(
                dec_fp4.mxfp8_mxfp4_gemv_decode,
                128,
                192,  # tail-64!
                block_N=64,
                num_stages=2,
                threads=128,
                out_dtype="bfloat16",
            ),
            prepare.call(
                dec_fp4.mxfp8_mxfp4_gemv_decode,
                128,
                256,
                block_N=32,
                num_stages=2,
                threads=64,
                out_dtype="bfloat16",
            ),
            prepare.call(
                dec_fp4.mxfp8_mxfp4_woa_cast_decode,
                64,
                256,
                groups=2,
                block_N=32,
                num_stages=2,
                threads=64,
            ),
        ]
        # Clear any in-memory prepared entries for these test keys so they compile fresh
        with tempfile.TemporaryDirectory(prefix="tl-spawn-test-") as tmpdir:
            old_cache = os.environ.get("TILELANG_CACHE_DIR")
            old_exec = os.environ.get("TILELANG_PREPARE_EXECUTOR")
            os.environ["TILELANG_CACHE_DIR"] = tmpdir
            os.environ["TILELANG_PREPARE_EXECUTOR"] = "process"
            try:
                for impl, args, kwargs in calls:
                    kw = dict(kwargs)
                    impl.initialize_jit_mode(*args, **kw)
                    key = impl.func.parse_args(*args, **kw)[0]
                    impl._prepared_kernel_cache.pop(key, None)
                compiled = prepare._prepare_misses_in_processes(calls, workers=1, progress=None)
                self.assertIsNotNone(compiled)
                assert compiled is not None
                self.assertEqual(len(compiled), len(calls))
                for k_obj in compiled:
                    self.assertIsNotNone(k_obj)
            finally:
                if old_cache is None:
                    os.environ.pop("TILELANG_CACHE_DIR", None)
                else:
                    os.environ["TILELANG_CACHE_DIR"] = old_cache
                if old_exec is None:
                    os.environ.pop("TILELANG_PREPARE_EXECUTOR", None)
                else:
                    os.environ["TILELANG_PREPARE_EXECUTOR"] = old_exec

    def test_08_attach_dec_fp4_layer_filtering_and_l2_bands(self) -> None:
        # Build lightweight CPU mock of 40 target layers + 1 draft layer (tiny shapes)
        def make_fp8_lin(n: int, k: int):
            m = torch.nn.Module()
            m.weight = torch.nn.Parameter(
                torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            m.weight_scale_inv = torch.nn.Parameter(
                torch.full((n // 32, k // 32), 127, dtype=torch.uint8), requires_grad=False
            )
            m.tilelang_weight_sf = pack_scale_words(m.weight_scale_inv)
            return m

        def make_bf16_gate(n: int, k: int):
            m = torch.nn.Module()
            m.weight = torch.nn.Parameter(
                torch.zeros((n, k), dtype=torch.bfloat16), requires_grad=False
            )
            return m

        layers = []
        for idx in range(41):
            is_draft = idx >= 40
            wo_a = make_fp8_lin(128, 128)
            wo_a.groups = 2
            wo_a.tilelang_weight_sf = wo_a.weight_scale_inv.view(torch.uint8)
            wo_b = make_fp8_lin(128, 128)
            wo_proj = SimpleNamespace(a=wo_a, b=wo_b)
            indexer = SimpleNamespace(wq_b=make_fp8_lin(128, 128), weights_proj=None)
            attn = SimpleNamespace(
                is_draft=is_draft,
                n_local_heads=16,
                wq_b=make_fp8_lin(128, 128),
                indexer=indexer,
                _wo_projection_weights=wo_proj,
            )
            shared = SimpleNamespace(
                gate_up_proj=make_fp8_lin(128, 128),
                down_proj=make_fp8_lin(128, 192),
            )
            gate = make_bf16_gate(128 if is_draft else 384, 5120)
            ffn = SimpleNamespace(
                gate=gate,
                shared_experts=shared,
                _zero_ffn_shard=False,
            )
            layers.append(
                SimpleNamespace(
                    _layer_idx=idx,
                    _is_draft=is_draft,
                    attn=attn,
                    ffn=ffn,
                )
            )
        mock_model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=40),
            start_layer=0,
            end_layer=41,
            layers=layers,
        )

        # Case 1: default OFF attaches nothing
        saved = {
            k: os.environ.pop(k, None)
            for k in (
                "SPARK_DS41F_DEC_FP4",
                "SPARK_DS41F_DEC_FP4_SKIP",
                "SPARK_DS41F_DEC_FP4_MAX_ROWS",
                "SPARK_DS41F_DEC_GATE",
                "SPARK_DS41F_DEC_GATE_MAX_ROWS",
            )
        }
        try:
            counts_off = dec_fp4.attach_dec_fp4_weights(mock_model)
            self.assertEqual(counts_off, {"shared": 0, "wo_b": 0, "wo_a": 0, "wq_b": 0, "gate": 0})
            for lyr in layers:
                self.assertFalse(hasattr(lyr.attn.wq_b, "dec_fp4_tiles"))
                self.assertFalse(hasattr(lyr.ffn.gate, "dec_gate_fp8_weight"))

            # Case 2: DEC_FP4=15, SKIP=2, DEC_GATE=1 -> strictly L2..L38 (37 layers) for FP4,
            # L0..L39 (40 layers) for gate, NEVER L0/L1/L39 for FP4, NEVER draft L40, NEVER indexer.wq_b!
            os.environ["SPARK_DS41F_DEC_FP4"] = "15"
            os.environ["SPARK_DS41F_DEC_FP4_SKIP"] = "2"
            os.environ["SPARK_DS41F_DEC_GATE"] = "1"
            counts_on = dec_fp4.attach_dec_fp4_weights(mock_model)
            self.assertEqual(
                counts_on,
                {"shared": 37, "wo_b": 37, "wo_a": 37, "wq_b": 37, "gate": 40},
            )
            for idx, lyr in enumerate(layers):
                expect_fp4 = 2 <= idx <= 38
                expect_gate = idx < 40
                self.assertEqual(hasattr(lyr.attn.wq_b, "dec_fp4_tiles"), expect_fp4)
                self.assertEqual(hasattr(lyr.attn._wo_projection_weights.a, "dec_fp4_tiles"), expect_fp4)
                self.assertEqual(hasattr(lyr.attn._wo_projection_weights.b, "dec_fp4_tiles"), expect_fp4)
                self.assertEqual(hasattr(lyr.ffn.shared_experts.gate_up_proj, "dec_fp4_tiles"), expect_fp4)
                self.assertEqual(hasattr(lyr.ffn.shared_experts.down_proj, "dec_fp4_tiles"), expect_fp4)
                self.assertEqual(hasattr(lyr.ffn.gate, "dec_gate_fp8_weight"), expect_gate)
                # NEVER indexer.wq_b!
                self.assertFalse(hasattr(lyr.attn.indexer.wq_b, "dec_fp4_tiles"))

            # Case 3 (GPU): Verify DeepseekV4DecoderLayer.build_l2_prefetch RowBandPlans
            # selects MXFP4/FP8-gate segments for R <= 16 and stock FP8/BF16 for R > 16!
            if torch.cuda.is_available():
                from spark_ds41.model import l2_prefetch
                from spark_ds41.model.model import DeepseekV4DecoderLayer

                dev = self.device

                def make_cuda_fp8(n: int, k: int):
                    m = torch.nn.Module()
                    m.weight = torch.nn.Parameter(
                        torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=dev),
                        requires_grad=False,
                    )
                    m.weight_scale_inv = torch.nn.Parameter(
                        torch.full((n // 32, k // 32), 127, dtype=torch.uint8, device=dev),
                        requires_grad=False,
                    )
                    m.tilelang_weight_sf = pack_scale_words(m.weight_scale_inv)
                    return m

                def make_cuda_layer(idx: int):
                    wo_a_mod = make_cuda_fp8(128, 128)
                    wo_a_mod.o_lora_rank = 64
                    wo_b_mod = make_cuda_fp8(128, 128)
                    wo_proj = wo.TileLangWOProjection(wo_a_mod, wo_b_mod, groups=2)
                    wq_b = make_cuda_fp8(128, 128)
                    wqa_wkv = make_cuda_fp8(128, 128)
                    gate = torch.nn.Module()
                    gate.weight = torch.nn.Parameter(
                        torch.zeros((384, 5120), dtype=torch.bfloat16, device=dev),
                        requires_grad=False,
                    )
                    sh_gu = make_cuda_fp8(128, 128)
                    sh_dn = make_cuda_fp8(128, 192)
                    shared = SimpleNamespace(gate_up_proj=sh_gu, down_proj=sh_dn)
                    experts = SimpleNamespace()
                    ffn = SimpleNamespace(
                        gate=gate,
                        shared_experts=shared,
                        experts=experts,
                        _zero_ffn_shard=False,
                    )
                    attn = SimpleNamespace(
                        is_draft=False,
                        n_local_heads=16,
                        wq_b=wq_b,
                        fused_wqa_wkv=wqa_wkv,
                        indexer=None,
                        compressor=None,
                        _wo_projection_weights=wo_proj,
                        _l2pf_wo=None,
                        _l2pf_comp=None,
                        _l2pf_ffn=None,
                    )
                    lyr = SimpleNamespace(
                        _layer_idx=idx,
                        _is_draft=False,
                        hc_attn_fn=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_attn_fn_broadcast=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_attn_scale=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_attn_base=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_ffn_fn=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_ffn_scale=torch.zeros(64, dtype=torch.float32, device=dev),
                        hc_ffn_base=torch.zeros(64, dtype=torch.float32, device=dev),
                        attn_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=dev)),
                        ffn_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16, device=dev)),
                        attn=attn,
                        ffn=ffn,
                        engram=None,
                    )
                    return lyr

                lyr_cur = make_cuda_layer(5)
                lyr_nxt = make_cuda_layer(6)
                for lyr in (lyr_cur, lyr_nxt):
                    dec_fp4._attach_woa_dec_fp4(lyr.attn._wo_projection_weights.a, max_rows=16)
                    dec_fp4._attach_linear_dec_fp4(lyr.attn._wo_projection_weights.b, max_rows=16)
                    dec_fp4._attach_linear_dec_fp4(lyr.attn.wq_b, max_rows=16)
                    dec_fp4._attach_linear_dec_fp4(lyr.ffn.shared_experts.gate_up_proj, max_rows=16)
                    dec_fp4._attach_linear_dec_fp4(lyr.ffn.shared_experts.down_proj, max_rows=16)
                    dec_fp4._attach_gate_fp8(lyr.ffn.gate, max_rows=256)

                desc = DeepseekV4DecoderLayer.build_l2_prefetch(lyr_cur, lyr_nxt)
                self.assertIn("WO", desc)
                self.assertIn("FFN", desc)
                self.assertIn("NEXT", desc)
                self.assertIsInstance(lyr_cur.attn._l2pf_wo, l2_prefetch.RowBandPlans)
                self.assertIsInstance(lyr_cur.attn._l2pf_ffn, l2_prefetch.RowBandPlans)
                # WO band R=8 uses MXFP4 tiles (strictly smaller than FP8 weight at R=32)
                wo_r8 = lyr_cur.attn._l2pf_wo.select(8)
                wo_r32 = lyr_cur.attn._l2pf_wo.select(32)
                self.assertLess(wo_r8.total_bytes, wo_r32.total_bytes)
                # FFN band R=8 (gate FP8 + shared FP4) < R=32 (gate FP8 + shared FP8) < R=300 (gate BF16 + shared FP8)
                ffn_r8 = lyr_cur.attn._l2pf_ffn.select(8)
                ffn_r32 = lyr_cur.attn._l2pf_ffn.select(32)
                ffn_r300 = lyr_cur.attn._l2pf_ffn.select(300)
                self.assertLess(ffn_r8.total_bytes, ffn_r32.total_bytes)
                self.assertLess(ffn_r32.total_bytes, ffn_r300.total_bytes)
                # NEXT band (attached as pre_reduce_hook closure) has RowBandPlans with R=8 < R=32
                hook = lyr_cur.ffn.experts._l2_prefetch_pre_reduce_hook
                plan_next = hook.__defaults__[0]
                self.assertIsInstance(plan_next, l2_prefetch.RowBandPlans)
                self.assertLess(
                    plan_next.select(8).total_bytes,
                    plan_next.select(32).total_bytes,
                )
                del lyr_cur, lyr_nxt, plan_next
                torch.cuda.empty_cache()
        finally:
            for k in (
                "SPARK_DS41F_DEC_FP4",
                "SPARK_DS41F_DEC_FP4_SKIP",
                "SPARK_DS41F_DEC_FP4_MAX_ROWS",
                "SPARK_DS41F_DEC_GATE",
                "SPARK_DS41F_DEC_GATE_MAX_ROWS",
            ):
                os.environ.pop(k, None)
                if saved[k] is not None:
                    os.environ[k] = saved[k]

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_09_oea_small_and_pass1_pass2_exact_and_reference(self) -> None:
        torch.manual_seed(909)
        dev = self.device
        num_experts, top_k, shards = 384, 6, 8
        scaling = 1.5
        bias = torch.randn(num_experts, dtype=torch.float32, device=dev) * 0.1
        bias_vl = torch.randn(num_experts, dtype=torch.float32, device=dev) * 0.25 + 0.3

        stock_k = router.route_partials(
            top_k,
            num_experts,
            shards,
            True,
            True,
            image_ids="int32",
            image_lo=129264,
            image_count=1,
            padding=True,
        )
        small_k = oea.route_partials_oea_small(
            top_k,
            num_experts,
            shards,
            True,
            True,
            k0=2,
            kp=24,
            dsml_exact=True,
            think_max_rows=16,
            image_ids="int32",
            image_lo=129264,
            image_count=1,
            padding=True,
        )
        p1_k = oea.route_partials_oea_pass1(
            top_k,
            num_experts,
            shards,
            True,
            True,
            k0=2,
            dsml_exact=True,
            think_max_rows=16,
            image_ids="int32",
            image_lo=129264,
            image_count=1,
            padding=True,
        )
        p2_k = oea.route_partials_oea_pass2(
            top_k,
            num_experts,
            shards,
            True,
            True,
            k0=2,
            kp=24,
            dsml_exact=True,
            think_max_rows=16,
            image_ids="int32",
            image_lo=129264,
            image_count=1,
            padding=True,
        )

        def make_case(m: int):
            # Shared latent correlation + per-token noise so OEA pools meaningfully
            base_logits = torch.randn((1, num_experts), dtype=torch.float32, device=dev) * 1.5
            per_tok = base_logits + torch.randn((m, num_experts), dtype=torch.float32, device=dev) * 0.8
            # Split across 8 shards
            partials = torch.randn((shards, m, num_experts), dtype=torch.float32, device=dev) * 0.25
            partials[0] = per_tok - partials[1:].sum(dim=0)
            # Inject exact tie on row 0 across experts 10 and 20 (verify lowest-ID tie-break!)
            partials[:, 0, 10] = 0.5
            partials[:, 0, 20] = 0.5
            bias_case = bias.clone()
            bias_case[10] = 0.5
            bias_case[20] = 0.5

            # Inject vision token 129264 on row 1
            ids = torch.full((m,), 42, dtype=torch.int32, device=dev)
            ids[1] = 129264

            # Inject padding row at m - 1, NaN on row 2, +Inf on row 3
            is_pad = torch.zeros(m, dtype=torch.bool, device=dev)
            is_pad[m - 1] = True
            partials[3, 2, 77] = float("nan")
            partials[5, 3, 123] = float("inf")

            # Flags: row 4 = in_dsml, row 5 = in_think, row 6 = in_think + in_dsml
            flags = torch.zeros(m, dtype=torch.int32, device=dev)
            flags[4] = oea.OEA_FLAG_IN_DSML
            flags[5] = oea.OEA_FLAG_IN_THINK
            flags[6] = oea.OEA_FLAG_IN_THINK | oea.OEA_FLAG_IN_DSML
            return partials, bias_case, ids, is_pad, flags

        # 1) Test Tier 1 (route_partials_oea_small) on M = 9, 16, 32
        for m in (9, 16, 32):
            partials, b_case, ids, is_pad, flags = make_case(m)
            # Solo invariance (meta[0] == 0): 100% BIT-IDENTICAL to stock route_partials!
            meta_solo = torch.tensor([0, m - 1], dtype=torch.int32, device=dev)
            idx_st = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            w_st = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            stock_k(partials, b_case, bias_vl, ids, is_pad, idx_st, w_st, scaling)

            idx_sm = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            w_sm = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            small_k(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_solo, idx_sm, w_sm, scaling
            )
            self.assertTrue(torch.equal(idx_sm, idx_st), f"small solo idx mismatch M={m}")
            self.assertTrue(torch.equal(w_sm, w_st), f"small solo weight mismatch M={m}")

            # Multi-session active (meta[0] == 1): test BOTH live_rows <= 16 AND live_rows > 16!
            live_rows_list = [min(m - 1, 12)]
            if m == 32:
                live_rows_list.append(24)  # > 16 so row 5 (in_think) gets pooled!
            for live_r in live_rows_list:
                meta_on = torch.tensor([1, live_r], dtype=torch.int32, device=dev)
                idx_sm.fill_(-99)
                w_sm.fill_(-99.0)
                small_k(
                    partials, b_case, bias_vl, ids, is_pad, flags, meta_on, idx_sm, w_sm, scaling
                )
                idx_ref, w_ref = _oea_python_reference(
                    partials, b_case, bias_vl, ids, is_pad, flags, meta_on, scaling,
                    k0=2, kp=24, dsml_exact=True, think_max_rows=16,
                    image_lo=129264, image_count=1, padding=True,
                )
                self.assertTrue(
                    torch.equal(idx_sm, idx_ref),
                    f"small active idx mismatch M={m} live={live_r}",
                )
                self.assertTrue(
                    torch.equal(w_sm, w_ref),
                    f"small active weights mismatch M={m} live={live_r} max_diff={(w_sm - w_ref).abs().max().item()}",
                )
                # Verify row 4 (in_dsml) stayed 100% bit-identical to stock
                self.assertTrue(torch.equal(idx_sm[4], idx_st[4]))
                self.assertTrue(torch.equal(w_sm[4], w_st[4]))
                # Verify row 5 (in_think): exact when live_r <= 16
                if live_r <= 16:
                    self.assertTrue(torch.equal(idx_sm[5], idx_st[5]))
                    self.assertTrue(torch.equal(w_sm[5], w_st[5]))
                # Verify padding / NaN / Inf rows are -1 and 0.0
                for bad_r in (2, 3, m - 1):
                    self.assertTrue(bool((idx_sm[bad_r] == -1).all().item()))
                    self.assertTrue(bool((w_sm[bad_r] == 0.0).all().item()))

                # Cross-tier exact check: pass1+pass2 must match small bit-for-bit!
                cmask_all = torch.zeros((40, 12), dtype=torch.uint32, device=dev)
                idx_lg = torch.full((m, top_k), -99, dtype=torch.int64, device=dev)
                w_lg = torch.full((m, top_k), -99.0, dtype=torch.float32, device=dev)
                p1_k(
                    partials, b_case, bias_vl, ids, is_pad, flags, meta_on, cmask_all,
                    idx_lg, w_lg, scaling, 7,
                )
                p2_k(
                    partials, b_case, bias_vl, ids, is_pad, flags, meta_on, cmask_all,
                    idx_lg, w_lg, scaling, 7,
                )
                self.assertTrue(torch.equal(idx_lg, idx_sm), f"cross-tier idx mismatch M={m}")
                self.assertTrue(torch.equal(w_lg, w_sm), f"cross-tier weight mismatch M={m}")

        # 2) Test Tier 2 (route_partials_oea_pass1 + pass2) on M = 48, 96
        for m in (48, 96):
            partials, b_case, ids, is_pad, flags = make_case(m)
            cmask_all = torch.zeros((40, 12), dtype=torch.uint32, device=dev)

            # Solo invariance (meta[0] == 0)
            meta_solo = torch.tensor([0, m - 1], dtype=torch.int32, device=dev)
            idx_st = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            w_st = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            stock_k(partials, b_case, bias_vl, ids, is_pad, idx_st, w_st, scaling)

            idx_lg = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            w_lg = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            p1_k(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_solo, cmask_all,
                idx_lg, w_lg, scaling, 12,
            )
            p2_k(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_solo, cmask_all,
                idx_lg, w_lg, scaling, 12,
            )
            self.assertTrue(torch.equal(idx_lg, idx_st), f"large solo idx mismatch M={m}")
            self.assertTrue(torch.equal(w_lg, w_st), f"large solo weight mismatch M={m}")

            # Multi-session active (meta[0] == 1, live_rows = m - 1 > 16)
            cmask_all.zero_()
            meta_on = torch.tensor([1, m - 1], dtype=torch.int32, device=dev)
            idx_lg.fill_(-99)
            w_lg.fill_(-99.0)
            p1_k(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_on, cmask_all,
                idx_lg, w_lg, scaling, 12,
            )
            p2_k(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_on, cmask_all,
                idx_lg, w_lg, scaling, 12,
            )
            idx_ref, w_ref = _oea_python_reference(
                partials, b_case, bias_vl, ids, is_pad, flags, meta_on, scaling,
                k0=2, kp=24, dsml_exact=True, think_max_rows=16,
                image_lo=129264, image_count=1, padding=True,
            )
            self.assertTrue(torch.equal(idx_lg, idx_ref), f"large active idx mismatch M={m}")
            self.assertTrue(torch.equal(w_lg, w_ref), f"large active weights mismatch M={m}")
            # Verify OEA actually reduced unique experts compared to stock
            uniq_stock = int(torch.unique(idx_st[idx_st >= 0]).numel())
            uniq_oea = int(torch.unique(idx_lg[idx_lg >= 0]).numel())
            self.assertLess(
                uniq_oea,
                uniq_stock,
                f"OEA should pool experts at M={m}: oea={uniq_oea} vs stock={uniq_stock}",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_10_oea_state_scanner_and_cudagraph_capture_replay(self) -> None:
        torch.manual_seed(1010)
        dev = self.device
        cfg = oea.OEAConfig(k0=2, kp=24, min_rows=9, dsml_exact=True, think_max_rows=16)
        state = oea.OEAState(
            max_num_reqs=16, max_num_tokens=128, num_layers=40, device=dev, config=cfg
        )

        # Build mock RequestState with GPU token history
        all_tokens = torch.zeros((16, 64), dtype=torch.int32, device=dev)
        num_computed = torch.zeros(16, dtype=torch.int32, device=dev)
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=all_tokens),
            num_computed_tokens=SimpleNamespace(gpu=num_computed),
        )

        # Req 0: inside <think>
        all_tokens[0, :4] = torch.tensor([10, 11, oea.TOKEN_THINK_START, 50], dtype=torch.int32, device=dev)
        num_computed[0] = 4
        # Req 1: opened <｜DSML｜ calls> and closed </｜DSML｜ parameter> (STILL in_dsml=1!)
        all_tokens[1, :10] = torch.tensor(
            [10, oea.TOKEN_LT, oea.TOKEN_DSML_ATOM, oea.TOKEN_DSML_CALLS, 32,
             oea.TOKEN_LT_SLASH, oea.TOKEN_DSML_ATOM, 10767, 32, 99],
            dtype=torch.int32,
            device=dev,
        )
        num_computed[1] = 10
        # Req 2: normal prose (exited think & exited </｜DSML｜ calls>)
        all_tokens[2, :10] = torch.tensor(
            [oea.TOKEN_THINK_START, 55, oea.TOKEN_THINK_END,
             oea.TOKEN_LT, oea.TOKEN_DSML_ATOM, oea.TOKEN_DSML_CALLS,
             oea.TOKEN_LT_SLASH, oea.TOKEN_DSML_ATOM, oea.TOKEN_DSML_CALLS, 32],
            dtype=torch.int32,
            device=dev,
        )
        num_computed[2] = 10

        # Step 1: 3 requests x 4 tokens = 12 live tokens padded to 16
        idx_map = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
        qsl = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=dev)
        in_ids = torch.full((16,), 77, dtype=torch.int32, device=dev)
        # Put </think> on draft token 3 of req 0 (should update row 3 flag without mutating committed in_think[0]!)
        in_ids[3] = oea.TOKEN_THINK_END
        is_pad = torch.zeros(16, dtype=torch.bool, device=dev)
        is_pad[12:] = True
        batch = SimpleNamespace(
            num_reqs=3,
            num_tokens_after_padding=16,
            has_prefill=False,
            idx_mapping=idx_map,
            query_start_loc=qsl,
            input_ids=in_ids,
            is_padding=is_pad,
        )
        # Dirty cmask_all to verify prepare_step zeroes all 40 layers
        state.cmask_all.fill_(0xDEADBEEF)
        state.prepare_step(batch, req_states)
        torch.cuda.synchronize()

        self.assertEqual(state.meta.tolist(), [1, 12])
        self.assertTrue(bool((state.cmask_all == 0).all().item()))
        # Req 0 rows 0..2 = in_think (1), row 3 = </think> -> 0; committed in_think[0] still 1!
        self.assertEqual(state.row_flags[:4].tolist(), [1, 1, 1, 0])
        self.assertEqual(int(state.in_think[0].item()), 1)
        # Req 1 rows 4..7 = in_dsml (2)
        self.assertEqual(state.row_flags[4:8].tolist(), [2, 2, 2, 2])
        self.assertEqual(int(state.in_dsml[1].item()), 1)
        # Req 2 rows 8..11 = normal (0), padding rows 12..15 = 0
        self.assertEqual(state.row_flags[8:16].tolist(), [0] * 8)

        # Verify reset_request clears req 1 cleanly on stream
        state.reset_request(1)
        torch.cuda.synchronize()
        self.assertEqual(int(state.scan_pos[1].item()), 0)
        self.assertEqual(int(state.in_think[1].item()), 0)
        self.assertEqual(int(state.in_dsml[1].item()), 0)

        # Verify hold_back across step boundary: committed ends with `</` `｜DSML｜`,
        # then next step commits `calls` -> exits in_dsml cleanly!
        state.reset_request(3)
        all_tokens[3, :6] = torch.tensor(
            [oea.TOKEN_LT, oea.TOKEN_DSML_ATOM, oea.TOKEN_DSML_CALLS, 32,
             oea.TOKEN_LT_SLASH, oea.TOKEN_DSML_ATOM],
            dtype=torch.int32,
            device=dev,
        )
        num_computed[3] = 6
        b_hb1 = SimpleNamespace(
            num_reqs=1,
            num_tokens_after_padding=1,
            has_prefill=False,
            idx_mapping=torch.tensor([3], dtype=torch.int64, device=dev),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            input_ids=torch.tensor([oea.TOKEN_DSML_CALLS], dtype=torch.int32, device=dev),
            is_padding=None,
        )
        state.prepare_step(b_hb1, req_states)
        torch.cuda.synchronize()
        # Held back by 2 (scan_pos == 4), still conservatively in_dsml == 1 until `calls` commits
        self.assertEqual(int(state.scan_pos[3].item()), 4)
        self.assertEqual(int(state.in_dsml[3].item()), 1)
        # Now `calls` commits into all_token_ids[3, 6]
        all_tokens[3, 6] = oea.TOKEN_DSML_CALLS
        num_computed[3] = 7
        b_hb2 = SimpleNamespace(
            num_reqs=1,
            num_tokens_after_padding=1,
            has_prefill=False,
            idx_mapping=torch.tensor([3], dtype=torch.int64, device=dev),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            input_ids=torch.tensor([99], dtype=torch.int32, device=dev),
            is_padding=None,
        )
        state.prepare_step(b_hb2, req_states)
        torch.cuda.synchronize()
        self.assertEqual(int(state.scan_pos[3].item()), 7)
        self.assertEqual(int(state.in_dsml[3].item()), 0)
        self.assertEqual(int(state.row_flags[0].item()), 0)

        # CUDA Graph capture + replay serving BOTH solo (meta[0]==0) AND multi-session (meta[0]==1)
        num_experts, top_k, shards = 384, 6, 8
        bias = torch.randn(num_experts, dtype=torch.float32, device=dev) * 0.1
        stock_k = router.route_partials(top_k, num_experts, shards, False, True, padding=True)

        for m, use_large in ((16, False), (48, True)):
            with self.subTest(cudagraph_M=m):
                partials = torch.randn((shards, m, num_experts), dtype=torch.float32, device=dev) * 0.5
                no_img = torch.zeros(m, dtype=torch.bool, device=dev)
                pad_buf = torch.zeros(m, dtype=torch.bool, device=dev)
                pad_buf[m - 2 :] = True
                out_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
                out_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)

                if not use_large:
                    k_sm = oea.route_partials_oea_small(
                        top_k, num_experts, shards, False, True,
                        k0=2, kp=24, dsml_exact=True, think_max_rows=16, padding=True,
                    )
                    run_fn = lambda: k_sm(
                        partials, bias, bias, no_img, pad_buf,
                        state.row_flags, state.meta, out_idx, out_w, 1.5,
                    )
                else:
                    k_p1 = oea.route_partials_oea_pass1(
                        top_k, num_experts, shards, False, True,
                        k0=2, dsml_exact=True, think_max_rows=16, padding=True,
                    )
                    k_p2 = oea.route_partials_oea_pass2(
                        top_k, num_experts, shards, False, True,
                        k0=2, kp=24, dsml_exact=True, think_max_rows=16, padding=True,
                    )
                    run_fn = lambda: (
                        k_p1(
                            partials, bias, bias, no_img, pad_buf,
                            state.row_flags, state.meta, state.cmask_all,
                            out_idx, out_w, 1.5, 5,
                        ),
                        k_p2(
                            partials, bias, bias, no_img, pad_buf,
                            state.row_flags, state.meta, state.cmask_all,
                            out_idx, out_w, 1.5, 5,
                        ),
                    )

                # Warmup before capture
                state.prepare_dummy(m)
                run_fn()
                torch.cuda.synchronize()

                # Capture ONE CUDA graph with dummy (zeroed) OEAState
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    run_fn()
                torch.cuda.synchronize()

                # Compute stock reference
                st_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
                st_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
                stock_k(partials, bias, bias, no_img, pad_buf, st_idx, st_w, 1.5)

                # Replay 1: SOLO (meta[0] == 0) -> 100% bit-identical to stock!
                state.meta.copy_(torch.tensor([0, m - 2], dtype=torch.int32, device=dev))
                state.row_flags[:m].zero_()
                state.cmask_all.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_idx, st_idx), f"CG solo idx mismatch M={m}")
                self.assertTrue(torch.equal(out_w, st_w), f"CG solo weight mismatch M={m}")

                # Replay 2: MULTI-SESSION (meta[0] == 1) on SAME graph -> bit-identical to OEA ref!
                state.meta.copy_(torch.tensor([1, m - 2], dtype=torch.int32, device=dev))
                state.row_flags[:m].zero_()
                state.row_flags[0] = oea.OEA_FLAG_IN_DSML
                state.row_flags[1] = oea.OEA_FLAG_IN_THINK
                state.cmask_all.zero_()
                g.replay()
                torch.cuda.synchronize()
                ref_idx, ref_w = _oea_python_reference(
                    partials, bias, None, None, pad_buf,
                    state.row_flags[:m], state.meta, 1.5,
                    k0=2, kp=24, dsml_exact=True, think_max_rows=16, padding=True,
                )
                self.assertTrue(torch.equal(out_idx, ref_idx), f"CG multi idx mismatch M={m}")
                self.assertTrue(
                    torch.equal(out_w, ref_w),
                    f"CG multi weight mismatch M={m} max_diff={(out_w - ref_w).abs().max().item()}",
                )

                # Replay 3: Back to SOLO (meta[0] == 0) on SAME graph -> bit-identical to stock!
                state.meta.copy_(torch.tensor([0, m - 2], dtype=torch.int32, device=dev))
                state.cmask_all.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_idx, st_idx), f"CG solo-2 idx mismatch M={m}")
                self.assertTrue(torch.equal(out_w, st_w), f"CG solo-2 weight mismatch M={m}")

        # End-to-end TileLangGateRouter + OEAState wiring check (both M=16 small & M=48 pass1+2)
        from vllm.v1.worker.workspace import use_preallocated_workspace

        old_oea = os.environ.get("SPARK_DS41F_OEA")
        os.environ["SPARK_DS41F_OEA"] = "2,24,9"
        try:
            gate_layer = torch.nn.Module()
            gate_layer.weight = torch.nn.Parameter(
                torch.randn((384, 5120), dtype=torch.bfloat16, device=dev) * 0.1,
                requires_grad=False,
            )
            gate_layer.out_dtype = torch.float32
            rt = router.TileLangGateRouter(
                top_k=6,
                global_num_experts=384,
                e_score_correction_bias=bias,
                scoring_func="sqrtsoftplus",
                renormalize=True,
                routed_scaling_factor=1.5,
                gate=gate_layer,
            )
            rt._mask_variants = (False,)
            rt._oea_layer_idx = 3
            rt._oea_state = state
            lm = linear.TileLangLinearMethod()
            lm.declare_layer_kernels(gate_layer)
            rt.declare_kernels()
            self.assertIn((None, None), rt._oea_small_kernels)
            self.assertIn((None, None), rt._oea_pass1_kernels)
            self.assertIn((None, None), rt._oea_pass2_kernels)

            ws = torch.empty((4 * 1024 * 1024,), dtype=torch.uint8, device=dev)
            with use_preallocated_workspace(ws):
                for m in (16, 48):
                    x_in = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) * 0.25
                    # Solo (meta[0] == 0) via OEA-wired router must match stock router bit-for-bit
                    state.meta.copy_(torch.tensor([0, m], dtype=torch.int32, device=dev))
                    state.row_flags[:m].zero_()
                    state.cmask_all.zero_()
                    w_oea_solo, id_oea_solo = rt._compute_routing(x_in, x_in, torch.int64)
                    rt._oea_state = None
                    w_stock, id_stock = rt._compute_routing(x_in, x_in, torch.int64)
                    rt._oea_state = state
                    self.assertTrue(torch.equal(id_oea_solo, id_stock))
                    self.assertTrue(torch.equal(w_oea_solo, w_stock))
                    # Multi-session (meta[0] == 1) executes cleanly with finite weights
                    state.meta.copy_(torch.tensor([1, m], dtype=torch.int32, device=dev))
                    state.row_flags[:m].zero_()
                    state.cmask_all.zero_()
                    w_oea_on, id_oea_on = rt._compute_routing(x_in, x_in, torch.int64)
                    self.assertEqual(tuple(id_oea_on.shape), (m, 6))
                    self.assertTrue(bool(torch.isfinite(w_oea_on).all().item()))
            del gate_layer, rt, ws
            torch.cuda.empty_cache()
        finally:
            if old_oea is None:
                os.environ.pop("SPARK_DS41F_OEA", None)
            else:
                os.environ["SPARK_DS41F_OEA"] = old_oea


if __name__ == "__main__":
    unittest.main(verbosity=2)
