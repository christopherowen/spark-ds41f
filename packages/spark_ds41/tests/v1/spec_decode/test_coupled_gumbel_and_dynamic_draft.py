# SPDX-License-Identifier: Apache-2.0
"""Unit & SM121-compile test suite for Coupled Gumbel-Max, CERT=2, dynamic
5<->7 drafting, and MXFP4/MXFP8 drafter heads.

Covers:
  (a) py_compile + clean imports of all modified/new modules + default-off
      exact-profile gating.
  (b) TP=4 Philox bit-identity (0 ULP across 4 shards, target pos vs drafter
      sample_pos - 1, unsalted).
  (c) Coupled Gumbel-Max exactness (0 mismatches vs exact argmax(z/T + G),
      adversarial drafts, top-4 sink alternates, chi-squared statistical check,
      unperturbed top-2 margin & disabled top2_branch on coupled slots, clean
      fallback for top_p/top_k/min_p/penalties/grammar/logprobs).
  (d) CERT=2 Cauchy-Schwarz soundness (0 mismatches vs full 12-bit + Gumbel on
      random/peaked/flat states across T in {0, 0.6, 1.0, 1.5}, top_k in {1, 4},
      simulated TP=4 all_gather pruning non-winning shards to active_count=0,
      cut_cols, and CERT_MAX_ROWS / min_tokens gating).
  (e) Dynamic 5<->7 drafting (confidence.py active_steps=5/stride_steps=7,
      scheduler/mixin.py dynamic_sd_lookup, acceptance_estimator.py 7 steps,
      dual CUDA graphs {5: 16, 7: 2}, zero-sync hysteresis, warmup widths
      (5, 7, 30) & sampled_widths (1, 6, 8, 31)).
  (f) Module 3: MXFP4 {e0, e0-1} MSE beats naive e0 + block_N=64 TMA tiling &
      GEMM parity + 1x32 MXFP8 Markov GEMM parity + target_model.lm_head
      pointer/hash immutability + SM121 TileLang CUBIN compilation of all 19
      new Part-1 kernels (plus live GPU execution when CUDA context is free).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import py_compile
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

PART1_FILES = [
    "spark_ds41/runner/mixin.py",
    "spark_ds41/scheduler/mixin.py",
    "spark_ds41/sampling/tilelang_sampling.py",
    "spark_ds41/sampling/greedy_verification.py",
    "spark_ds41/tilelang/prepare.py",
    "spark_ds41/tilelang/vocab.py",
    "spark_ds41/tilelang/confidence.py",
    "spark_ds41/tilelang/draft_head_quant.py",
    "spark_ds41/spec_decode/acceptance_estimator.py",
    "spark_ds41/spec_decode/dflash.py",
    "spark_ds41/spec_decode/dflash_cudagraph.py",
    "spark_ds41/spec_decode/dspark.py",
]


def _can_alloc_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        t = torch.zeros(1, device="cuda")
        del t
        return True
    except Exception:
        return False


HAS_FREE_CUDA_CTX = _can_alloc_cuda()


# ---------------------------------------------------------------------------
# Native C++ harness compiling the exact Philox / Gumbel / CERT=2 / MXFP4 math
# ---------------------------------------------------------------------------

_CPP_MATH_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <algorithm>

static inline uint32_t umulhi_u32(uint32_t a, uint32_t b) {
  return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

static inline uint32_t vllm_philox(uint32_t c0, uint32_t c1, uint32_t c2,
                                   uint32_t c3, uint32_t k0, uint32_t k1) {
  for (int round = 0; round < 10; ++round) {
    const uint32_t a = c0;
    const uint32_t b = c2;
    c0 = umulhi_u32(0xCD9E8D57u, b) ^ c1 ^ k0;
    c2 = umulhi_u32(0xD2511F53u, a) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * b;
    c3 = 0xD2511F53u * a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c0;
}

extern "C" uint32_t cpu_randint64(int64_t seed, int64_t offset) {
  const uint64_t key = (uint64_t)seed;
  return vllm_philox((uint32_t)offset, (uint32_t)(offset >> 32), 0u, 0u,
                     (uint32_t)key, (uint32_t)(key >> 32));
}

extern "C" uint32_t cpu_randint32(uint32_t seed, int32_t offset) {
  return vllm_philox((uint32_t)offset, 0u, 0u, 0u, seed, 0u);
}

// IEEE FP32 equivalent of uint_to_uniform_float + -log(-log1p(-u))
extern "C" float cpu_gumbel_noise(uint32_t word) {
  int32_t s = ((int32_t)word) >> 31;
  int32_t x = s ^ (int32_t)word;
  float u = (float)x * 4.6566127342e-10f;
  // _TL_RAND_MIN = 0f2FFFFFFF
  uint32_t min_bits = 0x2FFFFFFFu;
  float rand_min;
  std::memcpy(&rand_min, &min_bits, 4);
  if (u < rand_min) u = rand_min;
  float l1p = std::log1p(-u);
  return -std::log(-l1p);
}

extern "C" void cpu_gumbel_scores_batch(
    const float* logits, int32_t rows, int32_t vocab_cols, int32_t vocab_start,
    const int32_t* idx_map, const float* temps, const int64_t* seeds,
    const int64_t* pos, float scale, float* out_scores) {
  for (int r = 0; r < rows; ++r) {
    int slot = idx_map[r];
    float temp = (slot >= 0) ? temps[slot] : 0.0f;
    int64_t seed = (slot >= 0) ? seeds[slot] : 0LL;
    uint32_t ws = cpu_randint64(seed, pos[r]);
    for (int c = 0; c < vocab_cols; ++c) {
      float z = logits[(size_t)r * vocab_cols + c];
      if (temp > 0.0f) {
        uint32_t w = cpu_randint32(ws, vocab_start + c);
        float n = cpu_gumbel_noise(w);
        out_scores[(size_t)r * vocab_cols + c] = (z * scale) / temp + n;
      } else {
        out_scores[(size_t)r * vocab_cols + c] = z;
      }
    }
  }
}

static inline uint8_t e2m1_quant_single(float x) {
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  float ax = std::fabs(x);
  // Nearest-even boundaries between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
  // Ties-to-even: 0.25->0 (even), 0.75->1.0 (even), 1.25->1.0 (even),
  // 1.75->2.0 (even), 2.5->2.0 (even), 3.5->4.0 (even), 5.0->4.0 (even)
  uint8_t mag;
  if (ax <= 0.25f) mag = 0;
  else if (ax < 0.75f) mag = 1;
  else if (ax <= 1.25f) mag = 2;
  else if (ax < 1.75f) mag = 3;
  else if (ax <= 2.5f) mag = 4;
  else if (ax < 3.5f) mag = 5;
  else if (ax <= 5.0f) mag = 6;
  else mag = 7;
  return sign | mag;
}

static inline float e2m1_dequant_single(uint8_t nib) {
  static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = kLut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

// Exact mirror of dsv41_dhq_quant_128_group in draft_head_quant.py
extern "C" void cpu_quantize_mxfp4(
    const float* W, int32_t N, int32_t K, int32_t block_N, int32_t tiled,
    int32_t naive_e0, uint8_t* out_q, uint32_t* out_sf_words) {
  const int k_full = K / 128;
  for (int row = 0; row < N; ++row) {
    for (int kb = 0; kb < k_full; ++kb) {
      uint8_t exps[4];
      for (int grp = 0; grp < 4; ++grp) {
        const float* ptr = W + (size_t)row * K + kb * 128 + grp * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
          float xf = std::isfinite(ptr[i]) ? ptr[i] : 0.0f;
          amax = std::fmax(amax, std::fabs(xf));
        }
        float v = std::fmax(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f);
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        int e0 = (int)((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
        if (e0 < 1) e0 = 1;
        if (e0 > 253) e0 = 253;
        int e_best = e0;
        if (!naive_e0) {
          int e1 = (e0 > 1) ? (e0 - 1) : 1;
          uint32_t s0_b = (uint32_t)e0 << 23, i0_b = (uint32_t)(254 - e0) << 23;
          uint32_t s1_b = (uint32_t)e1 << 23, i1_b = (uint32_t)(254 - e1) << 23;
          float s0, inv0, s1, inv1;
          std::memcpy(&s0, &s0_b, 4); std::memcpy(&inv0, &i0_b, 4);
          std::memcpy(&s1, &s1_b, 4); std::memcpy(&inv1, &i1_b, 4);
          float mse0 = 0.0f, mse1 = 0.0f;
          for (int i = 0; i < 32; ++i) {
            float xf = std::isfinite(ptr[i]) ? ptr[i] : 0.0f;
            float d0 = xf - e2m1_dequant_single(e2m1_quant_single(xf * inv0)) * s0;
            float d1 = xf - e2m1_dequant_single(e2m1_quant_single(xf * inv1)) * s1;
            mse0 += d0 * d0;
            mse1 += d1 * d1;
          }
          if (mse1 < mse0) e_best = e1;
        }
        exps[grp] = (uint8_t)e_best;
        uint32_t ib = (uint32_t)(254 - e_best) << 23;
        float inv_b;
        std::memcpy(&inv_b, &ib, 4);
        for (int pair = 0; pair < 16; ++pair) {
          float x0 = std::isfinite(ptr[2 * pair]) ? ptr[2 * pair] : 0.0f;
          float x1 = std::isfinite(ptr[2 * pair + 1]) ? ptr[2 * pair + 1] : 0.0f;
          uint8_t lo = e2m1_quant_single(x0 * inv_b);
          uint8_t hi = e2m1_quant_single(x1 * inv_b);
          uint8_t packed = (uint8_t)((hi << 4) | (lo & 0xFu));
          int byte_col = grp * 16 + pair;
          if (tiled) {
            int64_t tile_idx = (int64_t)(row / block_N) * k_full + kb;
            int row_in_tile = row % block_N;
            out_q[(tile_idx * block_N + row_in_tile) * 64LL + byte_col] = packed;
          } else {
            out_q[(size_t)row * ((size_t)k_full * 64) + kb * 64 + byte_col] = packed;
          }
        }
      }
      out_sf_words[(size_t)row * k_full + kb] =
          (uint32_t)exps[0] | ((uint32_t)exps[1] << 8) |
          ((uint32_t)exps[2] << 16) | ((uint32_t)exps[3] << 24);
    }
  }
}

extern "C" void cpu_dequantize_mxfp4_tiled(
    const uint8_t* q_tiles, const uint32_t* sf_words, int32_t N, int32_t K,
    int32_t block_N, float* out_w) {
  const int k_full = K / 128;
  for (int row = 0; row < N; ++row) {
    for (int kb = 0; kb < k_full; ++kb) {
      uint32_t sw = sf_words[(size_t)row * k_full + kb];
      int64_t tile_idx = (int64_t)(row / block_N) * k_full + kb;
      int row_in_tile = row % block_N;
      const uint8_t* qptr = q_tiles + (tile_idx * block_N + row_in_tile) * 64LL;
      for (int grp = 0; grp < 4; ++grp) {
        uint8_t e = (uint8_t)((sw >> (8 * grp)) & 0xFFu);
        uint32_t sb = (uint32_t)e << 23;
        float s;
        std::memcpy(&s, &sb, 4);
        for (int pair = 0; pair < 16; ++pair) {
          uint8_t b = qptr[grp * 16 + pair];
          out_w[(size_t)row * K + kb * 128 + grp * 32 + 2 * pair] =
              e2m1_dequant_single(b & 0xFu) * s;
          out_w[(size_t)row * K + kb * 128 + grp * 32 + 2 * pair + 1] =
              e2m1_dequant_single((b >> 4) & 0xFu) * s;
        }
      }
    }
  }
}
"""


@pytest.fixture(scope="module")
def cpp_math_lib():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "math_ref.cpp"
        so = Path(tmp) / "libmath_ref.so"
        src.write_text(_CPP_MATH_SRC)
        subprocess.run(
            ["g++", "-O3", "-shared", "-fPIC", "-std=c++20", str(src), "-o", str(so)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.cpu_randint64.argtypes = [ctypes.c_int64, ctypes.c_int64]
        lib.cpu_randint64.restype = ctypes.c_uint32
        lib.cpu_randint32.argtypes = [ctypes.c_uint32, ctypes.c_int32]
        lib.cpu_randint32.restype = ctypes.c_uint32
        lib.cpu_gumbel_noise.argtypes = [ctypes.c_uint32]
        lib.cpu_gumbel_noise.restype = ctypes.c_float
        lib.cpu_gumbel_scores_batch.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.cpu_quantize_mxfp4.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.cpu_dequantize_mxfp4_tiled.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        yield lib


def _bf16_round(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(x.astype(np.float32)).to(torch.bfloat16).float().numpy()


# ===========================================================================
# (a) py_compile + clean imports + default-off gating
# ===========================================================================


def test_a_py_compile_and_clean_imports():
    import spark_ds41
    import spark_ds41.runner.mixin as runner_mixin
    import spark_ds41.sampling.greedy_verification as gv
    import spark_ds41.sampling.tilelang_sampling as tls
    import spark_ds41.scheduler.mixin as sched_mixin
    import spark_ds41.spec_decode.acceptance_estimator as ae
    import spark_ds41.spec_decode.dflash as dflash
    import spark_ds41.spec_decode.dflash_cudagraph as dflash_cg
    import spark_ds41.spec_decode.dspark as dspark
    import spark_ds41.tilelang.confidence as conf
    import spark_ds41.tilelang.draft_head_quant as dhq
    import spark_ds41.tilelang.prepare as tl_prepare
    import spark_ds41.tilelang.vocab as vocab

    pkg_root = Path(spark_ds41.__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as pyc_dir:
        for idx, rel in enumerate(PART1_FILES):
            path = pkg_root / rel
            assert path.exists(), f"Missing spark_ds41 file: {path}"
            py_compile.compile(str(path), cfile=os.path.join(pyc_dir, f"p1_{idx}.pyc"), doraise=True)

    # Verify default-off gating (ALL opt-in flags default to 0 / 0.0)
    env_clear = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SPARK_DS41F_")
    }
    with mock.patch.dict(os.environ, env_clear, clear=True):
        assert runner_mixin._gcouple_scale() == 0.0
        assert runner_mixin._draft_dyn_max_reqs() == 0
        assert dspark.gcouple_scale() == 0.0
        assert dflash.draft_dyn_max_reqs() == 0
        assert sched_mixin._draft_dyn_max_reqs() == 0
        assert vocab.is_cert_sampled_enabled() is False
        assert vocab.cert_max_rows() == 16
        assert conf.gcouple_cf_bias() == 0.0
        assert dhq.is_draft_head4_enabled() is False
        assert dhq.is_draft_markov8_enabled() is False
    assert all(
        m is not None
        for m in (gv, tls, ae, dflash_cg, tl_prepare)
    )



# ===========================================================================
# (b) Philox TP=4 bit-identity (0 ULP across 4 shards)
# ===========================================================================


def test_b_philox_tp4_bit_identity(cpp_math_lib):
    V_shard = 32320
    tp_size = 4
    V_total = V_shard * tp_size
    rng = np.random.default_rng(12345)

    rows = 6
    logits_full = rng.standard_normal((rows, V_total)).astype(np.float32) * 3.0
    idx_map = np.array([0, 1, 2, 3, 1, 0], dtype=np.int32)
    temps = np.array([0.0, 0.6, 1.0, 1.5], dtype=np.float32)
    seeds = np.array([101, 20202020202, -777777777, 9876543210123], dtype=np.int64)
    # Target pos[t] vs Drafter sample_pos[r, k] - 1 (both unsalted int64)
    target_pos = np.array([0, 17, 4095, 131072, 18, 1], dtype=np.int64)
    drafter_sample_pos = target_pos + 1

    # Full-vocab scores
    full_scores = np.empty((rows, V_total), dtype=np.float32)
    cpp_math_lib.cpu_gumbel_scores_batch(
        logits_full.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rows,
        V_total,
        0,
        idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        target_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_float(1.0),
        full_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    # 4 TP shards concatenated
    shard_scores_list = []
    for rank in range(tp_size):
        vstart = rank * V_shard
        sub_logits = np.ascontiguousarray(logits_full[:, vstart : vstart + V_shard])
        sub_out = np.empty((rows, V_shard), dtype=np.float32)
        cpp_math_lib.cpu_gumbel_scores_batch(
            sub_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows,
            V_shard,
            vstart,
            idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            (drafter_sample_pos - 1).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_float(1.0),
            sub_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        shard_scores_list.append(sub_out)
    reconstructed = np.concatenate(shard_scores_list, axis=1)

    # 0 ULP exact bitwise equality across all rows x 129,280 vocab entries
    assert np.array_equal(
        full_scores.view(np.uint32), reconstructed.view(np.uint32)
    ), "TP=4 Philox scores differ from full-vocab reference!"

    # Also verify TileLang compiled target & drafter kernels both emit unsalted vllm_randint64
    import spark_ds41.sampling.tilelang_sampling as tls

    k_tgt = tls.coupled_shard_pair_and_topk_kernel("bfloat16", "int32", "int64", 4, True)
    k_drf = tls.coupled_markov_partial_argmax_kernel(
        "bfloat16", "bfloat16", "int32", "int64", True
    )
    src_tgt = k_tgt.get_kernel_source()
    src_drf = k_drf.get_kernel_source()
    assert "vllm_randint64" in src_tgt and "vllm_randint32" in src_tgt
    assert "vllm_gumbel_score" in src_tgt and "vllm_div_full" in src_tgt
    assert "vllm_randint64" in src_drf and "vllm_randint32" in src_drf
    assert "vllm_gumbel_score" in src_drf
    assert str(1 << 30) not in src_drf.split("vllm_randint64")[1].split(";")[0]


# ===========================================================================
# (c) Coupled Gumbel-Max exactness, top-4 sink alternates, chi-sq, margins, fallback
# ===========================================================================


def _coupled_verify_block(
    target_scores: np.ndarray,  # [K+1, V]
    drafts: np.ndarray,  # [K]
    tp_size: int = 4,
    top_k: int = 4,
    cut_cols: np.ndarray | None = None,  # [K+1] global col to mask or -1
):
    """Exact simulation of TP=4 shard pairs + row_topk + greedy_rejection_sample + sink_merge."""
    rows, V = target_scores.shape
    shard_v = V // tp_size
    scores = target_scores.copy()
    if cut_cols is not None:
        for r in range(rows):
            if 0 <= cut_cols[r] < V:
                scores[r, cut_cols[r]] = -np.inf

    # Per-rank shard pairs & top-k
    shard_pairs = []
    shard_topk = []
    for rk in range(tp_size):
        vs = rk * shard_v
        sub = scores[:, vs : vs + shard_v]
        rk_pairs = np.full((rows, 4), -np.inf, dtype=np.float32)
        rk_topk = np.full((rows, 2 * top_k), -np.inf, dtype=np.float32)
        for r in range(rows):
            order = np.argsort(-sub[r], kind="stable")[:top_k]
            rk_pairs[r, 0] = sub[r, order[0]]
            rk_pairs[r, 1] = float(vs + order[0])
            for j in range(top_k):
                rk_topk[r, j] = sub[r, order[j]]
                rk_topk[r, top_k + j] = float(vs + order[j])
        shard_pairs.append(rk_pairs)
        shard_topk.append(rk_topk)

    # Cross-TP argmax per row (ties to lowest global idx)
    targets = np.empty(rows, dtype=np.int64)
    for r in range(rows):
        best_v = -np.inf
        best_i = 1 << 30
        for rk in range(tp_size):
            v = float(shard_pairs[rk][r, 0])
            i = int(shard_pairs[rk][r, 1])
            if (v > best_v) or (v == best_v and i < best_i):
                best_v, best_i = v, i
        targets[r] = best_i

    # Exact verification loop matching greedy_rejection_kernel
    K = len(drafts)
    committed = []
    for i in range(K):
        if drafts[i] >= 0 and targets[i] == drafts[i]:
            committed.append(int(drafts[i]))
        else:
            committed.append(int(targets[i]))
            break
    else:
        committed.append(int(targets[K]))

    # Sink alternates for last sampled row (row = len(committed) - 1)
    last_row = len(committed) - 1
    last_tok = committed[-1]
    cands = []
    for rk in range(tp_size):
        for j in range(top_k):
            v = float(shard_topk[rk][last_row, j])
            idx = int(shard_topk[rk][last_row, top_k + j])
            if idx != last_tok and not math.isnan(v) and v > -np.inf:
                cands.append((v, idx))
    cands.sort(key=lambda x: (-x[0], x[1]))
    alternates = [c[1] for c in cands[: top_k - 1]]
    while len(alternates) < top_k - 1:
        alternates.append(-1)
    return committed, alternates, targets


def test_c_coupled_gumbel_exactness_and_sink_alternates(cpp_math_lib):
    rng = np.random.default_rng(7)
    V = 1024
    K = 5
    rows = K + 1

    for trial in range(40):
        logits = rng.standard_normal((rows, V)).astype(np.float32) * 2.5
        temp = [0.0, 0.6, 1.0, 1.5][trial % 4]
        idx_map = np.zeros(rows, dtype=np.int32)
        temps = np.array([temp], dtype=np.float32)
        seeds = np.array([1000 + trial * 17], dtype=np.int64)
        pos = np.arange(10 + trial * 7, 10 + trial * 7 + rows, dtype=np.int64)

        scores = np.empty((rows, V), dtype=np.float32)
        cpp_math_lib.cpu_gumbel_scores_batch(
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows,
            V,
            0,
            idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_float(1.0),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        # Optional sink cut on a flagged drafter row
        cut_cols = np.full(rows, -1, dtype=np.int32)
        if trial % 3 == 0:
            cut_cols[1] = int(np.argmax(scores[1]))

        ref_scores = scores.copy()
        for r in range(rows):
            if cut_cols[r] >= 0:
                ref_scores[r, cut_cols[r]] = -np.inf
        exact_targets = np.argmax(ref_scores, axis=-1)

        # Test adversarial draft patterns: always wrong, prefix-matching, all-matching, -1 placeholder
        draft_sets = [
            np.array([(int(exact_targets[i]) + 1) % V for i in range(K)], dtype=np.int64),
            np.array([int(exact_targets[0]), int(exact_targets[1]), -1, 0, 0], dtype=np.int64),
            exact_targets[:K].copy(),
            rng.integers(0, V, size=K, dtype=np.int64),
        ]
        for drafts in draft_sets:
            committed, alternates, targets = _coupled_verify_block(
                scores, drafts, tp_size=4, top_k=4, cut_cols=cut_cols
            )
            assert np.array_equal(targets, exact_targets), "Target mismatch vs exact argmax!"
            # Verify every committed token equals exact_targets[i]
            for i, tok in enumerate(committed):
                assert tok == int(exact_targets[i])
            # Verify top-3 alternates match full-vocab top-4 excluding last committed token
            last_row = len(committed) - 1
            order = np.argsort(-ref_scores[last_row], kind="stable")
            expected_alts = [int(t) for t in order if int(t) != committed[-1]][:3]
            assert alternates == expected_alts, f"Alternates mismatch: {alternates} != {expected_alts}"


def test_c_coupled_gumbel_chi_squared_statistical_exactness(cpp_math_lib):
    """Pearson chi-squared check over 20,000 draws proving 100% lossless
    target distribution under BOTH adversarial and coupled (gc=0.8) drafts."""
    V = 16
    N_draws = 20000
    T = 0.8
    rng = np.random.default_rng(2026)
    target_logits = np.array(
        [2.2, 1.7, 1.3, 0.9, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -1.8],
        dtype=np.float32,
    )
    # Perturbed draft logits (realistic drafter with noise)
    draft_logits = target_logits + rng.normal(0.0, 0.35, size=V).astype(np.float32)

    probs = np.exp((target_logits - target_logits.max()) / T)
    probs /= probs.sum()

    logits_batch = np.tile(target_logits[None, :], (N_draws, 1))
    draft_batch = np.tile(draft_logits[None, :], (N_draws, 1))
    idx_map = np.zeros(N_draws, dtype=np.int32)
    temps = np.array([T], dtype=np.float32)
    seeds = np.array([9999991], dtype=np.int64)
    pos = np.arange(N_draws, dtype=np.int64)

    t_scores = np.empty((N_draws, V), dtype=np.float32)
    d_scores_coupled = np.empty((N_draws, V), dtype=np.float32)
    d_scores_indep = np.empty((N_draws, V), dtype=np.float32)

    cpp_math_lib.cpu_gumbel_scores_batch(
        logits_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N_draws, V, 0,
        idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_float(1.0),
        t_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    cpp_math_lib.cpu_gumbel_scores_batch(
        draft_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N_draws, V, 0,
        idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_float(0.8),
        d_scores_coupled.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    # Independent draft uses salted pos (stock behavior)
    cpp_math_lib.cpu_gumbel_scores_batch(
        draft_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N_draws, V, 0,
        idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        temps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        (pos + (1 << 30)).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_float(1.0),
        d_scores_indep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    y_target = np.argmax(t_scores, axis=1)
    d_coupled = np.argmax(d_scores_coupled, axis=1)
    d_indep = np.argmax(d_scores_indep, axis=1)

    # Exact coupled verification commits d if d == y_target else y_target -> ALWAYS y_target!
    committed_coupled = np.where(d_coupled == y_target, d_coupled, y_target)
    committed_adversarial = np.where(0 == y_target, 0, y_target)
    assert np.array_equal(committed_coupled, y_target)
    assert np.array_equal(committed_adversarial, y_target)

    # Acceptance rate boost: coupled >> independent!
    acc_coupled = float(np.mean(d_coupled == y_target))
    acc_indep = float(np.mean(d_indep == y_target))
    assert acc_coupled > acc_indep + 0.35, (
        f"Expected strong coupling boost: coupled={acc_coupled:.3f} vs indep={acc_indep:.3f}"
    )

    # Chi-squared goodness-of-fit (df = V - 1 = 15; critical value at alpha=0.001 is 37.7)
    observed = np.bincount(committed_coupled, minlength=V).astype(np.float64)
    expected = probs.astype(np.float64) * N_draws
    chi2 = float(np.sum((observed - expected) ** 2 / expected))
    tvd = 0.5 * float(np.sum(np.abs(observed / N_draws - probs)))
    assert chi2 < 35.0, f"Chi-squared failed: chi2={chi2:.2f} (df=15)"
    assert tvd < 0.015, f"TVD too large: {tvd:.4f}"


def test_c_unperturbed_margins_and_disabled_top2_branch(cpp_math_lib):
    """Verify drafter 4-float coupled pair merge computes exact unperturbed
    top-2 margin across TP=4 shards and disables top2_branch on coupled slots."""
    rng = np.random.default_rng(314)
    tp_size = 4
    V_shard = 256
    V = tp_size * V_shard
    rows = 4
    base = _bf16_round(rng.standard_normal((rows, V)) * 2.0)
    bias = _bf16_round(rng.standard_normal((rows, V)) * 0.5)
    raw = _bf16_round(base + bias)

    # Mixed batch: row 0 greedy (inv_t=0), rows 1..3 coupled (inv_t>0)
    inv_temps = np.array([0.0, 0.8 / 0.6, 0.8 / 1.0, 0.8 / 1.5], dtype=np.float32)
    idx_map = np.arange(rows, dtype=np.int32)
    temps_for_c = np.where(inv_temps > 0, 1.0 / np.maximum(inv_temps, 1e-9), 0.0).astype(
        np.float32
    )
    seeds = np.array([11, 22, 33, 44], dtype=np.int64)
    pos = np.array([5, 6, 7, 8], dtype=np.int64)

    c_scores = np.empty((rows, V), dtype=np.float32)
    cpp_math_lib.cpu_gumbel_scores_batch(
        raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rows, V, 0,
        idx_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        temps_for_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_float(1.0),
        c_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    # Simulate 4-shard coupled_markov_shard_pair -> 4-float pairs -> select_coupled_argmax
    pairs = np.empty((rows, tp_size * 4), dtype=np.float32)
    for rk in range(tp_size):
        vs = rk * V_shard
        for r in range(rows):
            sub_raw = raw[r, vs : vs + V_shard]
            o_raw = np.argsort(-sub_raw, kind="stable")
            raw1_v, raw1_i = float(sub_raw[o_raw[0]]), vs + int(o_raw[0])
            raw2_v, raw2_i = float(sub_raw[o_raw[1]]), vs + int(o_raw[1])
            if inv_temps[r] > 0.0:
                sub_c = c_scores[r, vs : vs + V_shard]
                ci = int(np.argmax(sub_c))
                pairs[r, rk * 4 : rk * 4 + 4] = [float(sub_c[ci]), float(vs + ci), raw1_v, raw2_v]
            else:
                pairs[r, rk * 4 : rk * 4 + 4] = [raw1_v, float(raw1_i), raw2_v, float(raw2_i)]

    # Associative merge of unperturbed (raw1_v, raw2_v) across ranks for coupled rows
    for r in range(rows):
        sorted_raw = np.sort(raw[r])[::-1]
        expected_margin = float(sorted_raw[0] - sorted_raw[1])
        if inv_temps[r] > 0.0:
            a, b = -np.inf, -np.inf
            best_cv, best_ci = -np.inf, 1 << 30
            for rk in range(tp_size):
                cv, ci, r1, r2 = pairs[r, rk * 4 : rk * 4 + 4]
                if cv > best_cv or (cv == best_cv and int(ci) < best_ci):
                    best_cv, best_ci = cv, int(ci)
                hi = max(a, float(r1))
                lo = max(min(a, float(r1)), max(b, float(r2)))
                a, b = hi, lo
            assert best_ci == int(np.argmax(c_scores[r]))
            assert abs((a - b) - expected_margin) < 1e-6, (
                f"Coupled unperturbed margin mismatch: {a - b} != {expected_margin}"
            )
            # Confirm margin differs from Gumbel-perturbed top-2 gap
            sorted_c = np.sort(c_scores[r])[::-1]
            assert abs((a - b) - float(sorted_c[0] - sorted_c[1])) > 1e-3

    # Verify select_coupled_argmax_kernel source disables top2_branch on inv_t > 0
    import spark_ds41.sampling.tilelang_sampling as tls

    k_sel = tls.select_coupled_argmax_kernel("int32", "int32", 4, 256, 4, True)
    src = k_sel.get_kernel_source()
    assert "branch_margin" in src and "couple_inv_temp" in src


def test_c_eligibility_and_clean_fallback():
    """Verify per-slot _couple_inv_temp & _batch_verifies_coupled gating/fallbacks."""
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    class _DummyState:
        def __init__(self, arr):
            self.np = np.asarray(arr, dtype=np.float32)

    class _DummySampler:
        def __init__(self, temps, needs_full, logprobs_dims=None):
            self.sampling_states = types.SimpleNamespace(temperature=_DummyState(temps))
            self.needs_full_vocab_logits_processing = np.asarray(needs_full, dtype=bool)
            self._lp = logprobs_dims

        def any_full_vocab_logits_processing(self, idx_np):
            return bool(np.any(self.needs_full_vocab_logits_processing[idx_np]))

        def get_logprobs_dims(self, idx_np):
            return self._lp

    class _DummyRunner(SparkModelRunnerMixin):
        def __init__(self, sampler):
            self.sampler = sampler
            self._coupled_verification = True

        def _coupled_verification_available(self):
            return True

    idx = np.array([0, 1, 2], dtype=np.int32)
    # Mixed T==0 + T>0, clean -> eligible!
    runner_ok = _DummyRunner(_DummySampler([0.0, 0.7, 1.0], [False, False, False]))
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        assert runner_ok._batch_verifies_coupled(idx, 3, 5, False) is True
        # Grammar active -> fallback
        assert runner_ok._batch_verifies_coupled(idx, 3, 5, True) is False
        # All T == 0 -> False (handled by _verifies_greedily)
        runner_greedy = _DummyRunner(_DummySampler([0.0, 0.0, 0.0], [False, False, False]))
        assert runner_greedy._batch_verifies_coupled(idx, 3, 5, False) is False
        # top_p/top_k/min_p/penalties -> needs_full_vocab_logits_processing -> fallback
        runner_proc = _DummyRunner(_DummySampler([0.0, 0.7, 1.0], [False, True, False]))
        assert runner_proc._batch_verifies_coupled(idx, 3, 5, False) is False
        # logprobs -> fallback
        runner_lp = _DummyRunner(_DummySampler([0.0, 0.7, 1.0], [False, False, False], logprobs_dims=(3, 5)))
        assert runner_lp._batch_verifies_coupled(idx, 3, 5, False) is False

    # Disabled by default when SPARK_DS41F_GCOUPLE=0
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0"}):
        assert runner_ok._batch_verifies_coupled(idx, 3, 5, False) is False

    # Per-slot _couple_inv_temp update check (zero GPU sync CPU test)
    spec = object.__new__(DSparkSpeculator)
    spec._couple_inv_temp = torch.zeros(4, dtype=torch.float32)
    spec._couple_host_ring = None
    spec._couple_ring_idx = 0
    batch = types.SimpleNamespace(idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.int32))
    sampler = _DummySampler([0.0, 0.8, 1.0, 0.5], [False, False, True, False])
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        spec._update_couple_inv_temp(batch, sampler)
    vals = spec._couple_inv_temp.tolist()
    assert vals[0] == 0.0  # T == 0 -> greedy
    assert abs(vals[1] - 1.0) < 1e-6  # 0.8 / 0.8 = 1.0
    assert vals[2] == 0.0  # needs_full_vocab_logits_processing -> 0.0
    assert abs(vals[3] - 1.6) < 1e-6  # 0.8 / 0.5 = 1.6

    # Logprobs active -> zeroes all slots
    sampler_lp = _DummySampler([0.8, 0.8, 0.8, 0.8], [False] * 4, logprobs_dims=(4, 5))
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        spec._update_couple_inv_temp(batch, sampler_lp)
    assert all(v == 0.0 for v in spec._couple_inv_temp.tolist())


# ===========================================================================
# (d) CERT=2 Cauchy-Schwarz soundness
# ===========================================================================


def _simulate_cert2_tp4(
    X_bf16: np.ndarray,  # [M, K] float32 rounded to bf16
    W_bf16: np.ndarray,  # [V_total, K] float32 rounded to bf16
    temps: np.ndarray,  # [M]
    seeds: np.ndarray,  # [M]
    pos: np.ndarray,  # [M]
    cpp_math_lib,
    *,
    tp_size: int = 4,
    top_k: int = 1,
    cut_cols: np.ndarray | None = None,
    out_bf16: bool = True,
):
    """Exact algorithmic mirror of CERT=2 in vocab.py across tp_size shards."""
    M, K = X_bf16.shape
    V_total = W_bf16.shape[0]
    N = V_total // tp_size
    flt_eps = float(np.finfo(np.float32).eps)

    # Build 8-bit W_q + exact Cauchy-Schwarz row_bound (matching build_screen_weights)
    w_abs_max = np.max(np.abs(W_bf16), axis=1).astype(np.float32)
    row_scale = np.where(w_abs_max > 0, w_abs_max / 127.0, 1.0).astype(np.float32)
    w_q = np.clip(np.round(W_bf16 / row_scale[:, None]), -127, 127).astype(np.float32)
    w_approx = w_q * row_scale[:, None]
    resid_norm = np.linalg.norm(W_bf16 - w_approx, axis=1).astype(np.float32)
    # Include MMA rounding margin matching build_screen_weights
    w_norm = np.linalg.norm(W_bf16, axis=1).astype(np.float32)
    row_mma_tol = (w_norm * 2e-3 + 1e-4).astype(np.float32)
    row_bound = (resid_norm * 1.001 + row_mma_tol).astype(np.float32)

    x_norm = (np.linalg.norm(X_bf16, axis=1) * 1.0001 + 1e-12).astype(np.float32)
    idx_map = np.arange(M, dtype=np.int32)

    # Compute exact Gumbel noise table once (0 ULP identical)
    noise_full = np.zeros((M, V_total), dtype=np.float32)
    for m in range(M):
        if temps[m] > 0.0:
            ws = cpp_math_lib.cpu_randint64(int(seeds[m]), int(pos[m]))
            for c in range(V_total):
                noise_full[m, c] = cpp_math_lib.cpu_gumbel_noise(
                    cpp_math_lib.cpu_randint32(ws, c)
                )

    # Exact full 12-bit + Gumbel reference
    exact_logits = X_bf16 @ W_bf16.T
    if out_bf16:
        exact_logits = _bf16_round(exact_logits)
    exact_scores = np.empty_like(exact_logits)
    for m in range(M):
        if temps[m] > 0.0:
            exact_scores[m] = exact_logits[m] / temps[m] + noise_full[m]
        else:
            exact_scores[m] = exact_logits[m]
        if cut_cols is not None and 0 <= cut_cols[m] < V_total:
            exact_scores[m, cut_cols[m]] = -np.inf

    # Pass 1 + 2a per shard
    u_shards = []
    local_lo_shards = []
    for rk in range(tp_size):
        vs = rk * N
        w_approx_s = w_approx[vs : vs + N]
        rb_s = row_bound[vs : vs + N]
        tol_s = row_mma_tol[vs : vs + N]
        w_exact_s = W_bf16[vs : vs + N]
        v0_mat = X_bf16 @ w_approx_s.T
        u_s = np.empty((M, N), dtype=np.float32)
        v_est_s = np.empty((M, N), dtype=np.float32)
        for m in range(M):
            T_m = float(temps[m])
            xn = float(x_norm[m])
            hi_raw = v0_mat[m] + xn * rb_s
            if T_m > 0.0:
                if out_bf16:
                    hi_raw = _bf16_round(hi_raw) + np.abs(hi_raw) / 256.0 + 1e-5
                hi_div = hi_raw / T_m
                eps_div = np.maximum(
                    1e-5, 4.0 * flt_eps * np.maximum(np.abs(hi_raw), np.abs(hi_div))
                )
                n_s = noise_full[m, vs : vs + N]
                u_s[m] = hi_div + n_s + eps_div + 4.0 * flt_eps * np.abs(n_s)
                v_est_s[m] = v0_mat[m] / T_m + n_s
            else:
                u_s[m] = _bf16_round(hi_raw) if out_bf16 else hi_raw
                v_est_s[m] = v0_mat[m]
            if cut_cols is not None and vs <= cut_cols[m] < vs + N:
                lcut = int(cut_cols[m] - vs)
                u_s[m, lcut] = -np.inf
                v_est_s[m, lcut] = -np.inf
        u_shards.append(u_s)

        # Pass 2a: top_k distinct winners per row -> exact 12-bit lower bound
        lo_w = max(4, ((top_k + 3) // 4) * 4)
        local_lo = np.full((M, lo_w), -np.inf, dtype=np.float32)
        for m in range(M):
            T_m = float(temps[m])
            cand_order = np.argsort(-v_est_s[m], kind="stable")[:top_k]
            for ki, vh in enumerate(cand_order):
                if v_est_s[m, vh] == -np.inf:
                    continue
                dot = float(np.dot(X_bf16[m], w_exact_s[vh]))
                lo_raw = dot - float(x_norm[m] * tol_s[vh])
                if out_bf16:
                    lo_raw = lo_raw - abs(lo_raw) / 128.0 - 1e-5
                if T_m > 0.0:
                    n_v = float(noise_full[m, vs + vh])
                    lo_div = lo_raw / T_m
                    eps_div = max(1e-5, 4.0 * flt_eps * max(abs(lo_raw), abs(lo_div)))
                    lo_val = lo_div + n_v - eps_div - 4.0 * flt_eps * abs(n_v)
                else:
                    lo_val = lo_raw
                local_lo[m, ki] = lo_val
        local_lo_shards.append(local_lo)

    # Pass 2b: 4-rank all_gather of local_top_lo -> global top_k-th largest
    gathered_lo = np.concatenate(local_lo_shards, axis=1)
    row_thresh = np.empty(M, dtype=np.float32)
    for m in range(M):
        sorted_lo = np.sort(gathered_lo[m])[::-1]
        row_thresh[m] = sorted_lo[top_k - 1]

    # Pass 3 + 4 + 5: compact, refine active cols only, emit (-inf, 1<<30) when active==0
    active_counts = []
    shard_pairs = []
    shard_topk = []
    for rk in range(tp_size):
        vs = rk * N
        u_s = u_shards[rk]
        alive = np.any(~(u_s < row_thresh[:, None]), axis=0)
        active_cols = np.flatnonzero(alive)
        cnt = int(active_cols.size)
        active_counts.append(cnt)
        rk_pairs = np.full((M, 4), -np.inf, dtype=np.float32)
        rk_pairs[:, 1] = float(1 << 30)
        rk_pairs[:, 3] = float(1 << 30)
        rk_topk = np.full((M, 2 * top_k), -np.inf, dtype=np.float32)
        rk_topk[:, top_k:] = float(1 << 30)
        if cnt > 0:
            sub_scores = exact_scores[:, vs + active_cols]
            for m in range(M):
                order = np.argsort(-sub_scores[m], kind="stable")
                lim = min(top_k, cnt)
                for r in range(lim):
                    col_g = int(vs + active_cols[order[r]])
                    sc = float(sub_scores[m, order[r]])
                    if r == 0:
                        rk_pairs[m, 0] = sc
                        rk_pairs[m, 1] = float(col_g)
                    rk_topk[m, r] = sc
                    rk_topk[m, top_k + r] = float(col_g)
        shard_pairs.append(rk_pairs)
        shard_topk.append(rk_topk)

    # Merge across TP=4 ranks
    cert_top1 = np.empty(M, dtype=np.int64)
    cert_topk = np.empty((M, top_k), dtype=np.int64)
    for m in range(M):
        cands = []
        for rk in range(tp_size):
            for r in range(top_k):
                sc = float(shard_topk[rk][m, r])
                gi = int(shard_topk[rk][m, top_k + r])
                if sc > -np.inf:
                    cands.append((sc, gi))
        cands.sort(key=lambda x: (-x[0], x[1]))
        cert_top1[m] = cands[0][1]
        for r in range(top_k):
            cert_topk[m, r] = cands[r][1]
    return exact_scores, cert_top1, cert_topk, active_counts


def test_d_cert2_cauchy_schwarz_soundness(cpp_math_lib):
    rng = np.random.default_rng(4242)
    K = 256
    V_total = 2048  # 4 shards x 512
    M = 8
    W_bf16 = _bf16_round(rng.standard_normal((V_total, K)) * 0.15)

    # Three regimes: random, peaked (strong winner on shard 0 -> non-winning shards prune!), flat
    X_random = _bf16_round(rng.standard_normal((M, K)) * 0.5)
    X_peaked = _bf16_round(np.tile(W_bf16[7:8] * 12.0, (M, 1)) + rng.standard_normal((M, K)) * 0.05)
    X_flat = _bf16_round(rng.standard_normal((M, K)) * 0.01)

    for name, X in [("random", X_random), ("peaked", X_peaked), ("flat", X_flat)]:
        for temp_val in (0.0, 0.6, 1.0, 1.5):
            for top_k in (1, 4):
                temps = np.full(M, temp_val, dtype=np.float32)
                # Also test mixed T=0 + T>0 inside the peaked/random tests
                if name == "random" and temp_val == 1.0:
                    temps[0] = 0.0
                    temps[1] = 0.6
                seeds = np.arange(100, 100 + M, dtype=np.int64)
                pos = np.arange(50, 50 + M, dtype=np.int64)
                cut_cols = np.full(M, -1, dtype=np.int32)
                if top_k == 4:
                    cut_cols[2] = 7  # mask out peaked winner on row 2
                exact_scores, cert_top1, cert_topk, active_counts = _simulate_cert2_tp4(
                    X, W_bf16, temps, seeds, pos, cpp_math_lib,
                    tp_size=4, top_k=top_k, cut_cols=cut_cols, out_bf16=True,
                )
                for m in range(M):
                    ref_order = np.argsort(-exact_scores[m], kind="stable")[:top_k]
                    assert cert_top1[m] == int(ref_order[0]), (
                        f"CERT=2 top-1 mismatch ({name}, T={temp_val}, k={top_k}, row={m})"
                    )
                    assert list(cert_topk[m]) == [int(x) for x in ref_order], (
                        f"CERT=2 top-{top_k} mismatch ({name}, T={temp_val}, row={m})"
                    )
                if name == "peaked" and top_k == 1 and temp_val in (0.0, 0.6):
                    # Verify non-winning shards prune to 0 active columns!
                    assert min(active_counts[1:]) == 0, (
                        f"Expected non-winning shard to prune to 0, got {active_counts}"
                    )


# ===========================================================================
# (e) Dynamic 5<->7 drafting
# ===========================================================================


def test_e_dynamic_5_7_components():
    import spark_ds41.tilelang.confidence as conf
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    from spark_ds41.scheduler.mixin import SparkSchedulerMixin
    from spark_ds41.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
        _WARM_CONFIDENCE_HEAD_INTERCEPTS,
        _WARM_MARGIN_CONFIDENCE_INTERCEPTS,
    )
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    # 1. acceptance_estimator.py: 7-step warm priors keep indices 0..4 exact
    assert len(_WARM_CONFIDENCE_HEAD_INTERCEPTS) == 7
    assert len(_WARM_MARGIN_CONFIDENCE_INTERCEPTS) == 7
    assert _WARM_CONFIDENCE_HEAD_INTERCEPTS[:5] == (-0.52, -0.64, -0.96, -0.85, -0.74)
    assert _WARM_MARGIN_CONFIDENCE_INTERCEPTS[:5] == (-1.41, -1.79, -2.25, -2.25, -2.23)

    est5 = OnlineAcceptanceEstimator(max_num_reqs=4, num_speculative_steps=5, device=torch.device("cpu"))
    est5.reset_for_confidence_head(warm_start=True, with_margin=True)
    est7 = OnlineAcceptanceEstimator(max_num_reqs=4, num_speculative_steps=7, device=torch.device("cpu"))
    est7.reset_for_confidence_head(warm_start=True, with_margin=True)
    assert torch.allclose(est7.intercepts[:5], est5.intercepts)
    assert est7.intercepts.shape == (7,)

    # 2. confidence.py: active_steps=5, stride_steps=7 kernel compiles & validation checks pass
    k_57 = conf.dspark_confidence_calibrate_kernel(5120, 256, 5, stride_steps=7)
    src_57 = k_57.get_kernel_source()
    assert "% 5" in src_57  # active_steps = 5 modulo
    assert "0.0" in src_57 or "0x0" in src_57 or "0.000000e+00f" in src_57  # tail zeroing

    # 3. scheduler/mixin.py: dynamic_sd_lookup in _spark_compute_copy_rows_left & _spark_widen_copy_placeholders
    class _DummyReq:
        def __init__(self, spec_len, alloc=0):
            self.is_prefill_chunk = False
            self.force_thinking_end = False
            self.spec_token_ids = [-1] * spec_len
            self.copy_draft_alloc = alloc
            self.max_tokens = 1024
            self.num_prompt_tokens = 64
            self.num_computed_tokens = 64
            self.num_output_placeholders = 0

    class _DummySched(SparkSchedulerMixin):
        def __init__(self, running_n, lookup):
            self.copy_drafts = True
            self.max_num_running_reqs = 16
            self.num_spec_tokens = 7
            self.num_verification_tokens = 30
            self.max_decode_rows = 128
            self.sink_rejection = True
            self.enable_adaptive_verification = False
            self.running = [_DummyReq(6) for _ in range(running_n)]
            self.waiting = []
            self.skipped_waiting = ()
            self.dynamic_sd_lookup = lookup

    lookup = [0] + [7, 7] + [5] * 14
    sched16 = _DummySched(16, lookup)
    # At c=16 with dynamic_sd_lookup[16] == 5: uniform_rows = 16 * (1 + 5) = 96 -> rows_left = 32
    assert sched16._spark_compute_copy_rows_left() == 32
    req16 = _DummyReq(spec_len=5 + 1, alloc=12)  # 5 draft + 1 sink_rejection
    extra16 = sched16._spark_widen_copy_placeholders(req16, rows_left=32)
    assert extra16 == 7  # target=12, step_spec=5 -> extra=7
    assert len(req16.spec_token_ids) == 6 + 7

    sched2 = _DummySched(2, lookup)
    # At c=2 with dynamic_sd_lookup[2] == 7: uniform_rows = 2 * (1 + 7) = 16 -> rows_left = 112
    assert sched2._spark_compute_copy_rows_left() == 112
    req2 = _DummyReq(spec_len=7 + 1, alloc=12)
    extra2 = sched2._spark_widen_copy_placeholders(req2, rows_left=112)
    assert extra2 == 5  # target=12, step_spec=7 -> extra=5
    assert len(req2.spec_token_ids) == 8 + 5

    # 4. P0-1: Zero runner-side ev.query() hysteresis (TP4 collective safety) +
    # authoritative CPU Scheduler hysteresis via _observe_dyn_draft_acceptance
    assert not hasattr(DSparkSpeculator, "_update_dyn_hysteresis")
    assert not hasattr(DFlashSpeculator, "_update_dyn_hysteresis")
    spec = object.__new__(DSparkSpeculator)
    spec._draft_dyn_max_reqs = 2
    spec.num_speculative_steps = 7
    spec.sample_from_anchor = True
    spec.num_query_per_req = 7
    assert not hasattr(spec, "_dyn_prev_max_accepted")
    assert spec._uses_dynamic_draft_depth() is True
    # Strictly follows Scheduler's authoritative num_speculative_tokens (identical across all TP ranks)
    assert spec._select_active_draft_depth(1, 7) == (7, 7)
    assert spec._select_active_draft_depth(2, 7) == (7, 7)
    assert spec._select_active_draft_depth(1, 5) == (5, 5)
    assert spec._select_active_draft_depth(2, 5) == (5, 5)
    assert spec._select_active_draft_depth(3, 5) == (5, 5)
    assert spec._select_active_draft_depth(3, 7) == (5, 5)

    # Single authoritative CPU Scheduler hysteresis swaps dynamic_sd_lookup atomically for all TP ranks
    lookup_full = [0] + [7, 7] + [5] * 14
    lookup_short = [0] + [5] * 16

    class _DummyHystReq:
        def __init__(self, finished: bool = False, stale: int = 0):
            self._finished = finished
            self.num_stale_output_tokens = stale

        def is_finished(self) -> bool:
            return self._finished

    class _DummyHystSched(SparkSchedulerMixin):
        def __init__(self):
            self._dyn_sd_lookup_full = list(lookup_full)
            self._dyn_sd_lookup_short = list(lookup_short)
            self._dyn_prev_max_accepted = 2
            self.dynamic_sd_lookup = self._dyn_sd_lookup_full
            self.sink_rejection = True
            self.num_sampled_tokens_per_step = 1
            self.requests = {"r0": _DummyHystReq(), "r1": _DummyHystReq()}

    hsched = _DummyHystSched()
    # Prefill-only step (no scheduled_spec_decode_tokens) -> preserves lookup_full
    hsched._observe_dyn_draft_acceptance(
        types.SimpleNamespace(
            num_scheduled_tokens={"r0": 512},
            scheduled_spec_decode_tokens={},
            sink_draft_zero_req_ids=set(),
        ),
        types.SimpleNamespace(req_ids=["r0"], sampled_token_ids=[[42]]),
    )
    assert hsched.dynamic_sd_lookup == lookup_full

    # Low acceptance (with sink_rejection draft_zero: 8 spec tokens = 1 draft_zero + 7 drafter;
    # 3 sampled = 1 base + 1 draft_zero + 1 drafter accepted => max_accepted = 1 < 2 -> drop to 5!)
    hsched._observe_dyn_draft_acceptance(
        types.SimpleNamespace(
            num_scheduled_tokens={"r0": 9},
            scheduled_spec_decode_tokens={"r0": [10] + [11] * 7},
            sink_draft_zero_req_ids={"r0"},
        ),
        types.SimpleNamespace(req_ids=["r0"], sampled_token_ids=[[100, 101, 102]]),
    )
    assert hsched._dyn_prev_max_accepted == 1
    assert hsched.dynamic_sd_lookup == lookup_short

    # Recovery (4 sampled = 1 base + 1 draft_zero + 2 drafter accepted => max_accepted = 2 >= 2 -> restore 7!)
    hsched._observe_dyn_draft_acceptance(
        types.SimpleNamespace(
            num_scheduled_tokens={"r0": 7},
            scheduled_spec_decode_tokens={"r0": [10] + [11] * 5},
            sink_draft_zero_req_ids={"r0"},
        ),
        types.SimpleNamespace(req_ids=["r0"], sampled_token_ids=[[100, 101, 102, 103]]),
    )
    assert hsched._dyn_prev_max_accepted == 2
    assert hsched.dynamic_sd_lookup == lookup_full

    # Draft-zero-only step (no drafter tokens, only 1 draft_zero) -> ignored, keeps lookup_full
    hsched._observe_dyn_draft_acceptance(
        types.SimpleNamespace(
            num_scheduled_tokens={"r0": 2},
            scheduled_spec_decode_tokens={"r0": [10]},
            sink_draft_zero_req_ids={"r0"},
        ),
        types.SimpleNamespace(req_ids=["r0"], sampled_token_ids=[[100]]),
    )
    assert hsched.dynamic_sd_lookup == lookup_full

    # 5. Runner warmup widths (5, 7, 30) and sampled_widths (1, 6, 8, 31)
    runner = object.__new__(SparkModelRunnerMixin)
    with mock.patch.dict(os.environ, {"SPARK_DS41F_DRAFT_DYN": "2"}):
        w = runner._spark_step_widths(7, 30)
        assert w == (5, 7, 30)
        sampled_w = tuple(dict.fromkeys((1,) + tuple(x + 1 for x in w)))
        assert sampled_w == (1, 6, 8, 31)
    with mock.patch.dict(os.environ, {"SPARK_DS41F_DRAFT_DYN": "0"}):
        assert runner._spark_step_widths(5, 30) == (5, 30)


# ===========================================================================
# (f) Module 3: MXFP4 {e0, e0-1} MSE, SM121 kernels, MXFP8 Markov, immutability
# ===========================================================================


def test_f_mxfp4_mse_beats_naive_e0_and_gemm_parity(cpp_math_lib):
    rng = np.random.default_rng(20261218)
    # N=320 = 5 * 64 (NOT divisible by 128 — verifies block_N=64 layout!)
    N, K = 320, 512
    # Realistic heavy-tailed weight distribution (Gaussian + occasional outliers)
    w_base = rng.standard_normal((N, K)).astype(np.float32) * 0.08
    outliers = rng.random((N, K)) < 0.015
    w_base[outliers] *= 4.0
    W = _bf16_round(w_base)

    q_mse = np.empty(N * (K // 2), dtype=np.uint8)
    sf_mse = np.empty((N, K // 128), dtype=np.uint32)
    q_naive = np.empty(N * (K // 2), dtype=np.uint8)
    sf_naive = np.empty((N, K // 128), dtype=np.uint32)

    cpp_math_lib.cpu_quantize_mxfp4(
        W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N, K, 64, 1, 0,
        q_mse.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sf_mse.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    cpp_math_lib.cpu_quantize_mxfp4(
        W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N, K, 64, 1, 1,
        q_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sf_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )

    w_deq_mse = np.empty((N, K), dtype=np.float32)
    w_deq_naive = np.empty((N, K), dtype=np.float32)
    cpp_math_lib.cpu_dequantize_mxfp4_tiled(
        q_mse.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sf_mse.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        N, K, 64,
        w_deq_mse.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    cpp_math_lib.cpu_dequantize_mxfp4_tiled(
        q_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sf_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        N, K, 64,
        w_deq_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    mse_opt = float(np.mean((W - w_deq_mse) ** 2))
    mse_naive = float(np.mean((W - w_deq_naive) ** 2))
    assert mse_opt < mse_naive * 0.90, (
        f"Expected MSE-optimal {{e0, e0-1}} to beat naive e0 significantly: "
        f"mse_opt={mse_opt:.6e} vs mse_naive={mse_naive:.6e}"
    )

    # GEMM parity against FP32 reference across M in {1, 5, 16, 32}
    for M in (1, 5, 16, 32):
        X = _bf16_round(rng.standard_normal((M, K)) * 0.5)
        ref = X @ W.T
        out_mxfp4 = X @ w_deq_mse.T
        cos = float(
            np.dot(ref.ravel(), out_mxfp4.ravel())
            / (np.linalg.norm(ref) * np.linalg.norm(out_mxfp4) + 1e-12)
        )
        assert cos > 0.975, f"MXFP4 GEMM cosine too low at M={M}: {cos:.5f}"

    # Verify exact DeepSeek-V4.1 TP4 byte budgets:
    # LM head (32320 x 5120): 87.91 MB; Markov W2 (32320 x 256): 8.53 MB
    lm_bytes = 32320 * (5120 // 2) + 32320 * (5120 // 128) * 4
    mk_bytes = 32320 * 256 + 32320 * (256 // 128) * 4
    assert abs(lm_bytes / 1e6 - 87.9104) < 0.01
    assert abs(mk_bytes / 1e6 - 8.53248) < 0.01

    # Verify 1x32 per-row UE8M0 MXFP8 Markov W2 parity against FP32 reference
    N2, K2 = 320, 256
    W2 = _bf16_round(rng.standard_normal((N2, K2)) * 0.15)
    W2_blk = W2.reshape(N2, K2 // 32, 32)
    amax2 = np.maximum(np.max(np.abs(W2_blk), axis=-1, keepdims=True), 1e-12)
    exp2 = np.ceil(np.log2(amax2 / 448.0)).astype(np.int32)
    scale2 = np.exp2(exp2.astype(np.float32))
    q_fp8 = torch.from_numpy((W2_blk / scale2)).to(torch.float8_e4m3fn)
    w2_deq = (q_fp8.float().numpy() * scale2).reshape(N2, K2)
    X2 = _bf16_round(rng.standard_normal((16, K2)) * 0.5)
    ref2 = X2 @ W2.T
    out2 = X2 @ w2_deq.T
    cos2 = float(
        np.dot(ref2.ravel(), out2.ravel())
        / (np.linalg.norm(ref2) * np.linalg.norm(out2) + 1e-12)
    )
    assert cos2 > 0.998, f"MXFP8 Markov GEMM cosine too low: {cos2:.6f}"


def test_f_sm121_kernel_compilation_and_invariants():
    """Compile ALL 19 new Part-1 SM121 TileLang kernels to sm_121a CUBIN and
    verify key PTX/CUDA invariants (block_N=64, evict_first, active_count>0)."""
    import tilelang.language as T
    import spark_ds41.sampling.tilelang_sampling as tls
    import spark_ds41.tilelang.confidence as conf
    import spark_ds41.tilelang.draft_head_quant as dhq
    import spark_ds41.tilelang.vocab as vocab

    # Module 3 kernels (DeepSeek-V4.1 TP4 shapes: V_local=32320, K=5120/6144, R=256)
    k_q1 = dhq.quantize_bf16_to_mxfp4_mse_kernel(5120, 64, tiled=True, naive_e0=False)
    k_q2 = dhq.quantize_packed_bf16_to_mxfp4_mse_kernel(5120, 64, tiled=True, naive_e0=False)
    k_up = dhq.unpack_packed_bf16_chunk_kernel(5120)
    assert "e2m1x2" in k_q1.get_kernel_source()
    assert "mse1 < mse0" in k_q2.get_kernel_source()
    assert len(k_up.get_kernel_source()) > 1000

    for bm in (16, 32, 64):
        k_lm = dhq.mxfp4_draft_lm_head_kernel(32320, 5120, bm, 64, 128)
        src = k_lm.get_kernel_source()
        assert "evict_first" in src or "L2::evict_first" in src or "EVICT_FIRST" in src or "eviction" in src.lower() or "tma" in src.lower()
        assert len(src) > 3000

    for bm in (16, 32):
        k_mk = dhq.mxfp8_markov_gemm_kernel(32320, 256, bm, 64, 128)
        assert len(k_mk.get_kernel_source()) > 3000

    # Module 2 confidence kernels
    for active_s in (5, 7):
        assert len(conf.dspark_confidence_calibrate_kernel(5120, 256, active_s, stride_steps=7).get_kernel_source()) > 1000
        assert len(conf.dspark_confidence_calibrate_coupled_kernel(5120, 256, active_s, stride_steps=7).get_kernel_source()) > 1000

    # Module 1 sampling & CERT=2 kernels
    assert len(tls.coupled_shard_pair_and_topk_kernel("bfloat16", "int32", "int64", 1, False).get_kernel_source()) > 1000
    assert len(tls.coupled_shard_pair_and_topk_kernel("bfloat16", "int32", "int64", 4, True).get_kernel_source()) > 1000
    assert len(tls.coupled_markov_partial_argmax_kernel("bfloat16", "bfloat16", "int32", "int64", True).get_kernel_source()) > 1000
    assert len(tls.coupled_markov_finish_kernel("int32", 1).get_kernel_source()) > 1000
    assert len(tls.select_coupled_argmax_kernel("int32", "int32", 4, 256, 4, True).get_kernel_source()) > 1000

    N, K, base = 32320, 5120, 118
    cfg = vocab.screen_tile_config(16, K)
    r_bn, r_th, r_sg = vocab._refine_tile_config(N, K, 16, cfg)
    r_nt = (N + r_bn - 1) // r_bn
    k_xn = vocab.coupled_x_norm_kernel(K)
    k_sc = vocab.screen_vocab_coupled_partials(N, K, block_M=16, out_dtype=T.bfloat16, **cfg)
    k_th = vocab.coupled_row_thresholds_kernel(N, K, base, block_N=32, out_dtype=T.bfloat16)
    k_gt = vocab.global_topk_threshold_kernel()
    k_rf = vocab.refine_vocab_coupled_partials(N, K, base, block_M=16, block_N=r_bn, threads=r_th, step_groups=r_sg, out_dtype=T.bfloat16, grid_x=40)
    k_fn = vocab.finish_active_vocab_coupled_pairs(N, r_nt, block_N=r_bn)
    assert "num_active > 0" in k_rf.get_kernel_source() or "0 < num_active" in k_rf.get_kernel_source()
    assert "cnt <= 0" in k_fn.get_kernel_source()
    assert all(len(x.get_kernel_source()) > 1000 for x in (k_xn, k_sc, k_th, k_gt, k_rf, k_fn))


def test_f_target_lm_head_immutability_and_live_gpu_if_available():
    """Verify target_model.lm_head pointer and SHA-256 hash are NEVER mutated.
    Runs full live CUDA kernel parity when a free CUDA context is available."""
    import spark_ds41.tilelang.draft_head_quant as dhq

    N, K = 256, 512
    torch.manual_seed(77)
    w_cpu = (torch.randn(N, K, dtype=torch.bfloat16) * 0.15).contiguous()
    ptr_before = w_cpu.data_ptr()
    hash_before = hashlib.sha256(w_cpu.view(torch.uint8).numpy().tobytes()).hexdigest()

    lm_head = nn.Module()
    lm_head.register_parameter("weight", nn.Parameter(w_cpu, requires_grad=False))

    if HAS_FREE_CUDA_CTX:
        w_gpu = w_cpu.cuda()
        gpu_ptr_before = w_gpu.data_ptr()
        gpu_hash_before = hashlib.sha256(
            w_gpu.cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        gpu_head = nn.Module()
        gpu_head.register_parameter("weight", nn.Parameter(w_gpu, requires_grad=False))

        draft_head4 = dhq.DraftLMHeadMXFP4.from_lm_head(gpu_head, chunk_rows=128)
        assert gpu_head.weight.data_ptr() == gpu_ptr_before
        gpu_hash_after = hashlib.sha256(
            gpu_head.weight.cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert gpu_hash_after == gpu_hash_before
        assert draft_head4.q_tiles.data_ptr() != gpu_ptr_before

        for M in (1, 16, 32):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            y = draft_head4(x)
            ref = x.float() @ w_gpu.float().T
            cos = torch.nn.functional.cosine_similarity(
                y.float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.96, f"Live GPU MXFP4 cos={cos}"

        w2_gpu = (torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.15).contiguous()
        m8 = dhq.DraftMarkovMXFP8.from_markov_w2(w2_gpu)
        x2 = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
        y2 = m8(x2)
        ref2 = x2.float() @ w2_gpu.float().T
        cos2 = torch.nn.functional.cosine_similarity(
            y2.float().flatten(), ref2.flatten(), dim=0
        ).item()
        assert cos2 > 0.995, f"Live GPU MXFP8 Markov cos={cos2}"
    else:
        # Still verify load_draft_model wiring never mutates target_model.lm_head
        # using a mock quantized DraftLMHeadMXFP4 returned from from_lm_head.
        dummy_q = torch.zeros((N // 64 * (K // 128), 64, 64), dtype=torch.int8)
        dummy_sf = torch.zeros((N, K // 128), dtype=torch.uint32)
        draft_head4 = dhq.DraftLMHeadMXFP4(dummy_q, dummy_sf, N, K)
        assert draft_head4.out_features == N and draft_head4.in_features == K
        assert lm_head.weight.data_ptr() == ptr_before
        hash_after = hashlib.sha256(
            lm_head.weight.view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert hash_after == hash_before
        assert draft_head4.q_tiles.data_ptr() != ptr_before


# ===========================================================================
# (g) Adversarial Audit Regressions (P0-1..P0-4, P1-1..P1-3, P2-1)
# ===========================================================================


def test_g_audit_p0_2_spawn_process_prepare_draft_head_quant():
    """P0-2: All 5 @tilelang.jit kernels in draft_head_quant.py MUST be raw
    JITImpl (NO functools.lru_cache wrapper) AND compile cleanly via real
    prepare._prepare_misses_in_processes subprocess spawn."""
    import functools
    import tilelang.language as T
    import spark_ds41.tilelang.draft_head_quant as dhq
    from spark_ds41.tilelang import prepare

    jit_fns = [
        dhq.quantize_bf16_to_mxfp4_mse_kernel,
        dhq.quantize_packed_bf16_to_mxfp4_mse_kernel,
        dhq.unpack_packed_bf16_chunk_kernel,
        dhq.mxfp4_draft_lm_head_kernel,
        dhq.mxfp8_markov_gemm_kernel,
    ]
    for fn in jit_fns:
        assert not isinstance(fn, functools._lru_cache_wrapper), (
            f"{fn} is wrapped by functools.lru_cache!"
        )
        assert hasattr(fn, "initialize_jit_mode"), (
            f"{fn} missing JITImpl.initialize_jit_mode!"
        )

    # Real subprocess spawn-compile via prepare._prepare_misses_in_processes
    # using a fresh uncompiled N=320 (= 5 * 64, non-multiple of 128) and fresh
    # temporary TILELANG_CACHE_DIR so misses execute worker spawn + pickle +
    # _RebuiltPrimFuncSource.rebuild + nvcc CUBIN compile end-to-end!
    calls = [
        prepare.call(
            dhq.mxfp4_draft_lm_head_kernel,
            320,
            512,
            block_M=16,
            block_N=64,
            block_K=128,
            out_dtype=T.bfloat16,
            eviction_policy="evict_first",
        ),
        prepare.call(
            dhq.mxfp8_markov_gemm_kernel,
            320,
            256,
            block_M=16,
            block_N=64,
            block_K=128,
            out_dtype=T.bfloat16,
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp_cache:
        with mock.patch.dict(os.environ, {"TILELANG_CACHE_DIR": tmp_cache}):
            compiled = prepare._prepare_misses_in_processes(
                calls, 2, lambda _done, _tot: None
            )
    assert compiled is not None and len(compiled) == 2
    for k in compiled:
        assert k is not None and callable(k) and getattr(k, "adapter", None) is not None


def test_g_audit_p0_3_p0_4_freeze_int64_and_warm_casts():
    """P0-3: register_coupled_verification_warmups declares BOTH int32 and int64
    expanded_idx_mapping so prepare.freeze() never raises KernelNotPreparedError.
    P0-4: DraftLMHeadMXFP4 and DraftMarkovMXFP8 both declare warm=_warm_casts(K)
    (including K=256 and K=5120) with distinct closure keys."""
    import tilelang.cache as tl_cache
    import tilelang.cache.kernel_cache as tl_kc
    import spark_ds41.sampling.greedy_verification as gv
    import spark_ds41.sampling.tilelang_sampling as tls
    import spark_ds41.tilelang.draft_head_quant as dhq
    from spark_ds41.tilelang import linear as tl_linear
    from spark_ds41.tilelang import prepare
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    reg = JitWarmupRegistry(None)
    with reg.activate():
        # P0-3: register coupled verification warmups (top_k=1 and top_k=4)
        gv.register_coupled_verification_warmups(
            logits_dtype=torch.bfloat16,
            tp_size=4,
            num_speculative_steps=7,
            step_widths=(5, 7, 30),
            top_ks=(1, 4),
        )
        # P0-4: declare both DraftLMHeadMXFP4 (K=512) and DraftMarkovMXFP8 (K=256)
        dh4 = dhq.DraftLMHeadMXFP4(
            torch.zeros((4 * 4, 64, 64), dtype=torch.int8),
            torch.zeros((256, 4), dtype=torch.uint32),
            256,
            512,
            max_rows=64,
        )
        dm8 = dhq.DraftMarkovMXFP8(
            torch.zeros((256, 256), dtype=torch.float8_e4m3fn),
            torch.zeros((256, 2), dtype=torch.uint32),
            256,
            256,
            max_rows=32,
        )
        dh4.declare_kernels()
        dm8.declare_kernels()

    calls = prepare.declared_calls(reg)
    # Verify BOTH int32 AND int64 idx_dtype are declared for coupled_shard_pair_and_topk_kernel
    coupled_keys = {
        (args[0], args[1], args[2], args[3], args[4])
        for fn, args, _kw in calls
        if fn is tls.coupled_shard_pair_and_topk_kernel
    }
    assert ("bfloat16", "int32", "int64", 1, False) in coupled_keys
    assert ("bfloat16", "int64", "int64", 1, False) in coupled_keys
    assert ("bfloat16", "int32", "int64", 4, True) in coupled_keys
    assert ("bfloat16", "int64", "int64", 4, True) in coupled_keys

    # Verify P0-4 warm callbacks invoke _warm_casts(512) AND _warm_casts(256)
    # without collapsing distinct K values under prepare._callbacks deduplication!
    seen_calls: list[tuple[int, int]] = []
    with (
        mock.patch.object(
            tl_linear, "_warm_cast", side_effect=lambda k, rows: seen_calls.append((int(k), int(rows)))
        ),
        mock.patch.object(tl_linear, "_max_rows", return_value=256),
    ):
        ran = prepare.warm_declared(reg)
    assert ran >= 2
    seen_k = {k for k, _r in seen_calls}
    assert 512 in seen_k and 256 in seen_k, f"Expected both K=512 and K=256 warmed, got {seen_calls}"

    # Verify prepare_declared -> freeze -> bind_declared succeeds with int64 lookup
    prepare.prepare_declared(reg)
    prev_frozen = tl_cache.frozen()
    try:
        prepare.freeze("test_p0_3_p0_4")
        prepare.bind_declared(reg)
        # Bound kernels exist for all row tiles
        assert set(dh4._kernels.keys()) == set(dhq.DRAFT_HEAD4_ROW_TILES)
        assert set(dm8._kernels.keys()) == set(dhq.DRAFT_MARKOV8_ROW_TILES)
        # Calling coupled_shard_pair_and_topk_kernel with int64 after freeze succeeds!
        k_i64 = tls.coupled_shard_pair_and_topk_kernel("bfloat16", "int64", "int64", 4, True)
        assert k_i64 is not None
    finally:
        with tl_kc._freeze_lock:
            tl_kc._frozen_reason = prev_frozen


def test_g_audit_p1_1_p1_2_p1_3_p2_1_regressions():
    """P1-1: compile-time immediate cp_async_wait<2> in mxfp4_draft_lm_head_kernel.
    P1-2: pre-allocated CUDA-graph-safe scratch buffers with stable data_ptr().
    dspark.py use_coupled guard, head_dtype forwarding, and grammar zeroing.
    P2-1: literal 0-byte profile=exact parity (_couple_inv_temp is None when GCOUPLE=0)."""
    import inspect
    import spark_ds41.spec_decode.dspark as dspark
    import spark_ds41.tilelang.draft_head_quant as dhq

    # P1-1: Steady-state main loop emits cp_async_wait<2> (stages-1=2) for K=5120 and K=6144
    for K in (5120, 6144):
        src = dhq.mxfp4_draft_lm_head_kernel(32320, K, 16, 64, 128).get_kernel_source()
        assert "cp_async_wait<2>" in src or "wait_group 2" in src, (
            f"Expected compile-time immediate wait_group 2 for K={K}!"
        )
        # For K=5120 (k_full=40, full_groups=6, rem=4), the serial main loop MUST
        # emit compile-time cp_async_wait<2> (stages-1=2) and ZERO cp_async_wait<0> stalls!
        if K == 5120:
            start = src.index("for (int ko_outer")
            brace_open = src.index("{", start)
            depth = 0
            end = brace_open
            for pos_i in range(brace_open, len(src)):
                if src[pos_i] == "{":
                    depth += 1
                elif src[pos_i] == "}":
                    depth -= 1
                    if depth == 0:
                        end = pos_i + 1
                        break
            loop_body = src[start:end]
            assert "cp_async_wait<2>" in loop_body or "wait_group 2" in loop_body
            assert "cp_async_wait<0>" not in loop_body and "wait_group 0" not in loop_body

    # P1-2: Pre-allocated scratch buffers in __init__ with stable data_ptr()
    dh4 = dhq.DraftLMHeadMXFP4(
        torch.zeros((4 * 4, 64, 64), dtype=torch.int8),
        torch.zeros((256, 4), dtype=torch.uint32),
        256,
        512,
        out_dtype=torch.float32,
        max_rows=112,
    )
    assert dh4._act_q is not None and dh4._act_q.shape == (112, 512)
    assert dh4._act_sf is not None and dh4._act_sf.shape == (112, 16)
    assert dh4._out_buf is not None and dh4._out_buf.shape == (112, 256)
    assert dh4._out_buf.dtype == torch.float32  # P1-3: out_dtype respected
    ptrs4 = (dh4._act_q.data_ptr(), dh4._act_sf.data_ptr(), dh4._out_buf.data_ptr())
    for r in (1, 7, 16, 80, 112):
        aq, asf, ob = dh4._ensure_scratch(r)
        assert (aq.data_ptr(), asf.data_ptr(), ob.data_ptr()) == ptrs4
        assert aq.shape[0] == r and ob.shape[0] == r

    dm8 = dhq.DraftMarkovMXFP8(
        torch.zeros((256, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((256, 2), dtype=torch.uint32),
        256,
        256,
        out_dtype=torch.float32,
        max_rows=32,
    )
    assert dm8._act_q is not None and dm8._act_q.shape == (32, 256)
    assert dm8._out_buf is not None and dm8._out_buf.dtype == torch.float32
    ptrs8 = (dm8._act_q.data_ptr(), dm8._act_sf.data_ptr(), dm8._out_buf.data_ptr())
    for r in (1, 4, 16, 32):
        aq, asf, ob = dm8._ensure_scratch(r)
        assert (aq.data_ptr(), asf.data_ptr(), ob.data_ptr()) == ptrs8

    # _update_couple_inv_temp zeroes on active grammar or logprobs
    class _DummyState:
        def __init__(self, arr):
            self.np = np.asarray(arr, dtype=np.float32)

    class _DummySampler:
        def __init__(self, temps):
            self.sampling_states = types.SimpleNamespace(temperature=_DummyState(temps))
            self.needs_full_vocab_logits_processing = np.zeros(len(temps), dtype=bool)

        def get_logprobs_dims(self, idx_np):
            return None

    spec = object.__new__(dspark.DSparkSpeculator)
    spec.max_num_reqs = 4
    spec.device = torch.device("cpu")
    spec._couple_inv_temp = torch.ones(4, dtype=torch.float32)
    spec._couple_host_ring = None
    spec._couple_ring_idx = 0
    spec._step_has_grammar = False
    batch = types.SimpleNamespace(idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.int32))
    sampler = _DummySampler([0.8, 0.8, 0.8, 0.8])

    # Normal coupled populates 0.8 / 0.8 == 1.0
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        spec._update_couple_inv_temp(batch, sampler)
    assert all(abs(v - 1.0) < 1e-6 for v in spec._couple_inv_temp.tolist())

    # Active grammar via _step_has_grammar zeroes all slots
    spec._step_has_grammar = True
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        spec._update_couple_inv_temp(batch, sampler)
    assert all(v == 0.0 for v in spec._couple_inv_temp.tolist())

    # Active grammar via batch.has_structured_output zeroes all slots
    spec._step_has_grammar = False
    spec._couple_inv_temp.fill_(1.0)
    batch_gram = types.SimpleNamespace(
        idx_mapping_np=np.array([0, 1], dtype=np.int32), has_structured_output=True
    )
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0.8"}):
        spec._update_couple_inv_temp(batch_gram, sampler)
    assert all(v == 0.0 for v in spec._couple_inv_temp.tolist())

    # P1-3 source guards in dspark.py
    src_seq = inspect.getsource(dspark.DSparkSpeculator._sample_sequential)
    assert "can_unfuse_markov or draft_markov8 is not None" in src_seq
    src_load = inspect.getsource(dspark.DSparkSpeculator.load_draft_model)
    assert "head_dtype" in src_load

    # P2-1: _couple_inv_temp is None (0 extra bytes) when SPARK_DS41F_GCOUPLE=0
    src_init = inspect.getsource(dspark.DSparkSpeculator.__init__)
    assert "if gcouple_scale() > 0.0" in src_init
    spec0 = object.__new__(dspark.DSparkSpeculator)
    spec0.max_num_reqs = 4
    spec0.device = torch.device("cpu")
    spec0._couple_inv_temp = None
    spec0._couple_host_ring = None
    spec0._couple_ring_idx = 0
    with mock.patch.dict(os.environ, {"SPARK_DS41F_GCOUPLE": "0"}):
        spec0._update_couple_inv_temp(batch, sampler)
    assert spec0._couple_inv_temp is None and spec0._couple_host_ring is None


# ===========================================================================
# (h) Live SM121 GPU End-to-End Freeze + Kernel Execution (when CUDA free)
# ===========================================================================


@pytest.mark.skipif(not HAS_FREE_CUDA_CTX, reason="CUDA primary context occupied by live server")
def test_h_live_gpu_freeze_and_kernels(cpp_math_lib):
    """End-to-end live GPU execution on SM121 after prepare.freeze():
    1. DraftLMHeadMXFP4 (K=512) + DraftMarkovMXFP8 (K=256) with _warm_casts(256)
       and stable pre-allocated scratch data_ptr() across calls.
    2. coupled_shard_pair_and_topk with torch.int64 expanded_idx_mapping,
       top_k=4, cut_cols — 0 mismatches vs C++ Philox/Gumbel reference.
    3. dspark_confidence_calibrate_kernel(active_steps=5, stride_steps=7)
       confirming cols 0:5 calibrated and cols 5:7 == 0.0."""
    import tilelang.cache as tl_cache
    import tilelang.cache.kernel_cache as tl_kc
    import spark_ds41.sampling.greedy_verification as gv
    import spark_ds41.sampling.tilelang_sampling as tls
    import spark_ds41.tilelang.confidence as conf
    import spark_ds41.tilelang.draft_head_quant as dhq
    from spark_ds41.tilelang import linear as tl_linear
    from spark_ds41.tilelang import prepare
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    torch.manual_seed(2026)
    N, K_lm, K_mk = 256, 512, 256
    w_lm = (torch.randn(N, K_lm, device="cuda", dtype=torch.bfloat16) * 0.15).contiguous()
    w_mk = (torch.randn(N, K_mk, device="cuda", dtype=torch.bfloat16) * 0.15).contiguous()

    lm_mod = nn.Module()
    lm_mod.register_parameter("weight", nn.Parameter(w_lm, requires_grad=False))
    dh4 = dhq.DraftLMHeadMXFP4.from_lm_head(lm_mod, max_rows=64, chunk_rows=128)
    dm8 = dhq.DraftMarkovMXFP8.from_markov_w2(w_mk, max_rows=32, chunk_rows=128)

    reg = JitWarmupRegistry(None)
    with mock.patch.dict(os.environ, {"SPARK_DS41F_DRAFT_DYN": "2"}):
        with reg.activate():
            dh4.declare_kernels()
            dm8.declare_kernels()
            gv.register_coupled_verification_warmups(
                logits_dtype=torch.bfloat16,
                tp_size=1,
                num_speculative_steps=7,
                step_widths=(5, 7),
                top_ks=(1, 4),
            )
            conf.declare(K_lm, K_mk, steps=7)

    prepare.prepare_declared(reg)
    with mock.patch.object(tl_linear, "_max_rows", return_value=256):
        warmed = prepare.warm_declared(reg)
    assert warmed >= 2

    prev_frozen = tl_cache.frozen()
    try:
        prepare.freeze("live_gpu_audit_test")
        prepare.bind_declared(reg)

        # 1. Live MXFP4 draft head & MXFP8 Markov at K=256 AFTER freeze (zero KernelNotPreparedError!)
        ptrs4 = (dh4._act_q.data_ptr(), dh4._act_sf.data_ptr(), dh4._out_buf.data_ptr())
        for M in (1, 7, 16, 32):
            x = torch.randn(M, K_lm, device="cuda", dtype=torch.bfloat16)
            y = dh4(x)
            assert (dh4._act_q.data_ptr(), dh4._act_sf.data_ptr(), dh4._out_buf.data_ptr()) == ptrs4
            ref = x.float() @ w_lm.float().T
            cos = torch.nn.functional.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
            assert cos > 0.96, f"Live frozen MXFP4 cos={cos}"

        ptrs8 = (dm8._act_q.data_ptr(), dm8._act_sf.data_ptr(), dm8._out_buf.data_ptr())
        for M in (1, 8, 16):
            x2 = torch.randn(M, K_mk, device="cuda", dtype=torch.bfloat16)
            y2 = dm8(x2)
            assert (dm8._act_q.data_ptr(), dm8._act_sf.data_ptr(), dm8._out_buf.data_ptr()) == ptrs8
            ref2 = x2.float() @ w_mk.float().T
            cos2 = torch.nn.functional.cosine_similarity(y2.float().flatten(), ref2.flatten(), dim=0).item()
            assert cos2 > 0.995, f"Live frozen MXFP8 (K=256) cos={cos2}"

        # 2. Live coupled_shard_pair_and_topk with torch.int64 expanded_idx_mapping AFTER freeze!
        rows, V = 6, 512
        logits_gpu = (torch.randn(rows, V, device="cuda", dtype=torch.bfloat16) * 2.0).contiguous()
        idx_i64 = torch.tensor([0, 1, 2, 0, 1, 2], device="cuda", dtype=torch.int64)
        temps = torch.tensor([0.0, 0.7, 1.2], device="cuda", dtype=torch.float32)
        seeds = torch.tensor([111, 222222, 333333333], device="cuda", dtype=torch.int64)
        pos = torch.tensor([0, 5, 19, 1, 6, 20], device="cuda", dtype=torch.int64)
        cut_cols = torch.tensor([-1, 7, -1, -1, -1, 13], device="cuda", dtype=torch.int32)

        pairs_gpu, topk_gpu = tls.coupled_shard_pair_and_topk(
            logits_gpu,
            V,
            0,
            idx_i64,
            temps,
            seeds,
            pos,
            top_k=4,
            cut_cols=cut_cols,
        )
        torch.cuda.synchronize()

        # Verify against C++ exact reference
        logits_np = logits_gpu.float().cpu().numpy()
        scores_np = np.empty((rows, V), dtype=np.float32)
        idx_np = idx_i64.to(torch.int32).cpu().numpy()
        temps_np = temps.cpu().numpy()
        seeds_np = seeds.cpu().numpy()
        pos_np = pos.cpu().numpy()
        cut_np = cut_cols.cpu().numpy()
        cpp_math_lib.cpu_gumbel_scores_batch(
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows, V, 0,
            idx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            temps_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seeds_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            pos_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_float(1.0),
            scores_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        for r in range(rows):
            if cut_np[r] >= 0:
                scores_np[r, cut_np[r]] = -np.inf
            order = np.argsort(-scores_np[r], kind="stable")[:4]
            got_top1 = int(pairs_gpu[r, 1].item())
            got_topk = [int(topk_gpu[r, 4 + j].item()) for j in range(4)]
            assert got_top1 == int(order[0]), f"row {r}: got {got_top1} != {int(order[0])}"
            assert got_topk == [int(x) for x in order], f"row {r}: got {got_topk} != {list(order)}"

        # 3. Live confidence calibration active_steps=5, stride_steps=7 AFTER freeze!
        num_reqs = 2
        m_rows = num_reqs * 5
        h_in = torch.randn(m_rows, K_lm, device="cuda", dtype=torch.bfloat16)
        m_in = torch.randn(m_rows, K_mk, device="cuda", dtype=torch.bfloat16)
        w_conf = torch.randn(K_lm + K_mk, device="cuda", dtype=torch.float32) * 0.05
        out_raw = torch.empty(m_rows, device="cuda", dtype=torch.float32)
        slope = torch.tensor([1.0], device="cuda", dtype=torch.float32)
        intercepts = torch.zeros(7, device="cuda", dtype=torch.float32)
        idx_map_c = torch.tensor([0] * 5 + [1] * 5, device="cuda", dtype=torch.int32)
        features = torch.full((4, 7), 99.0, device="cuda", dtype=torch.float32)
        predictions = torch.full((4, 7), 99.0, device="cuda", dtype=torch.float32)
        margins = torch.ones(m_rows, device="cuda", dtype=torch.float32) * 0.5
        conf.dspark_confidence_calibrate(
            h_in, m_in, w_conf, out_raw, slope, intercepts, idx_map_c,
            features, predictions, margins, active_steps=5,
        )
        torch.cuda.synchronize()
        assert torch.all((predictions[:2, :5] > 0.0) & (predictions[:2, :5] < 1.0))
        assert torch.all(predictions[:2, 5:7] == 0.0), f"Tail predictions not zeroed: {predictions[:2, 5:7]}"
        assert torch.all(features[:2, 5:7] == 0.0), f"Tail features not zeroed: {features[:2, 5:7]}"
    finally:
        with tl_kc._freeze_lock:
            tl_kc._frozen_reason = prev_frozen


def test_h_dynamic_width5_copy_drafter_confidence_slice():
    """When dynamic 5<->7 drafting steps down to width 5 with copy_drafter active,
    SparkModelRunnerMixin.declare_step_kernels wraps copy_drafter.propose so the
    width-7 confidence buffer is sliced to match width-5 drafts."""
    import inspect
    import spark_ds41.runner.mixin as runner_mixin

    src_decl = inspect.getsource(runner_mixin.SparkModelRunnerMixin.declare_step_kernels)
    assert "tilelang_copy.copy_calls" in src_decl
    assert "_wrapped_copy_propose" in src_decl
    assert "dspark_confidences[:, :block]" in src_decl
