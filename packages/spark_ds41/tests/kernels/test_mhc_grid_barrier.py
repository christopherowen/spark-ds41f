# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ``tl_mhc_grid_barrier_seq`` 32-bit rollover safety.

The previous monotonic counter ``atomicAdd(&ctrl[0], 1u)`` divided ``gen`` by
``expected`` (40 CTAs for ``hidden_size = 5120``). Because ``2^32 =
107,374,182 * 40 + 16``, launch ``107,374,182`` (~1.34 million decode steps)
wrapped ``gen`` mid-launch so CTAs ``0..15`` waited forever for epoch
``107,374,183`` while CTA ``16`` wrapped to epoch ``1``. Even power-of-two
``expected >= 2`` wrapped ``gen / expected`` to ``0`` while ``ctrl[1]`` held
``2^32 / expected``, letting CTAs bypass the barrier without waiting.

The sense-reversing single-word barrier keeps ``ctrl[0] & 0x7FFFFFFFu`` bounded
below ``expected`` and toggles bit 31 on every completed launch, so no counter
ever grows with uptime.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

MHC_SOURCE = Path(__file__).resolve().parents[2] / "spark_ds41/tilelang/mhc.py"


def _load_fused_norm_header() -> str:
    tree = ast.parse(MHC_SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_MHC_FUSED_NORM_HEADER":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, str)
                    return val
    raise AssertionError("_MHC_FUSED_NORM_HEADER not found in mhc.py")


def _extract_barrier_fn(header: str) -> str:
    start = header.index("__device__ __forceinline__ void tl_mhc_grid_barrier_seq(")
    brace = header.index("{", start)
    depth = 0
    for idx in range(brace, len(header)):
        if header[idx] == "{":
            depth += 1
        elif header[idx] == "}":
            depth -= 1
            if depth == 0:
                return header[start : idx + 1]
    raise AssertionError("unterminated tl_mhc_grid_barrier_seq")


def _lower_to_host_cpp(fn_src: str) -> str:
    out = fn_src.replace("__device__", "").replace("__forceinline__", "inline")
    out = out.replace("__restrict__", "")
    out = re.sub(
        r'asm\s+volatile\(\s*"fence\.acq_rel\.gpu;"\s*:::\s*"memory"\s*\);',
        "std::atomic_thread_fence(std::memory_order_acq_rel);",
        out,
    )
    out = out.replace("__threadfence();", "std::atomic_thread_fence(std::memory_order_seq_cst);")
    out = out.replace("__syncthreads();", "cta_sync();")
    out = out.replace("threadIdx.x", "thread_idx_x")
    out = re.sub(
        r"atomicAdd\(\s*&ctrl\[0\]\s*,\s*1u\s*\)",
        "host_atomic_add_u32(&ctrl[0], 1u)",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"atom\.acq_rel\.gpu\.global\.add\.u32\s+%0,\s*\[%1\],\s*1;"\s*'
        r':\s*"=r"\(([^)]+)\)\s*:\s*"l"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"\1 = host_atomic_add_u32(\2, 1u);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"st\.release\.gpu\.global\.u32\s*\[%0\],\s*%1;"\s*'
        r'::\s*"l"\(([^)]+)\),\s*"r"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"host_store_release_u32(\1, \2);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"ld\.acquire\.gpu\.global\.u32\s+%0,\s*\[%1\];"\s*'
        r':\s*"=r"\(([^)]+)\)\s*:\s*"l"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"\1 = host_load_acquire_u32(\2);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"nanosleep\.u32\s+\d+;"\s*\);',
        "host_backoff_or_abort();",
        out,
    )
    if "asm " in out or "asm\t" in out:
        raise AssertionError(f"Unlowered inline PTX in barrier:\n{out}")
    return out


def test_mhc_grid_barrier_survives_2_32_rollover_and_orders_all_threads():
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler required")

    fn_cpp = _lower_to_host_cpp(_extract_barrier_fn(_load_fused_norm_header()))
    harness = f"""
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static thread_local uint32_t thread_idx_x = 0;
static thread_local std::barrier<>* cta_bar = nullptr;
static std::atomic<bool> timed_out{{false}};
static std::chrono::steady_clock::time_point deadline;

static inline void cta_sync() {{
  cta_bar->arrive_and_wait();
}}

static inline void host_backoff_or_abort() {{
  if (std::chrono::steady_clock::now() > deadline) {{
    timed_out.store(true, std::memory_order_relaxed);
    std::fprintf(stderr, "barrier timed out (deadlock at rollover)\\n");
    std::exit(2);
  }}
  std::this_thread::yield();
}}

static inline uint32_t host_atomic_add_u32(uint32_t* p, uint32_t v) {{
  return std::atomic_ref<uint32_t>(*p).fetch_add(v, std::memory_order_acq_rel);
}}

static inline void host_store_release_u32(uint32_t* p, uint32_t v) {{
  std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release);
}}

static inline uint32_t host_load_acquire_u32(uint32_t* p) {{
  host_backoff_or_abort();
  return std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire);
}}

{fn_cpp}

static void run_grid(uint32_t expected, uint32_t threads_per_cta, uint32_t rounds,
                     uint32_t init0, uint32_t init1) {{
  alignas(64) uint32_t ctrl[2] = {{init0, init1}};
  std::vector<uint32_t> partials(expected * threads_per_cta, 0u);
  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::barrier<> launch_gate(expected * threads_per_cta);
  std::vector<std::barrier<>*> bars;
  for (uint32_t c = 0; c < expected; ++c) {{
    bars.push_back(new std::barrier<>(threads_per_cta));
  }}
  std::vector<std::thread> workers;
  workers.reserve(expected * threads_per_cta);
  for (uint32_t c = 0; c < expected; ++c) {{
    for (uint32_t t = 0; t < threads_per_cta; ++t) {{
      workers.emplace_back([&, c, t]() {{
        thread_idx_x = t;
        cta_bar = bars[c];
        launch_gate.arrive_and_wait();
        for (uint32_t r = 1; r <= rounds; ++r) {{
          uint32_t val = r * 1000u + t + 1u;
          std::atomic_ref<uint32_t>(partials[c * threads_per_cta + t])
              .store(val, std::memory_order_relaxed);
          tl_mhc_grid_barrier_seq(ctrl, expected);
          for (uint32_t peer = 0; peer < expected; ++peer) {{
            uint32_t seen = std::atomic_ref<uint32_t>(partials[peer * threads_per_cta + t])
                                .load(std::memory_order_relaxed);
            if (seen != val) {{
              std::fprintf(stderr, "visibility failure expected=%u cta=%u peer=%u tx=%u r=%u seen=%u want=%u\\n",
                           expected, c, peer, t, r, seen, val);
              std::exit(3);
            }}
          }}
          tl_mhc_grid_barrier_seq(ctrl, expected);
        }}
      }});
    }}
  }}
  for (auto& w : workers) w.join();
  for (auto* b : bars) delete b;
  // Counter in ctrl[0] bits 0..30 must never accumulate across rounds: after complete
  // launches it resets to 0 and ctrl[1] stays untouched.
  if ((ctrl[0] & 0x7FFFFFFFu) != 0u || ctrl[1] != init1) {{
    std::fprintf(stderr, "unbounded counter state: ctrl[0]=0x%08x ctrl[1]=0x%08x\\n",
                 ctrl[0], ctrl[1]);
    std::exit(4);
  }}
}}

int main() {{
  // Grids covering TP=1 and TP=2..8 (expected = 40 for hidden_size=5120) plus
  // odd, prime, single-CTA, and power-of-two grids, with non-zero threads_per_cta=2
  // so non-zero thread global stores/loads across CTAs are verified too.
  const uint32_t grids[] = {{1u, 2u, 3u, 7u, 16u, 32u, 40u, 48u}};
  for (uint32_t g : grids) {{
    run_grid(g, 2u, 8u, 0u, 0xA5A5A5A5u);
    run_grid(g, 2u, 8u, 0x80000000u, 0x5A5A5A5Au);
  }}
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_barrier.cpp"
        exe = Path(tmp) / "test_barrier"
        src.write_text(harness, encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-pthread", str(src), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, res.stderr


def test_gpu_mhc_fused_norm_sense_reversing_across_even_and_odd_epochs():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spark_ds41.tilelang import mhc
    from spark_ds41.tilelang.linear import scale_words

    dev = torch.device("cuda", torch.cuda.current_device())
    ctrl = mhc._fused_norm_ctrl(dev)
    ctrl.zero_()
    x_in = torch.randn((1, 4, 5120), dtype=torch.bfloat16, device=dev)
    r_in = torch.randn((4, 4 * 5120), dtype=torch.bfloat16, device=dev)
    post = torch.randn((4, 4), dtype=torch.float32, device=dev)
    comb = torch.randn((4, 4, 4), dtype=torch.float32, device=dev)
    pre = torch.randn((4, 4), dtype=torch.float32, device=dev)
    w = torch.ones((5120,), dtype=torch.bfloat16, device=dev)

    # Pre-seed sense bit to 0x80000000 (simulating odd launch parity after arbitrary
    # billions of launches) and run consecutive launches across odd/even epochs.
    ctrl[0] = 0x80000000
    ctrl[1] = 0xDEADBEEF
    fn = mhc._project_fused_norm(5120, "pre", 1e-6, True)
    q = torch.empty((40, 4), dtype=torch.float32, device=dev)
    y_bf16 = torch.empty((4, 5120), dtype=torch.bfloat16, device=dev)
    y_fp8 = torch.empty((32, 5120), dtype=torch.float8_e4m3fn, device=dev)
    y_sc = torch.empty((32, 4 * scale_words(5120)), dtype=torch.uint8, device=dev)
    r_out = torch.empty((4, 4 * 5120), dtype=torch.bfloat16, device=dev)

    fn(x_in, r_in, post, comb, pre, w, r_out, q, y_bf16, y_fp8, y_sc, ctrl)
    torch.cuda.synchronize(dev)
    assert int(ctrl[0].item()) == 0
    assert int(ctrl[1].item()) == 0xDEADBEEF

    y_ref = y_bf16.clone()
    fn(x_in, r_in, post, comb, pre, w, r_out, q, y_bf16, y_fp8, y_sc, ctrl)
    torch.cuda.synchronize(dev)
    assert int(ctrl[0].item()) == 0x80000000
    assert torch.equal(y_bf16, y_ref)
    ctrl.zero_()
