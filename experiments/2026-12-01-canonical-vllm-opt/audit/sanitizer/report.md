# CUDA Sanitizer Regression Audit: `spark-ds41f:canonical-vllm-de7cf7f8-r55`

- **Date**: 2026-12-01
- **Host / GPU**: `dgx1` (NVIDIA GB10, `sm_121a`)
- **Image**: `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`986a0699d03d`, CUDA 13.5 runtime, TileLang `0.1.16_snapshot_571c406f`, vLLM `de7cf7f8`)
- **Sanitizer**: Host CUDA 13.0 `compute-sanitizer` Version `2025.3.1.0` (build `36400806`), mounted read-only at `/usr/local/cuda/compute-sanitizer` and `/usr/local/cuda/bin/compute-sanitizer`
- **Flags**:
  - `memcheck`: `--tool memcheck --error-exitcode 1`
  - `initcheck`: `PYTORCH_NO_CUDA_MEMORY_CACHING=1` + `--tool initcheck --error-exitcode 1`
  - `racecheck`: `--tool racecheck --racecheck-report analysis --racecheck-num-workers 8 --error-exitcode 1`
  - `synccheck`: `--tool synccheck --error-exitcode 1`
- **Verdict**:
  - **`memcheck` is 100% CLEAN (0 errors across all 282+ tested cases across every kernel family).**
  - **1 REAL / ACTIONABLE TileLang warp-specialization bug** (`gemm_mxfp8_kernel`: double-arrive on `mbarrier` via `mbarrier_cp_async_arrive` + `mbarrier.arrive()` -> `synccheck` + `racecheck` failure).
  - **1 REPRODUCIBLE numerical divergence ONLY under `racecheck`** in `test_gpu_tilelang_topk_topp.py::test_filter[k-1-129280-contiguous]` (0 racecheck shared-memory hazards, 3/129280 logits differ between TileLang and Triton under racecheck scheduling perturbation; warrants follow-up for inter-CTA/global-memory or FP ordering sensitivity).
  - **2 BENIGN TileLang vectorized/word-width `initcheck` over-reads** (`moe_grouped_fp8_fp4_gemm_kernel` partial last scale word when `K % 128 != 0`, and `indexer_topk_segment_kernel` `__tl_load_gather_keys16<512>` 16-byte `uint4` tail read when `extent % 8 != 0`) — both in-bounds and masked before use, easy to harden if strict `initcheck` cleanliness is desired.
  - **1 KNOWN `compute-sanitizer` 2025.3.1.0 `racecheck` false positive** on `moe_grouped_fp8_fp4_gemm_kernel` (`cp.async.mbarrier.arrive.noinc` + `mbarrier.wait` + `__syncthreads()`; 0 `synccheck` errors, sound in PTX hardware).
  - **1 TEST-HARNESS BUG (non-kernel)** in `test_gpu_sampler_extensions.py::test_tilelang_trace_replay_and_compact_sampling_mask_match_triton` (`torch.empty` allocated for `ref_mask`/`tl_mask` and compared with `torch.equal` including unwritten `num_sampled == 0` rows).

---

## Summary Matrix

| Suite / Kernel Family | Cases Tested | `memcheck` | `initcheck` (`NO_CACHING=1`) | `racecheck` | `synccheck` | Notes |
|---|---:|---|---|---|---|---|
| **Built-in: Indexer visible-row reads** (`deepseek_v41_indexer_reads.py` / `test_indexer_reads_only_visible_rows`) | 4 | **PASS (0)** | **PASS (0)** | **PASS (0)** | **PASS (0)** | Built-in `pytest` test passed in 6.1s |
| **Built-in: Linear live-row padding** (`test_mxfp8_decode_reads_only_live_rows`) | 42 | **PASS (0)** | **PASS (0)** | **FAIL (336 errs / 100 disp)** | **FAIL (128 errs)** | **Finding #1**: `gemm_mxfp8_kernel` double-arrive on `mbarrier` |
| **MoE** (`moe`, `moe_experts`, `router`, `swiglu_cast`, `activation`, `moe_output_outlives_workspace`) | 77 / 267 (49 funcs) | **PASS (0)** | **FAIL (177,280 errs)** | **FAIL (95 hazards)** | **76 PASS / 1 FAIL (6,112 errs)** | `initcheck`: **Finding #3** (prefill `K=320 % 128 != 0` scale word; decode `K=256` = 0 errs); `racecheck`: **Finding #5** (`cp.async.mbarrier.arrive.noinc` FP); `synccheck`: all 72 MoE/router tests **0 errs**, failure is `gemm_mxfp8_kernel` in `test_swiglu_clamp_cast_feeds_block32_down_proj` (**Finding #1**) |
| **Attention & Indexer** (`sparse_mla`, `indexer`, `front`, `compress`, `rope`, `cache_writer`, `ced`, `metadata`) | 60 / 443 (60 funcs) | **PASS (0)** | **FAIL (303,862 errs)** | **PASS (0)** | **PASS (0)** | `initcheck`: **Finding #4** (`indexer_topk_segment_kernel` `uint4` tail read) + PyTorch `CompareEqFunctor<short>` in test harness |
| **L2 Prefetch** (`l2_prefetch_kernel`) | 1 direct driver | **PASS (0)** | **PASS (0)** | **PASS (0)** | **PASS (0)** | Clean across all 4 tools |
| **Dense / mHC / GLP / Vocab / Embedding / Context / Engram / Columns / Confidence / Vision / Gather / Copy / Collectives** | 62 / 1,232 (58 funcs) | **PASS (0)** | **FAIL (2,048 errs)** | **FAIL (112 errs)** | **50 PASS / 12 FAIL (2,304 errs)** | `initcheck`: 0 TileLang errors (only PyTorch `direct_copy_kernel_cuda` in `test_attention_against_fp64`); `racecheck` & `synccheck`: ONLY `gemm_mxfp8_kernel` (**Finding #1**). All 50 non-`mxfp8_gemm` tests (incl. `bf16_gemm`, `vocab`, `mhc`, `glp`, `embedding`, `engram`, `columns`, `confidence`, `vision`, `gather`, `copy`, `collectives`) **0 errors** on all 4 tools |
| **Spec-Decode & Sampling** (`tilelang_rejection`, `tilelang_copy`, `tilelang_sampling`, `tilelang_topk_topp`, `tilelang_topk_ids`, `tilelang_inputs`, `tilelang_logprob`, `tilelang_structured`, `adaptive_verification`, `dspark`, `greedy_verification`, `controls`, `extensions`, `logprob_ranks`, `gpu_sink`) | 79 / 3,817 (79 funcs) | **PASS (0 CUDA errs)** | **FAIL (556,277 errs)** | **PASS (0 hazards)** * | **PASS (0)** (16/16 GPU files split) | `initcheck`: 0 TileLang errors (only PyTorch `at::native::mbtopk::computeBlockDigitCounts` in `test_ids_match_torch`); `*racecheck`: 0 hazards, **Finding #2** (`topk_topp` numerical mismatch); **Finding #6** (test harness `torch.empty` in `test_tilelang_trace_replay_and_compact_sampling_mask_match_triton`). Combined 79-test `synccheck` stalled after 35m; per-file split completed all 16 GPU files in 4–16s each with **0 errors** (1 CPU-only file `test_adaptive_verification.py` had no CUDA launches) |

---

## Detailed Findings & Triage

### Finding #1 — REAL BUG (High Priority): `gemm_mxfp8_kernel` double-arrive on `mbarrier` (`synccheck` + `racecheck`)

- **Classification**: **Real TileLang warp-specialization lowering bug** (affects prefill / multi-stage `mxfp8_gemm` path in `spark_ds41/tilelang/gemm.py`).
- **Sanitizer errors**:
  - `synccheck`:
    ```text
    Barrier error detected. Missing wait.
        at tl::mbarrier_arrive(unsigned long &)+0x820 in barrier.h:85
        by thread (69,0,0) in block (0,0,0)
        Barrier is located at shared address 0x400
            Device Frame: Barrier::arrive() const+0x820 in barrier.h:252
            Device Frame: gemm_mxfp8_kernel+0x820 in tvm_kernels.cu:71
    ```
    (Causes `CUDA_ERROR_LAUNCH_FAILED` under `synccheck`.)
  - `racecheck`:
    ```text
    Error: Race reported between Write access at void tl::cp_async_gs_conditional<(int)4>(const void *, const void *, bool)+0x900 in copy.h:61
        and Read access at gemm_mxfp8_kernel+0x1a50 in tvm_kernels.cu:98 [128 hazards]
    Error: Race reported between Write access at void tl::cp_async_gs<(int)4>(const void *, const void *)+0x910 in copy.h:34
        and Read access at gemm_mxfp8_kernel+0x1ad0 in tvm_kernels.cu:98 [64 hazards]
    ```
- **Exact generated CUDA code** (`device_kernel.cu` from `gemm_mxfp8_kernel`, `__launch_bounds__(256, 1)`):
  ```cpp
  // Lines 38-46: Barriers initialized with arrival count 128
  if (tl::tl_shuffle_elect<0>()) {
    mbarrier[0].init(128);
    mbarrier[1].init(128);
    mbarrier[2].init(128);
    mbarrier[3].init(128);
    ...
  }
  // Lines 50-75: Producer warp group (128 threads: threadIdx.x < 128)
  if (((int)threadIdx.x) < 128) {
    for (int ko = 0; ko < 4; ++ko) {
      ...
      if (((int)threadIdx.x) < 64) {
        tl::cp_async_gs_conditional<4>(&SFA_shared[...], &SFA[...], (1 <= M));
        tl::cp_async_gs<4>(&SFB_shared[...], &SFB[...]);
      }
      tl::cp_async_commit();
      if (tl::tl_shuffle_elect<128>()) {
        mbarrier[(ko & 1)].expect_transaction(4096);
        tl::fence_proxy_async();
        tl::tma_load(A_desc, mbarrier[(ko & 1)], &A_shared[...], ...);
      }
      ...
      // BUG: ALL 128 threads emit BOTH cp.async.mbarrier.arrive (NON-noinc, +128)
      // AND mbarrier.arrive (+128) on an init(128) barrier!
      tl::mbarrier_cp_async_arrive(mbarrier[(ko & 1)]);
      mbarrier[(ko & 1)].arrive();
      tl::mbarrier_cp_async_arrive(mbarrier[((ko & 1) + 2)]);
      mbarrier[((ko & 1) + 2)].arrive();
    }
  }
  ```
- **Root cause**:
  - In `tilelang/src/tl_templates/cuda/barrier.h:138-148`, `tl::mbarrier_cp_async_arrive` emits `cp.async.mbarrier.arrive.shared::cta.b64` (which increments expected count / arrives on `cp.async` completion), and immediately afterward TileLang also emits `mbarrier[...].arrive()` (`mbarrier.arrive.shared::cta.b64`).
  - Two distinct bugs happen simultaneously:
    1. **Premature wake-up / RAW race (`racecheck`)**: `mbarrier.arrive()` completes the 128 thread arrivals *immediately* (before `cp.async` into `SFA_shared`/`SFB_shared` finishes). As soon as TMA completes 4096 bytes, the consumer exits `mbarrier.wait()` and reads `SFA_shared`/`SFB_shared` while `cp.async` may still be in flight!
    2. **Double-arrive phase violation (`synccheck`)**: 256 arrivals hit an `init(128)` barrier without an intervening consumer wait, corrupting barrier parity/phase tracking.
- **Affected tests**:
  - `tests/kernels/quantization/test_deepseek_v41_tilelang_linear.py::test_mxfp8_decode_reads_only_live_rows` (its prefill reference `mxfp8_gemm(...)`)
  - `tests/kernels/quantization/test_deepseek_v41_tilelang_linear.py::test_mxfp8_gemm`
  - `tests/kernels/test_deepseek_v41_tilelang_activation.py::test_swiglu_clamp_cast_feeds_block32_down_proj`
  - `tests/kernels/test_deepseek_v41_tilelang_dspark_context.py::test_grouped_context_kv_projection_matches_per_layer_bits`
- **Minimal reproducer**:
  ```bash
  compute-sanitizer --tool synccheck --error-exitcode 1 \
    pytest -q tests/kernels/quantization/test_deepseek_v41_tilelang_linear.py -k "test_mxfp8_gemm[256-512]"
  ```

---

### Finding #2 — NEEDS INVESTIGATION: `tilelang_topk_topp` deterministic numerical mismatch ONLY under `racecheck`

- **Classification**: **Reproducible numerical divergence under `racecheck` timing perturbation** (0 shared-memory hazards reported by `racecheck`).
- **Details**:
  - Test: `tests/v1/worker/test_gpu_tilelang_topk_topp.py::test_filter[k-1-129280-contiguous]`
  - Normal execution: **PASSED** (bit-exact with Triton reference).
  - Under `compute-sanitizer --tool racecheck --racecheck-report analysis --racecheck-num-workers 8 --error-exitcode 1`: **FAILED deterministically** (reproduced both in batch and standalone!):
    ```text
    AssertionError: k rows=1 vocab=129280 contiguous: 3 of 129280 elements differ,
    first at [[0, 13775], [0, 18675], [0, 114760]]:
      ours [-inf, -inf, -inf],
      Triton's [8.597328186035156, 8.59916877746582, 8.589883804321289]
    RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
    ```
  - Notably, a simpler `k=16, p=1.0` 1×129280 driver passed under `racecheck` (`diff=0`, both match `torch.topk`), whereas `test_filter[k-1-129280-contiguous]` exercises the split pipeline (`topp_stats`, `topp_step`, `topp_mask`) on `test_gpu_tilelang_topk_topp.py`'s exact test distribution (which includes ties / specific `k` values).
- **Hypothesis**: Because `racecheck` only checks shared memory and heavily perturbs CTA/warp scheduling, this indicates either (a) a missing global-memory fence/sync or inter-CTA race in the split-pipeline `topk_topp` kernels (either TileLang or Triton reference), or (b) a racecheck instrumentation artifact on the split reduction's float-order/atomic tie-break. Worth a targeted check comparing both `ours` and `Triton's` output against `torch.topk` on `test_filter[k-1-129280-contiguous]`'s exact input.
- **Minimal reproducer**:
  ```bash
  compute-sanitizer --tool racecheck --racecheck-report analysis --racecheck-num-workers 8 --error-exitcode 1 \
    pytest -vv "tests/v1/worker/test_gpu_tilelang_topk_topp.py::test_filter[k-1-129280-contiguous]"
  ```

---

### Finding #3 — BENIGN (Hardening Candidate): `moe_grouped_fp8_fp4_gemm_kernel` `initcheck` on partial trailing scale word when `K % 128 != 0`

- **Classification**: **Benign word-width over-read** (in-bounds, unused upper scale bytes never selected by MMA).
- **Sanitizer error**:
  ```text
  Uninitialized __global__ memory read of size 4 bytes
      at void tl::cp_async_gs_conditional<(int)4>(const void *, const void *, bool)+0x1b30 in copy.h:61
      by thread (32,0,0) in block (0,0,0)
      Address 0xf7c6ecb3cc88   (stride +12 bytes per thread: 0x...88, 0x...94, 0x...a0, 0x...ac)
          Device Frame: moe_grouped_fp8_fp4_gemm_kernel+0x1b30 in tvm_kernels.cu:138
  ```
- **Root cause**:
  - `test_moe_experts[idx_dtype0-1-512-256]` (`K=256`, `256 % 128 == 0`): **0 `initcheck` errors**.
  - `test_moe_experts[idx_dtype1-300-384-320]` (`K=320`, `320 % 128 == 64`): `scale_words(320) = 3` `uint32` words (row stride = 12 bytes). Each `uint32` packs 4 K32 UE8M0 scale bytes, so `K=320` writes 10 scale bytes (words 0 and 1 fully written; word 2 at offset `+8` has bytes 0–1 written and bytes 2–3 uninitialized).
  - `moe_grouped_fp8_fp4_gemm_kernel` loads `SFA[row, 2]` as a 4-byte `uint32` (`cp_async_gs_conditional<4>`), which touches the 2 uninitialized upper padding bytes (corresponding to non-existent K=320..383 blocks, never indexed by `sm120_mma_sync_blockscaled`).
  - Note: TP4 production down-proj has `K = 576` (`576 % 128 == 64`), which also has 2 unused bytes in the last `uint32` scale word. Zeroing the trailing padding bytes in `moe_swiglu_cast` / scale writer would eliminate all 177,280 `initcheck` errors cleanly.

---

### Finding #4 — BENIGN (Hardening Candidate): `indexer_topk_segment_kernel` (`__tl_load_gather_keys16<512>`) `initcheck` on trailing partial 8-BF16 block

- **Classification**: **Benign vectorized 16-byte over-read** (in-bounds of `width`, discarded by `if (idx < n_active)`).
- **Sanitizer error**:
  ```text
  Uninitialized __global__ memory read of size 16 bytes
      at void __tl_load_gather_keys16<(int)512>(const cutlass::bfloat16_t *, const int *, unsigned short *, int, int, int)+0x310 in tvm_kernels.cu:44
      by thread (78,0,0) in block (0,0,0)
          Device Frame: indexer_topk_segment_kernel+0x130 in tvm_kernels.cu:217
  ```
- **Triggered by**: `test_indexer_publishes_candidates` and `test_candidate_chain_matches_the_release_positions` in `tests/kernels/attention/test_deepseek_v41_tilelang.py`.
- **Exact CUDA source** (`device_kernel.cu:43-53`):
  ```cpp
  if (aligned && (pos0 + 8) <= width) {
      uint4 v = *reinterpret_cast<const uint4*>(src + pos0); // line 44: reads all 8 BF16s
      ...
      for (int k = 0; k < 8; ++k) {
          int idx = j0 + k;
          if (idx < n_active) { // trailing lanes masked out here
              ...
          }
      }
  }
  ```
- **Root cause**: When `n_active % 8 != 0` and `row_scores` was allocated with `torch.empty` (only `[:n_active]` written by `indexer_score`), the final block executes a 16-byte `uint4` load that reads unwritten trailing elements `[n_active .. j0+8)` before discarding them in `if (idx < n_active)`. Changing the fast-path guard to `if (aligned && (pos0 + 8) <= width && (j0 + 8) <= n_active)` falls back to the scalar loop for the final partial block only (at most 1 thread/block) and makes `indexer_topk_segment_kernel` 100% `initcheck`-clean.

---

### Finding #5 — KNOWN TOOL LIMITATION (Not a Kernel Bug): `moe_grouped_fp8_fp4_gemm_kernel` `racecheck` on `cp.async.mbarrier.arrive.noinc`

- **Classification**: **Known `compute-sanitizer 2025.3.1.0` `racecheck` false positive** (0 `synccheck` errors across all 72 MoE/router tests).
- **Sanitizer error**: 95 hazards reported in `moe_grouped_fp8_fp4_gemm_kernel` between `tl::cp_async_gs` / `tl::cp_async_gs_conditional` and `tl::ptx_ldmatrix_x4` / `tl::ptx_ldmatrix_b4x16_p64_x4` / `SFA_shared` / `SFC8`.
- **Verification of generated CUDA** (`device_kernel.cu:63-155`):
  - `loaded[0..2]` are initialized with `init(128)`.
  - All 128 threads issue `tl::mbarrier_cp_async_arrive_noinc(loaded[stage])` after `cp_async_gs` / `cp_async_gs_conditional` (NO duplicate `mbarrier.arrive()`, unlike `gemm_mxfp8_kernel`).
  - Before reading any shared buffer, all 128 threads execute `loaded[stage].wait(phase)` followed by `__syncthreads()`, and `__syncthreads()` precedes the next stage's reuse at the top of the `max_ko_1` loop.
  - `synccheck` confirms **0 barrier errors**. `compute-sanitizer --tool racecheck` (`--racecheck-memcpy-async yes`) does not track `cp.async.mbarrier.arrive.noinc` completion edges into `mbarrier.try_wait.parity`.

---

### Finding #6 — TEST-HARNESS BUG (Non-Kernel): `test_tilelang_trace_replay_and_compact_sampling_mask_match_triton`

- **Location**: `tests/v1/worker/test_gpu_sampler_extensions.py:612,632,638`
- **Failure**: Passed standalone (fresh zeroed CUDA memory), failed deterministically when run after prior GPU tests in the same pytest process (`assert torch.equal(tl_mask, ref_mask)`).
- **Root cause**: `ref_mask` and `tl_mask` are allocated with `torch.empty((4, (vocab_size + 7) // 8), dtype=torch.uint8)` while `num_sampled = [1, 1, 0, 1]`. Neither Triton nor TileLang writes masked output for row 2 (`num_sampled[2] == 0`) or rows below `max_num_kept` that skip packed mask emission; recycled dirty allocator memory differs between `tl_mask` and `ref_mask`, causing `torch.equal` to fail. Allocating with `torch.zeros` (or comparing only rows where `counts > max_num_kept`) fixes the test.

### Non-TileLang (PyTorch / Test-Harness) `initcheck` Notes

All other `initcheck` hits observed under `PYTORCH_NO_CUDA_MEMORY_CACHING=1` were inside PyTorch ATen kernels triggered by test harnesses passing `torch.empty` buffers with unwritten tails to `torch.equal` / `.to()` / `torch.topk`:
- **Attention**: `at::native::vectorized_elementwise_kernel<CompareEqFunctor<short>>` (in `test_wo_input_is_the_reference_rotation_and_act_quant[16-128]`).
- **Dense**: `at::native::unrolled_elementwise_kernel<direct_copy_kernel_cuda>` (2,048 errors in `test_attention_against_fp64[1]`; **0 TileLang kernel errors**).
- **Spec-Decode & Sampling**: `at::native::mbtopk::computeBlockDigitCounts` (556,277 errors in `test_gpu_tilelang_topk_ids.py::test_ids_match_torch`; **0 TileLang kernel errors**).

---

## Cleanup Verification (`dgx1`)

- All temporary containers removed (`docker ps` shows no sanitizer containers).
- `/tmp/san-audit-cache` completely deleted on `dgx1`.
- `~/spark-hold.json` on `dgx1` left untouched.
