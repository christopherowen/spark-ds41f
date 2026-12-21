# 2026-12-21 — Per-device high-priority `shared_experts` overlap stream caching

## Root Cause, Hypothesis & One Changed Variable

- **Base commit:** `2c80ef365df279d6ff1df3d0dfab5a9c454562dd` (`2026-12-21-spark-ds41f-1221` + doctor gate check; `experiments/2026-12-21-engram-decode-ring/` `_reader.c` change reverted so this candidate alters strictly one runtime variable over `1221`).
- **Root cause of the `1221` closed-loop multi-stream decode regression (`c8..c32`):**
  - Comparing `manifests/suites/2026-12-09-spark-ds41f-1209-tp4-c32/c32.json` (`375.52 tok/s`, `5.79 steps/s`, `64.88 output_tokens/step`) with `manifests/suites/2026-12-21-spark-ds41f-1221-tp4-c32/c32.json` (`288.60 tok/s`, `4.47 steps/s`, `64.63 output_tokens/step`) showed identical speculative draft acceptance and tokens/step; `100%` of the throughput loss came from step rate (`ttft p50: 548 ms -> 818 ms`).
  - Commit `bd8f30cc612` added `_se._stream = torch.cuda.Stream(device=_se_stream.device, priority=-1)` inside `DeepseekV4MoE._init_fused_moe_experts` (`packages/spark_ds41/spark_ds41/model/moe.py`), allocating **41 distinct `torch.cuda.Stream` instances per rank** (`40` target layers + `1` draft layer) instead of one shared stream per device.
  - Pure decode steps replay captured `FULL` CUDA graphs (zero runtime allocations), so `bin/spark bench` (`code-c32 = 1,511 tok/s`) and `engine grid` (`16x96 = 124 ms`) were unaffected. In closed-loop Sonar `c8..c32`, whenever a stream finishes its 256-token reply and a new prompt (`~47` tokens) joins the decode batch (`~25%` of steps at `c32`), the mixed prefill+decode step (`M = 108..140` tokens) executes eagerly.
  - On `tp4-ring`, steady-state `torch.cuda.memory_allocated()` is `92.16 GiB` (`77%` of `119.7 GiB`), above `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` (`71.8 GiB`). Once `M >= 103` rows, `shared_experts` `(M, 5120)` BF16 intermediate tensors exceed `1 MiB` (`CUDACachingAllocator` `large_pool` cutoff) and cross-stream `record_stream` across 41 distinct stream pools triggers `63 ms` CPU/step of `garbage_collect_cached_blocks` / `cudaFree` / `cudaMalloc` / `cudaEventQuery` inside `torch.empty`, inflating mixed eager steps from `~190 ms` to `395–446 ms` and stalling 4-rank `roce_direct` collectives.
- **One changed variable:** `packages/spark_ds41/spark_ds41/model/moe.py`
  - Cache a single `torch.cuda.Stream(device=dev, priority=-1)` per CUDA device (`_SHARED_EXPERTS_HI_STREAMS` / `_shared_experts_high_priority_stream`) and bind it across all `DeepseekV4MoE` layers on that device, matching `_SIDE_STREAMS` (`sp_prefill.py`), `_AB_BG_STREAMS` (`kernels.py`), and `_SINKHORN_STREAMS` (`mhc.py`).
- **Quality / numerical impact:** 0-ULP bit-exact (CUDA stream scheduling and allocator pool reuse only; zero tensor, kernel, routing, or sampling change).

## Acceptance Criteria (`tp4-ring`, 2-boot qualification)

1. Host + Linux unit tests, `scripts/release_tests.py` gate, `bin/spark doctor`, `bin/spark build check`, and `git diff --check` pass with `0` failures.
2. `scripts/sonar_determinism.py --wide`: `6/6` scenarios bit-identical (`0` token diffs, `0` logprob diffs).
3. 2-boot `tp4-ring` qualification (`bench`, `release`, `c32`, `single-stream`, `sampled`):
   - `c8..c32` closed-loop decode recovers and exceeds `2026-12-09-spark-ds41f-1209` (`c8 >= 215.10`, `c16 >= 282.14`, `c24 >= 330.81`, `c32 >= 375.52 tok/s`).
   - Zero regression on `1221` gains (`32K..1M` prefill `14.0k..15.2k tok/s`, `131K` stall decode p90 `~0.34 s`, `== grid` `~17.88 ms`, `single-stream c1` `~90+ tok/s`, `code-c32` `~1,511 tok/s`, 4 co-served endpoints `stock` / `weightless` / `lite` / `ultra`).
