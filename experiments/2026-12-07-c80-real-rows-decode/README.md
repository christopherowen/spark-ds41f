# Address `real_rows=True` decode slowdown, TP3 `0-ULP` parity, and non-driver RoCE spin-lease lifetime in `candidate-80`

- **Date:** 2026-12-07
- **Base commit:** `49a45af08eb36b71ef27bd92a6ec289063cc3431` (`origin/candidate-80`, `spark-ds41f:candidate-80-r27`)
- **Reference baselines:**
  - `manifests/suites/2026-11-26-spark-ds41f-1126-tp3` (`spark-ds41f:1126` on `tp3-triangle`)
  - `manifests/baselines/2026-11-20-spark-ds41f-1120.json` (`spark-ds41f:1120` on switched 4 KiB hosts)
  - `results/private/suites/c79-tp3-triangle/c79-b2` (same-session `candidate-79` on `dgx1..dgx3`)
- **Cluster:** `dgx1`, `dgx2`, `dgx3` (`tp3-triangle` / `tp3-dev.json`, `64 KiB` kernel `7.0.0-1019-nvidia-64k`)

## Recorded `candidate-80-r27` Boot 1 (`c80-r27-b1`) results and diagnosed findings

Commands executed on `dgx1`:
```bash
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite release-tp3 \
  --output results/private/suites/c80-r27-tp3-triangle/c80-r27-b1 \
  --label c80-r27-b1 \
  --against manifests/suites/2026-11-26-spark-ds41f-1126-tp3
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite single-stream \
  --output results/private/suites/c80-r27-tp3-triangle-single-stream/c80-r27-b1 \
  --label c80-r27-b1
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite sampled \
  --output results/private/suites/c80-r27-tp3-triangle-sampled/c80-r27-b1 \
  --label c80-r27-b1
```

### `c80-r27-b1` summary (`c79-b2 -> c80-r27-b1` on same-session hosts, and vs `1126-tp3`)

- **`single-stream` (`c1`, `c79-b2 -> c80-r27-b1`):** `output tok/s` `70.443 -> 70.750` (`+0.44%`), `decode tok/s, paired` `69.902 -> 70.442` (`+0.48% ± 0.24%`, `better`).
- **`grid` (`real_rows=False`, 15 shapes):** `-0.41% ± 0.07%` `better` vs `c79-b2`, and `-2.59% ± 0.06%` `better` vs `1126-tp3` (`15/15` shapes `better`).
- **`poisson` (`c79-b2 -> c80-r27-b1`):** `decode tok/s, paired` `+0.48% ± 0.46%` `better`, `TTFT p99` `-6.83%` `better`.
- **`stall-3 / stall-6 / stall-7` (vs `1126-tp3`):** `decode step p90` `-5.37% / -5.26% / -5.19%` `better`; `prefill 131K under decode` `+1.43% / +3.99% / +3.84%` `better`.
- **Unfavorable / failing findings in `c80-r27-b1`:**
  1. **`model` parity vs `c79-b2`:** `237/256` greedy identical (`94.87%` exact `0.000000` logprob across 65,536 tokens, `perplexity 1.31373 -> 1.31427`) — caused by `placement.py` rotating non-zero `(3, 3, 2)` attention shards on `TP3`, permuting BF16 `all_reduce` summation order while doubling per-rank MLA/WO kernel shapes.
  2. **`c8` (`169.77 -> 169.30 tok/s`, `-0.33%`) and `prefill 1,000,000` (`7,074.2 -> 7,052.3 tok/s`, `-0.31%`):**
     - `cpu_affinity.py` treated unset `VLLM_ROCE_AUX_EFFICIENCY_CORES` as enabled, pinning 50+ worker auxiliary/OpenMP/CUDA-event threads onto `CPUs 0-4` on top of `NCCL_PROXY_CPUSET="0-4"`.
     - `indexer_score_v41<3>` (active only when `real_rows=True`, since `real_rows=False` sets `Lengths=0` and exits at `cta * 64 >= max_ext`) spilled `B_reg[3][2][16]` to LMEM DRAM under CUDA 13.5 (`3,372` LMEM sectors/layer at `4K` up to `37.24 MB/layer` = `298 MB/step` across 8 source layers at `256K`) and incurred 4-way write / 2-way read SMEM bank conflicts on `contrib_bf16`.
     - Across multi-TP shapes (`TP4..TP8`, `PP2-*`, `TP1..TP2`) and 4 KiB kernels, `_preallocate_contiguous_cuda_pool` allocated an oversized initial segment and then destroyed/reallocated it inside the unprivileged container (`_resize_contiguous_cuda_pool_for_model`), undoing host-side `nr_hugepages` compaction and fragmenting high-order physical contiguity on random routed-MoE reads (`real_rows=True`).
  3. **`sampled` `c8` timeout (`sequence 6230167`):** `c16` completed (`214.63 tok/s`), and `c8` hit a simultaneous 3-rank RoCE collective timeout (`10.000 s`) at window 10 (`RoCE collective on rank 0 saw nothing from rank 1, HCA 0 ... at sequence 6230167`). Root cause: `WorkerProc` only calls `handle_output` on `output_rank == 0`, so non-driver TP ranks (`rank 1..2`) immediately discarded `_RoceCheckedAsyncOutput`, firing `weakref.finalize(..., spin_exit)` on the CPU while `> 25 ms` (`SPARKNET_ROCE_IDLE_SPIN_MS=25`) of GPU prefill + pipelined graphed decode/drafter collectives were still queued on `main_stream`, allowing `sparknet-proxy` on `rank 1` to park on `futex_wait_private(..., NULL)` ahead of graphed `sequence 6230167`.

## Changes in `candidate-80-r28`

1. **`tilelang/indexer.py` (`0-ULP` bit-exact `real_rows=True` bank-conflict & register reduction):**
   - Widen `contrib` SMEM stride from `32` to `40` `bf16` (`20` 32-bit words, `[64, 40]` `float32`) with `((p_row >> 3) & 3)` swizzle across `__tl_score_rows_dense_fast`, `__tl_score_row_candidates_fast`, and `_build_score_blockmax_header`, and vectorize `__tl_score_row_candidates_fast` reduction with 32-bit `c_pair` loads + remove dead `float2 w_reg[2]`.
   - `cuobjdump --dump-resource-usage` on SM121 (`dgx3`): keeping compile-time `B_reg[R][2][16]` with the `40`-`bf16` swizzle reduces `indexer_score_v41<3>` from `REG:156 STACK:0` to `REG:144 STACK:0` (`-12` regs/thread, zero LMEM stack, `1-way` bank-conflict-free SMEM writes and reads, `0-ULP` `torch.equal` verified at `4K / 64K / 256K`) and `indexer_score_blockmax_v41<4>` from `REG:164 STACK:0` to `REG:160 STACK:0` (whereas runtime-pointer `Q_shared` staging in `-r28` forced `REG:175 STACK:80` and measured `+30%..+35%` slower in standalone SM121 microbenchmark, so `-r29` retains `B_reg[R][2][16]` with the `40`-stride swizzle).
2. **`worker/mixin.py`, `sampling/gpu_sink.py`, `vllm/0018`:**
   - Release the coalesced per-step `"spin"` RoCE busy lease strictly in GPU stream order via one tail `_roce_busy_exit_on_stream` at the end of `sample_tokens` (after `speculator.propose()`) across all TP ranks (`64`-event ring), removing host/GC `spin_exit` from `_RoceCheckedAsyncOutput` and bumping `AsyncOutputRing` and `SinkSampler` ring sizes to `8`.
   - Pre-size `_preallocate_contiguous_cuda_pool` upfront from `hf_text_config` / `parallel_config` / `engram_config` so `TP1..TP8` and `PP2-*` allocate their target post-compaction contiguous pool once without destructive in-container evacuation/resize, and run `_try_thp_buddy_defrag` on 4 KiB kernels when `>= 2 MiB` buddy blocks fall short of `pool_bytes`.
3. **`worker/cpu_affinity.py`:**
   - Require explicit `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` before parking worker auxiliary threads onto `NCCL_PROXY_CPUSET` (`0-4`), keeping `0-4` dedicated to NCCL RoCE proxy threads and `5-9` dedicated to worker auxiliary / `engram-reader` threads on `tp3/4/5` and `pp2-*` while preserving `tp6/7/8-switched` efficiency-core parking.
4. **`model/placement.py`:**
   - Return identity placement whenever no rank has a `0`-head attention shard and MoE shards are uniform (`TP1..TP4`), restoring `100%` `0-ULP` bit-exact `TP3` parity (`256/256` greedy, `perplexity = 1.31373`) and single-shape per-rank attention I-cache while keeping full water-filling placement on `TP5..TP8`.
5. **`scheduler/burst.py`, `vllm/0014`:**
   - Stamp `idle_burst_size` on `EngineCoreRequest` frames in `IdleBurstCoalescer.flush()` so `drain_idle_burst_queue` exits with `0.000 ms` trailing wait once `idle_admitted >= expected_burst_size`.
6. **`spec_decode/acceptance_estimator.py`:**
   - Back `[slope, intercepts]` with a 32-byte contiguous FP32 buffer and synchronize rank 0's refitted parameters across `get_tp_group()` once every `REFIT_INTERVAL = 100` steps.

## Recorded `candidate-80-r30` Boot 1 (`c80-r30-b1`) results (`d65457ca008b`)

Commands executed on `dgx1`:
```bash
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite release-tp3 \
  --output results/private/suites/c80-r30-tp3-triangle/c80-r30-b1 \
  --label c80-r30-b1 \
  --against manifests/suites/2026-11-26-spark-ds41f-1126-tp3
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite single-stream \
  --output results/private/suites/c80-r30-tp3-triangle-single-stream/c80-r30-b1 \
  --label c80-r30-b1
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite sampled \
  --output results/private/suites/c80-r30-tp3-triangle-sampled/c80-r30-b1 \
  --label c80-r30-b1
```

### `c80-r30-b1` summary (`c79-b2 -> c80-r30-b1` on same-session hosts, and vs `1126-tp3`)

- **`model` parity vs `c79-b2`:** **`256/256` greedy identical** (`outputs_sha256: 4ce8fcf84506db624870e8df25b04991b35805cc974ba9d201e60d7727eb22e2`), `100.00%` identical teacher-forced distributions, `KL = 0.000e+00`, `perplexity = 1.31373 -> 1.31373`, `generate_s = 387.32 s` (vs `388.31 s` on `-r27`).
- **`single-stream` (`c1`, vs `c79-b2`):** `70.28 ± 3.80% tok/s`, **`decode tok/s, paired: 69.902 -> 70.057 (+0.18% ± 0.11%, better)`**, `TPOT p50: 14.087 -> 13.941 ms (-1.04%)`, `failed: []`.
- **`sampled` (`c16 / c8 / c1`, vs `c79-b2`):** **`failed: []` across all 3 steps** (`c16 = 215.79 ± 0.96%`, `c8 = 165.65 ± 1.17%`, `c1 = 68.34 ± 3.25% tok/s`, every CI metric `same` vs `c79-b2`, **`0` RoCE timeouts** — confirming `-r30`'s stream-ordered tail `_roce_busy_exit_on_stream` eliminated `-r27`'s `sampled c8` `sequence 6230167` timeout).
- **`c8` / `c4` / `poisson`:**
  - `c8`: `169.39 ± 1.18% tok/s` (`same` vs `c79-b2` `169.77`; **`TTFT paired -0.28% ± 0.13%, better`** vs `c79-b2`; `+0.97 tok/s` faster than `-r27`).
  - `c4`: `131.39 ± 1.42% tok/s` (`same` vs `c79-b2` `131.66`; `+0.70 tok/s` faster than `-r27`).
  - `poisson`: `119.59 ± 20.05% tok/s` (`same` vs both `c79-b2` `119.58` and `1126-tp3` `119.62`, `goodput = 0.460 req/s`).
- **`stall-3 / stall-6 / stall-7` (vs `1126-tp3`):**
  - `stall-3`: `decode step p90 -5.35% ± 1.32% better`, `prefill 131K under decode +2.70% better`.
  - `stall-6`: `decode step mean -2.78% ± 2.08% better`, `decode step p90 -4.72% ± 0.41% better`, `prefill 131K under decode +3.06% ± 1.35% better`.
  - `stall-7`: `worst decode wait -3.89% ± 2.56% better`, `decode step mean -3.92% ± 0.99% better`, `decode step p90 -4.73% ± 0.59% better`, `prefill 131K under decode +3.64% ± 2.21% better`.
- **`prefill`:** `32K = 7,403` (`+0.54%` vs `c79-b2`, `+1.04%` vs `1126-tp3`), `131K = 7,578` (`+0.34%` vs `c79-b2`), `262K = 7,534` (`+0.37%` vs `c79-b2`), `524K = 7,369` (`+0.11%` vs `c79-b2`), `1M = 7,047 tok/s` (`same` vs `c79-b2` `7,074`).
- **Diagnostic findings during manual `sonar engine --real-rows` probe on `c80-r30-b1`:**
  1. `_real_context_pool_layout` divided `21,460` scheduler KV blocks evenly across all 19 KV groups (`1,129` blocks/group), failing at `1M` context where full-attention groups need `4,096` `256`-token scheduler blocks (`8,192` `128`-token or `32,768` `32`-token sub-blocks).
  2. `MultiprocExecutor.collective_rpc` (`vllm/v1/executor/multiproc_executor.py`) raised immediately upon reading `rank 0`'s `FAILURE` response without popping `rank 1..N-1`'s `response_mqs`, leaving stale `FAILURE` entries that desynchronized subsequent `unique_reply_rank=0` steps.

## Lazy Compiler Loading, Swizzle Guards, and Single-Variable GPU Screens on `dgx4` (`-r31`..`-r32`)

### Startup Compiler Isolation & Queue Draining (`candidate-80-r31`, `f8120b7a6d09`)

1. **`docker/Dockerfile` & `tilelang/l2_prefetch_base.py` & `sampling/tilelang_topk_topp.py`:**
   - Set `ENV TORCH_DISABLE_NATIVE_JIT=1` in `runtime-tilelang` so `torch._native` does not eagerly import `triton` (`502.4 MiB` `libtriton.so`) and `cutlass` (`173.9 MiB` `_cutlass_ir.so`).
   - Switch default `VLLM_L2_PREFETCH_KERNELS` to `"tilelang"` (`l2_prefetch_kernel.py`) and defer all `cutlass`/`cute`/`quack` imports inside `_compile_cute_launcher()`.
   - Remove top-level Triton sampler fallback import from `tilelang_topk_topp.py` and fix latent recursion in `_spark_topp_split_count`.
2. **`tilelang/indexer.py`:**
   - Add compile-time bijection assertions (`heads % 8 == 0 and heads <= 32` for the `40`-`bf16`-stride `contrib_bf16` swizzle and `segment % 32 == 0` / `entries % 32 == 0` for `_swizzle_key_idx`).
3. **`vllm/0019` (`MultiprocExecutor.collective_rpc`) & `spark_ds41f/cluster.py`:**
   - Drain all `response_mqs` across every worker rank before raising `first_error` in `MultiprocExecutor.collective_rpc`.
   - Extend pre-start host defragmentation with a 2-pass `hugepages-32768kB` (`32 MiB` `Order-13`) sweep on `4 KiB`-page kernels.

### Screen B on `dgx4` (GB10 SM121, 20 SMs) — Indexer Entry `mhc.finalize_norm` + `[32, 5120]` `weights_proj` & `aux_stream` Overlap

1. **Part A (`finalize_norm(write_bf16)` + 40-shard Tensor Core `bf16_gemm_splitk` vs fused SIMT `finalize_norm_with_head_weights`):**
   - `norm_T` (`write_bf16=True`) vs `norm_F` (`write_bf16=False`): `1.09 vs 1.12 us` (`M=2`), `1.36 vs 1.34 us` (`M=8`), `1.36 vs 1.34 us` (`M=16`), `2.00 vs 1.84 us` (`M=48`).
   - `sep_main` (`norm_T` + 40-shard Tensor Core `bf16_gemm_splitk`) vs `fused_w` (fused SIMT `finalize_norm` + 40-shard reduce): `2.76 vs 8.81 us` (`M=2`), `3.13 vs 9.01 us` (`M=8`), `3.38 vs 9.45 us` (`M=16`), `4.23 vs 10.45 us` (`M=32`, `1 ULP` diff), `4.63 vs 12.19 us` (`M=48`). Tensor Core MMA amortizes the `327 KiB` `[32, 5120]` weight across 16-row tiles and beats per-row SIMT fusion by `2.6x..3.2x`.
2. **Part B (Non-compressor Indexer decode front: `aux_stream` fork/join vs `main_stream` linear PDL):**
   - `M=2`: `aux_ovlp = 10.14 us` vs `main_pdl = 11.22 us` (`main_pdl` `+6.5 us/step` slower across 6 layers)
   - `M=4`: `aux_ovlp = 8.79 us` vs `main_pdl = 9.45 us` (`+4.0 us/step` slower)
   - `M=8`: `aux_ovlp = 8.53 us` vs `main_pdl = 8.98 us` (`+2.7 us/step` slower)
   - `M=12`: `aux_ovlp = 8.46 us` vs `main_pdl = 9.06 us` (`+3.6 us/step` slower)
   - `M=16`: `aux_ovlp = 8.22 us` vs `main_pdl = 8.65 us` (`+2.6 us/step` slower)
   - **Conclusion:** Existing `aux_stream` overlap (`rope(q) + weights_proj` concurrent with `indexer.wq_b` 64-CTA 3.2-wave tail) and `bf16_gemm_splitk` are already optimal and `0-ULP`; retained unchanged.

### Screen A on `dgx4` (GB10 SM121, 20 SMs) — Routed MoE SwiGLU Fusion & PDL Trigger Wave Rule (`candidate-80-r32`, `8c0ab92e6e41`)

1. **5-Arm Warm-Graph Parity Sweep (`TP3` `inter=768`, `TP4` `inter=576`, `TP6` `inter=384`, `TP8` `inter=320`, `M = 2..48`):**
   - Verified **`0-ULP` bit-exact equality (`torch.equal`)** across all 5 arms (`unfused_early`, `unfused_late`, `fused_late`, `fused_early`, `r58_mismatch`) and all 48 `(TP, M)` points.
   - `fused_early` (`fuse_swiglu=True, trigger_after_loop=False`) consistently trailed `fused_late` (`+120..+430 us` across 43 layers) because early trigger launches `down` CTAs into SM slots where they preload 2 K-tiles of `w2` and stall on `pdl.wait()`, starving `aux_stream` `shared_experts`.
2. **3-Layer Rotating Cold-L2 Validation (`48 MiB` L2 flush between graph replays, concurrent `aux_stream` `shared_experts`):**
   - **`TP3` (`inter = 768`, `72` `gate_up` CTAs/row = `3.6` waves/row on 20 SMs):**
     - `M = 2` (`7.2` waves): `unfused_early = 347.21 us` vs `fused_late = 347.48 us` (`unfused_early` wins)
     - `M = 3..6` (`10.8..21.6` waves): tie within `<= 0.06%` (`462.18 vs 461.98 us`, `843.12 vs 842.83 us`)
     - `M = 8` (`28.8` waves): `1080.66 vs 1078.88 us` (**`fused_late` `-76.6 us/step`**)
     - `M = 12` (`43.2` waves): `1616.58 vs 1612.62 us` (**`fused_late` `-170.4 us/step`**)
     - `M = 14` (`50.4` waves): `1815.72 vs 1810.66 us` (**`fused_late` `-217.6 us/step`**)
     - `M = 16` (`57.6` waves): `2013.82 vs 2002.60 us` (**`fused_late` `-482.5 us/step`**)
   - **`TP4` (`inter = 576`, `54` `gate_up` CTAs/row = `2.7` waves/row on 20 SMs):**
     - `M = 2, 3, 6` (`5.4..16.2` waves): `unfused_early` wins (`268.41 vs 268.65 us`, `354.61 vs 355.32 us`, `641.61 vs 642.04 us`)
     - `M = 8` (`21.6` waves): `822.27 vs 821.85 us` (`-18.3 us/step` tie)
     - `M = 12` (`32.4` waves): `1228.29 vs 1225.71 us` (**`fused_late` `-111.0 us/step`**)
     - `M = 14` (`37.8` waves): `1379.84 vs 1374.18 us` (**`fused_late` `-243.3 us/step`**)
     - `M = 16` (`43.2` waves): `1525.16 vs 1520.55 us` (**`fused_late` `-198.2 us/step`**)
   - **Adopted General Rule (`tilelang/moe.py`):**
     `late_trigger_rows(topk, intermediate, block_N, num_sms)` with `LATE_TRIGGER_WAVES = 28` (`ceil(28 * num_sms / (topk * ceil(2 * intermediate / block_N)))`), yielding `8` rows on `TP3` target (`c1` `M <= 6` stays `unfused_early`; `c4` `4x2=8, 4x3=12` switches to `fused_late`), `11` rows on `TP4` target, `12` on `TP5`, `16` on `TP6/TP7` and `TP3` DSpark drafter (`topk=3`), and `19` on `TP8` target (`0-ULP` bit-exact).

### Live Boot Verification of `candidate-80-r32` (`8c0ab92e6e41`) & `candidate-80-r33` (`0d4d8a5431c`) Fixes

- **`c80-r32` live boot (`dgx1..dgx3`, `86.92 s` wall, API ready `+76.3 s`):**
  - Confirmed `PID 1` (`APIServer`) and `PID 94` (`EngineCore`) have `0` `_cutlass_ir.so` mappings (`cutlass=False`), and `POST /reset_prefix_cache` returned `200 OK` immediately after a worker `ValueError` (verifying `vllm/0019` all-rank `collective_rpc` queue draining).
  - Uncovered two findings addressed in `candidate-80-r33` (`0d4d8a5431c`):
    1. `sonar engine --real-rows` at `1,048,576` tokens raised `ValueError: real_rows fill needs 1440 blocks > group 0 share 1433` because `SparkModelRunnerMixin` used `blocks_per_kv = [1] * num_groups` instead of `cache.shape[0] // num_blocks` (`lcm_block_size = 256` -> `bpk = 2` for `128`-token groups, `8` for `32`-token groups, `1` for `256`-token groups) and allocated full `8,192`-block histories to `SlidingWindowManager` (`_sliding_window_reach = 2048`) groups. Fixed in `runner/mixin.py` via `_group_blocks_per_kv()`, `_swa_real_context_geometry()` sliding-window recycling with preserved target-depth snapshots, and demand-weighted `_real_context_pool_layout()`.
    2. Purged preinstalled retired-backend wheels from `purelib` in `docker/Dockerfile` (`runtime-core-canonical`) and removed all remaining retired-backend code, patch stack, CLI/build/lab branches, unit tests, and active docs across the repository.
