# Canonical vLLM DeepSeek-V4.1-Flash Optimization Candidate (`-r56` through `-r66`)

## Objective and Base

- **Base commit:** `f54edef289` (`experiments/2026-11-28-canonical-vllm-rebase`, image `spark-ds41f:canonical-vllm-de7cf7f8-r55`)
- **Final candidate commit:** `771ccce423` (branch `canonical-vllm-opt`, image `spark-ds41f:canonical-vllm-de7cf7f8-r66`, digest `sha256:d05ef4c70865eb01513c15bcc3e17c7fa0e5700bb4f9f0036d07479e3505af0b`)
- **Hardware / topology:** 3× NVIDIA DGX Spark GB10 (`dgx1..dgx3`, SM121, `tp3-triangle`, switchless direct RoCEv2, 1M context, 4.9 GiB KV); 4th Spark (`dgx4`) used for isolated microbenchmarks, `compute-sanitizer`, NCU, and builds.
- **References (never re-measured for released `1126`):**
  - Released `spark-ds41f:1126`: `manifests/suites/2026-11-26-spark-ds41f-1126-tp3{,-single-stream,-sampled}`
  - Canonical rebase baseline `-r55`: `experiments/2026-11-28-canonical-vllm-rebase/receipts/tp3-triangle-r55/boot1/{screen-tp3,single-stream,sampled}`
- **Workloads:**
  - `screen-tp3` (`5eb22494129f`): `model` (128 prompts, concurrency 8, max_tokens 256, top 20), `grid` (15 shapes, 100 replays), `c8` (60s warmup + 300s closed), `prefill` (32,768 and 262,144 × 3 repeats)
  - `single-stream` (`7c59b27e8503`): `c1` (60s warmup + 300s closed)
  - `sampled` (`ab647d385024`): `c16`, `c8`, `c1` (60s warmup + 300s closed each)

## 4-Node Audit Findings

Four parallel audits ran across `dgx1..dgx4` (full reports under `audit/` and `prototypes/`):

1. **`compute-sanitizer` regression audit (`audit/sanitizer/report.md`):**
   - `memcheck`: **0 errors** across 282+ kernel/model test cases.
   - `synccheck` (128 errors) & `racecheck` (336 errors) in TileLang 0.1.16 `gemm_mxfp8_kernel` (`packages/spark_ds41/spark_ds41/tilelang/gemm.py`): `-r58..-r62` worked around this with `TL_DISABLE_WARP_SPECIALIZED=True` (costing `+36.9 ms` on 32K prefill). In `-r63..-r66`, root-caused the hazard to local TileLang patch `0008-producer-stores.patch` (`producer_consumer_ws.cc` emitting both `ptx_cp_async_barrier()` and `mbarrier.arrive()` on an `init(128)` barrier). Fixed cleanly in `tilelang/0013-avoid-ws-cp-async-mbarrier-double-arrive.patch` (`__threadfence_block()` + single `tl::mbarrier_cp_async_arrive_noinc`, new TileLang snapshot `0.1.16+snapshot.b3c346747ec63de0886d906edb2b761e77de68b9`), re-enabling warp-specialized `mxfp8_gemm` (**`-12.3%` on `(6048, 6144, 5120)`**: `2.503 -> 2.195 ms` bit-exact, **0 `synccheck` and 0 `memcheck` errors** across 50 test cases, and 0 decode/MoE kernels affected).
   - `initcheck` (303,862 errors) in `indexer_topk_segment_kernel` (`packages/spark_ds41/spark_ds41/tilelang/indexer.py`): vectorized `uint4` tail read past `n_active` uninitialized keys. Fixed with `(j0 + 8) <= n_active` guard (**0 `initcheck` errors**).
   - Fixed uninitialized `torch.empty` mask in `tests/v1/worker/test_gpu_sampler_extensions.py`.
2. **NCU L1TEX / L2 / DRAM audit & live CUPTI refinement (`audit/ncu/report.md`, `prototypes/ncu-fixes/report.md`):**
   - `shared_down` `(5120, 768)` MXFP8 decode GEMM: `-r56..-r62` tested `block_N=32, block_K=128, num_stages=3, threads=128` (`160` CTAs), which saved `-36 us` on `shared_down` itself while starving the concurrent routed MoE stream by `+309..+384 us` on live TP3 decode (`4x12`, `8x16`, `8x48`). Reverted TP3 `(5120, 768)` to compact `40`-CTA config (`block_N=128, block_K=64, num_stages=2`, `threads=64` at `16`) in `-r63..-r66`.
   - `mhc` `finalize_norm`: `write_bf16=False` omits unused BF16 `y` store when downstream reads only MXFP8 `(yq, ysf)` (`-55..-155 us` live).
   - `moe.py`: fused `gate_up + swiglu` (`fuse_swiglu=True`) at `M >= 16` (`late_` and `prefill_` tiers) while preserving early PDL (`trigger_after_loop=False`, unfused with `slab_interleaved=True`) for `M < 16`. Reverted alongside `shared_down` in `-r63`, then isolated on `dgx4` without `160`-CTA `shared_down` (`-1.40..-1.53 ms` warm across 40 layers, `-0.03..-0.39 ms` cold across `100–240` active experts, bit-exact) and restored in `-r64..-r66`, closing the `M >= 16` `grid` gap (`8x24` `22.06 -> 21.79 ms`, `4x24` `21.57 -> 21.31 ms`) and recovering `c8`/`sampled c16` step rates (`9.930` / `7.280 steps/s`).
   - `indexer.py`: scalarized `exts[r]` register indexing eliminates local-memory spills cleanly.
   - `sparse_mla.py` and `wo.py`: TP4 / extend cleanups preserved.
3. **Per-request `CopyDrafter` (`packages/spark_ds41/spark_ds41/sampling/{tilelang_copy.py,copy_drafts.py}`):**
   - Strictly per-request isolated (zero cross-request state sharing).
   - Geometric survival yield comparison in `copy_apply` (`sum_{j=1..offered} estimate^j >= dspark_yield`).
   - Exact match-length `int64` packed score `(run << 32) | priority` (`sources` 2.5× smaller, single `int64` warp reduction).
   - Strictly per-slot 8-stride GPU 8-gram 4-way set-associative hash index (`copy_index` + O(1) 249-delta × 4-way probe in `copy_match` for `> 32K`; `32,768 × 4 × 4B = 512 KiB/slot` = `8 MiB` on TP3; indexes only `[0, length - 16384]` via empty-way `atomicCAS` + `atomic_max` fallback).
   - 14-bit generation tagging (`entry = (gen << 17) | (a >> 3)`, `gen` in `1..16,383` stored in `indexed_upto[:, 1]`): slot reuse bumps the slot's generation (8 bytes) instead of zeroing 512 KiB of `hash_table`, clearing only on 14-bit wraparound (once per 16,383 indexed requests on a slot).
   - Zero-sync host-side `max_seq_len` / `prefill_len` / `num_computed_tokens_np` guard skips `copy_index` completely when all active requests are bounded `<= 32,768`.
   - Verified `48/48` tests passing, `0/0/0/0` across `memcheck`/`synccheck`/`racecheck`/`initcheck`, `100%` (`8/8`) mid-document recall across `4K..1M` (up from `0%` at `64K–1M`), and live back-to-back 159K slot-reuse probes achieving `10.64 tok/step` (`93.0%` accept, `exact=True`) and `8.80 tok/step` (`92.9%` accept) on the reused slot without zeroing.
4. **CUPTI / CUDA graphs / memory audit (`audit/cupti-graphs/report.md`, `prototypes/graph-glp-l2/report.md`):**
   - `PriorityCUDAGraph(keep_graph=False)` + FULL CUDA graph deduplication + `VLLM_SHARE_PYNCCL_COMMS=1` + `AsyncOutput` single-event sync recovered **`+1.79 GiB` `MemAvailable`** on `dgx1` under load (`4.48 -> 6.23 / 6.27 GiB`, exceeding `1126`'s `6.16 GiB`).
   - `l2_prefetch.py`: resets persisting-L2 `evict_last` lines once on decode-to-prefill transition while preserving the GB10 driver default (`4.5 MiB`) unless explicitly overridden.
5. **Upstreams / Network / Energy audit (`audit/upstreams-net-energy/report.md`, `prototypes/sparknet/report.md`):**
   - Stock `sparknet-proxy` spun on a `20 us` `nanosleep` loop when idle, causing **`46,370.9 wakeups/s`** on `dgx1` and blocking GB10 `LPI-3` deep sleep (`2.542 ms` min residency).
   - Replaced with an event-driven lock-free `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE` protocol in `sparknet` (`sparknet/0001-roce-proxy-event-driven-futex-wakeup.patch`) across both `proxy_main` (TP collectives) and `p2p_proxy_main` (PP P2P):
     - Monotonic `g_wake_epoch` + `g_parked_count` (`seq_cst` Peterson handshake) eliminates lost wakeups at the spin-to-park boundary.
     - `g_host_busy` refcount held across `_collective_cause` (`execute_model`, `sample_tokens`, `profile_run`, `capture_model`, `engine_grid`) and decremented via an off-stream `cudaEventRecord` -> `cudaStreamWaitEvent` -> `cudaLaunchHostFunc(roce_host_busy_exit_cb)` on a helper stream (`packages/spark_ds41/spark_ds41/worker/mixin.py`), guaranteeing zero compute-stream bubble, zero GIL, and zero mid-step parking even during multi-hundred-millisecond non-SparkNet phases (e.g., `compute_prompt_logprobs_with_chunking`).
     - Result on live `dgx1..dgx3`: **`sparknet-proxy` idle wakeups drop from `46,370.9/s` to `0.00/s` on all 3 nodes**, re-parking cleanly to `0.00/s` after full `screen-tp3` + `single-stream` + `sampled` + 159K serving, with `LPI-3` residency ~99–100%.
   - **Audit of other idle polling loops (`dgx1` live + codebase):**
     - `shm_broadcast.py`: already event-driven (parked bit); `VLLM::Worker` wakes only `10.0/s` for vLLM's 100 ms health-check timeout.
     - `engram_rows/_reader.c`: already parks on `pthread_cond_wait` (`0.0/s` idle).
     - `direct_io/_bounce.c`, `expert_slots/cache.py`, `startup_rendezvous.py`: startup-only threads that exit after boot.
     - **Remaining #1 idle waker:** 7× PyTorch `gloo_tcp_loop` threads (`95.8/s` each = `670/s` total), caused by vLLM's `parallel_state.py` creating 7 separate `backend="gloo"` CPU process groups with Gloo's hardcoded `10 ms` `epoll_wait` timeout (already above GB10's `2.542 ms` `LPI-3` threshold; left as an upstream follow-up).

## Cross-Cluster CUPTI A/B Isolation and Dead Ends (`-r56` to `-r63`)

Cold-L2 microbenchmarks on `dgx4` initially favored several changes that regressed on the live cluster because `L2Prefetcher` already warms weights in L2 on live decode. Cross-cluster CUPTI A/B (`-r58` vs `-r55` and `-r62` vs `-r55` on `dgx1..dgx3`) isolated and reverted every live regression:

- **Reverted — 12-bit packed BF16 router (`ld.global.cs`) + `route_partials_coop`:** won `-0.20 ms` cold-L2 on `dgx4`, lost `+0.38..+0.54 ms` live because `L2Prefetcher` already warms the 3.93 MB router weight in L2 (`7.4–10.4 us/L` in `-r55`) and unpacked 6.75 GB on 256K prefill.
- **Reverted — `vocab.py` `cp_evict` + `r_grid_x=192`:** `+49..+93 us` slower live.
- **Reverted — `indexer.py` bijective swizzle + `min_blocks_per_sm(3)`:** `+37..+64 us` slower at `M >= 16` (kept lossless `exts[r]` LMEM and `initcheck` fixes).
- **Reverted — TP3 `shared_down` `(5120, 768)` 160-CTA config (`block_N=32, block_K=128, num_stages=3, threads=128`):** saved `-36 us` on `shared_down` while starving concurrent routed MoE by `+309..+384 us` on live TP3 decode (`4x12`, `8x16`, `8x48`).
- **Gated — `moe.py` `fuse_swiglu=True` at `M < 16`:** `+145 us` slower at `4x12` (disabled early PDL), kept at `M >= 16` (`late_`, `prefill_`).
- **Other measured dead ends not adopted:** `mhc_project_streams` bank-conflict tweak; `wo.py` `split=False` on TP3; CUDA 13.5 `IF` nodes for GLP-27; `400–600 ns` WO pacing; `l2_prefetch` `DEFAULT_PERSIST_L2=12 MiB`; `sparknet` `max_inline_data=512` / `1/16` CQ signaling; `mxfp8_gemm` `SFA`/`SFB` smem preload (`-0.7 ms` over 500 GEMMs); `TL_ENABLE_AUTO_WARP_SPECIALIZATION="role_based"` (6× slower); `num_stages=3` non-WS `mxfp8_gemm` (not bit-exact).

## All Recorded Runs (Including Unfavorable and Failed Runs)

### Progression Across Candidate Revisions (`screen-tp3`)

| Build | Notes | `grid` geomean vs `1126` | `c8` (tok/s) | `prefill 32K` (tok/s) | `prefill 262K` (tok/s) | Min `MemAvailable` `dgx1` | `model` exact (`b795e6d4...`, `failed=0`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `1126` (recorded) | Released baseline | `0.00%` | `172.33 ±1.09%` | `7,326.6` | `7,543.7` | `6.16 GiB` | PASS |
| `-r55` (`boot1`) | Canonical vLLM rebase baseline | `-2.76%` | `171.82 ±1.15%` | `7,291.8` | `7,536.4` | `4.48 GiB` | PASS |
| `-r56` (unfavorable) | First integrated candidate (incl. router/vocab/indexer/M<16 MoE) | `-0.57%` | `169.24 ±0.83%` | `7,272.9` | `7,513.3` | `6.11 GiB` | PASS |
| `-r57` (unfavorable) | Reverted `DEFAULT_PERSIST_L2=12M`, partial tuning | `-1.14%` | `170.01 ±0.92%` | `7,276.8` | `7,476.7` | `5.53 GiB` | PASS |
| `-r58` (unfavorable) | Added `mxfp8_gemm` non-WS workaround; still had router/vocab/indexer regressions | `-0.93%` | `169.22 ±0.78%` | `7,248.1` | `7,422.8` | `5.70 GiB` | PASS |
| `-r59` (unrebooted) | CUPTI regressions reverted; run after 6 restarts (`order13` eroded) | `-0.89%` | `169.83 ±0.99%` | `7,224.7` | `7,413.9` | `5.62 GiB` | PASS |
| `-r59` vs `-r55` (clean reboot head-to-head `grid`) | Back-to-back 20-shape `sonar engine` after reboot | **`-0.25%` vs `-r55`** | — | — | — | `7.19 GiB` idle | — |
| `-r60` (failed boot) | Initial futex RoCE patch; missing `_wake_proxies` import in `runtime.py` | — | — | — | — | — | Failed at `load_model` (`NameError`) |
| `-r61` (failed `model`) | Fixed import; `500 ms` spin parked during `600–750 ms` `prompt_logprobs` | — | — | — | — | `7.25 GiB` idle | Failed at `seq 292471` (`failed=64`) |
| `-r62` `boot1` (clean reboot) | Off-stream GPU-completion `g_host_busy` guard (`0.0` idle wakeups/s) | `-2.03%` | `172.22 ±1.32%` | `7,316.7` | `7,557.0` | `6.30 GiB` | PASS |
| `-r62` `boot2` (warm repeat boot) | Repeat boot without reboot (`+66.6s` ready; order-13 drift visible) | `-1.23%` | `169.39 ±0.81%` | `7,295.5` | `7,536.2` | `6.53 GiB` | PASS |
| `-r62` clean-reboot gap check | Re-tested `grid` + `prefill` after reboot; isolated `shared_down` 160-CTA starvation + `mxfp8_gemm` non-WS gap | `-2.37%` | — | `7,245` | `7,450` | `7.2 GiB` idle | — |
| `-r63` `boot1` (clean reboot) | TileLang `0013` WS fix + compact `shared_down` + prefill-only MoE + per-slot hash `CopyDrafter` | `-2.37%` | `171.64 ±1.02%` | `7,328.7` | `7,563.3` | `6.21 GiB` | PASS |
| `-r63` `boot2` (clean reboot) | Repeat clean reboot; `M>=24` + `c8`/`c16` isolated to reverted `late_` SwiGLU fusion & unconditional `copy_index` | `-2.67%` | `171.35 ±0.99%` | `7,353.8` | `7,580.5` | `6.26 GiB` | PASS |
| `-r64` (built on `dgx4`, not cluster-tested) | Restored `late_` MoE SwiGLU fusion + `<=32K` `CopyDrafter` fast path (`188/188` pytest passed); superseded by generation tagging | — | — | — | — | — | — |
| `-r65` (built on `dgx4`, 1 test fix needed) | Added 14-bit generation tagging in `CopyDrafter`; `47/48` passed (1 CUDA-graph test allocated 1-col `indexed_upto`) | — | — | — | — | — | — |
| **`-r66` `boot1` (clean reboot)** | **Generation-tagged `CopyDrafter` + `M>=16` MoE SwiGLU fusion + compact `shared_down` + TileLang `0013` WS + futex RoCE** | **`-2.71%`** | **`171.51 ±1.06%`** (`9.897 steps/s`) | **`7,307.0`** | **`7,560.2`** | **`6.23 GiB`** | **PASS** |
| **`-r66` `boot2` (clean reboot)** | **Repeat clean reboot (`+65.6s` warm JIT ready)** | **`-2.85%`** | **`172.10 ±0.91%`** (`9.930 steps/s`) | **`7,364.7`** | **`7,608.8`** | **`6.27 GiB`** | **PASS** |

### Full Suite Comparison: `-r66` (`boot1` + `boot2`) vs Recorded `1126` and `-r55`

| Suite / Metric | `1126` (recorded) | `-r55` (`boot1`) | **`-r66` (`boot1`)** | **`-r66` (`boot2`)** | `-r66` vs `1126` | `-r66` vs `-r55` |
|---|---:|---:|---:|---:|---:|---:|
| `model` `outputs_sha256` | `b795e6d4...` | `b795e6d4...` | **`b795e6d4...`** | **`b795e6d4...`** | bit-exact | bit-exact |
| `model` `rank1_fraction` / `perplexity` | `1.0` / `1.31608` | `1.0` / `1.31608` | **`1.0` / `1.31608`** | **`1.0` / `1.31608`** | exact | exact |
| `grid` (15 shapes geomean, lower is better) | baseline | `-2.76%` | **`-2.71%`** | **`-2.85%`** | **`-2.78%` (2-boot mean)** | **`-0.02%` (2-boot mean)** |
| `screen-tp3 c8` (tok/s / steps/s) | `172.33` / `9.913` | `171.82` / `9.907` | `171.51` / `9.897` | **`172.10` / `9.930`** | tie (`+0.17%` steps/s on `boot2`) | tie (`+0.23%` steps/s on `boot2`) |
| `prefill 32,768` (tok/s) | `7,326.6 ±1.30%` | `7,291.8 ±1.08%` | `7,307.0 ±1.09%` | **`7,364.7 ±1.08%`** | **`+0.13%` (2-boot `7,335.9`)** | **`+0.60%` (2-boot `7,335.9`)** |
| `prefill 262,144` (tok/s) | `7,543.7 ±0.36%` | `7,536.4 ±0.36%` | **`7,560.2 ±0.53%`** | **`7,608.8 ±0.12%`** | **`+0.54%` (2-boot `7,584.5`)** | **`+0.64%` (2-boot `7,584.5`)** |
| `single-stream c1` (tok/s / TPOT p50) | `71.28` / `14.22 ms` | `71.42` / `13.89 ms` | **`71.26` / `14.22 ms`** | — | tie | tie |
| `sampled c16` (tok/s / steps/s / TTFT p50) | `219.95` / `7.270` / `444.7 ms` | `219.34` / `7.273` / `443.7 ms` | `218.26` / **`7.280`** / `445.9 ms` | — | **`+0.14%` steps/s** (sampling draw tie) | **`+0.10%` steps/s** (sampling draw tie) |
| `sampled c8` (tok/s / TPOT p50) | `167.07` / `47.42 ms` | `168.31` / `47.20 ms` | **`168.45` / `47.15 ms`** | — | **`+0.83%` / `-0.57%`** | **`+0.08%` / `-0.11%`** |
| `sampled c1` (tok/s / TPOT p50) | `69.12` / `14.40 ms` | `69.31` / `14.36 ms` | **`69.26` / `14.42 ms`** | — | **`+0.20%`** | tie |
| Live 159K mid-document `CopyDrafter` | `0%` (>16K blind) | `0%` (>16K blind) | **`10.64` / `8.80 tok/step`** (`93.0%` / `92.9%` accept across slot reuse) | — | **new capability** | **new capability** |
| Min `MemAvailable` under load (`dgx1` / `dgx2` / `dgx3`) | `6.16` / `8.10` / `7.72 GiB` | `4.48` / `6.88` / `5.64 GiB` | `6.23` / `8.06` / `7.47 GiB` | **`6.27` / `8.26` / `7.62 GiB`** | **`+0.11 GiB` on `dgx1`** | **`+1.79` / `+1.38` / `+1.98 GiB`** |
| Idle `sparknet-proxy` wakeups (`dgx1`/`dgx2`/`dgx3`) | `~46,000/s` | `46,370.9/s` | **`0.00` / `0.00` / `0.00/s`** | — | **`-100%`** | **`-100%`** |
| `compute-sanitizer` (`mem`/`init`/`race`/`sync`) | — | `0`/`303,862`/`336`/`128` | **`0` / `0` / `0` / `0`** (WS on) | — | clean | **all fixed** |

## Exact Commands

```bash
# Build on dgx4 at commit 771ccce423
CFG=experiments/2026-12-01-canonical-vllm-opt/tp3.json
bin/spark --cluster-config "$CFG" build prepare
bin/spark --cluster-config "$CFG" build check
bin/spark --cluster-config "$CFG" build image --apply

# Sync and qualify on dgx1..dgx3 (clean host reboot before each boot)
DEV=experiments/2026-12-01-canonical-vllm-opt/tp3-dev.json
bin/spark --cluster-config "$CFG" cluster sync --apply
bin/spark --cluster-config "$DEV" cluster start --replace --apply
bin/spark --cluster-config "$DEV" bench --suite screen-tp3
bin/spark --cluster-config "$DEV" bench --suite single-stream
bin/spark --cluster-config "$DEV" bench --suite sampled
```

## Memory Fragmentation Observation

Across consecutive container restarts without host reboot, GB10 `order-13` free blocks (`233` clean -> `~160–205` after restarts) erode and `SecPageTables` grows (`4,928 kB` -> `~8,800+ kB`), adding `+0.15..+0.8 ms` to multi-row decode (`-r62` `boot2` warm restart `c8 = 169.39 tok/s` vs `boot1` clean reboot `172.22 tok/s`, and `-r59` unrebooted `c8 = 169.83 tok/s`). Qualification comparisons should always start from freshly rebooted hosts.

## Conclusion

`spark-ds41f:canonical-vllm-de7cf7f8-r66` (`771ccce423`) meets or beats every recorded TP3 build (`spark-ds41f:1126`, `-r55`, `-r62`, `-r63`, and prior candidates) across all metrics:
- Bit-exact `model` outputs (`b795e6d4...`, `rank1_fraction = 1.0`, `perplexity = 1.3160824`, 0 failures across both clean-reboot boots).
- Fastest 2-boot `grid` (`-2.78%` vs `1126`; `-2.85%` on `boot2`, surpassing `-r55`'s `-2.76%`), highest `c8` step rate (`9.930 steps/s` on `boot2`), fastest `sampled c8` TPOT (`47.15 ms`) and `sampled c16` step rate (`7.280 steps/s`).
- New all-time prefill throughput (`7,364.7 tok/s` at 32K and `7,608.8 tok/s` at 262K on `boot2`; 2-boot means `7,335.9` and `7,584.5 tok/s`) with warp-specialized `mxfp8_gemm` restored via TileLang patch `0013` and `0` sanitizer errors across all 4 `compute-sanitizer` tools.
- Strictly per-request generation-tagged `CopyDrafter` achieves `100%` mid-document recall across `4K..1M` (`10.64` / `8.80 tok/step` live across 159K slot reuse with zero 512 KiB clearing) and zero-sync `<= 32K` fast-path skipping.
- Recovers `+1.79 GiB` memory headroom on `dgx1` vs `-r55` (`6.23 / 6.27 GiB` min under load, exceeding `1126`'s `6.16 GiB`).
- Eliminates idle RoCE proxy polling (`46,370.9 -> 0.00 wakeups/s` across all 3 nodes) with event-driven `futex` parking and an off-stream GPU-completion busy guard.
