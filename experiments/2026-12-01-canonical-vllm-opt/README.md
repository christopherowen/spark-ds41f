# Canonical vLLM DeepSeek-V4.1-Flash Optimization Candidate (`-r56` through `-r62`)

## Objective and Base

- **Base commit:** `f54edef289` (`experiments/2026-11-28-canonical-vllm-rebase`, image `spark-ds41f:canonical-vllm-de7cf7f8-r55`)
- **Final candidate commit:** `07b90fe3a8` (branch `canonical-vllm-opt`, image `spark-ds41f:canonical-vllm-de7cf7f8-r62`, digest `sha256:25b7075d58585c5737ae4602f8a6f712264b4bfd710812116d6222879ed28067`)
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
   - `synccheck` (128 errors) & `racecheck` (336 errors) in TileLang 0.1.16 `gemm_mxfp8_kernel` (`packages/spark_ds41/spark_ds41/tilelang/gemm.py`): TileLang's warp-specialized pipeline had an `mbarrier` / shared-memory hazard. Fixed by setting `TL_DISABLE_WARP_SPECIALIZED=True` on `mxfp8_gemm` (verified **0 `synccheck` and 0 `racecheck` errors**, thermal-matched prefill `2,697 us` vs `-r55` `2,694 us` on `dgx4`).
   - `initcheck` (303,862 errors) in `indexer_topk_segment_kernel` (`packages/spark_ds41/spark_ds41/tilelang/indexer.py`): vectorized `uint4` tail read past `n_active` uninitialized keys. Fixed with `(j0 + 8) <= n_active` guard (**0 `initcheck` errors**).
   - Fixed uninitialized `torch.empty` mask in `tests/v1/worker/test_gpu_sampler_extensions.py`.
2. **NCU L1TEX / L2 / DRAM audit (`audit/ncu/report.md`, `prototypes/ncu-fixes/report.md`):**
   - `shared_down` `(5120, 768)` MXFP8 decode GEMM: `block_N=32, block_K=128, num_stages=3, threads=128` (`-61..-500 us` live).
   - `mhc` `finalize_norm`: `write_bf16=False` omits unused BF16 `y` store when downstream reads only MXFP8 `(yq, ysf)` (`-55..-155 us` live).
   - `moe.py`: fused `gate_up + swiglu` (`fuse_swiglu=True`) wins `-128..-259 us` live at `M >= 16` (`late_` and `prefill_` tiers) while preserving early PDL (`trigger_after_loop=False`, unfused with `slab_interleaved=True`) for `M < 16` (`42/42` bit-exact MoE tests pass).
   - `indexer.py`: scalarized `exts[r]` register indexing eliminates local-memory spills cleanly.
   - `sparse_mla.py` and `wo.py`: TP4 / extend cleanups preserved.
3. **CUPTI / CUDA graphs / memory audit (`audit/cupti-graphs/report.md`, `prototypes/graph-glp-l2/report.md`):**
   - `PriorityCUDAGraph(keep_graph=False)` + FULL CUDA graph deduplication + `VLLM_SHARE_PYNCCL_COMMS=1` + `AsyncOutput` single-event sync recovered **`+1.82 GiB` `MemAvailable`** on `dgx1` under load (`4.48 -> 6.30 GiB`, exceeding `1126`'s `6.16 GiB`).
   - `l2_prefetch.py`: resets persisting-L2 `evict_last` lines once on decode-to-prefill transition while preserving the GB10 driver default (`4.5 MiB`) unless explicitly overridden.
4. **Upstreams / Network / Energy audit (`audit/upstreams-net-energy/report.md`, `prototypes/sparknet/report.md`):**
   - Stock `sparknet-proxy` spun on a `20 us` `nanosleep` loop when idle, causing **`46,370.9 wakeups/s`** on `dgx1` and blocking GB10 `LPI-3` deep sleep (`2.542 ms` min residency).
   - Replaced with an event-driven lock-free `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE` protocol in `sparknet` (`sparknet/0001-roce-proxy-event-driven-futex-wakeup.patch`) across both `proxy_main` (TP collectives) and `p2p_proxy_main` (PP P2P):
     - Monotonic `g_wake_epoch` + `g_parked_count` (`seq_cst` Peterson handshake) eliminates lost wakeups at the spin-to-park boundary.
     - `g_host_busy` refcount held across `_collective_cause` (`execute_model`, `sample_tokens`, `profile_run`, `capture_model`, `engine_grid`) and decremented via an off-stream `cudaEventRecord` -> `cudaStreamWaitEvent` -> `cudaLaunchHostFunc(roce_host_busy_exit_cb)` on a helper stream (`packages/spark_ds41/spark_ds41/worker/mixin.py`), guaranteeing zero compute-stream bubble, zero GIL, and zero mid-step parking even during multi-hundred-millisecond non-SparkNet phases (e.g., `compute_prompt_logprobs_with_chunking`).
     - Result on live `dgx1..dgx3`: **`sparknet-proxy` idle wakeups drop from `46,370.9/s` to `0.0/s` on all 3 nodes**, re-parking cleanly to `0.0/s` after 45 minutes of continuous serving (`screen-tp3` + `single-stream` + `sampled`), with `LPI-3` residency ~99–100% and 20s thermal cooldowns.
   - **Audit of other idle polling loops (`dgx1` live + codebase):**
     - `shm_broadcast.py`: already event-driven (PR #795 parked bit); `VLLM::Worker` wakes only `10.0/s` for vLLM's 100 ms health-check timeout.
     - `engram_rows/_reader.c`: already parks on `pthread_cond_wait` (`0.0/s` idle).
     - `direct_io/_bounce.c`, `expert_slots/cache.py`, `startup_rendezvous.py`: startup-only threads that exit after boot.
     - **Remaining #1 idle waker:** 7× PyTorch `gloo_tcp_loop` threads (`95.8/s` each = **`670/s` total**, ~93% of all remaining vLLM idle wakeups), caused by vLLM's `parallel_state.py` creating 7 separate `backend="gloo"` CPU process groups (`world`, `tp`, `pp`, `dp`, `ep`, `dcp`, `pcp`) combined with Gloo's hardcoded `10 ms` `epoll_wait` timeout. Already above GB10's `2.542 ms` `LPI-3` threshold, so left as an upstream follow-up.

## Cross-Cluster CUPTI A/B Isolation and Dead Ends (`-r56` to `-r59`)

Cold-L2 microbenchmarks on `dgx4` initially favored several changes that regressed on the live cluster because `L2Prefetcher` already warms weights in L2 on live decode. Cross-cluster CUPTI A/B (`-r58` vs `-r55` on `dgx1..dgx3` for `4x12`, `8x24`, `8x48`) isolated and reverted every live regression before `-r59`:

- **Reverted — 12-bit packed BF16 router (`ld.global.cs`) + `route_partials_coop`:** won `-0.20 ms` cold-L2 on `dgx4`, lost `+0.38..+0.54 ms` live because `L2Prefetcher` already warms the 3.93 MB router weight in L2 (`7.4–10.4 us/L` in `-r55`) and unpacked 6.75 GB on 256K prefill.
- **Reverted — `vocab.py` `cp_evict` + `r_grid_x=192`:** `+49..+93 us` slower live.
- **Reverted — `indexer.py` bijective swizzle + `min_blocks_per_sm(3)`:** `+37..+64 us` slower at `M >= 16` (kept lossless `exts[r]` LMEM and `initcheck` fixes).
- **Gated — `moe.py` `fuse_swiglu=True` at `M < 16`:** `+145 us` slower at `4x12` (disabled early PDL), `-128..-259 us` faster at `8x24`/`8x48`; gated to `M >= 16` (`late_`, `prefill_`).
- **Other measured dead ends not adopted:** `mhc_project_streams` bank-conflict tweak; `wo.py` `split=False` on TP3; CUDA 13.5 `IF` nodes for GLP-27; `400–600 ns` WO pacing; `l2_prefetch` `DEFAULT_PERSIST_L2=12 MiB`; `sparknet` `max_inline_data=512` / `1/16` CQ signaling.

## All Recorded Runs (Including Unfavorable and Failed Runs)

### Progression Across Candidate Revisions (`screen-tp3`)

| Build | Notes | `grid` geomean vs `1126` | `c8` (tok/s) | `prefill 32K` (tok/s) | `prefill 262K` (tok/s) | Min `MemAvailable` `dgx1` | `model` exact (`b795e6d4...`, `failed=0`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `1126` (recorded) | Released baseline | `0.00%` | `172.33 ±1.09%` | `7,326.6` | `7,543.7` | `6.16 GiB` | PASS |
| `-r55` (`boot1`) | Canonical vLLM rebase baseline | `-2.76%` | `171.82 ±1.15%` | `7,291.8` | `7,536.4` | `4.48 GiB` | PASS |
| `-r56` (unfavorable) | First integrated candidate (incl. router/vocab/indexer/M<16 MoE) | `-0.57%` | `169.24 ±0.83%` | `7,272.9` | `7,513.3` | `6.11 GiB` | PASS |
| `-r57` (unfavorable) | Reverted `DEFAULT_PERSIST_L2=12M`, partial tuning | `-1.14%` | `170.01 ±0.92%` | `7,276.8` | `7,476.7` | `5.53 GiB` | PASS |
| `-r58` (unfavorable) | Added `mxfp8_gemm` sanitizer fix; still had router/vocab/indexer regressions | `-0.93%` | `169.22 ±0.78%` | `7,248.1` | `7,422.8` | `5.70 GiB` | PASS |
| `-r59` (unrebooted) | CUPTI regressions reverted; run after 6 restarts (`order13` eroded) | `-0.89%` | `169.83 ±0.99%` | `7,224.7` | `7,413.9` | `5.62 GiB` | PASS |
| `-r59` vs `-r55` (clean reboot head-to-head `grid`) | Back-to-back 20-shape `sonar engine` after reboot | **`-0.25%` vs `-r55`** | — | — | — | `7.19 GiB` idle | — |
| `-r60` (failed boot) | Initial futex RoCE patch; missing `_wake_proxies` import in `runtime.py` | — | — | — | — | — | Failed at `load_model` (`NameError`) |
| `-r61` (failed `model`) | Fixed import; `500 ms` spin parked during `600–750 ms` `prompt_logprobs` | — | — | — | — | `7.25 GiB` idle | Failed at `seq 292471` (`failed=64`) |
| **`-r62` `boot1` (clean reboot)** | **Off-stream GPU-completion `g_host_busy` guard (`0.0` idle wakeups/s)** | **`-2.03%`** | **`172.22 ±1.32%`** | **`7,316.7`** | **`7,557.0`** | **`6.30 GiB`** | **PASS** |
| **`-r62` `boot2` (warm repeat boot)** | **Repeat boot without reboot (`+66.6s` ready; order-13 drift visible)** | **`-1.23%`** | **`169.39 ±0.81%`** | **`7,295.5`** | **`7,536.2`** | **`6.53 GiB`** | **PASS** |

### Full Suite Comparison: `-r62` (`boot1`) vs Recorded `1126` and `-r55`

| Suite / Metric | `1126` (recorded) | `-r55` (`boot1`) | **`-r62` (`boot1`)** | `-r62` vs `1126` | `-r62` vs `-r55` |
|---|---:|---:|---:|---:|---:|
| `model` `outputs_sha256` | `b795e6d4...` | `b795e6d4...` | **`b795e6d4...`** | bit-exact | bit-exact |
| `model` `rank1_fraction` / `perplexity` | `1.0` / `1.31608` | `1.0` / `1.31608` | **`1.0` / `1.31608`** | exact | exact |
| `grid` (15 shapes geomean, lower is better) | baseline | `-2.76%` | **`-2.03%`** (`-0.74%` vs `-r55` same-day) | **`-2.03%`** | `-0.74%` same-day |
| `screen-tp3 c8` (tok/s) | `172.33 ±1.09%` | `171.82 ±1.15%` | **`172.22 ±1.32%`** | `-0.06%` (tie) | **`+0.23%`** |
| `prefill 32,768` (tok/s) | `7,326.6 ±1.30%` | `7,291.8 ±1.08%` | **`7,316.7 ±0.69%`** | `-0.14%` (tie) | **`+0.34%`** |
| `prefill 262,144` (tok/s) | `7,543.7 ±0.36%` | `7,536.4 ±0.36%` | **`7,557.0 ±0.40%`** | **`+0.18%`** | **`+0.27%`** |
| `single-stream c1` (tok/s / TPOT p50) | `71.28` / `14.22 ms` | `71.42` / `13.89 ms` | **`71.38` / `13.81 ms`** | **`+0.14%` / `-2.88%`** | `-0.06%` / **`-0.58%`** |
| `sampled c16` (tok/s / TTFT p50) | `219.95` / `444.7 ms` | `219.34` / `443.7 ms` | **`219.86` / `443.0 ms`** | `-0.04%` / **`-0.38%`** | **`+0.24%` / `-0.16%`** |
| `sampled c8` (tok/s) | `167.07 ±0.67%` | `168.31 ±0.79%` | **`168.52 ±0.70%`** | **`+0.87%`** | **`+0.12%`** |
| `sampled c1` (tok/s / TPOT p50) | `69.12` / `14.40 ms` | `69.31` / `14.36 ms` | **`69.38` / `14.28 ms`** | **`+0.38%` / `-0.83%`** | **`+0.10%` / `-0.56%`** |
| Min `MemAvailable` under load (`dgx1` / `dgx2` / `dgx3`) | `6.16` / `8.10` / `7.72 GiB` | `4.48` / `6.88` / `5.64 GiB` | **`6.30` / `7.99` / `7.69 GiB`** | **`+0.14 GiB` on `dgx1`** | **`+1.82` / `+1.11` / `+2.05 GiB`** |
| Idle `sparknet-proxy` wakeups (`dgx1`/`dgx2`/`dgx3`) | `~46,000/s` | `46,370.9/s` | **`0.0` / `0.0` / `0.0/s`** | **`-100%`** | **`-100%`** |
| `compute-sanitizer` (`mem`/`init`/`race`/`sync`) | — | `0`/`303,862`/`336`/`128` | **`0` / `0` / `0` / `0`** | clean | **all fixed** |

## Exact Commands

```bash
# Build on dgx4 at commit 07b90fe3a8
CFG=experiments/2026-12-01-canonical-vllm-opt/tp3.json
bin/spark --cluster-config "$CFG" upstream prepare sparknet
bin/spark --cluster-config "$CFG" build prepare
bin/spark --cluster-config "$CFG" build check
bin/spark --cluster-config "$CFG" build image --apply

# Sync and qualify on dgx1..dgx3
DEV=experiments/2026-12-01-canonical-vllm-opt/tp3-dev.json
bin/spark --cluster-config "$CFG" cluster sync --apply
bin/spark --cluster-config "$DEV" cluster start --replace --apply
bin/spark --cluster-config "$DEV" bench --suite screen-tp3
bin/spark --cluster-config "$DEV" bench --suite single-stream
bin/spark --cluster-config "$DEV" bench --suite sampled
```

## Memory Fragmentation Observation

Across consecutive container restarts without host reboot, GB10 `order-13` free blocks (`233` clean -> `~160–205` after restarts) erode and `SecPageTables` grows (`4,928 kB` -> `~8,800+ kB`), adding `+0.15..+0.8 ms` to multi-row decode (`boot2` warm restart `c8 = 169.39 tok/s` vs `boot1` clean reboot `172.22 tok/s`, and `-r59` unrebooted `c8 = 169.83 tok/s`). Qualification comparisons should always start from freshly rebooted hosts.

## Conclusion

`spark-ds41f:canonical-vllm-de7cf7f8-r62` (`07b90fe3a8`) meets every objective with zero regressions vs both recorded `spark-ds41f:1126` and `-r55`:
- Bit-exact `model` outputs (`b795e6d4...`, `rank1_fraction = 1.0`, `perplexity = 1.3160824`, 0 failures across both boots).
- Matches or beats both `1126` and `-r55` across `grid`, `c8`, `prefill 32K/262K`, `single-stream c1`, and `sampled c16/c8/c1`.
- Recovers `+1.82 GiB` memory headroom on `dgx1` vs `-r55` (`6.30 GiB` min under load, exceeding `1126`'s `6.16 GiB`).
- Eliminates all `compute-sanitizer` `synccheck`, `racecheck`, and `initcheck` errors (`0` errors across all 4 sanitizers).
- Eliminates idle RoCE proxy polling (`46,370.9 -> 0.0 wakeups/s` across all 3 nodes) with race-free event-driven `futex` parking and an off-stream GPU-completion busy guard, achieving ~99–100% idle `LPI-3` residency with zero active-path latency penalty.
