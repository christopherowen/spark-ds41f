# TP1 & TP2 Offload Step-Time, Priority I/O, and Offline Eviction/Lookahead Study

- **Date:** 2026-12-08
- **Base commits:** `3476cf72617` (5-arm step-time ABBA screen) and `808a2d26cbc` (piece-striped priority queue, graph-captured routing/lookahead, offline trace tournament, and prefill workspace fixes)
- **Reference baselines:** `manifests/benchmarks/spark-ds41f-1126-tp1.json` (`TP1`, 4,320 global slots) and `manifests/benchmarks/spark-ds41f-1126-direct2.json` (`tp2-direct`, 9,600 global slots)
- **Workload identity:** `bin/spark bench` decode & prefill matrix (`config/sonar.json` pinned Sonar client, `code` & `prose` `c=1,2,4`, deterministic greedy + sampled `temperature=1.0`, plus live 40-layer 384-expert route/score trace capture across `code_c1`, `prose_c1`, `c4_mixed`, and `32K` long-context prefill-to-decode)

## 1. Load-Path & Transfer-Rate Audits (Closed, Zero Churn)

1. **`cudaHostAlloc` vs `cudaMalloc` TMA load bandwidth (`SM121` GB10 unified LPDDR5X):**
   - `GlobalExpertSlotPool` allocates expert tile/code/base buffers via `alloc_pinned_aligned` (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`) so `io_uring` `IORING_OP_READ_FIXED` DMAs NVMe pages straight into zero-copy GPU-addressable LPDDR5X with zero `cudaMemcpyAsync` bounce.
   - Because GB10 shares one physical 256-bit LPDDR5X memory controller across CPU and GPU, hardware TMA descriptors read device-mapped pinned pages over the exact same coherent memory path and L2 cache as `cudaMalloc`.
   - **Correction (2026-12-26):** this was argued, not measured, and it is wrong. TMA loads read `cudaHostAlloc` memory at 211 GB/s against 238 from `cudaMalloc`, and the L2 does not cache it: 232 GB/s re-read against 1,727 (`experiments/2026-12-26-resident-experts-gpu-memory/runs/memory-types.txt`).
2. **`ld.global.v4` vs `cp.async` vs hardware TMA in routed MoE GEMM (`SM121`):**
   - Active routed MoE kernels (`spark_ds41/tilelang/moe.py`) already lower `T.copy` through hardware `cp.async.bulk.tensor` (`TMA`) on 128-byte-aligned 4-bit tiles/activations and `cp.async.ca.shared.global` on 16-byte scale/tail vectors (`stages=2` on `gate_up`, `stages=3` on `down_proj`).

## 2. Step-Time Decomposition & 5-Arm Cumulative Screen on `TP1` (`dgx4`)

Added per-step `[expert_pool_timing]` telemetry (`host_sync_ns`, `host_route_evict_ns`, `w13_wait_bg_busy_ns`, `w13_wait_bg_idle_ns`, `w2_wait_ns`, `bg_bytes_read`) and evaluated three causal runtime levers one variable at a time at `5,160` global slots (`min MemAvailable = 5.78–5.80 GiB`, `0.0 GiB` swap):

1. **`VLLM_DS41_EXPERT_FAST_HOST_ROUTE` (`arm-100`):** C99 `decode_split_routes` + `nth_element`/max-heap `pool_select_victims` in `_reader.c`, replacing per-layer Python/NumPy hit/miss masks and full-array `np.argpartition`.
2. **`VLLM_DS41_EXPERT_DEFER_SHARED_PASS0` (`arm-110`):** Defer `shared_experts` past `@eager_break_during_capture` into `Pass 0` (after `submit_pool_reads`) when `BreakableCUDAGraph` is active so shared-expert GEMMs overlap NVMe `W13` demand DMA.
3. **`VLLM_DS41_EXPERT_PRIORITY_IO` (`arm-111`, 2 boots `b1` & `b2`):** Defer opportunistic DSpark `nowait` draft misses out of the demand ring into an idle-only queue (`<= 2` in flight) and tighten behind-demand lookahead cap.

### Exact Command

```bash
bin/spark bench --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-81/tp1-exp.json \
  --full --concurrencies 1,2,4 --no-prefill --skip-quality --out results/private/bench/exp-tp1-<arm>
```

### All Recorded Runs (`TP1`, `c=1`)

| Arm | Boot | `prose-c1` `step_ms` | `prose-c1` `dec tok/s` | `prose-c1` `e2e tok/s` | `code-c1` `step_ms` | `code-c1` `dec tok/s` | `code-c1` `e2e tok/s` | `min MemAvail` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `spark-ds41f-1126-tp1` (4,320 slots) | ref | `202.27` | `11.28` | `9.19` | `288.66` | `10.10` | `8.34` | `17.34 GiB` |
| `arm-000-baseline` (5,160 slots, `0,0,0`) | b1 | `134.68` | `15.94` | `11.74` | `149.21` | `17.02` | `12.20` | `5.79 GiB` |
| `arm-100-fast-host` (`1,0,0`) | b1 | `127.10` | `17.33` | `12.57` | `132.91` | `18.66` | `13.26` | `5.78 GiB` |
| `arm-110-shared-pass0` (`1,1,0`) | b1 | `125.94` | `17.28` | `12.56` | `130.90` | `19.03` | `13.48` | `5.80 GiB` |
| `arm-111-priority-io` (`1,1,1`) | b1 | `121.47` | `18.02` | `12.99` | `140.85` | `18.82` | `13.43` | `5.79 GiB` |
| `arm-111-priority-io` (`1,1,1`) | b2 | `121.74` | `18.14` | `13.01` | `134.27` | `19.04` | `13.51` | `5.79 GiB` |
| **`arm-111-priority-io` (2-boot mean)** | **mean** | **`121.60`** | **`18.08`** | **`13.00`** | **`137.56`** | **`18.93`** | **`13.47`** | **`5.79 GiB`** |

Telemetry on `arm-111` exposed the remaining bottleneck clearly: `w13_wait_bg_busy` still averaged `12.4–17.3 ms/step` behind `421–502 MiB/step` of whole-expert lookahead reads (`wait_slot_ready` blocking on both `W13` and `W2` before `Pass 0`), and `host_route_evict` spent `13.9–17.0 ms/step` largely on 39 per-layer `cudaEventSynchronize()` stalls in `RouterLookaheadPredictor` and 40 eager `topk_ids` staging copies.

## 3. Offline Trace Evaluation (`526 MiB` Full 40-Layer 384-Expert Traces on `dgx4`)

Captured full 40-layer 384-expert router scores, 1-layer-ahead lookahead scores, and 6-row (`all5_verify`) vs adaptive (`prod_verify`) execution traces across `code_c1`, `prose_c1`, `c4_mixed`, and `32K` long-prefill-to-decode:

1. **Adaptive verification vs full 5-draft verification (`all5_verify` vs `prod_verify`, 3x256 tokens greedy):**
   - `code-c1`: `all5_verify` (`DEAD_ROWS_TAU=0.0, row_cost=1e-6`) took `71.68 s` (`23.89 s/req`) vs `prod_verify` (`DEAD_ROWS_TAU=0.45, row_cost=0.25`) `66.02 s` (`22.01 s/req`, **`-7.9%` wall time / `+8.6%` throughput**).
   - `prose-c1`: `all5_verify` took `72.76 s` (`24.25 s/req`) vs `prod_verify` `64.23 s` (`21.41 s/req`, **`-11.7%` wall time / `+13.3%` throughput**).
   - Conclusion: Keep `prod_verify` (`DEAD_ROWS_TAU=0.45, row_cost=0.25`); verifying low-survival tail drafts on `TP1` costs more in cold NVMe misses than it saves in steps.
2. **Provisional pruned-draft rows offline upper bound (`all5` 6-row trace, `5,160` slots):**
   - `code-c1`: pruned rows (`3..5`) named `47.94` cold experts/step (`863 MiB/step`), covering only `12.1%` of next-step row-0 misses at **`16.7%` precision** (`83.3%` wasted reads).
   - `prose-c1`: pruned rows named `51.58` cold experts/step (`928 MiB/step`), covering only `13.0%` of next-step row-0 misses at **`15.4%` precision** (`84.6%` wasted reads).
   - Conclusion: Fails offline precision gate (`15.4–16.7%`); rejected with zero verification-graph or scheduler churn.
3. **1-pass stack-distance miss curve across pool capacities:**
   - `TP1` (`4,320 -> 5,120..5,160` global slots, `108 -> 128..129/layer`): cuts stack-distance misses by **`-22.0%..-23.0%`** on `code-c1` (`61.25 -> 47.79..47.17/step`), **`-21.1%..-21.9%`** on `prose-c1` (`49.67 -> 39.20..38.80/step`), and **`-23.6%..-24.8%`** on `c4_mixed` (`183.35 -> 140.02..137.95/step`).
   - `TP2` (`9,600 -> 10,120..10,200` global slots, `240 -> 253..255/layer`): cuts stack-distance misses by **`-11.4%..-16.9%`** on `code-c1` (`12.58 -> 10.46/step`) and **`-8.6%..-12.6%`** on `prose-c1` (`12.94 -> 11.31/step`).
   - Shared `GlobalExpertSlotPool` (`baseline_c81`, `51.42` misses/step at `4,320` slots) already outperforms uniform per-layer LRU (`61.25` misses/step, `-16.0%`) by floating capacity across layers above `layer_min_floor`.
4. **Cross-layer lookahead precision by `(column_rank, row_count)`:**
   - Column-rank precision is sharp and monotone across all workloads:
     - `C1: 95.9%–96.4%`, `C2: 89.4%–90.2%`, `C3: 80.0%–80.9%`, `C4: 67.8%–69.3%`, dropping to `C5: 54.4%–55.4%` and `C6: 40.1%–41.2%`.
   - Previously, skipping already-resident `C1..C3` experts caused `prefetch_async` to walk into `C5..C6` (`40–55%` precision), generating `~300 MiB/step` of wasted background reads.
   - Action: Added online `(rows_bucket, col_rank)` empirical hit-rate tracking (decayed every pool turnover) with strict probability and victim expected-use admission (`p_pred >= 0.72` behind demand, `>= 0.56` when idle, and `p_pred > p_victim + 0.08`).
5. **Offline 384-score eviction ranking tournament + `Belady(j=1..5, inf)`:**
   - `prod_code_c1` (`5,160` slots): `baseline_c81` (`MRU-50% + LFU H=32 + layer floor`) achieved **`13,785` misses (`40.78/step`, `hit = 91.26%`)**, beating `pure_lru` (`14,745`, `+6.96%`), `multi_hl` (`14,567`, `+5.67%`), `nearterm` (`14,519`, `+5.32%`), `full_item26` (`14,510`, `+5.26%`), and **`Belady(1..5)` (`14,440..13,983`, `+4.75%..+1.44%`)** (`Belady(inf) = 11,621`).
   - `prod_prose_c1` (`5,160` slots): `baseline_c81` achieved **`12,924` misses (`35.02/step`, `hit = 91.98%`)**, beating `multi_hl` (`+4.92%`), `nearterm` (`+5.25%`), `full_item26` (`+5.25%`), and **`Belady(1..5)` (`+4.49%..+1.46%`)** (`Belady(inf) = 11,205`).
   - Across all 4 traces (`code_c1`, `prose_c1`, `c4_mixed`, `32k_seed`), adding 384-expert dense unchosen-expert router margins (`nearterm` vs `multi_hl`) yielded `0.0%` net miss reduction (`-0.3%, +0.3%, -0.3%, +0.3%`). Kept `baseline_c81` eviction ranking with zero per-layer 384-float host transfer overhead.

## 4. Surgical Runtime & Prefill Workspace Upgrades Included for Release

1. **`2 MiB` Piece-Striped 2-Tier Priority Queue, Zero-Duplicate Promotion, and Stale Cancellation (`_reader.c`, `ABI_VERSION = 2`):**
   - Demand `W13` and `W2` reads stripe across `2 MiB` `IORING_OP_READ_FIXED` SQEs (`W13` ahead of `W2`) to saturate NVMe channels (`~5.8 GB/s` vs `~4.2 GB/s` single-SQE).
   - User-space background priority queue (`bg_queue`) dispatches `2 MiB` pieces only when `pending_w13 == 0 && pending_w2 == 0`, capping Tier-1 predicted lookahead (`BG_TIER_PRED`) to `16 MiB` in flight and Tier-2 opportunistic DSpark draft misses (`BG_TIER_LOW`) to `4 MiB` in flight strictly behind Tier 1, ordered by `(tier ASC, target_step ASC, prob DESC)`.
   - In-flight or queued predictions demanded by the arriving layer promote in place via `submit_pool_reads(..., promoted_slots)` without re-reading any byte or blocking `Pass 0` / `Pass 1` on `W2`.
   - Unrequested stale predictions cancel at layer arrival (`cancel_stale_bg`), restoring the previous resident victim when unstarted (`0` bytes read, `0` eviction loss) and stopping partially started reads at the next `2 MiB` piece boundary.
2. **Graph-Captured Routing Staging & Zero-Event-Sync Lookahead (`moe_experts.py`, `cache.py`, `model.py`):**
   - `stage_topk_pre_sync_gpu` and `RouterLookaheadPredictor.enqueue_captured_gpu` now execute inside the `BreakableCUDAGraph` segment before `@eager_break_during_capture` (and before the single `stream.synchronize()` in eager decode), eliminating 40 eager `copy_` launches, 39 eager lookahead launches, and all 39 per-layer `cudaEventSynchronize()` stalls per step.
3. **Long-Context Prefill Locked-Workspace Fixes (`0004`, `moe_experts.py`, `cache.py`):**
   - Fixed `MoERunner.reserve_profile_scratch` (`0004`) not to divide `effective_max` by `tp_size` on `lane == 0`, because `sp_moe_inputs` all-gathers activations back to `max_num_tokens` rows before `self.ffn` (triggered `AssertionError: Workspace is locked ... requires 882.99 MB, current size is 617.13 MB` during `tp2-direct` `131K` prefill).
   - Reserved the trailing `M * topk * hidden * 2` BF16 `y_all` buffer in `TileLangExperts.workspace_shapes` for slot-cached prefill waves (`480 MiB` at `M = 8,192`) so `_run_prefill` never falls back to dynamic `torch.empty` inside the locked contiguous CUDA pool, and sized global slots to `5,120` (`TP1`) and `10,120` (`TP2`) to preserve `~5.8–6.0 GiB` `MemAvailable` across both decode and `131K`/`262K` prefill.
   - Fixed `GlobalExpertSlotPool._ensure_allocated` tail tensor dtype (`torch.uint8` instead of `torch.int8`) to match `MoeExpertsV41Plan` `BT` contract on non-128-multiple intermediate shards.

## 5. Final 2-Boot Qualification Results (`spark-ds41f:candidate-81-r11`)

Full clean-reboot qualification runs (`bin/spark bench --full --prefill-text source --prefill-sizes 2048,32768,65536,131072`) across two independent host boots (`b1`, `b2`) on both `tp1` (`dgx4`, `5,120` global slots) and `tp2-direct` (`dgx1..dgx2`, `10,120` global slots):

### `tp1` (`dgx4`, vs `2026-11-26-spark-ds41f-1126-tp1.json`)

| Point / Metric | `1126-tp1` Ref | `c81-b1` | `c81-b2` | 2-Boot Mean | Delta vs `1126-tp1` |
|---|---:|---:|---:|---:|---:|
| `prose-c1` (`step_ms` / `dec` / `e2e tok/s`) | `202.27 / 11.28 / 9.19` | `118.74 / 18.38 / 13.48` | `118.87 / 18.35 / 13.44` | `118.80 / 18.37 / 13.46` | `-41.3% step_ms`, `+46.5% e2e` |
| `code-c1` (`step_ms` / `dec` / `e2e tok/s`) | `288.66 / 10.10 / 8.34` | `133.77 / 20.25 / 14.28` | `134.21 / 20.23 / 14.26` | `133.99 / 20.24 / 14.27` | `-53.6% step_ms`, `+71.1% e2e` |
| `prose-c2` (`e2e tok/s`) | `17.34` | `26.04` | `26.08` | `26.06` | `+50.3%` |
| `code-c2` (`e2e tok/s`) | `16.84` | `25.68` | `25.52` | `25.60` | `+52.0%` |
| `prose-c4` (`e2e tok/s`) | `27.99` | `50.39` | `50.63` | `50.51` | `+80.5%` |
| `code-c4` (`e2e tok/s`) | `28.36` | `52.66` | `52.84` | `52.75` | `+86.0%` |
| `prefill 32K / 65K / 131K` (`tok/s`) | `2,248 / 2,521 / 2,616` | `2,467 / 2,652 / 2,740` | `2,326 / 2,657 / 2,730` | `2,396 / 2,654 / 2,735` | `+6.6% / +5.3% / +4.5%` |
| `min MemAvailable` / `swap` | `17.34 GiB / 0.0` | `4.01 GiB / 0.0` | `3.64 GiB / 0.0` | `3.83 GiB / 0.0` | `5/5 quality`, `0` errors |

### `tp2-direct` (`dgx1..dgx2`, vs `2026-11-26-spark-ds41f-1126-direct2.json`)

| Point / Metric | `1126-direct2` Ref | `c81-b1` | `c81-b2` | 2-Boot Mean | Delta vs `1126-direct2` |
|---|---:|---:|---:|---:|---:|
| `prose-c1` (`step_ms` / `dec` / `e2e tok/s`) | `72.48 / 30.15 / 28.37` | `53.83 / 41.07 / 38.82` | `53.84 / 41.07 / 38.80` | `53.84 / 41.07 / 38.81` | `-25.7% step_ms`, `+36.8% e2e` |
| `code-c1` (`step_ms` / `dec` / `e2e tok/s`) | `84.88 / 32.33 / 30.11` | `56.91 / 48.59 / 45.27` | `56.87 / 48.62 / 45.29` | `56.89 / 48.61 / 45.28` | `-33.0% step_ms`, `+50.4% e2e` |
| `prose-c2` (`e2e tok/s`) | `46.63` | `68.62` | `68.66` | `68.64` | `+47.2%` |
| `code-c2` (`e2e tok/s`) | `51.84` | `80.37` | `80.38` | `80.38` | `+55.1%` |
| `prose-c4` (`e2e tok/s`) | `82.61` | `126.82` | `126.88` | `126.85` | `+53.6%` |
| `code-c4` (`e2e tok/s`) | `93.45` | `145.14` | `145.14` | `145.14` | `+55.3%` |
| `prefill 32K / 65K / 131K` (`tok/s`) | `4,462 / 4,715 / 4,805` | `4,663 / 4,890 / 4,930` | `4,597 / 4,839 / 4,885` | `4,630 / 4,864 / 4,907` | `+3.8% / +3.2% / +2.1%` |
| `min MemAvailable` (`dgx1 / dgx2`) / `swap` | `9.08 / 11.12 GiB` | `4.10 / 6.11 GiB / 0.0` | `4.17 / 6.13 GiB / 0.0` | `4.14 / 6.12 GiB / 0.0` | `5/5 quality`, `0` errors |
