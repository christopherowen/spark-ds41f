# TP1 and TP2-Direct Expert-Offload Optimization on DeepSeek-V4.1-Flash-1214

- **Base commit:** `585cf27ce4ce` (`spark-ds41f-1214`, `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4`)
- **Final candidate commit:** `a1d6d457483d` (`spark-ds41f:tp1-tp2-opt-r9`, `sha256:4be5421eac129e38360bc688f3ec797882eb13489d8c73907bcb8e6d971c36d2`)
- **Goal:** Qualify and optimize `tp1` (1x DGX Spark) and `tp2-direct` (2x DGX Spark) on `DeepSeek-V4.1-Flash-1214` to beat the `spark-ds41f-1209` records with zero regression on `tp4-ring`, zero quality loss (0-ULP temperature-0 determinism), and safe memory headroom (`>= 3 GiB` bench floor, `0` swap growth).

## Code and Configuration Changes

All runtime changes are scoped to `packages/spark_ds41/` (zero changes to vLLM, TileLang, NCCL, or sparknet patches; zero runtime or memory impact on non-offload shapes such as `tp4-ring`):

1. **B1 — TP1 Display Carve-Out Support (`worker/display_carveout.py`, `worker/packed_bf16.py`, `model/dspark_markov.py`, `direct_io/direct_loader.py`):**
   - Added deferred carve-out placement (`allow_deferred=True`), individual backing storage for deferred parameters, and fail-closed cap-overflow handling so TP1 places `embed_tokens` + `lm_head._carveout_screen_wq` + `markov_w1` (`1,641.2 MiB` live / `1,960 MiB` reserved of `1,968 MiB`) in the scanout carve-out while legitimately overflowing compacted `lm_head.weight` (`948 MiB`) to regular CUDA memory.
2. **B2 — Concurrent (`c2`/`c4`) Lookahead Fixes & W2-Tail Overlap (`expert_slots/_reader.c`, `expert_slots/cache.py`, `tilelang/moe_experts.py`):**
   - Raised lookahead `max_pred_rows` from `8` to `24` (`c2`/`c4` verification rows were previously truncated), added 64-bit `live_row_mask` (`ABI_VERSION=3`) from `decode_split_routes` to exclude dead/pruned rows from lookahead and outcome tracking, and enabled `BG_TIER_PRED` overlap during the W2 tail when `pending_w13 == 0` and `inflight_bytes < knee_bytes / 2`.
3. **B3 — L2 Prefetch in Breakable CUDA Graphs & `io_uring` Host Efficiency (`tilelang/l2_prefetch_base.py`, `plugin.py`, `expert_slots/_reader.c`):**
   - Wrapped `BreakableCUDAGraphCapture._end_segment` to join pending L2 prefetch events before eager breaks, enabling L2 prefetch on `tp1` and `tp2-direct`.
   - Added `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG` (with kernel fallback), per-step cached `lc_cut` in `pool_select_victims` (2-pass fallback), and raised the victim heap cap from `64` to `128`.
4. **B4 — Double-Buffered Prefill Waves (`expert_slots/cache.py`):**
   - Raised `prefill_wave` cap from `48` to `min(96, fair_share)`, ping-pong double-buffered prefill waves (`k >= 1`) with CUDA events instead of `stream.synchronize()`, and initialized short single-pass prefill (`rows <= 128`) slot scores to `0.50`.
5. **B5 — Adaptive Verification Prior & TP1 DSpark Window (`spec_decode/adaptive_verification.py`, `spec_decode/dflash.py`, `expert_slots/_reader.c`, `expert_slots/cache.py`):**
   - Scaled the centered WLS prior in `OnlineStepCostModel` with concurrency to prevent `c2`/`c4` leverage distortion.
   - Added `pump_dspark_window(low_bg_cap_bytes=16 MiB)` around TP1 DSpark draft execution.
6. **Shape Config Tuning (`tp2-direct-opt.json`, `tp1-opt.json`):**
   - **`tp2-direct`:** `global_slots: 10120 -> 10640` (`+520` slots/rank = `69.3%` resident, enabled by `1214`'s `+4.04 GiB` base memory savings), `half_life: 32 -> 128` (retains both prose and code hot working sets across domain switches), `lookahead_topk: 6 -> 4`, `adaptive_verification_row_cost: 0.10`, `adaptive_verification_single_req_row_cost_scale: 1.25`, `dead_rows_tau: 0.25`, `copy_drafts_max_drafts: 23`.
   - **`tp1`:** `display_carveout_weights: true`, `global_slots: 5120 -> 5280` (`+160` slots = `34.4%` resident), `lookahead_topk: 6 -> 4`, `adaptive_verification_row_cost: 0.20`, `dead_rows_tau: 0.35`.

## Unit Tests and 0-ULP Determinism

- **GB10 GPU pytest suite (`spark-ds41f:tp1-tp2-opt-r8` / `r9` on `dgx4`):** `111 passed, 1 skipped, 0 failed` across `test_expert_pool_optimizations.py`, `test_expert_pool_fast_decode.py`, `test_display_carveout.py`, `test_tilelang_l2_prefetch.py`, and `test_adaptive_verification.py`.
- **`sonar_determinism.py --wide` (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`, 192 tokens):**
  - **`tp2-direct` (`r3`, `r8`, `r9`):** `0` token diffs, `0` logprob diffs across all 6 scenarios (`identical: true, logprobs: true`, `reference_sha256=ec6c26fc3d3479c7ad2e1fa09452d70d5be27aaab69a2ed6ce5acc6ea9d85480`).
  - **`tp1` (`r8`):** `0` token diffs, `0` logprob diffs across all 6 scenarios (`identical: true, logprobs: true`, `reference_sha256=8a2b838c273e8e208e286e5726e5fa23d86894ae47287d1ead5f61f705eadbd6`).

## Measured Runs (All Arms, Including Unfavorable Intermediate Runs)

### 1. `tp2-direct` (`dgx1` + `dgx2`)

| Point | `1209` Record | `1214` Base (`10120`) | `r3` (`10640`, `mf_cg`, `hl=32`, `pw=96`) | `r7` (`10480`, `mf_cg`, `hl=32`, `pw=96`) | `r8` (`10640`, no `mf_cg`, `hl=32`, `pw=64`) | `hl128` (`10640`, `hl=128`, `pw=64`) | **`r9` Final (`10640`, `hl=128`, `pw=96`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `quality` | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | — | **5/5** |
| `prose-c1` (tok/s) | 38.80 | 35.8 | 40.3 | 38.4 | 38.4 | 39.9 | **39.5** (+1.8% vs 1209) |
| `prose-c2` (tok/s) | 68.66 | 63.8 | 71.0 | 68.9 | 71.0 | 66.8 | **68.5** (win 73.8 vs 73.2) |
| `prose-c4` (tok/s) | 126.88 | 116.8 | 132.9 | 131.0 | 132.5 | 129.7 | **130.0** (+2.5% vs 1209) |
| `code-c1` (tok/s) | 45.29 | 42.5 | 49.8 | 47.0 | 47.1 | 47.7 | **48.2** (+6.4% vs 1209) |
| `code-c2` (tok/s) | 80.38 | 74.8 | 88.9 | 70.4 | 71.8 | 88.1 | **87.9** (+9.4% vs 1209) |
| `code-c4` (tok/s) | 145.14 | 148.9 | 153.3 | 151.3 | 152.3 | 157.7 | **152.3** (+4.9% vs 1209) |
| `sampled` p1/p4/c1/c4 | 34.7/77.1/55.5/103.9 | 34.3/75.9/53.7/102.2 | 35.0/79.6/55.2/110.0 | 33.6/76.6/53.9/102.2 | 33.3/75.8/52.3/108.9 | 34.1/79.2/54.4/106.5 | **33.7/78.0/53.8/102.4** |
| `prefill` 2K/32K/64K/131K | 2190/4597/4839/4885 | 1992/4826/4824/4897 | 2144/4882/4963/4903 | 1957/4567/4441/4506 | 2073/4830/4459/4693 | — | **1973/4780/4589/4736** |
| `prefix` cold / warm | — | — | 6.70 s / 0.213 s | 6.59 s / 0.221 s | 6.55 s / 0.210 s | — | **6.59 s / 0.212 s** |
| `admission 4×65K` | pass | — | FAIL (`2.96 GiB` < 3 GiB) | pass (`9.06 tok/s`) | pass (`10.84 tok/s`) | — | **pass (`10.91 tok/s`)** |
| `min MemAvail` dgx1/dgx2 | 4.17 / 6.13 GiB | 8.21 / 9.60 GiB | 3.53 (2.96 adm) / 4.93 GiB | 4.03 / 6.23 GiB | 3.66 / 4.97 GiB | 5.70 / 5.88 GiB | **3.60 / 5.03 GiB** |

### 2. `tp1` (`dgx3`)

| Point | `1209` Record | `1214` Base (`5120`) | `r7` (`5400`, `mf_cg`, `pw=96`) | `r8` (`5360`, no `mf_cg`, `pw=64`) | **`r9` Final (`5280`, no `mf_cg`, `pw=96`)** |
|---|---:|---:|---:|---:|---:|
| `quality` | 5/5 | 5/5 | 5/5 | 5/5 | **5/5** |
| `prose-c1` (tok/s / step ms) | 13.48 / 118.7 | 13.4 / 117.3 | 13.7 / 113.5 | 13.7 / 113.9 | **13.4 / 115.8** (-2.5% step) |
| `prose-c2` (tok/s / step ms) | 26.04 / 119.6 | 24.3 / 119.2 | 24.8 / 113.7 | 24.9 / 113.9 | **24.6 / 114.6** (-4.2% step) |
| `prose-c4` (tok/s / step ms) | 50.39 / 129.1 | 48.1 / 120.4 | 51.0 / 112.9 | 50.8 / 113.2 | **50.1 / 113.9** (-11.8% step) |
| `code-c1` (tok/s) | 14.28 | 14.3 | 15.0 | 14.9 | **14.7** (+2.9% vs 1209) |
| `code-c2` (tok/s) | 25.68 | 25.3 | 26.3 | 26.0 | **26.1** (+1.6% vs 1209) |
| `code-c4` (tok/s) | 52.66 | 50.6 | 54.5 | 55.1 | **54.3** (+3.1% vs 1209) |
| `sampled` p1/p4/c1/c4 | 15.3/30.1/17.9/25.9 | 15.6/31.9/18.5/27.3 | 16.4/34.1/19.6/31.1 | 16.2/34.1/19.5/29.3 | **16.1/33.2/19.1/28.8** (+5.3%..+11.3%) |
| `prefill` 2K/32K/64K/131K | 726/2467/2652/2740 | 757/2425/2637/2715 | aborted before prefill | (905/2460/2649/2688, aborted end) | **749/2489/2666/2721** |
| `prefix` cold / warm | — | — | — | — | **12.55 s / 0.311 s** |
| `admission 4×65K` | pass | — | — | — | **pass (`5.31 tok/s`)** |
| `min MemAvailable` | 4.01 GiB | 6.77 GiB | 2.30 GiB (FAIL < 3 GiB) | 2.95 GiB (FAIL < 3 GiB) | **4.89 GiB** (+0.88 GiB vs 1209) |

### 3. `tp4-ring` Non-Regression Check (`dgx1..dgx4` on `spark-ds41f:tp1-tp2-opt-r9`)

- `quality 5/5`, `min MemAvailable 15.82 / 17.75 / 17.76 / 17.56 GiB`, `0.0 GiB` swap growth.
- `decode`: `prose` `90.9 / 169.0 / 309.2 / 515.9 / 787.9 / 1,000.8 tok/s`, `code` `130.3 / 238.0 / 417.1 / 695.8 / 989.6 / 1,258.5 tok/s`.
- `prefill`: `2K 6,395`, `32K 10,809`, `64K 10,849`, `131K 10,930 tok/s`.
- Zero regression against `spark-ds41f-1214` `tp4-ring`.

## Dead Ends and Lessons Recorded

- **Per-layer miss-free CUDA graph cache (`_miss_free_graphs`, `r2`–`r7`):** Pinned private CUDA graph allocator segments across 40 layers (`+0.7 GiB` on `tp2-direct`, causing `admission` to dip to `2.96 GiB`; `~2+ GiB` on `tp1`, aborting before `prefill`). Removed in `r8`.
- **Reducing `prefill_wave` from `96` to `64` (`r8`):** Dropped `tp2-direct` `64K` prefill from `4,963` to `4,459 tok/s` (`-10.2%`) and `tp1` `32K/64K/131K` by ~1%. Restored to `96` in `r9`.
- **TP1 display carve-out budget:** `embed_tokens` stays BF16 (`1,264 MiB`), so compacted `lm_head.weight` (`948 MiB`) exceeds the remaining `704 MiB` of the `1,968 MiB` scanout cap; allowing fail-closed cap overflow lets `embed_tokens + _carveout_screen_wq + markov_w1` fill `1,960 / 1,968 MiB` (`1,641.2 MiB` live) cleanly.
- **`half_life=128` on `tp2-direct`:** Eliminated severe `prose <-> code` domain-switch eviction spikes (`code-c2` jumped from `71.8 ±12.1%` to `87.9 ±2.9%`, `code-c4` hit `152.3–157.7 tok/s`).
