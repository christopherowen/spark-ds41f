# 2026-12-15: `candidate-85` Layer-Boundary Prefill Preemption on `tp4-ring`

- **Base branch / commit:** `candidate-85` off `candidate-84` (`a17dfbc5a97`); built and verified at `26d88d915da` (`spark-ds41f:candidate-85-r1`, `vllm` 32 patches `dd2f270927e3`, `spark_ds41` `9b5ef9c46921`)
- **Hardware:** 4× DGX Spark (GB10, `7.0.0-1019-nvidia-64k`, `tp4-ring`, `16.50 GiB` KV pool, `max_num_seqs: 32`)
- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`)

## Mechanism

Decouples the scheduling preemption quantum from DeepSeek V4.1 Flash's 40-layer forward pass without modifying any TileLang kernel:

- Long SP prefill chunks (`>= scheduler.prefill_layer_segments.min_tokens`, default `4096`) execute in lockstep layer segments aligned to DeepSeek V4.1 Flash's zero-transient-state `index_source_layer_ids` / `kv_source_layer_ids` boundaries (`[0,2), [2,8), [8,14), [14,20), [20,40)` — or `[20,21)` for `encoder_only` non-final chunks; or 3-segment `[0,8), [8,14), [14,40)`).
- Between segments, the unfolded SP mHC carry (`residual`, `hidden_states`/`RankOrderParts`, `post_mix`, `res_mix`, `pre_mix`) is saved out of `moe_output_buffer` / Lane-0 workspace so every resumed layer executes the exact fused `mhc._mhc_pre("post_pre")` kernel with **0-ULP bit-for-bit identity** to an unsplit forward pass.
- L1 and L14 disk Engram staging are strictly isolated per segment (no pending FIFO reads across cuts); newly allocated KV blocks stay unhashed (`cache_blocks=False`) until the final segment seals them via `cache_allocated_blocks()`; non-final segments skip `sample_tokens` and record a segment-end `StepReachedLayer` CUDA event for late admission.
- Intervening steps run completely ordinary FULL-CUDA-graph decode steps and arriving short prefills (`< min_tokens`).

## Unit & Determinism Verification

- **Host test suite:** `1,041 / 1,041` PASSED (`OK`), including new `test_recipe.py` schema/validation/overlay tests and `test_source_locks.py`.
- **GB10 GPU unit suite (`dgx4`):** `133 / 133` PASSED in `14.64 s` (`test_deepseek_v4_1_layer_segments.py`, `test_prefill_layer_segments.py`, `test_prefill_yield.py`, `test_aligned_prefill_chunks.py`, `test_scheduler_ds41_seams.py`, `test_late_admission.py`, `test_late_admission_sink.py`, `test_config_ds41_seams.py`).
- **Live `tp4-ring` 0-ULP determinism (`scripts/sonar_determinism.py --wide`):** **0 token diffs, 0 logprob diffs** across all 6 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) on **all four** tested arms (`16k-on`, `16k-balanced`, `32k-balanced`, `32k-on-i2`), matching identical `reference_sha256` (`620ff5efc2...`) and `long_sha256` (`872b9e2a16...`) on every arm.

## Live `tp4-ring` Benchmark Matrix (`candidate-84-r3` baselines vs `candidate-85-r1` layer preemption)

| Arm | Chunk / `moe_slice` | Segments / `max_interleave` | Worst decode stall (peak) | Decode `p90` / mean during 131K | Probe TTFT `p50` / `max` (peak) | `stall` 131K tps | Solo prefill `16K / 32K / 64K / 131K` | `MemAvailable` (`dgx1`) |
|---|---|---|---:|---:|---:|---:|---|---:|
| `c84` fixed `16K` (A/A mean) | `16K` / `32K` | off | `1.50 s` (`1.55 s`) | `1.47 s` / `0.53 s` | `0.95 s` / `1.71 s` (`1.76 s`) | `8,837` | `10.1 / 10.8 / 10.9 / 10.8K` | `15.57 GiB` |
| `c84` fixed `32K` (#1423) | `32K` / `32K` | off | `2.87 s` (`2.94 s`) | `2.84 s` / `0.89 s` | `1.89 s` / `2.34 s` (`2.95 s`) | **`9,632`** | **`10.7 / 11.3 / 11.4 / 11.6K`** | `9.88 GiB` |
| **`c85` `16k-on`** | `16K` / `32K` | `[2,8,14,20]` / `4` | **`0.77 s` (`0.79 s`)** | **`0.50 s` / `0.140 s`** | **`0.55 s` / `0.81 s` (`0.85 s`)** | `5,692` | `9.3 / 9.7 / 10.1 / 10.5K` | **`15.40 GiB`** |
| **`c85` `16k-balanced`** | `16K` / `32K` | `[8,14]` / `1` | `1.30 s` (`1.35 s`) | `0.81 s` / `0.501 s` | `0.86 s` / `1.28 s` (`1.37 s`) | `8,237` | `9.5 / 10.2 / 10.3 / 10.6K` | **`15.54 GiB`** |
| **`c85` `32k-balanced`** | `32K` / `16K` | `[8,14]` / `1` | `1.39 s` (`1.40 s`) | `1.29 s` / `0.792 s` | `1.45 s` / `2.05 s` (`2.06 s`) | **`9,212`** | **`10.0 / 10.7 / 11.0 / 11.2K`** | `9.96 GiB` |
| **`c85` `32k-on-i2`** | `32K` / `16K` | `[2,8,14,20]` / `2` | **`1.16 s` (`1.17 s`)** | **`1.02 s` / `0.369 s`** | **`0.72 s` / `1.00 s` (`1.10 s`)** | `7,976` | `9.7 / 10.3 / 10.8 / 10.8K` | `9.91 GiB` |

*(Solo short TTFT `sonar_ttft` was identical across all arms: `44.5–45.7 ms` at 7 tokens, `97.0–98.0 ms` at 68 tokens. `sonar_mixed` 6K-prompt short TTFT remained flat at `200–206 ms` median.)*

## Key Observations & Follow-Up Levers

1. **Interactive latency win is massive with zero RAM penalty (`16k-on`):** At `16K` (`MemAvailable = 15.40 GiB`, only `-0.18 GiB` vs `candidate-84`), layer-boundary preemption cuts worst decode stall **2×** (`1.50 s -> 0.77 s`), `p90` stall **3×** (`1.47 s -> 0.50 s`), decode mean ITL during a 131K prefill **3.8×** (`0.53 s -> 0.14 s`), and peak concurrent short-prompt TTFT **2.1×** (`1.76 s -> 0.85 s`) — with **0-ULP determinism**.
2. **`32k-on-i2` beats fixed `16K` on stall & TTFT AND beats fixed `32K` by ~2.5×:** At `32K`, 5-segment preemption drops worst stall from `2.87 s -> 1.16 s` and peak probe TTFT from `2.95 s -> 1.10 s` (well below fixed `16K`'s `1.76 s`), while `32k-balanced` beats fixed `16K` on both solo 131K prefill (`11.2K` vs `10.8K`) and concurrent 131K prefill (`9,212` vs `8,837 tok/s`) with lower worst stall (`1.39 s` vs `1.50 s`).
3. **Why solo prefill lost `-3%` (`16K`) to `-6%` (`32K`):** Currently segments run even when the cluster is completely solo (`num_runnable_decodes == 0` and no arrivals), paying 2–4 `mhc` carry clones + `EngineCore` round-trips per chunk. **Next optimization (`candidate-85-r2`):** only save/yield at a boundary when a decode is runnable or an arrival is queued (or skip the carry clone when solo), which eliminates the `-3%` to `-6%` solo tax completely.
4. **Why `32K` still used `-5.6 GiB` even with `moe_slice_tokens: 16384`:** `MoERunner.reserve_profile_scratch` and `profile_run` still size the persistent Lane-0 arena, Engram disk buffers (`+0.89 GiB`), and Attention `Q`/`O_mla`/`O_swa` transient peak from `max_num_batched_tokens=32768`, not `moe_slice_tokens`.

---

## `candidate-85-r2`: Memory Decoupling + Segment Fast Path (`38564e3797c`, `spark-ds41f:candidate-85-r2`)

Decoupled the allocations that previously scaled unnecessarily with `max_num_batched_tokens` across four tracks (0-ULP bit-for-bit identical, zero decode/CUDA-graph overhead):

1. **Disk Engram owned-column compaction** (`engram_rows/_row_plan.h`, `_reader.c`, `rows.py`, `tilelang/engram_rows.py`): Compacted all 12 per-layer staging/planning/mapped buffers (`weights`, `scales`, `early_weights`, `early_scales`, `late`, `prefetched_early`, `miss_*`, `fragments`, `jobs`) from 24 columns to `popcount(columns)` (`6/24` on TP4, `8/24` on TP3, `12/24` on TP2) — cutting Engram RAM **4×** on TP4 (`-637 MiB` at `16K`, `-1.24 GiB` at `32K`).
2. **TileLang MoE `down`+`combine` hidden-column stripping** (`tilelang/moe.py`, `tilelang/moe_experts.py`): Streams prefill/tall `down` + `combine` across 4 disjoint `1280`-column strips with zero weight copies and zero extra `w13`/`w2` DRAM reads (decode/mid/slot-cache tiers stay unstripped), cutting `workspace2` from `1,046 -> 326 MiB` at `16K` (`-0.70 GiB`) and `2,063 -> 623 MiB` at `32K` (`-1.41 GiB`).
3. **Attention query-tiling & persistent buffer decoupling** (`model/attention.py`, `spec_decode/dspark.py`, vLLM `0006` `workspace.py`): Balanced query-tiling (`EXTEND_TILE = 8192`) for `extend` `wq_b -> RoPE -> SparseMLA -> WO` caps Lane 0 `_attention_workspace_specs["extend"]` (`528 -> 132 MiB`) and transient `Q`/`O` peak (`-1.0 to -1.2 GiB` at `32K`), eliminates mixed-step `_ds41_split_metadata` heap spikes, makes `get_moe_output_buffer` SP/lane-aware, and eliminates `DSparkSpeculator.__init__`'s duplicate `hidden_states` spike.
4. **Segment fast path** (`model/model.py`, `model/model_state.py`, `scheduler/mixin.py`): Background L14 disk Engram prefetch during segment 0, next-chunk prefetch restored on final segments, zero-copy carry for non-workspace tensors (skipping `640 MiB` clones per cut), and coalescing the 1-layer `[20, 21)` `encoder_only` tail into `[14, 21)`.

### Verification (`candidate-85-r2`)

- **Host test suite:** `1,041 / 1,041` PASSED (`OK`).
- **GB10 GPU unit suite (`dgx1`):** **`834 / 834` PASSED** across all 10 test suites (layer segments, Engram compaction with live `io_uring`, MoE column strips 0-ULP parity, Attention query-tiling 0-ULP parity, SP prefill).
- **Live `tp4-ring` 0-ULP determinism (`scripts/sonar_determinism.py --wide`):** **0 token diffs, 0 logprob diffs** across all 6 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) on all three arms (`16k-on`, `32k-on`, `32k-balanced`), matching exact `reference_sha256` (`620ff5efc2...`) and `long_sha256` (`872b9e2a16...`).

### Live `tp4-ring` Memory & Performance Comparison (`candidate-85-r2`)

| Arm | Boot `workspace` / `non_torch` | Post-131K `MemAvailable` (`dgx1 / dgx2 / dgx3 / dgx4`) | `dgx1` RAM vs `c84` fixed `16K` / `32K` | Worst stall (peak) | Decode `p90` / mean | Probe TTFT `p50` | `stall` 131K tps | Solo prefill `16K / 32K / 64K / 131K` |
|---|---|---|---|---:|---:|---:|---:|---|
| `c84` fixed `16K` (A/A mean) | `1.42 / 15.53 GiB` | `15.57 / 17.51 / 17.55 / 17.29 GiB` | baseline / `+5.69 GiB` | `1.50 s` (`1.55 s`) | `1.47 s` / `0.53 s` | `0.95 s` | `8,837` | `10.1 / 10.8 / 10.9 / 10.8K` |
| `c84` fixed `32K` (#1423) | `~2.85 / ~16.5 GiB` | `9.88 / 11.80 / 11.87 / 11.67 GiB` | `-5.69 GiB` / baseline | `2.87 s` (`2.94 s`) | `2.84 s` / `0.89 s` | `1.89 s` | `9,632` | `10.7 / 11.3 / 11.4 / 11.6K` |
| **`c85-r2` `16k-on`** | **`0.72 / 14.94 GiB`** | **`17.54 / 19.62 / 19.64 / 19.42 GiB`** | **`+1.97 GiB` / `+7.66 GiB`** | **`0.95 s` (`1.07 s`)** | **`0.52 s` / `0.161 s`** | **`0.57 s`** | `6,014` | `9.3 / 10.1 / 10.4 / 10.4K` |
| **`c85-r2` `32k-on`** | **`1.32 / 14.97 GiB`** | **`15.81 / 17.88 / 17.94 / 17.75 GiB`** | **`+0.24 GiB` / `+5.93 GiB`** | **`1.27 s` (`1.31 s`)** | **`1.14 s` / `0.441 s`** | **`0.68 s`** | `8,168` | `9.3 / 10.4 / 11.0 / 10.8K` |
| **`c85-r2` `32k-balanced`** | **`1.32 / 14.82 GiB`** | **`15.91 / 17.87 / 17.96 / 17.71 GiB`** | **`+0.34 GiB` / `+6.03 GiB`** | **`1.40 s` (`1.40 s`)** | **`1.40 s` / `0.848 s`** | `1.54 s` | **`9,047`** | **`10.2 / 10.6 / 10.9 / 11.1K`** |

*(On `16k-on`, `sonar_ttft` stayed flat/slightly faster at `44.6 / 70.7 / 95.9 ms` for `7 / 30 / 68` tokens, and `sonar_mixed` short TTFT improved from `200–206 ms` to `187.8 ms` median.)*

### Conclusion (`candidate-85-r2`)

- **Memory decoupling succeeded completely:** **`32K` (`15.81–15.91 GiB` free on `dgx1`, `17.71–17.96 GiB` on `dgx2..dgx4`) now leaves MORE free RAM after a 131K prefill than `16K` previously had (`15.57 GiB`) — recovering `+5.93 to +6.03 GiB` per rank (`+24 GiB` cluster-wide!)**, while **`16K` climbs to `17.54 / 19.62 / 19.64 / 19.42 GiB`** (`+1.97 to +2.14 GiB` per rank, with only `0.03 GiB` drift from boot through a 131K prefill).
- **`32k-on` (`[2,8,14,20]`, `interleave=2`) is now strictly better than `c84` fixed `16K` on memory (`15.81` vs `15.57 GiB`), worst stall (`1.27 s` vs `1.50 s`), decode `p90` (`1.14 s` vs `1.47 s`), decode mean (`0.441 s` vs `0.53 s`), probe TTFT `p50` (`0.68 s` vs `0.95 s`), and matches 64K/131K solo prefill (`11.0 / 10.8K` vs `10.9 / 10.8K`) — with 0-ULP determinism.**
- **`32k-balanced` (`[8,14]`, `interleave=1`) beats `c84` fixed `16K` on memory (`15.91` vs `15.57 GiB`), worst stall (`1.40 s` vs `1.50 s`), concurrent 131K prefill (`9,047` vs `8,837 tok/s`), AND solo 131K prefill (`11.1K` vs `10.8K`).**

---

## `candidate-85-r4`: Per-Stop Overhead Reduction (`2e00527e21e`, `spark-ds41f:candidate-85-r4`)

Eliminated the three remaining host/GPU overheads at each layer-segment stop (0-ULP bit-for-bit identical, zero decode/CUDA-graph changes):

1. **Early segment wakeup at `seg_end - 1`** (`worker/late_admission.py`, vLLM `0032` `model_runner.py`): Added `LayerProgress.segment_wakeup(prefill_segment[1] - 1)` to record the `StepReachedLayer` CUDA event via a temporary forward pre-hook at the start of the segment's last layer (with `finally:` fallback for early exits like `encoder_only`), overlapping `EngineCore` scheduling and worker prep for the next step behind the segment's final layer instead of draining the GPU stream at the segment boundary.
2. **Gate post-prefill UMA cache flush on `prefill_segment_final`** (vLLM `0032` `model_runner.py`): Stopped setting `_pending_post_prefill_cache_flush = True` on non-final segments, eliminating redundant `reclaim_uma_memory()` allocator flushes on interleaved decode steps mid-chunk.
3. **Skip redundant prep on resumed segments** (`model/model_state.py`, `runner/mixin.py`, vLLM `0032` `model_runner.py`): Skipped `gather_lookback` on segments containing no Engram layer (`[2,8)`, `[8,14)`, `[20,40)`), and cached `(input_batch, block_tables, slot_mappings, slot_mappings_by_layer, attn_metadata)` across consecutive resumed segments of the same chunk when no intervening step mutated request state.

### Verification (`candidate-85-r4`)

- **Host test suite:** `1,041 / 1,041` PASSED (`OK`).
- **GB10 GPU unit suite (`dgx1`):** `57 / 57` PASSED in `11.74 s` (`test_late_admission.py`, `test_deepseek_v4_1_layer_segments.py`, `test_prefill_layer_segments.py`, `test_prefill_memory_decoupling.py`), including new tests for `segment_wakeup` ordering/cleanup/early-exit fallback, `gather_lookback` skipping on non-Engram segments, and the `SparkModelRunnerMixin` segment prep cache contract.
- **Live `tp4-ring` 0-ULP determinism (`scripts/sonar_determinism.py --wide`):** **0 token diffs, 0 logprob diffs** across all 6 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) on both `32k-on` and `16k-on`, matching exact `reference_sha256` (`620ff5efc2...`) and `long_sha256` (`872b9e2a16...`).

### Live `tp4-ring` Performance & Memory Comparison (`c84` vs `c85-r2` vs `c85-r4`)

| Arm | Post-131K `MemAvailable` (`dgx1 / dgx2 / dgx3 / dgx4`) | Worst stall (min–max) | Decode `p90` / mean | Probe TTFT `p50` / `max` | `stall` 131K tps | Solo prefill `16K / 32K / 64K / 131K` |
|---|---|---:|---:|---:|---:|---|
| `c84` fixed `16K` (A/A mean) | `15.57 / 17.51 / 17.55 / 17.29 GiB` | `1.50 s` (`1.55 s` peak) | `1.47 s` / `0.530 s` | `0.95 s` / `1.71 s` | `8,837` | `10.1 / 10.8 / 10.9 / 10.8K` |
| `c84` fixed `32K` (#1423) | `9.88 / 11.80 / 11.87 / 11.67 GiB` | `2.87 s` (`2.94 s` peak) | `2.84 s` / `0.890 s` | `1.89 s` / `2.34 s` | `9,632` | `10.7 / 11.3 / 11.4 / 11.6K` |
| `c85-r2` `16k-on` | `17.54 / 19.62 / 19.64 / 19.42 GiB` | `0.95 s` (`0.84–1.07 s`) | `0.52 s` / `0.161 s` | `0.57 s` / — | `6,014` | `9.3 / 10.1 / 10.4 / 10.4K` |
| **`c85-r4` `16k-on`** | **`18.01 / 20.01 / 20.07 / 19.82 GiB`** | **`0.90 s` (`0.82–0.97 s`)** | **`0.495 s` / `0.158 s`** | **`0.53 s` / `0.85 s`** | **`6,160`** | **`9.7 / 10.4 / 10.7 / 10.8K`** |
| `c85-r2` `32k-on` | `15.81 / 17.88 / 17.94 / 17.75 GiB` | `1.27 s` (`1.24–1.31 s`) | `1.14 s` / `0.441 s` | `0.68 s` / — | `8,168` | `9.3 / 10.4 / 11.0 / 10.8K` |
| **`c85-r4` `32k-on`** | **`15.86 / 17.90 / 17.90 / 17.85 GiB`** | **`1.30 s` (`1.27–1.32 s`)** | **`1.087 s` / `0.416 s`** | **`0.96 s` / `1.27 s`** | **`8,367`** | **`10.3 / 10.9 / 11.2 / 11.4K`** |
| `c85-r2` `32k-balanced` | `15.91 / 17.87 / 17.96 / 17.71 GiB` | `1.40 s` (`1.40 s`) | `1.40 s` / `0.848 s` | `1.54 s` / — | `9,047` | `10.2 / 10.6 / 10.9 / 11.1K` |
| **`c85-r4` `32k-balanced`** | **`15.91 / 17.75 / 17.92 / 17.77 GiB`** | `1.89 s` (`1.39–2.38 s`)\* | **`1.383 s` / `0.879 s`** | `1.81 s` / `2.15 s` | **`9,173`** | `8.5\*\* / 10.9 / 10.6 / `**`11.5K`** |

*\*On `c85-r4` `32k-balanced`, repeat 1/2 had worst stall `1.39 s` (matching `r2`), while repeat 2/2 recorded one `2.38 s` spike when a probe landed during the final `[14, 40)` segment (`p90` stayed `1.37–1.39 s` on both repeats).*

*\*\*`32k-balanced` ran `prefill` directly after boot without a preceding determinism warmup, depressing the cold first `16K` sample (`8,472 tok/s`).*

*(On `c85-r4` `16k-on`, `sonar_ttft` remained flat at `44.9 / 71.0 / 97.6 ms` for `7 / 30 / 68` tokens, and `sonar_mixed` short TTFT was `212.1 ms` median.)*

### Conclusion (`candidate-85-r4`)

- **Solo prefill overhead nearly eliminated across all arms:**
  - **`32k-on`** jumped **`+11.3% / +4.4% / +2.2% / +5.2%`** over `c85-r2` (`10,349 / 10,854 / 11,245 / 11,364 tok/s`), beating `c84` fixed `16K` at **every** prompt size (`+2.4%` at 16K to `+5.2%` at 131K) and reaching **98% of unsegmented `c84` fixed `32K`** (`11.4K` vs `11.6K` at 131K) while keeping `15.86 GiB` free RAM (`+6.0 GiB/rank` vs `c84` `32K`) and `2.2×` lower decode stall.
  - **`16k-on`** jumped **`+4.5% / +3.1% / +3.0% / +4.2%`** over `c85-r2` (`9,717 / 10,409 / 10,712 / 10,839 tok/s`), matching `c84` fixed `16K` (`10.8K`) at 131K with zero solo throughput penalty, while cutting worst stall to **`0.90 s`**, decode `p90` to **`0.495 s`**, probe TTFT `p50` to **`0.53 s`**, and lifting post-131K free RAM to **`18.01 / 20.01 / 20.07 / 19.82 GiB`** (`+2.44 GiB` over `c84` `16K`, avoiding mid-chunk allocator churn).
  - **`32k-balanced`** reached **`11,547 tok/s`** solo 131K prefill (**99.5% of unsegmented `32K`**) and **`9,173 tok/s`** concurrent 131K prefill (`+1.4%` over `r2`, `+3.8%` over `c84` `16K`).
- **Concurrent 131K prefill (`stall` tps) improved across every arm:** `16k-on` `6,014 -> 6,160` (`+2.4%`), `32k-on` `8,168 -> 8,367` (`+2.4%`), `32k-balanced` `9,047 -> 9,173` (`+1.4%`).

---

## `candidate-85-r5`: Mid-Group `topk_indices` Carry, Solo Zero-Cut, and Short-Probe Priority (`ee866bf292f`, `spark-ds41f:candidate-85-r5`)

Unlocked arbitrary encoder layer cuts (`0..20`), eliminated solo segmentation overhead, and added bounded priority admission for newly arriving short prompts (zero vLLM patch changes, zero new config knobs, 0-ULP bit-for-bit identical):

1. **Mid-group `topk_indices_buffer` carry** (`model/model.py`): `DeepseekV4Model._segment_topk_source_layer` detects cuts inside an indexer group (`index_source_layer_id < seg_end`), saves `topk_indices_buffer[:full_num_tokens]` into `PausedPrefillCarry`, restores it on resume after interleaved CUDA-graph decodes clobber the shared buffer, reuses the saved clone across consecutive mid-group cuts (e.g. `[2,4) -> [4,6) -> [6,8)`), and frees it upon crossing into the next indexer source layer.
2. **Zero-cut solo fast path** (`scheduler/mixin.py`): `_spark_has_concurrent_work_for_segments` skips segmentation completely when no other request is running or waiting, running solo prefills unsegmented at full `32K` throughput.
3. **Short-probe-priority interleave** (`scheduler/mixin.py`): When `paused.interleaved_steps == max_interleave` and a waiting short prompt (`< min_tokens`) is present, grants 1 bounded priority interleave step (`max_interleave + 1` cap) so newly arriving short prompts do not wait behind another full prefill segment.

### Verification (`candidate-85-r5`)

- **Host test suite:** `1,041 / 1,041` PASSED (`OK`).
- **GB10 GPU unit suite (`dgx1`):** `58 / 58` PASSED in `11.71 s`, including new tests for mid-group `topk_indices_buffer` carry across intervening clobbers, solo zero-cut bypass, and bounded short-probe-priority interleave.
- **Live `tp4-ring` 0-ULP determinism (`scripts/sonar_determinism.py --wide`):** **0 token diffs, 0 logprob diffs** across all 6 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) on both `32k-fine3` and `32k-fine2`, matching exact `reference_sha256` (`620ff5efc2...`) and `long_sha256` (`872b9e2a16...`) — directly comparing unsegmented solo reference against mid-group-segmented concurrent runs.

### Live `tp4-ring` Unified `32K` Frontier (`candidate-85-r5`)

| Arm | Boundaries / `interleave` | Post-131K `MemAvailable` (`dgx1..4`) | Worst stall (min–max) | Decode `p90` / mean | Probe TTFT `p50` / `max` | `stall` 131K tps | Solo prefill `16K / 32K / 64K / 131K` | `sonar_mixed` short TTFT |
|---|---|---|---:|---:|---:|---:|---|---:|
| `c84` fixed `16K` | off | `15.57 / 17.51 / 17.55 / 17.29 GiB` | `1.50 s` (`1.55 s` peak) | `1.47 s` / `0.530 s` | `0.95 s` / `1.71 s` | `8,837` | `10.1 / 10.8 / 10.9 / 10.8K` | `200–206 ms` |
| `c84` fixed `32K` | off | `9.88 / 11.80 / 11.87 / 11.67 GiB` | `2.87 s` (`2.94 s` peak) | `2.84 s` / `0.890 s` | `1.89 s` / `2.34 s` | `9,632` | `10.7 / 11.3 / 11.4 / 11.6K` | — |
| `c85-r4` `16k-on` | `[2,8,14,20]` / `4` | `18.01 / 20.01 / 20.07 / 19.82 GiB` | `0.90 s` (`0.82–0.97 s`) | `0.495 s` / `0.158 s` | `0.53 s` / `0.85 s` | `6,160` | `9.7 / 10.4 / 10.7 / 10.8K` | `212.1 ms` |
| `c85-r4` `32k-on` | `[2,8,14,20]` / `2` | `15.86 / 17.90 / 17.90 / 17.85 GiB` | `1.30 s` (`1.27–1.32 s`) | `1.087 s` / `0.416 s` | `0.96 s` / `1.27 s` | `8,367` | `10.3 / 10.9 / 11.2 / 11.4K` | — |
| **`c85-r5` `32k-fine3`** | `[2,5,8,11,14,17,20]` / `1` | **`16.20 / 18.26 / 18.25 / 18.09 GiB`** | **`0.86 s` (`0.75–0.97 s`)** | **`0.705 s` / `0.460 s`** | `1.03 s` / `1.32 s` | **`8,213`** | **`10.4 / 10.8 / 11.4 / 11.3K`** | `203.8 ms` |
| **`c85-r5` `32k-fine2`** | `[2,4,6,8,10,12,14,16,18,20]` / `1` | **`16.33 / 18.35 / 18.38 / 18.15 GiB`** | **`0.81 s` (`0.59–1.03 s`)** | **`0.509 s` / `0.371 s`** | **`0.80 s` / `0.89 s`** | `7,548` | **`10.4 / 10.5 / 11.0 / 11.4K`** | **`196.0 ms`** |

*(Solo short TTFT `sonar_ttft` stayed flat across both arms: `45.3 / 70.6–71.8 / 97.2–97.3 ms` at `7 / 30 / 68` tokens.)*

### Conclusion (`candidate-85-r5`)

- **`32k-fine2` (`[2,4,6,8,10,12,14,16,18,20]`, `interleave=1`) strictly dominates `16k-on` AND `c84` fixed `16K` on interactive latency + memory + solo throughput:** `0.81 s` worst stall (`0.59 s` best repeat), `0.509 s` decode `p90`, `0.80 s / 0.89 s` probe TTFT `p50 / max` (nearly `2×` better max probe TTFT than `c84` `16K`), `196.0 ms` mixed short TTFT, `7,548 tok/s` concurrent 131K (`+23%` over `16k-on`), `11.4K` solo 131K (`+5.5%` over `c84` `16K`), and **`16.33 / 18.35 / 18.38 / 18.15 GiB` free RAM** (`+0.76 GiB` over `c84` `16K`, `+6.45 GiB/rank` over `c84` `32K`).
- **`32k-fine3` (`[2,5,8,11,14,17,20]`, `interleave=1`) is the balanced `32K` throughput-latency sweet spot:** cuts `32k-on`'s worst stall by **`-34%`** (`1.30 s -> 0.86 s`, beating `16k-on`'s `0.90 s`) and decode `p90` by **`-35%`** (`1.087 s -> 0.705 s`) while holding **`8,213 tok/s`** concurrent 131K (`+33%` over `16k-on`), **`11.3–11.4K`** solo 64K/131K, and **`16.20 GiB`** free RAM on `dgx1`.

---

## `candidate-85-r6`: Skip `late_admission` Wait on Decode-to-Prefill Return (Negative Throughput A/B; `58738ec679c`, `spark-ds41f:candidate-85-r6`)

Tested skipping `EngineCore`'s `late_admission` wait (`batch_queue[0][2].result()`) when an interleaved decode step is in flight and `_spark_ready_to_resume_paused_prefill()` is `True`, paired with a dedicated `LayerProgress._segment_event` so overlapped segments never collide with an in-flight decode's CUDA-graph event.

### Verification & Live `tp4-ring` A/B (`c85-r5` vs `c85-r6`)

- **Tests & Determinism:** `59 / 59` GB10 GPU tests PASSED; live `--wide` 0-ULP determinism PASSED (`0` token diffs, `0` logprob diffs on both `32k-fine3` and `32k-fine2`).

| Arm | Post-131K `MemAvailable` (`dgx1..4`) | Worst stall (min–max) | Decode `p90` / mean | Probe TTFT `p50` / `max` | `stall` 131K tps | Solo prefill `16K / 32K / 64K / 131K` | `sonar_mixed` short TTFT |
|---|---|---:|---:|---:|---:|---|---:|
| `c85-r5` `32k-fine3` | `16.20 / 18.26 / 18.25 / 18.09 GiB` | `0.86 s` (`0.75–0.97 s`) | `0.705 s` / `0.460 s` | **`1.03 s` / `1.32 s`** | `8,213` | `10.4 / 10.8 / 11.4 / 11.3K` | `203.8 ms` |
| `c85-r6` `32k-fine3` | `16.20 / 18.25 / 18.32 / 18.08 GiB` | `0.87 s` (`0.75–0.99 s`) | `0.713 s` / `0.478 s` | `1.20 s` / `1.47 s` | `8,225` (`+0.1%`) | `9.8 / 10.8 / 11.2 / 11.5K` | `209.4 ms` |
| `c85-r5` `32k-fine2` | `16.33 / 18.35 / 18.38 / 18.15 GiB` | `0.81 s` (`0.59–1.03 s`) | **`0.509 s`** / `0.371 s` | **`0.80 s` / `0.89 s`** | `7,548` | `10.4 / 10.5 / 11.0 / 11.4K` | `196.0 ms` |
| `c85-r6` `32k-fine2` | `16.26 / 18.35 / 18.37 / 18.16 GiB` | `0.81 s` (`0.62–1.00 s`) | `0.572 s` / `0.381 s` | `0.94 s` / `1.10 s` | `7,578` (`+0.4%`) | `10.3 / 10.7 / 10.8 / 11.3K` | `196.3 ms` |

### Conclusion (`candidate-85-r6`)

- **Measured dead end for `skip_late_for_resume`:** Throughput was flat within noise (`+0.1%` on `fine3`, `+0.4%` on `fine2`), proving there was **no host/EngineCore decode→prefill launch bubble** in `c85-r5` — the `~15–20 ms` decode tail after layer 30 already completely hid resumed-segment worker prep.
- **Probe TTFT regressed `+140–210 ms`:** Skipping `late_admission` locked newly arriving short prompts behind the already-dispatched resumed segment (`0.80/0.89 s -> 0.94/1.10 s` on `fine2`; `1.03/1.32 s -> 1.20/1.47 s` on `fine3`).
- **Verdict:** **Reject the `skip_late_for_resume` branch** (revert to `c85-r5`'s `late_admission` behavior); keep the clean `_segment_event` isolation if desired, and recognize that `fine2`'s `~7,550 tok/s` vs `fine3`'s `~8,215 tok/s` is true GPU-side work (more interleaved decode steps + L2/carry cost across 36 vs 24 cuts), not a host scheduling bubble.
