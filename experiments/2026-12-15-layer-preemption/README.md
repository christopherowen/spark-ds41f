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
