# Eliminate fixed per-step decode overhead in candidate-80

- **Date:** 2026-12-07
- **Base commit:** `3a94ed4ff2224e89dcd24c61395671600a6c7f71` (`origin/candidate-80`, `spark-ds41f:candidate-80-r25`)
- **Reference baselines:**
  - `manifests/baselines/2026-11-20-spark-ds41f-1120.json` (`spark-ds41f:1120`)
  - `releases/spark-ds41f-1126/` (`spark-ds41f:1126`)
  - `manifests/frozen/candidate-73.json` and `candidate-79` 2-boot qualification receipts
- **Cluster:** `dgx1`, `dgx2`, `dgx3` (`tp3-triangle` / `tp3-dev.json`)
- **Quality contract:** `0-ULP` bit-identical greedy and logprobs outputs (`128/128` determinism gate), pure TileLang device kernels (no new Triton usage; replace remaining active-step Triton launches with pure TileLang).

## Purpose and acceptance criteria

Audit of `candidate-79` / `candidate-80` 2-boot qualification runs against `spark-ds41f-1120` and `spark-ds41f-1126` showed that while multi-row `engine_grid` forward+drafter execution (`-1.53%` geomean on `tp4-switched`, `-26.16%` on `tp3-switched`) and `32K..1M` prefill (`+3.51%..+5.92%`) are faster, closed-loop speculative decode (`c1`, `c4`, `c8`, `c16`) trailed `1120` by `-0.8%` to `-2.0%` solely due to lower `engine steps/s` (`~240-350 us/step` of fixed per-step uncaptured overhead inside the `~1.55 ms` inter-graph `gap_ms` and host/worker step loop).

**Acceptance criteria (declared prior to measurement):**
1. Measure exact ground-truth per-step GPU `gap_ms` and host/worker CPU phase breakdown on `candidate-80-r25` (`tp3-dev.json`).
2. Reduce uncaptured per-step `gap_ms` and closed-loop step time repeatably across 2-boot comparisons on `tp3-triangle` (`single-stream` `c1` and `release-tp3` `c4`/`c8` + `grid`), lifting `engine steps/s` and `decode tok/s, paired` beyond both candidate and reference repeat margins with zero adverse quality, memory, or prefill regressions.
3. Pass `bin/spark doctor` across all 33 `candidate-80` profiles, `bin/spark build check`, `git diff --check`, and the SM121 GPU pytest suite.

## Candidate overhead sources under investigation

1. **Per-step off-stream `cudaLaunchHostFunc` callbacks in `_collective_cause` (`worker/mixin.py`, `vllm/0013`):**
   `Worker.execute_model` and `Worker.sample_tokens` each enter `_collective_cause(..., busy_mode="spin")` and each record an event, synchronize `_ROCE_DONE_STREAM.wait_event(ev)`, and enqueue `cudaLaunchHostFunc(..., roce_host_busy_exit_cb)` — two host-callback launches and two cross-stream waits every decode step, dispatched onto CUDA driver helper threads pinned to efficiency cores `0..4`.
2. **Active-step Triton launch wrapper + separate ATen `eq`/`masked_fill` in `OnlineAcceptanceEstimator.step` (`spec_decode/acceptance_estimator.py`, `vllm/0007`):**
   `sample_tokens` launches two ATen kernels (`events[:, 0] == SinkOutcome.REJECTED` and `observed_rejected.masked_fill(..., 0)`) and then invokes `@triton.jit` `_accumulate_kernel` (and `_refit_kernel`) on every decode step without startup warmup registration. Porting `acceptance_estimator.py` (and `expert_slots/cache.py` helper kernels) to pure pre-declared TileLang and folding `sink_events` rejection directly into `accumulate` removes 2 ATen launches + Triton's Python specialization overhead.
3. **`AsyncOutput` per-step blocking event creation, tensor cloning, and uncoalesced D2H copies (`vllm/0007` `async_utils.py`):**
   `AsyncOutput.__init__` calls `torch.Event(blocking=True)` (`cudaEventCreateWithFlags` / `cudaEventDestroy`), `.clone()` on `num_verified_tokens_per_req`, and 4 separate `async_copy_to_np` pinned-host allocations + `cudaMemcpyAsync` calls every step before `CopyDrafter.attach_async_output` performs a second `copy_stream.wait_stream(main_stream)` and a 5th `cudaMemcpyAsync`.
4. **Separate `quarantine_corrupt_requests` launch (`runner/mixin.py`, `tilelang_sampling.py`) and `SinkSampler` per-step tensor allocations (`sampling/gpu_sink.py`):**
   Pre-allocating `SinkSampler` output buffers and fusing/streamlining per-step checks avoids redundant allocations and kernel dispatch latency.
5. **Worker thread CPU affinity interaction (`worker/cpu_affinity.py`):**
   Verify thread placement of `engram-reader` (`CPU 5` single-core vs Cluster-0 cores), CUDA driver callback threads, `EngineCore`, and `Worker_TP0` on `dgx1..dgx3`.

## Baseline diagnostics (`candidate-80-r25` on `tp3-dev.json`, `3a94ed4ff22`)

### 1. Padding-row `engine_grid` (`real_rows=False`, 40 replays, fastest-25% mean)

Command:
```bash
ssh dgx1 'python3 -' < test_grid_and_affinity_aba.py
```

| Shape (`@4096`) | `step_f25` (ms) | `fwd_f25` (ms) | `dft_f25` (ms) | `gap_f25` (ms) | `gap_med` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1x3` | 15.886 | 12.543 | 2.349 | 0.981 | 0.986 |
| `1x6` | 16.443 | 13.084 | 2.368 | 0.981 | 0.984 |
| `4x12` | 17.975 | 14.004 | 2.966 | 0.984 | 0.990 |
| `8x24` | 21.829 | 17.340 | 3.487 | 0.983 | 0.989 |
| `8x48` | 26.724 | 22.177 | 3.532 | 0.983 | 0.990 |

### 2. Within-boot CPU affinity A-B-A (`A_parked` vs `B_x925_hot`, `T=0`, 512 tok/req)

| Arm | `c=1` `tok/s` | `c=1` `steps/s` | `c=1` `step_ms` | `c=8` `tok/s` | `c=8` `steps/s` | `c=8` `step_ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1_parked` (boot default) | 113.26 | 25.22 | 39.654 | 223.02 | 8.01 | 124.830 |
| `B1_x925_hot` (aux on `5..9`) | 112.92 | 25.14 | 39.774 | 227.02 | 8.03 | 124.541 |
| `A2_parked` (boot default) | 110.52 | 24.61 | 40.638 | 226.35 | 7.96 | 125.559 |
| `B2_x925_hot` (aux on `5..9`) | 111.84 | 24.90 | 40.156 | 223.83 | 7.94 | 125.876 |

Conclusion on CPU affinity: `A` mean (`c=1`: `24.915 steps/s`, `c=8`: `7.985 steps/s`) vs `B` mean (`c=1`: `25.020 steps/s`, `c=8`: `7.985 steps/s`) is neutral (`<0.4%` at `c=1`, `0.00%` at `c=8`); `VLLM_LATE_ADMISSION_LAYER=30` hides auxiliary thread wakeup latency behind Layers 30..43 + DSpark. Keep `cpu_affinity.py` unchanged.

### 3. Uncaptured closed-loop step waste targeted in `candidate-80-r26`

1. **Pure-TileLang `OnlineAcceptanceEstimator` + fused `sink_events` rejection + pure-TileLang `expert_slots/cache.py` (`tilelang/acceptance.py`, `tilelang/expert_offload.py`):**
   - Replaces all 5 `@triton.jit` kernels in `spec_decode/acceptance_estimator.py` and both `@triton.jit` kernels in `expert_slots/cache.py` with pre-declared `@tilelang.jit` kernels, removing all active runtime Triton usage from `spark_ds41`.
   - Folds `sink_events[:, 0] == SinkOutcome.REJECTED` directly into `accumulate_kernel`, eliminating 2 per-step ATen kernel launches (`eq` + `masked_fill`) and 2 GPU tensor allocations in `GPUModelRunner.sample_tokens`.
2. **Coalesced RoCE step busy lease (`worker/mixin.py`, `vllm/0018`):**
   - Keeps one `"spin"` lease open across `Worker.execute_model -> Worker.sample_tokens -> _RoceCheckedAsyncOutput.get_output()` (backed by `weakref.finalize` cleanup) instead of recording `_ROCE_DONE_EVENTS`, synchronizing `_ROCE_DONE_STREAM.wait_event`, and calling `cudaLaunchHostFunc(..., roce_host_busy_exit_cb)` twice per decode step.
3. **Persistent 4-slot `AsyncOutputRing` & coalesced `copy_stream` D2H (`vllm/0018`, `adaptive_verification.py`):**
   - Pre-allocates 4 persistent `torch.Event(blocking=True)` events and pinned host staging buffers on `GPUModelRunner`, rotates `AdaptiveVerificationManager._batch_draft_capacity` across a 4-slot device/pinned-host ring (staging `scheduled_drafts` + `num_non_draft_tokens` in a single H2D copy with zero `.pin_memory()` allocations and zero `.clone()`), and coalesces `AsyncOutput` + `CopyDrafter.attach_async_output` into one `copy_stream.wait_stream(main_stream)` and one blocking event record.
4. **Fused `is_padding` decode reset, persistent `SinkSampler` ring, cached `_set_sink_decoding`, and 128-bit vectorized `quarantine_corrupt_requests` (`tilelang_inputs.py`, `gpu_sink.py`, `tilelang_sampling.py`, `runner/mixin.py`, `vllm/0018`):**
   - Fuses `is_padding[0..num_tokens_after_padding)` initialization into `combine_sampled_and_draft_tokens` when `dead_rows` is active, saving a `padding_rows` kernel launch every decode step.
   - Pre-allocates 4-slot `flags`, `values`, `events`, `tokens`, and `num_tokens` rings in `SinkSampler`, caches `_drafter_spec_tokens(scheduler_output)` per step, elides redundant `_set_sink_decoding` H2Ds on steady decode batches, and vectorizes `quarantine_corrupt_requests_kernel` with 128-bit `T.vectorized` loads.
