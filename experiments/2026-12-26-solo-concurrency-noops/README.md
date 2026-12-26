# Solo Concurrency No-Op Screening (`2026-12-26`)

## Goal & Keep Criteria

Screen five multi-stream concurrency mechanisms in the decode critical path so each becomes a zero-cost no-op (or single-tile equivalent) when `num_reqs == 1` (`waiting == 0`), keeping **only** arms that satisfy **both** criteria across at least two `--empty-kv-cache` boots:

1. **Boosts single-stream decode** (`code-c1`, `prose-c1`, `structured-c1`), and
2. **Does not hurt concurrent decode** (`c2..c64` on `tp4-ring`; `c2..c8` on `tp2-direct`),
3. **Preserves exact model outputs** (`0` greedy/determinism/SHA-256 diffs).

## Base

- Base commit: `00dec7987c3` (`exp/2026-12-25-vllm-0.36.0`, image `spark-ds41f:exp-vllm-0-36-0-r6` built from `4a931a407323`).
- Nodes: `dgx1`–`dgx4` (`tp4-ring` and `tp2-direct`), kernel `7.0.0-1027-nvidia-64k`, NVIDIA driver `580.196.07`, `dgx-spark-memory-saver 0.4.2`.
- Screening method: isolated single-variable read-only Python bind mounts (`overlays/arm<N>/`) over `spark-ds41f:exp-vllm-0-36-0-r6`, verified via `[solo-noop armN]` startup log lines on every boot.

## Isolated Single-Variable Arms

1. **Arm 1 (`arm1-tp4-dev.json`):** `late_admission` no-op on solo pure-decode steps (`len(running) == 1`, `not waiting`, `not continues_prefill`). Skips `StepReachedLayer(self.event)` `cuEventSynchronize` at Layer 30 and queues step `N+1` at Layer 0 behind step `N`, while re-engaging Layer-30 late admission immediately when a second request arrives or during chunked prefills.
2. **Arm 2 (`arm2-tp4-dev.json`):** `AdaptiveVerificationManager` solo confidence copy/sync/sort fast path (`num_reqs == 1`). Copies only the single active slot slice `(1, step_steps)` instead of `(max_slot, 32)`, checks `cuEventQuery` before blocking sync, and bypasses 2D mask/sort on 1-row `cumprod` (0-ULP identical `draft_budget`, `_step_cutoff`, and `RequestCalibration`).
3. **Arm 3 (`arm3a-tp2-dev.json`, `arm3b-tp2-dev.json` on `tp2-direct`):**
   - **Arm 3a:** Resident-majority expert-slot (`global_slots >= 8192`, `66.7%` of experts in RAM on `tp2-direct`) solo `row_cost` contention-scale no-op (`single_req_calibrated_row_cost_scale = 1.0`, `cutoff <= 0.25`), removing multi-stream NVMe contention pricing when `num_reqs == 1` while leaving `C >= 2` untouched.
   - **Arm 3b:** `PooledLayerSlotView._run_resident_first_decode_fast` `n_misses == 0` fast path (skip empty `bg_inflight_map` poll/cancel and lazy `hit_prot` Python set construction across 40 layers/step).
4. **Arm 4 (`arm4-tp4-dev.json`):** Sunk-tile `DeadRows` cutoff relaxation at `num_reqs == 1` (`M <= 16` single Tensor Core tile): removes the `2.5x` single-request `row_cost` multiplier when `DraftDepth` earned the 7-draft block or `RequestCalibration` has positive shift, and caps `one_stream` cutoff at `BATCH_CUTOFF_CAP` (`0.25`), leaving 5-draft `shift <= 0` prose and all `C >= 2` batches untouched.
5. **Arm 5 (`arm5-tp4-dev.json`):** Intra-step (`< 0.5 ms`, `50x` below the `25 ms` RoCE proxy spin window) `_wake_sparknet_proxies()` coalescing between target and drafter CUDA graph replays plus cached `l2_prefetch` module lookup.

## Results (Populated as Runs Complete)

Pending live cluster execution on `dgx1`–`dgx4`.
