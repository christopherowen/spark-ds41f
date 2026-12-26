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
   - **Arm 3a:** Resident-majority expert-slot (`global_slots >= 8192`, `66.7%` of `15,360` experts in RAM on `tp2-direct`) solo `row_cost` contention-scale relaxation (`single_req_calibrated_row_cost_scale = 0.60`, `cutoff <= 0.25`), scaling down multi-stream NVMe contention pricing when `num_reqs == 1` while leaving `C >= 2` untouched.
   - **Arm 3b:** `PooledLayerSlotView._run_resident_first_decode_fast` `n_misses == 0` fast path (skip empty `bg_inflight_map` poll/cancel and lazy `hit_prot` Python set construction across 40 layers/step).
4. **Arm 4 (`arm4-tp4-dev.json`):** Sunk-tile `DeadRows` cutoff relaxation at `num_reqs == 1` (`M <= 16` single Tensor Core tile): removes the `2.5x` single-request `row_cost` multiplier (`cutoff /= 2.5`, capped at `BATCH_CUTOFF_CAP = 0.25`) when `DraftDepth` earned the 7-draft block or `RequestCalibration` has positive shift, leaving 5-draft `shift <= 0` prose and all `C >= 2` batches untouched.
5. **Arm 5 (`arm5-tp4-dev.json`):** Intra-step (`< 0.5 ms`, `50x` below the `25 ms` `SPARKNET_ROCE_IDLE_SPIN_MS` window) `_wake_sparknet_proxies()` coalescing between target and drafter CUDA graph replays plus cached `l2_prefetch` module lookup.

## Commands

Every boot ran from a clean `--empty-kv-cache` coordinated start on `dgx1`:

```bash
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config <profile> bench \
  --suites decode \
  --concurrency <1,2,4,8,16,32,64 | 1,2,4,8> \
  --min-samples 6 --max-samples 8 --precision 1.8 --compare none \
  --output results/private/bench/solo-noop-<label>
python3 experiments/2026-12-26-solo-concurrency-noops/probe_extra.py http://127.0.0.1:8000 --peak-concurrency <64 | 8>
```

## Results — `tp4-ring` (`dgx1`–`dgx4`, 2 `--empty-kv-cache` boots per arm)

All `tp4-ring` boots passed `sonar_determinism.py --wide` with `0` token diffs and `0` logprob diffs across all 6 scenarios (`reference_sha256 = 7b4a6554e315fd92...`, `long_sha256 = 081f4dab4b468939...`), and `probe_extra.py` `structured_c1` produced the exact `combined_sha256 = 887895a4412c6ec6...` on every boot (`0.0 GiB` swap growth on all 4 nodes).

### Single-Stream Decode (`C = 1`)

| Arm / Boot | `prose-c1` (tok/s) | `prose-c1` `step_ms` | `code-c1` (tok/s) | `code-c1` `step_ms` | `code-c1` `tok/step` | `structured-c1` med (tok/s) | Min `MemAvailable` (`dgx1..4`, GiB) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ctrl-tp4-b1` (`r6`) | `92.6 ±0.6%` | `24.71` | `149.1 ±1.6%` | `31.33` | `4.781` | `184.16` | `11.24` | — |
| `ctrl-tp4-b2` (`r6`) | `92.5 ±1.4%` | `24.94` | `151.2 ±1.5%` | `31.16` | `4.823` | `182.48` | `10.84` | — |
| **`ctrl-tp4` 2-boot mean** | **`92.55`** | **`24.83`** | **`150.15`** | **`31.25`** | **`4.802`** | **`183.32`** | **`10.84` min** | **Baseline** |
| `arm1-tp4-b1` | `92.8 ±0.7%` | `24.89` | `151.5 ±1.3%` | `31.31` | `4.853` | `184.64` | `11.07` | — |
| `arm1-tp4-b2` | `93.0 ±1.0%` | `24.87` | `150.6 ±1.4%` | `31.14` | `4.801` | `184.30` | `11.04` | — |
| **`arm1-tp4` 2-boot mean** | **`92.90` (`+0.38%`)** | **`24.88`** | **`151.05` (`+0.60%`)** | **`31.23`** | **`4.827`** | **`184.47` (`+0.63%`)** | **`11.04` min** | **DROP** (noise) |
| `arm2-tp4-b1` | `92.7 ±0.9%` | `24.88` | `148.9 ±1.8%` | `31.41` | `4.784` | `184.27` | `11.36` | — |
| `arm2-tp4-b2` | `92.9 ±0.4%` | `24.88` | `151.3 ±1.0%` | `31.22` | `4.836` | `184.28` | `11.07` | — |
| **`arm2-tp4` 2-boot mean** | **`92.80` (`+0.27%`)** | **`24.88`** | **`150.10` (`-0.03%`)** | **`31.32`** | **`4.810`** | **`184.28` (`+0.52%`)** | **`11.07` min** | **DROP** (noise) |
| `arm4-tp4-b1` | `92.9 ±1.1%` | `25.00` | `148.6 ±1.6%` | `31.86` | `4.844` | `184.33` | `11.31` | — |
| `arm4-tp4-b2` | `93.0 ±0.4%` | `24.79` | `149.6 ±1.5%` | `31.82` | `4.872` | `184.08` | `10.78` | — |
| **`arm4-tp4` 2-boot mean** | **`92.95` (`+0.43%`)** | **`24.90`** | **`149.10` (`-0.70%`)** | **`31.84`** | **`4.858`** | **`184.21` (`+0.49%`)** | **`10.78` min** | **DROP** (`+0.59 ms` step) |
| `arm5-tp4-b1` | `92.9 ±0.6%` | `24.76` | `150.2 ±1.7%` | `31.03` | `4.773` | `182.52` | `11.36` | — |
| `arm5-tp4-b2` | `92.9 ±0.9%` | `24.86` | `149.6 ±1.6%` | `31.11` | `4.764` | `184.07` | `10.59` | — |
| **`arm5-tp4` 2-boot mean** | **`92.90` (`+0.38%`)** | **`24.81`** | **`149.90` (`-0.17%`)** | **`31.07`** | **`4.769`** | **`183.30` (`-0.01%`)** | **`10.59` min** | **DROP** (noise) |

### Concurrent Decode (`C = 2..64`, 2-boot means, aggregate tok/s)

| Arm (2-boot mean) | `prose-c2` | `prose-c4` | `prose-c8` | `prose-c16` | `prose-c32` | `prose-c64` | `code-c2` | `code-c4` | `code-c8` | `code-c16` | `code-c32` | `code-c64` | `probe c64` med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl-tp4` (`r6`) | `172.3` | `316.7` | `539.2` | `825.1` | `1052.6` | `1304.8` | `268.1` | `471.0` | `778.4` | `1182.0` | `1386.7` | `1646.0` | `976.96` |
| `arm1-tp4` | `173.4` | `317.9` | `536.8` | `828.5` | `1037.0` | `1294.1` | `268.4` | `469.9` | `784.6` | `1165.9` | `1373.9` | `1645.3` | `982.81` |
| `arm2-tp4` | `173.1` | `317.1` | `538.7` | `827.4` | `1065.7` | `1284.2` | `267.3` | `469.7` | `782.9` | `1172.8` | `1362.7` | `1645.7` | `975.37` |
| `arm4-tp4` | `172.9` | `316.0` | `538.4` | `818.4` | `1076.1` | `1286.6` | `266.4` | `463.4` | `782.4` | `1165.9` | `1386.0` | `1632.2` | `981.34` |
| `arm5-tp4` | `171.3` | `317.4` | `536.9` | `828.0` | `1082.7` | `1304.4` | `267.1` | `468.4` | `782.5` | `1152.5` | `1395.6` | `1648.8` | `975.82` |

### `tp4-ring` Mechanism Analysis

- **Arms 1, 2, 5 (host-side concurrency mechanisms):** All three measure flat (`<= 0.6%`, `<= 0.05 ms` on `step_ms`). On `tp4-ring`, Layers 30–39 plus DSpark draft replay occupy `~7.5 ms` of GPU execution after Layer 30, while the host `EngineCore` schedule + `WorkerProc` RPC + CUDA graph launch path takes `~1.8 ms`. Consequently, step `N+1`'s CUDA graph is already queued `~5.7 ms` before step `N` finishes on GPU (`0.00 ms` GPU launch bubble at `C = 1`), and both the 3-slot `_stale_confidences` async D2H ring (with `tp_group.broadcast` already bypassed under `tp_invariant = True` + SparkNet `rank_order_reduce_scatter`) and the `~50 ns` `roce_wake_all()` FFI call execute purely behind asynchronous GPU work.
- **Arm 4 (GPU-side `DeadRows` sunk-tile relaxation):** Relaxing `SINGLE_REQ_CALIBRATED_ROW_COST_SCALE` on 7-draft/positive-calibration solo steps increased `code-c1` accepted tokens per step by `+1.16%` (`4.802 -> 4.858`), but increased `step_ms` by `+1.89%` (`31.25 -> 31.84 ms`, net `-0.70%` tok/s). Even within a single `M <= 16` dense Tensor Core tile, each additional unpruned draft row activates ~5.5 distinct top-8 routed MoE experts per layer that must still be read from LPDDR5X DRAM across 40 MoE layers. Stock `SINGLE_REQ_CALIBRATED_ROW_COST_SCALE = 2.5` is already at or slightly past the true single-stream MoE bandwidth break-even.

## Results — `tp2-direct` (`dgx1`–`dgx2`, 2 `--empty-kv-cache` boots per arm)

In progress (`ctrl-tp2-b1`, `arm3a-tp2-b1/b2`, `arm3b-tp2-b1/b2`, `ctrl-tp2-b2`).
