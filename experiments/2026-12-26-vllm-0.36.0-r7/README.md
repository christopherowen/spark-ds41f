# vLLM v0.36.0 + One-Spark 8-Seat & Device-Slot Expert Offload (`r7`, `2026-12-27`)

## Base & Image

- Base merge: `00dec7987c3` (`exp/2026-12-25-vllm-0.36.0`, `r6`) + `d1f446b3c8f` (`exp/2026-12-26-one-spark-seats`).
- Build commit: `a6d5d1cf9cc1607c8b09374dd33ef28169db849d` (`packages/spark_ds41` tree `a761b6c443388d066c7039262d9c2a6727b8ee7e6554e6eafe5b31c8381f3a2f`, identical at `813c4cb191b08642d832993cc79064bdb21ba90d`).
- Image: `spark-ds41f:exp-vllm-0-36-0-r7` (also tagged `spark-ds41f:1226`), built on `spark-0013` and distributed to `dgx1`..`dgx4`:
  - Image ID: `sha256:28c00d95005f8596d22a5d27e241a0212826a214c893aa54d5eb8acf1ef3a9d2`
  - `_expert_slots_reader` ABI 9 prebuilt in `/opt/spark-ds41f/native/expert_slots/bc8d7991d7b0cc2fc50c78d9/_expert_slots_reader.cpython-314-aarch64-linux-gnu.so`
  - Zero runtime `container.mounts`.

## Intended Variables Over `r6`

1. **`tp1` (`tp1.json` / `tp1-dev.json`):**
   - `sizing`: `max_num_seqs = 8` (`1–48` PIECEWISE CUDA graphs), `max_num_batched_tokens = 32816` (`long_prefill_token_threshold = 32768`, exact 256-token block-aligned), `kv_cache_memory_bytes = 2,751,463,424` (`2.5625 GiB` GPU KV + `128 GiB` NVMe KV ring), `renderer_num_workers = "auto"`.
   - `expert_offload`: `global_slots = 5346`, `slot_memory = "device"`, `prefill_next_use = true`, `prefill_scratch_in_slots = true`, `prefill_memory_slots = 400`, `pair_eviction = true`.
   - `scheduler.prefill_layer_segments`: `min_tokens = 4096`, `max_tokens = 8192`.
   - `speculative.adaptive_verification_row_cost = 0.38` (with live-row `OnlineStepCostModel` across all stream counts and uncapped NVMe break-even cutoff).
2. **`tp2-direct` & `tp2-switched` (`tp2-direct.json`, `tp2-switched.json`):**
   - `expert_offload.slot_memory = "device"` (L2-cached `cudaMalloc` resident expert slots with 192 MiB pinned staging ring + async copy stream in `_reader.c` ABI 9).
3. **`tp3-*` & `tp4..tp8`:**
   - Unchanged runtime settings (all new expert-offload options are opt-in and off when `expert_offload` is disabled).

## Unit & GPU Kernel Verification (`spark-0013`)

- Host unit test suite (`python3 -m unittest discover -s tests`): **1,351 passed, 2 skipped, 0 failed**.
- `bin/spark doctor` across all 24 `r7` profiles (`tp*.json` + `tp*-dev.json`): **configuration OK** on every profile; `build check`: **OK**.
- Container GPU MoE / `_reader.c` ABI 9 / `slot_memory="device"` & `"pinned"` / `prefill_plan` / `prefill_pause_only_for_work` / `adaptive_verification` `pytest` suite: **204 passed, 2 skipped, 0 failed** (`244.07 s`).

## Live Qualification Commands

```bash
# tp1 on dgx4 (two --empty-kv-cache boots)
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp1-dev.json cluster start --replace --change-shape --empty-kv-cache --apply
bin/spark sonar determinism http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp1-dev.json bench --cool-below 57 --suites quality --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp1-dev.json bench --cool-below 57 --suites decode --concurrency 1,2,4,8 --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp1-dev.json bench --cool-below 57 --suites prefill --prefill-text source --prefill-sizes 8192,32768,65536,131072 --prefill-repeats 2 --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp1-dev.json bench --cool-below 57 --suites admission --compare none
PYTHONPATH="$(bin/spark sonar --path)" python3 experiments/2026-12-26-expert-read-options/mixed.py http://127.0.0.1:8000 /tmp/r7-qual/tp1-b1-mixed.json

# tp2-direct on dgx1..dgx2 (two --empty-kv-cache boots)
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp2-direct-dev.json cluster start --replace --change-shape --empty-kv-cache --apply
bin/spark sonar determinism http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp2-direct-dev.json bench --cool-below 57 --suites quality --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp2-direct-dev.json bench --cool-below 57 --suites decode --concurrency 1,2,4,8 --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp2-direct-dev.json bench --cool-below 57 --suites prefill --prefill-text source --prefill-sizes 8192,32768,65536,131072 --prefill-repeats 2 --compare none

# tp4-ring on dgx1..dgx4 (--empty-kv-cache parity & determinism verification)
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp4-dev.json cluster start --replace --change-shape --empty-kv-cache --apply
bin/spark sonar determinism http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark sonar determinism http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide --no-logprobs
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp4-dev.json bench --cool-below 57 --suites quality --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp4-dev.json bench --cool-below 57 --suites decode --concurrency 1,8,32,64 --compare none
bin/spark --cluster-config experiments/2026-12-26-vllm-0.36.0-r7/tp4-dev.json bench --cool-below 0 --suites prefill --prefill-text source --prefill-sizes 32768,131072,262144 --prefill-repeats 2 --compare none
```

## Measured Results

### 1. `tp1` (`dgx4`, 2 `--empty-kv-cache` boots, 8 seats, 32K prefill batch, 5,346 GPU device slots + slot lending)

- **Gates:**
  - Startup free memory after 52 PIECEWISE CUDA graphs: `6.82 GiB` (`kv_cache = 2.56 GiB`, `1,108,769` GPU KV tokens + `128 GiB` NVMe KV ring).
  - Wide `sonar determinism` (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`): `identical = true`, **0 token diffs, 0 logprob diffs** (`long_text_sha256 = 1d8fc6ceb1f94c6326d6d5483d258fcb2e179e9869325b245d105c2219bf69fd`).
  - `quality`: **LRU 5/5** (`min MemAvailable 6.80 GiB`, `0.0 GiB` swap growth).
- **Decode (`aggregate / decode-window tok/s`):**

| Case | Boot 1 | Boot 2 | 2-Boot Mean | Step Time (Boot 1 / Boot 2) |
| --- | ---: | ---: | ---: | ---: |
| `prose-c1` | `17.9 / 18.5` | `18.0 / 18.6` | **`17.95 / 18.55`** | `125.20 / 122.97 ms` |
| `prose-c2` | `37.0 / 38.6` | `37.4 / 38.8` | **`37.20 / 38.70`** | `108.86 / 106.10 ms` |
| `prose-c4` | `71.1 / 73.6` | `72.2 / 74.7` | **`71.65 / 74.15`** | `113.22 / 109.97 ms` |
| `prose-c8` | `125.2 / 129.5` | `127.6 / 131.7` | **`126.40 / 130.60`** | `126.63 / 123.54 ms` |
| `code-c1` | `21.6 / 22.8` | `22.4 / 23.6` | **`22.00 / 23.20`** | `175.17 / 169.51 ms` |
| `code-c2` | `40.6 / 42.8` | `41.4 / 43.4` | **`41.00 / 43.10`** | `146.90 / 144.82 ms` |
| `code-c4` | `80.5 / 85.8` | `83.8 / 88.5` | **`82.15 / 87.15`** | `155.09 / 146.51 ms` |
| `code-c8` | `146.7 / 154.4` | `148.6 / 156.1` | **`147.65 / 155.25`** | `163.93 / 161.51 ms` |

- **Source-text Prefill (`--prefill-text source`, tok/s):**
  - `8,192`: `762.2` | `760.5` -> **`761.4 tok/s`**
  - `32,768`: `2,236.8` | `2,229.9` -> **`2,233.4 tok/s`**
  - `65,536`: `2,569.7` | `2,555.5` -> **`2,562.6 tok/s`**
  - `131,072`: `2,861.0` (`2,928` peak) | `2,848.1` (`2,929` peak) -> **`2,854.6 tok/s`**
- **Admission & Dynamic Prefill Slot-Lending Stress (`mixed.py`):**
  - `admission` (`4 x 65,536`): Boot 1 **pass** (`peak KV 41%`, `6.343 tok/s/stream`, `min MemAvailable 3.35 GiB`); Boot 2 **pass** (`peak KV 41%`, `6.465 tok/s/stream`, `min MemAvailable 3.83 GiB`).
  - `mixed.py` (`57,876`-token prompt arriving beside 2 active 700-token decodes):
    - Boot 1: `errors = {}`, `lowest_mem_gib = 3.31 GiB`, `first_token_s = 85.38 s`, `mean_s = 1.643 s`
    - Boot 2: `errors = {}`, `lowest_mem_gib = 3.76 GiB`, `first_token_s = 86.67 s`, `longest_s = 1.85 s`, `mean_s = 1.518 s`
  - `0.0 GiB` swap growth and `0.0 ms` thermal slowdown across both boots.

### 2. `tp2-direct` (`dgx1`–`dgx2`, 2 `--empty-kv-cache` boots, 8 seats, 16K prefill batch, 10,240 GPU device slots/rank)

- **Gates:**
  - Startup free memory after 56 PIECEWISE CUDA graphs: `9.54 GiB` (`kv_cache = 3.00 GiB`, `2,601,528` GPU KV tokens + `128 GiB/rank` NVMe KV ring).
  - Wide `sonar determinism` (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`): `identical = true`, **0 token diffs, 0 logprob diffs** (`long_text_sha256 = 1d8fc6ceb1f94c6326d6d5483d258fcb2e179e9869325b245d105c2219bf69fd`).
  - `quality`: **LRU 5/5** (`min MemAvailable 7.30 / 9.06 GiB`).
- **Decode (`aggregate / decode-window tok/s`):**

| Case | Boot 1 | Boot 2 | 2-Boot Mean | Step Time (Boot 1 / Boot 2) |
| --- | ---: | ---: | ---: | ---: |
| `prose-c1` | `43.9 / 44.2` | `43.8 / 44.2` | **`43.85 / 44.20`** | `49.55 / 49.65 ms` |
| `prose-c2` | `79.1 / 80.2` | `79.5 / 80.6` | **`79.30 / 80.40`** | `47.38 / 47.45 ms` |
| `prose-c4` | `152.2 / 154.3` | `151.4 / 153.4` | **`151.80 / 153.85`** | `49.40 / 49.48 ms` |
| `prose-c8` | `277.5 / 281.8` | `276.2 / 280.4` | **`276.85 / 281.10`** | `55.47 / 55.57 ms` |
| `code-c1` | `57.9 / 58.7` | `57.3 / 58.1` | **`57.60 / 58.40`** | `59.61 / 59.89 ms` |
| `code-c2` | `108.5 / 110.9` | `108.6 / 111.0` | **`108.55 / 110.95`** | `55.23 / 55.41 ms` |
| `code-c4` | `205.0 / 209.4` | `204.9 / 209.4` | **`204.95 / 209.40`** | `57.62 / 57.77 ms` |
| `code-c8` | `369.5 / 378.3` | `367.1 / 375.9` | **`368.30 / 377.10`** | `64.97 / 65.66 ms` |

- **Source-text Prefill (`--prefill-text source`, tok/s):**
  - `8,192`: `3,278.8` | `3,364.6` -> **`3,321.7 tok/s`**
  - `32,768`: `5,106.4` | `5,148.7` -> **`5,127.6 tok/s`**
  - `65,536`: `5,684.7` | `5,742.8` -> **`5,713.8 tok/s`**
  - `131,072`: `5,893.9` (`6,098` peak) | `5,938.4` (`6,134` peak) -> **`5,916.2 tok/s`**
- **Memory & Thermals:** `min MemAvailable` `6.02–10.12 GiB` (`dgx1`) / `7.93–12.19 GiB` (`dgx2`), `0.0 GiB` swap growth, `0.0 ms` thermal slowdown.

### 3. `tp4-ring` Parity & 64-Sequence Verification (`dgx1`–`dgx4`, `--empty-kv-cache`)

- **Gates:**
  - Wide `sonar determinism` with logprobs AND `--no-logprobs`: `identical = true`, **0 token diffs, 0 logprob diffs** across all 6 scenarios (`reference_text_sha256 = 8a1b3c577df0395c581a3d3cd64396d27e9c9f4bd6dbd9d9b61fde6ba6345378`, `long_text_sha256 = 1d8fc6ceb1f94c6326d6d5483d258fcb2e179e9869325b245d105c2219bf69fd`).
  - `quality`: **LRU 5/5**.
- **64-Sequence Decode (`aggregate / decode-window tok/s`):**
  - `prose`: `c1` **`93.2 / 94.2`** (`24.88 ms`), `c8` **`541.3 / 554.7`**, `c32` **`1,102.2 / 1,123.2`**, `c64` **`1,304.2 / 1,317.8`**.
  - `code`: `c1` **`146.1 / 149.4`** (`30.30 ms`), `c8` **`773.5 / 804.7`**, `c32` **`1,398.0 / 1,438.6`**, `c64` **`1,692.8 / 1,719.8`**.
- **Source-text Prefill (`--prefill-text source`, tok/s):**
  - `32,768`: **`15,497.3 ±1.7%`**; `131,072`: **`16,608.0 ±4.5%`**; `262,144`: **`16,318.7 ±0.4%`**.
- **Memory & Thermals:** `min MemAvailable` `9.70–13.15 GiB` across `dgx1`..`dgx4`, `0.0 GiB` swap growth, `0.0 ms` thermal slowdown.

## Conclusion

**Promoted into `spark-ds41f-1226`.** Moving `tp1` and `tp2-*` resident expert pools into L2-cached GPU device memory (`slot_memory = "device"`, `_reader.c` ABI 9) and enabling `tp1` dynamic prefill slot lending (`prefill_scratch_in_slots`, `prefill_memory_slots = 400`, `32K` prefill batch, `8` seats), `prefill_next_use`, `pair_eviction`, and live-row `OnlineStepCostModel` (`row_cost = 0.38`) delivers 8-seat single-Spark throughput up to `147.7 / 155.3 tok/s` (`code-c8`), `2,855 tok/s` 131K source prefill on `tp1`, `368.3 / 377.1 tok/s` (`code-c8`) and `5,916 tok/s` 131K source prefill on `tp2-direct`, and preserves full 64-sequence `tp4-ring` performance (`1,693 / 1,720 tok/s` `code-c64`, `16,608 tok/s` 131K source prefill) and determinism across all shapes.
