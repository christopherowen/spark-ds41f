# candidate-91

**Status: measured on `tp4-ring`, `tp2-direct` and `tp1` (`r1` / `exp-vllm-0-36-0-r7`), with `tp4-switched` and `tp2-switched` covered on `r6` and `page-kind-sort`.** Base: `candidate-90` (`408d19a2352`) + `origin/main` (`954444a8170`). Image: `spark-ds41f:exp-candidate-91-r1` (`sha256:28c00d95005f8596d22a5d27e241a0212826a214c893aa54d5eb8acf1ef3a9d2`, built on `spark-0013` as `spark-ds41f:exp-vllm-0-36-0-r7` and distributed identically across `dgx1`..`dgx4` and `spark-0013`), twelve pure-TP shapes (`tp1` through `tp8-switched`), each with a `-dev` twin.

## Changes since candidate-90

1. **Canonical vLLM `v0.36.0` rebase (`experiments/2026-12-25-vllm-0.36.0/`).** Rebases the 58-patch runtime seam stack onto upstream `vllm-project/vllm` `v0.36.0` (`770a0d5eab90`, official ARM64 `cu135-nightly-5443de9e9754` base `sha256:5a78b7a25a6b...`), preserving every `candidate-90` runtime feature and greedy/coupled verification path with byte-identical outputs (`edcd1f66a2b7`, `KL = 0.000e+00`).
2. **Side-stream mHC mixes projection (`#1507`, `experiments/2026-12-25-mhc-mixes-side-stream/`).** Moves the 1- to 16-row `mhc_mixes` projection onto its own dedicated CUDA stream (separate from `aux_stream` while keeping `> 16`-row Sinkhorn iterations on high priority), removing launch contention with decode entry work.
3. **Resident expert slots in L2-cached GPU device memory on `tp1` and `tp2-*` (`experiments/2026-12-26-resident-experts-gpu-memory/`).** GB10's GPU L2 caches `cudaMalloc` allocations (`1,920 GB/s` re-read, `683 GB/s` 4x tile reuse) whereas `cudaHostAlloc` bypasses L2 (`222 GB/s`). `expert_offload.slot_memory = "device"` allocates resident expert pools in `cudaMalloc` memory on `tp1` and `tp2-*`, fed by a 192-piece (`192 MiB`) pinned staging ring and async CUDA copy stream in `_reader.c` (ABI 9) with non-blocking `drain_ready_cqes`.
4. **One-Spark 8-seat concurrency, 32K prefill chunks, dynamic slot lending, next-use read-ahead, pair eviction, and live-row draft pricing (`experiments/2026-12-26-one-spark-seats/`, `expert-read-options/`, `prompt-memory-slots/`, `draft-row-price/`, `2026-12-25-pair-eviction/`).** On `tp1`:
   - `max_num_seqs = 8` (`1..48` PIECEWISE CUDA graphs), `max_num_batched_tokens = 32816` (`long_prefill_token_threshold = 32768`, 256-token block-aligned), `kv_cache_memory_bytes = 2,751,463,424` (`2.5625 GiB` GPU KV + `128 GiB` NVMe KV ring), `global_slots = 5346`.
   - `prefill_scratch_in_slots = true` and `prefill_memory_slots = 400` lend MoE prefill scratch (`3.8 GiB`) and PyTorch prompt workspace (`6.65 GiB`) out of tail expert slots during `>= 1,024`-token prompt steps (`scheduler.prefill_layer_segments`: `min_tokens = 4096`, `max_tokens = 8192`) and return them four decode steps later.
   - `prefill_next_use = true` lends CED layers `20..39` slots to layers `0..19` with background read-ahead; `pair_eviction = true` weights eviction candidates by step co-occurrence (`-19%..-21%` misses); and `OnlineStepCostModel` prices `_live_rows` across all stream counts (`adaptive_verification_row_cost = 0.38`, uncapped NVMe break-even cutoff).
5. **16K prefill batch on `tp2-*` (`experiments/2026-12-26-tp1-tp2-prefill-batch/`).** Raises `max_num_batched_tokens` to `16432` (`long_prefill_token_threshold = 16384`) on `tp2-direct` and `tp2-switched`.
6. **Pre-start GB10 DRAM-half free-memory sorting (`experiments/2026-12-27-page-kind-sort/`).** `spark_ds41f/free_memory.py` orders free buddy blocks one 64 GiB DRAM half at a time inside `cluster start`'s `defragment_buddy_memory` (`~1.7 s`), avoiding the `7%..9%` GPU memory-read slowdown of mixed-half allocations (`247..255 GB/s` vs `229..235 GB/s`).
7. **Host kernel, driver, memory-saver, and fan-control floors (`experiments/2026-12-26-driver-580-196-07/`, `fix/2026-12-25-memory-saver-580.196.07`, `fix/2026-12-27-fan-control-0.1.7`).** Advances `host.kernel.release` on candidate profiles to `7.0.0-1027-nvidia-64k` (`7.0.0-1027-nvidia` on `tp3-triangle-4k`), enforces minimum kernel `7.0.0-1027` + NVIDIA driver `580.196.07` + `dgx-spark-memory-saver` `0.4.2` in `doctor`, and pins `dgx-spark-fan-control` `0.1.7` (recovering alongside `nvidia-ffa-ec` on `>= 7.0.0-1022` and extending the service retry window to 100 s across consecutive EC hangs).
8. **DSML JSON streaming & RoCE collective slicing fixes (`#1501`, `#1502`, `#1505`).** Fixes unconstrained DSML JSON object/array container streaming (`#1501`), MoE resident-pack allocator cache hygiene (`#1502`), and per-rank `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES // world_size` slicing in `_roce_all_gather_chunk_rows` for 64-sequence TP5..TP8 Engram gathers (`#1502`, `#1505`).

All changes preserve the model's exact arithmetic. Five concurrency-bypass arms (`experiments/2026-12-26-solo-concurrency-noops/`) and edit-learning copy-draft replay (`experiments/2026-12-27-copy-drafts-learn-edits/`) were measured, recorded, and left out.

## Results

### 1. `tp1` (`dgx4`, 2 `--empty-kv-cache` boots, 8 seats, 32K prefill batch, 5,346 GPU device slots + slot lending)

- **Gates:** Wide `sonar determinism` 6/6 (`0` token/logprob diffs, `long_text_sha256 = 1d8fc6ceb1f9...`), `quality` 5/5, startup free memory `6.82 GiB` after 52 PIECEWISE CUDA graphs.
- **2-boot mean decode (`aggregate / decode-window` tok/s):**
  - `prose` `c1 / c2 / c4 / c8`: **`18.0 / 18.6`**, **`37.2 / 38.7`**, **`71.7 / 74.2`**, **`126.4 / 130.6`**
  - `code` `c1 / c2 / c4 / c8`: **`22.0 / 23.2`**, **`41.0 / 43.1`**, **`82.2 / 87.2`**, **`147.7 / 155.3`**
- **2-boot mean `source` prefill:** `8K` **`761 tok/s`**, `32K` **`2,233 tok/s`**, `64K` **`2,563 tok/s`**, `131K` **`2,855 tok/s`** (`2,929` peak).
- **Admission & dynamic slot-lending stress (`mixed.py`):** `4 x 65,536` admission **pass** on both boots (`peak KV 41%`, `min MemAvailable` **`3.35 / 3.83 GiB`**); 58K-token prompt arriving beside two active 700-token decodes **`0` errors**, `lowest_mem_gib` **`3.31 / 3.76 GiB`** (steady guard `2.0 GiB`), `0.0 GiB` swap growth.

### 2. `tp2-direct` (`dgx1`–`dgx2`, 2 `--empty-kv-cache` boots, 8 seats, 16K prefill batch, 10,240 GPU device slots/rank)

- **Gates:** Wide `sonar determinism` 6/6 (`0` token/logprob diffs, `long_text_sha256 = 1d8fc6ceb1f9...`), `quality` 5/5, startup free memory `9.54 GiB`.
- **2-boot mean decode (`aggregate / decode-window` tok/s):**
  - `prose` `c1 / c2 / c4 / c8`: **`43.9 / 44.2`**, **`79.3 / 80.4`**, **`151.8 / 153.9`**, **`276.9 / 281.1`**
  - `code` `c1 / c2 / c4 / c8`: **`57.6 / 58.4`**, **`108.6 / 111.0`**, **`205.0 / 209.4`**, **`368.3 / 377.1`**
- **2-boot mean `source` prefill:** `8K` **`3,322 tok/s`**, `32K` **`5,128 tok/s`**, `64K` **`5,714 tok/s`**, `131K` **`5,916 tok/s`** (`6,134` peak; `+10.8%` over pinned host slots).
- **Memory:** `min MemAvailable` **`6.02–10.12 GiB`** (`dgx1`) / **`7.93–12.19 GiB`** (`dgx2`), `0.0 GiB` swap growth.

### 3. `tp4-ring` (`dgx1`–`dgx4`, 64 seats, 18K prefill batch)

- **Gates & unit suites:** `1,352` host unit tests passed (`2` skipped, `0` failed); `204` container GPU MoE / `_reader.c` ABI 9 `pytest` tests passed (`0` failed); `14,757` passed across all `249` `release_tests` gate files (`0` failed); wide `sonar determinism` 6/6 both with logprobs and `--no-logprobs` (`0` diffs); `batch_invariance_gate --repeats 10` `0` mismatches; `tool_gate` `120/120` strict PASS (`stock` + `weightless` `L1-30 alpha=1.25`); 4-endpoint LoRA co-batch `0.0-ULP`; `kv_restore_gate` `48/48` pre + `21/21` post `0` failures; `2,283`-item Vision Eval `84.71%` (`0` diffs).
- **64-sequence decode (`r1` / `r7`, `aggregate / decode-window` tok/s):**
  - `prose` `c1 / c8 / c32 / c64`: **`93.2 / 94.2`** (`24.88 ms`), **`541.3 / 554.7`**, **`1,102.2 / 1,123.2`**, **`1,304.2 / 1,317.8`**
  - `code` `c1 / c8 / c32 / c64`: **`146.1 / 149.4`** (`30.30 ms`), **`773.5 / 804.7`**, **`1,398.0 / 1,438.6`**, **`1,692.8 / 1,719.8`**
- **4-boot ABBA with DRAM-half free-memory sort (`experiments/2026-12-27-page-kind-sort/`):** `prose-c1` **`93.00 / 93.35 tok/s`** (`+1.0%`), `code-c1` **`154.01 / 153.64 tok/s`** (`+0.6%`), `code-c8` **`809.93 / 812.16 tok/s`** (`+0.3%`), `32K` prefill **`16,003 / 15,865 tok/s`** (`+1.8%`), `131K` prefill **`16,512 / 16,585 tok/s`** (`+0.6%`); `262K` `source` prefill **`16,319 tok/s`**.
- **2-boot release-suite comparison vs `spark-ds41f-1221` (`r6`):** **23 better / 5 same / 0 worse** across all 28 headline rows (`grid -2.79%`, `c1 +1.36%` paired, `c8 +11.49%` paired, `c16 +19.01%` paired, `c32 +31.41%` paired, `32K..1M` `source` prefill `+10.55%..+15.94%`, `min MemAvailable` `8.69–13.15 GiB`, `0.0 GiB` swap growth).

## Not yet covered on `r1`

- Live 64-sequence boots on `tp6-switched` and `tp8-switched` (carrying the `#1505` `max_collective // world_size` Engram gather slicing fix) and `tp5-switched` / `tp7-switched`.
- Fresh `r1` boots on `tp3-triangle`, `tp3-switched`, `tp3-triangle-4k`, and `tp2-switched` (`slot_memory = "device"`).
- 1-hour `AgentX` rerun on the 8-seat / 32K-batch `tp1` profile (`r6` passed 1-hour `AgentX` `c=4` on 4-seat `tp1` with `0` errors and `97.62%` prefix hit rate).
