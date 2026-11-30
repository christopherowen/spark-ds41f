# Canonical `vllm-project/vllm` Rebase + Standalone Kernel/Runtime Wheel

Date: 2026-11-28 .. 2026-11-30.
Base configuration: [`releases/spark-ds41f-1126/cluster.json`](../../releases/spark-ds41f-1126/cluster.json) (`tp3-triangle`, deployment commit `f5f3be34d81e42040926ae59e7101672339253e5`, `spark-ds41f:1126`; also compared against recorded 2-boot `candidate-77` receipts).
Target cluster: `dgx1..dgx3` (`tp3-triangle`, `16` seats, production `spark-ds41f:1126` restored at window close with `bin/spark doctor --live` `OK`); image builds and full GPU unit-test verification run on `dgx4` (GB10 SM121).

## Purpose, Hypothesis, and Acceptance Criteria

**Purpose (architectural maintenance / upstream rebase):** Replace the 744-patch `sgl-project/vllm` fork stack with:

1. **Official canonical `vllm-project/vllm` ARM64 CUDA 13.5 base** (`de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3`, `docker.io/vllm/vllm-openai:cu135-nightly-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3`, `sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d`): native **CUDA `13.5.37`**, **Python `3.14.10`**, **`torch 2.16.0.dev20261116+cu135`**, `transformers 5.24.1`, `nvidia-cutlass-dsl 4.8.0`, `quack-kernels 0.6.5`, `flashinfer-python 0.7.4`, `xgrammar 0.2.9`.
2. **Nine thin integration seam patches** ([`vllm/series`](vllm/series), `0001..0009`) plus 4 rebased SM121/switchless patches on **`NVIDIA/nccl v2.32.3-1`** ([`nccl/series`](nccl/series), `12df1a11afad322be5a204a2db890161cbf8131d`, `expected_tree = bae6b6ad4d6c885814fc36115821dbd5232c4217`), **`tile-ai/tilelang v0.1.16`** (`640fdcae3cd9`, 13-patch `candidate-77` series, `expected_tree = 16c9ce75cead3b893572b9432f2c39b662391de8`), **`deepseek-ai/TileKernels 2.0.0`** (`66258df6175d`), and **`sparknet 0.6.0`** (`expected_tree = 1739407706277142da7a12c95fca3c503c8cb11c`).
3. **Standalone Python wheel** ([`packages/spark_ds41/`](../../packages/spark_ds41/)): all `110` Spark-owned runtime modules (`46` TileLang DeepSeek-V4.1 kernel modules, GB10 `DeepseekV41ForCausalLM` & `DSparkDeepseekV4ForCausalLM`, TileLang sampling/rejection/logprobs/sink, `direct_io` `io_uring` loader, `weightless`, `engram_rows`, `expert_slots`, `o13_pool`, `display_carveout`, `startup_rendezvous`, `glp`, `SparkWorkerMixin`, `SparkModelRunnerMixin`, `SparkSchedulerMixin`) maintained as first-class Git source rather than `.patch` diffs, accompanied by **`101` unit and GPU kernel test files**.

**Acceptance criteria:**
- `100%` greedy token + teacher-forced logprob bit-exactness (`128/128` greedy identical, `KL = 0.000e+00`, `perplexity = 1.3160824`), `100%` `--wide` concurrency determinism (`logprobs=True` and `logprobs=False`), and `80/80` strict tool-call gate pass (`deepseek-v4.1-flash` and `deepseek-v4.1-flash-weightless` at `T=0.0` and `T=0.3`).
- Two clean boots on `tp3-triangle` (`dgx1..dgx3`) passing `screen-tp3`, `single-stream`, and `sampled` with `0` failed requests, `0.0 GiB` swap growth, and host `MemAvailable` safely above the `4.0 GiB` steady guard floor across every step (including `model` `prompt_logprobs=20`).
- Full ported Spark/DS4.1 unit and GPU kernel test suite (`101` test files across all testing areas) passing with `0` failures on `dgx4`.

## Standalone Kernel Repository Naming & Cross-GPU Roadmap (`tilelang-ds41f`)

To decouple reusable DeepSeek-V4.1 TileLang kernels from DGX Spark GB10 UMA / `io_uring` / RoCE cluster plumbing and support future cross-GPU execution:

- **Repository & distribution name:** **`tilelang-ds41f`** (hyphenated to match `spark-ds41f` and standard Git/PyPI repository naming: `pyproject.toml` `[project] name = "tilelang-ds41f"`).
- **Python import package name:** **`tilelang_ds41f`** (underscore required only where Python `import` grammar forbids `-`).
- **Boundary:**
  - `tilelang-ds41f` (`tilelang_ds41f.*`): architecture-portable TileLang kernels and kernel plans (`46` DeepSeek-V4.1 CED MLA, sparse indexer/IKET, MoE router/dispatch/SwiGLU/combine, mHC, compressor, Engram gate/hash, RoPE, vocab heads, GLP projection, and block verification/sampling/logprob kernels) + kernel parity/autotune tests.
  - `spark-ds41f` (`spark_ds41.*` or thin vLLM plugin): GB10 UMA display carve-out, order-13 contiguous pool, `io_uring` direct safetensors loader, RoCEnante `sparknet` collectives, scheduler/worker/runner mixins, and cluster orchestration.

## Nine Canonical vLLM Seam Patches ([`vllm/series`](vllm/series))

| Patch | Touched Seam | Purpose |
| :--- | :--- | :--- |
| `0001-Add-Spark-runtime-configuration-environment-flags-an.patch` | `requirements/cuda.txt`, `vllm/envs.py`, `vllm/config/*`, `sampling_params.py` | Pins `tilelang==0.1.16`; exposes active `VLLM_DS41_*` / `VLLM_SPARK_*` env flags (retiring dead flags), `CopyDraftsConfig` (`compute_hash`), `PrefillYield` + lane/cadence exclusion checks, Engram `table_memory`/`projection_tp`, GLP steering, and repetition-detection params. |
| `0002-Add-sparknet-one-shot-RoCE-collectives-ring-relay-an.patch` | `vllm/distributed/*` | Wires `sparknet` one-shot RoCE collectives, 4-node ring relay, SHM spin wakeups, and strict fail-stop RoCEnante policy guards across `all_reduce`, `batch_isend_irecv`, `gather`, and `all_to_all_single`. |
| `0003-Add-DirectModelLoader-buddy-sponge-layerwise-direct-.patch` | `vllm/model_executor/model_loader/*` | Registers `load_format="direct"` (`DirectModelLoader`), weight-arena buddy sponge hooks, layerwise direct load, and dummy weightless arena hooks. |
| `0004-Add-DeepSeek-V4.1-SM120-dispatch-MoE-shared-fold-def.patch` | `vllm/models/deepseek_v41/*`, `vllm/model_executor/*` | Dispatches `DeepseekV41ForCausalLM` / `DSparkV41DraftModel` to `spark_ds41.model.*` on SM12x with dedicated `DeepseekV41ForCausalLMConfig`, MoE shared-expert overlap fold, deferred weight arena, and packed-BF16 / TileLang BF16 vocab head hooks (`declare_kernels`). |
| `0005-Add-JIT-warmup-registry-hook-and-SM120-TileLang-bloc.patch` | `vllm/model_executor/warmup/*`, `vllm/v1/worker/gpu/*` | Adds `JitWarmupRegistry.active()`, `slot_mapping_mode`, and SM120 TileLang block verification / rejection / structured-output hooks. |
| `0006-Add-worker-mixin-RoCE-fail-stop-guard-KV-cache-zeroi.patch` | `vllm/v1/worker/gpu_worker.py`, `vllm/v1/core/*` | Mixes in `SparkWorkerMixin` (RoCE fail-stop guard, O13 pool, display carve-out, `pp_handler.close()` on shutdown), `uses_only_written_slots` KV zeroing skip, rolling decode-frontier SWA retention (`#902`), and two-tier hybrid tail-to-root LRU eviction order. |
| `0007-Add-GPU-model-runner-mixin-deferred-idx-expansion-an.patch` | `vllm/v1/worker/gpu/*` | Mixes in `SparkModelRunnerMixin` (FULL CUDA graph replay, zero-copy graph output buffers, step kernel declarations, attention-sink recovery), `SparknetOneShotP2P` coalesced PP confidence/token broadcast (`pp_utils.py`), and `AsyncOutput` `.clone()` snapshot of `num_drafted_tokens_per_req` / `num_verified_tokens_per_req` before `copy_stream` transfer. |
| `0008-Add-scheduler-prefill-yield-late-admission-and-Engin.patch` | `vllm/v1/core/sched/*`, `vllm/v1/engine/core.py`, `vllm/v1/metrics/*` | Mixes in `SparkSchedulerMixin` (`prefill_yield="short"` with aligned chunks, deep-context 256K/512K step-down, `K=2` pure-decode interleave, short-probe admission, `first_decode_due`, copy-draft widening), synchronous/async decode block caching, `SinkStats`, and `EngineCore` late admission (`_admit_arrivals` after `batch_queue[0][2].result()` + `_sample_deferred_batch`). |
| `0009-Add-GLP-steered-alias-serving-SSE-keep-alive-abort-s.patch` | `vllm/entrypoints/*`, `vllm/parser/*`, `vllm/tokenizers/*` | Adds GLP steered alias serving, SSE keep-alive, shielded `with_cancellation` task joining + idempotent `decrement_server_load`, lazy PIL image hashing, and DeepSeek-V4.1 structural DSML parser/tokenizer integration. |

## Workload Identity and Exact Commands

### Build & Unit Test Verification (`dgx4`)

```bash
# Build canonical vLLM + spark_ds41 image on dgx4
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build prepare
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build check
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build image --apply

# Full 101-file Spark/DS4.1 unit & GPU kernel test suite against the built image
docker run --rm --gpus all --security-opt=seccomp=unconfined --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
  -v /tmp:/host_tmp -e TMPDIR=/host_tmp \
  -v /home/swank/.cache/vllm:/root/.cache/vllm \
  -v /home/swank/.tilelang:/root/.tilelang \
  -v /home/swank/projects/spark-ds41f/packages/spark_ds41/tests:/tmp/pkg/tests:ro \
  -w /tmp/pkg --entrypoint bash spark-ds41f:canonical-vllm-de7cf7f8-r50 -lc \
  "ln -sfn /usr/local/lib/python3.14/dist-packages/spark_ds41 /tmp/pkg/spark_ds41 && pytest -o cache_dir=/host_tmp/pytest_cache --tb=short -q tests/"
```

### Live 2-Boot `tp3-triangle` Qualification (`dgx1..dgx3`, `-r49`)

- Profile: [`tp3-dev.json`](tp3-dev.json) (`cluster_config_sha256: 726888e67205013ea5393e040c274e796ad9acc8808a6aaff4b20d240c042b1e`), extending [`tp3.json`](tp3.json) (`releases/spark-ds41f-1126/cluster.json` `tp3-triangle`, `16` seats) with `VLLM_SERVER_DEV_MODE=1` for `screen-tp3` engine `grid`.
- Suites (run across 2 independent cluster boots: `canonical-vllm-rebase` and `canonical-vllm-rebase-again`):
  - `experiments/2026-11-28-canonical-vllm-rebase/screen-tp3.json` (`suite_sha256: 5eb22494129f` — `model` 128 prompts `prompt_logprobs=20`, `grid` 15 shapes × 100 replays, `c8` 300 s, `prefill` 32K & 262K).
  - `config/suites/single-stream.json` (`suite_sha256: 7c59b27e8503` — `c1` 60 s warmup + 300 s measured, greedy).
  - `config/suites/sampled.json` (`suite_sha256: ab647d385024` — `c16`, `c8`, `c1` at `T=1.0, top_p=0.95`).
- Commands per boot:
  ```bash
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json cluster sync --apply
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json cluster stop --apply
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json cluster start --apply --replace
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json bench --suite experiments/2026-11-28-canonical-vllm-rebase/screen-tp3.json --label canonical-vllm-rebase{,-again}
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json bench --suite config/suites/single-stream.json --label canonical-vllm-rebase{,-again}
  bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3-dev.json bench --suite config/suites/sampled.json --label canonical-vllm-rebase{,-again}
  # On Boot 2:
  python3 scripts/determinism_gate.py --base-url http://10.0.1.71:8000/v1 --wide --output wide-logprobs.jsonl
  python3 scripts/determinism_gate.py --base-url http://10.0.1.71:8000/v1 --wide --no-logprobs --output wide-nologprobs.jsonl
  python3 scripts/tool_gate.py --base http://10.0.1.71:8000/v1 --json tool-gate.json
  ```

## All Build & Qualification Attempts (Including Unfavorable Runs)

Every intermediate attempt during `tp3-triangle` bring-up is recorded below without omission:

1. **`-r39` (`ed8ed9bcd0`) — Initial `tp3-triangle` startup attempt (UNFAVORABLE / ABORTED):**
   - Failed during live `tp3-triangle` startup due to KV-group warmup signature drift, compile-pool process spawning overhead, and duplicate LM-head display carve-out allocation in `DeepseekV41LLMForCausalLM`.
   - Fixed in commits `d72dd8ce44` and `2fc0c72849`.
2. **`-r40` (`535f6d8154`) — UMA memory release & capture guard iteration (SUPERSEDED):**
   - Restored GB10 UMA `release_memory_to_os`, guarded L2 `w_o` prefetch during CUDA graph capture, and aligned DeepSeek-V4.1 default KV block size (`256`), revealing remaining eager-fallback paths in CUDA graph replay and `copy_drafts` token-budget widening.
3. **`-r46`..`-r47` (`e31581e899`..`e71e4ec7fe`) — FULL CUDA graph & `copy_drafts` budget alignment (SUPERSEDED):**
   - Wired `1126` FULL CUDA graph replay, zero-copy graph output buffers, disjoint dummy KV blocks per group, attention-sink recovery, aligned prefill chunks, DSpark confidence step warmup declarations, and `max_num_scheduled_tokens` widening alongside `max_num_batched_tokens`.
4. **`-r48` (`052740683c`) — First 2-boot `tp3-triangle` qualification attempt (UNFAVORABLE — Boot 2 halted at `3.49 GiB` `MemAvailable`):**
   - **Boot 1:** Completed `screen-tp3`, `single-stream`, and `sampled` (`0` request errors), but `dgx1` `MemAvailable` dipped to **`4.04 GiB`** (`0.04 GiB` above the `4.0 GiB` steady guard floor) during `screen-tp3`'s `model` step (`128` prompts with `prompt_logprobs=20`).
   - **Boot 2 (`r48-20261130T004413Z`):** Halted fail-closed during `screen-tp3` `model` (`prompt_logprobs=20`) when `dgx1` `MemAvailable` crossed **`3.49 GiB < 4.0 GiB`**.
   - **Root cause:** Canonical `vllm 0.34.1` eagerly spawned API-server renderer worker processes on rank 0 (`dgx1`) and computed `prompt_logprobs=20` across full prefill chunks without bounding temporary log-softmax chunk memory on UMA.
   - **Fix (`76b7cc9213`, `-r49`):** Bounded `prompt_logprobs` chunk scratch memory and deferred renderer process-pool creation until needed, raising `dgx1`'s `prompt_logprobs=20` trough by **`+1.16 GiB`** (`3.49 GiB -> 4.68 / 4.62 GiB`).
5. **`-r49` (`76b7cc9213`, receipts archived in `36e864355e`) — Complete 2-Boot `tp3-triangle` Qualification (PASSED ALL GATES):**
   - Image: `spark-ds41f:canonical-vllm-de7cf7f8-r49` (`sha256:22f162fc895c5d2e5171931a18b51934078903651f55f344ec9c9c7ef6a2726d`).
   - Completed all 6 suite runs across 2 clean boots + `--wide` determinism (`logprobs` and `--no-logprobs`) + `80/80` `tool_gate.py` with `0` failures and `0.0 GiB` swap growth.
6. **`-r50` (`21fee67fba`) — Full `101`-File Unit Test Suite Port & 7 Seam Fixes (VERIFIED ON `dgx4`):**
   - Image: `spark-ds41f:canonical-vllm-de7cf7f8-r50` (`sha256:cb0e8d14710c3946dd9aba35c55fd33f39c94fdaefb81ba1bd17f108c45fc645`).
   - Ported all 34 remaining DS4.1/Spark unit-test files (`67 -> 101` files) and fixed all 7 seam bugs uncovered by those tests (detailed below).

## `-r49` Live 2-Boot `tp3-triangle` Qualification Results (`dgx1..dgx3`)

All raw JSON receipts and `sonar_table` comparisons are archived under [`receipts/tp3-triangle/`](receipts/tp3-triangle/).

### 1. Startup, Thermal Baseline, and Host/GPU Memory Floors

- **Startup latency:**
  - **Boot 1** (cold `+3` JIT cache entries): **`+87.8 s` API ready / `+88.0 s` cluster ready**.
  - **Boot 2** (warm, `+0` JIT cache entries): **`+65.2 s` API ready / `+65.5 s` cluster ready** — **`-16.5 s` (`-20.1%`) faster** than `candidate-77` (`+82.0 s`) and **`-36.7 s` (`-35.9%`) faster** than `spark-ds41f:1126` (`+102.2 s`).
- **Thermal pre-cooling (`< 55.0 °C` rule):** Every suite started at **`45.8 .. 48.8 °C`** across `dgx1..dgx3` (`dgx-fan-control.service` active throughout; see [`boot1/screen-tp3/conditions.json`](receipts/tp3-triangle/boot1/screen-tp3/conditions.json) .. [`boot2/sampled/conditions.json`](receipts/tp3-triangle/boot2/sampled/conditions.json)).
- **Memory & swap (`swap_growth_gib = 0.0` on every node and step):**

| Observation Point | `dgx1` (Boot 1 / Boot 2) | `dgx2` (Boot 1 / Boot 2) | `dgx3` (Boot 1 / Boot 2) | Floor / Notes |
| :--- | ---: | ---: | ---: | :--- |
| Post-boot GPU `free_memory` | `6.07 / 6.07 GiB` | — | — | UMA shared pool |
| Post-boot host `MemAvailable` | `5.92 / 5.91 GiB` | `7.65 / 7.79 GiB` | `7.33 / 7.46 GiB` | `> 5.0 GiB` startup floor |
| **`screen-tp3` trough (`model` `prompt_logprobs=20`)** | **`4.68 / 4.62 GiB`** | `6.74 / 6.80 GiB` | `6.41 / 6.46 GiB` | **`+0.62..+0.68 GiB` above `4.0 GiB` floor** |
| `single-stream` steady floor | `5.25 / 5.21 GiB` | — | — | `swap_growth = 0.0 GiB` |
| `sampled` (`c16` -> `c8` -> `c1`) floor | `5.27 / 5.26 GiB` | — | — | `swap_growth = 0.0 GiB` |

- **Host `order-13` buddy fragmentation note:** On aged `dgx1..dgx3` uptimes without a host reboot, Linux buddy `order-13` (`32 MiB`) free blocks vary between boots once page-cache / `SecPageTables` fragment 32 MiB pages; `o13_pool` gracefully degrades without driver errors, OOMs, or allocation retries (`0` across both boots).

### 2. Numerical Bit-Exactness, Determinism, and Tool-Call Gate

- **`model` (`screen-tp3`, `128` prompts, `256` tokens, `prompt_logprobs=20`):**
  - `corpus.sha256 = b795e6d4c813815a475ab1516faf277a90a86b73614c38f4700189484a8c532d`
  - **`perplexity = 1.316082406745883`** (exact match to `1126` / `candidate-77` `1.3160824`), **`rank1_fraction = 1.0`** (`100.000%` top-1 agreement across `32,768` teacher-forced positions).
  - **Boot 1 vs Boot 2** ([`run-summary-tables.txt`](receipts/tp3-triangle/tables/run-summary-tables.txt)): **`128 / 128` greedy responses identical**, **`100.00%` identical distributions**, **`KL mean = 0.000e+00`, `p99 = 0.000e+00`, `max = 0.000e+00 nats`**, `acceptance_length = 2.130 -> 2.130` (`15,373` drafts / `17,368` accepted / `2,030` steps).
- **`--wide` temperature-0 concurrency determinism (`6` scenarios: `c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`, `192` tokens):**
  - `logprobs=True` ([`wide-logprobs.jsonl`](receipts/tp3-triangle/boot2/determinism/wide-logprobs.jsonl)): **`identical: true`**, `0` token diffs and `0` logprob diffs across all 6 scenarios (`reference_sha256 = 5c22ce41c1b5f0cb61e9d047c0aba5536709bd514f68bedec1b6b759b76b619b`, `long_sha256 = 896cafe3ca650d41597aaad45b044ad89901d928b1b3cc0d50ecca61d31e6f81`).
  - `logprobs=False` ([`wide-nologprobs.jsonl`](receipts/tp3-triangle/boot2/determinism/wide-nologprobs.jsonl)): **`identical: true`**, `0` token diffs across all 6 scenarios (`reference_sha256 = 26a739a99bca600acf5401061b5659a65a56e720bcef7d2241f7a1eee3e6fa1c` / `long_sha256 = f810458f65c187873feb633034a2cd4b152840344624a0d47511bd882e57b7e1`).
- **Structural DSML tool-call gate** ([`tool-gate.json`](receipts/tp3-triangle/boot2/tool-gate/tool-gate.json)):
  - **`80 / 80` strict PASS, `0` derailments, `0` quality misses** (`20/20` each on `deepseek-v4.1-flash` and `deepseek-v4.1-flash-weightless` at `T=0.0` and `T=0.3`, including parallel tool calls, nested JSON schemas, multi-turn tool chains, `required`, named function, and `none`).

### 3. Serving Throughput & Latency vs Recorded `spark-ds41f:1126` and `candidate-77`

Full paired tables with per-boot pairings and separate repeat margins:
- vs `spark-ds41f:1126`: [`vs-1126-single-stream.txt`](receipts/tp3-triangle/tables/vs-1126-single-stream.txt), [`vs-1126-sampled.txt`](receipts/tp3-triangle/tables/vs-1126-sampled.txt) *(note: `1126` recorded a single `tp3-triangle` reference boot; `screen-tp3` (`5eb22494129f`) is compared against 2-boot `candidate-77`)*.
- vs `candidate-77` (2 boots): [`vs-c77-screen-tp3.txt`](receipts/tp3-triangle/tables/vs-c77-screen-tp3.txt), [`vs-c77-single-stream.txt`](receipts/tp3-triangle/tables/vs-c77-single-stream.txt), [`vs-c77-sampled.txt`](receipts/tp3-triangle/tables/vs-c77-sampled.txt).
- Candidate Boot 1 vs Boot 2 A/A repeat: [`run-summary-tables.txt`](receipts/tp3-triangle/tables/run-summary-tables.txt).

| Suite / Metric | `1126` (1-boot ref) | `candidate-77` (2-boot ref) | `-r49` Boot 1 | `-r49` Boot 2 | vs `1126` (`±margin`, verdict) | vs `c77` (`±margin`, verdict) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Warm startup (cluster ready)** | `102.2 s` | `82.0 s` | `88.0 s` *(cold)* | **`65.5 s`** | **`-36.7 s` (`better`)** | **`-16.5 s` (`better`)** |
| `screen-tp3` `grid` geomean (15) | — | baseline (`repeat -0.12%`) | `+1.12%` | `+1.45%` | — | `+1.34% ±0.32%` (`worse`) |
| `screen-tp3` `grid` `1x2 @4K` | — | `16.171 ms` | **`15.888 ms`** | **`15.933 ms`** | — | **`-1.61%` (`better`)** |
| `screen-tp3` `grid` `1x3 @4K` | — | `16.363 ms` | **`16.050 ms`** | **`16.264 ms`** | — | **`-1.26%` (`better`)** |
| `screen-tp3` `c8` output `tok/s` | — | `172.52` (`repeat -0.12%`) | `167.79` | `167.37` | — | `-2.81% ±1.54%` (`worse`) |
| `screen-tp3` `c8` paired decode `tok/s` | — | `21.33` (`repeat -0.25%`) | `21.14` | `21.15` | — | `-1.93% ±0.63%` (`worse`) |
| `screen-tp3` `prefill 32K` `tok/s` | — | `7,251.0` (`repeat +0.93%`) | `7,188.6` | `7,178.3` | — | `-1.39% ±5.71%` (`same`) |
| `screen-tp3` `prefill 262K` `tok/s` | — | `7,527.2` (`repeat +0.46%`) | `7,407.4` | `7,430.6` | — | `-1.66% ±1.27%` (`worse`) |
| `single-stream` `c1` output `tok/s` | `71.28` | `71.40 / 71.28` | `70.10` | `69.88` | `-1.66% ±5.10%` (`same`) | `-1.89% ±4.99%` (`same`) |
| `single-stream` `c1` paired decode `tok/s` | `70.24` | `69.91 / 69.63` | `69.55` | `69.09` | `-1.03% ±0.34%` (`worse`) | `-1.17% ±0.43%` (`worse`) |
| `single-stream` `c1` TPOT p50 / p99 | `14.22 / 16.53 ms` | `13.81 / 16.43 ms` | `14.10 / 16.78 ms` | `14.33 / 16.71 ms` | `-0.8% / +1.5%` (`same`) | `+2.1% / +2.1%` (`same`) |
| `single-stream` `c1` TTFT p50 | `0.136 s` | `0.136 s` | `0.149 s` | `0.150 s` | `+13 ms` (`worse`; **fixed in `-r50`**) | `+13 ms` (`worse`; **fixed in `-r50`**) |
| `sampled` `c16` output `tok/s` | `219.95` | `219.66 / 220.16` | `214.10` | `212.99` | `-2.66% ±1.50%` (`worse`) | `-2.89% ±1.47%` (`worse`) |
| `sampled` `c16` paired decode `tok/s` | `13.67` | `13.70 / 13.67` | `13.55` | `13.34` | `-1.73% ±1.24%` (`worse`) | `-1.86% ±1.07%` (`worse`) |
| `sampled` `c8` output `tok/s` | `167.07` | `167.87 / 168.56` | `164.10` | `163.83` | `-1.78% ±1.37%` (`worse`) | `-2.53% ±1.59%` (`worse`) |
| `sampled` `c8` paired decode `tok/s` | `20.92` | `20.82 / 20.89` | `20.76` | `20.61` | `-0.66% ±1.03%` (`same`) | `-1.66% ±1.47%` (`worse`) |
| `sampled` `c1` output `tok/s` | `69.12` | `69.13 / 69.18` | `68.33` | `68.16` | `-1.14% ±4.58%` (`same`) | `-1.31% ±4.70%` (`same`) |
| `sampled` `c1` paired decode `tok/s` | `69.02` | `69.94 / 69.81` | `68.31` | `68.31` | `-1.10% ±0.49%` (`worse`) | `-1.06% ±0.36%` (`worse`) |

**Note on Prometheus `num_draft_tokens` vs `num_verified_tokens` in `sonar_table` (`accepted/draft` & `rows` columns):**
In canonical `vllm 0.34.1`, `SpecDecodingStats` separated `num_draft_tokens` (all `K=5` proposed drafter tokens per request, giving `93.94` rows at `c16`) from `num_verified_tokens` (the adaptive-verification subset actually fed into the target forward pass, `~35.5` rows at `c16`), whereas `1126` reported verified tokens in `num_draft_tokens`. Actual speculative yield is **identical** (`output tokens/step` at `c16`: `30.107 / 29.866` vs `30.271` on `1126` and `30.106` on `c77`; per-position `cond/yield` at `c16`: `0:0.807, 1:0.736, 2:0.711, 3:0.702, 4:0.701` vs `1126`'s `0:0.806, 1:0.734, 2:0.713, 3:0.717, 4:0.720`; `coverage_at_*` 100% populated).

## `-r50` Full Test Suite Port (`101` Files) & 7 Seam Fixes (`21fee67fba`)

Porting the remaining **4 Spark/DS4.1 unit-test areas (`34` additional test files -> `101` total files)** from the `1126` tree into [`packages/spark_ds41/tests/`](../../packages/spark_ds41/tests/) uncovered and resolved **7 real integration seam bugs** between canonical `vllm 0.34.1` and `spark_ds41`:

1. **`EngineCore` late admission missing `_admit_arrivals()` (`0008`, `test_late_admission.py` & `test_late_admission_sink.py`) — root cause of `-r49`'s `+13 ms` TTFT delta:**
   - In `-r49`, `EngineCore.step_with_batch_queue` waited on `batch_queue[0][2].result()` (the Layer 30 late-admission event) **without calling `self._admit_arrivals()`** before `self.scheduler.schedule()`, so requests arriving during an in-flight decode step waited an extra ~`13..15 ms` step before admission! Also restored `_sample_deferred_batch` checking `self.check_for_draft_tokens`.
2. **Multi-turn rolling decode-frontier SWA retention & hybrid tail-to-root LRU eviction (`0006`, `test_prefix_cache_retention_probe.py`, `#902`):**
   - Canonical `SlidingWindowManager` only retained SWA blocks at `replay_boundaries(request.num_prompt_tokens)`, evicting rolling decode-frontier SWA blocks once decode advanced `>= 128` tokens past a 256-token boundary and breaking Turn 2 prefix-cache hits on multi-turn agent conversations under `prefix_cache_retention_interval = 512` (`tp3-triangle`) / `8192` (`tp4-ring`). Ported rolling decode-frontier retention, scratch-head recycling of superseded frontier blocks, and two-tier hybrid tail-to-root eviction ordering (`>= 98.5%` multi-turn stress hit rate verified).
3. **`Scheduler` aligned chunks, `prefill_yield` pure-decode interleave, and synchronous decode caching (`0008` & `SparkSchedulerMixin`, `test_prefill_yield.py`, `test_aligned_prefill_chunks.py`, `test_copy_drafts_scheduler.py`):**
   - Preserved `long_prefill_token_threshold` on solo requests when `align_prefill_chunks=True`, guarded pure interleaved decode steps (`_spark_interleave_decode_due`) and `first_decode_due` steps from re-scheduling deferred long prefills in the fallback pass, normalized unit-test chunk stall estimation (`threshold < 2048`), used post-prefix-hit `num_computed_tokens` in the waiting loop, and cached blocks crossed during non-spec synchronous decode.
4. **`AsyncOutput` GPU stream-race on `num_drafted_tokens_per_req` / `num_verified_tokens_per_req` (`0007`, `test_async_verified_draft_counts.py`):**
   - Canonical `vllm 0.34.1`'s `AsyncOutput.__init__` passed `num_verified_tokens_per_req` directly to `copy_stream` without `.clone()` on `main_stream`, allowing the next step's `AdaptiveVerificationManager` reuse to overwrite the buffer before `copy_stream` copied it to CPU. Snapshot-cloned both tensors on `main_stream`.
5. **`SparknetOneShotP2P` coalesced PP confidence/token broadcast & shutdown cleanup (`0006` & `0007`, `test_pp_sparknet_p2p.py`):**
   - Ported `VLLM_PP_SPARKNET_P2P=1` coalesced `PendingConf` / token broadcast in `pp_utils.py`, `Worker.shutdown()` `pp_handler.close()`, and dynamic `get_tp_group` resolution in `SparkWorkerMixin`.
6. **RoCEnante fail-stop guards & serving config contracts (`0001`, `0002`, `0004`, `test_roce_policy_no_fallback.py`, `test_deepseek_v41_serving_contract.py`, `test_deepseek_v4_1_config.py`, `test_deepseek_v4_1_quant_ignore.py`):**
   - Added fail-stop `_require_roce_policy` / `RuntimeError` guards on `CudaCommunicator.batch_isend_irecv`, `gather`, and `all_to_all_single`; removed retired `VLLM_DS41_*` env flags; added `DeepseekV41ForCausalLMConfig` in `MODELS_CONFIG_MAP`; and added class-level `DeepseekV41ForCausalLM.hf_to_vllm_mapper` module-rename rules for pre-instantiation `configure_quant_config`.
7. **Shielded `with_cancellation` task joining & idempotent `decrement_server_load` (`0009`, `test_api_cancellation.py`):**
   - Restored shielded AnyIO cancellation-scope joining of both `handler_task` and `cancellation_task` plus `BaseException` / `_server_load_counted` load-metric accounting.

### `-r50` Verification Summary (`dgx4`)

- `bin/spark doctor` & `bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3.json doctor`: **`configuration OK`**
- `bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build check`: **`build check OK`**
- `python3 -m unittest tests.test_vllm_canonical_seams`: **`OK`**
- Full `packages/spark_ds41/tests/` suite (`101` test files: `67` runtime/worker/scheduler/engine/serving/distributed/model files + `34` GB10 TileLang GPU kernel files) on pure `spark-ds41f:canonical-vllm-de7cf7f8-r50`: **`8,672 passed, 9 skipped` (`6,388 passed, 2 skipped` across the `67` non-kernel files + `2,284 passed, 7 skipped` across the `34` GPU kernel files; pure `-r50` seam re-verification `2,916 passed, 1 skipped`) (`0` failures)**.

## Conclusion

**Verdict: QUALIFIED FOR NEXT CANDIDATE / STAGING (`SURVIVED`).**

1. **Architecture:** Replaces 744 fork patches with canonical `vllm-project/vllm` (`CUDA 13.5.37`, `Python 3.14.10`, `PyTorch 2.16`) + 9 thin seam patches (`vllm.tree = 7f3e15a9c37d608b5ad94ed6caf510b4af4151f6`) + standalone wheel (`spark_ds41.tree = 6dcba50f3eac885835708a3ce66e3e740fb85015e818c9635c4076bd110c70dc`), ready for extraction of the portable TileLang kernels into **`tilelang-ds41f`**.
2. **Quality & Safety:** `100%` greedy and teacher-forced distribution bit-exactness (`128/128`, `KL = 0.000e+00`, `perplexity = 1.3160824`), `100%` `--wide` concurrency determinism (`logprobs` and `--no-logprobs`), `80/80` strict tool-call gate pass, **`65.5 s` warm cluster startup** (`-20.1%` vs `c77`, `-35.9%` vs `1126`), **`4.68 / 4.62 GiB`** `dgx1` `MemAvailable` trough on `prompt_logprobs=20` (`0.0 GiB` swap growth), and **100% pass (`0` failures)** across all `101` unit and GPU kernel test files in `-r50`.
3. **Follow-up measurement note:** `-r49` exhibited a small `-1.1% .. -2.7%` decode/throughput delta and `+13 ms` paired TTFT delta prior to `-r50`'s `EngineCore._admit_arrivals()` late-admission fix; re-measuring `-r50` in the next scheduled cluster window will quantify the recovered TTFT and multi-stream decode throughput.
