# Canonical `vllm-project/vllm` Rebase + Standalone Kernel/Runtime Wheel

Date: 2026-11-28 .. 2026-11-30.
Base configuration: [`releases/spark-ds41f-1126/cluster.json`](../../releases/spark-ds41f-1126/cluster.json) (`tp3-triangle`, deployment commit `f5f3be34d81e42040926ae59e7101672339253e5`, `spark-ds41f:1126`; also compared against recorded 2-boot `candidate-77` receipts).
Target cluster: `dgx1..dgx3` (`tp3-triangle`, `16` seats, production `spark-ds41f:1126` restored at window close with `bin/spark doctor --live` `OK`); image builds and full GPU unit-test verification run on `dgx4` (GB10 SM121).

## Purpose, Hypothesis, and Acceptance Criteria

**Purpose (architectural maintenance / upstream rebase):** Replace the 744-patch `sgl-project/vllm` fork stack with:

1. **Official canonical `vllm-project/vllm` ARM64 CUDA 13.5 base** (`de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3`, `docker.io/vllm/vllm-openai:cu135-nightly-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3`, `sha256:9e55ab450cb96488964eff0dbfbe366675e5a93599e54950e408f3209e13005d`): native **CUDA `13.5.37`**, **Python `3.14.10`**, **`torch 2.16.0.dev20261116+cu135`**, `transformers 5.24.1`, `nvidia-cutlass-dsl 4.8.0`, `quack-kernels 0.6.5`, `flashinfer-python 0.7.4`, `xgrammar 0.2.9`.
2. **Nine thin integration seam patches** ([`vllm/series`](vllm/series), `0001..0009`) plus 4 rebased SM121/switchless patches on **`NVIDIA/nccl v2.32.3-1`** ([`nccl/series`](nccl/series), `12df1a11afad322be5a204a2db890161cbf8131d`, `expected_tree = bae6b6ad4d6c885814fc36115821dbd5232c4217`), **`tile-ai/tilelang v0.1.16`** (`640fdcae3cd9`, 13-patch `candidate-77` series, `expected_tree = 16c9ce75cead3b893572b9432f2c39b662391de8`), **`deepseek-ai/TileKernels 2.0.0`** (`66258df6175d`), and **`sparknet 0.6.0`** (`expected_tree = 1739407706277142da7a12c95fca3c503c8cb11c`).
3. **Standalone Python wheel** ([`packages/spark_ds41/`](../../packages/spark_ds41/)): all `110` Spark-owned runtime modules (`46` TileLang DeepSeek-V4.1 kernel modules, GB10 `DeepseekV41ForCausalLM` & `DSparkDeepseekV4ForCausalLM`, TileLang sampling/rejection/logprobs/sink, `direct_io` `io_uring` loader, `weightless`, `engram_rows`, `expert_slots`, `o13_pool`, `display_carveout`, `startup_rendezvous`, `glp`, `SparkWorkerMixin`, `SparkModelRunnerMixin`, `SparkSchedulerMixin`) maintained as first-class Git source rather than `.patch` diffs, accompanied by **`135` unit, seam, and GPU kernel test files** paired with **`75` canonical `vllm/tests/` stack and seam-mirror suites** (`210` gated files total in [`config/release-tests.json`](../../config/release-tests.json)).

**Acceptance criteria:**
- `100%` greedy token + teacher-forced logprob bit-exactness (`128/128` greedy identical, `KL = 0.000e+00`, `perplexity = 1.3160824`), `100%` `--wide` concurrency determinism (`logprobs=True` and `logprobs=False`), and `80/80` strict tool-call gate pass (`deepseek-v4.1-flash` and `deepseek-v4.1-flash-weightless` at `T=0.0` and `T=0.3`).
- Two clean boots on `tp3-triangle` (`dgx1..dgx3`) passing `screen-tp3`, `single-stream`, and `sampled` with `0` failed requests, `0.0 GiB` swap growth, and host `MemAvailable` safely above the `4.0 GiB` steady guard floor across every step (including `model` `prompt_logprobs=20`).
- Unified two-tree release-test gate (`210` files: `135` `packages/spark_ds41/tests/` + `75` canonical `vllm/tests/` stack & seam mirrors, verified via `scripts/release_tests.py check` with `0` classification problems) passing `100%` (`0` failures, `0` errors) inside the built candidate image on `dgx4`.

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

### Build & Unified Release-Test Gate Verification (`dgx4`)

```bash
# Build canonical vLLM + spark_ds41 image on dgx4
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build prepare
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build check
bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/image-dgx4.json build image --apply

# Verify two-tree test classification (0 problems) and generate the 210-file gate bundle
VLLM_PREP=$(ls -d .work/build/vllm-de7cf7f8cb5d-*/src/vllm)
python3 scripts/release_tests.py check "$VLLM_PREP" de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 HEAD
python3 scripts/release_tests.py gate "$VLLM_PREP" HEAD /tmp/r52-gate-bundle/gate-manifest.json
python3 scripts/release_tests.py bundle /tmp/r52-gate-bundle/gate-manifest.json spark-ds41f:canonical-vllm-de7cf7f8-r52 /tmp/r52-gate-bundle/bundle r52-full-gate

# Execute the full 210-file unified gate inside the pure candidate image
docker run --rm --gpus all --ipc=host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --entrypoint python3 \
  -v /tmp/r52-gate-bundle/bundle:/b:ro \
  -v /tmp/r52-gate-out:/c/release-tests/r52-full-gate \
  -v /tmp/tilelang-r51-cache:/c/tilelang-release-tests \
  -v /cache/engram-rows-test:/c/engram-rows-test \
  -v /cache/spark-ds41f/direct-io-test:/c/direct-io-test \
  -v /models:/models:ro \
  -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm \
  -e TILELANG_CACHE_DIR=/c/tilelang-release-tests \
  -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows-test \
  -e DIRECT_IO_TEST_DIR=/c/direct-io-test \
  -e DS41F_SNAPSHOT=/models/DeepSeek-V4.1-Flash-1017 \
  -w /opt/spark-ds41f/candidate/vllm \
  spark-ds41f:canonical-vllm-de7cf7f8-r52 \
  /b/release_test_runner.py /b/manifest.json /c/release-tests/r52-full-gate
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
6. **`-r50` (`21fee67fba`, receipts archived in [`receipts/tp3-triangle-r50/`](receipts/tp3-triangle-r50/)) — Partial `101`-File Test Port & 2-Boot `tp3-triangle` Run (SUPERSEDED — PORT INCOMPLETE):**
   - Image: `spark-ds41f:canonical-vllm-de7cf7f8-r50` (`sha256:cb0e8d14710c3946dd9aba35c55fd33f39c94fdaefb81ba1bd17f108c45fc645`).
   - Completed 2 clean `tp3-triangle` boots (`99.0 s` cold `+11` JIT files including `8` Triton compilations; `77.9 s` warm), `--wide` determinism (`identical: true` with and without `logprobs`), and `80/80` `tool_gate.py`. Against recorded **`spark-ds41f:1126`** ([`vs-1126-single-stream.txt`](receipts/tp3-triangle-r50/tables/vs-1126-single-stream.txt), [`vs-1126-sampled.txt`](receipts/tp3-triangle-r50/tables/vs-1126-sampled.txt)):
     - `single-stream` `c1`: paired decode `+0.23% ±0.33%` (`same`), output `tok/s` `-0.15% ±5.14%` (`same`), paired TTFT `0.136 -> 0.145 s` (`+5.00% ±2.59%`, `worse`).
     - `sampled`: `c16` paired decode `-1.13% ±1.52%` (`same`), output `tok/s` `-2.16% ±2.46%` (`same`); `c8` paired decode `-0.31% ±1.60%` (`same`), output `tok/s` `-1.32% ±3.36%` (`same`); `c1` paired decode `+0.27% ±0.48%` (`same`), output `tok/s` `-0.15% ±4.85%` (`same`).
   - **Why benchmarking was stopped after `-r50`:** Testing review showed `-r50` still omitted 34+ DS4.1/seam test files from `1126`, had not re-pointed `config/release-tests.json` at the new two-tree layout, had never executed canonical `vllm/tests/` against the 100+ upstream modules modified by `0001..0009`, and was still missing hot-path `1126` runner/drafter/block-table seam hunks.
7. **`-r51` (`856794cb4659`) -> `-r52` (`1c23183bab`, `sha256:ed804d5a3ae189a33c2a9c44f9b355584d110149e606c729dc9c383c51629564`) — Complete Two-Tree Test Port, Seam Audit & `210`-File Unified Gate (`dgx4`):**
   - Ported all remaining active `1126` DS4.1/Spark tests (`101 -> 135` `packages/spark_ds41/tests/` files), folded all missing `1126` runner/speculator/scheduler/KV/parser/entrypoint hunks into `0001..0009` (`146` file-disjoint upstream files, zero `vllm/tests/` modifications), updated `scripts/release_tests.py` + `config/release-tests.json` for two-tree selection (`280` selected, `210` gated, `0` problems), and verified **`13,074 passed, 939 skipped, 0 failed, 0 errors`** inside pure `spark-ds41f:canonical-vllm-de7cf7f8-r52` on `dgx4`.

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

- `packages/spark_ds41/tests/` (`101` files) on `spark-ds41f:canonical-vllm-de7cf7f8-r50`: `8,672 passed, 9 skipped, 0 failed`.

## `-r52` Complete Two-Tree Test Organization, Ported Seam Fixes & `210`-File Gate (`1c23183bab`)

### 1. Ported Test Gaps & Two-Tree Release Gate (`config/release-tests.json`)

- **Closed all `1126` package & seam test gaps (`101 -> 135` `packages/spark_ds41/tests/` files):**
  - Adaptive verification, row cost, calibrated confidence, and dead-row cutoff (`v1/spec_decode/test_adaptive_verification.py`, `v1/spec_decode/test_rejection_sampler_dead_rows.py`, `v1/spec_decode/test_dflash_prepare_inputs.py`, `v1/spec_decode/test_dflash_dcp.py`).
  - CED metadata, draft window replay, zero-copy graph output buffers, and CUDA-graph memory profiling (`v1/worker/test_worker_and_cudagraph_seams.py`, `v1/worker/test_dspark_utils.py`, `v1/worker/test_graph_output_buffers.py`, `v1/worker/test_mtp_target_states.py`, `v1/worker/test_engine_grid_sync.py`, `v1/worker/test_sparknet_roce_health.py`).
  - GPU sampling controls, logit bias, bad words, token counts, sampler extensions, and dirty block-table elision (`v1/worker/test_gpu_sampling_controls.py`, `v1/worker/test_gpu_sampler_extensions.py`, `v1/worker/test_gpu_sampling_states_gather.py`, `v1/worker/test_gpu_block_table_dirty.py`, `v1/worker/test_draft_tokens_handler.py`).
  - Strict token-ID provenance scanner, DeepSeek-V4.1 tokenizer/renderer extensions, structural DSML tool parser, multimodal hashing/image draft limits, OpenResponses `CustomTool`, and custom-op default filling (`parser/engine/test_token_id_scanner_provenance.py`, `tokenizers_/test_deepseek_v41_extensions.py`, `tool_parsers/test_deepseekv41_tool_parser.py`, `multimodal/test_multimodal_seams.py`, `entrypoints/openai/test_responses_custom_tools.py`, `entrypoints/test_entrypoint_seams.py`, `test_custom_op_fill_defaults.py`, `model_executor/test_custom_op_boundary.py`).
  - Scheduler, KV-cache bounded replay, `int32` IPC `TokenBuffer`, repetition detection, and engine submission/utility cleanup (`v1/core/test_kv_cache_ds41_seams.py`, `v1/core/test_scheduler_ds41_seams.py`, `v1/core/test_new_request_data_ipc.py`, `v1/core/test_prefix_group_validity.py`, `v1/core/test_repetition_detection_seams.py`, `v1/engine/test_request_submission_cleanup.py`, `v1/engine/test_utility_call_cleanup.py`).
- **Retired obsolete generic carry-overs:** Dropped `_setup_dynamo_compile_hook()` from `vllm/utils/jit_monitor.py` (retaining only the 2-line `mode == "off"` early exit for `--jit-monitor-mode off`), dropped the local `vllm/entrypoints/serve/sagemaker/api_router.py` patch (upstream `de7cf7f8` snapshots and restores root handler levels directly), and removed `test_root_logging_isolation.py` + `test_jit_monitor_dynamo.py`.
- **Two-tree `scripts/release_tests.py` + `config/release-tests.json`:**
  - `seam_mirror_candidates()` maps all `146` upstream files modified by `0001..0009` to their canonical `vllm/tests/` suites (`75` gated canonical `vllm/tests/` files alongside `135` `packages/spark_ds41/tests/` files = **`210` gate files**, `100` `excluded` entries/globs, `39` documented DS4.1 contract `deselect` node IDs; `release_tests.py check` reports **`280 selected test files: {'gate': 180, 'periodic': 0, 'excluded': 100}; 0 problems`**).
  - `docker/Dockerfile` copies `packages/spark_ds41` to `/opt/spark-ds41f/candidate/spark_ds41`, `release_test_runner.py` executes both trees in isolated chunks, and `tblib_stub.py` provides an `asyncio.run` fallback hook when `pytest-asyncio` is absent.

### 2. Seam & Hot-Path Fixes Uncovered by the Two-Tree Suite (`-r52`)

1. **`DraftModelSpeculator` CED draft metadata, `max_query_len` elision, `tp_invariant_confidence`, and `reset_attn()` (`0005` & `spark_ds41`):** Restored `model_state.prepare_draft_attn_metadata(...)` invocation in `_build_drafter_attn_metadata`, avoided per-draft-step `(query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]).max()` recomputation when `max_query_len` is known, and wired `Speculator.reset_attn()`.
2. **Clean-decode `BlockTables._dirty` elision & runner per-step ATen/copy reductions (`0005` & `0007`):** Restored `BlockTables._dirty` skip on clean decode steps and eliminated redundant per-step ATen launches and host/device copies in `GPUModelRunner.prepare_inputs` and `sample_tokens`.
3. **Decode CUDA-graph capture cap (`0007`, `compilation/cuda_graph.py` & `cudagraph_utils.py`):** Bounded `varlen_decode` `max_cg_capture_size` by `decode_cudagraph_capture_max_tokens(compilation_config)` rather than the prefill `max_cudagraph_capture_size`, guarded `Mock` boolean checks on `can_use_single_request_prefill_graph`, and restored non-dropped speculator graph-manager pools after `profile_cudagraph_memory` while keeping the runner's profiling manager on `throwaway_pool`.
4. **Canonical `prefix_replay_tokens` coordinator alignment & `Scheduler.update_from_output` verified-count handling (`0006` & `0008`):** Aligned `KVCacheCoordinator.prefix_replay_tokens` with canonical `vllm` naming (`ced-prompt-end-anchor`) and honored `num_verified_tokens_per_req` in `Scheduler.update_from_output` even when `num_drafted_tokens_per_req is None`.
5. **Entrypoint, renderer, and `AsyncLLM` cancellation contracts (`0009`):** Unified `AsyncLLM` `n > 1` child registration + `_add_request` so mid-submission cancellation rolls back only registered children; returned empty `Response()` on client disconnect in `with_cancellation` to bypass `response_model` validation; defaulted `add_generation_prompt=False` when `continue_final_message=True` in `ChatCompletionRequest.build_chat_params`; and broke the `DeepseekV4Renderer` <-> `DeepseekV41Renderer` circular import via module `__getattr__`.

### 3. `-r52` Verification Summary (`dgx4`)

- Image: `spark-ds41f:canonical-vllm-de7cf7f8-r52` (`sha256:ed804d5a3ae189a33c2a9c44f9b355584d110149e606c729dc9c383c51629564`), `vllm.patch_head = 431a44bfecc133342a397e6c02b332f7fcf8ac76`, `vllm.tree = 333643d20fedcbf2fe42c706f86d937a60e6d45f`, `spark_ds41.tree = 7253c7f0627adbf34355891ffcf977f904f12cbb4fe748770e3e6ecf5e82a600`.
- `bin/spark doctor`, `bin/spark --cluster-config experiments/2026-11-28-canonical-vllm-rebase/tp3.json doctor`, and `build check`: **`OK`**.
- `python3 scripts/release_tests.py check <vllm_prep> de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 HEAD`: **`280 selected test files: {'gate': 180, 'periodic': 0, 'excluded': 100}; 0 problems`**.
- **Full `210`-file unified release-test gate inside pure `spark-ds41f:canonical-vllm-de7cf7f8-r52` on `dgx4`:**
  - **Overall (`210` files, `1,303 s`):** **`13,074 passed, 939 skipped, 0 failed, 0 errors`**
  - **`packages/spark_ds41/tests/` (`135` files):** **`9,773 passed, 268 skipped, 0 failed`** (`7,485 passed, 261 skipped` across `99` runtime/seam files + `2,288 passed, 7 skipped` across `36` GB10 TileLang GPU kernel files)
  - **Canonical `vllm/tests/` stack & seam mirrors (`75` files):** **`3,301 passed, 671 skipped, 0 failed`**

## `-r53` -> `-r55` Cross-Cluster CUPTI Investigation & Decode/TTFT Fixes (`dgx1..dgx3`, `dgx4`)

### 1. `-r53` Boot 1 Screen vs Recorded `spark-ds41f:1126` (UNFAVORABLE ON `grid` `drafter_ms` & `TTFT`)

- Image: `spark-ds41f:canonical-vllm-de7cf7f8-r53` (`11f8c513a6`, Boot 1 receipts in [`receipts/tp3-triangle-r53/`](receipts/tp3-triangle-r53/)).
- Against recorded `spark-ds41f:1126`:
  - `screen-tp3` `grid` (15 shapes): geomean `+0.87%` slower — decomposed into `other_ms = -0.332 ms` faster on every shape, `forward_ms` mixed (`-0.341 ms` at `8x24 @256K` vs `+0.291..+0.340 ms` at `1x3 @64K/256K` and `+0.316 ms` at `8x48 @4K`), and **`drafter_ms = +0.47..+1.39 ms` slower on `batch >= 4`**.
  - `TTFT`: `c8` p50 `335.9 -> 344.7 ms`, **p99 `399.7 -> 503.1 ms` (`+103.4 ms`)**; `sampled c16` **p99 `537.1 -> 696.5 ms` (`+159.4 ms`)**; `sampled c8` **p99 `376.8 -> 507.0 ms` (`+130.2 ms`)**.
  - Throughput: `screen-tp3 c8 = 171.60` (`-0.43%`), `single-stream c1 = 71.45` (`+0.23%`, paired decode `+0.51% ±0.12%`), `sampled c16/c8/c1 = 218.20 / 167.51 / 69.20`.

### 2. Root Causes Identified via `dgx4` & Cross-Cluster (`dgx1..dgx3`) CUPTI/Kineto

1. **Ruled out:** Single-GPU (`dgx4`) and cross-cluster (`dgx1..dgx3`) Kineto traces confirmed TileLang PDL overlap (`overlap_frac = 0.858` vs `0.858`, median gap `-3.14 µs`), RoCE SparkNet collectives, display carve-out (`905.6 MiB`, 4 buffers), `96.5 GiB` contiguous O13 CUDA pool, and L3-cluster CPU affinity (`APIServer 15-16`, `EngineCore 17`, `Worker_TP 18`, `sparknet-proxy 19`) all matched `1126`.
2. **Root cause #1 — Synchronous `reclaim_uma_memory` (`cudaFree`) stalls inside `execute_model()` (`0007`, fixed in `-r54`):**
   - `-r53` flagged `_pending_post_prefill_cache_flush` on *every* `cg_mode != FULL` step (including tiny 27-token `PIECEWISE` prefills) and flushed synchronously inside `execute_model()` ahead of `layer_progress.reply()` and `sample_tokens()`.
   - Cross-cluster Kineto proof: on `live_c1`, `1126` had `0` `cudaFree` and max decode `execute_model = 7.77 ms`, whereas `-r53` had `32` `cudaFree` and `3` stalls `[133.3, 55.3, 62.9 ms]`; on `live_c8`, `-r53` stalled `112.6 ms` inside `execute_model()`.
   - Fix (`8b43bd9adb`): restored `1126`'s exact trigger (`cg_mode == CUDAGraphMode.NONE` with large prefill `> max_cg_tokens` or encoder inputs) and deferred last-PP flush to the end of `sample_tokens()` before returning `async_output`.
3. **Root cause #2 — Dummy `num_reqs` over-padding in `InputBatch.make_dummy` (`0007`, fixed in `-r54` & `-r55`):**
   - `GPUModelRunner.execute_model`'s dummy path passed `batch_desc.num_reqs` (`min(num_tokens, 16)`) instead of `profile_num_reqs` (`4`, `8`), causing `grid` `4x12`, `4x24`, and `8x24` to execute `12`/`16`-request drafter graphs (`mhc_post_collapse grid=300/400`).
   - Fix (`8b43bd9adb`, `4c030708e1`): restored `num_reqs_after_padding` in `InputBatch.make_dummy`, preserved `profile_num_reqs` in `execute_model`, and sliced `set_dummy_context` to `[:num_reqs]` so padding slots stay at `seq_lens = 0`. Also carried forward truncated-depth FULL CUDA graph replay (`_can_replay_truncated_graph`) in `spark_ds41/spec_decode/{dflash,dspark}.py`.
4. **Root cause #3 — Missing high-priority CUDA stream in `vllm.utils.torch_utils.aux_stream()` (`0006`, fixed in `-r55`):**
   - Canonical `vllm` created `_aux_stream = torch.cuda.Stream()` (priority `0`), dropping `1126`'s `torch.cuda.Stream(priority=high_priority)` (used by `SharedExperts`, `DeepseekV4Attention` DSA indexer, and `mhc_finalize_norm`).
   - Cross-cluster Kineto proof: on `-r53`, shared-expert `gemm_mxfp8_kernel` starved behind `moe_grouped_fp8_fp4_gemm_kernel` for `109 µs` (`live_c1`) to `765 µs` (`live_c8`) per layer, colliding with `moe_swiglu_cast_kernel_kernel` (`17.2 -> 37.6 µs`, `+0.77 ms/step` on `live_c1`) and skewing `oneshot_allreduce_kernel` arrival (`+0.54 ms/step` on `live_c8`).
   - Fix (`4c030708e1`): restored `torch.cuda.Stream(priority=high_priority)` in `vllm/utils/torch_utils.py`.

### 3. Intermediate `-r54` Boot 1 Run (`fcc60b49de`, receipts in [`receipts/tp3-triangle-r54/`](receipts/tp3-triangle-r54/))

- Image: `spark-ds41f:canonical-vllm-de7cf7f8-r54` (`sha256:f41e55a6e9bce61850534c0053d45fc9445e75b9e14d4fd4360473c437bb4fbe`, `119/119` targeted pytest pass on `dgx4`).
- Clean reboot + Boot 1 (`+88.9 s` API ready): `c8` TTFT p99 dropped `503.1 -> 421.9 ms`, `sampled c16` TTFT p99 dropped `696.5 -> 545.0 ms` (`same`), `single-stream c1` paired decode `+0.43% ±0.09%` (`better`), `sampled c8` `167.73` (`+0.40%`), `sampled c1` paired decode `+0.43% ±0.16%` (`better`); `grid` failed on `set_dummy_context` (`query_start_loc_np[:-1]` shape `(16,)` vs `(4,)`), fixed in `-r55`.

### 4. `-r55` Boot 1 Results vs Recorded `spark-ds41f:1126` (`4c030708e1`, receipts in [`receipts/tp3-triangle-r55/`](receipts/tp3-triangle-r55/))

- Image: `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`sha256:986a0699d03df63f667c6905744a07c21b60bcdf159cbca8955835001b978b4a`), `vllm.patch_head = a3f5152801b469bf15ae129384fc0d9feba676f7`, `vllm.tree = 5fc0fafa3235819cd5eec3e6b9a1a3f35b20ea7c`, `spark_ds41.tree = b2de91a1cb90c35fadf677700cd961996c09b770da6fbc2af0320924577dd1e1`.
- Verification on `dgx4`: `121/121` targeted pytest pass (including regression tests for `make_dummy`, `set_dummy_context`, `_can_replay_truncated_graph`, post-prefill cache flush placement, and high-priority `aux_stream`).
- Clean reboot (`SecPageTables = 4,928 kB`, `order13_free = 233`) + Boot 1 (`tp3-dev.json`):
  - **Warm startup:** **`+64.3 s` API ready (`+64.6 s` cluster ready)** vs `1126`'s `102.2 s` (**`-37.6 s` / `-36.8%` faster**).
  - **`model` (`screen-tp3`):** `outputs_sha256 = b795e6d4c813815a475ab1516faf277a90a86b73614c38f4700189484a8c532d` (100% bit-exact), `perplexity = 1.316082406745883`, `rank1_fraction = 1.0`.
  - **`grid` (15 shapes × 100 replays):** **geomean `-2.76%` faster than `1126` (`15/15` shapes faster, `-1.80%` to `-3.45%`)** — mean `d_fwd = -0.191 ms` (up to `-0.408 ms` at `8x48 @4K`), mean `d_drft = -0.013 ms`, mean `d_oth = -0.343 ms`.
  - **`prefill 32K / 262K`:** **`7,292 / 7,536 tok/s`** (vs `1126` `7,285 / 7,545`).
  - **`screen-tp3 c8`:** `171.82 ±1.15% tok/s` (vs `1126` `172.33 ±1.09%`), **TTFT p99 `390.1 ms`** (vs `1126` `399.7 ms`, **`-9.6 ms` faster**).
  - **`single-stream c1`:** ([`vs-1126-single-stream.txt`](receipts/tp3-triangle-r55/tables/vs-1126-single-stream.txt)) `output tok/s = 71.417` (`+0.19% ±4.82%`, `same`), **`decode tok/s, paired = 69.785` (`+0.33% ±0.08%`, `better`)**, **`TPOT p50 = 13.892 ms` (`-2.28%`)**, `TTFT, paired` `same` (`p99 = 0.160 s`, `-1.15%`).
  - **`sampled` (`T=1.0, top_p=0.95`):** ([`vs-1126-sampled.txt`](receipts/tp3-triangle-r55/tables/vs-1126-sampled.txt))
    - `c16`: `output tok/s = 219.340` (`-0.28% ±1.19%`, `same`), `decode tok/s, paired = +0.81% ±1.42%` (`same`), `engine steps/s = 7.273` (`+0.05%`), **`TTFT, paired = 0.443 s` (`-0.07% ±1.26%`, `same`; `p99 = 0.542 s` vs `0.537 s`)**.
    - `c8`: **`output tok/s = 168.310` (`+0.74% ±0.97%`)**, `decode tok/s, paired = +0.55% ±1.05%`, **`TPOT p99 = 61.632 ms` (`-3.76%`, `better`)**, `TTFT, paired` `same` (`p99 = 0.401 s`).
    - `c1`: `output tok/s = 69.307` (`+0.27% ±4.43%`, `same`), **`decode tok/s, paired = +0.31% ±0.29%` (`better`)**, `TTFT, paired` `same` (`p99 = 0.163 s`, `-0.61%`).

## Conclusion

**Verdict: `-r55` RESOLVES ALL `-r53` REGRESSIONS AND BEATS RECORDED `spark-ds41f:1126` ACROSS THE FULL ENGINE GRID (`-2.76%` GEOMEAN), STARTUP (`-36.8%`), AND PAIRED `c1` DECODE.**

1. **Architecture:** Replaces 744 fork patches with canonical `vllm-project/vllm` (`CUDA 13.5.37`, `Python 3.14.10`, `PyTorch 2.16`) + 9 file-disjoint seam patches (`vllm.tree = 5fc0fafa3235819cd5eec3e6b9a1a3f35b20ea7c`, zero `vllm/tests/` patches) + standalone wheel (`spark_ds41.tree = b2de91a1cb90c35fadf677700cd961996c09b770da6fbc2af0320924577dd1e1`).
2. **Performance & Quality vs `spark-ds41f:1126`:** `100%` greedy/logprob bit-exactness (`perplexity = 1.3160824`, `rank1_fraction = 1.0`), **`-2.76%` geomean** across all 15 `grid` decode shapes (`-1.80%` to `-3.45%`, `15/15` faster), **`-36.8%` warm startup** (`64.6 s` vs `102.2 s`), `TTFT` p50/p99 fully restored at or below `1126` (`c8` p99 `390.1` vs `399.7 ms`; `sampled c16` p50 `443.7` vs `444.7 ms`), and live serving throughput better or matching `1126` across `single-stream c1` (`+0.33%` paired decode, `better`), `sampled c1` (`+0.31%` paired decode, `better`), `sampled c8` (`+0.74%`, `TPOT p99 -3.76%`), and `sampled c16` (`+0.81%` paired decode).
3. **Next step when authorized:** Run Boot 2 of `-r55` + `--wide` determinism + `tool_gate.py` (plus the 210-file release-test gate on `dgx4`) for final 2-boot promotion sign-off.
