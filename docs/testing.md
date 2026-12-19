# Testing

What proves a release is correct, where each proof runs, and when. Promotion requires every
layer below (see [methodology](methodology.md#promotion)); [release-benchmark.md](release-benchmark.md)
has the commands for each.

## Layers

| Layer | Proves | Runs | When |
|---|---|---|---|
| spark-ds41f unit suite (`tests/`) | recipes, config, lab, bench and tooling logic | CPU, any machine | before every push and merge, gated on its exit status |
| vLLM release tests (`config/release-tests.json`) | the serving code paths: TileLang kernels against DeepSeek's reference math, preparation, startup, scheduling, sampling, verification, collectives, parsers | the release image, one GB10, lab window | every release candidate image |
| Determinism gate (`gate.json`) | temperature-0 and greedy outputs identical to the previous release | the cluster, recipe shape | every candidate image |
| Cold boots (`coldboots.json`) | boot with one rank's, every rank's and every JIT cache empty; nothing compiles after preparation | the cluster | every candidate whose startup or kernels change |
| Release bench (`release.json`: the shape's release suite and `single-stream`) | no slower than the previous release, on distinct prompts; the single-stream speed users see | the cluster | every candidate, on the weights that will be served |

Each layer catches what the others cannot: the bench and determinism gate see only the
paths the workload takes; the release tests reach edge cases (null blocks, padding rows,
NaN, capacity boundaries) the workload rarely hits; the cold boots exercise cache states no
warm cluster has.

## Release tests

### Selection and classification

The release tests are the DeepSeek V4.1 Flash deployment's, spanning both `packages/spark_ds41/tests/`
and canonical `vllm/tests/` for every stack and patched-seam module.
`scripts/release_tests.py check VLLM_REPO BASE HEAD` selects:

- every test file in `packages/spark_ds41/tests/` (GB10 TileLang kernels, DSpark/DFlash, CED,
  direct `io_uring` loading, Engram, `sparknet` RoCE collectives, and Spark scheduler, KV-cache,
  worker, runner, tokenizer, parser, and entrypoint seams);
- the stack's upstream test files in `vllm/tests/`, by path (DeepSeek V4.1, TileLang, Engram,
  DSpark and the DFlash base it uses, CED, kernel preparation and startup, the JIT monitor, RoCE
  collectives);
- the upstream test files the patch series (`BASE..HEAD`) adds or changes;
- the upstream seam-mirror test files (`seam_mirror_candidates`) corresponding to every
  `vllm/**/*.py` module modified by `BASE..HEAD` (including `tests/tokenizers_/`, `tests/utils_/`,
  `tests/v1/core/` for `vllm/v1/core/sched/`, `tests/v1/worker/test_gpu_*.py`, and
  `tests/v1/spec_decode/`).

`config/release-tests.json` classifies each one, with its reason:

- **gate**: exact paths (`packages/spark_ds41/tests/...` and `tests/...`). Each file needs
  at least one passing test and no failures or errors. An empty selection fails too.
- **periodic**: worth running, not gating (none yet).
- **excluded**: paths or globs, with the reason: a model or path this deployment does not serve
  (other models' DSpark/DFlash, DeepSeek V4, GLM, Kimi, Qwen), a retired kernel path production does not
  take under TileLang (its TileLang equivalent is gated), an optional test-only dependency or
  multi-GPU environment the serving image does not carry, or unpromoted candidate tests.
- **deselect**: single tests of gate files left out, with the reason (intentional DS4.1 serving
  contract differences in an upstream file whose remaining tests guard patched seam modules).

`check` fails on an unclassified selected file, a gate file that also matches a periodic or
excluded pattern, and a gate file missing across `VLLM_REPO@HEAD` and `packages/spark_ds41/tests/`.
A new package test, an upstream test, or a seam patch to a `vllm/` module whose upstream test was
not previously selected is therefore triaged in the change that introduces it, never silently
skipped. Hand-picked per-release bundles let three DS4.1 tests break unnoticed for weeks (the CED
metadata tests, broken by the DSpark padding mask on 10-05 and the Engram host hash on 10-16, were
first run by r6u).

### Running

`scripts/release_tests.py gate VLLM_REPO HEAD manifest.json` writes the unified gate manifest;
`bundle` turns it into a kernel-lab bundle. The runtime image copies canonical `vllm` into
`/opt/spark-ds41f/candidate/vllm` and `packages/spark_ds41` into
`/opt/spark-ds41f/candidate/spark_ds41` alongside the installed `spark_ds41` wheel. Inside the
image, `release_test_runner.py` runs `vllm/tests/` chunks from `/opt/spark-ds41f/candidate/vllm`
and `packages/spark_ds41/tests/` chunks from `/opt/spark-ds41f/candidate/spark_ds41` with per-chunk
and per-file timeouts, strips and restores the `packages/spark_ds41/` prefix on `--deselect` and
JUnit outcomes, writes `/c/release-tests/<label>/results.jsonl` and JUnit XML, and ends with a
pytest-style summary for the lab's exit verdict.

Each file's JSON line includes `passed_ids` and `skips` with the test ID and reason.
An empty file or one with only skips fails the gate, even if other files pass.
Individual skips in a file with passing tests remain allowed.

To compare coverage, append a previous `results.jsonl` to the `bundle` command.
The bundle records the reference's passing test IDs in its copy of the manifest.
The lab verdict lists those that now skip under `new_skips`, with their reasons.
When pytest skips an entire module during collection, the verdict marks its
previously passing IDs with `collection: true` because pytest emitted only a
file-level result.
This list is informational. An empty list means no matched tests regressed to
skips. Without a reference the field is absent. Older count-only receipts
cannot identify passing tests, so use the first run with IDs as the reference.

### Environment contract

- **Clean environment.** The deployment's variables change what modules do at import:
  `VLLM_DS41_KERNEL_BACKEND=tilelang` makes every default `Scheduler` raise (in a series
  that still has the switch; a `tilelang-only` series has no such variable),
  `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1` makes the worker require the display carve-out.
  Tests set what they need (the kernel family through a fixture or `monkeypatch`), so the
  bundle exports only `HF_HUB_OFFLINE=1`, `PYTHONPATH`, a TileLang cache directory, the
  O_DIRECT test directories and `DS41F_SNAPSHOT`.
- **Offline, DS4.1 weights only, one GPU.** A test whose failure is exactly a missing resource
  (an uncached Hugging Face model or config, ray, more GPUs than the node's one) is reported as
  skipped, naming it
  (`scripts/release_tests/offline_skip.py`); any other failure, any other `ModelConfig`
  validation error included, stays a failure. Files that need such resources throughout are
  excluded.
- **Tests run against DeepSeek, not stand-in models.** Upstream tests name small hub models
  (`gpt2`, `facebook/opt-125m`, `Qwen/Qwen3-0.6B`) when they only need a tokenizer or a
  config. The deployment serves DeepSeek V4.1 Flash, so those ids resolve to the served
  checkpoint's `config.json` and tokenizer, never its weights
  (`scripts/release_tests/deepseek_models.py`).
  - The bundle mounts the recipe's checkpoint read-only, as serving does, and names its
    snapshot in `DS41F_SNAPSHOT`. The plugin then points the hub at a cache of symlinks.
  - Nothing is downloaded, and every node already holds the checkpoint.
  - A test whose setup DeepSeek V4.1's own config validation refuses is reported as skipped,
    naming the guard: aligned prefill chunks with no `long_prefill_token_threshold`, DBO or
    microbatching, a classic MTP or draft model, no tokenizer. It asks for a configuration the
    deployment cannot construct.
  - A test that needs a stand-in's weights or one of its tokens fails like any other test,
    and is fixed, deselected or excluded with its reason. For example,
    `test_schedule_concurrent_partial_requests` expects an unaligned partial chunk, so it is
    deselected.
  - On 1107's gate (2026-11-09, sp5..sp7), 202 tests used to skip offline. With the plugin:
    - 44 run and pass against DeepSeek's config and tokenizer;
    - 156 skip, each naming the DeepSeek guard or the GPUs it needs;
    - 2 are deselected.

    Every run is in [experiments/2026-11-09-deepseek-test-models](../experiments/2026-11-09-deepseek-test-models/README.md).
  - A new test in the series should name the served checkpoint, or a config it writes
    itself, instead of a hub model the nodes do not hold.
- **The serving image lacks test extras.** `tests/conftest.py` imports tblib to pickle worker
  tracebacks; a plugin (`scripts/release_tests/tblib_stub.py`) stands in so worker failures still
  raise with their message, and provides an `asyncio.run` fallback hook for `async def test_*`
  functions when `pytest-asyncio` is absent. ray, multiprocess, and `openai_harmony` are absent:
  upstream tests that need them throughout are excluded.

### Ownership

Tests are split cleanly across two trees without modifying `vllm/tests/` in the seam patch series:

- **`packages/spark_ds41/tests/`**: owned in this repository (`139` test files). Covers all GB10
  TileLang kernels, `spark_ds41` runtime modules, and every DS4.1/Spark contract carried by the
  nine `vllm` integration seam patches. Merged, rewritten, or retired in lockstep with the code.
- **Canonical `vllm/tests/`**: owned by `vllm-project/vllm` and never patched locally. Stack and
  seam-mirror files that run in the serving image are **gated** (`74` files); individual assertions
  where DS4.1 intentionally diverges from upstream's generic contract are listed in `deselect` with
  their reason; upstream files for unserved models or absent test-only dependencies are **excluded**
  with their reason.

## Audit, 2026-10-17

Two reviews read every stack test file (114) against the code it targets; a discovery run
executed every selected file in the r6u image. `config/release-tests.json` records the outcome per
file: 115 selected, 58 gate, 57 excluded, 6 single tests deselected. In summary:

### Broken against current code

Hand-built objects (`__new__`, `SimpleNamespace`) that miss attributes the code now reads, and
environment assumptions. Fixed in the series: the CED metadata tests (model state and drafter
attributes), the DFlash `propose` fixture (`_is_padding`, `_row_index`), the greedy Markov
sampler (`_vocab_parallel_greedy`), adaptive verification under a cost directory, the CED model
forward under GB10's default L2 prefetch, and DS4.1 backend selection (retired-backend-only, stale error
message). Broken but excluded (they test retired paths production does not take): the legacy DS4.1
attention preparation tests, 43 of 50 legacy workspace cases, three GLM/V3.2 sparse-MLA cases.
DS4.1's two configuration tests moved out of the legacy sparse-MLA API file (GLM, V3.2, DeepSeek V4)
into `tests/models/test_deepseek_v4_1_config.py`.

### Coverage gaps closed

- DS4.1 kernel-family routing for TileLang (attention backend and class, linear and MoE).
- The TileLang branch of kernel preparation (declare, compile, warm, step kernels, registry,
  heap release, freeze, bind, JIT monitor).
- The custom-op boundary lint now reads the TileLang modules that define custom ops.

### Gaps still open

- 39 tests of `test_kv_cache_utils.py` skip for want of offline Hugging Face configs; the
  DS4.1-relevant ones (null blocks, packing with real configs) should build their
  `ModelConfig` from a local config.
- No DS4.1 DSpark end-to-end acceptance test (acceptance is measured only by the bench).
- The JIT monitor's TileLang hook is tested only against fakes of TileLang internals; one test
  should compile a real kernel.
- The TileLang compressor test lacks the earlier compressor test's null-block, >2^31 element
  offset and rejected-suffix scenarios.
- The metadata and compressor TileLang tests use Triton kernels as oracles that production
  does not run: freeze them as test-local oracles.
- Legacy 4 GiB-plus workspace and replay tests drove shared code (graph replay, CED
  attention, the metadata builder) through retired kernels; they should be rewritten on TileLang.

### Consolidation

- One shared DS4.1 reference module (growing `tests/kernels/deepseek_v41_contracts.py`): MXFP8
  and block-32 dequantization, RoPE tables and FP64 rotation, E2M1 rounding and cache records,
  clamped SwiGLU, DeepSeek RMSNorm, the Engram gate, lookup dequantization and hash. Each is
  currently copied into two to four test files.
- DSpark greedy kernels: the vocabulary-parallel, greedy verification and greedy Markov
  replay tests into one file.
- The DFlash speculator base that DSpark uses: one shared hand-built-speculator fixture, so a new
  attribute is added in one place (the cause of three of the breakages above).
- Worker startup: preparation, rendezvous, RoCE health and startup preparation coordination as
  one group.
- `test_deepseek_v41_sp_project_reduce_scatter.py` into `test_deepseek_v4_1_sp_prefill.py`;
  the reasoning-effort tests into `test_deepseek_v41.py`.
