# spark-ds41f

**DeepSeek V4.1 Flash on DGX Sparks. No switch required.\***

A reproducible deployment of DeepSeek-V4.1-Flash-1214 across one to eight DGX Sparks:
the Docker/vLLM build, the tuning, and every benchmark behind it. The site,
[switchle.ss](https://switchle.ss), is rendered from this repository's manifests.

- **Native weights.** DeepSeek's checkpoint, unchanged: the published FP8/FP4/BF16 weights
  and tokenizer, loaded directly. Nothing is re-quantized.
- **Correct first.** DeepSeek's reference arithmetic term for term, temperature-0 outputs
  that do not depend on the batch, and a determinism gate and release tests that every
  promotion passes ([docs/testing.md](docs/testing.md)).
- **Then fast.** Every speed-up lands as a measured experiment against the release before
  it, and the unfavourable runs are kept ([docs/methodology.md](docs/methodology.md)).

| | |
| --- | --- |
| Context | 1,048,576 tokens on 3–8 Sparks (`262,144` on 1–2 Sparks and 4 KiB TP3) |
| Sessions | 32 at once on 4–8 Sparks (`192`-row CUDA graphs), 16 on 3 Sparks (`8` on 4 KiB TP3), 4 on 1–2 Sparks |
| Prompt cache | up to 27 full 1M contexts on `tp8-switched` (`25.5 GiB`/rank), 26 on `pp2-tp2-*` (`24.0 GiB`/rank), 25 on `tp5-switched` & `pp2-tp3-switched` (`24.0 GiB`/rank), 17 on `tp4-*` (`16.5 GiB`/rank), 5 on `tp3-*`, 11 full 256K contexts on `tp1`/`tp2-*` (`3.0 GiB`/rank); every response reports its cache hits |
| Fabrics | single-node (`tp1`), switchless direct (`tp2-direct`), triangle (`tp3-triangle`, `-4k`), ring (`tp4-ring`, `pp2-tp2-ring`), and switched\* (`tp2-switched` to `tp8-switched`, `pp2-tp2..4-switched`) |
| Speed | DSpark and CopyDrafter speculative decoding, CED row skip, prefill yield, CUDA `13.5.79`, pure-TileLang kernels (`TileLang v0.1.16`), `sparknet v0.6.0` event-driven futex RoCE collectives and PP P2P, unified `GlobalExpertSlotPool` + graphed DSpark offload (`TP1`/`TP2`), and uneven-TP water-filling shard placement (`TP5..TP8`); latest measured numbers in [Performance](#performance) |
| Steering | Optional per-request [weightless](https://weightle.ss) (`glp` block) — omitted from the default `1214` recipe until a `1214` GLP vector is published and qualified (last enabled by default in `spark-ds41f-1209` for `1017`) |
| API | OpenAI-compatible, with the DeepSeek API's effort aliases and `thinking` switch, plus OpenResponses / `CustomTool` support |

\* We do support switches: `tp2-switched` to `tp8-switched` and `pp2-tp2..3-switched` (qualified in
`spark-ds41f-1209`, plus configured 8-node `pp2-tp4-switched`; [docs/switched-fabric.md](docs/switched-fabric.md)). We just never needed one.

Production is **spark-ds41f-1214**, serving DeepSeek-V4.1-Flash-1214 (`8108c1f4`) across
sixteen hardware shapes on one image (`spark-ds41f:1214`;
[release notes](experiments/2026-10-26-spark-ds41f-candidate/release-notes.md), frozen in
[releases/spark-ds41f-1214](releases/spark-ds41f-1214/)). It advances `spark-ds41f-1209` onto
canonical `vllm-project/vllm` `0.35` (`f07ca06331e1`, `24` thin seam patches) plus the standalone
[packages/spark_ds41](packages/spark_ds41/) runtime wheel on the official ARM64 `cu135-nightly`
base (CUDA `13.5.79`, Python `3.14.10`, PyTorch `2.16`), with **TileLang** (`v0.1.16`) as the
only serving kernel family, rebuilt `NCCL v2.32.3-1`, and
[sparknet](https://github.com/christopherowen/dgx-spark-networking) (`v0.6.0`) one-shot RoCE
collectives, PP P2P, and event-driven futex proxy parking (`0.0` idle wakeups/s). Checkpoints
load directly (`--load-format direct`, `VLLM_PLUGINS` empty) with checkpoint-fingerprinted
disk-Engram table caching (`#1407`), `1214` assistant grounding-token parity, and typed runtime
feature configuration (`--additional-config`). Full multi-shape release-suite benchmarks have not
been re-run on `1214` yet; each shape retains its recorded `spark-ds41f-1209` reference until a
fresh qualification round lands. [docs/fundamentals.md](docs/fundamentals.md) explains the model
itself: GEMM shapes, number formats, attention, mHC, Engram, DSpark, and how the ranks split the
layers.

One recipe, [config/cluster.json](config/cluster.json), serves all sixteen shapes on one image:
single-node (`tp1`), two nodes direct or switched (`tp2-direct`, `tp2-switched`), three nodes in
a [switchless triangle](docs/switchless-topology.md) (`tp3-triangle`, `tp3-triangle-4k`) or
switched (`tp3-switched`), four in a ring (`tp4-ring`, `pp2-tp2-ring`), and four to eight through
a switch (`tp4-switched` to `tp8-switched`, `pp2-tp2..4-switched`,
[docs/switched-fabric.md](docs/switched-fabric.md)). The shapes differ only in their cabling
(node map, transport, NCCL settings) and their memory sizing.

## Quick start

You need one DGX Spark, two cabled to each other, three cabled as a triangle, four cabled as a
ring, or two to eight cabled into a switch, on DGX OS 26.09.2 or later. Each node needs about
480 GiB of free disk, Docker with the NVIDIA runtime, and passwordless SSH and `sudo` from the
head node. One or two Sparks read routed experts from disk on demand, so they serve a shorter
context and decode slower than three or more
([docs/setup.md](docs/setup.md#requirements-and-tested-configurations)).
[docs/setup.md](docs/setup.md) is the full guide: what each stage changes on your machines, how
to check it, how to [upgrade an existing site](docs/setup.md#9-upgrading-an-existing-site), and
how to undo it.

| Sparks | Shape of [config/cluster.json](config/cluster.json) | Context | Kernel | [Memory saver](https://github.com/christopherowen/dgx-spark-memory-saver) |
| --- | --- | ---: | --- | --- |
| 1 | `tp1` | 262,144 | 64 KiB | required |
| 2 | `tp2-direct` | 262,144 | 64 KiB | required |
| 3 | `tp3-triangle-4k` | 262,144 | stock 4 KiB | not needed |
| 3 | `tp3-triangle` | 1,048,576 | 64 KiB | required |
| 4 | `tp4-ring`, `pp2-tp2-ring` | 1,048,576 | 64 KiB | required |
| 2, switched | `tp2-switched` ([docs/switched-fabric.md](docs/switched-fabric.md)) | 262,144 | 64 KiB | required |
| 3 to 8, switched | `tp3-switched` to `tp8-switched`, `pp2-tp2..3-switched` (`pp2-tp4-switched` `--unqualified-shape`; [docs/switched-fabric.md](docs/switched-fabric.md)) | 1,048,576 | 64 KiB | required |

Name your cabling once with `bin/spark site shape NAME --apply`; every command then resolves the
recipe at that shape (`--shape NAME` overrides it; the default is `tp4-ring`). The 4 KiB shape
needs no kernel change, so it is the shortest path to a running service. A shape starts only once
a release benchmark has qualified the recipe's image on it (`benchmark_reference`);
`cluster start --unqualified-shape` overrides that. Before writing your site's node maps,
`./scripts/example_site.py` initializes git-ignored example maps on a fresh clone for offline
`bin/spark doctor` and test runs.

| Stage | Do | Check |
| --- | --- | --- |
| 1 | [Host baseline](docs/setup.md#1-host-baseline): `scripts/host-recovery apply`, headless boot, `nvidia-drm` mode setting, reboot | `scripts/host-recovery check` |
| 2 | [64 KiB kernel and memory saver](docs/setup.md#2-kernel-64-kib-profiles) (64 KiB profiles only) | `getconf PAGESIZE` prints 65536 |
| 3 | [Fabric](docs/setup.md#3-fabric-cabling-and-addressing): cable, then address with `sparknet topology discover` | 9000-byte pings on every cable path |
| 4 | [Site configuration](docs/setup.md#4-site-configuration): node map, head address, interfaces, `bin/spark site shape NAME --apply` | `bin/spark doctor` |
| 5 | [Model](docs/setup.md#5-model): the pinned checkpoint on every node; the [GLP steering file](docs/setup.md#glp-steering-file) is optional | `bin/spark doctor --live` warns where it is missing |
| 6 | [Image](docs/setup.md#6-image): `bin/spark build prepare`, `bin/spark --cluster-config config/cluster.json build image --apply`, copy to every node | one image ID everywhere |
| 7 | [First start](docs/setup.md#7-first-start): `bin/spark --cluster-config config/cluster.json cluster start --apply` | `bin/spark doctor --live` |
| 8 | [Verify](docs/setup.md#8-verify): `bin/spark bench` | quality 5/5, no regressions |

Read-only commands default to `config/cluster.json` at the site's shape; every command that takes
`--apply` refuses to act until `--cluster-config <profile>` is named before the subcommand. The
repository never changes a host by itself: `bin/spark doctor` only reports and prints each fix as
a command for you to run ([docs/doctor.md](docs/doctor.md)). `cluster start` refuses to launch
until the profile's kernel, fabric, cabling, and image checks pass, and refuses to change a
running engine's shape unless `--change-shape` is passed
([launch preflight](docs/doctor.md#launch-preflight)).

## Current baseline

The promoted baseline is
[manifests/baselines/2026-12-09-spark-ds41f-1209.json](manifests/baselines/2026-12-09-spark-ds41f-1209.json),
qualified across fifteen of the sixteen configured topologies (`pp2-tp4-switched` is configured
and `--unqualified-shape`; [docs/switched-qualification.md](docs/switched-qualification.md)).
Full active settings, source-tree digests, and image provenance are in
[docs/current-state.md](docs/current-state.md) and on [switchle.ss](https://switchle.ss)
([docs/index.html](docs/index.html), rendered and verified by `scripts/render_docs.py`).
Each shape the site can select has its own address, `switchle.ss/<shape>/` (for example
[switchle.ss/tp3-triangle/](https://switchle.ss/tp3-triangle/)): a link to it previews as that
shape's card and opens the site, at its own address, with that shape selected. Posts from people
running the recipe are at [switchle.ss/love/](https://switchle.ss/love/): `site/love.json` holds each post's
address, author and text, and the page shows them newest first. Pictures are linked from X, not copied.

<!-- BEGIN GENERATED: current-baseline-summary -->
| Shape | Ranks & transport | Context | Sequences | Batch budget | KV pool / rank | Min free RAM (head / workers) | Full contexts held (startup line) | Qualified reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tp4-ring` **(default)** | TP4 `oneshot-ring4` (64 KiB) | 1,048,576 | 32 (up to 575,488 tok each) | 18,624 | 16.5 GiB | 11.24 / 14.07 GiB | 17 (17.73x; startup `18,579,043` / `17.72x`) | [`spark-ds41f-1221`](manifests/suites/2026-12-21-spark-ds41f-1221-tp4/) |
| `tp4-switched` | TP4 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 579,328 tok each) | 16,576 | 16.5 GiB | 9.72 / 11.14 GiB | 17 (17.85x; startup `10,176,762` / `9.71x`) | [`spark-ds41f-1209`](manifests/suites/2026-12-09-spark-ds41f-1209-tp4-switched/) |
| `tp5-switched` | TP5 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 831,488 tok each) | 32,960 | 24.0 GiB | 11.34 / 12.27 GiB | 25 (25.45x; startup `10,006,592` / `9.54x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-switched5.json) |
| `tp6-switched` | TP6 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 300,288 tok each) | 24,768 | 9.5 GiB | 4.45 / 6.46 GiB | 9 (9.42x; startup `4,726,615` / `4.51x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-switched6.json) |
| `tp7-switched` | TP7 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 529,920 tok each) | 32,960 | 16.0 GiB | 8.46 / 8.44 GiB | 16 (16.35x; startup `6,671,091` / `6.36x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-switched7.json) |
| `tp8-switched` | TP8 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 888,064 tok each) | 32,960 | 25.5 GiB | 9.23 / 9.37 GiB | 27 (27.16x; startup `10,632,005` / `10.14x`) | [`spark-ds41f-1209`](manifests/suites/2026-12-09-spark-ds41f-1209-tp8-switched/) |
| `tp3-triangle` | TP3 `oneshot-direct` (64 KiB) | 1,048,576 | 16 (up to 300,544 tok each) | 15,456 | 4.9062 GiB | 6.64 / 8.25 GiB | 4 (4.71x; startup `3,125,451` / `2.98x`) | [`spark-ds41f-1209`](manifests/suites/2026-12-09-spark-ds41f-1209-tp3/) |
| `tp3-switched` | TP3 `oneshot-switched` (64 KiB) | 1,048,576 | 16 (up to 213,248 tok each) | 15,456 | 3.75 GiB | 5.13 / 6.82 GiB | 3 (3.40x; startup `2,388,866` / `2.28x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-switched3.json) |
| `tp3-triangle-4k` | TP3 `oneshot-direct` (4 KiB) | 262,144 | 8 (up to 262,144 tok each) | 4,144 | 2.2 GiB | 8.35 / 9.84 GiB | 8 (8.79x; startup `1,338,742` / `5.11x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp34k.json) |
| `tp2-direct` | TP2 `oneshot-direct` (64 KiB) | 1,048,576 | 8 (up to 317,696 tok each) | 16,448 | 3.0 GiB | 4.17 / 6.13 GiB | 2 (2.49x; startup `1,857,274` / `1.77x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-direct2.json) |
| `tp2-switched` | TP2 `oneshot-switched` (64 KiB) | 1,048,576 | 8 (up to 317,696 tok each) | 16,448 | 3.0 GiB | 4.94 / 6.42 GiB | 2 (2.49x; startup `1,857,274` / `1.77x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-switched2.json) |
| `tp1` | TP1 `local` (64 KiB) | 1,048,576 | 4 (up to 379,136 tok each) | 4,128 | 1.5 GiB | 4.01 / 4.01 GiB | 1 (1.47x; startup `1,452,838` / `1.39x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp1.json) |
| `pp2-tp2-ring` | TP4 `oneshot-pp2-ring4` (64 KiB) | 1,048,576 | 32 (up to 862,208 tok each) | 16,576 | 24.0 GiB | 10.39 / 9.56 GiB | 26 (26.38x; startup `14,802,563` / `14.12x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-pp2tp2ring.json) |
| `pp2-tp2-switched` | TP4 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 862,208 tok each) | 16,576 | 24.0 GiB | 9.10 / 8.03 GiB | 26 (26.38x; startup `14,802,563` / `14.12x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-pp2tp2switched.json) |
| `pp2-tp3-switched` | TP6 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 846,848 tok each) | 24,768 | 24.0 GiB | 29.22 / 29.21 GiB | 25 (25.92x; startup `11,941,012` / `11.39x`) | [`spark-ds41f-1209`](manifests/benchmarks/2026-12-09-spark-ds41f-1209-pp2tp3switched.json) |
| `pp2-tp4-switched` | TP8 `oneshot-switched` (64 KiB) | 1,048,576 | 32 (up to 1,048,576 tok each) | 32,960 | 36.0 GiB | — | 39 (39.11x; startup `15,009,977` / `14.31x`) | unqualified (`--unqualified-shape`) |
<!-- END GENERATED: current-baseline-summary -->

[config/cluster.json](config/cluster.json) defines shared settings once and overrides only each
shape's node map, transport, NCCL parameters, memory sizing, and `benchmark_reference`
([scripts/recipe.py](scripts/recipe.py); [docs/memory-profiles.md](docs/memory-profiles.md)).

## Performance

<!-- BEGIN GENERATED: performance-summary -->
Current qualified reference runs by shape (from `config/cluster.json` and `manifests/suites/`):

| Metric | `tp4-ring` ([`spark-ds41f-1221`](manifests/suites/2026-12-21-spark-ds41f-1221-tp4/)) | `tp3-triangle` ([`spark-ds41f-1209`](manifests/suites/2026-12-09-spark-ds41f-1209-tp3/)) |
| --- | ---: | ---: |
| Decode step geometric mean (20 TP4 / 15 TP3 shapes) | 17.95 ms | 18.52 ms |
| Decode, 32 streams (`c32` output tok/s) | 288.6 | — |
| Decode, 24 streams (`c24` output tok/s) | 265.5 | — |
| Decode, 16 streams (`c16` output tok/s) | 242.7 | — |
| Decode, 8 streams (`c8` output tok/s) | 198.6 | 171.8 |
| Decode, 4 streams (`c4` output tok/s) | — | 133.2 |
| One conversation at a time (`single-stream` `c1` output tok/s) | 90.0 | 71.5 |
| Sampled decode (`temp=1.0, top_p=1.0`), c32 / c16 / c8 / c1 (tok/s) | 283.8 / 235.9 / 194.5 / 85.9 | — / 219.9 / 168.8 / 69.3 |
| Poisson arrivals (0.7 / 1.0 TP4 or 0.42 TP3 req/s), output (tok/s) | 179.9 / 255.2 | 119.7 |
| Source-text prefill, 32K (tok/s) | 14,060 | 7,523 |
| Prefill, 131K (tok/s) | 15,230 | 7,720 |
| Prefill, 262K (tok/s) | 15,199 | 7,686 |
| Prefill, 524K (TP4) / 500K (TP3) (tok/s) | 14,926 | 7,542 |
| Prefill, 1M (tok/s) | 14,227 | 7,259 |
| Short-request TTFT p50 during 131K prefill, 3 / 11 / 23 (TP4) or 3 / 6 (TP3) streams | 0.58 s / 0.70 s / 0.75 s | 0.80 s / 0.58 s |
<!-- END GENERATED: performance-summary -->

Across all fifteen qualified shapes in `spark-ds41f-1209` (interactive tables and charts by
fabric and Spark count on [switchle.ss](https://switchle.ss)):

- **Sonar distinct-prompt suites** ([manifests/suites/](manifests/suites/)): at `c1 / c16 / c32`,
  `tp8-switched` reaches `131.2 / 398.7 / 528.1 tok/s` (`131K` prefill `13,171 tok/s`, `1M`
  `12,673`), `tp4-ring` reaches `90.1 / 282.1 / 375.5 tok/s` (`131K` `10,221`, `1M` `9,671`), and
  `tp4-switched` reaches `90.1 / 281.4 / 373.6 tok/s` (`131K` `10,504`, `1M` `9,900`);
  `tp3-triangle` reaches `71.5 / 133.2 / 171.8 tok/s` at `c1 / c4 / c8` (`131K` `7,720`, `1M`
  `7,259`).
- **Per-shape `bin/spark bench` matrices** ([manifests/benchmarks/](manifests/benchmarks/)):
  single-node `tp1` reaches `18.4..68.7 tok/s` (`c1..c4`, `131K` prefill `2,740 tok/s`),
  2-node `tp2-direct` reaches `41.1..135.1 tok/s` (`131K` `4,885`, `tp2-switched` `38.4..126.5`),
  stock-kernel `tp3-triangle-4k` reaches `66.4..414.6 tok/s` (`c1..c8`, `131K` `8,560`),
  4-node `pp2-tp2-ring` reaches `50.9..682.1 tok/s` (`c1..c32`, `1M` `6,116`; `pp2-tp2-switched`
  `50.6..674.9`), 6-node `pp2-tp3-switched` reaches `64.1..846.9 tok/s` (`1M` `8,176`), and
  `tp5..tp7-switched` reach `91.9..1,015.5 tok/s` (`131K` `11,448..11,686`).

Promotion comparisons for `1209` and all earlier releases are in
[docs/benchmarks.md](docs/benchmarks.md). Independent community quality evaluations (including
`j0n`'s 8-hour, 5.8M-token GPQA Diamond run on stock-kernel `tp3-triangle-4k`:
**`0.922 ± 0.017`** across `792/792` samples) are archived in
[manifests/evals/](manifests/evals/README.md).

## Release history

Each promoted release freezes its recipe and upstream lock under `releases/<name>/` and records
its measurements in [manifests/baselines/](manifests/baselines/). Full per-release narratives and
legacy `spark3` / `karmic-kraken` naming notes are in [docs/current-state.md](docs/current-state.md);
promotion benchmark tables are in [docs/benchmarks.md](docs/benchmarks.md).

| Release | Date | Qualified shapes | Highlights | Frozen artifacts |
| --- | --- | --- | --- | --- |
| **spark-ds41f-1209** *(production)* | 2026-12-09 | 15 of 16 (`tp1`, `tp2-*`, `tp3-*`, `tp4..8-*`, `pp2-tp2-*`, `pp2-tp3-switched`) | Canonical `vllm-project/vllm` `main` (`19` seam patches) + `packages/spark_ds41` on `cu135-nightly`; `TileLang v0.1.16`, `NCCL v2.32.3-1`, `sparknet v0.6.0` futex proxy (`0.0` idle wakeups/s); unified `GlobalExpertSlotPool` + graphed DSpark on `TP1`/`TP2`; uneven-TP water-filling (`TP5..TP8`); `pp2-tp2/3-switched` & `c32` suites; numerical blast-radius quarantine; `+67.9 s` warm `tp4-ring` startup | [releases/spark-ds41f-1209](releases/spark-ds41f-1209/), [notes](experiments/2026-10-26-spark-ds41f-candidate/release-notes.md), [record](experiments/2026-10-26-spark-ds41f-candidate/candidate-81/README.md) |
| **spark-ds41f-1126** *(rollback)* | 2026-11-26 | 6 switchless + 6 switched (`1120` refs) | `sparknet v0.6.0` one-shot PP P2P + proxy ABI 10; first `pp2-tp2-ring` qualification (`24.0 GiB` KV); `tp3-triangle` `16` seqs & grid `-25.2%`; `tp1`/`tp2-direct` prefill & decode jump; `GLP-27 alpha=2.0` defaults | [releases/spark-ds41f-1126](releases/spark-ds41f-1126/), [record](experiments/2026-10-26-spark-ds41f-candidate/candidate-74/README.md) |
| **spark-ds41f-1120** | 2026-11-20 | 12 (`tp1`, `tp2-*`, `tp3-*`, `tp4..8-*`) | CUDA `13.5.37`; pure TileLang runtime closure; `32` streams (`192`-row graphs) on `TP4..TP8`; first `tp1`, `tp2-*`, and `tp3-triangle-4k` support with `io_uring` expert slots and RM `nvidiactl` carve-out | [releases/spark-ds41f-1120](releases/spark-ds41f-1120/), [record](experiments/2026-10-26-spark-ds41f-candidate/README.md#spark-ds41f-1120-candidate-62) |
| **spark-ds41f-1107** | 2026-11-07 | 8 (`tp3-triangle`, `tp4-ring`, `tp3..8-switched`) | First switched-fabric & uneven-TP (`TP3..TP8`) qualification; CopyDrafter beside DSpark; calibrated verification; loop containment; TP3 6-channel bidirectional NCCL ring | [releases/spark-ds41f-1107](releases/spark-ds41f-1107/) |
| **spark-ds41f-1030** | 2026-10-30 | 2 (`tp4-ring`, `tp3-triangle`) | TileLang as sole kernel family; direct `O_DIRECT` checkpoint loader; prefill yield; per-request `deepseek-v4.1-flash-weightless` GLP steering; PDL decode chain; 2-bit expert scale codes | [releases/spark-ds41f-1030](releases/spark-ds41f-1030/) |
| **spark-ds41f-1025** | 2026-10-25 | 2 (`tp4-ring`, `tp3-triangle`) | End-to-end TileLang serving (including vision tower and CED nonfinal row skip); `16,384` ring batch budget; prompt-cache hit reporting; pinned glibc malloc; `spark-ds41f` live naming | [releases/spark-ds41f-1025](releases/spark-ds41f-1025/), [record](experiments/2026-10-25-spark-ds41f-candidate/README.md) |
| **spark-ds41f-1022** & **`r6`–`r6x`** | 2026-10-05 to 10-23 | `tp3-triangle`, `tp4-ring` | Reference-precision arithmetic (`r6k`), native Engram reader & fail-stop collectives (`r6n`/`r6s`), upfront kernel prepare/freeze & `1017` checkpoint (`r6u`/`r6v`), 4-bit expert scale codes & TP3 `1M` (`r6x`), late admission & sink draft-zero rejection (`1022`) | [docs/current-state.md](docs/current-state.md), [docs/benchmarks.md](docs/benchmarks.md) |

## Repository contract

Three kinds of state stay separate:

1. `manifests/` holds immutable baseline records, reference benchmark and Sonar suite runs,
   community evaluation receipts, and post-release runtime-default records.
2. `config/` and `upstreams.lock.json` hold the promoted desired state that renders launches and
   image builds (with frozen per-release copies under `releases/`).
3. `experiments/` holds isolated candidates, scripts, and every measured run before promotion.

An experiment never becomes the baseline merely because it is running. Promotion requires
reproducible measurements across rebooted boots, an explicit owner decision, and one commit
updating the configuration, documentation, and immutable baseline record together.

## Commands

All commands run from the repository root:

```sh
bin/spark doctor
bin/spark doctor --live
bin/spark status
bin/spark render dgx1
bin/spark --cluster-config config/cluster.json cluster sync
bin/spark --cluster-config config/cluster.json cluster start --replace
bin/spark --cluster-config config/cluster.json cluster stop
bin/spark cache status
bin/spark --cluster-config config/cluster.json cache clear
bin/spark bench
bin/spark upstream list
bin/spark upstream prepare vllm
bin/spark build prepare
bin/spark build check
bin/spark build image
bin/spark --cluster-config config/cluster.json build image --apply
scripts/host-recovery check
scripts/host-recovery apply
```

- **Inspection (`doctor`, `status`, `render`, `cache status`):** always read-only. Plain `doctor`
  validates local configuration; `doctor --live` checks every node's running kernel, page size,
  driver, memory policy, fabric, image digest, CPU pinning, and checkpoint ext4 fragmentation
  (`--fragmentation-commands` prints offline `e4defrag` commands; [docs/doctor.md](docs/doctor.md)).
- **JIT caches (`cache status`, `cache clear`):** inspects or empties the profile's `/cache`
  directories (`tilelang`, `nv-compute`, `triton`, `vllm`; `--only` selects among them).
  `cache clear --apply` requires `--cluster-config` and refuses while any rank is serving.
- **Build & sync (`build prepare`, `build image`, `cluster sync`):** `build prepare` writes only
  under ignored `.work/build/` ([docker/README.md](docker/README.md)), and `build image` produces
  one OCI digest distributed across all ranks. `cluster sync` fetches a published `origin` commit
  (`main` for production), detaches every clean node checkout at that exact revision, preserves
  only the site's node map and writable `cache/` mount, and copies the profile's image to any
  node lacking that digest.
- **Coordinated lifecycle (`cluster start`, `cluster stop`) & host recovery:** `cluster start`
  preflights every configured rank, pre-arms a host-local startup memory guard (`5 GiB`), starts
  workers before the head, and switches all ranks to the steady-state guard (`3 GiB`) only after
  the API reports healthy. Host management-plane watchdog recovery (`host/recovery/`) protects
  SSH and Tailscale without restarting Docker ([docs/recovery.md](docs/recovery.md)).

## Benchmarking

Every measurement runs through [Sonar](https://github.com/christopherowen/Sonar), pinned in
[config/sonar.json](config/sonar.json) and checked out on first use under `.work/sonar/<revision>`
(`bin/spark sonar ARGS...` invokes it directly). This repository owns the shape-sized suites
([config/suites/](config/suites/)), testbed A/A floors ([scripts/sonar_table.py](scripts/sonar_table.py)),
and the cooling, fan-curve, memory, and thermal guards around each run.

- **Release qualification:** compares a candidate against the previous release across rebooted
  boots with Sonar suites in an exclusive lab window ([docs/release-benchmark.md](docs/release-benchmark.md)).
- **Live verification (`bin/spark bench`):** runs `doctor --live`, refuses a mismatched or busy
  cluster, aborts if `MemAvailable` approaches the steady memory guard, and writes a
  self-contained report under `results/private/bench/<UTC time>/bench.json` comparing each point
  against the shape's `benchmark_reference` with Welch 95% intervals (`3%` regression tolerance).
  The default quick run (~6 minutes) runs the `quality` gate (`5/5` temperature-0 LRU checks)
  and 3–4 samples per `decode` point; `--full` (~35 minutes) runs `quality`, `decode`, `sampled`,
  `prefill`, `prefix`, and `admission` to `2%` precision. Full suite, workload, and metric details
  (`step_ms`, `accepted_per_verified`, `portable`, `precision`, `compliance`) are in
  [docs/benchmarks.md#reproducing-with-binspark-bench](docs/benchmarks.md#reproducing-with-binspark-bench).

## Training

`bin/spark train` fine-tunes the served model on your own example conversations between serving
sessions, then serves the adapter beside the stock model. The trainer is Exploit Intel's
[dsv41-train](https://github.com/exploitintel/dsv41-train), pinned in
[config/trainer.json](config/trainer.json). No shape is qualified for training yet; the guide,
[docs/training.md](docs/training.md), starts with the checks to run.

## Upstreams

Pinned URLs, full immutable revisions, tracking refs, and ordered local patch series live in
[upstreams.lock.json](upstreams.lock.json) (`upstream` is the canonical project, `origin` is
Christopher's contribution fork when one exists, and this deployment repository is neither).
See [docs/upstreams.md](docs/upstreams.md) and [docker/README.md](docker/README.md) for the full
source map, OCI build pipeline, and contribution flow:

- **Engine & runtime package:** canonical `vllm-project/vllm` (`main`, thin integration seam
  patches in `experiments/2026-10-26-spark-ds41f-candidate/candidate-81/vllm/series`) plus the
  in-repo [packages/spark_ds41](packages/spark_ds41/) wheel, built on the digest-pinned official
  ARM64 `docker.io/vllm/vllm-openai` (`cu135-nightly`, CUDA `13.5.37`, Python `3.14.10`, PyTorch
  `2.16`). Historical locks through `spark-ds41f-1126` remain frozen under `releases/`.
- **Kernels & compiler:** `tile-ai/tilelang` (`v0.1.16` with SM120/SM121 patches) and
  `deepseek-ai/TileKernels` (`2.0.0`).
- **Networking:** [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking)
  (`sparknet v0.6.0` with event-driven futex proxy parking: one-shot RoCE collectives and PP P2P)
  and `NVIDIA/nccl` (`v2.32.3-1` rebuilt for SM121 with switchless-ring patches).
- **Weights & host tools:** unchanged `deepseek-ai/DeepSeek-V4.1-Flash` (`1017`), optional pinned
  `msuiche` GLP-27 steering vector ([config/cluster.json](config/cluster.json)),
  [dgx-spark-memory-saver](https://github.com/christopherowen/dgx-spark-memory-saver) (signed 64
  KiB DKMS module), and [Sonar](https://github.com/christopherowen/Sonar)
  ([config/sonar.json](config/sonar.json)).

External repositories reviewed for ideas rather than used as build inputs are tracked separately
in [docs/inspiration.md](docs/inspiration.md).
