# Matrix-multiply kernels compiled for throughput

- **Date:** 2026-12-28
- **Status:** kernels timed, compared and chosen; the directive is on for 38 of them, compile check and kernel tests done. Not done: the engine with it (see "Boots").
- **Base commit:** `df4128d1feb` (`exp/2026-12-27-candidate-91`, r12). The first and second runs used `3110838d417` (r10) and r7's image.
- **Nodes:** the projections and the first runs on a Spaceport node (4 KiB pages), the rest on dgx1 (64 KiB pages, driver 580.196.07, 2,411 MHz). Every
  pair holds its own run without the directive on the same node, so no timing of one node is compared with one of the other.
- **One variable:** the PTX directive `.pragma "mma_throughput";` in the entry function of a TileLang kernel, chosen kernel by kernel.

## Result

The directive is on for 38 kernel configurations (`runs/winners.json`) and nowhere else. All outputs are the same bytes. There is no switch.

| Kernels | On | Gain in the state they are served in | Where |
| --- | --- | --- | --- |
| Drafter's Markov partials | 7 | +0.7 to +18% warm; one Spark's at 1 to 8 rows +0.5 to +1.8% | all shapes |
| Grouped projections, 1024 x 4096 | 3 | up to +17% warm at 65 to 96 rows and +12% at 49 to 64, mean +9.8 and +7.7%; the third +0.7% | the first two on four Sparks |
| Prefill's candidate scores | 1 | +5.5 and +7.4% | prompts; timed in the one-Spark engine only |
| Wide prompt projection, 32768 x 1280 | 1 | +3.6 to +5.6% from 512 rows | four Sparks, prompts |
| Other decode projections | 13 | +0.3 to +5.3% warm | four Sparks; five of them on one too, up to +0.5% |
| Sparse attention | 11 | +1.0 to +2.8% | all shapes |
| Expert strips of long prompts, 96-row tiles | 2 | four Sparks +0.1 to +0.7%, three up to +0.14% | prompts from 8,192 rows |

**What it is worth in the engine is not measured.** By the shares of the one-Spark trace the gains there add up to under 0.3% of the GPU time, less than a
boot resolves. For four Sparks, where the larger gains are, there is no trace to weigh them by. With the
one-Spark trace's launches a step (44 of a projection or attention kernel, 5 of the drafter's partials) the kernel times give roughly 15 to 30 us a step with one
stream, and 60 to 110 us more in steps of 49 to 96 rows, from the grouped projection. The large groups are level: steps' expert kernels (39% of the time with the prompts') and the head's screening pass.

**For the integration agent:** take the package changes of `exp/2026-12-28-mma-throughput` against `df4128d1feb` (six files in
`packages/spark_ds41/spark_ds41/tilelang/`: `throughput.py` is new, `gemm.py`, `indexer.py`, `moe.py`, `sparse_mla.py`, `vocab.py`); the cache keys of the 38 kernels
change by themselves, no cache has to be cleared, and `tools/check_branch.sh` must end with "0 wrong" on the merged package.

## Why

The directive asks the PTX assembler for loop optimizations meant for matrix-multiply instructions (PTX ISA manual, section 12.5: entry-function
scope only, from PTX 9.3, all GPUs). Our toolchain emits PTX 9.5 and no kernel of ours uses it.

A compile check on 2026-12-28 took one source for each matrix-multiply kernel family from a node's TileLang cache (image
`spark-ds41f:exp-candidate-91-r7`, target `sm_121a`). The machine code changes in 39 of 48 families. Two of them gain register spills:
`indexer_score_blockmax_kernel` and `vocab_packed_markov_refine_partials_kernel`. Nothing was timed.

It can make a kernel slower as well as faster, so it is decided for each kernel from its own timing.

## Rule, written before any timing

A **case** is one kernel, one configuration (tile sizes, stages, threads) and one launched shape. Both builds of a case run in one process, on the
same arguments, in alternating order. They come from the same source and compiler; only the directive differs.

- **Cold:** 64 MiB of other memory is written before every timed launch, so weights come from DRAM, as in prefill.
- **Warm:** launches follow each other, so weights are in the L2 cache, where the prefetch puts them in decode.
- A case is timed in at least 10 blocks of 8 pairs. A block's value is the ratio of its two medians. The **spread** is the lowest and highest block.

The directive is turned on for a kernel configuration only if all of this holds:

1. At the shapes we serve, its GPU time is at least 1% shorter, taking each shape by its share of the time, in the state it is served in (decode
   warm, prefill cold).
2. In those cases the whole spread is above zero. A shape that is level does not block it; a shape that is slower does.
3. In the other state its median is not slower.
4. Every byte it writes is the same as without the directive, on the served inputs and on those of the kernel tests, which hold the edge cases.

If the winners add up to something a boot can resolve (at least 0.5% of a decode step or of a prompt), one shape gets two boots with and two
without: decode and prefill apart, and every answer compared.

### Changed after the first results

The rule above asked for 1% over a kernel's shapes. After the first timing the owner decided that every proven gain is kept, however small, to be
stacked with others in one build. So since the second timing a configuration gets the directive if, with all runs of `tools/verdict.py` together:

- at one row count or more it gains more than the noise in every run, and at none does it lose more than the noise;
- the mean over all its timings is above zero with its 95% interval;
- in the other state the mean over the row counts is not below the noise;
- every byte is the same (unchanged).

The noise is what the harness reads when a build is timed against itself: 0.25% at the 90th percentile of 248 cases, 0.83% at most. The tables
mark which winners also meet the first rule. The candidates were picked from the first sweep and confirmed by two more, so their mean over three
sweeps is slightly flattering; the two confirming runs alone give nearly the same numbers.

## Which kernels

Those that take the most GPU time in decode and prefill, on one Spark and on four, from existing traces and from the launch counts of the run.
The first plan left out kernels without a matrix-multiply instruction. The code check showed that the directive changes some of those too, so
every cached kernel is checked, and every one that changes is compared and timed where a launch of it can be had.

## How it is measured

`tools/mma_pairs.py` sits between the process and TileLang. At a kernel's first launch it builds the kernel twice from one source, then runs both
builds on that launch's own arguments: first to compare every byte they write, then to time them in turn. The process goes on with the plain build.
It runs in two places:

- **Kernel tests** (`tools/tests.sh`), which hold the edge cases and the configurations of the other shapes.
- **The one-Spark engine** (`tools/eager.sh`, `eager.json`), on real prompts, weights and row counts. CUDA graphs are off there, so that single
  launches can be seen, and 4,300 expert slots leave room for the copies.

### What was not timed at first

`tools/coverage.py` lists the served kernels whose machine code the directive changes and that no run has timed: 213 of 404 after the second runs.
The first runs took the kernel tests, one-Spark prompts and the projections. The tests use smaller expert sizes than we serve, which are other
kernels. So none of four Sparks' expert kernels at 32 and 96 rows and none of its 16-head attention kernels had been timed, although they
take much of a prompt. `tools/test_expert_shapes.py` and `tools/test_attention_widths.py` now build the plans of the served shapes and launch their
kernels at the row counts they serve. The third runs, on dgx1, timed them.

On one and two Sparks the 96-row expert kernels are not built at the base commit. A plan with a slot table starts its 32-row tiles at 1,024 rows, and
builds the 96-row ones only if they would start later than that, but their start is 512 rows. Long prompts therefore run with 64-row tiles. That
is being fixed on another branch; from about 2,048 rows up the 96-row kernels will then be served, so the test times those. The 64-row ones
of the first runs were level: gate and up +0.3 to -0.9% cold, down -0.1 to 0.0%.

Skipped: kernels that wait for the host or the network (`engram_rows_*`, `*roce*`, `oneshot*`), because a second launch would wait for something that comes once.

### The timer's step

CUDA's event times move in steps of 1.024 us here: 840 cold times of the first runs sit on that period. The first harness took medians of single
launches (cold) or of about 60 us of launches (warm), and a median of stepped values jumps by whole steps. So in the first runs a difference under
about 2% is not resolved for any launch shorter than 60 us, a real gain of 1% can read as level, and one step can read as 5% on a single launch of
20 us. Launches of more than 100 us are not affected in a way that matters.

The harness now times warm launches in trains of 500 us, takes four times as many pairs for short cold launches, and uses the mean without the lowest
and highest eighth instead of the median. `MMA_NULL=1` times a build against itself and shows what the method alone produces. **`runs/shapes.tsv` holds
the first runs: use it for launches above 100 us, and for shorter ones only as a hint until the second table replaces it.** Their raw files are in
`runs/first/`. From the second timing on, each timed case also names its arguments' addresses, the calling layer and the callers.

Three more faults of the harness, found in the second runs and corrected before the third:

- The kernel tests took the package of the working directory, so the drafter's kernels already had the directive in both builds (reported as "same
  machine code", not timed). `tools/tests.sh` now mounts the base commit's package in both places.
- Kernels with atomic counters were launched one by one, because the counters must start over. Most of those launches read the same tick, and
  cutting the lowest and highest eighth threw away the few that did not: a small gain read as exactly zero. They now run in trains with the
  reset inside, whose own time is measured and taken off, and short single launches use a mean that cuts only outliers.
- Tiles with `evict_first=False` serve calls taller than the tile, but were timed at the tile's own row counts.

The second runs are in `runs/second/` (`null` is the control, `sweep`, `fine-1` and `fine-2` the projections). Of these, `vocab` and `attention` are
kept for the record only, because of the first two faults. The projections' verdicts come from:

    cd runs/second && python3 ../../tools/verdict.py null.json.gz sweep.json.gz fine-1.json.gz fine-2.json.gz

### The cache key

Nothing about TileLang's cache key changes. `spark_ds41/tilelang/throughput.py` writes the directive through `import_source` and `call_extern`, so it is
part of the kernel's IR, which the key hashes: a kernel with it gets another key than one without. That holds for any PTX directive that can be written
as a statement in the kernel's body. It would not hold for a change of the compile command or of the source after code generation (what the harness
itself does), because the key does not see those: `tools/mma_pairs.py` therefore needs a cache of its own. `tools/check_branch.py` checks the keys.

## Code check

`tools/code_check.py` compiles every source of a node's TileLang cache both ways (image `spark-ds41f:exp-candidate-91-r7`): 1,798 sources, no error.

| | Sources | Machine code changes |
| --- | --- | --- |
| All cached | 1,798 | 774 |
| Served on one Spark | 617 | 247 |
| Served on four Sparks | 704 | 280 |

### The branch's package

`tools/check_branch.sh` builds every kernel of the changed modules from the branch and compares its machine code with the build that was timed. On dgx1, image r12:
38 winners, all with the timed machine code and a new cache key, no other kernel with the directive (`runs/third/branch-check.json.gz`).

The first form of this check did not say so when a winner lacked the directive, and that had happened: `decode_body` in `sparse_mla.py` builds two entry
functions, and neither had it, so six of the attention kernels were listed but unchanged. The harness had timed them with it in both, and both have
it now. The check reads the winners from `runs/winners.json` and fails on that package (five kernels named, the sixth is the same call under another text).

TileLang gives two scratch buffers of `sparse_mla_kernel` their names in either order from build to build, so the machine code of one configuration can
differ although nothing changed. The check therefore also compares a kernel with its own source without the directive.

### Kernel tests

`tools/branch_tests.sh` on dgx1: every test file that names a changed kernel maker, and those for the kernels' start-up, cache and PDL. They ran on
the package before the decode kernels' fix, and the seven files that use sparse attention again after it. All tests of kernel outputs pass.

These fail, none of them on a kernel's output (logs in `runs/third/test-logs.tar.gz`):

| Test | Branch | Base commit | Why |
| --- | --- | --- | --- |
| `test_kv_cache_ds41_seams.py` | 6 of 92 | the same 6 | wants two small models from the Hub; the test container has no network |
| `test_prepare_memory_awareness.py`, efficiency cores | 1 of 16 | the same | the test expects core 19 for the network proxy in a made-up CPU layout (`cpu_affinity`); not looked into |
| `test_display_carveout.py`, isolation across processes | 1 of 28 | the same | the display memory cannot hold 1,968 MiB on this node |
| `test_deepseek_v41_postload_startup.py`, one case | 1 of 8 | passes | out of memory with up to eight test containers at once; alone, all 8 pass (`tests-3`) |

`bin/spark doctor` on dgx1 with that node's site map: configuration OK (without `--live`).

### All kernels

Among the 774, registers let fewer blocks run on an SM in 62 kernels and more in 63, and 32 spill registers to a stack or spill more (`tools/blocks.py`).

## Projections

83 tiles, each at up to seven row counts: one sweep over all, two more over the candidates. 648 launches compared, none different. All 83 are in
`runs/projections.md`, the gain at each row count in `runs/projections-verdict.txt`. Times are those of the slowest row count of a tile; a gain is the
mean over its row counts and runs, the brackets the lowest and highest block of any of them.

| Kernel | Tile | Config | Warm without, us | with, us | Warm faster, % | Cold without, us | with, us | Cold faster, % | Compared | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `_mxfp8_grouped_cast_decode` 1024, 4096, 2 | 96 rows | 6f33f2ed6c55 | 24.43 | 23.70 | +9.78 [-2.1, +23.6] | 84.66 | 85.68 | -0.22 [-7.0, +2.7] | 17, 0 different | yes |
| `_mxfp8_grouped_cast_decode` 1024, 4096, 2 | 64 rows | a090203d7bc6 | 16.98 | 16.32 | +7.71 [-5.3, +18.7] | 81.70 | 81.53 | +0.16 [-2.5, +2.1] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 448, 5120 | 64 rows | a4d5ab917127 | 11.31 | 10.69 | +5.30 [-12.0, +22.6] | 30.89 | 30.83 | +0.18 [-2.2, +10.2] | 17, 0 different | yes |
| `mxfp8_gemm_prefill_wide` 32768, 1280 | 128 rows | b0a5fbb99c8e | 2731.92 | 2628.30 | +3.36 [-4.4, +12.9] | 2751.35 | 2645.72 | +3.08 [-4.6, +8.2] | 14, 0 different | yes |
| `_mxfp8_gemm_decode` 448, 5120 | 48 rows | ad7e19418d08 | 11.63 | 11.29 | +2.70 [-11.1, +20.5] | 29.60 | 29.55 | +0.07 [-7.9, +10.7] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 448, 5120 | 32 rows | de388f54e4f5 | 8.12 | 8.00 | +1.23 [-17.3, +26.9] | 28.42 | 28.41 | +0.18 [-7.4, +9.5] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 8192, 1280 | 64 rows | 3a1efa357f33 | 48.50 | 47.80 | +1.18 [-9.9, +16.8] | 81.63 | 81.38 | +0.18 [-3.7, +9.9] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 1152, 5120 | 48 rows | b30ff12ce6fa | 26.13 | 26.04 | +0.81 [-5.4, +9.8] | 52.57 | 52.56 | +0.23 [-1.2, +1.6] | 17, 0 different | yes |
| `_mxfp8_grouped_cast_decode` 1024, 4096, 8 | 96 rows | c7e54253a92b | 167.09 | 166.25 | +0.70 [-6.6, +7.8] | 232.37 | 231.67 | +0.27 [-9.9, +6.2] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 5120, 2048 | 128 rows | e6fbcc97f11e | 51.59 | 51.36 | +0.69 [-11.0, +14.8] | 83.53 | 83.43 | +0.01 [-1.3, +1.4] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 448, 5120 | 16 rows | 592c3da88404 | 7.19 | 7.17 | +0.57 [-14.4, +27.1] | 27.87 | 27.85 | +0.08 [-1.7, +11.7] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 1792, 5120 | 16 rows | 0b567ada11b4 | 41.27 | 41.22 | +0.46 [-4.0, +6.3] | 70.70 | 70.71 | +0.01 [-3.9, +8.6] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 5120, 2048 | 96 rows | 6faeb0425ce3 | 48.48 | 48.30 | +0.43 [-6.5, +7.2] | 82.22 | 82.29 | +0.04 [-1.8, +1.4] | 17, 0 different | yes |
| `_mxfp8_gemm_partials` 1536, 5120, 5 | 16 rows | bb6322187ce8 | 19.35 | 19.32 | +0.39 [-7.9, +13.8] | 76.31 | 75.93 | -0.01 [-1.8, +2.5] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 1792, 5120 | 48 rows | 24968a332472 | 43.56 | 43.20 | +0.38 [-5.6, +8.8] | 72.50 | 72.50 | -0.05 [-0.8, +1.4] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 1792, 5120 | 64 rows | 2f4281b8664d | 44.01 | 43.93 | +0.37 [-14.2, +16.5] | 73.16 | 73.32 | -0.02 [-3.5, +3.4] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 1792, 5120 | 32 rows | e60f0665f1c7 | 43.88 | 44.98 | +0.27 [-13.0, +7.3] | 71.62 | 71.68 | -0.02 [-1.4, +2.1] | 17, 0 different | yes |
| `_mxfp8_gemm_decode` 5120, 2304 | 48 rows | 9079177c71be | 56.85 | 55.96 | +0.20 [-6.2, +12.3] | 85.34 | 85.34 | +0.06 [-2.9, +7.7] | 17, 0 different | yes |
| `_mxfp8_grouped_cast_decode` 1024, 4096, 2 | 128 rows | 24f5a1964f27 | 33.49 | 32.78 | +1.48 [-9.5, +13.2] | 88.39 | 88.11 | +0.07 [-6.5, +5.8] | 17, 0 different | mixed |
| `_mxfp8_gemm_decode` 1152, 5120 | 64 rows, keeps weights | dd7e7a3548f8 | 19.32 | 19.42 | +1.46 [-5.3, +9.6] | 59.53 | 59.43 | +0.15 [-1.8, +1.6] | 17, 0 different | mixed |
| `_mxfp8_grouped_cast` 1024, 4096, 8 | 64 rows | 08d96d2b75f3 | 2292.81 | 2225.82 | +1.43 [-8.6, +12.9] | 2318.83 | 2253.11 | +1.18 [-5.1, +11.0] | 14, 0 different | mixed |
| `_mxfp8_gemm_partials` 384, 5120, 5 | 48 rows | ead258702b14 | 7.20 | 7.25 | +0.91 [-13.6, +24.8] | 30.59 | 30.74 | -0.50 [-3.4, +1.6] | 17, 0 different | mixed |
| `_mxfp8_gemm_partials` 1536, 5120, 5 | 64 rows | 580bff48fe44 | 18.14 | 18.39 | +0.74 [-9.5, +8.1] | 90.55 | 90.37 | +0.01 [-1.8, +4.4] | 17, 0 different | mixed |

- **On:** the first 18 but `9079177c71be`, whose gain of 0.2% is no more than the noise. 16 of the 17 are decode tiles, which gain warm
  and are level cold. The wide prefill tile gains cold, from 512 rows up (+3.6 to +5.6%).
- **Largest:** four Sparks' grouped projection at 65 to 96 rows (+3 to +17%) and 49 to 64 rows (+2 to +12%), and the 448 x 5120 tiles (+0.6 to +5.3%).
- **Where:** 16 of the 17 are served on four Sparks. One Spark serves six of them, and none of those gains more than 0.7%.
- **Mixed, off:** they gain at some row counts and lose at others. `dd7e7a3548f8` also serves 65 to 128 rows, which these runs did not time.
- **None meets the rule written first.** Seven of the 17 gain at least 1% in the state they are served in, but no tile has every block above
  zero: single blocks of kernels this short scatter by 10% and more. The evidence is the mean over blocks and runs, against the harness's own noise.

## Expert kernels: only the strips of long prompts

Timed on dgx1 (64 KiB pages, driver 580.196.07, image r12) with 384 experts at the sizes of one and four Sparks, from one row to 16,384, both builds on that
node (`runs/third/experts-*.json.gz`, table by `tools/experts_table.py`). Steps are read warm, prompts cold.

| Kernel | Four Sparks, % (launches) | One Spark, % (launches) |
| --- | --- | --- |
| Down and combine, 1-bit scales, block of 16, steps | -0.8 to +0.2, mean -0.04 (18) | -0.2 to -0.1, mean -0.14 (9) |
| Gate and up, 1-bit scales, block of 16, steps | -0.3 to +0.1, mean -0.05 (18) | -0.2 to +0.1, mean -0.04 (9) |
| Down and combine, 1-bit scales, block of 16, prompts | +0.1 to +0.2, mean +0.09 (6) | -0.3 to -0.2, mean -0.24 (3) |
| Down by ticket, prompts | -0.7 to +0.0, mean -0.19 (12) | -0.7 to +0.1, mean -0.20 (3) |
| Down, block of 32, prompts | not timed | -0.0 to -0.0, mean -0.02 (1) |
| Down, block of 64, strips, prompts | not timed | -0.0 to +0.0, mean +0.01 (4) |
| Down, block of 96, bands, prompts | -0.1 to +0.3, mean +0.09 (12) | not timed |
| Down, block of 96, strips, prompts | -0.2 to +0.5, mean +0.06 (40) | -0.2 to +1.2, mean +0.20 (12) |
| Gate and up, 1-bit scales, block of 16, prompts | -0.1 to +0.0, mean -0.02 (6) | -0.0 to -0.0, mean -0.02 (3) |
| Gate and up, block of 32, prompts | -0.4 to -0.3, mean -0.33 (4) | -0.4 to -0.4, mean -0.37 (1) |
| Gate and up, block of 64, prompts | not timed | -0.4 to -0.4, mean -0.37 (1) |
| Gate and up, block of 96, prompts | -0.0 to +0.6, mean +0.07 (12) | -0.1 to +0.1, mean +0.02 (6) |

They are the largest group of kernels, 39% of the GPU time in the one-Spark trace. At this precision only one of them moves: the down projection of long
prompts in strips of 96-row tiles. The first two runs left it open (+0.1 to +0.5% at 16,384 rows on four Sparks), so it was timed again with 48
pairs a block instead of 8, and beside it the same build against itself (`runs/third/long-*.json.gz`, `longnull-1`), prompts' state (cold):

| Sparks | Run | Rows | Launches | Without, us | Faster, %: mean (lowest to highest launch) | Lowest block, % |
| --- | --- | --- | --- | --- | --- | --- |
| four | long-1 | 8,192 | 4 | 1,410 | +0.12 (+0.12 to +0.13) | +0.05 |
| four | long-1 | 16,384 | 4 | 2,245 | +0.30 (+0.28 to +0.33) | +0.14 |
| four | long-1 | 32,768 | 4 | 4,035 | +0.38 (+0.35 to +0.40) | +0.19 |
| four | long-2 | 8,192 | 4 | 1,402 | +0.17 (+0.14 to +0.21) | -0.04 |
| four | long-2 | 16,384 | 4 | 2,234 | +0.33 (+0.30 to +0.36) | +0.13 |
| four | long-2 | 32,768 | 4 | 3,979 | +0.69 (+0.68 to +0.71) | +0.12 |
| four | longnull-1, against itself | 8,192 | 4 | 1,410 | +0.00 (-0.03 to +0.03) | -0.22 |
| four | longnull-1, against itself | 16,384 | 4 | 2,229 | -0.00 (-0.02 to +0.01) | -0.22 |
| four | longnull-1, against itself | 32,768 | 4 | 3,971 | -0.01 (-0.05 to +0.04) | -1.14 |
| three | long-1 | 8,192 | 4 | 1,643 | +0.06 (+0.05 to +0.07) | -0.09 |
| three | long-1 | 16,384 | 4 | 2,621 | +0.06 (+0.03 to +0.08) | -0.03 |
| three | long-1 | 32,768 | 4 | 4,699 | +0.11 (+0.06 to +0.22) | -0.90 |
| three | long-2 | 8,192 | 4 | 1,623 | +0.01 (-0.00 to +0.03) | -0.26 |
| three | long-2 | 16,384 | 4 | 2,608 | +0.02 (+0.01 to +0.04) | -0.07 |
| three | long-2 | 32,768 | 4 | 4,608 | +0.14 (+0.10 to +0.17) | -0.13 |
| one | long-1 | 8,192 | 2 | 6,863 | -0.01 (-0.04 to +0.01) | -0.66 |
| one | long-1 | 16,384 | 2 | 10,644 | -0.01 (-0.02 to -0.01) | -0.48 |
| one | long-1 | 32,768 | 2 | 19,569 | +0.03 (+0.01 to +0.06) | -0.28 |

With that many pairs a build against itself reads within 0.05% on these launches, so gains of 0.1% count. The rule's noise of 0.25% is that of short
kernels. The gate and up projection of long prompts is level in the same runs (-0.12 to +0.06%), and its +0.25 and +0.55% at 16,384 rows in the first
two runs were noise. The strips have the directive on four and three Sparks (`THROUGHPUT_STRIPS`). Three Sparks gain least: level up to 16,384 rows, +0.11 and +0.14% at 32,768, where
all eight launches are above the control's highest. One Spark's strips are level, and on two Sparks the directive does not change the machine code.

The outputs are identical but for one scratch buffer of the ticket kernel (`BandFP32`): two halves of a band share it, so
what is left in it depends on which ends last. The build without the directive differs from itself there too.

## Files from the node

`runs/first/` and `runs/second/` hold every timed and compared launch. `runs/second/branch-check*.json.gz` is the compile check of `49228d18a18` and of the
base commit, `runs/served-tp*.json.gz` the served kernels with their configurations, `runs/trace-one-spark-*.txt` the GPU time by kernel of two one-Spark
traces, `runs/node-logs.tar.gz` all logs. The traces themselves (28 MB) and the disassembled indexer kernels are kept outside the repository.

`runs/third/` holds the runs on dgx1, in the order of their numbers. The kernel lists that `MMA_SERVED` names are in `runs/lists/`. `tools/prepare_node.sh BASE` sets a node up; the jobs were

    tools/rest.sh OUT experts-4-6-counts0 experts-1-6-counts0 attention head vocab indexer
    tools/rest.sh OUT attention-2 attention-3 again-4-6-counts0
    MMA_COMPARE=0 MMA_SERVED=strips.txt tools/rest.sh OUT again-1-6-counts0       # the 96-row kernels and the 64-row strips alone
    MMA_COMPARE=0 MMA_SERVED=small.txt tools/rest.sh OUT vocab-2 vocab-3 head-2 head-3
    RUN=1 tools/rest.sh OUT long-4-6-counts0 longnull-4-6-counts0; RUN=2 tools/rest.sh OUT long-4-6-counts0; RUN=1 tools/rest.sh OUT long-1-6-counts0
    MMA_COMPARE=0 MMA_SERVED=thresholds.txt tools/rest.sh OUT vocab-4 vocab-5
    RUN=1 tools/rest.sh OUT long-3-6-counts0 long-2-6-counts0; RUN=2 tools/rest.sh OUT long-3-6-counts0 long-2-6-counts0
    MMA_COMPARE=0 MMA_SERVED=thresholds.txt tools/rest.sh OUT head-4 head-5
    tools/check_branch.sh OUT/branch-2; tools/branch_tests.sh OUT/tests

A second run of one Spark's strips was started and stopped after two seconds, because the first was level. The comparison in `long-*` is one launch a size.

**Not timed:** 195 of the 404 served kernels whose machine code the directive changes (`tools/coverage.py`). They post to the network or wait for
it, sample, serve LoRA or pictures, or belong to the vocabulary's packed and coupled variants; 12 of them were compared but not timed. Also the expert kernels
of two and three Sparks but for long prompts' strips, and the experts of the drafter (3 a token). All of these stay as they were.

## Boots

Not run yet. `tools/boots.sh OUT off all all off` starts one Spark four times, two boots without the directive and two with it on **every** kernel, so also on
those that read level alone: only the engine shows whether kernels that overlap, or wait for each other's memory, gain together. Decode and prefill are read
apart and every answer is compared (`tools/compare_boots.py`). The profiles take the image and expert slots of `tp1.json` and keep the KV file at 16 GB in all boots,
because not every node has room for 128 GB.

## Sparse attention

Every served kernel at the row counts it serves, three runs on dgx1 (`runs/third/attention-*.json.gz`; the table is
`tools/verdict_cases.py --table sparse_mla` over them). Up to 64 rows the verdict is read warm, from 128 rows cold.

| Kernel | Config | Rows | Without, us | Faster, % (lowest to highest row count) | Mean, % | Other state, % | Runs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 heads, window 192, index 0, page 256, `decode` 32 x 256 | 658c2a4c6c62 | 1 to 16 | 12 to 15 | +3.0 +5.1 +1.9 +1.3 | +2.80 | +0.58 | 3 | yes |
| 64 heads, window 128, index 512, page 128, `extend` 32 x 256, RoPE inside | 7e664b0b625f | 1536 to 4192 | 2490 to 6650 | +2.2 +2.2 +1.9 | +2.07 | +2.21 | 3 | yes |
| 64 heads, window 128, index 512, page 256, `extend` 32 x 256 | 59dc04af150a | 1 to 128 | 23 to 195 | +1.9 +2.0 +2.0 +2.1 +1.7 +1.9 +1.6 | +1.88 | +2.04 | 2 | yes |
| 64 heads, window 128, index 512, page 128, `extend` 32 x 256 | 0f9a18dfa580 | 1 to 4192 | 29 to 6624 | +1.7 +1.6 +1.9 +2.1 +2.0 +1.6 +1.7 +1.9 +2.0 +1.7 | +1.84 | +1.93 | 3 | yes |
| 64 heads, window 128, index 0, page 256, `decode` 16 x 128, compact | 868fa5110736 | 1 to 16 | 10 to 21 | +2.7 +0.1 +1.7 +1.8 | +1.59 | +0.09 | 3 | yes |
| 16 heads, window 128, index 0, page 256, `extend` 16 x 128 | 56b9580f2508 | 1 to 128 | 9 to 58 | +1.9 +1.6 +1.6 +1.6 +2.2 +0.8 +0.6 | +1.47 | +0.79 | 3 | yes |
| 64 heads, window 128, index 0, page 256, `decode` 32 x 256 | d25d8e15c155 | 1 to 16 | 12 to 16 | +1.6 +1.4 +1.4 +1.3 | +1.43 | +0.94 | 3 | yes |
| 16 heads, window 128, index 0, page 256, `decode` 16 x 128, compact | e4e5afefa941 | 1 to 16 | 9 to 10 | +2.1 +1.5 +0.8 +1.0 | +1.32 | +2.98 | 3 | yes |
| 64 heads, window 192, index 0, page 256, `extend` 32 x 256 | 8b33279e12a6 | 1 to 128 | 16 to 145 | +0.9 +0.8 +0.8 +0.9 +1.2 +1.0 +3.2 | +1.26 | +0.82 | 3 | yes |
| 64 heads, window 192, index 0, page 256, `decode` 16 x 128, compact | 55e436f01885 | 1 to 16 | 10 to 21 | +0.9 +0.8 +1.4 +1.4 | +1.12 | +0.21 | 3 | yes |
| 16 heads, window 192, index 0, page 256, `decode` 16 x 128, compact | e67c06729576 | 1 to 16 | 10 to 11 | +1.1 +1.2 +1.0 +0.8 | +1.01 | +0.63 | 3 | yes |
| 64 heads, window 128, index 512, page 128, `decode` 16 x 128, compact | 0c5d81368c85 | 1 to 16 | 14 to 48 | +0.5 +0.4 +0.3 -0.2 | +0.24 | -0.15 | 3 | yes |
| 64 heads, window 128, index 512, page 256, `decode` 16 x 128, compact | eef15ba49ebf | 1 to 16 | 14 to 53 | +0.5 -0.7 +0.5 -0.4 | -0.02 | -0.03 | 2 | mixed |
| 64 heads, window 128, index 0, page 128, `extend` 32 x 256 | 7d82559e4792 | 1 to 4192 | 12 to 2587 | -0.0 +0.5 -0.2 -0.4 -0.4 +0.4 -1.6 -0.8 -0.8 -0.9 | -0.41 | -1.18 | 3 | mixed |
| 16 heads, window 128, index 512, page 128, `decode` 16 x 128, compact | 9afbad592c9f | 1 to 16 | 11 to 15 | -0.2 +0.2 -0.0 +0.1 | +0.00 | +0.19 | 2 | no |
| 16 heads, window 192, index 0, page 256, `extend` 16 x 128 | 0bb8fc108700 | 1 to 128 | 13 to 69 | -0.6 -0.2 -0.1 -0.1 -0.3 -0.6 -0.2 | -0.30 | -0.19 | 3 | no |
| 16 heads, window 128, index 512, page 256, `decode` 16 x 128, compact | c8acd8489960 | 1 to 16 | 11 to 15 | -0.0 -2.5 +0.1 +0.1 | -0.58 | +0.01 | 2 | no |
| 64 heads, window 192, index 0, page 256, `extend` 16 x 128, compact | faaa3ec8b9f2 | 32 to 128 | 39 to 179 | -1.2 -1.1 +0.3 | -0.65 | +0.09 | 3 | no |
| 64 heads, window 128, index 512, page 256, `extend` 16 x 128, compact | 757bc329aa43 | 32 to 128 | 68 to 272 | -0.7 -0.8 -0.6 | -0.69 | -0.49 | 2 | no |
| 64 heads, window 128, index 512, page 128, `extend` 16 x 128, compact | 7bb58c7b0cf7 | 32 to 128 | 69 to 276 | -0.8 -0.9 -0.5 | -0.72 | -0.17 | 3 | no |
| 64 heads, window 128, index 0, page 128, `extend` 32 x 256, RoPE inside | 88e4d7b0d32c | 1536 to 4192 | 988 to 2605 | -1.3 -0.8 -0.9 | -0.98 | -1.40 | 3 | no |
| 16 heads, window 128, index 512, page 128, `extend` 16 x 128 | 1067bbded23c | 1 to 128 | 25 to 110 | -1.4 -1.6 -1.5 -1.8 -1.4 -1.6 -1.5 | -1.54 | -2.04 | 2 | no |
| 16 heads, window 128, index 512, page 256, `extend` 16 x 128 | b9961e04839c | 1 to 128 | 19 to 118 | -2.1 -1.6 -1.4 -1.4 -1.5 -1.4 -1.5 | -1.56 | -0.04 | 2 | no |
| 64 heads, window 128, index 512, page 256, `decode` 32 x 256 | faa8416466dc | 1 to 16 | 13 to 53 | -3.1 -3.6 -1.6 -1.0 | -2.32 | -1.55 | 2 | no |
| 64 heads, window 128, index 512, page 128, `decode` 32 x 256 | 3be599ee092a | 1 to 16 | 13 to 50 | -3.6 -2.8 -2.4 -1.8 | -2.65 | -0.34 | 3 | no |

- **On:** the first eleven. The kernels with the four-word Q/K path (index 512, `extend`, 32 x 256), +1.8 to +2.1% in both states; and most of those without an index
  part, +1.0 to +2.8%. The first group had the directive since the first runs; the eight others are listed in `THROUGHPUT_SPARSE_MLA`.
- **Lose:** kernels with an index part and without the four-word path: level to -2.7%. They stay without it.
- `0c5d81368c85` passes the rule by its letter, but +0.24% is no more than the harness's noise, so it stays off, like the projection `9079177c71be`.
- The outputs were identical in every launch compared.
- Sparse attention is 3.4% of the GPU time of the one-Spark trace, so even +2% on all of it would be under 0.1% of a step.

The first of the three runs lacks the 16-head kernels with an index part: the harness stopped on times that fell in two groups.

During the third run, at 20:37:37 UTC, an empty container started on the node by mistake (no GPU, gone within the second). The raw files do not say which block
that was, so the verdicts were also taken without the whole third run: the same eleven kernels are on.

## Output head, vocabulary, drafter, indexer

Launches of the kernel tests' plans (`tools/test_vocab_widths.py`, `tools/test_head_widths.py`) on dgx1; the table is the drafter's Markov partials:

| Kernel | Config | Rows | Without, us | Faster, % (lowest to highest row count) | Mean, % | Other state, % | Runs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `drafter_mxfp8_markov_partials_kernel(32320, 256, block_M=32, block_N=64, block_K=128, thre...` | 507be063b64f | 24 to 32 | 24 to 25 | +15.7 +17.6 | +16.69 | +0.01 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(32320, 256, block_M=16, block_N=64, block_K=128, thre...` | 715d708774e5 | 1 to 8 | 10 to 11 | +18.4 +17.5 +14.2 | +16.66 | +1.20 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(64640, 256, block_M=16, block_N=64, block_K=128, thre...` | 5109a5d053e0 | 1 to 8 | 24 to 28 | +7.8 +7.3 +7.2 | +7.42 | +0.61 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(43136, 256, block_M=16, block_N=64, block_K=128, thre...` | 2914cbb4232c | 1 to 8 | 12 to 14 | +8.2 +4.9 +3.7 | +5.57 | +0.49 | 3 | yes |
| `drafter_mxfp8_markov_partials_kernel(129280, 256, block_M=32, block_N=64, block_K=128, thr...` | 24e072021384 | 24 to 32 | 216 to 239 | +6.3 +4.7 | +5.46 | +0.97 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(43136, 256, block_M=32, block_N=64, block_K=128, thre...` | 57b14817138a | 24 to 32 | 26 to 28 | +4.0 +4.3 | +4.14 | +0.10 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(129280, 256, block_M=16, block_N=64, block_K=128, thr...` | 0d40ed7bf292 | 1 to 8 | 136 to 153 | +0.6 +0.5 +0.8 | +0.63 | +0.37 | 1 | yes |
| `drafter_mxfp8_markov_partials_kernel(64640, 256, block_M=32, block_N=64, block_K=128, thre...` | a406f49acde0 | 24 to 32 | 62 to 70 | +8.7 +6.2 | +7.44 | -4.63 | 3 | no |

- **Drafter's Markov partials:** seven of the eight are on. Each gained in every run, on a Spaceport node (`runs/first/`, one run or more) and on dgx1
  (one to three). The eighth, `a406f49acde0` (two Sparks, 24 to 32 rows), reads +0.3 to +12% warm and -3 to -9% cold in every run on both nodes. It had the directive after the first runs, against the rule; it is off now. In a step its
  16 MB of weights can be in the cache or not.
- **Output head's screening pass**, 3.3% of the one-Spark trace: level, 0.0 to +0.3%. Its refinement and finish passes lose 0.1 to 22% on launches of 5 to 7 us.
- **Row thresholds** (0.1% of the one-Spark trace; 5 to 13 us a launch), runs `vocab-2` to `vocab-5` and `head-4`, `head-5`:

| Kernel | Config | Rows | Without, us | Faster, % (lowest to highest row count) | Mean, % | Other state, % | Runs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `row_thresholds_kernel(129280, 5120, 112, block_N=32, out_=('bfloat16'))` | 6e9cbf77ec1f | 1 to 6 | 11 to 13 | +3.6 +2.7 | +3.15 | +0.25 | 2 | yes |
| `row_thresholds_kernel(64640, 5120, 112, block_N=32, out_=('float32'))` | 2b62d2d0b42e | 1 to 6 | 7 to 7 | +2.3 +2.7 | +2.54 | +2.19 | 4 | yes |
| `row_thresholds_kernel(64640, 5120, 112, block_N=32, out_=('bfloat16'))` | 02bc88b3ed13 | 1 to 6 | 7 to 7 | +2.0 +2.7 | +2.32 | +2.25 | 4 | yes |
| `row_thresholds_kernel(43136, 5120, 112, block_N=32, out_=('bfloat16'))` | 5a3e822dba41 | 1 to 6 | 6 to 7 | +0.3 +1.5 | +0.91 | +0.72 | 4 | yes |
| `row_thresholds_kernel(129280, 5120, 112, block_N=32, out_=('float32'))` | 9051c3b4ce64 | 1 to 64 | 11 to 34 | +3.7 +2.6 +3.2 +1.8 +1.6 -0.3 | +2.24 | +0.23 | 3 | mixed |
| `row_thresholds_kernel(43136, 5120, 112, block_N=32, out_=('float32'))` | cbea0a1619f8 | 1 to 6 | 5 to 7 | -0.0 +1.3 | +0.65 | +1.28 | 4 | no |
| `row_thresholds_kernel(32320, 5120, 112, block_N=32, out_=('bfloat16'))` | bb1cd80bbdc7 | 1 to 6 | 6 to 6 | +0.7 +0.5 | +0.58 | +0.52 | 4 | no |
| `row_thresholds_kernel(32320, 5120, 112, block_N=32, out_=('float32'))` | dcd65d769dbc | 1 to 64 | 6 to 10 | +0.4 +0.4 +0.4 -1.7 -0.2 -2.2 | -0.26 | -0.75 | 4 | no |

  **Off, all of them.** The two that are served were also timed at 8 to 64 rows (`head-4`, `head-5`). One Spark's gains 2 to 4% up to 16 rows and
  loses 0.5% cold at 32 and 64; four Sparks' loses 1 to 4% cold at 8 and 16. Two Sparks' passes the rule, but only at 1 to 6 rows, where one Spark's
  passes too, and its taller launches were not timed. The kernel is 0.1% of the GPU time, so all of it together is a few thousandths of a percent.
- **Indexer:** decode's scores and top-k are level or slower, as on Spaceport (next section). Prefill's candidate scores gained 5.5 and 7.4% in the
  one-Spark engine; no kernel test launches that size, so dgx1 did not time them.

Another fault of the harness showed here. Before each launch of a train it put back every array the kernel may write, and for the row thresholds
it counted the packed vocabulary, 1 GB, among them: 8,700 us of copying around a kernel of 10 us. Those warm times (`vocab-1`, `head-1`) are void. It
now puts back only what a launch changes. No other verdict depends on such times: the next largest share, 18 times the kernel, is on a kernel that is level.


## Why the indexer's scores get slower

`indexer_score_kernel` in decode, with groups of 4 rows, loses 14 to 24% warm: 1.5 to 2.5 us of 8 to 11. It has two causes.

**It no longer runs in one wave.** `_decode_score_max_ctas` caps the kernel's grid at 144 blocks: three on each of the 48 SMs, so all run at once.
An SM has 65,536 registers, given out eight a thread, and three blocks of 128 threads fit up to 168 registers a thread. The kernel uses 164. With the
directive it uses 177 or 178, so two blocks fit, and a third of the grid waits for a second wave. Launches with short live extents, which end most
blocks early, are level. To measure this alone, the build with the directive also got launch bounds that ask for three blocks an SM:

| Build of `044b8f8fcfa3`, 4 rows (kernel test) | Registers | Blocks an SM | Warm, us | Against no directive |
| --- | --- | --- | --- | --- |
| No directive | 164 | 3 | 10.88 | |
| Directive | 178 | 2 | 12.95 | -16.0, -16.4, -16.5% |
| Directive, three blocks asked for | 168 | 3 | 11.55 | -5.5, -5.8% (a noisy first run: -3.5%, blocks from -33 to +26%) |

So the lost block is about two thirds of the loss.

**The code itself is about 5% slower.** That is what remains with three blocks. The configurations with groups of 3 rows show the same without any
help: they go from 146 or 148 registers to 157, keep three blocks, and lose 4.7 to 6.2%. The static schedule does not explain it: with the directive
there are 1,728 instructions instead of 1,736 and 4,460 scheduled stall cycles instead of 4,649 (`tools/stalls.py`). It is waiting inside the kernel
that a static count does not show. I did not trace it further.

Cold, waiting for memory hides most of it: level to +2.4%, but -11 and -15% on two launches of `3ac32eb9aa6f`. Prefill's candidate scores are the opposite
case: 32 threads a block and 122 to 128 registers, so the number of blocks stays the same, and they gain.

`--maxrregcount=168` did not test this: the launch bounds in the source win over the flag, and the registers stayed at 178 (`runs/indexer-capped`).
