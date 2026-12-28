# Matrix-multiply kernels compiled for throughput

- **Date:** 2026-12-28
- **Status:** in progress. Outputs compared. Projections timed again with the corrected harness; drafter, row thresholds, indexer and the one-Spark engine
  still to be timed again. The directive is in the code for sparse attention, prefill's candidate scores, the drafter's Markov partials (compiled
  and checked) and 17 projection tiles (not compiled yet). Kernel tests and boots are still to come.
- **Base commit:** `3110838d417` (`exp/2026-12-27-candidate-91`, r10).
- **One variable:** the PTX directive `.pragma "mma_throughput";` in the entry function of a TileLang kernel, chosen kernel by kernel.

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
kernels at the row counts they serve. Until that is measured, the lists of winners below cover only the kernels that were timed.

On one and two Sparks the 96-row expert kernels are not built at the base commit. A plan with a slot table starts its 32-row tiles at 1,024 rows, and
builds the 96-row ones only if they would start later than that, but their start is 512 rows. Long prompts therefore run with 64-row tiles. That
is being fixed on another branch; from about 2,048 rows up the 96-row kernels will then be served, so the test times those. The 64-row ones
of the first runs were level: gate and up +0.3 to -0.9% cold, down -0.1 to 0.0%. No expert kernel has the directive so far.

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

Among the 774, registers let fewer blocks run on an SM in 62 kernels and more in 63, and 32 spill registers to a stack or spill more (`tools/blocks.py`).

@@RESULTS@@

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
