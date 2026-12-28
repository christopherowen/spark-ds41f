# Matrix-multiply kernels compiled for throughput

- **Date:** 2026-12-28
- **Status:** rule written, nothing timed yet.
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

Skipped: kernels that wait for the host or the network (`engram_rows_*`, `*roce*`, `oneshot*`), because a second launch would wait for something that comes once.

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

`indexer_score_kernel` in decode (128 threads, tile of 4 rows) loses 13 to 24% warm, 2 to 2.5 us of 6.5 to 11.

| Build of `044b8f8fcfa3` (launch of the kernel tests) | Registers | Blocks an SM | Warm, us | Against no directive |
| --- | --- | --- | --- | --- |
| No directive | 164 | 3 | 10.88 | |
| Directive | 178 | 2 | 12.95 | -16.0% [-16.2, -15.6] |
| Directive, launch bounds that ask for three blocks | 168 | 3 | 11.55 | -5.7% [-6.5, -2.1] |

An SM has 65,536 registers, given out eight a thread. At 128 threads three blocks fit up to 168 registers a thread. The directive asks for 178, so
only two fit, and a third of the blocks wait for a second wave. That is two thirds of the loss. Asking the assembler for three blocks brings the third
one back and leaves 5.7%, which is the code itself: the tile of 3 rows stays at three blocks with the directive (146 to 157 registers) and also loses
5 to 6%. Its instruction count and its scheduled stall cycles are no worse (`tools/stalls.py`: 1,736 against 1,728 instructions, 4,649 against 4,460
cycles), so the rest is waiting inside the kernel that a static count does not show. I did not trace it further.

The kernel runs one row tile after another with synchronisation in between, and does little arithmetic for each load. It needs many blocks at once more
than it needs a better order inside one. Cold, when it waits for memory, the loss mostly disappears.

`--maxrregcount=168` did not test this: the launch bounds in the source win over the flag, and the registers stayed at 178 (`runs/indexer-capped`).
