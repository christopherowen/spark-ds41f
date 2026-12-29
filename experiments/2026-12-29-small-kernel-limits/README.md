# Fewer blocks an SM for three small kernels, timed in long trains

**Status: timed once on 29 December 2026. All three settings gain at some row counts, with the same bytes; none is built yet. The one worth building is `mhc_finalize_prefill` with 6 blocks for 128 to 207 rows: at most 1.8 us a launch,
about 0.15 ms of the first token of a prompt of that size. The other two are 1 to 3 us a step.** Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`). No source is changed.

## One variable

The number of blocks that a kernel's registers must leave room for on an SM (`__launch_bounds__`), for three kernels, one at a time.

## Question and rule, before the first run

On 28 December (`2026-12-28-compiler-pragmas`) each of them gained at some row counts and lost at others, on launches of 3 to 40 us timed 1 to 16 at a time. The GPU's timer moves in steps of 1.024 us, so a step was 3 to 4% of such a sample.

| Kernel | Setting | Gained | Lost |
|---|---|---|---|
| `mhc_post_collapse_norm` | 4 blocks | 64 rows warm, +5.5 to +10.8%, level cold | 1 to 9 rows, up to -18% cold and -8% warm |
| `mhc_finalize_prefill` | 6 blocks | 128 to 207 rows, +1.3 to +4.9% cold, +2.9 to +8.7% warm | 300 and 342 rows warm, -8 and -12% |
| `engram_post_gate_blocked` | 3 blocks | 97 rows warm on two to four Sparks, +5.6 to +14.3% | 6 rows on four Sparks, -3.9% cold and -5.4% warm |

1. Which of these stay in trains of 500 us, and outside what the plain build shows against itself?
2. The rule: a setting is used from and up to the row counts where it wins or is level both cold and warm. The kernel is built twice and the code picks by rows, which it knows when it launches. If the gain exists only warm, it counts only for a
   launch whose inputs the kernel before it has just written.
3. The reason has to be named: registers, instructions, or blocks that run at once at that row count.

## Result

dgx2, 29 December, about 05:20 UTC, image `candidate-91-r15-locked`, trains of 500 us, one run: 73 cases of the kernel tests, 301 tests passed, no case with other bytes. All lines: `runs/table.txt` (made by `table.py` from `runs/pairs.json`).
Per cent against the plain build, positive is faster; the plain build against itself is mostly within 0.4%, with single blocks up to 24% off in the warm trains.

| Kernel, setting | Rows | Cold | Warm | By the rule |
|---|---:|---|---|---|
| `mhc_finalize_prefill`, 6 blocks | 128 to 130 | +1.3 to +1.9 of 20 us | **+8.7 to +11.0** of 5.2 us | yes |
| | 200, 207 | **+5.8, +5.1** of 33 us | +1.1, +0.6 of 8 us | yes |
| | 300, 342 | -3.7 to -1.5 | **-16.2 to -11.2** | no |
| | 512 | +0.7, +0.8 | -5.7, +0.8 | no |
| the same, 8 blocks | 128 to 130 | -1.1 to +0.7 | 0.0 to +2.0 | no |
| | 200, 207 | +3.9, +4.0 | -4.2, -12.9 | no |
| the same, no bound | 128 to 130 | +2.7 to +3.5 | +5.2 to +7.1 | yes, but 6 blocks reach further |
| | 200, 207 | +5.8, +5.9 | -6.7, -7.0 | no |
| | 300 to 512 | -2.2 to +1.8 | -10.1 to +0.7 | no |
| `mhc_post_collapse_norm`, 4 blocks | 1 to 9 | -18.7 to -1.5 (one weight column +4 to +9) | -13.6 to 0 (the same column +3 to +5) | no |
| | 64 | -0.8 to +0.9 of 22 to 45 us | **+13 to +25** of 4.6 to 8.2 us | yes, where the inputs are in the cache |
| | 96, one Spark's output only | +0.3 to +1.5 | -0.9 to +19 | the same |
| | 300 | -0.8 to +0.4 | -1.0 to +9.7 | no |
| | 2,048 | -1.6 to -1.0 | -1.5 to -0.9 | no |
| `engram_post_gate_blocked`, 3 blocks | 6 | -3.4 to +0.8 | -4.9 to +0.1 | no |
| | 97, two to four Sparks | +0.4 to +1.4 of 73 to 81 us | **+7.2 to +10.4** of 29 to 31 us | yes, where the inputs are in the cache |
| | 300 | +0.2 | -0.2 | no |

Compared with 28 December the gains stay at the same rows, and the losses at small rows stay too, so they were no artefact of the timer.

**The reason, as far as it is known:** the instructions hardly change (3,128 to 3,112 for the finalize kernel), so it is the number of blocks at once. Up to 207 rows, 6 blocks an SM hold nearly every row at the same time (48 SMs, 288 blocks). At 300 rows they
no longer do, and the rest waits for a whole block to end. That fits all the finalize rows above but was not tested by itself.

**What it is worth:**

- `mhc_finalize_prefill` runs once for every 512 rows of a prompt and stream, so the setting acts on prompts, or last pieces, of 128 to 207 rows. Its inputs were just written, its output goes to memory, so the truth lies between cold and warm: 0.1 to 1.8 us a launch,
  at two launches a layer at most 0.15 ms.
- The norm runs once a step: 0.6 to 2 us at 64 rows, a step of ten requests or more. The Engram gate: 2 to 3 us at 97 rows, in the layers that have one.

**Not timed:** 208 to 299 rows and what the last piece of a longer prompt has below 128 rows.

**To build it:** `finalize_prefill` in `mhc.py` gets the bound as an argument (`T.annotate_min_blocks_per_sm(6)`), `_finalize_prefill_call` lists both builds, and the loop over the 512-row pieces takes the second one when a piece has 128 to 207 rows. That is four more
kernels to compile at the start of an engine. The unit test has to compare both builds at 128, 200 and 207 rows.

## What it can bring, written before the run

What it can bring is small: the norm runs once a layer or less, 7 us at 64 rows, so 5 to 10% are at most 0.03 ms of a step with ten requests.

## Cluster shapes

All: the kernels are the same on every shape, only the number of Sparks that the norm and the gate read from differs (1 to 8 in the tests).

## Commands

```
experiments/2026-12-29-small-kernel-limits/session.sh OUT tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/kernels/test_deepseek_v41_tilelang_engram.py
```

## Two dropped gains of the `mma_throughput` directive, closed without a run

`2026-12-28-mma-throughput` found two gains that were not kept. Both lie at rows where the kernel is never launched:

- The drafter's partial scores on two Sparks gained at 24 to 32 rows. Those rows need 17 or more requests, and two Sparks have 8 seats. If they ever get more, about 5% of this kernel is there: the first of the five launches of a step is cold
  and loses 4.6%, the other four are warm and gain 7.4%.
- The grouped 8-bit projection gained 1.5 to 3.2% from 1,024 rows on. `wo.py` launches it as `sp_full_a_kernel_small`, up to 128 rows of a split prompt, where it loses 0.1 to 1.0%.
  The question this raised, whether its tile should serve larger prompts, is `exp/2026-12-29-output-projection-tiles`.
