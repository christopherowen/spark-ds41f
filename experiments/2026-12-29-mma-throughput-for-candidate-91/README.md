# The matrix-multiply directive on today's kernels

- **Date:** 29 December 2026, dgx1, 06:22 to 06:52 UTC (64 KiB pages, driver 580.196.07)
- **Status:** goes into the candidate through `exp/2026-12-29-kernels-for-the-ring`. Kernels timed, unit tests passed there, no boot yet.
- **Base:** line 3, `09ae09fccde`, with `exp/2026-12-28-mma-throughput` merged. That record has the method, the first timings and the list of 38.
- **One variable:** `.pragma "mma_throughput";` in a kernel's entry function, kernel by kernel. No switch.

## Why again

The 38 kernels were chosen on r12. Since then some kernels have changed and others are new. A kernel that was never timed with the directive does not get it, so the changed and the missing ones were timed here. The rest of the 38 were not timed again. The compile check on the joined branch (`05dae73fabe`) finds the directive in all 38, each with the machine code that was timed, and in no other kernel that one or four Sparks launch.

## What changes against the list of 38

| Kernel | Before | Now | Faster with the directive, warm, both runs |
|---|---|---|---|
| Attention with an index, 32 heads (two Sparks), 32-row tile of long steps (four-word Q/K path) | on | **off** | -1.8 to -3.4%, at every row count |
| Drafter's window (192), 24 heads (three Sparks), `decode` and `extend`, 32-row tiles | off | **on** | +0.5 to +2.4%, one value of 18 at -0.5% |
| Drafter's window (192), 32 heads (two Sparks), `decode`, 16- and 32-row tiles | off | **on** | +0.1 to +4.7% |

The first line is a loss that was in the branch: the directive went to every kernel with the four-word path, but only the one with 64 heads had been timed. It now goes by name to 64 heads.

These kernels take 10 to 60 us, so the gain is at most 0.7 us a launch, and the loss that is gone was 0.6 to 1.8 us in each indexed layer.

## Confirmed on today's kernels

- **Drafter's Markov partials** (changed since r12): all seven that have it gain, +0.5 to +16% warm and -0.5 to +3.1% cold. The eighth, half a vocabulary in 32-row tiles, gains 7 to 9% warm and loses 3.5 to 4.1% cold; it stays without.
- **16 heads (four Sparks):** `extend` +0.8 to +2.2%, the drafter's `decode` +0.4 to +2.4%, `decode` -0.4 to +2.1%.

## Stay without it

| Kernels | Result | Runs |
|---|---|---:|
| Attention with an index, 24 and 32 heads, 32-row tiles, `decode` | -1.3 to -3.8% | 2 |
| Attention with an index, 16 and 24 heads, `extend` | -0.1 to -2.0% | 2 |
| Attention with an index, the 16-row tiles | -3.2 to +1.2%, mostly level | 2 |
| `extend` without an index, 24 and 32 heads | -0.6 to -3.5% | 2 |
| Drafter's window, 16 and 32 heads, `extend` | -0.9 to +0.8%, level | 2 |
| Drafter's head | level; the 256-row tile loses 5 to 13% from 240 rows | 1 |
| Head in two passes | level; `refine_vocab_greedy_partials` loses 11 to 20% up to 32 rows | 1 |
| Decode's index scores and top-k, the router's partials | level | 1 |

Not worth adding, although they gain: 128-window `decode` with 24 and 32 heads, and the 192-window `decode` in 16-row tiles with 24 heads. **No step launches them:** without an index a layer has one or two segments and takes `extend`, and three Sparks have no such tile. Three entries of the old list are never launched for the same reason. They do no harm.

A kernel is judged by both states, warm (its inputs in the L2 cache) and cold. All outputs have the same bytes with and without it.

## Files

- `runs/tables.txt`: every kernel and row count, warm with cold in brackets, both runs. `runs/*.json.gz`: raw.
- 16 cases of `test_vocab_widths` fail in both runs before they launch anything: they call the row thresholds with 13 inputs, and the kernel has 14 now. The row thresholds were timed in `test_head_in_two_halves` instead.
- In the first pass (`runs/today.log`, 06:22) one case of `test_head_in_two_halves` failed: it expected two results from a function that returns one. Corrected before it was timed.
- `runs/check-tip.json.gz`: the compile check. It counts 39 kernels, because its list holds one of the 38 under two texts.
- The second runs of the drafter's head, the head in two passes, the index and the router were cut for time.

## Commands

On a node without other work, as `tools/today.sh` describes:

```
tools/today.sh COMMIT BASE 0658
python3 tools/table.py RUN1/pairs-1.json RUN2/pairs-1.json
```

## Cluster shapes

| Shape | What it does there |
|---|---|
| One Spark | under 0.3% of the GPU time (the first record). Unchanged by today's timings |
| Two Sparks | the loss at 32 heads is gone, the drafter's window gains |
| Three Sparks | the drafter's window gains |
| Four Sparks | the largest gains: grouped projections up to +17% at 49 to 96 rows, wide prompt projection +4 to +6% from 512 rows (the first record) |

No boot has measured it on any shape.
