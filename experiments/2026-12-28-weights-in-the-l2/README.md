# Which weights the L2 keeps in decode, and what old lines cost

- **Date:** 2026-12-28
- **Status:** open. No run yet.
- **Base commit:** `3110838d417` (`exp/2026-12-27-candidate-91`, r10).
- **One variable:** the eviction class of the lines that the decode prefetch and its readers leave in the L2. No arithmetic changes.

## The question

The same decode projection, with the same tile and weight shape, takes about 45 us in some launches and 16 to 22 us in others, although launches
follow each other and the weight should be in the 24 MB L2 (`runs/shapes.tsv` of `exp/2026-12-28-mma-throughput`). Why, and how do we get the short
time everywhere?

## What the raw files of those runs say, before any run of ours

`tools/order.py` lists that run's raw files (`runs/first/`, `0f456b6a6fa`) in the order in which the kernels were timed. This is a reading of
recorded data, not a test:

- A launch is not slow for itself. **Whole steps are fast or slow**, for every projection in them. In `eager2` (warm, us):

  | Weight | 45 rows | 5 rows | 6 rows | 2 rows |
  | --- | --- | --- | --- | --- |
  | 1792 x 5120 (9.2 MB) | 18.8 | 16.2 | 44.9 | 44.9 |
  | 4608 x 5120 (23.6 MB) | 65.5 | 37.6 | 97.0 | 98.9 |

- The state outlasts 64 MiB of ordinary writes, which the harness puts before every cold launch. Ordinary lines would not outlast that.
- The fast steps are a prompt and the forward right after it. A decode step before them issues the prefetch windows; a long prompt resets their lines
  (`cuCtxResetPersistingL2Cache`).

That fits **lines the prefetch left behind**. The windows load with `evict_last`, and `2026-10-25-moe-overlap` measured what such lines do: with 20 MB
of them in the cache, 16 MB of ordinary data was read again at memory speed (75 us against 17.7).

### Known before

- `2026-10-25-moe-overlap` found the effect, `2026-12-01-canonical-vllm-opt` its cost for prompts: a 512-row projection right after decode is 20 to 35% slower,
  and the reset that candidate has since then cures it. What the old lines cost inside decode was never measured, nor whether today's readers release them.
- `2026-10-25-pdl` wrote down the condition: "Each fill should hold only lines whose consumer has not yet run."

### On the way: repeated rows (for `kernel-limits-by-shape`)

The same files show a second effect that is not the cache. A decode tile that is not full repeats its last live row in the unused lanes, and every block reads
that one row again and again from the same few cache lines. In the kernel tests, weight in the L2:

| 1792 x 5120, us | 16-row tile | 32-row tile | 48-row tile | 64-row tile |
| --- | --- | --- | --- | --- |
| tile full | 12.3 | 14.4 | 18.0 | 21.4 |
| 6 rows | 20.4 | 26.8 | 34.9 | 45.0 |
| 1 row | 22.4 | | | |

About 0.5 us for each repeated row. So the 45 us of a 64-row tile with 6 rows in that table come from there and not from the cache. With the weight in memory
the difference is hidden (68 to 72 us in all). It matters where a weight was prefetched. `tools/cache_states.py` times every row count from 1 to 16.

### On the way: the shared expert can fill the wait for the routes (one and two Sparks)

Written before any run. The recorded traces of one Spark show the GPU idle between the router and a layer's first expert kernel: 0.117 ms (median) in the
17.6 layers a step without a missing expert, 0.45 ms in the others. The shared expert takes 0.133 ms a layer and does not need the routes, but it is
launched after the host has read them, because the host waits for the whole stream. With an event behind the router the shared expert can be launched first and
the host waits for the event only. The kernels, their inputs and so the answers are the same.

- Expected: in layers without a miss up to 0.117 ms each, 2.0 of 113 ms a step. In layers with a miss nothing, because there the shared expert already
  runs while the drive reads.
- It also reads its prefetched weights right after the FFN window instead of behind 17 to 100 MB of experts.
- It is a commit of its own, only in `expert_slots/cache.py`, and is timed by itself. `start-kernels-before-reads` records the same event in its second step; there
  the change is the two lines that call `shared()` before the wait.

## Questions, in order

1. Is it the state of the cache and not the weight? The same kernel over the weights of 40 layers, in a clean cache and in one with old lines.
2. Does a read release a line that was prefetched with `evict_last`? The tiles read with an `evict_first` hint since 2026-12-22.
3. What does the L2 hold during a decode step of the engine: how much of each prefetched weight is there when its reader starts, what is left
   afterwards, and which data that is read again finds no room?
4. What does that cost a step, on one Spark and on two to four?
5. Fix it where it costs.

## What counts as a gain, written before the first run

- A kernel or a cache probe: the same sign in every timing block.
- The engine: two boots with and two without, in the order without, with, with, without, on one node. A gain counts if both boots with it beat both
  without it. There is no smallest gain. Time to first token and decode speed are reported apart.
- Every answer at temperature 0 is the same bytes.
