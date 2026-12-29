# Which weights the L2 keeps in decode, and what old lines cost

- **Date:** 2026-12-28
- **Status:** open. The cause of the slow launches is found. The decode prefetch loses about half of its lines on every shape since 19 December; a fill that loses none is
  built and tested as one commit on candidate-91 r12, ready for the dgx nodes. The engine has not been timed yet.
- **Base commit:** `3110838d417` (candidate-91 r10) for everything measured so far, `df4128d1feb` (r12) from here on. The prefetch is the same in both.
- **One variable a run.** Only which weights are in the L2, and when a kernel starts, change. No arithmetic changes.

## Findings so far

`spark-0015`, driver 580.196.07, no engine (`runs/probe-1/`, made by `tools/run.sh OUTDIR cache_states.py`; random bytes in weights of the engine's sizes, from
the engine's allocator, not the checkpoint's). A sampler reads single lines and times them: a line in the L2 takes about 330 cycles, one in memory about 880.
`runs/probe-0-wrong-limit/` is the first try with a wrong limit between the two. Its shares are not usable.

### 1. The slow launches: the reader's `evict_first`, not the weight

| fused Q-A/KV, 5 rows, launched in a row, 40 layers | time, us: least, median, most | share of the weight in the L2 |
| --- | --- | --- |
| tile as served, reads with `evict_first` | 31.6, 41.3, 50.3 | 0.40 |
| the same tile without the hint | 13.7, 13.9, 16.8 | 1.00 |

- **No layer, address or memory half is different.** With the hint every layer is slow, without it every layer is fast. That is the switch.
- **Why:** a line read with `evict_first` is the first to go, also before older lines that nobody needs. In a cache full of ordinary lines such a read
  only ever replaces its own lines. In a cache with free lines, or full of `evict_first` lines as after a prompt, the weight stays. So whole steps look fast or slow.
- **The theory below was wrong.** Old `evict_last` lines of the prefetch change nothing here: 41.3 us with 24 MB of them requested and 41.3 without.
- **In the engine this costs nothing by itself.** A layer's weight is read once a step, and 40 layers do not fit, so no reader finds its weight from the step before.
  The hint is right there: 300 MB read with it took nothing from a prefetched window. It is wrong for a weight that is read several times in a row.

### 2. The prefetch loses about half of its lines

The L2 holds 44 to 53% of a prefetched window of 8 to 22 MB, with every eviction class. The package's own kernel does the same to the reader
(`runs/pace-first-look.txt`), 12 MB:

| before the read | time of the read, us |
| --- | --- |
| nothing | 60.2 |
| the engine's prefetch | 36.4 |
| the engine's prefetch twice | 19.4 |
| the range read once with `evict_last` | 15.6 |

- **Why, as far as measured:** the requests are paced 200 ns apart in each of four blocks. They are all sent within 24 us, 500 GB/s, and the memory
  gives about 250. A prefetch is a hint, and what the queue cannot take is dropped without a sign. With 800 ns 83% arrives, with 1,600 ns everything.
- **Since when:** the 55 to 60 us fills in the older traces are from one block at the same pace, 207 GB/s, about what the memory gives. `a4760f547b7` (19 December) made
  the kernel use the four blocks that its setting names, so requests go out four times as fast. No record says that lines are dropped: `2026-12-23-prefetch-probe-gating`
  timed one and four blocks, saw that four "probably ask too fast", and took the surplus to wait in a queue.
- **What is known of the pace in the engine:** on four Sparks two blocks beat one, three, four and six by 1 to 1.5% (`2026-10-06-prefetch-fill-rate`), and a fill that held its blocks until the
  data had landed slowed the kernels beside it more than it saved (`2026-12-23-prefetch-probe-gating`). So a fill must lose nothing and leave the kernels beside it alone.
  `tools/prefetch_pace.py` measures both, for the package's kernel with one, two and four blocks, for evenly spread requests at 160 to 400 GB/s, and for fills that cannot be dropped.
- The first launch in a process kept 98%, for a reason not known yet.

#### The fill that loses nothing (`tools/prefetch_pace.py`, `spark-0014`, driver 580.196.07, no engine)

Two runs (`runs/pace-1/`, `runs/pace-2/`), one more under the tracer (`runs/pace-traced/`: the same picture, and `%globaltimer` steps in 32 ns with and without it).
A window: the fill on the side stream, beside it a stand-in for latency-bound kernels (16 chains of loads that each wait for the one before), then the read of the weights.
12 windows, the budgets and weight sizes of one to four Sparks; `runs/pace-table.txt` has every cell. Requests of 64 KiB, `evict_last`, 15 MB:

| fill | lines that arrive | stand-in, us (100 loads; 59 without a fill) | read of the window, us (67 without) |
| --- | --- | --- | --- |
| four blocks, 200 ns each (as served since 19 December) | 0.49 | 99 | 38 |
| two blocks, 200 ns each | 0.93 | 120 | 14 |
| one block, 200 ns (until 19 December) | 1.00 | 109 | 12 |
| one schedule for all blocks, 180, 200, 220 GB/s | 1.00 | 90, 90, 91 | 14, 13, 12 |
| the same, 240 GB/s | 1.00 | 94 | 12 |
| the same, 260 GB/s | 1.00 | 119 | 12 |

The change of a whole window (stand-in and read), us, median of the 12 windows, run 1 and run 2:

| the stand-in alone takes | 9 us | 25 us | 50 us | 75 us |
| --- | --- | --- | --- | --- |
| 220 GB/s against the fill as served | -9.6, -9.3 | -25.4, -25.5 | -34.0, -34.5 | -33.8, -34.3 |

Against no prefetch at all (both runs together) the fill as served is **11 us slower** a window, whatever its length. One block as until 19 December is 4 to 5 us faster.
220 GB/s is 2 us slower in the shortest window and 15 to 23 us faster in the others.

- **By shape** (220 GB/s, mean over the four lengths, run 1 and 2, us a window): one Spark WO -27, -27, FFN -23, -23, NEXT -23, -5; two Sparks -29, -30, -26, -26, -26, -26;
  three -26, -32, -25, -26, -26, -26; four -26, -25, -22, -23, -23, -23.
- **One disturbed stretch:** in run 2 three cells in a row (one Spark, NEXT, 75 us) lost lines, one of them was 43 us slower than the old fill. That is the -5. Not repeated in
  run 1 or under the tracer; cause unknown.
- **Why 220:** 220 and 240 are equal within the spread. At 260 the memory's queue fills, and every kernel beside the fill waits 25 to 35 us longer. 220 keeps a distance to that.
- **Requests in smaller pieces, more blocks, or fills that wait for their data** (bulk copies into shared memory) are not better than the schedule. `landed, 4 blocks, 4 of 16 KiB`
  reads 5 us better in `both us`, but it is started by a plain C call and the package's kernel is not, which is worth about 7 us here.
- **Written lines take room.** They go back to memory as the window comes in (`tools/written_lines.py`, `runs/written/`). Arriving share, fill as served and 220 GB/s: L2 full of written lines
  0.23 and 0.61; 8 MB of them 0.43 and 0.96; 2 MB 0.49 and 1.00; full of written lines and then 48 MB of expert reads 0.47 and 0.91 (160 GB/s: 0.97). If the engine turns out to have many of them
  before a window, a slower schedule is worth a try.
- **Test:** `test_a_decode_window_arrives_in_the_l2` counts the lines of a 15 MB window. With the old kernel in its place it fails (0.45 to 0.55 arrive, `runs/tests/l2-old-fill.txt`), with
  the new one it passes. Its first version emptied the L2 with writes and failed with both; a first check with the old kernel was void because pytest imported the package from another place.
  Other unit tests on the same node: 49 (`rest.txt`) and 549 passed, 2 skipped (`models.txt`), at `1f22f52b4`, with the two expert-slot changes of this branch in place.

**This is a bench, not the engine, and it probably flatters.** Its stand-in only waits for memory; real kernels also compute.

- With it, the fill as served is slower than no prefetch. In `2026-12-23-prefetch-probe-gating`, with the real WO-A and WO-B kernels, the same fill was faster than none, and one block
  instead of four changed a window of about 109 us by +0.2% on `dgx1` and -3.7% on `dgx4`, 0 to 4 us.
- That bench in turn understated what is possible. Its arm `landed`, meant as the best any pace could give, loaded the window with the four-block timer, so about half of it.
  WO after a fill that waits for its data took 43 us there, after `landed` 54.
- `tools/window_bench.py` is that bench repaired, with the new fill as an arm and rank sizes of one to four Sparks. Not run yet. It decides between the two readings before any boot.

**Expected gain a step** (120 windows a step, 3 in each of 40 layers), written before any engine run:

| | by my stand-in, 9.5 to 25 us a window | by the older bench, 0 to 4 us a window |
| --- | --- | --- |
| one Spark, step about 107 ms | 1.1 to 3.0 ms, 1 to 3% | 0 to 0.5 ms, up to 0.4% |
| three Sparks | 1.1 to 3.0 ms | 0 to 0.5 ms |
| four Sparks, step 24.9 ms (prose, one stream) | 1.1 to 3.0 ms, 4 to 12% | 0 to 0.5 ms, up to 2% |

I expect the lower half of that range. Prompts are not touched: more than 64 rows issue no prefetch.

### 3. For others

- A window loaded with `evict_last` outlasts any amount of reads with `evict_first` (0 to 300 MB tried, no loss). So weights can be prefetched before a layer's experts.
- New device memory empties the L2. A test that allocates between loading and timing measures a cold cache.

## The question

The same decode projection, with the same tile and weight shape, takes about 45 us in some launches and 16 to 22 us in others, although launches
follow each other and the weight should be in the 24 MB L2 (`runs/shapes.tsv` of `exp/2026-12-28-mma-throughput`). Why, and how do we get the short
time everywhere?

## What the raw files of those runs say, before any run of ours (the conclusion was wrong, see above)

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

## The runs on the dgx nodes, written before the first one

The boots planned on `spark-0013` did not take place. One variable: the rate at which the prefetch asks for its lines. The arm `before` is candidate-91 r12's own profile and image, the arm `fill`
the same with the two prefetch files of this branch mounted over the image's (`cluster sync` puts every node on one commit, so all ranks get the same files). `tools/dgx.sh` checks in
the running container which kernel an arm has. Order: before, fill, fill, before. No run is compared with one from another machine.

1. `tools/dgx.sh kernel OUT`, one node, no engine, about 10 minutes: the test of the arriving lines (new fill passes, old fill fails), the pace bench on 64 KiB pages, the window bench for 1 to 4 Sparks.
   If 220 GB/s is not at least as good as its neighbours there, the rate is changed before any boot.
2. `tools/dgx.sh one OUT`, the same node, about 50 minutes: `dgx-one-fill.json` against `dgx-one-before.json` with the client of `2026-12-28-start-kernels-before-reads`.
3. `tools/dgx.sh ring OUT` on the head, all four nodes, about 70 minutes: `dgx-ring-fill.json` against `dgx-ring-before.json` with `ring-suite.json` (steps of `screen` and `single-stream`: answers,
   the engine grid, one stream, prefill at 32K).

`tools/node.sh` runs 1 and 2 on one node, `tools/node.sh ring` runs 3 from the head; its first lines hold the command. It needs a hold that names `weights-in-the-l2` on every node it uses and
no running container, keeps the heartbeats, puts the checkouts on this branch and afterwards back, and removes its own folder for saved prompts. Those of the served release are not touched.
The answers and speeds of the boots on one Spark: `tools/compare.py RUNS before-1 fill-1 fill-2 before-2`.
`dgx.sh`, `node.sh`, `window_bench.py` and `ring-suite.json` have not been run yet; the four profiles were rendered and pass `bin/spark doctor`.

A gain: both `fill` boots beat both `before` boots in decode, the answers at temperature 0 are the same bytes, and neither the first token nor prefill gets slower than the `before` boots differ.
On the ring the grid's shapes are read by rows, because `wo_bands` was tuned with the fill that lost half of its lines. The window sizes (15, 12, 12 or 15 MB) were too; they are the next variable, not part of this one.

### Put aside: the shared expert before the wait for the routes

`exp/2026-12-28-shared-expert-before-routes` (`5e473454b79`) works on r10 and passed its tests, but was never timed. r12 waits for the routes in its native reader and uses that wait to send guesses, so the
change needs an event there, in C. Bound: 0.117 ms in each of 17.6 layers, 2.0 ms of a step on one Spark at r10. `exp/2026-12-28-weights-in-the-l2` holds a second change, the next layer's weights
loaded while a layer waits for the drive (`be5109df3e4`). Not timed either; it is worth a look only once a fill delivers its lines.

### The ring boots, written before the first one (29 December)

**What is known.** On one Spark both boots with the new rate beat both without it at four requests, 28.79 and 28.69 against 28.52 and 28.45 tok/s. That comes from the code prompts (28.94, 29.03 against 28.66, 28.42); the prose
prompts overlap (28.65, 28.36 against 28.38, 28.47). One request is level. For a rank of four Sparks the window bench shows 11 us a window lost at 220 GB/s, +4 at 180 and +3 at 240, and two passes of the same prefetch differ by up to
40 us in a cell: it says nothing either way. So the ring may gain, stay level or lose.

**Base.** Branch `exp/2026-12-29-prefetch-rate-on-the-ring`: `exp/2026-12-29-rounds-four-to-six` (`eeeeadcc026`) with this change. The first form of these scripts was for r12 and must not be used on the ring: r12 to r18 have a
SparkNet that lets kernels read registered memory that is not locked. The fix is in rounds four to six and needs a new image. Until the candidate has that image, the start refuses both arms, and rightly so.
When it has: merge the candidate's tip into this branch, nothing else. The two files of the prefetch are the same from r12 to `eeeeadcc026`.

**Arms.** `dgx-ring-before.json` and `dgx-ring-fill.json` are the candidate's `tp4-dev.json` with the two prefetch files mounted, the image's own (`before/`) or this branch's. Nothing else differs. `tools/node.sh ring` on `dgx1`
runs the tests on the head first, then before, fill, fill, before. `ring-suite.json`: answers, the engine grid, 240 s each with one and with four requests, prefill at 32K. About 20 minutes a boot, 85 in all.

**Shared with the kernels' boots** (agreed on 29 December, before any boot, if the ring's holders keep to it). `ring.sh` of `exp/2026-12-29-kernels-for-the-ring` mounts the whole `spark_ds41` of a commit and runs the same `ring-suite.json`,
so one pair of base boots serves both comparisons: six boots, about two hours. The arm of this change is `fbcfb3ada0e`, the base `ac488f6223c`. Their packages differ in the two prefetch files and their test, nothing else, and the
base's two files are those in `before/`.

- Order: fill, base, kernels, kernels, base, fill. Every arm then has the same mean place in the series, so that a slow drift over two hours does not count as a gain or a loss of one arm. With both fill boots at the end it would.
- The start's line `code:` has to name package `dde281b492e1` for fill and `449a6f22c489` for base.
- The prefetch's tests run once before the series, with the new fill and with the old one, on any node: `tools/tests.sh`. If the first fails, or the second passes, the fill boots are left out.
- What the two changes do together is not measured by this. The kernels' branch changes the projection that reads the prefetched weights (`wo.py`).

- The prefetch's tests before the series, `dgx2`, 29 December 08:04 UTC, `fbcfb3ada0e` in the image of r12: with the new fill 25 passed; with the old one 5 passed and `test_a_decode_window_arrives_in_the_l2` failed, 38 to 48% of
  the lines arrive. Both as they should be.
- candidate-91 r19 (`60eac444d41`) has the base's package, `449a6f22c489`, so both arms stay as they are and nothing has to be merged into this branch.
- The two fill boots are evaluated with the kernels' (`exp/2026-12-29-kernels-for-the-ring`), by the rule below.

`tools/node.sh ring` remains for a visit of its own.

**Rule.** Decode after the first token with one request, with four, and the grid's steps by rows are judged each for itself. A gain or a loss is a kind in which both boots of an arm are on one side of both boots of the other.
- The answers at temperature 0 must be the same, else the change does not go in.
- A gain in one kind and a loss in none: it goes in for the ring.
- Level everywhere: it goes in for what it gives one Spark, and the record says that the ring gains nothing.
- A loss in any kind: it stays out for the ring until another rate has been tried there. 180 and 200 GB/s are next.

### For whoever merges the fill (`f673afb8e80`)

- It is the only commit to take: two files of the package and one test. No setting, no switch, no new kernel shape.
- `l2_prefetch.grid` still sets the number of blocks, but not the rate any more. It can go in a later clean-up.
- `TODO.md` explains the slow one-block fill as deliberate throttling. The rate is what matters, not the number of blocks: that passage is out of date once this is merged.
- Window sizes and `wo_bands` were tuned with a fill that lost half of its lines. Tune them again afterwards.
- With an L2 full of written lines 0.61 of the window arrives instead of 0.23, not all of it.

### One Spark, dgx3, 2026-12-28 19:42 to 20:29 UTC

candidate-91 r12, 64 KiB pages, 5,640 slots, order before, fill, fill, before; `runs/dgx3`, table in `runs/dgx3/compare.txt`.

| tok/s after the first token | before | with 220 GB/s | |
|---|---:|---:|---:|
| one request, prose and code | 20.370, 20.413 | 20.413, 20.336 | -0.1% |
| four requests, prose and code | 28.519, 28.448 | 28.794, 28.690 | +0.9% |
| after 400 to 3,500 tokens | 18.654, 18.162 | 18.473, 18.586 | +0.7%, within the spread |

First tokens are the same (1.644 to 1.646 s with one request; 3.309 to 3.337 s with four) and all 44 answers too. In the window bench of the same node the saving is within its spread:
5 to 6 us a window at 220 GB/s for one, two and three Sparks and -11 us for four, against 4 to 13 us between two passes of the same prefetch.

**One Spark gains nothing with one request and about 0.9% with four, and loses nothing.** What it does on three and four Sparks is not measured.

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
