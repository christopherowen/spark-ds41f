# What faster prompt kernels can bring on one Spark

Status: read, calculated and timed once on 29 December 2026 (dgx2, 05:46 to 05:50 UTC, kernels alone); see "What the timings said". Code read at `09ae09fccde` (`exp/2026-12-29-proven-next`). The change of part 1 is on its own branch,
`exp/2026-12-29-experts-without-the-copy`, and merged here so that it can be timed alone.

**Result: the copy of the experts' result rows can go for 96-row tiles without touching the down kernel, because it copies every row onto its own number. That is 0.2 to 1.6 s of a
prompt of 120,000 tokens that takes 38.2 s to its first token, and 961 MiB of scratch memory. A tenth off the output projection's first half is 0.11 s.
A tenth off the experts' gate and up is 0.15 to 0.52 s, because part of it is hidden behind the drive.**

## Seconds in the prompt

Trace: `experiments/2026-12-29-gap-to-the-candidate/results/line2-1` on `exp/2026-12-29-gap-to-the-candidate`, one prompt, one run: 25.8 s of kernels in four passes (three of 32,816 rows and the
rest). Command, with `kernels.tsv.gz`, `kernels-layers.jsonl` and `kernels-probe.json` in FOLDER: `python3 seconds.py FOLDER`.

"At most" counts all GPU time of a part. "At least" replays the trace: between a layer's router and its join, every idle time of the GPU above 0.2 ms is a wait for the drive that ends when it did,
so time saved before it only makes the wait longer. Outside the experts nothing waits for the drive, and everything counts.

| Part | At most, s | At least, s | A tenth less time, s |
|---|---:|---:|---|
| Experts: gate and up | 5.17 | 1.51 | 0.15 to 0.52 |
| Experts: down | 3.75 | 1.25 | 0.13 to 0.38 |
| Attention itself | 3.69 | 3.69 | 0.37 |
| Residual streams (mHC) | 2.58 | 2.58 | 0.26 |
| Query, key and value projections | 2.40 | 2.40 | 0.24 |
| Experts: copy of result rows | 1.56 | 0.21 | goes whole: 0.21 to 1.56 |
| Output projection, second half | 1.25 | 1.25 | 0.12 |
| Shared experts | 1.22 | 0.04 | 0.00 to 0.12 |
| Output projection, first half | 1.07 | 1.07 | 0.11 |
| Index, rotation, norms, cache | 0.94 | 0.94 | 0.09 |
| Experts: join | 0.87 | 0.87 | 0.09 |
| Engram | 0.84 | 0.84 | 0.08 |
| Router and dispatch | 0.29 | 0.26 | 0.03 |

The lower bound leaves out two things that would raise it: a layer's third wave starts its reads only after the first wave's kernels end, and reads for the next layer may start sooner.

## 1. The copy of the result rows (1.56 s)

Known, from the code:

- From 2,048 rows on, the dispatch of the 96-row tiles is built with `route_output=True`. It writes `Order[pos] = r` and `RoutePos[tok, slot] = r`, and the down kernel stores each row at
  `Order[t * block_M + i]`. So its output is in route order already, and it takes the row numbers as an input today.
- `run_stripped_scatter` then calls `scatter_fn(y, route_pos, y_strips[strip])`, which copies row `route_pos[r]` = `r` to row `r`.
- `y` and `y_strips[strip]` have the same shape: rows x 6 by 2,560. Only real rows are stored, so a wave leaves the rows of other waves alone.
- In the trace 544 of these copies take 1,563 ms (272 waves, two strips each). The 481 other copies, of short steps, take 1.2 ms.
- The copy came with `39d4544332f` (19 December). No experiment has tried to leave it out; `2026-12-28-kernel-limits-by-shape` changed the order of its reads for a few rows.

So nothing stands in the way at full chunks, whatever the experts' row counts, and the down kernel costs the same: it gets `y_strips[strip]` as its output when `dispatch.route_output` is set.

To prove with the change:

- Equal bits in two and three waves, at 2,048 rows, 8,192 and a full chunk.
- The launch order (worked out in the record of the branch). The copy has no `chain()`, so it was a full barrier between the strips and before the join. Without it, down follows down and the join follows down directly.
- 64-row tiles (1,536 to 2,047 rows) and short steps still need the copy, since their rows are in the layout's order.

**Memory, calculated:** the plan's own `y` is then unused on this path: 32,816 x 6 x 2,560 x 2 bytes = 961 MiB of about 3,415 MiB of scratch. The scratch is lent from the gate and up part of the
slots, 11.25 MiB each, so 85 more slots keep their experts during a prompt: about 2.9% fewer reads, 0.15 s a full pass. (First written here: 55 slots, which divided by the size of a whole slot.)
It needs a change of its own, described in the record of that branch. The path for layers with all experts in memory still uses `y`, so the size is the larger of the two needs.

**A second effect, calculated:** `2026-12-28-tall-prompt-kernels` timed one layer with all experts in memory at 32,768 rows: 132.9 ms in strips with the copy and without the join, 144.1 ms by tickets,
join included. With two joins (about 11 ms) the two are level. Without the copy (about 19.5 ms a layer) the strips would take about 124 ms, 14% less than the tickets. In this trace no layer took
the ticket path; on two Sparks more layers have all their experts in memory.

## 2. The output projection (2.32 s)

- The first half runs 1,246 times at about 0.87 ms: 16 pieces of 2,048 rows a layer, as the attention of one Spark works in pieces of 2,048 rows. The record of
  `exp/2026-12-29-output-projection-tiles` said one launch of 4,096 rows; that is corrected there. The row that decides is 2,048.
- A win of a tenth is 0.11 s of 38.2 s, 0.3%, and counts whole.
- The 64-row kernel took 2.23 to 2.32 ms at 4,096 rows on 28 December (weights in rows, not tiles). Twice the served launch at 2,048 rows is 1.74 ms. So the 64-row kernel probably loses
  here. This compares two runs and two layouts; the timing decides.
- The second half: the four-stage tile with blocks of 64 columns was timed on 28 December (table below).

## 3. Gate and up (5.17 s) and the 8-bit projections (4.74 s)

| Kernel, one Spark | Timed at these rows | Result |
|---|---|---|
| Gate and up, tiles of 64 against 96 rows, with down and copy | 2,048 to 32,768 rows | 96 rows 0.9 to 14.5% faster; served |
| Gate and up, 96 rows, `mma_throughput` | 8,192 to 32,768 rows | level: -0.1 to +0.1% |
| Down, 96-row strips, `mma_throughput` | 8,192 to 32,768 rows | level: -0.01 to +0.03% |
| Query 32768 x 1280, four stages of 64 | 512, 2,048, 8,192 rows | at 2,048: +1.8% cold (-1.8 to +7.0), +1.7% warm; not clear |
| Output 5120 x 8192, four stages of 64, panels of 4 | 512, 2,048, 8,192 rows | at 2,048: **+1.1% cold (+1.1 to +1.2), +3.2% warm**; not taken over |
| The same, panels of 8 | 512, 2,048, 8,192 rows | at 2,048: +0.1% cold; at 8,192: +5.3% cold, +5.7% warm |

Positive is faster. Served today for these two is the general tile: two stages of 128, panels of 8.

**Not timed, as far as the records show:**

| Configuration | Time it acts on | What speaks for it | Guess |
|---|---:|---|---|
| Launch order (`swizzle_panel`) of the 96-row gate and up at one Spark's 12 column blocks | 5.17 s | Served is 8, never compared here; the records of 17 and 18 December hold four Sparks' values. An expert has about 5.3 tiles, and each reads its weights again unless the L2 still holds them. 64.6 ms a layer, against about 19 ms for one pass over the weights and 37 ms of products at the nominal rate | a tenth: 0.15 to 0.52 s |
| `mma_throughput` on the query projection of a prompt | 1.67 s | The untiled kernel of the same size gained 5.6% at 2,048 rows, cold; the one served on one Spark reads weights in tiles and was not timed | 0 to 0.09 s |
| `mma_throughput` on the second half of the output projection | 1.25 s | As above, no timing of this size | 0 to 0.07 s |
| Shared experts, 4608 x 5120 and 5120 x 2304, four stages of 64 or other panels, 32,816 rows | 1.22 s | No entry in the tuned table, never timed at these rows | hidden behind the drive: 0 to 0.1 s |

## Timings to run, kernels alone

```
export BASE_COMMIT=09ae09fccde BASE_FILES=moe AB_BLOCKS=5 IMAGE=... MODEL_DIR=...
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/panels.jsonl      2026-12-29-room-in-prompt-kernels/expert_kernels.py panels
$run OUT/projections.jsonl 2026-12-29-room-in-prompt-kernels/projections.py output query shared_up shared_down
$run OUT/copy.jsonl        2026-12-29-room-in-prompt-kernels/expert_kernels.py copy
$run OUT/whole.jsonl       2026-12-29-room-in-prompt-kernels/expert_kernels.py whole
```

In this order. Rule, before the first run: an arm wins at a row count if its bytes are equal and all its blocks are faster than what the served kernel shows against itself (`control`). It is taken over
for the rows where it wins at each timed count. `panels` counts only if it wins with all experts in the layout and with half of them, as in a wave. `copy` has to show the copy's time gone; it is no
condition for the change, which removes work.

## What the timings said

One run on dgx2 at `8bc2c100624`, image `spark-ds41f:exp-candidate-91-r12`, the checkpoint's experts, cold, four pairs in each of five blocks. Per cent faster than the served kernel, in brackets the range of the blocks. `runs/*.jsonl`.

**The copy** costs 2.5% of a layer at 2,048 rows, 9.5% at 8,192 and 13.2% at 32,816. It is gone on its own branch, where the table stands.

**Launch order of gate and up.** Served are panels of 8; 12 is a whole row of tiles.

| Rows | Experts | Control | 2 | 3 | 4 | 6 | 12 |
|---:|---|---|---:|---:|---:|---:|---|
| 8,192 | all | +0.7 [-2.1, +1.4] | -18.6 | -10.3 | -9.4 | -1.1 | **+3.9 [+3.1, +5.0]** |
| 8,192 | every second | -0.4 [-3.3, +1.6] | -19.8 | -8.7 | -11.1 | -4.0 | +0.3 [-2.0, +3.3] |
| 32,816 | all | +0.6 [-0.5, +1.5] | -2.3 | -1.5 | -1.3 | -0.5 | +0.2 [-0.8, +2.3] |
| 32,816 | every second | -0.4 [-1.1, +1.3] | -2.9 | -1.3 | -2.3 | -0.3 | +0.6 [-32.4, +1.3] |

Narrower panels lose everywhere. Whole rows win at 8,192 rows with all experts and are level in the other three cases, so by the rule they are not taken over yet. No case lost, so it is worth a second run at more row counts.
The guess of a tenth was wrong: at a full chunk the launch order is worth nothing.

**Projections.** The served tile, two stages of 128, stays.

| Kernel | Rows | Four stages of 64, panels of 4 | Panels of 8 | Served with `mma_throughput` | Control |
|---|---:|---:|---:|---|---|
| Output, second half | 2,048 | -7.9 cold, -13.7 warm | -6.0, -7.0 | +0.5 [-0.1, +2.8], +0.2 [-0.4, +3.8] | +0.1, -6.5 |
| Query | 2,048 | +1.1 [-6.9, +8.4], +2.8 [-4.5, +7.5] | -4.6, -5.8 | -2.6 [-9.9, +2.2], +1.5 [-1.6, +6.3] | -1.8, +0.8 |
| Shared experts, up | 32,816 | -7.3 | -7.1 | -0.1 | +0.4 |
| Shared experts, down | 32,816 | -8.9 | -8.0 | -4.2 | +3.7 |

The output projection's gain of 28 December (+1.1% cold, +3.2% warm) did not come back: it loses here. The query is level within its wide control.

**Strips against tickets, a layer with all experts in memory.**

| Rows | Tickets, ms | Strips in place, ms | Strips | Strips with the copy |
|---:|---:|---:|---|---|
| 2,048 | 31.2 | 29.9 | +4.6 [+2.7, +5.7], **other bytes** | +1.6, **other bytes** |
| 8,192 | 45.5 | 42.5 | +7.1 [+5.4, +8.7] | -3.2 |
| 32,816 | 133.6 | 115.6 | +15.4 [+15.1, +15.7] | +0.5 |

So the strips are now the faster way at a full chunk, as calculated. On one Spark it brings nothing today: no layer of the traced prompt had all its experts in memory. Two Sparks and more never use the tickets this way.

**Open, and more important than the time:** at 2,048 rows both kinds of strips wrote other bytes than the tickets, and at 8,192 and 32,816 rows the same. The engine takes tickets for a layer whose experts are all in memory and waves for one that has to read,
so the two must agree, or an answer depends on what happened to be in memory. Whether this is the kernels or the harness is not known.

What reading the code gives, no run yet:

- Nothing in the choice of kernels changes between 2,048 and 8,192 rows: the same tiles of 96 rows, dispatch, gate and up kernel, ticket kernel (`tall_down_l2_ticket`) and join. Both ways add in the order of the experts, in FP32, with the shared
  row last, and round once. So a difference that is there every time has no visible cause, and one that comes and goes would be a race.
- One place can depend on time: the ticket kernel keeps a row's sum of 256 columns in one buffer for all 20 pieces of the 5,120 columns. The block that adds the last expert reads the sum, drops its cache lines with `discard.global.L2`, and passes the
  ticket on; the first expert of the next piece then writes to the same lines. By the PTX manual `discard` counts as a weak write of an undefined value, so the fence before the ticket orders it and the kernel is right as written. With fewer rows the next
  write follows sooner. If the hardware drops a line late, the sum is lost.

`expert_kernels.py steady` decides it: every way 12 times against a sum that PyTorch computes from the experts' result rows, the tickets also without `discard`, and for a wrong value the orders of adding that would give it. `agree` then shows from
which row count on, on this code, on rounds four to six and on r18.
A third ticket kernel drops the lines only in the last piece, where no other piece writes to them again. If only the kernel as it stands goes wrong, this is the cure, and `expert_kernels.py discard` gives its time against the other two.

## Cluster shapes

| Shape | Acts |
|---|---|
| One Spark | all of it |
| Two Sparks | the copy, in layers that miss experts; other sizes of the projections, not looked at here |
| Three, four and more Sparks | not the copy: all experts are in memory and no layer runs in waves |

`slot.sh HH:MM` runs the outstanding unit tests and this check on one empty node, `hold.sh` sets, refreshes and drops that node's hold. Neither has run yet. How to use them, and what follows from the result: `HANDOFF.md` in
`experiments/2026-12-29-kernels-for-the-ring` on `exp/2026-12-29-kernels-for-the-ring`.
