# What the padding rows of a decode step cost in the experts

**Status: closed on 29 December 2026, not taken over. Tiles without routes cost no measurable time at six launched rows, on three or on four Sparks, and the change is 1.2 to 5.1% slower.
The 0.7 ms a step under "Why" was calculated from two timings and wrongly put down to the empty tiles.**

**Base:** `exp/2026-12-29-kernel-limits-for-candidate-91` (`de15338cd45`).

## Why

A decode step launches six rows a request, and in most steps some of them are padding. On 28 December, with four Sparks and the checkpoint's experts, the routed experts of one layer took
130.9 us for one row launched alone and 148.5 us for the same row with five padding rows beside it. Over 40 layers that is up to 0.7 ms a step. Padding rows had a cost in the index scorer
and in the drafter's head too, and both were faults.

From reading the code: the router gives padding rows no routes, and the layout puts the tiles without routes at the end. But both expert kernels launch blocks for every tile of the launched
rows: 36 tiles for 6 rows, of which 6 have work when one row is live. A block of an empty tile returns at once, but only after it got its place on an SM and the shared memory that all blocks of
the launch need. With four Sparks that is 270 of 324 blocks in the first kernel and 1,200 of 1,440 in the second. On 28 December a pipeline of two stages instead of three, whose blocks need less
shared memory, took 136.1 us at one live row, and was no faster at six. That fits this explanation, but it does not prove it.

## Which kernels pay for padding rows

From the timings of 28 December (`2026-12-28-kernel-limits-by-shape/runs`), us a launch, inputs in the cache, weights from memory. "6: 1" means six rows launched, one live.

| Kernel | Sparks | 1 row alone | 6: 1 | 6: 2 | 6: 6 | 48: 16 live | 48: 48 |
|---|---|---:|---:|---:|---:|---:|---:|
| Routed experts, both kernels | 4 | 130.9 | 148.5 | (2 alone: 252.1) | 699.7 | | |
| Routed experts, both kernels | 1 | 469.5 | 459.9 | (2 alone: 903.4) | 2,502.9 | | |
| Attention, the kernel chosen on 28 December | 4 | | 16.8 | 17.9 | 22.7 | 39.5 | 45.9 |
| the same, segments spread over the GPU (`decode`) | 4 | | | | | **28.5** | 63.6 |
| Attention, `decode` | 1 | | 17.5 | 19.4 | 34.7 | 97.0 (`extend` 53.2) | 369 (97.9) |
| Index over all positions, 4K / 128K of text, 524,288 wide | all | | | 11.0 / 49.9 | 12.5 / 62.4 | 26.5 / 226.9 | 33.3 / 301.8 |
| `mhc_finalize` | all | 2.6 | | | 2.7 to 2.8 | (16 alone: about 3.3) | 6.1 to 6.3 |
| Norm of a whole state, with bf16 | all | 1.8 | | | 1.9 | (16 alone: about 2.8) | 5.8 |
| Engram gate | 4 | 5.2 | | | 5.9 | (16 alone: about 9) | 22.2 |
| Look-ahead's top experts | all | 4.3 | | | 4.3 | | 4.3 |
| Weight products of a decode step, up to 16 rows | 1, 4 | the same time at 1 to 16 rows, because they read their weights once | | | | | |

"About" is read between the rows that were timed (12 and 24). Empty cells were not timed.

- **At one request only the experts pay,** and only on four Sparks: 17.6 us a layer. One Spark is level (459.9 against 469.5).
- **At eight requests attention on four Sparks pays more:** the choice of the kernel follows the launched rows, and at 48 rows it takes the one that is right for 48 live rows. With 16 of them live the other one takes 11 us less,
  over 40 layers about 0.4 ms of a step of 30.7 ms; with 24 live 2 us less, with 48 live 18 us more. The host does not know how many rows are live when it launches.
  `exp/2026-12-29-attention-pair` answers this: two kernels are launched and the live rows decide which of them scans the keys. It is written and tested, and not timed yet.
- `mhc_finalize`, the norm and the Engram gate calculate their padding rows. At 48 rows with 16 live that is about 3 us a launch for the first two, which run several times a layer. They would have to know which rows are live.

## Question and rule, before the first run

1. How much of the 17.6 us do the empty tiles of each kernel take? `dead_rows.py` launches the same kernels for the tiles with routes only.
2. If they explain it: can a block take several tiles in turn, so that a launch has as many blocks as the GPU can hold and no block for an empty tile? It is kept where it is faster than
   the control's spread at 1 and 2 of 6 rows and not slower at 6 of 6, with the same bytes. If full steps lose, their cause comes first.

## Result

29 December, dgx1, 06:03 to 06:05 UTC, image `candidate-91-r15-locked`, the checkpoint's experts of layer 20, weights from memory, five blocks of pairs, one run. Positive is faster than the kernels of `de15338cd45`. Every arm wrote the same bytes.

| Sparks | Rows: live of 6 | Tiles with routes | Served, us | Served against itself | Only tiles with routes, both kernels | The change (`turns`) | Only the live rows launched |
|---:|---:|---:|---:|---|---|---|---|
| 4 | 6: 1 | 6 of 36 | 141 | -0.2% [-17.7, +4.4] | +0.8% [+0.4, +11.5] | -1.5% [-4.1, -0.6] | +8.1% [+7.8, +9.1] |
| 4 | 6: 2 | 12 of 36 | 244 | -0.4% [-0.5, +1.3] | +0.3% [-0.2, +0.4] | -2.4% [-3.3, -1.0] | +3.2% [-5.1, +4.0] |
| 4 | 6: 3 | 18 of 36 | 356 | -0.1% [-0.8, +0.4] | +0.0% [-0.4, +0.6] | -2.5% [-3.2, -1.8] | +0.1% [-0.1, +0.9] |
| 4 | 6: 6 | 35 of 36 | 650 | -0.2% [-2.3, +1.8] | -0.1% [-0.3, +0.2] | -3.0% [-3.6, -2.2] |  |
| 4 | 24: 1 | 24 of 144 | 466 | -0.2% [-0.6, +0.5] | +1.4% [+0.8, +1.9] | -2.2% [-2.4, -1.5] |  |
| 4 | 24: 2 | 46 of 144 | 920 | +0.4% [-1.1, +0.5] | +0.4% [+0.3, +1.2] | -5.1% [-14.9, -1.2] |  |
| 4 | 24: 6 | 120 of 144 | 2,170 | -0.0% [-0.5, +0.2] | -0.1% [-0.3, +0.3] | -2.8% [-3.1, -1.9] |  |
| 4 | 48: 2 | 87 of 288 | 1,685 | +0.1% [-0.2, +0.4] | +1.0% [+0.4, +1.1] | -2.0% [-2.3, -1.8] |  |
| 3 | 6: 1 | 6 of 36 | 167 | -0.7% [-5.3, +0.2] | +0.0% [-1.0, +0.3] | -1.5% [-1.7, -1.1] | +0.2% [-8.2, +0.4] |
| 3 | 6: 2 | 12 of 36 | 303 | -0.2% [-0.7, +0.3] | -0.0% [-0.1, +0.3] | -1.2% [-1.8, -0.3] | -1.5% [-11.4, +0.6] |
| 3 | 6: 6 | 34 of 36 | 872 | -0.3% [-1.1, +0.4] | -0.0% [-0.3, +0.1] | -1.7% [-2.2, -0.9] |  |
| 3 | 24: 1 | 23 of 144 | 596 | -0.2% [-0.6, +0.4] | +0.5% [+0.5, +0.9] | -1.2% [-1.9, -0.8] |  |

1. **The empty tiles do not explain the 17.6 us.** Launched for the tiles with routes only, both kernels take the same time at six rows, whatever number is live. From 24 rows on, with one or two of six
   rows live, the second kernel gains 0.6 to 1.5% that way (4 to 14 us a layer), but only a host that knew the number of tiles with routes could launch it so. With all rows live it is level.
2. **What does explain it on four Sparks:** a launch of one or two rows gets other kernels, made for them. They are 8.1% (10.5 us) faster at one row and 3.2% (7.8 us, but at least one block of pairs in five lost) at two; at three live rows, where the plan has no such kernel, launching only the live
   rows gains nothing. On three Sparks it gains nothing at one or two rows either.
3. **The change loses everywhere.** Its first kernel needs 149 registers a thread on four Sparks and 162 on three, instead of 107, so three blocks fit on an SM instead of four. A block also has a fixed share of the
   tiles, while the GPU gives each new block to the first SM that is free.

A run at 06:03 on four Sparks ended at once: `TURNS` set other numbers of blocks, which one of the kernels does not accept. No time was lost to it, and as fewer empty blocks bring nothing, other numbers were not tried. Two Sparks and one were not
timed: the change does not act there.

**What is left of the idea:** 10.5 us a layer, 0.4 ms of a step on four Sparks, when only one of a request's six rows is live. The step is launched before the number of live rows is known, so it would take a second set of kernels in the step, of which one
does nothing. `2026-12-29-attention-pair` did that for the attention; there the idle one cost 1.1 us of its own and about 2.5 us together with the other.

## Two faults that came with the change

- Wrong sums on one and two Sparks, below, cured in `e27e5c17e78`.
- The second kernel waits for the kernel before it inside its loop over the tiles. Every thread that computes passes the wait in its first tile, so nothing is read too early, but the check of the launch order accepts a wait only outside of
  any block and ends with four findings.

It was in the ring branch (`exp/2026-12-29-kernels-for-the-ring`) from `1118e750bde` to `15cfe9117b6` and is out again.

## The change, written before any timing

Both kernels launch a fixed number of blocks, 48 and 96 to begin with. Block `b` of `n` takes the slabs `b`, `b + n`, `b + 2n` and so on of the used tiles and then ends. The first kernel ends at the first tile
without routes. The second reads the number of used tiles, because on four Sparks its order runs over the tiles first. The barriers' phases follow from the number of the turn. The arithmetic of a tile, its
reads and its writes are as they were. The arm `turns` of `dead_rows.py` compares them with the kernels of `de15338cd45`.

**Not with a slot map, so not on one and two Sparks.** The first version took the tiles in turn there too and gave wrong sums: an expert that has no slot keeps its tile, marked -1, in its place among the
others, and a block that met it ended and left out its later tiles. `test_slot_map_1bit_decode_and_l2_ticket_tp1_tp2_bit_exact`, which has such an expert, failed in both sizes on 29 December (dgx1, 05:33 UTC, on
the ring branch). There every slab has a block of its own again, as before the change. If the timing shows a gain on two Sparks, a block has to step over such a tile and count its turns by the tiles it worked on.

Two effects can point the other way, so they are timed and not assumed: a block has a fixed share of the work, while the GPU gives a new block to the first free SM; and the kernel after it may now start its blocks
at once, because all blocks of a launch are running.

## Runs

- 03:33 to 03:37 UTC on 29 December, dgx2, `409d6b49c2d`, four Sparks: stopped without a result, because the node was needed. Both kernels compiled. The first needs 149 registers a thread instead of 107, the second 117 instead
  of 105; the shared memory of a block still decides how many fit on an SM. The program hung while it loaded the experts: it copied checkpoint pages to the GPU straight from the file, which can hang on 64 KiB pages
  (`2026-12-28-fix-gpu-host-reads`). It now copies them to ordinary memory first, and names its line every minute.

## Commands

On a node held for it, with the experts of layer 20 of the served checkpoint:

    BASE_COMMIT=de15338cd45 BASE_FILES=moe TURNS="48:48 48:96 48:144 96:96" MODEL_DIR=SNAPSHOT experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh OUT.jsonl 2026-12-29-dead-expert-rows/dead_rows.py SPARKS
    experiments/2026-12-29-dead-expert-rows/session.sh OUT_DIR      # all of it: four and three Sparks, the tests, two and one

## Cluster shapes

| Shape | Empty tiles | Measured | Left to test |
|---|---|---|---|
| Three and four | in every decode step with padding rows | level without empty tiles; the change slower | nothing |
| One and two | the same, but the change does not act with a slot map | not timed | nothing |
