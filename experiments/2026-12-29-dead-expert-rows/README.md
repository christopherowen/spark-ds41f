# What the padding rows of a decode step cost in the experts

**Status: open. Both changed kernels compile; nothing is timed yet.**

**Base:** `exp/2026-12-29-kernel-limits-for-candidate-91` (`de15338cd45`).

## Why

A decode step launches six rows a request, and in most steps some of them are padding. On 28 December, with four Sparks and the checkpoint's experts, the routed experts of one layer took
130.9 us for one row launched alone and 148.5 us for the same row with five padding rows beside it. Over 40 layers that is up to 0.7 ms a step. Padding rows had a cost in the index scorer
and in the drafter's head too, and both were faults.

From reading the code: the router gives padding rows no routes, and the layout puts the tiles without routes at the end. But both expert kernels launch blocks for every tile of the launched
rows: 36 tiles for 6 rows, of which 6 have work when one row is live. A block of an empty tile returns at once, but only after it got its place on an SM and the shared memory that all blocks of
the launch need. With four Sparks that is 270 of 324 blocks in the first kernel and 1,200 of 1,440 in the second. On 28 December a pipeline of two stages instead of three, whose blocks need less
shared memory, took 136.1 us at one live row, and was no faster at six. That fits this explanation, but it does not prove it.

## Question and rule, before the first run

1. How much of the 17.6 us do the empty tiles of each kernel take? `dead_rows.py` launches the same kernels for the tiles with routes only.
2. If they explain it: can a block take several tiles in turn, so that a launch has as many blocks as the GPU can hold and no block for an empty tile? It is kept where it is faster than
   the control's spread at 1 and 2 of 6 rows and not slower at 6 of 6, with the same bytes. If full steps lose, their cause comes first.

## The change, written before any timing

Both kernels launch a fixed number of blocks, 48 and 96 to begin with. Block `b` of `n` takes the slabs `b`, `b + n`, `b + 2n` and so on of the used tiles and then ends. The first kernel ends at the first tile
without routes. The second reads the number of used tiles, because on four Sparks its order runs over the tiles first. The barriers' phases follow from the number of the turn. The arithmetic of a tile, its
reads and its writes are as they were. The arm `turns` of `dead_rows.py` compares them with the kernels of `de15338cd45`.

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
| All | in every decode step with padding rows | nothing | the kernels of 1, 2, 3 and 4 Sparks, then decode with one and four requests |
