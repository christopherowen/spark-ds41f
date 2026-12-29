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
| All | in every decode step with padding rows | nothing | the kernels of 1, 2, 3 and 4 Sparks, then decode with one and four requests |
