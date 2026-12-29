# 96-row prompt kernels on one and two Sparks

Base: 3110838d417 (candidate-91 r10). Branch: `exp/2026-12-28-tall-prompt-kernels`.

**Status: the kernels are measured, no engine has run the change yet.**

## What was wrong

The expert kernels of a prompt take several rows of one expert at a time and read the expert's weights again for each such tile.
Tiles of 96 rows have existed since 2026-12, and 94fa02fbbf4 (2026-12-20) lowered their start from 8,192 rows to 512.
`MoeExpertsV41Plan` builds them only if they start after the 32-row tiles. Those start at 86 rows on three and four Sparks, but at
1,024 rows (6,144 routes) where the experts live in slots. 512 rows are 3,072 routes, so one and two Sparks lost the 96-row tiles
with that commit and have run every long prompt with 64-row ones since. Nothing failed: the output is the same, only slower.

## The change

With a slot map the 96-row tiles start at 2,048 rows (`TALL_SLOT_PREFILL_ROWS`). Without one nothing changes.
Every use of the old constant was checked:

| Where | What it needs |
|---|---|
| `has_tall`, `tile_height`, the dispatch's smallest call | the plan's own start, `tall_min_rows` |
| `_prefill_tier_reachable` | the same; 64-row tiles stay in use from 1,536 to 2,047 rows |
| `workspace_specs` | the same: the buffers must also hold the padded calls right below the start |
| `can_run_l2_ticket_direct`, `_l2_ticket_kernel_for` | unchanged: 512 rows is where the ticket path starts, whatever the tile height |

The tiles lie on a grid of tiles by column blocks. 96 rows make fewer tiles than 64 (2,428 against 3,450 at 32,768 rows), so no
limit of the grid comes closer.

## Rule, written before any engine ran

Kept if in both boots with it prompts of 8K tokens and more start sooner than in both boots without it, and shorter prompts, decode
with one and with four requests, the engine's start and the lowest memory available are not worse beyond the spread of the boots
without it. All answers at temperature 0 must be the same.

## Kernels alone (sp6, no engine)

`run.sh OUT heights 12 2048,4096,8192,16384,32768`: one layer, one Spark's sizes, all 384 experts in GPU memory, medians of 12 turns
in alternating order ([runs/heights-sp6.txt](runs/heights-sp6.txt)). "Strips" is the path of a layer that has to read experts,
"tickets" that of a layer that has them all.

| Rows | Strips, 64 to 96 rows a tile, ms | | Tickets, ms | | Scratch, MiB |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 31.95 → 31.66 | -0.9% | 33.19 → 32.58 | -1.8% | 289 → 316 |
| 4,096 | 38.65 → 36.66 | -5.1% | 38.45 → 36.89 | -4.1% | 349 → 345 |
| 8,192 | 53.00 → 47.25 | -10.8% | 52.82 → 48.49 | -8.2% | 525 → 435 |
| 16,384 | 85.03 → 72.98 | -14.2% | 85.67 → 73.99 | -13.6% | 877 → 787 |
| 32,768 | 155.32 → 132.86 | -14.5% | 161.42 → 144.12 | -10.7% | 1,582 → 1,492 |

The output has the same bits in every row of the table. An earlier sweep has 1,536 rows level (30.92 against 30.87 ms) and 3,072 at
35.07 against 34.46 ms (`prompt-weights-by-rows.txt` on `exp/2026-12-28-copies-during-prompts`).

Expected in the engine, calculated: a full chunk of 32K tokens runs 21 layers, 0.36 to 0.47 s less of the 9.7 to 9.9 s it takes.

## Tests

- `test_long_prompts_take_the_tall_tiles_on_every_shape`: the tile height at the edges and at 1,536, 2,048, 8,192 and 32,768 rows for
  one to four Sparks. For one and two Sparks it fails on the base.
- `test_tall_tiles_give_the_same_bits_from_slots`: 64 against 96 rows a tile, on both paths, with the experts in two waves.

## Boots

`SONAR=… arm.sh NAME 3110838d417|here sizes,c1,c4 OUTDIR`, order without, with, with, without. Not run yet.
