# One Spark: taller expert tiles from fewer rows

**Status: the kernels are faster by their own timing. In an engine on one Spark: answers equal, speed level (29 December 2026). Unit tests passed.**

**One variable:** from how many rows a step on one Spark uses the 32-, 64- and 96-row expert tiles: 96, 192 and 1,280 instead of 1,024, 1,536 and 2,048.
Base: `1e6f109fa1a`. This form does not contain `exp/2026-12-29-kernel-limits-for-candidate-91` and changes nothing on two and more Sparks. The kernels and the starts on one Spark are the ones of
`exp/2026-12-29-expert-tiles-one-spark-for-candidate-91`, which stands on that branch. Merge one of the two, not both.
The timing ran on `6ab1cdbe870` with image `spark-ds41f:exp-candidate-91-r12`.

## Why

A 16-row tile reads an expert again for every 16 routes to it. The earlier limits assumed an even spread of the routes. In 26 recorded answers the routes are far less
even: at 256 rows the 16-row tiles read experts 29% more often than there are experts, where the assumed spread gave 4%.

## Timing

Against the candidate, one expert layer, recorded in `exp/2026-12-29-kernel-limits-for-candidate-91` (`2026-12-28-kernel-limits-by-shape`) with 32-row tiles from 256 rows and 64-row ones from 1,024: 384 rows 27.2 > 25.2 ms,
512 31.2 > 27.0, 768 37.8 > 29.2, 1,023 43.8 > 29.7, 1,280 31.3 > 29.4. The starts here are lower again, and the table shows what that adds. "Served" in it means those starts, not the candidate's.

`tools/tile_heights.py 1` of `exp/2026-12-28-kernel-limits-next`, all in `runs/`: the experts of layer 20 of the served checkpoint, the recorded routes, all experts in memory,
caches cold, same bytes in every case. Per cent faster than the served tiles, for two texts:

| Rows | 32-row tiles | 64-row tiles | 96-row tiles |
|---:|---:|---:|---:|
| 96 | +2.8, +5.9 | | |
| 128 | +7.8, +8.4 | +7.0, +9.9 | |
| 192 | +17.3, +15.6 | +18.6, +17.6 | |
| 256 | served | +0.7, +3.5 | |
| 384 | served | +1.2, +2.3 | |
| 512 | served | +2.1, +2.8 | |
| 768 | served | +5.1, +6.8 | |
| 1,023 | served | +6.1, +11.8 | |
| 1,280 | | served | +0.8, +3.2 |
| 1,535 | | served | +4.9, +3.1 |
| 1,792 | | served | +3.4, +4.0 |
| 2,047 | | served | +3.2, +4.1 |

- At 256 rows the blocks of the first text reach from -0.9 to +2.9; at 1,280 rows from 0.0 to +3.9.
- A decode-like step of 96 rows (16 requests) reads -1.4 [-2.7, +2.5]. One Spark has 8 seats, so its decode steps have at most 48 rows and keep the 16-row tiles.
- Not timed: steps that read experts from the drive.

## Tests

This form, `45bd6f129d8`, on dgx2 on 29 December in image `spark-ds41f:exp-candidate-91-r15-locked`: `test_deepseek_v41_tilelang_moe.py`, `test_tilelang_moe_column_strips.py`, `test_deepseek_v41_expert_slots.py` and
`test_expert_pool_prefill_plan.py`, 218 passed, none failed or skipped. The tests hold the starts of two, three and four Sparks at the candidate's values.

The form on the kernel limits: on dgx1 in image `spark-ds41f:exp-candidate-91-r12`, commit `bad3672fa96`: expert kernels, slots and column strips, 236 passed, 1 skipped, none failed. The same change on the
combined one-Spark branch (`a6308e22605`): 759 passed, 1 skipped, none failed.

## What gains

Prompts, second turns and last chunks of 96 to 2,047 rows. Whole chunks of longer prompts already have 96-row tiles. The kernels are only a part of such a step, and on one Spark
most of the time before the first token goes to reading experts from the drive.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | yes, steps of 96 to 2,047 rows | kernels, and a pair of boots | nothing that is known |
| Two | no | - | its own starts are `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91`, on top of the kernel limits |
| Three and more | no, no slots there | - | nothing |

A shape that gets expert slots later takes the starts of one Spark if its experts are at least 2,048 wide (`SLOT_WIDE_INTER`).

## In an engine

`exp/2026-12-29-kernel-limits-boots`, dgx2, 29 December: the proven branch with and without three kernel branches, of which this is the only one that acts on prompts of 96 to 2,047 rows. All 67 answers at
temperature 0 the same, next turns the same to the bit. First token: 130 tokens +0.2%, 500 -0.1%, 1,000 +0.4%, 2,000 +0.2%, 4,000 0.0% (four requests each, standard error 0.1 to 0.4%), so level. The reason: 53 GB are
read from the drive before the first token at 130 tokens and 96 GB at 1,000. The gain can only show where a prompt waits less for the drive.

## For the integrator

- The change is in `tilelang/moe.py` and two test files. When the kernel limits are merged later, both change the same lines of `moe.py`: take the text of
  `exp/2026-12-29-expert-tiles-one-spark-for-candidate-91`, where the two are together.
- The two older versions, `exp/2026-12-29-expert-tiles-one-spark` and `exp/2026-12-28-one-spark-tile-starts`, stand on commits that let kernels read file pages. Do not merge those.
- The package's identifiers (`spark_ds41` in the lock and in the profiles' labels) are not updated.
