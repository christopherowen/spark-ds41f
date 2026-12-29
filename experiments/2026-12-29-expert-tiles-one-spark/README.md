# One Spark: taller expert tiles from fewer rows

**Status: the kernels are faster by their own timing; in an engine on one Spark answers equal, speed level (29 December 2026). For the candidate the same change exists without the kernel limits:
`exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`. Merge one of the two, not both.**

**One variable:** from how many rows a step on one Spark uses the 32-, 64- and 96-row expert tiles: 96, 192 and 1,280 instead of 256, 1,024 and 2,048.
Base: `exp/2026-12-29-kernel-limits-for-candidate-91`, that is candidate-91 r16 at `3d00bb63515` with the slot tiles' limits that this change moves. The change was made on
`3474b662da9`; `moe.py` differs from the one timed there only by a newer repair of the candidate (`Weights` without `__restrict__`).
The timing ran on `6ab1cdbe870` with image `spark-ds41f:exp-candidate-91-r12`.

## Why

A 16-row tile reads an expert again for every 16 routes to it. The earlier limits assumed an even spread of the routes. In 26 recorded answers the routes are far less
even: at 256 rows the 16-row tiles read experts 29% more often than there are experts, where the assumed spread gave 4%.

## Timing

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

On this base the tests ran as a part of `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91`, which contains this branch: 239 passed.

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, commit `bad3672fa96`: expert kernels, slots and column strips, 236 passed, 1 skipped, none failed.

The same change on the combined one-Spark branch (`a6308e22605`): expert kernels, slots, prepared kernels and split steps, 759 passed, 1 skipped, none failed
(`exp/2026-12-28-one-spark-tile-starts`, `runs/tests.txt` there).

## What gains

Prompts, second turns and last chunks of 96 to 2,047 rows. Whole chunks of longer prompts already have 96-row tiles. The kernels are only a part of such a step, so the
engine's gain is smaller than the table and still to be measured.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | yes, steps of 96 to 2,047 rows | kernels, and a pair of boots | nothing that is known |
| Two | no | - | its own limits are `exp/2026-12-29-expert-tiles-two-sparks`, which builds on this branch |
| Three and more | no, no slots there | - | nothing |

A shape that gets expert slots later takes the limits of one Spark if its experts are at least 2,048 wide (`SLOT_WIDE_INTER`), otherwise those of two.

## In an engine

`exp/2026-12-29-kernel-limits-boots`, one Spark (dgx2), 29 December, with and without three kernel branches, of which this is one: all 67 answers at temperature 0 the same, one and four requests and the first token at 130 to 4,000 tokens level.
Before the first token most of the time goes to reading experts from the drive.

## For the integrator

- The change is in `tilelang/moe.py` and two test files. It needs `exp/2026-12-29-kernel-limits-for-candidate-91`, which is in this branch.
- The two older versions, `exp/2026-12-29-expert-tiles-one-spark` and `exp/2026-12-28-one-spark-tile-starts`, stand on commits that let kernels read file pages. Do not merge those.
- The package's identifiers (`spark_ds41` in the lock and in the profiles' labels) are not updated.
