# One Spark: taller expert tiles from fewer rows

Status: kernels timed and package tests passed on dgx1 on 28 December 2026; the engine still to run.

**One variable:** from how many rows a step on one Spark uses the 32-, 64- and 96-row expert tiles: 96, 192 and 1,280 instead of 256, 1,024 and 2,048.
Base commit: `bc9c20312fd` (`exp/2026-12-28-one-spark-safe-stack`). The timing ran before that, on `6ab1cdbe870` with image `spark-ds41f:exp-candidate-91-r12`.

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
- Not timed: steps that read experts from the drive, and the kernels with the `mma_throughput` setting that this stack also has.

## Tests

The package's tests of the expert kernels, the slots, the prepared kernels and the split steps ran on commit `a6308e22605` in image `spark-ds41f:exp-candidate-91-r12`:
759 passed, 1 skipped, none failed (`tests.sh`, `runs/tests.txt`).

## What gains

Prompts, second turns and last chunks of 96 to 2,047 rows. Whole chunks of longer prompts already have 96-row tiles. The kernels are only a part of such a step, so the
engine's gain is smaller than the table and still to be measured.

## For the integrator

- One commit on top of the stack's tip `bc9c20312fd`; it changes `tilelang/moe.py` and two test files. Two, three and four Sparks keep their tiles.
- The identifiers of the package (`spark_ds41` in the lock and the profiles' labels) are not updated here, because the stack has not locked its own changes either.
