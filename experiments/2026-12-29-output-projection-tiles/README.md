# The output projection of a prompt: is the 128-row tile the fastest?

Status: open, nothing has run. Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`). No source is changed before the timing.

## How it came up

The list of dropped findings held this one: with the `mma_throughput` directive the grouped 8-bit projection gains 1.6 to 3.1% from 1,024 rows on and loses up to 1% below (`2026-12-28-mma-throughput`). Its kernel is
`mxfp8_grouped_cast_tall` with 64-row tiles, and the code uses it **only up to 128 rows of a split prompt** (`wo.py`, `sp_full_a_kernel_small`). So the gain is at rows where it is never launched, and the directive stays off.

The same table shows that this kernel takes 2.31 ms for 4,096 rows. The kernel that is served there, with 128-row tiles, was never timed beside it; the comment in `wo.py` names 2.58 ms for an older form of it at 4,048 rows.
A trace of a 120,000-token prompt on one Spark (`2026-12-29-room-in-prompt-kernels`) has the served launch at about 0.87 ms for 2,048 rows, so about 1.74 ms for 4,096. By that the 64-row tile
probably loses on one Spark. The two numbers come from different runs, and the 2.31 ms from weights stored in rows, not tiles; the timing decides.
The two would also have to change over at the right number of rows: the limit of 128 is the height of the tile, not a measured one.

## One variable

The tile of WO-A's kernel by rows. All tiles add the same four parts in the same order, so the bytes are equal.

## Question and rule, before the first run

1. At which rows is the 64- or the 96-row tile faster than the served 128-row one, on one Spark (weights in tiles, a whole chunk) and in a split prompt (rows of one Spark's share)?
2. A tile is used for every range of rows where it wins at each timed count, outside what the served kernel shows against itself, and with equal bytes. The rows are known when the kernel is launched.
3. If it nowhere wins, the served tile stays and this is closed.

## What it can bring

**The row that decides on one Spark is 2,048:** its attention works in pieces of 2,048 rows, so a full chunk has 16 launches a layer, not one, as this record first said. In the 120,000-token prompt
the kernel runs 1,246 times and takes 1.07 of 38.2 s. If a tile were 10% faster at 2,048 rows, that is 0.11 s of this prompt, 0.3%. Nothing there waits for the drive, so it counts whole.

## Cluster shapes

| Shape | Acts |
|---|---|
| One Spark | every prompt chunk above 128 rows, in pieces of up to 2,048 rows |
| Two to four Sparks | split prompts, by the rows of one Spark's share |

## Commands

```
export BASE_COMMIT=de15338cd45 BASE_FILES=gemm AB_BLOCKS=5
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/one.jsonl   2026-12-29-output-projection-tiles/wo_a_tiles.py one
$run OUT/split.jsonl 2026-12-29-output-projection-tiles/wo_a_tiles.py split
```
