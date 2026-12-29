# The output projection of a prompt: is the 128-row tile the fastest?

**Status: timed on 29 December 2026. In split prompts (two Sparks and more) the 64-row tile now serves up to 192 rows of a Spark's share instead of 128: 1.4 to 3.0% faster there, 3 to 6 us a layer, same bytes. On one Spark no other tile
is faster at any row count: closed there.** Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`).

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

## Result

29 December, image `candidate-91-r15-locked` on dgx2 (run 1, 05:33 UTC) and `candidate-91-r12` on dgx1 (runs 2 and 3, 06:11 UTC), weights and inputs from memory, five blocks of pairs. Per cent against the 128-row tile, positive is faster. Every launch wrote the same bytes.

**Split prompts, rows of one Spark's share.** One number a run; run 1 had fewer row counts. The served kernel was the 64-row tile up to 128 rows and the 128-row tile above.

| Rows | 128-row tile, us | 64-row tile | 96-row tile | 128-row tile against itself |
|---:|---:|---|---|---|
| 32 | 188 | +3.3, +2.9 | +2.5, +2.2 | +0.1, -0.1 |
| 48 | 195 | +3.7, +3.6 | +2.9, +2.8 | +0.1, -0.1 |
| 64 | 196 | +4.7, +3.6, +2.9 | +3.8, +2.7, +2.5 | +0.1, +0.0, -0.1 |
| 80 | 195 | +3.0, +3.4 | +2.7, +3.1 | +0.0, -0.0 |
| 96 | 196 | +2.5, +2.4 | +2.8, +2.7 | +0.0, +0.1 |
| 97 | 198 | +2.5, +3.7 | +1.3, +2.5 | -0.1, -0.1 |
| 112 | 203 | +2.3, +2.3 | +1.6, +1.4 | -0.1, +0.3 |
| 128 | 208 | +4.2, +3.1, +3.4 | +4.6, +2.4, +2.7 | +0.1, +0.1, -0.2 |
| 130 | 205 | **+2.8, +2.7, +3.0** | +4.0, +2.2, +1.6 | -0.0, -0.2, +0.0 |
| 144 | 219 | **+1.7, +2.4** | +1.2, +1.6 | -0.3, +0.2 |
| 160 | 223 | **+1.8, +2.2** | +1.5, +2.0 | +0.0, +0.1 |
| 176 | 226 | **+2.3, +2.1** | +1.4, +1.4 | +0.2, -0.2 |
| 192 | 227 | **+2.5, +2.2, +1.4** | +2.6, +2.2, +1.0 | +0.2, +0.0, +0.1 |
| 208 | 232 | -5.2, -4.5 | +2.0, +1.7 | -0.0, -0.2 |
| 224 | 236 | -4.6, -4.3 | +1.4, +1.2 | -0.1, -0.1 |
| 240 | 239 | -5.2, -5.4 | +1.6, +1.2 | -0.5, -0.2 |
| 256 | 241 | -4.8, -4.7, -4.8 | +0.8, +1.9, +1.0 | +0.1, -0.1, +0.1 |
| 288 | 248 | -5.2, -4.3 | +1.0, +1.9 | -0.2, +0.1 |
| 320 | 257 | -4.5, -4.1 | -7.7, -7.8 | +0.1, -0.3 |
| 384 | 274 | -4.0 | -5.8 | -0.2 |
| 512 | 325 | -5.3 | +4.5 | -0.2 |
| 768 | 389 | -16.1 | -4.0 | -1.7 |
| 1024 | 517 | -16.9 | -8.0 | -0.2 |
| 2048 | 923 | -18.6 | -11.7 | +0.5 |
| 4096 | 1746 | -20.2 | -12.0 | +0.0 |
| 8192 | 3461 | -19.8 | -11.8 | +0.1 |

**One Spark, weights in tiles, one run:**

| Rows | Served, us | 64-row tile | 96-row tile |
|---:|---:|---:|---:|
| 130 | 197 | -3.1 | -2.4 |
| 192 | 229 | -5.0 | -0.7 |
| 256 | 251 | -10.9 | -1.5 |
| 384 | 282 | -14.4 | -11.4 |
| 512 | 312 | -18.4 | -7.8 |
| 768 | 388 | -22.3 | -11.6 |
| 1,024 | 471 | -28.9 | -19.6 |
| 2,048 | 881 | -24.5 | -17.1 |
| 4,096 | 1,740 | -23.1 | -14.2 |
| 8,192 | 3,515 | -20.6 | -11.3 |
| 16,384 | 6,970 | -20.3 | -10.1 |

1. **The limit of 128 rows was too low.** The 64-row tile wins at every timed count up to 192 and loses from 208 on. The limit is now 192 (`_SP_WO_A_SMALL_ROWS` in `wo.py`). No kernel is added.
   Two of the 12 values between 130 and 192 rows have a block of pairs that lost (both at 130 rows, by 0.5 and 0.9%); the other ten have none.
2. **Why the edge is there, calculated:** eight groups of 1,024 columns make 64 blocks for each row of tiles. Three rows of tiles are 192 blocks, four full rounds on 48 SMs; with a fourth the last round is a third full. For the 64-row tile that happens above 192 rows, for the
   96-row tile above 288, which is where each of them drops, by 7 and 9 points.
3. **Left over:** from 193 to 288 rows the 96-row tile is 0.8 to 2.0% faster (2 to 5 us). That needs a third kernel at the start of every engine, so it is not built. Used alone for everything up to 288 rows it would be 0.4 to 1.0 points slower than the 64-row tile up to 64 rows.

**What the change brings, calculated:** 3 to 6 us for each of layers 0 to 19, about 0.1 ms of the first token (layers 20 to 39 see only a prompt's last 128 rows; an earlier version counted all 40), for prompts whose uncached part has 257 to 384 rows on two Sparks, 385 to 576 on three and 513 to 768 on four. No boot.

## Test

`test_sp_full_heads_wo_matches_native_tilelang_project_sp_on_sm12x` compares the split path with the path of decode steps, bit by bit, for 2, 3, 4 and 8 Sparks. New are shares of 192 and 193 rows, the two sides of the new limit. On dgx1, 06:16 to 06:17 UTC, commit `cad4e6c7c46`: 15 passed, none failed (83 other tests of the file left out).

## What it can bring

**The row that decides on one Spark is 2,048:** its attention works in pieces of 2,048 rows, so a full chunk has 16 launches a layer, not one, as this record first said. In the 120,000-token prompt
the kernel runs 1,246 times and takes 1.07 of 38.2 s. If a tile were 10% faster at 2,048 rows, that is 0.11 s of this prompt, 0.3%. Nothing there waits for the drive, so it counts whole.

## Cluster shapes

| Shape | Acts |
|---|---|
| One Spark | no: nothing changes |
| Two to four Sparks | split prompts with 129 to 192 rows for each Spark's share |
| Eight | the same kernels and limit; not timed there |
| Shapes whose Sparks hold no multiple of 128 columns a group | the same limit, against a 96-row tile that they serve above it; not timed with their widths |

## Commands

```
export BASE_COMMIT=de15338cd45 BASE_FILES=gemm AB_BLOCKS=5
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/one.jsonl   2026-12-29-output-projection-tiles/wo_a_tiles.py one
$run OUT/split.jsonl 2026-12-29-output-projection-tiles/wo_a_tiles.py split
```
