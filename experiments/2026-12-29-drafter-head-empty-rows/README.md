# The drafter's head: no work on rows that do not exist

Status: gains 31 to 49% of the head's time at 257 to 320 rows, 9 to 17% at 130 to 192 and 1 to 3% at 193 to 256, with the same bytes. It is the only form of the kernel. Four Sparks and more, from 26 requests at once.
Base commit: `418f9c3a353` (`exp/2026-12-29-drafter-head-two-blocks`), which stands on `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`). This branch needs both.

## What was wrong

The tile for more than 128 rows has 256 rows, in four quarters of 64. The record of `2026-12-29-drafter-head-two-blocks` showed 780 us at 256 rows and 1,292 us at 260. Two causes:

1. **Quarters without rows were loaded as zeros and multiplied like the others.** At 260 to 320 rows that is three quarters of every second block, at 130 to 192 rows one quarter of every block.
2. **Each weight tile was read twice from memory.** The blocks of the second 256 rows started after all blocks of the first, when the L2 cache had long lost the weights.

## The change

`drafter_mxfp4_lm_head_pp256_kernel` in `packages/spark_ds41/spark_ds41/tilelang/vocab.py`:

- The blocks of one weight tile start side by side: rows are the first launch axis, weight tiles the second.
- A block whose last quarter has rows is full. It runs the loop of before, but loads its first three quarters without a check for each row, because those rows exist.
- Any other block runs a second loop that leaves out loads and products of the quarters without rows.
- The block decides this once, before its loop.

## Result, 29 December, one node (dgx2), 06:01 UTC, commit `877b722a549`

Times in us a launch, `418f9c3a353` against this change, with the range of ten blocks of pairs. Trains of about 500 us, taking turns, bytes compared first: equal at all 11 sizes.

| Vocabulary on a node | Rows | Cold | Input just written | Warm |
|---:|---:|---|---|---|
| 32,320 | 130 | 663 to 589, +12.7% [+3.0, +20.6] | 606 to 525, +15.3% [+8.6, +23.4] | 592 to 505, +17.2% [+14.7, +17.6] |
| 32,320 | 160 | 691 to 621, +11.4% [+5.8, +15.1] | 624 to 541, +15.2% [+8.8, +15.9] | 612 to 525, +16.6% [+15.7, +21.5] |
| 32,320 | 190 | 714 to 645, +11.0% [+10.3, +12.2] | 645 to 567, +13.8% [+10.7, +16.0] | 633 to 553, +14.4% [+12.7, +15.6] |
| 32,320 | 195 | 724 to 714, +1.4% [-0.3, +1.7] | 654 to 641, +2.0% [+1.6, +2.3] | 647 to 628, +3.0% [-2.0, +7.6] |
| 32,320 | 225 | 753 to 741, +1.7% [-0.4, +4.4] | 678 to 664, +2.3% [+1.7, +3.0] | 669 to 655, +2.2% [-0.5, +8.0] |
| 32,320 | 256 | 775 to 763, +1.5% [-0.8, +2.6] | 705 to 690, +2.3% [+1.4, +2.7] | 704 to 687, +2.5% [-1.9, +8.3] |
| 32,320 | 260 | 1,297 to 909, +42.8% [+39.8, +48.0] | 1,216 to 848, +43.5% [+40.6, +49.7] | 1,256 to 853, +47.1% [+40.2, +48.9] |
| 32,320 | 290 | 1,299 to 921, +41.4% [+40.8, +45.7] | 1,219 to 861, +41.8% [+41.2, +45.0] | 1,292 to 870, +48.5% [+45.1, +49.7] |
| 32,320 | 320 | 1,309 to 940, +39.2% [+37.3, +48.0] | 1,235 to 882, +41.0% [+39.3, +43.7] | 1,320 to 895, +47.6% [+43.8, +49.1] |
| 16,160 | 160 | 398 to 364, +9.2% [+6.3, +11.2] | 346 to 300, +15.4% [+10.6, +17.8] | 340 to 292, +16.4% [+16.0, +16.9] |
| 16,160 | 320 | 712 to 543, +31.4% [+24.1, +41.5] | 636 to 472, +34.7% [+34.1, +35.9] | 653 to 458, +42.7% [+38.4, +51.3] |

- The old kernel against itself gave medians up to 1.1% apart.
- At 195 to 256 rows the cold ranges touch zero (-0.8 to +4.4%). With the input just written, which is how a step launches it, every block of pairs was faster.
- **A step on four Sparks:** 0.08 ms less with 32 requests (160 rows), 0.35 to 0.37 ms less with 52 to 64 (260 to 320 rows). With the two blocks an SM of the branch before: 0.21 ms and 0.61 ms. No boot has shown this yet.

Tests: 13 passed (129 to 480 rows, bit by bit against the 64-row tile).

## The way there, with what did not work

All in `runs/`, one run each.

| File | Commit | What it tried | Result |
|---|---|---|---|
| `head-wide` | `020e1bfa235` | Leave out the products inside the loop (`skip`), blocks side by side (`beside`), both | Both: +29 to +35% from 257 rows, +9 to +15% to 192 rows, but -0.6 to -2.0% at 195 to 256 |
| `head-once` | `6333caa8a46` | Decide once before the loop; leave out the loads too (`once`) or not (`products`) | `once` +36 to +45% and +11 to +17%, but -0.3 to -1.1% at 195 to 256; `products` level there and gains less elsewhere |
| `head-order` | `549ca7c1` | The two loops in another order in the code | No difference: the loss stays |
| `head-unchecked` | `d456afd5bfd` | A full block without checks for the rows that must exist | The loss becomes a gain of 1 to 2.5% |

Why the full loop lost 0.7% (5 us) in `once` although its text did not change is not known. The checks that are gone now were more work than that.

### Tiles nearer to the rows of a small step (`head-narrow`, not taken over)

Up to 128 rows a tile has 16, 32, 64 or 128 rows. A step with 8 requests has 40 rows and one with 16 has 80.

| Vocabulary on a node | Rows | Tile tried | Cold | Input just written | Warm |
|---:|---:|---:|---|---|---|
| 32,320 | 40 | 48 | +0.5% [+0.2, +4.3] | +0.4% [-3.3, +0.5] | +0.5% [-0.1, +1.0] |
| 32,320 | 80 | 80 | -0.9% [-1.1, +2.3] | +0.6% [-1.6, +1.5] | +3.2% [+3.2, +3.7] |
| 32,320 | 80 | 96 | +0.9% [+0.5, +5.7] | +0.7% [+0.5, +0.9] | +3.6% [+3.2, +7.9] |
| 43,094 | 40 | 48 | +0.4% [-0.6, +0.7] | +0.7% [+0.3, +1.0] | +1.1% [+0.2, +3.2] |
| 43,094 | 80 | 80 | +0.4% [-0.8, +4.1] | -0.4% [-0.7, -0.3] | +1.5% [+1.1, +2.9] |
| 43,094 | 80 | 96 | -0.4% [-3.7, +0.6] | -0.4% [-0.7, +0.1] | +1.2% [-1.7, +3.0] |
| 64,640 | 40 | 48 | +1.0% [+0.6, +1.0] | +0.9% [+0.6, +1.0] | +0.6% [-0.2, +1.1] |
| 64,640 | 80 | 80 | +4.4% [+3.8, +6.7] | +1.9% [+1.8, +2.4] | +1.2% [-0.1, +1.5] |
| 64,640 | 80 | 96 | +4.7% [+4.2, +4.9] | +2.0% [+1.9, +7.3] | +1.4% [+1.3, +1.6] |
| 129,280 | 40 | 48 | +0.8% [+0.4, +2.1] | +0.7% [+0.2, +0.8] | +0.3% [-0.0, +0.6] |
| 129,280 | 80 | 80 | +3.5% [+1.2, +8.6] | +1.3% [+0.9, +3.8] | +1.0% [-3.1, +2.5] |
| 129,280 | 80 | 96 | +1.6% [+1.0, +1.8] | +1.3% [+1.2, +1.6] | +1.3% [-0.3, +1.6] |

- 48 rows at 40: 0.4 to 1.0% faster. That is 2 us on four Sparks and 10 us of a step of over 100 ms on one Spark, for one more kernel to build. Left out for now; the number stands here.
- 80 or 96 rows at 80: level on three Sparks and up to 0.7% on four with the input just written. One and two Sparks have at most 40 rows.
- Tiles of 24 and 40 rows cannot be built: a tile has to be a multiple of 16 rows.
- Up to 128 rows the head is bound by reading its weights: 20, 40 and 80 rows take 427, 430 and 457 us.

## Commands

```
export AB_BLOCKS=10 BASE_COMMIT=418f9c3a353 BASE_FILES=vocab
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/head-new.jsonl 2026-12-29-drafter-head-empty-rows/head_rows.py once
$run OUT/test.txt test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k drafter
```

`head_rows.py` at a commit of the table times that commit's variants; `wide` makes its own from the text of the kernel and works only at `020e1bfa235`.

## Cluster shapes

| Shape | Seats | Most rows | Acts |
|---|---:|---:|---|
| Four to eight Sparks | 64 | 320 | from 26 requests |
| Three Sparks | 16 | 80 | never: another tile up to 128 rows |
| Two Sparks and one | 8 | 40 | never |
