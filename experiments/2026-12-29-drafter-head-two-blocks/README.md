# The drafter's head from 129 rows: two blocks an SM

Status: gains 12 to 22% of the head's time at every row count timed, with the same bytes, and is now the only form of the kernel. Four Sparks and more, from 26 requests at once.
Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`), whose head kernel no longer reads past its last row. This branch needs that one (see "What an integrator must know").

## One variable

`T.annotate_min_blocks_per_sm(2)` in `drafter_mxfp4_lm_head_pp256_kernel`: the compiler may use only as many registers as let two blocks run on an SM. The timing ran on commit `7866202c9ce`, where this was a parameter; the parameter is gone since.

## Question and rule, before the first run

On 28 December (`2026-12-28-compiler-pragmas`) two blocks were 10 to 17% faster at 240 to 480 rows, 0.9 to 1.9 ms a launch, and between -5.3 and +7.2% at 130 and 160 rows. They were dropped because 32 requests with 5 drafts are 160 rows.
Four Sparks have 64 seats, so up to 320 rows. The head has since got a repair for its padding rows, which is work the old timing did not have.

1. Is two still faster from some number of rows on, and is that number the same cold, served and warm?
2. The rule: two blocks from the lowest row count from which every larger one timed is faster in all three states and outside what the control shows; one block below it. The number of rows is known when the kernel is launched, so the code chooses.
3. The bytes must be equal. If no such row count exists the kernel stays as it is.

## Result, 29 December, one node (dgx2), 05:42 UTC

Times in us a launch, one block to two, and the change with the range of the middle half of the pairs. Trains of about 500 us, the two forms taking turns, compared bit by bit first: the same bytes at all 16 sizes.

| Vocabulary on a node | Rows | Cold | Input just written | Warm |
|---:|---:|---|---|---|
| 32,320 | 130 | 803 to 668, +20.6% [+16.8, +21.0] | 735 to 605, +21.8% [+21.2, +24.6] | 698 to 593, +17.8% [+17.6, +23.9] |
| 32,320 | 160 | 829 to 688, +22.1% [+20.0, +22.8] | 750 to 625, +20.0% [+19.7, +20.2] | 711 to 612, +16.1% [+15.6, +19.6] |
| 32,320 | 175 | 834 to 699, +19.2% [+19.0, +19.5] | 756 to 636, +18.8% [+18.6, +19.1] | 738 to 628, +17.5% [+15.5, +23.8] |
| 32,320 | 192 | 941 to 770, +20.9% [+12.9, +32.0] | 1,018 to 845, +18.8% [+6.2, +27.5] | 724 to 638, +13.9% [+12.5, +16.6] |
| 32,320 | 200 | 860 to 728, +18.1% [+16.6, +18.4] | 782 to 657, +18.8% [+17.7, +22.4] | 749 to 650, +15.2% [+14.5, +27.2] |
| 32,320 | 208 | 871 to 738, +18.1% [+16.6, +21.5] | 784 to 667, +18.0% [+14.2, +21.1] | 766 to 659, +16.3% [+16.1, +16.4] |
| 32,320 | 224 | 880 to 755, +16.7% [+16.0, +19.4] | 801 to 681, +17.5% [+16.1, +17.8] | 767 to 674, +13.8% [+13.5, +18.7] |
| 32,320 | 240 | 889 to 765, +15.8% [+12.3, +18.1] | 795 to 692, +15.0% [+14.7, +17.5] | 778 to 683, +13.9% [+13.6, +14.1] |
| 32,320 | 256 | 900 to 780, +15.8% [+15.1, +16.9] | 819 to 710, +15.3% [+15.2, +15.6] | 811 to 708, +14.3% [+14.2, +14.9] |
| 32,320 | 260 | 1,549 to 1,292, +19.9% [+19.4, +20.4] | 1,464 to 1,215, +20.4% [+19.0, +20.6] | 1,457 to 1,233, +18.5% [+15.8, +21.6] |
| 32,320 | 280 | 1,574 to 1,301, +20.6% [+17.6, +30.1] | 1,472 to 1,217, +20.9% [+19.0, +21.1] | 1,491 to 1,243, +19.9% [+18.8, +21.0] |
| 32,320 | 320 | 1,569 to 1,309, +19.9% [+18.9, +24.5] | 1,489 to 1,230, +21.5% [+20.8, +23.6] | 1,486 to 1,279, +15.9% [+15.3, +17.6] |
| 16,160 | 130 | 458 to 377, +22.4% [+21.3, +24.4] | 400 to 333, +20.0% [+19.6, +20.2] | 380 to 329, +15.6% [+14.3, +28.5] |
| 16,160 | 160 | 469 to 394, +19.4% [+19.0, +20.3] | 409 to 345, +18.9% [+18.6, +21.6] | 391 to 341, +14.5% [+13.8, +14.8] |
| 16,160 | 240 | 535 to 446, +19.3% [+14.9, +27.2] | 433 to 376, +15.2% [+14.4, +16.3] | 416 to 370, +12.3% [+7.7, +19.3] |
| 16,160 | 320 | 824 to 701, +17.5% [+17.1, +17.7] | 743 to 637, +16.5% [+13.1, +19.1] | 724 to 631, +14.8% [+14.4, +15.0] |

One block against itself gave medians up to 0.8% apart. All 16 sizes were timed once; none lost.

- **Why:** the kernel took 168 registers a thread, so only one block of 256 threads fitted on an SM although shared memory has room for more. With two it takes 127, spills nothing, and one block computes while the other waits for its weights.
- **The rule:** the lowest row count timed, 130, already wins in all three states, and the kernel is only built for more than 128 rows. So there is nothing to choose by rows, and the kernel has one form.
- **What it brings:** 0.13 to 0.27 ms a step on four Sparks from 26 requests (130 rows) on, 0.07 to 0.12 ms on eight.
- **Against 28 December:** there it was -5.3 to +7.2% at 130 and 160 rows. That was before the repair of the padding rows, when all blocks read the last row for each missing one; the wait for that one line hid the gain. The two changes help each other.
- **Seen in the table:** from 257 rows on, the time doubles (780 to 1,292 us from 256 to 260 rows), because a second row of blocks reads all weights again and multiplies 192 to 255 empty rows. That is the next change, `exp/2026-12-29-drafter-head-empty-rows`.

Tests: 8 passed at `7866202c9ce` (one and two blocks against the 64-row tile at 130 to 320 rows, bit by bit). The test at the tip compares the one form that is left.

## What an integrator must know

- Merge `exp/2026-12-29-kernel-limits-for-candidate-91` first or together with it. Without the padding repair the gain at 130 and 160 rows is not shown.
- It is a new kernel for the kernel cache, one a shape, built at the first start.

## Cluster shapes

| Shape | Seats | Most rows | Acts |
|---|---:|---:|---|
| Four to eight Sparks | 64 | 320 | from 26 requests |
| Three Sparks | 16 | 80 | never: another tile below 129 rows |
| Two Sparks and one | 8 | 40 | never |

## Commands

At `7866202c9ce`, whose kernel still has the parameter that `head_blocks.py` sets. Output: `runs/`.

```
export BASE_COMMIT=de15338cd45 BASE_FILES=vocab
experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh OUT/head.jsonl 2026-12-29-drafter-head-two-blocks/head_blocks.py
experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh OUT/test.txt test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k drafter
```
