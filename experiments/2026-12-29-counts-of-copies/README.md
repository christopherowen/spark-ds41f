# What copied rows count for, kept apart

- **Date:** 2026-12-29
- **Status:** written; replayed on two recordings (simulations). Unit tests written, **not run yet. No engine has run with it.**
- **Base:** `exp/2026-12-28-prompt-victims` (50ff126b9af), which has the pair counts by row
- **One variable:** while a request copies text, the counts that choose the victims are the ones it had plus the copy's, and afterwards the ones it had

## Why

After a copy the next answers miss more experts, whatever the copy's length: four code requests directly after three copies 135 a step against 123 with nothing copied
(`../2026-12-29-copy-length`, simulated). A copy runs few experts with near certainty, 9 to 31 rows a step. Counted like an answer's rows, they outweigh everything else long after
the text has ended: an expert's use count takes hundreds of steps to fade, and the pair counts are halved only every 8,192 rows.

## What it does

A request copies when it runs more rows in a step of its answer than the drafter's own block has (`COPY_MIN_ROWS`, 9: seven drafts and one row at most without a copy). Then:

- **Pairs:** the pool works with a copy of the pair counts. The copied rows are counted there and nowhere else. When the copying ends, that table is dropped.
- **Uses:** the use counts go on with the copy's added. When it ends, they go back, and the copy's part is kept for the next copy, which often is of the same text.
- **Other requests** that run beside the copy are counted in both, so nothing of theirs is lost.
- **The end:** eight steps without such a request, a step with a prompt's rows, or an idle time.

Cost: 11.8 MB of memory for the second table (40 layers x 384 x 384 x 2 bytes) from the first copy on, copied once at the start of each copying, some 2 to 3 ms (estimated).

## What the replays say

Simulated, `runs/replay.txt`. Missing experts:

| recording, rows a step | | a copied token | a step of four code requests right after | all after the copying |
|---|---|---|---|---|
| first, 16 | as before | 15.35 | 134.7 | 64,586 |
| | **apart** | **15.25** | **125.6** | **62,517** (-3.2%) |
| first, 31 | as before | 14.12 | 133.2 | 64,344 |
| | **apart** | **14.09** | **124.9** | **62,347** (-3.1%) |
| second, 16 | as before | 15.34 | 179.7 | 66,004 |
| | **apart** | **15.25** | **167.2** | **63,637** (-3.6%) |
| second, 31 | as before | 14.10 | 177.5 | 65,725 |
| | **apart** | **14.10** | **166.3** | **63,466** (-3.4%) |

With nothing copied the four code requests of the first recording miss 122.9: about three quarters of the loss is gone, and the copy itself loses nothing.
Beside two running answers, the misses of a step in the 20 steps after the copy: 139.7 to 136.7 and 137.7 to 134.7; while it copies, no difference.
Group by group, one prose and one code request after the copies: 25.2 to 24.4 and 68.5 to 66.6 a step (first recording).

**What gets worse:** the first step of a request after the copies, its prompt. For one code request it misses 1,269 instead of 1,199 experts (second recording 1,213 and 1,161), once,
against about 2 fewer in every later step. Over all five groups the first steps miss 1.6% more (second recording 0.9%). Why was not looked at.

Other forms, all in the same file:

| form (first recording, 16 rows) | a copied token | four code after | all after |
|---|---|---|---|
| only the uses apart | 15.17 | 131.9 | 64,619 |
| only the pairs apart | 15.23 | 134.0 | 63,607 |
| no pairs counted for copied rows at all | 18.77 | 133.9 | 63,553 |
| the old uses at their old weight again, pairs apart | 15.88 | 124.5 | 62,159 |
| both, the copy's uses dropped at its end | 15.55 | 125.6 | 62,492 |
| both, the copy's uses and pairs kept for the next copy | 15.55 | 125.7 | 62,562 |

A copy needs its pairs while it runs (18.77 without), and the ones of the last copy do not help the next. The old weights brought back are 0.6% better afterwards and 3 to 4% worse
while copying.

**The replay knows which rows are copied.** The engine goes by the number of rows, so the first steps of a copy, which start with few drafts, count as an answer's.

## To do

1. Unit tests: `test_copied_rows_leave_the_counts_as_they_were`, `test_when_copied_rows_are_counted_apart`, `test_the_next_copy_begins_with_the_uses_of_the_last`
   (`packages/spark_ds41/tests/kernels/moe/test_expert_pool_optimizations.py`), with the `tests.sh` of `../2026-12-28-prompt-victims`.
2. Boots: an arm of the second round of `../2026-12-29-copy-length`, which has the client, the step log and the split of the misses. It is kept if the four code requests after
   the copies are faster in both boots and the copies are not slower.

## Cluster shapes

- **Acts on:** shapes with a slot pool and pair counts: one Spark. Two Sparks have a pool without pair counts; there only the uses would be kept apart, and today the code does nothing
  without pair counts. Three and four Sparks hold all experts: no effect.
- **Measured on:** nothing yet.
- **To test on the others:** two Sparks, if they get pair counts. `COPY_MIN_ROWS` has to stay above the drafter's block, which is 8 rows on one and two Sparks and 6 on three and four.
