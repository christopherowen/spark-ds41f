# Two Sparks: taller expert tiles from fewer rows

**Status: kernels timed on 28 December 2026, tests passed on this base on 29 December; no engine yet.**

**One variable:** from how many rows a step on two Sparks uses the 32-, 64- and 96-row expert tiles: 205, 568 and 1,280 instead of 512, 1,024 and 2,048.
Base: `exp/2026-12-29-expert-tiles-one-spark-for-candidate-91`, whose limits by rows this change also uses; below it lie the kernel limits and candidate-91 r16 at `3d00bb63515`.
The older `exp/2026-12-29-expert-tiles-two-sparks` stands on commits that let kernels read file pages. Do not merge that one.

## Why

A 16-row tile reads an expert again for every 16 routes to it. Text routes unevenly: at 256 rows recorded text needs 166 experts in 214 tiles of 16 rows, 183 of 32 or 171 of
64. From 205 rows on the output is split over the two Sparks (2 MiB, `sp_prefill.resolve_min_rows`). Such a step cannot use the one-bit kernels, which are the faster choice
below, so 205 is where taller tiles start.

## Results

One layer's kernels of a split step on dgx1, image `spark-ds41f:exp-candidate-91-r12`, all experts in memory, routes of two recorded texts, cold, same bytes. Per cent against the
served tiles, and what 40 layers save:

| Rows | 32-row tiles | 64-row tiles | 96-row tiles | Saved by the new limits |
|---:|---:|---:|---:|---:|
| 205 | +3.5, +4.4 | +4.4, +4.5 | | 9 of 239 ms |
| 256 | +4.9, +4.7 | +4.6, +6.9 | | 13 of 263 ms |
| 320 | +6.2, +5.3 | +3.7, +7.5 | | 18 of 322 ms |
| 384 | +6.6, +8.6 | +7.5, +9.1 | | 25 of 351 ms |
| 448 | +10.9, +10.2 | +13.0, +12.8 | | 37 of 381 ms |
| 511 | +14.6, +10.8 | +13.4, +13.0 | | 46 of 405 ms |
| 512 | served | +1.1, +2.3 | | |
| 640 | served | +0.1, +1.3 | | 3 of 411 ms |
| 768 | served | +3.3, +5.8 | | 19 of 434 ms |
| 1,023 | served | +4.3, +5.8 | | 23 of 483 ms |
| 1,280 | -3.6, -6.2 | served | 0.0, +0.5 | 1 of 482 ms |
| 1,535 | -6.7, -7.6 | served | +3.9, +5.5 | 23 of 507 ms |
| 2,047 | | served | +2.5, +2.8 | 14 of 555 ms |

- Decode steps stay as they are: two Sparks' decode steps have fewer than 205 rows.
- **Not measured:** steps that read experts from the drive, and the exchange between the two Sparks, which this change does not touch.

## 64-row tiles earlier?

Below 512 rows 32-row and 64-row tiles are close, but each was timed against the 16-row ones. So they were compared directly, with 205, 768 and 1,280 as the base (`53f0ebdcbd9`).
Rule, written before it: the 64-row tiles start at the lowest timed row count from which on they are faster than the 32-row ones on both texts in both runs.

64-row against 32-row tiles, per cent, both texts in run 1, then in run 2 (`runs/two-1.txt`, `runs/two-2.txt`). The control is the 32-row arm against itself:

| Rows | 64-row tiles | Control |
|---:|---|---|
| 205 | -0.9, +1.6, -0.4, -0.2 | +1.5, +1.1, +2.5, +0.4 |
| 256 | -1.2, +1.3, +1.8, -0.4 | -0.3, +1.4, -1.0, -1.0 |
| 320 | -1.4, -1.0, 0.0, +1.1 | +1.2, -0.2, -0.8, -0.8 |
| 384 | +0.6, +2.3, +0.5, +0.8 | +1.0, -1.1, -0.7, 0.0 |
| 448 | -0.1, +1.9, +1.8, +1.3 | +0.1, +0.6, -1.3, -0.1 |
| 511 | +0.3, +1.9, -0.5, +1.5 | -0.1, -0.1, -0.3, -0.7 |
| 568 | **+2.3, +1.0, +3.8, +1.8** | +1.7, -0.7, +0.5, +1.2 |
| 640 | **+1.9, +2.2, +1.4, +2.8** | -0.9, -0.4, +2.1, -0.2 |
| 704 | **+4.7, +3.9, +1.7, +2.2** | +0.8, +0.4, +0.7, +0.3 |
| 767 | **+6.5, +2.9, +2.2, +2.8** | +0.8, +1.2, +0.2, -0.8 |

By the rule they start at 568 rows. The same runs confirm the other two limits: with 16-row tiles the kernels are 3 to 13% slower from 205 to 511 rows, and at 1,280 rows
64-row tiles are 0.7 to 2.7% slower than 96-row ones.

## Commands

The timing tool is on `exp/2026-12-28-kernel-limits-next`; the table ran at `ebe4dc34684`, on a node held for it:

    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl deferred.py 2

## Tests

This branch, `59a210b3f49`, on dgx2 on 29 December in image `spark-ds41f:exp-candidate-91-r15-locked`: expert kernels, column strips, slots and pool, 239 passed in two runs. Ten tests of the drive reader had failed
before because the container did not allow io_uring; with `--security-opt seccomp=unconfined` they pass.

Before the merge, on dgx1 in image `spark-ds41f:exp-candidate-91-r12`:

- With the 64-row tiles from 768 rows (`53f0ebdcbd9`): expert kernels, slots, pool, router, prepared kernels and split steps, 797 passed, 1 skipped.
- From 568 rows (`7ff2b194177`): column strips and slots 87 passed, 1 skipped; of the expert kernels' file 148 passed and 1 failed, a test that still named 768.
- With that test corrected (`94477b870e1`): the expert kernels' file, 149 passed.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, it has limits of its own on the branch below this one | - | nothing |
| Two | yes, steps of 205 to 2,047 rows | kernels only | a boot: first token at 256, 512, 1,000 and 2,000 tokens, second turns, answers compared |
| Three and more | no, no slots there | - | nothing |

A shape that gets expert slots later and has experts less than 2,048 wide takes these limits. They must be timed again if its output is split from another row count on.
