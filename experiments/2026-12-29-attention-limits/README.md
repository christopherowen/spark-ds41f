# Attention: the splitting kernel up to 8, 16 and 32 rows

**Status: timed on dgx1 on 29 December 2026; no engine yet.**

**Base:** `e7657ca7cef` (`exp/2026-12-28-attention-route`), which moved the same limits before. **One variable:** up to how many launched rows attention spreads a row's key
segments over the GPU (`decode`) instead of scanning them one after the other (`extend`). Both write the same bytes.

| Sparks | Heads a Spark | `decode` up to, r14 | `attention-route` | now |
|---:|---:|---:|---:|---:|
| 1 | 64 | 4 rows | 6 | **8** |
| 2 | 32 | 8 | 12 | **16** |
| 3 | 24 | 9 | 24 | 24 |
| 4 | 16 | 12 | 24 | **32** |

## Why

`attention-route` took its limits from rows in multiples of six. Graphs are captured for 8, 16, 20, 28 and 32 rows, and those were not timed.

Rule, as in `2026-12-28-kernel-limits-next`: a launch size takes the kernel unless one of its cases loses in every run. The first two runs left three cases open, with every
row live; four more runs were added for them.

## Results

One layer, 512 indexed keys, cold, mean per cent against `extend` or `extend_compact`, by live rows of every six launched; in brackets us a layer. Six runs, for 20 rows and for
24 heads two:

| Heads | Rows | 1 live | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | +79 (15) | +57 (13) | +15 (5) | +8 (3) | +3 (1) | +1.0 (0.4) |
| 32 | 16 | +84 (15) | +58 (13) | +47 (12) | +10 (3) | +6 (2) | +3.0 (1) |
| 16 | 28 | +58 (12) | +40 (10) | +33 (10) | +15 (5) | +6 (2) | +3.9 (2) |
| 16 | 32 | +51 (12) | +36 (10) | +31 (9) | +7 (3) | +2 (1) | +0.6 (0.2) |
| 32 | 20 | +75 (15) | +50 (12) | +12 (4) | +5 (2) | +3 (1) | **-16 (-8)** |
| 24 | 28 | +102 (21) | +43 (13) | +31 (11) | +10 (4) | **-2 (-1)** | **-5 (-3)** |

- The last two stay as they are.
- Close cases, all rows live, single runs cold: 16 heads at 32 rows +2.7, -2.0, +1.5, +2.9, +0.6, -2.4, and with the queries in the cache -1.3 on average. 64 heads at 8 rows +2.4, -2.9,
  +2.9, +3.5, +2.8, -2.5. Such a step is one request with a full copy of text. If the 32 rows are to be left out, the number is 28.
- In recorded answers 1.9 to 2.95 of a request's six rows are live, so the left half of the table is the common one: with 38 such layers about 0.4 ms a step on four Sparks with five
  requests. An upper bound: the timing has no network and no other kernel beside it.

## Commands

The tool is on `exp/2026-12-28-kernel-limits-next`, on a node held for it:

    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl attention_pair.py 64:8 32:16,20 24:28 16:28,32     # runs 1 and 2
    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl attention_pair.py 64:8 32:16 16:28,32              # runs 3 to 6

`runs/` holds the result lines. The arm `decode` is this change; `pair` is another idea, described there. `attention-other-rows.txt` has 12, 18, 24, 30, 36 and 48 rows.

## Tests

TESTS

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | steps of 7 and 8 rows: one request with copied text | kernels | a boot; expect little |
| Two | 13 to 16 rows: three requests with few drafts, or one with copied text | kernels | a boot with three requests |
| Three | no, the limit of `attention-route` stays | kernels | that branch's own test |
| Four | 25 to 32 rows: five requests, or one with copied text | kernels | the ring with five requests; `ring.sh` of `attention-route` needs that step added |
| Eight | as four; eight heads run padded in the same blocks | **nothing** | kernels with 8 heads first |
