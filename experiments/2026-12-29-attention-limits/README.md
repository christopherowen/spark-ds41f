# Attention: the splitting kernel up to 8, 18 and 32 rows

**Status: timed on dgx1 and tested on this base on 29 December 2026; in an engine on one Spark level, on two and four not run.**

**Base:** `exp/2026-12-29-kernel-limits-for-candidate-91`, that is candidate-91 r16 at `3d00bb63515` with the limits of `attention-route`. The code of `sparse_mla.py` and its test is the same, byte for byte, as in
`2c7a7ae3682`, which was timed and tested. **One variable:** up to how many launched rows attention spreads a row's key
segments over the GPU (`decode`) instead of scanning them one after the other (`extend`). Both write the same bytes.

| Sparks | Heads a Spark | `decode` up to, r14 | `attention-route` | now |
|---:|---:|---:|---:|---:|
| 1 | 64 | 4 rows | 6 | **8** |
| 2 | 32 | 8 | 12 | **18** |
| 3 | 24 | 9 | 24 | 24 |
| 4 | 16 | 12 | 24 | **32** |

## Why

`attention-route` took its limits from 6, 12, 18, 24, 36 and 48 rows. Graphs are captured for 6, 8, 12, 16, 20, 24, 28, 32, 40 and more rows, and 8, 16, 20, 28 and 32 were
not timed.

**Open:** a trace shows that one request launches exactly 6 rows. No record says what three or five requests launch: 18 or 30 rows as they are, or a larger captured size. The
limits hold for either, and a boot that logs the launched rows would tell how much they matter.

Rule, as in `2026-12-28-kernel-limits-next`: a launch size takes the kernel unless one of its cases loses in every run. The first two runs left three cases open, with every
row live; four more runs were added for them.

## Results

One layer, 512 indexed keys, cold, mean per cent against `extend` or `extend_compact`, by live rows of every six launched; in brackets us a layer. Six runs, for 20 rows and for
24 heads two, for 18 and 30 rows one:

| Heads | Rows | 1 live | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | +79 (15) | +57 (13) | +15 (5) | +8 (3) | +3 (1) | +1.0 (0.4) |
| 32 | 16 | +84 (15) | +58 (13) | +47 (12) | +10 (3) | +6 (2) | +3.0 (1) |
| 32 | 18 | +83 (15) | +61 (13) | +48 (12) | +9 (3) | +4.5 (2) | +0.8 (0.3) |
| 16 | 28 | +58 (12) | +40 (10) | +33 (10) | +15 (5) | +6 (2) | +3.9 (2) |
| 16 | 30 | +59 (12) | +41 (10) | +32 (9) | +17 (6) | +4.4 (2) | +4.7 (2) |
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

This branch, `eed2b33bd10`, on dgx2 on 29 December in image `spark-ds41f:exp-candidate-91-r15-locked`: the same two files, 88 passed, 1 skipped.

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, commit `a6e0e4cedf3`: `test_deepseek_v41_tilelang.py` and `test_deepseek_v41_candidate_blocks.py`, 88 passed, 1 skipped.

The older `exp/2026-12-29-attention-limits` stands on commits that let kernels read file pages. Merge `exp/2026-12-29-attention-limits-for-candidate-91` instead.

Merging: into a branch that already has other limits, `sparse_mla.py` conflicts in the three numbers of the table above and their test. The larger number is right in each.

In an engine: `exp/2026-12-29-kernel-limits-boots`, one Spark (dgx2), 29 December, with and without three kernel branches, of which this is one: all 67 answers at temperature 0 the same, one and four requests and the first token at 130 to 4,000 tokens level.
One Spark uses only the first line of the table below, so this says nothing about two and four.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | launches of 7 and 8 rows, such as one request with copied text | kernels, a pair of boots: level | nothing |
| Two | launches of 13 to 18 rows: one request with copied text, three requests if they launch 18 | kernels | a boot with three requests |
| Three | no, the limit of `attention-route` stays | kernels | that branch's own test |
| Four | launches of 25 to 32 rows: one request with copied text, five requests if they launch 30 or 32 | kernels | the ring with five requests; `ring.sh` of `attention-route` needs that step added |
| Eight | as four; eight heads run padded in the same blocks | **nothing** | kernels with 8 heads first |
