# Attention on the split route up to 24 rows, on the ring

Status: written; no engine has run it.

Base commit when written: `22cf6915478` (`exp/2026-12-28-one-spark-gains`). In this branch the change comes with `exp/2026-12-29-kernel-limits-for-candidate-91`. `ring.sh` and its two profiles are of r14: take
`tp4.json` of candidate-91 for a run on r16. The one variable: the row counts up to which attention takes the decode kernel, which spreads a row's key
segments over the GPU, instead of the kernel that scans them one after the other. All answers must stay the same bytes; both kernels write the same bits.

| Sparks | Heads a Spark | Decode kernel up to, before | now | Requests that this touches (6 rows each) |
|---:|---:|---:|---:|---|
| 1 | 64 | 4 rows | 6 | 1 |
| 2 | 32 | 8 | 12 | 2 |
| 3 | 24 | 9 | 24 | 2 to 4 |
| 4 | 16 | 12 | 24 | 3 and 4 |

## What the kernels say

Timed without an engine in `2026-12-28-kernel-limits-by-shape` (branch `exp/2026-12-28-kernel-limits-by-shape`), 512 indexed keys, us a layer, scan against decode:

| Heads, rows | 1 live row a request | 2 | 3 | 6 |
|---|---:|---:|---:|---:|
| 24, 12 | 45.2, 16.7 | 45.7, 18.5 | 46.0, 20.4 | 47.2, 34.1 |
| 24, 24 | 45.6, 18.4 | 46.2, 21.6 | 51.6, 36.6 | 49.6, 50.5 |
| 16, 18 | | | 38.7, 26.0 | 41.3, 30.6 |
| 16, 24 | | 38.4, 24.4 | 39.5, 27.0 | 42.3, 39.2 |

With 40 layers that is 0.4 to 0.6 ms a step on four Sparks with three and four requests, and about 1 ms on three Sparks with two. An upper bound: the timing has no
network and no other kernel beside it.

## Question and rule, before the first run

Does the ring decode faster with three and four requests, and is everything else level? Two boots with and two without, in the order before, with, with, before.
A gain counts if both boots with it beat both without it at the row counts it touches. One, two and eight or more requests launch the same kernels as before and show the spread.
Time to first token, prefill and decode are read apart. Every answer at temperature 0 must be the same bytes.

## Commands

`ring.sh` on the ring's head; its first lines hold the command. It takes about 70 minutes. `ring-before.json` has the same content as the profile without the change in
`2026-12-28-weights-in-the-l2`, and `ring-suite.json` the same steps, so if both run in one window two boots without a change serve both.

## Results

None yet.
