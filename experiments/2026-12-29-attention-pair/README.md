# Attention: the live rows decide how the keys are scanned

**Status: not timed yet, no engine yet.** Unit tests of the same kernels on the branch without this ending, at `f44c0998005` on dgx2, 29 December 2026, 01:16:50 UTC: 112 passed, 1 skipped.

**Base:** `15c77185c31` (`exp/2026-12-29-attention-limits-for-candidate-91`). **One variable:** above the rows that `decode` serves, two kernels are launched instead of one, and the GPU picks who
scans the keys by the number of live rows. Every way writes the same bytes.

## Why

A decode step launches six rows for a request, and 2.4 to 5.6 of them were live in the reference runs. With few live rows the splitting kernel (`decode`) is 25 to 100% faster than the
scanning one (`extend`), because it uses SMs that would be idle; with most rows live it is slower. The host does not know the live rows when it launches, so `attention-limits` uses
`decode` only where it wins or ties at every number of live rows.

The first version of this pair (`fbef59fc571`, `3764fa45d8a` on `exp/2026-12-28-kernel-limits-next`) let one of two complete kernels end at once. It was not good enough: an idle
`decode` is two launches, partial sums and fold, and cost 5 to 7 us where most rows were live.

## Change

| Live rows of the launch | First kernel (`few`) | Second kernel (`many`) |
|---|---|---|
| up to the limit | splits each row's five segments over blocks and leaves partial sums | adds the partial sums up and stores the output |
| more | ends at once | scans, as `extend` does, and stores the output |

- The second kernel has one block a row and head group, 36 to 48 blocks, and never idles. So the pair is two launches either way, as many as `decode` alone.
- Both count the live rows themselves, from the same tensors.
- Rows and limits on 48 SMs, taken over from the first version: 64 heads 9 to 12 rows, up to 8 live; 32 heads 19 to 24, up to 18; 24 heads 25 to 48, up to 22; 16 heads 33 to 48,
  up to 30.

## Question and rule, written before the first run

Is the pair level where most rows are live, and does it keep the gain where few are? A launch size takes the pair if no number of live rows loses in every run, as in
`2026-12-29-attention-limits`. Where many live rows still lose, the size stays with `extend`, or the limit moves.

## What it can bring

Calculated before any run (`estimate.py`, `estimate.txt`): the live rows of each request are drawn from the recorded distribution, the layer times are those of the first version's
two kernels, and 38 layers a step have five segments. The right columns take 1.5 us for a first kernel that ends at once, which is a guess.

| Shape and load | Live rows a request | Steps where `few` works | At best, ms a step | At best | With 1.5 us |
|---|---:|---:|---:|---:|---:|
| One Spark, 2 requests, prose | 2.76 | 67% | 0.26 | 0.22% | 0.17% |
| One Spark, 2 requests, code | 3.16 | 53% | 0.20 | 0.14% | 0.09% |
| Two Sparks, 4 requests, prose | 2.42 | 96% | 0.32 | 0.58% | 0.47% |
| Two Sparks, 4 requests, code | 2.69 | 92% | 0.27 | 0.47% | 0.37% |
| Three Sparks, 8 requests, prose | 2.59 | 50% | 0.13 | 0.35% | 0.19% |
| Three Sparks, 8 requests, code | 3.16 | 17% | 0.03 | 0.08% | -0.06% |
| Four Sparks, 6 requests, prose | 2.97 | 94% | 0.28 | 0.97% | 0.77% |
| Four Sparks, 6 requests, code | 5.21 | 3% | 0.00 | 0.01% | -0.14% |
| Four Sparks, 8 requests, prose | 3.03 | 53% | 0.10 | 0.31% | 0.12% |
| Four Sparks, 8 requests, code | 5.20 | 0% | 0.00 | 0.00% | -0.14% |

- **One request gains nothing on any shape:** its six rows are already served by `decode`.
- The gain is smaller than the 25 to 100% of a kernel suggests. Attention is a small part of a step, and over several requests the live rows average out near three, where both ways
  are close.
- Two Sparks with four requests and four Sparks with six are the loads to look at. Code on four Sparks can only lose, by as much as the first kernel costs when it ends at once.

## Cluster shapes

| Shape | Acts | Measured | To test |
|---|---|---|---|
| One Spark | launches of 9 to 12 rows: two requests | nothing | timing of the layer, unit tests |
| Two | 19 to 24 rows: four requests | nothing | the same, then decode with four requests |
| Three | 25 to 48 rows: five to eight requests | nothing | the same |
| Four | 33 to 48 rows: six to eight requests | nothing | the same, then decode with six and eight requests, prose and code |
| Six and eight | 33 to 48 rows, with 16 and 8 heads | nothing | the unit tests cover 16 heads |

## Commands

On a node held for it, without an engine, about 3 minutes for each number of heads:

```
export BASE_COMMIT=de15338cd45 BASE_FILES=sparse_mla AB_BLOCKS=5
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/four.jsonl  2026-12-29-attention-pair/time_pair.py 16
$run OUT/two.jsonl   2026-12-29-attention-pair/time_pair.py 32
$run OUT/one.jsonl   2026-12-29-attention-pair/time_pair.py 64
$run OUT/three.jsonl 2026-12-29-attention-pair/time_pair.py 24
$run OUT/tests.txt test tests/kernels/attention/test_deepseek_v41_tilelang.py
```

`time_pair.py` also times the first kernel alone where it ends at once, which the table above could only guess.
