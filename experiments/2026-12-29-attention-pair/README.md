# Attention: the live rows decide how the keys are scanned

**Status: timed twice on 29 December 2026. The pair is not taken over: it loses 2 to 9% wherever most rows are live, and from 36 rows on four Sparks also with few index keys. The splitting kernel alone gains, weighed by the
recorded live rows, at 12 rows on one Spark, 24 on two and 30 and 36 on three, in both runs; it is not built in, because steps with nearly all rows live get slower, and that needs a decision (second question).** Unit tests of the
same kernels on the branch without this ending, at `f44c0998005` on dgx2, 01:16:50 UTC: 112 passed, 1 skipped.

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

## Result

29 December, dgx2, image `candidate-91-r15-locked`, one run of five blocks, queries, keys and tables from memory. Per cent against the served kernel, in brackets us a layer; positive is faster. Every case wrote the same bytes. `runs/heads-*.txt` also has
the times with the queries in the cache, which say the same.

The pair:

| Sparks | Rows | Indexed keys | 1 live | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One | 12 | 512 | +57 (+12.0) | +45 (+10.7) | +2 (+0.6) | -4 (-1.4) | -6 (-2.6) | -6 (-2.5) |
| One | 12 | 100 | +4 (+0.7) | +1 (+0.3) | -1 (-0.2) | -3 (-0.6) | -9 (-2.4) | -8 (-2.3) |
| Two | 24 | 512 | +56 (+12.1) | +39 (+9.9) | -5 (-1.9) | -2 (-0.8) | -6 (-2.4) | -5 (-2.4) |
| Two | 24 | 100 | +5 (+0.9) | +5 (+0.9) | +1 (+0.2) | -2 (-0.4) | -8 (-2.4) | -8 (-2.3) |
| Three | 30 | 512 | +71 (+17.2) | +22 (+7.8) | +18 (+7.0) | -2 (-1.1) | -5 (-2.5) | -5 (-2.7) |
| Three | 30 | 100 | +9 (+1.7) | +4 (+0.9) | +1 (+0.4) | -3 (-0.9) | -8 (-2.4) | -7 (-2.4) |
| Three | 36 | 512 | +64 (+16.3) | +15 (+5.8) | +7 (+2.9) | -5 (-2.6) | -5 (-2.7) | -5 (-2.7) |
| Three | 36 | 100 | +8 (+1.6) | +2 (+0.4) | -2 (-0.5) | -8 (-2.5) | -7 (-2.5) | -7 (-2.6) |
| Three | 48 | 512 | +56 (+15.3) | +13 (+5.1) | -6 (-3.4) | -5 (-2.8) | -5 (-3.1) | -5 (-2.9) |
| Three | 48 | 100 | +5 (+1.0) | -0 (-0.0) | -9 (-2.8) | -8 (-2.8) | -8 (-3.0) | -7 (-2.6) |
| Four | 36 | 512 | +37 (+9.1) | +28 (+7.8) | +19 (+6.1) | -3 (-1.2) | -6 (-2.7) | -6 (-2.9) |
| Four | 36 | 100 | -8 (-1.6) | -7 (-1.7) | -8 (-1.9) | -8 (-2.3) | -8 (-2.4) | -8 (-2.4) |
| Four | 42 | 512 | +33 (+8.4) | +21 (+6.3) | -0 (-0.1) | -6 (-2.6) | -6 (-2.8) | -6 (-2.9) |
| Four | 42 | 100 | -7 (-1.5) | -8 (-1.9) | -6 (-1.6) | -7 (-2.1) | -8 (-2.5) | -8 (-2.5) |
| Four | 48 | 512 | +34 (+8.7) | +19 (+5.9) | -2 (-0.9) | -6 (-2.6) | -6 (-3.0) | -6 (-2.8) |
| Four | 48 | 100 | -7 (-1.6) | -6 (-1.6) | -8 (-2.2) | -8 (-2.4) | -8 (-2.5) | -8 (-2.6) |

The splitting kernel alone (`decode`), for every number of live rows:

| Sparks | Rows | Indexed keys | 1 live | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One | 12 | 512 | +87 (+15.6) | +64 (+13.3) | +10 (+3.2) | +6 (+2.0) | -23 (-11.1) | -28 (-15.3) |
| One | 12 | 100 | +16 (+2.6) | +12 (+2.1) | +11 (+2.1) | +8 (+1.6) | +5 (+1.1) | +4 (+1.0) |
| Two | 24 | 512 | +82 (+15.1) | +57 (+12.9) | +2 (+0.7) | +7 (+2.7) | -23 (-12.1) | -33 (-21.3) |
| Two | 24 | 100 | +15 (+2.4) | +14 (+2.6) | +11 (+2.3) | +7 (+1.7) | +3 (+0.7) | +1 (+0.2) |
| Three | 30 | 512 | +112 (+21.8) | +44 (+13.3) | +33 (+11.2) | +11 (+4.6) | -3 (-1.5) | -18 (-11.4) |
| Three | 30 | 100 | +33 (+5.3) | +23 (+4.2) | +17 (+3.6) | +11 (+2.7) | -9 (-3.0) | -11 (-3.6) |
| Three | 36 | 512 | +104 (+21.2) | +37 (+11.7) | +20 (+7.6) | -3 (-1.4) | -22 (-14.5) | -29 (-21.8) |
| Three | 36 | 100 | +31 (+5.1) | +18 (+3.6) | +10 (+2.5) | +5 (+1.4) | -9 (-3.2) | -11 (-4.0) |
| Three | 48 | 512 | +76 (+18.3) | +31 (+10.5) | +5 (+2.5) | -26 (-18.1) | -40 (-37.4) | -45 (-48.6) |
| Three | 48 | 100 | +21 (+3.9) | +9 (+2.1) | +3 (+0.8) | -10 (-3.5) | -11 (-4.4) | -13 (-5.5) |
| Four | 36 | 512 | +56 (+11.9) | +40 (+10.1) | +32 (+9.3) | +7 (+2.6) | +1 (+0.4) | -12 (-5.8) |
| Four | 36 | 100 | +3 (+0.5) | +2 (+0.4) | +1 (+0.3) | -0 (-0.0) | -0 (-0.0) | -2 (-0.7) |
| Four | 42 | 512 | +50 (+11.3) | +35 (+9.5) | +10 (+3.9) | +3 (+1.3) | +3 (+1.4) | -14 (-7.4) |
| Four | 42 | 100 | +2 (+0.4) | +1 (+0.3) | +1 (+0.4) | +1 (+0.1) | -2 (-0.4) | -3 (-0.9) |
| Four | 48 | 512 | +48 (+11.1) | +31 (+8.8) | +6 (+2.3) | +1 (+0.6) | -14 (-7.2) | -21 (-13.0) |
| Four | 48 | 100 | +1 (+0.2) | +1 (+0.3) | +0 (+0.1) | -2 (-0.6) | -2 (-0.7) | -6 (-1.9) |

1. **By the rule the pair is out at every size:** some number of live rows loses at each. The first kernel costs 0.9 to 1.6 us alone when it ends at once, but the launch is 2.3 to 3.1 us slower with it.
2. **It also gives away part of the gain.** With one or two live rows of six it is 2 to 6 us slower than the splitting kernel alone.
3. **With 100 index keys it has next to nothing to win** and on four Sparks it always loses.

Weighed by the recorded live rows (`weigh.py`; positive is faster):

| Sparks and load | Live rows a request | Arm | 512 keys, us a layer | of a step | 100 keys, us a layer | of a step |
|---|---:|---|---:|---:|---:|---:|
| One, 2 requests, prose | 2.76 | `pair` | +4.8 | +0.15% | -0.2 | -0.01% |
| One, 2 requests, prose | 2.76 | `decode` | +6.7 | +0.21% | +2.0 | +0.06% |
| One, 2 requests, code | 3.16 | `pair` | +3.1 | +0.08% | -0.4 | -0.01% |
| One, 2 requests, code | 3.16 | `decode` | +4.2 | +0.11% | +1.9 | +0.05% |
| Two, 4 requests, prose | 2.42 | `pair` | +5.2 | +0.35% | +0.5 | +0.04% |
| Two, 4 requests, prose | 2.42 | `decode` | +7.9 | +0.54% | +2.4 | +0.16% |
| Two, 4 requests, code | 2.69 | `pair` | +3.6 | +0.24% | +0.4 | +0.03% |
| Two, 4 requests, code | 2.69 | `decode` | +6.2 | +0.42% | +2.3 | +0.16% |
| Three, 5 requests, prose | 2.59 | `pair` | +7.0 | +0.81% | +0.5 | +0.06% |
| Three, 5 requests, prose | 2.59 | `decode` | +11.9 | +1.37% | +3.8 | +0.44% |
| Three, 5 requests, code | 3.16 | `pair` | +4.5 | +0.48% | -0.0 | -0.00% |
| Three, 5 requests, code | 3.16 | `decode` | +9.2 | +0.98% | +3.1 | +0.33% |
| Three, 6 requests, prose | 2.59 | `pair` | +4.2 | +0.47% | -0.2 | -0.03% |
| Three, 6 requests, prose | 2.59 | `decode` | +9.0 | +1.01% | +3.0 | +0.33% |
| Three, 6 requests, code | 3.16 | `pair` | +1.8 | +0.18% | -1.0 | -0.10% |
| Three, 6 requests, code | 3.16 | `decode` | +5.0 | +0.52% | +2.2 | +0.23% |
| Three, 8 requests, prose | 2.59 | `pair` | +0.8 | +0.09% | -1.5 | -0.16% |
| Three, 8 requests, prose | 2.59 | `decode` | +4.8 | +0.51% | +1.1 | +0.12% |
| Three, 8 requests, code | 3.16 | `pair` | -1.8 | -0.17% | -2.3 | -0.23% |
| Three, 8 requests, code | 3.16 | `decode` | -2.9 | -0.28% | -0.3 | -0.03% |
| Four, 6 requests, prose | 2.97 | `pair` | +4.8 | +0.64% | -1.9 | -0.26% |
| Four, 6 requests, prose | 2.97 | `decode` | +8.0 | +1.06% | +0.2 | +0.03% |
| Four, 6 requests, code | 5.21 | `pair` | -2.6 | -0.25% | -2.4 | -0.24% |
| Four, 6 requests, code | 5.21 | `decode` | -1.4 | -0.14% | -0.2 | -0.02% |
| Four, 7 requests, prose | 3.0 | `pair` | +0.9 | +0.11% | -1.8 | -0.23% |
| Four, 7 requests, prose | 3.0 | `decode` | +4.7 | +0.60% | +0.3 | +0.04% |
| Four, 7 requests, code | 5.2 | `pair` | -2.8 | -0.27% | -2.5 | -0.24% |
| Four, 7 requests, code | 5.2 | `decode` | -1.4 | -0.13% | -0.5 | -0.05% |
| Four, 8 requests, prose | 3.03 | `pair` | +0.2 | +0.03% | -2.1 | -0.26% |
| Four, 8 requests, prose | 3.03 | `decode` | +3.2 | +0.39% | -0.0 | -0.01% |
| Four, 8 requests, code | 5.2 | `pair` | -2.9 | -0.27% | -2.5 | -0.23% |
| Four, 8 requests, code | 5.2 | `decode` | -8.2 | -0.75% | -1.1 | -0.10% |

The live rows of a request are means of recorded runs, the spread around them is that of one request on one Spark. The step times of three Sparks with five and six requests and of four with seven lie between recorded ones and are read off a line.

## The second question, written before its run

`attention-limits` uses the splitting kernel only where it loses at **no** number of live rows. Weighed as above it wins above those limits too, because steps with nearly all rows live are rare. So:

- **Rule:** a launch size takes the splitting kernel if, weighed by the recorded live rows, it is faster on prose and on code, with 512 and with 100 keys, in the run above and in a repeat.
- By the first run that would be 12 rows on one Spark, 24 on two, 30 and 36 on three, and nothing more on four, where code has 5.2 live rows a request.
- **What it costs:** a step in which every row is live gets slower, by up to 15 us a layer on one Spark (0.6 ms of about 144) and 21 us on two (0.8 ms of about 56). Such steps are copied text. This differs from the rule of
  `attention-limits`, so it is a decision and not only a measurement.
- The repeat also times the sizes between: 16 and 18 rows on one Spark, 20 and 30 on two, 28 and 40 on three, 40 on four.

### The repeat

29 December, dgx1 (the first run was on dgx2), 06:05 to 06:21 UTC, the same image and base. Every case wrote the same bytes (`runs/again-*.jsonl`). The splitting kernel alone, weighed as above; the first run in brackets where it timed the same size:

| Sparks and load | Rows launched | 512 keys, us a layer | of a step | 100 keys, us a layer | of a step | By the rule |
|---|---:|---:|---:|---:|---:|---|
| One, 2 requests, prose | 12 | +6.4 (+6.7) | +0.20% | +2.0 (+2.0) | +0.06% | yes |
| One, 2 requests, code | 12 | +3.8 (+4.2) | +0.10% | +1.9 (+1.9) | +0.05% | yes |
| One, 3 requests, prose | 18 | +1.1 | +0.03% | +1.3 | +0.04% | no |
| One, 3 requests, code | 18 | -4.3 | -0.11% | +0.6 | +0.01% | no |
| Two, 3 requests, prose | 20 | +10.1 | +0.74% | +2.6 | +0.19% | lies below 24 |
| Two, 3 requests, code | 20 | +8.8 | +0.63% | +2.6 | +0.18% | lies below 24 |
| Two, 4 requests, prose | 24 | +8.9 (+7.9) | +0.61% | +2.4 (+2.4) | +0.16% | yes |
| Two, 4 requests, code | 24 | +7.3 (+6.2) | +0.49% | +2.2 (+2.3) | +0.15% | yes |
| Two, 5 requests, prose | 30 | +7.9 | +0.51% | +1.8 | +0.12% | gains, one run |
| Two, 5 requests, code | 30 | +6.2 | +0.39% | +1.6 | +0.10% | gains, one run |
| Three, 5 requests, prose | 30 | +11.5 (+11.9) | +1.32% | +3.7 (+3.8) | +0.43% | yes |
| Three, 5 requests, code | 30 | +8.2 (+9.2) | +0.87% | +3.2 (+3.1) | +0.33% | yes |
| Three, 6 requests, prose | 36 | +10.1 (+9.0) | +1.13% | +3.1 (+3.0) | +0.35% | yes |
| Three, 6 requests, code | 36 | +6.0 (+5.0) | +0.62% | +2.3 (+2.2) | +0.24% | yes |
| Three, 6 requests, prose | 40 | +7.3 | +0.82% | +2.6 | +0.29% | gains, one run |
| Three, 6 requests, code | 40 | +2.7 | +0.27% | +1.5 | +0.16% | gains, one run |

- **The change would be three numbers** in `sparse_mla.py`, for launches with up to five segments: 64 heads from 8 to 12 rows, 32 heads from 18 to 24, 24 heads from 24 to 36.
- **Not built.** The gain is a mean over steps. A step with all rows live (copied text) gets slower by the amounts above.
- The step times with three requests on one Spark, three and five on two and five and six on three are read between recorded ones, so their per cent are estimates; the us are measured. Four Sparks were not timed again, code loses there.
- The us of a layer count for the 38 layers a step that launch this kernel with five segments.

## What it could bring, calculated before the first run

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
| One Spark | launches of 9 to 12 rows: two requests | the layer, twice | the splitting kernel up to 12 rows, if it is decided |
| Two | 19 to 24 rows: four requests | the layer, twice | the same up to 24 rows |
| Three | 25 to 48 rows: five to eight requests | the layer, twice to 36 rows | the same up to 36 rows |
| Four | 33 to 48 rows: six to eight requests | the layer, once | the same |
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

`time_pair.py` also times the first kernel alone where it ends at once. For the second question: `time_pair.py 64:12,16,18`, `32:20,24,30`, `24:28,30,36,40` and `16:36,40`.
