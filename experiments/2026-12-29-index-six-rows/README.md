# Index selection of one request's six rows over all positions

**Status: timed and tested on dgx1 on 28 and 29 December 2026; no engine yet.**

**Base:** `16632be0d96` (`exp/2026-12-28-kernel-limits-by-shape`), whose index scorers this change times. **One variable:** `_BLOCKMAX_DECODE_MIN_ROWS`, 7 instead of 6.

## What it does

The index of the sparse attention is scored either over all positions or over block maxima first. With 6 rows and 1M context the engine used block maxima in the one layer
that also publishes candidates (1,048,576 positions). The other layers hold half as many positions and already score all of them at 6 rows. Six rows are one request's decode
step: the next token and up to five drafts.

## Results

That layer's whole selection, cold, same selected positions, texts of 4K, 16K, 64K, 128K and 256K tokens. Per cent, all positions against block maxima:

| Live rows of 6 | 4K | 16K | 64K | 128K | 256K |
|---:|---:|---:|---:|---:|---:|
| 1 | +34 | +31 | +28 | +32 | +25 |
| 3 | +30 | +42 | +28 | +33 | +27 |
| 6 | +42 | +29 | +18 | +21 | +11 |

That is 5 to 7 us a step at 4K, 10 to 11 us at 64K with one or three live rows, and 11 to 25 us at 256K.

## Why not for more rows

An earlier version sent all whole requests of up to 60 rows this way. It loses where most rows are live. Per cent, texts as above:

| Rows | Live rows | Other layers | This layer |
|---:|---|---|---|
| 12 | 6, two requests | +32 +22 +11 +9 +8 | +38 +31 +24 +21 +12 |
| 12 | 9, one request | +32 +15 +1 0 0 | +36 +23 +16 +15 +3 |
| 12 | 12, one request | +21 +1 **-9 -9 -9** | +32 +12 +6 +5 **-6** |
| 24 | 12, four requests | +18 +18 +20 +24 +30 | +34 +27 +28 +31 +28 |
| 24 | 24, one request | **-3 -10 -18 -21 -25** | +18 +7 **-3 -7 -17** |
| 48 | 24, eight requests | +13 +11 +14 +20 +21 | +31 +19 +23 +22 +24 |
| 48 | 48, eight requests | -1 **-18 -23 -26 -28** | +21 **-6 -11 -11 -17** |

The number of live rows decides, and a captured graph knows only the launched rows. **Worth trying next:** let the GPU choose by the live rows. Steps of 12 to 60 rows with half
of them live stand to gain 10 to 30% of the selection in every such layer, on every shape.

## Commands

The tool is on `exp/2026-12-28-kernel-limits-next`, on a node held for it:

    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl index_routes.py plan 1048576 candidates [copied|full]
    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl index_routes.py plan 524288 [copied|full]

All runs are in `runs/`; `all` is this change, `blocks6` a variant with six rows a group that does not help.

## Tests

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, commit `8026238ef36`: `test_deepseek_v41_tilelang.py` and `test_deepseek_v41_candidate_blocks.py`, 91 passed, 1 skipped.

New: both routes select the same positions with dead rows, and the scratch reserved for the largest launch holds every smaller one.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| All, with 1M context | steps of 5 and 6 rows, one request | the kernels; they do not depend on the number of Sparks | a boot on any one shape: decode with one request at 4K and 64K, answers compared |
| Any, with a context of at most 699,050 positions | no, all positions are scored already | - | nothing |

The gain is the same number of microseconds on every shape, so it weighs most where a step is shortest: four Sparks.
