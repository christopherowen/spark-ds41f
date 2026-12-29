# Index selection of one request's six rows over all positions

**Status: replaced by `exp/2026-12-29-index-all-positions-alone-for-candidate-91`, which scores all positions for every step of up to 96 rows and so contains this case. Do not merge this one. Timed and tested on
dgx1 on 28 and 29 December 2026.**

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

An earlier version sent all whole requests of up to 60 rows this way. It loses where one request holds many rows, as copied text does. Per cent, texts as above, all positions
against the scorer with block maxima after its faults were fixed (`fc121cb62b2`), with five blocks an SM and groups of four rows:

| Rows | Requests | Live rows each | Other layers | This layer |
|---:|---|---:|---|---|
| 12 | 2 of 6 | 3 | +32 +22 +10 +9 +8 | +38 +30 +24 +21 +12 |
| 24 | 4 of 6 | 3 | +18 +18 +20 +24 +30 | +33 +27 +28 +31 +28 |
| 48 | 8 of 6 | 3 | +13 +11 +14 +20 +21 | +30 +19 +23 +22 +24 |
| 48 | 8 of 6 | 6 | +2 +8 +25 +47 +71 | +21 +17 +40 +65 +81 |
| 96 | 16 of 6 | 6 | **-15 -9** +16 +42 +69 | +11 +5 +31 +57 +70 |
| 12 | 1 of 12 | 9 | +32 +15 +1 0 0 | +36 +23 +16 +15 +3 |
| 12 | 1 of 12 | 12 | +21 +1 **-9 -9 -9** | +32 +12 +6 +5 **-6** |
| 24 | 1 of 24 | 24 | **-3 -10 -18 -21 -25** | +18 +7 **-3 -7 -17** |
| 48 | 2 of 24 | 24 | **-2 -20 -28 -29 -31** | +21 **-7 -12 -14 -18** |
| 48 | 3 of 16 | 16 | **-1 -18 -23 -26 -28** | +21 **-6 -10 -11 -17** |

The steps of one request with 12 or 24 rows are from the `copied` runs. The first run's cell for 24 rows, 16K, this layer, reads +34 because the base took 57.6 us there against
37.9 in the four comparisons beside it; the `copied` run gives +7.

**Correction, 29 December 2026:** this table first showed the last row as "48 live rows, eight requests" and concluded that the number of live rows decides. That is wrong. The three
steps with 48 live rows had the same label in the log, and the last one was taken for the first. The logs in `runs/` give a step's requests by their order only.

**What decides is the rows a request has against the rows of a group.** The scorer with block maxima takes groups of four rows. With requests of six, every second group holds rows of
two requests, which have no keys in common, so it reads the keys row by row. The scorer of all positions takes groups of three, and six is two of those. With groups of six
(`blocks6`) the first scorer's loss at eight full requests and 256K tokens falls from 71% to about 4%.

**Worth trying next:** groups that begin where a request begins. The GPU can see that in the page table, also in a captured graph.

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
