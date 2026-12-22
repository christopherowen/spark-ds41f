# Screen the output head for up to 64 sampled rows

**Status: not compiled at the new widths, not measured on a GPU.** Base commit: the one before it on this branch (`exp/2026-12-22-lossless-levers`).

**One variable:** `_CERT_MAX_ROWS`, the widest sampled step that uses the 8-bit first pass over the output head, 16 to 64.

## Why

A sampled step picks each token in one of two ways. Up to 16 rows, it reads an 8-bit copy of the head and then only the vocabulary rows that could still win. Above that, it reads the whole 12-bit head. A stream with five drafts brings six rows, so three sampled streams are already past the limit. Greedy steps use the first pass up to 127 rows.

From the `r5` run in `2026-12-22-head-screen-4bit`:

| Rows | First pass | Read in total, sampled | Whole head |
|---:|---:|---:|---:|
| 16 | 0.72 ms | 165.5 MB | 248 MB |
| 32 | 0.75 ms | 165.7 MB | 248 MB |
| 64 | 0.81 ms | 165.7 MB | 248 MB |
| 96 | 0.95 ms | 165.7 MB | 248 MB |

The times are the greedy first pass. The sampled one also bounds the noise of every score, so it is somewhat slower. The MB for 32 rows and more are the record's average over 17 to 127 rows, counted without that noise.

Reading 248 MB takes about 1.03 ms at 240 GB/s. So the estimate is 0.2 to 0.3 ms a step at 17 to 64 rows, less what the noise bound, the later passes and one small all-gather cost. That is under 1% of a step.

## Change

The constant, and nothing else: the kernels are built for every row tile up to the limit, so 32- and 64-row tiles are added. Those tiles keep the configurations that greedy steps already use. The chosen token cannot change, because the first pass only drops rows that provably cannot win.

## Risks

- Sampling noise may leave more rows alive than the record counted. The bundle and the serving run both include it.
- Two more kernels of each kind to compile on the first boot.

## Checks

`tests/test_lite.py` compares score and token with the full head at 16, 17, 32, 33, 48 and 64 rows. It needs a GPU and has not been run.

## To run

1. `kernel.json` saves head states from one test boot, then runs the bundle on dgx1. It compares both paths at 8 to 96 rows on each rank's real shard. No build is needed. The saved states contain served text from the benchmark prompts: delete `cache/head-inputs-4bit` on dgx1 afterwards.
2. `screen.json` runs the `sampled` suite at 16, 8 and 1 streams against the previous commit's arm, on two boots.
3. `scripts/batch_invariance_gate.py --scenarios mixed_sampled` on one of those boots.

**Pass:** no row differs in the bundle, and `screen` is faster than `full` at 24, 32, 48 and 64 rows by more than the spread. If only 24 to 32 rows win, set the limit there. The serving run must not be slower at 8 streams, and the gate must report no mismatch.
