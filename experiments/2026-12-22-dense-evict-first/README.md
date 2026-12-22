# Evict-first loads on the taller dense decode tiles

**Status: not built, not measured on a GPU.** Base commit: the copy resume ([record](../2026-12-22-copy-resume-after-edit/README.md)), which does not touch these kernels.

**One variable:** the L2 policy of the dense FP8 decode tiles' loads at 32 to 128 rows.

## Why

A decode step streams more weight bytes than the 24 MiB L2 holds. The 16-row dense tiles already load with an evict-first hint, so weights that are read once do not push out data the step reads again. The 32-, 48- and 64-row tiles also read each weight once for a call that fits in the tile, but have no hint. No record says why it stopped at 16.

## Change

`mxfp8_gemm_decode` and its direct-RoCE form take `evict_first`, on by default. Calls of up to one tile of rows use the hint at every height, including WO-B's 96- and 128-row tiles.

Some projections also use the 32- or 64-row tile for calls of up to 128 rows, in two or three passes. Those calls need the weight to stay in L2, so they get a second kernel without the hint (`decode_repeated`). WO-B needs one only on shapes without a wide-row table.

Steps of 16 rows or fewer run the same kernels as before, so one stream does not change.

## Risks

- The hint covers all of a tile's 16-byte loads, so the activations get it too, as they already do at 16 rows. Many tiles read the same activations. If the 64-row tile gets slower, look there first.
- One or two more kernels to compile for each projection with a wide-row table that does not split K.
- `ptxas` has compiled hinted 8-byte copies wrongly on this GPU. These are the 16-byte copies the 16-row tiles already run. Check the SASS of each new height anyway.

## Checks

- The kernel choice, for each row count up to the limit on four projection shapes: the hint is on exactly when the rows fit one tile. This ran without a GPU, on the real `gemm.py` and `linear.py` with stand-ins for TileLang and vLLM.
- `test_evict_first_does_not_change_decode_bits` compares both forms at every height with the prefill kernel. It needs a GPU and has not run.

## To measure

1. The kernel tests, then cold-L2 time of each height with and without the hint on WO-B, the fused Q-A/KV and the shared experts. Time the next kernel in the step too: a gain should appear there, not in the hinted kernel.
2. `screen.json`. The change acts between 17 and 128 rows a step, so the sixteen-stream loop and the engine grid's middle rows are what to read.

The step's bandwidth floor does not move, so expect a small gain or none.
