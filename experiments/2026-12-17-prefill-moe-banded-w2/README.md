# Experiment: Column-banded MoE `W2` + overlapped TP exchange (`moe-banded-w2`)

- **Date:** 2026-12-17
- **Base commit:** `2c10976dd4e` (Arm 1 `sp_full_heads` over `origin/main` `759419e964f`)
- **Shape:** `tp4-ring` (4x DGX Spark GB10, switchless RoCE ring)
- **Profile:** `experiments/2026-12-17-prefill-moe-banded-w2/tp4.json`
- **Image:** `spark-ds41f:exp-prefill-moe-banded-w2`

## Causal variable

For tall sequence-parallel prefill MoE steps (`rows >= 8192`, `unreduced=True`):

1. Slice `tall_down` (`W2`) into `B = 5` column bands (`band_blocks = 8`, `band_cols = 1024`, zero weight repacking), writing each band into a disjoint slice of `y`.
2. Combine each band (`tall_combine_band`, adding the corresponding `[col0 : col0 + band_cols]` slice of the shared expert output in canonical ascending-slot FP32 order) directly into a double-buffered `(world, local_rows, band_cols)` send buffer.
3. Launch `sp_rows.exchange_into` for band `b` asynchronously on `_side_stream` while the main stream computes `tall_down_band` + `tall_combine_band` for band `b + 1`.
4. Reduce each completed band in canonical rank order (`0 -> 1 -> 2 -> 3`, FP32 accumulation, single BF16 round) directly into a 2D `[local_rows, hidden]` BF16 output via `rank_order_sum_band_kernel`, allowing post-FFN `mHC` to run with `world = 1`.

## Results

Pending 2-boot measurements on `dgx1..dgx4`.
