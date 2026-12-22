# Evict-first loads on the taller dense decode tiles

**Status: measured on GB10 and 2-boot `tp4-ring`; kept in `candidate-88`.** Isolated directly on `candidate-88-performance` `r4` (`e3dc0367d35` -> `31c4a3e2690`, image `spark-ds41f:exp-dense-evict-first-r2`) after dropping `copy-resume-after-edit`.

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

## Results

### Gate 1 — Standalone GB10 verification (`dgx3`)
- `pytest tests/kernels/test_evict_first_dense_decode.py tests/models/test_deepseek_v4_1_attention.py`: **`9/9` and `83/83` passed (`0-ULP` bit-exact)** across all single-pass and multi-pass heights.
- SASS audit (`cuobjdump -sass`): **`100%` `LDGSTS.E.BYPASS.LTC128B.128`** (`16`-byte hinted async copies), `0` 64-bit hinted loads.
- Cold-L2 standalone decode kernel + follower timing: **`-13.7% to -19.0%` faster** on `WO-B` (`M = 32..128`) and **`-10.0% to -11.1%` faster** on fused `Q-A/KV` (`M = 32..64`).

### Gate 2 — Two-boot live `tp4-ring` `screen` (`dense-evict-first-r2`)
Evaluated via `python3 scripts/sonar_table.py dense-evict-first-r2 evict-first control evict-first-again` (`control` = `spark-ds41f:exp-candidate-88-performance-r4`, `evict-first` / `evict-first-again` = `spark-ds41f:exp-dense-evict-first-r2`):

| Metric | `control -> evict-first` | `±95%` | `repeat` | `verdict` |
| --- | ---: | ---: | ---: | --- |
| `model`: greedy identical (`128` seqs) | `128 / 128` (`KL = 0.000e+00`) | — | `128 / 128` | identical |
| `grid`: decode geometric mean (`20` cells) | **`-1.48%`** | `0.08%` | `-0.02%` | **`better`** (both boots; recorded A/A floor) |
| `grid`: `4x24 @4K` / `8x24 @4K` / `8x24 @256K` | **`-4.11%` / `-4.05%` / `-4.08%`** | `<= 0.38%` | `<= 0.24%` | **`better`** |
| `grid`: `16x32 @4K` / `8x48 @4K` / `16x48 @4K` | **`-3.23%` / `-2.79%` / `-2.31%`** | `<= 0.72%` | `<= 0.79%` | **`better`** |
| `c16`: `output tok/s` (`286.94 -> 289.17 / 288.18`) | **`+0.78%`** | `0.70%` | `-0.34%` | `same` (`TTFT paired -1.18% ± 0.63% better`) |
| `prefill`: `32,768` / `262,144` tok/s | `-1.20%` / `+0.43%` | `6.61%` / `1.94%` | `+1.48%` / `-0.04%` | `same` |

`Qualification passed.` Zero thermal slowdown (`0.0 ms`), zero power-cap throttling (`0.0 ms`), `0.0 GiB` swap growth (`min MemAvailable >= 12.28 GiB` on `dgx1`, `>= 14.71 GiB` on `dgx2..dgx4`). **Conclusion: keep.**
