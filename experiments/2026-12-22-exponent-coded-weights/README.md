# Exponent-coded dense weights, decoded in registers

**Status: measured on GB10 (`sp1` / `spark-0009`), failed step-1 gate, dropped.** A stand-alone probe; the engine does not use it. Base commit: `9192e5d2e86` (`candidate-90` `r10g`, image `spark-ds41f:exp-candidate-90-r10g`).

**One variable:** how a dense FP8 weight reaches the registers: raw, or from a smaller exact code.

## Why

Reading weights takes most of a decode step. About 2,024 MB of them a step are dense FP8 weights that a code could shrink. The [November probe](../2026-11-04-lossless-memory/decision.md) measured 11.8 to 16.3% savings on real tiles with a prefix code. At 266.6 GB/s that is 0.90 to 1.24 ms of a 27.55 ms step, so 3.4 to 4.7% more single-stream speed if decoding were free. That is a ceiling, not a forecast.

All ten November layouts lost, at 1.36 to 4.70 times the raw time. They decoded into shared memory, and the prefix-coded ones took one code at a time through a lookup table. The decision left room for a cheaper exact form with its own paired screen. This is one.

## The code

Eight output rows by 128 inputs, what one warp feeds to four MMAs:

- each weight's sign and mantissa stay raw, four bits;
- each exponent becomes a two-bit tag, plus one or two bits for the less common ones. Seven exponents a matrix have codes; any other is stored raw after an escape;
- a lane finds its code bits by counting tags across the warp, so there are no per-lane offsets and no table in memory.

The fixed part is 75% of the raw size and the rest varies. Weights with no pattern get larger (124%), so a matrix would be coded only where it helps. Synthetic weights store at 85 to 87%. The saving on the checkpoint with this code is not known yet: the probe reports it.

## Files

- `exponent_code.py`: the layout, the encoder and a plain reference decoder.
- `exponent_code.h`: the register decoder, shared by the GPU probe and the CPU check.
- `check_code.py`, `host_check.cpp`: the CPU check.
- `probe.py`, `probe.cu`: the paired GPU timing. `kernel.json` runs it twice.

## Checks

```sh
python3 check_code.py --out cpu-check.json
```

- Seven cases return every byte, with address and undefined-behaviour checks on: all 256 byte values, tiles of escapes only, the longest codes, one exponent, and synthetic weights ([results](cpu-check.json)).
- `probe.cu` passes a type check against stub headers. Its kernels also ran on the CPU with 32 threads a warp and returned every byte at 2, 4 and 8 warps a block.
- `nvcc` has not compiled it. The bundle names the released image, and whether that image can build the extension is not checked.

## Gate

The probe streams sixteen 10 MiB matrices, each the size of a rank's WO-B weight and made of real checkpoint tiles. Both arms use the same grid and the same consumer, a hash in place of the MMAs. It first checks that the GPU returns every byte.

1. **Coded must beat raw**, best grid against best grid, with the whole 95% interval below 1, in both runs (`passes_gate`). If not, stop here.
2. Only then build the fused WO-B kernel on it, 1 to 6 rows, cold L2, equal bit for bit to today's. The MMA competes with the decoder for the same cycles, so a pass at step 1 does not promise one here. The lane order in `lane_order()` has to be confirmed at this step too.
3. Then two serving boots.

## Runs

Measured on `sp1` (`spark-0009`, NVIDIA GB10 SM121, CUDA 13.5, PyTorch `2.16.0.dev20261116+cu135` inside `spark-ds41f:exp-candidate-90-r10g`, with `-std=c++20` required by `cu135` headers) on real checkpoint tiles from `DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`), cluster stopped:

```sh
scripts/lab.py kernel-local experiments/2026-12-22-exponent-coded-weights/bundle-first --out /tmp/r10h-probes/exp-coded-first
scripts/lab.py kernel-local experiments/2026-12-22-exponent-coded-weights/bundle-repeat --out /tmp/r10h-probes/exp-coded-repeat
```

- **Byte exactness (`gpu_byte_exact`):** `true` on both runs across the synthetic fixture and all sixteen 10 MiB checkpoint matrices (`167,772,160` raw weight bytes per replay).
- **Stored weight size (`stored_share`):** `0.8503` overall (`83.93%` to `86.95%` across the 16 sampled `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `w1`, `w3` matrices — a `14.97%` byte reduction).

| Run | Warps / block | Raw median, ms (GB/s) | Coded median, ms (GB/s) | `coded / raw` | 95% CI |
|---|---:|---:|---:|---:|---|
| `bundle-first` | 2 | 0.7295 (230.0) | 0.9272 (180.9) | 1.2710 | `[1.2696, 1.2738]` |
| `bundle-first` | 4 | 0.7287 (230.2) | 0.9291 (180.6) | 1.2750 | `[1.2714, 1.2790]` |
| `bundle-first` | 8 | 0.7277 (230.5) | 0.9295 (180.5) | 1.2773 | `[1.2740, 1.2780]` |
| **`bundle-first` best vs best** | **8 raw / 2 coded** | **0.7277 (230.5)** | **0.9272 (180.9)** | **1.2741** | **`[1.2712, 1.2767]` (`passes_gate: false`)** |
| `bundle-repeat` | 2 | 0.7264 (231.0) | 0.9289 (180.6) | 1.2787 | `[1.2721, 1.2820]` |
| `bundle-repeat` | 4 | 0.7276 (230.6) | 0.9307 (180.3) | 1.2792 | `[1.2754, 1.2850]` |
| `bundle-repeat` | 8 | 0.7255 (231.3) | 0.9299 (180.4) | 1.2818 | `[1.2782, 1.2845]` |
| **`bundle-repeat` best vs best** | **8 raw / 2 coded** | **0.7255 (231.3)** | **0.9289 (180.6)** | **1.2804** | **`[1.2757, 1.2820]` (`passes_gate: false`)** |

## Conclusion

**Stop at step 1; do not put this in the engine.** Although the code shrinks real checkpoint dense FP8 weights to `85.03%` and decodes every byte losslessly in registers, the warp-level tag counting and bit extraction cap effective uncompressed weight throughput at `180.6–180.9 GB/s` versus `230.5–231.3 GB/s` raw (`1.274x` and `1.280x` slower, with both 95% intervals strictly above `1.27`), even before competing with GEMM MMA issue slots.
