# Exponent-coded dense weights, decoded in registers

**Status: not compiled for a GPU, not measured.** A stand-alone probe; the engine does not use it. Base commit: the evict-first tiles ([record](../2026-12-22-dense-evict-first/README.md)).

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
