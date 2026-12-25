# Read ahead in prefill's mHC projection

**Status: measured on GB10 (`sp2` / `spark-0010`), failed 512-row timing gate (`-6.2` to `-36.4 µs` slower), dropped.** Base commit: `9192e5d2e86` (`candidate-90` `r10g`, image `spark-ds41f:exp-candidate-90-r10g`).

**One variable:** whether each tile of `mhc_project_streams_chunk` also starts moving the rows of the tile three later into L2 (`bbeae384de6`).

## Why

In the r13w trace this kernel and its finalize take 124 ms of a 1,050 ms prefill chunk. A 512-row launch moves about 63 MB (four residual streams read, four written, four rank parts read) in 290 µs: 217 GB/s. The routed gate/up pass reaches 267 GB/s on the same machine. If the difference is time spent waiting for loads, reading ahead can recover it: at most 54 µs a launch, about 15 ms a chunk, **1.4%**. If it comes from mixing reads with writes, the gain is zero.

## Change

`project_streams_chunk` issues one L2 prefetch for each load it makes, 48 rows ahead at the same columns. About 96 tiles run at once and 40 cover a row tile, so 48 rows is the next wave. It stops at the last row and names only rows and bands the call reads, all of which have arrived when the launch starts. The last tiles of a launch cover the start of the next.

An earlier prefetch in this file slowed decode, because it ran before the launch's dependency wait and competed with an all-reduce. This one runs after the wait, and only in the prefill kernel.

## Risks

- The kernel already uses 248 of 255 registers. The added addresses are constant offsets from existing ones, but check the compiled count and spills first. A spill would cost more than this can gain.
- Outputs cannot change: a prefetch returns no value.

## Runs

Measured on `sp2` (`spark-0010`, NVIDIA GB10 SM121) inside `spark-ds41f:exp-candidate-90-r10g`, cluster stopped:

```sh
scripts/lab.py kernel-local experiments/2026-12-22-mhc-prefill-read-ahead/bundles/probe --out /tmp/r10h-probes/mhc-probe
```

1. **Register count and spills (`cuobjdump -res-usage` on compiled cubins):**
   - `post_pre` (`world=4, bands=1`): `252` registers (`read_ahead=0`) vs `252` registers (`read_ahead=3`), `STACK: 0, LOCAL: 0` (0 spills).
   - `post_pre` (`world=4, bands=4`): `250` vs `246` registers, `STACK: 0, LOCAL: 0`.
   - `post_pre` (`world=4, bands=5`): `248` vs `246` registers, `STACK: 0, LOCAL: 0`.
   - `post_pre` (`world=4, bands=10`): `248` vs `246` registers, `STACK: 0, LOCAL: 0`.
   - `pre` (`world=1, bands=1`): `178` vs `180` registers, `STACK: 0, LOCAL: 0`.
2. **Byte-for-byte test (`test_deepseek_v41_tilelang_mhc.py` including `test_read_ahead_changes_no_bits`):**
   - `183 passed` in `132.8 s`, exact 0-bit difference across all modes, offsets, and band counts.
3. **Cold-L2 512-row launch timing (64 MiB L2 flush before every launch, 40 interleaved ABBA pairs after 8 warmups):**

| Mode | World | Bands | Total rows | `read_ahead=0` median (mean), µs | `read_ahead=3` median (mean), µs | Saved (`plain - ahead`), µs | `>= 10 µs` gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `post_pre` | 4 | 1 | 4,096 | 358.08 (362.43) | 394.46 (398.02) | `-36.38` (`-35.59`) | fail |
| `post_pre` | 4 | 4 | 4,096 | 357.06 (364.04) | 386.78 (398.88) | `-29.73` (`-34.84`) | fail |
| `post_pre` | 4 | 5 | 4,096 | 356.03 (357.36) | 388.80 (390.47) | `-32.77` (`-33.12`) | fail |
| `post_pre` | 4 | 1 | 2,560 | 356.11 (356.80) | 387.74 (387.50) | `-31.63` (`-30.70`) | fail |
| `post_pre` | 4 | 1 | 1,536 | 359.30 (359.76) | 386.78 (387.54) | `-27.49` (`-27.78`) | fail |
| `pre` | 1 | 1 | 4,096 | 199.36 (199.20) | 205.55 (205.71) | `-6.19` (`-6.50`) | fail |

## Conclusion

**Dropped at the 512-row kernel screen.** While `project_streams_chunk` compiles with zero spills (`246–252` registers) and produces bit-identical bytes, software `prefetch.global.L2` 48 rows ahead slows every 512-row launch by `6.2` to `36.4 µs` with a cold L2 (against the `>= +10 µs` pass gate), so no serving boots were run.
