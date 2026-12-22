# 2026-12-21 — Disk-Engram single-ring streaming decode (`PLE_PAR_MIN_JOBS = 2048`)

## Hypothesis & One Changed Variable

- **Base commit:** `2c80ef365df279d6ff1df3d0dfab5a9c454562dd` (`2026-12-21-spark-ds41f-1221` + doctor gate check)
- **One intended variable (`r1`, commit `c9a9571df1da903ed2de756f4b7105778865997d`):** `packages/spark_ds41/spark_ds41/engram_rows/_reader.c`
  - Raise `PLE_PAR_MIN_JOBS` from `64u` to `2048u` (`4` lanes x `512` jobs/lane, matching the crossover where `ple_lane_run` registers `IOSQE_FIXED_FILE`).
  - Restore streaming single-ring execution in `ple_uring_run_single` (`ple_flush` + `io_uring_wait_cqe` with `flags = 0` on `reader->ring`) for `< 2048` jobs (`c1..c64` multi-stream decode) while keeping the 4-ring `ple_par` pool unchanged for cold prefill (`>= 2,048` jobs/layer).
- **Quality / numerical impact:** 0-ULP bit-exact (host `O_DIRECT` staging transport only).

## Exact Commands (`r1`, `tp4-ring` on `dgx1..dgx4`)

```bash
bin/spark --cluster-config experiments/2026-12-21-engram-decode-ring/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-21-engram-decode-ring/tp4.json build image --apply
bin/spark --cluster-config experiments/2026-12-21-engram-decode-ring/tp4-dev.json cluster sync --apply
bin/spark --cluster-config experiments/2026-12-21-engram-decode-ring/tp4-dev.json cluster start --replace --apply
python3 scripts/sonar_determinism.py http://10.0.1.71:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-21-engram-decode-ring/tp4-dev.json bench \
  --suite experiments/2026-12-21-engram-decode-ring/screen-suite.json \
  --cool-below 49 --cool-timeout 900
```

## Measured Results (`results/r1/`)

- **Determinism (`results/r1/determinism.json`):** `6/6` scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) bit-identical (`0` token diffs, `0` logprob diffs; `reference_sha256 = 7b4a6554e315fd92bba9e77981426dc16cddf35712447911e6445b302dce947f`).
- **Closed-loop decode (`tp4-ring`, `thinking: false`):**
  - `c32` (`results/r1/c32.json`): `298.09 tok/s` (`4.46 steps/s`, `66.85 output_tokens/step`, `ttft p50 = 812.7 ms`, `tpot p50 = 101.8 ms`) vs `2026-12-21-spark-ds41f-1221`'s `288.60 tok/s` (`+9.49 tok/s`, still well below `2026-12-09-spark-ds41f-1209`'s `375.52 tok/s`).
  - `c16` (`results/r1/c16.json`): `244.48 tok/s` vs `1221`'s `242.66 tok/s` (`1209`: `282.14 tok/s`).
  - `c8` (`results/r1/c8.json`): `199.73 tok/s` vs `1221`'s `198.58 tok/s` (`1209`: `215.10 tok/s`).
- **Cold prefill (`results/r1/prefill.json`):** `32K` and `131K` (`15,185 tok/s` at `131K`), unchanged.
- **Memory & thermal (`results/r1/conditions.json`):** `min_available_gib = 12.15 GiB` (`dgx1`), `14.34–14.62 GiB` (`dgx2..dgx4`), `0.0 GiB` swap growth, `0.0 ms` thermal slowdown.

## Conclusion

Host NVMe utilization during `c32` measured `0.9%` busy (`~1.2 ms` per 40-layer Disk-Engram wait), confirming Disk-Engram `io_uring` thread-pool dispatch only accounted for `~9.5 tok/s` at `c32` and was not the primary cause of the `5.79 -> 4.47 steps/s` multi-stream step-rate drop.

Per-step CUDA-event and `cProfile` tracing during closed-loop `c32` traced the `200+ ms/step` stall on mixed prefill+decode batches (`M <= 256` eager rows when a finished stream is refilled by a new prompt) to per-layer `torch.cuda.Stream(..., priority=-1)` selection in `DeepseekV4MoE._init_fused_moe_experts` (fanning 41 layers across PyTorch's 32-handle `priority=-1` stream pool, preventing `(device, stream, size)` `BlockPool` reuse across layers and multiplying cross-stream `process_events()` `cudaEventQuery` polling inside `torch.empty`).

`_reader.c` is reverted to `2c80ef365df279d6ff1df3d0dfab5a9c454562dd` so the follow-up experiment (`experiments/2026-12-21-shared-experts-stream/`) tests strictly one causal variable while preserving all `r1` receipts here.
