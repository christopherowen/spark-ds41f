# 2026-12-21 — Disk-Engram single-ring streaming decode (`PLE_PAR_MIN_JOBS = 2048`)

## Hypothesis & One Changed Variable

- **Base commit:** `2c80ef365df279d6ff1df3d0dfab5a9c454562dd` (`spark-ds41f-1221` + doctor gate check)
- **One intended variable:** `packages/spark_ds41/spark_ds41/engram_rows/_reader.c`
  - Raise `PLE_PAR_MIN_JOBS` from `64u` to `2048u` (`4` lanes x `512` jobs/lane, matching the exact crossover where `ple_lane_run` registers `IOSQE_FIXED_FILE`).
  - Restore streaming single-ring execution in `ple_uring_run_single` (`ple_flush` + `io_uring_wait_cqe` with `flags = 0` on `reader->ring`) for `< 2048` jobs (`c1..c64` multi-stream decode), avoiding 4-thread-on-2-core condvar fork-join preemption (`engram_cpus = (5, 6)`), unregistered-FD `fget`/`fput` contention, and `batch_wait = 32` scatter serialization while keeping the 4-ring `ple_par` pool unchanged for cold prefill (`>= 2,048` jobs/layer).
- **Quality / numerical impact:** 0-ULP bit-exact (host `O_DIRECT` staging transport only; zero tensor, kernel, routing, or sampling change).

## Acceptance Criteria (`tp4-ring`)

1. `scripts/sonar_determinism.py --wide`: `6/6` scenarios identical (`0` token diffs, `0` logprob diffs).
2. Sonar closed-loop multi-stream decode (`c8`, `c16`, `c24`, `c32`, `sampled`): recovers full `1209` / `candidate-85-r11` throughput (`c16 >= 282 tok/s`, `c32 >= 375.5 tok/s`).
3. Zero regression on `prefill` (`32K..1M` `14.0k..15.2k tok/s`), `== grid` (`~17.88 ms`), `single-stream c1` (`~90.1+ tok/s`), or 131K prefill stall (`~0.34 s` decode step p90).
