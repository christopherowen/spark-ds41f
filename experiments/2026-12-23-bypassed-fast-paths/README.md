# Fast paths that candidate-88 skips

**Status: not built, not run on a cluster.** Base: `c3c070846af` (`exp/2026-12-22-candidate-88-performance`), then `experiments/2026-12-23-two-step-all-reduce`.

Each section is one commit and one variable. To measure a fix, build its commit and compare it with the commit before.

## 1. Two-step all-reduce on five to seven nodes

**Variable:** `SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES`, 4 MiB to 1 MiB, on `tp5-switched`, `tp6-switched` and `tp7-switched`.

`2026-12-23-two-step-all-reduce` lowers the cutoff on eight nodes only. The same applies from five: a decode step of 103 to 192 rows sends every row to every peer, about 80 times per step.

| 155-row step | 5 nodes | 6 nodes | 7 nodes |
|---|---:|---:|---:|
| Saved by two steps (arithmetic at 200 Gb/s, not measured) | 12 ms | 17 ms | 21 ms |

Four nodes keep 4 MiB. There the single all-reduce is fused with the kernels around it, so two steps could cost more than they save.

**Measure:** 32 identical code streams on each shape, two boots each, step time by row count.
**Pass:** steps of 103 to 192 rows are faster and smaller steps are level.
