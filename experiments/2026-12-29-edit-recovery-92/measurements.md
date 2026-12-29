## Measurements

The [receipts](results/runs.json) include per-request hashes, latencies, rates, host counters and all run identifiers. Only these test boots were counted. The drive temperature is the SMART reading converted from kelvins. Memory is the lowest available value sampled about every 250 ms. Swap includes prior use by the host.

| Arm | Start UTC | To ready (s) | Client (s) | Min GiB, launch / live | Peak swap, MiB | Drive °C, before / after | Errors | Matches to first |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| a-1 | 19:04:08 | 125.8 | 215.4 | 3.32 / 3.82 | 201.9 | 44 / 57 | 0 | 10/10 |
| resume-1 | 19:19:33 | 123.8 | 211.2 | 3.27 / 3.79 | 205.8 | 45 / 57 | 0 | 10/10 |
| resume-2 | 19:26:38 | 73.2 | 211.2 | 3.27 / 3.83 | 236.9 | 48 / 58 | 0 | 10/10 |
| a-2 | 19:32:38 | 73.4 | 215.1 | 3.27 / 3.82 | 239.6 | 49 / 58 | 0 | 10/10 |

Each cell lists two starts of the same arm in order. Rates and times are arithmetic means within a boot and workload. Changes compare treatment and control means. A negative time change is an improvement. The final column gives the change and Sonar’s 95% Welch half-width, in percentage points of control. Two starts per arm provide little precision on small differences.

### First token (s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 1.165 / 1.159 | 1.167 / 1.165 | +0.37% ± 2.63 |
| before-prose | 1.617 / 1.623 | 1.623 / 1.627 | +0.32% ± 1.25 |
| before-code | 1.437 / 1.440 | 1.431 / 1.436 | -0.33% ± 1.20 |
| copy-prose | 6.039 / 6.038 | 6.054 / 6.040 | +0.14% ± 1.44 |
| copy-code | 5.569 / 5.553 | 5.571 / 5.566 | +0.14% ± 1.45 |
| edit-code | 4.880 / 4.880 | 4.885 / 4.885 | +0.11% ± 0.08 |
| edit-prose | 6.218 / 6.196 | 6.217 / 6.201 | +0.03% ± 1.08 |
| after-prose | 1.681 / 1.679 | 1.606 / 1.613 | -4.21% ± 2.25 |
| after-code | 1.173 / 1.176 | 1.179 / 1.181 | +0.45% ± 1.01 |

### Decode (tokens/s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 20.865 / 20.825 | 20.790 / 20.875 | -0.06% ± 1.74 |
| before-prose | 21.100 / 21.080 | 21.030 / 20.970 | -0.43% ± 1.45 |
| before-code | 24.730 / 24.730 | 24.710 / 24.730 | -0.04% ± 0.51 |
| copy-prose | 39.890 / 40.130 | 39.920 / 39.890 | -0.26% ± 3.69 |
| copy-code | 48.180 / 48.280 | 48.140 / 48.120 | -0.21% ± 1.21 |
| edit-code | 36.570 / 36.560 | 39.530 / 39.410 | +7.94% ± 2.05 |
| edit-prose | 35.730 / 35.750 | 40.320 / 40.440 | +12.98% ± 2.01 |
| after-prose | 19.640 / 19.660 | 19.640 / 19.600 | -0.15% ± 0.83 |
| after-code | 25.330 / 25.490 | 25.170 / 25.210 | -0.87% ± 3.52 |

### Completion time (s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 13.688 / 13.686 | 13.718 / 13.668 | +0.04% ± 2.32 |
| before-prose | 13.700 / 13.722 | 13.751 / 13.786 | +0.42% ± 0.87 |
| before-code | 11.749 / 11.753 | 11.751 / 11.748 | -0.01% ± 0.09 |
| copy-prose | 25.091 / 24.978 | 25.093 / 25.091 | +0.23% ± 2.87 |
| copy-code | 24.353 / 24.299 | 24.370 / 24.371 | +0.18% ± 1.41 |
| edit-code | 29.572 / 29.581 | 27.729 / 27.798 | -6.13% ± 1.40 |
| edit-prose | 27.491 / 27.455 | 25.064 / 24.992 | -8.90% ± 1.07 |
| after-prose | 14.667 / 14.650 | 14.593 / 14.621 | -0.35% ± 0.68 |
| after-code | 11.240 / 11.181 | 11.310 / 11.297 | +0.83% ± 2.99 |
