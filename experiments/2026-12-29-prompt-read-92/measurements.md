## Measurements

The [receipts](results/runs.json) include per-request hashes, latencies, rates, host counters and all run identifiers. Only these test boots were counted. The drive temperature is the SMART reading converted from kelvins. Memory is the lowest available value sampled about every 250 ms. Swap includes prior use by the host.

| Arm | Start UTC | To ready (s) | Client (s) | Min GiB, launch / live | Peak swap, MiB | Drive °C, before / after | Errors | Matches to first |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| a-1 | 18:55:05 | 74.4 | 237.2 | 3.74 / 3.71 | 347.7 | 41 / 57 | 0 | 10/10 |
| wide-1 | 19:19:55 | 119.0 | 237.6 | 3.67 / 3.76 | 345.3 | 44 / 57 | 0 | 10/10 |
| wide-2 | 19:27:04 | 73.2 | 237.6 | 3.59 / 3.52 | 357.3 | 48 / 57 | 0 | 10/10 |
| a-2 | 19:33:42 | 73.4 | 237.1 | 3.50 / 3.79 | 361.8 | 47 / 57 | 0 | 10/10 |

Each cell lists two starts of the same arm in order. Rates and times are arithmetic means within a boot and workload. Changes compare treatment and control means. A negative time change is an improvement. The final column gives the change and Sonar’s 95% Welch half-width, in percentage points of control. Two starts per arm provide little precision on small differences.

### First token (s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 1.172 / 1.170 | 1.166 / 1.164 | -0.50% ± 0.54 |
| long-8k | 10.876 / 10.864 | 10.882 / 10.884 | +0.12% ± 0.63 |
| long-32k | 12.013 / 11.972 | 11.990 / 11.995 | +0.00% ± 2.08 |
| long-120k | 33.808 / 33.862 | 34.103 / 34.011 | +0.66% ± 1.01 |
| one-prose | 1.219 / 1.220 | 1.217 / 1.215 | -0.34% ± 0.46 |
| one-code | 1.346 / 1.340 | 1.338 / 1.339 | -0.35% ± 2.21 |

### Decode (tokens/s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 20.785 / 20.805 | 20.765 / 20.720 | -0.25% ± 0.96 |
| long-8k | 17.430 / 17.400 | 17.430 / 17.380 | -0.06% ± 1.03 |
| long-32k | 19.793 / 19.797 | 19.780 / 19.723 | -0.22% ± 1.81 |
| long-120k | 18.420 / 18.465 | 18.535 / 18.545 | +0.53% ± 1.40 |
| one-prose | 21.400 / 21.410 | 21.400 / 21.400 | -0.02% ± 0.30 |
| one-code | 24.880 / 24.990 | 24.930 / 24.870 | -0.14% ± 1.70 |

### Completion time (s)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 13.732 / 13.720 | 13.735 / 13.761 | +0.16% ± 0.85 |
| long-8k | 18.161 / 18.162 | 18.168 / 18.190 | +0.09% ± 0.78 |
| long-32k | 18.435 / 18.394 | 18.417 / 18.440 | +0.08% ± 0.83 |
| long-120k | 40.719 / 40.753 | 40.970 / 40.873 | +0.45% ± 1.20 |
| one-prose | 13.138 / 13.128 | 13.132 / 13.132 | -0.01% ± 0.46 |
| one-code | 11.596 / 11.544 | 11.567 / 11.592 | +0.08% ± 1.88 |

### Drive reads to first token (GB)

| Requests | Control | Treatment | Change ± 95% |
|---|---:|---:|---:|
| warm | 13.036 / 13.070 | 13.114 / 13.118 | +0.49% ± 1.61 |
| long-8k | 118.371 / 117.450 | 118.237 / 118.226 | +0.27% ± 4.96 |
| long-32k | 126.660 / 126.302 | 126.425 / 126.600 | +0.02% ± 1.18 |
| long-120k | 311.556 / 311.796 | 315.225 / 315.335 | +1.16% ± 0.34 |
| one-prose | 14.273 / 14.277 | 14.239 / 14.247 | -0.23% ± 0.23 |
| one-code | 15.636 / 15.608 | 15.622 / 15.624 | +0.01% ± 1.10 |
