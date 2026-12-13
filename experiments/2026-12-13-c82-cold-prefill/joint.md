# Short-column exchange with 128-row expert tiles on TP4

Test [the 2K kernel result](tall.md#testing-both-techniques-in-the-same-2k-layer)
in the serving group after the [two previous boots](tall.md).
The previous plan used 64-row tiles for the short-column exchange
and 128-row tiles only for 8,192 rows and up. The new [joint profile](joint.json)
uses the same 128-row geometry inside the exchange at 1,536–3,072 rows.
It keeps the changes disjoint from decode and from inactive TP shapes.
No changes to precision, model 1017, scheduling, the 16,384-token batch,
16,192 prefill threshold, 32 streams, 64 KiB kernel or 2,560 replay.

**Decision.** Leave this change in the experiment. Two boots fell
1.33% below the previous mean at 2K, despite the better median latency.
Against 1209 they were 15.24% under at 2K and 0.58% under at 32K.
64K and 128K were 1.18% and 2.12% over. The warm prefix mean was
151 ms, 62 ms better than 1209. Cold prefix averaged 3,075 ms, 16 ms
slower. The 2K gap remains substantial even on the faster boot.

Both runs flagged 2K in the CLI and passed all five quality tests.
Across both, all 136 six-token generation checks agreed with the
2,560 replay reference on token IDs, chosen log probabilities and
top-five maps. There were 36 advanced cache hits. All 62 exact-length
requests and four warmups matched the earlier score fingerprints. No
sample was discarded. Minimum free memory was 15.03 GiB with no swap
growth or thermal slowdown. First use of the joint tile and the
column exchange was recorded on all four ranks at 1,744 rows on both
boots. These are warmup markers.

A separate [timing study](delays.md) measures foreground waits at
2,000 and 2,048 rows. It is excluded from all uninstrumented means
in this report.

## Why the short-input gap matters

The nominal 2K filler is 2,000 prompt tokens in this run. 1209 used
2,000 or 2,001, and its CED code defaults to 128 retained rows. As a direct
comparison of the plans, look at decoder layers 21–39 after the
full-resolution boundary. With a single complete prefill and no
prompt log probabilities, the 128-row plan uses 19 × 128 = 2,432
input rows across these layers. The per-layer replay in this
experiment uses `min(available, 128 * (40 - layer))`. The available
width starts at the prompt length capped by 2,560 and takes the
previous layer's retained width thereafter.

| Available | 128 replay | 2,560 replay | Decoder layers with 1,536–3,072 rows |
|---:|---:|---:|---:|
| 2,000 | 2,432 | 23,360 | 8 |
| 2,048 | 2,432 | 23,552 | 8 |
| 2,560 | 2,432 | 24,320 | 8 |

These are layer input counts. The causal expert mask can skip an
additional prefix after KV work, and the number of padded expert rows
depends on routing. The ratios do not predict a runtime ratio. At 2K,
20 encoder layers also receive 2,000 rows each. At longer prompt sizes
encoder work grows with the prompt while the decoder replay stays
bounded. The [earlier stage timings](flow.md) explain why a local
saving of roughly 0.2 ms in one projection chain cannot recover
the whole 56 ms shortfall of the previous profile.

## Method

Base 684f15c310cdd47a9d99d11b431778b45cc5d108. Trial 29d5473793e316476d79b2e687a524d8d05999b1.
Use [the integrated test commands](service.md#reproduce-the-four-node-measurements)
and [the same controller and 1209 reference as the preceding pair](tall.md#combined-serving-comparison).
The observed window was `dgx1-1797174836`, holder `spark-lab: c82-span`.
Use a fresh window token on reruns and check all holds and requests.
Set `rev=29d5473793e316476d79b2e687a524d8d05999b1`, `arm=joint` and
`label=joint1`, then `joint2` for the repeat boot. For both use
`ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json`.
Both starts require clean preflight and the same r21 image.
Run [test_tall.py](test_tall.py) as in the previous trial, with the
previous variant then with `+joint` appended. Both checks and all
49 existing depth tests passed.

The first use markers are `CED joint expert tiles active` and
`CED column exchange active`. Compare their row counts in each rank's
container log on each boot. They confirm path selection, including
warmup. The [audit](check_joint_service.py) also checks every
fingerprint against both previous boots. Use `python3 -B "$E/check_joint_service.py"`.

## Prompt lengths and observed latency

Sonar reports a representative count in each point. Use the actual
length and TTFT of **each** sample to recompute the mean of the three
rates. [Per-request counts](sample_lengths.json) match across all
twelve trial boots. The [1209 record](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json)
has slightly different counts. The audit checks 52 means, including
the four reference points.

| Nominal size | 1209 sample lengths | Trial sample lengths |
|---:|---|---|
| 2K | 2,001 / 2,000 / 2,000 | 2,000 / 2,000 / 2,000 |
| 32K | 31,797 / 31,799 / 31,797 | 31,798 / 31,799 / 31,797 |
| 64K | 63,583 / 63,583 / 63,583 | 63,584 / 63,583 / 63,583 |
| 128K | 127,152 / 127,154 / 127,153 | 127,154 / 127,154 / 127,154 |

| Nominal 2K | First boot ms | Second boot ms | Mean ms | Median ms |
|---|---|---|---:|---:|
| Previous | 397.5 / 398.5 / 398.1 | 396.7 / 400.2 / 399.1 | 398.35 | 398.30 |
| Joint | 394.1 / 396.6 / 395.7 | 451.7 / 396.1 / 394.2 | 404.73 | 395.90 |

Both boots of the previous profile used the 64-row tile at 2K. The
new first boot improved by 0.73% over that pair. The second started
with a 451.7 ms sample, included in all statistics. The 2.4 ms
median improvement and 6.38 ms mean regression can coexist.
The mean of per-request rates and the reciprocal of mean latency
give different results. Use the former for comparison with 1209.
This boot had no recorded thermal slowdown or swap growth. There is no recorded trace attributing this one
slow sample to any individual kernel or peer.

### Cold prefill and prefix latency

Prompt tokens/s for the Sonar filler workload, seed zero. Each boot
has three repetitions at every nominal size. Rates use the actual
prompt lengths. The last column estimates time over the target as the
trial's token count times the difference in reciprocal mean rates.
Positive time means slower. Actual lengths appear above. These estimates use the first sample’s
token count at each size as a common length for comparing rates.

| Nominal | 1209 | Previous | Joint 1 | Joint 2 | Joint mean ± 95% | vs 1209 | Δ ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 5844.37 | 5020.75 | 5057.35 | 4850.17 | 4953.76 ± 1316.24 | -15.24% | +61.52 |
| 32768 | 10431.55 | 10402.53 | 10377.95 | 10363.48 | 10370.72 ± 91.92 | -0.58% | +17.88 |
| 65536 | 10589.95 | 10696.68 | 10698.52 | 10732.06 | 10715.29 ± 213.08 | +1.18% | -70.24 |
| 131072 | 10630.93 | 10852.85 | 10843.56 | 10868.29 | 10855.93 ± 157.10 | +2.12% | -247.89 |

Separate prefix test in milliseconds. Each boot measured three cold
and six warm requests. All warm runs reported over 99% cache hits.

| Prefix | 1209 | Previous | Joint 1 | Joint 2 | Joint mean ± 95% |
|---|---:|---:|---:|---:|---:|
| cold | 3059 | 3067.5 | 3087.0 | 3063.0 | 3075.0 ± 152.5 |
| warm | 213 | 150.0 | 151.0 | 151.0 | 151.0 ± 0.0 |

Both tables show two-sided 95% Student t half-widths across the two
boot means (one degree of freedom). The 1209 target stays fixed.
Small differences may reflect run-to-run variation. The two previous
boots came from an earlier window. The order was not randomized.

Minimum available memory was 15.03 GiB. See [the samples](joint_service.json)
for every boot, comparison failure, first-use message and resource
summary. Run `python3 -B $E/check_joint_service.py` from the checkout.

### Exact lengths

Time to first token in milliseconds from server counters on cold token
ID inputs, one request per length and boot. The difference is against
the earlier combined pair. There is no matching 1209 exact-length
record for this sweep. Each request generated one token. These checks
do not measure accuracy on RIPAL, GPQA or simultaneous requests.

| Input tokens | Previous | Joint 1 | Joint 2 | Joint mean ± 95% | Δ ms | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.52 | 47.32 | 48.15 | 47.74 ± 5.23 | +0.21 | +0.45% |
| 2 | 44.36 | 43.83 | 44.71 | 44.27 ± 5.58 | -0.09 | -0.20% |
| 4 | 45.05 | 44.71 | 45.25 | 44.98 ± 3.41 | -0.07 | -0.16% |
| 8 | 51.35 | 50.65 | 51.57 | 51.11 ± 5.84 | -0.24 | -0.47% |
| 16 | 59.66 | 59.39 | 59.09 | 59.24 ± 1.91 | -0.42 | -0.71% |
| 32 | 72.32 | 72.96 | 72.89 | 72.92 ± 0.45 | +0.60 | +0.83% |
| 64 | 91.85 | 92.67 | 90.84 | 91.75 ± 11.66 | -0.09 | -0.10% |
| 127 | 117.73 | 116.75 | 116.08 | 116.42 ± 4.27 | -1.32 | -1.12% |
| 128 | 117.95 | 116.56 | 117.48 | 117.02 ± 5.89 | -0.93 | -0.79% |
| 129 | 120.56 | 120.67 | 121.27 | 120.97 ± 3.81 | +0.42 | +0.35% |
| 218 | 158.41 | 157.77 | 158.72 | 158.25 ± 6.04 | -0.16 | -0.10% |
| 219 | 153.20 | 151.90 | 150.93 | 151.41 ± 6.14 | -1.79 | -1.17% |
| 256 | 173.09 | 159.10 | 159.94 | 159.52 ± 5.34 | -13.57 | -7.84% |
| 512 | 219.19 | 217.81 | 219.58 | 218.70 ± 11.20 | -0.49 | -0.23% |
| 513 | 218.67 | 217.37 | 216.35 | 216.86 ± 6.52 | -1.81 | -0.83% |
| 1024 | 286.94 | 290.07 | 285.26 | 287.67 ± 30.56 | +0.72 | +0.25% |
| 2048 | 410.02 | 382.79 | 383.55 | 383.17 ± 4.80 | -26.84 | -6.55% |
| 2559 | 437.41 | 433.54 | 434.39 | 433.97 ± 5.41 | -3.45 | -0.79% |
| 2560 | 438.66 | 431.84 | 438.34 | 435.09 ± 41.29 | -3.56 | -0.81% |
| 2561 | 452.36 | 445.85 | 446.60 | 446.23 ± 4.75 | -6.13 | -1.35% |
| 4096 | 605.14 | 609.76 | 605.81 | 607.79 ± 25.13 | +2.65 | +0.44% |
| 8192 | 966.94 | 960.70 | 965.38 | 963.04 ± 29.74 | -3.89 | -0.40% |
| 16192 | 1620.31 | 1616.20 | 1625.85 | 1621.02 ± 61.31 | +0.71 | +0.04% |
| 16193 | 1903.43 | 1886.45 | 1887.62 | 1887.03 ± 7.46 | -16.40 | -0.86% |
| 16384 | 1994.68 | 1960.08 | 1964.61 | 1962.34 ± 28.80 | -32.34 | -1.62% |
| 32768 | 3421.31 | 3456.82 | 3417.95 | 3437.39 ± 247.00 | +16.08 | +0.47% |
| 65536 | 6370.74 | 6365.62 | 6336.41 | 6351.01 ± 185.59 | -19.73 | -0.31% |
| 131072 | 12161.96 | 12252.03 | 12193.22 | 12222.62 ± 373.63 | +60.66 | +0.50% |
| 262144 | 24123.67 | 24087.60 | 24219.53 | 24153.56 ± 838.15 | +29.89 | +0.12% |
| 524288 | 49422.82 | 49288.17 | 49355.42 | 49321.79 ± 427.25 | -101.03 | -0.20% |
| 1048575 | 102877.94 | 102701.06 | 103006.16 | 102853.61 ± 1938.35 | -24.33 | -0.02% |
