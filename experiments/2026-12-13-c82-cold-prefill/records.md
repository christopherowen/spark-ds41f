# Earlier TP4 bests by measure

Compare [the latest two boots](coverage_service.md) with the earlier
measurements in the same investigation and the published TP4 runs.
The strict test requires **both** boots to match or beat each earlier
best. The current column is the mean of the two boot means. A rate
change above zero and a time change below zero are improvements.
The deltas compare means with earlier observations. Selecting the best
of many noisy measurements makes this a stringent target. It cannot
establish statistical significance or identify a cause.

## Sonar

[History](history.json) preserves all 76 saved Sonar reports from the
CED and cold-prefill trials, including partial screens, different repeat
counts and both latest boots. The two immutable release manifests are
separate. Only TP4, the same pinned client, seed 0, filler text and
three successful repetitions enter the nominal comparison. A prefix
point requires three successful 32K runs. One boot means the run
mean, never its fastest request. The earlier pair columns use repeated
measurements with five quality passes, grouped by source revision
and profile. A profile that switches policies during a screen cannot
supply a pair. The two releases contribute recorded results only.
The reports differ in suite order, model code and actual token counts.

The earlier 2K pair short and the warm pair fast used the 128-token
replay. The 138 ms group1 used a separate burst policy. Group2 ran
at a different revision, so the two do not form a pair. For the
2,560-token profiles with full score checks, the earlier 2K leader
was native at 5,061.45 tok/s, and the warm leader was band at
143.50 ms. The current 150.50 ms is 7 ms slower than band. Preserve
both the shorter-replay targets and the fixed-configuration comparison
in [the paired table](README.md#current-tp4-comparison).

| Measure | Earlier boot or release | Best | Earlier pair | Best mean | Current mean | Δ vs best | Δ vs pair | Boots matching best |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 2K tok/s | 1126 | 5,927.725 | short1/short2 | 5,842.284 | 5,232.467 | -11.73% | -10.44% | 0/2 |
| 32K tok/s | suffix2 | 10,449.677 | suffix1/suffix2 | 10,438.356 | 10,518.806 | +0.66% | +0.77% | 2/2 |
| 64K tok/s | native2 | 10,817.080 | padded1/padded2 | 10,784.587 | 10,729.165 | -0.81% | -0.51% | 0/2 |
| 128K tok/s | reuse1 | 10,917.142 | native1/native2 | 10,898.199 | 10,957.068 | +0.37% | +0.54% | 2/2 |
| Cold prefix ms | suffix2 | 3,055.000 | suffix1/suffix2, native1/native2 | 3,061.500 | 3,041.500 | -13.500 | -20.000 | 2/2 |
| Warm prefix ms | group1 | 138.000 | fast1/fast2 | 141.500 | 150.500 | +12.500 | +9.000 | 0/2 |

Both boots matched or beat the earlier best on 3 of 6 measures.

## Exact inputs

The next table uses server TTFT for one cold score probe per length
per boot. It is separate from Sonar client timing. The references
include both [initial controls](lengths.md) and each subsequent
paired profile. The initial span pairs follow the two revisions
of their original experiment. Padded used boots 1 and 2 for Sonar
and 1 and 3 for this sweep. Each request must have the same seed,
input length and output fingerprint as the control. No warmup
contributes to the timing. A one-request difference at a short
length is especially sensitive to jitter.

| Measure | Earlier boot or release | Best | Earlier pair | Best mean | Current mean | Δ vs best | Δ vs pair | Boots matching best |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 1 token, ms | ahead1 | 46.778 | spanB | 46.922 | 47.606 | +0.829 | +0.685 | 0/2 |
| 2 tokens, ms | joint1 | 43.833 | joint | 44.272 | 44.673 | +0.840 | +0.401 | 0/2 |
| 4 tokens, ms | ahead1 | 44.697 | long | 44.831 | 45.503 | +0.806 | +0.672 | 0/2 |
| 8 tokens, ms | wave2 | 49.092 | wave | 49.140 | 50.545 | +1.454 | +1.405 | 0/2 |
| 16 tokens, ms | band2 | 57.544 | spanA | 58.444 | 59.007 | +1.463 | +0.563 | 0/2 |
| 32 tokens, ms | native2 | 69.887 | native | 71.605 | 71.806 | +1.920 | +0.201 | 0/2 |
| 64 tokens, ms | ahead2 | 89.298 | ahead | 89.684 | 90.984 | +1.686 | +1.300 | 0/2 |
| 127 tokens, ms | ahead1 | 114.050 | ahead | 114.714 | 116.137 | +2.087 | +1.423 | 0/2 |
| 128 tokens, ms | ahead1 | 115.113 | ahead | 115.132 | 115.457 | +0.344 | +0.325 | 0/2 |
| 129 tokens, ms | native1 | 117.960 | native | 119.853 | 119.356 | +1.396 | -0.496 | 0/2 |
| 218 tokens, ms | wave1 | 155.476 | wave | 155.911 | 155.943 | +0.467 | +0.031 | 0/2 |
| 219 tokens, ms | compact1 | 149.943 | compact | 150.218 | 149.674 | -0.269 | -0.545 | 1/2 |
| 256 tokens, ms | ahead2 | 157.557 | ahead | 158.448 | 157.776 | +0.220 | -0.672 | 1/2 |
| 512 tokens, ms | compact1 | 215.328 | compact | 217.760 | 218.554 | +3.226 | +0.794 | 0/2 |
| 513 tokens, ms | ahead2 | 213.132 | ahead | 214.510 | 214.407 | +1.274 | -0.103 | 0/2 |
| 1,024 tokens, ms | ahead1 | 283.861 | ahead | 284.325 | 284.167 | +0.306 | -0.158 | 0/2 |
| 2,048 tokens, ms | wave2 | 381.736 | wave | 382.869 | 376.860 | -4.875 | -6.009 | 2/2 |
| 2,559 tokens, ms | native2 | 429.454 | native | 431.555 | 425.793 | -3.660 | -5.761 | 2/2 |
| 2,560 tokens, ms | joint1 | 431.844 | native | 432.733 | 421.548 | -10.296 | -11.185 | 2/2 |
| 2,561 tokens, ms | native2 | 442.792 | native | 444.251 | 434.511 | -8.281 | -9.740 | 2/2 |
| 4,096 tokens, ms | native2 | 600.070 | native | 600.309 | 604.287 | +4.217 | +3.978 | 1/2 |
| 8,192 tokens, ms | native2 | 956.621 | native | 958.165 | 969.450 | +12.829 | +11.285 | 1/2 |
| 16,192 tokens, ms | native1 | 1,614.379 | native | 1,615.731 | 1,614.692 | +0.313 | -1.038 | 1/2 |
| 16,193 tokens, ms | padded3 | 1,884.513 | padded | 1,886.634 | 1,869.910 | -14.604 | -16.724 | 2/2 |
| 16,384 tokens, ms | compact1 | 1,956.527 | padded | 1,958.096 | 1,946.882 | -9.646 | -11.215 | 2/2 |
| 32,768 tokens, ms | padded3 | 3,400.375 | padded | 3,402.280 | 3,371.713 | -28.663 | -30.567 | 2/2 |
| 65,536 tokens, ms | compact1 | 6,317.590 | compact | 6,324.548 | 6,412.605 | +95.015 | +88.058 | 1/2 |
| 131,072 tokens, ms | padded3 | 12,053.746 | padded | 12,076.075 | 11,998.243 | -55.503 | -77.832 | 2/2 |
| 262,144 tokens, ms | wave1 | 23,994.144 | reuse | 24,123.668 | 23,968.936 | -25.207 | -154.732 | 1/2 |
| 524,288 tokens, ms | native2 | 48,930.583 | native | 48,963.765 | 48,964.381 | +33.798 | +0.615 | 0/2 |
| 1,048,575 tokens, ms | suffix1 | 102,413.687 | padded | 102,694.256 | 102,369.172 | -44.515 | -325.084 | 1/2 |

Both boots matched or beat the earlier best on 8 of 31 measures.

## Reproduction

From the repository root, using the saved evidence, run

```sh
E=experiments/2026-12-13-c82-cold-prefill
python3 -B "$E/check_coverage.py"
python3 -B "$E/standings.py"
python3 -B "$E/records.py"
python3 -B "$E/records.py" --require-all
```

The last command exits 1 on this data. It requires the earlier best
at every point on each boot. There is no averaging of gains across
sizes. These checks are offline and add no serving overhead. The
raw collector commands are in [the service record](coverage_service.md#reproduction).
