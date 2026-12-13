# Expert weight reuse on TP4

Test whether reusing each tile of expert weights for more rows helps
the large encoder while short column exchange remains effective on
smaller inputs. The input sequence, number of admitted rows, checkpoint,
grouped GEMM K order, SwiGLU rounding, activation quantization and rank
order stay fixed. All numbers are diagnostic.

**Result.** In two boots on the 64 KiB ring the combined path averaged
+1.01% and +2.09% against the 1209 prompt rates at nominal 64K and 128K.
Both boots beat those two recorded points. At 32K one boot was faster
and the other slower, averaging −0.28%. At 2K the long tile is inactive,
and both boots remained short, averaging −14.09% (56.14 ms). Relative
to short columns alone the mean rates changed by −0.31%, +3.78%,
+3.02% and +3.28%. Do not claim a new record from two boots. The
short and medium targets are still open. Keep this trial separate
from candidate 82.

Both runs passed five quality cases each and returned a benchmark exit
of 1 for the 2K comparison. The exact generation checks matched on
136 requests, 816 generated tokens, chosen and top-five scores and
36 advanced prefix hits. No swap growth, thermal slowdown or discarded
samples. Warm prefix time was 150 ms in both, 63 ms below 1209.
The earlier short-column pair was faster still at 143.5 ms. Cold
prefix time averaged 3,067.5 ms, 8.5 ms above 1209.

## Kernel comparison

The [count bound](tile_bounds.py) uses the [existing per-layer
trace](layers.json). If expert i has t_i nonempty 64-row tiles, it needs
ceil(t_i/2) 128-row tiles. With e active experts and T total 64-row tiles,
the possible totals range from max(e, ceil(T/2)) through floor((T+e)/2).
The following sums over 20 encoder layers give bounds on issued weight
tiles and padded multiply work. Cache hits determine actual DRAM traffic.

| Rows | 64-row tiles | 128-row range | Min fewer tiles | Max extra padded work |
|---:|---:|---:|---:|---:|
| 2,000 | 5,279 | 2,646–3,615 | 31.52% | 36.96% |
| 3,987 | 8,992 | 4,501–5,492 | 38.92% | 22.15% |
| 13,810 | 26,867 | 13,440–14,158 | 47.30% | 5.39% |
| 15,607 | 30,274 | 15,140–15,866 | 47.59% | 4.82% |

Use a separate, clean DGX4 checkout at 113b4e00501bcaf61ca95fce4cdf31eb6181a5d3.
The group was idle, reserved under c82-tall and jointly stopped per
[the window rules](../../docs/lab.md). Use [the kernel commands and r21
image](pipeline.md#reproduce-the-isolated-runs), replacing the environment line inside
`run_screen` with `export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge`.
The start temperatures were 43 and 49 °C. Both runs completed. The
controller restored 1209 on all four nodes, closed at 14:36 UTC and
passed the independent health and model checks.

```sh
python3 -B "$E/tile_bounds.py"
run_screen tall          # hi1
run_screen tall graph    # hi2
# From the evidence commit
python3 -B "$E/check_tall.py"
```

[All samples](tall_runs.json) use ten alternating CUDA event timings per
case and variant. Compare medians with 64 rows, 128 columns, three stages
and 128 threads. Each alternative has two stages, still with 128 columns.
The timed chain includes dispatch, both routed projections and the
ordered combine with supplied shared rows. The [test](tall.py) verifies
BF16 bits before and after timing, including masks, poisoned buffers,
skewed routing and full-density cases. All 34 cases in each mode passed.
It excludes cross-rank communication and the shared projection itself.

| Rows / threads | <8,192 eager | <8,192 replay | ≥8,192 eager | ≥8,192 replay |
|---|---:|---:|---:|---:|
| 64 / 128 | +1.40% | +1.62% | +0.20% | +0.56% |
| 96 / 128 | −1.23% | −0.43% | −3.86% | −3.06% |
| 128 / 128 | +1.00% | +1.28% | −2.10% | −1.70% |
| 128 / 256 | −0.67% | −2.20% | −8.33% | −8.31% |

Negative values mean lower elapsed time. The 128-row, 256-thread path won
17/17 large cases in both modes and only 11/17 and 10/17 small ones. It
issued 47.64% fewer weight tiles in the median large case. The large
72-expert subset used 48.66% fewer tiles and took 10.17% less time eager
and 9.68% less in graph replay. Peak allocated bytes were 4,815,296,512
and 4,816,279,552. Its additional workspace was about 254 MiB per rank.

## Combined serving comparison

At e9a83bd0675254d19a19f76191e6585eb3abcfa9, [reuse.json](reuse.json)
adds the long tile path to [short columns](bands.json). Both settings
are fixed for all requests in the run. At 1,536–3,072 rows keep the
existing 64-row expert tile and exchange four successive column
groups. At 8,192 rows and above use the 128-row tile and full-width
exchange. The switches depend on actual routed rows in each call.
One long input can use both, in different layers. Retain the previous
path between the two ranges. The idle plan, decode kernels, weights,
CED replay of 2,560 and all batch settings are unchanged. The separate
[tall profile](tall.json) defines the large tile in isolation and has
no serving result in this comparison. The earlier two short-column
boots supply the control for this single additional change.

The [CPU checks](test_tall.py) exercise dispatch and kernel arguments,
fusion, workspace capacity and unsupported shapes. Run at the serving
revision in the pinned r21 container with the read-only trial and
package mounts in [the kernel protocol](pipeline.md#reproduce-the-isolated-runs).
Use the same PYTHONPATH and this invocation without GPU access.

```sh
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall
cd /trial
python3 -B test_tall.py
```

All 49 existing depth tests also passed. Run both fresh boots with
[the integrated test commands](service.md#reproduce-the-four-node-measurements), window
`dgx1-1797172880` on this run. Set `rev=e9a83bd0675254d19a19f76191e6585eb3abcfa9`,
`arm=reuse`, `label=reuse1` then `reuse2`. For **both** boots set
`ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json` in
place of the earlier conditional. Run the exact-length check using
the same controller checkout and the new window token. Inspect
`CED column exchange active` and `CED tall expert tiles active`
on all four ranks for each boot. They log first use, which can occur
during warmup, and cannot attribute timing to a particular layer.

The [exact-length sweep](range_exact.py) matched both earlier short-only
boots on all 62 measured inputs and four warmups including token and
top-five score fingerprints. At the maximum of 1,048,575 prompt tokens
plus one output token the two-boot mean fell 3.19%, from 106.27 to
102.88 seconds. Keep the 431.10 ms observation at exactly 2,048 tokens
in the second boot. The server measured 428.71 ms of that request in
prefill. Its prefill warmup was 390.07 ms. The record does not explain
this timing difference. All six nominal 2K Sonar measurements with
2,000 prompt tokens were between 396.7 and 400.2 ms.

### Cold prefill and prefix latency

Prompt tokens/s for the Sonar filler workload, seed zero. Each boot
has three repetitions at every nominal size. Rates use the actual
prompt lengths. The last column estimates time over the target as the
trial's token count times the difference in reciprocal mean rates.
Positive time means slower. See the [earlier table](service.md#current-target)
for actual prompt lengths and the separate exact-length protocol.

| Nominal | 1209 | Short alone | Combined 1 | Combined 2 | Combined mean ± 95% | vs 1209 | Δ ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 5844.37 | 5036.16 | 5024.71 | 5016.79 | 5020.75 ± 50.32 | -14.09% | +56.14 |
| 32768 | 10431.55 | 10023.57 | 10446.25 | 10358.81 | 10402.53 ± 555.53 | -0.28% | +8.50 |
| 65536 | 10589.95 | 10383.41 | 10659.54 | 10733.81 | 10696.68 ± 471.84 | +1.01% | -59.91 |
| 131072 | 10630.93 | 10508.53 | 10917.14 | 10788.57 | 10852.85 ± 816.86 | +2.09% | -244.58 |

Separate prefix test in milliseconds. Each boot measured three cold
and six warm requests. All warm runs reported over 99% cache hits.

| Prefix | 1209 | Short alone | Combined 1 | Combined 2 | Combined mean ± 95% |
|---|---:|---:|---:|---:|---:|
| cold | 3059 | 3174.5 | 3056.0 | 3079.0 | 3067.5 ± 146.1 |
| warm | 213 | 143.5 | 150.0 | 150.0 | 150.0 ± 0.0 |

Both tables show two-sided 95% Student t half-widths across the two
boot means (one degree of freedom). The 1209 target stays fixed.
Small differences may reflect run-to-run variation. The two short-only
boots came from an earlier window. The order was not randomized.

Minimum available memory was 14.90 GiB. See [the samples](reuse_service.json)
for every boot, comparison failure, first-use message and resource
summary. Run `python3 -B $E/check_reuse.py` from the checkout.

### Exact lengths

Time to first token in milliseconds from server counters on cold token
ID inputs, one request per length and boot. The difference is against
the earlier short-column pair. There is no matching 1209 exact-length
record for this sweep. Each request generated one token. These checks
do not measure accuracy on RIPAL, GPQA or simultaneous requests.

| Input tokens | Short alone | Combined 1 | Combined 2 | Combined mean ± 95% | Δ ms | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.81 | 47.11 | 47.93 | 47.52 ± 5.22 | -0.28 | -0.59% |
| 2 | 44.34 | 44.34 | 44.39 | 44.36 ± 0.31 | +0.02 | +0.04% |
| 4 | 45.10 | 45.08 | 45.03 | 45.05 ± 0.30 | -0.05 | -0.11% |
| 8 | 49.72 | 51.06 | 51.64 | 51.35 ± 3.73 | +1.63 | +3.28% |
| 16 | 59.43 | 60.33 | 58.99 | 59.66 ± 8.51 | +0.23 | +0.38% |
| 32 | 73.72 | 71.90 | 72.73 | 72.32 ± 5.26 | -1.40 | -1.90% |
| 64 | 91.16 | 91.10 | 92.60 | 91.85 ± 9.54 | +0.68 | +0.75% |
| 127 | 119.07 | 116.25 | 119.22 | 117.73 ± 18.87 | -1.33 | -1.12% |
| 128 | 117.61 | 117.47 | 118.42 | 117.95 ± 6.03 | +0.34 | +0.29% |
| 129 | 120.37 | 119.96 | 121.15 | 120.56 ± 7.53 | +0.19 | +0.16% |
| 218 | 167.29 | 158.15 | 158.67 | 158.41 ± 3.30 | -8.88 | -5.31% |
| 219 | 151.61 | 153.31 | 153.09 | 153.20 ± 1.40 | +1.60 | +1.05% |
| 256 | 160.56 | 161.53 | 184.65 | 173.09 ± 146.83 | +12.53 | +7.80% |
| 512 | 218.43 | 218.85 | 219.52 | 219.19 ± 4.24 | +0.76 | +0.35% |
| 513 | 216.39 | 216.76 | 220.57 | 218.67 ± 24.23 | +2.28 | +1.05% |
| 1024 | 288.96 | 286.92 | 286.96 | 286.94 ± 0.24 | -2.02 | -0.70% |
| 2048 | 389.72 | 388.94 | 431.10 | 410.02 ± 267.85 | +20.29 | +5.21% |
| 2559 | 441.46 | 436.01 | 438.82 | 437.41 ± 17.84 | -4.04 | -0.92% |
| 2560 | 439.50 | 438.96 | 438.35 | 438.66 ± 3.84 | -0.84 | -0.19% |
| 2561 | 452.58 | 450.07 | 454.65 | 452.36 ± 29.08 | -0.22 | -0.05% |
| 4096 | 606.24 | 601.66 | 608.62 | 605.14 ± 44.18 | -1.10 | -0.18% |
| 8192 | 992.94 | 965.23 | 968.65 | 966.94 ± 21.72 | -26.00 | -2.62% |
| 16192 | 1676.49 | 1615.31 | 1625.32 | 1620.31 ± 63.55 | -56.18 | -3.35% |
| 16193 | 1951.78 | 1913.28 | 1893.58 | 1903.43 ± 125.17 | -48.35 | -2.48% |
| 16384 | 2037.35 | 2017.93 | 1971.44 | 1994.68 ± 295.32 | -42.66 | -2.09% |
| 32768 | 3544.13 | 3408.99 | 3433.62 | 3421.31 ± 156.49 | -122.82 | -3.47% |
| 65536 | 6584.05 | 6391.37 | 6350.11 | 6370.74 ± 262.08 | -213.31 | -3.24% |
| 131072 | 12559.93 | 12068.68 | 12255.25 | 12161.96 ± 1185.31 | -397.97 | -3.17% |
| 262144 | 24880.33 | 24109.50 | 24137.83 | 24123.67 ± 180.00 | -756.66 | -3.04% |
| 524288 | 50891.32 | 49371.97 | 49473.68 | 49422.82 ± 646.16 | -1468.50 | -2.89% |
| 1048575 | 106271.05 | 102641.72 | 103114.15 | 102877.94 ± 3001.41 | -3393.11 | -3.19% |

## Testing both techniques in the same 2K layer

The serving trial combines two size ranges. A separate [local
comparison](joint.py) tests the other possibility, putting the larger
tile and 128-column down projection in the **same** layer. The base is
the serving short-column kernel with 64 rows, 128 threads, three
stages and four exchanges of 1,280 columns each. Keep the 128-column
projection and its eviction policy for every alternative. Use two
stages and 256 threads in gate/up alone, in both projections at 64 or
128 rows, or two stages and 128 threads in both projections at 96 rows.
All plans use the same prepared weights, activations and ordered BF16
combine. A loopback copies peer slots on the side stream. This charges
for local exchange and assembly, and excludes physical network time.

Use the [isolated commands](pipeline.md#reproduce-the-isolated-runs)
with the four-node group jointly stopped after the two serving boots,
fresh checks of the holds and an idle GPU. Use a separate DGX4 checkout
at cd892111540d4e77642fcb3f06a19997616447d8, setting
`SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands` inside
`run_screen`. Keep the same r21 image and read-only mounts.

```sh
run_screen joint          # jc1
run_screen joint graph    # jc2
# From the evidence commit
python3 -B "$E/check_joint.py"
```

Both [runs](joint_runs.json) started at 46 °C and passed all 22
bit comparisons each with a peak allocation of 3,537,717,248 bytes.
The table reports median time changes and cases faster than the
short-column plan using the same ten alternating samples as above.
The final two columns isolate the four patterns at Sonar's actual
2,000 rows. The 96-expert group includes masked odd tails.

| Rows, projections changed | Eager | Graph | 96 experts eager | 96 experts graph | 384 experts eager | 384 experts graph | 2,000 eager | 2,000 graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64, gate only | 0.45% (8/22) | 0.93% (8/22) | 0.98% (1/12) | 1.27% (0/12) | -1.14% (7/10) | -1.12% (8/10) | 0.06% (2/4) | -0.01% (2/4) |
| 64, both projections | -0.92% (17/22) | -0.35% (14/22) | -0.92% (11/12) | -0.10% (7/12) | -0.87% (6/10) | -0.63% (7/10) | -0.36% (3/4) | -0.33% (3/4) |
| 96, both projections | -2.00% (16/22) | -2.10% (17/22) | -2.22% (9/12) | -2.10% (9/12) | -1.24% (7/10) | -2.25% (8/10) | 0.25% (2/4) | -1.01% (3/4) |
| 128, both projections | -2.61% (16/22) | -3.68% (19/22) | -6.02% (11/12) | -5.55% (12/12) | -0.31% (5/10) | -2.25% (7/10) | -3.27% (3/4) | -3.56% (4/4) |

The 128-row option saved 171–210 µs per eager invocation at 2,000
rows with 96 eligible experts and 156–212 µs with graph replay. This
is a local estimate with synthetic routing. With all 384 experts
eligible, the eager case ranged from 121 µs faster to 116 µs slower.
The two tests include exact 2,048 rows in addition to the nominal
2K workload. They cannot establish an end-to-end gain. The 2K
shortfall of 56.14 ms is substantially larger than these local
savings, even if a 210 µs saving repeated on all 40 layers. The
decoder actually shrinks below the short-column threshold.

## Return to production

Use the [restoration procedure](service.md#reproduce-the-four-node-measurements)
with `reuse.json` as the last profile. The coordinated stop preceded
the two isolated runs. After both runs, synchronize the production
revision and verify the start plan before closing the window.

The controller restored commit 55e1e3c915fc5e3fe674e75171d0998b6421224d
with the original 1209 image on all four nodes. It checked the service
and released the hold at 15:09:56 UTC. Independent checks found
four clean checkouts and matching running digests, HTTP 200 on health
and the stock and weightless aliases with 1,048,576 positions. The
existing fragmentation advisory on the two middle ranks remains.
