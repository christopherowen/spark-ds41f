# TP4 cold prefill with a 2,560-token reconstruction window

Candidate 82 starts at e147362dc33d3732df7cc90fe24e71ed531fc7b6.
The control ports distributed decoder replay from f116a92753f onto
r21, keeping the 1209 idle-admission timing and prefix reuse guards.
Use the 2,560-token numerical reference for the trial and preserve
the best earlier performance at each point, including 1209 and 1126.
Every variant inherits the deployment batch settings. Require exact token and score parity before considering
the timings. This record covers model 1017. The release configuration is unchanged.

## Current TP4 comparison

**[Two complete boots](coverage_service.md) averaged 5,232.47 tok/s
at nominal 2K.** The 382.25 ms client mean saved 12.90 ms against
native and still needs 39.98 ms to match 1209. Keep the 2,560-token
replay and batch settings fixed. Both boots beat the prior 32K,
128K and cold prefix records. The 2K, 64K and warm prefix targets
remain open. No promotion or change to candidate-82.

[Track each earlier best](records.md) including 1126, 1209, individual
boots, pairs and the 31 exact input lengths. Both current boots beat
the earlier exact 2,048-token record. The nominal 2K filler prompts
were 2,000 tokens. They still miss both release references. The
warm target for the paired 2,560-token profiles is 143.5 ms, while
the earlier 128-token pair recorded 141.5 ms. The current average
is 150.5 ms. Faster cold requests cannot offset a warm loss.

The [short comparison](screen.md) favored 128-row expert tiles
and narrower sends together. The [subsequent study](span.md)
found no benefit from grouping more output tiles or changing the
copies. The latest coverage row combines that fixed short plan with
[scale reduction](scales.md), [expert workspace and decoder changes](coverage.md).
The [isolated GPU measurements](crossover.md) found mixed results
for larger tiles at intermediate widths. The earlier native row
remains the immediate control for this comparison.

Higher prefill rates in tokens/s and lower 32K prefix latencies in
milliseconds win. Min GiB gives the lowest available host memory
reported in the three Sonar suites across four nodes and two boots.
Each row keeps one profile and one revision. Scores are means of the
two boot means. Comparisons with 1209 use its published run. The same
Sonar seed and nominal sizes produce [slightly different actual token
counts](joint.md#prompt-lengths-and-observed-latency). Avoid inferring
a win from tiny differences. The linked records include intervals and
slower samples. No trial changes batch settings.

| Run | 2K | 32K | 64K | 128K | Cold ms | Warm ms | Min GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1209 | 5,844.37 | 10,431.55 | 10,589.95 | 10,630.93 | 3,059.00 | 213.00 | — |
| band | 5,036.16 | 10,023.57 | 10,383.41 | 10,508.53 | 3,174.50 | 143.50 | 15.08 |
| long | 4,686.99 | 9,863.01 | 10,219.22 | 10,298.19 | 3,247.00 | 146.50 | 14.71 |
| ahead | 4,667.52 | 10,055.69 | 10,383.96 | 10,562.86 | 3,170.50 | 148.00 | 15.32 |
| stack | 4,996.90 | 10,023.76 | 10,315.55 | 10,449.10 | 3,188.00 | 147.50 | 14.64 |
| reuse | 5,020.75 | 10,402.53 | 10,696.68 | 10,852.85 | 3,067.50 | 150.00 | 14.90 |
| joint | 4,953.76 | 10,370.72 | 10,715.29 | 10,855.93 | 3,075.00 | 151.00 | 15.03 |
| wave | 5,060.86 | 10,357.55 | 10,642.68 | 10,829.42 | 3,069.50 | 150.50 | 14.90 |
| compact | 5,010.12 | 10,318.33 | 10,740.49 | 10,822.82 | 3,095.50 | 149.50 | 15.16 |
| padded | 5,041.06 | 10,403.08 | 10,784.59 | 10,837.05 | 3,088.00 | 147.50 | 15.05 |
| suffix | 5,058.72 | 10,438.36 | 10,732.69 | 10,884.60 | 3,061.50 | 149.00 | 14.97 |
| native | 5,061.45 | 10,418.39 | 10,760.83 | 10,898.20 | 3,061.50 | 147.00 | 14.95 |
| coverage | 5,232.47 | 10,518.81 | 10,729.16 | 10,957.07 | 3,041.50 | 150.50 | 15.03 |

Run `python3 -B experiments/2026-12-13-c82-cold-prefill/standings.py`
from the checkout to reproduce the rows and check token and score
agreement across the measured revisions. Baseline memory is available
in its original manifest. All paired trial rows use CED 2,560.
A match on these cold and cached probes does not guarantee general
model accuracy. The reference uses the 1209 replay policy.

* [band, long, ahead and stack](service.md) test expert exchanges,
  attention lookahead and their interaction.
* [reuse](tall.md) combines short transfers and taller long tiles.
  [joint](joint.md) also uses taller tiles inside short transfers.
  [wave](wave.md) changes the transfer width.
* [compact and padded](compact.md) compare expert storage layouts.
  Padded repeats the reuse profile at the layout trial revision.
  Its second cold length sweep required a separate replacement boot.
* [suffix](suffix.md) avoids work after a decoder row's last cache
  write, using the same dependency rule as causal expert pruning.
* [native](submission.md) retains the suffix optimization and groups
  ten short projections and combines into one host call.
* [coverage](coverage_service.md) tests the fixed joint-wave plan with
  the tighter expert workspace on both boots.

## Tuning the 2K case

[The six 2K Sonar traces](short.md) identify where the GPU time went.
The [single-boot comparison](screen.md) tests the two expert tile
heights and send widths plus attention exchange scheduling.

Before taking the group, check the exact overlay against the same
local image on a separate DGX checkout. The [mount check](check_mounts.py)
resolves inherited mounts, checks both installation paths for each
package file changed since the trial base, and runs its CPU test with
the actual source overlays. Set `base` to the published parent of
the changes under test. Choose the matching profile and test. For
the [tile and copy study](span.md) use the following command.

```sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
base=9b7c348ffdf2d91a83309650e3da1ad81522028e
python3 -B "$E/check_mounts.py" "$image" --base "$base" --profile span.json --test test_span.py
```

Use one reserved window for a queue of prepared changes. Stage the
published revision once when profiles share a revision. Keep a single
unchanged service running for all checks of that profile. A change to
the loaded model code still needs a coordinated start on all ranks.
Restore production once when the window closes. Use the saved 1209
manifest for every comparison.

Screen compatible paths together on one boot. Follow the [reservation, idle and
plan checks](service.md#reproduce-the-four-node-measurements) and
run from the head with the selected profile, unique label and active
`c82-span` window ID. For the tile and copy study, use the matching
`c82-columns` reservation with `--columns-2k` instead.
Send the exact probe first with the pinned client. Keep all samples
and inspect a comparison failure before continuing.

```sh
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
python3 -I -B -u "$W/$E/range_exact.py" --screen-2k "$label" "$window" \
  > "$R/$label.screen" 2> "$R/$label.screen.err" || exit 1
bin/spark --cluster-config "$profile" bench --suites prefill --prefill-text filler \
  --prefill-sizes 2048 --prefill-repeats 3 --seed 0 --compare "$ref" --output "$R/$label"
```

The single cold score probe checks the same 2,000-row path used by
most of the nominal 2K requests. An exact 2,048-row probe can take
[a different projection path](delays.md). Check the prompt seed and
the generated token, chosen score and top-five map against all six
saved 2,000-row probes across two boots. A screen is preliminary.
Compare actual token counts and end-to-end times. Reserve a repeat
boot for a promising result. Only a finalist needs full qualification.

## Earlier measurements

The [follow-up measurements](flow.md) cover the causal routing
mask, decoder exchange, packed attention handoff, rank-by-rank stage
timing and large BF16 projection tiles. The two-dimensional routed
expert test is [below](#two-dimensional-expert-output-tiles).
The [exact-length comparison](lengths.md) covers one prompt token
through the full context limit. It records why the optimized 2,560-row
path now skips routed work that its next layer would discard.

[The first eight boots against 1209](service.md) measure short and
long expert output exchanges, sparse attention and their interaction.
The [kernel record](pipeline.md) includes the mixed-height, loopback,
attention and exact index selection screens. The 1209 reference now
defines the cold target. Older comparisons below retain the original
1126 reference for reproducibility.

[Reusing expert weights on larger tiles](tall.md) tests the combination
of short columns and long expert tiles on two additional boots.
Both clear the recorded 64K and 128K targets. The mean is still
0.28% below 1209 at 32K and 14.09% below at 2K. The separate 2K
kernel comparison covers both changes in one layer.

[Two more boots at 2K](joint.md) put the larger tile inside the
short-column exchange. The median fell by 2.4 ms and the mean rose
by 6.38 ms. See [the actual prompt lengths](joint.md#prompt-lengths-and-observed-latency)
for all twelve boots and the 1209 reference.

[Smaller TP4 transfers](wave.md) put 512 columns at a time through
the ring's 2 MiB limit on eligible short calls. Two fresh boots saved
3.15 ms on average at nominal 2K against the previous 64-row control.
The remaining gap is 52.93 ms against 1209. The 32K mean also remains
under target and only one boot cleared the 64K target.

[TP4 workspace measurements](compact.md) show how storing only live
expert outputs recovers 480 MiB per rank at full size. The [kernel
trials](storage.md) measured both layouts and the paired gate. The
serving trial isolates the output layout, retains all quality checks
and records per-rank memory through the full context sweep.

## Recorded rates

Values are mean prompt tokens/s for the requested prefill sizes.
Cold and warm are separate prefix TTFT measurements in milliseconds.
The last column is minimum available GiB across all four ranks. A dash
means the point was not run. See [samples](serving.json) for each
request's actual prompt length and time in seconds. Results include
the slow first 2K measurements. Use independent boots to judge variation
in end-to-end throughput.

| Boot | 2K | 4K | 32K | 64K | 128K | Cold | Warm | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1126 reference | 5928 | — | 10237 | 10528 | 10638 | 3106 | 203 | 13.85 |
| 1209 reference | 5844 | — | 10432 | 10590 | 10631 | 3059 | 213 | 12.20 |
| ctrl1 | 3743 | — | 9706 | — | — | 3279 | 151 | 15.03 |
| ctrl2 | 3925 | — | 9597 | — | — | 3277 | 152 | 14.97 |
| wide1 | 4317 | — | 9736 | — | — | 3278 | 150 | 14.87 |
| trace1 | 4416 | 6002 | 9746 | — | 10217 | — | — | 14.91 |
| wide2 | 4315 | — | 9787 | 10155 | 10302 | 3266 | 143 | 14.88 |
| line1 | 4463 | — | 9740 | — | — | 3265 | 153 | 14.86 |
| line2 | 4494 | — | 9707 | 10139 | 10275 | 3275 | 151 | 14.98 |
| vsolo1 | 4562 | — | 9872 | — | — | 3213 | 151 | 14.60 |
| al1 | 4645 | — | 9960 | 10371 | 10438 | 3220 | 141 | 14.59 |
| al2 | 4584 | — | 9991 | 10308 | 10473 | 3197 | 150 | 15.37 |

## Result

Compare the arithmetic mean of al1 and al2 with ctrl1 and ctrl2.
The two longer sizes have only the published references for comparison.
The last column is mean request time minus the time to process each
actual prompt at the published 1126 rate. The prefill suite and cold
prefix TTFT use distinct requests.

| Requested | Corrected tok/s | Change from control | Change from 1126 | Time to recover |
|---|---:|---:|---:|---:|
| 2K | 4,614.58 | +20.36% | −22.15% | 96.04 ms |
| 32K | 9,975.83 | +3.36% | −2.56% | 81.53 ms |
| 64K | 10,339.44 | — | −1.79% | 110.04 ms |
| 128K | 10,455.24 | — | −1.72% | 209.20 ms |

Mean cold prefix TTFT fell from 3,278 to 3,208.5 ms, still 102.5 ms
above 1126. Warm TTFT was 141 and 150 ms, averaging 145.5 ms against
151.5 ms for the control and 203 ms for 1126. Two boots support a
warm gain over 1126. The smaller difference from the control needs
more samples.

All ten Sonar runs returned a regression against 1126. Both corrected
boots failed only the 2K threshold. All nine runs with the quality
suite passed 5/5. No samples were discarded. Every run recorded zero
swap and zero slowdown events. Minimum available memory was 14.59 GiB.
The 95% intervals in [the samples](serving.json) are per boot. With
only two boots, avoid inferring significance for small differences.

Keep cdf2a54f585 as an experimental result. The cold target remains
open. The [column-stripe experiment](#reusing-the-expert-output-buffer)
cut the isolated routed chain's time by 11–19% at 2,560 rows. It
also showed regressions outside that range. Account separately for
attention, communication waits and the rest of each decoder layer at
2K before attributing the remaining gap to expert weight bandwidth.

## Method

The reference files are the TP4 manifests for 1126 and 1209. Neither
released build was benchmarked again. All trials use the 64 KiB, four
node ring, 32 streams, on-disk Engram and r21 image
`sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a`.
The decoder reconstructs the last 2,560 prompt rows for a full replay.
Stock, weightless and looping serve together. The timings are single
stock requests. They say nothing about concurrent throughput or stalls.

The configuration overlays live here and mount the named Python files
read-only from the exact published checkout on each rank. No external
source or image input changed. The profile variable is confined to this
experiment. No candidate default was set. In a coordinated TP4 window
after reading the live and shape plans and checking every reservation,
the controller used the following commands. The sync controller is a
separate clean checkout on the head at the revision to deploy. Each fresh boot stops the previous group. Sync is needed when
the revision changes. The controller restores the original revision
after the measurements.

```sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
R=$HOME/spark-lab/agents/quality-82-live/cold-2560
O=$HOME/spark-lab/agents/quality-82-live/ced-perf
ref=manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json
profile="$E/$arm.json"
bin/spark doctor
bin/spark --cluster-config "$profile" doctor
git diff --check e147362dc33..HEAD
bin/spark --cluster-config "$previous" cluster stop --parallel --apply
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
bin/spark --cluster-config "$profile" bench --suites "$suites" \
  --prefill-text filler --prefill-sizes "$sizes" --prefill-repeats "$n" \
  --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label"
python3 -I -B -u "$E/verify.py" "$R/$check-exact" "$O/base2-exact"
```

The first attempt at host pytest lacked pytest. Use the existing image
without a GPU for the independent checks. The two early revisions used
only the experiment mount at /trial and ran /trial/test_depth.py
(18 and 29 passed). The larger test file also loads the pure move
planner from the checkout (38 passed).

```sh
docker run --rm --network none -v "$PWD/$E:/trial/$E:ro" \
  -v "$PWD/packages/spark_ds41/spark_ds41/model/ced.py:/trial/packages/spark_ds41/spark_ds41/model/ced.py:ro" \
  --entrypoint python3 "$image" -B -m pytest -p no:cacheprovider -q "/trial/$E/test_depth.py"
```

## Kernel measurements

With the entire serving group stopped, one reserved idle GPU on rank 3
ran each test once. The first run used d2040ac2342 with no argument,
the second used 55322103f9b with `panels` and the third used
d852c4c6994 with `resident`. Append the argument to `tiles.py` in the
same invocation below.

```sh
flock -n /tmp/spark-lab-gpu.lock timeout 550 docker run --rm --gpus all \
  --network none --shm-size=1g -v "$PWD/$E:/trial:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -B -u /trial/tiles.py'
```

In [kernel medians](kernels.json) each value is the median of ten
interleaved event measurements in microseconds, including the combine.
The workload is 384 experts, six choices, width 5,120, local intermediate
576, seed 1017, uniform and power-law routing. The f16, f32 and f64
labels mean tile heights. All have identical input precision. Every
alternative matched the original BF16 output bits before and after timing.

* At 2,000 rows, 64-row tiles saved 7.1% and 6.7% relative to the 32-row
  baseline. The 16-row kernel cost 11.4% and 9.7% more. Fusing activation
  in the 32-row path and using panel 2 saved 6.1% and 5.4%.
* At 16,192 rows, changing from panel 4 to panel 2 was 2.9% and 1.7%
  slower. The second sweep held tile height at 64. It varied the panel
  across 0, 1, 2, 4, 8, 16 and 32. It also tried two stages or panel 8
  independently on gate/up and down. No consistent long-prompt gain.
  Disabling the swizzle cost 28.8% and 25.7% at 16,192. The long path
  keeps panel 4 and its existing pipeline.

* At d852c4c6994, `python3 -B -u /trial/tiles.py resident` holds
  the 64-row tile fixed, spreading 96 active experts for small rows
  and 72 for large rows across the same 384 slots. The 12 cases in
  `res1` compare five alternate panels and early or late weight eviction
  at panels 4 and 16. Panel 8 saved 0.7% and 1.1% at 16,192 rows
  but cost 1.1% at 2,560 uniformly routed rows. Early eviction with
  panel 4 cost up to 8.7%. All bit checks passed. The peak PyTorch
  allocation reached 5,404,170,752 bytes. Keep the existing policy.

## Serving comparison

All normal screens include quality, prefill and prefix. The prefill
screen uses three repeats at 2048 and 32768. The longer screen adds
65536 and 131072. The separate prefix suite replays 32768. Reported
rates use the actual prompt lengths in the client report, e.g. about
2,000 for the requested 2,048. Timings are from fresh boots. The kernel
numbers above are synthetic. Filler activates fewer distinct experts
than the unrestricted synthetic patterns.

* ctrl1 and ctrl2 use `tp4` at d2040ac2342. This ports the distributed
  replay at f116a92753f to the r21 prefix cache. Repartition after layer
  20 and narrow at index layers 24, 28, 32 and 36. The scheduler uses
  the original behavior outside a single final prefill.
* wide1 and wide2 use `wide` at 2aa197532bf. Change just the 64-row
  crossover to 1,536 from 2,048 on the TP4 expert geometry. Only wide2
  uses the longer screen. Both cold 2K measurements agree to 0.04%.
* trace1 at 2aa197532bf uses `trace`, prefill alone, one sample per
  size, 2048,4096,32768,131072. Combine the crossover with fused
  32-row gate/up plus SwiGLU on panel 2 and a decoder routing mask.
  The latter drops only FFN routes outside the remaining local attention
  windows. The trace copies expert IDs for offline counts, records CUDA
  events, then synchronizes. Do not rank it with the uninstrumented runs.

Each verification compares cold, repeated, changed-final-token and
independent changed prompts at 17 lengths from 128 through 65,541
against the original 2,560-token control from the CED reuse experiment.
All token IDs, selected log probabilities and top-five maps must match.
There are 408 decoded tokens in 68 requests. Use independent random
cache salts, require zero cold hits and positive advanced reuse. cbase
on ctrl1, wcheck on wide2 and mcheck on trace1 each gave zero mismatches
and 18 advanced hits.

### Layer trace

[Per-layer data](layers.json) records the final prefill chunk only.
The key is its row count. The columns are zero-based layer, expert input
rows, tile height, active experts, nonempty tiles, milliseconds from
dispatch through the down projection, then milliseconds for the whole
layer. Timing counts work on the measured stream and any waits. The
first interval is included in the second. The last two columns must
not be added together.

| Requested | Final rows | Encoder ms | Decoder ms | Routed ms inside both | Decoder rows before mask |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,000 | 228.44 | 199.30 | 139.65 | 28,288 |
| 4,096 | 3,987 | 408.33 | 221.93 | 183.49 | 30,720 |
| 32,768 | 15,607 | 1,418.12 | 244.99 | 441.98 | 30,720 |
| 131,072 | 13,810 | 1,277.50 | 269.84 | 396.28 | 30,720 |

At 2K there were 3,877 active expert-layer pairs. A single read of
three 5,120 by 576 packed four-bit matrices each is 17.15 GB per rank.
At an assumed 273 GB/s that would take 62.8 ms before scales,
activations, partial tiles and repeated reads. This estimate uses nominal
bandwidth and omits the cost of the other operations. Even reducing the routed
interval to that estimate leaves about 351 ms across the 40 layers
before the rest of the request. The 1126 target for 2,000 tokens is
about 337 ms end to end. More time has to come out elsewhere.

### Where the memory traffic goes

Run `python3 -B "$E/movement.py"` at the revision containing this
record. The trace supplies the actual nonempty tile counts and heights.
For this single text request the calculation assumes six live routes
for every row kept by the layer mask. Empty tiles exit before loading
weights. In a partially filled tile the matrix multiply still covers
every slot, while the down projection stores only live rows.

| Final rows | Encoder padding | Decoder padding | Encoder down and combine | Decoder down and combine |
|---:|---:|---:|---:|---:|
| 2,000 | 28.96% | 31.95% | 4.92 GB | 3.12 GB |
| 3,987 | 16.86% | 27.11% | 9.80 GB | 3.30 GB |
| 15,607 | 3.34% | 29.43% | 38.36 GB | 3.30 GB |
| 13,810 | 3.62% | 30.22% | 33.94 GB | 3.30 GB |

The last two columns count logical bytes per rank. Each route writes
5,120 BF16 outputs and combine reads them once in slot order. No
hardware counter distinguishes cache hits from DRAM access here.
The 32K final chunk has **41.66 GB** of this intermediate traffic per
rank. Reducing the tile height cannot remove those bytes. The
[follow-up test](#reusing-the-expert-output-buffer) produces and
combines one stripe of hidden columns at a time so those values can
stay in cache. It keeps the down projection’s BF16 rounding and
original FP32 slot order. Extra reads of the projection inputs and additional
launches count against the saving. Even removing all 8.03 GB at 2K
would represent only 29.4 ms at 273 GB/s, so this alone is unlikely
to close the 96 ms short-prompt gap.

### Shrinking the distributed state

line1 and line2 use `slope` at 81259ff2597. These explicitly test
the interaction of the wide tile plan, intermediate fusion, dependency
mask, retaining an identity partition when applicable, per-layer
trimming and direct row transfers. No CUDA event trace is active.
line1 uses the screen, line2 the longer screen. linecheck matched the
original control in all 68 cases with 18 advanced hits.

There are twenty 128-wide, causal decoder layers in the pinned text
model. Each attention read can reach back at most 127 rows. At depth
i the required suffix is bounded by 1 + (40 − i) × 127. Keep
(40 − i) × 128, capped by the number available. The layer-20 global
cache still sees every encoder row. Keep its candidate order, and
offset reused top-512 rows by the number dropped since the most
recent index source at 20, 24, 28, 32 or 36. Reset the offset at each
new source. Communication moves original values without changing
floating-point reductions.

Run `python3 -B "$E/movement.py"` at 91ca2a06ff7 to reproduce the
following payload counts from the tested ownership planner. A carry
row has 51,296 bytes with hidden size 5,120 and HC multiplicity four.
Count logical bytes sent across all ranks during decoder repartition
only for the replicated layer-20 input used by `slope`. Exclude local copies, the encoder handoff, packet overhead,
temporary storage, the final output and the ordinary layer operations.
The calculation uses tensor sizes. We did not sample hardware counters.

| Replay rows | Grouped gathers | Direct transfer and final gather | Reduction |
|---:|---:|---:|---:|
| 2,000 | 701,729,280 B | 171,944,192 B | 75.5% |
| 2,560 | 1,103,069,184 B | 205,184,000 B | 81.4% |

Every measured deployment kept the scheduler limits of 16,384
batched tokens, a 16,192-token long-prefill threshold and 32 sequences.
The controller inspected a larger profile in a dry run. No such
profile ran. The unused files were removed at 4a2071fe545. Kernel tile size affects work within one operation and
does not change admission, token count or batch size.

### Attention scale reuse

The same isolated GPU command as for the routed tests ran
`python3 -B -u /trial/mla.py` at 4efe69cf388. The nine cases cover
128 and 256 indexed page sizes, short rows, full rows, holes, mixed
valid lengths, and working sets up to 131,072. Use 16 heads, 32 keys
per chunk, four chunks per segment, 128 threads and 128 SWA entries.
See [attention measurements](attention.json). The medians are in
microseconds and peak allocation is in bytes. Zero output bit changes
on every case before and after timing.

* v16 loads one E4M3 scale for the entire group of sixteen E2M1
  coordinates. It preserves the BF16 multiplication and all reduction
  orders. Its time fell 4.84–7.70% across the nine shapes. At 16,192
  rows the median was 11.8743 ms vs 12.8648 ms.
* Earlier slot reads and loop unrolling gave small or inconsistent
  gains. Vectorizing only four or eight values often lost time.
  Eliminating fully masked trailing chunks saved 4.9% on one partial
  case but cost 4.4% on the full chunk. Leave that out.

The joint serving test at 91ca2a06ff7 uses `edgevec`. It also handles
the encoder boundary specially if all 2,560 selected rows belong to
rank 3. Deliver rank 0 and rank 2 their own rows and half each of
rank 1's rows. Relay the two halves to rank 1. The source keeps its
own rows. The stock grouped gather sends 4 × 3 × 2,560 carry rows.
The two-hop handoff sends 2,560 across the links, including the relay.
It falls back when the source spans multiple ranks. The four-rank
simulation checks the actual send and receive code on byte views,
including uneven final chunks. With the new test 39 checks passed.

### Correctness gate and correction

At 91ca2a06ff7 evcheck exposed a failure only in the four 31,798-token
requests. The handoff log showed 15,606 final encoder rows and 2,560
selected. The original and repeated versions each differed in three of
eight generated IDs. The branch and the independent branch each differed
in two of four. All 24 selected scores and top-five maps changed. Repeats
agreed with themselves. No performance number was taken on that arm.

An isolated `vec` boot at the same commit, with the original layer-20
handoff, passed vcheck with 18 advanced hits and zero mismatches. It
ran the standard short screen as vsolo1. This is a one-boot
attribution check.

With split indexing, layer 20 published the selected 512 positions
but retained only each rank's own rows of the 2,048 candidate blocks
and counts. At layer 24 the new ownership leaves 768 of 2,048 rows
reading another rank's candidates. A rank needs the original candidates
as well as the shifted row offset. At 8d746417008 the split source
publishes both tensors when ownership can change. That adds
2,560 × (2,048 + 1) × 4 × 3 = 62,945,280 logical bytes across TP4 at
full width. Include it when sizing the saving on the initial handoff.
At cdf2a54f585, when every input row stays in its partition, slice
the GLP marks locally with it. Both revisions passed 47 offline checks.

At cdf2a54f585, the `fixed` check on the first corrected boot matched
the original references on all 408 generated tokens and scores with 18
advanced hits. The 31,798-token cold, repeated and both branched
requests matched in full. The log confirmed a single-owner handoff
on a final chunk of 15,606 rows. Both al1 and al2 use the longer screen.

### Accounting for the corrected partition

The 2,560-row case above starts layer 21 with replicated inputs.
For `edgevec` the starting partition also moves 96 + 64 + 32 rows
as it shrinks from 2,560 to 2,432. On the observed single-owner path
the following comparison includes that transfer and charges for the
candidate fix. The cost of the 512 selected positions, which both
paths already share, is outside the comparison.

| Payload across TP4 | Grouped baseline | Corrected single-owner path |
|---|---:|---:|
| Initial carry | 1,575,813,120 B | 131,317,760 B |
| Decoder regrouping | 1,103,069,184 B | 215,032,832 B |
| Additional candidate list and lengths | 0 B | 62,945,280 B |
| Total | 2,678,882,304 B | 409,295,872 B |

This is 84.7% less logical traffic for these operations at full width.
The timing change between `vsolo1` and the corrected boots was small.
The byte count alone cannot establish a serving gain for the handoff.

### Local RIPAL check

The score reference here is the original 2,560-token r20 run. The
older canary also prints differences from its 128-token file. Use
the following comparison to check the matching replay policy. These
are pinned local requests with temperature zero and seed one. No paid
service or hosted answer key was used. In the previous CED reuse
experiment, the score-src snapshot was extracted from the archived
quality scripts. Keep the fixture files and raw responses private.

```sh
B="$PWD/results/private/c82-r14"
T="$PWD/results/private/realmark/ripal-c82-r12/r12-t0-t0.json"
label=al1
Y="$O/score-src"
out="$R/$label-ripal"
mkdir -m 700 "$out"
timeout 1100 python3 -I -B -u - "$Y" "$B" "$out" > "$R/$label-ripal.log" 2>&1 <<'PY'
import sys
from pathlib import Path
src,data,out=map(Path,sys.argv[1:])
sys.path[:0]=[str(src/'experiments'/x) for x in ('2026-12-12-c82-r14','2026-12-12-c82-quality')]
import study,canary
assert study.URL == "http://127.0.0.1:8000"
study.canary=canary
study.ced(study.client(),data,out)
PY
rc=0
python3 -B -I "$Y/experiments/2026-12-12-c82-fidelity/ripal_sums.py" "$T" "$B/c82-r20" "$out" "$R/$label-vs-r20.json" --identical > "$R/$label-ripal-score.log" 2>&1 || rc=$?
tail -1 "$R/$label-ripal-score.log" |cut -c1-468
exit "$rc"
```

All seven tool calls completed at cdf2a54f585. All 5,115 generated IDs
and their score records matched r20. The maximum absolute score change
over shared histories was zero. The grader exited 1 because only tasks
1 and 9 were fully correct. It exits 2 for a reference mismatch. Word
edits count insertions, substitutions and deletions. Ordered counts
require an exact word in the exact position.

| Task | Prompt tokens | Output tokens | Ordered of 256 | Edits |
|---|---:|---:|---:|---:|
| 1 | 76880 | 686 | 256 | 0 |
| 4 | 82493 | 779 | 139 | 3 |
| 8 | 89831 | 759 | 247 | 9 |
| 9 | 91533 | 683 | 256 | 0 |
| 12 | 97143 | 777 | 247 | 9 |
| 13 | 98831 | 681 | 253 | 3 |
| 16 | 104367 | 750 | 230 | 26 |

## Reusing the expert output buffer

A second, time-limited, idle-guarded TP4 window used the same
production controller. Only the test container on the reserved last
rank ran work. The group stayed at its original 1209 Git revision.
The commands use the same r21 image and kernel container options as
the first sweep. Replace the `tiles.py` command with the command in
the last column.

| Log | Revision | Test | Command |
|---|---|---|---|
| str1 | ea4295556de | Width sweep | `python3 -B -u /trial/stripe.py` |
| str2 | 455a0a04bee | Expert density, captured | `python3 -B -u /trial/stripe.py density` |
| str3 | 564411fdbd4 | Tile height and eviction, captured | `python3 -B -u /trial/stripe.py tails` |
| str4 | dd1cd24bc3f | Validation failure before timing | `python3 -B -u /trial/stripe.py eager` |
| str4b | eec7971e8c9 | Routed chain, eager | `python3 -B -u /trial/stripe.py eager` |
| str5 | eec7971e8c9 | Routed chain, captured | `python3 -B -u /trial/stripe.py whole` |

The first eager attempt checked 256 against a list limited to the
128 columns of the earlier density study. It stopped before collecting
data. The corrected test validates the widths against all supported
divisors separately from selecting the current sweep.

[Raw timings and medians](stripes.json) use microseconds. The test
keeps one full weight layout and reuses a contiguous prefix of the
original scratch tensor. For each output stripe, compute **all** six
routed down projections, round each output to BF16, add in FP32 slot
order, fold the shared BF16 row and write the final BF16 columns.
Only the weight column offset and the intermediate row stride change.
The experiment never cuts a dot product or changes a scheduler limit.
For 2,560 fully routed rows the live BF16 intermediate shrinks from
150 MiB to 3.75 MiB at width 128. This is a working set change. The
original allocation stays in place. Peak PyTorch allocation reached
5,570,966,016 bytes across the tests. The test does not measure DRAM
transactions.

Key `0` is the unmodified wide path. The other keys are
widths in columns, except in str3 where all alternatives use 128
columns. Keys 128, 129 and 130 in str3 keep 64-row tiles with default,
early and late weight eviction, respectively. Keys 32 and 33 use
32-row subtiles with default and early eviction, and key 16 uses
16-row subtiles. Subtiles skip empty ranges in the original order.
The active field is the number of eligible expert IDs. Input rows
use uniform and skewed routing, plus a separate 1,999-row case with
masked routes. Captured runs replay only the operation under test.
Each case alternates kernel order for ten samples and checks the final
output bits against the unmodified path before and after timing.
All 121 cases passed those checks.

The first three studies isolate down projection and combine. In str1,
at 2,560 rows and 96 eligible experts, 128 columns saved 32.3–32.8%.
With 384 eligible experts at 2,560 the same plan cost 6.6–11.2% in
str2. The combination of 128 columns and early eviction in str3
saved 18.7–20.5% at 384 experts. This is an interaction. The previous
eviction experiment with a full-width intermediate lost time.

The last two runs include dispatch, the fused gate and activation,
down projection, and combine. The shared input is supplied to the
combine. Both widths now use early weight eviction. The table shows
the range of time changes for 128 columns over the tested routing
patterns at each size. Negative means faster.

| Rows | Eager | Graph replay |
|---:|---:|---:|
| 1,536 | −16.3% to −7.0% | −17.2% to −7.2% |
| 2,000 | −17.3% to −9.1% | −16.7% to +11.2% |
| 2,560 | −18.6% to −11.1% | −18.4% to −11.6% |
| 3,072 | −18.1% to −10.7% | −18.3% to −9.8% |
| 3,987 | −8.6% to +11.9% | −16.9% to −1.2% |
| 16,192 | +26.8% to +28.1% | +26.7% to +26.9% |

In the captured 2,000-row uniform case with 96 eligible experts, the
median rose from 4,610.7 to 5,128.9 µs. The individual 128-column
samples ranged from 4,049.82 to 6,776.93 µs. Keep this regression.
At 2,560 rows the eager saving ranged from 0.84 to 1.07 ms per
invocation. The 16,192-row regression rules out blanket substitution.

This test omits the live shared expert calculation, communication,
and interleaving of per-rank combine output with the exchange. A
serving implementation must respect the lifetime of those outputs.
It would need a separate cold and warm comparison with exact replay
checks. None of the serving results above include this kernel.

## Restoration

After the first group of tests the controller checked the original sync
and start plans and restored the four nodes together.

```sh
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
```

At 09:53 UTC the reservation was closed. All four clean checkouts
matched the original 1209 revision with running image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The memory guards were active and the health and models endpoints
responded. The live check retained its advisory on fragmented weight
shards on ranks 1 and 2. Weight files were unchanged.

The second window used `python3 scripts/lab.py window open
--production-config config/cluster.json --minutes 12 --note c82-stripe`
and the same planned stop and close procedures, without a deployment
sync. No serving file changed. Its original 1209 service
was ready in 70.0 s. The controller released the hold at 10:10 UTC.
All four original revisions and image IDs matched, `/health` returned
HTTP 200 and `/v1/models` listed stock and Weightless at 1,048,576.
The same fragmentation advisory remained.

## Two-dimensional expert output tiles

Window c82-pan used revision 0071092de3a and the same isolated GPU
command as above with `python3 -B -u /trial/panels.py` (pan1), then
`python3 -B -u /trial/panels.py graph` (pan2). Use the same window
commands as c82-stripe with 15 minutes. [Samples](panels.json) include
each of ten alternating event samples in microseconds per variant.
The two tests used identical routing seeds. All 24 cases passed output
bit comparison with the original operation and per-route tile coverage.
Peak PyTorch allocation reached 5,569,112,064 bytes.

Keep dispatch and gate/up intact. Generate fixed-capacity lists of
64-row tiles on device. For each panel, compute one stripe of the
listed tiles and combine six slots in order. The test charges for list
generation, repeated tiles, projection, shared addition and combine.
It excludes the actual shared projection and TP exchange.

At 16,192 rows and 72 eligible experts the best of six alternatives
(2048 × 128) increased time by 6.2–9.1% eager and 5.4–6.7% captured.
The uniform case computes 2,048 tiles instead of 1,553. At 384
experts even the best (4096 × 128) cost an extra 89.6–95.6%.
At 2,560 rows the 3072 × 128 case is a single stripe panel, reproducing
the earlier gain. Reject the large-row change. The controller restored
1209 on all four nodes in 68.8 s, closed the window at 10:32 UTC and
verified both public models and HTTP 200 on health. The fragmentation
advisory persisted on dgx2 and dgx3.
