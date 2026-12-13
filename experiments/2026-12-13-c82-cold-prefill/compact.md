# Expert output storage with CED replay 2,560

**Result.** With identical TP4 settings, removing padding from the
final expert output reduced the server workspace from 1.90 to 1.43 GiB
per rank on both starts. The full-size saving of 480 MiB per rank is
also visible in total PyTorch allocation and its reserve. All tested
outputs and scores agreed. The change remains on the experiment
branch.

The compact means were 0.61%, 0.81%, 0.41% and 0.13% below the
padded control at nominal 2K, 32K, 64K and 128K. Two consecutive
boots per profile cannot distinguish small changes reliably from
timing variation or order effects. At 32K both compact boots fell
below both padded boots, so a speedup is unproven.
The 1209 cold targets at 2K and 32K remain open. Both compact
boots cleared 1209 at 64K and 128K. Warm prefix latency improved
from the recorded 213 ms to 149.5 ms.

## Memory

[Allocation and host samples](compact_memory.json) use GiB unless a
field says KiB. Each row summarizes all ranks at startup for the four timed boots or the original service. Values
in a range are the minimum and maximum across ranks and starts. All
sizes in the worker log are rounded to two decimals. Workspace is
already included in PyTorch allocated memory, which in turn is included
in the reserve. The production reading came from the existing log
before the window. No requests were run against the release to make
this comparison.

| Profile | Rank observations | Weights | KV | Workspace | Other PyTorch | PyTorch allocated | PyTorch reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1209 | 4 | 71.64 | 16.50 | 1.65 | 1.54 | 91.32 | 92.23–92.27 |
| compact | 8 | 71.72 | 16.50 | 1.43 | 1.60 | 91.25 | 92.12–92.15 |
| padded | 8 | 71.72 | 16.50 | 1.90 | 1.60 | 91.72 | 92.58–92.62 |

The padded large-tile path did add space. The compact path recovers the
whole increment and brings the workspace below the 1.65 GiB observed
on 1209. At full size the difference is 49,152 fewer BF16 rows ×
5,120 columns × two bytes = 503,316,480 bytes per rank or 1.875 GiB
over the four hosts. The old and new workspaces differ by 0.47 GiB in
the rounded server logs. The 0.07 GiB difference in total allocated
memory against 1209 includes changes to the model and other buffers.
Only the padded vs compact comparison isolates this layout.

The first numeric column is the minimum host MemAvailable during the
three Sonar suites. Then come the minimum throughout the separate
cold sweep, the minimum in its final 95 samples per rank, and the
smallest final reading. The last request filled the 1,048,576-token
limit including its one output. Each host sampled once a second.
The last 95 samples focus on that final request. Swap counters are
host-wide page deltas summed over all ranks for the sweep. A page
read can bring old data back into memory. The samples cannot assign
those reads to a process. Time to first token uses server metrics
on the exact-length probe.

| Run | Sonar min GiB | Sweep min GiB | Last 95 min GiB | End GiB | Pages in | Pages out | Max context s |
|---|---:|---:|---:|---:|---:|---:|---:|
| compact1 | 15.27 | 14.809 | 15.017 | 15.077 | 17 | 0 | 102.69 |
| compact2 | 15.16 | 14.880 | 15.071 | 15.173 | 52 | 0 | 103.32 |
| padded1 | 15.05 | 14.442 | 14.641 | 14.681 | 22 | 0 | 102.79 |
| padded2 | 15.08 | — | — | — | — | — | — |
| padded3 | — | 14.462 | 14.671 | 14.774 | 232 | 0 | 102.60 |

In both compact sweeps the least available memory was above 14.80
GiB. The two padded sweeps reached 14.44 and 14.46 GiB. None of
the four sweeps paged out. The extra control start and the interrupted
measurement are described below.
Sampling can miss short peaks. Two single-stream sweeps per profile
cannot rule out gradual growth in longer or concurrent production use.

## Rates and output checks

The [complete record](compact_service.json) keeps all samples,
unfavorable runs, first-use markers and comparison failures. Each
mean is over two independent starts of the same profile. Intervals use
the two-sided 95% Student critical value with one degree of freedom.
They describe only the compact means. Comparisons use unrounded
inputs. High rates and low prefix latency are preferable.

| Measure | 1209 | Padded mean | Compact 1 | Compact 2 | Compact mean ± 95% | Δ padded | Δ 1209 | Δ 1209 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K tok/s | 5,844.37 | 5,041.06 | 5,081.13 | 4,939.11 | 5,010.12 ± 902.27 | −30.94 | −834.26 | −14.27% |
| 32K tok/s | 10,431.55 | 10,403.08 | 10,283.43 | 10,353.24 | 10,318.33 ± 443.52 | −84.75 | −113.22 | −1.09% |
| 64K tok/s | 10,589.95 | 10,784.59 | 10,684.93 | 10,796.06 | 10,740.49 ± 706.01 | −44.10 | +150.54 | +1.42% |
| 128K tok/s | 10,630.93 | 10,837.05 | 10,821.43 | 10,824.21 | 10,822.82 ± 17.69 | −14.23 | +191.89 | +1.80% |
| cold prefix ms | 3,059.00 | 3,088.00 | 3,093.00 | 3,098.00 | 3,095.50 ± 31.77 | +7.50 | +36.50 | +1.19% |
| warm prefix ms | 213.00 | 147.50 | 150.00 | 149.00 | 149.50 ± 6.35 | +2.00 | −63.50 | −29.81% |

Each suite ran three repetitions at each nominal length with the same
[actual token counts as the previous trial](joint.md#prompt-lengths-and-observed-latency).
The recorded 1209 nominal 2K prompts were 2,001, 2,000 and 2,000 tokens.
All four experiment boots had 2,000 for each prompt. The 1209 average
was 342.27 ms. The current padded runs averaged 396.75 ms and the
compact runs averaged 399.50 ms. The compact median was
395.90 ms. Keep the 424.3 ms response in the mean.
The compact write path is inactive at 2K. The difference in these
requests does not measure its execution time. All comparison commands
exited 1 for the 2K regression.

| Time to first token at nominal 2K, ms | First | Second | Third |
|---|---:|---:|---:|
| padded1 | 394.4 | 399.5 | 396.2 |
| padded2 | 397.6 | 397.8 | 395.0 |
| compact1 | 397.5 | 392.4 | 391.0 |
| compact2 | 424.3 | 394.6 | 397.2 |

Both profiles passed all five quality checks on each start. All
272 six-token generation requests matched the earlier 2,560-token
control, including the 1,632 output token IDs, chosen and top-five
log probabilities, and 72 advanced prefix hits. All 124 cold probes
and eight warmups matched their first-token score fingerprints from
one prompt token to 1,048,575 plus one generated token. These probes
use a different input from Sonar filler. No samples were discarded
and Sonar reported no swap growth or thermal slowdown. Agreement on
these inputs does not establish accuracy on unrelated tasks.

### Previous best in this experiment

Use the best two-boot mean at each point among the seven previous
profiles listed below. No single profile achieved all these marks.
The second column names the profile from its saved JSON. Positive
rate differences are faster. For latency, smaller is better.

| Measure | Profile | Previous best | Compact | Δ | Padded | Δ |
|---|---|---:|---:|---:|---:|---:|
| 2K tok/s | `wave` | 5,060.86 | 5,010.12 | −1.00% | 5,041.06 | −0.39% |
| 32K tok/s | `reuse` | 10,402.53 | 10,318.33 | −0.81% | 10,403.08 | +0.01% |
| 64K tok/s | `joint` | 10,715.29 | 10,740.49 | +0.24% | 10,784.59 | +0.65% |
| 128K tok/s | `joint` | 10,855.93 | 10,822.82 | −0.30% | 10,837.05 | −0.17% |
| warm prefix ms | `band` | 143.50 | 149.50 | +4.18% | 147.50 | +2.79% |
| cold prefix ms | `reuse` | 3,067.50 | 3,095.50 | +0.91% | 3,088.00 | +0.67% |

## Earlier runs

Minimum host memory available anywhere on the four-node group during
each Sonar run, in GiB. See [first eight](service_comparison.json),
[large tiles](reuse_service.json), [both changes at 2K](joint_service.json)
and [small transfers](wave_service.json). A few profiles used different
reference files for grading. These values come from the same three
suites. The [1209 record](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json)
also included decode, sampled and admission, so its 12.20 GiB minimum
does not measure the effect of this buffer change.

| Previously tested layout | Start 1 | Start 2 |
|---|---:|---:|
| Short columns | 15.08 | 15.33 |
| Long columns | 14.71 | 15.02 |
| Second attention buffer | 15.32 | 15.36 |
| Short columns and second attention buffer | 14.64 | 15.33 |
| Short columns and large expert tiles | 14.90 | 14.92 |
| Large expert tiles at short lengths too | 15.03 | 15.11 |
| 512-column transfers through 2,048 rows | 14.90 | 15.03 |

The 14 minima span 14.64 to 15.36 GiB. Host memory does vary over
time and across machines. The series alone cannot separate workspace
growth from allocator reserves, host page cache or other activity.
For that reason this comparison keeps the existing worker memory
breakdown and also samples each host through the full context sweep.

## Method

Base c98dc14b1761ca69f8a7b06dc01efbd1a2df1d2a. Trial 2e35badd17aca2ecbb2280f2300a4e4dbe92f4ef.
The trial changes the destination of the BF16 output of the last expert
matrix multiply. Live rows land in their original token and top-k slot
order. A masked route has no producer and its gather index stays −1.
Both grouped matrix multiplies keep the same inputs, tile geometry,
FP32 reductions and rounding. The fused activation and both of its
quantized input arrays keep the padded expert layout. The [small kernel
study](storage.md) measured the alternatives separately.

Only the TP4 prefill plan at or above 8,192 rows needs this layout.
A plan capped at that threshold still has to serve 8,191 rows with padding.
The allocation therefore has a floor of 73,728 routed output rows in this configuration. The saving is
240 MiB at 8,192, growing to the full 480 MiB at 12,288. This avoids
changing short-prompt arithmetic or row thresholds to reach a smaller
peak. At 16,384 the expert scratch specification is 1,096,787,200 bytes
versus 1,600,103,680 for the padded variant and 1,333,604,608 for the
older 64-row tile. These are expert buffers inside a larger shared pool.
The CPU test checked all sizes from 1 through 16,384 for both index
types and lowered both scatters and both down projections for SM121a.

Use the [TP4 reservation, start and restoration procedure](service.md#reproduce-the-four-node-measurements)
with a clean controller at the trial revision. The four ranks ran
the same r21 image `sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a`.
The TP4 ring, 64 KiB pages, CED replay 2,560, 16,384 batched tokens,
16,192 long-prefill threshold, 32 sequences, 16.5 GiB KV cache, full
context, checkpoint, precision, client and seed stayed fixed. The
first pair uses [compact.json](compact.json). The second uses
[reuse.json](reuse.json) at the same commit, restoring just the padded
destination. There is no 512-column transfer or paired gate. Each
measurement uses one stock stream. Stock, weightless and looping
are enabled as in the other r21 profiles.

Window `dgx1-1797180798` opened at 16:53:18 UTC. Use a fresh
token on a rerun. Check every reservation, inspect each plan and
verify the group is idle before changing service. Capture the original
allocation summary before the stop. Use an empty results directory.
The host sampler in [headroom.py](headroom.py) ran via standard input
from the controller. Use that file from the record commit for the
equivalent command below. It runs only alongside the exact-length
checks. There is no sampler in the engine or the Sonar timing suite.

```sh
E=experiments/2026-12-13-c82-cold-prefill
rev=2e35badd17aca2ecbb2280f2300a4e4dbe92f4ef
R=$HOME/spark-lab/agents/quality-82-live/cold-2560
W=$HOME/spark-lab/agents/quality-82-live/spark-ds41f
O=$HOME/spark-lab/agents/quality-82-live/ced-perf
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
# CPU checks in the clean isolated checkout at $rev
bin/spark doctor
git diff --check e147362dc33..HEAD
python3 -B "$E/mixed.py" --check
M=packages/spark_ds41/spark_ds41
docker run --rm --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
python3 -B test_tall.py
export SPARK_COLD_VARIANT="$SPARK_COLD_VARIANT+compact"
python3 -B test_compact.py
'
# From the production checkout
python3 scripts/lab.py window open --production-config config/cluster.json --note c82-span
# For each label in order, compact1 compact2 padded1 padded2
# Use a fresh window for padded3 as described below
case "$label" in compact*) arm=compact ;; padded*) arm=reuse ;; esac
profile="$E/$arm.json"
bin/spark --cluster-config "$previous" cluster stop --parallel --apply
# First boot only, from the isolated controller
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
# From the serving checkout
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
# Skip this Sonar command on padded3
bin/spark --cluster-config "$profile" bench --suites quality,prefill,prefix \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label"
# Read the comparison exit and any errors before continuing
python3 -I -B -u "$E/verify.py" "$R/$label-exact" "$O/base2-exact"
bin/spark --cluster-config "$profile" doctor --live
# The sweep was run on compact1, compact2, padded1 and padded3
python3 -I -B "$record/$E/headroom.py" "$R" "$label" \
  python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" \
  > "$R/$label.range" 2> "$R/$label.err"
# For the startup snapshot also run the first log query on the original service
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep -F '[memory_breakdown]' | tail -1 | sed -E 's/^.*\\[memory_breakdown\\] //'" > "$R/$label-$node.usage"
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'CED tall expert tiles active ' | sed -E 's/^.*CED tall expert tiles active //'" > "$R/$label-$node.tall"
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'CED column exchange active ' | sed -E 's/^.*CED column exchange active //'" > "$R/$label-$node.activated"
done
# From the record commit
python3 -B "$E/check_storage.py"
python3 -B "$E/check_compact_service.py"
```

## Interrupted control and restoration

The first four starts ran in order compact1, compact2, padded1 and
padded2. The fourth start completed Sonar and verification, including
the per-rank layout logs, before the controller stopped refreshing
its heartbeat. No length sweep had started on that boot. The watchdog
recorded a 923 s old heartbeat at 17:50:18 UTC, restored the production
profile and closed the reservation at 17:52:28. The old SSH transport
did not return and was closed after recovering the finished artifacts
on the controller. An attempted new window correctly refused the
experimental checkout, which was published on a feature branch.

The watchdog had restored the 1209 image on all nodes while leaving
the four deployment repositories at the trial commit. Health returned
200. No Python source from the checkout was mounted by that image.
After checking all reservations, verifying the original revision on
origin/main, confirming clean repositories, reviewing the sync plan
and observing 30 s idle, the controller took the exclusive checkout
restoration hold `dgx1-1797185873`. Under that hold only, it ran

```sh
bin/spark --cluster-config config/cluster.json cluster sync \
  --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
bin/spark --cluster-config config/cluster.json doctor --live
```

All four original revisions and images, health and both public model
limits were verified and the restoration hold released at 18:18:46 UTC.
No service stop was necessary for this repair.

A new standard window `dgx1-1797185984` opened at 18:19:44 UTC for
the outstanding padded sweep. The extra start, padded3, used the same
revision, image and profile as padded2. It ran the generation check,
the two cold warmups and the complete 31-length sweep. It skipped
Sonar. The original four timing runs stand. The second padded sweep
therefore had a different startup history. Its measurements cannot
be assigned to the padded2 process. The record keeps its startup
allocation and marker checks in the separate `proof_boot` field.

The final coordinated stop and sync used the original revision
and profile. The controller ran
`python3 scripts/lab.py window close --production-config config/cluster.json`.
Service was ready after 80.9 s. Live doctor passed at 18:31:25 UTC
and the hold was removed. All four clean checkouts matched the
original revision and image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
Health returned 200 and both production aliases advertised 1,048,576
tokens. The existing weight-shard fragmentation advisory remained on
two hosts. No weights or release settings changed.
