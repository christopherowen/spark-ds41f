# TP4 prefill and cache results with the combined expert changes

**Keep this as an experiment.** Both boots improved the 32K and 128K
throughput records and the cold 32K prefix latency. Both missed the
earlier 2K, 64K and warm prefix records. The strict comparison fails.
The two tests of an exact 2,048-token prompt did set new records.
Sonar's nominal 2K workload uses different prompts, token counts and
timing boundaries. The exact result cannot replace it.

Serving revision 525106664fb7bf5c6f1fce9a5cf47502b01f1a43, TP4 ring,
64 KiB pages, r21, 1017, stock model, one request at a time.
Compare [native](submission.md) at 436e8cae4 with the fixed
[joint-wave configuration](joint-wave.json). The interaction under test
combines 128-row expert tiles, narrower submissions for small outputs,
the [warp scale reduction](scales.md), tighter workspace and
[decoder eligibility based on the actual rows](coverage.md). Same
2,560 replay, batch limits, quantization and accumulation. No runtime
policy sweep, timing hooks or extra per-request synchronization.
This comparison measures their combined effect. The [short comparison](screen.md)
and [GPU tests](crossover.md) separate some of the effects.

## Sonar comparison

The earlier mean is native. Positive rates and negative time changes
are gains. The intervals are two-sided 95% Student t half-widths on
two independent boot means, one degree of freedom. They are wide.
The saved 1209 release used the shorter replay and a broader suite.
The rates use actual tokens and client TTFT. The nominal lengths,
filler, seed, repeat counts, prefix length and Sonar revision match.

| Measure | 1209 | Earlier full-range mean | Boot 1 | Boot 2 | Mean ± 95% | vs 1209 | vs earlier |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2K tok/s | 5,844.37 | 5,061.45 | 5,212.79 | 5,252.14 | 5,232.47 ± 250.01 | -10.47% | +3.38% |
| 32K tok/s | 10,431.55 | 10,418.39 | 10,496.25 | 10,541.36 | 10,518.81 ± 286.54 | +0.84% | +0.96% |
| 64K tok/s | 10,589.95 | 10,760.83 | 10,644.23 | 10,814.09 | 10,729.16 ± 1,079.14 | +1.31% | -0.29% |
| 128K tok/s | 10,630.93 | 10,898.20 | 10,941.68 | 10,972.46 | 10,957.07 ± 195.55 | +3.07% | +0.54% |
| Cold prefix ms | 3,059.00 | 3,061.50 | 3,033.00 | 3,050.00 | 3,041.50 ± 108.00 | -0.57% | -0.65% |
| Warm prefix ms | 213.00 | 147.00 | 151.00 | 150.00 | 150.50 ± 6.35 | -29.34% | +2.38% |

## Interpreting the difference

* **2K.** All six requests were 2,000 tokens. The means were 383.70
  and 380.80 ms. Their 382.25 ms average saves 12.90 ms against
  native and leaves 39.98 ms to 1209's recorded 342.27 ms. The
  [same-boot screen](screen.md) saved 4.63 ms from the larger
  projection tiles alone, 5.83 ms from shorter sends alone and
  14.07 ms with both together. Keep the combination under study.
  The longer replay still takes [23,360 decoder input rows](joint.md)
  across layers 21–39 versus 2,432 at 128. This counts attention
  inputs before query trimming. It does not allocate the whole
  39.98 ms to that work. The [previous trace](short.md) shows why
  projection cost matters alongside exchange waits.
* **64K.** The current boot means differ by 169.86 tok/s. The second
  is only 2.99 tok/s below native's best boot, while the first has
  two slow requests at 6,019.8 and 6,044.4 ms. Both are retained.
  In the exact-length sweep, the first boot took 6,553.18 ms at
  65,536 tokens and the second took 6,272.03 ms, faster than any
  earlier exact run. The server prefill counter fell from 6,547.22 to
  6,265.63 ms, a 281.59 ms change. The rest of TTFT changed by
  just 0.44 ms in the opposite direction. This places the spread
  inside engine prefill for the exact probe. Its timing cannot
  distinguish kernel time, communication and scheduling within that
  interval. The older paired leader at nominal 64K was
  padded. Its 55.42 tok/s lead over this mean is smaller than the
  current boot spread. A repeatable slowdown remains unproven.
* **Which calls changed.** The nominal 64K requests contain 63,583
  or 63,584 tokens. With 16,192-row chunks the final encoder call
  has 15,007 or 15,008 rows. The corresponding 32K and 128K tails
  have 15,605–15,607 and 13,810 rows. Decoder replay has at most
  2,560. Under that split none hits the newly widened 3,073–8,191
  interval. The 13,810-row handoff was observed on every rank.
  The other splits are predictions, subject to scheduling. The
  [isolated medium-width losses](crossover.md) cannot establish the
  cause of this nominal 64K result.
* **Warm prefix.** All six prefix pairs reported a 99.83% cache
  hit rate. This aggregate cannot identify the exact replay widths.
  Native recorded 151 and 143 ms, compared with 151 and 150 ms
  here. Padded recorded 151 and 144, while band recorded 143 and
  144. The earlier fast boots deserve a separate target. No
  confirmed cache correctness loss or causal link to the cold gains
  follows from this sample. Compare warm paths with identical cache
  contents and timings of the remaining work before attributing the
  gap to any one change.

## Prior records

[The comparison](records.md) keeps earlier records for individual
boots, pairs, 1126 and 1209. It includes every exact length. Matching
the release alone is insufficient. Neither a single fast boot nor
gains elsewhere erase any slower point.

## Correctness, memory and operations

Both Sonar comparisons exited 1 solely for nominal 2K, down 10.8%
and 10.1% against 1209. Each passed all five quality cases. All
136 cold, repeat, branch and independent requests matched the saved
control on 816 generated tokens, chosen scores and top-five maps.
There were 36 cache hits beyond the replay floor. Both boots matched
the prior token and score fingerprints on 31 exact cold lengths
and two warmups each. The largest uses 1,048,575 input tokens and
one generated token. These probes cannot establish general model
accuracy or concurrent performance.

All four ranks on both boots matched the source digests, commit and
image. They logged joint tiles, native submissions, suffix trimming
and ring handoff. At 1,744 rows a 512-column message was 1,785,856
bytes and eligible for a one-shot transfer. At 2,560 rows the
1,280-column message was 6,553,600 bytes. Eligibility alone does
not measure network time. No recorded thermal slowdown, swap growth,
discarded sample or numerical corruption. The lowest available memory
during Sonar was 15.03 and 15.08 GiB. Per-rank KV was 16.50 GiB.
Workspace was 1.89 GiB and allocated memory was 91.71 GiB, each
0.01 GiB below native at log precision. Reserved memory ranged from
92.58 to 92.61 GiB. The [workspace calculation](coverage.md) lowers
the plan maximum by 4,164,096 bytes. Some middle sizes use up to
250.18 MiB more inside the existing reservation.

Both current boots and the previous fast, group1, band, padded and
native samples had zero power cap time and zero thermal slowdown across
all ranks. Peak GPU temperature was 60 °C and 58 °C on the two current
boots. These counters do not report per-request clock speeds.

The initial plan saw the missing profile before sync. Both coordinated
starts completed, in 114.8 and 77.6 seconds. Two status commands had
shell errors and were repeated without restarting a test. The first
isolated GPU launch failed during target selection, recorded in
[crossover.md](crossover.md). After the last job the controller restored
production commit 55e1e3c915fc5e3fe674e75171d0998b6421224d and closed
the window at 21:43:58 UTC. All four ranks ran the same 1209 image,
health returned 200, both model names advertised 1,048,576 tokens
and all holds were clear. Live doctor reported the existing shard
fragmentation advisory on two nodes. No 1209 benchmark was repeated.

## Exact cold lengths

Server time to first token, in ms. The earlier mean is native.
[Saved records](coverage_results.json) include prefill, wall time and
score fingerprints. [check_coverage.py](check_coverage.py) regenerates
both tables from the saved evidence.

| Input | Earlier mean ms | Boot 1 ms | Boot 2 ms | Mean ± 95% ms | Δ ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 47.74 | 47.93 | 47.29 | 47.61 ± 4.08 | -0.14 |
| 2 | 44.37 | 44.62 | 44.73 | 44.67 ± 0.70 | +0.30 |
| 4 | 45.63 | 45.46 | 45.55 | 45.50 ± 0.53 | -0.13 |
| 8 | 50.52 | 50.57 | 50.52 | 50.55 ± 0.30 | +0.02 |
| 16 | 59.25 | 59.27 | 58.75 | 59.01 ± 3.33 | -0.24 |
| 32 | 71.60 | 72.40 | 71.21 | 71.81 ± 7.60 | +0.20 |
| 64 | 90.52 | 91.68 | 90.29 | 90.98 ± 8.84 | +0.46 |
| 127 | 117.47 | 116.08 | 116.19 | 116.14 ± 0.72 | -1.33 |
| 128 | 117.67 | 115.43 | 115.48 | 115.46 ± 0.31 | -2.21 |
| 129 | 119.85 | 119.45 | 119.26 | 119.36 ± 1.18 | -0.50 |
| 218 | 158.07 | 156.37 | 155.51 | 155.94 ± 5.46 | -2.13 |
| 219 | 151.84 | 147.83 | 151.51 | 149.67 ± 23.39 | -2.16 |
| 256 | 159.12 | 157.55 | 158.01 | 157.78 ± 2.92 | -1.35 |
| 512 | 218.58 | 218.75 | 218.36 | 218.55 ± 2.45 | -0.03 |
| 513 | 216.22 | 213.59 | 215.22 | 214.41 ± 10.39 | -1.81 |
| 1,024 | 285.83 | 284.43 | 283.91 | 284.17 ± 3.30 | -1.67 |
| 2,048 | 384.30 | 376.85 | 376.87 | 376.86 ± 0.08 | -7.44 |
| 2,559 | 431.55 | 426.56 | 425.03 | 425.79 ± 9.74 | -5.76 |
| 2,560 | 432.73 | 422.43 | 420.67 | 421.55 ± 11.20 | -11.19 |
| 2,561 | 444.25 | 434.42 | 434.60 | 434.51 ± 1.09 | -9.74 |
| 4,096 | 600.31 | 590.13 | 618.45 | 604.29 ± 179.94 | +3.98 |
| 8,192 | 958.16 | 947.32 | 991.58 | 969.45 ± 281.19 | +11.29 |
| 16,192 | 1,615.73 | 1,607.89 | 1,621.49 | 1,614.69 ± 86.41 | -1.04 |
| 16,193 | 1,892.34 | 1,870.17 | 1,869.65 | 1,869.91 ± 3.29 | -22.43 |
| 16,384 | 1,979.79 | 1,949.92 | 1,943.84 | 1,946.88 ± 38.61 | -32.91 |
| 32,768 | 3,431.43 | 3,370.76 | 3,372.66 | 3,371.71 ± 12.05 | -59.72 |
| 65,536 | 6,371.79 | 6,553.18 | 6,272.03 | 6,412.60 ± 1,786.18 | +40.82 |
| 131,072 | 12,138.07 | 12,017.44 | 11,979.04 | 11,998.24 ± 243.98 | -139.83 |
| 262,144 | 24,150.69 | 24,075.93 | 23,861.94 | 23,968.94 ± 1,359.50 | -181.75 |
| 524,288 | 48,963.77 | 48,933.29 | 48,995.47 | 48,964.38 ± 395.05 | +0.62 |
| 1,048,575 | 102,718.64 | 102,438.00 | 102,300.34 | 102,369.17 ± 874.60 | -349.46 |

## Reproduction

Run in a fresh coordinated four-node TP4 window only. The controller
and serving checkouts are separate. Verify all holds and requests,
read the live and shape lines on every plan, confirm a clean identical
revision before startup and verify idle state before stopping. Every
applied command below follows its reviewed plan without `--apply`.
The original window was dgx1-1797196455. Use the new token on a rerun.

```sh
P=$HOME/projects/spark-ds41f
Q=$HOME/spark-lab/agents/quality-82-live
W=$Q/spark-ds41f
E=experiments/2026-12-13-c82-cold-prefill
O=$Q/ced-perf
rev=525106664fb7bf5c6f1fce9a5cf47502b01f1a43
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
profile="$E/joint-wave.json"
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
R="$Q/cold-2560/coverage-5251066"
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
cd "$P"
git -C "$W" fetch --no-tags origin feat/c82-cold-prefill
git -C "$W" checkout --detach "$rev"
(cd "$W"; git diff --check e147362dc33..HEAD; bin/spark doctor
 bin/spark --cluster-config "$profile" doctor
 python3 -B "$E/mixed.py" --check)
python3 -B -I -u "$W/$E/range_exact.py" --check
python3 scripts/lab.py window open --production-config config/cluster.json --note c82-span
# Set window from the new hold. Verify the holder and token before each job.
window=$(python3 -B -c 'from spark_ds41f import lab; h=lab.read_hold(); assert h["holder"]=="spark-lab: c82-span";print(h["window"])')
mkdir "$R"
bin/spark --cluster-config config/cluster.json cluster stop --parallel --apply
(cd "$W"; bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply)
# Once per label coverage1 then coverage2. Stop the group before the repeat.
bin/spark --cluster-config "$profile" cluster start --replace --apply > "$R/start-$label.log" 2>&1
bin/spark --cluster-config "$profile" doctor --live
M=packages/spark_ds41/spark_ds41
for n in dgx1 dgx2 dgx3 dgx4;do
 ssh "$n" 'set -eu; cd ~/projects/spark-ds41f
 for rel in tilelang/moe.py model/ced.py model/model_state.py model/model.py;do
 local_sha=$(sha256sum packages/spark_ds41/spark_ds41/"$rel" | cut -d" " -f1)
 actual=$(docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/"$rel" /opt/spark-ds41f/candidate/spark_ds41/spark_ds41/"$rel" |cut -d" " -f1|sort -u)
 test "$local_sha" = "$actual" && echo "$rel $actual" || exit 1
 done' > "$R/$label.$n.overlay" || exit 1
 cmp "$R/$label.dgx1.overlay" "$R/$label.$n.overlay"
done
cat "$R/$label.dgx1.overlay"
test "$(git rev-parse HEAD)" = "$rev" && test -z "$(git status --porcelain)"
python3 -B -c 'from spark_ds41f import lab; assert lab.requests_in_flight()==0.0'
for node in dgx1 dgx2 dgx3 dgx4;do
 ssh "$node" 'set -eu; cd ~/projects/spark-ds41f; git rev-parse HEAD;test -z "$(git status --porcelain)";docker inspect spark-ds41f --format "{{.Image}} {{.State.Running}} {{.State.StartedAt}}";grep -E "^(MemAvailable|SwapFree):" /proc/meminfo' > "$R/$label.pre.$node" || exit 1
 grep -qx "$rev" "$R/$label.pre.$node"; grep -q "^$image true " "$R/$label.pre.$node";done
test ! -e "$R/$label"; rc=0
bin/spark --cluster-config "$profile" bench --suites quality,prefill,prefix --prefill-text filler --prefill-sizes 2048,32768,65536,131072 --prefill-repeats 3 --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label" > "$R/$label.bench" 2>&1 || rc=$?
echo "$rc" > "$R/$label.exit"
echo "comparison exit $rc"
grep -E '(quality|regression:|warm TTFT|prefill tok/s|saved report)' "$R/$label.bench" |cut -c1-173|tail -11
if [ "$rc" != "0" ]; then
 test "$rc" = 1 && grep -q 'regression:' "$R/$label.bench" || { tail -9 "$R/$label.bench" |cut -c1-182;exit 1; }
fi
# Inspect the full comparison and health before proceeding.
python3 -B -I -u "$E/verify.py" "$R/$label-exact" "$O/base2-exact" > "$R/$label.verify" 2>&1
for d in dgx1 dgx2 dgx3 dgx4;do
 ssh "$d" 'set -eu; cd ~/projects/spark-ds41f; git rev-parse HEAD;docker inspect spark-ds41f --format "{{.Image}} {{.State.Running}} {{.State.StartedAt}}";grep -E "^(MemAvailable|SwapFree):" /proc/meminfo' > "$R/$label.$d" || exit 1
 grep -qx "$rev" "$R/$label.$d"; grep -q "^$image true " "$R/$label.$d"
 ssh "$d" 'docker logs spark-ds41f 2>&1 |grep -E "CED (query suffix|ring tail|distributed rows|column exchange active|native submit|joint expert tiles active|tall expert tiles active)|torch_allocator_slack=|[Ee]ngineCore failed|numerical corruption|TP4SCREEN step="' > "$R/$label.$d.markers" || exit 1
 if grep -Eq 'numerical corruption|TP4SCREEN step=|[Ee]ngineCore failed' "$R/$label.$d.markers";then echo "unexpected marker $d";exit 1;fi
 for s in 'query suffix' 'column exchange active' 'joint expert tiles active' 'native submit' 'ring tail';do grep -q "CED $s" "$R/$label.$d.markers" || { echo "missing $s on $d";exit 1; };done
done
bin/spark --cluster-config "$profile" doctor --live
python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" > "$R/$label.range" 2> "$R/$label.err"
bin/spark --cluster-config "$profile" cluster stop --parallel --apply
# After both labels and the separate isolated GPU tests
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
# In a separate checkout at the evidence revision f5f3ff21a99 or later
# Read the saved samples. Do not write to the serving checkout.
cd "$W"
git fetch --no-tags origin feat/c82-cold-prefill
git checkout -q --detach f5f3ff21a99
python3 -B "$E/collect_history.py" "$Q/ced-perf" "$Q/cold-2560"
python3 -B "$E/collect_coverage.py" "$R" coverage1 coverage2
python3 -B "$E/check_coverage.py"
python3 -B "$E/standings.py"
python3 -B "$E/records.py"
```


The following read-only check compares the stored thermal and power
counters. Run on the head from the separate client checkout.

```sh
cd "$W"
python3 -B - "$Q" <<'PY'
import json,sys
from pathlib import Path
q=Path(sys.argv[1])
for root in [q/"ced-perf",q/"cold-2560"]:
 for p in sorted(root.glob("**/bench.json")):
  label=p.parent.name
  if label not in ("coverage1","coverage2","native1","native2","band1","band2","padded1","padded2","fast1","fast2","group1"): continue
  report=json.loads(p.read_text())
  t=list(report['thermal'].values())
  print(label, max(u["max_gpu_c"] for u in t),min(u["min_headroom_c"] for u in t),sum(u["thermal_slowdown_ms"] for u in t),sum(u["power_cap_ms"] for u in t),len(report["discarded_samples"]), report["suites"]["prefix"]["warm_hit_rate"]["mean"],report["suites"]["prefix"]["warm_ttft_s"]["mean"])
PY
```
