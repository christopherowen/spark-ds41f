# Exposed TP4 exchange time at 2K

**Result.** Across two fresh starts the 2,000-row prefill showed
59.72 ms on the foreground stream in the measured direct exchange
or synchronization intervals. Of that, 25.38 ms was spent waiting
at the end of the short-column exchanges, 6.76 ms at the other
expert exchanges, 11.11 ms at encoder output projection joins and
16.47 ms in decoder output exchange. Those are costs on this build.
There is no equivalent 1209 trace here to subtract. The entire
59.72 ms cannot be treated as removable overhead or as the cause
of the [2K regression](joint.md).

The next useful experiment is to start sending completed expert
columns earlier, then check the cost of the last pending transfer
against the extra startup and assembly cost. The output must retain
the original BF16 representation and FP32 combination order. Even
completely hiding the measured expert joins would leave substantial
time to recover. A separate computation opportunity is to avoid query
and output work for decoder rows that expire directly after their KV
write, subject to auxiliary and index dependencies. No such output
work was removed in these trials.

## What was measured

The final six probes on each start use exact token IDs from the same
deterministic prefix, cold cache salts and one greedy output. Order was
2,000 / 2,048 / 2,048 / 2,000 / 2,000 / 2,048, after two warmups.
The table reports mean milliseconds for the three repetitions at each
length. Sum events across layers of a rank, then average the ranks.
The two model halves use layers 0–19 and 20–39. Every row below
includes four ranks. Compare separately with [the uninstrumented
tests](joint.md). The measured total includes event overhead.

| Boot | Rows | Encoder WO join | Decoder direct | Decoder WO join | Short column join | Other expert join | Sum | Model | Server TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| delay1 | 2,000 | 11.74 | 16.55 | 0 | 24.70 | 6.67 | 59.66 | 363.01 | 380.53 |
| delay2 | 2,000 | 10.48 | 16.38 | 0 | 26.07 | 6.85 | 59.78 | 362.77 | 378.90 |
| delay1 | 2,048 | 11.62 | 10.12 | 3.73 | 24.40 | 6.65 | 56.53 | 367.12 | 383.44 |
| delay2 | 2,048 | 11.78 | 10.35 | 3.25 | 25.70 | 6.37 | 57.46 | 368.48 | 384.78 |

WO denotes the attention output projection. Record CUDA events on the
foreground stream on either side of the direct exchange or the final
wait for the side stream. Time after the start of the operation and
before the last wait may cover useful computation and communication
simultaneously. The wait can include peer skew, copies and assembly.
These intervals do not give link utilization. Host submission times
are retained separately and should never be added to GPU time.

At 2,048 rows the relevant decoder projections split into two slices.
Later shrunken layers stay on the one-slice path, so the trace
contains both direct and joined exchanges. Compared with 2,000,
the exposed decoder exchange fell from 16.47 to 13.73 ms. The
remaining decoder WO work went from 12.30 to 15.84 ms. The whole
decoder WO interval rose from 28.76 to 29.57 ms. Different lengths
also change work and routing. A change to the threshold needs a
fixed-input comparison before attributing the difference to slicing.
There is no basis here to lower the threshold in a release.

The expert chain including dispatch-adjacent projections, combination
and their waits averaged 163.39 ms at 2,000. The 25.38 ms and 6.76 ms
expert joins above are already included. The final probes matched on
token IDs, chosen and top-five scores at each fixed length. For 2,048
and 2,560 we also checked the previous full sweep. There was no
corresponding 2,000-token input in that sweep.

## Reproduction

Base 29d5473793e316476d79b2e687a524d8d05999b1.
Trial 55cd00992690cb066fedd06d68629387cc6a3cff. Use the [same TP4
group](joint.md#method) and the [same window protocol](service.md#reproduce-the-four-node-measurements).
Keep the 2,560 replay, 16,384 batched tokens, 16,192 prefill threshold,
32 sequences, 64 KiB kernel and r21 digest. The trace adds timing
events and uses the original WO-A geometry. The separate large WO-A
tile from the earlier experiment is disabled. The two labels are
`delay1` and `delay2`. After the joint boots use the same commands to
stop the idle group and sync the four nodes to the new trial revision
from the clean controller, checking all reservations and plans before
any apply. Start the entire group twice with the [diagnostic profile](waits.json)
and verify the image, Git revision and live configuration on each boot.

```sh
profile="$E/waits.json"
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
bin/spark --cluster-config "$profile" bench --suites prefill --prefill-text filler \
  --prefill-sizes 2048 --prefill-repeats 3 --seed 0 --compare "$ref" --output "$R/$label"
# Read the comparison failure before continuing. Use the actual new token for each window.
python3 -I -B -u - "$E" "$label" "$window" > "$R/$label.boundary" 2>"$R/$label.boundary.err" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
import range_exact as probe
probe.SIZES=(2000,2048,2048,2000,2000,2048)
probe.run(*sys.argv[2:])
PY
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'C82STAGE ' | sed -E 's/^.*C82STAGE //'" > "$R/$label-$node.events"
done
python3 -B "$E/stage_summary.py" "$R" "$label"
# From the record commit
python3 -B "$E/check_delays.py"
```

[All measurements](delay_runs.json) include the initial Sonar requests,
the warmups and the six probes per boot. Both instrumented Sonar runs
reported a 2K regression (5,044.369 and 5,052.573 tokens/s). Their
actual lengths were 2,000 / 2,001 / 2,000. The previous full suite
had three 2,000-token inputs. Use the full suite for
the performance decision. The minimum reported available memory was
15.80 GiB. Neither diagnostic boot discarded a sample, recorded swap
growth or showed thermal slowdown.

## Restoration

The [earlier restoration commands](service.md#reproduce-the-four-node-measurements)
used `$E/waits.json` as the last profile in window `dgx1-1797174836`.
The controller restarted the original production revision
55e1e3c915fc5e3fe674e75171d0998b6421224d and released the reservation
at 15:48:29 UTC. All four clean checkouts ran the original 1209 digest.
Both model aliases and HTTP 200 on health were verified independently.
Live configuration matched with the existing weight-shard fragmentation
advisory on two nodes.
