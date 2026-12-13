# Six 2K comparisons on one boot

In this TP4-ring experiment all variants start with [native](submission.md),
including the query suffix reduction, CED replay 2,560 and compiled
submissions. All keep fixed batch settings, 64 KiB pages, the r21 image,
1017 weights and the same arithmetic within a matrix product. The screen
changes three aspects of execution.

* **wave** sends [512 columns](wave.md) after four projections. At the
  measured short widths this fits the 2 MiB limit. The control sends
  1,280 columns after ten projections.
* **tall** uses 128-row tiles on the short routed input and output
  projections with two stages and 256 threads. The control uses 64 rows
  and three stages with 128 threads. Dispatch matches the tile height.
  All use the original order of the six routed terms and shared term.
* **remote** projects the rows for the other three ranks first, in up
  to two contiguous spans. It starts exchanging those results while the
  owner projects its own rows. This tests single-slice attention output
  projections with at least 256 local rows. The larger matrix in the
  direct control reads the weights fewer times.

The [diagnostic profile](study.json) selects one policy per group of
four complete single-request prefills eligible for per-layer replay.
It never examines input content, results or times. Before the forward
pass the four ranks compare minimum and maximum ordinal and row count
on their CPU group. They abort on disagreement. Each group starts with
a separate 2,000-token score probe. The next three calls come from the
unchanged Sonar prefill suite at nominal 2K, producing 2,000 / 2,001 /
2,000 tokens. Each call uses a unique cache salt. The order is fixed.
Every rank recorded the selected operations, with 28 eligible expert
layers and 12 remote-first projections when enabled. The 24 forward
markers per rank agree with the client sequence.

The three client TTFTs determine each mean in milliseconds. Use the
mean of individual token rates for throughput. All diagnostics are
included in the client times. Rank setup including synchronization
averaged 2.89 to 3.41 ms across policies on the timed calls. This can
include preexisting rank skew. Avoid subtracting it. Compare each
row directly with [the saved 1209 reference](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json)
at 5,844.374 tokens/s. The request lengths in that record were
2,001 / 2,000 / 2,000. The release ran a broader suite. Minimum GiB is
the lowest available memory on any rank during that policy's Sonar run.

| Policy | 2K tok/s | TTFT ms | Δ control ms | Δ 1209 rate | Min GiB |
|---|---:|---:|---:|---:|---:|
| native | 5,073.15 | 394.30 | +0.00 | -13.20% | 16.48 |
| wave | 5,149.55 | 388.47 | -5.83 | -11.89% | 16.87 |
| tall | 5,133.74 | 389.67 | -4.63 | -12.16% | 16.63 |
| tall-wave | 5,260.95 | 380.23 | -14.07 | -9.98% | 16.83 |
| tall-wave-remote | 5,185.44 | 385.77 | -8.53 | -11.27% | 16.90 |
| remote | 5,113.34 | 391.20 | -3.10 | -12.51% | 16.91 |
| confirm | 5,213.90 | 383.67 | — | -10.79% | 16.45 |

The short projection and transport changes together saved 14.07 ms
against the same-boot native control. Their separate savings were
4.63 ms and 5.83 ms. The combined saving exceeds their sum by 3.60 ms
with this ordering. The extra attention overlap saved 3.10 ms on native
but cost 5.53 ms on the combination. These differences are exploratory.
Three samples in fixed order cannot distinguish small interactions
from drift.

## Fixed confirmation

Keep [joint-wave](joint-wave.json) on the experiment branch. A separate
boot fixed the leading policy and disabled the diagnostic schedule,
per-request synchronization and counts. All four ranks logged 128-row
joint tiles, 512-column compiled submission and one-shot eligibility
during warmup, then the live suffix reduction at 2,000 rows. The
reported workspace remained 1.90 GiB on each rank, with 91.72 GiB
allocated by PyTorch. No slowdown from thermals, discarded sample or
swap growth was reported by Sonar on either boot.

The fixed run delivered 5,213.90 tok/s at 381.2, 383.3 and 386.5 ms.
It still missed the recorded target by 10.79% or 41.40 ms on mean
client TTFT. This is 11.48 ms below the [previous 395.15 ms](submission.md),
a 3.01% increase in throughput. The previous workload ran quality first
and sampled three 2,000-token prompts. The fixed run used the short
screen. For the same workload the best evidence is the seven
three-request groups above. The two boots ran different instrumentation.
Keep their results separate. The 95% half-width of 90.475 tok/s in
the fixed run is across requests. There is only one fixed boot.

Every score probe matched the earlier two controls on its tokenizer
seed, next token, selected score and top-five map. This covers one
cold 2,000-token input. Both the instrumented and fixed profiles are
new. The old 1M and warm-prefix measurements do not qualify them.
The 2K gap remains large enough to keep tuning before another full
qualification. There were no batch or precision changes.

[Input measurements](screen_results.json) include every timing,
comparison failure, score fingerprint and rank marker. Run
`python3 -B "$E/check_screen.py"` on the record revision to verify the
records and regenerate the table. All seven Sonar comparisons exited 1
for 2K throughput. No release or candidate files were updated.

## Reproduce

Base f635cf1ee208d03532f267674023596ef3bef798.
Use b43721b2dff09140456bbc7fc06ef61f462fab2e for the screen
and 5a5d1010d92e90795fa3a562835135ef3fe77b1f for the fixed run.
Each revision was published before use. For the offline checks use
the isolated DGX4 checkout at the respective commit. Both passed.
The CPU container warned about the missing vLLM native extension and
CUDA runtime. It used CPU tensors and TileLang lowering. Doctor
reported the intended experimental variable.

~~~sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
# Each revision
git diff --check e147362dc33..HEAD
bin/spark doctor
python3 -B "$E/mixed.py" --check
# Screen revision
M=packages/spark_ds41/spark_ds41
bin/spark --cluster-config "$E/study.json" doctor |tail -3
docker run --rm --network none --cpus=2 --memory=8g -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall+suffix+native+wave+study
python3 -B test_study.py
'
test -z "$(git status --porcelain)"
# Fixed revision
M=packages/spark_ds41/spark_ds41
bin/spark --cluster-config "$E/joint-wave.json" doctor |tail -3
docker run --rm --network none --cpus=2 --memory=8g -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall+suffix+native+wave+joint
python3 -B test_tall.py
python3 -B test_wave.py
python3 -B check_native.py
'
test -z "$(git status --porcelain)"
~~~

Use [the coordinated four-node procedure](service.md#reproduce-the-four-node-measurements)
with one exclusive reservation, checking all holds, requests and
idle state and reviewing each stop, sync and start before applying it.
Stage each revision in the separate controller before its group sync.
On the head use the following paths. Obtain a fresh window ID on reruns.
The observed window was `dgx1-1797191775`. The group ran
the unchanged TP4 ring with the same r21 digest on all four nodes,
16.5 GiB KV on each, 64 KiB pages, 32 sequences, 16,384 batched
tokens and a 16,192 long-prefill threshold. The server had only this
one client. Readiness took 106.8 seconds and 85.0 seconds respectively.

~~~sh
R=$HOME/spark-lab/agents/quality-82-live/cold-2560
W=$HOME/spark-lab/agents/quality-82-live/spark-ds41f
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
# On the screen boot
profile="$E/study.json"
arms="native wave tall tall-wave tall-wave-remote remote"
# On the separate fixed boot use these two assignments instead
# profile="$E/joint-wave.json"
# arms="confirm"
bin/spark --cluster-config "$profile" doctor --live
for arm in $arms; do
    label="study-$arm"
    python3 -B -I -u "$W/$E/range_exact.py" --screen-2k "$label" "$window" \
      > "$R/$label.screen" 2> "$R/$label.err" || exit 1
    # Verify the schedule marker before timing. The fixed build emits none.
    rc=0
    bin/spark --cluster-config "$profile" bench --suites prefill --prefill-text filler \
      --prefill-sizes 2048 --prefill-repeats 3 --seed 0 --compare "$ref" \
      --output "$R/$label" > "$R/$label.log" 2>&1 || rc=$?
    if [ "$rc" != "0" ]; then
        test "$rc" = 1 && grep -q 'regression: 2048 tokens prefill tok/s' "$R/$label.log" || exit 1
    fi
    for d in dgx1 dgx2 dgx3 dgx4; do
        ssh "$d" "docker logs spark-ds41f 2>&1 | grep -E 'TP4SCREEN|CED joint expert tiles active|CED native submit|CED column exchange active|CED query suffix|\\[memory_breakdown\\]'" > "$R/$label.$d.events"
    done
    # Check all three successful requests, actual lengths, host memory,
    # thermal counters and rank markers before the next group.
done
~~~

Any extra eligible forward invalidates the schedule. The first
diagnostic step was 0 on all ranks and the last was 23. The probe
comes first in both runs to avoid mixing first use with the timed calls.
Before moving to the fixed revision the four ranks were jointly stopped.
Production remained off between the two experiments.

## Restoration

After the fixed run the controller checked the idle group and reviewed
the stop and sync plans. It returned all four checkouts to
55e1e3c915fc5e3fe674e75171d0998b6421224d and reviewed the unchanged
production start plan. The only 1209 start reached API readiness in
80.6 seconds. Each rank had the original production digest
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
Both model aliases advertised 1,048,576 tokens. Doctor validated the
live cluster with the existing weight-shard fragmentation advisory
on dgx2 and dgx3. No maintenance was performed.

~~~sh
bin/spark --cluster-config "$E/joint-wave.json" cluster stop --parallel --apply
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
bin/spark --cluster-config config/cluster.json cluster start --replace --apply
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/health
python3 scripts/lab.py window close --production-config config/cluster.json
python3 scripts/lab.py window status
curl -fsS http://127.0.0.1:8000/health
~~~

At 20:12:09 UTC on 2026-12-13 the controller confirmed production
already serving and released the reservation. Health returned HTTP
200 before and after the close.
