# 2K expert output and rank assembly

Base 9b7c348ffdf2d91a83309650e3da1ad81522028e on the performance
branch. Follow up [the previous short run](screen.md). Hold CED at
2,560 and keep the same TP4 ring, image, model, precision, batch settings,
128-row expert tiles, eviction policy and ten 512-column sends.

Cross two factors in one diagnostic boot. Compute one, two or four
independent 128-column down projection tiles per launch, followed by
one ordered reduction over those columns. Reuse a view of the existing
scratch allocation. For the other factor, read the local slot from
the send tensor and the three peer slots from the receive tensor,
directly into the four original rank positions. This permits a single
receive buffer on the exchange stream. Wait for its work before
releasing any sends. No additional cache or buffer survives the forward.

Run only the exact short probe and the existing three-request 2K
Sonar screen per policy. Compare against the saved 1209 reference.
Keep the 1,280-column route above 2,048 rows. The [offline test](test_span.py)
checks generated launches and simulates assembly across all four ranks,
including padding, subsequent buffer reuse and special BF16 bit patterns.
The offline simulation cannot qualify the live transport or GPU math.

## Results

Keep [joint-wave](joint-wave.json) as the best fixed short-input
profile. None of the five changes justified a confirmation boot.
Each variant took longer than both runs of the control. These are
diagnostic measurements from one boot. Leave candidate-82 unchanged.

| Policy | 2K tok/s | TTFT ms | Δ control ms | Δ 1209 rate | Min GiB |
|---|---:|---:|---:|---:|---:|
| base | 5,192.99 | 385.20 | +0.00 | -11.15% | 16.78 |
| pair | 5,045.84 | 396.43 | +11.23 | -13.66% | 16.86 |
| full | 4,721.69 | 424.20 | +39.00 | -19.21% | 16.63 |
| direct-full | 4,697.05 | 425.90 | +40.70 | -19.63% | 16.74 |
| direct-pair | 4,875.81 | 410.27 | +25.07 | -16.57% | 16.91 |
| direct | 4,977.70 | 401.87 | +16.67 | -14.83% | 16.81 |
| base-end | 5,196.18 | 384.97 | -0.23 | -11.09% | 16.81 |

Base uses 128 columns, pair uses 256 and full uses 512. The direct
variants also place output in rank order and reuse the receive slot.
In 28 layers, grouped tiles reduced the number of GPU launches for the
down projection and fold from 2,240 to 1,120 or 560 per forward.
They also doubled or quadrupled the live intermediate at the point
of consumption. The latency penalty was 11.23 or 39.00 ms on the
original exchange. A larger working set could explain this. The
screen did not count cache misses. The direct variant at the original
width added 16.67 ms. It changes both how the copy is done and how
the buffer is reused. These data cannot isolate their individual costs.

The last control repeated the original four forwards on this boot
to check drift. Its mean was 0.23 ms faster than the first. Keep
the 446.2 ms sample on full. Its other two samples were both above
413 ms. Rates average the three individual token rates. Client
times include synchronization and path counters. Compare to the
[saved release](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json)
at 5,844.374 tokens/s. The best **fixed** version is still 5,213.90
tokens/s, 383.67 ms and 41.40 ms behind on mean TTFT.

All seven 2,000-token probes matched the six saved checks from two
prior controls on the chosen token and top-five scores. The four
ranks logged the same 28 forward ordinals and layer counts. Each
timed group had 2,000 / 2,001 / 2,000 input tokens. Every comparison
failed only on the 2K throughput regression. No sample was discarded,
no swap grew and no thermal slowdown was recorded. Workspace stayed
at 1.90 GiB and allocated Torch memory at 91.72 GiB per rank. Minimum
available memory is the lowest during the corresponding Sonar run.
No longer prompts or warm prefix measurements were needed to reject
these changes.

[Measurements](span_results.json) include all timings, activation
counts, score fingerprints and memory minima. Run
`python3 -B experiments/2026-12-13-c82-cold-prefill/check_screen.py --span`
from the repository root to verify the evidence without a server.

## How to reproduce

Use the [same coordinated procedure](service.md#reproduce-the-four-node-measurements)
and [2K workload](screen.md#reproduce) with these settings. The TP4
ring has 64 KiB pages, 16.5 GiB KV per rank, 16,384 batched tokens,
32 sequences and a 16,192 long-prefill threshold. All four ranks use
model 1017 and the same r21 image. Review all holds and requests,
reserve the idle group and check the shape, profile and plans before
each synchronized operation. Keep the 1209 release manifest fixed.

~~~sh
E=experiments/2026-12-13-c82-cold-prefill
rev=b6401a93436559e89fefc1f59fe95d5129b0fd20
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
profile="$E/span.json"
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
arms="base pair full direct-full direct-pair direct base-end"
W=$HOME/spark-lab/agents/quality-82-live/spark-ds41f
R=$HOME/spark-lab/agents/quality-82-live/cold-2560/columns-b6401a9
# Use a fresh results directory and window ID for a repeat.
# Separate DGX checkout at the published revision, no GPU.
git diff --check e147362dc33..HEAD
bin/spark doctor
python3 -B "$E/mixed.py" --check
bin/spark --cluster-config "$profile" doctor
python3 -B "$E/check_mounts.py" "$image"
# Coordinated group. Inspect each plan first.
python3 scripts/lab.py window open --production-config config/cluster.json --note c82-columns
bin/spark --cluster-config config/cluster.json cluster stop --parallel --apply
# Sync from the clean controller, start from the synced checkout.
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
# Advance only the separate client checkout after checking the diff.
git -C "$W" fetch --no-tags origin feat/c82-cold-prefill
git -C "$W" checkout --detach 91ef69f02a75c83a44e72ae35538171234878c81
python3 -B -I -u "$W/$E/range_exact.py" --check
for arm in $arms; do
    label="study-$arm"
    python3 -B -I -u "$W/$E/range_exact.py" --columns-2k "$label" "$window" \
      > "$R/$label.screen" 2> "$R/$label.err" || exit 1
    # The last group cycles to base at ordinal 24. Keep its output separate.
    # Verify the ordinal, policy and 2,000 rows before timing.
    rc=0
    bin/spark --cluster-config "$profile" bench --suites prefill --prefill-text filler \
      --prefill-sizes 2048 --prefill-repeats 3 --seed 0 --compare "$ref" \
      --output "$R/$label" > "$R/$label.log" 2>&1 || rc=$?
    if [ "$rc" != "0" ]; then
        test "$rc" = 1 && grep -q 'regression: 2048 tokens prefill tok/s' "$R/$label.log" || exit 1
    fi
    for d in dgx1 dgx2 dgx3 dgx4; do
        ssh "$d" "docker logs spark-ds41f 2>&1 | grep 'TP4SCREEN step=' | sed -E 's/^.*TP4SCREEN //'" \
          > "$R/$label.$d.events"
    done
    # Validate rank agreement, actual lengths, temperatures and memory before continuing.
done
~~~

### Failed starts and checks

* At 720d23088d7 the CPU compiler produced all four kernels. The
  mock bound only the selected entry point. The dispatcher also
  looked up the unused 64-row function, failing with
  `AttributeError: submit_wave`. At 9f7237345b2 the dispatcher
  looked up only the selected function. All six policies passed.
  These two checks followed [the CPU command](screen.md#reproduce)
  with the whole source directory mounted, `+span` appended to
  `+study` and `python3 -B test_span.py`.
* The first group start used 9f7237345b2 in window
  `dgx1-1797193386`. The worker could not import
  `place_tp4_band` at readiness. The image used the old columns
  module because the profile mounted only selected files. The
  launcher automatically restored 1209. There was no benchmark.
* At b6401a93436 the profile also mounts `tilelang/columns.py`
  at both package paths. The new offline check uses the profile's
  explicit read-only mounts and leaves the writable cache isolated.
  It passed all 192 mock cases and verified the host launches at
  each width. CPU-only runs reported the expected absence of CUDA
  and the vLLM native extension. Doctor reported the experiment
  environment override. The group stayed reserved for the retry.
* The client originally required the previous reservation name.
  It stopped before sending a request. The client-only revision
  91ef69f02a75c83a44e72ae35538171234878c81 matches the new
  holder and still requires the exact window ID, production restore
  configuration and unexpired lease. The controller verified the
  single-file diff, 31 configured lengths and zero scheduled forwards
  before starting. The four servers and Sonar ran b6401a93436.

## Restoration and future preflight

The successful diagnostic start took 106.6 seconds to API readiness.
After checking the idle state and reviewing all three plans, follow
[the production restoration steps](screen.md#restoration) using
`$E/span.json` for the diagnostic stop. The original profile
started in 80.4 seconds. All four nodes matched the production
commit and image digest. Both aliases advertised 1,048,576 tokens.
The live check reported the existing shard fragmentation advisory
on dgx2 and dgx3. Health returned HTTP 200 before and after the
window closed at 20:40:01 UTC. The closure recognized the running
service, released the hold and did not restart it. No release
benchmark ran. The earlier failed boot did cause an extra automatic
production restart.

To catch a missing overlay before reserving TP4, the follow-up
[CPU runner](check_mounts.py) resolves inherited settings and
can compare both import paths with the actual package changes since
a named base. The first attempt to resolve inherited mounts also tried
to format an unrelated home-directory placeholder and stopped on CPU
with `KeyError: home`. Restrict this check to the two package paths.
Model data and writable caches stay outside the test container.
Use the base of the trial to avoid including unrelated
source changes. The first command checks the omission using the older
profile. It must report missing `tilelang/columns.py` before Docker
starts. The second runs the corrected profile.

~~~sh
base=9b7c348ffdf2d91a83309650e3da1ad81522028e
python3 -B "$E/check_mounts.py" "$image" --base "$base" --profile study.json --test test_study.py
python3 -B "$E/check_mounts.py" "$image" --base "$base"
python3 -B "$E/check_screen.py"
python3 -B "$E/check_screen.py" --span
~~~

At 4544ade76cf the negative test stopped before Docker and named
both missing columns mounts. The corrected file list passed all 192
cases. Both 2K tables and the prior full-range evidence reproduced
from saved data on CPU. `bin/spark doctor` and `git diff --check`
passed. `bin/spark build check` and
`bin/spark --cluster-config "$E/span.json" build check` reported
unprepared build directories in the separate checkout. The trial
used the pinned existing image and read-only mounts. No upstream
source, patch series or image was rebuilt.
