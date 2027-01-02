# candidate-89 on tp3-triangle-4k: two-boot bench (site report)

## Summary

Site bench of `candidate-89` on a 3-node switchless triangle at `tp3-triangle-4k`
(4 KiB pages, kernel `7.0.0-1027-nvidia`, driver 580.196.07). Every gate passed and
`bin/spark bench --full` ran to completion on two boots (`b1`, `b2`); the ring was
rebooted between them (guarded `cluster reboot --stop --apply`), not before `b1`.

This is a site report, not a request to promote: `manifests/frozen/candidate-89.json`
still lists `tp3-triangle-4k` as configuration only (`verified: false`).

It adds the shape's bench record for the frozen candidate because `candidate-90` did
not qualify for `tp3-triangle-4k`: its `bench --full` fails the temperature-0
repeatability check through Sonar ([#1511](https://github.com/christopherowen/spark-ds41f/issues/1511)),
and [the candidate-90 README](../2026-12-24-candidate-90/README.md) lists the shape
under "Not covered". `candidate-89` is the frozen base candidate-90 was built on.

## Arms

| | |
| --- | --- |
| candidate | `candidate-89` (`8c6383c8e56912f92f6d2fe11446123b8e3ac1ad`) |
| image | `spark-ds41f:exp-candidate-88-performance-r9e` |
| profile | `experiments/2026-12-22-candidate-88-performance/tp3-triangle-4k.json` |
| site overlay | `config/cluster-c89-4k.local.json` — copy of [cluster-c89-4k.json](cluster-c89-4k.json) here (`*.local.json` is gitignored); sets the kernel to `7.0.0-1027-nvidia`, 4096-byte pages |
| shape | `tp3-triangle-4k`: 3 nodes, TP=3, 262,144 context, 8 sequences, `max_num_batched_tokens` 4144, KV 2,362,232,012 B per rank, drafts 5 |
| model | `deepseek-v4.1-flash` |

The overlay's `notes` text says "drafts 7" — an error in the notes only: the resolved
profile carries `num_speculative_tokens: 5` (the release's top-level `drafts: 5`; the
shape note also says `drafts=5`). `cluster-c89-4k.json` is left byte-identical because its
sha256 is the `cluster_config_sha256` recorded in both bench reports
(`8d7bd37d…001e03`).

## Environment (deviations from the promoted profile)

- 3x DGX Spark (GB10), switchless triangle, TP=3.
- Kernel `7.0.0-1027-nvidia` (4 KiB pages), driver 580.196.07. The recipe's prepared
  pair is `7.0.0-1019-nvidia` / 4096-byte pages / driver 580.178.04; `doctor --live`
  reports 83 warnings, rc 0.
- No fan-control service. GPU max 71 °C, board max 82.0 °C, thermal slowdown 0 ms.
- The lane was already running at `b1`: the three containers started 2026-12-29 16:49 UTC
  (`identity.nodes.*.container_started_at` in `bench-b1.json`), the day before, after an
  admission re-check, so JIT caches were warm at `b1` and were not cleared. There was no
  reboot before `b1`. Between `b1` and `b2` the ring went through
  `cluster reboot --stop --apply --cool-timeout 1800` (stop serving, cool below 49 °C,
  ≥120 s dwell, fans in the low automatic state); the warm start after the reboot had the
  API ready at +101.2 s.

## Commands

Gates (against the running lane):

```bash
bin/spark --cluster-config config/cluster-c89-4k.local.json doctor --live --verbose
python3 scripts/sonar_determinism.py http://<head>:8000 --tokens 192 --long-lines 700 --wide
python3 scripts/sonar_determinism.py http://<head>:8000 --tokens 192 --long-lines 700 --wide --no-logprobs
python3 scripts/distinct_streams.py http://<head>:8000 --streams 16 --samples 4 --tokens 256   # then 8, 4
python3 scripts/batch_invariance_gate.py http://<head>:8000 --model deepseek-v4.1-flash --repeats 10 --mismatch-dir /tmp/c89_mismatches
```

Bench, boot 1, then `bin/spark --cluster-config config/cluster-c89-4k.local.json cluster
reboot --stop --apply`, `cluster start --apply --replace --change-shape`, boot 2:

```bash
bin/spark --cluster-config config/cluster-c89-4k.local.json bench --full \
  --output results/private/bench/c89-4k-b1 --cool-for-reboot --cool-timeout 1800 \
  --admission-tokens 65536 --admission-output-tokens 4096 --admission-force-length
bin/spark --cluster-config config/cluster-c89-4k.local.json bench --full \
  --output results/private/bench/c89-4k-b2 \
  --admission-tokens 65536 --admission-output-tokens 4096 --admission-force-length
```

`b1` ran with `--cool-for-reboot`: `bench-b1.json` records the post-run `reboot_cooling`
phase (252.3 s on 192.168.0.169, 79.8 → 47.0 °C); `b2`, the last boot, has no such phase.

The admission flags are needed at this shape. At the CLI default of 256 output tokens the
gate fails on a healthy build: [bench-admission-256.json](bench-admission-256.json) is that
run (`output_tokens` 256, all four requests `ok`, `peak_running` 3, wall 42.4 s, ttft
6.1 / 16.9 / 27.9 / 38.7 s), and the earlier aborted `b1` attempt (2026-12-30 04:41 UTC)
hit the same `FAIL: admission failed`. The cause — the four 256-token responses finish in
a few seconds, so the 1 s `/metrics` poll `PeakWatch` uses can miss the window with four
requests running — is inferred from those timings, not measured. With 4096 output tokens
the gate passes at `peak_running` 4.

Comparison against the shape's recorded reference (an arm carries no `benchmark_reference`,
so `bench --full` itself compared with nothing):

```bash
bin/spark --cluster-config config/cluster-c89-4k.local.json bench --report \
  results/private/bench/c89-4k-b2/bench.json \
  --compare manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp34k.json
```

## Gates (before b1)

| Gate | Result |
| --- | --- |
| `doctor --live` | OK, 83 warnings, rc 0 |
| `sonar_determinism.py --wide` (logprobs) | `identical: true`; `reference_sha256 99bacc59…`, `long_sha256 6a6c9357…` |
| `sonar_determinism.py --wide --no-logprobs` (greedy) | `identical: true`; `f512cea2…` / `70a8a56e…` |
| `distinct_streams.py` c16 / c8 / c4 | 171.69 / 168.25 / 126.02 tok/s |
| `batch_invariance_gate.py --repeats 10` | PASS: 1120/1120 batch, 112 solo pairs, 0 mismatches |

The four determinism digests match the `tp3-switched` `gate_hashes` recorded in
`manifests/frozen/candidate-89.json` (`99bacc59`, `6a6c9357`, `f512cea2`, `70a8a56e`).

## Results

`b1` 2026-12-30T11:46:53Z–12:33:53Z; `b2` 12:54:30Z–13:33:37Z. Both boots: quality 5/5,
no discarded samples.

Decode (aggregate tok/s, and mean step ms):

| point | b1 tok/s | b2 tok/s | b1 step ms | b2 step ms | b1 tok/step | b2 tok/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose-c1 | 73.2 | 73.8 | 32.08 | 31.76 | 2.376 | 2.371 |
| prose-c2 | 135.8 | 137.6 | 30.30 | 29.92 | 2.101 | 2.102 |
| prose-c4 | 257.3 | 261.3 | 31.65 | 31.29 | 2.081 | 2.090 |
| prose-c8 | 458.3 | 465.7 | 35.55 | 35.00 | 2.075 | 2.084 |
| code-c1 | 103.4 | 104.3 | 37.50 | 37.05 | 3.954 | 3.944 |
| code-c2 | 191.5 | 194.3 | 36.03 | 35.55 | 3.564 | 3.569 |
| code-c4 | 353.7 | 361.2 | 38.73 | 36.93 | 3.518 | 3.447 |
| code-c8 | 629.5 | 634.9 | 42.24 | 41.91 | 3.440 | 3.440 |

The two boots agree within about 1.5%, except `code-c4`: step time 38.73 → 36.93 ms
(−4.7%) and aggregate 353.7 → 361.2 tok/s (+2.1%).

| Suite | b1 | b2 |
| --- | --- | --- |
| prefill 2048 / 32768 / 65536 / 131072 tok/s | 6566.8 / 10504.3 / 10643.7 / 10601.4 | 6613.3 / 10429.6 / 10551.7 / 10535.8 |
| prefix replay (cold / warm, hit rate) | 3.025 s / 0.073 s, 1.0 | 3.044 s / 0.067 s, 1.0 |
| admission 4 x 65536 | pass, peak KV 15 %, 92.6 tok/s per stream | pass, peak KV 16 %, 94.4 tok/s per stream |
| min MemAvailable (3 nodes) | 11.79 / 13.48 / 12.26 GiB, swap growth 0 | 12.18 / 13.83 / 12.45 GiB, swap growth 0 |
| GPU max / board max / power max | 71 °C / 80.3 °C / 82.6 W | 68 °C / 82.0 °C / 81.4 W |

## Against the recorded reference

The shape's `benchmark_reference` is
[`manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp34k.json`](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp34k.json)
(candidate-81). That run's own live warnings say it ran `7.0.0-1019-nvidia-64k` /
65536-byte pages, not the profile's 4096. `bench --report --compare` verdicts:

| point | b2 step time vs 1209 | b1 step time vs 1209 |
| --- | --- | --- |
| prose-c1 | +2.7 % slower | +3.7 % slower |
| prose-c2 | +0.2 % same | +1.4 % slower |
| prose-c4 | +1.6 % slower | +2.7 % slower |
| prose-c8 | −2.3 % same | −0.7 % same |
| code-c1 | +8.1 % slower | +9.4 % slower |
| code-c2 | +9.7 % slower | +11.2 % slower |
| code-c4 | +7.6 % slower | +12.9 % slower |
| code-c8 | +8.0 % slower | +8.9 % slower |

Both `bench --report --compare` runs exited 1 on step-time regressions: `b1` five FAILs
(`prose-c1` +3.7 %, `code-c1` +9.4 %, `code-c2` +11.2 %, `code-c4` +12.9 %, `code-c8`
+8.9 %), `b2` four (`code-c1` +8.1 %, `code-c2` +9.7 %, `code-c4` +7.6 %, `code-c8`
+8.0 %).

Prefill is faster than the record: 32768 tokens +22.2 % (b2) / +23.1 % (b1), 131072 tokens
+23.1 % (b2) / +23.9 % (b1).

Aggregate tok/s reads +15 to +20 % (prose) and +29 to +36 % (code) faster across both
boots, but that is acceptance, not step time: candidate-89 accepts 2.37 / 3.94 tokens per
step at prose-c1 / code-c1 against the record's 2.05 / 2.93, and the tool warns the two
runs generated other text, so step time is the comparable figure.

## Conclusion

`candidate-89` on this 4 KiB-page triangle: gates green, both boots agree within ~1.5 %
(`code-c4` 4.7 % apart), prefill +22 to +24 % over the 1209 record. Per decode step it is
slower than the record on code (+8 to +10 % on b2) and within ~3 % on prose; both
`bench --report --compare` runs exited 1 (five step-time regressions on `b1`, including
`prose-c1` +3.7 %, four on `b2`, all on code). The record itself was measured on 64 KiB
pages, so the step-time gap is not attributable to the candidate alone.

## Receipts

- [bench-b1.json](bench-b1.json), [bench-b2.json](bench-b2.json) — the two `bench --full` reports
- [bench-admission-256.json](bench-admission-256.json) — the failed 256-output-token admission run (`peak_running` 3)
- [cluster-c89-4k.json](cluster-c89-4k.json) — the site overlay (`config/cluster-c89-4k.local.json`)
- [compare-b1.txt](compare-b1.txt), [compare-b2.txt](compare-b2.txt) — `bench --report --compare` output
- [gates.txt](gates.txt) — `doctor --live`, determinism, distinct-streams and batch-invariance output
