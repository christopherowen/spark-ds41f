# Verify idle admission on TP4

Base `7df11eb437fe49d17213a022a106fdf42ee8d2ec`, candidate 82 r21.
Keep 128 tokens of CED replay and local prefix reuse. Change only
the idle-burst quiet gap, which this candidate unsets relative to
the inherited 1209 profile. Reapply the inherited 0.4 ms value.
Compare the same TP4 ring, 64 KiB, 1017 image and pinned Sonar client
with the gap disabled and with the recorded 1126 and 1209 releases.
Measure simultaneous arrival spread, request completion, decode rate
and cold and warm prefix latency. Reject a repeatable loss at c1.

## Admission and decode comparison

The first boot ran `c2923daa2a4c21dcf0e7bc18e342a5f7ccd75789` with
`experiments/2026-12-13-c82-burst/tp4.json`. All runtime fields
matched the r21 control after removing the 0.4 ms value. The resolved
notes differed. Doctor flagged that single environment difference from
the r21 profile and the existing weight shard fragmentation advisory
on dgx2 and dgx3. The four live containers reported a 20 ms cap and a
0.4 ms quiet gap. Neither setting changes the cache or model image.

The repeat uses `e147362dc33d3732df7cc90fe24e71ed531fc7b6` and
`experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4-dev.json`.
This removes the suppression of the inherited policy in all 16 base
profiles. Keep the 1209 values in one place. A single admission on an
idle engine can wait for the quiet interval. Once the engine is busy
this setting adds no buffering.

Both boots used r21
`sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a`
and Sonar `d430736ed3af6821bf131b711add441b155a8d68` with seed 0.
The two controls dec21 and dec21b used the same r21 image on the
same machine group with the same dev profile and no quiet interval.
The controls ran the decode and prefill suites separately. Find
their commands at `experiments/2026-12-13-c82-ced-reuse/README.md`
on `feat/c82-ced-reuse`. All reports remain private under the head's
quality-82-live/ced-perf directory.

For each revision use the shared window and cluster steps in that
record. `P` is the deployment checkout on the head, `W` is the
separate controller at the published revision and `R` is the private
output directory. Review every plan and verify the window, holds,
idleness and group identity before each change.

```sh
cd "$P"
bin/spark site shape
bin/spark --cluster-config "$previous" cluster stop
bin/spark --cluster-config "$previous" cluster stop --parallel --apply
cd "$W"
git diff --check "$rev^" "$rev"
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster sync --revision "$rev"
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
cd "$P"
bin/spark --cluster-config "$profile" cluster start --replace
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
bin/spark --cluster-config "$profile" bench --suites quality,decode,prefill,prefix \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 \
  --compare manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json \
  --output "$R/$label" --concurrency 1,16 --decode-cases prose,code \
  --min-samples 6 --max-samples 8
```

Run these host checks in the clean published checkout of
`e147362dc33` before the repeat. Both doctor checks passed, as did
the 71 tests. A fresh prepare, build check and installed test run for
the identical r21 image are in the CED record. Only configuration,
documentation and the isolation test changed after that build.

```sh
cd "$W"
git diff --check 5f6cc77d4db..HEAD
bin/spark doctor
bin/spark --cluster-config "$profile" doctor
python3 -B -I tests/test_candidate_82_isolation.py
python3 -B -m unittest discover -s tests -p test_recipe.py
python3 -B -m unittest discover -s tests -p test_first_start.py
```

All throughput columns below are tokens per second. Each concurrency-one
case had six rounds. The other column counts are per case at 16 clients.
All 472 decode requests across the two gap runs completed 256 tokens
with the same Sonar output fingerprints as the reference. The prose
fingerprint was `4bf966813b8075c0` and code `e2e644f079b7b8c3`.
An initial analysis tried to read group2 before the decode suite had
written its results. A later check assumed a 64-digit hash. Repeating
after the suite finished and checking the stored 16-digit fingerprints
succeeded on all 1,276 candidate requests and 408 recorded release
requests at the selected concurrencies.

| Label | Prose c1 | Code c1 | Prose c16 | Code c16 | c16 rounds | Prose step ms c16 | Code step ms c16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1126 | 84.82 | 105.37 | 740.77 | 865.41 | 6 | 40.66 | 46.02 |
| 1209 | 85.40 | 106.03 | 776.22 | 890.26 | 6 | 38.28 | 44.87 |
| dec21 | 83.97 | 104.54 | 656.74 | 788.54 | 8 | 48.42 | 51.25 |
| dec21b | 84.32 | 105.42 | 663.22 | 821.25 | 8 | 47.10 | 48.31 |
| group1 | 83.93 | 104.51 | 774.84 | 879.17 | 6 | 38.51 | 45.04 |
| group2 | 83.72 | 104.85 | 751.66 | 871.96 | 8 | 40.01 | 45.63 |

Median TTFT across c16 requests for prose / code went from
542 / 575 ms and 544 / 575 ms to 423 / 454 ms and 426 / 456 ms.
For each c16 round, subtract the earliest reported first token from the
latest. With the gap absent every r21 control round (32 of 32) spanned
at least 16 ms. With the gap present 26 of 28 spanned 1–3 ms. Include
both exceptions. The third prose round of group2 spanned 62 ms and
measured 624 tok/s. The second code round spanned 66 ms and measured
830 tok/s. These are client timings. They do not prove which requests
shared a particular GPU step.


The 95% difference intervals on c16 decode vs 1126 were +3.6% to +5.6%
for prose and +0.4% to +2.7% for code on group1. Group2 measured
−4.5% to +7.4% and −1.0% to +2.6%. Both group2 means exceeded 1126
but neither improvement was significant on that boot. Single-request
prose remained 1.0% and 1.3% below 1126.

| Label | 2K | 32K | 64K | 128K | Cold ms | Warm ms | Hit rate | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1126 | 5928 | 10237 | 10528 | 10638 | 3106 | 203 | .990 | 13.85 |
| 1209 | 5844 | 10432 | 10590 | 10631 | 3059 | 213 | .990 | 12.20 |
| fast1 | 5815 | 10399 | 10499 | 10433 | 3106 | 142 | .998 | 15.19 |
| fast2 | 5588 | 10334 | 10493 | 10450 | 3103 | 141 | .998 | 15.28 |
| group1 | 5789 | 10286 | 10448 | 10434 | 3083 | 138 | .998 | 15.46 |
| group2 | 5747 | 10224 | 10419 | 10422 | 3097 | 147 | .998 | 15.48 |
| small2 | 5726 | — | — | — | — | — | — | 15.05 |

At 32K the reported 95% half-widths were 9 / 9 ms for cold / warm
on group1 and 19 / 9 ms on group2. The corresponding 1126 values
were 49 / 2 ms. Each boot had three cold and six warm samples.
Each size had three prefill repeats except small2. The cold differences
overlap the baseline uncertainty. Both warm means improved by 28–32%.
All these runs passed the five quality checks. No swap growth or thermal
slowdown occurred. Memory is the lowest available GiB across all ranks.

Group1 passed Sonar's thresholds. Group2 exited 1 on 2K prefill with
a 3.0% deficit. The three TTFTs were 346.4, 348.8 and 349.0 ms for
1,999, 2,002 and 2,000 prompt tokens, respectively. A post-run check
initially requested a per-sample `prefill_tps` field that only exists
in the aggregate. Use each sample's `ttft_s` and `prompt_tokens`.
Both 128K points were lower by 1.9–2.0%. The smaller gaps are relevant
even where the suite itself did not fail.

Repeat 2K alone on the same second boot, keeping all samples including
one 379.7 ms request.

```sh
label=small2
bin/spark --cluster-config "$profile" doctor --live
bin/spark --cluster-config "$profile" bench --suites quality,prefill \
  --prefill-text filler --prefill-sizes 2048 --prefill-repeats 12 \
  --prefix-tokens 32768 --seed 0 \
  --compare manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json \
  --output "$R/$label"
```

This command also exited 1. The 12-sample mean was 5,725.7 tok/s,
3.4% below 1126 (95% interval −5.1% to −1.7%).
A 0.4 ms configured quiet gap alone cannot account for the 10–12 ms
difference in mean end-to-end time. These measurements do not identify
the cause of that difference. Both the unmodified r20 control and the
previous release were already below 1126 at 2K. Keep the two improvements
in the candidate. Leave qualification open for the single-request and
prefill differences. Only TP4 ring was measured.


The [window record](https://github.com/christopherowen/spark-ds41f/blob/8e817277e72d2b7ce1534a9245b810fee74746df/experiments/2026-12-13-c82-ced-reuse/README.md#restoration)
contains the coordinated return to production and post-restore checks.
