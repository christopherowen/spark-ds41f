# CED prefix reuse on TP4

Base e778d7ba45eaed25f90ed1052dc89310c6133a25, candidate-82 r20, 1017.
The target is the saved 1126 TP4 ring, 64 KiB, 32K repeated-prefix time
of 203 ms or faster on both boots, with the same cold, decode and
mixed workload performance floor and exact candidate r20 scores.
A warm win alone cannot qualify this change.

Keep the existing 2,560-token reconstruction policy on a miss. Test one
change first. At a compatible prefix, reuse an aligned tail of completed
decoder and draft pages in the ordinary KV pool, subject to normal
eviction. Require all groups and a valid computed history. Do not retain
requests or fix pages in memory.

Use the pinned Sonar client. Compare identical prompts, actual hits,
divergent tails, cache isolation, eviction and concurrent requests with
r20. Include the 128 and 2,560 boundaries, block boundaries, the 32K
prefix workload and long contexts. Reject any numerical difference.
Keep unqualified code out of the candidate. Keep results and errors
from failed attempts.

## Depth experiment

Relative to 9908cb59262, vary only the number of rows evaluated by later
layers of an ordinary single final prefill. Keep layer 20 global KV and
candidate storage intact. At each subsequent index-source group, use
trailing views of the original request's metadata and carries. Compute
2,560, 2,048, 1,536, 1,024 and 512 rows at most. Each group consumes
four 127-row lookbacks. The last group must have at least 509 inputs to
preserve the last output and 128 live KV inputs. Keep streaming, scoring,
recovery, pipelined, looping and mixed paths on their original geometry.
Reject a change in exact reported scores on any retained input. Compare
against both 1126 and the prior boot with prefix restoration alone.

## Controlled TP4 screen, 13 December 2026

All serving runs used the four-node ring with 64 KiB pages, the 1017
snapshot, seed 0, the clean Sonar checkout at
`d430736ed3af6821bf131b711add441b155a8d68` and the r20 image
`sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd`.
Use the recorded 1126 TP4 result as the floor. No released image was
remeasured. The 1209 row is a second recorded reference.

Each row names one boot. TPS columns are mean prefill tokens per second
for the four requested filler lengths, three samples each. Times are mean
32K prefix TTFT in milliseconds, three cold and six warm samples. Memory
is minimum available GiB across all four machines. A dash means no test.

| Boot | 2K | 32K | 64K | 128K | Cold | Warm | Hit rate | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1126 | 5928 | 10237 | 10528 | 10638 | 3106 | 203 | .990 | 13.85 |
| 1209 | 5844 | 10432 | 10590 | 10631 | 3059 | 213 | .990 | 12.20 |
| base1 | 3590 | 9162 | 9856 | 10109 | 3450 | 770 | .918 | 14.94 |
| base2 | 3582 | 9211 | 9845 | 10065 | 3452 | 760 | .918 | 14.92 |
| warm1 | 3645 | 9270 | 9808 | 10126 | 3481 | 150 | .998 | 14.56 |
| warm2 | — | — | — | — | 3444 | 149 | .998 | 14.98 |
| short1 | 5874 | 10318 | 10483 | 10504 | 3091 | 210 | .990 | 15.28 |
| short2 | 5811 | 10370 | 10403 | 10471 | 3087 | 210 | .990 | 15.06 |

The raw results remain in the private `ced-perf` directory under the
quality-82-live job on the head. Each label has a `bench.json`, bench and
doctor logs, and per-node start evidence. The two warm series ran from
149.0 to 151.9 ms and 145.2 to 151.6 ms. Restoring the aligned 31,744
tokens of a 31,798-token input leaves 54 to compute. The controls reused
29,184 at 2,560 and 31,488 at 128. A cold request still has to build the
decoder rows on the first pass.

### Reproduction

The controller renewed its hold, checked every participating node for
other requests and holds, verified clean deployment checkouts, and
confirmed idle service, the live group and unchanged shape before
applying each plan. Retain the original production revision to restore
the group once. Use the same profile to run the plan and the action.
`W` is a clean separate controller checkout at the target revision for
sync. `P` is the deployment checkout on the head. `R` is the private
output directory. The cache-only and depth arms use the experiment
profile's read-only mounts, no retag of the base image.

| Labels | Revision | Profile | Variable |
|---|---|---|---|
| base1, base2 | e778d7ba45eaed25f90ed1052dc89310c6133a25 | $C/tp4-dev.json | 2,560 control |
| warm1, warm2 | 9908cb592621bf4ae10d7d640f517413aeeae9c9 | $E/tp4.json | restore the aligned decoder and draft tail |
| short1, short2 | 5f6cc77d4db0525edf88fab436b8289fb61c8c5d | $C/tp4-dev.json | remove the profile's 2,560 override |

```sh
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-13-c82-ced-reuse
bin/spark site shape
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-ced-1126
# On each revision change, with the current profile in previous.
cd "$P"
bin/spark --cluster-config "$previous" cluster stop
bin/spark --cluster-config "$previous" cluster stop --parallel --apply
cd "$W"
bin/spark doctor
bin/spark --cluster-config "$profile" doctor
git diff --check e778d7ba45eaed25f90ed1052dc89310c6133a25 HEAD
bin/spark --cluster-config "$profile" cluster sync --revision "$rev"
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
cd "$P"
# Repeat this part for the second boot.
bin/spark --cluster-config "$profile" cluster start --replace
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
suites=quality,prefill,prefix
# warm2 repeated only quality,prefix
bin/spark --cluster-config "$profile" bench --suites "$suites" \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 \
  --compare manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json \
  --output "$R/$label"
```

The pinned `verify.py` (SHA-256
`6b367affc5e08f5e40f45a6a06c7ac8bfd97ed4aa256ed33a0bd7b56134596e3`)
used 17 synthetic lengths from 128 to 65,541 and two independently
salted histories at each length. Check every ID, chosen log probability
and top-five entry in the cold, repeated, changed-last-token and isolated
changed requests. Compare cache counts to the same control, since the
script's advanced-hit counter uses 2,560 as a fixed threshold.

```sh
python3 -I -B -u "$R/verify.py" "$R/base2-exact"
python3 -I -B -u "$R/verify.py" "$R/trial1-exact" "$R/base2-exact"
python3 -I -B -u "$R/verify.py" "$R/shortA-exact" "$R/base2-exact"
python3 -I -B -u "$R/verify.py" "$R/shortB-exact" "$R/shortA-exact"
```

The warm1 score check (trial1) matched all 408 token IDs and all 68
score records. Eighteen of 34 shared requests reused additional rows.
ShortA returned a mismatch for 16 of 17 lengths against base2. All
34 same-window warm pairs agreed. Fourteen of 68 first tokens, 58
sequences and 232 of 408 output tokens changed between windows.
ShortB matched shortA on all 408 IDs and all 68 score records.
The 68 requests include repeats and branches. They have no reference
answer and measure differences, not accuracy.

The first CPU collection also included `test_ced_prefix_window.py`
and failed on the uninitialized TileLang module during import. The
isolated page and NumPy receptive-field tests passed 41 cases. Adding
the grouped-depth dependency model passed 59. These are CPU checks.

After adding an equal-length check and explicit exclusions for partial
prompt scoring, resumable input, external adapters and embeddings, 47
CPU tests passed on `948905a1e34` and 65 with the grouped-depth cases
on `4b3e9c0459a`. All six initial performance runs passed 5/5 quality
checks with zero swap growth and zero thermal slowdown. The 128K
throughput deficits at 128 were 1.3% and 1.6%, with only the first
run's interval entirely below 1126.

```sh
# Isolated CPU test. Use the same image digest above. Add test_depth.py
# next to test_restore.py for the grouped-depth branch.
m="$W/packages/spark_ds41"
docker run --rm --pull=never --runtime=runc --network none \
  --user "$(id -u):$(id -g)" --cpus=1 --memory=3g --memory-swap=3g \
  -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 \
  -e VLLM_TARGET_DEVICE=cpu -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$m":/src:ro -v "$W/$E":/probe:ro \
  -v "$m/spark_ds41":/usr/local/lib/python3.14/dist-packages/spark_ds41:ro \
  -v "$m/spark_ds41":/opt/spark-ds41f/candidate/spark_ds41/spark_ds41:ro \
  -w /tmp --entrypoint bash "$image" -ec '
cp /src/tests/models/test_deepseek_v41_ced_receptive_field.py /probe/test_restore.py .
python3 -B -m pytest -p no:cacheprovider --disable-warnings -q --tb=short test_*.py'
```

### Later decoder layers

Boots thin1 and thin2 used 4b3e9c0459a9c48913236761dd78318c85cf9e56,
$E/tp4.json. Relative to warm1, test the interaction of grouped row
trimming with the stricter cache match. The input lengths for restoration
agree in this screen. Run the exact check as above, with depA against
base2. All 408 IDs, chosen and top-five scores matched. There were 18
additional hits. A logged 513 to 512 reduction confirmed execution.
The first boot ran all three suites and the repeat used quality,prefix.

| Boot | 2K | 32K | 64K | 128K | Cold | Warm | Hit rate | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| thin1 | 3820 | 9558 | 10050 | 10229 | 3326 | 157 | .998 | 14.67 |
| thin2 | — | — | — | — | 3312 | 149 | .998 | 14.97 |

Both passed 5/5 with no swap growth or thermal slowdown. The first
benchmark exited 1 for prefill regressions of 35.6%, 6.6%, 4.5% and
3.8%. These boots save 124 to 140 ms of cold TTFT relative to the
2,560 controls but still exceed 1126 by 206 to 220 ms. Keep out of the
candidate. The next comparison changes only row placement after layer
20. Use the existing sequence parallel policy inside each width and
regroup the surviving rows between widths.

The first distributed test, distA at 35f6da0c7fd, matched through 384
tokens and failed with HTTP 500 on the first 513-token request. All
ranks reported a routing mask shape mismatch. The API container exited
with status zero. The test looked up a rank's local count of 129 in
metadata keyed by 513. Use the global count to look up that mask, then
the ordinary padded rank slice for both local gate paths. No benchmark
completed on this revision.
