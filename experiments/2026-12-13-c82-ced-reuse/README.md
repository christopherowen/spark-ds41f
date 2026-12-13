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

### Distributed decoder

Both clean distributed boots used the same mounted files and image,
revision `f116a92753fe9782cfd333f246c99e03238cffc6`. The logged
513-row decoder group ran as 129 slots per node. The exact test distB
matched base2 on all 408 tokens and on all top-five and selected scores.
Each boot passed 5/5 quality checks with zero observed thermal slowdown
and swap growth. The first run failed prefill at 2K and 32K with
deficits of 33.6% and 5.2%. Use the earlier command with
`--prefill-sizes 2048,32768` for par1. Use the same quality,prefix
command as warm2 for par2.

| Boot | 2K | 32K | Cold | Warm | Hit rate | GiB |
|---|---:|---:|---:|---:|---:|---:|
| par1 | 3938 | 9707 | 3306 | 151 | .998 | 14.16 |
| par2 | — | — | 3310 | 150 | .998 | 14.97 |

Both still cost an extra 200 to 204 ms on a fresh 32K request versus
1126. In this workload each warm request saves 52 to 53 ms. Four warm
requests per cold request would offset the mean difference, assuming
these same cache hits. This says nothing about the latency of a cache
miss, which stays higher. The extra distributed pass does not clear
the cold floor. Keep the 2,560-token experiments isolated.

### Clean image with bounded CED reuse

R21 at `7df11eb437fe49d17213a022a106fdf42ee8d2ec` starts with
`5f6cc77d4db0525edf88fab436b8289fb61c8c5d`. Change only local warm
prefix reuse. Retain the single shared prompt replay default. No
narrowing, distributed replay, extra mounts or environment controls.
The session measured TP4 only.

- The package digest was
  `7f9e7e963a116f23a5c3a7594811a598a518c7d4657ecc3782658a2554ea035d`.
- The DGX4 builder had 670 GiB free before preparing
  `.work/build/vllm-f07ca06331e1-49483929` and 666 GiB after building.
  The source series applied cleanly. The 41-second image build had
  at least 116.6 GiB available. The image ID was
  `sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a`.
- The 71 host tests and 53 CPU cases passed. Use the earlier CPU
  command with `/src/tests/v1/core/test_ced_prefix_restore.py` instead
  of the experiment test. GPU import, TileLang and sparknet checks
  passed. The installed package ran 402 tests successfully with 107
  warnings and one skip for adaptive verification requiring two devices
  on the same host. This also ran the original prefix-window test
  that failed during collection in the initial isolated CPU attempt.

```sh
# Separate, clean checkout of the published revision on the head.
python3 -B -I tests/test_candidate_82_isolation.py
python3 -B -m unittest discover -s tests -p test_recipe.py
python3 -B -m unittest discover -s tests -p test_first_start.py
# Builder at the same revision. The serving service remained stopped
# during the image build and installed-wheel tests.
D=$HOME/spark-lab/agents/quality-82-r18/records/ced-21
R=$HOME/spark-lab/agents/quality-82-r18/spark-ds41f
cd "$R"
git diff --check 5f6cc77d4db..HEAD
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
ic="$C/image-dgx4.json"
bin/spark --cluster-config "$ic" build prepare
bin/spark --cluster-config "$ic" build check
bin/spark --cluster-config "$ic" build image
bin/spark --cluster-config "$ic" build image --apply
releaseimage=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
tag=spark-ds41f:candidate-82-r21
test "$(docker image inspect "$tag" --format '{{.Id}}')" = "$releaseimage"
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro --entrypoint sh "$releaseimage" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
mkdir -p tests/kernels/attention tests/models
touch tests/kernels/__init__.py tests/kernels/attention/__init__.py tests/models/__init__.py
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
cp /src/tests/kernels/deepseek_v41_contracts.py tests/kernels/
cp /src/tests/kernels/attention/test_deepseek_v41_tilelang.py tests/kernels/attention/
cp /src/tests/models/test_deepseek_v4_1_loop.py tests/models/
cp /src/tests/kernels/attention/test_deepseek_v41_ced_replay.py /src/tests/v1/attention/test_deepseek_v41_ced_metadata.py /src/tests/v1/core/test_ced_prefix_window.py /src/tests/v1/core/test_ced_prefix_restore.py .
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
cp /src/tests/v1/worker/test_blast_radius.py /src/tests/v1/worker/test_prompt_score_positions.py .
python3 -m pytest -q -rs --disable-warnings --tb=short tests/models/test_deepseek_v4_1_loop.py::test_ced_per_request_loop_window_preserves_stock_128_window test_*.py
' > "$D/gpu-tests" 2>&1 || { tail -14 "$D/gpu-tests"|cut -c1-179;exit 1; }
tail -6 "$D/gpu-tests" |cut -c1-172
profile="$C/tp4-dev.json"
rev=7df11eb437fe49d17213a022a106fdf42ee8d2ec
bin/spark --cluster-config "$profile" cluster sync --revision "$rev"
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
```

### Token checks for r21

All nodes logged 128 standard, 128 looping, 128 reserved and 128 as
the CUDA graph limit. The official build profile had only its usual
mounts. All 408 output tokens, chosen scores and top-five dictionaries
on nextA exactly matched shortA. Eighteen of the 34 repeated or
branched requests gained **one additional 256-token block** relative to
the 128-token control. None lost a block. The independent request at
31,798 tokens reused 31,744. Same-length variants still checked actual
block hashes. This comparison uses each response's reported count rather
than the script's fixed threshold.

The separate `branches.py` test (revision `2ae3a5956e0`) covered
incompatible lengths at the same aligned boundary. It observed 8,192
hits for a repeated 8,201-token prompt and 7,936 for changed lengths
8,199, 8,233, 8,193 and 8,220. A second same-length branch still
reported 8,192. Four concurrent stock branches got 8,192 each while
Weightless and looping saw zero stock hits. These are simultaneous
client calls. No claim about the exact combination of rows in a GPU
step follows from that timing. After a 320-token generation retired
window pages, the repeat correctly fell back to 7,936. All exact
score and output comparisons passed.

```sh
# On the head in P. R is the private ced-perf directory again.
G=47fe83d12e9e7151deb007b8ed8bda956d66292f
Y="$R/score-src"
E14=experiments/2026-12-12-c82-r14
E0=experiments/2026-12-12-c82-quality
E=experiments/2026-12-12-c82-fidelity
mkdir -p "$Y"
git archive "$G" "$E14/study.py" "$E0/canary.py" "$E/fidelity.py" "$E/replay.py" "$E/ripal_sums.py" |tar -C "$Y" -xf -
git show 2ae3a5956e0:experiments/2026-12-13-c82-ced-reuse/branches.py > "$R/branches.py"
python3 -B -u -I "$R/verify.py" "$R/nextA-exact" "$R/shortA-exact"
python3 -B -u -I "$R/branches.py" "$R" mix21
B="$P/results/private/c82-r14"
T="$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json"
out="$R/nextA-ripal"
mkdir -m 700 "$out"
timeout 1100 python3 -I -B -u - "$Y" "$B" "$out" <<'PY'
import sys
from pathlib import Path
src,data,out=map(Path,sys.argv[1:])
sys.path[:0]=[str(src/'experiments'/x) for x in ('2026-12-12-c82-r14','2026-12-12-c82-quality')]
import study,canary
study.canary=canary
study.ced(study.client(),data,out)
PY
python3 -B -I "$Y/$E/ripal_sums.py" "$T" "$B/c82-r20" "$out" "$R/nextA-report.json"
python3 -B -I "$Y/$E/ripal_sums.py" "$T" "$B/base" "$out" "$R/nextA-vs-short.json" --identical
```

All seven RIPAL requests (76,880 to 104,367 prompt tokens) ended in
tool calls. Only tasks 1 and 9 were exact under either replay length.
The two grader commands returned 1 for answer errors, as did the
archived r20 self-check. Exit 2 would indicate failure of the identity
check. IDs and scores on r21 matched the archived 128-token reference
on every task. Five sequences and seven score records differed from
r20 at 2,560. Ordered word matches and word-level edit distance measure
different things. A deletion can shift many subsequent words.

| Task | 128 ordered | 2,560 ordered | 128 edits | 2,560 edits |
|---|---:|---:|---:|---:|
| 1 | 256 | 256 | 0 | 0 |
| 4 | 139 | 139 | 2 | 3 |
| 8 | 247 | 247 | 9 | 9 |
| 9 | 256 | 256 | 0 | 0 |
| 12 | 247 | 247 | 9 | 9 |
| 13 | 254 | 253 | 2 | 3 |
| 16 | 64 | 230 | 192 | 26 |

On task 16, 186 of 256 words at 128 and 14 at 2,560 matched only the
other rule (vowel removal). The short replay behavior predates the new
cache. Keep this failure visible when considering the cold cost of the
larger replay. No hosted API served as an answer key.

### Comparison at the shared 128 default

Use the reproduction commands above with `$C/tp4-dev.json` and the
unmodified r21 image on two boots. On nextA run fast1 then dec21
after the score checks. On nextB run dec21b then fast2 before
switching back to r20 at 128 for the decode control. Each timing
label has its own live doctor, revision, digest and memory record.
The only doctor advisory during the ordinary deployments concerned
weight shard fragmentation on two nodes.

| Boot | 2K | 32K | 64K | 128K | Cold | Warm | Hit rate | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fast1 | 5815 | 10399 | 10499 | 10433 | 3106 | 142 | .998 | 15.19 |
| fast2 | 5588 | 10334 | 10493 | 10450 | 3103 | 141 | .998 | 15.28 |

Both runs passed the suite thresholds. The reported 95% half-widths
for cold and warm were 158 and 1 ms on fast1, 77 and 11 ms on fast2,
49 and 2 ms on 1126. Both boots save about 30% on the repeated prefix
relative to 1126. The 128K point averaged 1.9% and 1.8% below 1126.
The second boot included one low 2K sample of 5,119, followed by
5,857 and 5,789. The 32K TTFT result alone does not establish parity
at every size.

For decode, keep the same prefill flags (unused by this suite), profile
and seed. Use the same command for the r20 control at 5f6cc77d4db.
The samples were 256 generated tokens per request. Counts in parentheses
below are rounds. The two concurrency-one columns have six rounds each.

```sh
bin/spark --cluster-config "$profile" doctor --live
bin/spark --cluster-config "$profile" bench --suites quality,decode \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 \
  --compare manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json \
  --output "$R/$label" --concurrency 1,16 --decode-cases prose,code \
  --min-samples 6 --max-samples 8
```

| Label | Prose c1 | Code c1 | Prose c16 | Code c16 | Prose step ms c16 | Code step ms c16 | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1126 | 84.82 | 105.37 | 740.77 (6) | 865.41 (6) | 40.66 | 46.02 | 13.85 |
| 1209 | 85.40 | 106.03 | 776.22 (6) | 890.26 (6) | 38.28 | 44.87 | 12.20 |
| dec21 | 83.97 | 104.54 | 656.74 (8) | 788.54 (8) | 48.42 | 51.25 | 15.01 |
| dec21b | 84.32 | 105.42 | 663.22 (8) | 821.25 (8) | 47.10 | 48.31 | 16.79 |
| dec20 | 84.52 | 105.28 | 697.16 (8) | 804.60 (8) | 44.30 | 49.66 | 16.94 |

All three decode commands exited 1. Both r21 boots failed for c16
throughput, down 11.3% and 10.5% for prose and 8.9% and 5.1% for code.
The r20 control failed for code at c16, down 7.0%, with the prose
estimate down 5.9% and overlapping the reference. Every run passed
5/5 quality checks. All decode requests completed. No run showed
swap growth or thermal slowdown.

At 68 and 75 prompt tokens, neither workload could restore a whole
256-token cache block. R20 and r21 both show large shifts in decode
time across rounds. The difference between the earliest and latest
first token among the clients in each round was 54–66 ms on r20,
16–69 ms on r21 and 2–3 ms on 1209. The 1126 client spread was also
large at 52–61 ms. Test the missing 1209 idle gap directly on r21
before attributing any fraction of the loss to admission timing. See
the separate tp4 profile at `c2923daa2a4`.

### Idle admission and production restoration

The admission experiment at `c2923daa2a4` restored the 1209 quiet gap
of 0.4 ms on r21. Its repeat `e147362dc33` inherited it directly from
the release configuration. See the [admission record](https://github.com/christopherowen/spark-ds41f/blob/feat/c82-burst/experiments/2026-12-13-c82-burst/README.md)
for full commands, controls and uncertainty. All profile and image
experiments remain separate from the candidate.

| Label | Cold ms | Warm ms | Prose c1 | Code c1 | Prose c16 | Code c16 | 2K prefill | 128K prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| group1 | 3083 | 138 | 83.93 | 104.51 | 774.84 | 879.17 | 5789 | 10434 |
| group2 | 3097 | 147 | 83.72 | 104.85 | 751.66 | 871.96 | 5747 | 10422 |

The candidate keeps both the matching local prefix reuse and the
inherited quiet gap. Throughput means at 16 clients recovered on both
boots. Single-request prose was still 1.0–1.3% below 1126. Both 128K
points were low by 1.9–2.0%. The second boot failed 2K prefill at
−3.0%. A separate 12-repeat run on that boot confirmed a shortfall of
3.4% (5,726 vs 5,928 tokens per second). Release qualification remains
open. Neither improvement fixes the RIPAL task 16 difference.

### Restoration

The four-node window closed on 2026-12-13 at 02:04:19 UTC. The head
and three peers returned to production commit
`55e1e3c915fc5e3fe674e75171d0998b6421224d` and 1209 image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The TP4 ring was ready in 79.6 seconds with all four memory guards
running. The controller removed the hold. A separate check found
clean checkouts, the same running digest on each node, HTTP 200 on
health and both stock and Weightless at context 1,048,576 on the models
endpoint. Live doctor passed with the existing weight shard fragmentation
advisory. No production settings or reference data changed.

```sh
cd "$P"
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark site shape
bin/spark --cluster-config "$C/tp4-dev.json" cluster stop
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config "$C/tp4-dev.json" cluster stop --parallel --apply
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
python3 scripts/lab.py window status
curl -fsS --max-time 8 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
curl -fsS --max-time 8 http://127.0.0.1:8000/v1/models
bin/spark --cluster-config config/cluster.json doctor --live
```
