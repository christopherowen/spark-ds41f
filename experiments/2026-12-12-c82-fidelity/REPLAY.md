# Candidate 82 prompt replay and prefix reuse

Base `8a65375f772ef1cdde84c0be368532f0d1613896`, 1017, TP4 ring,
64 KiB pages, the pinned Sonar client with serial requests except in
the mixed-alias check. The
[fixed histories](README.md) include a long code sample. The
[register](NUMERICS.md) is a separate synthetic test with known answers.
All token packets, responses and logs stay in private storage.

On the standard TP4 ring, rebuilding enough decoder history fixed a
systematic prefill difference. A separate synchronization fix removed
the intermittent index-selection drift seen on identical cold prompts.
The two r20 boots agree on the measured scores. Answer checks
continue to fail on some inputs. The results below distinguish the two
questions and keep the original pass criteria.

## Why this matters

A caller can supply a token as the last token of a prompt or generate it
as the first token of a continuation. Given identical input IDs, compare
the scores for the next token. Repeat the same history with a fresh cache
salt and with a reused salt. Check the returned cache count on every
request. A repeated salt alone does not establish a hit.

The 1017 text configuration starts the decoder at layer 20 of 40. An
attention layer can look back 127 positions. A conservative bound for
the last output across those layers is `1 + 20 * 127 = 2541` tokens.
Rounding up to a multiple of 128 gives 2,560. This bounds local
attention history for this stack. Model equivalence
requires an independent reference.
The standard candidate profiles specify it through the existing
`VLLM_DS41_CED_REPLAY_WINDOW`. A site override still takes precedence.
The release checks include the effective value in the run metadata.

The shared startup policy supplies prompt lengths to the worker, the
draft and decoder cache managers, mixed batch staging and recovery. The
scheduler reserves the longest configured replay before rounding a prefix
hit down to whole blocks. Encoder prefix caching, the attention reach
(127 plus one extra retained draft token), and the graph query limit
(128) are separate. A 2,560-token replay can increase prefill work and
reduce cached tokens on repeated prompts. No request probes, trace hooks
or test-only environment settings are installed in normal service.

## Evidence

A first 14-position screen at r17 had one runner-up score change at
position 1,025 on the code sample. It did not repeat in 32 additional
comparisons with changed request order, suffixes and salts. No greedy
choice changed. A separate replay comparison generated four tokens for
each input and made one fresh and one repeat request at every position
on the generated history. The first 34 sizes range from 4 to 2,048.
The additional 14 sizes include the theoretical bound, 2,560, 8,192
and 16,390. The quantities below count differing winner IDs or top
two log probabilities, with no tolerance.

| Image and replay | Positions | Incremental vs fresh | Cache hits | Reused vs fresh | Winner changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| r17, 128 | 136 | 75 | 31 | 0 | 0 |
| r17, 2,560, same sizes | 136 | 0 | 31 | 31 | 0 |
| r17, 2,560, extended sizes | 56 | 1 | 56 | 56 | 0 |
| r19, 2,560, original sizes | 136 | 0 | 0 | 0 | 0 |
| r19, 2,560, extended sizes | 56 | 6 | 30 | 6 | 0 |

At 128, the differences started at visible history length 129.
Increasing the configured length alone left the scheduler's prefix cap
at 128. For example, on a 262,143-token prompt a hit returned 261,888
tokens and left only 255 for replay. The one additional fresh difference
was on the first token at length 2,559. The prefix regression test
failed three of four cases against r17. All four passed with the cache
fix at `391902482d2`. r18 at `47b78fcd687` built and passed smoke
tests. Before serving, r19 superseded it to use one immutable snapshot
of both existing replay settings. The r18 image was never distributed.

All 136 original comparisons now match exactly. These prompts are shorter
than the replay budget, so this alone does not demonstrate a cache fix.
In the extension, 27 of 30 real cache hits matched fresh scoring. In
the union of all three pairwise comparisons nine histories still differed.
Six of the nine had no cache hit. The largest change in the winning
token's log probability was 0.0001201 nats or less. The runner-up
changed by up to 2.02244 nats between incremental and fresh scoring.
The strict test exited 1. No tolerance was introduced.

All 14 fixed histories on r19 passed the exact repeat, suffix and
greedy controls. At position 1,025 the r19 result matched the r17
repeat. It differed from the anomalous first score. The other 13 initial scores
agreed between r17 and r19. The r19 service logged 2,560 for standard
replay, looping replay and prefix reserve and 128 for the graph query
limit. All three endpoints advertised 1,048,576 positions. Each rank
kept a 16.5 GiB KV cache. Available memory after boot was 17,292,736,
19,102,272, 19,217,856 and 18,825,280 KiB on ranks zero to three.
The live doctor reported a fragmentation advisory on ranks one and two.
These are functional checks, with no timing or capacity claim for
other shapes.

### Same history through full context

The identical 48 register probes each ran three ways, for 144 calls per
boot. Every continuation supplied the expected colon. No winning letter
changed between repeated prompts, between continuation and prefill or
between images.

| Result | r17, 128 | r19, 2,560 |
| --- | ---: | ---: |
| Changed scores on repeat | 0/48 | 0/48 |
| Changed scores on continuation | 48/48 | 0/48 |
| Largest absolute continuation change, nats | 0.732485 | 0 |
| Correct first and repeat | 45/48 | 45/48 |
| Correct at the 1,048,576-token limit | 3/3 | 3/3 |

143 of the 144 r19 requests had actual hits. Every request left at least
2,560 tokens to prefill. The middle record at offset 131,076 was still
wrong for visible lengths 262,143, 262,144 and 262,145. For the first
length a separate probe kept the key, verified the original miss,
then asked for the two neighbors on either side. All four were right.
Changing only the stored answer to each of the other three letters
made all three right. This is inconsistent with an absolute inability to
read that position. The original error remains in the score.

### Answer checks

The original 133-token loan request previously ended in repetition.
On r19 it first diverged at generated token 96 and ended normally at
13,711 tokens with all three answers correct. This is one run.
Exact RIPAL transformations remained 2/7 on the same seven inputs.
Task 16 improved from 64 to 230 correctly positioned words and from
192 to 26 edits. Positions matching only the vowel-removal rule from
task 13 fell from 186 to 14. Tasks 4 and 13 each needed one more edit. The current counts for tasks
1, 4, 8, 9, 12, 13 and 16 are 0, 3, 9, 0, 9, 3 and 26 edits.
The answer check still exits 1. No tasks were removed or rewritten.

### Repeatability on r19

At 4,096 and 8,192 tokens, we compared each alias to itself alone,
concurrently, on a warmed concurrent repeat and, for the two ordinary
aliases, after the loop request. Each warm phase had real hits. All
generated IDs matched. All four scores changed on the 4,096-token
looping request in each concurrent round and on the 8,192-token stock
request after the loop call. The other comparisons matched. Concurrent
clients do not prove which internal steps shared a batch.

A 30-call all-position check on the same code sample found a single
changed prefix. In trial 28 (zero based), score rows 2,287 through 2,559
all changed on an identical 2,560-token prompt. None changed winner.
In ten fresh or repeated runs per length (alternating four output tokens
and one), the first score had four distinct values at 2,560 and two at
2,816. Other lengths (2,559, 2,540, 4,096, 1,025, 3,104) each gave
one first score. No 2,560-token call reused a prefix.

```sh
# Client at fabf55b5b32, same serving image and profile
python3 -u -I "$W/$E/mixed_replay.py" "$D/inputs.json" "$profile" "$D/mixed-r19.json"
# Original, unmodified requests
timeout 1450 python3 -u -I "$E14/study.py" ced "$B" c82-r19
timeout 1450 python3 -u -I "$E14/study.py" loan "$B" c82-r19
python3 -I "$E/replay.py" "$T" "$B/base" "$B/c82-r19"
```

## First change on identical uncached inputs

The r19 image was unchanged for the trace. An external TP4-only profile
adds two read-only files, a Python startup hook and a layer probe. On
the first attempt the isolation test assumed the two extra mounts
would be last. The site appends a steering mount. Comparing the complete
set of ordinary mounts independently of those two extras fixed the
test. The normal profiles contain neither file.

With `a5e15084c00` the probe sampled 160 row checksums per rank per
request. The same 2,560-token cold request produced one distinct
outlier in 64 trials and four in the next 128. Each started with
one changed row from layer 20 attention. With `40f07e22d98`, 178
checks per rank included the indexer and attention inputs. Three of
128 trials differed. At trials 59, 69 and 85 the first observed
changes were selected positions for rows 2,143, 1,365 and 2,121 on
a single rank. The other ranks first saw that same row at the gather.
The query, scale, weight and live score checksums matched. These are
screening observations. Checksums can collide and the instrumentation
changes scheduling.

The source layer groups eight token positions per candidate block.
In `indexer_topk_gather32_v41`, compaction writes the number of
selected blocks into the final slot of the shared prefix scan.
Each warp reads that slot to decide which output IDs to write.
The kernel then reuses the same scan for the count of valid positions.
On a short prefill the final warp has no selected entries and can
overwrite the last slot with zero before other warps read it.
The generated CUDA for r19 has a barrier after that store only.
`0b126feaefb` adds a block barrier before the reuse, inside the
grouped branch. Dense selection, rejection sampling and scoring
arithmetic are unchanged. The barrier is always present where needed.

The first gather-only test passed on r19 across 1,048,576 rows.
A three-stage replay on the same image produced one wrong row
in 2,097,152, with correct superblock IDs followed by incorrect
candidate IDs, position count and final top-512 selection. Mounting
only the corrected indexer read-only on the same image produced
zero discrepancies in 6,291,456 rows. A permanent check at
`15550486806` covers the three selectors against a stable torch
sort and checks the barrier in the generated CUDA. Against the r19
image, the CUDA check failed as expected and the shorter numerical
check passed. This makes the regression independent of reproducing
the rare scheduling order in a particular run.

### Uninstrumented r20

The first standard boot used the same TP4 ring with a 16.5 GiB KV
cache per rank. All ranks reported the same image and revision. The
three aliases advertised 1,048,576 positions. The standard and loop
replay lengths and the prefix reserve were 2,560. The maximum query
length for graph dispatch was 128. No trace mounts or callbacks were
present. After startup, available memory in rank order was 17,628,032,
18,979,840, 19,209,280 and 18,921,920 KiB. Doctor again advised
defragmenting the weights on the two middle ranks. The first boot
created preparation index `8793023669a04edd`. The two large groups
reported 318 and 172 misses in that index. TileLang can still load
individual compiled kernels from its lower-level cache.

All 192 cold requests produced exactly the same four rows as the most
frequent r19 sequence. Comparing raw rows to r20 trial one confirmed
the eight anomalies in 320 r19 trace requests and zero in r20.
All these calls reported zero reused tokens.

The path sweep compared 192 positions. Incremental vs fresh,
incremental vs reused, and reused vs fresh each had zero discrepancies.
All 30 hits retained at least 2,560 tokens for replay. The nine r19
discrepancies were absent. At both mixed-alias lengths, all 11 calls
matched their respective single-alias control, including five actual
prefix hits. These are simultaneous client requests. Scheduling on
the same internal step is covered by the separate mixed batch tests.

All 14 fixed histories matched their r19 records exactly and passed
repeat, longer-suffix, altered-suffix and greedy checks. In the
30-request all-position comparison, comparing each later prompt
with the first through their common length covered 74,151 score
rows. Changed rows went from 273 on r19 to zero on r20. Both had zero
winner changes. At each of seven lengths the ten-call alternating
check had one first-score group and one four-token score group.

In the long-context test all 48 repeat and continuation comparisons
again matched exactly, with 143 actual cache hits out of 144 requests.
All 144 score vectors also matched r19. The three misses for the same
middle record near 262,144 persisted. All three positions at the maximum
context were correct. The loan request again ended normally with all
three amounts correct. The seven RIPAL checks remained at two exact.
All eight responses matched r19 in every returned token ID and log
probability. The context and answer commands both exited 1.

All five archived M1–M5 probes were stable in three repeats to the
five decimals checked by their scorer. Their approximate top-ten KL
values were 0.01709, 0.02722, 0.01467, 0.02664 and 0.06228. The mean
went from 0.03535 on standard r17 to 0.02958 here. M1 and M2 still
differed in mode. Only M5 fell outside the archived tracked-pair
interval. The historical ensemble uses a limited set of returned
tokens and a missing-token floor. These comparisons cannot establish
full-vocabulary parity.

All 60 plain arithmetic questions were correct. 59 of the same 60
with a numeric prefix were correct. The separate 60-way test of the
same multiplication with different reference numbers was also 59/60
and exited 1. Both missed Reference 39 with operands 37 and 41.

Both uninstrumented boots passed all six wide Sonar scenarios with
192 requested tokens per short request. Neither token IDs nor logprobs
changed. The full summaries and the short and long reference hashes
matched across boots. The second boot reported the same preparation
index, with 318 and 172 fast loads and zero misses in the two large
groups. Memory available just after startup was 16,944,256, 19,437,888,
19,148,672 and 18,716,864 KiB in rank order.

Across boots, the offline comparison of the original score records
found zero changes in 384 four-token cold trials and 384 positions
replayed on three paths. Histories stayed identical. There were 30
real hits on each boot. All 22 mixed requests on the repeat boot again
matched the corresponding solo controls.

[Hosted Flash checks](FLASH.md) independently reproduced the arithmetic
miss with temperature zero and scored fresh temperature-one samples.
The repeated failure is evidence for a model behavior shared with the
hosted endpoint. It does not justify rewriting a user's prompt or
special-casing a number. The three retrieval errors, five transformation
errors, and archived probability differences remain visible. Exact
agreement with the author's 1017 Transformer on the private histories
remains unverified. The [replacement GPQA controls](../2026-12-12-c82-r16/README.md)
cannot reproduce the missing original TP3 sample.

## Builds and checks

The builder used a fresh detached checkout of the published branch for
r18, then the pinned r19 commit `f665d5af6fd21a866ac96400f7ebb89a1e4e1f61`.
A fetch in a sibling worktree originally left the builder with no
`FETCH_HEAD`. Switching by the full fetched commit fixed that before
preparation. The package digest was checked with
`spark_ds41f.build.tree_digest(Path("packages/spark_ds41"))`. Unchanged
external patches were applied in the new build contexts. The first
control used `build prepare --only vllm` before the complete preparation.
Free space was 677 GiB at the start and 670 GiB after preparation.
No promoted recipe, frozen candidate, baseline or upstream patch changed.

```sh
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-12-c82-fidelity
E14=experiments/2026-12-12-c82-r14
P=$HOME/projects/spark-ds41f
R=$PWD
bin/spark --cluster-config "$C/image-dgx4.json" build prepare
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
bin/spark --cluster-config "$C/image-dgx4.json" build check
bin/spark --cluster-config "$C/image-dgx4.json" build image
git diff --check 8a65375f772..HEAD
```

All GPU and deployment operations took place inside the owner's reserved
four-node window. Before each job the head checked the window identity,
renewed the heartbeat and checked all holds and requests. Before each
change the controller checked the live shape, idle metrics when running
and the unapplied plan. All nodes moved together. The r19 image was built
on the idle builder after stopping r17. The subsequent host-only update
at `860bb06d2d9` uses identical runtime and image inputs.

```sh
# Head, with the original production checkout
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-1017-context
# Each coordinated boot followed a sync of the stated revision.
bin/spark site shape
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
# For r17 the two profiles were $C/tp4.json and $E14/tp4-ced2560.json.
# For r19 the standard profile was used.
bin/spark --cluster-config "$profile" cluster start --replace
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
# After the r17 extended arm, on the head
bin/spark --cluster-config "$E14/tp4-ced2560.json" cluster stop
bin/spark --cluster-config "$E14/tp4-ced2560.json" cluster stop --apply --parallel
# Builder, once per prepared revision. Of r18 and r19, only r19 was synchronized.
bin/spark --cluster-config "$C/image-dgx4.json" build image --apply
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
```

The r18 build used `sha256:9d49f48c40a5675ab9cdb117a9063e61b9b55fd99a0527a6a7c976d06a64335e`.
The r19 image was `sha256:823899f080552bf84d2d56198999a72b38ee74901fe8060e30684ef0738a6393`.
The r19 package digest is
`dca215660c58eb896261b674353d98044f5c64f556ae345287eb33f34486419d`.
Both builds passed import and GPU smoke checks.

The CPU container first exercised the new cache test on stock r17, then
with the published package from `391902482d2` in the test directory.
The next run used the r18 image with the policy from `5a477bf9b8e`,
including its metadata tests. 65 passed and 30 needed CUDA.
The installed r19 image ran the CUDA cases and the existing sampler,
containment, recovery and loop tests. 376 passed, one two-device case
skipped, 107 warnings. The adapter now checks the actual import
directory and requires the image's Python path. The earlier isolated
interpreter ignored this path. Both r17 and r19 passed the corrected
schema test at both limits. Each complete host run used the example
default nodes file in a detached test checkout, restoring and comparing
the three local maps immediately afterwards.

```sh
# On the builder with the installed wheel and read-only tests
imageid=sha256:823899f080552bf84d2d56198999a72b38ee74901fe8060e30684ef0738a6393
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro --entrypoint sh "$imageid" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
mkdir -p tests/kernels/attention tests/models
touch tests/kernels/__init__.py tests/kernels/attention/__init__.py tests/models/__init__.py
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
cp /src/tests/kernels/deepseek_v41_contracts.py tests/kernels/
cp /src/tests/kernels/attention/test_deepseek_v41_tilelang.py tests/kernels/attention/
cp /src/tests/models/test_deepseek_v4_1_loop.py tests/models/
cp /src/tests/kernels/attention/test_deepseek_v41_ced_replay.py /src/tests/v1/attention/test_deepseek_v41_ced_metadata.py /src/tests/v1/core/test_ced_prefix_window.py .
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
cp /src/tests/v1/worker/test_blast_radius.py /src/tests/v1/worker/test_prompt_score_positions.py .
python3 -m pytest -q -rs --disable-warnings --tb=short tests/models/test_deepseek_v4_1_loop.py::test_ced_per_request_loop_window_preserves_stock_128_window test_*.py
'
```

## Running the probes

Keep a separate private output directory per boot, prepare the input
packet as in [the fidelity guide](README.md), then run these from the
matching checkout with a healthy, reserved service. All live calls use
Sonar. Capture stderr, exit status and the new artifacts even on failure.

```sh
umask 077
D=$HOME/spark-lab/agents/quality-82-live/records
B=$P/results/private/c82-r14
T=$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json
profile=$C/tp4.json
python3 -u -I "$E/fidelity.py" served "$D/inputs.json" "$profile" "$D/r19-served.json"
python3 -u -I "$E/path_sweep.py" "$D/inputs.json" "$profile" "$D/path3"
python3 -u -I "$E/context_checks.py" served "$profile" "$D/r19-context.json"
python3 -u -I "$E/retrieval.py" "$profile" 262143-middle "$D/r19-middle.json"
```

The path sweep saves one private JSON file per length and counts all
three pairwise differences. Exit 1 flags any score or choice difference.
Missing counters, no hits or incomplete token histories invalidate the
sweep. The register checks fail on an incorrect answer or unstable
repeat or continuation. The retrieval control asks for the adjacent
two records on either side, then substitutes each other valid letter
at the original location without changing the query. It preserves the
original as the first case. These additional cases never replace a
failed answer in the main sweep.

The r17 control used the same first and third commands with output names
`served.json` and `context.json`. The client at `fb5ed153ca7` ran
`python3 -u -I "$W/$E/drift.py" "$D/inputs.json" "$profile" "$D/drift1"`.
At `d45157cf731` the path sweep ran from that separate client checkout
with outputs `path1` (standard) and `path2` (2,560). For `path2x` that
same script's `SIZES` was set to the last 14 lengths in the current
script. A separate salted request on the 2,560 arm used the original
262143-middle history, followed by its repeat and continuation. The
three margins were −0.8701, −0.6259 and −0.6259. All three missed.

## Selection regression and two-boot check

Run the following on an idle reserved GPU with the r19 wheel and a
read-only checkout of the candidate. Keep the two tests together.
For the original gather-only control the test file was from
`0b126feaefb`. The two permanent checks are at `15550486806`.

```sh
imageid=sha256:823899f080552bf84d2d56198999a72b38ee74901fe8060e30684ef0738a6393
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro --entrypoint sh "$imageid" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
cp /src/tests/kernels/attention/test_deepseek_v41_candidate_blocks.py .
python3 -c "import spark_ds41.tilelang.indexer as mod;import hashlib,pathlib;print(mod.__file__, hashlib.sha256(pathlib.Path(mod.__file__).read_bytes()).hexdigest())"
python3 -m pytest -q -rs --disable-warnings --tb=short test_deepseek_v41_candidate_blocks.py
'
```

For the longer three-stage run the same container used `docker run -i`
with `python3 -u -` in place of copying and running the test file.
The invocation below preserves the input construction, exact checking
order and seed. The second arm added
`-v "$R/packages/spark_ds41/spark_ds41/tilelang/indexer.py":/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/indexer.py:ro`,
used `range(24576)` and printed intermediate counts at 16384 and
24576 as well. Removing the print of the generated source does not
change the kernel calls.

```python
import torch
from spark_ds41.tilelang.indexer import IndexerTopK, indexer_topk_gather32_v41
width,rows=1048576,256
i32=dict(device="cuda",dtype=torch.int32)
bf=dict(device="cuda",dtype=torch.bfloat16)
a=IndexerTopK(width//32,2048,1,extent_div=32)
b=indexer_topk_gather32_v41(width,2048,8)
c=IndexerTopK(width,512,1,gather_scores=True)
L=torch.arange(1921,1921+rows,**i32)
A=torch.tensor([2560],**i32)
S=torch.empty(rows,width,**bf)
torch.manual_seed(1122)
S[:,:2560]=torch.randint(0,512,(rows,2560),**i32)
M=torch.empty(rows,width//32,**bf)
M[:,:80]=S[:,:2560].view(rows,80,32).amax(2)
ix=torch.arange(2048,**i32)[None,:]
su,ca=[torch.empty(rows,2048,**i32) for i in range(2)]
sv,cv=[torch.empty(rows,2048,**bf) for i in range(2)]
cnt=torch.empty_like(L)
out=torch.empty(rows,512,**i32)
v=torch.empty(rows,512,**bf)
scratch=[torch.empty(shape,dtype=d,device="cuda") for shape,d in a.scratch_specs(rows)]
def run():
 a.run(M,L,A,su,sv,scratch=scratch)
 b(S,su,L,A,ca,cv,cnt)
 c.run(S,cnt,None,out,v,gather=ca)
run()
expected_su=torch.where(ix*32<L[:,None],ix,-1)
expected_ca=torch.where(ix*8<L[:,None],ix,-1)
expected_out=(-torch.where(torch.arange(2560,**i32)<L[:,None],S[:,:2560],-1.)).argsort(dim=1,stable=True)[:,:512].sort(dim=1).values.int()
bad=torch.zeros((4,rows),**i32)
for k in range(8192):
 run()
 bad[0].add_((su!=expected_su).any(dim=1))
 bad[1].add_((ca!=expected_ca).any(dim=1))
 bad[2].add_(cnt!=L)
 bad[3].add_((out!=expected_out).any(dim=1))
 if k in [0,255,2047,8191]:
  print(k+1,bad.sum(dim=1).tolist(),flush=True)
```

The r20 build, sync and two ordinary boots use
`a73826ba79127de6e321ca0d8e61ed58654f402d` and the same commands as r19.
The candidate package digest is
`6d1b99bea2ff2804a49285859de9f8e120faf9fd4f27656409bfbebb20d54cdc`.
The image is
`sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd`.
The builder had 668 GiB free before preparation and 666 GiB after.
The import and GPU smoke tests passed. The lowest available memory
reported by the build was 116.7 GiB. The r19 GPU test command above
was repeated with the r20 image and the following additional copy
before pytest.

```sh
cp /src/tests/kernels/attention/test_deepseek_v41_candidate_blocks.py .
```

378 tests passed, including both new regressions. One adaptive
verification test needs two CUDA devices in the same process and
skipped. There were 107 warnings. The host checks passed all 1,048
tests at the image revision and all 1,049 at `a0779296c8e`, which
adds an offline comparison and makes raw equality the cold client's
exit condition. The launch, model and image inputs are identical.

```sh
# Detached host checkout with local site maps, original map restored after tests
trap 'cp "$P/config/nodes.json" config/nodes.json' EXIT
cp config/nodes.example.json config/nodes.json
python3 -m unittest discover -s tests -p "test_*.py"
cp "$P/config/nodes.json" config/nodes.json
trap - EXIT
for file in nodes.json site.json nodes-ring4.local.json; do
    cmp "$P/config/$file" "config/$file"
done
```

### Additional replay commands

For the isolated r19 checks, first sync the stated diagnostic revision
of the deployment and use the start commands above with
`profile=$E/tp4-prefill-trace.json`. Collect the per-rank
`PREFILL_TRACE` records for each time range. No raw activations are
written. The first boot used layer1 and layer2, the second layer3.
Stop that profile before building r20. Start the regular profile for
both r20 boots. The live checks always use a separate output directory.
A client exit 1 denotes a failed comparison and its evidence stays on
disk. Check all statuses individually.

```sh
profile=$E/tp4-prefill-trace.json
python3 -u -I "$E/repeat_prefill.py" "$D/inputs.json" "$profile" "$D/layer1" --count 64
python3 -u -I "$E/repeat_prefill.py" "$D/inputs.json" "$profile" "$D/layer2" --count 128
# After the second diagnostic boot
python3 -u -I "$E/repeat_prefill.py" "$D/inputs.json" "$profile" "$D/layer3" --count 128
bin/spark site shape
bin/spark --cluster-config "$profile" cluster stop
bin/spark --cluster-config "$profile" cluster stop --apply --parallel
# After the standard r20 sync and first boot
profile=$C/tp4.json
python3 -u -I "$E/repeat_prefill.py" "$D/inputs.json" "$profile" "$D/cold-r20" --count 192
python3 -u -I "$E/path_sweep.py" "$D/inputs.json" "$profile" "$D/path4"
python3 -u -I "$E/mixed_replay.py" "$D/inputs.json" "$profile" "$D/mixed-r20.json"
python3 -u -I "$E/fidelity.py" served "$D/inputs.json" "$profile" "$D/r20-served.json"
python3 -u -I "$E/context_checks.py" served "$profile" "$D/r20-context.json"
timeout 1450 python3 -u -I "$E14/study.py" ced "$B" c82-r20
timeout 1450 python3 -u -I "$E14/study.py" loan "$B" c82-r20
python3 -I "$E/replay.py" "$T" "$B/base" "$B/c82-r20"
# After restarting the same r20 image and revision
python3 -u -I "$E/repeat_prefill.py" "$D/inputs.json" "$profile" "$D/cold-r20b" --count 192
python3 -u -I "$E/path_sweep.py" "$D/inputs.json" "$profile" "$D/path5"
python3 -u -I "$E/mixed_replay.py" "$D/inputs.json" "$profile" "$D/mixed-r20b.json"
# Offline with client 6074b86138e using the comparison from a0779296c8e
python3 -I "$W/$E/compare_replay.py" "$D/inputs.json" "$D/path4" "$D/cold-r20" "$D/path5" "$D/cold-r20b"
```

For the additional all-position and alternating-length checks on
each image, replace `r19` by `r20` for the first ordinary r20 boot.

```sh
label=trace-r19
python3 -u -I - "$E" "$D" "$profile" "$label" <<'PY' > "$D/$label.log" 2> "$D/$label.err"
from pathlib import Path
import sys,json
from collections import Counter
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import drift, fidelity as f
folder=Path(sys.argv[2])
profile=Path(sys.argv[3])
out=folder/sys.argv[4]
out.mkdir(mode=0o700)
code=f.validate(f.read(folder/"inputs.json"))["code-20480-0@16393"]
f.save(out/"run.json",f.configuration(profile))
post=f.live_post(profile)
sizes=[2560]*8+[2541,2559,2561,2562,2816,4096]*3+[2560]*4
signatures=Counter()
base=None
for i,n in enumerate(sizes):
  ids=code[:n]
  body=dict(model=f.MODEL,prompt=ids,add_special_tokens=False,return_token_ids=True,
            temperature=0,seed=0,max_tokens=1,prompt_logprobs=2)
  r=post(body)
  c=r["choices"][0]
  assert c["prompt_token_ids"]==ids and r["usage"]["prompt_tokens"]==n
  rows=[f.completion_score(str(i),ids,r,position=k) for k in range(1,n)]
  f.save(out/(str(i)+".json"),dict(digest=f.digest(ids),rows=rows))
  if base is None:base=rows
  group=f.digest(rows)[:10]; signatures[n,group]+=1
  changed=[k for k,(a,b) in enumerate(zip(base,rows),1) if a!=b]
  print(i,n,group,drift.compare_rows(base,rows),changed[:6],flush=True)
print("groups",len(signatures))
PY
label=repeat-r19
python3 -u -I - "$E" "$D" "$profile" "$label" <<'PY' > "$D/$label.log" 2> "$D/$label.err"
from pathlib import Path
import sys,json
from collections import Counter
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import path_sweep as s, fidelity as f
folder=Path(sys.argv[2])
profile=Path(sys.argv[3])
out=folder/sys.argv[4]
out.mkdir(mode=0o700)
code=f.validate(f.read(folder/"inputs.json"))["code-20480-0@16393"]
f.save(out/"run.json",f.configuration(profile))
post=f.live_post(profile)
for n in (2559,2560,2540,4096,1025,2816,3104):
  records=[]
  for i in range(10):
    salt=f"{out.name}-{n}-{i//2}"
    count=1 if i%2 else 4
    records.append(s.generate(post,code[:n],count,salt))
  f.save(out/(str(n)+".json"),records)
  print(n,"first groups",Counter(f.digest(z["rows"][0])[:10] for z in records),"cached",sum(z["cached"]>0 for z in records),"four-token groups",len({f.digest(z["rows"]) for z in records[::2]}),flush=True)
PY
```

### Additional answer and scheduling controls

The archived [probability and arithmetic cases](../2026-12-12-c82-r16/README.md)
use the same inputs and scorer as the earlier runs. The wide Sonar test
compares simultaneous, staggered, mixed, repeated and cache-salted calls
to single-request controls. Check the final JSON for `identical`,
`logprobs` and all six scenarios. A zero client status alone is
insufficient. Compare the long and short reference digests across boots.
The independent path sweep is what establishes actual cache hits.

```sh
A=$P/results/private/c82-r16
E16=experiments/2026-12-12-c82-r16
timeout 1450 python3 -u -I "$E16/quality.py" parity "$A" c82-r20
timeout 1450 python3 -u -I "$E16/quality.py" arithmetic "$A" c82-r20
timeout 1450 python3 -u -I "$E14/study.py" wide "$B" c82-r20
timeout 750 python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
```

## Return to production

The restore target of this window was the original 1209 service on
the same four nodes. These commands are the record for this window.
Check the holder and requests, the actual restoration target, zero
requests in flight, the live group and the plan before applying a change.

```sh
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark site shape
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
python3 scripts/lab.py window status
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models
```

The plan reported four running TP4 ranks and an unchanged shape.
The preflight was clean. At 16:33 UTC all four ranks were running
`55e1e3c915f` and the original 1209 image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The memory guards were active and the available memory was 17,505,856,
19,641,408, 19,228,032 and 19,071,040 KiB in rank order. The live
doctor matched production, with the same weight fragmentation advisory.
Both production aliases advertised 1,048,576 positions. The controller
closed the window and released its hold.
