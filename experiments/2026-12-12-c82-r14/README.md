# Candidate 82 revision 14

Base `4324e53739f4db6ae68ea66e7e3cca68462e7316`. The two package changes
are `929a9998434` (greedy compaction) and `895723f9110` (compile worker).
The build ran from clean `d4a889314e5f652c438828c62d49d6d3e7936e56`.
The promoted configuration, release manifests and model weights are unchanged.

## Before the window

The cold compiler control for #1395 uses the exact four TP2 keys from
the report. Each invocation gets an empty writable cache in a new container.
The process test calls the private process helper directly. A fallback to
threads would hide the failure. No model or distributed engine is required.

- With the r13 image, printing the TIR after a same-process pickle round
  trip gave identical text for all four functions. Direct and thread
  compilation passed. The spawned executor failed in
  `BufferLoadNode::LegalizeDType` with `bits == 8 (32 vs. 8)`.
  This isolates the failure to the spawn path. It does not establish a
  specific defect in the upstream serializer.
- Mounting only the published `prepare.py` from `895723f9110` over the
  installed r13 file made the same process test compile all four kernels.
  Each child reconstructs the grouped FP4 GEMM and checks the SHA-256 of
  its TIR script with metadata against the parent. Other kernels retain
  their original transport. The parent keeps its own PrimFunc for loading
  the resulting cache entry.
- For #1386 the cached path retains its original 256 floats. At larger
  counts all warps read row thresholds from the original buffer. The
  tile and column decisions use the same pointer. Offline SM121a builds
  at N = 96, 1000 and 32320, each with a 64- and 256-float cache,
  emitted the matching template argument and the conditional staging.
- Fresh application of 21 vLLM patches reproduced tree
  `b9e1e647e2e21eafc2bda594c9f2ff7f0ef0c94a`. The Spark package
  tree is `00636ad834f7fbec78a5c6c5853be227752fb199702f655885706bb3d7d3c3ac`. All 16 candidate
  profiles use the same lock and tag. Base doctor and build check passed.
  The two replay-window overlays passed doctor. The other overlays reported
  the expected drift for the threshold, arithmetic selector or wider arguments.
- The first host run at `d57404668d5` failed the repository convention
  requiring a main guard at the end of test modules. At `54e65d33edb`
  all five standalone watcher tests and all 1,001 repository tests passed.
  Only the unit suite used the three-node example map. The original site maps
  were restored and compared byte for byte before any node operation.

```sh
# Isolated build checkout R. D is its private records directory.
R=$PWD
D=$HOME/spark-lab/agents/quality-82-r14/records
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-12-c82-r14
OLD=sha256:2faa8b42cac227d6fab250d8697f4fe9d382a47a55f78b1ddbc9fdfe7cebe180
NEW=sha256:1901b32214dd1f0c7ad0af545a4d64db4edf412b6d649b6e5ea96a255593b26b
bin/spark --cluster-config "$C/image-dgx4.json" build prepare --only vllm
bin/spark --cluster-config "$C/image-dgx4.json" build prepare
bin/spark --cluster-config "$C/image-dgx4.json" build check
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
for arm in tau0 ced512 ced2560 activation router wide; do
    bin/spark --cluster-config "$E/tp4-$arm.json" doctor
done
python3 "$E/spark_arithmetic_probe.py"
python3 tests/test_model_watch.py
# Within this scratch checkout only
P=$HOME/projects/spark-ds41f
trap 'cp "$P/config/nodes.json" config/nodes.json' EXIT
cp config/nodes.example.json config/nodes.json
python3 -m unittest discover -s tests -p "test_*.py"
cp "$P/config/nodes.json" config/nodes.json
trap - EXIT
for map in nodes.json site.json nodes-ring4.local.json; do cmp "$P/config/$map" "config/$map"; done
git diff --check 4324e53739f..HEAD
```

CPU repro on the build node, r13 first, then with the read-only module
override and only process mode. The two optional arithmetic modules also
loaded in CPU containers. The activation overlay compiled the four keys.
Only those two diagnostic profiles mount the import hook.

```sh
for mode in roundtrip process thread direct; do
log="$D/stock-$mode.log"
if docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -e XDG_CACHE_HOME=/tmp/cold -e MODE="$mode" -v "$R/$E":/probe:ro  -w /tmp/probe --entrypoint sh "$OLD" -ec 'cp /probe/moe_compile.py .; echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py; export PYTHONPATH="/tmp/probe:$PYTHONPATH"; timeout 160 python3 moe_compile.py "$MODE" --cpu' >"$log" 2>&1; then echo "$mode passed"; else echo "$mode failed"; fi
tail -7 "$log"
done
for mode in process; do
log="$D/rebuilt-$mode.log"
if docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -e XDG_CACHE_HOME=/tmp/cold -e MODE="$mode" -v "$R/$E":/probe:ro -v "$R/packages/spark_ds41/spark_ds41/tilelang/prepare.py":/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/prepare.py:ro -w /tmp/probe --entrypoint sh "$OLD" -ec 'cp /probe/moe_compile.py .; echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py; export PYTHONPATH="/tmp/probe:$PYTHONPATH"; timeout 160 python3 moe_compile.py "$MODE" --cpu' >"$log" 2>&1; then echo "$mode passed"; else echo "$mode failed"; fi
tail -7 "$log"
done
docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -e XDG_CACHE_HOME=/tmp/cold -v "$R/packages/spark_ds41/spark_ds41/tilelang/vocab.py":/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/vocab.py:ro -w /tmp/probe --entrypoint python3 sha256:2faa8b42cac227d6fab250d8697f4fe9d382a47a55f78b1ddbc9fdfe7cebe180 -c 'import vllm.tilelang_utils as tl
tl._ensure_tilelang_imported()
from spark_ds41.tilelang.vocab import compact_tiles_kernel
compact_tiles_kernel.target={"kind":"cuda","arch":"sm_121a"}
for n in (96, 1000, 32320):
 for rows in (256, 64):
  k=compact_tiles_kernel(n,max_rows=rows)
  src=k.get_kernel_source()
  assert f"vllm_vocab_compact_tiles<64, 256, 32, {rows}>" in src
  assert "M <= MAX_ROWS" in src and "const float tm = T_smem[m]" not in src
  print("ok",n,rows)
' >"$D/vocab-check.log" 2>&1 || { tail -16 "$D/vocab-check.log" |cut -c1-220; exit 1; }
grep "^ok" "$D/vocab-check.log"
```

## Four-node window

TP4 ring, 64 KiB host pages, 1M context, 16.5 GiB KV per rank.
No other active reservation or new request was present. A stale historical
request was reconciled with its completed work and left untouched.
Live and idle checks passed before the coordinated stop. The host watcher
observed the planned outage after three misses. No service was installed.
The operator recovery path was tested with simulated failures only.

```sh
# Head, clean production at 55e1e3c915fc5e3fe674e75171d0998b6421224d
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-quality-r14
bin/spark site shape
bin/spark --cluster-config config/cluster.json cluster stop
bin/spark --cluster-config config/cluster.json cluster stop --apply --parallel
# Build host
bin/spark --cluster-config "$C/image-dgx4.json" build image
bin/spark --cluster-config "$C/image-dgx4.json" build image --apply
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
```

The single r14 build passed the GB10, TileLang and Sparknet import checks.
The r13 native GPU process test reproduced the same error as the CPU
control. The following commands run inside disposable GPU test containers.

```sh
# Head before the group sync, D is the head's private results directory
git show d4a889314e5:"$E/moe_compile.py" > "$D/moe_compile.py"
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/probe -v "$D/moe_compile.py":/tmp/probe/moe_compile.py:ro --entrypoint sh "$OLD" -ec 'echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/probe:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export TILELANG_CACHE_DIR=/tmp/empty
timeout 150 python3 moe_compile.py process' >"$D/cold-gpu-before.log" 2>&1
# Build node
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/$E":/probe:ro --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
cp /probe/moe_compile.py .
for mode in process thread direct;do TILELANG_CACHE_DIR="/tmp/empty-$mode" XDG_CACHE_HOME="/tmp/cold-$mode" python3 moe_compile.py "$mode";done
' >"$D/cold-gpu-after.log" 2>&1
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/$E":/probe:ro --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
cp -r /src/tests .
cp tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py .
cp tests/v1/worker/test_gpu_sampler_extensions.py tests/v1/spec_decode/test_rejection_sampler_dead_rows.py tests/v1/core/test_sink_draft_zero.py tests/v1/core/test_repetition_detection_seams.py tests/v1/spec_decode/test_adaptive_verification.py .
python3 -m pytest -q -rs --disable-warnings --tb=short test_*.py
' >"$D/gpu-regression.log" 2>&1
```

All four native GPU keys passed under process, thread and direct preparation
in the new image. The first combined test collection put the package's
entire tests directory ahead of vLLM's and could not import
`tests.v1.core.utils`. The retry uses the installed vLLM test utilities
and the package's own Triton references.

```sh
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/$E":/probe:ro --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
mkdir tests
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
cp /src/tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py .
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
python3 -m pytest -q -rs --disable-warnings --tb=short test_*.py
' >"$D/gpu-retry.log" 2>&1
```

The build node synced all checkouts and copied the image to the head.
The second transfer failed to resolve the second node's internal alias
from the build node. A new plan from the head showed only two missing
images. The coordinated sync there finished both transfers and verified
image identity across the group.

## Inputs and comparison rules

The head has the clean Sonar checkout at
`d430736ed3af6821bf131b711add441b155a8d68`. The [functional runner](study.py)
uses its POST and concurrency helpers because it needs complete messages,
tool calls, token IDs and token-level scores. All per-request bodies and
logs stay in the private results directory. There is no throughput claim.

- Jonathan's original subset, prompts, option order, seeds and command
  lines are unavailable. This is a separate **TP4** paired check. It uses
  the Physics rows of the public
  [GPQA Diamond CSV](https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv),
  SHA-256 `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`, as pinned in
  [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/gpqa/gpqa.py).
  The runner hashes the question with a fixed salt, takes the first
  43 of 86 sorted keys, orders answer choices by a second hash and uses
  a stable per-question seed. Input digest including keys, request bodies
  and correct choices is
  `4c0974e0cfa869e1823fca82fd648f676e0087d80070062068ea6cec84c66b2d`.
  Temperature 1, top-p 1, high effort, 1,024 thinking tokens, 1,280 total,
  concurrency eight, one epoch. Score only the final answer and count
  unparsed completions as incorrect. Compare matched request digests
  and discordant pairs by two-sided exact binomial test. Changing the
  configured threshold from 0.2 to 0 disables both admission filtering
  and the device cutoff. At 0.2 the effective threshold can vary by step.
  This check cannot separate the effects of those mechanisms.
- RIPAL uses C1, lane 1, tasks 1, 4, 8, 9, 12, 13 and 16 of the private
  r12 replay, SHA-256 `c4e8465abc8f7ae7d795cb06e4cea9119e31b2a43613ddb4d027d6cf6e4ce78a`.
  All 54 message counts reconciled, and the last request matched r13
  byte for byte. The rebuilder was absent from the production checkout.
  The first object lookup also missed until fetching the diagnostic
  branch. The final commands below use the published r13 script.
  The same greedy stock request uses seed 1 and top-p 1 with auto tool
  choice, top five logprobs and native token IDs. Count exact task
  identity, revision and submit key before scoring words by position.
  A partial transformation still fails exact match.
- The stock #1366 loan repeats the earlier low-effort greedy prompt
  with the same 32,768 cap and repetition guard (12 repeats, pattern
  sizes 5 through 64). Record the first different native token and
  compare selected logprobs only over a common prefix. Activation
  skips one BF16 rounding step before routed FP8 quantization in the
  fused and separate paths. Router uses the ordinary full gate in
  place of the split decode gate for router layers. Each control
  changes only one path. The import hook checks file digests, and
  the selector is part of the prepare index provenance.
- The mixed soak compares native IDs of concurrent deterministic
  English, Chinese and arithmetic replies with each alias in isolation.
  It alternates waves of all three aliases with stock and Weightless.
  A separate sampled reasoning screen uses 48 seeded arithmetic
  requests at temperature and top-p 1. Mixed scripts in reasoning
  are a review signal only. This bounded screen uses the stock weights.
  It cannot reproduce #1397's local checkpoint or its multi-day exposure.

```sh
# Head, with the serving group held
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
P=$HOME/projects/spark-ds41f
D=$P/results/private/c82-r14
umask 077
mkdir -p "$D"
curl -fsS https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv -o "$D/gpqa.csv"
git cat-file -e 4324e53739f^{commit}
git show 4324e53739f:experiments/2026-12-11-copy-path-band/rebuild.py >"$D/rebuild.py"
for n in 76880 82493 89831 91533 97143 98831 104367; do python3 "$D/rebuild.py" "$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json" c=1 1 "$n" "$D/$n.json" >"$D/$n-rebuild.log"; head -1 "$D/$n-rebuild.log";done
cmp "$P/results/private/c82-quality/104367.json" "$D/104367.json"
python3 -I "$E/study.py" check "$D"
git show e03d2963f01:"$E/summarize.py" > "$D/summarize.py"
# Temporary, read-only watcher across startup
git show d57404668d5:spark_ds41f/model_watch.py > "$D/model_watch.py"
python3 -u -I "$D/model_watch.py" --continuous --interval 5 --samples 220 --state "$D/status.json" >"$D/watcher.log"
```

The corrected GPU run passed 328 tests, including the 255 through 2,049
compaction boundaries and full-projection comparison at 386 rows. The
single-node test runner skipped the case requiring two CUDA devices in
one process. Pytest reported 88 warnings. The first TP4 boot compiled
or looked up 318 misses through the process executor on rank zero.
The independent watcher reported up, suspect, down and up across the
coordinated outage. The final state was healthy. Live doctor retained
the existing recommendation to defragment two nodes' weight shards.

## Paired GPQA screen

| Configured threshold | Right | Wrong | Unparsed | Completion tokens | Reasoning tokens | Drafted tokens | Accepted tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 40 | 3 | 0 | 23,213 | 23,084 | 22,595 | 13,445 |
| 0 | 39 | 3 | 1 | 22,387 | 22,005 | 22,165 | 13,113 |

The 43 payload digests matched in order. Disabling the threshold gained
two correct answers and lost three (exact paired two-sided p = 1).
All 43 defaults stopped normally. One previously correct answer reached
1,280 tokens at zero and did not parse. Keeping it as a failure avoids
a selective exclusion. The combined threshold change altered drafting
work. The answers alone cannot establish sampler bias or equivalence.
There is no reason from this sample to alter the default.

## Long-context replay

The table counts words in the correct position out of 256. Every tool
call had the correct function, key, ID and revision. The independent
rescore checked the original telemetry and prompt length on each run.

| Task | Prompt tokens | Rule | 128 | 512 | 2,560 |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 | 76,880 | remove vowels | 256 | 256 | 256 |
| 4 | 82,493 | reverse words | 139 | 139 | 139 |
| 8 | 89,831 | reverse words | 247 | 247 | 247 |
| 9 | 91,533 | remove vowels | 256 | 256 | 256 |
| 12 | 97,143 | reverse words | 247 | 245 | 247 |
| 13 | 98,831 | remove vowels | 254 | 254 | 253 |
| 16 | 104,367 | reverse words | 64 | 103 | 230 |

Every window produced exactly two complete transformations. Task 4
returned 255 words each time. The 512 window returned 257 for task 16.
The default task 16 output matched all 702 native IDs and logprobs from
r13. Both longer windows first changed token 167 (zero-based). The count
of words matching the previous vowel-removal rule on that task fell from
186 to 3 and 14 respectively. More context changed a failure mode but
did not solve the transformation. Keep the 128 default.

## Loan trajectory

The r14 default guard stopped at 16,109 tokens, with identical reasoning
to the r13 guarded run and no final answer (SHA-256
`3b7439eed772911890e981ac1077dafc72748e035097f737fe682518c757e9be`).
The full-gate variant logged 43 router declarations on every rank
(384 by 5,120). It matched all 16,109 IDs and selected logprobs exactly.
This change to the routing implementation did not account for the failure.

Skipping the intermediate routed activation rounding diverged at native
index 11. The top-two gaps were 0.314 and 0.119 there. The maximum absolute
change in selected logprob over the shared prefix was 0.3281. The model
stopped normally after 15,542 tokens, returning 9,979.09, 655,863.79 and
165,110.97. A separate 40-digit decimal calculation using the unrounded
monthly payment verified all three amounts. The control affects both
the fused and separate routed activation. It preserves the shared expert
and the rest of the model. The checked-in implementation follows the
reference's BF16 cast before quantization, as documented in
`moe_swiglu_cast`. A changed greedy trajectory on one prompt is evidence
of numerical sensitivity and does not establish that the cast is incorrect.

On the second activation boot the original five-field request from
#1366 (no guard, token logging, extra seed or sampling override) also
stopped at 15,542 tokens. Both reasoning and final content matched the
guarded activation response byte for byte. On the fixed 43-item screen
the control got 40 correct and three wrong. One answer improved and
one regressed versus the default. All 43 parsed. Reasoning rose to
24,198 tokens and total output to 24,327. The activation screen ran
after a loan, whereas the first baseline screen was first on a fresh
boot. This exploratory comparison does not justify changing the
reference arithmetic. The control remains an opt-in experiment.

## Wide startup

The stock-only #1386 profile sets the image limit to 128, sequence
count to 60, graph ceiling to 360, and long-prefill threshold to
16,024. The engine widened capture to 386 rows and the batch
limit to 16,410. All ranks finished startup. At 2,097,152 bytes,
the one-shot RoCE limit is 204 rows. The engine warned that captures
of 205 through 386 rows cannot use sequence parallelism or one-shot
all-reduce. This is a startup and correctness check only.

The 60-way test intentionally fails on any wrong answer. It exited 1
with 59 exact answers and 60 completed requests. The prefix
`Reference 39.` led to 1,599 (39 times 41) on a request for 37 times
41. A serial replay matched all 60 token sequences exactly, including
the error. No numerical fault or worker crash was observed. Client
concurrency alone does not establish that every decode iteration held
60 requests. The warmup log independently confirmed the wider capture.

```sh
python3 -I - "$D" "$E" <<'PY'
from pathlib import Path
import sys
sys.path[:0]=[sys.argv[2],"experiments/2026-12-12-c82-quality"]
import study,canary
d=Path(sys.argv[1])
s=study.client()
out=d/"wide-alone";out.mkdir()
different=[]
for i in range(60):
 body=canary.chat(f"Reference {i}. Return only the result of 37 times 41.",limit=32,return_token_ids=True,chat_template_kwargs={"enable_thinking":False})
 name=f"wide-{i}"
 a=study.call(s,out,name,body)["choices"][0]
 b=study.read(d/"wide"/(name+".json"))["choices"][0]
 if a["token_ids"]!=b["token_ids"]:different.append(i)
 if (a["message"].get("content") or "").strip()!="1517":print(name,repr(a["message"]["content"])[:60])
print("different",different)
PY
docker logs spark-ds41f 2>&1 |grep -E 'max_cudagraph_capture_size \(386\) exceeds'|head -1|cut -c1-530
```

## Mixed requests and memory

On a second default boot the five-minute run completed 581 waves.
All nine solo references were correct. All 1,453 responses (581 stock,
581 Weightless, 291 Looping) were correct and had identical IDs to the
corresponding references. An offline pass checked the exact membership
of every wave. All 48 sampled arithmetic requests (16 per alias) stopped
normally with the expected answer. None were empty or tripped the simple
replacement character, CJK/kana or repeated-substring screens. These
screens cannot detect every form of incoherent reasoning. The concurrent
waves test client-visible results. They do not prove overlap on every
GPU iteration or independently trace CUDA graph replay.

The following are minimum **host MemAvailable** across four ranks,
in GiB at two snapshots. They are not high-water marks. Each snapshot
also checked the container image and searched the rank logs for
numerical faults, tracebacks, compile failures, thread fallback and
CUDA errors. No matches for those failures were found.

| Boot | After startup | After probes |
| --- | ---: | ---: |
| Default | 16.61 | 16.87 |
| Threshold zero | 16.69 | 17.48 |
| Replay 512 | 16.92 | 16.80 |
| Replay 2,560 | 16.75 | 16.31 |
| Activation | 16.83 | 17.52 |
| Full gate | 16.61 | 17.50 |
| 60 sequences | 15.66 | 15.95 |
| Activation confirmation | 16.61 | 17.55 |
| Default repeat | 16.94 | 17.28 |

## Live commands

Each boot used the same image and the checked, unchanged ring shape.
Before applying each plan the head checked the actual profile, zero active
or waiting requests on a running service and the preflight result.
Each transition and long probe refreshed the lab heartbeat. Use a fresh
private output directory for each run. These command groups are the
record of a reserved diagnostic window.

```sh
# Separate the plan from the start to review live state and shape.
plan() {
    bin/spark site shape
    bin/spark --cluster-config "$1" cluster start --replace
}
start_group() {
    bin/spark --cluster-config "$1" cluster start --replace --apply
    bin/spark --cluster-config "$1" doctor --live
    curl -fsS http://127.0.0.1:8000/v1/models
}
probe() {
    python3 -u -I "$E/study.py" "$1" "$D" "$2"
}
plan "$C/tp4.json"
start_group "$C/tp4.json"
probe gpqa base
probe ced base
probe loan base
plan "$E/tp4-tau0.json"
start_group "$E/tp4-tau0.json"
probe gpqa tau0
python3 -I "$D/summarize.py" gpqa "$D" base tau0
plan "$E/tp4-ced512.json"
start_group "$E/tp4-ced512.json"
probe ced ced512
plan "$E/tp4-ced2560.json"
start_group "$E/tp4-ced2560.json"
probe ced ced2560
python3 -I "$D/summarize.py" ced "$D" base ced512 ced2560
plan "$E/tp4-activation.json"
start_group "$E/tp4-activation.json"
probe loan activation
plan "$E/tp4-router.json"
start_group "$E/tp4-router.json"
probe loan router
plan "$E/tp4-wide.json"
start_group "$E/tp4-wide.json"
probe wide wide
# After the serial replay recorded above
plan "$E/tp4-activation.json"
start_group "$E/tp4-activation.json"
python3 -u -I experiments/2026-12-12-c82-quality/canary.py loan "$D/confirm"
probe gpqa confirm
python3 -I "$D/summarize.py" gpqa "$D" base confirm
plan "$C/tp4.json"
start_group "$C/tp4.json"
probe soak repeat
probe thinking repeat
```

## Restore

After the last probe the API had zero running and waiting requests. All
four node checkouts returned to
`55e1e3c915fc5e3fe674e75171d0998b6421224d`. The TP4 shape was
unchanged and preflight was clean. The coordinated close restored 1209
and all steady memory guards. Live doctor passed at 08:57:11 UTC on
2026-12-12 and the hold was removed. A second live check matched production
with the same two-node shard fragmentation advisory. The models endpoint
returned the stock and Weightless names. No weight files changed.

```sh
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/v1/models
```
