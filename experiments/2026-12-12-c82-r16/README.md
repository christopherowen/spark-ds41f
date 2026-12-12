# Candidate 82 revisions 16 and 17

This is a functional investigation on the TP4 ring. Base
`412991708c085619c852673d503cd9af7d960e79` (r15). Raw prompts, traces and
responses stay in private storage. No model weights, site host files, normal
sampling defaults, release suites or promoted manifests changed.

## Mixed prompt scores (#1356)

On r15 the solo request worked. With two, three and seven concurrent
streaming decodes, all nine original `Hello` completions and all nine
greedy completions with token IDs failed at the API's
`step_top_logprobs[token_id]`. The error body gave just a token ID.
The nine chat controls matched their solo scores. Three more one-word
calls at generation limits 1, 2 and 4 failed. Turning off echo or using
the two longer prompts succeeded. Requesting prompt scores separately
returned four and five entries for a single token, at k=0 and k=1.
All 21 tracebacks were on the API rank.

A scored query interval can extend past the final prompt position.
Subtracting one from its end let speculative rows into the prompt
scores. Once appended to the echoed prompt they displaced the generated
scores. Bound each slice by the uncomputed prompt length minus the last
prompt token, which predicts the first generated token. One-token prompts
need only the API's leading null. A final chunk with no score rows still
flushes earlier chunks. The start position is also honored once across
chunks, using the request slot. This second defect did not require a
concurrent decode and was independent of the reported failure.

The mixed-slot offset test at `94351d651c2` failed 6/7 cases before
`2527622904b`, then passed all seven. With only this change in place,
8/18 tests failed at `f0515d33b67`. Bounding the last position in
`c98c07772ac` passed all 18. The first proposed image pin `bbc3f34594e`
passed build checks and 1,014 host tests but was superseded before building.
The r16 build used `7fa692ba4dec7020764ec249430de9e88971b301`.
All 27 overlapping cases passed. The wider matrix passed its response
checks but a 512-token peer had already finished at the final liveness
assertion. With 2,048-token peers all 36 checks passed including chat
echo, prompt lengths 1, 2 and 5, explicit k=0 and k=1 and matching
generated IDs. No API tracebacks or numerical faults appeared on that boot.

## Native tool arguments (#1251, #1305)

All six original greedy weather controls passed on candidate GLP strength
2.0. The earlier [3.5 control](../2026-12-12-c82-quality/README.md)
remains a separate observation. For the history screen we crossed two
aliases, High and Max and six seeds at temperature and top-p 1. Each
condition has 24 requests. The first scorer counted only 上海. Rescoring
the same replies also accepted Shanghai with exactly one city key.
Translation explains 39 of the 41 apparent r15 failures.

| Screen | Clean valid | Broken valid | Structured valid |
| --- | ---: | ---: | ---: |
| r15 automatic | 24 | 22 | 24 |
| r16 automatic | 24 | 23 | 23 |
| r16 named | 24 | 24 | 24 |
| r17 automatic | 24 | 22 | 22 |
| r17 named | 24 | 24 | 24 |

The five broken-history misses emitted only ordinary spelled markup.
They did not contain native token 128825 and must remain non-executable.
A different failure occurred on r16 with structured history, Weightless
High, seed 4094. After the genuine parameter head and city value the
model ended with `</｜DSML｜>` and EOS. The API returned a successful call
with `{}`. The structural converter dropped the unclosed argument. No
client prompt rewrite or automatic execution of spelled tags is justified.

The regression at `84f3f601bc1` failed 16 of 54 cases in the r16 parser.
Patch 0022 checks the already computed token-origin boundaries at final
conversion. If the last genuine parameter is still open, it raises a
request-scoped generation error with the argument character offset and
no argument text. Discard streamed fragments on error. This check is not
a general JSON Schema validator. Valid empty calls, complete values,
literal markup and intermediate streaming chunks still work. With only
the new parser mounted, all 54 tests passed, including original upstream
parser tests and full, one-token, seven-token and single-chunk replay.

On r17 all 63 live score checks and six greedy weather controls passed.
The automatic screen returned a contained HTTP 500 for an incomplete
native parameter at character 1 on Weightless Max seed 4095. The client
received the discard and retry message. Subsequent requests completed
normally. Another structured-history reply contained an extra malformed
closer and a zero-width space inside a fully closed city string. The API
preserved the generated value. Rejecting that value is application-specific.
The named control gave 72 usable calls. Automatic choice can still return
text, and all clients must validate arguments before use. These are
stochastic screens, not deterministic per-seed fixes.

## Cache reuse and mixed requests (#1397)

On r15, three seeds at each of temperatures 0 and 1 produced 30 correct
answers. Each warm call reused 32,512 tokens. Cold controls used zero.
The damaged-history input matched its separately salted copy, and both
rollback and clean cold replay matched the initial input exactly in IDs
and logprobs. On r16, 581 alternating waves produced 1,453 replies across
stock, Weightless and Looping. No answers or IDs differed from solo
controls. All 48 sampled reasoning checks returned the correct integer.
These bounded stock-weight tests cannot exclude rare degeneration on the
reporter's custom checkpoint, exact history or multi-day workload.

## Ring transfers

The first r16 synchronization installed the image on the head and then
failed resolving the opposite worker's bulk-copy alias on the builder.
Completing the same plan from the head worked. All four machines had
the mapped aliases for their real neighbours. The two opposite workers
had no direct link to each other. Head-relative aliases do not imply
all-to-all connectivity. At `a11526599ec` the planner orders the head
first and sends that transfer from the head after matching the builder's
ordered layers and runtime configuration. It checks the destination again.
All 13 distribution tests passed. A read-only pipeline from the builder
via the head to the opposite worker verified the image ID checksum.
The real r17 transfer succeeded in one sync, loading the head in 149 s,
the opposite node via the head in 141 s and the remaining node in 131 s.
All 1,021 repository tests passed with the example map installed in the
scratch checkout only for that suite. The real map was restored and
byte-compared before deployment.

## Numeric controls (#1253, #1330, #1366)

For the five archived probes each of three repetitions gave identical
top logprobs rounded to five places. Prompt lengths matched the archive
(54, 74, 133, 643 and 52). This is the reporter's top-ten KL approximation
with a floor for missing tokens. It is not a full-vocabulary divergence.
The mode and interval columns count matches to the archived top choice
and tracked-pair central 95% interval, respectively.

| Arithmetic | M1 | M2 | M3 | M4 | M5 | Mean | Mode | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard r15, r16 and r17 | .01709 | .02722 | .04673 | .02342 | .06228 | .03535 | 3 | 4 |
| Routed activation | .10384 | .17827 | .00495 | .01455 | .02999 | .06632 | 5 | 2 |
| Activation and WO | .07895 | .06115 | .07494 | .01987 | .00615 | .04821 | 4 | 5 |

The r16 standard arm exactly reproduced all 16,109 loan IDs and selected
scores from the r14 [guarded request](../2026-12-12-c82-r14/README.md).
It stopped for repetition, with no answer. The activation arm again
diverged at position 11 and gave all three correct values after 15,542
tokens. Standard got 59/60 on the original wide arithmetic probe. With
60 different problems all 60 were correct alone and 59 with numeric
prefixes. The only miss was 37 times 41 with prefix Reference 39. The
answer was 1599, which equals 39 times 41. The activation arm got all
60 on both arithmetic tests but regressed on other probes.

| Arm | GPQA right | Unparsed | Output | Reasoning | Wide | Loan |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Standard r16 | 38 | 3 | 25523 | 24635 | 59/60 | repetition |
| Activation r16 | 37 | 4 | 25624 | 24712 | 60/60 | correct |
| Invalid WO r16 | 38 | 2 | 23321 | 22917 | 59/60 | repetition |
| Activation and WO r17 | 39 | 1 | 23406 | 23024 | 59/60 | correct |

The first attention arm (`wo`) loaded the edited Python modules but
reused the default warm index. All seven transformations matched the
standard IDs and scores. The loan, probability and arithmetic results
also reproduced the standard runs. Exclude this arm from comparisons.
The index hashes package files on disk and selected environment settings.
An external import-time rewrite can leave those files unchanged. At
`8e50c74e2c8` the external loader puts a digest of both probe scripts
in the existing provenance inputs before preparing any kernels.
Nothing in the normal serving package checks this marker.

The first uncached launch (`wo2`) used index `ee31a2911128a03a` and
requested 103,744 bytes of dynamic shared memory in sparse MLA.
The second (`wo3`, `9ce83b2585d`) used `bb9b4d72cfdd812f` and failed
the same way. The 16-head cap changed no launch dimensions. All TP4
extend calls already had block_H 16, block_I 32 and 128 threads. Both
failures automatically rolled the group back to the healthy r17 service.
Neither failed boot produced scores. At `8b1eb8189af` the extend scratch
buffer holds just the two heads consumed by each quantization iteration.
All eight tested decode and extend shapes and two projection kernels
compiled offline at SM121a. The standard r17 index
`092dfbf90be487e8` fast-loaded all 498 entries.
The corrected diagnostic (`a25420cc956a8d97`) rechecked 498 signatures
per rank. Comparing the actual `entries[signature].cache_key` for every
signature on each rank gave 17 differences on each. There were seven
sparse MLA, two SwiGLU, three grouped expert, four projection and one
split-K reduction changes. The 481 other keys were identical. A
prepare-index miss alone does not prove a binary recompile.

The corrected arm (`wo4`) includes the activation change. It keeps
FP32 through the inverse rotation and WO-A accumulation until the
existing MXFP8 quantizers. Compare this arm to activation alone for
the incremental effect of the projection changes. The model arithmetic
and thresholds are unchanged in the standard profiles.

The combined arm diverged from the standard loan at position 51
and returned all three correct values in 13,719 tokens. The 60 paired
arithmetic problems all passed with and without prefixes. On the wide
probe the miss moved to Reference 38 (1577). Against activation alone,
the combined arm gained two GPQA answers and lost none (paired p=0.5).
Against standard r16 it gained two and lost one (p=1). The combined
arm brought all five tracked pairs inside their intervals but increased
mean approximate KL relative to standard. Neither precision change
improved quality consistently enough for general use.

## Long-context transformations

Each column counts words in the correct position out of 256 expected.
The seven original default responses on r16 matched r14 in token IDs
and selected logprobs at prompt lengths
76,880 through 104,367. The two r15 prompt controls append either
a neutral turn or the exact task instruction. They change model input
and do not constitute a replay of the same question.

| Task | Standard | Neutral | Restated | Activation | Activation and WO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 256 | 253 | 256 | 256 |
| 4 | 139 | 200 | 137 | 20 | 139 |
| 8 | 247 | 247 | 218 | 252 | 250 |
| 9 | 256 | 256 | 254 | 255 | 255 |
| 12 | 247 | 247 | 248 | 144 | 186 |
| 13 | 254 | 256 | 256 | 253 | 253 |
| 16 | 64 | 39 | 244 | 105 | 102 |

On task 16, restating the instruction instead of appending the neutral
turn reduced words matching the previous rule from 207 to 4. Restatement
made several other tasks worse. Standard was exact on tasks 1 and 9.
The combined precision arm was exact only on task 1. No rule rewrite is
applied in the server. No tested change solved all seven tasks.

## Host admission and device cuts

The threshold is intentionally used at two stages. The host can exclude
a draft from the budget based on earlier confidence. The device cuts
the actual rows using the current step's threshold. A zero configured
threshold disables both mechanisms. That can change work, batch shape
and random draws even when a verifier preserves the target distribution.
The threshold actually used by a step varies with its cost estimate.
The controls replace just the host predicate or the device cut while
preserving the rest of the estimator. All four run with sink rejection
off and no GLP or loop. The configured threshold stays at 0.2.

The original 43-question subset, prompts, seeds and commands were
unavailable. The r14 replacement screen uses 43 deterministic Physics
items at c8, temperature and top-p 1, High, 1,024 thinking tokens and
1,280 total tokens. It is not the TP3 4K four-epoch study. Counts below
come from a single rank only after all four ranks agree step for step
on input and output digests and on counts. Every verified count was
between zero and the admitted count and every committed count was at
most the verified count plus one. Commit counts are runner-side before
scheduler trimming and include startup samples. The last column is
copy positions accepted out of copy positions admitted.

| Host | Cut | Correct | Unparsed | Output | Reasoning | Steps | Admitted | Pruned | Committed | Copy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| On | On | 36 | 0 | 25103 | 24974 | 1458 | 24385 | 523 | 25405 | 333/502 |
| On | Off | 38 | 0 | 24421 | 24292 | 1494 | 23890 | 0 | 24721 | 301/353 |
| Off | On | 38 | 2 | 25256 | 24621 | 1504 | 24881 | 591 | 25549 | 317/506 |
| Off | Off | 38 | 1 | 24679 | 24297 | 1506 | 23861 | 0 | 24978 | 44/74 |
| On (repeat) | On | 39 | 0 | 24924 | 24795 | 1462 | 24425 | 506 | 25216 | 379/541 |

Compared with the first combined arm, removing either check alone
gained two and lost zero correct answers (two-sided exact paired p=0.5
in each comparison). Removing both gained three and lost one (p=0.625).
Against neither, host-only exchanged one each way and device-only
exchanged two each way (p=1 for both). All paired payload hashes matched.
Unparsed answers count as failures. Repeating the combined arm alone
gained three and lost zero (p=0.25). Its three-question swing exceeded
the two-question difference between the initial arms.
The screen supports retaining the current defaults. It does not establish
distributional equivalence or explain the original report.

Enabling sampled verification does not guarantee that the sharded
kernel runs. With a thinking budget the path trace showed full logits
and three greedy steps on each boot. To reach the shard path, replay
the first eight payloads at c8 with no thinking budget and max_tokens
192. These suffixes are for routing and count checks only. They are
not scored for accuracy.

| Boot | Sharded verification steps | Admitted | Pruned | Committed | Copy accepted/admitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host | 97 | 1523 | 0 | 1555 | 69/69 |
| Device | 100 | 1494 | 36 | 1529 | 0/0 |
| Neither | 95 | 1512 | 0 | 1545 | 0/0 |
| Both (repeat) | 101 | 1445 | 33 | 1476 | 0/0 |

This supplements the [earlier sampler checks](../2026-12-12-dead-row-bisect/README.md).
The original one-hot chi-squared test alone does not cover this routing,
host admission, stale confidence, or copy traffic. Instrumentation
synchronizes the device, so these runs cannot measure serving speed.

## Build and reproduction

All nodes participated in the same watchdog-backed window. No mixed
deployments were started. The unqualified configurations in this directory
are diagnostic only. The r14 activation hook, the WO hook and the threshold
hooks are external read-only mounts, absent from standard profiles.
No diagnostic callbacks were added to the serving package.

Each row identifies a standard checkout and image.

| Revision | Serving checkout | Image ID |
| --- | --- | --- |
| r15 | `412991708c0` | `sha256:75127997ff2b93a2e678221473865927dd6f1edd1a9c3915ffb1d798d0c02021` |
| r16 | `7fa692ba4de` | `sha256:ade6e70deb5fd2ccd4340447228a31d56190c480e35d8235904db7dc29ea3261` |
| r17 | `8e50c74e2c8` | `sha256:ddad353cb2bdbb083c51745d06ba84302e4fef5e727f851bb31420069583cfa5` |

Both new images use Spark tree `709376061cff3e8f02d0982cbeb343280b558c61e00c6cf991522fd9849bb694`.
The r16 vLLM tree is `b9e1e647e2e21eafc2bda594c9f2ff7f0ef0c94a`.
The r17 vLLM tree is `21e32c82ef7183ca7ebe380d48c35250b775c71e`.
The first r17 preparation at `1a6f4b78b1e` applied all 22 patches and
generated the identifiers. Pin `91eeea6b1ec` passed the host tests.
An initial standalone compile check of the WO hook omitted its sibling
import directory. Including the r14 directory as on the overlay fixed it.

Use a clean detached scratch checkout at the named published revision
on the build host. The site maps are identical to the serving checkout.
The host test suite alone uses the example map. The original maps were
restored and compared after the tests. These are the commands in the
reserved window, with logs and replies kept under private directories.

```sh
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-12-c82-r16
E14=experiments/2026-12-12-c82-r14
E13=experiments/2026-12-12-c82-quality
P=$HOME/projects/spark-ds41f
R=$PWD
umask 077
# Only on the disposable lock generation checkout at 1a6f4b78b1e
bin/spark --cluster-config "$C/image-dgx4.json" build prepare --only vllm --lock
# For each pinned build
bin/spark --cluster-config "$C/image-dgx4.json" build prepare
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
bin/spark --cluster-config "$C/image-dgx4.json" build check
bin/spark --cluster-config "$C/image-dgx4.json" build image
trap 'cp "$P/config/nodes.json" config/nodes.json' EXIT
cp config/nodes.example.json config/nodes.json
python3 -m unittest discover -s tests -p "test_*.py"
cp "$P/config/nodes.json" config/nodes.json
trap - EXIT
for f in nodes.json site.json nodes-ring4.local.json; do cmp "$P/config/$f" "config/$f"; done
git diff --check 412991708c0..HEAD
# On the head, once before the r15 screen after checking reservations
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-quality-r16
# Before each build, after checking live state and idle metrics
bin/spark site shape
bin/spark --cluster-config "$C/tp4.json" cluster stop
bin/spark --cluster-config "$C/tp4.json" cluster stop --apply --parallel
# Build host with the group stopped
bin/spark --cluster-config "$C/image-dgx4.json" build image --apply
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
# For r16 repeat the two synchronization commands from the head
# only after the partial transfer described above.
```

Each of r16 and r17 passed 353 GPU tests. For r17 use its image ID above.
One two-device test skipped on a single-GPU machine. There were 88
warnings. The image already
includes the package. Only tests were copied from the read-only mount.

```sh
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 \
    -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/$E":/probe:ro \
    --entrypoint sh sha256:ade6e70deb5fd2ccd4340447228a31d56190c480e35d8235904db7dc29ea3261 -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
mkdir tests
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
cp /src/tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py .
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
cp /src/tests/v1/worker/test_blast_radius.py /src/tests/v1/worker/test_prompt_score_positions.py .
python3 -m pytest -q -rs --disable-warnings --tb=short test_*.py
'
```

For the CPU parser replay use the prepared upstream test harness.
`V` is the prepared vLLM checkout for the chosen revision under
`.work/build/*/src/vllm`. All 54 parser tests also passed directly in the r17 image.
The before/after comparison used r16,
then r16 with only `$V/vllm/parser/deepseek_v41.py` from patch 0022
mounted over `/opt/spark-ds41f/candidate/vllm/vllm/parser/deepseek_v41.py`
read-only. The prompt-only check used the same CPU invocation, mounting
the Spark package at `/src` as above and copying only
`/src/tests/v1/worker/test_prompt_score_positions.py`. For the patched
controls the published `spark_ds41/sampling/prompt_logprob.py` replaced
the corresponding installed file under `/usr/local/lib/python3.14/dist-packages`.

```sh
docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g \
   -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 \
   -w /tmp/qtests -v "$V/tests/parser/engine":/harness:ro \
   -v "$R/$E/test_native_arguments.py":/suite.py:ro --entrypoint sh "$IMAGE" -ec '
mkdir -p tests/parser/engine
touch tests/__init__.py tests/parser/__init__.py tests/parser/engine/__init__.py
cp /suite.py test_native_arguments.py
cp /harness/replay_harness.py tests/parser/engine/
cp /harness/test_deepseek_v41.py test_deepseek_v41.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -m pytest -q -rs --disable-warnings --tb=short
'
```

## Live protocol

The head used pinned Sonar `d430736ed3af6821bf131b711add441b155a8d68` for the
paired requests. Streaming peers read SSE events directly. The original
weather controls used the existing canary. Input preparation for GPQA
and the seven RIPAL fixtures is in the [r14 record](../2026-12-12-c82-r14/README.md).
The [reporter's archive](https://github.com/user-attachments/files/35477371/spark-ds41f-parity-bench.zip)
is `$D/official.zip`, SHA-256
`a0b77d020f605743bdbc83e983b1ae521eb5ee10be3328ee75a99c600ac49a11`.
Only literals, a PNG and the saved reference data were read from it.
No remote inference API or external code from the archive was used.

The standard r15, r16 and r17 boots used the corresponding revision
of `$C/tp4.json`. Activation used `$E14/tp4-activation.json` on r16.
The first WO arm used `$E/tp4-wo.json` on r16. The remaining WO trials
used that profile with the specified r17 revisions. The four threshold
profiles and the repeat used r16.

Every change of profile used a reviewed plan, unchanged TP4 shape,
fresh reservation check, no outstanding requests on a running group,
the watchdog heartbeat and full preflight. Compare all four image IDs
after startup and check for numerical errors, tracebacks, compile
failures, CUDA errors and fallback warnings on every rank. The
instrumented runs intentionally differ from the qualified environment.
The first controller client was `c7a28317bc6` on r15. The score matrix,
named tools, trace comparison and paired arithmetic came from
`7add768b72a`. The client staged from `a11526599ec` extends the stream
length in the matrix. Staging used `git show` at each published revision
to a private client directory, without modifying installed code.

```sh
D=$P/results/private/c82-r16
B=$P/results/private/c82-r14
mkdir -p "$D"
stage_client() {
    CLIENT=$D/client-$1
    mkdir -p "$CLIENT"
    for src in "$E/quality.py" "$E14/study.py" "$E13/canary.py"; do
        git show "$1:$src" > "$CLIENT/$(basename "$src")"
    done
    python3 -I "$CLIENT/quality.py" check "$D"
}
plan_group() {
    bin/spark site shape
    bin/spark --cluster-config "$1" cluster start --replace
}
start_group() {
    bin/spark --cluster-config "$1" cluster start --replace --apply
    bin/spark --cluster-config "$1" doctor --live
    curl -fsS http://127.0.0.1:8000/v1/models
}
probe() {
    case "$1" in
      gpqa|ced|loan|thinking|wide|soak)
        timeout 1450 python3 -u -I "$E14/study.py" "$1" "$B" "r16-$2" ;;
      tools) python3 -u -I "$E13/canary.py" tools "$D/tools-$2" ;;
      *) timeout 1450 python3 -u -I "$CLIENT/quality.py" "$1" "$D" "$2" ;;
    esac
}
# Each label has its own output directory and each case runs once per label.
# Use plan_group and start_group for the profile in the corresponding row.
stage_client c7a28317bc6
for k in echo parity histories cache context; do probe "$k" r15; done
stage_client 7add768b72a
for k in echo score_matrix parity histories named arithmetic tools gpqa ced wide loan thinking soak; do
    probe "$k" r16
done
stage_client a11526599ec
probe score_matrix r16b
for k in parity arithmetic gpqa ced wide loan; do probe "$k" act; done
for k in parity arithmetic gpqa ced wide loan; do probe "$k" wo; done
for arm in both host device neither; do
    # One reviewed boot per arm with "$E/tp4-$arm.json"
    probe gpqa "$arm"
done
# Second boot of tp4-both, followed by the r17 build
probe gpqa both2
for k in echo score_matrix tools histories named parity arithmetic; do probe "$k" r17; done
# The wo2 and wo3 start attempts rolled back to the standard profile.
# At 8e50c74e2c8, inspect the rollback after this expected failure.
plan_group "$E/tp4-wo.json"
start_group "$E/tp4-wo.json"
# For the two hook-only revisions sync the reviewed revision on all ranks.
for revision in 9ce83b2585d 8b1eb8189af; do
    bin/spark --cluster-config "$C/tp4.json" cluster sync --revision "$revision"
    bin/spark --cluster-config "$C/tp4.json" cluster sync --revision "$revision" --apply
    plan_group "$E/tp4-wo.json"
    start_group "$E/tp4-wo.json"
done
for k in parity arithmetic gpqa ced wide loan; do probe "$k" wo4; done
```

The r15 isolation matrix used the same prompts, limits and flags as
`score_matrix`, recording the raw HTTP status instead of asserting
success. A separate set of six explicit prompt-score calls used the
same k values and two new streaming peers. The original matrix and
`wide` deliberately exit nonzero on any failed check.

For each instrumented boot compare the four rank files written under
`cache/dead-row/$arm` after that container's startup. Require exactly one
file per rank. On the head the files were read via `config.run_ssh`
and passed as four streams to `compare`. Only totals and digests were
saved centrally. The equivalent offline command is below. For the
unbudgeted suffix, validate the entire trace and subtract the totals
at the end of the budgeted run on that boot.

```sh
python3 experiments/2026-12-12-dead-row-bisect/compare.py "$RANK0" "$RANK1" "$RANK2" "$RANK3"
python3 -u -I - "$D" "$B" "$E14" "$E13" "$arm" <<'PY'
from pathlib import Path
import sys
sys.path[:0]=sys.argv[3:5]
import study
d,b=map(Path,sys.argv[1:3])
out=d/("shard-"+sys.argv[5]);out.mkdir()
s=study.client()
def run(item):
 key,body,_=item
 del body['thinking_token_budget']
 body['max_tokens']=192
 reply=study.call(s,out,key,body)
 return reply['usage']['completion_tokens']
print("unbudgeted",s._in_parallel(list(study.cases(b))[:8],run,8))
PY
```

## Cache and launch checks

The diagnostic was compiled without a GPU using the exact r17 runner
shapes, including the combinations used by the failed launches. The
first offline check used the earlier r15 container with default
thread and head tile arguments, 16 and 32 heads, SWA width 128,
indexed widths 0 and 512 and page size 64. It proved that the source
compiled, without checking CUDA launch resource limits. The final
offline check was as follows.

```sh
export PYTHONPATH="$R/$E14"
python3 "$E/spark_wo_probe.py"
docker run --rm --pull=never --runtime=runc --network none --cpus=3 --memory=9g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/$E14":/probe:ro -v "$R/$E":/trial:ro --entrypoint sh sha256:ddad353cb2bdbb083c51745d06ba84302e4fef5e727f851bb31420069583cfa5 -ec '
echo "import spark_wo_probe; spark_wo_probe.install()
import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/probe:/trial:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 - <<"PY"
from spark_ds41.tilelang import gemm, sparse_mla
import re
for fn,args,kwargs in [
 (gemm.splitk_reduce_cast,(2048,4),{}),
 (gemm.fp8w_bf16_gemm_cast,(1024,4096,2),dict(shards=4,block_M=96,block_N=64,block_K=64,num_stages=2)),
 *((sparse_mla.sparse_mla_fwd_v41,(16,swa,idx,page),dict(schedule=sch,block_H=16,threads=128,swa_page_size=128)) for swa,idx,page in ((128,0,256),(128,512,128),(128,512,256),(192,0,256)) for sch in ("decode","extend"))
]:
 fn.target={"kind":"cuda","arch":"sm_121a"}
 k=fn(*args,**kwargs)
 print("compiled",args,kwargs,flush=True)
 if hasattr(k,"get_host_source"):
  source=k.get_host_source()
  print("host",re.findall(r".{0,14}\\b[1-9][0-9]{4,5}\\b.{0,14}",str(source))[-6:])
 else:
  print("host",list(k.__dict__))
PY'
```

Per rank, the comparison reads the `prepare-index-*.json` named by the
worker log in the shared TileLang cache. Compare the key for each common
signature. The first read-only helper invocation lacked the node map
binding. It was corrected before the successful r17 snapshot.

```sh
python3 - "$NORMAL_INDEX" "$PROBE_INDEX" <<'PY'
from collections import Counter
import ast, json, sys
a, b = [json.load(open(name))["entries"] for name in sys.argv[1:]]
assert a.keys() == b.keys()
print(len(a), Counter(ast.literal_eval(k)[1] for k in a
                      if a[k]["cache_key"] != b[k]["cache_key"]))
PY
```

## Failed-start reports

The original rank report missed both shared-memory failures. At
`89607b45e33` all 1,023 host tests passed, including nine report tests.
Replaying both private failed starts through `rank_report` gave
`kernel=sparse_mla` and `dynamic_shared_bytes=103744` on all eight
rank logs. The report uses a fixed kernel signature and a bounded
integer. No raw log lines are copied. This runs only on failure.

```sh
python3 tests/test_failure_report.py
python3 - "$FIRST_FAILURE" "$SECOND_FAILURE" <<'PY'
import contextlib, io, json, subprocess, sys
from pathlib import Path
from spark_ds41f.failure_report import rank_report
for path in sys.argv[1:]:
    for rank in range(4):
        raw = (Path(path) / f"rank-{rank}.log").read_text()
        with contextlib.redirect_stderr(io.StringIO()) as out:
            rank_report(rank, subprocess.CompletedProcess([], 0, "", ""),
                        subprocess.CompletedProcess([], 0, raw, ""))
        row = json.loads(out.getvalue().removeprefix("spark report "))
        assert row["kernel"] == "sparse_mla" and row["dynamic_shared_bytes"] == 103744
PY
```

## Memory and restoration

The reserved TP4 ring ran with 64 KiB host pages, 1,048,576 context
and 16.5 GiB of KV per rank. Each value is the lowest of four
`MemAvailable` readings in GiB at a single observation. These are
snapshots, not high water marks. For the split controls the second
observation followed the scored run, before the short shard checks.
The failed starts did not reach a comparable observation.

| Boot | Before | After |
| --- | ---: | ---: |
| r15 | 17.13 | 16.63 |
| r16 | 16.64 | 16.49 |
| Activation | 16.72 | 16.87 |
| Invalid WO | 16.55 | 16.91 |
| Both | 16.95 | 17.64 |
| Host | 16.52 | 17.73 |
| Device | 16.55 | 17.78 |
| Neither | 17.07 | 17.72 |
| Both repeat | 16.98 | 17.78 |
| r17 | 16.93 | 16.84 |
| Activation and WO | 16.75 | 16.92 |

The window opened at 09:52:34 UTC on December 12. The final request
finished at 11:42:18 UTC. At close the running and waiting counts
were both zero. The plan retained TP4 and passed preflight.

```sh
production=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark site shape
bin/spark --cluster-config config/cluster.json cluster sync --revision "$production"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster sync --revision "$production" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/v1/models
```

The production group was ready at 11:45:17 UTC after 84.9 seconds.
The live check passed and the reservation was released at 11:45:36 UTC.
All four running containers used the original 1209 image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The stock and Weightless aliases were present. All four steady memory
guards were active. The existing offline weight-shard fragmentation
advisory on two workers remains. No defragmentation was performed.
