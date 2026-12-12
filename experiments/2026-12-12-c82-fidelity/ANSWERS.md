# Candidate 82 independent answer checks

Base `86ee0210d1b`, 1017, TP4 ring, 64 KiB pages, r20, 2,560 replay
tokens. The 2026-12-12 window used the same image and 16.5 GiB KV cache
on all four ranks. These are release checks on private inputs and synthetic cases. No new API
samples were requested. The [frozen Flash comparison](FLASH.md) can
show that two engines behave differently. Agreement can include a
shared error. Keep these questions separate.

- Is the answer correct according to the given records, transformation
  or arithmetic? Derive it without a model.
- Does generation pick the highest scoring token on its actual input?
  Compare the exact input IDs, with earlier mistakes included.
- Would the answer be correct with an error-free prefix? Score the next
  token on the original prompt followed by the correct preceding lines.
- Does a computation agree with an independently implemented calculation?
  State which tensors the two paths still share.
- Does the likelihood on a saved provider draw differ? Preserve the
  historical screens as comparison signals. The API is fallible.

## Original questions

`answer_key.py` reads each presented register and its ordered query
instead of asking the generator for a label. For every question it
verifies the entire source line against the original token IDs, then
gives the model just the prompt, the complete preceding answers and
the next record ID. The next token contains both the equals sign and
the letter. Requesting the four probabilities leaves the model free to
choose any token. Greedy generation is the unchanged 128-token chat request
scored against the first 25 complete lines.

| Context including output | Greedy correct | Correct with all earlier answers supplied | Mean negative log probability of correct assignment in nats |
| ---: | ---: | ---: | ---: |
| 32,768 | 25 | 25 | 0.046290 |
| 65,536 | 25 | 25 | 0.013493 |
| 131,072 | 23 | 23 | 0.185873 |
| 262,144 | 22 | 20 | 0.415250 |
| 524,288 | 12 | 12 | 1.022760 |
| 1,048,576 | 10 | 9 | 1.238975 |
| Total out of 150 | 117 | 114 | |

The independent run used `02eff83447b` with `tp4-register-index.json`
and a second boot at the same revision with the normal TP4 profile.
The original requests were unchanged. All 150 winner IDs, all four
scores at each position and the four source interventions agreed exactly
between boots. Each boot had 149 of 150 cache hits. Both measurements
and their comparison returned 1 for wrong answers. The original
hosted temperature-one draw scored 107 of 150. It has a different
sampling rule and is unsuitable for ranking the implementations.

`register_replay.py` regenerated the same six chat answers on the standard
boot at client `0c3504a231a`. It verified the stored answer hashes and
line grades before comparing scores. Each missed line was replayed at
its first wrong token, without that token or any later tokens present.
The output includes the intended token's score relative to the winner.
All 768 generated token log probabilities matched the teacher-forced
scores exactly, including the final token at position 1,048,575. At all
33 wrong lines direct prediction chose the same wrong token at exactly
the same score. This rules out selection of a lower-scoring token at
those positions. Both paths still execute the candidate model. These
observations cannot prove its forward pass matches the checkpoint
implementation.

## What the interventions isolate

At 262,144 the record R032726 has C at source position 163663.
The assignment is predicted after 262124 tokens. Substituting just the
source assignment, leaving the correct preceding answers and query
untouched, gave the following results on both boots.

| Source | Prediction | Probability of correct letter |
| --- | --- | ---: |
| A | B | 0.131313 |
| B | B | 0.661409 |
| C (original) | D | 0.106198 |
| D | D | 0.462702 |

The source matters, and these changes alone do not ensure correct
retrieval. The saved API suffix contains seven earlier wrong letters.
Starting from those preceding tokens, fixing entries 4, 6, 7, 8, 9,
11 and 19 in sequence gave winners B or D except after the third
edit, when C won. At the two endpoints the local probability of C
was 0.117794 and 0.106198. At 1,048,576, R209631 has A at 1048188.
After 1048461 tokens, correcting the single earlier wrong assignment
changed the probability of A from 0.308488 to 0.275269. D won both
times. Both endpoints reproduced the scores from the separate original runs.

Swapping just the two IDs in the query so that the difficult record
came first gave C and A respectively. This changes order, visible
length and preceding context. Neither intervention changes the original
grades or establishes a general improvement. No prompt transformation
is installed in the server.

## Index audit

The separate profile mounts a startup file and `spark_register_index.py`.
Normal profiles have no hook, extra synchronization, device allocations or
logging for this test. The probe reconstructs FP4 index queries and logical
keys from the actual cache and independently computes every visible score.
It checks each layer's real eligible domain against stable ordering,
including the newest partial block and the top 2,048 blocks of eight
at layer 20. At layers 24, 28, 32 and 36 the eligible domain is the
published pool. A key can rank outside the best 512 globally and still
be selected inside that pool.

At visible lengths 262124 and 1048461 there were 16 and 25 observations
per layer per rank, respectively, including repeated positions inside
longer prefills. All four ranks produced identical sequences of 205
reports. All 820 reports had zero count, block, score, sorting and
selection errors and no nonfinite scores. These are correlated checks,
not 820 independent questions. For the original correct histories the
assignment reached the selected rows at layer 32 at both sites. The
calculation starts from live tensors. It cannot certify the queries,
cache contents, downstream attention, expert routing, tie ordering
on a different implementation or full-model equivalence.

## RIPAL

The original transformation rules and pinned captured output identified
five failed tool submissions. Direct scoring on the exact generated
prefix chose the original wrong token at each first mismatch. Negative
gaps mean the required token had lower probability. The maximum absolute
difference in the winner's log probability was 1.49e-8 nats. The strict
score differences on tasks 8 and 12 remain recorded.

| Task | Offset in generation | Absolute position | Required minus winning log probability |
| ---: | ---: | ---: | ---: |
| 4 | 426 | 82919 | -13.737993 |
| 8 | 95 | 89926 | -6.146078 |
| 12 | 85 | 97228 | -5.545395 |
| 13 | 273 | 99104 | -0.506897 |
| 16 | 65 | 104432 | -1.541840 |

The original one-off controls were run against `02eff83447b`.
`1e0e854ca66` packaged the controls and regenerated all five targets,
including the original scores, exactly. A malformed tool submission
or ambiguous token boundary stops the test.

## Independent short checkpoint calculation

The unmodified conversion procedure in [README.md](README.md) needs a
large reference host. A short forward pass can instead get by with
the dense text layers and the particular experts and rows it reads.
`native_short.py` checks the original 1017 inference sources and tokenizer
against their hashes, then uses the checkpoint's own Transformer and
quantized kernels with the exact chat input IDs. It maps the original
shards read-only. For the text target it skips vision and the draft
head, reconstructs WO-A as in the conversion, reads only the needed
engram rows, and loads each routed expert before its call. The stored
FP4 expert pairs and scales are retained. The model executes on a
single GPU. To fit SM121 shared memory the script runs 16 independent
attention heads per call and changes the pipeline depth from two to
one in a temporary copy. It retains the original 64-key tile.
No upstream or checkpoint files are edited.

In this window the input checks for arithmetic were made on the
standard serving profile. The first client at `1e0e854ca66` missed
profile initialization before loading Sonar and failed before
inference. The corrected client `34f88a7dc16` reproduced the
wrong product 1599 with Reference 39. The actual operands are 37
and 41. The correct product is 1517. All three other prompts got
1517. The frozen provider controls also gave the wrong answer on
Reference 39, including its repeat.

The CPU preflight initially lacked the shared blob mount. Restoring
that read-only path resolved the snapshot links. All 1,174 dense tensor
layouts passed the metadata check. The tokenizer loader warned about
the model type. The token sequence and compressed vocabulary checks
passed. The first isolated run at `bf9ea8fc918` was stopped after
roughly six minutes of slow mapped reads, exit 137, before it produced a
prediction. Byte comparisons on four experts, then three disjoint sets
of four, passed with ordinary, host-staged and pinned copies. Staging
the original bytes before transfer at `480a1c4fd88` completed all four
forward passes. Peak allocated GPU tensor memory was 12,710,495,744
bytes. A fresh process repeated the four results byte for byte.

During reference compilation TileLang reported a hoisted synchronization
in the masked KV load. The generated conditional branch only stores
disjoint vectors, with a block barrier before the matrix multiply.
For causal lengths 15 and 19 and compression ratios 0, 1 and 2, ten
uniform-score comparisons at each shape matched the exact average with
the sink included. Weighted calculations repeated exactly ten times
per shape. Against a Torch dense calculation with the exponentials
rounded to BF16, the six comparisons had 7, 7, 7, 137, 7 and 8 different
elements (length 19 first), with maximum absolute error 0.03125.
This is evidence of repeatability on these shapes. The reference
has its own arithmetic and is not a bit-exact oracle for TP4.

## Where rounding matters

Keep every prompt unchanged. Split just the 8,192-channel WO-B input
and the matching weight and scale columns into four contiguous parts.
Add the four outputs in FP32 in a fixed pairwise order, then cast to
BF16. The two split tests differ in whether each partial was rounded
to BF16 before the sum. They do not simulate all distributed reductions.
The split controls were run first as isolated calculations using
`480a1c4fd88` and packaged in `projection_controls.py`.

| Input | Whole projection | Four BF16 partials | Four FP32 partials |
| --- | ---: | ---: | ---: |
| Question alone | 0.99983 | 0.99985 | 0.99935 |
| Reference 38 | 0.44391 | 0.20318 | 0.75073 |
| Reference 39 | 0.32966 | 0.09946 | 0.99242 |
| Reference 40 | 0.99778 | 0.87172 | 0.99655 |

Values are probabilities of the required **first** token. The whole
projection missed Reference 39. Four BF16 partials missed 38 and 39.
Four FP32 partials got all four first tokens right and a second run
verified the full product and EOS in all four cases. In the actual
TP4 service the original assigned 0.99090 to the wrong first token
on Reference 39. The separate `eac9a43d031` diagnostic boot chose
the correct token with probability 0.95781 and returned 1517. All
four complete products were correct. The log verified FP32 on the
15- and 19-token input shapes.

The initial test used FP32 WO-B output and all-reduce only on ordinary
tensor-parallel steps. Sequence-parallel prefill and looping retained
their original arithmetic. This was an invalid combination. With an
unaltered prefix we measured the original winning token in a direct
request and at the same position in six longer teacher-forced requests.
Appending text must leave the score at that position unchanged.
At 515, 1,031, 2,591 and 4,097 tokens all four prompts had a different
score, and Reference 39 changed winner every time. The maximum absolute
change was 11.57734 nats. The two shorter extensions agreed. This
isolates a defect in the **first experimental profile**. Its longer
requests changed the computation used on the earlier tokens.

The revised `3c1f5a3e666` diagnostic uses the same FP32 partials and sum
across both schedules. On a sequence-parallel step it distributes the
already reduced result to the corresponding rows. The normal fused
consumer receives it once, with every other contribution zero. This
bypasses the optimized narrow exchange and increases communication
volume. Active looping is outside this experiment. Nothing from this
profile is imported by a normal launch.

## Matched outcomes in the service

The following counts condition on the correct history. The observation
boot and uninstrumented repeat are the same in every cell. Each column
uses the same 150 verified prefixes. Do not select a different path by
question, prefix length or score.

| Positions | Standard | First precision experiment | Both schedules | Corrected vs standard | Regressed vs standard | Mean negative log probability with both schedules |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 25 | 25 | 25 | 0 | 0 | 0.040439 |
| 65,536 | 25 | 25 | 25 | 0 | 0 | 0.005365 |
| 131,072 | 23 | 23 | 23 | 2 | 2 | 0.219675 |
| 262,144 | 20 | 21 | 21 | 2 | 1 | 0.421873 |
| 524,288 | 12 | 14 | 10 | 2 | 4 | 1.118042 |
| 1,048,576 | 9 | 9 | 11 | 4 | 2 | 1.161452 |
| Total | 114 | 117 | 115 | 10 | 9 | 0.494474 |

The first experiment recovered four and lost one. Its suffix check
failed, so its higher count cannot justify deployment. Both experiments
retained 149 cache hits. With consistent precision the mean negative
log probability rose from 0.487107 to 0.494474 nats. The original C at
262,144 was recovered with probability 0.44545. Intervening at that
source gave probabilities 0.02239, 0.49569 and 0.88883 for A, B and D
respectively. B, C and D won their respective trials. The initial
experiment retained the same two correct substitutions as standard.

On both diagnostic boots the four complete products and scores agreed
byte for byte. Both boots got 54 of 72 products correct, with seven
outputs equal to the distracting number times the second operand.
All 72 answer digests matched between precision boots. Standard got
49 of 72 correct, with nine outputs using the distracting number.
All eight plain questions passed in both versions. Five distracting
prefixes were repaired with zero new arithmetic errors. The repairs
were (first operand, second operand, distractor minus first operand)
(37, 41, 2), (43, 47, -1), (41, 31, 2), (67, 59, 5), (71, 43, 1).
Eighteen arithmetic cases failed in both. Standard and the revised
profile each had zero changes in all 24 suffix checks. All four ranks on
the final standard boot had normal mounts and logs, with 17,437,824 /
19,552,448 / 19,636,800 / 19,074,944 KiB of available memory.

On the five failing RIPAL prefixes the first experiment recovered none.
With both schedules changed, the required minus winning log probabilities
in task order 4, 8, 12, 13 and 16 were -27.569782, -2.505907, -8.026058,
0 and 0 nats. Task 12 changed to a different wrong token. Tasks 13
and 16 recovered their first mismatch. A recovered token by itself
does not establish that the generated text satisfies the tool.

The complete responses were correct on tasks 1 and 9 before, and
1 and 13 after. In task order 1, 4, 8, 9, 12, 13 and 16 the word
edit counts were 0, 3, 9, 0, 9, 3, 26 before and 0, 4, 10, 1, 8, 0, 16
after. Fewer total edits (50 to 39) did not increase exact success
(2/7 each). This includes both a repaired response and a new error
on a previously correct response. At the time of the loan calculation
the available memory on the four ranks was 17,619,904 / 19,692,096 /
19,775,360 / 19,468,224 KiB. No rank had logged a traceback, CUDA
error, failed compilation or numerical corruption.

Both loan responses gave all three required amounts and stopped
normally. The first token difference was at offset 6. The original
response used 13,711 output tokens, the other 11,871. A shorter
reasoning sequence alone says nothing about correctness.

## Precision and cost

The 1017 `RowParallelLinear` calls `linear` first and only then converts
the result for the FP32 all-reduce. The FP8 GEMM returns BF16 under
the checkpoint defaults. Thus the original rank-local BF16 rounding is
also present in the distributed checkpoint implementation. The full
projection in one process is a different calculation again.

At `9bc127d91ec` the `rounding` control evaluates the final prompt
row of each WO-B layer on the original forward pass. Every alternative
reads the **same** activation. Only the original result flows into the
next layer. The control explicitly expands the 32-channel FP8 activation
scales and the 32 by 32 weight scales into double precision and forms
a dense matrix-vector product. This measures the projection after
input quantization. It cannot test the information lost in the weights,
activations or previous layers. For each implementation we count BF16
results differing from the rounded FP64 dot and compute error against
the unrounded FP64 dot.

The measurement retained all original first-token scores exactly.
All four continuations reached EOS after two visible tokens. Only
Reference 39 was wrong. Peak allocated tensor memory was
13,173,487,104 bytes. The paired comparison covers 4 prompts by
40 layers by 5,120 channels. Each of the 160 rows had lower squared
error with FP32 partials. The maximum absolute error stayed at
0.0956322. The reference has limited precision as well.

| WO-B | Different BF16 values out of 819,200 | Root mean square error |
| --- | ---: | ---: |
| Whole | 66 | 0.001154983 |
| Four BF16 partials | 312,131 | 0.001586613 |
| Four FP32 partials | 54 | 0.001154983 |

This is a numerical correction for rounding in the split calculation.
It reduces the root mean square error by about 27%. The counts are
element comparisons on the same inputs. They do not measure independent
model answers or prove that one serving configuration is more accurate.

A TP4 rank produces 5,120 elements per token. Increasing the reduction
input from BF16 to FP32 raises the per-rank input from 10,240 to 20,480
bytes per token, before any topology or transport overhead. This
does not imply a doubling of end-to-end time. On eligible encoder
prefills the existing local WO-B shards make a more economical route
possible. Keep the existing WO-A exchange of 2,048 FP8 values and
64 scale bytes per row, sum the four local projection results in
the same FP32 order, then round once. No additional values would
cross the network on that exchange. Extra local buffers, arithmetic,
fusion with mHC and the path used by mixed batches would still need
verification. The installed SparkNet one-shot code accepts FP32 on
short steps. It still has to send larger partials and may cross
a transport threshold. This was a correctness experiment. It does
not measure latency or throughput.

## Combined precision tests

The [independent checkpoint grid](NATIVE.md) compares all eight
combinations of attention, expert and rank rounding. It measures
the effect of changing these together, checks an unchanged arm
against all 72 solo answers and scores each expert sum against
an independent dense calculation. Its totals are separate from
the measurements above on the actual service.

## Release decision

Keep ordinary r20 arithmetic unchanged. At the checked precision the
projection calculation improved, while the independent end-to-end
questions gained and lost answers. Using the hosted sample as a label,
rewriting the question, forcing a token, changing the answer key or
selecting precision by prompt would invalidate the comparison.
The new audits and profile mounts live only in this experiment. They
change no production configuration, model file, engine code or build
input. The remaining wrong responses are unresolved. These tests do
not establish full checkpoint equivalence on long inputs.

At the original revision, the rescoring control returned failure when
its input contained historical misses. From `9bc127d91ec` it rejects
an empty test and grades the newly predicted token. The result on
all three recorded arms remains a failure. The direct host tests
passed 26 cases including this correction, a changed score with
unchanged winner, history identity and full-answer validation.

## Repeat without provider access

Run from the root of the published checkout on the serving head.
Use a fresh private output directory. Set `SNAP` to the [pinned 1017
snapshot](FLASH.md), `T` to the private RIPAL telemetry and `B` to the
captured r20 tool responses. The register checks do not require
`T` or `B`. No client reads a provider key. The only necessary inputs
from the older Flash run are local chat digests and line grades for
`register_replay.py`, and the sampled **history** for the separate
`histories` control. The independent register check needs neither.

```sh
umask 077
E=experiments/2026-12-12-c82-fidelity
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
P=$HOME/projects/spark-ds41f
mkdir -p "$P/results/private"
K=$(mktemp -d "$P/results/private/answer-check.XXXXXXXX")
V=$P/results/private/c82-rsi-1017/v1
B=$P/results/private/c82-r14/c82-r20
T=$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
docker run --rm --pull=never --runtime=runc --network none \
    --user "$(id -u):$(id -g)" --cpus=1 --memory=4g \
    -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= \
    -v "$SNAP/tokenizer.json":/tokenizer.json:ro -v "$PWD/$E":/probe:ro \
    -v "$K":/out:rw -w /tmp --entrypoint python3 "$image" \
    -I /probe/answer_key.py prepare /tokenizer.json /out/packet
docker run --rm --pull=never --runtime=runc --network none \
    --user "$(id -u):$(id -g)" --cpus=1 --memory=2g \
    -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= \
    -v "$SNAP/tokenizer.json":/tokenizer.json:ro -v "$PWD/$E":/probe:ro \
    -v "$B":/answers:ro -v "$T":/fixture:ro -v "$K":/out:rw \
    -w /tmp --entrypoint python3 "$image" \
    -I /probe/answer_controls.py prepare /tokenizer.json /fixture /answers /out/ripal-targets.json
```

The packet SHA-256 is pinned. Each group has a second hash over the
record IDs, source positions, expected assignments, visible lengths
and input digests. These hashes are computed without model scores.
The small comparison files suffice for offline verification.

All serving calls require a reserved window, the [coordinated
procedure](REPLAY.md) and a healthy matching profile. Keep the heartbeat
running. The code below lists the measurement commands on each boot.
The normal profile suffices for ordinary release checks. To repeat the
index investigation use the separate audit profile for the first boot
as shown. Both boots must run the same image and replay setting.
The launch commands were `bin/spark --cluster-config "$profile" cluster
sync` at the published revision and `bin/spark --cluster-config "$profile"
cluster start --replace`, each planned before applying, followed by
`bin/spark --cluster-config "$profile" doctor --live`. The second boot
used the standard profile at the already synchronized revision.

```sh
# Diagnostic boot
profile=$E/tp4-register-index.json
python3 -u -I "$E/answer_key.py" served "$K/packet" "$profile" "$K/r20-key"
python3 -u -I "$E/answer_controls.py" rescore "$K/ripal-targets.json" "$B" "$profile" "$K/ripal-direct.json"
python3 -u -I "$E/answer_controls.py" histories "$K/packet" "$V/r20" "$K/r20-key" "$profile" "$K/prior-edits.json"
# Standard boot
profile=$C/tp4.json
python3 -u -I "$E/answer_key.py" served "$K/packet" "$profile" "$K/r20-key-repeat"
python3 -u -I "$E/register_replay.py" "$K/packet" "$profile" "$V/r20/long" "$K/greedy"
python3 -u -I "$E/answer_controls.py" arithmetic "$profile" "$K/math.json"
# Offline
python3 -I "$E/answer_key.py" compare "$K/r20-key" "$K/r20-key-repeat"
python3 -I tests/test_candidate_flash_reference.py
python3 -m unittest discover -s tests -p "test_*.py"
```

Retain each result independently. Exit 1 from a completed measurement
preserves a failure. A missing result or invalid input is not a
measurement. The offline comparison rechecks the IDs of all histories,
assignment scores, winner consistency, per-band accuracy and aggregate
statistics. It compares all four scores and the unrestricted winning
token and allows cache hit counts to differ.

## Execution notes

The first packet preparation used the image's default user. Ownership
was corrected only for the newly created packet. The commands above
set the host user explicitly. The index reconstruction passed a CPU
fixture of 16,386 keys with reversed pages and rejected a deliberately
corrupted selection. The two boots had 15,217,536 / 17,116,736 /
17,122,560 / 16,875,264 KiB available at the end of the diagnostic
checks and 17,721,152 / 19,750,080 / 19,820,928 / 19,732,288 KiB at
the start of the standard repeat. The live doctor reported a shard
fragmentation advisory on ranks one and two. No throughput claims
follow from these serial, instrumented tests.

## Repeat the precision comparison

While a TP4 diagnostic boot is serving, run the commands below in
the published client checkout. For the standard comparison use
`profile=$C/tp4.json` and `name=standard`. Use a separate output
directory for each new run. These controls consist of eight operand
pairs crossed with a plain question and eight distracting numbers.
The products are computed directly from the operands.

```sh
profile=$E/tp4-projection-check.json
name=consistent
python3 -u -I "$E/answer_controls.py" arithmetic "$profile" "$K/math-$name.json"
python3 -u -I "$E/projection_controls.py" suffix "$K/math.json" "$profile" "$K/suffix-$name.json"
python3 -u -I "$E/projection_controls.py" served "$profile" "$K/arithmetic-$name.json"
python3 -u -I "$E/answer_key.py" served "$K/packet" "$profile" "$K/r20-key-$name"
python3 -u -I "$E/answer_controls.py" rescore "$K/ripal-targets.json" "$B" "$profile" "$K/ripal-$name.json"
# After both boots
python3 -I "$E/projection_controls.py" compare "$K/arithmetic-standard.json" "$K/arithmetic-consistent.json"
```

Use server revision `eac9a43d031` and name `wide` only to reproduce
the failed one-schedule change. Use `3c1f5a3e666` and `consistent`
for both schedules. The packaged split computation and first sweep
client used `e65668fff6b`. The suffix and final controls used
`3c1f5a3e666`. The FP64 control used `9bc127d91ec`. The measured
standard controls used the existing names `math.json`,
`r20-key-repeat` and `ripal-direct.json`. The latter was taken on
the index observability boot. The full arithmetic set was measured
on the precision boot first. Standard answers use the same question
order and input hashes. The client calls the local endpoint with no
thinking, temperature zero, seed zero and a 12-token limit. There are
no model-generated labels or provider scores in this comparison.

The checkpoint calculation is an offline GPU job, requiring an
exclusive window with the serving group stopped together. It launches
no server. The first call uses the original unsplit projection.
Run it again in a new container with a distinct output name to check
repeatability. The two split calls only change the WO-B computation,
and score complete answers. The final call measures all three
implementations on the same inputs. The test-specific compilation cache can
be deleted after all results are saved. Mount the model repository
and its shared blob directory read-only to preserve relative links.

```sh
jit=$(mktemp -d)
snapshot=/hub/model/snapshots/${SNAP##*/}
reference_run() {
    docker run --rm --pull=never --network none --gpus device=0 \
        --user "$(id -u):$(id -g)" --cpus=8 --memory=90g \
        -e HOME=/work -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
        -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$SNAP/../..":/hub/model:ro -v "$SNAP/../../../blobs":/hub/blobs:ro \
        -v "$PWD/$E":/probe:ro -v "$jit":/work:rw -v "$K":/out:rw \
        -w /work --entrypoint python3 "$image" -u -I "$@"
}
reference_run /probe/native_short.py "$snapshot" /out/math.json /out/native.json
reference_run /probe/native_short.py "$snapshot" /out/math.json /out/native-repeat.json
cmp "$K/native.json" "$K/native-repeat.json"
reference_run /probe/projection_controls.py bf16 "$snapshot" /out/math.json /out/study-bf16.json
reference_run /probe/projection_controls.py fp32 "$snapshot" /out/math.json /out/study-fp32.json
reference_run /probe/projection_controls.py rounding "$snapshot" /out/math.json /out/study-rounding.json
```

The full generation check used the original pinned requests from the
[r14 setup](../2026-12-12-c82-r14/README.md) at the same seed. The
client checks every input hash, validates greedy choices, compares
word transformations against the original records and scores the
three independent loan amounts. Run only on an idle, matching
`consistent` service with a fresh label. Keep the raw requests and
responses private.

```sh
E14=experiments/2026-12-12-c82-r14
data=$P/results/private/c82-r14
label=c82-r20-consistent
timeout 1450 python3 -u -I "$E14/study.py" ced "$data" "$label"
timeout 1450 python3 -u -I "$E14/study.py" loan "$data" "$label"
python3 -I "$E/replay.py" "$T" "$data/c82-r20" "$data/$label" >"$K/full-consistent.json"
```

## Restore and verify

The coordinated window started on the 1209 service at
`55e1e3c915fc5e3fe674e75171d0998b6421224d`. All shutdowns, syncs
and starts covered the entire four-node ring. There was no change
of topology. Each isolated checkpoint run waited for all four ranks
to stop. The restoration used the original production profile and
the deployment commit, with the control checkout clean. As for the
test boots, inspect the plan and the preflight before applying, check
all participating holds and make sure requests have drained.

```sh
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
python3 scripts/lab.py window status
```
