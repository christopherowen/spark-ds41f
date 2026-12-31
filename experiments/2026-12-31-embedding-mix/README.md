# First text entry from the embedding table

**Closed on 31 December 2026.** Candidate 92 keeps the standard
projection. The [decision](#decision) records why. To reproduce the
comparisons below, use the [measured experiment](https://github.com/christopherowen/spark-ds41f/tree/41c4bf16a2758b3dbcd05d6984fcbd8df3e0a5ea/experiments/2026-12-31-embedding-mix)
at `41c4bf16a27`, which includes the runner, profiles and tests.

Candidate 92 at `180101ae333ce509baf7d058a40641c393ccdbad`, Flash-1214
`8108c1f477ea07125394e8be834696f6f9b13cfe`. Vary only the computation of
the first attention entry for unmodified token embeddings. Later layers,
routing, BOS handling, cache policy and sampling stay as configured.

## Measured profiles

* [Text control](https://github.com/christopherowen/spark-ds41f/blob/41c4bf16a2758b3dbcd05d6984fcbd8df3e0a5ea/experiments/2026-12-31-embedding-mix/tp4-text.json) keeps the usual runtime projection.
  All three profiles pass `--language-model-only` and set the image
  limit to zero. A zero limit alone leaves the KV consumer able to
  accept precomputed image embeddings. That runner passes embeddings
  even for text, which safely bypasses the lookup.
* [Math](https://github.com/christopherowen/spark-ds41f/blob/41c4bf16a2758b3dbcd05d6984fcbd8df3e0a5ea/experiments/2026-12-31-embedding-mix/tp4-math.json) folds the four identical streams in FP64, computes
  the coefficients and 20 balancing iterations during loading, then stores
  24 FP32 values and the high and low parts of the inverse RMS. The hot
  path looks them up and uses the existing block-32 cast. It keeps the
  rounding residual around BF16 midpoints.
* [Reference](https://github.com/christopherowen/spark-ds41f/blob/41c4bf16a2758b3dbcd05d6984fcbd8df3e0a5ea/experiments/2026-12-31-embedding-mix/tp4-reference.json) uses the full four-stream FP32 projection
  with TF32 disabled and fixed groups of 256 vocabulary rows. Changing the
  reduction shape can change the last bits of the FP32 program.

Both options require replicated embeddings and the Flash mHC parameters.
The table is local to the loaded weights. The original embedding ID indexes
it even when the BOS routing ID differs. A zero row covers padding.
Supplied embeddings, adapters and resumed computation retain the normal
entry. These profiles are experimental. The existing suite references and
promoted recipe stay unchanged.

## Operator checks

[Raw samples](operator-runs.json) include all three full-vocabulary screens
and both graph runs. The input is the frozen 256-sequence Sonar corpus
`edcd1f66a2b7303ab4ca1431f0e34aaedd6ceda9b5acf835b377f86a49b7dc30`.
The screens use the first occurrence of each of the 8,193 distinct IDs
in 77,430 tokens. The independent computation materializes all four
streams and rounds FP64 directly to BF16. It checks the resulting block
scales and FP8 codes separately.

| Mode | Mean absolute coefficient error vs FP64 | Unequal after rounding FP64 to FP32, of 196,632 | Unequal BF16 values vs FP64 | Mean absolute coefficient error vs FP32 |
|---|---:|---:|---:|---:|
| Usual | 4.4182e-8 | 179,980 | 512 | 4.4785e-8 |
| Math | 3.7086e-9 | 0 | 0 | 1.6086e-8 |
| Reference | 1.6632e-8 | 168,268 | 473 | 7.7056e-13 |

The [full vocabulary check](vocabulary.json) also evaluated all
3,102,720 coefficients. The math table matched FP64 rounded to FP32
for each one. The fixed-size control matched the FP32 program for all
of them, including all normalized BF16 values.

On the distinct corpus IDs the FP32 control differed from the FP32
calculation at 15 coefficients
(maximum 5.96e-8). The last token of the distinct-ID run was a one-row
batch. All normalized BF16 values matched that control. Across all
129,280 vocabulary rows, each math screen had zero differences in
661,913,600 normalized BF16 values, their FP8 codes and 20,684,800 scales.
All three table hashes agreed. Each unpadded table used 13,445,120 bytes,
with 104 more bytes for the runtime pad. Peak allocated growth during the
table screen was 109,423,616 bytes. Builds took 371, 377 and 388 ms.

| Local rows and output | Usual median µs, three screens | Math median µs, three screens |
|---|---:|---:|
| 1, FP8 | 44.91 / 42.74 / 40.99 | 20.42 / 20.01 / 19.38 |
| 512, FP8 | 349.80 / 220.71 / 229.45 | 150.42 / 136.33 / 142.18 |
| 4,656, BF16 and FP8 | 1,564.57 / 1,558.47 / 1,597.67 | 1,422.88 / 1,439.29 / 1,487.61 |

On one GB10 the 512-row graph replay used 7.49 and 7.88 mJ per call
for the usual path and 4.14 and 4.40 mJ for math. Each run used ABBA
order, 3 seconds per arm, 200 ms GPU power samples and the final two
seconds for averaging. These estimates omit host power and distributed
overlap. They apply only to this operator.

## Reproduction

The verified package tree was
`d7344e2240a6c8203d76682044e4f5f417a3ec4dbd2fe4a6a220f753c0dec365`.
The four ranks used image
`sha256:ee1818bb94fb284f9d7d289c7525f03af2c623a31187bfe299ca7f9dd5876d0c`,
built from `d4a963138572e1cfec17c9f56fdf0eb20b8d0019`.
The experiment initially pinned that image in its overlay. The measured
revision used the same package and image pins. The model inputs below are
read-only checkpoint shards 2 and 3. The corpus JSON contains the
`id`, `prompt_ids` and `output_ids` for each sequence.

```sh
E=experiments/2026-12-31-embedding-mix
P=$E/tp4-math.json
bin/spark doctor
bin/spark --cluster-config "$P" doctor
bin/spark --cluster-config "$P" build prepare
bin/spark --cluster-config "$P" build check
python3 -B -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$P" build image --apply
git diff --check
```

With the prepared sources or the installed package on the image's Python
path, run the three probes from the experiment folder. For the installed
tests, use the package directory.

```sh
python3 check_entry.py /shard2.safetensors /shard3.safetensors
python3 screen.py /shard2.safetensors /shard3.safetensors
python3 control.py /shard2.safetensors /shard3.safetensors /work/input/seq.json
python3 control.py /shard2.safetensors /shard3.safetensors --vocabulary
cd /opt/spark-ds41f/candidate/spark_ds41
python3 -m pytest -q -p no:cacheprovider --disable-warnings -rfs --tb=short \
    tests/kernels/test_deepseek_v41_tilelang_embedding_mix.py \
    tests/kernels/test_deepseek_v41_tilelang_embedding.py \
    tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/test_cluster_features.py
```

The first entry check failed when two TileLang source annotations competed.
Sharing one annotation with the cast fixed it. An initial test collection
lacked the pinned vLLM source on the Python path. With the path fixed, 21
focused tests passed. Host checks initially used a three-node map, then
caught mapped views going directly to the GPU and a missing release-test
registration. The corrected four-node setup, explicit clones and registered
test passed the host suite (1,400 total, two skips). Release selection
accounted for all 358 files, 258 in the gate and 100 excluded. The installed
image passed all 380 selected tests with 12 warnings. The first two screens
preceded the fixture clone change. The last used the checked revision.

## Four-rank serving

The variable for the final three-way comparison was just the first text
entry. The standard, math and FP32 control profiles all used the same
image, checkpoint, TP4 ring, context of 1,048,576, KV budget of 16.5 GiB
and text-only input path. Each ordinary start ran the following checks.

* Sonar `d430736ed3af6821bf131b711add441b155a8d68` scored the
  same 24 sequences before timing and all 256 afterwards. These
  continuations were greedy outputs from a previous build on this stack.
  The control already ranks the target first everywhere. A lower
  likelihood on these targets measures a change in behavior. It cannot
  settle general accuracy or reproduce a separate DeepSeek server.
* At lengths 64, 65, 255, 256, 257, 511, 512, 513, 1,025 and 2,049, use
  a cold prompt, a repeat with the same cache salt and another with
  a new salt. Compare twelve generated tokens, text, top-five log
  probabilities, finish reason and counts. Compare eight more prompts
  serially and concurrently in reverse order. Include two capability
  probes. After timing, use four fresh prompts each at 4,097 and 8,193
  tokens and repeat one at each size with the same salt.
* Run the default prompts at concurrency 1 and 8, fixed output length
  64, seed 41, closed loop, five seconds of warmup and five four-second
  measurement windows. The per-start intervals use the five windows.
  The intervals across starts use the paired differences and a Student
  multiplier of 12.706 for one degree of freedom. With only two starts
  per setting there is very little power to resolve a small change.
* The energy estimate divides the sum of the four mean GPU power
  readings by output tokens per second. Samples fall inside each
  measurement window and are spaced about 250 ms apart. This omits
  host power, power conversion losses, startup and table construction.
  Streaming timestamps are approximate.

### Fallback runs and dispatch checks

[Ten earlier starts](serving.json) all used the normal entry. At
`d4a96313857`, the vision runner supplied embeddings even for text.
At `ebd4074096d`, a zero image limit still allowed the KV consumer
to accept embeddings. All ten scored outputs shared digest
`1b0fb102725d3a1152f3f9e48ef18f334baed20474db096469b8ccb3d3d4ae11`
across 65,536 positions including the top five. Do not count these
timings as measurements of either lookup.

With CUDA profiling enabled, both the zero-limit control and its math
counterpart recorded 505 projection launches, 459 finalizations and
no embedding mix on each rank. All 4,096 scores on a deliberately
sensitive sequence set matched. The first attempt to collect those
IDs used a nested read-only bind, the second lacked the workspace
manager, and the third succeeded. Logging at `616ae4a5d30` confirmed
the table was present but the model received supplied embeddings.
A stricter buffer-origin experiment at `46760462f72` failed startup.
The runner reported that precomputed image inputs were enabled.
Neither diagnostic patch is part of the candidate.

The [matched profiles](trace-summary.json) at `6333dca6a3d` require
`--language-model-only`. The control still had 505 projections and
459 finalizations per rank. Both active profiles had four lookup
launches, 501 projections and 452 finalizations on **each** rank.
These counts come from a six-token generation and the first real
continuation, in separate profiling runs. On the deliberately sensitive
set, math changed 404 of 4,096 top choices relative to the control,
and the FP32 table changed 366. The stress set repeats IDs selected for
cast changes. It is intentionally unrepresentative.

### Active comparison

[Six independent starts](serving-active.json) ran math, standard,
standard, math, FP32 and FP32 in that order. The first two pairs reverse
their order. The FP32 starts are consecutive. The last two columns give
medians for cold prompts of each length through the first generated token.

| Setting | Output tok/s at 1 | At 8 | GPU J/token at 1 | At 8 | 4,097 ms | 8,193 ms |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 85.80 / 85.25 | 213.25 / 215.95 | 1.629 / 1.641 | 0.694 / 0.686 | 416 / 414 | 654 / 656 |
| Math | 86.65 / 86.35 | 215.20 / 215.10 | 1.609 / 1.619 | 0.688 / 0.691 | 412 / 413 | 651 / 657 |
| FP32 control | 84.20 / 84.20 | 214.75 / 213.80 | 1.656 / 1.657 | 0.690 / 0.693 | 416 / 421 | 661 / 659 |

At concurrency 1, math averaged 0.975 more output tokens/s, with
a paired 95% interval of [−0.613, +2.563]. At concurrency 8 it averaged
0.55 more [−17.24, +18.34]. Energy differences were −0.0213 J/token
[−0.0324, −0.0103] and −0.0012 [−0.0704, +0.0679]. These two pairs
do not establish a throughput gain or rule out a regression. The FP32
control trailed standard at concurrency 1 on both starts.

Each profile reproduced every generated identity and every scored row
including the top five across its two starts. Each start reproduced the
6,144 positions scored before timing in the later full pass. No differences
appeared on the same-salt, fresh-salt or concurrent comparisons. Every
warm prefix length hit, including 4,096 and 8,192 reported tokens on
the longer prompts. No cold prefix reported a hit. All 753 streaming
requests completed without failure. Available memory stayed at or above
12.42 GiB per rank, with no swap growth. Peak GPU temperature was 68 °C.
Thermal and power-limit counters did not increase. Workers printed nanobind
cleanup warnings at shutdown. These short runs do not establish
long-running memory stability.

| On 65,536 scores | Selected log probabilities changed | Mean absolute shift | 99th percentile | Largest shift | Top choice changed | Top-five ID rows changed | Greedy texts changed of 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard vs Math | 65,536 | 0.06306 | 0.5871 | 2.3839 | 3,232 | 38,726 | 26 |
| Standard vs FP32 control | 65,536 | 0.06374 | 0.5992 | 3.1479 | 3,279 | 38,789 | 32 |
| Math vs FP32 control | 65,536 | 0.06305 | 0.5948 | 2.9241 | 3,209 | 38,930 | 27 |

All 256 first target scores moved with math. Of the 3,232 changes of
top choice, 2,582 occurred where the standard top two were separated
by less than 0.5 natural log units. The median original gap was 0.225
for changes and 3.464 for agreements. There were also 150 changes with
a gap above 1. Differences reach beyond close calls.

Against the fixed FP32 first entry, math reduced mean absolute score
distance by 0.000688, winning on 129 sequences and losing on 127.
The [paired interval](fp32-distance.json) for math minus standard was
[−0.001598, +0.000222] using the 256 per-sequence means. Math had 70
fewer top-choice disagreements and 141 more top-five disagreements.
Both intervals also include zero. The first operator has a clear
accuracy result. These measurements do not establish which path gives
better full-model answers.

Perplexity was 1.28049 for the original path, 1.30554 for math and
1.30613 for the FP32 control. The latter two agree closely in average
loss but disagree on 3,209 top choices. Never use a similar average
to claim identical score vectors. None of these measurements compares
the full model to a separate DeepSeek server.

### Which calculation moved the scores

[Component checks](components.json) used a separate diagnostic commit
`65054124a32`, with its committed model file mounted read-only over
the installed file on all four ranks. Each step ran both producers on
the same residual. We selected either the new coefficients, the new
normalized tensor together with its MXFP8 view, or neither. No timing
from these three starts is used. Each rank logged its selection. The
diagnostic code stays off the candidate branch.

| Output used in the ordinary forward pass | Selected scores changed vs standard | Mean absolute shift | Top choice changed |
|---|---:|---:|---:|
| Original coefficients and normalization | 0 | 0 | 0 |
| New coefficients alone | 65,536 | 0.06290 | 3,218 |
| New normalization alone | 13,028 | 0.01088 | 572 |
| Both new | 65,536 | 0.06306 | 3,232 |

The coefficient calculation alone changed the first target score of
all 256 sequences. The initial selector still picks the first stream.
The change enters through the weights combining the streams after
attention. The normalization change instead affects the input of the
first attention projection. Only 24 corpus IDs changed the FP8 codes
or scales. In 85 sequences the first such ID lay before a scored
position. Exactly 13,028 scores were downstream, including the first
prediction that consumed that ID. They were exactly the scores changed
by swapping normalization alone. No earlier score changed. The coefficients alone reproduced all
52,508 unaffected rows of the full math result, including the top five. The two
effects interact through later layers, so the counts cannot be added.

Each diagnostic start used the same text overlay with
`SPARK_ENTRY_COMPONENT` set to `coefficients`, `normalization` or
`neither`, and the same commands as below with
`python3 -B "$R/client_comp.py" http://127.0.0.1:8000 "$T" "$D"`.
The full pass used the same `behaviour.score` call as the serving runs.

### Validation record

The final three profiles and the deployment recipe passed `bin/spark doctor`. The unqualified profile warning is expected for an experiment.
The prepared build passed `build check`. Host discovery ran 1,401
tests with two skips. The release selector still accounted for 358 files.
The companion sparse-attention check passed 32 tests. It reported a
compiler warning about reading the accumulator before a write in a
separate sparse kernel. The primary kernel suite is listed above. No
diagnostic mount, profiler, GPU counter or custom-input exception is
present in the final profiles.

### Serving commands

The private controller supplied the four-node map, loopback listener,
reservation and isolated checkout and cache directories. The checked
profiles were the base of each local overlay. After distributing the
same image and synchronizing the published revision on all four ranks,
each start used the following commands. `P` names the local overlay for
the chosen profile, `T` the start ID, `R` the controller directory and
`D` a new, empty results directory. The private controller also sampled
temperature and free memory and stopped each group on failure.

```sh
bin/spark --cluster-config "$P" cluster sync
bin/spark --cluster-config "$P" cluster sync --apply
bin/spark --cluster-config "$P" cluster start
bin/spark --cluster-config "$P" cluster start --apply
python3 -B "$R/e2e.py" http://127.0.0.1:8000 "$T" "$D"
bin/spark --cluster-config "$P" cluster stop --remove
bin/spark --cluster-config "$P" cluster stop --remove --apply
```

For the trace, enable the CUDA activity profiler and substitute
`python3 -B "$R/trace_client.py" http://127.0.0.1:8000 "$T" "$D"`.
Record only the last generation and scoring request between the start
and stop profiling endpoints. The ordinary runs used no profiler.
The checks used the following Sonar calls with the pinned client.
Use the full corpus above in `seq.json` and the model ID returned
by the server.

```python
import json
from sonar import behaviour, load, prompts, report

url = "http://127.0.0.1:8000"
model = "deepseek-v4.1-flash"
with open("seq.json") as source:
    seq = json.load(source)
assert behaviour.corpus_digest(seq) == (
    "edcd1f66a2b7303ab4ca1431f0e34aaedd6ceda9b5acf835b377f86a49b7dc30"
)
for length in (1, 24):
    sample = behaviour.score(url, model, seq[:length], top=5, concurrency=4)
    assert not any(s.get("error") for s in sample)
for n in (1, 8):
    spec = load.Load(mode="closed", concurrency=n, warmup_s=5, duration_s=20,
                     batches=5, max_tokens=64, fixed_length=True, seed=41)
    raw = load.run(url, model, prompts.load("default"), spec, vllm=False, extra_body={})
    print(report.summarize(raw))
full = behaviour.score(url, model, seq, top=5, concurrency=4)
assert not any(s.get("error") for s in full)
assert sum(len(s["logprob"]) for s in full) == 65536
```

### Decision

Keep the standard first projection. Math matched the rounded FP64
coefficient calculation across the vocabulary. That gain did not
consistently improve end-to-end log probabilities on independent
continuations. The [matched starts](#active-comparison) also left the
speed difference unresolved. The lookup changed 26 of 48 greedy
responses and required an unmodified text embedding on every row.

Remove both lookup implementations, their serving controls and the
text-only comparison profiles. The candidate package, runtime tests,
recipe and image pins return to the exact trees used before the
experiment at `180101ae333`. The measurements above remain tied to the
original builds.
