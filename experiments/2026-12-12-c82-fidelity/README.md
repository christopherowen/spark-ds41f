# Candidate 82 fixed-position fidelity and answer replay

Base `d9b886c45b8b3cd79508f710b946e454ea6cc0c9`. This is a release diagnostic.
The standard profiles have no probe imports, diagnostic mounts or tracing work.
The separate TP4 profile for isolating prefill drift mounts the two trace files.
Use the same 1017 weights and token histories when comparing arithmetic.
Keep the Apple task files, token IDs, model outputs and scores private.
RIPAL reports use positions, counts and score changes. The register
answer report prints mismatches on the synthetic lookup exercise.

The [context and component checks](NUMERICS.md) cover the final prediction
at 262,144 or 1,048,576 tokens, depending on the profile. A context plan
needs only the checkout. The arithmetic controls use four checkpoint files.

## Repeatable Flash benchmark

[Run both frozen suites or audit the saved results](FLASH.md) without
another provider request. The 32 short prompts cover 512 to 20,480
tokens. A shared record prefix extends the test from 32,768 to
1,048,576 positions. The report checks fixed-token probabilities,
next-token scoring, repeatability and lookup accuracy separately.

[Check answers independently of the provider](ANSWERS.md). The
register and arithmetic tests derive the required answers from the
original inputs. The projection audit compares the same checkpoint
activations against FP64 at every layer. The suffix test checks that
later tokens leave earlier predictions unchanged.

[Score all eight accumulation settings](NATIVE.md) on the same
72 questions and compare fixed-input expert sums against FP64.
The full-width control must match the independent single-request run.

[Check the same settings on real TP4](SUMS.md) with pinned RIPAL tool
submissions, all 48 final histories and the persistent reversal errors.
[Trace five FP32 reductions](BOUNDARIES.md) and test the remaining
casts before sparse selection and normalization against FP64.
[Compare all five boundaries together](FIVE.md) with two boots
and the 48-request check. This branch preserves the research tools.
The release candidate contains the verified serving changes and
their regression tests.

## Prompt replay

[Verification and reproducible commands](REPLAY.md) cover the effect of
the prompt replay budget on incremental generation, fresh prompts and
cache hits. `path_sweep.py` compares the same generated prefixes on all
three paths. `retrieval.py` checks the stored answer and its neighbors
when a register query misses. `mixed_replay.py` checks the three aliases
across concurrent requests and prefix reuse. `repeat_prefill.py` repeats
a 2,560-token cold prompt. `compare_replay.py` reads both boots offline,
checks the same profile and exact histories, and reports score differences
and cache hits that leave too little replay history. The clients require a
reserved window and the matching profile when contacting a live server.

## Start with the failures we already have

Run the following on the head in a clean checkout. In this section only the
explicit `served` command contacts an inference API. All output files must
be new. These paths point at the [recorded inputs and runs](../2026-12-12-c82-r16/README.md).

```sh
umask 077
set -C
E=experiments/2026-12-12-c82-fidelity
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
P=$HOME/projects/spark-ds41f
B=$P/results/private/c82-r14
T=$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json
RSI=$HOME/spark-lab/apple-rsi-src/support_deepseek_v41_flash_4xb200_vllm/tests/hidden/fidelity.json
mkdir -p "$P/results/private"
D=$(mktemp -d "$P/results/private/fidelity.XXXXXXXX")
tag=$(git rev-parse --short=11 HEAD)
python3 -I "$E/fidelity.py" prepare "$RSI" "$B/base/loan.json" "$D/$tag-inputs.json"
for arm in r16-r16 r16-act r16-wo4; do
    code=0
    python3 -I "$E/replay.py" "$T" "$B/base" "$B/$arm" > "$D/$tag-$arm.json" || code=$?
    echo "$arm status $code"
    test "$code" -le 1 || exit "$code"
done
```

For a new arm, run the recorded r14 `study.py ced` and `study.py loan`
commands with the same new label during an authorized window. Use that
directory as the last argument to `replay.py`. It checks the stock model,
pinned prompt hashes, lengths, greedy scores, tool identity, argument
fields and answer. Only the common output prefix contributes to the
score comparison. The first different token is zero-based. The report
separates exact answers from repeatability. Exit 1 means at least one
new answer failed. Exit 2 means invalid evidence. A failed validation invalidates the run. Keep its failure record.

| Recorded arm | Loan | First loan difference | Exact transformations | Word edits on tasks 1, 4, 8, 9, 12, 13, 16 | Task 16 matches only the other rule |
| --- | --- | ---: | ---: | --- | ---: |
| Standard r16 | repetition | none | 2/7 | 0, 2, 9, 0, 9, 2, 192 | 186 |
| Routed activation | correct | 11 | 1/7 | 0, 8, 4, 1, 10, 3, 20 | 3 |
| Routed activation and attention | correct | 51 | 1/7 | 0, 3, 6, 1, 12, 3, 24 | 4 |

All three replays exit 1. The standard run repeated all eight r14
token sequences. Task 4 had only two word edits despite 117 positional
misses. Task 16 often matched the vowel removal requested on task 13.
Task 15 used Pig Latin. The alternative rule count
uses positions and excludes words that also match the requested rule.
The exact answer check is unchanged. Word edits are the minimum number
of insertions, deletions and substitutions. Both arithmetic changes
improved some cases and broke task 9. Neither belongs in the standard
recipe on this evidence.

## Fixed positions

The packet contains just the pinned input IDs through the selected token.
The first three positions come from [October's RSI cases](../2026-10-18-apple-rsi/README.md).
The recorded RSI log probabilities use `dba1be0a`. They are never imported.
Three positions use the standard guarded loan with 133 prompt tokens.
Its final 132 tokens repeat an eleven-token pattern twelve times.
Eight additional positions on the same RSI code sequence straddle the
first index cutoffs. With a visible prefix of length p, row p−1 predicts
the zero-based token p.

| Probe | Zero-based token in full input | Reason |
| --- | ---: | --- |
| code-20480-0 | 1340 | Historical outlier |
| math-8192-0 | 6222 | Historical outlier |
| code-8192-1 | 7197 | Historical outlier |
| loan-11 | 144 | First activation change |
| loan-51 | 184 | First combined precision change |
| loan-15977 | 16110 | Start of the final repetition |
| code-20480-0 | 512, 513 | First selection among more than 512 keys at 1:1 |
| code-20480-0 | 1025, 1026 | Same at 2:1, using complete compressed keys |
| code-20480-0 | 16384, 16385 | First eviction from 2048 blocks of eight |
| code-20480-0 | 16392, 16393 | Newest retained block fills, then a new one starts |

Compare one position at a time under a fixed history. The reference
passes IDs before the target to DeepSeek's Transformer. The API accepts
the target as the last prompt token and returns its probability given the
preceding tokens. The extra generated token is ignored. Every input
digest includes the target. An incorrect prefix, checkpoint, missing rank,
misaligned score or incomplete case set invalidates the comparison.
These 14 positions cannot estimate whole-model divergence. For each,
`served` issues five requests in order. It scores the target, asks for
ordinary greedy generation on the preceding tokens, scores the target
again with two different 33-token suffixes, then repeats the original
request. The ordinary answer must match the teacher's top choice, which
may differ from the target. For every scored request the reader checks
the original position, even when more tokens follow it.

The 70-request run records differences under repetition, a longer
prompt and changed suffix content at equal length. An unchanged prefix
should have the same causal prediction. Arithmetic can vary with batch
shape. Inspect the size of any changes and the gap between the top two
choices before attributing one to a masking bug. Exit 1 flags any score
or choice change. The output is preserved. Exit 2 means invalid evidence.

## Collect matched scores

Use an isolated reference environment with the pinned DeepSeek inference
dependencies and enough accelerator memory for its converted weights.
Conversion and inference below are the procedure for a future reference
run. Neither was run on the serving cluster for this record. Keep the
reference separate from production. Use a fresh directory for conversion
and record the source only after the conversion succeeds.

```sh
set -eu
rev=1bae0e1088993b9b82de08f59de5be5a34e42170
SNAP=$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/$rev
MP=8
SHARDS=$D/1017-mp$MP
mkdir "$SHARDS"
printf '%s  %s\n' 035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76 "$SNAP/inference/convert.py" | sha256sum -c -
python3 "$SNAP/inference/convert.py" --hf-ckpt-path "$SNAP" --save-path "$SHARDS" \
    --model-parallel "$MP" --expert-dtype fp4 --tokenizer-path "$SNAP"
printf '{"revision":"%s","mp":%s,"expert_dtype":"fp4"}\n' "$rev" "$MP" > "$SHARDS/conversion.json"
torchrun --standalone --nproc-per-node "$MP" "$E/reference.py" \
    "$SNAP" "$SHARDS" "$D/$tag-inputs.json" "$D/$tag-reference.json"
```

This example uses one eight-GPU reference host. Use the actual reference
group's process count when converting. The receipt records the conversion
source and rank count. It cannot authenticate independently supplied
shards. Source hashes, tokenizer, receipt, rank layout and tokens are
checked before scoring. Preserve the environment and conversion logs.
Only rank zero needs the private packet. The reference script has no
role in the serving process.

On the head in an authorized window, after the normal coordinated start
of the intended candidate, use the matching profile and pinned Sonar.
Use the same packet for both sides.

```sh
python3 -I "$E/fidelity.py" served "$D/$tag-inputs.json" "$C/tp4.json" "$D/$tag-served.json"
python3 -I "$E/fidelity.py" compare "$D/$tag-reference.json" "$D/$tag-served.json"
```

The comparison reports candidate minus reference log probability of the
fixed token in nats, each side's gap between ranks one and two, and
whether the most likely token changed. Exit 1 flags a top choice change
or a failed control. Exit 0 means all 14 choices agree and the controls
were stable. It does not certify
numerical equivalence. Inspect the score deltas even when choices agree.
For a repeated difference, use that fixed prefix to compare the layer
outputs and expert or attention selections. For sampling changes retain
the [separate distribution controls](../2026-12-12-dead-row-bisect/README.md).

## Initial offline verification on DGX1

The published branch was checked in a disposable worktree with the
example default map and the node-local site and ring maps. The private
records directory was outside that worktree. Only host code changed.
No image build, GPU job, live inference, production change or performance
comparison was made.

- At `eff6e06943e` the first candidate doctor lacked a ring map. The
  example map fixed that check. The initial mock lacked a URL and failed
  one of ten tests. All six pinned prefixes and the DeepSeek source
  hashes passed. The archived replay gave the table above.
- An archived two-entry prompt row contained ranks 1 and 124. At
  `c61aa2a2fcf` the reader correctly rejected three saved single-alternative
  responses. The ten tests passed. The first adapter invocation mounted
  the scripts at insufficient depth for repository discovery. Preserving
  the repository layout fixed it. The standalone adapter now needs no
  checkout path. All six cases agreed using synthetic CPU scores.
- The example ring map caused three historical lab plan failures in
  1,033 tests. With the local site and ring settings, the ten plan tests
  and all 1,033 host tests passed. The final suite adds a tool completion
  check. It also checks the resolved profile identity in the capture.

Run the current offline checks in the isolated checkout after preparing
the 14-position packet. The adapter container has no network or GPU. It
checks the pinned tokenizer and the installed completion request schema
at both context limits with synthetic responses.

```sh
W=$PWD
SNAP=$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
python3 -I tests/test_candidate_fidelity.py
python3 -m unittest discover -s tests -p "test_*.py"
git diff --check d9b886c45b8..HEAD
docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=5g \
 -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
 -v "$SNAP/tokenizer.json":/tokenizer.json:ro -v "$W/$E":/probe:ro -v "$D/$tag-inputs.json":/cases.json:ro \
 -w /tmp --entrypoint python3 sha256:ddad353cb2bdbb083c51745d06ba84302e4fef5e727f851bb31420069583cfa5 -P /probe/check_adapter.py /cases.json /tokenizer.json
```
