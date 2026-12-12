# Testing context length and numerical sensitivity

Base `cbf64c4bb55dfcae5355108a76a4b51f26f946af`, candidate 82 r17.
All checks here are external release diagnostics. Nothing in the regular
server imports these scripts or collects data for them.

Use [fixed positions](README.md#fixed-positions) for matched reference
scores. Use the register below to check retrieval up to the profile
limit without returning a million prompt scores. The CPU controls
isolate individual arithmetic changes. Neither control substitutes
for running the model and checking its answers.

## Context sweep

Run from the root of a clean checkout on the head. Plans require no
model, private inputs, tokenizer installation or live service.

```sh
umask 077
E=experiments/2026-12-12-c82-fidelity
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
P=$HOME/projects/spark-ds41f
mkdir -p "$P/results/private"
D=$(mktemp -d "$P/results/private/context.XXXXXXXX")
tag=$(git rev-parse --short=11 HEAD)
for profile in tp3-triangle-4k tp4; do
    python3 -I "$E/context_checks.py" plan "$C/$profile.json" > "$D/$tag-$profile-plan.json"
done
```

The resolved `--max-model-len` includes the response. For each power
of two from 32,768 up to the limit, use visible prefixes of length
n−1, n and n+1 where a completion still fits. At the limit use n−1.
The [14-position packet](README.md) covers the earlier selection
thresholds and recorded failures.

| Profile | Total limit | Last one-token prompt | Last two-token prompt | Lengths | Queries | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TP1, TP2, 4 KiB TP3 | 262,144 | 262,143 | 262,142 | 10 | 30 | 90 |
| Remaining candidate profiles | 1,048,576 | 1,048,575 | 1,048,574 | 16 | 48 | 144 |

Each register contains unique four-word keys with deterministic A–D
labels. The early, middle and late questions have different correct
letters. Within each length triplet each question retains its records,
key and answer. Only the number of blank lines before the question
changes. At 1,048,576 the source letters are at zero-based positions
148, 524,300 and 1,048,316. At 262,144 they are at 148, 131,076 and 261,876.
The model is free to generate any token. Asking for the four label
scores does not constrain generation.

1. Supply the entire prompt ending in `Answer:` and ask for one token.
2. Repeat that request. Record cache hits when supplied. Prefix sharing
   can affect either call, so the first call need not be cold.
3. End the prompt at `Answer` and ask for two tokens. Compare the final
   token and its scores only if generation supplied the same colon.
   Otherwise flag a different prefix. This exercises a continuation
   under the serving scheduler, which can use speculation.

The client checks the complete returned prompt, token counts, label
scores and generated token. It records the target log probability minus
the highest competing letter's log probability in nats. A positive
margin alone cannot pass the test because another token can win.
Reports separate wrong answers, prefix mismatches, changes on repeat
and differences at the same position during continuation.

Use the following only inside an authorized window after the coordinated
start of the named candidate. The client runs the live doctor and uses
the [pinned Sonar setup](../2026-12-12-c82-r14/README.md). Keep the two
records from distinct runs. Compare one change at a time with the same
limit and prompt digests.

```sh
python3 -I "$E/context_checks.py" served "$C/tp4.json" "$D/$tag-context.json"
# After a second collection, set PREVIOUS to the first file.
python3 -I "$E/context_checks.py" compare "$PREVIOUS" "$D/$tag-context.json"
```

Exit 1 flags an incorrect answer, changed prefix or any repeat or
continuation drift on the current run. Exit 2 means invalid evidence.
Inspect the individual score deltas even when choices agree. A missed
lookup can reflect task difficulty. A repeat difference on the same
history merits investigation before attributing a miss to the model.
These synthetic records cannot establish accuracy on natural documents.

## CPU controls on the shipped weights

Prepare the packet and use the variables in the [offline procedure](README.md#verification-on-dgx1).
The container reads the pinned index and four files from the original
snapshot. It needs no converted model. The index hash checks the file
map. It does not authenticate the weights independently of the snapshot.

```sh
set -euC
for label in components repeat; do
    test ! -e "$HOME/spark-hold.json"
    awk '/^MemAvailable:/{print "MemAvailable before", $2, "KiB"; if ($2<12582912) exit 1}' /proc/meminfo
    set --
    for n in 00002 00003 00023 00027; do
     file="model-$n-of-00048.safetensors"
     set -- "$@" --mount "type=bind,src=$(readlink -f "$SNAP/$file"),dst=/weights/$file,readonly"
    done
    docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=4g --memory-swap=4g \
     -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
     -v "$W/$E":/probe:ro -v "$D/$tag-inputs.json":/cases.json:ro \
     -v "$SNAP/model.safetensors.index.json":/weights/model.safetensors.index.json:ro "$@" \
     -w /tmp --entrypoint python3 sha256:ddad353cb2bdbb083c51745d06ba84302e4fef5e727f851bb31420069583cfa5 -I /probe/component_checks.py /weights /cases.json \
     >"$D/$tag-$label.json" 2>"$D/$tag-$label.stderr" || { tail -16 "$D/$tag-$label.stderr" | cut -c1-173; exit 1; }
    awk '/^MemAvailable:/{print "MemAvailable after", $2, "KiB"}' /proc/meminfo
done
cmp "$D/$tag-components.json" "$D/$tag-repeat.json"
git diff --check cbf64c4bb55..HEAD
```

Each of the 14 rows uses the normalized embedding of the final visible
token as a stimulus. Real intermediate hidden states are unknown.
A second gate check uses the first 1,024 distinct visible token IDs in
packet order. All comparisons within an operation hold its inputs fixed.

- **Layer 0 router.** Splitting the FP32 dot into four sums changed zero
  expert sets in 1,024 rows. Rounding FP32 logits to BF16 before selection
  changed 10 sets. Removing the selection bias as a control changed 204.
  Neither arithmetic change switched any of the original 14 rows.
- **Routed experts.** Freeze all six expert IDs and weights, unpack E2M1
  with a scale per 32 values and reconstruct MXFP8 activations. Skipping
  the BF16 activation round changed 6,111 of 193,536 reconstructed values.
  Changing only the FP32 down-projection sum order changed 3 of 430,080
  final BF16 elements. Rounding each of four width partials changed
  167,643 of 430,080. Rounding rank sums before the final fold changed
  26,535 of 71,680. Shared experts and residuals are outside this check.
- **Layer 20 and 24 attention.** Use real head weights with deterministic
  FP4-representable synthetic queries and keys. Compare one FP32 sum
  rounded to BF16 with four groups of eight heads rounded before folding.
  Keep the newest block of eight even when incomplete. Break ties by
  position and count strictly worse replacements separately. Isolate
  changes to the candidate pool from changes to the consumer's ranking.

At 16,384 visible positions all candidates remain eligible. At 16,385,
changing only the source pool changed one downstream selection across
14 queries. One fixed query also ran across the full ladder, including
the last storage slot. At 1,048,575 visible positions, five of the
source's 512 positions changed, including a strict exchange. Changing
only the source pool replaced four downstream positions. Changing only
the downstream sum replaced three, all tied under the original ranking.
This experiment does not model the exact GPU reduction order. It
identifies sensitive operations without establishing a serving bug.

[The five reduction paths in r20](BOUNDARIES.md) distinguish these
sensitivity controls from operations in the actual serving code.
[The TP4 replay](SUMS.md) tests three rounding boundaries together.

## Verification record

- `e8a1b98da58` passed both offline doctors, 14 host checks and the
  synthetic adapter. The router self-test required exactly 0.25 after
  FP32 normalization. Equal values were 0.2499999850988388.
  `55597af220e` verifies exact relative equality under opposite bias
  orderings and allows one FP32 epsilon of relative normalization error.
  The component checks then passed.
- `c385e75933a` passed the larger gate and long attention controls.
  `b3cd7c33fc7` passed 18 focused tests and both context plans. The pinned
  tokenizer and r17 completion schema accepted all three depths at
  both limits. `7a7c78b9c9f` also checked two-token continuations.
  Its 1,041 host tests passed. Two CPU component runs matched byte for
  byte and agreed with `c385e75933a`. Host MemAvailable before and after
  was 18,544,576 and 18,116,288 KiB, then 18,128,000 and 17,926,976 KiB.
  These readings include other host activity.
- `ab4985a3ef9` made missing or unstable controls visible even when the
  top choice agrees with the reference. Both doctors, all 19 focused tests,
  1,042 host tests, 14 synthetic adapter comparisons and both context
  plans passed. Both one-token and two-token request shapes passed the
  CPU schema check for all three depths at each maximum. The two
  component reports were identical to the earlier extended run.
  MemAvailable was 18,509,760 and 18,033,664 KiB, then 18,032,448 and
  18,145,344 KiB. The CPU container reports no CUDA runtime as expected.

The plans and arithmetic checks ran on DGX1 in an isolated checkout.
[Prompt replay](REPLAY.md) records the subsequent TP4 ring GPU sweep
and the corrected schema check in the candidate environment. The full
1017 reference on the same histories remains outstanding.
