# Frozen Flash 1017 fidelity test

Use the saved reference to check repeatability, likelihood on a fixed
history and long-context lookup accuracy. All three are separate checks.
The two suites use original synthetic prompts and one saved response per
prompt. They follow the scoring approach of the RSI task. They have
different prompts, suffixes and a different checkpoint. They cannot
certify a result on that task or replace an independent forward pass on
the exact same token IDs. Nothing in normal serving imports these clients.

For a same-temperature comparison, see the [two greedy runs](#matched-temperature-zero-accuracy-and-repeatability).
For an independent check, use the [answer tests](ANSWERS.md).
The report separates repeatability, wrong answers from each engine
and differences in likelihood on the frozen histories. Matching a
provider sample cannot certify a correct answer.

## Rerun without provider charges

The private v1 directory contains `reference/` and `register/`. Both contain
a manifest and one file per sample. Only the two public layouts, generators,
scorers and integrity hashes belong in Git. For the recorded TP4 run,
`r20/` contains `short/`, `short-repeat/`, `direct.json`, `long/`,
`long-repeat/` and `long-direct.json`. The standalone audit needs
only these directories, a checkout and Python 3.11 or later. Run from the repository root.

```sh
umask 077
E=experiments/2026-12-12-c82-fidelity
P=$HOME/projects/spark-ds41f
V=$P/results/private/c82-rsi-1017/v1
python3 -I "$E/rsi_benchmark.py" report "$V" "$V/r20"
```

For another measurement, use a reserved, healthy, coordinated candidate
deployment and the matching profile on the head. Keep the reservation
heartbeat running throughout both passes. A full measurement can exceed
the 15-minute watchdog interval. The benchmark never acquires or
renews a lease. Pick a fresh output path.
The only network requests made by the scorers are to the local deployment
and its live checks. They use the pinned Sonar client. They require no
API key. This single command checks the references, runs each suite twice
and checks the worst discrepancy in each sample separately.

```sh
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
profile=$C/tp4.json
SNAP=$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
run=$V/$(git rev-parse --short=11 HEAD)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -u -I "$E/rsi_benchmark.py" run "$V" "$SNAP/tokenizer.json" "$profile" "$run"
```

Exit 0 means the repeats, direct scores, direct letter checks, short
median screens and every local lookup passed. Exit 1 preserves a quality
failure and its evidence.
Exit 2 means the run or evidence is invalid. Inspect the error and keep
partial results separately. The recorded run exits 1 because of wrong
lookup answers. Smaller profiles run all lengths through their own
advertised maximum. Compare profiles at their common lengths only.
Always check the scored token counts and the image and effective replay
length in each summary. `commit` is the client revision when running from
a separate test checkout.

## What stays fixed

The 2026-12-12 [model and price table](https://api-docs.deepseek.com/quick_start/pricing/)
mapped `deepseek-flash` to DeepSeek-V4.1-Flash-1017. The
[chat API](https://api-docs.deepseek.com/api/create-chat-completion/)
defaults to temperature one. We explicitly set it to one, disable
thinking, use top-p one and collect at most 128 tokens per request.
The temperature-zero pilot returned zero on selected tokens and
−9999 on alternatives. Those values cannot measure the underlying
distribution. A temperature-one pilot returned usable scores. Save
each chosen token's bytes and log probability. An API seed is unnecessary
for playback. Drawing another response changes the experiment.

The generator pins the tokenizer, exact text, prompt token count and a
digest of every input ID including chat markers. The local chat request
must reproduce those IDs. Map each returned token's raw bytes independently
to the pinned byte-level vocabulary. Re-tokenizing concatenated text can
silently change the history. Provider input counts matched on all 38
requests. The provider does not expose the internal input IDs or all logits.

For each of 128 saved tokens score the local probability of that exact
token after the same preceding tokens. Use natural logs. With
`d = logp_hosted - logp_local`, record `k3 = expm1(d) - d`. Report the
mean per sequence, then the median of eight sequences in each short band.
Keep the worst sequence and position as well. This score depends on the
chosen direction and the sampling distribution. A small median can
coexist with large individual errors. The four historical thresholds are
for orientation on the short suite. There is no borrowed cutoff for the
long register.

The short set has two prompts each for prose, arithmetic, programming
and structured output per length. Each supplied prompt has exactly
128 fewer tokens than the band size. The short check reads the score
at each supplied target position and ignores the extra generated token.
The independent check removes the worst target and the entire suffix,
requests its score explicitly at the next generation step and compares
the winner and both scores.

Each larger register extends the smaller one's record prefix. The
questions ask for the middle, an early and a late record followed by
queries spaced across the register. Grade the first 25 complete lines
in order against the deterministic stored letters. Give no partial
credit. There are 33 requested records so a 128-token continuation
contains enough material. Separately score all 128 saved tokens with
the first 127 supplied and the last token requested explicitly as the
next token. The largest call uses 1,048,575 input positions and one
output position. There is no truncation, bonus beyond the limit or
extrapolation from a shorter length.

## TP4 ring observations

The standard [r20 deployment](REPLAY.md) used 64 KiB pages and a
2,560-token replay on its second boot. Results are private release
checks on candidate `a73826ba791`. Controls and sampled responses
stay in private storage. All 4,096 short rows, including the runner-up
scores, matched exactly across the two passes. Rechecking the largest
difference in each of 32 sequences with only the preceding history
produced identical local winners, target scores and winner scores.

| Total tokens | Sequences | Scored tokens | Median k3 | Worst sequence mean | Historical screen |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 8 | 1,024 | 0.008938 | 0.439471 | 0.121 |
| 2,048 | 8 | 1,024 | 0.006301 | 0.144198 | 0.103 |
| 8,192 | 8 | 1,024 | 0.008292 | 0.126390 | 0.120 |
| 20,480 | 8 | 1,024 | 0.006967 | 0.242057 | 0.090 |

At zero-based position 465 in `prose-512-0`, the target log probability
was −1.368266 hosted and −5.227791 local. At position 20,370 in
`math-20480-0`, the scores were −2.273387 and −5.619394. Both local
scores reproduced exactly in the direct check. The gap persists without
prompt scoring. The source of the cross-implementation differences
remains open.

| Total tokens | Mean k3 | Worst position | Local greedy / 25 | Hosted draw / 25 | Both missed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0.006222 | 32,643 | 25 | 23 | 0 |
| 65,536 | 0.000196 | 65,411 | 25 | 25 | 0 |
| 131,072 | 0.002252 | 130,977 | 23 | 22 | 1 |
| 262,144 | 0.064116 | 262,124 | 22 | 18 | 3 |
| 524,288 | 0.038635 | 524,243 | 12 | 7 | 11 |
| 1,048,576 | 0.012738 | 1,048,461 | 10 | 12 | 8 |

Both long passes produced identical answer hashes and identical
log probabilities at all 768 saved positions. Both exited 1.
The local greedy requests got 117 of 150 exact lines. The saved
temperature-one draw got 107. All 150 scored hosted lines named
the correct record ID in the requested order. Each of the 43
misses was a different letter from the stored one. Both answers
missed 23 of the same records. The decoding settings differ, the
prompts overlap and the later answers depend on previous tokens.
These counts give no statistical ranking of the two implementations.

The earlier [single-record check](REPLAY.md) got all three positions
at maximum context right. This test asks for many records at once
and has a different format. It shows an accuracy failure that the
single-record check would miss. The most divergent position in every
length here was an answer letter. Asking for all four letter scores on
just the preceding history separates a scoring-path difference from
a retrieval error. After the first differing answer this fixed history
can differ from the history of the local greedy request.

All six direct queries reproduced the local target log probability
exactly. All hit the cache and left 2,691 to 2,796 prompt tokens to
replay. At three positions the local winner on the fixed history was
wrong. The two probability columns below refer to the **same hosted
token**, conditional on the saved earlier tokens. A probability above
one half makes the sampled letter the unique most likely letter on the
hosted side for these positions.

| Total tokens | Stored | Local winner | Hosted token | Hosted probability | Local probability |
| ---: | --- | --- | --- | ---: | ---: |
| 32,768 | C | C | D | 0.67656 | 0.24044 |
| 65,536 | C | C | C | 0.97736 | 0.78869 |
| 131,072 | A | A | A | 0.54695 | 0.93412 |
| 262,144 | C | D | C | 0.94021 | 0.11779 |
| 524,288 | D | B | C | 0.58090 | 0.12455 |
| 1,048,576 | A | D | A | 0.74932 | 0.30849 |

The 262,124 position is a strong case for an independent checkpoint
comparison. The hosted model assigned most of its probability to the
correct letter. The candidate consistently favored another. Conversely
at 32,643 the hosted model favored an incorrect letter. These were
selected for their largest score differences. They do not estimate the
error rate on unseen requests. Neither run exposes the hosted engine's
internal arithmetic or selected attention rows. The data locate a
disagreement without identifying a kernel to change. The offline audit
at `65606b4ba06` returned 1 and preserved these failures. No correction
was applied to generated answers or to the grading rule.

Before restoration, the four ranks had 14,009,472, 16,815,040,
16,882,432 and 16,593,856 KiB of available memory. All four logs
were clear of tracebacks, compilation failures, CUDA errors and
numerical corruption.

## Matched temperature-zero accuracy and repeatability

The original 117 versus 107 comparison mixed decoding settings. To
control for that difference, we reissued the six identical register
prompts twice with `deepseek-flash`, thinking disabled, temperature zero,
top-p one, logprobs disabled and a 128-token cap. The pre-existing local
runs already used greedy decoding with seed zero. The same 25 complete
lines per prompt are graded against the register. No substitutions,
retries or selection between repeats. These are private release checks.

| Total tokens | Local first | Local repeat | Hosted first | Hosted repeat | Hosted lines changed | Grades changed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 25 | 25 | 24 | 25 | 1 | 1 |
| 65,536 | 25 | 25 | 25 | 25 | 0 | 0 |
| 131,072 | 23 | 23 | 22 | 22 | 0 | 0 |
| 262,144 | 22 | 22 | 22 | 23 | 1 | 1 |
| 524,288 | 12 | 12 | 12 | 11 | 5 | 1 |
| 1,048,576 | 10 | 10 | 12 | 10 | 8 | 4 |
| Total | 117 | 117 | 117 | 116 | 15 | 7 |

The local answer hashes repeated at every length. Only two of six
hosted responses repeated byte for byte. Of 15 changed lines, eight
changed from one wrong letter to another. The reported backend
fingerprint matched across both hosted runs. Local and hosted
missed 26 of the same records on the first pass and 28 on the
repeat. The longer prompts do not show a consistent winner. These six overlapping prompts cannot establish an overall
accuracy ranking. Later letter predictions can depend on earlier
mistakes. In particular, the rows selected for the largest likelihood
differences in the original comparison do not represent a length band.

At 32,768 the first requested record is R003243, whose stored letter
is C. The hosted temperature-zero answer began with D and then C on
repeat. This occurs before any earlier answer could affect the choice.
Four additional requests at temperature one returned the following
probabilities before drawing that letter. All four had the exact
same preceding token bytes (`R`, `003`, `243`), prompt digest, input
length, reported backend fingerprint and cache hit count of 32,384.
The scores come from the five alternatives, independently of the
sampled token.

| Request | P(=C) | P(=D) |
| ---: | ---: | ---: |
| 1 | 0.64786 | 0.26392 |
| 2 | 0.01401 | 0.98297 |
| 3 | 0.68661 | 0.22798 |
| 4 | 0.01655 | 0.98273 |

The reported probabilities themselves changed, including the most
likely assignment. A sampling seed alone cannot ensure exact replay
when those probabilities vary. The [chat API](https://api-docs.deepseek.com/api/create-chat-completion/)
documents temperature and the backend fingerprint and exposes no
replay seed. We have no visibility into the hosted kernel, cache
contents, batching or precision. There is no basis to assign a cause
to any one of them.

For exact offline replay, keep both hosted runs in `register-greedy/`
and all four probability responses in `register-first/`. The manifests
and every response are pinned independently of the original sampled
benchmark. Both checks below return 1 on the preserved failures. Exit
2 signals unusable evidence. Neither command makes network requests.

```sh
python3 -I "$E/rsi_greedy.py" report "$V/register-greedy" "$V/r20"
python3 -I "$E/rsi_first.py" --report "$V/register-first"
```

### Verify the generated output itself

The hosted temperature-zero files retain literal answer text and
usage counts. With logprobs disabled, we received no hosted token
IDs. The original local register scorer graded the returned content
and kept the digest of each answer. Its saved `ids` field belongs to
the separate fixed-prefix probability check.

On December 12 UTC at `8a1301b65c3`, an uninstrumented four-node
r20 boot repeated the six local requests at temperature zero,
seed zero, thinking disabled and a 128-token cap. The new recorder
saved all 768 generated token IDs and their text. The pinned 1017
vocabulary decoded those IDs to exactly the response bytes. Every
answer hash and grade matched **both** original r20 passes. The
private answer manifest SHA-256 is
`dfac380802012ac36469d7e324a5f8e19500e9684eb78c7590903b3fc5a004d4`.

All 150 record IDs were correct in all three outputs. Comparing
only the letters therefore gives the same 117, 117 and 116 scores.
The three outputs agreed on 125 assignments. All three missed
25 of the same queries and gave the same wrong answer on 16 of
them. The final partial record on each prompt earns no credit
and stays outside the 25 graded lines. No new provider calls
were made.

The first command requires the reserved, verified r20 service and
a new private output directory. The second runs offline and prints
each mismatch as expected, local, hosted first, hosted repeat.

```sh
Y=$V/register-answer-r20
python3 -B -u -I "$E/rsi_answers.py" capture "$profile" "$Y"
python3 -B -I "$E/rsi_answers.py" report "$Y" "$SNAP/tokenizer.json" "$V/register-greedy" "$V/r20"
```

### Original collection

Historical paid collection on the private client on December 12.
The original reference files were left untouched. The published client
at `0600738e853` includes the offline audits. The greedy plan reserved
$0.6200064 before cache discounts. The four probability requests had
a separate off-peak ceiling of $0.02. Reported usage at the
[off-peak rates](https://api-docs.deepseek.com/quick_start/pricing/)
implies $0.013754880 and $0.000849408 respectively, $0.014604288
combined. Repeating these commands spends money and creates new data.

```sh
python3 -u -I "$E/rsi_greedy.py" collect "$V/register-greedy"
python3 -u -I "$E/rsi_first.py" --collect "$V/register-first"
```

## Collection record

On 2026-12-12 at off-peak rates, input misses, hits and output cost
$0.15, $0.003 and $0.60 respectively per million tokens. Estimates
below use reported usage. The bill is authoritative.

| Sample | Requests | Input | Cached input | Output | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 32 | 245,760 | 79,872 | 4,096 | 0.027580416 |
| Register | 6 | 2,063,616 | 1,013,248 | 768 | 0.161055744 |

The small controls and pilots add under $0.001 at those rates.
The first provider attempt stopped on HTTP 402 before funding.
The first local control encountered a terminal EOS token omitted
from the visible text. `fe201f87f9f` aligns the visible tokens while
retaining the billed token count. After funding, all eight local and
hosted temperature-zero controls returned identical answers, including
the repeat of the same incorrect multiplication with Reference 39.
The control comparison correctly returned 1. This is separate from
the 38 fixed likelihood samples.

The first short-layout generator left a tokenizer boundary at the prompt
separator. `6148329750b` corrected that before collection. The CPU planner
used the pinned tokenizer in the r20 image with no network or GPU.
The layouts can be reproduced from the candidate checkout.

```sh
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
for module in rsi_cases rsi_register; do
    docker run --rm --pull=never --runtime=runc --network none --cpus=1 --memory=5g \
        -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= \
        -v "$SNAP/tokenizer.json":/tokenizer.json:ro -v "$PWD/$E":/probe:ro \
        -w /tmp --entrypoint python3 "$image" -I -c \
        "import json,sys;sys.path.insert(0,'/probe');import $module;print(json.dumps($module.plan('/tokenizer.json'),sort_keys=True))" | sha256sum
done
```

The expected layout hashes are `PLAN_DIGEST` and `REGISTER_DIGEST` in
`rsi_reference.py`. The two collected manifest hashes are in
`rsi_benchmark.py`. Every recorded file is checked before a benchmark
starts. The planning commands below are offline.

```sh
python3 -I "$E/hosted.py" plan
python3 -I "$E/rsi_reference.py" "$E/rsi_layout.json"
python3 -I "$E/rsi_reference.py" "$E/rsi_register_layout.json"
```

The paid commands below document the original acquisition only. Do not
repeat them during release testing. A new collection needs separate
authorization, an updated check of the alias and prices and a new test
identity. The collector reads an owner-only key file outside Git and
accepts only pinned synthetic plans. It never follows redirects or
automatically retries a failed request. The peak no-cache estimate
for the short plan was $0.0786432 under a $0.09 cap. The off-peak
no-cache estimate for the register was $0.3100032 under a $0.35 cap.
The register refuses peak periods before each call. The time checks
also exclude an hour ahead of weekday peak periods.

```sh
# Historical paid collection on the private client
python3 -I "$E/hosted.py" hosted "$V/control-complete"
python3 -I "$E/rsi_reference.py" "$E/rsi_layout.json" --collect "$V/reference"
python3 -I "$E/rsi_reference.py" "$E/rsi_register_layout.json" --collect "$V/register"
```

Only the saved synthetic samples are needed on the serving head.
The controls used client `fe201f87f9f`, the short runs `6074b86138e`,
the short direct check `462cc575a17`, the long runs `5f6e22aca3a`
and the long direct check `65606b4ba06`.
The original stages ran separately against the same r20 image. The
following uses the consolidated output names of `rsi_benchmark.py`.
Each command's status is independent. A retrieval error must be kept
even when every likelihood repeats.

```sh
python3 -I "$E/hosted.py" candidate "$profile" "$V/control-local"
python3 -I "$E/hosted.py" compare "$V/control-local" "$V/control-complete"
T=$SNAP/tokenizer.json
mkdir -m 700 "$run"
python3 -I "$E/rsi_score.py" served "$V/reference" "$T" "$profile" "$run/short"
python3 -I "$E/rsi_score.py" served "$V/reference" "$T" "$profile" "$run/short-repeat"
python3 -I "$E/rsi_score.py" compare "$run/short" "$run/short-repeat"
python3 -I "$E/rsi_score.py" verify "$V/reference" "$T" "$profile" "$run/short" "$run/direct.json"
python3 -I "$E/rsi_long.py" check "$V/register" "$T"
python3 -I "$E/rsi_long.py" served "$V/register" "$T" "$profile" "$run/long"
python3 -I "$E/rsi_long.py" served "$V/register" "$T" "$profile" "$run/long-repeat"
python3 -I "$E/rsi_long.py" compare "$run/long" "$run/long-repeat"
python3 -I "$E/rsi_long.py" verify "$V/register" "$T" "$profile" "$run/long" "$run/long-direct.json"
```

## Host checks

The 13 focused tests passed on the builder at `65606b4ba06`. The first
full run at `a6b7023b243` passed the test cases but failed the repository
check for direct execution of every test module. The final guard now
runs all cases when invoked as a script. Check both ways from the
detached test checkout with the maps described in [REPLAY.md](REPLAY.md).

```sh
python3 -I tests/test_candidate_flash_reference.py
python3 -m unittest discover -s tests -p "test_*.py"
```
