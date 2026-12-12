# Which rounding points matter on the 1017 arithmetic checks?

Base `9711541ae40`, candidate 82, December 12. The previous
[TP4 measurements](ANSWERS.md) changed the attention output projection.
Here we test whether its effect depends on where we round the expert
outputs or their sum. These are isolated single-GPU checkpoint tests on
the 72 unchanged synthetic questions. No serving profile imports the
scripts, no weights are converted on disk and no model scores are used
as correct answers. Each expected answer is the product of the two
operands in the question. A response must reach EOS within 12 tokens.

## Establishing the control

Use `native_individual.py` for the comparison with a single request.
One complete response at a time through the 1017 Transformer avoids
an otherwise measurable dependence on adjacent requests. The batch
in `native_answers.py native` is an experimental control. It groups
the eight 15-token inputs and the 64 19-token inputs with no padding.
The code checks all 72 exact chat histories against the recorded TP4
result. It loads the routed weights and engram rows on demand, with
the same one-stage sparse attention schedule and groups of 16 heads
as the [four-request control](ANSWERS.md).

| Run | Correct / 72 | Same text as solo | All fields equal to solo | Peak allocated tensor bytes |
| --- | ---: | ---: | ---: | ---: |
| TP4 standard, previously measured | 49 | 63 | n/a | n/a |
| Independent solo | 49 | 72 | 72 | 12,708,877,312 |
| Batched by length | 49 | 66 | 0 | 13,752,772,096 |
| Only router matrix products per request | 49 | 67 | 17 | 19,313,501,184 |
| Four matrix products per request | 49 | 69 | 52 | 19,313,501,184 |
| Four plus the 512 by 5,120 projections | 49 | 69 | 61 | 17,087,813,632 |
| Four plus reductions | 49 | 72 | 55 | 17,087,813,632 |
| Four plus projections and reductions | 49 | 72 | 72 | 17,087,813,632 |

Memory is the allocator peak across each run, including simultaneous
variants. The exact comparison includes the first token, its score,
the required first token's score, the complete answer digest, length,
EOS status and grade. It does not check every hidden activation or
the scores for all later tokens. The earlier independent 12-case run
reproduced every saved field for the corresponding solo questions.
The full solo run reached EOS on all 72. Its SHA-256 is
`d6ab8388ea4c8b88dbbe3b1a942dd010bc1d16c51ece432144524affa73a3d43`.

The solo and TP4 results share 21 errors. With zero-based indices,
only solo got 33 and 44 right and only TP4 got 12 and 69 right.
A change from solo to ordinary batching swapped correct answers at
5 and 12 and changed six complete answers. The wrong Reference 39
reply persisted, with different final digits.

### Why the first experiment was inconclusive

At `d8a0f016800`, stacking eight variants changed even the full-width
control. All 72 records differed from the separately run length groups
and five grades changed (5, 6, 33, 44 and 52). Retain those results
for diagnosis only. Native, attention, experts, both, late local,
late global, wide attention and wide both got 48, 48, 48, 46, 49,
51, 50 and 48 respectively. The attention arm hit the token limit once.
Peak tensor memory was 23,772,661,760 bytes.

The six-arm replay at `dfd1af1ac3f` kept the matrix product row counts
of the length groups in its control. It matched their answer hashes
72/72 and all fields 71/72. Only the required first token score at
question 27 differed. Each arm got 49 correct. Just separating the
router restored all solo first-token choices. On the *same* Reference
38 activations, the router projection differed at all 40 layers. The
largest absolute difference was 0.0000114441. Separating mHC, WO-A,
or both without the router retained the two grade changes.

The trace at `0b3884941e8` checks eight prompt histories and then
feeds the same solo first token to each continuation. This keeps the
decode comparison on the same history even if the free responses
diverge. Peak tensor memory was 15,522,408,448 bytes. On all seven
19-token inputs the first observed difference in ordinary batching
was the router weights at layer zero. On question 5 expert membership
first changed at layer 8. After making mHC, WO-A, router and vocabulary
projections per request, six of the eight prompt traces matched at
all observed stages. The first difference on case 0 was in layer 0
mixing and on case 34 in layer 20 attention. Decode still differed.

The next experiment at `ed98b1df3fe` separately grouped the remaining
512 by 5,120 linear maps and last-axis reductions on widths 512,
5,120 and 20,480. Its four arms give the last four rows of the table.
Only their combination restored all 72 records exactly. That correction
is confined to the independent test harness. It avoids making the
serving implementation perform one matrix multiplication per request.

## Three accumulation points

The grid uses fixed four-way column splits on a single GPU. Bit 1
at each position carries the corresponding partial in FP32, bit 0
rounds it to BF16. Read the positions from left to right.

1. Each attention WO-B shard, width 2,048.
2. Each routed and shared expert W2 shard, width 576.
3. Each rank's sum of its weighted expert contributions, shared last.

Weights, activation quantization, selected routes on a given input,
gate slot order, rank order (0, 1, 2, 3) and final BF16 layer
outputs follow the same rules in all eight arms. Routing is free to
change downstream of any intervention. The extra full-width arm uses
the original checkpoint calculation. The grid pairs each outcome
with the same question at 000. The loss is the mean negative log
probability of the required **first** token in nats. The main score
requires a complete correct product and EOS.

| FP32 positions | Correct / 72 | Recovered | Lost | Distractor products | First-token loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | 49 | 0 | 0 | 8 | 2.93873 |
| 001 | 48 | 2 | 3 | 9 | 3.01628 |
| 010 | 48 | 2 | 3 | 4 | 2.74233 |
| 011 | 49 | 3 | 3 | 8 | 2.68135 |
| 100 | 51 | 3 | 1 | 5 | 2.32435 |
| 101 | 50 | 3 | 2 | 5 | 2.14468 |
| 110 | 50 | 2 | 1 | 8 | 2.72698 |
| 111 | 54 | 6 | 1 | 4 | 2.09864 |

Both fresh processes reproduced all 648 records and their route
summaries byte for byte. The full-width arm in each process matched
every field of the 72 single-request controls. The grid files have
SHA-256 `795d02c164a6e89cd0e979e8c069f09ff64db440de01884a1d1a38b2d10be2cc`.
Identical repeats test reproducibility. They do not add independent
questions.

At 001, case 44 exhausted the token cap and received no credit.
Every arm passed all eight plain questions. The three individual
changes from 000 added two, lost one and lost one correct answer
respectively. An additive estimate would leave the total at 49.
Widening both expert-related boundaries recovered two more than
that estimate. The three-way interaction contributed another three
(`111 - 110 - 101 - 011 + 100 + 010 + 001 - 000` on correct counts).
The totals are descriptive. The questions share eight operand pairs.

Relative to 000, 111 recovered cases 6, 13, 33, 44, 49 and 60 and
lost case 34. At 60 (Reference 85, 83 times 23), the probability
of the required first token was at most 0.081 in the other seven
settings and 0.6002 at 111. At 34 (Reference 44, 41 times 31) it
fell from 0.4261 to 0.0568. Forty-four inputs passed everywhere and
17 failed everywhere. All eight distractors for 79 times 61 failed
in every arm, even though its plain prompt passed. Fifteen of the 17
also failed in the independent solo and both previously recorded
service configurations. These three rounding points cannot account
for every wrong answer.

Do not equate 000 with a served TP4 baseline. Its answer digests
match 64 of 72 standard TP4 responses. Both got 49 correct with
two changes in each direction. Likewise 111 and the earlier served
attention-only experiment each got 54, with different outcomes on
50, 60, 61 and 69. The 111 split recovered six and lost one against
actual standard TP4, losing 69 there. There is no basis to claim
a five-answer gain in a deployed service.

## Independent numerical comparison

For eight cases (0, 5, 6, 12, 33, 34, 44, 64), take the last prompt
row at each of 40 layers. Recompute the router on its original
sequence and require identical expert IDs and weights, then require
the checkpoint's entire BF16 expert sum to match the recorded tensor.
All 320 controls passed. Restore the original gate slot order and
hold all seven expert inputs fixed. Unpack FP4 with the low nibble
first, expand 32-element expert scales, 32 by 32 shared FP8 scales
and 32-channel activation scales. Compute the matrix-vector products
and the sum of the six routed experts and shared expert in FP64.

| Expert and rank FP32 bits | BF16 elements different from rounded FP64 / 1,638,400 | RMS error | Maximum absolute error | Rows with less squared error than 00 |
| --- | ---: | ---: | ---: | ---: |
| Whole checkpoint | 622,631 | 0.001250162 | 0.607767 | 320 |
| 00 | 788,882 | 0.001451902 | 0.607767 | 0 |
| 01 | 652,214 | 0.001244952 | 0.607767 | 319 |
| 10 | 631,588 | 0.001261283 | 0.607767 | 319 |
| 11 | 99 | 0.000938306 | 0.392233 | 320 |

Widening both expert boundaries reduced RMS error by 35.4% on the
same quantized operands. The earlier [WO-B test](ANSWERS.md#precision-and-cost)
found a 27% reduction on its own fixed inputs. Neither calculation
recovers information lost to input quantization. The expert check
used 12,881,676,800 bytes of peak tensor memory. No extra model
arithmetic or instrumentation is installed in normal serving.

## Implications for serving

The strongest numerical result keeps all three partials wide and
rounds each completed layer output once. This is a direction for
the implementation. It has not been qualified for deployment.
The isolated grid uses the checkpoint's kernels for the other
operations and never crosses a real interconnect. The original TP4
service uses the TileLang expert workspace and fused shared-expert
combine, a different reduction implementation, and separate execution
schedules for sequence-parallel prefill and decode. Neither latency
nor throughput can be inferred from this experiment. A real candidate
must reproduce unchanged-prefix scores across both schedules, handle
looping and mixed requests, and pass the full long-context, tool
and memory checks. The production arithmetic remains unchanged.

## Hosted control

At temperature zero the hosted API got 47/72 and 46/72. Each pass
got all eight plain questions right. The answer text changed on 11
prompts and the grade on five. In the repeat, 44 hit the token limit.
The reported backend fingerprint stayed the same. Both runs returned
1599 on Reference 39. Both missed all 17 shared failures of the eight
split settings. Of these, 15 also failed on the solo checkpoint,
standard TP4 and the attention-only service experiment. These are
failures to meet the exact request. Identical failures
do not establish that the weights are responsible. Both services and
the published checkpoint code may share a numerical or other
implementation error. The hosted platform does not expose its
intermediate tensors. We can test that hypothesis in our own
calculation without assuming which implementation is right.

The two API passes and standard TP4 returned the same wrong integer
on 11 cases. The full-width checkpoint also produced that integer
on nine of them. Of the 11, cases 6, 60 and 61 passed in the 111
grid arm and cases 6 and 50 passed on the actual wider TP4 service.
That leaves seven with the same wrong integer in the initial
comparison and no recovery in either of those two wider calculations.

In case 50, Reference 72 precedes 71 times 43. The two hosted runs,
the standard TP4 service, the original single-request checkpoint and
all eight split settings returned the same incorrect integer, 3093.
The earlier served attention precision experiment got 3053, the
independently computed product. Case 6 is another counterexample.
Both hosted passes and standard TP4 returned 1599 for Reference 39
with 37 times 41. The 111 calculation returned the correct 1517.
This demonstrates that agreement can preserve an error. It cannot
establish that the hosted service rounded any particular partial.

### Format and arithmetic

Check the exact digest of the one sentence `a times b is product.`
using the actual operands and independently calculated product.
This conservative check only identifies that particular correct
sentence. It gives no credit in the original result. In 111, eight
of its 18 failures are precisely this sentence, all for 79 times 61.
For example, case 69 returned `79 times 61 is 4819.` instead of the
requested bare number. All eight failures remain open for instruction
following. The remaining ten responses in 111 were wrong numbers.
Nine match the digest of a numeric response present in at least one
hosted run. Case 15 emitted a single visible token, ID 12321, which
decodes to 211 in the pinned vocabulary. Its text digest also matches.
Four of the ten are exactly the distracting number times the second
operand. The mechanism behind those choices is still open.

In 000 the same check identified five such sentences. Each of the two
served runs had six. The two hosted runs had ten and five. A failure
to match this exact sentence is insufficient evidence of an arithmetic
error. The shared-integer check only accepts the same completed decimal
answer, verified unequal to the original product.

The two complete passes cost an estimated $0.000642600 at the
[off-peak rates](https://api-docs.deepseek.com/quick_start/pricing/)
using reported tokens. The conservative reservation was $0.0017832
including 16 extra input tokens per call. This is separate from the
[paired register runs](FLASH.md#matched-temperature-zero-accuracy-and-repeatability).
The historical paid command on the private client was
`python3 -u -I "$E/hosted_products.py" collect "$V/product-greedy"`.
Do not repeat it for release testing.

## Reproduce the analysis offline

Use the published scripts and the private result directories.
Each checker reports its own outcome. A quality failure returns 1.
An invalid control or incomplete data returns 2. No API key, GPU
or serving process is needed here.

```sh
E=experiments/2026-12-12-c82-fidelity
P=$HOME/projects/spark-ds41f
V=$P/results/private/c82-rsi-1017/v1
K=$V/answer-key
U=$K/native-batch
python3 -I "$E/native_grid.py" audit "$K/arithmetic-standard.json" "$U"
python3 -I "$E/native_grid.py" report "$K/arithmetic-standard.json" "$U/canonical.json" "$U/grid.json" "$U/grid-repeat.json"
python3 -I "$E/hosted_products.py" report "$V/product-greedy" "$U/grid.json" "$K"
```

## Original test procedure

Run only in an authorized coordinated window after checking all
participating holds and stopping the full production group. Use a
clean detached diagnostic checkout on the head. No serving checkout
or production cache was changed. The single GPU here runs the
checkpoint in isolation, with networking disabled. Input weights
and source are mounted read-only. Work from the detached checkout
at each listed revision. Use a fresh private output directory and
a separate scratch cache for the experiment.

```sh
umask 077
E=experiments/2026-12-12-c82-fidelity
P=$HOME/projects/spark-ds41f
K=$P/results/private/c82-key-1017/v1
U=$P/results/private/c82-native-1017/v1
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
SNAP=$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
snap=/hub/model/snapshots/${SNAP##*/}
jit=$(mktemp -d)
mkdir -m 700 -p "$U"
checkpoint_run() {
    label=$1
    shift
    docker run --name c82-native-folds --rm --pull=never --network none \
        --gpus device=0 --user "$(id -u):$(id -g)" --cpus=8 --memory=90g \
        -e HOME=/work -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
        -e PYTHONDONTWRITEBYTECODE=1 -v "$SNAP/../..":/hub/model:ro \
        -v "$SNAP/../../../blobs":/hub/blobs:ro -v "$PWD/$E":/probe:ro \
        -v "$jit":/work:rw -v "$K/arithmetic-standard.json":/standard.json:ro \
        -v "$U":/out:rw -w /work --entrypoint python3 "$image" \
        -u -I "$@" "$snap" /standard.json "/out/$label.json"
}
checkpoint_run native /probe/native_answers.py native       # e54268d8545
checkpoint_run folds /probe/native_folds.py                 # d8a0f016800
checkpoint_run shapes /probe/native_shapes.py               # dfd1af1ac3f
checkpoint_run individual /probe/native_individual.py       # aa5e3d980bd, 12 cases
checkpoint_run canonical /probe/native_individual.py        # 69172adcb8f, 72 cases
checkpoint_run trace /probe/native_trace.py                 # 0b3884941e8
checkpoint_run reductions /probe/native_reductions.py       # ed98b1df3fe
checkpoint_run grid /probe/native_grid.py run               # 3ccb127d411
checkpoint_run expert-error /probe/native_experts.py        # 78d1e0f6965
checkpoint_run grid-repeat /probe/native_grid.py run        # 78d1e0f6965
```

Every answer run preserved its status 1 for wrong answers. The
trace also returned 1 for the remaining discrepancies. The FP64
check returned 0. A preliminary help invocation quoted the script
and subcommand as a single filename. It failed before loading the
model. Both grid runs used separate arguments. The checkpoint loader
issued the same model-type warning documented for the short controls.
Each grid used 25,166,036,992 bytes of peak tensor memory. The
extra activations stayed on the test host. The private local copies
contain only the small result files.

## Verification and restoration

The final client change at `920516f87d9` passed the 37 focused tests,
the five isolation tests and all 1,090 host tests. The default,
candidate TP4, projection and register-index doctors passed. The
calibration, joint grid, hosted product and both register audits all
returned 1 with the preserved quality failures. The individual
products and stored register letters remain the answer keys.
No upstream patch series, container inputs or ordinary launch
settings changed.

The serving checkouts stayed at production `55e1e3c915f` throughout
the test window. The restoration plan showed four stopped ranks,
unchanged TP4 ring and a clean preflight. The coordinated close
restored 1209 to all four nodes. The live doctor, models endpoint
and health endpoint passed. The only advisory concerned weight-file
fragmentation on nodes 2 and 3. No new serving kernels were cached.
The reservation was released and the isolated compiler scratch
removed. The four ranks had 17,320,192, 19,725,568, 19,532,224 and
19,602,624 KiB available after restoration.

```sh
python3 -I tests/test_candidate_flash_reference.py
python3 -I tests/test_candidate_82_isolation.py
python3 -m unittest discover -s tests -p "test_*.py"
# In the coordinated window on the unchanged production checkout
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
python3 scripts/lab.py window status
```
