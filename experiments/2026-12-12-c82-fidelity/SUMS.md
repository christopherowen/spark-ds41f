# Which rounding changes survive real TP4 RIPAL replay?

Base `887eaff6a33bb6cf64879a3dbd47b3f49222c929`. The question is whether
the three accumulation points in the [independent grid](NATIVE.md)
explain exact-answer failures on the deployed math path. This experiment
crosses all three factors, including every interaction. The records in
the tasks determine the answers. There are no provider calls, weight
edits, answer constraints or changes to the standard profile.

**Keep the standard serving math.** No setting improved the number of
exact submissions on the seven pinned histories. The setting with the
fewest edits while preserving both stock successes lost one net exact
submission on the full 48-request replay. The [comparison of the five reductions](BOUNDARIES.md)
shows where BF16 values still enter these calculations, including 111.

## Controlled settings

Read each three-digit label from left to right. A one defers BF16
rounding at that boundary.

1. Keep the attention WO-B partial in FP32 through the TP4 reduction
   on both schedules.
2. Keep the routed and shared expert W2 outputs in FP32 through the
   local sum. Retain the original gate order, mask absent routes, add
   shared last and keep the wider destination separate from gate scratch.
3. Keep the local MoE sum in FP32 through the cross-rank sum.

All runs use the 1017 snapshot `1bae0e1088993b9b82de08f59de5be5a34e42170`,
the r20 image `sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd`,
TP4 ring, 64 KiB, 16,384 batched tokens, 1,048,576 positions, 16.5 GiB
of KV per rank and 2,560 replay tokens. All four ranks ran
`2e021fe9d8864d10e639c85a07553f0150a66d7b` for the data below.
The hooks are mounted exclusively by the eight release-test profiles.
They target 384 experts and six routes. DSpark keeps its 128-expert,
three-route path. The weights, quantization rules and routing algorithms are unchanged.
Later activations and selected routes can change.

The diagnostic uses a PyTorch sum. For the wide rank sum, sequence-parallel
prefill computes the full projection and reduces once before slicing and
padding the local rows. If mHC expects four contributions, only one slot
holds the completed sum. In ordinary decode one rank contributes the
completed, rounded value to the existing BF16 collective. This carries
extra buffers and communication. A one can change the reduction order
and schedule as well as precision. These quality tests provide no speed
claim or qualification for serving.

## Seven pinned submissions

The source is the temperature-zero r12 RealMark archive pinned by
`replay.RIPAL`. The client replays the final tool request with its actual
prior messages. Tasks 1, 9 and 13 remove vowels. Tasks 4, 8, 12 and 16
reverse each word. Exact success requires the correct tool, argument set,
key, record, integer revision and complete text. All 56 submissions
satisfied the structural checks. Word edits count the minimum insertions,
deletions and substitutions. The first-error column counts newly correct
next tokens at the five fixed r20 failure prefixes. Each query ends
immediately before the original mistake. A different first decision need
not lead to a correct free response.

| Bits | Exact task IDs | Word edits in task order 1, 4, 8, 9, 12, 13, 16 | Total | First errors recovered | Products / 72 | Gained / lost vs 000 |
| --- | --- | --- | ---: | --- | ---: | ---: |
| 000 | 1, 9 | 0, 3, 9, 0, 9, 3, 26 | 50 | none | 49 | 0 / 0 |
| 001 | 1, 13 | 0, 3, 6, 2, 11, 0, 25 | 47 | 13, 16 | 47 | 1 / 3 |
| 010 | none | 2, 6, 8, 2, 8, 3, 14 | 43 | 16 | 50 | 3 / 2 |
| 011 | 1, 9 | 0, 4, 6, 0, 9, 3, 15 | 37 | 16 | 51 | 5 / 3 |
| 100 | 1, 13 | 0, 4, 10, 1, 8, 0, 16 | 39 | 13, 16 | 54 | 5 / 0 |
| 101 | 1, 13 | 0, 4, 9, 1, 8, 0, 17 | 39 | 13, 16 | 49 | 2 / 2 |
| 110 | 1, 9 | 0, 5, 3, 0, 10, 3, 18 | 39 | 16 | 50 | 4 / 3 |
| 111 | 1 | 0, 8, 7, 3, 12, 3, 13 | 46 | 16 | 50 | 2 / 1 |

Every change recovered the first wrong token on 16. None finished that
task correctly. No setting repaired the first errors on 4, 8 or 12.
Recovering 13 always cost 9. On task 16, 14 stock positions matched
vowel removal alone, compared with two at 011. That rule occurred on
task 13. The immediately preceding task, 15, used Pig Latin. Matching
an alternate transformation does not identify what caused a substitution.

The 000 and 100 controls reproduced all seven token sequences and
logprob records from `c82-r20` and `c82-r20-consistent` respectively.
Both also reproduced all 72 of their archived product records. Fresh
boots of the uninstrumented profile and 011 reproduced the respective
screening runs including scores, five fixed-site results apart from
cache accounting, and complete product records. Repeats check drift
and do not add independent questions.

### Independent arithmetic comparison

The products use the exact same 72 token histories as [NATIVE.md](NATIVE.md),
eight operand pairs with one plain and eight distractor prompts each.
Matching three bits across implementations does not ensure the same
arithmetic throughout. The number of identical answer digests between
each served and independent split, from 000 to 111, was 64, 61, 60,
60, 61, 63, 63 and 63. At 111 the independent path got four additional
cases right (13, 44, 60 and 61), with no changes in the other direction.
That explains why its 54/72 became 50/72 on real TP4.

Fifteen cases failed in every TP4 setting. Case 60 passed the independent
111 calculation. The other fourteen failed across **all** eight served
settings, all eight independent splits and the unmodified independent
calculation. Six gave an identical wrong answer throughout (32, 40, 42,
43, 59, 66, zero-based). This excludes these three changes as a complete
correction. Shared errors can still reflect arithmetic common to all
paths, quantization or model behavior. They do not establish faulty weights.

## Broader RIPAL check

The seven cases omit case inversion and Pig Latin. Of settings with
the highest exact count, 011 retained both exact tasks and had the
fewest edits. We compared it with uninstrumented r20 on all 48 final
tool requests from the archived session. Sonar launched one, two or
four requests per group, synchronized between tasks. There were 48
distinct histories and each pair had identical prompt IDs. The seven
overlapping free outputs matched their respective screens exactly.
We do not infer that every group occupied the same GPU step. Each lane
kept its archived history even if an earlier answer changed. This does
not measure a fresh end-to-end RealMark session or its partial-credit
Match score.

| Requests | Stock exact | 011 exact | Stock edits | 011 edits |
| --- | ---: | ---: | ---: | ---: |
| 1 lane | 4/16 | 3/16 | 140 | 137 |
| 2 lanes | 0/16 | 0/16 | 156 | 156 |
| 4 lanes | 2/16 | 2/16 | 186 | 159 |
| All | 6/48 | 5/48 | 482 | 452 |
| Outside the screen | 4/41 | 3/41 | 432 | 415 |
| Remove vowels | 5/12 | 5/12 | 17 | 20 |
| Invert case | 0/12 | 0/12 | 260 | 275 |
| Pig Latin | 1/12 | 0/12 | 88 | 73 |
| Reverse each word | 0/12 | 0/12 | 117 | 84 |

All tools and record fields were valid. 011 changed 40 output token
sequences. It fixed `c4-l2-t1` and lost `c1-l1-t3` and `c4-l1-t1`.
Word edits decreased on 22 submissions, increased on 12 and tied on
14. When case is ignored for diagnosis only, 11/12 inversion submissions
are exact in each run, leaving one edit in stock and two at 011. Both
still fail all twelve using the required capitalization. The original
r12 archive had 6/48 exact with 692 edits. These replays cannot assign
the difference to one intervening change.

On the 48 pairs, considering every minimum-cost word alignment,
there were 317 source positions that both runs missed unconditionally.
Of these, 195 were in case inversion, with 190 identical substitutions.
This excludes insertions and ambiguous matches. The following stricter
comparison concerns the seven tasks that were run in all eight settings.

## Persistent reversal errors

`ripal_stable.py` considers every minimum-cost word alignment using
prefix and suffix costs. A source position counts only if no optimal
alignment in any of the eight settings can match it. This
is a lower bound and excludes insertions. There are 15 such positions,
all on reversals (zero-based).

| Task | Always wrong | Identical substitution across all alignments and runs |
| --- | --- | --- |
| 8 | 10, 159 | 159 |
| 12 | 6, 14, 57, 98, 180, 196 | 14, 98, 180, 196 |
| 16 | 3, 63, 96, 159, 179, 186, 189 | 3, 63, 96, 179, 186, 189 |

None were always deleted. Two of the eleven identical replacements,
task 16 positions 96 and 189, matched vowel removal.

`ripal_prefix.py` starts from the stock prompt and the tool header.
At each position it compares the actual stock text so far with the
correct transformation of every preceding word of this submission.
Both stop before the leading space of the assessed word. Neither the
word nor the suffix enters the request. The client verifies returned
prompt IDs and scores a whole word with its following space. A matching
token prefix alone earns no credit. The stock continuation check includes
the whole generated token budget, even tokens beyond the assessed word.

The original prompts including tool prefix and preceding text ranged
from 89,926 to 104,905 tokens. The two forms were identical at 8/10
and 12/6. Those were already clean controls. All other 13 positions
had at least one preceding text error.

| Serving math | Preceding words | Correct whole words | Match wanted token prefix | Repeat stock continuation |
| --- | --- | ---: | ---: | ---: |
| Stock | Observed | 0/15 | 0/15 | 15/15 |
| Stock | Corrected | 1/15 | 1/15 | 12/15 |
| 011 | Observed | 0/15 | 0/15 | 13/15 |
| 011 | Corrected | 1/15 | 1/15 | 11/15 |

For both implementations, correcting earlier words changed the
continuation at 12/57, 16/159 and 16/189. Only 16/189 became correct.
The two implementations differed at just 8/10 on corrected histories.
An earlier error in this answer can cause a later one, but twelve
changed prefixes and both already-clean prefixes still failed. This
test keeps the earlier conversation, retrieved records and tool header.
It does not establish that the model would fail with a different context
or that all kernels implement the checkpoint exactly.

## Reproduce the offline checks

The archive stays private. Keep the 1017 tokenizer, served checkout,
clean client checkout and receipts at the revisions listed below.
Use the pinned Sonar client. The raw r12 telemetry SHA-256 is
`c4e8465abc8f7ae7d795cb06e4cea9119e31b2a43613ddb4d027d6cf6e4ce78a`.
No server or GPU is required for these reads.

```sh
umask 077
P=$HOME/projects/spark-ds41f
E=experiments/2026-12-12-c82-fidelity
E14=experiments/2026-12-12-c82-r14
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
Q=$HOME/spark-lab/agents/quality-82-live
W=$Q/spark-ds41f
D=$Q/tp4-sums
T=$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json
B=$P/results/private/c82-r14
H=$P/results/private/c82-key-1017/v1
U=$P/results/private/c82-native-1017/v1
S=$P/results/private/c82-sums-1017/v1
cd "$W"
python3 -B -I tests/test_candidate_ripal_sums.py
python3 -B -I "$E/ripal_sums.py" grid "$S" 000c 001a 010a 011a 100a 101a 110a 111a --native "$U/grid.json"
python3 -B -I "$E/ripal_stable.py" "$T" "$S" 000c 001a 010a 011a 100a 101a 110a 111a
python3 -B -I "$E/ripal_lanes.py" "$T"
python3 -B -I "$E/ripal_lanes.py" "$T" --folder "$S/000d-lanes"
python3 -B -I "$E/ripal_lanes.py" "$T" --folder "$S/011b-lanes" --control "$S/000d-lanes"
python3 -B -I "$E/ripal_prefix.py" compare "$S/000e-words.json" "$S/011b-words.json"
```

Read each result separately. A completed scoring command can exit 1
for an incorrect answer. Require the complete archive, successful
validation, the expected row counts and a complete summary. A traceback,
timeout, missing result or an identity failure invalidates the run.
The grid and comparison commands report differences even when they
exit successfully. The client commits in the lane and word records
identify the scorer checkout. Per-rank startup records identify the
serving revision.

## Live procedure and record

These commands describe the authorized four-node window. Use fresh
private output paths for another run. Check the coordinator, holds
and requests on all nodes before any reservation and at each change.
Refresh the holder heartbeat between jobs. Require the expected live
group, an unchanged TP4 shape, idle service, clean detached checkouts
and a clean preflight before each apply. All changes used the deployment
controller. Never mix revisions between ranks.

```sh
cd "$P"
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
rev=2e021fe9d8864d10e639c85a07553f0150a66d7b
bin/spark site shape
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-ripal-sums
bin/spark --cluster-config config/cluster.json cluster stop
bin/spark --cluster-config config/cluster.json cluster stop --apply --parallel
bin/spark --cluster-config "$E/tp4-sums-000.json" cluster sync --revision "$rev"
bin/spark --cluster-config "$E/tp4-sums-000.json" cluster sync --revision "$rev" --apply
```

The first startup (`000a` at `1a4d41fb83a`) rejected the three-route
draft. The group returned to 1209 before the retry. The corrected probe distinguishes
the draft from the main model even where their shared widths coincide.
No answer was collected from the failed attempt.

In order, `000c 111a 010a 001a 011a 110a 101a 100a 000d 011b 000e`
ran on fresh boots. The first eight used their three-bit profiles.
`000d` and `000e` used the uninstrumented candidate. `000d` added the
48-request replay. `011b` repeated
the screen and added the broader panel and word probes. `000e` ran
only the word probes. For each label, set `name` and execute the
corresponding steps in the head checkout.

```sh
arm=${name%?}
profile="$E/tp4-sums-$arm.json"
case "$name" in 000d|000e) profile="$C/tp4.json" ;; esac
bin/spark --cluster-config "$profile" cluster start --replace
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
```

Verify the live revision and image on each rank, require `TP4_SUM`
for instrumented boots, `WO_ROUNDING` for wide attention and neither
for stock. Check the sink counters and `MemAvailable`. All requests
here use greedy decoding. Run the following separately on every screen
boot. Require the complete output when a scorer reports incorrect answers.

```sh
mkdir -m 700 "$S/$name"
timeout 1100 python3 -B -u -I "$E14/study.py" ced "$B" "$S/$name"
python3 -B -u -I "$E/ripal_sums.py" "$T" "$B/c82-r20" "$S/$name" "$S/$name-vs-stock.json"
python3 -B -u -I "$E/answer_controls.py" rescore "$H/ripal-targets.json" "$B/c82-r20" "$profile" "$S/$name-gaps.json"
python3 -B -u -I "$E/projection_controls.py" served "$profile" "$S/$name-products.json"
```

Control comparisons used `ripal_sums.py` with `--identical`, pairing
000c with `$B/c82-r20`, 100a with `$B/c82-r20-consistent`, 000d with
`$S/000c` and 011b with `$S/011a`. On 000d and 011b, the client at
`8b5f45d9b72` also ran the following.

```sh
timeout 1100 python3 -B -u -I "$W/$E/ripal_lanes.py" "$T" --profile "$profile" --folder "$S/$name-lanes"
```

Prepare the word packet once, with the read-only 1017 tokenizer and
CPU only, using `253d836f81a`. The archive of that commit provided
the diagnostic directory for this command. On 011b and 000e, run
`served` from the head with the client at that commit.

```sh
client=253d836f81a35889db084b588c4090a07eee46f1
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
SNAP=$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
mkdir -m 700 "$D/$client"
git -C "$W" archive "$client" "$E" | tar -xf - -C "$D/$client"
docker run --rm --pull=never --runtime=runc --network none \
    --user "$(id -u):$(id -g)" --cpus=1 --memory=2g --memory-swap=2g \
    -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e CUDA_VISIBLE_DEVICES= \
    -v "$SNAP/tokenizer.json":/tokenizer.json:ro -v "$D/$client/$E":/probe:ro \
    -v "$S":/answers:ro -v "$T":/fixture:ro -v "$D":/out:rw \
    -w /tmp --entrypoint python3 "$image" \
    -B -I /probe/ripal_prefix.py prepare /tokenizer.json /fixture /answers /out/word-inputs.json
digest=541b5eeb0536fe10a959b73bd9b8132b312099d7cbc2dbf1aa08525ffcb2fdaf
timeout 600 python3 -B -u -I "$W/$E/ripal_prefix.py" served "$profile" "$S" "$D/word-inputs.json" "$S/$name-words.json" "$digest"
```

### Startup memory and validation

Available memory in KiB after startup in rank order, before scoring.
These are system snapshots, not allocator peaks.

| Boot | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
| --- | ---: | ---: | ---: | ---: |
| 000c | 16118272 | 18225216 | 18165568 | 17523584 |
| 111a | 15140416 | 17505984 | 17377920 | 17084928 |
| 010a | 15700608 | 17579136 | 17621696 | 17156096 |
| 001a | 15808256 | 17614720 | 17622912 | 17419520 |
| 011a | 15381952 | 17771968 | 17337088 | 16898688 |
| 110a | 15773376 | 17566848 | 17241152 | 17255360 |
| 101a | 15997312 | 17929792 | 17748672 | 17375936 |
| 100a | 15812096 | 17946752 | 17888000 | 17265984 |
| 000d | 17195072 | 19647872 | 19177472 | 18737728 |
| 011b | 15583808 | 17564160 | 17620352 | 16959680 |
| 000e | 17281088 | 19066624 | 19171456 | 19154496 |

During the 011b replay the head also showed 8,896,128 KiB available.
The diagnostic may use substantial additional memory. Executed draft
row notices occurred. Every captured sink counter snapshot was zero,
including the end of both lane runs. There was no request termination
or failed output handler in the scored runs. The first 000c run lacks
a saved counter snapshot.

An initial attempt to run the CPU checks deferred below the 12 GiB
free memory guard. The retry passed the three tests of masked NaNs,
slot order, cancellation, uneven prefill padding and buffer isolation.

```sh
docker run --rm --pull=never --runtime=runc --network none \
    --cpus=1 --memory=3g --memory-swap=3g --user "$(id -u):$(id -g)" \
    -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 \
    -e VLLM_TARGET_DEVICE=cpu -v "$W/$E":/probe:ro -w /tmp \
    --entrypoint python3 "$image" -B -I /probe/sum_checks.py
```

The first host suite exposed three triangle tests using the local
four-node map. `012fbbe47ac` made them use the checked-in triangle
fixture. The site map remained unchanged. The grid reader at
`963a230f58e` missed an import. `8b5f45d9b72` fixed it and added a
regression test. An ad hoc analysis joined two here-documents without
a newline. Both analyses were rerun separately against the saved data.

### Restoration

```sh
cd "$P"
bin/spark site shape
bin/spark --cluster-config "$C/tp4.json" cluster stop
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config "$C/tp4.json" cluster stop --apply --parallel
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
python3 scripts/lab.py window status
curl -fsS --max-time 8 http://127.0.0.1:8000/health
curl -fsS --max-time 8 http://127.0.0.1:8000/v1/models
```

At 21:29 UTC the window controller confirmed the 1209 service and
released the reservation. All ranks were clean at `55e1e3c915f` with
image `sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`
and their steady memory guards active. Available memory in rank order
was 17,629,824, 19,419,392, 19,579,456 and 19,399,104 KiB. Health
returned HTTP 200. Both production aliases advertised 1,048,576
positions. The live doctor retained the weight-fragmentation advisory
on ranks 1 and 2.

The client at `a0998ae0124` passed `bin/spark doctor`, all 16 focused
checks and all 1,106 host tests. Run in the clean client checkout with
the site's node map intact.

```sh
cd "$W"
bin/spark doctor
python3 -B -m unittest discover -s tests -p 'test_topology.py'
python3 -B -m unittest discover -s tests -p 'test_*.py'
git diff --check 887eaff6a33..HEAD
bin/spark --cluster-config "$E/tp4-sums-111.json" build check
```

The build check reported that the vLLM build context was unprepared.
This test used the prebuilt r20 image. No package source, upstream
patches, build inputs or ordinary launch settings changed.
