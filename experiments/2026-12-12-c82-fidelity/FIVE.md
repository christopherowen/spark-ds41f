# When should the five reductions round?

Base `c07c1d68b775bc25bd0c9604ae1a8b7c572d83d5`. This is a joint
intervention on the five [rounding boundaries](BOUNDARIES.md).
The question is whether postponing rounding across them together
repairs the same RIPAL submissions. The answer key comes from the
archived payload and requested transformation. No hosted model,
judge or sampled reference determines correctness.

## What changes

All three profiles run the same r20 image and 1017 snapshot, TP4
ring, 64 KiB pages, CED replay 2,560 and 1,048,576 positions. They
are isolated release tests. No ordinary profile imports a probe,
reserves its scratch space or adds a dtype check.

| Target path | Early (`before`) | Late (`after`) |
| --- | --- | --- |
| Router | Round completed logits to BF16 before selection, including split-K decode | Keep stock FP32 logits through routing |
| Experts and TP | BF16 routed and shared W2 outputs and rank partials | FP32 projections and TP sum into mHC |
| Sparse attention | BF16 index head projections, dots, weighted contributions and scores. Stock WO-B | FP32 from the packed query/key dot through the 32-head score and candidate ranking. FP32 WO-B projection and rank sum into mHC |
| Compressor | BF16 ratio-one projection and ratio-two pooled values before RMSNorm | Normalize the FP32 projection or pooled value |
| mHC | Round the stream collapse before normalization | Keep the collapse wide through normalization and each completed sublayer sum wide into the residual update |

`control` has the same arithmetic as r20, including FP32 router logits.
Thus `before` changes the router relative to stock. `after` extends
[111](SUMS.md) through additional casts. Both operate on the target
network. Packed weights, MXFP4 index inputs, the normalized BF16 inputs
to subsequent projections, the BF16 residual streams and draft-model
policy are unchanged. This tests where these operations round. It does
not convert the model to full precision. The wider paths also change
the collective implementation and use a separate mHC post before
Engram. These are quality experiments, with no speed claim.

All arms share [the same selector](spark_five_rank.py) to avoid a
BF16-only interface. The score kernel keeps the native packed dot
and increasing head order. The selector ranks FP32 scores with the
lower position breaking ties, pins the newest eight-position block
and publishes the same candidate format for later layers. Its scratch
is bounded by splitting rows. It never drops live positions to fit
a memory limit. The wide MoE path retains the complete FP32 sum
across the existing custom op, checks that the layer got precisely
one sum of the right shape and passes that sum to mHC. The ordinary
BF16 op output can still appear in the logs.

[The loader](spark_five.py) checks source hashes, writes private copies
in the container and includes their contents and hook sources in the
warm index through `SPARK_DS41F_RIPAL_ROUND_SOURCES`. The built-in
index already covers the installed package and `SPARK_DS41F_*`
environment. Its package walk cannot see imported replacements under
`/tmp`. The extra key applies only to these test profiles.

## Result

Postponing the casts reduced word edits on these pinned histories.
It did not improve the number of completely correct responses. Keep
the standard r20 path. No checkpoint change follows from this result.

The scorer checks a single call to the expected tool, all record
fields, and the complete transformed text. An edit is one whole-word
insertion, deletion or substitution under minimum edit distance.
A casing change counts as a substitution. Edits do not determine
the exact grade. Each prompt retains its original prior messages.
This is a fixed-history replay, with one request per lane at a time,
not a new interactive RealMark score.

| Requests | Stock exact / edits | Early exact / edits | Late exact / edits |
| --- | ---: | ---: | ---: |
| Seven pinned | 2 / 50 | 1 / 34 | 2 / 32 |
| Other 41 | 4 / 432 | 3 / 484 | 4 / 409 |
| All 48 | 6 / 482 | 4 / 518 | 6 / 441 |
| Single lane (16) | 4 / 140 | 1 / 147 | 3 / 113 |
| Two lanes (16) | 0 / 156 | 0 / 182 | 0 / 156 |
| Four lanes (16) | 2 / 186 | 3 / 189 | 3 / 172 |
| Remove vowels (12) | 5 / 17 | 4 / 16 | 6 / 19 |
| Invert case (12) | 0 / 260 | 0 / 337 | 0 / 260 |
| Pig Latin (12) | 1 / 88 | 0 / 78 | 0 / 78 |
| Reverse words (12) | 0 / 117 | 0 / 87 | 0 / 84 |

The full control reproduced every saved uninstrumented r20 token
sequence. Both treatments changed 42 of 48 outputs. Late produced
fewer edits on 20, more on 18 and tied on 10. It fixed `c1-l1-t13`
and `c4-l2-t1`, losing `c1-l1-t3` and `c1-l1-t9`. Early had 22
with fewer edits and 18 with more. It gained only `c4-l2-t1` and
lost `c1-l1-t3`, `c1-l1-t5` and `c1-l1-t9`. All 144 submissions
had valid tools and record fields. The seven overlapping outputs
matched their respective single-request screens exactly.

| Arm | Exact tasks | Edits on 1, 4, 8, 9, 12, 13, 16 | Corrected first token at a pinned stock error | Products / 72 |
| --- | --- | --- | --- | ---: |
| Stock | 1, 9 | 0, 3, 9, 0, 9, 3, 26 | none | 49 |
| Early | 1 | 0, 1, 8, 2, 11, 2, 10 | 4, 13, 16 | 47 |
| Late | 1, 13 | 0, 4, 4, 1, 9, 0, 14 | 13, 16 | 50 |

Each screen repeated on a new boot with identical token IDs, token
scores, five fixed-prefix records and 72 arithmetic answer records.
The wider replay gained three products (13, 33, 61) and lost two
(5, 69). All 15 products missed across the [original grid](SUMS.md)
also failed here. Seven had identical wrong output digests throughout.

All [15 persistent reversal positions](SUMS.md#persistent-reversal-errors)
remain unavoidable across the old eight settings and the two new ones,
even when allowing every optimal word alignment. The same 11 have
identical substitutions. On the actual stock prefixes all three
settings scored 0/15. With all preceding words repaired, each got
only task 16, position 189. These positions were chosen for past
errors. They are useful to falsify a complete repair, not to estimate
a general error rate. The evidence cannot distinguish the checkpoint
from an implementation choice shared by every run.

## Boot log

- `963666ae3f1` passed initial source, profile and three CPU checks.
  `e65c51072ae` also tested the pinned block under a BF16 default
  and composed the WO and indexer overrides. Its first sync plan
  from the release checkout lacked the new profile. We planned and
  synced from the published client checkout instead.
- `control1` ran on `e65c51072ae`. `after1` failed in warmup
  because the unsteered GLP attention path checked for a BF16 write.
  `144840bd1e8` widened the marked-row kernels and input contract.
  Its `after3` warmup loaded 315 entries from the previous warm
  index and rejected FP32 inputs to the old BF16 kernel on all ranks.
  Both starts rolled back to the control, with no answers collected.
- `8a1301b65c3` added the content key. The cold start compiled the
  updated steering kernels. The next late boot loaded 315 entries
  from the new index with zero misses. The three source signatures
  were `30d8ded02f48add4` (control), `8c3b07d4764896b3` (early)
  and `0143ea1b1afd5afc` (late). Boot order and per-rank available
  memory in GiB after startup follow. These are snapshots, not minima.
  No API sink counters increased on the recorded panels. The final
  column counts executed detector log entries at the end of the screen
  and cumulatively after the longer run where applicable. These are
  distinct from client failures.

| Boot | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Detector log entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| control1 | 14.8 | 16.6 | 16.4 | 16.3 | 13 |
| after5 | 14.0 | 16.2 | 15.9 | 15.8 | 11 |
| before1 | 14.6 | 16.4 | 16.5 | 16.1 | 16 |
| before2 | 14.8 | 16.6 | 16.8 | 16.3 | 16 / 39 |
| after6 | 14.4 | 16.0 | 16.2 | 15.9 | 11 / 25 |
| control2 | 14.8 | 16.9 | 16.9 | 16.5 | 13 / 32 |

The word packet ran on control1, after5, before1 and control2.
All fixed-history calls used temperature zero. The full 48-request
runs used before2, after6 and control2. No measured latency or
throughput from the diagnostic paths is suitable for promotion.

## Reproduce the comparison

Use a coordinated, idle four-node window with the standard reservation,
heartbeat and restoration procedure in [the TP4 record](SUMS.md#live-procedure-and-record).
The [input paths](SUMS.md#reproduce-the-offline-checks) use the existing
private archive. Use a new output directory for another run. Never
overwrite the earlier evidence. All commands below ran on the DGX.
The raw prompts, responses, tool fields and model files stay private.

```sh
umask 077
P=$HOME/projects/spark-ds41f
Q=$HOME/spark-lab/agents/quality-82-live
W=$Q/spark-ds41f
E=experiments/2026-12-12-c82-fidelity
E14=experiments/2026-12-12-c82-r14
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
T=$P/results/private/realmark/ripal-c82-r12/r12-t0-t0.json
B=$P/results/private/c82-r14
H=$P/results/private/c82-key-1017/v1
OLD=$P/results/private/c82-sums-1017/v1
S=$P/results/private/c82-five-1017/v1
rev=8a1301b65c3d8e9cb1296afad971febd8076dc0d
prod=55e1e3c915fc5e3fe674e75171d0998b6421224d
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
cd "$W"
python3 -B -I tests/test_candidate_ripal_five.py
python3 -B -I tests/test_candidate_register_answers.py
for a in after before control; do
    bin/spark --cluster-config "$E/tp4-five-$a.json" doctor
done
set --
for f in spark_projection_check.py spark_tp4_sums.py spark_five.py spark_five_rank.py zz_spark_five.pth; do
    set -- "$@" -v "$W/$E/$f:/usr/local/lib/python3.14/dist-packages/$f:ro"
done
docker run --rm --pull=never --runtime=runc --network none --user "$(id -u):$(id -g)" \
    --cpus=1 --memory=3g --memory-swap=3g -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= \
    -e HF_HUB_OFFLINE=1 -e VLLM_TARGET_DEVICE=cpu -v "$W/$E":/probe:ro \
    -e SPARK_DS41F_RIPAL_ROUND=after "$@" -w /tmp --entrypoint python3 "$image" -B -I /probe/five_checks.py
```

Open the window in the deployment checkout. Before each change verify
the holder, all nodes, no outstanding requests, current shape and
checkout, idle state and plan. Use the clean client checkout at the
published revision for the sync. Stop with the active profile before
changing revisions. Sync and start only on a clean plan. On subsequent
boots at the same revision only the start pair is needed.

```sh
cd "$P"
bin/spark site shape
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-ripal-five
active=config/cluster.json
bin/spark --cluster-config "$active" cluster stop
bin/spark --cluster-config "$active" cluster stop --apply --parallel
cd "$W"
profile="$E/tp4-five-$arm.json"
bin/spark --cluster-config "$profile" cluster sync --revision "$rev"
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
cd "$P"
bin/spark --cluster-config "$profile" cluster start --replace
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
```

Verify the exact serving commit, image ID, `RIPAL_FIVE` source hash,
`FIVE_INDEX` mode, `TP4_SUM` and wide projection markers on each
rank. Record `MemAvailable`, the executed detector log and API sink
counters. Require all output files and counts. A scoring command
can exit 1 for an incorrect answer. A traceback, timeout, malformed
submission or mismatch on a required repeat invalidates that check.

```sh
mkdir -m 700 "$S/$name"
timeout 1100 python3 -B -u -I "$E14/study.py" ced "$B" "$S/$name"
python3 -B -u -I "$E/ripal_sums.py" "$T" "$B/c82-r20" "$S/$name" "$S/$name-vs-stock.json"
python3 -B -u -I "$E/answer_controls.py" rescore "$H/ripal-targets.json" "$B/c82-r20" "$profile" "$S/$name-gaps.json"
python3 -B -u -I "$E/projection_controls.py" served "$profile" "$S/$name-products.json"
```

The first control used `--identical` against r20. The repeat boots
used the following check against the corresponding first boot.
The 15 pairs of words used the same tokenizer packet as the earlier
eight runs. The full panel used the second boot of each arm.

```sh
python3 -B -u -I "$E/ripal_sums.py" "$T" "$S/$first" "$S/$name" "$S/$name-repeat.json" --identical
timeout 600 python3 -B -u -I "$W/$E/ripal_prefix.py" served "$profile" "$OLD" "$Q/tp4-sums/word-inputs.json" "$S/$name-words.json" 541b5eeb0536fe10a959b73bd9b8132b312099d7cbc2dbf1aa08525ffcb2fdaf
timeout 2200 python3 -B -u -I "$W/$E/ripal_lanes.py" "$T" --profile "$profile" --folder "$S/$name-lanes"
```

At the end we used plain `$C/tp4.json` for the
[answer capture](FLASH.md#matched-temperature-zero-accuracy-and-repeatability)
and restored the original 1209 service. The automatic review
declined a combined restore and close while the group was stopped.
We started all four ranks explicitly with the reservation held,
verified the original image, live configuration and health, then
closed the window at 23:20 UTC. The controller confirmed the
service was already running. A second check confirmed the original
commit and image on each rank, health 200, both 1209 aliases and
no remaining hold. Doctor repeated its shard fragmentation warning
on ranks 1 and 2. No weight file changed.

```sh
cd "$P"
bin/spark --cluster-config "$C/tp4.json" cluster stop
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod"
bin/spark --cluster-config "$C/tp4.json" cluster stop --apply --parallel
bin/spark --cluster-config config/cluster.json cluster sync --revision "$prod" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
bin/spark --cluster-config config/cluster.json cluster start --replace --apply
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/health
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
python3 scripts/lab.py window status
curl -fsS http://127.0.0.1:8000/v1/models
```

To audit offline use the research checkout at `9a6b5fc327b` or later
with the same site settings and private inputs.

```sh
cd "$W"
python3 -B -I "$E/ripal_five.py" "$T" "$S" "$OLD" control2 before2 after6
python3 -B -I "$E/ripal_prefix.py" compare "$S/control2-words.json" "$S/before1-words.json"
python3 -B -I "$E/ripal_prefix.py" compare "$S/control2-words.json" "$S/after5-words.json"
```
