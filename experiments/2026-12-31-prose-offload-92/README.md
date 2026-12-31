# Expert reads during single-stream decode

Test the unfinished short-route, attention and storage experiments on the same TP1 r7 runtime. The [exact sources](base.json) use a clean, detached revision and its read-only package on one shared image. The default configuration stays unchanged. No released image is timed again. The earlier instrumented timings gave the hypotheses, and belong to a separate cohort.

## Decision rule

Select a speed change only if prose improves across independent starts beyond the controls' repeat variation and a paired 95% interval supports improvement. Inspect every host and the individual prompts. Reject a general setting with a reproducible code, first-token, memory or long-prompt regression. A test failure, missing activation evidence, unexplained answer change, memory guard event or incomplete capture prevents promotion. Require separate confirmation before combining changes. Correctness fixes must reproduce the failure on the base, pass the affected tests, and have no material regression.

The first measure is 2,040 visible decode intervals divided by seconds from first to last token for the eight prose requests. Apply the same rule to the eight code requests. Preserve all answers and work counters including six warmups. Exclude warmups from speed. All 22 requests use 256 tokens, one stream, greedy decoding, thinking off and distinct cache salts. Use the existing [collector](../2026-12-30-storage-92/collect.py). Count every measured request even if different draft counts change the work. Look separately at paired identical work. Repeating a prompt on four hosts gives four timing observations, one distinct prompt. Do not treat 256 tokens as independent replicates.

## Order fixed before measurement

The first four launches per host use the [balanced order](../2026-12-30-storage-92/branches.md) from the earlier timing plan with r7 sources. The next two controls complete ABBA on dgx1 and BAAB on dgx2 for route staging. The probes run in the opposite orders on dgx3 and dgx4. Repeat the two diagnostic pairings, checking matched route IDs, layers, steps and reader copies through the following wait. Never credit probe timings as service rates. Additional controls for the storage experiments have the same two read protections on both sides. A failed gate stops the dependent test. Record failures and replacements separately.

| Round | dgx1 | dgx2 | dgx3 | dgx4 |
|---|---|---|---|---|
| r01 | base | off | ids | both |
| r02 | off | ids | both | base |
| r03 | both | base | off | ids |
| r04 | ids | both | base | off |
| r05 | ids | base | compact | parallel |
| r06 | base | ids | parallel | compact |
| r07 | draft | read | parallel | compact |
| r08 | read | draft | compact | parallel |
| r09 | owner | worker | safe + long | w2 + long |
| r10 | safe | owner | w2 + long | safe + long |
| r11 | worker | safe | direct + long | direct + long |

* Compare base with IDs written by a kernel at five and six rows, or with feed-forward prefetch disabled at those widths. Both combines the ID kernel with parallel attention. Compare that arm with IDs alone. Draft adds the pending-replay publication guard to IDs. Keep attention widths, slot count (5,903), copy limit (30), speculative policy, cache, thermal and memory settings fixed. No parameter tuning in this screen.
* Read traces record host submission and observation times. Compact and parallel measure the extended interval on identical probes. In all three arms check trace coverage. A later observation of a completion can include time spent away from the queue.
* The guarded control combines the short-read and cancelled-loan fixes. Compare ownership against this control and the worker against ownership and control. Verify that the worker actually receives work.
* For direct tile placement compare W2 against the guarded control, then both projections against W2 and control. Check actual direct reads. The long checks use 32,768 and 131,072 source tokens twice, followed by another complete decode pass. Keep these separate from the cold-start observations.

The original 1221 and candidate 91 runs have different service settings or request schedules. They provide no matched repeat for this test. Only paired r7 measurements support an incremental verdict here. No new shape, release or production change is qualified by this experiment.

## Short routes

The first 20 eligible launches used identical inputs, generated text hashes and three draft counters in all 22 positions, including warmup. Across the four Sparks compare the means of each arm on each host. The interval is a two-sided paired 95% Student interval across hosts. Each host has equal weight. This is a screen on the same eight prose and eight code prompts, so the interval describes host variation and does not generalize to other prompts. It has no correction for selecting among several changes.

| Change | Prose | 95% interval | Code | 95% interval |
|---|---:|---:|---:|---:|
| Mapped route IDs against control | +0.488% | +0.203 to +0.774% | +0.438% | +0.017 to +0.859% |
| Disable row prefetch against control | +0.364% | −0.228 to +0.956% | +0.103% | −0.258 to +0.463% |
| Mapped IDs with parallel attention against control | +0.513% | +0.143 to +0.883% | +0.356% | −0.225 to +0.937% |
| Add parallel attention to mapped IDs | +0.025% | −0.144 to +0.193% | −0.082% | −0.390 to +0.227% |

The mapped write improved prose on each machine by +0.675, +0.471, +0.558 and +0.250%. The independent control boots on dgx1 and dgx2 spanned 0.088% and 0.198% respectively. The [ABBA](results/1-paired.json) and [BAAB](results/2-paired.json) pairings both improved in each half on prose and code. Neither two-pair interval by itself rules out noise. The four-host mean prose rate was 20.641 vs 20.742 tokens/s, code 26.197 vs 26.311. The first-token means moved by less than 0.4% on each host. The slowest observed memory minimum across eligible runs was 3.64 GiB. Maximum swap growth was 114.69 MiB. Keep the mapped write for an independent interaction check. Do not select either prefetch or parallel attention from this screen.

Take cumulative NVML energy only where present. The final control and mapped sequence on dgx1 gave 1.506 and 1.497 J/generated token. On dgx2 it gave 1.575 and 1.568. These cover the whole capture, including pacing and warmups. Two machines and one pair each are insufficient for a general efficiency claim. The earlier 15-second power samples can alias the requests. Keep them as diagnostics only. Neither reading includes a wall meter.

The dgx1 r01 control stopped after reaching readiness because the reservation check observed another request. The replacement r01b reached its final request but warned that eight of 1,230 slots lacked memory. Both were excluded. The next launch, r01c, passed. All receipts, failures, phase logs and comparisons are in [results](results/). The [summary](results/early-summary.json) marks the two separate question launches unavailable for decode.

### Reproduction

The trial uses a clean isolated checkout, local site maps, the published revision for each arm in [extended.json](extended.json), pinned Sonar and the unmodified prompt file identified in [base.json](base.json). Run on each participating Spark in the order above. Before each boot verify the hold, idle machine, clean checkout and image digest. Require temperatures below 55 °C and NVMe at most 51 °C. Require the exact new TP1 plan on the intended host. Stop in a finally block, including failed boots. Use distinct result directories and keep failed captures.

```bash
exp=experiments/2026-12-30-storage-92
profile=$exp/tp1.json
export PYTHONDONTWRITEBYTECODE=1 SPARK_DS41F_BENCH_STREAM_POLICY=recorded-1030
git checkout --detach "$revision"
git diff --check 180101ae333 "$revision"
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
python3 -B "$exp/capture.py" "$revision" "$root/prompts.json" "$run/sample"
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply

# On the first and second machines respectively
python3 -B "$exp/compare.py" ABBA runs/r01c-base/sample runs/r04-ids/sample runs/r05-ids/sample runs/r06-base/sample
python3 -B "$exp/compare.py" BAAB runs/r02-ids/sample runs/r03-base/sample runs/r05-base/sample runs/r06-ids/sample

# From this record
python3 -B summarize.py results/?-early.jsonl
```

[detail.py](detail.py) reads the recorded client, engine, quarter-second memory and temperature log and times per launch. [phases.py](phases.py) extracts the kernel, model and loading phases. The engine includes a read-only source mount in the recorded image. The installed package needs its own check.

## Repeated questions

One earlier whole-block lookup preferred a longer hit even when its decoder history began sooner than the new question's. With 2,049 common tokens and a 20-token donor followed by a 100-token question, the donor carries rows from 1,941 instead of starting at 2,021. A valid saved continuation must keep the original history. For a different question, use a matching replay floor or reconstruct the tail from the correct position.

To exercise the path, replace the capture command above with the first line below, then compare the retained outputs. Use new salts for the cold copies of every prompt. For simultaneous questions warm the first prompt once, then submit the others together. Compare log probabilities through the equal generated token prefix only. The timing groups are separate two-token requests without score logging.

```bash
python3 -B "$root/questions.py" "$arm" "$run/questions.jsonl" 2049 2125
python3 -B qcompare.py runs/r05q-tail runs/r06q-whole
```

On dgx3 the [live check](results/qfirst.json) changed seven of 26 sequential answers and seven of 20 batched answers before the correction. The largest common-prefix score error was 0.662478. A shortfall of three of 53 expert slots at 22:27:23 UTC invalidated the latency sample on that boot. The first longer-question group already differed before the warning. After the correction every warm answer matched cold, including all 832 sequential and 640 batched scores. All 832 cold scores and 26 cold answers matched across the two starts. This test checks the chosen tokens and these histories only.

## Confirmation schedule

Compare the revision with the three reviewed changes and reader and cache corrections (`r8`) with `mapped`, which also stages five and six rows with an integer kernel. Check `drain` separately for early publication of a completed draft read. Use reversed ordering on the second machine. Check latency of cached questions separately against the bounded-slot version without the tail change. All three are private test revisions on the r7 image. The packaged build has its own identity.
