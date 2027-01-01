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

## What costs time on prose

The two original reader traces on [dgx1](results/1-path-cost.json) and [dgx2](results/2-path-cost.json) cover every GPU step, 2,027 per boot including warmups. Excluding the six warmups gives the following totals. Each group generated 2,048 tokens. Counts of new expert reads are route-level work, not physical block-device requests. The two host waits come from the reader and can overlap GPU computation.

| Group | Model steps | Width six | Accepted / verified | New expert reads | Time in both host waits | Mean step duration |
|---|---:|---:|---:|---:|---:|---:|
| Prose, dgx1 | 954 | 946 | 1,091 / 1,660 | 17,845 | 25.73 s | 104.87 ms |
| Code, dgx1 | 532 | 469 | 1,520 / 1,856 | 21,821 | 31.66 s | 148.23 ms |
| Prose, dgx2 | 954 | 946 | 1,091 / 1,660 | 17,840 | 27.64 s | 103.17 ms |
| Code, dgx2 | 532 | 469 | 1,520 / 1,856 | 21,806 | 34.05 s | 145.94 ms |

Code does more storage work and takes longer per step. Prose takes 79% more steps. Its draft acceptance is 65.7%, versus 81.9% on code. The step count explains why the repeated cost of a resident layer matters here. An improvement to waiting alone cannot explain the full workload gap. A useful next test would reduce verification work per emitted token while keeping exact target acceptance and the fixed schedule.

The four paired split traces on [dgx3](results/3-split.jsonl) and [dgx4](results/4-split.jsonl) have 946 matched width-six prose steps and 37,840 layers each. The two orderings on each machine agree on all chosen expert IDs. Between 885 and 943 layers per pair changed the counts of absent or newly requested experts. Availability can vary even when routing and the generated tokens agree. The parallel attention arm reached the routed launch 5.99–10.46 µs earlier per layer. Its shared gate and up projection cost 3.61–4.60 µs more. On the 6,303–6,338 layers per pairing with the same pending mark and no measured copy through the following wait, that projection still cost 3.22–4.04 µs more. Reader copies alone do not account for that penalty. These overlapping boundaries must not be added. The uninstrumented comparison showed no clear advantage to adding parallel attention.

### Trace recovery

The native reducer initially rejected dgx4 r05, dgx3 r05 and dgx1 r08. Docker inserted the identical 31-byte timestamp again at each 16 KiB payload boundary, sometimes in the middle of a number. [unframe.py](unframe.py) writes a separate derived copy, requires identical timestamps at those exact offsets, parses the full JSON and checks that reinserting the headers reproduces the original bytes. Both r05 captures contained 2,028 lines with one extra header and one line with two. The r08 read capture had one line with one extra header. The raw failures remain recorded. Each recovered boot passed the original reducer with 22 requests, 2,027 timed steps and no missing identities. The shorter dgx2 read capture passed directly. The six remaining split captures used the same lossless step before reduction. All diagnostic boots generated the control's answers and draft counts.

```bash
python3 -B unframe.py "$run/sample"
python3 -B "$exp/timing.py" "$run/unframed"
# dgx2 reader used "$run/sample" directly
python3 -B path_cost.py "$run"
# Use the common reducers from 3b592a93064
python3 -B "$exp/shared.py" "$compact/unframed" "$parallel/unframed" > "$pair"
python3 -B reduce_probe.py "$compact" "$parallel" "$pair"
```

The attention unit suite first reached its 1,200-second limit. The wrapper returned 124 despite a pass summary. The isolated retry with the existing test cache and a 2,180-second limit returned zero with 160 passes and one skip for an unavailable Compute Sanitizer. None of the instrumented client rates enter the uninstrumented speed estimates.

The [startup record](startup.md) compares isolated TP4 kernel preparation and service readiness. The three combined test arms in [extended.json](extended.json) include its four-call change in common. The suffix `fast` distinguishes those measurements from the earlier unmeasured integration proposals.

## Direct expert reads

Require a complete short, long and short sequence. After the first sample, check the deployed reader counters and use the same Sonar invocation at seed zero on each machine.

```bash
python3 -B "$exp/direct.py" "$run/sample/engine.txt" 2
bin/spark --cluster-config "$profile" bench --suites prefill --prefill-text source \
  --prefill-sizes 32768,131072 --prefill-repeats 2 --compare none --output "$run/prefill"
python3 -B "$exp/capture.py" "$revision" "$root/prompts.json" "$run/post"
```

The two sizes are targets. The order was 131,072, 32,768, 131,072, 32,768. Each request has a new salt and one output token. Compute rates using the prompt tokens actually served.

On dgx4 the W2 trial sent 755,380,387,840 of 2,398,937,915,392 bytes directly in r09. The mask was 2. Short prose rates were 20.510 and 20.501 tokens/s in r09 and r09b. Both engines exited on the first long request. In r09 the client saw a refused connection and the guard recorded an unexpected exit without an OOM kill. The first wrapper had saved the log only through short decode. On the exact repeat the scheduler recorded 120,242 input tokens and had scheduled the first 61,440. CUDA reported an invalid argument at the copy of the slot being moved in `_empty_slots`, called by `_unmap_slots` during `prepare_memory`. That is the reporting site. An asynchronous error could have originated earlier. W2 uses registered host pages in place of device memory for those tiles. Both the single-projection trial and its dependent two-projection version fail the decision rule. Do not promote either. The second version did not run on the server.

With ordinary device slots, the guarded reader on dgx3 completed the first three prefills at 3,855, 2,520 and 3,892 tokens/s. The benchmark stopped during the fourth at 2.44 GiB of available host memory. Rerunning the unmodified r7 engine on the same host gave 3,825, 2,504 and 3,871 tokens/s, with the same failure at 2.38 GiB. On dgx4 the guarded reader also reached the fourth before stopping at 2.27 GiB. The benchmark floor is 3 GiB. The serving guard is 2 GiB. Neither was lowered. A one-second host trace on the repeat showed engine RSS staying between 4,969 and 4,983 MiB while availability fell from 4,031 to 2,423 MiB. Check the device allocator and mapped buffers at the step boundaries next.

To isolate that transition use the same workload in r10 on dgx3 with a before and after log in `_prepare_slot_memory`. Compare the slot count, bytes mapped past the permanent buffers, live and reserved PyTorch bytes, and available host memory. Do not use the instrumented timing in a performance claim. A fix must pass the same sequence on two boots, with no change to the expert count or guards, and keep the short answers and post-prefill checks intact.

## Combined short requests

Compare the three PRs with the corrections to the reader, replay and compile paths (`r8fast`) with that build plus the mapped route writes (`mappedfast`). Interleave the same sequence with a separate guard on draft publication (`drainfast`). Use r14, r15, r16, r17 and r18. On dgx1 the order was control, mapped, guard with mapped, mapped, control. Reverse the order of the controls and mapped runs on dgx2. All ten boots agreed on 22 answer hashes and draft work. Use the same input and comparison scripts as above.

| Version | Prose tokens/s | Code tokens/s | Prose first token, ms | Code first token, ms | Board J/token |
|---|---:|---:|---:|---:|---:|
| Control | 20.677 | 26.250 | 1277.5 | 1150.1 | 1.531 |
| Mapped | 20.699 | 26.237 | 1276.8 | 1150.2 | 1.528 |
| Mapped and guard | 20.690 | 26.157 | 1278.5 | 1150.9 | 1.528 |

The mapped write was −0.135% on [dgx1](results/1-integrated-paired.json) and +0.360% on [dgx2](results/2-integrated-paired.json) for prose, with −0.344% and +0.248% for code. Both first pairs improved. The repeated control on dgx1 gained 1.27% over the first, larger than the difference of the arms. Retain every boot and omit the optimization from the integration.

The draft guard targets a separate problem. A synchronized drain already exists before the next proposal. Publishing new mapped route entries any sooner can race the captured draft graph. With the new regression test on `mappedfast`, both target and draft landed before synchronization, so the first poll returned two instead of one. After the fix only the target lands early. The test passes, including reuse of the existing synchronization point. The check without the mapped route optimization (`r8guard`) passed all 196 focused tests on dgx4 in 188.80 seconds. These tests reproduce the invalid order. They do not establish that it caused changes to earlier generated text.

## A long prompt followed by a shorter one

The [step trace on dgx3](results/3-long.jsonl) is from `cbf1f3f49f9`. The control boot reached the same floor on the fourth request. Sonar first saw 2.36 GiB and measured a minimum of 2.32 GiB. One quarter-second sample reached 1.997 GiB before the stop. Compare the rows around each transition. All memory entries below are MiB, measured on the host. Reserved and live are PyTorch CUDA counters.

| Next rows | Position | Mapped slots | Buffer tails | Reserved | Live | Available |
|---:|---|---:|---:|---:|---:|---:|
| 26,289 | Before | 5,340 | 5,346 | 13,272 | 9,935 | 4,900 |
| 26,289 | After | 5,340 | 2,682 | 13,272 | 9,935 | 7,497 |
| 36,341 | Before | 5,340 | 5,024 | 12,974 | 9,935 | 5,495 |
| 36,341 | After | 5,244 | 5,024 | 10,272 | 9,935 | 9,699 |

After the 55,275-row chunk reached the decoder it gave back slots early, while its buffers stayed mapped. The prompt with 36,341 rows needed a larger loan than a usual chunk. That branch could grow buffers. It never shrank those left by a longer chunk. PyTorch had already released 2,702 MiB on this path. Trimming its cache again would miss the problem.

The correction in `1c5f1ef0ea1` returns the surplus rows even when the new loan grows. It uses the existing synchronization in the buffer routine, rounds to the same row boundaries and respects a paused prompt's size. No new step, slot reduction or change to either memory guard. A GPU test replays the observed lengths, checks the exact mapping and checks the contents after regrowth. The test on the old source retained 114 MiB where 74 MiB were required. It passed on the revised source on dgx3. The 197-test integration suite passed on dgx4 in 187.53 seconds. The negative control uses the new test from a read-only mount with `6604829d73b` checked out.

```bash
p=packages/spark_ds41/tests
x=$p/kernels/moe
python3 -B -m pytest -q -rfs --disable-warnings -p no:cacheprovider \
  "$p/kernels/test_kernel_share.py" "$p/kernels/test_prepare_memory_awareness.py" \
  "$p/test_native_reader_failures.py" "$p/v1/core/test_kv_offload_poisoned_slots.py" \
  "$p/v1/core/test_saved_ends.py" "$x/test_deepseek_v41_expert_slots.py" \
  "$x/test_expert_pool_prefill_plan.py" "$p/test_prompt_memory.py"
```

The two corrected checks use r11 on dgx3 and dgx4. Repeat the direct-read schedule above, omitting the direct counter check. The package uses the ordinary expert projections. The command paths, 5,903 slots, 30-draft copy ceiling, source text, guards and cooling are the same. Their short samples use the selected combination. The work counters after the long prompts can depend on the sequence that preceded them.

### Corrected sequence

All four prefill requests completed on both hosts. Each produced one completion token. The client retained the digest of an empty rendered string, so those hashes carry no numerical evidence. Use the independent answer comparisons for output checks. Rows 1 and 3 matched their controls within 1% in speed, as did row 2. There is no completed fourth control sample. Two observations cannot establish a prefill speedup.

| Prompt tokens | dgx3 before | dgx3 corrected | dgx4 before | dgx4 corrected |
|---:|---:|---:|---:|---:|
| 120242 | 3855 | 3852 | 3866 | 3888 |
| 26289 | 2520 | 2523 | 2515 | 2526 |
| 116715 | 3892 | 3900 | 3910 | 3930 |
| 36341 | aborted | 3012 | aborted | 3036 |

During prefill the guarded control fell to 2.42 and 2.24 GiB. The corrected sequence left 4.17 and 3.80 GiB available with zero swap growth in Sonar. The lowest quarter-second readings across the whole boots were 3.81 and 3.75 GiB. Thermal slowdown was zero. Keep the [dgx3](results/3-long.jsonl) and [dgx4](results/4-long.jsonl) failures and their counter and log digests beside the passing runs.

Prose before prefill ran at 20.766 and 20.761 tokens/s and code at 26.367 and 26.344. The early r7 controls gave 20.707 and 20.776 for prose and 26.308 and 26.353 for code. After the four long requests prose ran at 21.232 and 21.236, code at 27.088 and 27.129. Do not treat those later rates as a speedup. Draft counters differed between the first and last samples on 20 of 22 requests on both machines. The acceptance estimator learns while serving. All 22 text digests remained equal before and after the long inputs, including warmups. The two hosts agreed on the work counters at each corresponding point. Both boots returned to idle.

## Reader ownership and concurrent progress

With only the lifetime fixes in place, run the three-arm sequence above. Check ownership and completion on each sample before accepting its timing. These measurements include work on the issuing thread, the interval when the caller can do something else and its cost of regaining ownership. They compare two machines, each with a separate boot per arm.

```bash
python3 -B "$exp/progress.py" "$owner/sample/engine.txt" --owner-only
python3 -B "$exp/progress.py" "$worker/sample/engine.txt"
```

| Reader | Prose tokens/s | Code tokens/s | Prose first token, ms | Code first token, ms | Board J/token |
|---|---:|---:|---:|---:|---:|
| Guarded | 20.716 | 26.306 | 1,275 | 1,150 | 1.528 |
| Single issuing thread | 17.914 | 22.658 | 1,335 | 1,210 | 1.634 |
| Same thread with concurrent progress | 18.164 | 22.957 | 1,321 | 1,198 | 1.626 |

The issuing-thread control recorded no concurrent windows. On the concurrent arm the two machines recorded 29,495 and 29,584 windows, 164,826 and 164,875 completions, 32,339 and 32,356 submissions and 32.5 and 34.3 µs per join. Useful work overlapped. Its roughly 1.4% recovery in prose relative to the single issuing thread was too small to pay for handing off submission. Relative to the guarded reader, prose fell by 12.3% and code by 12.7%. Board energy per generated token increased by 6.5%. All text hashes matched. The concurrent arm changed draft counters in seven requests on dgx1 and eight on dgx2. The ownership control kept all counters and was already slower. Reject both changes.

## Repeated questions on three machines

Compare the guarded slot control with #1549 plus the corrected whole-block decision. The cold copy of each unique prompt must agree across the two sources. Compare every warm answer to its own cold copy. The two-token timing requests run separately, without scores. Each cell below is the median of eight texts. A slot shortfall invalidates the entire boot for timing even when all requests finish.

The [dgx1](results/q1.json), [dgx2](results/q2.json) and [dgx3](results/q3.json) comparisons reproduced exactly the same score and answer pattern as the initial study. The shortfall on dgx1 affected both r12q and r13qb. On dgx2 r12q had a shortfall, r13qb ran cleanly and the [replacement control](results/q2clean.json) r14q passed. The first r13q commands on dgx1 and dgx2 ended before checkout because the local launcher was missing. No engine was started by those commands. On dgx3 the control r13q was paired with its earlier r06q. The [complete runtime](results/q3final.json) was checked separately in r14q. All launches use the same Sonar revision and workload.

The control had seven different answers in 26 sequential questions and seven in 20 batched questions per machine. Each corrected boot had zero differences in answer text, token IDs and all 1,472 chosen-token scores. All 832 cold scores agreed across revisions per machine. The largest common-prefix error before the correction was 0.662478. Checks cover greedy continuations of 32 tokens at the two shared lengths. Forks within the existing four-token continuation tolerance can still be classified as continued turns. These checks do not compare the entire vocabulary or all possible histories.

| Equal-length questions, first token in ms | Second | Third | Mixed lengths, second | Mixed lengths, third |
|---|---:|---:|---:|---:|
| dgx2 slot control | 1,047.4 | 870.6 | 1,269.0 | 1,362.9 |
| dgx2 corrected | 648.9 | 651.4 | 1,215.9 | 1,343.3 |
| dgx3 slot control | 1,049.4 | 882.0 | 1,270.0 | 1,358.8 |
| dgx3 corrected | 652.6 | 651.4 | 1,216.3 | 1,344.1 |
| dgx3 complete runtime | 649.9 | 646.9 | 1,213.5 | 1,343.4 |

Keep the corrected reuse. Equal-length second questions took about 38% less time to first token and third questions 25–26% less. The benefit is smaller with questions of unequal length. Two clean pairs are a screen. Both corrected runs preceded the successful matching controls. Neither timing result includes the three disqualified boots. The partial returns occurred on both sides and still warrant a separate investigation under mixed prompt lengths.

```bash
python3 -B qcompare.py runs/r13qb-slots runs/r12q-whole  # dgx1
python3 -B qcompare.py runs/r12q-slots runs/r13qb-whole  # dgx2
python3 -B qcompare.py runs/r14q-slots runs/r13qb-whole  # dgx2
python3 -B qcompare.py runs/r13q-slots runs/r06q-whole   # dgx3
python3 -B qcompare.py runs/r06q-whole runs/r14q-trim    # dgx3
python3 -B summarize.py results/?-early.jsonl results/?-late.jsonl results/?-long.jsonl
```

## Decision for the integrated package

The [aggregate](results/final-summary.json) includes 38 completed initial decode samples and lists 17 other boots that failed or ran a different client. All 38 matched the 22 control text digests. Only the two concurrent reader launches changed any initial draft work. Use the paired r7 controls on dgx3 and dgx4 for the final interaction check. The complete package changed prose by +0.107% (paired 95% interval −2.163 to +2.377%) and code by +0.094% (−1.520 to +1.708%). No general decode speedup was established. No change in precision, model or speculative policy was tested here.

Keep the fault, cancellation, draft, history and buffer corrections. Keep the two startup changes. Omit the experiments with inconclusive gains, high overhead or failed long requests. The [installed check](../2026-12-29-candidate-92/receipts/verification-r8.md) covers the selected combination on one Spark. The public release and its reference runs remain unchanged.
