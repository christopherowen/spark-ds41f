# How many prompt and answer ends should survive?

Base `a359b2e858f468fbbebcd8d1987346ace3350169` (candidate 92 revision 8).
The fixed runtime is `6b3f1078acf9e51efb9d0227a2023f48c324fcd4` from
[the replay and lookup repair](../2027-01-01-end-retention-92/README.md).
The [capacity estimate](../2027-01-01-end-retention-92/capacity.md) informed
the points below. The [sixteen hardware runs](../2027-01-01-short-repeats/sweep.md)
include both boots of every size and the discrepancies on the original code.

## Plan before measurement

The only tuning variable in the repaired arms is `MAX_ENDS`. Test 1,024,
1,152, 1,664, 2,048, 2,304 and 4,096. Also run the current candidate at
256 and the repaired code at 256. The latter isolates the effect of capacity.
Run a boot and a repeat boot, reversing order. Keep the unmodified candidate
and all rejected measurements in the comparison. Verify the base at the
winning capacity to distinguish a gain from retuning alone, with an explicit
check of the changed question that the current code fails.

Use the four-node ring on 64 KiB pages with Flash-1214 and the same
engine image and weight packs on each rank. The source mount replaces
the entire runtime package. The base image lock differs from revision 8
only in the mounted package digest. Record the revision and the deployed
mount from each boot. JIT stays warm after the first launch. Salts isolate
every boot and session. The timed interval excludes startup.

| Pass | Order |
| --- | --- |
| First | current, 1664, 4096, 1024, 2304, repaired 256, 1152, 2048 |
| Repeat | 2048, 1152, repaired 256, 2304, 1024, 4096, 1664, current |

## Acceptance and choice

Require the standard determinism and regression suites, matching token IDs
and reported chosen-token log probabilities on matched histories, and the
same fresh and immediate controls across boots. Edited questions and repeats
must agree with their isolated fresh copies. A true continuation with a
retained answer must agree with the immediate next turn. Compare a miss with
its fresh reconstruction and report every history-dependent change separately.
Check the recorded cache depths and resolve any classification close to a
block boundary before accepting a result. Reject runs with other traffic,
missing samples, memory guard trips, errors or swap growth.

Compare the returning chats' mean time to first token, equally weighting the
three mixes. Use both boots, all boot pairings and each arm's repeat margin.
Require a repeatable gain over the current candidate beyond both repeat
margins. Reject material regressions in p99 latency, aggregate throughput,
decode speed, single-session repeats, short shared prompts or energy per
completed workload. Inspect per-mix tails and KV read volume. Resolve a
close result with another paired measurement if needed. Prefer the smaller
capacity when a larger one's gain is within noise. Do not select by hit
rate alone. Keep a single limit in the candidate.

Before integration recheck the newest mutable candidate. Carry the winning
runtime, tests and receipts, update the package pin and image together,
verify the fresh upstream stack, Linux suite, focused tests and installed
build, then validate the candidate on the ring. If the base moves, revalidate
the combined revision. Leave immutable evidence and production unchanged.

## Measurements

Use the [Sonar client](sweep.py) at the deployment pin
`d430736ed3af6821bf131b711add441b155a8d68` for all capacities. Keep the
separate 288-request regression probe. Each mix runs three shuffled rounds
with 16 clients and a fixed 16-token budget. Returners use the same recorded
prior tokens whether the previous answer hit or missed. Record prior text
changes independently. Keep the warm-up, one-shot requests and first round
separate from returning-chat timing. The mixes are 128 chats with one or
two unrelated requests per chat, and 256 with one.

Plant separate scored and timed donors in one stream. Each age group
contains three prompt lengths and four kinds of return. Place 80, 320,
544, 700, 932, 1,088, 1,480 and 2,130 other requests between the two
passes, within the completion-order limits described in the client.
Follow with 2,112 short prompts that have a shared opening, then exact
repeats and unrelated endings. Report the measured depths. Counting two
slots per request is only a prediction. A full table is not guaranteed
when blocks are reclaimed or ends coincide.

From the detached controller checkout, with a new capture directory per
boot and the same pinned client, run the following under the verified
window. Inspect every cluster plan before its apply. Skip sync when all
ranks already match. Check the memory guards and per-rank sensor logs.

```sh
exp=experiments/2027-01-01-saved-end-capacity
original=experiments/2027-01-01-end-retention-92
profile=$exp/ring.json
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster sync
bin/spark --cluster-config "$profile" cluster sync --apply
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cache status
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
python3 -B scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 32 --long-lines 100
python3 -B "$original/age.py" "$capture/observations.jsonl"
python3 -B "$exp/sweep.py" "$capture/capacity.jsonl"
python3 -B "$exp/summarize.py" "$capture/capacity.jsonl"
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

Record per-rank NVML energy and device read counters on the same intervals.
Local device counters include other host traffic. Preserve every capture,
error and repeat with the exact source identity. The selected packaged
revision needs its own confirmation with the source mount removed.

## Trial revisions

The base image is `sha256:e9f585aea35ccd1ac8805b4a3ff3a33bf20e29fe27a390d26e513564847a5b1b`.
The current arm uses the original candidate package unchanged. Each repaired
runtime differs from the 1,024 version only in the size and adjacent comment
in `runner/prompt_rows.py`.

| Arm | Deployment commit |
|---|---|
| Candidate 92 r8 | `ee8f2f5d450833837c7bbb45c026d76d8aca0c00` |
| 256 | `6cd77f4436a525edc23e7186eb521f621faff642` |
| 1,024 | `727b669a285e6572a71c6b53208a11952c6019b5` |
| 1,152 | `19bd698c4baadbdd6737fb090aa9cd782f12daeb` |
| 1,664 | `353c4e32e44a852e47579e86e68b25767d80c0c2` |
| 2,048 | `27ac0fb9353bb75ec6f557bd417147266b9a7c9f` |
| 2,304 | `c48bfe71e791191f76f9dddcd406ebe26b551cbc` |
| 4,096 | `de0f0cc5cf4c0678e7ffdd2e3e067d1d3ffbd501` |

The [paired comparison](compare.py) reads `queue.txt`, `arms.json`,
`controller/<run>/` and `startup/<run>/`. Pass the capture root as the
only argument. The output separates pending boots, mismatches and signed
deltas. The comparison uses the unrounded difference for every pairing and
flags separation only when all pairings beat both repeat margins.
Review each discrepancy and relative workload cost before deciding.
