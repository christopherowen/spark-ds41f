# Why do repeated prompts sometimes arrive in separate groups?

Base `27ac0fb9353bb75ec6f557bd417147266b9a7c9f`, the repaired 2,048-entry arm of the
[capacity sweep](../2027-01-01-saved-end-capacity/README.md).
Compare short exact repeats at 256, 2,048 and 2,304 entries. Keep the 231-token
prompt length, a shared 200-token opening, one cache namespace, 96 returns
and a four-token answer. Keep scores and timing requests separate.
See the [original sixteen boots](sweep.md) for all sizes and the split
that prompted this experiment.

Separate the scheduler work done once per request from the effect of running
four clients in a closed loop. A client starts a replacement as soon as its
previous request finishes. A split can therefore persist. Classify first-token
and completion arrivals by time gap and check for the same result at 2, 5 and
10 ms. Those arrivals are client observations. Verify scheduling with actual
engine traces and compare deliberately grouped and staggered traffic.

Use the actual SavedEnds methods with the [simulated block pool](../2026-12-31-more-saved-ends/table.py)
for the isolated CPU costs. Each run times the newest 96 prompts three times
with new Python integer objects. A duplicate answer should never issue a
drive write. Record the find, the two saves and the final check for drive work.
The numbers describe this CPU path. They do not measure model inference.

```sh
python3 -B experiments/2027-01-01-short-repeats/cost.py 256 2048 2304
```

Test one cause at a time. First check whether indexing identical tokens
avoids the table walk at save time. Check lookup and per-request drive
bookkeeping separately, retaining only changes with measurable benefit.
Preserve selection order for partial hits, multimodal boundaries, replay
floors, adapters, cache salts, invalidation, recovery and slot lifetimes.
Do not change the draft policy or add an admission delay to make a run faster.
Require unchanged tokens and selected scores for comparable histories. Compare
the final implementation with a repaired 256 control on two independent
boots. Require the mixed-chat benefit to survive with no material loss in
short-repeat or new-prompt latency, throughput, memory safety or energy.
Keep split and grouped runs, including unfavorable cases.

## Reproduction

The original sweep runs on candidate 92 revision 8 with the replay repair.
Use its [launch procedure](../2027-01-01-saved-end-capacity/README.md)
and four-node profile for each of the following detached commits. The scan
controls have the exact package trees of the original repaired arms.
The indexed arms include three changes in order.

1. `d720e2d20d3` keys the ends in each prefix bucket by the immutable tail
   and image spans. The insertion order of other candidates stays intact.
2. `3866b0532dd` looks up short exact hits directly, only when the page is
   resident, its last row exists, its floor matches and its lower bound
   permits the furthest start. All other lookups use the usual comparison.
3. `1418ab0504a` tracks which ends each request owns through eviction, failed
   requests and replacement. This avoids checking the entire table for
   pending drive work at every finish.

| Arm | Deployment commit |
| --- | --- |
| idx2048 | `05cad469085b2e350a842c5c2c2796a8f4261a16` |
| idx2304 | `79bfb2a6f65e73dccf2228e0d9af787afe272849` |
| idx256 | `9f3e5e8c5e6c5bfa95541bff1f579a236c1bd231` |
| scan2048 | `adedb793c173bb7d13b127df6107298a88ee3459` |
| scan2304 | `83bc08e49608093b9d0193f3bffecbb467678499` |
| scan256 | `6dd5927de35e78ffc62701629c1a05da9286677f` |
| trace2048 | `9e5d045f6b6309082c2b7c5d8a57e259533b4de5` |

Run the trace separately. Time scan256, idx2048, scan2304, idx256, scan2048
and idx2304, then repeat in reverse. Use warm JIT directories, separate
output paths and a fresh engine at each launch. All use the same Sonar pin
as the capacity sweep. After the determinism check, replace the age and
capacity probes with these commands, then stop as in the original sweep.

```sh
exp=experiments/2027-01-01-short-repeats
python3 -B "$exp/replay.py" "$capture/replay.jsonl"
python3 -B "$exp/summarize_repeats.py" "$capture/replay.jsonl"
```

Each timed boot includes 2,112 distinct prompts that share an opening
and six natural runs of 96 returning prompts. One serial run tests
the single-request path. A barrier then holds clients until all four
have finished the previous request. Release four together, then two
or one first and the rest 6 ms later. Repeat those three patterns in
reverse. The pause is outside Sonar's request timer and inside the
workload timer. Never pool these throughputs with the natural runs.
Check the scored request series separately, including a fresh copy
in a private namespace for each prompt. Finish with 96 new suffixes.

Run [compare_repeats.py](compare_repeats.py) with the capture root and the
queue name (`traffic2` for the retry). Include `traffic2.txt` (trial,arm,warm),
`traffic2.json` (arm to revision),
controller logs and the per-trial folders under `startup`. Join the
trace's wall timestamps to the client intervals on the same host.
The diagnostic build records the step width and the number of short
exact hits. It also records when a single hit skips the model pass.
Use its counts only, excluding its timings from every paired comparison.

For the CPU comparison, check out `6f902123c78` and the three changes
above in order on one idle host, reversing the revisions and the capacity
order on another. Pin to CPU 3. Use a copy of the original scheduler
file with the indexed arm to check complete histories independently.

```sh
exp=experiments/2027-01-01-short-repeats
nice -n 10 taskset -c 3 python3 -B "$exp/cost.py" 2304 2048 256
git show 27ac0fb9353:packages/spark_ds41/spark_ds41/model/saved_ends.py > old.py
python3 -B "$exp/equivalence.py" old.py 150
```

## What takes time on the CPU

The [first scan run](results/dgx4-preliminary.txt) and
[first indexed saves](results/dgx3-preliminary.txt) used different hosts
without affinity, in the gap after the second 1,024 boot. Both finished
before the next engine start. The scan's 2,048-entry prompt and answer
saves took about 1.12 ms each. The indexed version took 0.010 ms each.
To control for host, CPU speed and order, the second comparison pins every
revision to CPU 3 on [one host](results/dgx4-cost.txt) and repeats them in
reverse on [a second host](results/dgx2-cost.txt). Those runs and the
[independent history check](results/dgx3-equivalence.txt) ran between the
second 4,096 and 1,664 boots, with the engine stopped.

The table gives microseconds per simulated request. Each entry is the
median of three per-pass medians, in forward / reverse order. The total
includes the simulated block pool and instrumentation. Use within-host
deltas on the same core. The first, unpinned pass has a different baseline.

| Ends | Scan | Index saves | Also index exact hits | Also index owners |
|---:|---:|---:|---:|---:|
| 256 | 482 / 479 | 153 / 153 | 128 / 128 | 112 / 111 |
| 2,048 | 4,665 / 4,713 | 404 / 412 | 235 / 241 | 111 / 111 |
| 2,304 | 5,040 / 5,321 | 449 / 444 | 253 / 255 | 112 / 111 |

Two duplicate saves dominate. Each compares the long shared opening with
nearly every older entry. The previous optimization in the capacity sweep
skips most of these comparisons in `find`, but both `save` calls still
walked the whole bucket. At 2,048, removing those walks leaves about
199 µs in `find` and 121–125 µs to discover that the current request
owns no ends due for storage. Direct exact lookup and the owner index
reduce these to 31 µs and less than 1 µs. The old 2,304 path costs more
than 2,048 on both cores. That cost cannot explain the reversal in
first-token latency.

All 18,000 requests in 150 randomized histories agreed on bounded and
unbounded hits, physical block choices, positions, floors, exact row
owners, slot numbers and saved-end order. The runs included 14,347
positive hits, 3,108 with a last row and 5,638 watched page reuses.
Both histories used the simulated pool. Real drive transfers and
inference are checked separately.

Before the diagnostic boot the [history check](results/simulation.txt)
repeated on another node and the [unpinned costs](results/costs.txt)
included 4,096. The [170 tests](results/focused.txt) at `05cad469085`
ran in the same pinned image as the original sweep. Use the
[original container command](../2027-01-01-end-retention-92/README.md)
with this revision's package, including the saved ends, CED prefix
restore, CED prefix window, ends on drive, shared window, poisoned
slots and prompt row tests.

## What remains on a miss

The [first](results/dgx4-miss.txt) and [reverse](results/dgx2-miss.txt)
checks time `find` alone. After the second 1,664 boot, on the same cores
as before, an edit to token 90 left no reusable end. Each of the earlier
prompts still shared the token just before its minimum allowable hit and
the first 90 tokens. Rejecting that early change took 1,781–1,798 µs at
2,048 versus 215–224 µs at 256. At token 200 a new ending cost 190 µs
versus 45–46 µs. A new salt took 1.33 µs at both sizes. All results are
medians of three medians of 96 lookups.

The separate experiment at `00a01aa197d` considers the two neighbours
of a short query in sorted token order. Every common prefix occupies
a contiguous range, so no other entry can have a longer token match.
This upper bound can only reduce the possible hit. Check the same
images, replay floors and earliest-inserted ties in the usual order.
The costs of maintaining the sorted list, and of a miss, both matter.
This variant is absent from every timed deployment in the table above.

```sh
exp=experiments/2027-01-01-short-repeats
nice -n 10 taskset -c 3 python3 -B "$exp/miss_cost.py" 2304 2048 256
nice -n 10 taskset -c 3 python3 -B "$exp/miss_cost.py" 256 2048 2304
```

In the idle gap after the interrupted diagnostic, the
[forward](results/dgx4-bound.txt) and [reverse](results/dgx2-bound.txt)
runs at 2,048 reduced early rejection to 59–60 µs and a suffix change
to 52–53 µs. At 256 with the same bound they cost 20 and 48 µs. A lookup
still visits entries whose lower bound exceeds the maximum possible hit.
At 2,048 an exact hit cost 30 µs and a private salt about 1.4 µs. The
[18,000 histories](results/dgx3-bound.txt) matched again. These measurements
do not include the cost of inserting and removing entries in token order.

## Interrupted diagnostic

The first attempt at `rtrace2048-1` started on all four nodes. Another
request arrived during live verification, before any sample. The controller
stopped all four nodes at 08:56 UTC on 1 January. The recorded idle state
matched and all holds were released at 08:57 UTC. There are no timings
or step observations from that attempt. Keep the retry under its own name.

The [next queue](traffic2.txt) keeps the original order and adds one
upper-bound arm in each direction at 2,048. Compare those two boots to
the indexed 2,048 boots to isolate the effect of bounding partial matches.
The [trial map](traffic2.json) identifies the exact runtime commits.

The second window opened after a verified idle handoff on all four
nodes. Before the retry, the bound at `00a01aa197d` passed the
[171 focused tests](results/bound-focused.txt) in the same image and
matched the [18,000 independent histories](results/bound-simulation.txt).
The [unpinned run](results/bound-costs.txt) exercised exact repeats at
256, 2,048, 2,304 and 4,096. The focused command and scheduler workload
are the same as for the indexed version.

## Does capacity still help when both tables use the index?

This comparison was cancelled before its first boot on 1 January at
10:02 UTC. The decision to take 2,048 entries moved the remaining
time to the installed build. The following plan and queue are retained
for reproducibility. The percentage below applies only to the earlier
comparison with linear lookups.

The [earlier 28.2%](sweep.md) is the decrease in mean time to first
token on returning chats, with the original lookup on both repaired
sizes. To estimate the same effect after indexing, compare `9f3e5e8c5e6`
at 256 with `05cad469085` at 2,048. A diff between the two commits
changes only `MAX_ENDS`. Both have the three indexes. Neither has the
separate bound on partial searches. Keep the candidate revision 8
runtime, four ranks, capacity workload, image, model, input ordering,
salts per session and energy interval of the original comparison.

Follow the [original commands](../2027-01-01-saved-end-capacity/README.md)
on the [two indexed builds](mixarms.json), with warm JIT and independent
boots in [256, 2,048, 2,048, 256 order](mixqueue.txt). Run the full
age and capacity probes after the determinism check. Keep these
measurements separate from the short-repeat suite. Each returning
conversation has its own salt. Apply the same retention checks and
compare each scored history with the earlier build at the same size.

Run `python3 -B compare_indexed.py .` from the capture root. The
[reducer](compare_indexed.py) extends the original comparison at
`689241feae1`. Its primary comparison is `comparisons.idx2048.idx256`.
Use the ratio of the two boot means of equally weighted chat mixes.
Report all four cross-boot deltas and both repeat margins. Separately
check p99, throughput, energy, read volume, swap, and retained chat
depths in each mix. Avoid inferring this result from four-token repeats
or from the isolated CPU costs.

## What the scheduler actually admitted

The retry at `9e5d045f6b6` reproduced all three groupings in one engine
at 2,048. Compare the [scheduler steps](results/trace-admission.json)
with the [client arrivals](results/trace-arrivals.json). All 96 requests
in each repeat sample reached 228 of 231 prompt tokens. No preemptions
or score mismatches occurred. The diagnostic only counts steps that
admit a short exact repeat. Its timings are excluded.

| Closed loop | Steps admitting repeats | First-token arrivals | Proposed / accepted drafts |
|---|---|---|---:|
| 0 and 2, each | 24 with four repeats | 24 groups of four | 192 / 192 |
| 1 | One pair, then 47 steps with two repeats among four requests | 48 pairs | 237 / 193 |
| 4 | One singleton, then 23 steps with one repeat and 24 with three among four requests | 24 singles and 24 triples | 214 / 193 |

Thus a step with four requests can have only two new prompts. A client
that finishes earlier can start another request while the other pair
is still decoding. Those two returning prompts share the next step
with the other pair. This persisted through all of loop 1. In loops 3
and 5 the split lasted only part of the sample. The original sweep did
not capture which event first separated its arrivals.

Both synchronized samples admitted four repeats on every step. Staggering
the release of two clients by 6 ms reproduced pairs among the grouped
steps. Releasing one first sometimes ran that request alone. The engine
restored the last row without a model pass 96 times in the serial sample,
twice across the six closed loops and zero times in the synchronized
samples. An exact cache hit therefore does not imply a skipped model pass.

## Paired results and choice

The [replay reductions](results/short-final.json) cover one diagnostic
and fourteen timed boots from the [second queue](traffic2.txt). They
retain the per-boot metrics and digests from `compare_repeats.py`.
Recompute the pairings from those runs or rerun the comparison on the
original captures. The 2,048 bound arm is `00a01aa197da11c28d21f221503d5620b58a3b67`.
The standard answers, three scored samples per boot and per-sample text
digests matched across all fifteen. Every repeat reached 228 tokens.
The minimum available memory across the timed boots was 11.50 GiB.
No boot showed swap growth.

All times are milliseconds, first / second boot. A closed loop replaces
each finished request immediately. A synchronized wave starts all four
requests together after the previous four finish. Measure to the first
token or to completion of four tokens as indicated. Energy covers the
whole repeat workload on all four boards, excluding startup.

| Method and ends | Closed loop first | Closed loop finish | Synchronized finish | Serial first | Serial finish | kJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scan 256 | 67.21 / 69.06 | 97.42 / 100.21 | 93.52 / 94.48 | 25.77 / 25.87 | 52.38 / 52.35 | 14.10 / 14.32 |
| Scan 2,048 | 67.74 / 73.09 | 108.20 / 113.74 | 105.22 / 104.85 | 24.22 / 23.93 | 54.30 / 53.88 | 14.82 / 15.07 |
| Scan 2,304 | 78.46 / 70.18 | 120.77 / 112.84 | 108.51 / 107.05 | 23.43 / 23.29 | 53.50 / 54.08 | 15.08 / 14.43 |
| Index 256 | 72.48 / 66.25 | 105.60 / 95.94 | 93.20 / 91.97 | 26.49 / 26.43 | 52.19 / 52.65 | 14.56 / 13.96 |
| Index 2,048 | 67.49 / 69.01 | 96.75 / 99.23 | 92.30 / 92.11 | 26.23 / 26.26 | 52.31 / 52.24 | 14.35 / 14.58 |
| Index 2,304 | 72.77 / 71.96 | 106.43 / 105.95 | 92.09 / 91.81 | 26.25 / 26.31 | 51.96 / 52.01 | 14.29 / 13.92 |
| Index and bound 2,048 | 67.80 / 69.38 | 99.03 / 100.11 | 91.85 / 92.32 | 26.08 / 26.29 | 51.98 / 51.87 | 14.14 / 14.44 |

Keep the indexes and short prefix bound at 2,048. Relative to scanning
2,048, synchronized completion improved by 12.3%. Each pairing saved
12.53–13.37 ms against a maximum repeat spread of 0.47 ms. Closed-loop
completion improved by 10.3% and generated tokens per second by 11.5%.
Energy fell 4.4% across this workload. Serial first tokens took 2.11 ms
longer, though serial replies finished 2.16 ms sooner.

Relative to scanning 256 with the replay repair, synchronized completion
improved by 2.0% and serial completion by 0.8%. Serial first tokens took
0.37 ms longer. The closed-loop time to finish was 0.8% higher and
throughput 0.9% lower. Neither cleared the repeat spreads. Against the
indexed 256, closed-loop and synchronized completion both overlapped.
The bound earns its place on the cost of rejecting partial matches.
There is no established completion gain from the bound alone.

New suffixes remain sensitive to grouping. The two selected boots
averaged 151.95 and 183.66 ms to first token. The first saw 24 groups of
four. The second saw 24 singletons and 24 triples. Both reused 200 tokens
in all 96 requests and produced matching text. The repaired 256 scan
also split on its second boot (153.33 / 174.66 ms). Both indexed 256
boots grouped all four (151.11 / 151.58 ms). These data do not establish
a guarantee on the time to first token for arbitrary arrivals.

See the [installed comparison](installed.md) for the returning chats.
