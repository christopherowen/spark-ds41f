# Do short requests split before or inside the engine?

Base candidate 92 revision 10 at
`bc1835f834b466e9e1f920c67caca36f676c901f`, image
`sha256:62c7bf2ad78cb83dd06c74f51591bfb0166248d926c12df5e8a3ab0e688db706`.
Keep the 2,048 ends, saved-row selection, draft policy, token budgets,
four-node ring, 64 KiB pages and Flash-1214 fixed. Keep the same pinned
Sonar client, server and workload as the [short replays](../2027-01-01-short-repeats/README.md)
and [installed returning chats](../2027-01-01-short-repeats/installed.md).

A closed loop can turn a single split into a series of smaller groups.
Locate the first split in each run using a separate diagnostic build.
Record local timestamps and counts only at render start, submission,
API flush, idle queue drain and scheduler admission. Join to the Sonar
sample intervals on the same host. Check the first incomplete group
independently of later arrivals. Exclude all instrumented timings.

Aim for fewer split exact repeats and a faster response to the last token
in natural closed loops without delaying serial or active decode traffic.
Compare first token, completion, tokens per second, p99, synchronized and
deliberately staggered clients, new suffixes and energy. Keep two independent
boots of the selected change and all unfavorable results. Use the existing
paired controls. Check the standard deterministic scores, separate scored
repeat cohorts, all 96 scored pressure cases, changed prompts, continuation
history, output identities and depths. Check memory guards and swap.
Require the returning-chat benefit over the repaired 256 control to survive
and check the change against both installed 2,048 results. Reject a
repeatable material loss on returns or an output mismatch.

Use the [ring profile](ring.json) on a clean detached checkout. Follow
the [earlier launch sequence](../2027-01-01-saved-end-capacity/README.md#measurements)
with this profile. Use one fresh capture folder per trial. For the short
screen, after the standard score check run the unmodified Sonar replay
and reduction below. For returning chats run the original age and capacity
commands. Finish each coordinated start by stopping all four ranks.

```sh
exp=experiments/2027-01-01-short-admission
short=experiments/2027-01-01-short-repeats
python3 -B "$short/replay.py" "$capture/replay.jsonl"
python3 -B "$short/summarize_repeats.py" "$capture/replay.jsonl"
```

## First split

The diagnostic checkout `38cc4ca07b16018a24c63b3cd8b993b6aaaf9837`
adds count-only writes at five boundaries to control
`d8d80ee3919b23dd540b6639cc85b0bbe866354f`. It never enters the
candidate package. [The resulting counts](results/diagnostic.json)
cover every request, including the 2,112-prompt fill. Reduce them with

```sh
python3 -B "$exp/admission.py" cache/screen/admission-0101.tsv "$capture/replay.jsonl"
```

[The timer probe](timer.py) runs in the installed image with the same
event loop as the API server. Run it before timing.

```sh
docker run --rm --pull=never --network=none --entrypoint python3 \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$PWD/$exp:/review:ro" spark-ds41f:exp-candidate-92-r10 -B /review/timer.py
```

In [100 isolated submissions](results/timer.txt), uvloop dispatched
the 400 µs callback early every time. The median time from submit to
send was 2.8 µs. The real server flushed a singleton in 25, 25 and
131 µs on the three natural loops that split. The first other client
submitted 973, 6,185 and 1,048 µs after that flush, respectively.
In each case the engine woke with one request and an unknown count,
stopped collecting after 473, 476 or 441 µs and scheduled one prompt.
The other three joined separately. All 24 rounds in each affected loop
remained split. All 24 in each of the other three loops stayed together.
Every loop hit the same saved depth. The standard score checks passed
and the three scored cohorts had the same identity. The minimum free
memory during the measured part of the trace was 11.43 GiB.

The API's count describes only requests already flushed together.
Preprocessing converts the message into a Request and a wave number,
then the queue reader looks for the count on that pair. All idle wakes
in this trace therefore saw zero. Restoring the stamp by itself would
have reported a *complete singleton* on each first split. That would
have ended collection even earlier. Waiting longer only when a reported
count exceeds the current group could not have helped these cases.

## One change to test

Collect unannounced arrivals for at least 2 ms from the idle wake.
At that point retain the old 400 µs gap from the most recent arrival
and the original 10 ms hard deadline. The 2 ms interval never slides.
Keep explicitly announced groups, busy arrivals, the API timer and
the client unchanged. There was one actual engine wake per 96 requests
both in the serial control and in each natural loop. This can add about
1.6 ms on a genuinely isolated request. A client delayed by several ms
can still miss the group. The change deliberately does not try to wait
out every straggler.

Keep the same control and workload at both ends of a pair of trial
boots. Compare response groups as observed by the client separately
from the engine diagnostic. Measure the larger returning workload
only if the short screen warrants it.

## Checks and repeated starts

Use the [short replay](../2027-01-01-short-repeats/replay.py) unmodified,
with the [trial order](boots.txt) and [checkout map](boots.json).
The control and trial both use indexed lookup. In the directory containing
`controller/` and `startup/`, put each trial's four cumulative energy logs
in `power/<trial>/<rank>.csv`. These are the existing per-node NVML samples,
one reading about every 250 ms. Estimate joules from start of the first loop
to end of the sixth by linearly interpolating the adjacent samples on each
node. Include inter-loop gaps. Also report the range obtained by taking the
inner and outer samples, assuming synchronized clocks. Energy here covers
boards only. Boot and the initial fill are outside the six-loop interval.

```bash
exp=experiments/2027-01-01-short-admission
cp "$exp"/boots.{txt,json} "$root/"
python3 -B "$exp/cohorts.py" "$root" > screen.json
```

With only six independent starts of the natural loop per boot, changing the
fate of one initial group moves the observed share by almost 17 percentage
points. To test that sensitivity, use a separate checkout at
`87dd44df9651c215cefff2920d9ee986d4173cda`. Before the first request,
a private random generator shuffles blocks containing 400, 1,000, 2,000
and 4,000 µs once each. Assign the next interval at each idle drain and
save the time, interval and initial and final counts after collection.
The smallest interval implements the original gap. The other intervals
change only the minimum wait on an unannounced group. Nothing in that
diagnostic selects a wait by prompt, user, cache status or observed result.

On each of two new boots use the same common fill as before, then start
128 independent closed loops. Keep four clients, four generated tokens
and the first 16 prompts of the original 96. This observes four rounds per
start. The shorter runs test whether the requests stay together. Use the
original uninstrumented trials for performance at 96 requests. Compare
only loops with one recorded wake. Count and preserve all other cases.
Verify every prompt, cache depth, text digest and the separate fresh
and repeated score cohorts. Keep the standard score check before each
boot's repetitions.

```sh
python3 -B "$exp/interleave.py" "$capture/replay.jsonl"
python3 -B "$exp/interleave.py" "$capture/replay.jsonl" "$checkout/cache/screen/collect-us-0101.tsv"
```

## Uninstrumented comparison

The [complete measurements](results/screen.json) cover both boots of each
checkout in [order](boots.txt). Each boot first passed the short standard
score check. The same three scored cohorts had matching identities, and
all saved depths, changed suffixes and text digests checked out. There
were no errors, preflight failures or increases in live swap. The
[focused tests](results/focused.txt) passed, including a simulated clock
for delayed additions and the hard stop under constant arrivals.

| Start | In groups of four / 576 | First token ms | Finish ms | Finish p99 ms | Tokens/s | Six loops J | First serial TTFT ms | Following 95 mean ms | Free GiB, minimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 1 | 480 | 72.08 | 102.00 | 127.9 | 156.46 | 2,123 | 11.1 | 26.54 | 11.27 |
| 2 ms 1 | 576 | 69.08 | 97.62 | 108.5 | 163.56 | 2,043 | 13.0 | 26.43 | 11.69 |
| 2 ms 2 | 480 | 72.17 | 101.66 | 126.6 | 157.00 | 2,121 | 13.1 | 26.57 | 11.24 |
| Control 2 | 576 | 69.20 | 97.53 | 111.9 | 163.74 | 2,044 | 11.8 | 26.37 | 11.73 |

At each setting 11 of the 12 loops stayed together. Gaps of 2, 5 and
10 ms gave identical classifications. The mean completion difference
was 0.13% and the energy difference 0.06%. Both are below repeat spread.
The first serial request took 1.6 ms longer on average. The next 95
averaged 26.45 and 26.50 ms to first token, respectively.

Other cohorts moved in both directions. The changed suffixes grouped on
both trial boots and split on both controls, shifting mean completion
from 247.68 to 183.15 ms. The two 24-client fills ran at 192.06 and
194.91 tokens/s on the control and 188.35 and 181.98 tokens/s on the trial.
The 4.3% lower mean warrants caution even though the closest pair was
within the larger boot spread. Deliberately aligned clients completed
in 96.52 and 97.03 ms. The 1+3 and 2+2 staggered cases averaged 92.73
and 94.92 ms before, 92.73 and 95.36 ms after. For the entire short screen
from fill through changed questions, energy rose from 14.23 to 14.25 kJ.
The small number of independent starts limits these comparisons.

## Choosing a narrower rule

The [first](results/gtime-1.json) and [second](results/gtime-2.json) interval runs
had exactly one engine wake in every loop. In each record the compact loop
rows list the wakes (interval in µs, requests initially queued, requests
after collection), the first-token groups and the mean first and last token
times in ms. The two boots started at different positions in the shuffled
blocks because earlier work also consumed intervals. Both standard checks
and both comparisons of repeated with fresh scored requests matched.
Neither boot increased swap. Measured memory headroom stayed above 11 GiB.

| Initial window | Full loops on boot 1 | Full loops on boot 2 | Full loops overall |
| --- | ---: | ---: | ---: |
| 0.4 ms | 28/32 | 28/32 | 56/64 |
| 1 ms | 30/32 | 31/31 | 61/63 |
| 2 ms | 32/32 | 31/32 | 63/64 |
| 4 ms | 32/32 | 33/33 | 65/65 |

Nine of the eleven split groups started with one request in the queue.
Two started with two. The longer initial window recovered most groups,
but its cost on an already complete group buys nothing. Reject an
unconditional extension. Restore the original EngineCore drain, including
the original quiet gap for unknown counts.

Test using the last observed frontend group size as a hint. Only when
there are fewer buffered requests than in the previous flush, leave up
to 2 ms from the first buffered submission for siblings to begin rendering.
Reaching the previous count ends the extension. Never wait beyond the
original deadline. Keep the same timing when the preceding group had
one request, for an equal or larger group, and on the busy bypass. The
first isolated request immediately after a group can still pay the extra
wait. The first burst after serial use has no history to help it. The
hint contains no request or cache data and cannot decide which requests
run. Compare with the original two controls. The input, metrics and
client stay unchanged.

## Reproducing the two extra short runs

Check out `809216333ef2dfdce823d8bcf3f4f9cf31fd2ca5`. It changes only
the idle API collector and its tests relative to the revision 10
package. Use the same short commands and checks above. After each
regular screen, still on the same engine, run an independent namespace
and the additional equal-length loops, with no count instrumentation.

```sh
python3 -B "$exp/interleave.py" "$capture/more.jsonl"
python3 -B "$exp/interleave.py" "$capture/more.jsonl" /dev/null
```

With no event file, take the total of `groups == [4, 4, 4, 4]` over the
128 loop rows. This run measures client observations. No engine counts
can be inferred from that file. Keep the energy interval for the original
screen unchanged. For the new comparison reuse the two base entries of
`boots.txt` and replace the two trial entries with `ghint-1` and `ghint-2`,
using the checkout above for `collect2048`.

The [diagnostic differences](diagnostics/) reproduce the runtime sources
if the short-lived trial branches are unavailable. In a separate checkout
at `bc1835f834b466e9e1f920c67caca36f676c901f`, add this experiment directory
and use the original revision 10 profiles. With a fresh checkout for each
arm, apply one of `counts.diff`, `fixed.diff` or `refill.diff` via
`git apply --unidiff-zero`. For the shuffled intervals apply `durations.diff`
after `fixed.diff`. These differences exclude tests, and the original
packages were measured from commits. Commit the reproduction before
deploying it. Only the refill behavior is in the new installed package.

### Refill measurements

The [11 focused tests](results/refill-tests.txt) passed. The [full
replays](results/refill.json) matched the controls for standard scores,
scored samples, output text and exact cache depths. The [extra starts](results/more.json)
matched the scored outputs of the two interval runs. Each loop compared
16 responses with a fresh control. All 256 had the expected 228-token hits.

| Boot | Grouped / 576 | First token ms | Finish ms | Finish p99 ms | Tokens/s | Six loops J | First solo ms | Following 95 mean ms | Min available GiB | Extra grouped loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refill 1 | 576 | 69.87 | 98.15 | 108.5 | 162.65 | 2,057 | 15.9 | 26.70 | 11.69 | 127/128 |
| Refill 2 | 576 | 70.27 | 98.55 | 108.2 | 162.02 | 2,070 | 13.6 | 26.84 | 11.24 | 128/128 |

Every first-token group in the 12 original loops had four clients, at
each of the 2, 5 and 10 ms gaps. The two control boots had 11 full
loops. In the extra 256 shorter loops, 255 stayed aligned. The one
exception split 1+3 for all four rounds. The existing 400 µs arm in the
separate shuffled diagnostic kept 56 of 64 together. The latter is a
directional control since it includes a counting hook and was run earlier.
It cannot establish the exact production split probability.

Mean completion went from 99.76 to 98.35 ms. The average of the two
within-boot completion p99s fell from 119.90 to 108.35 ms. Estimated
six-loop board energy fell by 0.95%, while whole-screen board energy rose
by 0.72%. Both the per-loop energy effect and the mean latency change
are smaller than control spread. The 96 new suffixes completed in 183.14
and 182.77 ms, compared with 249.08 and 246.27 ms. In both of those
comparisons the trial grouped and the control split. A fixed per-request
speedup should not be inferred.

Moving from four clients to one cost 3.30 ms on average on the first
request. The nominal extra wait is at most 2 ms, but total measured
latency also includes scheduling and execution. For the other 95
requests the means were 26.45 and 26.77 ms. The mean finish times at
forced 4, 2+2 and 1+3 arrivals changed by +1.06, +0.98 and +0.30 ms.
The 24-client fills ran at 191.04 and 175.50 tokens/s, a 5.28% lower
average than the two original controls. The first matched the first
control's group sizes, draft counts and acceptances. The second showed
67 isolated first tokens compared with 15 in each control. Neither
preempted a request. This is a risk for high concurrency. Cross-check
the same fill after the longer installed workload on both images.

## Installed comparison

Use the [previous installed procedure](../2027-01-01-short-repeats/installed.md#reproduction)
at deployment commit `a598b4e476a31121817611de72150d2cbed3e186`, with
`spark-ds41f:exp-candidate-92-r10b` and the same installed profile.
The base for `git diff --check` is `bc1835f834b466e9e1f920c67caca36f676c901f`.
Compare the package with `809216333ef2dfdce823d8bcf3f4f9cf31fd2ca5`.
Its Git tree is `4eeb1978a319755b16439e4846af19fcab14d92e`.
Add `tests/v1/core/test_idle_burst_coalesce.py` to the focused test list
and verify the installed collector also matches its build source.
The first staging attempt detected two helper names already used during
the earlier build. It stopped before mounting the source or building.
Keep those files and use new names.

Use the same age and capacity checks, including the repeated 24-client
fill. Keep the two installed revision 10 runs and the two repaired
256-entry runs as controls. Compare all scored cases with matching
inputs, all preserved and missed continuations with their appropriate
references and all common-prefix text digests across builds.

```sh
python3 -B "$exp/returns.py" "$root" installed10b-1 installed10b-2 > returns.json
```

### Installed results and decision

The [image receipt](../2026-12-29-candidate-92/receipts/image-r10b.json)
records the build on the ring head. All 31 offline doctor checks passed.
The clean vLLM, TileLang and SparkNet series applied, build check passed,
and the release catalogue reported zero problems across 359 selected files.
The host suite ran 1,400 tests with two skips. Both hardware cases passed
in the image. All 191 focused tests passed with 14 warnings. The prebuilt
readers loaded and the three installed Python modules matched the build
sources. The controller checked one immutable digest and the same detached
deployment commit on all four ranks before each boot.

The [two installed runs](results/returns.json) matched revision 10
for prompt hashes, scored controls, log probabilities and chosen token
IDs on the 96 pressure probes, aged responses and common-prefix text.
Each retained all eight true continuations after 288 intervening
requests. There were no incorrect history reuses in the changed
questions. Comparing like histories matters because a new reconstruction
can legitimately differ from a saved continuation. Neither boot had a
preemption, increase in swap or engine error. Minimum available memory
was 11.57 and 11.39 GiB. Each boot recorded 7,950 successful requests
in the capacity measurements.

| Metric | Repaired 256, boot 1 / 2 | Revision 10, boot 1 / 2 | Revision 10b, boot 1 / 2 |
| --- | ---: | ---: | ---: |
| Returning chats, mean first token ms | 530.96 / 534.91 | 386.51 / 383.54 | 386.54 / 382.69 |
| Worst returning mix p99 ms | 783.1 / 785.2 | 704.2 / 788.9 | 674.4 / 733.1 |
| Generated tokens/s | 127.08 / 127.01 | 164.43 / 164.08 | 163.26 / 163.96 |
| Four-board energy kJ | 128.94 / 129.62 | 112.89 / 113.62 | 112.59 / 112.90 |
| Short repeats after pressure, first token ms | 64.83 / 65.05 | 65.10 / 77.71 | 70.15 / 69.70 |

Use the same averaging and energy intervals as the [previous installed
comparison](../2027-01-01-short-repeats/installed.md#decision). Each
boot averages three 16-client returning chat mixes equally. Throughput
includes all clients in those rounds. Energy covers the full capacity
workload on four boards, excluding startup and the separate age probe.
The two base comparisons answer different questions. Compared with
revision 10, returning TTFT changed by −0.11%, throughput by −0.39%
and energy by −0.45%. All three are inside repeat variation. The two
runs reached within eight tokens of the previous answer on 874 and 880
of 1,024 returns, compared with 879 and 884 before. Relative to the
repaired 256 scan the new package reduced return TTFT by 27.83%, raised
throughput by 28.78% and used 12.79% less energy. This comparison also
includes the indexes and other intervening engine changes. It does not
isolate capacity or compare against an equally indexed 256.

In the loaded comparison, 24-client fill throughput averaged 172.49
tokens/s against 173.37 on revision 10 (−0.51%). Short repeats came in
24 groups of four on both boots, compared with 24 groups of four on one
control and 48 pairs on the other. Mean finish time fell from 104.19
to 98.15 ms. The already aligned control was faster at 92.86 ms. First
token latency on short repeats remained 7.68% higher than the repaired
256 scan. On changed questions the mean finish time fell from 243.72
to 182.27 ms. The control split twice and the new package stayed grouped
twice. Those are two observations per build.

Keep the bounded API refill in candidate 92. It reduced splits in the
extended check and preserved the returning-chat gain. It cannot guarantee
complete groups, speed up an already aligned wave, or avoid a possible
wait on the first smaller group. Watch the isolated 24-client fill and
group-to-solo transitions during qualification. This screen covers the
Python API on the four-node ring only. No released baseline, promoted
recipe or benchmark suite changed.

All four nodes returned to their original idle state. The isolated KV
payloads and JIT caches were cleared and the reservation was released at
18:04 UTC on 1 January 2027.
