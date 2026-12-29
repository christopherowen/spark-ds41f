# Handoff, 29 December 2026, 08:35 UTC

For somebody who knows nothing of this work. Everything is committed and pushed; nothing runs or waits on any node or on the Mac. Outstanding, in this order: **A** tests and a check on dgx2 (about 40 minutes), **B** the visit on four Sparks (2 hours 10 minutes),
**C** smaller runs on one Spark. A comes first: if its check finds a fault in the kernels, it touches answers of the candidate.

## Before anything starts on a node

- candidate-91 goes first, whatever its number. At 08:28 UTC r20 held all four nodes until 10:30, and a restart of the nodes was likely.
- Look at `~/spark-hold.json` and `~/spark-request.json` on the node **and** on dgx1. A hold that is not yours, or any request, means wait. One request may be ignored: dgx4, `rework-921-923-32` of 6 November. (`spark-request-aldrise-compliance.json` on dgx1 is old, too.)
- Set your own hold with holder, end and heartbeat, and remove it at the end. Write `uptime -s` into the record: do not compare runs from before a restart with runs after it.
- `git fetch` takes only full commit names of 40 digits. After an engine has stopped, wait for 110 GiB of available memory.

## A. dgx2 (any single empty node): unit tests, and the differing bytes (F16)

**What is open.** On one Spark a layer whose experts are all in memory runs through "tickets", one that has to read runs in "waves" or "strips". On 29 December, dgx2, 05:46 to 05:50 UTC, the two gave **other bytes at 2,048 rows**, and the same bytes at 8,192 and 32,816.
They must agree, or an answer depends on what was in memory. Seen once. Reading the code found no fixed cause. The suspicion: the ticket kernel drops its cache lines with `discard.global.L2` after each piece of 256 columns, and the next piece writes the same lines soon after.
Two to four Sparks run a kernel of the same kind (`_l2_ticket_bands`). Details: README of `experiments/2026-12-29-room-in-prompt-kernels` on `exp/2026-12-29-room-in-prompt-kernels` (`08827fd2985e487a014d5de3764f30eb6d8bac45`).

**Commands,** from the Mac, in a checkout of that branch:

```
cd experiments/2026-12-29-room-in-prompt-kernels
ssh dgx2 mkdir -p kernel-timings && scp slot.sh hold.sh dgx2:kernel-timings/
ssh dgx2 'docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null && echo image there; docker ps; df -h ~ | tail -1; uptime -s'
ssh dgx2 'cd ~/kernel-timings && bash hold.sh set 2026-12-29T11:20:00Z || exit 1; setsid nohup bash hold.sh beat > /dev/null 2>&1 < /dev/null & setsid nohup bash ~/kernel-timings/slot.sh 11:20 > ~/kernel-timings/slot.txt 2>&1 < /dev/null &'
ssh dgx2 cat kernel-timings/slot.txt          # ends with SLOT ENDED; results in ~/kernel-timings/out
ssh dgx2 'bash ~/kernel-timings/hold.sh drop' # after the small results are saved
```

The end time is an example: 45 minutes after the start. If r12 has been deleted, set `IMAGE` in line 5 to the candidate's image. Afterwards delete `~/kernel-timings`, `~/kernel-limits` and `~/kernel-limits-b` (some files belong to root: remove them through a container).

**Reading it.**

| File in `out` | Question | Then |
|---|---|---|
| `steady.jsonl` | every way 12 times against a sum that PyTorch computes: which way is wrong, how often, and is the ticket kernel right without `discard`, or with it only in the last piece? | below |
| `agree.jsonl`, `agree-r4-6.jsonl`, `agree-r18.jsonl` | from which row count the ways differ (600 to 8,192), on today's code, on rounds four to six (`8705c124767`) and on r18 | the ledger wants: which commits have it, and whether 1,024 to 2,047 rows or 4,096 are affected |
| `discard.jsonl` | time of the three ticket kernels | what the cure costs |
| `join-*`, `strips-*`, `joint-*`, `scratch-*` | unit tests of the four branches that have had none | their READMEs, and rule C below |
| `panels-2.jsonl` | second run of tickets against strips | the table in that README |

- **Only the ticket kernel as it stands is wrong:** a fault in the candidate. Tell the coordinator at once. The cure is the third ticket kernel, which drops the lines only in the last piece (`ticket_kernels` in `expert_kernels.py`); it gets a branch of its own on rounds four to six, with a test that repeats the comparison.
- **A wave or a strip is wrong:** the same, but the cause is not known. The tool prints which order of adding gives the wrong value.
- **All right 12 times, and the ways still differ:** the harness; look at the rows it draws. **Nothing differs any more:** seen once, not reproduced; record it so, and do not call it solved.

## B. The visit on four Sparks

**What it decides:** whether the kernel changes of this branch go in for three and four Sparks, and whether the prefetch's rate (`fill`) does. Order: fill, base, kernels, kernels, base, fill, so that a slow drift counts for no arm; then one start without timing for the memory.

| Arm | Commit | Package in the start's `code:` line |
|---|---|---|
| base | `ac488f6223c997cb6e553a2b226fe721001a21e7` | `449a6f22c489` |
| kernels | `383accf9bf0a010deec5d1f477fa43cd03691bb3` | `f0520015f827` |
| fill | `fbcfb3ada0ead6a6e72724b8468503660f7e477c` | `dde281b492e1` |

**Needed first:** the image that this branch's `experiments/2026-12-27-candidate-91/tp4.json` names (r19 today) on all four nodes; clean checkouts at `~/projects/spark-ds41f` on all four; 60 GB of free disk each; no container; on dgx1 `~/projects/two-spark-window/cache/two-spark-source`
(texts for the short prompts, there at 08:28) and `config/nodes.json`; ssh from dgx1 to 10.0.1.71 to .74.

**1. The holds,** from the Mac; stops at the first node that is not free (then remove the ones already set):

```
END=2026-12-29T18:40:00Z
for h in dgx1 dgx2 dgx3 dgx4; do ssh -n $h 'f=~/spark-hold.json; [ ! -e $f ] || { echo "held by $(jq -r .holder $f)"; exit 1; }; [ -z "$(docker ps -q)" ] || { echo "a container runs"; exit 1; }
  jq -n --arg t "$(date -u +%FT%TZ)" --arg e '$END' "{holder: \"kernels-for-the-ring\", since: \$t, expected_end: \$e, heartbeat: \$t, rule: \"timed boots on four Sparks; nothing else on this node\"}" > $f; echo "$(hostname) held, up since $(uptime -s)"' || break; done
```

**2. A look without a start, then the series,** on dgx1. The script must lie outside the checkout, because it changes the checkout's commit. The time is the last moment at which anything may run (UTC, today); allow 2 hours 30 minutes.

```
C=383accf9bf0a010deec5d1f477fa43cd03691bb3
mkdir -p ~/kernels-for-the-ring && cd ~/projects/spark-ds41f && git fetch -q origin $C && git show $C:experiments/2026-12-29-kernels-for-the-ring/ring.sh > ~/kernels-for-the-ring/ring.sh
ARMS="base=ac488f6223c997cb6e553a2b226fe721001a21e7 kernels=$C fill=fbcfb3ada0ead6a6e72724b8468503660f7e477c"
PLAN=1 bash ~/kernels-for-the-ring/ring.sh $C 18:30 $ARMS -- base-1
setsid nohup bash ~/kernels-for-the-ring/ring.sh $C 18:30 $ARMS -- fill-1 base-1 kernels-1 kernels-2 base-2 fill-2 base-log > ~/kernels-for-the-ring/ring.txt 2>&1 < /dev/null &
tail -5 ~/kernels-for-the-ring/out/summary.txt
```

`PLAN=1` moves the checkouts to the commit and back and prints the start's plan; it starts nothing. `ring.sh` keeps the heartbeats, checks holds, containers, disk and memory before every boot, stops only its own engine (`spark-ds41f-kernels-ring`), puts the checkouts back, and ends at the first boot that fails.
`touch ~/kernels-for-the-ring/stop` ends it before the next boot. Called again, it leaves out the boots that are done. **It has never run as a whole:** watch the first boot.

**3. Evaluation,** in a checkout of this branch, with `OUT=~/kernels-for-the-ring/out`:

```
python3 ring_compare.py $OUT base kernels       # answers of all boots first, then every kind, per cent, less is faster
python3 ring_compare.py $OUT base fill
python3 short_prompts.py compare $OUT/base-1/short.json $OUT/kernels-1/short.json    # and 2 with 2
python3 start_memory.py $OUT                    # free blocks before each start, and what it took from them
python3 start_memory.py $OUT/base-log           # compactions between the tidying and the large allocation
```

**4. Rules, written before the first boot.** A gain or a loss is a kind in which both boots of an arm lie on one side of both boots of the base. Each of these is a kind of its own: decode with one request, with four, the grid's steps by rows, the first token by length.
- The answers must be the same, tokens and probabilities. If base-2 differs from base-1, the ring does not repeat itself, and that comes first. If an arm differs, it does not go in before the cause is known.
- *kernels:* expected 0.4 to 1 ms less a decode step, first token of 409 to 511 tokens sooner, prefill at 32K level. A loss: find the change that acts there with the grid (`5109a5996f5` is this branch without changes 6, 7 and 8) and take that one out, or keep it to the rows where it wins.
- *fill,* rule of the agent that built it: a gain in one kind and a loss in none, it goes in. Level everywhere, it goes in too, for what it gives one Spark, and the record says that the ring gains nothing. A loss in any kind: it stays out for the ring until 180 and 200 GB/s have been tried.
  Controls: 72 to 96 rows and prefill at 32K must be level, because above 64 rows no prefetch is issued. Expected: level to a small gain, a loss is possible. The older figure of 4 to 12% is not to be used. To merge is only `f673afb8e80`. Its record: `experiments/2026-12-28-weights-in-the-l2`, "The ring boots", on `exp/2026-12-29-prefetch-rate-on-the-ring`.
- Two boots of one build lay this far apart before, in per cent. Ring: grid 0.02 (2 to 6 rows), 0.27 (8 to 16), 0.62 (24 to 48), 0.30 (72 to 96); one request 0.32; eight 0.13; 16 0.19. Three Sparks: 0.4 to 2.1, prefill at 32K 0.78. Below these a difference says little.
- *Memory:* the question is row `large-memory-before-compaction` in `queue.md` of `exp/2026-12-29-changes-by-shape`. The nodes are fresh after a restart; the used side is the start of 07:28 UTC: on dgx3 it took 78 GiB in its largest 30 seconds, none from 512 MiB blocks, 71% from 32 to 256 MiB, 1.7% from below 2 MiB.

**5. Afterwards:** results into this README, the fill's into its record, copy `out` without the engine logs into this folder, remove `~/kernels-for-the-ring` and the four holds, tell the coordinator and the keeper of the ledger.

### What changes with r20

Compare `git rev-parse R20:packages/spark_ds41/spark_ds41` (first 12 digits) with `449a6f22c489`.
- **The same:** merge r20 into this branch only for the image in `tp4.json`, push, and use the new tip for `C`. The arms stay.
- **Different:** all three arms need r20, or the comparison mixes two changes. base = r20. kernels = r20 merged into this branch. If r20 has the read-ahead (`aae0007ffbc`), take `exp/2026-12-29-kernels-with-read-ahead` (`4ced920dabe2541160cbe594b22e6f7f8e1592cb`) for it instead, where the one conflict (`mhc.py`: the marks come
  off first, then the kernel for those rows) is solved; merge this branch and r20 into it. fill = r20 merged into `exp/2026-12-29-prefetch-rate-on-the-ring`. Run the unit tests of the merged kernel branch before the visit, and read the merged lines: a merge without a conflict was wrong once that night.
- The first candidate with both `kernels` and `fill` gets one look at both together: the kernels change `wo.py`, which reads the prefetched weights.

## C. One Spark, afterwards

1. **Shared engine with five states,** 20 minutes: `HOLDER=... experiments/2026-12-29-copy-and-read-ahead/boot.sh OUT HHMM` from a clean checkout of `exp/2026-12-29-copy-and-read-ahead` (`b512269b87e8929b541398b9e6354b7cc0a41885`) at `~/copy-and-read-ahead/repo`. Only after `join-*` have passed. If `scratch-file` fails, take the state `once` out of `both.py`.
2. **Boot of this branch,** 10 minutes: `one-spark.sh OUT HOLDER END kernels-1` from a clean checkout at `~/projects/kernels-for-the-ring`, with `41d35e737bcfc3355f83109719574683302636da` and `e7e50411a5063c10af7e4ce0af2105ebb4ff8145` fetched; `PLAN=1` first. It compares with base boots of rounds four to six on the same node; on another node, or after a restart, run its own `base-1`.
3. Both need one Spark's packed Engram files (about 105 GB each; dgx2 had them at 08:05 UTC, dgx1 does not).

## Proven, and not

| Proven | Number |
|---|---|
| Unit tests of the changed kernels, `70efc9dfbcc` to `0da2b26b84a` | all passed, 441 to 1,128 a group; table in the README |
| Kernels alone | bands 1.7 to 4.6% (three Sparks) and 2.2 to 3.4% (four) of a layer's experts; the directive up to 17% on four Sparks' grouped projections; finalize 1 to 11% at 128 to 207 rows |
| `fill` on one Spark, two boots each | one request -0.1%, four +0.9%, 44 of 44 answers the same |
| Experts without the copy | 63 tests; the copy costs a layer in two waves 2.5% at 2,048 rows, 9.5% at 8,192, 13% at 32,816 |
| Rounds four to six on four Sparks | start and answers as recorded, 07:28 UTC |
| `ring_compare.py`, `start_memory.py`, the logging functions of `ring.sh` | tested on recorded files, and over ssh on `storage` |

**Not run:** any engine with the kernel changes; `ring.sh`, `slot.sh` and `one-spark.sh` as a whole; every unit test of `prompt-tiles-in-strips`, `prompt-scratch-once`, `kernels-with-read-ahead` and `copy-and-read-ahead`; the check for F16.

## What must not be done

- No logger beside a timed boot: it locks the kernel's free lists just while the engine takes its memory. That is why `base-log` is a start of its own.
- Do not start release 1221 again, and end no window with `window close`: the owner does not want it. A hold is removed by deleting its file.
- Do not merge `copy-and-read-ahead`: it holds measurement patches. Do not merge `dead-expert-rows` again: 1.2 to 5.1% slower. If it is ever wanted, revert `4870ebc3d8e` and `15cfe9117b6` first, or git leaves its code out silently.
- Do not move `exp/2026-12-29-proven-next` (`09ae09fccde`): others build on it. No branch may contain `569d197ceb2`, `493b8aaeda6`, `ca44cd5547e` or `22cf6915478`: the GPU reads host memory there that is neither CUDA's nor locked and registered, which can hang or give wrong words.
- `ring.sh` never gets `--change-shape`. A refusal there has a reason.
- Do not compile or run tests on the Mac, and make no new checkouts there.

## My branches (`exp/2026-12-29-...`)

| Branch | Tip | State |
|---|---|---|
| kernels-for-the-ring | this one | all kernel changes, waits for B and C2 |
| kernels-with-read-ahead | `4ced920dabe` | the form for a candidate that has the read-ahead; untested |
| copy-and-read-ahead | `b512269b87e` | tests only |
| room-in-prompt-kernels | `08827fd2985` | F16 and the prompt timings |
| experts-without-the-copy | `ab0c8a5fe0b` | tested and timed alone, waits for C1 |
| prompt-scratch-once | `0d8b724cafa` | needs the one above; untested. Calculated: 0.5 to 0.7 s of a 138,400-token prompt |
| prompt-tiles-in-strips | `ad7a08df45a` | four Sparks, 258 to 409 rows; untested, comes to the ring with a later visit |
| split-attention-without-copies | `7c362b80b88` | unit tests passed, waits for a boot on two and three Sparks |
| mma-throughput-for-candidate-91, finalize-blocks-alone, attention-pair-for-candidate-91, small-kernel-limits, drafter-head-two-blocks, drafter-head-empty-rows | `0b110a13c7c`, `f1386fba61f`, `00742361a24`, `96ad5df3f49`, `418f9c3a353`, `cba270e4931` | single changes, kept for review by cluster shape |
| locked-host-memory-r16 | `48ab5807a12` | for r16; rounds four to six have the fix |

An idea without code: the loader's ring in `_bounce.c`, line 143, needs one `mlock` to be locked as well as registered.

## Outside Git

- `~/contiguous-memory` on dgx1, dgx2 and dgx4: the log of free blocks from 01:41 to 08:16 UTC, every 30 seconds. It holds the used side for B (07:28 UTC); dgx3's is in Git on `exp/2026-12-29-contiguous-memory`. Copy the four-Spark start out of it when the nodes are free: `FROM=07:28:00 TO=07:33:00 python3 start_memory.py FILE`.
- On dgx1 `~/projects/two-spark-window/cache/two-spark-source`: the texts for `short_prompts.py`.
- On the Mac `/private/tmp/claude-501/s/511164611548/scratchpad/slot`: originals of `slot.sh` and `hold.sh`, the same as in Git. Nothing there is needed.
- On the nodes there is nothing of this work: no folder, no container, no hold (looked at 08:28 UTC).
- The Mac's two checkouts, both clean: `/Users/christopherowen/projects/spark-ds41f/worktrees/kernel-limits-on-gains` (this branch) and `/Users/christopherowen/projects/spark-ds41f/worktrees/fix-gpu-host-reads` (`exp/2026-12-29-room-in-prompt-kernels`).
