# One Spark: send guesses for the next layer well

- **Date:** 2026-12-28
- **Status:** steps 2 and 3 and a changed step 4 are kept (one request 19.22 to 20.04 tok/s). Still open, on the DGX nodes: four requests with step 4 once more, the copy kernel, and the replays
- **Base commit:** `36ea7f81485` (`exp/2026-12-28-start-kernels-before-reads`, one code commit on candidate-91 r10 `3110838d417`)
- **Variable:** `spark_ds41`, in three steps that build on each other (below: 2, 3 and 4). Profile, image, model and requests stay the same.

## Question

While a layer runs, the engine guesses experts of the next layer and reads them early. A replay of recorded decode steps
(`2026-12-28-read-two-layers-ahead`, branch `exp/2026-12-28-read-two-layers-ahead`) says that a step of 134.9 ms loses
6.4% of its time if these guesses are sent at better moments and name better experts. Is that so in the engine?

| Step | Change | Replay, all so far |
|---|---|---:|
| 1 | A layer's kernels are launched before guesses are sent (commit `36ea7f81485`, from `2026-12-28-start-kernels-before-reads`) | 1.3% |
| 2 | Between a layer's routes and the reads of its missing experts nothing else is sent | 3.2% |
| 3 | Better names: a correction of the guessed router scores, learned while serving, and a learned chance for every guess | 5.8% |
| 4 | Guesses are sent while the CPU waits, for reads and for the next routes, with at most 8 MiB with the drive instead of 16 | 6.4% |

## Rule, written before any run

On one node, in this order: r10, step 1, steps 1+2, 1+2+3, all four, all four, step 1, r10. Step 1 is an experiment of its
own, so it is the base here, and the two boots of r10 are a reference only. Keep steps 2 to 4 if

- both boots of the final state beat both boots of the base in decode with one request, prose and code together, by at least 3%,
- decode with four requests and the first token of long prompts are not slower by more than the spread of the two base boots,
- every answer at temperature 0 is the same in all eight boots.

The boots between only show where a loss comes from. If the final state fails, a step that passes by itself needs its own
two boots before it is kept.

**Changed at 16:10 UTC**, when the first boot of r10 was measured, that of step 1 nearly, and none of steps 2 to 4: the minimum
of 3% is gone. Each step is judged by itself against the step before it, and is kept if both of its boots beat both boots of that step
in decode with one request, however little, and nothing else gets slower beyond the spread. For that, steps 1+2 and 1+2+3 get
a second boot after the eight.

## Results

Two boots of each step on spark-0016, 15:40 to 18:57 UTC, in the order r10-1, 1-1, 12-1, 123-1, all-1, all-b-1, 1-2, the screens, all-d-1, 123-2, 12-2, all-d-2. 40 answers a boot.

| | r10 | 1 | 1+2 | 1+2+3 | 1+2+3+4 (all-d) |
|---|---:|---:|---:|---:|---:|
| **One request, tok/s** | 18.955 | 19.214, 19.220 | 19.651, 19.716 | 19.849, 19.845 | **20.035, 20.044** |
| gain on the step before, mean | | +1.4% | +2.4% | +0.8% | +1.0% |
| prose | | 17.56, 17.52 | 17.85, 17.89 | 18.03, 18.01 | 18.20, 18.24 |
| code | | 21.22, 21.29 | 21.86, 21.96 | 22.08, 22.10 | 22.29, 22.25 |
| GB read per 1,000 tokens | | 424, 424 | 403, 402 | 426, 426 | 420, 421 |
| **Four requests, tok/s** | 26.525 | 26.793, 26.839 | 27.567, 27.373 | 27.465, 27.668 | 27.810, 25.702 (see below) |
| First token, 400 to 3,500 tokens, s | 7.719 | 7.671, 7.684 | 7.690, 7.724 | 7.715, 7.723 | 7.728, 7.692 |
| First token, 30,000 tokens, s | 14.215 | 14.225, 14.175 | 14.192, 14.225 | 14.227, 14.277 | 14.166, 14.269 |
| First token, the 16 short prompts, s | 1.688 | 1.687, 1.686 | 1.695, 1.691 | 1.722, 1.698 | 1.700, 1.704 |
| Lowest free memory, GiB | | 4.02, 3.99 | 4.05, 4.09 | 4.04, 4.10 | 4.06, 4.08 |
| Answers as in the first boot of step 1 | 40 | 40, 40 | 40, 40 | 40, 40 | 40, 40 |

- **Step 2 is kept.** Both boots beat both of step 1 with one request (+2.4%) and with four (+2.4%), and it reads 5% less.
- **Step 3 is kept.** Both boots beat both of step 2 with one request (+0.8%). With four requests the two steps are equal (means 27.57 and 27.47).
- **Step 4 is kept in the changed form all-d.** Both boots beat both of step 3 with one request (+1.0%).
- **All four steps** give 5.7% on the one boot of r10 with one request, and steps 2 to 4 give 4.3% on step 1. The replay's times would give 5.4% for steps 2 to 4.
- **The slow run with four requests, all-d-2 (25.70 tok/s).** Its two prose groups were normal (27.58 and 27.73 tok/s; 27.31 and 27.61 in all-d-1). Its two code groups were not (24.74 and
  23.32; 29.86 and 26.66 in all-d-1): their last answers came 7.0 and 5.4 s later, with nearly the same GB read. In each of them the drive fell to a flat 6.3 to 6.5 GB/s, from 18:53:48 to 18:54:02 and from
  18:54:42 to 18:54:54 UTC, where it gives 12 under the same load (`runs/disk-all-d-2.txt`). About 67 GB less in each phase is 5.5 s or more at 12 GB/s, so the phases explain the loss.
  - It is not the engine asking for less or for more: the size of the reads stays at 127 KiB, almost nothing is written, and in the ten minutes before, the drive had read no more than in the other boots. No
    other decode group shows such a phase while the drive was sampled (from 17:54 UTC on: all-d-1, 123-2, 12-2 and two screens).
  - **Very likely heat.** The drive's own counters on spark-0016, read afterwards, show 14 slow-downs because of heat, 270 s in all; the drives of spark-0013 and spark-0015 show none. The counters have no
    times, so they do not prove that these two phases are among the 14. But a flat cap at half the speed under load fits, and a few minutes after the boot the drive's sensors read 68 and 73 degrees C.
    The kernel log has nothing.
  - All requests in the engine's log come from the node itself. Short logins every 12 and every 32 s ran through the whole boot, also through the normal groups; they are not from this experiment, whose own
    logins (18:49:46, 18:53:14 and 18:56:11) fall outside both phases.
  - So the claim that all-d is not slower with four requests rests on one undisturbed boot, and needs one more.
- **A small cost:** the first token of short prompts comes about 0.01 s (0.6%) later from step 3 on, with 0.2 to 0.4 GB more read before it. Of long prompts it is unchanged within the spread.
- **Eleven full boots** are in `runs/`. Not run: the second boots of r10, a reference only, and of step 4 as planned and all-b, which were replaced by all-d after one boot each: 19.800 and 19.792 tok/s with one request, 27.434 and 27.672 with
  four, first tokens 7.73 and 7.70 s (400 to 3,500 tokens) and 14.27 and 14.19 s (30,000), 40 of 40 answers as in step 1.
- `all-2` and the first tries of `all-b-1` and `123-2` were refused or stopped before they had a result, because the list of boots was changed while one started. `runs/` does not have them.

`runs/tables.txt` has the full tables, also the times and counts of the slot pool; `runs/NAME/` has the client's record of each boot.

### Which form of step 4

Step 4 as planned gained nothing. Short screens looked for the reason (one boot each, one request, 16 answers, all as in step 1), against step 1+2+3:

| Form of step 4 | One request, tok/s | |
|---|---:|---:|
| as planned (full boot) | 19.800 | -0.2% |
| all-b: starts one read a turn (full boot) | 19.792 | -0.3% |
| all-c: also collects one read a turn | 19.870 | +0.1% |
| all-c, only guesses with a chance of 0.35 or more (0.2 otherwise) | 19.962 | +0.6% |
| all-c with 4 MiB with the drive | 19.999 | +0.8% |
| both of these | 19.974 | +0.6% |
| all-d: shortly before the routes only guesses with a chance of one half or more start | **20.019** | **+0.9%** |
| all-d with 4 MiB with the drive | 19.927 | +0.4% |
| all-d, experts copied to their slots by a kernel | 20.111 | +1.3% |

The last one is a change of its own (`3a775cc76bd` of `exp/2026-12-28-copies-during-prompts`), here on the branch `exp/2026-12-28-send-guesses-copy-kernel`. It is not part
of the final state: its two full boots, and two of all-d on the same node, are still to come (see "Still open").

Two more screens show that the parts of step 4 belong together, against step 1+2+3: a least chance of 0.35 alone gives +0.1%, and 8 MiB with the drive without
sending while the CPU waits loses 2.4%, because the drive stands still sooner.

### What did not work, and why

- **Step 4 as planned.** It reads 120 MiB more a step, and about four more right guesses a step are in memory when their layer asks for them. That should save about 5 ms.
  But in half of the layers that wait for experts the drive is still busy with guesses when the routes arrive (16 of 31 ms of that wait, 3 of 32 ms in step 3), and the
  layer's own reads queue behind them. The waits for reads fall by 1.5 ms only, and the wait for the GPU grows by 3.9 ms. Every form that leaves less with the drive at that
  moment gains. all-d reads no more than step 3.
- **Less work for the CPU in each turn of the wait** (all-b, all-c) changed nothing by itself, so an overlong wait was not the reason.
- **Step 3 gains less than the replay said (2.6%).** Six more guesses a step are right, but five of them are still queued or being read when their layer asks for them. The
  new kernels are not the reason: they take 0.06 ms a step more in the engine's graph (`runs/kernel-cost.txt`).
- **The replay has no copies.** Experts go from the staging memory to their slots through the GPU's copy engine, in the order of the reads, guesses and needed ones alike. Beside
  running kernels that engine moves about 10 GB/s (`2026-12-28-copies-during-prompts`), less than the drive's 13. With copies by a kernel the wait for the GPU falls from 44.4 to 43.1 ms a
  step (42.2 in step 3), so the copies are part of that wait. The rest is not explained.
- **The drive still stands still for about 30% of the time** with one request (`runs/disk.txt`, every 10 s: 13 GB/s while it reads, 66% busy in all-d-1 and 67% in 123-2, pauses between requests included).

## For whoever integrates this

- **Branch:** `exp/2026-12-28-send-guesses-merge`, one commit a step. **Base:** `36ea7f81485` (`exp/2026-12-28-start-kernels-before-reads`, step 1, on candidate-91 r10). It has to go in first.
- **Commits, in this order;** each needs the one before it, because they change the same functions:
  1. `9c894c05a60` step 2: Collect what has arrived at the start of a layer without sending guesses
  2. `30f207b322d` step 3: Name the next layer's experts with corrected router scores and learned chances
  3. `734dfadaa6c` step 4 in its final form (all-d): Send guesses while the CPU waits, but only likely ones shortly before the next routes
- Their `packages/` is the same as on this branch, where step 4 is four commits. The measured all-d (`dd9c7094b68`) differs from it in one comment.
- `_native.py` has `ABI_VERSION` 12. Another branch that also raises it needs a number of its own after the merge. The image holds a compiled reader, so it has to be built again.
- **Tests run**, in the image of r6 on spark-0016: the reader, guess, slot pool, router and hot-list tests with step 4 as first written (295 passed, 1 skipped, `runs/unit.txt`), and the reader
  and guess tests with its final form (43 passed, `runs/unit-all-d.txt`). `bin/spark doctor` passes for `tp1` and `tp1-4k`. **Not run:** the other tests of `tests/kernels/moe`.
- **Not measured:** 64 KiB pages, and two Sparks, which use the same code for their guesses. Nothing here is a setting; the code is the only way.
- Everything is learned while serving, from the requests themselves: nothing is fitted offline and no weights change. Answers do not depend on it, since a guess only decides what is read early.

## Still open

- `second-node.sh` was meant to do the first two points on spark-0014. It was stopped at 19:25 UTC while it waited for the node, before any boot, because the Spaceport nodes are going away. The work moves to
  the DGX nodes, and the script and its profile (`tp1-spark-0014.json`) have to be adapted to them.
- Four boots of all-d without, with, with and without the copy kernel.
- Replays of `2026-12-28-read-two-layers-ahead` that need a GPU or torch: what step 3 gains if it also learns from guesses for experts already in memory, what the engine gains if experts of rejected
  drafts keep their slot until the next visit, and a correction that is fitted or learned in another way.
- Answered since, by a replay in that folder: guesses for the first three layers, read in the 11 ms between two steps, would give 0.3 to 0.6% if they came from what each token used before (assumed quality), and 2.8% if all
  were right. Not built.
- Step 3 learns only from guesses for experts that are not in memory, row by row, also from those below the least chance.
- **Guesses two layers ahead** are left for later: the replay gives 0.3 points more, with the time of the second router counted.

## Conclusion

Sending guesses at better moments gains more than naming them better: 2.4% from not sending any between the routes and the needed reads, 1.0% from sending likely ones while the CPU waits, and 0.8% from
better names. Most of the additional right guesses of step 3 still come too late, so earlier sending and faster copies are where more could come from, rather than still better names.

## Commands

On the node, with its checkout detached at this branch's published commit and the hold file taken:

```bash
experiments/2026-12-28-send-guesses-well/unit.sh /tmp/unit.txt
```

```bash
R=experiments/2026-12-28-send-guesses-well; for a in "r10-1 r10" "1-1 1" "12-1 12" "123-1 123" "all-1 all" "all-b-1 all-b" "1-2 1" "all-d-1 all-d" "123-2 123" "12-2 12" "all-d-2 all-d"; do $R/arm.sh $a straight,four,mid,long $R/runs; done
```

```bash
R=experiments/2026-12-28-send-guesses-well; python3 $R/compare.py $R/runs 1-1 1-2 12-1 12-2 123-1 123-2 all-d-1 all-d-2
```

A screen is one boot of the group `straight`, with a constant of the reader or the pool changed on the command line, for example:

```bash
R=experiments/2026-12-28-send-guesses-well; $R/arm.sh s-c-w4 all-c:PRED_CAP_BYTES=4194304 straight $R/runs
```

`steps.txt` names the commit whose `spark_ds41` each step runs. The client is that of `2026-12-28-start-kernels-before-reads`:
four requests to warm up, then 16 prompts one at a time with 256 tokens each (8 prose, 8 code), the same 16 four at a time,
six prompts of 400 to 3,500 tokens and two of about 30,000, all at temperature 0.
