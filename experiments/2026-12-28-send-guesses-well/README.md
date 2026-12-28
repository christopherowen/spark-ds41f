# One Spark: send guesses for the next layer well

- **Date:** 2026-12-28
- **Status:** open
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

## Results so far (17:53 UTC; second boots still to come)

Each step against the step before it, spark-0016, one boot each except step 1 with two. Step 1's two boots differ by 0.03% with one
request and 0.17% with four.

| Step | One request, tok/s | against the step before | Four requests, tok/s | against the step before | First token, 400 to 3,500 tokens | First token, 30,000 tokens | Answers as in step 1 |
|---|---:|---:|---:|---:|---:|---:|---|
| r10 | 18.955 | | 26.525 | | 7.72 s | 14.22 s | 40 of 40 |
| 1 | 19.214, 19.220 | +1.4% | 26.793, 26.839 | +1.1% | 7.67, 7.68 s | 14.23, 14.18 s | 40 of 40 |
| 1+2 | 19.651 | **+2.3%** | 27.567 | +2.8% | 7.69 s | 14.19 s | 40 of 40 |
| 1+2+3 | 19.849 | **+1.0%** | 27.465 | -0.4% | 7.72 s | 14.23 s | 40 of 40 |
| all, as planned | 19.800 | -0.2% | 27.434 | -0.1% | 7.73 s | 14.27 s | 40 of 40 |
| all-b: one read started a turn | 19.792 | -0.3% | 27.672 | +0.8% | 7.70 s | 14.19 s | 40 of 40 |

Short screens of step 4 and its constants, one request only (16 answers, all as in step 1), against step 1+2+3:

| Screen | tok/s | |
|---|---:|---:|
| all-c: also collects one read a turn | 19.870 | +0.1% |
| all-c with 4 MiB with the drive | 19.999 | +0.8% |
| all-c, only guesses with a chance of 0.35 or more (0.2 otherwise) | 19.962 | +0.6% |
| all-d: shortly before the routes only guesses with a chance of one half or more start | **20.019** | **+0.9%** |
| step 1+2+3 with a chance of 0.35 or more | 19.871 | +0.1% |
| step 1+2+3 with 8 MiB with the drive | 19.382 | -2.4% |

`runs/tables.txt` has the full tables, also the times and counts of the slot pool.

### What did not work, and why

- **Step 4 as planned gains nothing.** It reads 120 MiB more a step, and about four more right guesses a step are in memory when their layer
  asks for them. That should save about 5 ms. But in half of the layers that wait for experts the drive is still busy with guesses when the
  routes arrive (16 of 31 ms of that wait, 3 of 32 ms in step 3), and the layer's own reads queue behind them. The waits for reads fall by
  1.5 ms only, and the wait for the GPU grows by 3.9 ms. All three changes that leave less with the drive at that moment turn the loss into a
  gain: a smaller window, a higher least chance, and the rule for late guesses (all-d), which reads as much as step 3 did.
- **It was not the CPU's work in the wait.** all-b and all-c start and collect one read a turn, so that the wait ends at most 25 us late.
  Neither is faster than the first form with one request.
- **The smaller window needs the sending.** 8 MiB without sending while the CPU waits loses 2.4%: the drive stands still sooner.
- **Step 3 gains 1.0%, not the replay's 2.6%.** Six more guesses a step are right, but five of them are still queued or being read when
  their layer asks for them, so the drive has read little of them. The kernels are not the reason: the correction and the choice take 0.06 ms a
  step more in the engine's graph than before (`runs/kernel-cost.txt`).
- **Not explained yet:** the wait for the GPU is 2 to 4 ms a step longer whenever more is read ahead. The replay does not contain the copies from
  the staging memory to the slots, which run beside the kernels and in the order of the reads.
- Two boots (`all-2`, first tries of `all-b` and `123-2`) were refused or stopped before any request, because the list of boots was
  changed while one started. `runs/` does not have them.

## Commands

On the node, with its checkout detached at this branch's published commit and the hold file taken:

```bash
experiments/2026-12-28-send-guesses-well/unit.sh /tmp/unit.txt
```

```bash
R=experiments/2026-12-28-send-guesses-well; for a in "r10-1 r10" "1-1 1" "12-1 12" "123-1 123" "all-1 all" "all-2 all" "1-2 1" "r10-2 r10"; do $R/arm.sh $a straight,four,mid,long $R/runs; done
```

```bash
R=experiments/2026-12-28-send-guesses-well; python3 $R/compare.py $R/runs 1-1 1-2 12-1 123-1 all-1 all-2 r10-1 r10-2
```

`steps.txt` names the commit whose `spark_ds41` each step runs. The client is that of `2026-12-28-start-kernels-before-reads`:
four requests to warm up, then 16 prompts one at a time with 256 tokens each (8 prose, 8 code), the same 16 four at a time,
six prompts of 400 to 3,500 tokens and two of about 30,000, all at temperature 0.
