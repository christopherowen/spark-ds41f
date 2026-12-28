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
