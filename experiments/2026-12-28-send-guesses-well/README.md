# One Spark: send guesses for the next layer well

- **Date:** 2026-12-28
- **Status:** open
- **Base commit:** `3110838d417` (candidate-91 r10)
- **Variable:** `spark_ds41`, in three steps that build on each other (below). Profile, image, model and requests stay the same.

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

On one node, in this order: base, 1+2, 1+2+3, all four, all four, base. So two boots of the base and of the final state,
one of each step between. Keep it if

- both boots of the final state beat both boots of the base in decode with one request, prose and code together, by at least 3%,
- decode with four requests and the first token of long prompts are not slower by more than the spread of the two base boots,
- every answer at temperature 0 is the same in all six boots.

The boots between only show where a loss comes from. If the final state fails, a step that passes by itself needs its own
two boots before it is kept.
