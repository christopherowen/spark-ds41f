# Reading the experts of drafts that are not verified

**Status: rule written, nothing run yet.**

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1`, 4 KiB pages, one request at a time.

## Question

The drafter proposes five tokens a step and one Spark verifies about two of them. The others are guesses at tokens that the
next step will run. If their experts could be named, the drive could read them during the present step, a whole step ahead.
How much would that save, and can a small model name them from what the drafter knows?

`experiments/2026-12-08-tp1-offload-step-time` (section 3, item 2) counted the exact experts of the drafts left out: they
covered 12 to 13% of the missing experts of the next step's first row, and 15 to 17% of them were used. It was dropped.

## Rule, written before anything ran

Stop at the first failure.

1. `count.py` repeats that count on newer recordings with the real pool, for the first row and for all rows of the next step.
   If exact experts cover no more than the older count over all rows, it ends here.
2. A recording with the drafter's hidden states, and a small model fitted offline on them, judged on held-back prompts and
   only on experts that are not in memory. It touches neither the drafter nor any output.
3. A replay with the pool, the drive and the reads one layer ahead of today. These guesses come after all others, have a
   limit in bytes, and are dropped once their step has passed. They do not choose what leaves memory.

Engine code only if the replayed step with one request is at least 3% shorter on held-back prompts than without them, on
top of what else is kept from `experiments/2026-12-28-read-two-layers-ahead`.
