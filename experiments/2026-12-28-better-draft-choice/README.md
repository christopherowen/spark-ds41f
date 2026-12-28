# One Spark: verify the drafts that are right

- **Date:** 2026-12-28
- **Status:** open
- **Base commit:** `3110838d417` (candidate-91 r10). Shape: `tp1` with 4 KiB pages, one request at a time.

## Question

The drafter proposes tokens and one Spark verifies about two of them a step. `2026-12-28-draft-price-by-experts` (branch of that name) replayed that a
drafter that knew which of its drafts are right would give 16% more tokens per second. How much of it can the engine reach with what the drafter
already produces? The drafter is not changed, and the answers stay the same.

## Rule, written before any recording or boot

A change is built if it gains in the replay on prompts that nothing was fitted on. It is kept if, in the order without, with, with, without on one node,

- both boots with it beat both without it in decode with one request, prose and code together,
- the first token of a long prompt and decode with four requests are not slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in all four boots.

Whatever is fitted offline is named as such. What the engine learns while serving is preferred.

## Recording

`record.sh` with `route_log.patch` (measurement only, not applied on this branch) keeps one token of each step, so every position of a text shows the drafts the
engine would make there. New against the older recording: ten drafts at every position, the drafter's states for the first seven, and the model's last state of
the row that gave the token before them. A draft is run down to a survival of 0.01. 52 prompts of 96 tokens fit, 12 of 256 test (`prompts.json`).

```bash
experiments/2026-12-28-better-draft-choice/record.sh all-1 all OUTDIR
```
