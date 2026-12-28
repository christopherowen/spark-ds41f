# A shorter memory of use for the expert slots on one Spark

**Status: rule written, nothing run yet.**

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1`, 4 KiB pages, one request at a time.

## Question

The pool counts how often each expert was used and halves the counts every 128 decode steps (`EXPERT_HALF_LIFE_STEPS`,
`model/model.py`). That was chosen for text that switches between prose and code on two Sparks
(`experiments/2026-12-14-tp1-tp2-offload-opt`). One Spark holds half as many experts. Would it read less with counts that
fade faster, or with another share of the slots ranked by use (`lru_window_frac`, today 0.5)?

## Rule, written before the replay

The real `GlobalExpertSlotPool` replays the recorded steps of `experiments/2026-12-28-draft-price-by-experts` with
half-lives of 256, 128, 64, 32, 16 and 8 steps and shares of 0.5, 0.25 and 1.0. An engine test is worth it only if a
setting makes the replayed step at least 2% shorter and does not lose when prose and code take turns.

The recording already takes turns: every prose prompt is followed by a code prompt. So that is the order "as recorded",
and the other orders run all prompts of one kind first.
