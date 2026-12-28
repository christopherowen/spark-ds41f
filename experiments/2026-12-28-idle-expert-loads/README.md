# One Spark: read common experts back while nothing runs

- **Date:** 2026-12-28
- **Status:** written, not run yet. No tests and no boots so far.
- **Base commit:** `497b0ec05d5` (`exp/2026-12-28-faster-start`: candidate-91 r6 with the first experts read in the
  background). This branch starts there because it uses the same background reads.
- **One variable:** `spark_ds41` with and without the reads (`idle.json`, `base.json`).

## Why

An answer fills the slots with its own experts. The next chat's prompt then waits for the drive to bring back experts that
nearly every prompt uses, although the drive had nothing to do in between.

## What it does

- The pool keeps, for each layer, the share of the recent prompt steps (up to 4,096 rows, no decoding beside them) that used
  each expert.
- One second after the last step, a thread reads the experts that at least half of those steps used and that have no slot:
  at most 16 per layer. They take the slots that decode misses least, never one that a quarter of the prompt steps used.
- Any step ends the reads after the current batch (16 experts, about 0.3 GB). Slots of unread experts are free again.
- A failed read ends these reads until the next start and touches nothing else.
- One node only. On several nodes the ranks must hold the same experts, because the waves of a prompt are the same on all.

Which experts are in memory never changes the output.

## Test

On one Spark, two boots of each arm in turn:

```bash
experiments/2026-12-28-idle-expert-loads/arm.sh NAME base|idle pause,straight,four OUTDIR
```

`pause` leaves four seconds between requests, `straight` none. Kept if, on both boots, the first token of `pause` comes at
least 10% sooner, no group of `straight` or `four` decodes more than 1% slower, and every answer is the same as the base's.

Unit tests: `tests/kernels/moe/test_expert_idle_reads.py`, `test_expert_first_fill.py` and the other pool tests.

## Results

None yet.
