# Sixteen requests at a time on one Spark

**Status: ready, not run.** Base commit: `13490b6d917` (candidate-91 r6). Shape: `tp1`.

One Spark runs 8 requests at a time (`experiments/2026-12-26-one-spark-seats`), so of sixteen that arrive together eight wait until an answer is done. The drive limits the total speed there, so more requests at a time should share it rather than add to it.

**One variable:** `sizing.max_num_seqs` 8 to 16. The token budget grows by 48 rows, which keeps the prompt chunk, and 48 slots pay for the graphs of the larger steps (24 rows took about 0.4 GiB, or 24 slots, going from 4 to 8).

## What is measured

Two boots of each profile, `seats-8.json` and `seats-16.json`, in turn. Temperature 0, 256 output tokens a request:

- one and four requests, prose and code: what the 48 slots cost;
- eight requests, prose and code;
- sixteen requests, half prose and half code: total speed, first token and time to finish of each;
- a short question that comes 15 s after eight 600-token answers have started.

**Sixteen is worth it** if the total speed at sixteen is not lower, one and four requests lose less than 1%, and the short question gains more than the sixteen lose in average time to finish.

## Commands

```
experiments/2026-12-28-one-spark-16-seats/arm.sh NAME PROFILE c1,c4,c8,c16,behind OUTDIR
```

with `seats-8` or `seats-16` for `PROFILE`.
