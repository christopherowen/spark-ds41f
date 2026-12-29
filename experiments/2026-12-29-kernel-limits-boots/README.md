# The kernel limits in an engine: one Spark, with and without

**Status: open.** Two boots on dgx2 on 29 December 2026, from 02:28 UTC.

**Base commit:** `f56dd19caed` (`exp/2026-12-29-proven-for-candidate-91`, candidate-91 r16 with the proven changes). It is the arm `without`.

**One variable:** the package `spark_ds41` with or without three merged branches, which only choose between kernels that write the same bytes, or repair kernels:

- (a) `exp/2026-12-29-kernel-limits-for-candidate-91` (`de15338cd45`)
- (b1) `exp/2026-12-29-expert-tiles-one-spark-for-candidate-91` (`0d9d81a6b38`)
- (c) `exp/2026-12-29-attention-limits-for-candidate-91` (`eed2b33bd10`)

The arm `with` is `7754b6708a2` on `exp/2026-12-29-kernel-limits-boots`. The branch is for this test only; merge the three above.

**Question:** are all answers at temperature 0 the same, and is any group of requests slower or faster?

**Expected, from the kernel timings:** prompts of 128 to 2,000 tokens reach the first token sooner, most at 512 to 1,000, where the expert layers save about 0.2 to 0.6 s if their experts are in memory;
where they come from the drive, less. 4,000 tokens: level. Decode with one request: under 1% faster, which two boots cannot show.

**Rule, written before the first boot:**

- An answer that differs is looked into before anything else. A group counts as slower or faster only if the difference is larger than what the repeats of a prompt spread within a boot, and than twice
  its standard error over the requests.
- Equal answers and no slower group: the three go to the proven branch for one Spark.
- One boot of each arm cannot tell the arms from two boots of the same arm. So a small difference stays open, whichever way it points.

## Workload

`client.py` is the client of the one-Spark test build, its code unchanged; `prompts.py` makes its prompts from this repository's docs at `917ff6c7bd0`. In this order, three seconds of pause before each:
four warm-up requests; four prompts of prose and of code, each twice, one request at a time, 256 tokens; four together, three times each for prose and code; 128, 512, 1,000, 2,000 and 4,000 tokens of three texts,
each prompt twice, in changing order; three conversations of three turns, the third the same as the first.

    prompts.py TOKENIZER.json DOCS ~/kernel-limits-boots/prompts.json CLIENT.py     # in the r12 image, once
    boots.sh OUT 7754b6708a2 f56dd19caed 0310
    compare.py OUT/with/client.json OUT/without/client.json

Image `spark-ds41f:exp-candidate-91-r12` with the arm's `spark_ds41` mounted, as in the first boot of the proven branch; both arms use `boot.json`.

## Results

None yet.

## Cluster shapes

One Spark. What the three branches do on two and more, and what is missing there, stands in their own records.
