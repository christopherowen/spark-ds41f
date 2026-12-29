# The kernel limits in an engine: one Spark, with and without

**Status: open.** On dgx2 on 29 December 2026, from 02:28 UTC at the latest.

**Base commit:** `f56dd19caed` (`exp/2026-12-29-proven-for-candidate-91`, candidate-91 r16 with the proven changes). It is the arm `proven`, and this is its first engine: dgx1 stopped it at 2.99 GiB because
of a connected screen. So its own checks come first.

**One variable:** the package `spark_ds41` with or without three merged branches, which only choose between kernels that write the same bytes, or repair kernels:

- (a) `exp/2026-12-29-kernel-limits-for-candidate-91` (`de15338cd45`)
- (b1) `exp/2026-12-29-expert-tiles-one-spark-for-candidate-91` (`0d9d81a6b38`)
- (c) `exp/2026-12-29-attention-limits-for-candidate-91` (`eed2b33bd10`)

The arm `limits` is `7754b6708a2` on `exp/2026-12-29-kernel-limits-boots`. The branch is for this test only; merge the three above.

**Question:** are all answers at temperature 0 the same, and is any group of requests slower or faster?

**Expected, from the kernel timings:** prompts of 128 to 2,000 tokens reach the first token sooner, most at 512 to 1,000, where the expert layers save about 0.2 to 0.6 s if their experts are in memory;
where they come from the drive, less. 4,000 tokens: level. Decode with one request: under 1% faster, which two boots cannot show.

**Rule, written before the first boot:**

- An answer that differs is looked into before anything else. A group counts as slower or faster only if the difference is larger than what the repeats of a prompt spread within a boot, and than twice
  its standard error over the requests.
- Equal answers and no slower group: the three go to the proven branch for one Spark.
- One boot of each arm cannot tell the arms from two boots of the same arm. So a small difference stays open, whichever way it points.

## Workload

`boots.sh`, taken from `first-boot.sh` of the proven branch, with the same image (`spark-ds41f:exp-candidate-91-r12`, the arm's `spark_ds41` mounted), profile and 5,640 slots:

1. `proven` starts: `code:` line, slots without memory, errors, lowest memory during the start and while serving.
2. `next_turns.py first`: three recorded next turns to the bit, the row of a start token decoded or computed, two conversations to save.
3. The client of `2026-12-28-memory-for-experts` at `46cc49111f1`, groups `straight` and `four`: answers against the recorded ones (`same.py`), speed with one and four requests (`speeds.py`).
4. `client.py`, the client of the one-Spark test build, with the prompts of `prompts.py` from this repository's docs at `917ff6c7bd0`: 128, 512, 1,000, 2,000 and 4,000 tokens of two texts, each prompt twice, in
   changing order; three conversations of three turns, the third the same as the first.
5. The same engine again: `next_turns.py restarted`, the conversations from the drive.
6. `limits`: steps 1 to 4.

`compare.py` compares the boots of steps 3 and 4 request by request.

    prompts.py TOKENIZER.json DOCS ~/kernel-limits-boots/prompts.json CLIENT.py     # in the r12 image, once
    boots.sh OUT f56dd19caed 7754b6708a2 0310
    compare.py OUT/limits/speeds.json OUT/proven/speeds.json; compare.py OUT/limits/client.json OUT/proven/client.json

## What is expected, written before the arm `limits` started

`proven` in its first boot: 19.48 and 23.75 tokens a second with one request (prose, code), 29.21 and 29.31 with four. The recorded stack (`bc9c20312fd`) had 19.79 / 24.17 and 30.20 / 31.89. It has these kernels, but also
pair counts by row for the eviction, the vocabulary in two halves, and products with the high-throughput setting, none of which is in `proven` or in `limits`.

- **Reading A:** the 1 to 2% with one request are these kernels, and the gap with four requests is the eviction. Then `limits` has about 19.8 and 24.1 with one request, and moves much less with four.
- **Reading B, from the kernels' own timings:** attention saves 0.6 ms of a step of about 114 ms, the small kernels 0.2 to 0.3 ms and the index scorer up to 0.5 ms, together about 1%. Then `limits` has about 19.65 and
  23.95 with one request, and the rest of the gap is something else that only the stack has.
- With four requests the reads decide: `proven` read 6 to 9% more from the drive after the first token than the stack (350 against 329 GB in the prose groups, 396 against 363 in the code groups). The kernels change no
  read. So `limits` should gain about 1% there, and if it reads less, that comes from the order of events and not from the kernels.
- If one request does not move by more than the spread within a boot, reading A is wrong.

Added at 02:40 UTC, still before that arm: the vocabulary in two halves saves about 1.3 ms a step by its own record. It is neither in `proven` nor in `limits`. With reading B's 1.1 to 1.4 ms that makes 2.4 to 2.7 ms, and a step
of these groups takes about 145 ms (prose, 2.8 tokens) to 165 ms (code, 3.9 tokens). So both together would be 1.5 to 1.9%, which is the gap with one request.

## Next turns from memory and computed whole

The same words, but other values: in both saved conversations all 48 logarithms of the chosen words differ, by up to 0.171 (8,000 tokens) and 0.123 (30,000). The cause is known and is not this branch, see
`2026-12-29-prompt-against-decode`, first cause: a prompt computed whole runs layers 20 to 39 for its last 128 tokens only, as the model's own code does, while a turn from memory goes on from the rows of the turn before,
which saw their whole window.

## Results

None yet.

## Cluster shapes

One Spark. What the three branches do on two and more, and what is missing there, stands in their own records.
