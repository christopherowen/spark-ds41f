# The kernel limits in an engine: one Spark, with and without

**Status: finished.** On dgx2 on 29 December 2026, 02:19 to 03:07 UTC. **Answer: all answers the same, every group level. On one Spark the kernels bring no gain and do no harm.**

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

Added at 02:39 UTC, still before that arm: the vocabulary in two halves saves about 1.3 ms a step by its own record. It is neither in `proven` nor in `limits`. With reading B's 1.1 to 1.4 ms that makes 2.4 to 2.7 ms, and a step
of these groups takes about 145 ms (prose, 2.8 tokens) to 165 ms (code, 3.9 tokens). So both together would be 1.5 to 1.9%, which is the gap with one request.

## Next turns from memory and computed whole

The same words, but other values: in both saved conversations all 48 logarithms of the chosen words differ, by up to 0.171 (8,000 tokens) and 0.123 (30,000). The cause is known and is not this branch, see
`2026-12-29-prompt-against-decode`, first cause: a prompt computed whole runs layers 20 to 39 for its last 128 tokens only, as the model's own code does, while a turn from memory goes on from the rows of the turn before,
which saw their whole window.

## Results

Raw files in `runs/`; tables from `compare.py` (`runs/compare.txt`). One boot of each arm.

**Answers:** 36 of 36 as recorded in both arms, 31 of 31 of the second client the same between the arms, three next turns and the row of a start token the same to the bit.

**Speed**, tokens a second, mean gain over the requests and its standard error:

| Group | `proven` | `limits` | Gain |
|---|---:|---:|---:|
| One request, prose (8) | 19.48 | 19.58 | +0.5% +- 0.3 |
| One request, code (8) | 23.75 | 23.73 | -0.1% +- 0.4 |
| Four requests, prose (2) | 29.21 | 29.12 | -0.3% +- 0.5 |
| Four requests, code (2) | 29.31 | 29.38 | +0.2% +- 0.2 |

**First token**, ms:

| Prompt | `proven` | `limits` | Gain | Spread within a boot |
|---|---:|---:|---:|---:|
| 130 tokens (4) | 4,791 | 4,779 | +0.2% +- 0.2 | 17% |
| 500 (4) | 6,488 | 6,498 | -0.1% +- 0.4 | 7% |
| 1,000 (4) | 7,720 | 7,691 | +0.4% +- 0.2 | 8% |
| 2,000 (4) | 8,565 | 8,550 | +0.2% +- 0.1 | 7% |
| 4,000 (4) | 9,575 | 9,576 | 0.0% +- 0.1 | 1% |
| Second turn, 511 new tokens (2) | 6,443 | 6,446 | -0.1% +- 0.2 | 1% |
| Third turn, 23 new tokens (2) | 935 | 934 | -0.1% +- 0.8 | 37% |

- **Both readings are wrong.** Reading A expected 19.8 and 24.1 with one request, reading B 19.65 and 23.95. The mean gain over both texts is 0.2%. So the gap to the recorded stack (1.6 and 1.8%) is not these kernels.
- **Prompts:** the expected 0.2 to 0.6 s needed the experts in memory. They are not there: 53 to 67 GB are read from the drive before the first token at 130 tokens, about 80 GB at 500, 96 GB at 1,000 and 111 GB at 4,000.
- **Why decode does not show the 0.8 to 0.9 ms a step is not known.** A guess: part of a step waits for the drive, and a shorter kernel only makes that wait longer. A GPU trace of the same step from both builds would
  show it, with busy and idle time apart. If busy time falls by about 0.8 ms and idle time grows by as much, the guess is right. If busy time does not fall, the engine does not have the savings that the single kernels
  showed. On three and four Sparks nothing waits for a drive, so this boot says nothing about them.
  The call that waits for all queued GPU work (`cudaCtxResetPersistingL2Cache`) is not the reason: decode steps never make it, only launches of 512 rows and more do.

**Starts and memory:**

| Start | Kernel cache | Lowest available | Result |
|---|---|---:|---|
| `proven` 1 | empty | 2.98 GiB | stopped by the memory guard |
| `proven` 2 | warm | 3.90 GiB | ready |
| `proven` again | warm | 4.02 GiB | ready after 67 s |
| `limits` 1 | without the new kernels | 2.91 GiB | stopped by the memory guard |
| `limits` 2 | warm | 3.40 GiB | ready |

- Lowest while serving: 2.96 GiB (`proven`), 2.95 GiB (`limits`). No slots without memory, no failed reads, no errors in the engine's log.
- The first start of `limits` had 1,522 MiB on the free lists of single CPUs at its lowest point, the second 907 MiB (`runs/lists-limits-start.jsonl.gz`). Available memory and lists together were 4,645 and 4,384 MiB. So those
  lists explain the whole difference between a first and a second start. The kernel does not count them as available.
- Both saved conversations came from the drive after the restart, with the same bits as computed whole.

## Conclusion

By the rule above, equal answers and no slower group, the three branches may go in on one Spark. Only the taller expert tiles have a gain on one Spark by their own timing, and they now have a form without the others,
`exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`. The kernel limits and the attention limits act on three and four Sparks too, where no engine has run them yet.

## Cluster shapes

One Spark. What the three branches do on two and more, and what is missing there, stands in their own records.
