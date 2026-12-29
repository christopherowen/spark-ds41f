# Kernel changes joined on rounds four to six

**To carry on, read [HANDOFF.md](HANDOFF.md) first.**

Status: joined on 29 December 2026 with rounds four to six. All unit tests of the changed kernels pass. No boot yet. **It acts on one and two Sparks too:** one boot on one Spark and one on the ring, whichever is free first.

They go into the candidate through the merges on this branch:

| | Change | Merge | Acts on |
|---|---|---|---|
| 1 | kernel limits | `34b27180090` | all |
| 2 | attention limits | `46afb47ddeb` | all |
| 3 | expert tiles on two Sparks | `0004ef51fe7` | two |
| 4 | the drafter's head | `d727d577ed5` | three and four |
| 5 | the output projection's 64-row tile up to 192 rows of a Spark's share | `5109a5996f5` | split prompts: two and more |
| 6 | the directive for matrix kernels, list of today | `70efc9dfbcc`, `3ab9465d114`, `0da2b26b84a` | all |
| 7 | split steps up to 768 rows go in bands | `4decf17b350` | three and four |
| 8 | the finalize kernel for short pieces of a prompt | `e5482116f92` | all, prompts of 128 to 207 rows |

Base: `e7e50411a50` (`exp/2026-12-29-rounds-four-to-six`; its code is that of `8705c124767`). **`5109a5996f5` is everything but 6, 7 and 8,** to compare against. Any one of them comes out with `git revert -m 1` of its merge.
The change for dead expert rows (`1118e750bde`, `ef1922e6fc2`) is **out again** (`4870ebc3d8e`, `15cfe9117b6`): it is slower, see below.
The separate branches stay for review. Taken alone, 1 and 3 conflict with round four in `moe.py`, and the two missing names under "What git did not see" would come back.

## Order

| | Branch | Joined at | What was in conflict |
|---|---|---|---|
| 1 | `exp/2026-12-29-kernel-limits-for-candidate-91` `27efa145f7f` | `34b27180090` | the starts of the expert tiles. One Spark keeps round four's 96, 192 and 1,280 rows; two take this branch's 512 and 1,024 |
| 2 | `exp/2026-12-29-attention-limits-for-candidate-91` `15c77185c31` | `46afb47ddeb` | nothing |
| 3 | `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91` `9ba34a8b6a1` | `0004ef51fe7` | the same starts. `moe.py` and the two test files are that branch's, whole: round four has nothing else in them |
| 4, taken out | `exp/2026-12-29-dead-expert-rows` `301e6e9a462` | `1118e750bde` | nothing. It goes in only if its timing holds. Its cure `e27e5c17e78` came in at `ef1922e6fc2` |
| 5 | `exp/2026-12-29-drafter-head-empty-rows` `cba270e4931`, which holds `exp/2026-12-29-drafter-head-two-blocks` `418f9c3a353` | `d727d577ed5` | nothing. Needs 1. `vocab.py` is that branch's, unchanged |
| 6 | rounds four to six `8705c124767` | `e5d5b9b216a` | nothing |
| 7 | `exp/2026-12-29-output-projection-tiles` `cad4e6c7c46` | `5109a5996f5` | nothing |
| 8 | `exp/2026-12-29-mma-throughput-for-candidate-91` `defe0a6e41c`, which is `exp/2026-12-28-mma-throughput` on line 3 | `70efc9dfbcc` | nothing. Which kernels of today have it, and which were timed again: its own record |
| 9 | `exp/2026-12-29-split-steps-in-bands` `87ea78a4dab` | `4decf17b350` | one test file: both sides added a test. **I first changed the tile heights that the new test expects, wrongly:** its plan has 64 experts, so its 64-row tiles start at 256 rows, not at 1,536 as in the engine. Three cases failed at that check in `4decf17b350`; the heights are the branch's again |
| 10 | `exp/2026-12-29-finalize-blocks-alone` `cdee45025ef` | `e5482116f92` | nothing |
| 11 | the directive's list of today, `1fe2b1bdb87` and `f52eda7f8a6` | `3ab9465d114`, `0da2b26b84a` | nothing |

## What git did not see

In step 3 the lines in conflict were not all that had to change. Outside them `tall_min_rows` still chose by `wide_slots` and `TALL_SLOT_WIDE_PREFILL_ROWS`, two names that the resolved lines no longer define, and a test set the
second one. Every plan would have failed when it was made. Taking the three files whole from the branch removes both.

## Read after joining

- `decode_1bit_max_rows` ends below the 32-row tiles on one and two Sparks: 95 and 204 rows. Three and four keep 768.
- `indexer.py` is round four's. `sparse_mla.py` is the attention branch's.

## Unit tests, 29 December

| Commit | Tests | Result |
|---|---|---|
| `faaa58937b3` | expert tiles | 147 passed, **2 failed**: wrong sums with a slot map (one and two Sparks), from step 4 |
| `faaa58937b3` | column strips 37, attention 135 (1 skipped), expert slots 16, pool 10 + 2 + 27 + 16, vocabulary 109, padding 58 | all passed |
| `faaa58937b3` | launch order, constant reads, prepared kernels | 31 passed, but the check of the sources ends with **4 findings**, all in `moe_w2_fused_combine_1bit_kernel`, from step 4 |
| `ccfd78ff9b5` | expert tiles and slots (the list `@experts`) | 441 passed |
| `7a060a38fe3` | the same on dgx1; launch order, constant reads, prepared kernels | 441 passed; 31 passed, 112 kernels launched, no finding |
| **`70efc9dfbcc`**, dgx2, 06:19 to 06:33 UTC | `@experts` and the indexed layers' replay | 498 passed |
| the same | attention, candidate blocks, the layer's own tests, output projection | 539 passed, 1 skipped |
| the same | streams, start-up, embeddings, sinks, prepared kernels, the package's own | 1,128 passed |
| `ef1922e6fc2` | expert tiles, those with a slot map or for decode, with the cure of step 4 | 42 passed, among them the two that had failed |
| **`3ab9465d114`**, dgx2, 06:48 to 06:54 UTC | the finalize kernel's file, bands, padding | 377 passed |
| the same | attention, the indexed layers' replay | 185 passed, 1 skipped |
| the same | launch order, constant reads, prepared kernels, the finalize kernel's file | 303 passed, 218 kernels launched, no finding |
| `05dae73f902`, the same kernels | the directive's compile check | all 38 have it with the machine code that was timed, no other kernel that one or four Sparks launch has it |
| **`0da2b26b84a`**, the last commit with code | attention | 135 passed, 1 skipped |

Between `3ab9465d114` and `0da2b26b84a` one line of `sparse_mla.py` changed: kernels without the directive no longer carry its unused header. `4decf17b350` had 3 failures in the bands' tests, from expected values that I had set wrongly (step 9).

**Step 4 is out.** Both faults came from it: a block that took tiles in turn ended at the first one without an expert, which with a slot map can lie in the middle, and its wait stood inside the loop over the tiles, where the check does not accept
one. The first was cured. Then its timing decided: empty tiles cost nothing at six rows on three and four Sparks (-0.3 to +0.8%), and the change is 1.2 to 5.1% slower. Numbers: its own branch.
If that branch is ever merged again, the two commits that took it out have to be reverted first, or git leaves its code out without a word.

## What it is worth, by kernels alone

| Change | Where it acts | Kernel faster by |
|---|---|---|
| bands, timed again on this branch, twice | three Sparks 205 to 511 rows, four 409 to 511 | 1.7 to 4.6% and 2.2 to 3.4% of a layer's experts; level at 512 and 568 rows, 0.9 to 3.5% from 640 |
| the directive | see its record | up to 17% on four Sparks' grouped projections, 1 to 5% elsewhere |
| the finalize kernel | prompts of 128 to 207 rows | 1 to 11%, at most 0.15 ms of the first token |
| the others | their own records | |

## Cluster shapes

| Shape | What acts | Shown by |
|---|---|---|
| One Spark | 1, 2, 6, 8 of the first table | the boot of `one-spark.sh` |
| Two Sparks | 1, 2, 3, 5, 6, 8 | kernel times only; its next boot in the candidate shows whether the tiles of 3 hold in the engine |
| Three Sparks, cables or a switch | 1, 2, 4 to 8 | kernel times only. The bands start at 205 rows there |
| Four Sparks in the ring | 1, 2, 4 to 8; the bands from 409 rows | `ring.sh` |
| Four on a switch, five to eight | what four have, at the rows of a smaller share | nothing: the limits follow the share of a Spark, and no kernel was timed for these shares |

## Left to do

1. One boot on one Spark, `one-spark.sh`: start, recorded answers compared byte for byte, speed with one and four requests against rounds four to six. On one Spark this branch changes the kernel limits, the attention limits, the directive and the finalize kernel.
2. The ring, `ring.sh`: boots of this branch and of what it was merged on, in one engine profile (`ring.json`, the candidate's `tp4-dev.json`) that mounts each arm's `spark_ds41`. A boot takes about 20 minutes:
   the start, `ring-suite.json` (answers, the engine grid, four minutes each with one and with four requests, prefill at 32K; the same suite as for the prefetch's rate, `exp/2026-12-29-prefetch-rate-on-the-ring`) and `short_prompts.py`.
   Needs the image with rounds four to six on all four nodes and in `tp4.json`. Not run yet; its frame is that of `2026-12-29-four-spark-start/run.sh`, which has started and served.
   **One visit for two changes:** fill, base, kernels, kernels, base, fill, about 2 hours, and at the end one start without timing, `base-log` (see "Where the memory lands"). `fill` is the prefetch's rate and is judged in its own record; the base boots serve both. In this order every arm has the same mean place, so a slow
   drift counts for none, and this branch's comparison is complete after five boots. `ring_compare.py OUT base kernels` prints it.
   Ready with candidate-91 r19 (`60eac444d41`, merged here), whose image has rounds four to six and whose package is the base's:

   | Arm | Commit | Package |
   |---|---|---|
   | base | `ac488f6223c997cb6e553a2b226fe721001a21e7` | `449a6f22c489` |
   | kernels | `0da2b26b84a` and later commits of this branch without a change of the package | `f0520015f827` |
   | fill | `fbcfb3ada0ead6a6e72724b8468503660f7e477c` | `dde281b492e1` |

   If the candidate's package changes before the visit, for example by the read-ahead, all three arms need the new tip, or the comparison mixes two changes.
   `short_prompts.py URL SOURCE_DIR OUT.json` asks for one token of prompts of exact lengths, 12 texts three times in the same drawn order, about 100 seconds; `short_prompts.py compare BASE.json NEW.json` pairs two engines request by request.
   It will also show what `exp/2026-12-29-prompt-tiles-in-strips` does from 258 rows on, which builds on this branch and comes to the ring with a later visit.

## Where the memory lands (for `large-memory-before-compaction`, row 79 of the queue)

On three and four Sparks all experts lie in memory, so small pieces may cost more there than the 0.2 to 0.4% of one Spark (`exp/2026-12-29-contiguous-memory`). The visit answers two questions besides its own, without a change of code:
1. From which size of block do weights and experts come, on each node? Every boot has one reading of `/proc/buddyinfo` before its start and one when it serves; `start_memory.py OUT` prints both for all boots. `uptime -s` stands beside them, because the nodes
   probably restart on 29 December before the visit, and with each engine fewer whole blocks of 512 MiB are left.
2. Does one of the compactions that Linux runs every 32 seconds fall between the start's tidying and the large allocation? `base-log`, a start without timing at the end of the visit, runs with `free_blocks_logger.py` on every node; `start_memory.py OUT/base-log` prints it.

The logger does not run beside the timed boots: it locks the kernel's free lists for a moment, four times a second, just while the engine takes its memory.

**A used node, 29 December 07:28 UTC,** dgx3, from the log that ran there every 30 seconds: 117 GiB free before the start of four Sparks, none in blocks of 512 MiB. Between 07:28:52 and 07:29:22 the start took 78 GiB: 55.5 from blocks of 32 to 256 MiB, 21.3 from 2 to 16 MiB, 1.3 (1.7%) from
pieces below 2 MiB. Whether a compaction ran before it, this log cannot show. The same log of dgx1, dgx2 and dgx4 is still to be fetched from `~/contiguous-memory` there.

`start_memory.py` was tested on the two logged starts of that branch: it finds the compaction of 4,500 ms and 4,803 MiB on dgx4 and the 85.8 GiB of slots after it.

## The ring boots: expected, and the rule

Written before the first one. All figures are calculated from kernel times.

| | Expected on four Sparks | From |
|---|---|---|
| a decode step | 0.4 to 1 ms shorter, more with more requests | kernel limits, attention limits, the directive |
| the same with 26 requests and more | another 0.1 to 0.3 ms | the drafter's head |
| first token, 409 to 511 tokens | the experts of a layer 2.2 to 3.4% faster | bands |
| first token, 128 to 207 tokens | at most 0.15 ms sooner | the finalize kernel |
| first token, 258 to 408 tokens | nothing | the strips are not in it |
| prefill at 32K | level | |

- The answers at temperature 0 are the same in all boots. If not, nothing goes in before the cause is known.
- Decode with one request, decode with four, the grid's steps by rows and the first token by length are each judged for themselves. A gain or a loss is a kind in which every boot of one arm lies on one side of every boot of the other.
- For short prompts the comparison is by request, and the range of the redrawn texts has to stay clear of zero as well.
- `ring_compare.py` prints the answers first: the tokens of the 128 prompts at temperature 0 and the probabilities at every place, all boots against the first of the base. The second base boot shows whether the ring repeats itself at all.
- A loss in any kind: the change that acts there is found with the grid (`5109a5996f5` is this branch without 6, 7 and 8) and comes out alone, or keeps to the rows where it wins.

**The two `fill` boots are evaluated here too,** with `ring_compare.py OUT base fill` and by the rule in the record of that change (`experiments/2026-12-28-weights-in-the-l2`, "The ring boots", on `exp/2026-12-29-prefetch-rate-on-the-ring`):
- It goes in with a gain in one kind and a loss in none, and also if everything is level, for the 0.9% it gives one Spark with four requests. With a loss in any kind it stays out for the ring until 180 and 200 GB/s have been tried there. With other answers it does not go in.
- 72 to 96 rows and prefill at 32K are its controls: above 64 rows no prefetch is issued, so if they move, the boots differ for another reason.
- To merge is only `f673afb8e80`. What `fill` and `kernels` do together is not measured by this series: the kernels change `wo.py`, which reads the prefetched weights. The first candidate with both gets one look at both together.

**How far two boots of one build lay apart before,** in per cent, the largest of the pairs (`ring_compare.py pairs`). A difference below these says little, even if the boots of the arms do not overlap.

| | Ring | Three Sparks, four pairs |
|---|---:|---:|
| the grid's step, 2 to 6 rows | 0.02 | 0.90 |
| 8 to 16 rows | 0.27 | 1.14 |
| 24 to 48 rows | 0.62 | 1.03 |
| 72 to 96 rows | 0.30 | - |
| decode with one request, a token | 0.32 | 0.59 |
| a step of it | 0.24 | 0.40 |
| decode with eight requests, a token | 0.13 | 2.12 |
| with 16 | 0.19 | 1.25 |
| prefill at 32K | no pair | 0.78 |

The ring's grid and its eight and 16 requests come from one pair, `2026-12-21-shared-experts-stream` b1 and b2 (16 hours apart); one request also from the two boots each of candidate-54, 55 (three builds) and `2026-11-14-c58-prefill-10k`. Three Sparks:
r50 in `2026-11-28-canonical-vllm-rebase`, r62, r63 and r66 in `2026-12-01-canonical-vllm-opt`. Four requests and the first token of short prompts have no earlier pair.
