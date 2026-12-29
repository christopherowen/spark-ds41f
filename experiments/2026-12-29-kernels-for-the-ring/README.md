# Four kernel changes joined with rounds four and five, for the ring boot

Status: joined on 29 December 2026 with rounds four to six. Unit tests: see below. No boot yet. **It acts on one and two Sparks too:** one boot on one Spark and one on the ring, whichever is free first.

They go into the candidate through the merges on this branch:

| | Change | Merge | Acts on |
|---|---|---|---|
| 1 | kernel limits | `34b27180090` | all |
| 2 | attention limits | `46afb47ddeb` | all |
| 3 | expert tiles on two Sparks | `0004ef51fe7` | two |
| 4 | the drafter's head | `d727d577ed5` | three and four |
| 5 | the output projection's 64-row tile up to 192 rows of a Spark's share | `5109a5996f5` | split prompts: two and more |
| 6 | the directive for matrix kernels | `70efc9dfbcc` | all |
| 7 | split steps up to 768 rows go in bands | `4decf17b350` | three and four |

Base: `8705c124767` (`exp/2026-12-29-rounds-four-to-six`), merged in at `e5d5b9b216a`. **`5109a5996f5` is everything but 6 and 7,** to compare against. Any one of them comes out with `git revert -m 1` of its merge.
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

**Step 4 is out.** Both faults came from it: a block that took tiles in turn ended at the first one without an expert, which with a slot map can lie in the middle, and its wait stood inside the loop over the tiles, where the check does not accept
one. The first was cured. Then its timing decided: empty tiles cost nothing at six rows on three and four Sparks (-0.3 to +0.8%), and the change is 1.2 to 5.1% slower. Numbers: its own branch.
If that branch is ever merged again, the two commits that took it out have to be reverted first, or git leaves its code out without a word.

## Left to do

1. The tests of step 9 and the vocabulary's tests on the tip.
2. One boot on one Spark: start, recorded answers compared byte for byte, speed with one and four requests against rounds four to six.
3. One boot on the ring: the same, and the first token of prompts of 256 to 768 tokens, where steps 5, 7 and 9 act.
