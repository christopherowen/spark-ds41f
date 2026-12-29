# Four kernel changes joined with rounds four and five, for the ring boot

Status: joined on 29 December 2026. Unit tests: see below. No boot yet.
They go into the candidate through the merges on this branch: `34b27180090` (kernel limits), `46afb47ddeb` (attention limits), `0004ef51fe7` (expert tiles on two Sparks) and `d727d577ed5` (the drafter's head).
The change for dead expert rows (`1118e750bde`, `ef1922e6fc2`) is **out again** (`4870ebc3d8e`, `15cfe9117b6`): it is slower, see below. `moe.py` is the file of `0004ef51fe7` again, byte for byte.
The separate branches stay for review. Taken alone they conflict with round four in `moe.py`, and the two missing names under "What git did not see" would come back.
Base: `0ea7fdebbe2` (`exp/2026-12-29-rounds-four-and-five`), merged in at `b7f5a6753e2`. The four branches were joined on `776f662e905` (round four before its boot). What came after it changes no kernel file:
the idle thread's error line and the prompt plan in `cache.py`, and the locked host memory. The experts' tests passed on its code (`ccfd78ff9b5`): 441, none failed.

## Order

| | Branch | Joined at | What was in conflict |
|---|---|---|---|
| 1 | `exp/2026-12-29-kernel-limits-for-candidate-91` `27efa145f7f` | `34b27180090` | the starts of the expert tiles. One Spark keeps round four's 96, 192 and 1,280 rows; two take this branch's 512 and 1,024 |
| 2 | `exp/2026-12-29-attention-limits-for-candidate-91` `15c77185c31` | `46afb47ddeb` | nothing |
| 3 | `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91` `9ba34a8b6a1` | `0004ef51fe7` | the same starts. `moe.py` and the two test files are that branch's, whole: round four has nothing else in them |
| 4, taken out | `exp/2026-12-29-dead-expert-rows` `301e6e9a462` | `1118e750bde` | nothing. It goes in only if its timing holds. Its cure `e27e5c17e78` came in at `ef1922e6fc2` |
| 5 | `exp/2026-12-29-drafter-head-empty-rows` `cba270e4931`, which holds `exp/2026-12-29-drafter-head-two-blocks` `418f9c3a353` | `d727d577ed5` | nothing. Needs 1. `vocab.py` is that branch's, unchanged |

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
| `ef1922e6fc2` | expert tiles, those with a slot map or for decode, with the cure of step 4 | 42 passed, among them the two that had failed |

**Step 4 is out.** Both faults came from it: a block that took tiles in turn ended at the first one without an expert, which with a slot map can lie in the middle, and its wait stood inside the loop over the tiles, where the check does not accept
one. The first was cured. Then its timing decided: empty tiles cost nothing at six rows on three and four Sparks (-0.3 to +0.8%), and the change is 1.2 to 5.1% slower. Numbers: its own branch.
If that branch is ever merged again, the two commits that took it out have to be reverted first, or git leaves its code out without a word.

## Left to do

1. All unit tests of the table again on the tip, without step 4, with the head and the code of rounds four and five.
   `node.sh` also runs the tests and timings of the branches that are not in here yet (the rest of `dgx1`, and `dgx2`). It starts nothing on a node with a container or a program on the GPU.
2. The ring boot, with answers compared.
