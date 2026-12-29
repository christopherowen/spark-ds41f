# Four kernel branches joined with round four, for the ring boot

Status: joined on 29 December 2026, nothing has run.
The four changes go into the candidate through the merges on this branch, each as its own merge: `34b27180090`, `46afb47ddeb`, `0004ef51fe7`, and `1118e750bde` only if the timing of the dead rows holds.
Their separate branches stay for review. Taken alone they conflict with round four in `moe.py`, and the two missing names under "What git did not see" would come back.
Base: `776f662e905` (`exp/2026-12-29-round-four`, before its boot). What came after `507847ffb97`, the price of an added draft, touches no kernel file. If round four moves on, it is merged in here before the boot.

## Order

| | Branch | Joined at | What was in conflict |
|---|---|---|---|
| 1 | `exp/2026-12-29-kernel-limits-for-candidate-91` `27efa145f7f` | `34b27180090` | the starts of the expert tiles. One Spark keeps round four's 96, 192 and 1,280 rows; two take this branch's 512 and 1,024 |
| 2 | `exp/2026-12-29-attention-limits-for-candidate-91` `15c77185c31` | `46afb47ddeb` | nothing |
| 3 | `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91` `9ba34a8b6a1` | `0004ef51fe7` | the same starts. `moe.py` and the two test files are that branch's, whole: round four has nothing else in them |
| 4 | `exp/2026-12-29-dead-expert-rows` `301e6e9a462` | `1118e750bde` | nothing. Last, because it goes in only if its timing holds; without it, take `0004ef51fe7` |

## What git did not see

In step 3 the lines in conflict were not all that had to change. Outside them `tall_min_rows` still chose by `wide_slots` and `TALL_SLOT_WIDE_PREFILL_ROWS`, two names that the resolved lines no longer define, and a test set the
second one. Every plan would have failed when it was made. Taking the three files whole from the branch removes both.

## Read after joining

- The one-bit expert kernels have one place that launches them, `_run_decode_1bit`. All three ways through it (one's own sum, into the network's buffer, in two steps) hand over the number of tiles that step 4 needs.
- `decode_1bit_max_rows` ends below the 32-row tiles on one and two Sparks: 95 and 204 rows. Three and four keep 768.
- `indexer.py` is round four's. `sparse_mla.py` is the attention branch's.

## Left to do

1. The unit tests of expert kernels, slots, column strips, attention, norm, head and prepared kernels on this commit: `node.sh dgx1 HH:MM` on a node without an engine, about 15 minutes.
   `node.sh` also runs the tests and timings of the branches that are not in here yet (the rest of `dgx1`, and `dgx2`). It starts nothing on a node with a container or a program on the GPU.
2. The ring boot, with answers compared.
