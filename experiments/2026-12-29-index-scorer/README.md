# Index scorer with block maxima: three faults, then four blocks an SM

**Status: timed on 29 December 2026. The three repairs are in `exp/2026-12-29-kernel-limits-for-candidate-91`. Four blocks an SM are dropped: decode steps now score all positions
(`2026-12-29-index-all-positions`), and for the prompt chunks that are left four and five are level.**

**Base:** `ae5f6e51511` (candidate-91, r15). Two changes, one commit each:

1. `97aca91a64e`: three faults of the scorer fixed.
2. `b40975f301b`: four blocks an SM instead of five for groups of four rows.

## What was wrong

The scorer works on groups of four rows (six above 192 rows). Each group gets up to 48 blocks, and each block takes chunks of the text in turn.

- **Short texts ran on one block.** A chunk was 32 tiles of 64 positions whatever the text's length. Up to 4K tokens (2,048 positions) one block of 48 did all the work of its
  group, so the kernel took 118 us at 4K for any number of rows. The text's length now sets the chunk.
- **The end of the text was read once per row.** The rows of a request share one read of its keys. The chunk that holds the text's end never did.
- **A dead row ended the sharing.** Launches are padded to fixed row counts, and a padding row has length 0. That counted as the shortest text of the group, so nothing was shared.
  The scorer of all positions had this fault too.

## Question and rule, set before the run

Is the scorer faster than candidate-91's at every step of 6 to 96 rows and 1K to 256K tokens, and are four blocks at least as fast as five? Where four blocks lose more than the
control's spread, the cause comes first and the choice after it. Written scores, block maxima and selected positions must be the same bytes.

Known from the first timing (`experiments/2026-12-28-kernel-limits-by-shape/runs/first/scorer.jsonl` on `exp/2026-12-28-kernel-limits-by-shape`): four blocks were as fast as five or
faster in 136 of 154 cases. To explain:

- 12 rows with 4 live at 256K, warm: 50.8 us with five, 56.9 with four.
- 48 full rows at 4K, warm: 15.9 us with five, 16.9 with four.
- 48 full rows at 256K, cold: the fixed kernel with five blocks took 926 us, candidate-91's 894.

## Answer

Runs: `runs/` of `2026-12-29-index-all-positions`, dgx1, nothing else running, same bytes everywhere.

- **The repairs:** the scorer alone takes 113.6 us at 4K and eight requests in candidate-91 and 22.9 after them, 151.6 and 100.8 at 32K, 396 and 375 at 128K.
- **Four blocks against five:** 1 to 8% faster at eight requests, up to 4% slower at two requests with two live rows (67.2 and 70.0 us at 128K), 5% slower at eight requests and 4K with everything in the cache (13.7 and 14.5).
  Prompt chunks of 97 and 128 rows: 2% faster to 3% slower.
- **The cases to explain:** at 48 full rows and 256K five blocks lost to candidate-91 again (819 and 852 us), and four did not win (822 and 811), while groups of six rows took 511. So blocks are not the cause:
  every second group of four rows holds rows of two requests, which have no keys in common and are read row by row. Why the two small cases lose with
  four (1 us at 4K, up to 3 us at two requests) was not found out, and matters no longer.

## Commands

On a node held for it:

    experiments/2026-12-29-index-scorer/run.sh OUT.jsonl 2026-12-29-index-scorer/scorer.py score [quick]
    experiments/2026-12-29-index-scorer/run.sh OUT.jsonl 2026-12-29-index-scorer/scorer.py plan 524288 [quick]
    experiments/2026-12-29-index-scorer/run.sh OUT.jsonl 2026-12-29-index-scorer/scorer.py plan 1048576 [quick]

`score` times the scorer alone, `plan` a layer's whole selection and also the route over all positions. Trains of about 500 us, because the GPU's timer moves in steps of 1.024 us.

## Tests

`test_block_scorer_on_decode_steps` in `test_deepseek_v41_tilelang.py`: steps of 1 to 8 requests with pages of their own, a common beginning, dead rows and an infinite query scale,
against the reference arithmetic. Groups of four and six rows; 65,536, 524,288 and 1,048,576 positions.

On dgx2 in image `spark-ds41f:exp-candidate-91-r15-locked`, commit `b40975f301b`, all index tests of that file: 65 passed, 1 skipped (01:10 UTC, 29 December).

## How often it runs

Four times a decode step, on every shape: the layers that select over all positions are 2, 8 and 14 (524,288 positions with 1M context) and 20 (1,048,576, which also publishes the
candidates of the four later layers). It runs from 8 launched rows on in the first three and from 6 on in layer 20. Every Spark scores all rows, so a step saves the same time on
every shape.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| All, with 1M context | decode steps from two requests on (layer 20: from 6 rows on), prompt chunks of 97 rows and more | the kernels alone, which do not depend on the number of Sparks | a boot on one shape: 2, 4 and 8 streams at 4K and 32K, answers compared |
| Any, with a shorter context | the fault with dead rows in the scorer of all positions | no | the same |
