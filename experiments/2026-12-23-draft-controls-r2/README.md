# A draft cutoff that does not cost code anything

**Status: written, not built, not run on a GPU.** Base: `efa7e9a3a45` (candidate-88 r7, which ships the rule this replaces).

`draft-controls-tp4-r1` failed its keep rule. The new cutoff made code 0.8 to 2.7% slower at 1 to 8 streams. This keeps the cutoff, fixes the two reasons, and measures it against a control that differs in nothing else.

## What r1 measured

Five boots, greedy output identical. The control was candidate-88 r6; the other arms were r7.

| Tokens/s | Control | Break-even, 2 boots | Drafts verified a step | Killed rows that would have been accepted |
|---|---:|---:|---:|---:|
| 16 prompts, 1 stream | 97.89 | 97.17, 97.53 | 2.795 to 2.612 | 16% |
| code, 1 stream | 135.1 | 132.2, 133.3 | 4.554 to 4.229 | 54% |
| code, 2 streams | 250.0 | 245.1, 243.2 | | 49% |
| code, 4 streams | 441.2 | 433.3, 431.1 | | 54% |
| code, 8 streams | 742.4 | 724.3, 736.8 | | 46% |
| prose, 32 streams | 915.2 | 1005.8, 1021.1 | 1.901 to 1.616 | 24% |

The `price` arm, with a one-stream price of 0.158 of a step, read 97.81 and 97.59 on the 16 prompts.

- **The confidences were wrong, not the price.** The cutoff killed rows it was told had under a 27% chance, and about half would have been accepted. The estimator is fitted over all traffic, so it is right on average and wrong for one text.
- **The price was about right.** Each dead row on code saved 1.80, 1.06, 0.78 and 0.38 ms at 1, 2, 4 and 8 streams. The code assumes 1.82, 0.99, 0.52 and 0.34 ms for a whole row. The kernel timings say a dead row saves about three quarters of a row.
- **The gain at 32 streams is probably not the cutoff's.** Release 1221, with the old cutoff, already averaged 1,012.6 tokens/s there (909.6 to 1,042.1 over 12 samples). This point has a fast and a slow mode, and the control's 72.4 ms a step is the slow one. The saving would also have to be 1.04 ms a row, more than twice what a whole row costs at that load.
- **The control was another image.** r7 also changed the router gate, the network sends, the attention kernel and the GLP strength.

## Changes

| Commit | Change | Output |
|---|---|---|
| Price a dead draft row at the part of a row it saves | The cutoff is 0.9 of the break-even of a whole row. | same |
| Correct each request's draft confidences with its own record | Each request keeps one correction, learned from how many of its verified drafts were accepted. It is applied to the drafter's confidences before anything reads them. | same |

The correction starts at zero with every request, forgets over about 50 steps, and acts only on what is left after one standard error. It is in `spec_decode/request_calibration.py`. Every rank computes it from the token counts and confidences it already budgets from. There is no setting for either change.

## What to expect

`budget_model.py` runs the real budget code of r6, r7 and this branch on synthetic text. Tokens for the time against r6, in percent, if a dead row saves what r1 measured:

| | 1 stream | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Code read too low, r7 | -1.0 | -1.4 | -1.1 | -1.0 | -0.2 | 0.0 |
| Code read too low, this branch | +0.4 | +0.9 | +0.9 | +0.8 | +1.4 | +0.5 |
| Agent text, requests differ | +0.7 | +1.1 | +1.2 | +1.3 | +1.3 | +0.7 |
| Code beside prose | +0.2 | +1.9 | +1.4 | +1.4 | +1.7 | +1.0 |
| Prose, requests differ | +0.7 | +1.4 | +1.5 | +1.4 | +1.1 | +0.6 |
| Prose, read right | -0.1 | +0.4 | +0.8 | +0.7 | +0.6 | -0.1 |

The lowest value anywhere, with a dead row saving 0.75 to 1.25 of a row, is -0.13. **These are synthetic.** They say which rule is better and where, not what the served model gains. The host does about 35 us more work a step (measured on a laptop), and the GPU a few small operations.

Text that the confidences already fit gains nothing from the correction. So the bench's `prose` points may show no change, and the sweep, the distinct streams and the agent replay are where it should show.

## Passed, on a laptop only

- The whole host test suite: 1,200 tests, 2 skipped.
- The new and changed package tests that need no torch, with torch and vLLM stubbed.
- The control overlay against r6's own code: within 0.02% on 144 synthetic runs.
- The lab's checks on all four run specs. The agent replay also needs its harness, dataset and tokenizer, which are only on the cluster.

## Not run

The image build, every package test that needs torch, and every boot. In particular nothing has run `correct_confidences` on a tensor, or the hook at the end of `DFlashSpeculator.propose`.

## To queue

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests. The lock already names this branch's package tree. vLLM, SparkNet, TileLang and NCCL are r7's.

1. Build from the pushed commit.

   ```sh
   bin/spark --cluster-config experiments/2026-12-23-draft-controls-r2/tp4.json build prepare
   bin/spark --cluster-config experiments/2026-12-23-draft-controls-r2/tp4.json build check
   bin/spark --cluster-config experiments/2026-12-23-draft-controls-r2/tp4.json build image --apply
   ```

2. Run the release tests (`docs/release-benchmark.md`). `test_request_calibration.py`, `test_adaptive_verification.py` and `test_dflash_dcp.py` cover the change.
3. Gate, then speed, then the suites and the agent replay. Stop at the first that fails.

   ```sh
   bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls-r2/gate-tp4.json --apply
   bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls-r2/screen-tp4.json --apply
   bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls-r2/suites-tp4.json --apply
   bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls-r2/agentx-tp4.json --apply
   ```

Both arms use one image. `control` puts r6's cutoff back through `control/sitecustomize.py`. On its first boot check that the engine log says `Draft cutoff: candidate-88 r6's (experiment control)`. Without that line the control is not one.

## Reading it

- **Keep** if no point is slower than the control by more than its interval on both boots, and the sweep, the distinct streams or the suites' paired decode is faster on both.
- **Code at 1 to 8 streams decides it.** r1 lost 0.8 to 2.7% there. A loss on both boots means the correction is not working: compare `verified_per_draft` and `accepted_per_draft` with the control's.
- **At 32 streams compare `step_ms` mode by mode.** There are 12 samples a boot for that reason. A mean over both modes says nothing.
- **Greedy output must be identical** between the arms, alone and in a batch.
- **The saving of a dead row** can be read directly this time: the difference in `step_ms` over the difference in dead rows, on one text and one image. If it is outside 0.75 to 1.25 of a row, set `DEAD_ROW_SAVING` to it.

**If it is rejected, r7 still needs a change,** because it ships the rule that lost. Put r6's cutoff back: `control/sitecustomize.py` has it in two lines.

## Not covered

- **The other shapes.** `tp1` prices rows while serving, so only the correction acts there. On `pp2-*` the confidences arrive a step earlier, so each step is graded against its neighbour. The model loses little from that, but those shapes need their own gate and screen before they ship this.
- **`pp2-tp2-ring`'s price** is still 0.25 of a step, as in `2026-12-23-draft-controls`.
