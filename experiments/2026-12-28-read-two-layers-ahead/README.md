# Naming missing experts two layers early

**Status: rule written, nothing recorded yet.** This sizes an idea. Nothing in `packages/` changes.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`).

## Question

One Spark holds about a third of the experts and reads the others from its drive. A layer knows its experts only when its
router has run, so the GPU and the drive largely take turns: with one request the drive moves about 1.1 GB per step, which
is 8 of its 13 GB/s. Today each layer's router input also goes through the next layer's router
(`RouterLookaheadPredictor`), and the drive starts on what that names. How many of the missing experts can be named two or
three layers early, how often is such a guess right, and how much shorter would a step get?

## Guessers

The state is the router input of layer `L`. For the layers `L+1`, `L+2` and `L+3`:

- **a** the later layer's router on that state, scaled by the ratio of the two layers' norm weights, as today;
- **b** the same, plus a correction per expert learned while serving from its earlier errors;
- **c** the same, plus a small linear correction fitted offline on recorded prompts. This one is fitted. It would change
  which experts are read early, never the drafter or an output.

## Rule, written before the recordings

The first six prose and six code prompts, and the prompts of ordinary text, fit whatever a guesser needs. The last six of
each kind test it.

Build it only if, on the test prompts, the replay makes a step with one request at least 3% shorter than with today's
reads one layer ahead, prose and code together. The replay counts only if it gives today's step time within 5%. Reported
beside it: how many of the roughly 52 missing experts of a step arrive before their layer needs them beyond today's. About
20 more is what the larger goal for one Spark needs.
