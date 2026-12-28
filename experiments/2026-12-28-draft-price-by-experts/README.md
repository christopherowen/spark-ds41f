# Pricing a draft by the experts it adds

**Status: rule written, recordings not made yet.** This sizes an idea. Nothing in `packages/` changes.

Base commit: `ffd36541335` (`exp/2026-12-27-candidate-91`, r8). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`).

## Question

With one request, one Spark verifies a draft while its chance of being accepted is worth the price of a row. The price is
the same for every row, fitted while serving (`experiments/2026-12-26-draft-row-price`): about 0.4 of a step's fixed time,
or 366 MiB of reads. Rows differ in how many experts they need that are not in memory. If the engine knew or predicted that
number for each draft, how many more tokens per second would the same drafts give?

## What is known when the engine decides

`AdaptiveVerificationManager.get_num_tokens` sets the cutoff on the CPU, before the step. With one stream it admits every
draft, and the kernel that puts the drafts into the input marks those below the cutoff dead, on the GPU, with this step's
confidences.

- Known there: the draft tokens, their confidences, which experts are in memory (`expert_to_slot_gpu`), and anything the
  engine kept from earlier steps.
- Not known: which experts a row will use. A layer's router says so only when the row has reached that layer.

## Recordings

`route_log.patch` (measurement only, not applied on this branch) writes for every decode step the draft tokens, all
confidences, the cutoff and price, the live rows, and for each of the 40 layers the experts of each live row and those that
were missing. Two boots of the same 24 prompts, one at a time, 256 tokens each, temperature 0:

- `natural`: the engine as it is.
- `all`: every draft is verified, but one token of each step is kept. So every position of the text shows the drafts the
  engine would make there, and the experts of each. Any rule for choosing drafts can then be replayed over the same text.

```sh
experiments/2026-12-28-draft-price-by-experts/arm.sh natural OUTDIR
experiments/2026-12-28-draft-price-by-experts/arm.sh all OUTDIR
```

## Replay

`replay.py` walks each answer as the engine would: at a position it takes the drafts recorded there, applies a rule, runs
the experts of the chosen rows through this repository's own `GlobalExpertSlotPool`, and goes on after the last accepted
draft. So a draft that is accepted costs reads that the next step would need anyway, and a rule changes what is in memory
later. The time of a step comes from a fit over the recorded steps. The replay counts only if it reproduces `natural`:
tokens per step and missing experts per step within 5%.

## Rule, written before the recordings

The first six prose and six code prompts fit whatever a rule needs. The last six of each kind test it, prose and code
together, as tokens over time.

Build it only if a predictor that uses what is known at the decision gains at least 2% over today's price on the test
prompts, and at least 1% over the best flat price, which needs no experts at all. The gain with the true numbers is
reported as the most that any predictor could reach.
