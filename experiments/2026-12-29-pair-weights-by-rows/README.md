# The pair weights of a step's requests, averaged by rows

**State: written, not compiled and no unit test run yet; replays only, no boot.**

- Base: `148876b9107` (`exp/2026-12-28-prompt-victims`), which holds the pair counts by row. Branch: `exp/2026-12-29-pair-weights-by-rows`.
- One variable: how `update_pair_gain` combines the weights of the requests that share a step.

## Question

With the pair counts, an expert's use count is multiplied by a weight: how much likelier than by chance it runs together with the experts of this step.
Each request of the step gives its own weight, and the step takes their mean. Every request counts alike, whether it has 3 rows in the step or 16.
Is that the best mean?

A request that copies a text runs with all its drafts, 16 rows a step. An answer beside it has about 3. The next step of the copy needs far more experts than the
next step of the answer, so its opinion on what to keep should count for more.

## Change

The mean is taken over the rows: a request with 16 rows counts 16 times, one with 3 rows three times. A request without a live row does not count, as before.
C and Python do the same arithmetic. With one request in the step the result is today's, up to the last bit of a float.

## Replays

The recorded routes of one Spark, 5,380 slots for the model's layers, with the hold and the window of `exp/2026-12-28-hold-last-step` in both arms (this branch is without
them). Decode rate against the mean of today, six draws, +- is the standard error:

| | two answers | four | eight | two copies and two answers | eight, mixed | one answer, four copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| by the square root of the rows | +0.20 | +0.46 | +0.53 | +2.73 | +1.44 | 0 |
| **by the rows** | **+0.30 +-0.03** | **+0.55 +-0.04** | **+0.49 +-0.05** | **+3.67 +-0.13** | **+1.87 +-0.09** | **0** |
| by rows^1.5 | +0.25 | +0.20 | -0.22 | +2.54 | +1.02 | 0 |
| by rows^2 | -0.02 | -0.61 | -1.59 | +0.80 | -0.37 | 0 |
| mean of the logs | -3.23 | -10.08 | -10.94 | -5.16 | -2.02 | -0.21 |
| each weight held between 1/8 and 8 | -5.42 | -0.41 | +0.31 | -0.05 | +0.43 | 0 (one answer: -8.95) |
| the largest weight | -0.12 | +0.24 | -0.02 | +0.20 | -0.01 | +0.06 |

`replays.txt` has all numbers, and a second line for each with steps of more than 32 rows choosing by the same rule. The power was tried after the plain rows had won; it is
the best of the four, so nothing was fitted. The rates come from a formula for a step's time, not from an engine.

## Cluster shapes

| Shape | Acts there | Measured |
| --- | --- | --- |
| one Spark | yes, with two or more requests at once | replays |
| two Sparks | only with `pair_eviction` on, which is off in their profiles | replays, below: worth turning on |
| three, four | no: all experts are in memory | - |

**Two Sparks, 9,980 slots a node for the model, replays with the routes and draft lengths of one Spark.** Missing experts a step, with the other eviction rules of 29 December in all columns:

| | without the weights | mean of the requests | mean of the rows |
| --- | ---: | ---: | ---: |
| one answer | 15.1 | 13.7 (-9.4%) | 13.7 (-9.4%) |
| two | 24.6 | 21.8 (-11.1) | 21.8 (-11.3) |
| four | 45.8 | 40.6 (-11.5) | 40.3 (-12.0) |
| eight | 81.7 | 72.0 (-11.8) | 71.6 (-12.3) |
| two copies and two answers | 84.6 | 76.9 (-9.1) | 74.3 (-12.1) |
| eight, half of them copies | 152.0 | 146.7 (-3.5) | 142.7 (-6.1) |
| two copies | 104.5 | 99.5 (-4.9) | 99.5 (-4.9) |
| four copies | 131.2 | 124.2 (-5.4) | 124.2 (-5.4) |
| eight copies | 152.7 | 144.5 (-5.4) | 144.5 (-5.4) |

Every group misses fewer. No record in `experiments/` has a boot of two Sparks with `pair_eviction`, nor a reason why it is off there. The standard error is 0.2 to 0.5%, 0.9 for two copies.

To test there: `expert_offload.pair_eviction` true against today, with one, four and eight requests and two copies beside two answers, two boots each. The replay does not cover the first token of short prompts;
a simulation in `2026-12-28-pair-counts-by-row` has four short code prompts at once missing more there, so watch that.

## To do

1. `tests/kernels/moe/test_expert_pool_optimizations.py` on a node: C and Python to the bit, and `test_pair_gain_is_the_mean_over_the_rows_of_the_requests`.
2. Two boots each with and without, on top of the hold, with the client of `2026-12-28-draft-price-boots`. Expected: `mix-four` about +3.7%, `eight` and the groups of four
   +0.5%, too small to show in two boots; one request the same within the spread.
