# Wide steps of answers evict by the answers' rule

**State: written, not compiled and no unit test run yet; replays only, no boot.**

- Base: `exp/2026-12-29-one-eviction-rule` with `exp/2026-12-29-pair-weights-by-rows` merged in; it needs both. Branch: `exp/2026-12-29-wide-steps-by-answer-rule`.
- One variable: the victims of a step of more than 32 rows (64 on two Sparks) that holds no prompt.

## Question

Such a step is run like a prompt's: in waves, and with the prompts' rule for who leaves the slots. But it is answers that copy a text, three or more on one Spark. Their next step
is like this one. Should it not evict as every other step of answers does, with the pair weights?

## Change

`allocate_slots` takes a prompt's rule only if the step has a prompt's rows. A wide step of answers weighs its experts by pairs first, which was left out for it. How the step is
computed and how its experts are read stays the same. With this all steps of answers choose by one rule and all steps of prompts by another.

## Replays

| One Spark, decode rate | two copies | four | eight | eight requests, four of them copying |
| --- | ---: | ---: | ---: | ---: |
| pair weights: mean of the requests | 0 | +0.9 +-0.3 | +0.3 +-0.1 | **-1.5 +-0.1** |
| **mean of the rows** | 0 | **+0.9 +-0.3** | **+0.3 +-0.1** | **0.0** (+1.90 against +1.87 without) |

With the mean of the requests the change costs mixed groups more than it brings: copies with 16 rows each and answers with three were given the same say. That is why it was dropped
at first. With the mean of the rows the loss is gone.

| Two Sparks, missing experts a step | two copies | four | eight | eight requests, four of them copying |
| --- | ---: | ---: | ---: | ---: |
| prompts' rule above 64 rows, as today | 104.5 | 131.2 | 163.5 | 152.0 |
| **answers' rule** | 104.5 | 131.2 | **152.7 (-6.6 +-0.6%)** | 152.0 |

There without pair weights, which are off on two Sparks; the gain comes from the use counts and the older half of the slots.

## Cluster shapes

| Shape | Acts there | Measured |
| --- | --- | --- |
| one Spark | steps of more than 32 rows: three copies at once and more | replays |
| two Sparks | steps of more than 64 rows: five copies at once and more | replays with one Spark's routes |
| three, four | no: all experts are in memory | - |

To test on two Sparks: eight requests that each copy a file.

## To do

1. `tests/kernels/moe/test_expert_pool_optimizations.py` and `test_prompt_victims.py` on a node.
2. In the boots of the whole rule: `copy-four`, and a group of eight copies.
