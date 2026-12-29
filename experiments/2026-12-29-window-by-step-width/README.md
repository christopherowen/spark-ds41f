# The newer half of the slots counts only while steps are narrow

**State: written, not compiled and no unit test run yet; replays only, no boot.**

- Base: `c0c41aece75` (`exp/2026-12-28-hold-last-step`: the experts of the step before are evicted last). Branch: `exp/2026-12-29-window-by-step-width`
  (`c6dd16df650` with a share of 0.25, then 0.3).
- One variable: when a decode step takes its victims from the older half of the slots only.

## Question

A decode step evicts from the older half of the slots, by the time of last use, and chooses there by how often an expert was used. The newer half is safe. That was
the only protection for the experts of the step before. With the hold they are protected by name. What does the half still do?

It protects experts of the last few steps that were rarely used, and it exposes older ones that were used often. The wider the steps, the fewer steps the newer half
covers, and the more of it is held anyway.

## Change

The half counts only while a step uses less than 30% of the slots (`WINDOW_STEP_SHARE`), otherwise the use counts choose among all that are not held. The step's size is counted
at each choice: the slots used since this layer ran before, and those the layer needs now. C and Python do the same.

## Replays

Recorded routes, six draws. Missing experts a step, change in % against the hold with the half as it is today:

| One Spark, 5,380 slots | two answers | four | eight | copy and answer | two of each | four of each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| share 0.25 | 0 | -0.8 | -1.6 | -1.8 | -0.6 | -0.1 |
| **share 0.3** | 0 | **-0.5** | **-1.6** | **-1.8** | **-0.5** | -0.1 |
| share 0.35 | 0 | -0.3 | -1.6 | -1.8 | -0.5 | -0.1 |

| Two Sparks, 9,980 slots a node | one answer | four | eight | two of each | four of each | four copies | eight copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| missing a step, r14 | 15.1 | 45.8 | 81.7 | 84.7 | 155.2 | 131.4 | 163.6 |
| the hold | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| the hold and share 0.25 | 0 | 0 | +0.6 | +1.3 | -2.1 | -0.2 | -0.1 |
| **the hold and share 0.3** | - | - | **0** | **-0.2** | **-2.1** | - | - |
| the hold and share 0.35 | - | - | 0 | 0 | -2.2 | - | - |

0.25 was the first choice, from one Spark alone. On two it makes two groups worse; 0.3 does not, and on one Spark gives up 0.3% of four answers' misses. So 0.3 is for both, chosen on these replays.
The share is of the slots, so a step of the same width is "narrow" on two Sparks for longer.

## Cluster shapes

| Shape | Acts there | Measured |
| --- | --- | --- |
| one Spark | yes, from four answers or a copy beside an answer on | replays |
| two Sparks | the hold: nothing changes in any group. The share: only with eight requests that partly copy | replays with the routes and draft lengths of one Spark |
| three, four | no: all experts are in memory | - |

To test on two Sparks: eight requests at once, four of them copying a file; nothing else should move. Both ranks see the same routes.

## To do

1. `tests/kernels/moe/test_expert_pool_optimizations.py` on a node, in C and in Python.
2. Two boots with it, against the two `held` boots of `2026-12-28-draft-price-boots`. Expected in decode: eight answers +1.4%, copies beside answers +0.5 to +1.3%, one request
   the same. That is near the spread of two boots; the count of missing experts a step should show it.
