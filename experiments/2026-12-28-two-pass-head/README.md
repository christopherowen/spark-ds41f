# One Spark: read the output head's screening copy in two halves of 4 bits

Status: measured on one Spark, kept for the stacked build, nothing promoted.

- **Base commit:** `3110838d417` (candidate-91, r10), shape `tp1`, 4 KiB kernel, profile
  `experiments/2026-12-27-candidate-91/tp1-4k.json`.
- **One variable:** how the certified first pass over the output head reads its 8 bits a weight: at once (today) or the upper
  4 bits of every row first and the lower 4 bits only of the rows that can still win.
  A second change came out of the runs and is timed with it: greedy steps ask for the best token instead of the best four.

## Question

Picking a token reads an 8-bit copy of the head (129,280 rows of 5,120, 662 MB on one Spark) with a certified bound a row, then
reads in full (7,680 bytes a row) only the rows that can still win. With one request the head takes about 3.0 of 127 ms a step.
Can it take about 1 ms less without changing a token?

`experiments/2026-12-22-head-screen-4bit` measured the split for four Sparks and dropped it: a rank compares with its own best
row there, and 89 to 114% of the bytes were left. With the best score of the whole head known the same data gave 55% at 1 to 4
rows and 69% at 5 to 16. One Spark always knows that score. `experiments/2026-12-24-six-bit-head-screen` was dropped because
greedy steps asked for the best four rows (the sink check) on every rank. In r10
**greedy steps on one Spark ask for the best four too**: `"sink": null` in the profile means the model's own default, which is on, and the sink check
kept three spare tokens a step. Nothing reads them since a sunk row is done again with its own token, so the last change here asks for one
("One candidate a row" below). Two earlier versions of this page were wrong about it: first that greedy steps ask for the best row only, then that
relaxed acceptance is what asks for four.

## Rule

Changed before any measurement: there is no minimum gain. The way that is faster at a row count is kept for that row count, and
where the two halves lose, the reason is looked for (blocks that fit an SM, waves of blocks, memory rate reached) and variants
are tried before anything is closed. Tokens and scores must still have the same bits everywhere, and the change stays separate
so that it can be stacked with others. The first version of the rule, which this replaces in points 1, 2 and 4:

1. **Survivors.** On about 2,000 captured steps of one Spark's whole head: stop if the two halves and the full rows together
   leave more than 65% of today's bytes at 1 to 8 rows.
2. **Kernels.** Keep going only if the whole head, from the norm of the inputs to the pairs, takes at least 0.7 ms less a step at
   1 to 8 rows in alternating timings on captured steps, and no row width that one Spark serves (8 seats, up to 7 drafts and
   longer copied ones, so 1 to 128 rows) is slower by more than 1%.
3. **Tokens.** Every pair (token and score) has the same bits as today's head on every captured step. One difference is a defect.
4. **Engine.** Two boots with and two without, alternating, on one node with the same slots: all answers at temperature 0 the
   same, decode with one and with four requests not slower than the spread, and the head's own time a step lower by at least
   0.7 ms with one request.

## Runs

All on one Spark (sp7, 2026-12-28), image `spark-ds41f:exp-candidate-91-r6` with the `spark_ds41` named.

1. **Capture**, 16:10 to 16:18 UTC, r10's package: `capture.sh ~/two-pass-head/out/capture`. 2,048 steps, 13,623 rows of prose,
   code and other languages with one and four requests, greedy, sampled and thinking. 1,777 of the steps have 5 to 8 rows.
   The inputs come from served text; they are deleted from the node.
2. **Count, first try**: stopped by hand. The script had no import guard, the kernel compiler starts processes, and each loaded
   the head again until the node had 2 GiB left. All scripts here have the guard and a memory limit now.
3. **Count** (`run.sh OUT.txt count.py OUT.json`, `results/count.json`). No winner dropped on any step. Bytes of today's head:

   | Rows a step | Best token, two halves | without the lower half | Best four, two halves |
   | --- | ---: | ---: | ---: |
   | 2 | 0.52 | 0.55 | 0.62 |
   | 3 to 4 | 0.56 | 0.68 | 0.71 |
   | 5 to 8, greedy | 0.69 | 1.06 | 0.83 |
   | 5 to 8, sampled | 0.64 | 0.92 | 0.80 |
   | 9 to 16 | 0.61 | 0.82 | 0.90 |

   A first pass of 3 or of 2 bits leaves nearly every row. Norms of 16 blocks of columns do not help.
4. **Unit tests**, three failed builds first: the kernel language does not take a buffer swap by a Python conditional; the wide tiles had
   thread counts that do not divide the byte slices; one limit on the tables' tightness was guessed too small. The last run
   passed 7 of 8, with the rows built right at the bound among them; the limit was changed after it and the tests not run again.
5. **Kernels with one norm a row** (`run.sh OUT.txt bench.py OUT.json --parts --check`, commit `da6c77b6`, `results/one-norm.json`).
   No pair differs in a bit on any of the 2,048 steps. Whole head in ms, cold L2, alternating:

   | Request | Rows a step | Steps | Today | Halves | Left after the first | Full rows today | Full rows, halves |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | greedy, best 1 | 2 to 2 | 5 | 2.90 | 1.82 | 3,975 | 2.8 | 5.4 |
   | greedy, best 4 | 2 to 2 | 5 | 2.86 | 2.26 | 32,065 | 13.2 | 50.8 |
   | greedy, best 1 | 3 to 4 | 27 | 2.83 | 1.94 | 15,734 | 5.9 | 24.1 |
   | greedy, best 4 | 3 to 4 | 27 | 2.86 | 2.66 | 54,314 | 26.2 | 158.4 |
   | greedy, best 1 | 5 to 8 | 1194 | 2.87 | 2.59 | 48,761 | 12.0 | 106.9 |
   | greedy, best 4 | 5 to 8 | 1194 | 2.87 | 3.21 | 86,224 | 45.8 | 364.1 |
   | greedy, best 1 | 9 to 16 | 93 | 2.87 | 2.14 | 27,638 | 15.1 | 58.7 |
   | greedy, best 4 | 9 to 16 | 93 | 2.89 | 3.60 | 103,149 | 71.7 | 383.9 |
   | greedy, best 1 | 17 to 32 | 1 | 2.98 | 3.38 | 77,045 | 34.0 | 225.0 |
   | greedy, best 4 | 17 to 32 | 1 | 3.09 | 4.37 | 123,317 | 132.0 | 1020.0 |
   | sampled, best 1 | 2 to 2 | 1 | 2.83 | 1.68 | 4 | 2.0 | 2.0 |
   | sampled, best 1 | 3 to 4 | 14 | 2.85 | 2.08 | 20,855 | 6.9 | 35.7 |
   | sampled, best 1 | 5 to 8 | 583 | 2.86 | 2.36 | 36,578 | 11.3 | 73.3 |
   | sampled, best 1 | 9 to 16 | 121 | 2.91 | 2.37 | 29,485 | 16.0 | 62.6 |
   | sampled, best 1 | 17 to 32 | 9 | 3.02 | 2.74 | 39,643 | 24.4 | 77.7 |

   Why it wins at few rows and not at more: neither the blocks nor the memory rate change with the rows (the first pass takes
   1.60 to 1.65 ms at every width). It is the bound. One uncertain row in a step keeps tens of thousands of vocabulary rows
   alive, every row's survivors are read for all, and more rows a step hold an uncertain one more often. Reading half of 48,000
   scattered rows takes 0.88 ms, which eats the gain.
6. **A better bound** (`count2.py OUT.json`, `results/groups.json`; `--more`, `results/groups-more.json`). The inputs of the head are
   far from even: 128 of 5,120 directions carry 59% of their energy (the heaviest 128 columns only 7%). The bound |x| |rest| treats
   all directions alike. Splitting it into a sum over groups of directions of |x in the group| |rest in the group| is as certain and
   costs a few numbers a row. Directions fitted on the *other* kinds of text, rows left after the first pass:

   | Bound | Best, 3 to 4 | Best, 5 to 8 | Best, 9 to 16 | Best four, 5 to 8 | Bytes at 5 to 8 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | one norm | 15,689 | 48,664 | 27,572 | 84,897 | 0.690 |
   | 2 groups (128, rest) | 6,871 | 18,098 | 9,907 | 50,400 | 0.572 |
   | 4 groups (16, 64, 256, rest) | 5,825 | 14,436 | 8,115 | 45,026 | 0.559 |
   | 64 directions coded in 4 bits, 3 groups | 4,316 | 10,254 | 5,691 | 36,518 | 0.549 |
   | 128 directions coded in 4 bits, 3 groups | 3,708 | 8,826 | 4,863 | 32,903 | 0.549 |

   Built with 4 groups. The directions are fitted offline on the captured inputs and shipped as 8-bit values. They decide speed
   only: the bound holds for any orthonormal set.

The next runs are on sp6, 18:18 to 18:44 UTC, on a loan of about 20 minutes that ran 6 minutes over. The captures were copied
there and deleted at the end.

7. **Unit tests and a first benchmark of the groups: a defect.** 15 passed, 1 failed (rows right at the bound), and in
   `bench.py --one-pass never --parts --check` 2,152 comparisons differed. When the code moved into a module of its own (`9118bb5bd1a`)
   the constant for the columns a 16-byte load holds became 32 instead of 16, so half of every decoded vector was left-over
   stack. The scores were garbage, nearly every row was then read in full, and the token was still right nearly every time, which
   is why most tests passed. Runs 1 to 6 used the old constant and stand. Fixed in `dd4cd81f26d`; a new test compares the first pass's scores
   themselves. The tests at the bound pass in all ways since. The new test itself failed in this window: it read the buffer after the next kernels had
   marked the candidates in it with infinity. It copies the buffer right after the first pass now, not run again yet.
8. **Kernels with 4 groups**, after the fix. No pair differs in a bit on any of the 2,048 steps, in any of the five runs. Whole head in ms,
   cold L2, alternating. "Held out": every kind of text is timed with directions fitted on the other two
   (`directions.py OUT.json --save`, then `bench.py OUT.json --directions code|prose|other --one-pass never --parts --check`,
   `results/held-out-*.json`), which is what a text unlike the captured ones gets. "Two passes" (`results/groups-two-passes.json`) has the shipped directions, which
   have seen these very inputs, so it flatters. "One pass" reads both halves of every row at once
   (`--one-pass always`, `results/one-pass.json`).

   | Request | Rows a step | Steps | Today | Two passes | Two passes, held-out directions | slower than today, held out | Left, held out | One pass over both |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | greedy, best 1 | 2 to 2 | 5 | 2.85 | 1.62 | 1.61 | 0 of 5 | 1,123 | 3.07 |
   | greedy, best 4 | 2 to 2 | 5 | 2.85 | 1.74 | 1.93 | 0 of 5 | 17,309 | 3.09 |
   | greedy, best 1 | 3 to 4 | 27 | 2.83 | 1.63 | 1.71 | 0 of 27 | 6,202 | 3.10 |
   | greedy, best 4 | 3 to 4 | 27 | 2.88 | 2.03 | 2.30 | 4 of 27 | 37,115 | 3.10 |
   | greedy, best 1 | 5 to 8 | 1194 | 2.84 | 1.68 | 1.89 | 1 of 90 | 15,429 | 3.08 |
   | greedy, best 4 | 5 to 8 | 1194 | 2.87 | 1.98 | 2.48 | 23 of 90 | 48,102 | 3.11 |
   | greedy, best 1 | 9 to 16 | 93 | 2.85 | 1.65 | 1.80 | 1 of 59 | 8,689 | 3.10 |
   | greedy, best 4 | 9 to 16 | 93 | 2.88 | 2.64 | 3.26 | 41 of 59 | 84,815 | 3.12 |
   | greedy, best 1 | 17 to 32 | 1 | 2.99 | 1.98 | 2.39 | 0 of 1 | 30,594 | 3.33 |
   | greedy, best 4 | 17 to 32 | 1 | 3.02 | 3.36 | 4.14 | 1 of 1 | 112,305 | 3.37 |
   | sampled, best 1 | 2 to 2 | 1 | 2.86 | 1.62 | 1.64 | 0 of 1 | 3 | 3.08 |
   | sampled, best 4 | 2 to 2 | 1 | 2.87 | 1.67 | 1.73 | 0 of 1 | 3,636 | 3.12 |
   | sampled, best 1 | 3 to 4 | 14 | 2.85 | 1.70 | 1.80 | 0 of 14 | 8,362 | 3.10 |
   | sampled, best 4 | 3 to 4 | 14 | 2.88 | 2.06 | 2.36 | 2 of 14 | 37,465 | 3.21 |
   | sampled, best 1 | 5 to 8 | 583 | 2.88 | 1.74 | 1.89 | 1 of 90 | 12,068 | 3.11 |
   | sampled, best 4 | 5 to 8 | 583 | 2.90 | 1.95 | 2.48 | 16 of 90 | 45,579 | 3.15 |
   | sampled, best 1 | 9 to 16 | 121 | 2.91 | 1.85 | 1.99 | 1 of 90 | 12,066 | 3.14 |
   | sampled, best 4 | 9 to 16 | 121 | 2.92 | 2.57 | 3.19 | 60 of 90 | 71,626 | 3.24 |
   | sampled, best 1 | 17 to 32 | 9 | 3.02 | 1.94 | 2.10 | 0 of 9 | 11,145 | 3.45 |
   | sampled, best 4 | 17 to 32 | 9 | 3.07 | 3.42 | 4.06 | 9 of 9 | 104,419 | 3.51 |

   Parts at 5 to 8 rows: first pass 1.52 ms, second 0.09 (held out 0.14 to 0.36), products with the directions 0.03, full rows 0.02.
9. **Where the directions can come from** (`directions.py OUT.json`, `results/directions.json`). Rows left after the first pass, greedy:

   | Directions | Best, 3 to 4 | Best, 5 to 8 | Best, 9 to 16 | Best four, 5 to 8 | Best four, 9 to 16 | Full rows at best, 5 to 8 |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | fitted on all three kinds of text (shipped) | 1,993 | 4,039 | 2,606 | 20,640 | 46,563 | 26 |
   | fitted on the other two kinds | 5,825 | 14,436 | 8,114 | 45,026 | 81,446 | 44 |
   | weights that write into the last six layers' residual | 9,351 | 30,957 | 16,985 | 66,047 | 90,538 | 78 |
   | the same with the final norm's weights | 9,481 | 31,639 | 17,249 | 66,712 | 90,440 | 76 |
   | directions the head's rows use most | 10,350 | 37,657 | 20,199 | 73,926 | 95,928 | 85 |
   | directions the head's rows use least | 14,390 | 44,050 | 25,191 | 79,121 | 97,687 | 98 |
   | last routers' rows | 14,740 | 46,398 | 25,988 | 82,588 | 100,213 | 102 |
   | columns with the largest final norm weight | 15,534 | 48,410 | 27,389 | 84,616 | 101,541 | 104 |
   | input embedding | 15,629 | 48,584 | 27,515 | 84,812 | 101,678 | 106 |

   Directions from the checkpoint alone need no captures but leave twice the rows of held-out fitted ones, an estimated 0.3 ms more a step at 5 to 8
   rows (16,500 rows more at the measured 130 GB/s; not timed), so the fitted ones are kept.

   Why one uncertain row costs the whole step: at 5 to 8 rows 4,039 vocabulary rows are left, and the step's most uncertain row alone accounts
   for 3,368 of them; without it 1,505 would be left. Reading its survivors for that row only saves nothing, because the cost is the
   bytes of the vocabulary rows and not the products. Sending only that row the old way means reading all of the lower half (331 MB) for it.
   What helps is to spend fewer bytes on each survivor: with 512 directions of what the first pass left over coded in 4 bits (256 bytes a row, 33 MB in
   all) read first, the reads after the first pass fall from 10.3 to 2.7 MB at 5 to 8 rows and, for the best four at 9 to 16, from 119 to 32 MB.
   Counted with the shipped directions. Built as a middle pass on the branch `exp/2026-12-28-head-middle-pass`, never compiled or run; it needs 512
   directions, which are not fitted yet.
10. **The drafter on the same table** (`bench_drafter.py OUT.json`, `results/drafter.json`, 2,300 rows): 1.50 ms against 1.71 with its own 4-bit copy, the best
   token is among its 16 candidates for every row in both, and the mean error of a score is 0.251 against 0.278. The copy it no longer
   needs is 331 MB, about 19 expert slots.
11. **Sweep of settings**: stopped with an error, one setting needs more shared memory than a block may have. Not repeated yet.

The next runs are on dgx4 (64 KiB pages, image `spark-ds41f:exp-candidate-91-r10`), 19:44 to 21:33 UTC. Its numbers are not compared with those above.

12. **Unit tests** (`node.sh tests`, `more`, `checked`): 30 of 30 on `d7bb5d70`, 36 of 36 on `8b60f311` and on `74300e35`. The first builds of the
   one-pass kernel failed (two names for the same 16-bit type; the scale is passed by address now). The drafter's test failed once: one of its rows holds a
   weight of 10,000, 23 times the row's mean size, and 4 bits of a shared scale lose that row's other weights. In the real head no row goes above
   3.2 times. The kernel matches its table, so the test keeps that row for the drafter's own copy only.
13. **One pass over both halves**, adding the halves before the products (`bench-one-pass.json`): 2.88 ms against 2.73 for the best four at 9 to 16
   rows, 0.15 slower than today's kernel and 0.09 faster than its first version was against its own baseline. A sweep of tile, stage and thread settings
   (`sweep-both.json`) finds nothing faster than the setting served, and every setting of the second pass is within 0.02 ms.
14. **Two passes again, with the certificate near the best** (`node.sh more`, `held-*.json`, `gap-*.json`). No pair differs in a bit on any of the 2,048
   steps; with the distance, no pair within it. Whole head in ms, cold L2, alternating. The last five columns are timed with directions fitted on the other two
   kinds of text; for the greedy best four they have the distance of 0.75:

   | Request | Rows a step | Steps | Today | Shipped directions | Held out, no distance | Held out, as served | slower than today | Left | Full rows today | Full rows now |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | greedy, best 1 | 2 to 2 | 5 | 2.69 | 1.54 | 1.57 | 1.57 | 0 of 5 | 1,123 | 3 | 4 |
   | greedy, best 1 | 3 to 4 | 27 | 2.70 | 1.55 | 1.61 | 1.61 | 0 of 27 | 6,202 | 6 | 16 |
   | greedy, best 1 | 5 to 8 | 1194 | 2.70 | 1.59 | 1.78 | 1.78 | 1 of 90 | 15,326 | 12 | 50 |
   | greedy, best 1 | 9 to 16 | 93 | 2.72 | 1.56 | 1.68 | 1.68 | 1 of 59 | 8,457 | 15 | 33 |
   | greedy, best 1 | 17 to 32 | 1 | 2.81 | 1.85 | 2.23 | 2.23 | 0 of 1 | 30,594 | 34 | 101 |
   | greedy, best 4 | 2 to 2 | 5 | 2.71 | 1.52 | 1.81 | 1.54 | 0 of 5 | 1,613 | 13 | 9 |
   | greedy, best 4 | 3 to 4 | 27 | 2.72 | 1.57 | 2.16 | 1.66 | 0 of 27 | 7,986 | 26 | 27 |
   | **greedy, best 4** | **5 to 8** | 1194 | **2.73** | **1.64** | 2.32 | **1.88** | 4 of 90 | 19,765 | 45 | 83 |
   | greedy, best 4 | 9 to 16 | 93 | 2.76 | 1.59 | 3.05 | 1.75 | 2 of 59 | 10,973 | 72 | 62 |
   | greedy, best 4 | 17 to 32 | 1 | 2.84 | 1.97 | 3.80 | 2.43 | 0 of 1 | 37,479 | 132 | 193 |
   | sampled, best 1 | 5 to 8 | 583 | 2.72 | 1.60 | 1.76 | 1.76 | 1 of 90 | 12,895 | 12 | 42 |
   | sampled, best 1 | 9 to 16 | 121 | 2.74 | 1.68 | 1.83 | 1.83 | 1 of 90 | 12,908 | 16 | 41 |
   | sampled, best 4 | 3 to 4 | 14 | 2.74 | 1.94 | 2.20 | 2.20 | 2 of 14 | 37,465 | 30 | 110 |
   | sampled, best 4 | 5 to 8 | 583 | 2.75 | 1.83 | 2.31 | 2.31 | 15 of 90 | 42,856 | 47 | 174 |
   | sampled, best 4 | 9 to 16 | 121 | 2.76 | 2.38 | 2.98 | 2.84, one pass | 30 of 30 | 174 | 75 | 174 |

   Captured steps joined to wider ones (`join*.json`, `held-*-join*.json`), today against two passes: 24 rows, greedy best four near the best,
   held out 2.86 to 2.13 (code), 2.44 (prose), 2.65 (other languages); 48 rows 3.18 to 2.98, 3.99 and 3.55; 48 rows, best token 3.14 to 2.84, 3.18 and 3.36. 100 rows
   with the shipped directions: 3.94 to 5.02 in two passes, 3.92 to 4.20 in one. Hence the limit of 32 rows.
15. **The drafter on the same table** (`bench-drafter.json`): 1.46 ms against 1.79, best token among its 16 candidates for every row in both, mean error of a
   score 0.251 against 0.278.
16. **Engine boots** (`node.sh boots`, `arms`, `checked`; `boot.sh` holds the exact commands), 5,640 slots, no saved conversations, prompts that are none of
   the captured ones. In the order they ran:

   | Boot | Package | One request, tok/s | prose | code | Four requests, tok/s | First token, one / four | Steps, one request | Drafts a step | ms a step | GB read a step | Same answers |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | base-1 | r10 | 19.53 | 17.80 | 21.63 | 27.61 | 1.639 / 3.13 s | 1287 | 2.40 | 162.3 | 1.311 | 32 of 32 |
   | base-2 | r10 | 19.56 | 17.85 | 21.63 | 27.91 | 1.636 / 3.19 s | 1260 | 2.37 | 165.6 | 1.320 | 32 of 32 |
   | change-2 | two halves | 19.32 | 17.62 | 21.39 | 27.18 | 1.641 / 3.15 s | 1261 | 2.38 | 167.5 | 1.327 | 32 of 32 |
   | base-3 | r10 | 19.29 | 17.56 | 21.41 | 27.21 | 1.642 / 3.14 s | 1288 | 2.40 | 164.2 | 1.316 | 32 of 32 |
   | head-1 | two halves | 19.28 | 17.63 | 21.28 | 27.51 | 1.639 / 3.18 s | 1269 | 2.36 | 166.7 | 1.319 | 32 of 32 |
   | gap-1 | two halves, distance | 19.34 | 17.64 | 21.40 | 27.60 | 1.645 / 3.18 s | 1277 | 2.41 | 165.2 | 1.323 | 32 of 32 |
   | base-4 | r10 | 19.14 | 17.52 | 21.10 | 27.28 | 1.640 / 3.16 s | 1276 | 2.36 | 167.0 | 1.317 | 32 of 32 |
   | one-1 | two halves, one candidate | 19.43 | 17.77 | 21.44 | 27.44 | 1.640 / 3.17 s | 1270 | 2.37 | 165.3 | 1.319 | 32 of 32 |
   | base-5 | r10 | 19.22 | 17.49 | 21.32 | 27.47 | 1.642 / 3.16 s | 1269 | 2.37 | 167.3 | 1.321 | 32 of 32 |

   - `change-1` failed at its start and gave no numbers. `change-3` was planned and not run; the time went to `gap-1`.
   - `change-2` was disturbed: files were being deleted on the node from 20:29:43 to 20:36:29, during its requests. Listed, not used.
   - `gap-1` was meant to test the distance, which did not act: the sink check, on by default, asked for the best four however far down.
     That is how the last change ("One candidate a row") was found.
   - `base-3` has no marks at the borders of its steps.
   - Unchanged boots span 19.14 to 19.56 tok/s with one request and 27.21 to 27.91 with four. All 32 answers at temperature 0 are those of `base-1` in every boot.

   The change is smaller than the spread between boots of one build, so it is read from the GPU's own marks, in greedy steps of equal width. The parts of the 5 to 8 row steps:

   | Boot | Head, 5 to 8 rows, ms | Head, 9 to 16 rows, ms | Drafter, ms | Forward pass, ms | Whole step, ms |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | base-4 | 2.95 | 2.91 | 6.59 | 131.94 | 141.73 |
   | base-5 | 2.96 | 2.91 | 6.61 | 132.87 | 142.70 |
   | head-1, best four | 2.45 | 2.97 | 6.66 | 130.92 | 140.28 |
   | gap-1, best four | 2.49 | 3.01 | 6.43 | 133.81 | 143.00 |
   | **one-1, one candidate** | **1.90** | **1.81** | **6.39** | 131.67 | 140.26 |

   Of steps wider than 16 rows a boot has 3 to 5, too few to time (`one-1`: 3.3 and 3.9 ms, `base-4`: 3.0 and 3.5).
17. **One candidate a row** (`node.sh one`, `52820df0c5d`): unit tests 210 passed, 3 skipped, 36 subtests passed. On all 2,048 recorded steps the best
    token asked for alone is the first of the four, with the same bits (`one-of-four.json`). In `one-1` and `base-5` 64 more replies whose rows collapse onto the BOS,
    16 each greedy, with logprobs, drawn and with relaxed acceptance: the same bytes in 64 of 64, 46 of them with a flagged row (11, 11, 12, 12). In one reply of
    each kind the collapse is caught at a sampled token instead of at a draft; the text is the same.

## The directions are fitted offline, and change speed only

The package ships a file, `head_directions.bin`: 256 directions in the space of the head's inputs, along which the bound is split. It is **fitted
offline, once, on recorded inputs of the head**, not derived from the checkpoint and not learned while serving. What was recorded:

- the model's own answers to twelve short prompts written for this purpose (`capture_client.py`): four of prose (tides, a short story, the printing
  press, central banks), four of code (Python, Go, Rust, SQL) and four in other languages (Chinese, German, Japanese, Portuguese);
- one and four requests at a time, at temperature 0 and sampled, three of them with thinking on; 2,048 steps in all. No user's text is in it.

The directions **change speed only, never a token**. The bound holds for any set of orthonormal directions, and rounding them is
allowed for; every vocabulary row that could still win is read in full, whatever the directions are. Poor directions leave more rows to read. How much that
costs on text unlike the recorded one is the "held out" column: each kind of text timed with directions fitted on the other two.
The prompts of the engine boots are none of the twelve.

## One candidate a row

The sink check flags a row that collapsed onto the BOS. Before `experiments/2026-12-27-bos-expert-block` it swapped the token for a runner-up, so every step kept
the three next best tokens of each draw. Since then the token stays and its row is done again. Who reads the three:

| Reader | Reads them? |
| --- | --- |
| Decision kernels (`sink_policy`, and the one that also looks for corrupt rows) | no: they store the tokens and put the sunk token itself back |
| Steps that return logprobs or top logprobs | they read the *logprobs* of the three, from the full logits; such steps do not verify from the head and are unchanged |
| Steps drawn with a temperature, verified from the head | no; the head was asked for four all the same |
| Steps drawn from whole rows (top-p, grammars, minimum length) | no; they rank from logits they have anyway and are left as they are |
| Relaxed acceptance (the `-lite` model name) | needs its own four, and still gets them |
| First-token hold, redo, scheduler, counters | read the events, not the tokens; not touched |
| Two, three and four Sparks | the same code; they ask for four a rank today and one with the change |

Commit `316556961ab` on `exp/2026-12-28-one-candidate-per-row`, on top of `exp/2026-12-28-one-spark-gains` (`22cf6915478`), without the two-pass head; cherry-picked here,
where it was tested. With today's 8-bit table it saves 0.03 ms a step on one Spark; with the two halves it is what makes them pay.

Relaxed acceptance takes a draft that is not the best token only if its score is at most `relax_max_gap` (0.75) below the best, or 0.35 while the model
thinks, and its rank counts only tokens that score higher. So its greedy steps certify the best four only down to 0.75 below the best (`a2f46a34cb8`), which costs
about as much as the best one.

## Which kernel reads which step

Chosen in the code by what the step holds (`vocab_halves.in_one_pass`), from the held-out timings of runs 8 and 14:

| Step | Way |
| --- | --- |
| up to 32 rows, each row's best token (ordinary requests, greedy or drawn) | two passes |
| up to 32 rows, best four within a distance of the best (relaxed acceptance) | two passes |
| up to 8 rows, best four however far down (relaxed acceptance beside drawn requests) | two passes |
| 9 to 32 rows, best four however far down | both halves at once |
| more than 32 rows | both halves at once |

Two passes lose at more rows because a vocabulary row is read again when any row of the step needs it. The first pass costs the same at every width
(1.45 ms here); what it leaves grows with the rows: at 48 rows a step 30,000 to 64,000 of 129,280. One pass over both halves is 0.02 to 0.18 ms slower than
today's kernel at these widths, for it decodes two buffers instead of one. The 8-bit copy is not kept beside the halves for them: that would take 662 MB, about 38
expert slots. Steps of more than 16 rows were 5 of about 3,000 in a boot.

## What a step gains

At 5 to 8 rows the head takes 1.90 ms instead of 2.96, at 9 to 16 rows 1.81 instead of 2.91, and the drafter about 0.2 ms less because it reads the same
table: together 1.3 of about 142 ms a step, 0.9%. The two changes need each other: with four candidates the halves save 0.5 ms at 5 to 8 rows and
nothing above, and one candidate on today's table saves 0.03. In tok/s it does not show: `one-1` lies inside the range of the unchanged boots, whose
forward pass alone differs by more from boot to boot.

## Two states of the draft budget

Boots of one build fell into two groups: in the tenth answer three boots verified 219 drafts and six 195 or 196. That is not the head: both groups hold
unchanged boots, and among those alone 17 of 20 single requests differ in their drafts. The draft budget
fitted a row's price to step times and counted any interval up to 1.5 s as a step, the pause between two requests as well. The interval before that answer was
1,497 to 1,502 ms in the first group and 1,504 to 1,513 in the second, where it was looked up. Cause, repair and a fixed price are on `exp/2026-12-28-fix-draft-price`, their record on
`exp/2026-12-28-draft-price-boots`.

## Cluster shapes

| | One Spark | Two | Three and four |
| --- | --- | --- | --- |
| Head in two halves of 4 bits | acts | does not act: a rank does not know the best score of the others, which the second pass needs | does not act, the same reason |
| One candidate a row | acts | acts, about 0.01 ms | acts, about 0.01 ms |
| Measured on | recorded steps and boots | nothing | recorded steps on four, from an earlier test |
| To test | a second boot | the unit tests | 6 bits with one candidate a row, below |

**6 bits on three and four Sparks, on paper.** A test of 24 December (`experiments/2026-12-24-six-bit-head-screen`, 1,200 recorded steps on four Sparks, slowest rank) dropped a
6-bit table in place of the 8-bit one, because the best *four* candidates a row took longer with it. Nobody reads the four any more. Its times for the best *one*:

| Step | 8 bits, best four (today) | 8 bits, best one | 6 bits, best one | saved against best one |
| --- | ---: | ---: | ---: | ---: |
| 1 to 4 rows | 0.780 ms | 0.763 ms | 0.648 ms | 0.115 ms |
| 5 to 8 rows | 0.784 ms | 0.776 ms | 0.683 ms | 0.093 ms |
| 9 to 16 rows | 0.792 ms | 0.776 ms | 0.709 ms | 0.067 ms |
| 5 to 8 rows, drawn tokens | - | 0.787 ms | 0.646 ms | 0.141 ms |

A step with one request takes 25.9 ms there, so that is 0.3 to 0.4%, and 41 MB a rank are freed in the display carve-out. On three Sparks a rank reads a third more of the
table, so about 0.12 ms by arithmetic; nothing was measured there. What can spoil it: at 5 to 8 rows and 6 bits one step in ten leaves 2,461 vocabulary rows or more to read
exactly, one left 12,444, and 4 of 24 timed steps were slower. Steps of 17 to 127 rows have to be counted again for one candidate a row. Two boots with the next tests on four Sparks decide.
The branch of that test has the kernels; it needs one candidate a row (`316556961ab`) on top.

## Conclusion

Keep both: the head in two halves of 4 bits, and one candidate a row. No token and no score differs on any recorded step or in any boot, and a step is
about 1.3 ms shorter. Both are in `exp/2026-12-28-one-spark-safe-stack`; nothing is promoted.

Open:

- a second boot of the final state: `one-1` is a single one;
- steps wider than 16 rows in an engine, and 6 bits on three and four Sparks with one candidate a row;
- the middle pass (`exp/2026-12-28-head-middle-pass`), never compiled or run;
- steps drawn from whole rows (top-p, grammars, minimum length) still rank four candidates.
