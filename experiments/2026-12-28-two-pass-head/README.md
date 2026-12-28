# One Spark: read the output head's screening copy in two halves of 4 bits

Status: open, nothing promoted.

- **Base commit:** `3110838d417` (candidate-91, r10), shape `tp1`, 4 KiB kernel, profile
  `experiments/2026-12-27-candidate-91/tp1-4k.json`.
- **One variable:** how the certified first pass over the output head reads its 8 bits a weight: at once (today) or the upper
  4 bits of every row first and the lower 4 bits only of the rows that can still win.

## Question

Picking a token reads an 8-bit copy of the head (129,280 rows of 5,120, 662 MB on one Spark) with a certified bound a row, then
reads in full (7,680 bytes a row) only the rows that can still win. With one request the head takes about 3.0 of 127 ms a step.
Can it take about 1 ms less without changing a token?

`experiments/2026-12-22-head-screen-4bit` measured the split for four Sparks and dropped it: a rank compares with its own best
row there, and 89 to 114% of the bytes were left. With the best score of the whole head known the same data gave 55% at 1 to 4
rows and 69% at 5 to 16. One Spark always knows that score. `experiments/2026-12-24-six-bit-head-screen` was dropped because
greedy steps asked for the best four rows (the sink check) on every rank. The one-Spark profile has `"sink": null`, so its greedy
steps ask for the best row only; the best four are counted here as well, for the cases that still ask for more than one.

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

   Written, not compiled or timed yet: 4 groups. The directions are fitted offline on the captured inputs (`count2.py OUT.pt --fit`) and shipped as 1.3 MB of
   8-bit values. They decide speed only: the bound holds for any orthonormal set.
