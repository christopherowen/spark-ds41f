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

## Which kernel reads which step

Chosen in the code by what the step holds (`vocab_halves.in_one_pass`), from the held-out timings of run 8:

| Step | Way | Head in ms, held out (shipped directions) | Today |
| --- | --- | ---: | ---: |
| each row's best token, 2 to 32 rows | two passes | 1.89 (1.70) | 2.85 |
| best four, up to 8 rows | two passes | 2.48 at 5 to 8 rows (1.98) | 2.87 |
| best four, more than 8 rows | one pass | see below | 2.88 at 9 to 16 rows |

Two passes win for the best token at every width captured, 17 to 32 rows included (one greedy and nine sampled steps only). For the best
four of 9 to 16 rows they take 3.26 ms held out against 2.88 and lose on 41 of 59 greedy steps. The 8-bit copy is not kept beside the
halves for them: it would take 662 MB, about 38 expert slots. One pass reads both halves instead. The version timed in run 8 multiplied each half on its own
and took 3.12 ms, 0.24 more than today. The version here (`ade798ecaec`) adds both halves in the decoder and multiplies once, so it reads the bytes and
does the products of today's kernel; **it has not been compiled or timed**. The profile of one Spark has no sink check, so its ordinary
requests never ask for more than the best token; relaxed acceptance does.

## What a step gains

Mean over the 2,048 captured steps, best token, weighted as they came:

| | Today | Held-out directions | Shipped directions |
| --- | ---: | ---: | ---: |
| head, ms a step | 2.85 | 1.89 | 1.70 |
| gain, ms a step | | 0.96 (code 1.10, prose 0.92, other languages 0.90) | 1.15 |
| vocabulary rows read in full | 12 | 43 | 27 |

Text unlike the captured one gets the held-out column. Of a step of 114 to 127 ms that is about 0.8%. The drafter's scores take 0.21 ms less a call
(run 10), one call a step. Both are sums of kernel timings; no engine has run with either change yet.
Memory: the two halves take the 662 MB of the 8-bit copy, the bounds 6 MB more, the directions 3 MB; the drafter's own copy, 331 MB, is gone. With 64 KiB pages a
part of the vocabulary weights lies in the display's memory, so how much of it becomes room for expert slots has to be read from the engine's log there.

## Still to run

On one dgx node with 64 KiB pages (dgx4; at least 160 GB free, so not dgx1), this branch checked out in `~/two-pass-head/repo`, captures in
`~/two-pass-head/inputs`, the node's hold naming this work and no engine running:
`node.sh tests` (about 20 minutes: unit tests, both ways of reading on the captured steps, steps joined to 24, 48 and 100 rows, the drafter, a
sweep of settings), then `node.sh boots` (about 80 minutes: r10 without and with the change in turn, two boots each, 5,640 slots in all). The prompts of
the boots are not those of the capture. Numbers from there are not compared with those above.
