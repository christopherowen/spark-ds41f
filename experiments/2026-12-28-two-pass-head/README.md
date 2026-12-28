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

None yet.
