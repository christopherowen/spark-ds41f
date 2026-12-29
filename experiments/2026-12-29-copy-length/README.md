# One Spark: how long may a copy be, and what does it cost afterwards?

- **Date:** 2026-12-29
- **Status:** scripts and replays (simulations) written, brought onto round seven. **No engine has run.** Boots planned for 29 December, before 15:00 UTC
- **Engine:** round seven, `8f5b3272c15` (`exp/2026-12-29-round-seven`), for all arms. It has the pair counts by row, the fixed price of a drafted row and the reading ahead of copied text, but not the experts of the
  step before held. This branch adds only this folder; `exp/2026-12-29-copy-length` is the same work on the earlier test build
- **One variable:** `copy_drafts_max_drafts`, 15 as served, 20, 24 and 30

## Question

On 27 December copying was 4 to 6% faster with up to 30 drafts than with 15, but the four code requests after it were 7 to 11% slower, and 30 was dropped
(`../2026-12-27-one-spark-limits`). The cause was only suspected. Since then three things have changed that may have been it:

1. pair counts are taken by row, not by step (`exp/2026-12-28-pair-counts-by-row`);
2. the price of a drafted row is fixed, where long copies used to move a fit that ordinary steps then used (`exp/2026-12-28-fix-draft-price`);
3. the experts of the step before leave last, where a step of 31 rows used to evict what it needed itself (`exp/2026-12-28-hold-last-step`).

Is the loss gone, which of them was it, and does the limit have to be a number at all?

## What the replays say

Simulated, two recorded boots, `runs/replay.txt`. Missing experts:

| | a copied token, by rows a step: 16 / 21 / 25 / 31 | a step of four code requests directly after three copies: nothing copied / 16 / 21 / 25 / 31 rows |
|---|---|---|
| as on 27 December | 15.9 / 15.6 / 15.5 / 16.2 | 131 / 160 / 167 / 174 / 180 |
| counts by row | 15.4 / 15.0 / 14.7 / 16.1 | 123 / 135 / 134 / 134 / 133 |
| and the step before held | 15.4 / 15.0 / 14.6 / 14.1 | 123 / 135 / 134 / 134 / 133 |

(first recording. In the second the four code requests miss 183 / 225 / 234 / 239 / 246 as on 27 December and 163 / 180 / 179 / 178 / 178 with the counts by row.)

- **The old counts explain the loss:** 31 rows a step leave four code requests 13% more misses than 16 rows do. They counted every pair of a step's experts as related.
- **Counted by row, the length of a copy no longer matters afterwards.** Copying as such still does: 9% more misses than with nothing copied, because the slots hold the copy's text.
- **Held, a longer step also reads less for each token,** 8% from 16 to 31 rows. Without that 31 rows were worse than 25.

## Does it have to be a number?

A copied row is worth its chance to be right and costs its time. The draft budget already decides so for every row: a copy's drafts carry the acceptance the request has shown so
far, and rows whose chance does not pay are not run. After a few full copies that chance is 0.994 a draft. At the fixed price about 25 of 30 rows then pay, and after a break only a
few. So the limit is a second rule on top. What is left for it is the engine: up to 32 rows a step runs as an answer's step, beyond that as a prompt's. One copy with 30 drafts has 31.

**What to expect on round seven, written before the first boot.** Without the step before held, the second line of the table applies: 31 rows a step miss 5% more for each token than 16, 25 rows 5% fewer. With the time of a step as fitted on
28 December (47.4 ms, 7.6 ms a row, 1.12 ms a missing expert) a copied token takes 27.8 ms at 16 rows, 26.7 at 21, 26.0 at 25 and 27.2 at 31. So:

- **24 drafts:** copying 3 to 7% faster than with 15, the best of the four. **30:** 0 to 4% faster. The reading ahead of copied text hides part of the misses and may bring both nearer together.
- **Code requests after copying:** level within 2% at every length. On 27 December they were 7 to 11% slower with 30.
- `edit` with 24 and 30: level within 2%. Added on 29 December, still before the first boot: in a replay with a modelled drafter (`exp/2026-12-29-back-to-the-copy`) 24 drafts are 0.4 to 0.6% slower on a file with renamed parameters and 1.8 to
  2.3% slower on a text with one word replaced. So `edit-docs` is a group too, expected 1 to 3% slower.

**Decision, written before the first boot:**

- For 30 and for 24 alike; where both pass, the faster one stays. 30 is faster while copying in both boots, and no other group is slower in both boots than in both with 15: the setting goes. The limit then follows from
  `prefill_protect_rows` (32), the budget decides below it, and no recipe has a number for it.
- 30 is faster while copying but a group after it is slower: `why.txt` says whether that group misses more experts, which ones and who evicted them, whether it drafts otherwise, or
  whether its steps are slower at the same work. That cause is repaired first. 20 and 24 then show whether the loss grows with the length.
- 30 is not faster while copying: the same table for the copying groups, and the budget's price of a copied row is looked at before the limit.
- `edit` and `edit-docs`, copies that break off often, have to be no slower with 30 or 24 than with 15. If it is, the acceptance estimate is too slow to follow a break.
- All answers at temperature 0 are the same in all boots, or the round stops.

`plain` leaves the copying out. It shows what copying costs later work at any length, which no boot has shown so far. It is worth its boot if a group after copying is slower;
`exp/2026-12-29-counts-of-copies` (copied rows counted apart; simulated: four code requests after copying miss 7% fewer) is the repair to try then.

## What is logged

`step_log.py`, the same in all arms: at every step the time, the rows, which experts the step uses and which were in memory when their layer asked (all 40 x 384), and for every plan the
offered and admitted drafts and the cutoff. It takes well under 1 ms of a step of about 120 ms (estimated, not measured). `why.py` splits each group's misses into experts evicted while copying, by the
group itself, elsewhere, or never held, counts the slots that still hold a copy's experts, and fits a step's time to its rows and misses, so that a slower group is either more
work or something else. It was tried on a converted recording of 28 December.

## Time

| | boots | time |
|---|---|---|
| first round | `copy15-1 copy24-1 copy30-1 copy30-2 copy24-2 copy15-2` | 1 h 30 min |
| second round, only if it is needed | `copy20-1 plain-1 plain-2 copy20-2` | 45 min |

About 13.5 minutes a boot, 8 for `plain`, and one start of 2 minutes for each number of drafts, whose kernels have to be compiled once. The first round answers the main question.

## How to run

`node.sh HOLDER ENGINE [BOOT...]`; its head says how to start it. `base.json` takes slots and prices from candidate-91's own profile. `add_step_log.py` stops if the engine's code is not what it was written for.

## Cluster shapes

- **Acts on:** one Spark; the length of a copy is set for each shape (15 on one, 23 on two, 30 on three and four Sparks).
- **Measured on:** nothing yet.
- **To test on the others:** two Sparks run steps of up to 64 rows as an answer's, have their pair counts on a branch of their own (`exp/2026-12-29-pair-counts-on-round-six`), and price rows otherwise. Why their limit is 23 was not looked up, and nothing
  here says what it should be.
