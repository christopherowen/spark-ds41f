# One Spark: a fixed price for a drafted row, and the experts of the step before held

Status: booted on dgx4 on 29 December, 03:12 to 04:27 UTC, without `held`. **The fixed price is faster and goes on to candidate-91** (`exp/2026-12-29-draft-price-on-proven-next`); the hold waits for its repair. Nothing promoted.

- **Base commit:** `acfd7e80c68` (`exp/2026-12-28-one-spark-safe-stack`: candidate-91 r14 with the day's gains), one Spark, 64 KiB pages.
- **Image:** `spark-ds41f:exp-candidate-91-r12`; r14 was not built. It equals r14 here: from r12 to r14 the patches, the Docker files, the requirements and the lock are the
  same, and only the `spark_ds41` package changed. Each arm puts its commit's whole package over the image's, and the reader in C is compiled from it at the start.
- **One variable an arm.** First the draft budget's price of a row. `without`: the stack, fitted to step times from 0.38. `with`: `a2da0e417b6`, the stack with
  `exp/2026-12-28-fix-draft-price` merged (`7b8794e3f0b` the repair of the fit, `5c38cdf9a92` the fixed price, `a63c35b9f47` the stop for the old value), at 0.2.
  Each arm has its own profile, which names its price; the rendered starts differ in nothing else.
- **Then the choice of the experts that leave the slots.** `held`: `4de50690145`, `with` and `exp/2026-12-28-hold-last-step` (`c0c41aece75`) merged, at the same price.
- **All arms carry `16c1ccecd16`**
  (`exp/2026-12-29-reads-after-moves`): after a prompt step of 1,024 rows or more, an expert that was just read could be overwritten by a late move of another one. The fault is in r14 and r15 too, and it could change answers and times by chance. Here: `03bfb28891e` (without), `b0af621d580` (with) and `488b7fe83fe` (held). The other commits named above are the same without it.

## Why

Boots of one build fell into two groups: one request's tenth answer verified 219 drafts in some boots and 195 or 196 in others. The cause is in the budget that
decides how many drafts a step verifies. On one Spark it fitted a row's price to the time between two plans. A step without drafts makes no plan, so the time from
an answer's last plan over the pause and the next prompt to the first plan of the next answer was taken for one decode step, if it was at most 1.5 s. It was 1.497 to
1.502 s in the boots of one group and 1.504 to 1.513 s in those of the other. That is one of three faults of the fit:

1. pauses and prompts counted as steps;
2. a step's length says what it costs *with* the experts it reads, about 0.4 of a step's fixed time a row. But the experts of a draft that is right are read one
   step early, not in vain; only a wrong draft's reads are extra;
3. steps of nearly one size say nothing of a row's price, yet moved it: between 0.04 and 0.44 on recorded copying steps.

The repair (first commit) marks what a step was when it is planned and lets steps move the price only as far as their sizes differ. The fixed price (second commit)
replaces the fit: 0.2 of a step's fixed time a row, 0.7 of that past the rows from which the engine runs a step as a prompt (`prefill_protect_rows`, 32 here),
and 0.45 a row in the step that an answer's first token waits for.

**The three numbers are fitted offline**, by replays of one Spark's recorded steps: 28 recorded answers in prose and code, and recorded copies. They change speed only,
never which token is chosen. They act only on one rank with experts in slots; two, three and four Sparks keep their rule.

## Replays (`replays.txt`), against the repaired fit

| Requests | r14 | with rejected drafts' experts kept, as in the stack |
| --- | ---: | ---: |
| one | +0.8% | +1.6% |
| two | +1.4% | +2.1% |
| four | +0.3% (prose -0.8, code +2.5) | +1.0% (prose -0.4, code +3.9) |
| eight | -0.7 ±0.4% | -0.4 ±0.4% |
| four copies | -3.3% | -3.3% |
| two copies and ordinary requests, two at once | +0.6% | +0.9% |
| copies and ordinary requests, four at once | -0.9 ±0.6% | -0.8 ±0.4% |

**A mistake, corrected.** The first replays took a step of more than 24 rows for a prompt. That is the default; the served recipe says 32. One, two and four ordinary
requests never exceed 24 rows, so nothing changed for them. For copies it did: they had shown +3.7%.

**What the replay can say about copies.** Its four copies had been built from one request's recording and ran at 42 tok/s, where boots reach 28 to 31. Taken apart by request
from a recorded group of four (the rows of two recordings of it agree to 99.4 to 100%), and with the measured cost of its steps (16.5 ms + 3.6 a row + 1.39 a missing
expert), the replay gives 31 to 32 tok/s for the recorded plans; measured was 28.7. With a fixed number of drafts it then finds 34.1 tok/s at 9 drafts each and
35.1 at 15, but 29.9 at 7: steps of 28 to 32 rows run as decode steps and miss 21 experts a token, wider ones 18. When two copies are left, all their drafts make
exactly 32 rows. So the sum may come out on either side, and `copy-two` was added to the client to see it. A limit of 24 rows is no way out: four copies +3.0%,
two copies -3.4%, eight requests -1.1%.

## What the replay left out, and the price again

The copies ran 12% faster in the replay than in boots. It was not a part of the step but the pool: the replay gave the model's layers all 5,640 slots. The drafter's
experts live in the same pool, about 260 of them, and the recorded boots had 5,472 in all, so 5,212 for the model. With those the replay gives 27.4 and 28.2 tok/s for
the two recorded groups; measured was 28.7 in both. The served 5,640 are 5,380 for the model.

A second error hid behind it: the time of a step. The replay charged 7.2 ms a row and 0.93 a missing expert. Recorded steps of ordinary text say 57 ms + 2 to 3
a row + 1.3 a missing expert. With one request the two errors cancel; elsewhere they do not. With both corrected, against boots of r10 on one node:

| | replay | boots |
| --- | ---: | ---: |
| one request: price the fit arrives at / rows a step | 0.39 / 2.86 | 0.39 / 2.94 |
| four requests of prose | 29.2 tok/s | 27.6 |
| four requests of code | 27.2 tok/s | 27.2 |

(The tables above mix prose with code in a batch of four or eight. Such requests share fewer experts, so they run at 21 to 24 tok/s.)

The price was chosen again with both corrections, from 0.10 to 0.30. 0.20 stays: the best for one request, and never more than 0.8% below the best for two, four and
eight. The change against the *shipped* fit, for the stack, is what the boots should show:

| Requests | Predicted, `with` against `without` |
| --- | ---: |
| one | +1.9% (prose +1.9, code +2.0) |
| four of prose / four of code | +1.9% / +0.1% |
| four copies / two copies | -1.1% / -3.1% |
| four different ones, prose and code together (not in the client) | +0.5% (prose -0.7, code +2.9) |
| eight different ones (not in the client) | -1.3 ±0.6%, against the repaired fit |

The copies were not repeated with the second correction, because their steps already had a time of their own.

The scripts of the replays are not kept here: their input is a recording of served requests, which is deleted when this is done.

## Why steps of 28 to 32 rows were slow, and copies with them

Such steps missed more experts a token than narrower and wider ones. It is not a kernel's boundary (the misses are counted, not timed), nor the order of the reads, nor
drafts that are wrong (all drafts of the replayed copies are right), nor the counts of experts used together (without them it is the same). It is the rule for which
experts leave the slots. In a decode step only the slots outside the newer half could be emptied. That is meant to keep what was used lately, but a step of 28 to 32 rows
uses 2,900 to 3,300 experts, more than half of the model's 5,380 slots. So the older half held experts that the step before had used and the next one needs. From 33 rows
on a step counts as a prompt's, and that rule holds the last 40 ticks' experts, so wider steps were better again. Four copies, a fixed number of drafts:

| rows a step | experts a step | evicted ones the step before had used | missing a token | with the step before's held |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 2,151 | 0% | 21.1 | 21.1 |
| 24 | 2,770 | 45% | 21.5 | 20.0 |
| 28 | 3,034 | 71% | 22.5 | 19.8 |
| 32 | 3,281 | 75% | 22.6 | 19.8 |
| 40, by the decode rule | 3,706 | 80% | 22.6 | 19.6 |
| 64, by the decode rule | 4,740 | 87% | 22.4 | 19.4 |

**The fix** evicts last what has been used since the running layer ran before, in decode steps and in prompts. That is one step's experts, however many. The layer's own
last run is the measure and not 40 ticks: the drafter's layers tick as well, and by 40 ticks the held ones lacked just the layers that run next. The window of half the slots
stays: without it one and two requests lose 0.4 and 0.7%.

**Copies need no price of their own.** With the experts held, a copied token misses 19.4 to 20.0 experts in steps of 24 to 64 rows. A row that is right brings its reads
forward and adds none, so more rows cost only their computing, 3 to 4 ms each, 0.06 of a step's fixed time. A price in two parts, one for every row and one for a wrong
one, says that in one formula and would tell copies from guesses by itself. It was tried in 12 settings with the hold. None beats the plain 0.2 by more than its
noise for four copies, four mixed requests, or one, four or eight ordinary ones. Two copies gain 1.3% with one setting, two ordinary requests 0.5% with a second and eight mixed
ones 0.8 ±1.3% with a third; each costs other groups as much or more. So the plain price stays. The copies lost with it because of the eviction, not because of the price:

| Requests, against the repaired fit | 0.2 as in `with` | 0.2 as in `held` |
| --- | ---: | ---: |
| four copies | +2.5% | +4.1% |
| two copies | -3.3% | +8.6% |
| copies and ordinary requests, four at once | -1.7% | +2.8% |
| copies and ordinary requests, eight at once (not in the client) | +5.1% | +15.6% |
| eight ordinary requests | -0.2% | +2.4% |

**Corrected twice before the boots.** The first version gave four copies +6.1% for `held` against `with`. Those replays let every step choose by the decode rule, but the
engine takes a step of more than 32 rows for a prompt's, and four copies make many of those. The second correction is about the same steps: the engine counts the experts
of a prompt step's last 64 rows as used at least once, which the replay left out. Both are in the tables now. The table of row counts above is from before the second
one; it reaches 32 rows by the decode rule, where nothing changes, and its lines for 40 and 64 rows are for steps the engine does not run that way.

These replays, unlike those above, count pairs of experts by row, as the stack does. `held` against `with`, which is what the boots should show:

| Requests | Predicted, `held` against `with` |
| --- | ---: |
| one, two, four ordinary ones | 0.0% (the same experts leave) |
| eight ordinary ones | +2.6 ±0.2% |
| copies and ordinary requests, four at once | +4.6 ±0.3% |
| four copies / two copies | +1.6 ±0.5% / +12.4 ±1.1% |

**What the boots do not show.** After a long prompt beside running answers `held` also holds the prompt's last chunk. In replays of prompts of 30,000 and 120,000 tokens the
next 24 decode steps then miss 3% more experts. Prompts alone are the same. The next branch, `exp/2026-12-29-one-eviction-rule`, ends the hold at a prompt's step.

## Results

Boots `without-1 with-1 with-2 without-2`, one after the other on dgx4 (`results/`). One more start, of `with-1`, was ended by the start's memory guard before it served; it is kept as `with-1-start-ended`, and the cause is in the record `2026-12-29-eviction-boots`.
`held` did not run: one unit test of its package failed (same record).

The whole set takes 884 s instead of 907, **2.5% less**, and all 64 answers are the same in all four boots. The two boots with the fixed price checked the same number of drafts in each of 22 single requests; those without it differ in 17.
The table of all groups is in `experiments/2026-12-29-draft-price-for-candidate-91`.

| Rule | |
| --- | --- |
| 1, same number of drafts | pass |
| 2, one and four requests | pass: +1.4 and +1.1% with one, +3.1 and +1.4% with four |
| 3, copies | **fails.** Four are 9.6% faster but check 12.7 drafts a step, not 13. Two are 1.1% slower: 34.78 in both boots against 35.29 and 35.01 tok/s. One passes, +0.5% |
| 4, first token | one and four pass; **four copies fail**, 0.8% later |
| 5, answers | pass |

By rule 3 the price was to go in together with the hold. It goes in alone, decided after the boots: eleven of twelve groups gain, and the hold has a fault that needs its own boots.

**Against the prediction.** Rows and tokens a step came as replayed (2.70 and 2.13 in prose, 4.45 and 3.76 in code), the gain is smaller: +1.4 and +1.1% against +1.9 and +2.0%. Four copies gained 9.6% where the replay had -1.1%, two lost 1.1% where it had
-3.1%.

**A correction to the section below.** "An added draft costs about 12 ms" was the replay's number for prose. In the boots an added draft misses 12 more experts in the step that checks it in prose and 15 in code, 14 and 17 ms. What makes it pay is the
whole answer: there it reads only 5 more experts, 6 ms, and saves 0.28 of a step, 15 ms (`results/steps.txt`). The last draft was right in 0.46 (prose) and 0.60 (code) of the steps, less than the 0.53 and 0.68 below, so 0.15 gets no boot.

## Does one more draft pay? (written at 03:08 UTC on 29 December, before the first boot)

**The rule:** checking one more draft pays as long as its expected tokens, divided by the time it adds, beat the average rate.

**Where 0.38 comes from** (`76e761076a0`, 26 December): from step time against rows, with the reads of every row counted in full. That was about 16 missing experts a row, 7.6 + 16 x 1.12 = 25 ms, on a fixed part of about 60 ms.
But a draft that is right only brings its reads forward: the next step would have needed the same experts. An extra row therefore costs less than an average one.

**In one sentence: 0.38 charged every added draft what an average row costs, 20 ms, and an added draft costs about 12, because its experts are mostly the ones that the next step needs anyway.** With today's step time, from the 20 single requests
of `without-1` (warm-up, prose and code of 256 tokens; mean step of each request, weighted by its steps): 52.9 ms (± 1.0) + 1.18 ms (± 0.02) for each missing expert, R² 0.997. A term for the rows themselves comes out at 0.8 ± 1.8 ms, so a row costs
nothing measurable beyond its reads. An average row misses 17 experts: 17 x 1.18 = 20 ms, 0.38 of the fixed part. An added draft misses about 10 more in the replay: 12 ms, 0.22 of it.

**One request in the replay** (`replay/last.py`; 26 recorded answers, 5,380 slots for the model, step time 47.4 ms + 7.6 a row + 1.12 a missing expert + 0.47 a layer without one). "Last right" is the share of steps in which the last
draft checked was right.

| | rows a step | tokens a step | missing experts a step | last right | tok/s | tok/s with 0.6 of the reads |
|---|---:|---:|---:|---:|---:|---:|
| prose, 0.38 | 2.30 | 1.963 | 36.9 | 0.66 | 16.97 | 19.80 |
| prose, 0.24 | 2.55 | 2.059 | 39.4 | 0.58 | 17.17 | 20.13 |
| **prose, 0.20** | **2.72** | **2.127** | **41.1** | **0.53** | **17.30** | **20.35** |
| prose, 0.17 | 2.81 | 2.149 | 41.8 | 0.50 | 17.30 | 20.37 |
| prose, 0.14 | 2.94 | 2.186 | 42.9 | 0.47 | 17.31 | 20.42 |
| prose, 0.10 | 3.16 | 2.235 | 44.5 | 0.39 | 17.26 | 20.40 |
| prose, 0.06 | 3.45 | 2.279 | 46.4 | 0.30 | 17.05 | 20.20 |
| code, 0.38 | 3.89 | 3.463 | 70.1 | 0.77 | 21.55 | 26.78 |
| code, 0.24 | 4.18 | 3.624 | 74.5 | 0.71 | 21.65 | 27.04 |
| **code, 0.20** | **4.34** | **3.705** | **76.8** | **0.68** | **21.68** | **27.14** |
| code, 0.17 | 4.43 | 3.740 | 78.0 | 0.65 | 21.64 | 27.12 |
| code, 0.14 | 4.57 | 3.785 | 79.7 | 0.62 | 21.56 | 27.06 |
| code, 0.10 | 4.78 | 3.848 | 82.5 | 0.56 | 21.36 | 26.88 |
| code, 0.06 | 5.08 | 3.962 | 86.2 | 0.51 | 21.28 | 26.86 |

The old rule, which starts at 0.38 and fits while it runs, gives 2.31 rows in prose and 3.66 in code, 16.96 and 21.30 tok/s.

- **From 0.38 to 0.20 pays.** In prose 0.42 rows more a step bring 0.164 tokens and miss 4.2 experts, 10 an extra row instead of 16. That is about 21 tokens for each second added, against 17 on average.
- **From 0.20 to 0.10 does not:** 0.44 rows more bring 0.108 tokens, about 15 tokens for each second added.
- **Fewer missing experts, as in today's stack, make more drafts worth it, but hardly move the best price.** With 0.6 of the reads prose is best at 0.14, by 0.3% over 0.20, and code at 0.20. Between 0.14 and 0.24 everything
  lies within 1.5% in prose and 0.4% in code. So no third setting is named from the replay. With today's step time (52.9 + 1.18 a missing expert) the replay gives, against the old price, +2.7% in prose and
  +2.4% in code for 0.20, +3.4% and +2.5% for 0.15, +3.5% and +1.7% for 0.12: 0.15 is at most 0.7% better than 0.20. It gets a boot only if the last draft checked is right clearly more often than the table says.
- **Expected in the boots with one request**, `with` against `without`: rows from 2.3 to 2.7 in prose and from 3.7 to 4.3 in code, last right from 0.66 to 0.53 and from 0.78 to 0.68, +2% to +3%.

**What the boots add:** each step's drafts and how many were right (`journal.json`, two answers a boot, not timed). If the last draft is right more often than this table says, a lower price is worth a boot; if less often, a higher one.

## Rules, set before the boots

`check.py` applies them. Order: without, held, with, with, held, without, the same read backwards, so that a steady drift of the node counts alike for all.

1. Both `with` boots verify the same number of drafts in every single request. (In two boots of one older build with the fit, 19 to 21 of 30 differ.)
2. One request, prose and code: both `with` boots at least as fast as the faster `without`. Four requests: not slower than the slower `without`.
3. Copies: four keep at least 13 of 15 drafts and are faster in both boots; two and one are not slower. The aim of 34 tok/s for four was set on the first,
   wrong replay. Recorded boots reach 28.3 to 30.7, and more drafts add 5% at best, so 32 is the most to expect.
4. The first token is not later: one request, four, four copies.
5. All answers at temperature 0 are the same in all boots.
6. `held` is faster than `with`, both boots against both, for two copies, four copies, the mixture and eight requests. (Four copies may miss this by chance:
   the rule was set when their prediction was +6.1%.)
7. `held` is not slower than the slower `with` for one and four ordinary requests and one copy.
8. `held` does not send the first token later.

If `with` fails rule 3 and `held` passes 6 to 8, both go in together, the hold first. If rule 2 fails, the fixed price is dropped and the repair stays; the hold does not
depend on it.

**The price with the later eviction rules.** The rules of 29 December change what a row costs, so the price was tried again with all of them in place (replays, end of `replays.txt`). 0.2 of a
step's fixed time stays right: 0.15 is level, 0.1 and 0.3 lose 0.2 to 1.1% in most groups, 0.25 loses 0.5 and 0.8% with one and two answers. The discount to 0.7 above 32 rows also stays: without
it eight requests that partly copy gain 0.7%, but eight copies lose 5%.

**Parked: why single groups gained with a price in two parts, and what is left of it** (replays on 29 December, four seeds a group, all rules of 29 December in place). The question was whether the price in
two parts, or no discount above 32 rows, should be chosen by the share of copied rows in a step. It should not:

- Two copies +1.7% and eight mixed requests +2.5% came from the replay's clock, not from the price. Its step time has two fits, one up to 24 rows and one from there on, with a jump between them; the better
  settings just stopped at 20 to 24 rows. Without the jump two copies lose 0.6% and eight mixed requests gain 0.4 ±0.3%. No step of 25 to 40 rows has been timed yet.
- Eight copies lose 5% without the discount because a copied draft counts as 98.5% sure, 80% for the fifteenth, although every one was right in these texts. The discount makes up for that. With 99.8% it is
  not needed:

| Against today, copies 99.8% sure, no discount | two, four, eight copies | one copy beside others: two, four, eight at once | eight ordinary requests |
| --- | ---: | ---: | ---: |
| price 0.2 | 0.0, -0.4, +0.2% | +0.3, +0.6, +3.5 ±0.3% | -0.2 ±0.2% |
| price from the experts missed per row lately | 0.0, -0.4, +0.2% | +0.2, +0.8, +4.0 ±0.3% | -0.6 ±0.8% |

So the open lever is the engine's estimate of a copy (`PRIOR_HITS`, `PRIOR_TRIALS` and `DECAY` in `sampling/tilelang_copy.py`), not the price. Missing: the engine starts at 95% and reaches 99.4% after many
full copies, which the replay does not model, so its gain is smaller than this; copies that end or go wrong; and the time of steps with 25 to 40 rows.

The scripts are in `replay/` (`budget/share.py` and `budget/d19c.py` for this question, `budget/tab2.py` for the table), as they ran below `/tmp/draft-price-replay`. They need three things that are not in
the repository: the experts, drafts and token ids recorded from 28 answers of one-Spark boots (`all.npz`), the same for copies (`budget/copies.npy`, `budget/real4.npy`), and r10's
`spec_decode/adaptive_verification.py` as `r10_adaptive.py`. The recordings hold answers, so they are not kept here.

## Cluster shapes

| | One Spark | Two | Three and four |
| --- | --- | --- | --- |
| Price of a drafted row | acts: 0.2 in place of the fit | untouched, a fixed price of their own | untouched |
| Hold of the step before | acts | runs, but changes nothing: in replays each of seven groups, one to eight requests with and without copies, misses as many experts as before | no expert slots, nothing to evict |
| Measured on | replays; these boots | replays with 9,980 slots a node for the model: `experiments/2026-12-29-window-by-step-width` on `exp/2026-12-29-window-by-step-width` | - |
| To test | these boots | the unit tests; boots only to show that nothing changes | nothing |

## Commands

The scripts are in `experiments/2026-12-29-eviction-boots` on `exp/2026-12-29-eviction-boots`: `start-eight.sh` starts `eight.sh` on dgx4, a little over two hours. It boots
`without-1 held-1 with-1 with-2 held-2 without-2`, and a third `held` if the rule in `third.py` asks for it. A fourth arm with all eviction rules of 29 December was planned there and is parked.
`start-dgx4.sh` and `turn.sh` in this folder are older and boot the arms without the fix of late moves.

## Runs

None yet.
