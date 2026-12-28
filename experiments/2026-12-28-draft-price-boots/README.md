# One Spark: a fixed price for a drafted row, booted against the fitted one

Status: prepared, not booted. Nothing promoted.

- **Base commit:** `acfd7e80c68` (`exp/2026-12-28-one-spark-safe-stack`: candidate-91 r14 with the day's gains), one Spark, 64 KiB pages.
- **Image:** `spark-ds41f:exp-candidate-91-r12`; r14 was not built. It equals r14 here: from r12 to r14 the patches, the Docker files, the requirements and the lock are the
  same, and only the `spark_ds41` package changed. Each arm puts its commit's whole package over the image's, and the reader in C is compiled from it at the start.
- **One variable:** the draft budget's price of a row. `without`: the stack, fitted to step times from 0.38. `with`: `a2da0e417b6`, the stack with
  `exp/2026-12-28-fix-draft-price` merged (`7b8794e3f0b` the repair of the fit, `5c38cdf9a92` the fixed price, `a63c35b9f47` the stop for the old value), at 0.2.
  Each arm has its own profile, which names its price; the rendered starts differ in nothing else.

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

## Rules, set before the boots

`check.py` applies them. Order: without, with, with, without.

1. Both `with` boots verify the same number of drafts in every single request. (In two boots of one older build with the fit, 19 to 21 of 30 differ.)
2. One request, prose and code: both `with` boots at least as fast as the faster `without`. Four requests: not slower than the slower `without`.
3. Copies: four keep at least 13 of 15 drafts and are faster in both boots; two and one are not slower. The aim of 34 tok/s for four was set on the first,
   wrong replay. Recorded boots reach 28.3 to 30.7, and more drafts add 5% at best, so 32 is the most to expect.
4. The first token is not later: one request, four, four copies.
5. All answers at temperature 0 are the same in all four boots.

If only the copies fail, the price stays for ordinary requests and copying steps get a rule of their own; if rule 2 fails, the fixed price is dropped and the repair stays.

## Commands

On the node, under the hold of its holder, about 70 minutes:

    H=$(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])')
    cd ~/projects/draft-price && experiments/2026-12-28-draft-price-boots/turn.sh ~/draft-price-out "$H"

`turn.sh` checks the hold, the page size, the image, free disk and memory, and that no container runs; `arm.sh` checks that the engine runs the arm's files at the arm's price.
A node without one Spark's Engram rows gets one start that writes them (196 GiB) and is not timed. Afterwards the engine is stopped and its scratch files are removed;
the 16 GiB file for saved conversations goes with them.

## Runs

None yet.
