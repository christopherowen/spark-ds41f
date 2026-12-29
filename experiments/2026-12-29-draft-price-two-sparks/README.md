# A draft price that knows about the drive, on two Sparks

**State: unfinished. The first order of the replay for eight requests is in; no code is changed, nothing has run on a node.**

- **Base:** `8168820efe9` (`exp/2026-12-29-draft-price-for-candidate-91`).
- **Question:** `adaptive_verification.py:1285` gives the fixed price of 0.20 only to one Spark (`offload.enabled and tp_size == 1`). Two Sparks also read experts from the drive, but keep the older price: 0.1 a row, 1.25 times that with one request, more with two to seven,
  cheaper from 17 and from 33 rows, 0.3 of it in whole waves, a cutoff of at most 0.25 with several requests. Is one Spark's form better there?
- **If yes:** the condition becomes "experts lie in slots" and not a number of Sparks, with the price from the recipe and no new switch. Eight requests with code belong into every check (the message of `5c38cdf9a92` lists one, two and four requests only).

## What two Sparks do today

Means of six boots of `experiments/2026-12-29-two-spark-window` (`exp/2026-12-29-two-spark-test-build`), read by `replay/boots.py`, rounded. 10,240 slots hold most of the experts, so a step misses few.

| Group | Step, ms | Rows | Tokens a request | Drafts right | Tokens a second |
|---|---:|---:|---:|---:|---:|
| One, prose | 54 | 3.3 | 2.39 | 0.61 | 44 |
| One, code | 63 | 4.8 | 3.80 | 0.74 | 60 |
| Four, prose | 97 | 8.9 | 1.91 | 0.74 | 79 |
| Four, code | 125 | 14.5 | 3.25 | 0.86 | 104 |
| Eight, half code | 187 | 23.1 | 2.49 | 0.79 | 106 |

A missing expert costs about 0.4 ms with one request and 0.2 ms with four to eight, where the GPU sets the pace; on one Spark it is 1.4 ms.

## The replay

`replay/tp2.py` runs one Spark's recorded answers in two Sparks' slots (10,000 for the model, the prompt's rule from 65 rows on). A step takes 22 ms + 0.052 an expert used + 0.4 (one request) or 0.2 (four and more) an expert missed, set by hand to the table above and not fitted.
Its rows with today's price are near the boots': 3.0 and 4.7 with one request (prose, code), 9.0 and 14.8 with four.

`replay/first-order.txt`: eight requests, tokens a second against today's price, **one order only, so without a spread**. The arms with a fixed cutoff ("cut") lose 0.4 to 4.2% with code.

| | Prose | Code |
|---|---:|---:|
| fixed 0.05 | +0.4% | +0.5% |
| fixed 0.08 | -0.4% | -0.4% |
| fixed 0.10 | -1.3% | -1.6% |
| fixed 0.15 | -3.4% | -5.3% |
| today, cutoff up to 0.5 or without a limit | +0.2% | +1.6% |
| today, 0.15 a row | -1.4% | +1.2% |
| today, 0.06 a row | +0.2% | +0.8% |

**So far:** one Spark's 0.20 does not look right for two: 0.15 already loses 3 to 5%, because a missing expert is cheap there. The one lead is the limit of the cutoff (`BATCH_CUTOFF_CAP` 0.25): without it, code gains 1.6% in this order and prose loses nothing.

## What is left

1. Read the other orders and groups (one, two, four requests and two copies). The run writes to `storage:/tmp/draft-price-replay/out-2`, log `run2.txt` with "ALL DONE" at its end, and is then copied to `storage:~/spark-ds41f-recordings/2026-12-29-draft-price-replay/out-2`.
   Print it with `./py look.py out-2 today`. If it stopped early: `bash run2.sh` in the same folder starts all of it again.
2. Decide. Proposed: a form that wins at least 1% in one group in all three orders and loses nowhere more than its spread is worth two boots with it and two without. Otherwise two Sparks keep their price and this is closed.
3. If the limit of the cutoff wins, replay it for three and four Sparks too: they run the same code (`_break_even_cutoff`).

## Cluster shapes

One Spark keeps 0.20. Three and four Sparks have all experts in memory; the limit of the cutoff acts there as well and has not been replayed.
