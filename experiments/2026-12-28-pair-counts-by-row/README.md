# One Spark: pair counts by row and request

- **Date:** 2026-12-28
- **Status:** open, waiting for a node
- **Base commit:** `46ee1b2cb28` (`exp/2026-12-28-one-spark-decode`: candidate-91 r12, better guesses, the earlier first read, the experts of
  rejected drafts kept, the fix of the 96-row kernels)
- **Change:** `f929ebe81e6`, in `expert_slots` and one place in `model/model_state.py`. The reader's ABI goes from 13 to 14.
  1. `514f47bb1f7` and the two commits before it: the pairs are counted by row and request.
  2. `f929ebe81e6`: some weight stays on the experts that most prompts use.

## Question

The slot pool counts which experts of a layer run together (`pair_eviction`), one step as one set. A step of a long copy, or of several
requests, then ties 60 to 90 experts together that have little to do with each other. Counted are now the rows: each with the 12 before it in
its own request, and the last 256 rows of a prompt. `experiments/2026-12-28-long-copies` (on `exp/2026-12-28-long-copies`) has the reasons,
the replays and a pair of boots on candidate-91 r10 with 4 KiB pages, where it ran together with two other changes: decode 3 to 7% faster in
seven of eight groups, the first token 9.5 and 2.8% slower in two. How much is it alone, on this base, and does work after a long copy still
run slower than before it?

## The first token

Replays of the two recorded boots of `2026-12-28-long-copies` (simulations: a copy of the pool's choice of slots fed with recorded routes, 5,212
slots). Missing experts of a request's first step / of a later step; "after" is after the copying. The tables are in `runs/replays.txt`.

| | warm-up | one request | one request, after | four | all missing experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| first recording, today's counts | 862 / 61.6 | 1,091 / 49.6 | 1,256 / 43.7 | 2,906 / 133.9 | 530,547 |
| counts by row | 941 / 59.1 | 1,256 / 45.0 | 1,254 / 41.2 | 2,850 / 116.4 | 491,976 |
| and some weight stays (**chosen**) | 759 / 60.4 | 1,059 / 46.8 | 1,188 / 41.7 | 2,828 / 116.4 | 491,261 |
| second recording, today's counts | 855 / 60.1 | 1,096 / 49.0 | 1,260 / 44.4 | 2,938 / 117.3 | 537,472 |
| counts by row | 933 / 57.5 | 1,262 / 44.4 | 1,244 / 42.2 | 2,886 / 102.9 | 492,515 |
| and some weight stays (**chosen**) | 764 / 58.7 | 1,064 / 46.1 | 1,179 / 42.6 | 2,864 / 102.9 | 491,720 |

- **Why it was slower:** with the counts by row an answer pushes out what other texts use, and with it what nearly every prompt uses.
- **Chosen:** an expert that at least 75% of the recent prompt steps used has a weight of at least 1/32, from the second prompt on, and the
  weights of ended texts are dropped when a step has only new requests. The pool knows these shares already, for the reads of an idle engine.
  The warm-up's prompts no longer count in them.
- **It is a trade:** in one request's answers a step misses 0.4 to 1.8 experts more than without it, and the first step 66 to 198 fewer.
  A larger weight (1/16 to 1) or a smaller share (25 to 60%) moves it further towards the first token; the sum is flat from 1/64 to 1/16.
- **Tried, worse in both:** halving the counts when a new prompt starts (504,731 in the first recording) or dividing them by eight (514,302).
  A prompt's own rows count from its first chunk on already.

## What counts as a gain

Written before the first boot. Boots on one node (64 KiB pages, 5,640 slots) in the order without, with, with, without, the same prompts in each:
the 44 requests of the `2026-12-28-one-spark-decode` runs, then a file copied by one request (twice) and by four at once, then the first eight
prompts in fours again. It stays if it is faster in both boots in some group and slower nowhere beyond the spread between equal
boots, with the same answers at temperature 0. The first token and decode are reported apart.

## Commands

    ./turn.sh OUT "HOLDER" f929ebe81e6 "without-1 46ee1b2cb28" "with-1 f929ebe81e6" "with-2 f929ebe81e6" "without-2 46ee1b2cb28"
    ./compare.py OUT without-1 with-1 with-2 without-2
