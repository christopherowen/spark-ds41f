# One Spark: pair counts by row and request

- **Date:** 2026-12-28
- **Status:** open, waiting for a node
- **Base commit:** `46ee1b2cb28` (`exp/2026-12-28-one-spark-decode`: candidate-91 r12, better guesses, the earlier first read, the experts of
  rejected drafts kept, the fix of the 96-row kernels)
- **Change:** `514f47bb1f7`, three commits in `expert_slots` and one call in `model/model_state.py`. The reader's ABI goes from 13 to 14.

## Question

The slot pool counts which experts of a layer run together (`pair_eviction`), one step as one set. A step of a long copy, or of several
requests, then ties 60 to 90 experts together that have little to do with each other. Counted are now the rows: each with the 12 before it in
its own request, and the last 256 rows of a prompt. `experiments/2026-12-28-long-copies` (on `exp/2026-12-28-long-copies`) has the reasons,
the replays and a pair of boots on candidate-91 r10 with 4 KiB pages, where it ran together with two other changes: decode 3 to 7% faster in
seven of eight groups, the first token 9.5 and 2.8% slower in two. How much is it alone, on this base, and does work after a long copy still
run slower than before it?

## What counts as a gain

Written before the first boot. Boots on one node (64 KiB pages, 5,640 slots) in the order without, with, with, without, the same prompts in each:
the 44 requests of the `2026-12-28-one-spark-decode` runs, then a file copied by one request (three times) and by four at once, then eight of the
first prompts alone and in fours again. It stays if it is faster in both boots in some group and slower nowhere beyond the spread between equal
boots, with the same answers at temperature 0. The first token and decode are reported apart.

## Commands

    ./turn.sh OUT "HOLDER" 514f47bb1f7 "without-1 46ee1b2cb28" "with-1 514f47bb1f7" "with-2 514f47bb1f7" "without-2 46ee1b2cb28"
    ./compare.py OUT without-1 with-1 with-2 without-2
