# One Spark: pair counts by row and request

Base: `cb9958078c6` (`exp/2026-12-28-draft-price`: candidate-91 r12 with the combined one-Spark changes and the price of a
draft by rows and reads). Change: `aa5c4b3b326`, only `expert_slots` and the one call in `model/model_state.py`.

## Question

The slot pool counts which experts of a layer run together (`pair_eviction`), one step as one set. A step of a long copy, or
of several requests, then ties 60 to 90 experts together that have little to do with each other. Counted are now the rows:
each with the 12 before it in its own request, and the last 256 rows of a prompt. `experiments/2026-12-28-long-copies` (on
`exp/2026-12-28-long-copies`) has the reasons, the replays and a pair of boots on candidate-91 r10 with 4 KiB pages, where it
ran together with two other changes that this base already has in its own way. How much is left on top of them?

## What counts as a gain

Written before the first boot. Two boots without and two with, in the order without, with, with, without. It stays if it is
faster in both boots in some group and slower nowhere beyond the spread between equal boots, with the same answers at
temperature 0. Time to the first token and decode speed are reported apart.

## Runs

None yet: it waits for a node with 64 KiB pages. About 45 minutes for the four boots, 5 for the tests.

The tests beside the change passed on a node with 4 KiB pages and the image of r7 (`runs/tests-on-r7.txt`: 234 passed, 1
skipped); they are to be repeated with r12's image.

    ./tests.sh OUT/tests
    ./boots.sh OUT four,copy1,four,one 1-without:cb9958078c6:15 2-with:aa5c4b3b326:15 3-with:aa5c4b3b326:15 4-without:cb9958078c6:15
    ./compare.py OUT 1-without 2-with 3-with 4-without
