# One Spark: the price of a copied row, and the weight of what most prompts use

- **Date:** 2026-12-28
- **Status:** open. Unit tests and boots are still to come; everything below is from logs of earlier boots, replays and simulations.
- **Base commit:** `f929ebe81e6` (`exp/2026-12-28-pair-counts-on-decode`, measured in `experiments/2026-12-28-pair-counts-by-row`)
- **Changes**, each a commit of its own:
  1. `1bfe5ebf7b7` and `5bf38fdb312`, in `spec_decode/adaptive_verification.py`: steps with long copies have a fit of the row price of their
     own, start from a price of their own (0.09), and a step of many rows may take longer than 1.5 s before it is taken for a pause.
  2. `dc98f094a37`, `PROMPT_HELD_WEIGHT` in `expert_slots/cache.py`: 1/16 instead of 1/32.

  They act on different things, the drafts of copying steps and the first token of an answer, so one pair of boots can show both.

## Four copying requests stay at 9 of 15 drafts

In the boots of `2026-12-28-pair-counts-by-row` four requests copied a file. Every copied draft was right in both arms, but the arms sent
different numbers of them, and the same arm would have done so in another boot. From the engine's log, in lines of ten seconds:

| boot | drafts a request and step | a step | tok/s |
| --- | ---: | ---: | ---: |
| `without-1`, first 50 s | 8.3 to 8.9 | 1.25 s | 30 to 32 |
| `without-1`, after that | 13.5 | 1.7 s | 34 to 35 |
| `with-1`, from the third line on | 9.25 | 1.4 s | 28.7 |

The budget of a step weighs the drafts' chances against the price of a row, which is fitted to the times of the steps before
(`OnlineStepCostModel`). Two faults meet there, both older than the pair counts:

1. **A step above 1.5 s is taken for a pause and left out.** Four copies of 13 drafts and more are above it, so the fit stands still once it gets
   there, at whatever price it has. `without-1` stood still at a good one.
2. **Steps of one size say nothing about the price of a row.** A copy offers the same number of drafts step after step. The fit then goes back
   to its prior, 0.38, the price in other steps. Copied rows share their experts and cost about 0.08. At 0.38 the budget gives the same number
   of drafts again, so the fit never sees another size. `with-1` was caught there.

`fits.py` closes that loop with step costs like the measured ones (a simulation, `runs/fits.txt`):

| fit | drafts a request it settles at |
| --- | --- |
| today's (`46ee1b2cb28`) | 11, or 15 by chance |
| copying steps apart (`4933f5d14d6`) | 11: the prior is still 0.38 |
| copying steps apart, from 0.09 (`5bf38fdb312`, **here**) | 15 |
| `exp/2026-12-28-draft-price` (`8d3fd236415`) | 12 after other work, 15 on a fresh engine |
| the same with the longer limit only | 12 to 13 after other work |

So the fit of `exp/2026-12-28-draft-price` needs this too: its rows and reads of copying and other steps do not lie on one plane, against what
`2026-12-28-long-copies` expected.

Known limit: the price is one number a step. If one request copies and others do not, all their drafts get the price of a copying step.

## The first token of a code request

With the pair counts by row, code requests that alternate with prose waited 8% longer for their first token in `with-1` (their first step read
1,102 experts, before 1,019). The weight that `f929ebe81e6` leaves on the experts of most prompts is too small for the text that did not run
last. Replays of two recorded boots, now with the profile's 5,640 slots and split by kind of text (simulations, `runs/replays-weight.txt`; first
recording; missing experts of the first step / of a later step):

| | prose | code | prose, after copying | code, after copying | four at once | all missing experts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old counts | 1,009 / 35.4 | 934 / 58.9 | 1,188 / 30.4 | 1,150 / 52.6 | 2,772 / 108.5 | 465,487 |
| by row, no weight | 1,162 / 31.2 | 1,184 / 54.4 | 1,154 / 28.7 | 1,188 / 49.7 | 2,699 / 102.9 | 433,761 |
| by row, 1/32 | 897 / 33.0 | 925 / 56.8 | 1,103 / 29.4 | 1,035 / 50.5 | 2,681 / 102.9 | 432,474 |
| by row, 1/16 (**here**) | 817 / 33.5 | 836 / 57.7 | 1,048 / 30.0 | 944 / 51.4 | 2,679 / 103.1 | 432,729 |
| by row, 1/8 | 794 / 33.6 | 806 / 58.1 | 967 / 30.6 | 850 / 52.7 | 2,674 / 104.1 | 433,908 |

At 1/16 every column is better than with the old counts in both numbers. At 1/8 the later steps after copying are not. The second recording
says the same. The replay is too kind to 1/32 for code (-1%, the boot +8%), so 1/16 may only bring its first token back to where it was.

## What counts as a gain

Against `with-1` and `with-2` of `2026-12-28-pair-counts-by-row`, on the same node with the same requests, two boots: four copying requests at 13
or more drafts a step and faster, the first token of code requests not slower than `without-1` and `without-2`, no group slower beyond the
spread between equal boots, the same answers at temperature 0.

## Commands

    uv run --with numpy python fits.py
    ../2026-12-28-pair-counts-by-row/turn.sh OUT "HOLDER" COMMIT "next-1 COMMIT" "next-2 COMMIT"
