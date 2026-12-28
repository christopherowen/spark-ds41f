# One Spark: the price of a copied row

- **Date:** 2026-12-28
- **Status:** closed here without a boot. The fix of the whole fit continues elsewhere, with this finding in it. Everything below is from logs
  of earlier boots and from simulations; no test or engine has run this change.
- **Base commit:** `f929ebe81e6` (`exp/2026-12-28-pair-counts-on-decode`, measured in `experiments/2026-12-28-pair-counts-by-row`)
- **Change:** `1bfe5ebf7b7` and `5bf38fdb312`, in `spec_decode/adaptive_verification.py`: steps with long copies have a fit of the row price of
  their own, start from a price of their own (0.09), and a step of many rows may take longer than 1.5 s before it is taken for a pause.

## Four copying requests stay at 9 of 15 drafts

In the boots of `2026-12-28-pair-counts-by-row` four requests copied a file. All but one or two of the 3,200 drafts were right in each boot, but the arms sent
different numbers of them. From the engine's log, in lines of ten seconds:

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

## Commands

    uv run --with numpy python fits.py
