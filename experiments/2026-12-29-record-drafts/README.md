# Record the drafter's drafts on text that is written again with changes

- **Status:** written, not run.
- **Base:** `60eac444d41` (candidate-91 r19). For measurement only; it never goes into a candidate.
- **What it keeps:** at every step the drafter's drafts and chances, what the copy offered, which drafts went to the budget, how many were verified, and the text (`sampling/record_drafts.py`, `/cache/drafts/drafts.pkl`). It acts only while the file `/cache/drafts/on` exists, and changes no
  answer. It copies from the GPU in every step, so no time of this run is a result.
- **Why:** the rules of `../2026-12-29-back-to-the-copy` (branch `exp/2026-12-29-back-to-the-copy`) gain 11 to 16% in a replay whose drafter is a model. This gives them the real drafter's drafts.

## Requests

`client.py`, temperature 0, own prompts only. One at a time: the two with a change that repeats (a file with two parameters renamed, a text with one word replaced), word for word those of the side-by-side; five whose changes differ from spot to spot (type hints, docstrings, f-strings, three small changes in
one file, a text put into the past tense); one that answers with edit blocks; one plain copy. Then four of them two at a time, and eight four at a time. Last, two answers with nothing to copy. About 6 minutes.

In the same boot, before these, `record.sh` runs the recording of `2026-12-29-hold-boots/evictions` (`5e6d9141d86`): which experts lose their slots and are read again soon after.

## Run

    python3 four.py texts FOUR.json                                              # of 2026-12-29-back-to-the-copy, on the machine that ran the side-by-side
    experiments/2026-12-29-record-drafts/record.sh ~/record-drafts-out FOUR.json   # on a node whose hold names record-drafts

`record.sh` runs the unit tests in the image first and starts no engine if one fails.
