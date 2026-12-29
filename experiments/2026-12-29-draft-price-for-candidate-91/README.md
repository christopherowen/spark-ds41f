# The price of an added draft on one Spark, for candidate-91

**State: boots running, not for a candidate yet.** The unit tests of this branch and one boot of it are open; the four boots that decide run on 29 December.

- **Base commit:** `274d3c7a116`, candidate-91 r18. The merge adds the same lines as on the proven branch `5476c4f6747`, whose code r18 has.
- **One variable:** `adaptive_verification_row_cost`, the share of a step's fixed time that the engine charges for one more row to check. Before, one Spark fitted it to step times while it served and started at 0.38. Now it is 0.2,
  and nothing is fitted: 0.45 in the step that an answer's first token waits for, and 0.7 of it for rows past the 32nd. A profile that still says 0.38 on one Spark is refused with that hint.
- **Changes:** `fix-draft-price` (`a63c35b9f47`), with its tests in this branch's names. Record of the boots, the replays and the rules: `experiments/2026-12-28-draft-price-boots` on `exp/2026-12-29-eviction-boots`.
- **Fitted offline:** the three numbers come from replays of recorded answers, not from serving. No model weights and no drafter change; the answers at temperature 0 stay the same.

## Why

The engine checks one more draft if its expected tokens, divided by the time it adds, beat the average rate. For that it needs the time of an *added* row.

**0.38 charged every added draft what an average row costs, 20 ms, and an added draft costs about 12, because its experts are mostly the ones that the next step needs anyway.**

- A step takes 52.9 ms (± 1.0) + 1.18 ms (± 0.02) for each missing expert, R² 0.997. That is a fit to the 20 single requests of the boot `without-1` (four of the warm-up, eight of prose and eight of code, 256 tokens each), one mean step a request, weighted by its
  steps. A term for the rows themselves comes out at 0.8 ± 1.8 ms: a row costs nothing measurable beyond its reads.
- An average row misses 17 experts: 20 ms, 0.38 of the fixed part.
- An added draft misses about 10 more in the replay: 12 ms, 0.22 of it. If the draft is right, the next step would have read its experts; it only reads them earlier.

The fit had a second fault: it measured time between steps, so pauses between requests changed the price, and the number of drafts depended on the clock.

A price of 0.15 is up to 0.7% better than 0.2 in the replay, for prose with one request. It is a note, not a plan: it gets a boot only if the last draft checked is right clearly more often than the replay says.

## Results

Open.

## Tests

`tests/v1/spec_decode/test_adaptive_verification.py`, `tests/test_cluster_features.py`. Host tests of the repository with the same change on `818b1f46a04`: 1,392, none failed.

## Confirming boot on this base

r18 also has the order of a prompt's victims, which changes how many experts an added draft misses, so the boots of the older code do not settle rows, tokens and time a step here. `confirm.sh OUTDIR HOLDER` starts this checkout's code in the
image of r12 (`boot.json`, as the proven branch did for its first start), sends the prose and code questions alone and four at once, counts each step's drafts for two answers, and prints the numbers a step. About ten minutes.

    bash experiments/2026-12-29-draft-price-for-candidate-91/confirm.sh ~/draft-price-r18-out "$HOLDER"

Expected with one request: 2.7 to 2.8 rows and 2.1 to 2.2 tokens a step in prose, 4.3 to 4.5 rows and 3.7 to 3.8 tokens in code. The last recorded rates of the proven code without the change: 19.48 tokens a second in prose and 23.75
in code with one request, 29.21 and 29.31 with four (one boot, `2026-12-29-kernel-limits-boots`).

## Cluster shapes

One Spark only, with experts on the drive. Two Sparks keep their fixed price, three and four have no reads in a step; for all of them the code path and the profiles are unchanged. If two Sparks get a price of their own, the same question decides it:
what does an added draft read, not an average row.
