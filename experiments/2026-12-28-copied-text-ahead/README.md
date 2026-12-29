# One Spark: read the experts of copied text ahead

- **Date:** 2026-12-28
- **Status:** open; no engine has run with it
- **Base commit:** `51e9076626d` (`exp/2026-12-28-pair-counts-on-decode`)
  `8192954d4fe` is that base with this change alone. The tip of the branch also has the four later changes of the base's branch, up to `148876b9107`: compare the
  tip with `148876b9107`, never with `51e9076626d`.
- **Change:** `6bd9c48b8fd`: `expert_slots/copied_text.py`, its calls in `expert_slots/cache.py`, and one note each in `model/model_state.py`
  and `sampling/copy_drafts.py`.

## Question

A copy draft continues at a known place of the request's own text. The rows there have run before, so their routes name the experts that the
copied rows will probably use, for every layer that ran them: all prompt rows for layers 0 to 19, the last 128 for the decoder's 20 layers, and
the answer's own rows for all of them. Does it pay to read the missing ones while the GPU works on the layers before, and to keep those that are there?

What is known from recordings (`experiments/2026-12-28-long-copies`): the source's routes name 64% of a copying step's missing experts in layers 0 to 9
and 48% in layers 10 to 19, and 83 and 59% of the names are used. A model of the time, not a measurement, gives about 8% while copying with all
names and about 10% with only the names that are right at least half of the time.

## How it works

- A step of more than 8 rows that copies is followed. Up to 16 named experts wait for the drive, the nearest layers first, then the next step's.
- They go out after the guesses for the next layer, which are needed sooner, and do not take the guesses' places.
- Names that prove right less than half of the time, by layer and by how many rows name them, are not read.
- Four requests that copy at once take the path for prompts, where nothing is read ahead. Only their routes are kept.

## Cluster shapes

- **Acts on:** one Spark. It needs expert slots, `pair_eviction` and copy drafts. Without `pair_eviction` it does nothing: the experts named by the copied text are kept
  through the pair weights.
- **Measured on:** no shape yet. The figures above are from recordings of one Spark.
- **To test on two Sparks:** they have expert slots, but their profiles have `pair_eviction` off. They would need
  1. `pair_eviction: true` in `expert_offload` of the profile, tested alone first (`experiments/2026-12-28-pair-counts-by-row`, its section on shapes);
  2. a check that the drafter hands the sources of its copies to the slots on both ranks. The routes are the same on both. If only one knew the sources, only that one
     would read ahead: the answers stay the same, but the step waits for the slower rank;
  3. boots without, with, with, without, with one request that copies a file.

  There is less to gain there. In a simulation with 10,240 slots, without pair weights, a step of one copying request misses 30 experts instead of 207.
- **On three and four Sparks:** nothing to test, all experts are in memory.

## What counts as a gain

Written before the first boot. Boots with it, with the requests of `2026-12-28-pair-counts-by-row`, against boots of its base on the same node.
That experiment's own boots ran `f929ebe81e6`, whose floor for the experts of most prompts was lower, so they do not serve as the comparison. It stays if both are faster than all of those while one request copies, and slower nowhere beyond the spread between
equal boots, with the same answers at temperature 0.
