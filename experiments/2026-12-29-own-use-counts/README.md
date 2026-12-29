# Several requests: each one's own use counts choose the experts that leave memory

- **Status:** built, 85 unit tests passed in the image on dgx1 (`runs/unit-tests.txt`, `c5fbd4bce08`). No boot yet. The replays on other recordings are under way.
- **Base:** `09ae09fccde` (`exp/2026-12-29-proven-for-candidate-91`, on candidate-91 r18)
- **One change:** while a step runs two or more requests, an expert's value for the choice of victims comes from each request's own uses of it, not from one count for all texts. One way, no switch.
- **Nothing is fitted offline**, and no answer changes: only which experts stay in memory.

## Why

The pool has one use count for each expert, over all texts, and multiplies it with the mean of the running requests' pair weights. With several requests that takes one text's uses together with another text's pairs. An expert that text A used often and that goes well with
text B's experts looks valuable, though neither text needs it.

## What it does

For request s, layer l and expert e, when a decode step has the routes of layer l:

```
own[s,l,e]  = own[s,l,e] * 2^(-rows of s / 24) + uses of e in the rows of s
need[l,e]   = 0.5 * sum over the step's requests of own[s,l,e] * w[s,l,e]        w: the pair weight of e for request s
value[l,e]  = need[l,e] + 0.05 * (mean pair weight) - 0.05                       two or more requests in the step
            = (use count + 0.05) * (mean pair weight) - 0.05                     one request, as before
```

- **What the next prompt needs is held:** `need[l,e]` is at least 0.3 (`OWN_HELD_USES`) for an expert that at least 90% of the recent prompt steps used (`OWN_HELD_SHARE`). Without it the first token of the next prompt comes later (below).
- The rest of the rule stays: the distance to the layer, the protected newer half, the least number of a layer. So do the use count itself, the order of victims for prompts, and the check of a guess against its victim.
- `own` and `need` are kept up to date with one request too, so a second one that joins finds the first one's counts.
- A layer that has not run since the texts began, and the drafter's layers, have no such counts and go on by the use count.
- A request's counts start at zero when it takes a seat. Seats are those of the pair counts (64).
- **Memory:** 64 seats x 384 experts x 4 bytes = 96 KiB for each layer, 4 MiB in all, on the CPU. **Time:** calculated in the pass over the experts that already makes the pair weights; not measured yet.

The code is in `expert_slots/_reader.c` (`update_pair_gain`, `pool_select_victims`) and in its Python form in `expert_slots/cache.py`.

## Replayed gain

68 recorded answers of 95 to 255 tokens, prose and code in turn, replayed with a step's GPU time of today (52.9 ms with every expert in memory) and this branch's eviction rule (`gains.py depth none NAMES half` in `2026-12-29-know-the-next-step`, outputs `runs/replays/half-proven-*.txt`):

| | two requests | four requests |
| --- | --- | --- |
| halved every 16 rows | +2.90% | +5.22% |
| **halved every 24 rows** | **+3.25%** | **+5.08%** |
| halved every 32 rows | +3.34% | +4.92% |
| weight 0.35, 24 rows | +3.05% | +5.17% |
| weight 0.7, 24 rows | +3.31% | +4.94% |
| experts that a prompt uses and does not find in memory, before | 24.9% | 22.3% |
| the same with 24 rows | 30.6% | 28.4% |

The gains are decode alone, and without the hold. With four requests a prompt then misses about 125 experts more, 565 instead of 440: 0.18 s later at 1.44 ms each.

**With the hold** (`meet`, four requests that take turns, so that a prompt arrives while three answers run; whole question: the decode of an answer of about 95 tokens and the reads of its prompt):

| at least | decode | experts read before the first token | whole question |
| --- | --- | --- | --- |
| today | | 440 | |
| no hold | +5.1% | 561 | -1.1% |
| 0.07 from 75% of the prompts | +2.5% | 478 | +0.4% |
| 0.1 from 97% | +2.2% | 454 | +1.2% |
| **0.3 from 90%** | **+1.5%** | **415** | **+2.3%** |
| 0.1 from 75%, halved every 16 steps since the last prompt | +2.6% | 493 | -0.2% |
| 0.3 from 75%, halved every 8 steps | +1.9% | 446 | +1.3% |

The built form is the one in which neither figure gets worse. Its two numbers were chosen on this one recording.

## Unit tests

`tests.sh OUTDIR [IMAGE]`, on a node that times nothing. New or extended in `tests/kernels/moe/test_expert_pool_optimizations.py`:

- the C and the Python form agree to the bit, for the counts, the sums and the victims;
- one request's victims are those of the use count, whatever the own counts hold;
- the sum is what each request would give alone, over one, two, one, two requests, and the first one's counts go on while it runs alone;
- a layer without counts goes by the use count;
- a seat that is given out again starts at zero;
- what nearly every prompt uses counts at least 0.3, what 75% of them use does not, and the counts of all others stay as they are.

## Boots

Not run. Planned: without, with, with, without, on one node; one, two and four requests; the first token of a prompt after several answers; answers at temperature 0.

## Cluster shapes

- **Acts on:** shapes whose experts do not all fit in memory: one Spark, and two Sparks to a smaller degree.
- **Two Sparks:** both ranks have to choose the same victims. The counts come from the routes and the order of the requests, which are the same on both, as for the pair counts. Not tested there.
- **Three and four Sparks:** all experts are in memory, so it does nothing.
