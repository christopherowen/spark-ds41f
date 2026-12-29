# Several requests: each one's own use counts help to choose the experts that leave memory

- **Status:** built. The unit tests pass on GB10 (dgx2, 2026-12-29). No boot yet.
- **Base:** `7d9c84a3869` (`exp/2026-12-29-pair-eviction-for-candidate-91`: the pair weights as the only way, on round seven), on the branch `exp/2026-12-29-own-uses-on-pair-eviction`. The same change on `9a99713388c`, without that one, is `exp/2026-12-29-own-uses-on-round-six`.
- **One change:** while a step runs two or more requests, an expert's value for the choice of victims also comes from each request's own uses of it, the more the longer the request runs. One way, no switch, no setting.
- **Nothing is fitted offline**, and no answer changes: only which experts stay in memory. The numbers 24, 0.5 and 192 were chosen in replays.
- `exp/2026-12-29-own-use-counts` has the first form, which held what most prompts use. It lost on a second recording (below).

## Why

The pool has one use count for each expert, over all texts, and multiplies it with the mean of the running requests' pair weights. With several requests that takes one text's uses together with another text's pairs. An expert that text A used often and that goes well with
text B's experts looks valuable, though neither text needs it.

A request's own counts do not have that fault, but they know little while it has had few rows. So a request begins with the count over all texts.

## What it does

When a decode step has the routes of layer l, for request s and expert e:

```
own[s,l,e] = own[s,l,e] * 2^(-rows of s in this step / 24) + uses of e in these rows
c[s]       = 2^(-rows that s had before this step / 192)              its prompt's rows among them
need[l,e]  = sum over the step's requests of 0.5 * (1 - c[s]/2) * own[s,l,e] * w[s,l,e]      w: the pair weight of e for request s
value[l,e] = need[l,e] + (mean of c * use count + 0.05) * (mean pair weight) - 0.05          two or more requests in the step
           =             (use count + 0.05) * (mean pair weight) - 0.05                      one request, as before
```

- After a prompt of 20 tokens c is 0.93, after 200 rows about a half, after a prompt of 1,000 tokens 0.03. What a prompt finds in memory from an earlier turn does not run, so it is not among the rows.
- The rest of the rule stays: the distance to the layer, the protected newer half, the least number of a layer, what most prompts use. So do the use count itself, the order of victims for prompts, and the check of a guess against its victim.
- What the copied text names is raised in `need` as in the weights.
- `own` and `need` are kept up to date with one request too, so a second one that joins finds the first one's counts.
- A layer that has not run since the texts began, and the drafter's layers, have no such counts and go on by the use count.
- A request's counts and rows start at zero when it takes a seat. Seats are those of the pair counts (64).
- **Memory:** 64 seats x 384 experts x 4 bytes = 96 KiB for each layer, 4 MiB in all, on the CPU. **Time:** calculated in the pass over the experts that already makes the pair weights; not measured yet.

The code is in `expert_slots/_reader.c` (`update_pair_gain`, `pool_select_victims`) and in its Python form in `expert_slots/cache.py`.

## Replays

The scripts and outputs are in `2026-12-29-know-the-next-step` on its own branch. Its rule for the victims is the one of the proven branch; copied text read ahead is not in it.

**Chosen on a whole recorded boot** (`other.py ramp`, `runs/replays/other-ramp.txt`): `rec-base` of `2026-12-29-prompt-victims-last-step`, all groups in their order. `split.py` finds which rows are whose. Experts read for a group before the first token / in the answers:

| 5,869 slots (one Spark) | today | own uses alone | fades, 96 rows | **fades, 192 rows** |
| --- | --- | --- | --- | --- |
| four prose questions | 2,642 / 13,138 | 2,629 / 13,237 | 2,629 / 13,009 | **2,630 / 13,042** |
| four code questions | 2,516 / 13,916 | 2,588 / 14,216 | 2,538 / 13,806 | **2,524 / 13,851** |
| eight questions | 3,947 / 42,792 | 3,947 / 45,212 | 3,947 / 42,660 | **3,947 / 42,580** |
| four that copy from a long prompt | 9,266 / 62,090 | 9,267 / 56,292 | 9,266 / 56,251 | **9,266 / 56,800** |
| four with long prompts | 9,973 / 18,260 | 10,020 / 17,720 | 10,005 / 17,859 | **9,976 / 18,039** |
| **10,240 slots (two Sparks)** | | | | |
| four prose questions | 1,018 / 3,052 | 1,021 / 2,930 | 1,021 / 3,040 | **1,016 / 3,048** |
| four code questions | 956 / 2,638 | 1,059 / 2,654 | 966 / 2,644 | **963 / 2,632** |
| eight questions | 1,027 / 6,602 | 1,026 / 6,897 | 1,026 / 6,600 | **1,026 / 6,596** |
| four that copy from a long prompt | 5,402 / 6,561 | 5,402 / 6,374 | 5,402 / 6,361 | **5,402 / 6,353** |
| four with long prompts | 6,671 / 3,617 | 6,703 / 3,519 | 6,672 / 3,582 | **6,675 / 3,601** |

Halving every 12, 24 and 48 rows were tried too. The -8.5% for copies does not hold on one Spark, see "Beside the hold" below.

**Checked on the other recording** (`gains.py fade`, 68 answers of about 95 tokens to prompts of about 20; 5,869 slots; `runs/replays/fade-4.txt`, `fade-2.txt`, `fade-together-4.txt`): this form was not chosen there. Decode, experts read before the first token, and the
time of a whole question with its prompt. (This replay drafts more than the engine does with several requests, about 2.7 tokens a request where the engine has 0.6 to 1.4, so its steps have too many rows. The recorded boots above and below have the engine's own rows.)

| | today | own uses alone | fades, 96 rows | **fades, 192 rows** |
| --- | --- | --- | --- | --- |
| four at a time, a new one enters when one ends | 400 | +5.2%, 526, -1.6% | +1.0%, 407, +0.5% | **+0.7%, 404, +0.4%** |
| four that start together | 325 | +7.8%, 395, +2.2% | +0.9%, 329, +0.5% | **+0.7%, 328, +0.4%** |
| two at a time | 446 | +3.1%, 543, -0.6% | +0.4%, 451, +0.2% | **+0.2%, 448, +0.1%** |

Everywhere the decode and the whole question gain and the first token has 2 to 4 experts more to read, about 1% (3 to 6 ms at 1.44 ms for each).

**What a prompt found in memory from an earlier turn** does not run, so it is not among the rows, and a request that goes on after a long conversation starts with the use count again. Counted from the answer's rows alone, the recorded boot gives -1.8% cost for groups of several
with a prompt left out of the rows and 96 rows, -0.8% with 192, against -2.9% with the prompt's rows in (`runs/replays/other-cached.txt`). So such a turn gains less and loses nothing.

**The first form failed that check the other way round.** On the 68 answers own uses with a hold for what 90% of the prompts used gave +1.5% decode and fewer experts before the first token. On the recorded boot it read 13% more experts in the answers of four questions, since long prompts
use nearly every expert, and own uses alone lost there on short questions.

## Beside the hold of a layer's last step

`exp/2026-12-29-hold-last-step-for-candidate-91` keeps the experts that a layer used in its last step. Both rules on the two recorded boots, with the rows as they were (`hold.py` of `../2026-12-29-know-the-next-step`, `runs/replays/hold-0.txt` and `hold-1.txt` there). 5,869 slots, experts read in
the answers, first / second recording:

| | four copies | four prose | four code | eight |
| --- | --- | --- | --- | --- |
| today | 62,090 / 60,953 | 13,138 / 13,344 | 13,916 / 14,017 | 42,792 / 43,430 |
| the hold | 54,161 / 53,136 | 13,139 / 13,346 | 13,916 / 14,017 | 42,781 / 43,335 |
| own uses | 56,800 / 55,694 | 13,042 / 13,269 | 13,851 / 13,954 | 42,580 / 43,303 |
| both | 53,204 / 52,491 | 13,038 / 13,270 | 13,851 / 13,954 | 42,572 / 43,219 |

**The column of four copies is wrong for one Spark.** Four copies run steps of 33 to 64 rows. One Spark gives these to the prompt's rule (`prefill_protect_rows` 32), in which neither own uses nor the hold act; the replay ran them by the answer's rule. So the 8.5% fewer experts for four copies, here and in the
tables above, do not hold there. `other.py` has the limit since; counted again with it, own uses read, first / second recording: **0.9 / 1.1% fewer experts for four copies**, 0.5 / 0.7% for four prose, 0.4 / 0.6% for four code, 0.2 / 0.2% for eight questions, and 1.6 / 1.3% for four long prompts (`wide-0.txt` of `../2026-12-29-know-the-next-step`,
branch `exp/2026-12-29-know-the-next-step`). The same with the hold was still running: `~/know-the-next-step/wide-1.txt` on `storage`. With the slots of two Sparks the
limit is 64 rows, so there nothing changes: the hold gives nothing in any group, and own uses read 3 to 4% fewer for four copies and between 0.5% fewer and 0.3% more in the other groups.

## Unit tests

`tests.sh OUTDIR [IMAGE]`, on a node that times nothing. All tests pass on dgx2, 2026-12-29 08:00 UTC, image r15: 93 on the base with pair eviction (`runs/unit-tests-on-pair-eviction.txt`), 95 on round six (`runs/unit-tests-on-round-six.txt`). In a first run at 07:40 two tests failed in both the C and the Python form: one gave the pool no shares for the step, the other used more rows than a decode step has. Both were faults of the tests; the code is unchanged since. `runs/unit-tests-first-form.txt` is the run of the first form on the older base. New or extended in `tests/kernels/moe/test_expert_pool_optimizations.py` and `test_copied_text.py`:

- the C and the Python form agree to the bit, for the counts, the sums and the victims, also when the pairs are counted later than the weights are made;
- two nodes that see the same steps choose the same victims, over 200 requests that come, end and stay, in 64 seats;
- the use count's part and the own uses' part by a request's rows: a new one, one after a long prompt, one that has ended, one that joins;
- a request that takes a seat used before starts without counts and without rows;
- one request's victims are those of the use count, whatever the own counts hold;
- a layer without counts goes by the use count;
- what the copied text names is raised in both.

## Boots

Not run. Planned: without, with, with, without, on one node; one, two and four requests; four that copy from a long prompt; four short code questions, where the replay has a few more experts before the first token; answers at temperature 0.

## Cluster shapes

- **Acts on:** shapes whose experts do not all fit in memory: one Spark, and two Sparks to a smaller degree. The same numbers for both.
- **Two Sparks:** the counts come from the routes and the order of the requests, which are the same on both. Not run there.
- **Three and four Sparks:** all experts are in memory, so it does nothing.
