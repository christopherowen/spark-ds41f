# One Spark: read the experts of copied text ahead

- **Date:** 2026-12-28, on the proven branch since 2026-12-29
- **Status:** measured on 29 December, part of `exp/2026-12-29-rounds-four-to-six`: about 1.4% faster with copied code, nothing measurable with copied prose ("Result"). Its rule for what is read is repaired in `experiments/2026-12-29-copied-text-by-time`
- **Branch:** `exp/2026-12-29-copied-text-ahead-for-candidate-91`, from `47ea3ae06b1` (`exp/2026-12-29-proven-next`), merged with its tip `84301477269` in `25784848fa9`. Compare it with that tip
- **On round five:** `exp/2026-12-29-copied-text-ahead-on-prompt-plan`, `57c1b0707b6`: the same change merged with `306854ebea5` (`exp/2026-12-29-prompt-plan-for-candidate-91`). One conflict, in the pool's class attributes next to each other in
  `cache.py`: both stay, with `prefill_use` as round five has it. The changed lines of the engine are the same as on the first branch
- **Change:** `078a99576d2`, merged as `5a8836eb3c0`: `expert_slots/copied_text.py`, its calls in `expert_slots/cache.py`, and one note each in `model/model_state.py`
  and `sampling/copy_drafts.py`. The merge brings nothing else, the commit's parent was already in the branch. `078a99576d2` is the last form of `fb42429453e`.
- **Fix:** `917f98738c9`, see "A fault found while merging".
- **Not in it:** `5aff3c52cf7`, which ended the thread for idle times some minutes after the start. It is in the history, and `2fe5b7949ad` has taken it back.
- **Older branch:** `exp/2026-12-28-copied-text-on-decode`, on another base and with that fault. Not to be merged any more.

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

## A fault found while merging

A step of more than 32 rows, so nearly every step of four copying requests, runs as a prompt. Such a step does not go by the pair weights and does not set them anew. But the code raised the weights of the named
experts in it all the same, by 64 times and twice a step. After about ten such steps in a row they are infinite. No answer changes by that, weights only decide which expert leaves its slot, and the
next ordinary step sets each layer's weights anew. Until it has, the named experts of the layers still to run could not leave their slots. `917f98738c9` leaves the weights alone in these steps, and a test with 40 of them checks it.

## What to expect, written before the first boot

**One copying request: 0 to 5% faster, less than the 8% above.** That 8% comes from a model in which the drive stands still while the GPU works on a layer. On the present base it hardly does any more, because guesses and the
first read start earlier. In the four boots of `2026-12-28-pair-counts-by-row` the drive read 11.8 to 12.0 GB/s in the mean while one request copied, and the test before those boots found 12.3 to 12.6 GB/s:

| while copying | GB/s | rows a step | ms a step | GB a token |
| --- | ---: | ---: | ---: | ---: |
| one request, with the pair counts, two texts in two boots | 11.8 to 12.0 | 15.0, 15.3 | 428, 413 | 0.344, 0.321 |
| four requests, with the pair counts | 11.1 | 37 to 38 | 1,279 to 1,306 | 0.38 |

So there is time for 3 to 6% more reads at most, and names that prove wrong take some of it: in the recordings 17% of the names in layers 0 to 9 and 41% in layers 10 to 19 were not used, before the rule that drops names that are seldom right.
What can add to it is that named experts are kept in their slots, which saves reads; how much is not known. It may also turn out slower.

**Four copying requests: level, within 1%.** Their steps run as prompts, where nothing is read ahead or kept. It only acts at the start and the end of such a group, while the steps have 32 rows or fewer.

**The loss of four copying requests with the pair counts (5.2% on 28 December): not changed by this.** That loss is in the wide steps, and probably in the number of drafts. The fit of a draft's price sees the times of the steps, so a
group may still go the other way by chance.

**Everything else: level.** Requests that do not copy only have their routes noted.

## Result

One boot each on one Spark, 5,869 slots, `exp/2026-12-29-gap-to-the-candidate` ("Round six against its own base"): this change and the two-pass head against their base, 28 of 28 answers the same. The split between the two is partly calculated.

| one request copies | a step before | after | this change's part | experts read a step | the drive |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 323.1 ms | 317.1 ms | about -4.6 ms | 205.4 to 215.5 | 11.33 to 12.11 GB/s |
| prose | 392.7 ms | 391.8 ms | nothing measurable | 259.3 to 268.2 | 11.77 to 12.20 GB/s |

It is at the lower end of the 0 to 5% expected below. Over 256 steps 11,571 reads were asked for, 2,593 of them were needed and 4,381 were cancelled before the drive took them. No other group was slower beyond the scatter.

## What counts as a gain

This comparison was planned and has not run in this form; the one above took its place.


Two boots with it (`8e6d528421b`) against two of `84301477269` on the same node, 5,869 slots, after 08:00 UTC on 29 December: `boots.sh` in `2026-12-29-prompt-victims-last-step`
(`exp/2026-12-29-prompt-victims-last-step`), which measures that change against the same base in the same row of six boots. One request copies two files of up to 1,500 tokens and one of 3,000, 1,400 tokens each, then
four copy at once. It stays if one copying request is faster in both boots with it than in both without and reads no more a token, no other group is slower beyond the spread between equal boots, and
the answers at temperature 0 are the same. The two boots with it run last; if the drive's own rate, tested before each boot, has changed by more than the difference found, the comparison does not count.

**The record then also says how close the drive was to its limit:** GB/s in the mean while one request copies, in each boot, beside the drive's own rate from the test before that boot (`drive.py`), and GB a token. If the drive is at its limit in both arms, only fewer
reads help from there: better choice of what stays, or fewer wrong names. If it is not, more or earlier names are the next step.

## Unit tests

`tests.txt` has the files. On a node that is free, with `unit.sh` of the proven branch:

    experiments/2026-12-29-proven-for-candidate-91/unit.sh OUTDIR COMMIT $(cat experiments/2026-12-28-copied-text-ahead/tests.txt)

Run on dgx1 on 29 December, 02:50 to 02:59 UTC. `b639f27c13c`: 209 passed, 1 failed (`runs/unit-1.txt`): the test that the model names the rows of a prompt step built a pool without the new attribute `copied`.
`e3510ed5b65` corrects that test; its file and the three others that this change touches: 52 passed (`runs/unit-2.txt`). The engine's code is the same in both.

On `8705c124767` (rounds four to six) all 14 files ran on dgx4 on 29 December, 06:47 to 06:51 UTC: 223 passed, none failed.
