# One Spark: what a long copy leaves behind, and longer copies

Base: `3110838d417` (candidate-91 r10), one Spark with 4 KiB pages (`tp1`).

## Question

On 2026-12-27 (`experiments/2026-12-27-one-spark-limits`) copying at up to 30 drafts a step was 4 to 5% faster than at 15,
but four code requests that ran after the copying fell from 26.0-26.5 to 23.4-24.4 tok/s. The same four run at 28.6-28.8
when nothing was copied before, so copying costs later work about 8% today as well.

1. What does a step with many copied rows leave behind that slows later work?
2. Does removing it make today's engine faster, after copying and without any copying?
3. With that fixed, how many copied drafts a step are best?

## What counts as a gain

Written before the first boot. Two boots with and two without, in the order without, with, with, without. A change stays if
it is faster in both boots in the work it is for and slower nowhere beyond the spread between equal boots. Answers at
temperature 0 stay the same, byte for byte. There is no minimum gain. Time to the first token and decode speed are reported
apart. Each part is one variable and one commit:

- A. the pair counts of the slot pool count rows instead of steps, each request by itself (`expert_slots`);
- A2. the same counts also take the last 256 rows of prompt steps, and with them the large steps of several requests that
  copy, which today count nothing;
- B. how steps with copied rows enter the fit of the price of a row (`spec_decode/adaptive_verification.py`);
- C. the number of copied drafts a step: 15, 20, 24, 30 (`copy_drafts_max_drafts`);
- D. the experts of copied text are named from the routes it had where it was first, read ahead and kept
  (`expert_slots/copied_text.py`). Moved to `exp/2026-12-28-copied-text-ahead` before it was measured, see "Not measured";
- E. the experts of rejected drafts are no longer taken back (`expert_slots`, `runner`). Added after the first recording.

## What outlives a request

Read in the code of the base:

| state | memory | does a large step weigh more? |
| --- | --- | --- |
| pair counts (`update_pair_gain`): which experts of a layer run in the same or the next step | halved every 8,192 steps | yes: every pair of the step's 60 to 90 experts counts as related |
| use counts of the experts | half-life of 128 steps | an expert counts once a step whatever its rows |
| what is in the slots | until evicted | yes, more experts come in |
| fit of a step's time against its rows (`OnlineStepCostModel`), one for each number of requests | 0.97 a step, kept from one request to the next | yes: by the square of the distance from the mean |
| chances of the lookahead guesses | halved every few dozen steps | a little |
| confidence calibration, state of the copy drafts | reset with each request | - |

A step of more than 32 rows (`prefill_protect_rows`) also leaves the decode path: four requests that copy run through the
path for prompts, which neither ages the use counts nor counts pairs.

## What the recorded runs of 2026-12-27 already show

- One request after copying: the same answers read 10% more from the drive in the first prose answer, then 6.5, 5 and 2%;
  code 2.6 to 3.6%. The time to the first token is 2 to 12% longer, still some 800 steps later. The drafts per step do not
  change. Only the pair counts have so long a memory.
- Four code requests after copying: 456 GB read without copying before, 493 GB with 15 drafts, 535 to 553 GB with 30. But
  they also took more steps, 402 to 416 against 446 to 471, because 1.52 to 1.63 drafts a request and step fell to 1.20 to
  1.34, at the same time per step. That is the price of a row, not the slots.

## Replays

No engine and no drive: a copy of the pool's choice of slots, fed with recorded routes (24 answers of prose and code of 256
tokens, 5,212 slots of the main layers). It gives the 55.9 missing experts a step that the real pool gives on the same
recording. Four and eight requests are recordings of one request put into the same step, at most two rows of each.
"After copying" means eight ordinary answers after code was repeated twice.

Missing experts a step, for copying per copied token:

| pair counts | one | four | eight | copying, 16 rows | copying, 31 rows | then prose | then code |
| --- | --- | --- | --- | --- | --- | --- | --- |
| today: a step's experts are one set | 57.0 | 184.0 | 578 | 12.14 | 13.59 | 48.3 / 49.0 | 69.0 / 69.2 |
| sets of 4 rows, each request apart, mean of the requests' weights | 56.7 | 175.6 | 437 | 12.12 | 11.88 | 46.6 / 46.3 | 71.0 / 71.2 |
| each row with the 12 before it, exponent limited (**chosen**) | 54.1 | 173.3 | 433 | 11.79 | 11.92 | 43.0 / 42.9 | 70.2 / 70.3 |
| the same with 8 / 16 / 24 / 32 rows before | 54.3 / 54.1 / 54.2 / 54.2 | 173.6 / 173.8 / 174.4 / 175.0 | 427 / 433 / 439 / 445 | 11.8 / 11.7 / 11.6 / 11.5 | 11.9 / 11.8 / 11.7 / 11.6 | 43.4 / 42.6 / 42.3 / 42.2 | 70.4 / 70.5 / 71.0 / 71.1 |

So counting rows does more than keep a copy out of the counts: it also reads less in ordinary work. The best that any
choice of slots could do with one request, knowing the future, is 28.6.

Tried and no better: other sets (2, 6, 8 rows), the largest weight in place of the mean, weights from the last rows only,
weights smoothed over steps, other exponents (0.18 to 0.4), smoothing constants (32 to 1,024) and halvings (512 to 32,768
rows), another half-life or window of the use counts. The result hardly depends on them.

With several requests the CPU does not know exactly which row belongs to which request, because the GPU hands out the drafts.
An even split in place of the true one changes the misses by 0.1% (178.8 and 178.9 with four requests), so nothing has to be
copied back.

The counts of the pool's code are the replay's, number for number, on 586 steps of one request and 60 of four; the weights
differ by at most 0.12 powers of two, because the code takes powers of two by the cheap way it always did.

On recordings and orders that were not used to choose (missing experts a step, prose / code): 24 other answers 75.9 / 72.3
to 73.9 / 71.2; the answers in reverse order 43.8 / 78.4 to 40.3 / 77.3; from a cold start 77.9 / 73.2 to 75.9 / 71.6.

**What a copy leaves behind, in the replay.** Four requests after eight copied answers, missing experts a step:

| copied before, one request at a time | today | A |
| --- | --- | --- |
| 8 rows a step | 150.9 | 142.1 |
| 16 rows | 152.7 | 141.9 |
| 20 / 24 rows | 157.5 / 162.5 | 141.9 / 141.9 |
| 31 rows | 170.5 | 142.1 |

So today's counts do get worse with the size of a copied step, by 12% from 16 to 31 rows, and with rows counted the size no
longer matters.

**Four requests that copy together** take the prompt path. It reads less for them than the decode path would (21.6 against
25.4 missing experts a token at 16 rows each, 18.2 against 23.2 at 31), so they stay there. But their rows are worth
counting (A2): four requests that go on with the same kind of text then miss 146 instead of 170 a step, with another kind
139 instead of 137.

**Reading a copy's experts ahead (D).** A model of the time, not only of the misses: 40 layers, one drive, the measured
costs (GPU 47.4 ms and 7.6 a row, 1.12 ms a missing expert, 0.47 a layer that waits, 1.31 ms of the drive for an expert read
ahead), names always right unless given. The prompt has routes for the first 20 layers; for the decoder's 20 only its last
128 rows do, and text that the answer itself wrote.

| rows a step | A | names for 20 layers | the same, 80% right | names for 40 layers |
| --- | --- | --- | --- | --- |
| 8 | 36.9 tok/s | 47.0 | 43.2 | 62.3 |
| 16 | 42.9 | 55.0 | 50.4 | 69.1 |
| 24 | 45.4 | 58.0 | 53.5 | 70.7 |
| 31 | 46.1 | 57.5 | 52.8 | 70.9 |

How often the routes of the source are those of the copy is not known yet: the first boot records it (`named.py`).

## What the first two recordings show

`rec-base` is the base, `rec-a2` the commit with A and A2 only (`b27d633fff2`). Both ran with the recorder, so their times
are compared with each other only. All files but the 60 MB of routes are in `runs/`.

**The cause has two parts, as the runs of 2026-12-27 suggested.**

1. *The price of a row (B).* Copying steps have 16 rows and their neighbours share experts, so a row more costs 9% of the
   step's fixed part. In other steps it costs 30 to 40%. The fit draws one line through both. Around the copying the price
   for four code requests went from 0.25 to 0.45; without the copying steps in the fit it would have been 0.38. The drafts
   fell from 2.3 to 2.1 a request and step, and the speed from 29.1 to 27.0 tok/s. The same error the other way round holds
   back four requests that copy: the price of other steps (0.44) let them have 8 of the 15 drafts they offered. With a fit
   of its own a copying step would have been priced at 0.06 to 0.26. Steps above 1.5 s, which four copies reach, were left
   out of the fit as pauses; the limit now grows with the rows.
2. *The pair counts (A).* With one request the new counts were faster in all eight first answers (+2 to +5%), in the three
   questions about a passage (+1 to +4%) and in the three copies (+1, +6, +11%).

**The first token** took 0.2 to 0.35 s longer in the first eight answers of `rec-a2`, because their prompts found 150 to 290
fewer of their 1,000 to 1,300 experts in the slots. In the later answers both boots miss the same: today's counts get there
too, only later. The slots then hold what the last text needs and less of what any text needs.

**An error in `rec-a2`.** Its four-request groups read up to twice as much and are not valid: the batch's
`num_scheduled_tokens` still has the drafts that the step's budget left out, so the pool was told of more rows than ran, took
the layer for a part of a prompt and kept old weights. The replay had used the rows that ran. Fixed in `437a4c190de`, with a
test.

**Rejected drafts (E).** After each step the pool took back what rejected drafts had done: their experts lost the use count,
and those just read for them were the first to be evicted. That was never measured, and the recording says the opposite is
right: an expert that only a rejected row used is used again in the next step more often (48%) than one of an accepted row
(41%), because the next step runs the same positions again. With several requests the ranges were also wrong (the true start
of each request, but its length before the budget), so the rows of other requests were taken back. Replays of 24 answers,
missing experts a step, prose / code:

| | today's counts | new counts |
| --- | --- | --- |
| taken back, as today | 43.6 / 78.4 | 40.1 / 77.5 |
| only the use count taken back | 40.3 / 73.8 | 37.1 / 73.0 |
| only the place in the slots taken back | 43.5 / 78.3 | 40.1 / 77.5 |
| kept (**chosen**) | 40.2 / 73.8 | 37.1 / 73.1 |

With four and eight requests keeping them is 0 to 7% better than taking back the true rows, and 1 to 4% better than taking
back the wrong ones; only eight requests with the new counts lose by it (605 to 612, 800 to 803). The change removes the bookkeeping, a loop
over every routed expert in every layer before its reads go out.

**The whole recorded boot replayed in its order**, prompts and steps (`rec-base`, all missing experts but the warm-up's):

| | prompts | steps | together |
| --- | --- | --- | --- |
| recorded | 71,378 | 431,171 | 502,549 |
| today | 75,684 | 439,502 | 515,186 |
| today, rejected kept | 75,670 | 433,198 | 508,868 |
| new counts | 75,766 | 401,263 | 477,029 |
| new counts, rejected kept | 75,702 | 395,023 | 470,725 (-8.6%) |
| the same, weights at most 2, 4, 16, 256 | 74,313 to 75,706 | 452,688, 432,643, 409,236, 396,543 | 527,001 to 472,249 |
| the same, half-life of the use counts 64, 256, 512 steps | 75,956, 75,163, 75,047 | 395,406, 394,293, 396,954 | 471,362, 469,456, 472,001 |

Weaker weights would save the prompts 1 to 2% and cost the steps much more.

## Which parts other branches already have

- E is also in `exp/2026-12-28-one-spark-decode` (`9e6aa4fc667`), found there independently.
- B repairs a fit that `exp/2026-12-28-draft-price` replaces. The new fit takes rows and reads apart, so steps with and
  without copies lie on one plane, and B is not needed on top of it. One thing is left to carry over: a step above 1.5 s
  is taken for a pause, and four copies of 15 drafts take 2 s a step.
- A and A2 are only here. `exp/2026-12-28-pair-counts-by-row` has just these two and the fix, on top of
  `exp/2026-12-28-draft-price` (candidate-91 r12 and the combined one-Spark changes).

## Runs

`client.py` has the requests, `arm.sh` one boot. Every boot asks for the same groups in the same order:

    one,four,ask1,copy1,copy4,four,one,eight,ask4

    ./boots.sh OUT one,four,ask1,copy1,copy4,four,one,eight,ask4 rec-base:3110838d417:15:record rec-a2:b27d633fff2:15:record

The timed pair has fewer groups, because the node had to be given back at 20:30 UTC:

    ./boots.sh OUT four,copy1,four,one pair-1-without:3110838d417:15 pair-2-with:933baa606a0:15 \
        pair-3-with:933baa606a0:15 pair-4-without:3110838d417:15
    ./compare.py OUT pair-1-without pair-2-with pair-3-with pair-4-without

### The timed pair

sp1, 2026-12-28 19:30 to 20:09 UTC. `with` is `933baa606a0`: A, A2, B and E together. 15 copied drafts in all boots. All
numbers are in `runs/compare-pair.txt`. The 31 answers are the same in all four boots.

Decode, tok/s, in the order of the groups:

| group | without (1st, 4th boot) | with (2nd, 3rd) | |
| --- | --- | --- | --- |
| warm-up, one request | 17.17, 17.35 | 18.29, 18.23 | +5.8% |
| four prose, before copying | 24.65, 24.78 | 26.38, 26.33 | +6.6% |
| four code, before copying | 27.59, 27.22 | 28.80, 29.04 | +5.5% |
| copying, one request | 35.70, 35.84 | 37.66, 37.68 | +5.3% |
| four prose, after copying | 26.89, 27.00 | 26.83, 27.45 | +0.7%, within the spread |
| four code, after copying | 28.83, 28.60 | 29.40, 29.74 | +3.0% |
| one prose, after copying | 17.92, 18.03 | 18.74, 18.72 | +4.2% |
| one code, after copying | 22.78, 22.70 | 23.70, 23.61 | +4.0% |

First token, seconds:

| group | without | with | |
| --- | --- | --- | --- |
| warm-up | 1.323, 1.322 | 1.445, 1.451 | **+9.5%, slower** |
| four prose, before | 4.644, 4.688 | 4.635, 4.646 | -0.5% |
| four code, before | 4.330, 4.338 | 4.382, 4.347 | +0.7% |
| copying | 9.012, 9.024 | 8.856, 8.835 | -1.9% |
| four prose, after | 4.665, 4.719 | 4.335, 4.387 | -7.0% |
| four code, after | 4.218, 4.218 | 4.161, 4.161 | -1.4% |
| one prose, after | 2.011, 1.984 | 1.950, 1.950 | -2.4% |
| one code, after | 1.933, 1.932 | 1.980, 1.992 | **+2.8%, slower** |

A whole group, first token included, takes 1.4 to 5.7% less time everywhere; all groups together 259.4 s without and 249.6 s
with. The drive reads 1 to 8% less.

## Conclusion

- **Faster decode in seven of eight groups, in both boots, with the same answers.** By the rule above the change does not
  pass as it stands, because the first token is slower beyond the spread in two groups: 0.13 s in the warm-up and 0.05 s for
  one code request. Whole answers of 130 to 260 tokens are faster all the same. Whether that trade is wanted is a decision
  for whoever merges it.
- **The first question is only half answered.** The recording shows both ways in which a long copy changes later work. But
  the pair does not show that later work was slow because of the copying: without the change four requests ran *faster*
  after the copying than before it (27.0 against 24.7, 28.7 against 27.4 tok/s), and the change gained more before the
  copying than after it. The drop from 29.1 to 27.0 tok/s in `rec-base` came in an order that also had four requests
  copying at once, which the pair left out for time. There was no boot without any copying. So what is proven is that the
  engine is faster, not that the loss after copying is gone.
- **The pair does not say which part gained what.** Four parts ran together. In the replay of the whole boot the kept
  experts of rejected drafts (E) save 1.2% of the misses and the counts by row (A, A2) 7.5% on top.

## Not measured

- C, 20, 24 and 30 drafts. The profiles are here (`copy20.json`, `copy24.json`, `copy30.json`).
- D, reading a copy's experts ahead: `exp/2026-12-28-copied-text-ahead`, unit tests passed on `dddc9e78422`, never run in an
  engine. In `rec-base` the source's routes name 64% of a copy's missing experts in layers 0 to 9 and 48% in 10 to 19; 83
  and 59% of the names are used. With these names the model above gives about 9% more tokens a second while copying, with
  only the names that prove right half the time 10%. Layers 20 to 39 have no routes for most of a prompt, and names from a
  token's earlier routes add nothing there.
- A and A2 by themselves, on top of the changes that other branches have: `exp/2026-12-28-pair-counts-by-row`.
- Anything on 64 KiB pages or on two Sparks. A and A2 act only with `pair_eviction` (one Spark). E acts wherever experts are
  read from a drive, so on two Sparks as well.
