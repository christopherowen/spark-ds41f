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
- B. how steps with copied rows enter the fit of the price of a row (`spec_decode/adaptive_verification.py`);
- C. the number of copied drafts a step: 15, 20, 24, 30 (`copy_drafts_max_drafts`).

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

## Runs

`client.py` has the requests, `arm.sh` one boot. Every boot asks for the same groups in the same order:

    one,four,ask1,copy1,copy4,four,one,eight,ask4

    ./arm.sh rec-base 3110838d417 15 one,four,ask1,copy1,copy4,four,one,eight,ask4 runs record

