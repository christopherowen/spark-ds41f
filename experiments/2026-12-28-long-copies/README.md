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
  (`expert_slots/copied_text.py`).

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

## Runs

`client.py` has the requests, `arm.sh` one boot. Every boot asks for the same groups in the same order:

    one,four,ask1,copy1,copy4,four,one,eight,ask4

    ./arm.sh rec-base 3110838d417 15 one,four,ask1,copy1,copy4,four,one,eight,ask4 runs record

