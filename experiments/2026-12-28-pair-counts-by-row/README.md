# One Spark: pair counts by row and request

- **Date:** 2026-12-28
- **Status:** four boots done with `f929ebe81e6`. Faster in nine of eleven groups; slower in the first token of code requests and with four
  requests that copy. The first has a fix here (`51e9076626d`, replays and unit tests only, no boot yet), the second is an older fault in the
  price of a draft, which is being fixed on its own. What the boots left open is explained below, with a change for each cause: changes 4 to 6 and
  the prompt's order of victims. They have run in **no engine yet, and no result of their unit tests is recorded here**.
- **Base commit:** `46ee1b2cb28` (`exp/2026-12-28-one-spark-decode`: candidate-91 r12, better guesses, the earlier first read, the experts of
  rejected drafts kept, the fix of the 96-row kernels)
- **Change:** `f929ebe81e6`, in `expert_slots` and one place in `model/model_state.py`. The reader's ABI goes from 13 to 14.
  1. `514f47bb1f7` and the two commits before it: the pairs are counted by row and request.
  2. `f929ebe81e6`: some weight stays on the experts that most prompts use, 1/32. **This is what the boots ran.**
  3. `51e9076626d`: that weight is 1/12.
  4. `5aff3c52cf7`: an idle engine reads its experts also after an answer that still had reads under way.
  5. `602feeb9b19`: the counts are halved after 8,192 rows instead of 4,096.
  6. `840ec68f5be`: the weight of 3 is 1/6.

  Each of the later ones has a branch that ends with it: `exp/2026-12-28-idle-reads-after-an-answer` (4), `exp/2026-12-28-pair-counts-8192-rows` (5),
  `exp/2026-12-28-prompt-experts-weight` (6). They build on each other in this order. This branch also holds `148876b9107`, a prompt's order of victims, which
  has its own branch and record: `experiments/2026-12-28-prompt-victims` on `exp/2026-12-28-prompt-victims`.

## Question

The slot pool counts which experts of a layer run together (`pair_eviction`), one step as one set. A step of a long copy, or of several
requests, then ties 60 to 90 experts together that have little to do with each other. Counted are now the rows: each with the 12 before it in
its own request, and the last 256 rows of a prompt. `experiments/2026-12-28-long-copies` (on `exp/2026-12-28-long-copies`) has the reasons,
the replays and a pair of boots on candidate-91 r10 with 4 KiB pages, where it ran together with two other changes: decode 3 to 7% faster in
seven of eight groups, the first token 9.5 and 2.8% slower in two. How much is it alone, on this base, and does work after a long copy still
run slower than before it?

## The first token

Replays of the two recorded boots of `2026-12-28-long-copies` (simulations: a copy of the pool's choice of slots fed with recorded routes, 5,212
slots). Missing experts of a request's first step / of a later step; "after" is after the copying. The tables are in `runs/replays.txt`.

| | warm-up | one request | one request, after | four | all missing experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| first recording, today's counts | 862 / 61.6 | 1,091 / 49.6 | 1,256 / 43.7 | 2,906 / 133.9 | 530,547 |
| counts by row | 941 / 59.1 | 1,256 / 45.0 | 1,254 / 41.2 | 2,850 / 116.4 | 491,976 |
| and some weight stays (**chosen**) | 759 / 60.4 | 1,059 / 46.8 | 1,188 / 41.7 | 2,828 / 116.4 | 491,261 |
| second recording, today's counts | 855 / 60.1 | 1,096 / 49.0 | 1,260 / 44.4 | 2,938 / 117.3 | 537,472 |
| counts by row | 933 / 57.5 | 1,262 / 44.4 | 1,244 / 42.2 | 2,886 / 102.9 | 492,515 |
| and some weight stays (**chosen**) | 764 / 58.7 | 1,064 / 46.1 | 1,179 / 42.6 | 2,864 / 102.9 | 491,720 |

- **Why it was slower:** with the counts by row an answer pushes out what other texts use, and with it what nearly every prompt uses.
- **Chosen:** an expert that at least 75% of the recent prompt steps used has a weight of at least 1/32, from the second prompt on, and the
  weights of ended texts are dropped when a step has only new requests. The pool knows these shares already, for the reads of an idle engine.
  The warm-up's prompts no longer count in them.
- **It is a trade:** in one request's answers a step misses 0.4 to 1.8 experts more than without it, and the first step 65 to 198 fewer.
  A larger weight (1/16 to 1) or a smaller share (25 to 60%) moves it further towards the first token; the sum is flat from 1/64 to 1/16.
- **Tried, worse in both:** halving the counts when a new prompt starts (504,731 in the first recording) or dividing them by eight (514,302).
  A prompt's own rows count from its first chunk on already.

## What counts as a gain

Written before the first boot. Boots on one node (64 KiB pages, 5,640 slots) in the order without, with, with, without, the same prompts in each:
the 44 requests of the `2026-12-28-one-spark-decode` runs, then a file copied by one request (twice) and by four at once, then the first eight
prompts in fours again. It stays if it is faster in both boots in some group and slower nowhere beyond the spread between equal
boots, with the same answers at temperature 0. The first token and decode are reported apart.

## Results

One node with 64 KiB pages, 5,640 slots, the image of candidate-91 r12, about 17 minutes a boot, in the order without-1, with-1, with-2, without-2. The
drive read 12.56 to 12.61 GB/s before every boot. All 58 answers are the same in all four boots. `runs/compare.txt` has the full tables.

Decode in tok/s, and experts read per 1,000 tokens:

| | without | with | change | experts read | change |
| --- | ---: | ---: | ---: | ---: | ---: |
| warm-up | 20.45, 20.44 | 21.09, 20.91 | +2.7% | 24,814 to 23,852 | -3.9% |
| one request, prose | 19.26, 19.31 | 19.77, 19.83 | +2.6% | 21,066 to 19,715 | -6.4% |
| one request, code | 23.59, 23.57 | 24.09, 24.15 | +2.3% | 22,421 to 21,600 | -3.7% |
| four, prose | 29.48, 28.97 | 30.48, 30.42 | +4.2% | 19,365 to 17,768 | -8.2% |
| four, code | 29.41, 28.95 | 31.92, 32.24 | +9.9% | 21,896 to 19,538 | -10.8% |
| prompts of 370 to 3,000 tokens | 19.36, 19.35 | 19.56, 19.53 | +1.0% | 24,855 to 23,795 | -4.3% |
| prompts of 28,000 tokens | 18.02, 18.01 | 18.23, 18.44 | +1.8% | 24,320 to 23,546 | -3.2% |
| one copies a file | 31.21, 31.24 | 35.77, 35.73 | +14.5% | 21,417 to 18,651 | -12.9% |
| **four copy a file** | 30.67, 30.60 | 29.06, 29.05 | **-5.2%** | 20,648 to 21,378 | +3.5% |
| four, prose, after copying | 29.17, 29.76 | 28.67, 29.17 | -1.8% | 19,204 to 19,959 | +3.9% |
| four, code, after copying | 28.93, 29.35 | 30.98, 31.27 | +6.8% | 21,373 to 19,751 | -7.6% |

First token in seconds:

| | without | with | change |
| --- | ---: | ---: | ---: |
| warm-up | 1.296, 1.295 | 1.154, 1.162 | -10.6% |
| one request, prose | 1.793, 1.796 | 1.762, 1.763 | -1.8% |
| **one request, code** | 1.523, 1.522 | 1.646, 1.643 | **+8.0%** |
| four, prose | 3.302, 3.266 | 3.159, 3.142 | -4.1% |
| four, code | 3.295, 3.356 | 3.194, 3.227 | -3.5% |
| prompts of 370 to 3,000 tokens | 7.703, 7.633 | 7.659, 7.611 | -0.4% |
| prompts of 28,000 tokens | 13.368, 13.364 | 13.345, 13.351 | -0.1% |
| one copies a file | 9.222, 9.301 | 9.118, 9.103 | -1.6% |
| **four copy a file** | 13.448, 13.464 | 13.953, 14.154 | **+4.4%** |
| four, prose, after copying | 4.621, 3.920 | 3.677, 3.637 | -14.4% (see below) |
| four, code, after copying | 3.349, 3.345 | 3.287, 3.383 | -0.4% |

All groups together took 842.2 and 842.4 s without the change, 820.1 and 818.7 s with it: -2.7%. Equal boots differ by at most 2% in decode; two
other equal boots on this node differed by 1.4% that evening. The reads differ by 2% at most and say the same.

**The -14.4% is too much.** In without-1 the idle engine did not read its experts before one of these two groups, a fault in the code before this change
(`5aff3c52cf7` has the fix; it struck in 3 of 56 pauses of the four boots). Against without-2 alone it is about -6.7%.

**By the rule above `f929ebe81e6` alone does not pass**, because two groups are slower in both boots.

## Why the first token of code requests came later

The boots do not record single experts, so this comes from replays (simulations) of the two recorded boots with 5,640 slots, put in the order of these boots:
the warm-up, then sixteen single requests, prose and code in turn (`runs/replays-code.txt`). There the last four code requests miss 851 experts in
their first step with the old counts and 932 with the change, +9.5%; the boots read 12.6% more there.

- **What is missing:** at the start of such a prompt the old counts hold 92 experts that only code prompts use and the new ones do not; the other way
  round it is 10. The prompt needs 74 of the 92.
- **Where:** in layers 20 to 39. Of the needed experts, 111 are there only with the old counts and 29 only with the new. In layers 0 to 19 it is even
  (56 and 58).
- **What took their places:** experts that prompts of neither kind use, 298 against 166. A quarter of them worked in the prose answer just before, a
  quarter in the code answer before that, half in neither.
- **Why the held weight did not help:** it goes to experts that 75% of the recent prompts used. Prose and code in turn use the code experts in half of them.
- **Why prose is spared:** a code answer uses much of what prose prompts need, a prose answer little of what only code prompts need. For prose the same count
  is 36 against 55, in favour of the change.

**Tried in the replays:** holding what 40% or 30% of the prompts used as well. That brings the code experts back, but costs the later steps more than
the first step saves. Holding the common experts more firmly is cheaper, because every prompt needs them. First step / later step:

| recording 1 (2) | prose | code | prose, 2nd half | code, 2nd half | all missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| old counts | 1,009 / 35.4 | 934 / 58.9 | 934 / 31.0 | 851 / 53.6 | 103,077 (102,958) |
| 1/32, as booted | 897 / 33.0 | 925 / 56.8 | 947 / 28.0 | 932 / 50.2 | 97,736 (97,361) |
| 1/16 | 817 / 33.5 | 836 / 57.7 | 833 / 28.5 | 824 / 51.4 | 97,364 (97,001) |
| **1/12, `51e9076626d`** | 797 / 33.6 | 815 / 58.0 | 800 / 28.7 | 804 / 51.6 | 97,240 (96,885) |
| 1/8 | 794 / 33.6 | 806 / 58.1 | 776 / 28.8 | 796 / 51.7 | 97,223 (96,817) |
| 1/16, and 1/64 from 40% on | 796 / 33.9 | 791 / 58.3 | 820 / 29.0 | 752 / 52.2 | 97,626 (97,371) |

In the whole recordings, with the copying and the four requests, 1/12 misses 0.1% more in all than 1/32. It is the largest of these weights at which none of
the groups in `runs/replays-code.txt` has more misses than with the old counts, in the first step or later; at 1/8 the later steps after the copying have. **It is a
trade:** single requests then keep a little less of their gain in decode, 2 to 3% more reads a step than at 1/32.

## Why four copying requests were slower

Not the choice of slots, but the number of drafts (`runs/copy-four.txt`). Nearly all copied drafts are right. Both boots without the change went on to 13.5
drafts a request and step, 34 to 35 tok/s; both with it stayed at 9.25, 28.7 tok/s. The price of a draft is fitted to the times of the steps before. The fit
leaves out steps above 1.5 s and, when all steps have the same number of rows, falls back to a price from other steps that is far too high for copied rows.
`experiments/2026-12-28-copy-price` on `exp/2026-12-28-copy-price-on-decode` has the cause and a simulation of it. At the same number of drafts the replays
miss 4% fewer experts with the change while requests copy (one and four together).

The first token of these four requests came 0.5 to 0.7 s later. That is the reads: before it the drive read 161.7 and 163.8 GB with the change and 155.6 GB
without, 340 to 460 experts, which take 0.45 to 0.6 s. The drafts have no part in it, all four first tokens come at the same moment. The first replays
missed it because they modelled the reads of a long prompt too simply. With the engine's own order (waves, what a layer may keep, the last 64 rows) they
show 8,365 to 8,671 experts, and 8,429 to 8,644 in the second recording. The cause is a prompt's order of victims, see `experiments/2026-12-28-prompt-victims`.

## Why four prose requests read more after copying

(Replays, like all that follows. `runs/replays-prompt-victims.txt`, its first table.) The counts are halved every 4,096 rows. By row, one copied file is thousands of rows, so
after it the pairs of the texts before have faded to almost nothing. The weight of the experts that most prompts use makes no difference here (1/32, 1/12,
1/8). With 8,192 rows (or 4,096 uses of one expert, which keeps the numbers in range), the recorded boot run twice in a row, missing experts of a later step in the first and the second run:

| | old counts | 4,096 rows | 8,192 rows |
| --- | ---: | ---: | ---: |
| four, prose, after copying | 83.0, 91.1 | 89.4, 103.0 | 79.6, 90.3 |
| four, code, after copying | 143.8, 188.3 | 131.7, 175.9 | 123.5, 163.6 |
| one request, prose, before copying | 30.0, 32.0 | 29.5, 30.3 | 27.7, 29.0 |
| one request, code, before copying | 52.1, 51.6 | 51.8, 52.2 | 48.8, 49.8 |
| **one copies a file** | 214.4, 208.9 | 201.3, 200.8 | **205.7**, 200.9 |
| sixteen single requests, prose; code | 36.2; 65.3 | 33.2; 64.8 | 33.2; 64.7 |

One copy gets 2% worse in the first run and stays level in the second. The first tokens have 0.6 and 1.4% more misses, all together there are 1.0 and 1.1%
fewer. With 1/6 instead of 1/12 the first token of code requests after copying is back as well (910 and 886 experts, from 1,011 and 989). Halving later than
after 8,192 rows gains nothing more in sum.

## What is left in decode of one request

`runs/replays-one-answer.txt`, both recordings alike. A step of one prose answer has 2.5 rows and misses 31 experts, of code 3.8 rows and 55. By where the answer has met them:

| | prose | code |
| --- | ---: | ---: |
| seen in this answer and evicted since | 3.8 | 8.0 |
| only in its prompt | 0.6 | 1.3 |
| only in earlier texts | 25.7 | 44.2 |
| never | 1.1 | 1.0 |
| **together** | 31.2 | 54.5 |
| best possible choice of 5,640 slots, knowing every later step | 19.8 | 34.4 |

- What is missing is new to the answer. Evicting less within the answer can save 4 of 31.
- Even with full knowledge of the future 20 of the 31 stay: they are a matter of the number of slots (15.6 with 6,200).
- **The best idea:** the drive has idle time in a decode step. Reading experts beside each step, those with the highest uses times pair weight that are not in memory,
  costs no waiting if they take the drive's idle time and the least valuable slots:

| read beside each step | prose, missing | code, missing | first token, prose / code |
| ---: | ---: | ---: | ---: |
| 0 | 30.9, 30.8 | 54.5, 55.2 | 787 / 800 |
| 8 | 28.8, 28.7 | 52.0, 52.7 | 795 / 816 |
| 16 | 27.3, 27.1 | 49.9, 50.6 | 806 / 846 |
| 32 | 24.8, 24.6 | 45.5, 46.3 | 854 / 941 |

  At 1.12 ms for each missing expert, 16 a step would be 4 ms of a prose step and 5 ms of a code step, **before its own cost**, which a replay does not show: only 6% of these
  reads are used in the next step and 26% within eight, and they take memory bandwidth from the kernels. It needs a boot.

## Cluster shapes

| Change | Needs | Acts on | Measured on | To test on the others |
| --- | --- | --- | --- | --- |
| 1 to 3, 5, 6: the pair counts | expert slots and `pair_eviction` | one Spark | one: four boots of 1 and 2; replays of 3, 5, 6 | two Sparks, with `pair_eviction` on (off in their profiles today) |
| 4: an idle engine's reads | expert slots | one and two | nothing; found in the boots of one | two: that a pause after an answer is followed by reads (`idle_reads` of the pool grows) |

Three and four Sparks hold all experts in memory and have no slots: nothing here acts there.

**Two Sparks, a simulation:** the routes recorded on one Spark, with 10,240 slots. Missing experts of the first step / each later step, recording 1, with
the choice of victims in prompts as it is today:

| | without `pair_eviction` | with it, changes 1 to 6 |
| --- | ---: | ---: |
| one request, prose, before copying | 226 / 9.8 | 234 / 9.2 |
| one request, code, before copying | 208 / 14.3 | 217 / 13.3 |
| four, prose, after copying | 1,181 / 37.7 | 1,195 / 19.0 |
| four, code, before copying | 571 / 38.7 | **941** / 23.9 |
| one copies a file | 1,943 / 29.5 | 1,890 / 26.6 |
| four copy a file | 4,833 / 79.4 | 4,741 / 77.0 |
| all groups, all missing | 106,402 | 94,493 (-11%) |

So it is worth a boot there: later steps miss 16% fewer in all. What to watch is the first token of four short prompts at once, which misses more (prose 448 to 587).

What two Sparks need for a test: `pair_eviction: true` in `expert_offload` of the profile. Then without, with, with, without, on one pair of nodes, with the requests used here. The counts
come from the routes, which are the same on both ranks; the slots can differ between them already.

## Unit tests

In the r12 image, with the packages of `f929ebe81e6`: 217 passed, 1 skipped. With `51e9076626d` the two groups beside the change: 158 passed, 1 skipped. The whole of
`tests/kernels/moe` and `tests/v1/spec_decode` has not run on either.

## What is still open

- Unit tests, then boots, of changes 4 to 6.
- A boot with `51e9076626d`: the first token of code requests should be back at 1.52 s or below.
- The same with the fix of the draft price: four copying requests should then be faster than without the change.

## Commands

    ./turn.sh OUT "HOLDER" f929ebe81e6 "without-1 46ee1b2cb28" "with-1 f929ebe81e6" "with-2 f929ebe81e6" "without-2 46ee1b2cb28"
    ./compare.py OUT without-1 with-1 with-2 without-2
