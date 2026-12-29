# One Spark: know the next step's experts and tokens beforehand

- **Date:** 2026-12-29
- **Status:** replays. Each request's own use counts are built in `2026-12-29-own-use-counts`, the recorder for names while a layer waits in `2026-12-29-names-while-a-layer-waits`; neither has been booted. Open points: "Picking this up again" below
- **Base commit:** `46bd4894738` (`exp/2026-12-28-better-draft-choice`, for its replays); the recording runs candidate-91 r10 (`3110838d417`), shape `tp1`, 64 KiB pages, one request at a time
- **Builds on:** `2026-12-28-better-draft-choice` (what a better choice of drafts would give, and what serving alone cannot learn), `2026-12-28-read-two-layers-ahead` (reads ahead within a step),
  `2026-12-28-send-guesses-well` (the read-ahead that is built), `2026-12-28-experts-of-unverified-drafts` (the question for the next step's reads)

## Question

One Spark holds about a third of the experts and waits for about 50 missing ones in every decode step. How much of that can be avoided by knowing beforehand which drafts are right and which experts the
next rows use, with small models that are fitted offline on the drafter's and the model's hidden states? Four uses of the same knowledge:

- a) a better chance for each draft, so that fewer wrong ones are verified; and, new, a row that stops partway through the step once the model's own middle layers show that its draft is wrong,
- b) the experts of the next step's rows, read in the drive's idle time,
- c) the same names in the choice of what leaves memory,
- d) all of it together, because the gains overlap.

The drafter is neither trained nor changed, and no answer changes: a guess decides only what is read, kept or verified. **Whatever is fitted here is fitted offline**, and has to be fitted again for another checkpoint.

## Rule, written before any fit

- Every number of a fit is for prompts that the fit has not seen: three folds by prompt, prose and code apart, so a third is always held back.
- Limits of a policy are chosen on fold 0 and judged on folds 1 and 2.
- A change is judged by the replayed tokens per second against the engine as it is (its own confidence, its own look-ahead), over four first positions of each answer. There is no least gain: what gains by more than its error is worth a boot.
- What is built gets boots in the order without, with, with, without on one node, and is kept if both boots with it beat both without in decode with one request, nothing else gets slower beyond the spread, and every answer at temperature 0 is the same.
- A stopped row counts as rejected. A right row that is stopped by mistake costs speed only.

## Recording

`record.sh` starts r10 with `route_log.patch` in a container of its own and runs `client.py`. One token of each step is kept, so every position of a text shows the seven drafts that the engine would make there.
For every position: the drafts and their confidences, the drafter's state behind each, the model's last state, the routes of all 40 layers for each row that runs (a draft runs down to a survival of 0.01), the missing experts, and, new,
**the router inputs of all 40 layers** for each row. 3.3 MB a position. The patch only measures; it is not applied on this branch.

```bash
experiments/2026-12-29-know-the-next-step/record.sh all-1 ~/know-the-next-step-out 52
```

Runs:

- `failed-1`, 00:02 UTC: the engine stopped during its start. The recorder took the layer's input in its packed form. Fixed, and tested since with `test_route_log.py` before a boot.
- `all-1`, 00:04 UTC: the recording. All 64 planned prompts and 4 of the 84 extra ones, 8,459 positions. It ended early, at 00:32 instead of 00:57 UTC: a trial of the fit scripts on the same node took 1.4 GB while the
  engine left 4.4 GB free, 2.8 GB were free when the engine stopped, and its memory guard acts at 3 GiB. The guard kept no evidence, so this cause is inferred from the times. The unfinished 69th answer is left out.

The second recording is only judged on, never fitted on: `record.sh judged-1 ~/know-the-next-step-out 14 judged.py`. In it one draft row that is never kept goes without the experts that are not in memory, from one layer on, to measure how far ahead the model
can be run on what is there. Three answers are asked twice, with that row whole and without, to show that nothing changes.

## The replay

`sim.py` joins the two replays of 2026-12-28: the slot pool with its real scores and victims, and the drive and layer times of the look-ahead's replay with the constants fitted there on r10. New in it: a named expert takes a slot when its
read is queued, names can come from before the step and be meant for the next one, a row can stop after any layer, and expected uses can count in the choice of victims. The experts of rejected drafts stay in memory, as in the present stack.
`walk.py` takes an answer through it. A step whose drafts are cut at a survival of 0.3 and that has no reads ahead is the plainest case.

Two eviction rules can be replayed: that of r10 (`STACK=0`) and that of the stack (`STACK=1`, `exp/2026-12-29-one-eviction-rule`: pairs counted by row and request, what the latest step used goes last, the newer half of the slots is
spared only while a step uses less than 0.3 of them, and what 75% of the recent prompts used weighs at least 1/6 in an answer). Each table names its rule. `MANY=4` runs four answers at once.

## Results

All of it is **replayed** unless it says otherwise: 68 short answers to cold prompts (36 prose, 32 code), one request, 144.0 ms and 2.86 tokens a step, 19.8 tokens a second on r10's rule. Gains are against the engine as it is: its own confidence with a cut at
0.3 and its own look-ahead. Conversations are apart: a prompt that is judged was never fitted on, but every conversation here is a single turn, so later turns, other languages and long contexts are judged on the second recording only. Most steps here are among
the first 32 of an answer, so tables by step number say more about long answers than the totals do.

Checks: a layer's own router gives 99.96% of its recorded routes; the model's token is its first choice in 100% of the positions; the same fits on random numbers gain nothing. Not explained: a draft is the drafter's own first choice in only 83, 79, 70, 63, 58, 53
and 50% of the cases, by its place.

### a) The chance of a draft

**The drafter's confidence already holds what the hidden states know.** AUC over drafts 1 to 5, on prompts not fitted on: the confidence alone 0.8957; fitted by place 0.8995; with the drafter's and the model's certainty 0.9000; six nets on the drafter's
and the model's last states 0.8994 to 0.9002. In tokens a second none of them gains. What would reopen it: a source from outside these states, or a much larger recording, since 8,444 positions are few for 5,120 numbers.

A row that turns out wrong could stop on the way. With perfect knowledge, all wrong rows ended: +13.3% before the step, +9.1 after layer 5, +7.3 after 10, +5.5 after 15, +3.9 after 20, +2.3 after 25, +1.6 after 30, +0.7 after 35. What the model shows while it
runs is in the draft's **own** row (a linear score of its router input, 10 KiB a layer): AUC 0.9026 at layer 2, 0.9065 at 8, 0.9165 at 16, 0.9228 at 20, 0.9496 at 32. The row before it shows nothing new until layer 30.

| rows stopped partway (r10's rule) | gain on folds 1 and 2 |
| --- | --- |
| after one layer, by layer | +0.21% (8) to +0.49% (16) |
| after layers 8 and 16 | +0.55% |
| after 14 and 20; 8, 14, 20; 8, 12, 16, 20 | +0.47%, +0.48%, +0.52% |
| rows weighed anew at every layer against the experts that only they miss | +0.34% |
| only another cut before the step (0.25) | +0.2 to +0.4% |

### b) Names of experts

Named **before the step** from the hidden states: of the missing experts 5% are named and 43% of the names are right, from a chance of 0.3; the replay loses 0.1%. For the step after: +0.2%.

Named **within the step**, by the look-ahead. The engine scores the next layer with that layer's router on this layer's input. Fitted offline on top: a linear map from the same input, of rank 64 (`nearer.py`), 26 MiB for each distance, two products a layer and row.
A row's experts among the first six names: one layer ahead 0.781 -> 0.805, two ahead 0.730 -> 0.759.

| look-ahead (r10's rule) | one request | four requests |
| --- | --- | --- |
| none | -9.5% | -6.7% |
| one ahead, fitted, from a chance of 0.1 | +1.0% | +0.5% |
| two ahead, not fitted | +0.6% | |
| two ahead, fitted, one name waiting | **+1.3%** | **+0.55%** |
| three ahead, not fitted | -0.4% | |

What limits it (`limits.py`), two layers ahead:

| | one request | drive twice as fast | four requests |
| --- | --- | --- | --- |
| the fitted names without the wrong ones | +5.5% | +1.7% | +3.6% |
| none forgotten, the wrong ones still read | +13.8% | +6.0% | +5.7% |
| exact names | +15.5% | +6.0% | +5.8% |
| every expert in memory | +50.9% | +14.3% | |

The names are the limit, above all the forgotten ones. With exact names the drive is next. With four requests the drive is busy nearly all the time (8 of 473 ms idle), so there fewer missing experts help and earlier names do not.

**Other inputs do not find the forgotten ones** (`nearer_try.py`, layers 2, 6, 10 and 14; stopped there): the experts that the layer has just chosen, the input of the layer before, and nets with a hidden layer add nothing to the linear map, but for the input of the
layer before at layer 14 (0.663 -> 0.683). GPU faults of another container fell into the time of this run; its figures agree with `partial.py`, which ran after them, to within 0.012.

**What the guess lacks is the next layer's attention, not the missing experts.** Every expert's output was calculated from the checkpoint for every recorded row (`partial.py`, layers 2, 10 and 14). A row's experts among the first six: today 0.698, fitted 0.752,
with the known part of the layer's sum and a fit of its own 0.749, and with the whole sum, none missing, 0.749 as well. So the next router on the partial sum is closed. After the next layer's attention on the partial result it is 0.991, and 0.968 for rows with a
missing expert. This last pair is **estimated**: the missing expert's direct share is taken from the true input, and how attention reacts to its absence is left out.

Over all 39 layers (`partial.py names all after`, estimated in the same way): today 0.781, after attention 0.992; rows with a missing expert 0.766 and 0.971. Of the missing experts, from a chance of 0.3, 96% are named and 92% of the names are right; today's
look-ahead names 46%, and 64% of its names are right.

**Running ahead while a layer waits** (stack's rule): the GPU runs the next layer on what is in memory, only for its names. A what-if with made-up errors: with 100, 98, 95 and 90% of the names right +3.7, +3.1, +2.6 and +1.9% for one layer and +4.2, +3.5, +2.7 and +1.7%
for two; more than two add at most 0.1. The fitted look-ahead alone is at +1.3% there. With 95% right and 0.1, 0.3 and 0.6 ms on top of each layer that is run ahead: +2.7, +2.5 and +2.3%. The run is only started if it ends before the reads do, so no case is
replayed in which it holds up the layer that waits. The replay with the estimated names themselves (`gains.py after`) was stopped before its first figure.

### c) What leaves memory

Expected uses in the next 32 tokens, added to an expert's score when victims are chosen (`soon.py`). "Counts" are what serving can count itself: uses with half-lives of 8 and 64 tokens, the last row, how common the expert is in other prompts; a small net fitted offline makes a chance of them.

| | r10's rule | stack's rule | steps 1-12, 13-32, later (stack's rule) | stack's rule, four requests |
| --- | --- | --- | --- | --- |
| the rule itself | 0 | +2.1% | | |
| counts | +3.8% | **+2.0%** | +4.2, +1.3, +0.4 | **+11.7%** |
| with the hidden states too | +2.0% | +0.7% | -1.7, +1.1, +3.2 | **+17.4%** |
| the rows named before the step | +0.3% | | | |
| counts and the fitted look-ahead, two ahead | | **+3.25%** | +5.6, +2.6, +1.5 | +12.4% |

The figures for four requests are from answers that take turns, each about 125 tokens long. When four start together they are +7.6% for the counts and +12.4% with the hidden states, and not only at the start: +7.0, +8.3, +6.5% and +9.8, +15.1, +9.2% by step number.
A first run of `soon.py` used the routes of the row that was still to come; it was repeated without them, and the figures hardly changed.

**The counts for one request need fitted numbers.** Without a fit (`free.py`) they lose 3.0 to 5.1% with one request, also when they start from the prompt's own last rows (-3.3 against -3.0% from nothing). A logistic with four to seven weights (`small.py`) loses 0.8 to 2.4%.
Only the small net with a table of how common each expert is in other answers gains.

**Several requests: each needs its own use counts. Nothing fitted.** The pool has one use score for all texts and multiplies it with the mean of the requests' pair weights, which mixes one text's uses with another text's pairs. With each request's own uses times its
own pair weights, added up, in place of the shared score (`sim.weigh_pairs`, `gains.py own` and `several`; stack's rule, uses halved every 48 rows, factor 0.5):

| requests | gain | steps 1-12, 13-32, later | with the fitted look-ahead too |
| --- | --- | --- | --- |
| one | -0.3% | -1.9, +0.0, +1.1 | |
| two, together | +3.6% | +1.3, +3.9, +6.8 | +4.4% |
| three, together | +5.9% | +3.9, +7.4, +7.5 | +6.6% |
| four, together | +6.9% (halved every 16 rows: **+7.3%**) | +5.6, +8.2, +6.5 | +7.7% (every 16) |
| four, taking turns | +4.3% (every 16: +4.7%) | +4.7, +3.5, +4.7 | +4.8% |

It is not delicate: factors of 0.2 to 3 and half-lives of 4 to 128 rows give +5.8 to +7.3% with four. But the shared score has to go: with a tenth of it left the gain is +3.4%, with three tenths +1.9%.

With guesses from the hidden states, fitted offline, two, three and four requests are at +8.2, +11.4 and +12.4%, and four that take turns at +16.9%. That form is a matrix of 20,480 x 15,360, 600 MiB. Cut to rank 64 (4.4 MiB) with a logistic it gives +8.5% for four; ranks between are not tried.

What these replays do not show: the time of the **next prompt** (only decode is priced), requests that join one that already runs alone, and long prompts beside several answers (one prompt of the 68 is long).

### d) Where the time of one request goes, and what is left (today's step time)

Replayed with the step time of candidate-91 r18 (`STEP=0.557`, `DRIVE=1`, stack's rule): 112.6 ms a step, 25.40 tokens a second; with every expert in memory 53.1 ms. A step reads 1,062 MiB: 657 for experts that were not named, 311 for guesses that are used,
95 for guesses that are not. **Oracles** (`oracle`, `limits`, `reads`, `victims`), each alone:

| | gain |
| --- | --- |
| true names one, two, eight layers ahead, at every layer | +11.4, +15.9, +15.5% |
| true names two ahead, but only while a layer waits | +4.8% |
| no unused guesses; no wrong drafts; all right drafts | +1.7, +7.1, +10.5% |
| victims by the next use, over all steps; only within this answer | +27.0, +10.3% |
| true names two ahead and victims by the next use, all steps; within this answer | +50.2, +28.6% |
| 100, 300, 600 more slots | +1.6, +4.8, +9.7% |
| a drive that reads 1.25 times as fast, one and four requests | +16.1, +23.5% |

**Names that only protect from eviction** (`guard`): true names 2 layers, 8 layers, one step, two and four steps ahead give 0.0, +0.1, +0.6, +1.3 and +2.3%. An expert is hardly ever evicted just before its use. Closed.

**Doubtful names** (`guard`), two layers ahead at every layer: with 95 and 90% of the names right 0.0 and -3.2% if the wrong ones are read, +15.6 and +15.2% if they are left out.

**The coming routers on this layer's input, read only where they are sure** (`sure`; the chance comes from the margin to the sixth place and the layer, fitted on other prompts, which only turns a margin into a chance). A row's experts among the first six: 0.781 one layer
ahead, 0.730 two ahead. Real names, real errors, read in the order in which they become known; the time of the further router (0.010 ms a layer) is not taken off:

| read from a chance of | missing ones named / right, one ahead | gain | missing ones named / right, two ahead | gain |
| --- | --- | --- | --- | --- |
| 0.1 | 0.62 / 0.37 | +0.2% | 0.51 / 0.33 | +0.7% |
| 0.2 (one ahead: the engine) | 0.52 / 0.53 | 0 | 0.41 / 0.49 | +0.96% |
| 0.3 | 0.46 / 0.64 | -0.35% | 0.36 / 0.59 | **+0.97%** |
| 0.5 | 0.38 / 0.77 | -1.1% | 0.29 / 0.74 | +0.5% |
| 0.7 | 0.29 / 0.87 | -2.2% | 0.21 / 0.86 | -0.5% |
| 0.9 | | -4.1% | | -3.1% |
| only right ones, from 0.02 (oracle) | | +5.4% | | +9.4% |

At most two names wait up to 0.3, any number from 0.5 on. A sure name is rare: what the guess lacks is the attention of the layers in between (0.781 of a row's experts without it, 0.992 with it, estimated). That attention can run early only while the GPU has nothing else to do.
With the estimated names after it, only while a layer waits (`after`): +1.95%; +1.4% if each run holds the layer up by 0.3 ms.

**What past answers used** (`past`; the judged answer is never among them; weight x 10 rows, one request): one count for all past answers loses, -1.7 to -8.8%. By likeness to the prompt: 10, 30 and 67 past answers +0.1, +0.3 and +0.5%; only past answers of the other
kind of text -0.9%. This answer's own shares, known beforehand, would give +5.1%. The questions alternate between prose and code; another order was not run. Closed.

**Pair weights over about ten steps** (`stay 0.9`): +0.74% with one request. Whether it adds to the rest is not replayed yet.

**Experts of fewer bytes** (`pack`, the proven branch's rule). On the drive: the read is shorter, and the expert is used a delay after its last byte arrives, beside the other reads; the time that unpacking itself takes on the GPU or the CPU is not in it. In memory: so many more slots, with kernels as fast as today's.

| smaller by | 5% | 10% | 15% | 20% |
| --- | --- | --- | --- | --- |
| one request, on the drive, delay 0 | +3.6% | +7.4% | +11.4% | +15.7% |
| delay 0.1 ms | +2.0% | +5.7% | +9.6% | +13.4% |
| delay 0.3 ms | -1.0% | +2.7% | +6.3% | +9.9% |
| one request, in memory only | +4.7% | +10.1% | +16.0% | +22.8% |
| one request, both | +8.4% | +17.6% | +27.6% | +38.3% |
| four requests, on the drive, delay 0 | +5.0% | +10.5% | +16.7% | +23.5% |
| delay 0.1 ms | +4.6% | +10.1% | +16.1% | +22.6% |
| delay 0.3 ms | +3.8% | +9.1% | +15.0% | +21.2% |
| four requests, in memory only | +9.4% | +21.7% | +37.1% | +55.7% |
| four requests, both | +14.9% | +34.2% | +58.7% | +88.3% |

The scales take 1 bit each in the slots already, so what is left to pack are the 4-bit weights.

### e) Own use counts and the first token of the next prompt (the proven branch's rule, `WINDOW=2 HELD=0`)

A prompt step finds fewer of its experts after answers whose own counts chose the victims. "Missing" is for each prompt; 1.44 ms of the drive each.

| | decode | missing before the first token |
| --- | --- | --- |
| four requests, today | | 440 |
| own uses, halved every 24 rows | +5.1% | 561 |
| the same, what most prompts use counts at least 0.01, 0.02, 0.04 | +4.7, +4.25, +3.5% | 552, 542, 520 |
| the same, at least 0.1 and more | +1.2 to +1.4% | 407 to 419 |
| today's score with the next prompt's uses by how often prompts come, x 0.3, 1, 3 | -1.0, -2.5, -5.1% | 406, 378, 351 |
| two requests, own uses | +3.25% | 30.6% of the prompt's experts, today 24.9% |
| one request, the next prompt's uses x 0.3, 1, 3 | -1.3, -2.7, -5.0% | 548, 506, 470 (today 608) |

**Both together** (`meet`, four requests that take turns, so a prompt arrives while three answers run): own uses, and a least count for what most of the recent prompts used.

| | decode | missing before the first token | whole question (answers of about 95 tokens) |
| --- | --- | --- | --- |
| own uses alone | +5.1% | 561 | -1.1% |
| at least 0.07 from 75% of the prompts | +2.5% | 478 | +0.4% |
| at least 0.1 from 97% | +2.2% | 454 | +1.2% |
| at least 0.3 from 90% | +1.5% | 415 | +2.3% |
| at least 0.1 from 75%, halved every 16 steps since the last prompt | +2.6% | 493 | -0.2% |
| at least 0.3 from 75%, halved every 8 steps | +1.9% | 446 | +1.3% |

A hold that fades is on the same line as a constant one: the next prompt comes when an answer ends. Built is the form in which neither figure gets worse than today's 440: at least 0.3 from 90% of the prompts.

### f) The victims' rule on a whole recorded boot

Two boots of `2026-12-28-pair-counts-by-row` (`rec-base`, `rec-a2`): 33 groups of questions in their order, short and long prompts, copies, one, four and eight at once. No number of the rules below was chosen there, but for the fading form. Only experts are counted, no times (`other.py`).
The log does not say whose rows are whose. `split.py` works it out: a request has at least as many rows as tokens it got, and what is open beyond that is settled by the routes of layers 0 to 2, which hang mostly on the row's token. The rows stand in the order of the record before the step,
**not by seat**: in that order a row looks like its token (0.479, as with one request), by seat it does not (0.247). A first version took them by seat; its tables were made again and hardly changed.

- **Pair weights** (`pairs`): without them the reads cost 15 to 20% more on one Spark, on two 5.4% with one request and 8 to 9% with several. What 75% of the prompts used is held at a weight of 1/6; no other share or weight is better for both the first token and the answers (`price`).
- **Own use counts with a least count for what 90% of the prompts used** (`row`), the form built first: 12 to 13% more reads in the answers of four questions. After long prompts nearly every expert is one that most prompts use. Dropped.
- **Own use counts alone:** 1 to 6% more reads for short questions together, 9% fewer for four copies, 3% fewer for four long prompts.
- **Correction: every figure for four copies in this section is wrong for one Spark.** Their steps of 33 to 64 rows follow the prompt's rule there, and the replay ran them by the answer's. `other.py` has the limit now; new count: `wide-0.txt`, `wide-1.txt` (see HANDOFF.md of `exp/2026-12-29-back-to-the-copy`).
- **The common count fades as a request gets rows** (`ramp`, its prompt's rows among them): level or better in nearly every group. Halved every 192 rows: four copies -8.5%, four long prompts -1.2%, four and eight questions -0.5 to -0.7%, before the first token level but for four code questions (+0.3%).
  Checked on the 68 answers of the recording above (`gains.py fade`), where it was not chosen: decode +0.7% with four requests, taking turns or starting together, +0.2% with two; the whole question +0.4 and +0.1%; about 1% more experts before the first token. Built in `2026-12-29-own-use-counts`.

### g) Reads in the pause before a question (`idle`, one request, one Spark)

| list | decode | missing before the first token | whole question |
| --- | --- | --- | --- |
| none | | 608 | |
| today's: what half of the recent prompts used | -0.3% | 552 | +1.2% |
| **what 0.3 of them used, up to 64 a layer** | -0.8% | 487 | **+2.5%** |
| by the chance that 20 rows use it, from 0.3 | -3.7% | 441 | +1.0% |
| mean of share and chance, from 0.3 / from 0.4 | -2.2 / -1.2% | 457 / 493 | +1.95 / +1.97% |

### h) Tried and closed

- **More slots for the layers whose experts come back soon after they left** (`layers`): -0.1 to -0.6% in all twelve settings, one request. (`layers-4-no-window.txt`, four requests, -0.3 to -1.4%: the step number stood still there, so every expert that came back counted, however long it had been away.)
- **A token's own past** (`token_names.py`): the first six names from the rows that the same token had before hold 61% of a row's experts in layer 0, 45% in layers 1 to 3 and 27 to 35% above. They are mostly in memory already: with the look-ahead they add one point of the missing ones.
- **The first layers, in waiting time** (`first`): of a step of 108.6 ms, layers 0 to 3 wait 1.07, 1.59, 1.45 and 1.32 ms for the drive, the other 36 layers 50 ms. True names at the start of the step +2.0%, 4 ms before it +2.9%, 20 ms before it +4.1%. A token's own past, 4 ms before:
  +0.05% at best, +0.2% if the drafts are known 2 ms before.

### i) Two that add up, one request (`stay`)

| | decode | missing before the first token |
| --- | --- | --- |
| names two layers ahead as well, from a chance of 0.3 | +0.97% | 608, as today |
| pair weights that rest on about ten steps | +0.74% | 648 |
| both | +1.72% | 648 |

### j) Which drafts are right, told partway through the step (`verdict`, one request)

A what-if: at a layer the step learns of each draft whether it is right, correctly in the given share of the drafts, and drops the rows from the first wrong one on. `cut` is the chance from which a draft is made.

| told at layer | judged correctly | today's drafts (0.3, up to 5) | more drafts (0.1, up to 7) |
| --- | --- | --- | --- |
| never | | 0 | -4.5% |
| 0 | all | +6.8% | +10.7% |
| 10 | all | +4.7% | +5.9% |
| 20 | all | +2.9% | +2.0% |
| 10 | 95% | +1.9% (0.2, up to 5: +2.6%) | +2.3% |
| 20 | 95% | 0.0% | |
| 10 | 90% | -1.1% | |

So the verdict has to be nearly always right and come in the first half. A run ahead to the end on the experts in memory takes about 1.9 ms a layer, and a step leaves the GPU free for about 38 ms: it does not end by layer 10. The recorder of
`2026-12-29-names-while-a-layer-waits` measures how well such a run judges, and its time.

**Some drafts need no verdict** (`sure.py`; steps as the engine makes them, a row counts if its draft and all before it are right). By the drafter's own confidence alone, with a scale and a shift by place fitted offline on other prompts:

| rows with a chance of | share of all rows | right | share of the wrong rows |
| --- | --- | --- | --- |
| 0.98 and more | 22% (prose 13%, code 30%) | 99.9% | 0.1% |
| 0.90 and more | 37% (28%, 45%) | 98.2% | 2.5% |
| 0.80 and more | 48% (38%, 57%) | 95.3% | 8.3% |
| below 0.80 | 53% | 53% | 92% |

How the request's last drafts did adds nothing to that: AUC of a row 0.8354 with it, 0.8362 without.

### k) The drafts that are not verified, run behind the step (`wave`, one request): closed

The next step's true names would give +5.4% from layer 0 and +11.6% from layer 20 on. Running the drafts after the verified ones behind the step, on the experts in memory: +0.4% (one draft) and +0.8% (seven) if only right drafts ran, -0.05 to -0.7% with the drafts as they are.

### l) Counts carried into the next turn (`other.py turns`, several requests)

No recording has real second turns; the second half of an answer stands for one. Experts read, against today's rule:

| | 5,869 slots | another group between | 10,240 slots | another group between |
| --- | --- | --- | --- | --- |
| own uses, the new rows only | -0.5% | -0.5% | -0.3% | +0.9% |
| own uses, counts and rows carried | -4.1% | -2.0% | -1.1% | +0.7% |

To be decided on a recording with real turns. The loss in the last column is mostly in the prompts of four code questions (71 experts today, 82).

### m) Smaller experts on the drive (`packed`, 5,640 slots)

| smaller by | delay for each expert | one request | four requests |
| --- | --- | --- | --- |
| 7.5% | 0 / 0.05 / 0.1 / 0.2 ms | +5.5 / +4.5 / +3.8 / +2.2% | +7.7 / +7.5 / +7.3 / +6.8% |
| 8.6% | 0.2 / 0.3 ms | +3.0 / +1.7% | +8.0 / +7.6% |
| 4.6% | 0.1 ms | +1.75% | +4.2% |

The delay is the expert's, not the GPU's: what unpacking takes from running kernels is not in it.

## Commands

On the node, in the image, without network (`DATA` is the folder of the unpacked recording, `MODEL` the checkpoint):

```bash
python3 unpack.py all.pkl all.inputs client.json $MODEL $DATA && python3 layers.py all.inputs $DATA && python3 held.py
python3 ceiling.py; python3 belady.py                       # what perfect knowledge would give
python3 right.py nets.npz; python3 seen.py; python3 probe.py probe.npz nets.npz LAYERS   # a) before the step, and seen from each layer
python3 names.py names; python3 nearer.py names; python3 soon.py names                   # b) and c)
python3 nearer_try.py names; python3 partial.py names 2,10,14; python3 partial.py names all after
python3 limits.py names                                                                  # with DRIVE=2 or MANY=4 for the other columns
python3 gains.py base|chance|stop|weigh|names|nearer|evict probe.npz names               # STACK=0: r10's rule
python3 gains.py stack|ahead|after probe.npz names                                       # STACK=1: the stack's rule
python3 free.py names; python3 small.py names                                            # c) without a fit, and its smallest form
python3 gains.py counts probe.npz names [small-live-32,...]
MANY=4 JOIN=0 python3 gains.py own|several probe.npz names                               # every request's own uses; MANY requests, JOIN=1: they take turns
```

Added on 29 December, outputs in `runs/replays/`, not yet written up above; one Spark unless it says otherwise:

- **How sure a judge of the drafts has to be** (`verdict-1`, `verdict-4`, `layers-4`): every draft judged rightly at layer 0, 10 or 20 gives +6.8, +4.7 and +2.9% with one request. Right in 95% at layer 10: +1.9%; in 90%: -1.1%.
- **The drafter's own chance as a judge** (`sure-drafts`): from 0.98 up 22% of the rows, 99.9% right; from 0.90 37%, 98.2%; from 0.80 48%, 95.3%; below that 53%, about half right. How the last drafts did adds nothing (AUC 0.835 against 0.836).
- **Names two layers ahead, with what the router costs** (`two-1`, `two-own-4`, `two-10240-1`, `two-own-10240-4`): one request +0.87%; four on top of own uses at best +0.26%. Two Sparks: one request +0.4 to +0.6%, four lose 0.4 to 2.7%.
- **From which chance a draft runs** (`cut-2`, `cut-4`, `cut-10240-4`): two requests best from 0.6 (+1.9%), four from 0.7 (+8.2%), four on two Sparks 0.6 (+1.0%). The price of a row in the engine already does this, so it is no gain to add, but the older replays with several requests ran too many drafts (cut 0.3).
- **Reads in the pause, share or mean** (`pause-1`, `pause-1-shuffled`, `pause-10240`): share from 0.4, keep 0.2: +1.9 and +1.7% on one Spark with the prompts' reads (answers -0.4 and -0.3%), +0.29% on two (answers -0.06%).
- **Packed experts by measured visits** (`visits.py`, `packed_visits.py`, `packed-visits`, `visits-base`): counted on a recorded boot. All packed loses 2 to 3% with one request in prose; packed only from 3 missing experts on gives +1.2, +2.3, +3.2, +4.7, +5.6% (one prose, one code, four prose, four code, eight), and
  with files for only 10, 20 or 30 layers the gain shrinks almost evenly. An assumption covers visits with more than 12 missing: 60% of the gain with eight requests.

Each replay's output is in `runs/replays/`, the unfavourable ones too. The unpacked data and the fits are on the node of the recording, in `~/know-the-next-step-out/data`, the recording in `~/know-the-next-step-out/all-1`.

## Picking this up again

In this order.

### 1. Every request's own use counts (replayed: +7.3% with four requests; nothing fitted)

Build on the tip of the proven branch, on a branch of its own. If the eviction rule is not in it yet, take `1e68e7e569d` or later of `exp/2026-12-29-one-eviction-rule`, not `dd9dd25024d`: that one carries `5aff3c52cf7`, with which the thread that reads experts in idle times ends some minutes after the start. The rule itself is the same in both, so the replays stay valid. The change is in `expert_slots/cache.py` (`update_pair_gain`, `set_step_requests`, the Python form of the choice) and `_reader.c` (`update_pair_gain`, `pool_select_victims`).

For request s, layer l, expert e, when layer l has its routes in a decode step:

```
own[s,l,e]  = own[s,l,e] * 2^(-rows_s / 16) + (rows of s in this step that use e)
mine[l,e]   = 0.5 * sum over the step's requests of own[s,l,e] * w[s,l,e]
chance[l,e] = (0.05 * gain[l,e] + mine[l,e]) / 32.05, at most 1       with two or more requests in the step
            = (shared score + 0.05) * gain[l,e] / 32.05, at most 1    with one, as today
```

- `w[s,l,e]` is the pair weight of one request. `update_pair_gain` calculates it today (`weight` in `_reader.c`) and keeps only the mean, `gain`. The rest of the rule stays: distance to the layer, what the latest step used, the window, the least count of a layer.
- `mine[l]` holds until layer l runs again, like `gain[l]`. All rows count, those of rejected drafts too, as in the pair counts.
- **The shared score stays** for one request, for everything that a prompt step evicts, and for the checks of reads ahead. It is kept up to date all the time, so the step after the other requests end has it.
- **Always count, use from two on:** `own` is counted while a request runs alone as well, so a second one that joins finds the first one's counts.
- **Memory:** 40 x 384 x 4 bytes = 60 KiB for each request, and 60 KiB for `mine`. With all 64 seats at once 3.8 MiB, on the CPU.
- **Join and leave:** the seats of the pair counts serve here too. `set_step_requests` clears `pair_past[seat]` when a seat goes to a new request; clear `own[seat]` in the same place. A request that has ended is in no step, so its counts stop to matter at once, and its seat is
  cleared when it is given out again. Nothing has to be freed.
- A short prompt that runs like a decode step counts its rows. A long prompt does not yet; its last 256 rows go into the pair counts, and whether they should go into `own` is not known (for one request, starting from the prompt's rows did not help).
- **Open, and to be looked at first:** the floor for what most prompts use (`PROMPT_HELD_WEIGHT`) acts on `gain`, which hardly counts any more with several requests. So the next prompt may find fewer of its experts. The replay prices no prompts. Measure the prompt time
  after several answers, and if it is worse, put a floor under `mine` for the same experts.
- **Tests:** one request gives exactly today's victims; two requests with different experts keep both; the C and the Python form agree; a seat that is given out again starts at zero; 2 -> 1 -> 2 requests.
- **Boots:** without, with, with, without on one node; one, two and four requests; prompt time after them; answers at temperature 0 the same.
- **Replay:** `MANY=4 JOIN=0 STACK=1 python3 gains.py own probe.npz names`.

### 2. Names from the next layer's attention while a layer waits (what-if replay: +2.6 to +3.7%; the names are estimated)

First the recording that measures how many names are right, then the build if rows with a missing expert are at 95% or more. The recorder is written: `route_log.patch` lets one draft row that is never kept go without the experts that are not in memory, from one
layer on. **It has not run in an engine yet.** Its functions passed `test_route_log.py` on the GPU at `af25278e6a1`; the switch that lets the row run whole (a file `cache/route-log/whole`, set by `judged.py` for the first three answers) came after that and is untested,
so run the test first. If the engine does not start with it, the plain recorder of the first recording is the patch at `4910bf93bbc`; it gives everything but this measurement.

```bash
# on the node, in a clean checkout of this branch; the hold must name know-the-next-step, no container may run, and 110 GiB must be free. Nothing else on the node meanwhile. About 20 minutes.
experiments/2026-12-29-know-the-next-step/record.sh judged-1 ~/know-the-next-step-out 14 judged.py
# afterwards, in the image: "asked twice" must show the same token and the same state in every position
python3 unpack.py all.pkl all.inputs client.json $MODEL $DATA
```

`judged.py` also brings what the first recording lacks: five languages, talks of three turns, contexts of about 30,000 and 100,000 tokens, and four requests at once. They are for judging only. Still to be written: the comparison of the row's routes (`drop` in `steps.npz`) with those of
the same text position in the next step, by the number of layers since the first missing expert.

To be settled in the design:

- It must leave no trace. Which state the next layer's attention writes (KV, window rows, compressor) has not been looked at yet: either it writes to scratch, or the true run overwrites all of it, shown by a test that compares all state.
- It may only use time that is lost anyway: start it only if the expected wait is longer than its own time and a margin. How the gain falls when it holds up the waiting layer by 0.1, 0.3 and 0.6 ms is still to be replayed.
- Its names go behind the reads that the running layer needs and before the guesses two layers ahead. One or two layers are enough.
- Whether it needs graphs of its own, and their memory and start time.

### 3. The fitted guesses (offline fits; have to be fitted again for another checkpoint)

- The look-ahead's correction, one and two layers ahead: +1.3% with one request, +0.55% with four, 26 MiB for each distance (rank 64). Its time on the GPU is not measured; break-even is about 1.8 ms a step with one request.
- Expected uses from the hidden states, for several requests: a rank between 64 and full, on top of 1.
- Rows stopped after layers 8 and 16: +0.55% (r10's rule). What the KV cache and the drafter take from rows past the cut has to be read first.
- All parts together, with one and four requests, each part also alone, is not replayed on the stack's rule except for the pairs in the tables above.

## Cluster shapes

- **Acts on:** shapes whose experts do not all fit in memory: `tp1`, and to a smaller degree `tp2`.
- **Measured on:** `tp1` only, in replays of a recording on one node. No boot.
- **To test on the others:** the own use counts on `tp2`, where every rank has to choose the same victims, so the counts must come from the same routes on both. For the fits on `tp2`: the ranks must agree on which rows stop and on what leaves memory, so the names and the chance have to come from the same numbers on both. On three and four Sparks all experts are in memory; there a stopped
  row could save its row time only.
