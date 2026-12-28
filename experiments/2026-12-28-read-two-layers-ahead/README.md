# Naming missing experts two layers early

**Result: the rule is met, but not by reading further ahead.** On the test prompts the replay makes a step with one
request 6.7% shorter with guesses that need no fitted correction (125.8 ms against 134.9). 6.4 of those points come from
the next layer: from sending its guesses at the right moments and from naming its experts better. Layers two and three
ahead add 0.3 points. The design below therefore covers the next layer only. Nothing in `packages/` changed and nothing
has been measured in a changed engine: every gain here is a replay.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`, 5,472 slots). One Spark, one request at a time.

## Question

One Spark holds about a third of the experts and reads the others from its drive. A layer knows its experts only when its
router has run, so the GPU and the drive largely take turns: with one request the drive moves about 1.1 GB per step, which
is 8 of its 13 GB/s. Today each layer's router input also goes through the next layer's router
(`RouterLookaheadPredictor`), and the drive starts on what that names. How many of the missing experts can be named two or
three layers early, how often is such a guess right, and how much shorter would a step get?

## Guessers

The state is the router input of layer `L`. For the layers `L+1`, `L+2` and `L+3`:

- **a** the later layer's router on that state, scaled by the ratio of the two layers' norm weights, as today;
- **b** the same, plus a correction per expert learned while serving from its earlier errors (a moving average, rate 0.3);
- **c** the same, plus a small linear correction fitted offline on recorded prompts. **This one is fitted.** It would change
  which experts are read early, never the drafter or an output. **cb** is c with b's average on top.

The chance that a guess is right (from its rank, its distance to the sixth place and the layer) was fitted on the recorded
fit prompts for all four. An engine would learn it while serving, as it does today per rank.

## Rule, written before the recordings

The first six prose and six code prompts, and the prompts of ordinary text, fit whatever a guesser needs. The last six of
each kind test it.

Build it only if, on the test prompts, the replay makes a step with one request at least 3% shorter than with today's
reads one layer ahead, prose and code together. The replay counts only if it gives today's step time within 5%. Reported
beside it: how many of the roughly 52 missing experts of a step arrive before their layer needs them beyond today's. About
20 more is what the larger goal for one Spark needs.

## Recording

`route_log.patch` on r10's `spark_ds41`, mounted over r7's image (which differs from r10's only in `spark_ds41`); `arm.sh`
checks that the hash of the running file is the patched one. sp6, 2026-12-28, `client.py`: the 24 prompts of 256 tokens,
then eight more questions and eight prompts of text and source for fitting.

| Run | What | Outcome |
|---|---|---|
| `off-1` | patched code, recording off | 28 requests |
| `log-1` | recording on | 44 requests, 3,601 steps used; of the 28 requests both runs made, 28 gave the same answer, on average 0.9% slower (-0.8 to 2.0%) |
| `off-2` | recording off | stopped by hand during the start, before any request, to free the node |

The recording (9.1 GB) stays on sp6 as `~/read-ahead-runs/log-1.pkl`, sha256
`c88d32aec9e82c24e0489b50b3e607004e627c64eb2eaa524132632f5866939f`. Memory available at the end of a run was 4.3 to
4.4 GiB. The recorded states are what they should be: a layer's own router gives the recorded routes for every row, and
the scaled router gives 99.8% of the engine's own guesses.

## How well the experts can be named

Test prompts. "Missing" is an expert the layer uses that is not in memory when the guess is made. A guess counts from the
given chance upwards.

| Layers ahead | Missing per step | Guesser | Named / right, chance 0.5 and up | Named / right, chance 0.3 and up |
|---|---|---|---|---|
| 1 | 48.8 | a | 35% / 79% | 48% / 60% |
| | | b | 39% / 79% | 52% / 60% |
| | | c (fitted) | 42% / 82% | 55% / 65% |
| | | cb (fitted) | 45% / 81% | 58% / 65% |
| 2 | 47.0 | a | 26% / 74% | 36% / 57% |
| | | b | 29% / 77% | 40% / 58% |
| | | c (fitted) | 31% / 81% | 43% / 63% |
| | | cb (fitted) | 35% / 80% | 47% / 61% |
| 3 | 45.6 | a | 20% / 70% | 28% / 54% |
| | | b | 23% / 74% | 32% / 56% |
| | | c (fitted) | 26% / 80% | 35% / 63% |
| | | cb (fitted) | 28% / 79% | 40% / 60% |

How often a named expert that is not in memory is right, by its rank in the guess for a row:

| Layers ahead | Guesser | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | a | 86% | 70% | 55% | 41% | 30% | 20% | 13% | 8% |
| 1 | b | 93% | 83% | 69% | 54% | 39% | 26% | 16% | 10% |
| 1 | cb | 98% | 93% | 82% | 68% | 51% | 34% | 19% | 12% |
| 2 | a | 78% | 56% | 39% | 27% | 19% | 13% | 9% | 7% |
| 2 | b | 89% | 74% | 56% | 42% | 29% | 20% | 13% | 9% |
| 2 | cb | 96% | 88% | 73% | 57% | 41% | 27% | 17% | 11% |
| 3 | a | 68% | 44% | 30% | 20% | 14% | 10% | 7% | 5% |
| 3 | b | 83% | 64% | 47% | 33% | 23% | 15% | 11% | 7% |
| 3 | cb | 94% | 83% | 67% | 50% | 35% | 23% | 15% | 10% |

By layer, guesser b, named / right from chance 0.5 (c and the other limits are in `runs/analysis/guess.txt`):

| Layers | 1 ahead | 2 ahead | 3 ahead |
|---|---|---|---|
| 0–7 | 21% / 85% | 15% / 86% | 12% / 87% |
| 8–15 | 32% / 80% | 23% / 80% | 16% / 78% |
| 16–23 | 43% / 76% | 32% / 74% | 25% / 70% |
| 24–31 | 49% / 78% | 36% / 74% | 29% / 71% |
| 32–39 | 50% / 81% | 36% / 77% | 29% / 75% |

The states alone say much about routes two and three layers on. The hard part is that the easy experts are already in
memory: what is missing are the rare ones.

## The replay

`replay.py` runs each recorded step again with one drive, one GPU and one CPU thread. Its constants come from the fit
prompts. Policies choose their limits on the fit prompts too. On the test prompts:

| | Measured | Replayed |
|---|---|---|
| Step, ms | 133.9 | 134.7 (+0.6%; single requests 0.0 to +1.2%; correlation of steps 0.998) |
| Read per step, MiB | 1,014 | 1,006 |

Getting there took two things the engine does that the first version lacked, and both turned out to matter:

1. **Guesses go out at the worst moment.** At the start of a layer `poll_completed_bg` sends up to 16 MiB of guessed reads,
   after the routes are known and before the missing experts are asked for. The needed reads then queue behind guesses that
   are already out of date.
2. **Sending guesses holds up the GPU.** In a layer with nothing missing, `_submit_pre_synced_lookahead` runs before the
   layer's own work is launched. The CPU reaches the next layer 0.46 ms later when it sent a guess (0.91 against 0.45,
   10,957 and 21,807 layers), and the next routes come 0.37 ms later.

### Step times

Every row charges a wrong guess for the drive time and for the slot it holds (0.02 missing experts per slot and step,
`slot_price.py`), and the further routers for their GPU time (0.010 ms a layer for one, 0.015 for two, stacked on the
product the engine runs already, `router_cost.py`; another 0.010 is assumed for b's correction). "There" counts experts wholly in memory when their layer needs them,
plus the part already read of those still on their way, in experts.

| Reads ahead | Step, ms | Shorter | Prose / code | There | Wrong guesses |
|---|---|---|---|---|---|
| Today | 134.9 | | | 0.0 + 7.8 | 10.0 |
| No guesses at all | 142.9 | −5.9% | −5.6 / −6.4 | 0 | 0 |
| Today, sent well (both points above) | 130.6 | 3.2% | 2.9 / 3.5 | 0.0 + 7.8 | 10.0 |
| **Two ahead** beside today's guesses, a / b | 128.1 / 127.7 | 5.0 / 5.4% | b 5.2 / 5.7 | b 7.2 + 5.5 | b 16.5 |
| the same, fitted, c / cb | 126.8 / 126.6 | 6.0 / 6.1% | cb 5.8 / 6.5 | cb 7.9 + 5.7 | cb 16.4 |
| **Two and three ahead** beside today's, a / b | 128.1 / 127.6 | 5.0 / 5.4% | b 5.2 / 5.7 | b 8.1 + 5.2 | b 18.0 |
| the same, fitted, c / cb | 126.7 / 126.5 | 6.1 / 6.3% | cb 6.0 / 6.6 | cb 9.1 + 5.3 | cb 17.8 |
| **Next layer only**, named better, a / b | 127.0 / 126.3 | 5.8 / 6.4% | b 6.0 / 6.8 | b 3.1 + 8.5 | b 17.6 |
| the same, fitted, c / cb | 124.7 / 124.5 | 7.6 / 7.7% | cb 7.2 / 8.5 | cb 3.8 + 9.1 | cb 15.7 |
| Next layer named better, and two and three ahead, b | 125.8 | 6.7% | 6.3 / 7.2 | 7.4 + 6.5 | 17.0 |
| the same, fitted, cb | 123.7 | 8.3% | 7.6 / 9.1 | 8.5 + 6.9 | 15.4 |
| Perfect guesses, one ahead | 116.9 | 13.3% | 12.4 / 14.6 | 12.4 + 9.5 | 0 |
| Perfect guesses, up to two ahead | 113.5 | 15.9% | 14.6 / 17.5 | 22.9 + 6.1 | 0 |
| Perfect guesses, up to three ahead | 112.5 | 16.6% | 15.2 / 18.4 | 26.3 + 4.9 | 0 |

All rows from "Two ahead" down send guesses well and also while the CPU waits for the next routes, at most 8 MiB with the
drive. Perfect guesses sent only when the engine calls the reader today give 10.8, 12.3 and 12.6%.

What each part gives, guesser b, one after the other:

| | Shorter than today |
|---|---|
| Better names for the next layer (chance 0.2 and up), sent as today | −0.3% |
| and a layer's own work launched before guesses are sent | 1.8% |
| and nothing sent before the needed reads | 5.8% |
| and sent while the CPU waits, 8 MiB with the drive | 6.4% (single requests 5.1 to 7.3%) |
| and two and three layers ahead | 6.7% (5.0 to 7.4%) |

**Against the goal of 20 more experts hidden per step:** not reached. The engine had 1.1 experts wholly in memory in time
per step, the replay 0.0; the best plan without a fitted correction has 7.4, and counting parts 13.9 against 7.8, so about
6 more. Only perfect guesses would pass 20.

**Starting each missing expert when it has arrived**, instead of waiting for all of a layer's: 0.3% today, 0.2% on top of
the best plan, 0.1% with perfect guesses. The drive's last byte sets the time, not the work after it. Not worth building.

How much the 6.4% and 6.7% lean on the assumptions: 6.1 and 6.6% with a drive 15% slower, 6.6 and 6.8% with one 10%
faster, 5.0 and 5.3% if launching a layer took twice the measured 0.33 ms, 6.1 and 6.5% with a slot three times as dear.
If the further routers and the correction cost three times as much, looking further ahead loses (5.6%).

## The order of the reads

**How long needed reads wait behind guesses, from the recorded times.** A wrong guess was still on its way in 6.0 layers of
a step, 5.4 of them with an expert missing. The wait for W13 (matrices 1 and 3, the half a layer needs first) was then
0.49 ms longer by regression, about 2.6 ms a step or 2%. Without a model, medians for one, two and three missing experts:
1.08 and 1.37 ms, 2.09 and 2.37, 2.97 and 3.70, without and with a wrong guess on its way. A right guess on its way, in 12.8
layers of a step, is not lost time: the first adds 0.22 ms to the wait instead of the 0.91 a missing expert costs. Whether
its W2 half held up another expert's W13 half cannot be told from these times.

**Nearest layer first.** With the best plan for one to three layers ahead (6.7%): guesses in the order they were made 6.5%,
needed reads waiting their turn as well 2.6%. So needed reads must go first, worth 4 points; the order among guesses hardly
matters, because at most four wait at a time.

**How much may be with the drive** (same plan): 2 MiB 0.7%, 4 MiB 5.5%, 8 MiB 6.7%, 16 MiB 4.4%, 24 MiB 2.3%. Below
4 MiB the drive runs dry, above 8 MiB needed reads wait. The smaller limit only works if somebody sends the next piece at
once: with guesses sent only when the engine calls the reader, 8 MiB costs 2.0% and 16 is right.

**W13 of all guesses before any W2:** 0.1% better with today's guesses, 0.4 points worse with the best plan. A guess that is
only half there still makes its layer wait for the other half. Not worth building.

**Token-table rows and saved conversations** use the drive through queues of their own. `drive.py` on sp6, a 4 KiB read
beside 1 MiB reads:

| With the drive | Rate, MiB/ms | 4 KiB read, median / p95, ms |
|---|---|---|
| nothing | | 0.06 / 0.20 |
| 2 MiB | 5.6–6.0 | 0.21 / 0.68 |
| 4 MiB | 8.6–8.7 | 0.28 / 0.55 |
| 8 MiB | 9.6 | 0.62 / 1.0 |
| 16 MiB | 9.7 | 1.47 / 1.9 |
| 24 MiB | 9.7 | 2.34 / 2.7 |

So a small read does wait behind all that is with the drive, separate queue or not. The recording does not time the rows
themselves. What it shows: with nothing missing in layer 0, the way to layer 1's routes, which includes waiting for layer
1's rows, takes 0.50, 0.71 and 1.51 ms longer with one, two and three guesses sent (343, 199 and 33 steps); in layers
without rows one or two guesses cost 0.4. That leaves 0.1 to 0.3 ms, and about 1.1 ms in the 33 steps. Layer 14's rows are
read at the start of the step as well and show nothing (0.43 and 0.47). So the wait can grow when guesses are sent from
layer 0 on, by up to about 1.4 ms a step if 16 MiB are kept with the drive. The design keeps it below today's: 8 MiB instead of
16, and nothing while rows are being read. The drive itself gets little busier, 1,042 to 1,056 MiB a step instead of 1,006.

## Design, for the next layer only

Not built. Four changes, each to be measured on its own, in this order:

1. **Launch first, then send** (replay: 1.3%). In the branch of `_run_resident_first_decode_fast` without missing experts,
   `plan.run` moves before `_submit_pre_synced_lookahead`. The slots of the launched work are protected from eviction as
   today (`hit_prot`). To check: the launched work reads the expert-to-slot table while a guess takes over a slot of the
   same layer.
2. **Nothing between routes and needed reads** (1.9%; 3.2% with 1). At the start of a layer the reader collects what has
   arrived but sends nothing. Then: drop this layer's unsent guesses, ask for the missing experts, send new guesses.
3. **Better names** (2.6 points on top). Guesser b: after each layer the difference between its real and its guessed router
   scores, averaged over the rows, moves a correction per expert and layer by 0.3. The chance of a guess comes from its
   rank, its distance to the sixth place and the layer, learned while serving. Guesses go out from a chance of 0.2
   instead of 0.56 or 0.72, and only while fewer than two guesses wait to be sent. That number, not the chance, is what limits
   a layer: 17.6 wrong guesses a step instead of 10.0.
4. **Send while the CPU waits** (0.6 points). `synchronize()` before the routes becomes a wait in the reader that polls the
   event, without the GIL, and sends the next piece when there is room, with at most 8 MiB with the drive instead of 16.
   Only with this one does the limit go down.

Guesser c would add 1.3 points more. It is fitted offline and has to be fitted again for every checkpoint, so it is left
out. Two and three layers ahead are left out for their 0.3 points: they would need two more scaled routers of 157 MB each,
about 18 slots' worth of memory.

**Order on the drive,** first to last:

1. experts a layer waits for, W13 before W2, and the token-table rows of the running step;
2. a saved conversation being restored: its request cannot start without it, but running requests should not wait for it
   either, so it follows the needed reads, goes before every guess, and keeps at most 8 MiB with the drive;
3. guesses for the next layer (and further layers after them, should they ever be built);
4. reloading experts while nothing runs;
5. saving conversations.

Queues of their own do not give this order (see the table above). What is already with the drive cannot be reordered, so each
class has to hold back while an earlier one is waiting. While rows are being read (the token tables' demand flag) no new
guess is sent.

**Saving conversations.** Writes hold back while needed reads run (`g_expert_demand_active`), but guesses do not set that
flag. They should: one more bit in `sync_expert_demand_flag` while guessed reads are queued or under way. The writer holds back on
any value but zero, so it needs no change. With guesses under way most of the time the 50 ms limit then does the work: it
lets through one block of 256 tokens, at most 1 MiB, every 50 ms. That is at most 20 MiB/s, about 0.1 ms of drive time in
50, and up to 5,000 tokens' worth of conversation a second. One answer of 18 tokens/s fills a block every 14 s, so saving
keeps up with decoding. A prompt of 100,000 tokens would take about 20 s to save if the engine never paused.

**A wrong guess** loses its unsent part when its layer's routes are known; what is with the drive finishes and is wasted (11.7
experts' worth a step instead of 8.7). Its slot stays on probation, as today, and is the first to be reused. **Memory:** the
correction is 61 KB in all, and the guessed scores of a layer's rows are kept until the next layer has run. **Outputs** do not change: a
guess only decides what is read early.

## The first layers, read before the step starts

Between the last reads of a step and the first routes of the next (head, drafter, first layers) the drive has nothing to do for 11.4 ms (10.9 to 12.2 for 80% of the steps), time for about 8 experts. The first three layers with
experts miss 1.5, 1.7 and 1.3 of the 50.5 missing experts of a step. `first_layers.py` puts guesses for them into that gap, on top of the best plan for the next layer (126.3 ms). It draws the names at random with an assumed quality,
because no guesser for this place exists yet (`runs/analysis/first.txt`):

| Guesser | Missing experts named | Names that are right | First layer only | First 3 layers | First 3 layers, 5 ms of the gap |
|---|---:|---:|---:|---:|---:|
| perfect, the limit | 100% | 100% | 1.3% | 2.8% | 1.9% |
| as good as guesser b for the next layer | 59% | 49.5% | 0.8% | 1.6% | 1.0% |
| as good as guesser b three layers ahead | 32% | 56% | 0.5% | 1.1% | 0.8% |
| a token's own history | 23% | 23% | 0.3% | 0.6% | 0.3% |
| a token's own history, worse case | 15% | 15% | 0.2% | 0.3% | 0.2% |

So a table of what each token used before would give 0.2 to 0.6%, if it is as good as assumed here. More needs a guess from the state that enters the layers, which exists only after the embedding of the next tokens. It is not
built. If it is, it is a change of its own after the next-layer part.

## What failed or is not covered

- The first replay left out the two effects above. It gave today's step within 0.6% as well, because one fitted constant
  hid them, and it promised 3.9% for the plan that now gives 6.7%. Comparing single layers and bytes read showed the error
  (`check.py`): layers with a wrong guess on its way were replayed 0.1 to 0.7 ms too short. They now agree within 0.27 ms,
  and that constant has gone to zero.
- The first fit of c chose its chances on rows it had learned from. The tables use two halves, each guessed by a fit on the other.
- One recording on one node. Not covered: several requests at once, long conversations, 64 KiB pages, two Sparks.
- The replay assumes that a polling CPU costs nothing, and that sending later (change 1) delays the guesses by nothing.
- The last layers see only the end of a prompt, so c was fitted there on 9,536 rows instead of 24,896.

## Commands

```bash
bash experiments/2026-12-28-read-two-layers-ahead/arm.sh log-1 log-1 ~/read-ahead-runs
```

The analysis ran in r7's image without network, the experiment folder, the recording and the checkpoint mounted:
`guess.py RECORDING CLIENT.json MODEL OUT`, `replay.py OUT/guesses.pkl OUT/replay.json 19`, `check.py`, `slot_price.py`,
`router_cost.py`; `drive.py EXPERT_FILE ROW_FILE` ran on the host, read-only, with the engine stopped. Outputs are in `runs/`.
`first_layers.py guesses.pkl first.json 10` and `learned_from.py guesses.pkl learned-absent.json 10` need only a CPU and numpy, and ran on another machine.

The recordings are kept outside the repository: `log-1.pkl` (9,114,014,135 bytes, sha256 `c88d32aec9e82c24e0489b50b3e607004e627c64eb2eaa524132632f5866939f`) and `guesses.pkl` (301,018,456 bytes, sha256
`f646f79fe65511e91f4b5fbdae35e024a01a02e1aea9a3914c09b6238577f716`).

Not run yet, because they need a GPU, the checkpoint or torch: `guess.py ... all` with `learned_from.py` on its result, `fitted.py`, `online.py` and `rejected_experts.py`. With guesses learned from missing experts only,
as in the engine, `learned_from.py` gives 6.4% from a least chance of 0.2 on (`runs/analysis/learned-absent.txt`); this is the half to compare with.
