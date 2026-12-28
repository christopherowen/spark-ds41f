# Pricing a draft by the experts it adds

**Status: sized, 2026-12-28; not worth building.** In a replay, knowing the exact
number of missing experts of every draft gives about 2% more tokens per second with one request (1.7% or 2.1%, by the
baseline). The best guess that the engine could make gives 0.4% or 0.8%. The rule below asks for 2%. The replay missed one of its own two
checks, so these are estimates. Nothing in `packages/` changes.

Base commit: `ffd36541335` (`exp/2026-12-27-candidate-91`, r8). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`).

## Question

With one request, one Spark verifies a draft while its chance of being accepted is worth the price of a row. The price is
the same for every row, fitted while serving (`experiments/2026-12-26-draft-row-price`): about 0.4 of a step's fixed time,
or 366 MiB of reads. Rows differ in how many experts they need that are not in memory. If the engine knew or predicted that
number for each draft, how many more tokens per second would the same drafts give?

## What is known when the engine decides

`AdaptiveVerificationManager.get_num_tokens` sets the cutoff on the CPU, before the step. With one stream it admits every
draft, and the kernel that puts the drafts into the input marks those below the cutoff dead, on the GPU, with this step's
confidences.

- Known there: the draft tokens, their confidences, which experts are in memory (`expert_to_slot_gpu`), and anything the
  engine kept from earlier steps.
- Not known: which experts a row will use. A layer's router says so only when the row has reached that layer.

## Recordings

`route_log.patch` (measurement only, not applied on this branch) writes for every decode step the draft tokens, all
confidences, the cutoff and price, the live rows, and for each of the 40 layers the experts of each live row and those that
were missing. Two boots of the same 24 prompts, one at a time, 256 tokens each, temperature 0:

- `natural`: the engine as it is.
- `all`: every draft is verified, but one token of each step is kept. So every position of the text shows the drafts the
  engine would make there, and the experts of each. Any rule for choosing drafts can then be replayed over the same text.

```sh
experiments/2026-12-28-draft-price-by-experts/arm.sh natural OUTDIR
experiments/2026-12-28-draft-price-by-experts/arm.sh all OUTDIR
# replay, in the image, without a GPU; COST and SLOTS are optional
docker run --rm --network none --ulimit memlock=-1 --cap-add IPC_LOCK --security-opt seccomp=unconfined --cpus 18 \
    -e PYTHONPATH=/r/packages/spark_ds41 -v $PWD:/r:ro -v OUTDIR:/runs -w /r --entrypoint python3 \
    spark-ds41f:exp-candidate-91-r6 experiments/2026-12-28-draft-price-by-experts/replay.py /runs /runs/OUT.json [COST [SLOTS]]
```

Both ran on `spark-0013`, 4 KiB pages, with the r6 image and `spark_ds41` of r8 plus the patch. `runs/natural` and `runs/all`
hold their client results; the recordings stay on that node in `~/draft-price/runs`:

| | Bytes | SHA-256 |
| --- | ---: | --- |
| `natural.pkl` | 17,234,147 | `40081de364da66180661e0ca93f1d85afff2e4fd961635713322be12befb15b8` |
| `all.pkl` | 43,357,757 | `e3fc628b60c7563f5921ed2ae0ebc25584999964fe213ca697ea2d2e2b4a91ca` |

The recorder takes 0.4 ms a step. The first ten answers of `natural` ran at 17.19 (prose) and 20.83 tok/s (code), against
17.36 to 17.41 and 20.90 to 20.93 of two earlier boots of r7 without it, with the same text.

## Replay

`replay.py` walks each answer as the engine would: at a position it takes the drafts recorded there, applies a rule, runs
the experts of the chosen rows through this repository's own `GlobalExpertSlotPool`, and goes on after the last accepted
draft. So a draft that is accepted costs reads that the next step would need anyway, and a rule changes what is in memory
later. The time of a step comes from a fit over the recorded steps. The replay counts only if it reproduces `natural`:
tokens per step and missing experts per step within 5%.

## Rule, written before the recordings

The first six prose and six code prompts fit whatever a rule needs. The last six of each kind test it, prose and code
together, as tokens over time.

Build it only if a predictor that uses what is known at the decision gains at least 2% over today's price on the test
prompts, and at least 1% over the best flat price, which needs no experts at all. The gain with the true numbers is
reported as the most that any predictor could reach.

## Does the replay reproduce the engine?

- All 28 answers have the same text in both recordings. 2,650 of 2,669 natural steps show the same drafts as `all` at their
  position, and an accepted draft uses the same experts as its token does later as a first row (100.0%).
- Step time, 2,662 natural steps: 60.5 ms + 7.2 per row + 1.03 per missing expert, R2 0.989. It predicts 177.7 ms for the
  steps of `all`, measured 175.6. A fourth term changes little: 47.4 ms + 7.6 per row + 1.12 per missing expert + 0.47 per
  layer without one, R2 0.991.
- Tokens per step 2.529 in both, drafts per step 1.92 in the engine and 1.94 in the replay.
- **Missing experts per step: 50.3 in the engine, 55.7 in the replay. That is 10.7% apart, not within the 5% asked for, so
  the replay fails this check.** It has no read-ahead. The engine also found 17.6 experts per step in memory that it had
  guessed and read ahead. Counted as missing, those make 67.9, and then the replay is 18% too low. Why it lies between the
  two was not looked into.
- After seeing this, the time of a missing expert was lowered from 1.03 to 0.93 ms, so that the replayed answers take the
  engine's time (18.19 tok/s before, 19.02 after, 18.99 in the engine). The runs with other costs and fewer experts held,
  below, were added for the same reason. They test how much the answer depends on this; they do not repair the check.

## Results

(a) **Missing experts that a draft adds**, 2,700 steps, in the state that today's rule leaves:

| Row | Mean | Standard deviation | 10th, 50th, 90th percentile | Accepted | Rejected |
| --- | ---: | ---: | --- | ---: | ---: |
| first row | 20.0 | 16.5 | 7, 16, 37 | | |
| draft 1 | 18.5 | 14.8 | 6, 15, 35 | 18.1 | 19.4 |
| draft 2 | 18.0 | 13.9 | 6, 14, 35 | 17.5 | 18.5 |
| draft 3 | 18.5 | 13.5 | 6, 15, 36 | 17.4 | 19.1 |
| draft 4 | 19.7 | 13.9 | 6, 16, 39 | 17.6 | 20.3 |
| draft 5 | 20.1 | 13.6 | 6, 17, 38 | 17.2 | 20.7 |

The rows differ a lot, but not by position, and hardly between drafts that turn out right and wrong.

(b) to (d) **Tokens per second on the 12 test prompts**, each rule with the setting that was best on the prompts that fit.
There are two baselines. "Mean price" holds the engine's price at its mean while recording, 0.38. "Fitted price" lets the
replay fit it step by step, as the engine does; it is noisy and 0.4% slower. The rule's words, "today's price", mean the
second. The first was made the main one before any replay ran. The ranges, prose and code are against the mean price:

| Rule | Against fitted price | Against mean price | 90% range | Prose | Code |
| --- | ---: | ---: | --- | ---: | ---: |
| (b) the true number of missing experts | +2.1% | +1.7% | +1.0 to +2.4 | +1.8% | +1.6% |
| (c) mean per position | +0.3% | -0.2% | -0.6 to +0.3 | -0.3% | 0.0% |
| (c) missing per row of the last steps | +0.8% | +0.3% | -0.1 to +0.8 | +0.1% | +0.7% |
| (c) the experts this token had last time | +0.8% | +0.4% | -0.5 to +1.4 | +0.8% | -0.1% |
| (c) the same, by token and the one before | +0.7% | +0.3% | -0.4 to +1.3 | +0.3% | +0.3% |
| (c) all of these and the confidences | +0.7% | +0.3% | -0.4 to +1.0 | +0.4% | +0.1% |
| drop a draft after 10 layers, by its missing experts so far | 0.0% | -0.4% | -0.8 to 0.0 | -0.8% | +0.2% |
| (d) best flat price, 0.55 | +0.1% | -0.3% | -0.7 to -0.1 | -0.1% | -0.8% |
| (d) best flat cutoff, 0.45 | +0.1% | -0.3% | -0.6 to +0.1 | -0.7% | +0.2% |
| for scale: the drafter knows which drafts are right | +16.0% | +15.5% | +12.8 to +16.9 | +17.4% | +12.8% |

- Each guess was tried with 21 settings, the true number with 70, the partway drop with 40. Even the setting that happens to
  be best on the test prompts reaches only +1.8% with the true numbers and +0.6% with a guess against the mean price, and
  +2.3% and +1.1% against the fitted one.
- The partway drop was added after the first results were known.
- The guesses explain little: R2 0.25 from the last steps, 0.13 from the token's last experts, 0.34 from all together. After
  10 layers the rest of a row is easier to guess (R2 0.47), but by then a quarter of it is paid for.
- Flat prices from 0.20 to 0.55 are all within 0.5% of each other on the test prompts. The price that the engine fits while
  serving moves between 0.32 and 0.46 (middle half of the steps); following it instead of its mean costs 0.4% (0.0 to 1.0)
  in the replay.

The same comparison with a missing expert costing 30% more or 20% less, and with 4,800 experts held instead of 5,212:

| | True number, against fitted / mean price | Best guess, against fitted / mean price |
| --- | ---: | ---: |
| as above | +2.1% / +1.7% | +0.8% / +0.4% |
| cost x 1.3 | +2.1% / +1.3% | +1.4% / +0.6% |
| cost x 0.8 | +2.2% / +1.7% | +0.9% / +0.4% |
| 4,800 held | +1.5% / +1.1% | +0.8% / +0.4% |

"Best guess" is the best of five on the test prompts, so it flatters them. The highest 90% range of any guess ends at +2.4%
(cost x 1.3, the token's last experts, against the fitted price).

## Why it is so little

This is a reading of the numbers above, not a separate test. The reads of a draft that is accepted are not extra: its token
is part of the text, so the next step would need the same experts. Only the reads of rejected drafts are wasted. Those are a fifth of the verified drafts, 0.4 rows a step, and they
need about as many experts as the others. What would help is knowing which drafts are wrong, not what they cost.

## Conclusion

The rule is not met: no guess gains 2% against either baseline, in any of the four replays, and the true numbers gain about
2% at most. Do not build it. The flat price stays. Holding that price still instead of fitting it at each step gives 0.4% in
the replay (range 0.0 to 1.0), which was not tried in the engine.

Not covered: several requests at a time, sampled answers (temperature above 0), long prompts, other shapes, and a second
node. Guessed reads are not in the replay, so a rule that changes how well they work would look different in the engine.
The end of each recording was lost with the recorder's last buffer: `natural` lacks the end of the last prose prompt and all
of the last code prompt, so 22 of 24 answers were compared with the engine; `all` has 91 of 255 positions of the last code
prompt. Both are among the 12 that test, and the replay takes them from `all`. Five replays stopped with an error before the
first complete one (an import that needs a GPU, two container limits, an index error, processes started the wrong way). They
gave the checks and table (a), but no comparison of rules.
