# One Spark: verify the drafts that are right

- **Date:** 2026-12-28
- **Status:** the first change (rejected drafts' experts stay) is measured and kept; the price of a draft goes on in `2026-12-28-draft-price`; the recording was not made
- **Base commit:** `3110838d417` (candidate-91 r10). Shape: `tp1` with 4 KiB pages, one request at a time.

## Question

The drafter proposes tokens and one Spark verifies about two of them a step. `2026-12-28-draft-price-by-experts` (branch of that name) replayed that a
drafter that knew which of its drafts are right would give 16% more tokens per second. How much of it can the engine reach with what the drafter
already produces? The drafter is not changed, and the answers stay the same.

## Rule, written before any recording or boot

A change is built if it gains in the replay on prompts that nothing was fitted on. It is kept if, in the order without, with, with, without on one node,

- both boots with it beat both without it in decode with one request, prose and code together,
- the first token of a long prompt and decode with four requests are not slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in all four boots.

Whatever is fitted offline is named as such. What the engine learns while serving is preferred.

## What the replay says (no engine; 28 prompts of the older recording)

`replay/` walks the recorded answers with the engine's own rules: the pool's scores, pair gain and victims, the learned confidences and the learned price. It
reproduces the recorded engine: 56.3 missing experts a step against 56.3, 18.9 tokens per second against 19.0. The gains below are means over eight starting
positions of each answer, which brings their error to about 0.1%. "Fit" is the first half of the prompts and "test" the second; nothing was fitted on either
except the confidences' starting values, which are the engine's own.

**Two things in the engine are off, and they belong together.**

1. **The experts of a rejected draft are thrown out first.** The pool gives them their old score back and marks what was read for them as the next to go.
   But 36% of those reads are used in the very next step, where the right token is verified in place of the wrong one, against 17% of the reads of accepted rows.
   With the rollback 63% of them leave memory unused, without it 30%.
2. **A draft is priced as if every read it brings were its own.** A right draft's experts are needed one step later anyway, and most of a wrong one's soon after.
   Only the reads that nothing uses again are lost, about 0.3 to 0.4 of them.

| One request | fit | test | prose | code | drafts verified a step |
|---|---:|---:|---:|---:|---:|
| r10 | 0 | 0 | 0 | 0 | 1.76 |
| Rejected drafts' experts stay | +2.1% | +2.8% | +2.6% | +2.3% | 1.78 |
| Only the price, 0.3 of the reads | +0.3% | +0.9% | +0.4% | +0.9% | 2.27 |
| Both, 0.3 of the reads | +3.6% | +4.7% | +4.1% | +4.2% | 2.30 |
| Both, and the true reads of each draft known | +3.7% | +5.1% | +4.4% | +4.4% | 2.27 |

The last row shows that a price by each draft's own missing experts has little left to give once the reads of rejected drafts are used.

The best share moves with the load, so the pool counts it while serving: an expert that leaves with its last use at the read that brought it was lost.
The reads of wrong drafts are lost less often than reads in general, 0.74 to 0.85 times as often at one to eight requests and both sizes
(`replay/ratio.py`). That ratio, 0.77, is the one number taken from the recordings. The class as written in the engine (`replay/real.py`), prose and code mixed:

| Requests at once | one Spark (5,212 slots) | 10,240 slots, as two Sparks have |
|---:|---:|---:|
| 1 | +3.3% | +2.8% |
| 2 | +2.3% | +2.0% |
| 4 | +1.2% | +1.7% |
| 8 | +0.2% | +1.3% |

5% or 10% noise in the step times changes none of these by more than 0.4 points. Two Sparks get only the first change from this branch (+1.1% to +0.3%): their price is
a fixed setting, because the ranks must agree on it.

**Tried in the replay and not built:**

| Idea | Result |
|---|---|
| More signals for a draft's chance: the confidences before and after it, the last steps' results, whether the recent text or the last step's unverified drafts agree, prose or code | none tells right from wrong held-back drafts better: AUC 0.889 with the confidence alone, 0.887 to 0.890 with any or all of them |
| A perfect correction of the confidence for each answer | -0.4%: the learned correction has nothing left |
| The recent text's token in place of the draft where the two differ | right in 0 to 7% of the places |
| Other half-lives and recency windows of the pool, with the rollback gone | 128 steps and one half are still best, within 0.15% |
| Rejected drafts' experts get part of the score | the same as the whole score, so the simplest is built: every row counts the same |

| Another rule for what leaves memory: a linear one or trees over nine signs of reuse (uses at five half-lives, age, the prompt, the start list, the experts it goes with), fitted offline on half the prompts | 57 missing experts a step, as the pool's own rule. Knowing the future would leave 32 (`replay/belady.py`), so what is left needs the coming tokens, not better counts of the past ones |
| The drafter's pass (6.3 ms, 5.5% of a step) skipped when the old block goes on: all verified drafts right and the next token the first draft that was not verified (`replay/tail.py`) | possible in 20% of the steps. Always: -1.6% prose, -2.9% code, for a fresh block is worth more. Only with a confident rest: at best +0.06% |
| The pass skipped where no draft would be verified (`replay/wasted.py`) | 22% of the steps in prose, 3% in code: at most +1.2% and +0.2% if known before drafting. Earlier steps do not tell (AUC 0.50 to 0.61); the new recording can show whether the model's certainty does |

A better estimate of a draft's chance would pay (+0.5% for 0.01 of AUC, +1.9% for 0.02, +6% for 0.05). What the drafter's own states and the model's last state add
needs the new recording.

**Reading ahead for drafts that are not verified**, on top of the two changes (`replay/ahead2.py`): with the exact experts of the next three drafts +10% if a read in the
drive's idle time costs nothing, +6% at 0.15 ms of the step for each and +4% at 0.25 ms. A quarter of the experts read are used in the next step. With names that are
partly wrong at random it loses, so it needs a guesser that is measured, not assumed: `fit_experts.py` on the new recording.

**Longer blocks.** The drafter makes seven drafts only after two steps that accepted all five. With drafts 6 and 7 simulated (`replay/depth.py`: right as often as the
40 recorded ones) seven at every step give +0.7% on fit and +0.3% on test, +1.4% in code and -0.2% in prose. The new recording has them.

**Several requests in groups that take turns** (`replay/groups.py`, not built, a lead). At 5,212 slots the experts of eight answers do not fit
together: eight at once give 23.0 tok/s in all, fewer than four at once (25.0). Two groups of four that take turns read fewer experts, and the
longer a turn the fewer: 20.5 tok/s with turns of one step, 21.5 with 8, 23.9 with 32 and 24.5 (+6%) with 64. An answer then stands still for the
64 steps of the other group. With four requests, two groups of two lose (21.4 against 25.0), and at 10,240 slots every grouping loses (at best 52.8 against 63.1).

## Changes on this branch

1. `a19f111aad0` The experts of rejected drafts stay in memory. It removes the rollback and its journal (300 lines).
2. `71a5ca9f013` and `5cb6491bf99` The price of a verified draft is its row and the reads that are lost, over the step's fixed part.

Neither changes what is computed. Neither has a switch.

## Timed boots

`arm.sh` on one node, candidate 91 r10's profile and image, in the order r10, keep, price, price, keep, r10 (`steps.txt`), with `timed.py` (the client of
`2026-12-28-start-kernels-before-reads`): 8 prose and 8 code prompts one at a time, the same four at once, prompts of 400 to 3,500 tokens and two of 30,000.
About 15 minutes a boot.

```bash
here=experiments/2026-12-28-better-draft-choice
$here/unit.sh OUTFILE
n=0; for step in r10 keep price price keep r10; do n=$((n+1)); $here/arm.sh $n-$step $step straight,four,mid,long OUTDIR; done
$here/compare.py OUTDIR 1-r10 6-r10 2-keep 5-keep 3-price 4-price
```

**On top of better guesses.** `2026-12-28-send-guesses-well` changes the reads of a step as well, so the two gains may not add up. Both changes were put on
its state of 18:20 UTC (`8afb8847666`) on `exp/2026-12-28-better-draft-choice-on-guesses` (`9791b86ce39`; the same lines are added and removed as on r10).
They add up if the build with a change beats guesses by about as much as the change beats r10 (or, for both, as price beats r10).

**Order changed at 19:02 UTC**, with r10 and keep booted once each and price running: keep, then r10, so that the first change is decided first, by its own two pairs.
At 19:26 UTC the boots on top of better guesses and the second boot of price were left out as well, because the nodes were given up that evening. `2026-12-28-one-spark-decode`
measures the first change on top of the guesses.

## Results

spark-0013, five boots in the order 1-r10, 2-keep, 3-price, 5-keep, 6-r10, 44 requests each (`runs/`). The drive's heat counters stood at 0 before and after.

| | r10, two boots | Rejected drafts' experts stay, two boots | | and the price, one boot |
|---|---:|---:|---:|---:|
| One request, tok/s | 18.893, 18.847 | 19.370, 19.330 | **+2.5%** | 19.641 |
| Prose | 17.218, 17.174 | 17.639, 17.621 | +2.5% | 17.886 |
| Code | 20.930, 20.881 | 21.479, 21.407 | +2.6% | 21.777 |
| Four requests, tok/s | 26.371, 26.486 | 26.789, 26.506 | +0.8% | 26.893 |
| Whole answer of 256 tokens, prose | 16.65, 16.69 s | 16.30, 16.31 s | -2.2% | 16.16 s |
| Whole answer of 256 tokens, code | 13.74, 13.76 s | 13.45, 13.50 s | -2.0% | 13.35 s |
| First token, short prose prompts | 1.839, 1.836 s | 1.843, 1.841 s | +0.3% | 1.900 s |
| First token, short code prompts | 1.554, 1.552 s | 1.582, 1.583 s | +1.9% | 1.644 s |
| First token, 400 to 3,000 tokens | 7.708, 7.722 s | 7.675, 7.726 s | -0.2% | 7.708 s |
| First token, 28,000 tokens | 14.232, 14.174 s | 14.242, 14.221 s | +0.2% | 14.448 s |

All 44 answers are the same in all five boots.

**The first change is kept.** Both boots beat both of r10 with one request, by about what the replay said (+2.1 and +2.8%), and no part of the rule fails. Two things to know:
with four requests the gain is small (the nearest boots of the two builds are 0.1% apart), and the first token of short code prompts comes 0.03 s later in both boots, which is more
than the spread. The rule named only long prompts there.

**The price is not decided.** Its one boot gains 1.5% on the first change's two, the lower end of the replay's further 1.5 to 1.9%, but its first token comes 0.06 s later on short prompts. An answer's first token is sent
after the next step has checked it, and the lower price verifies more drafts in that step, when memory holds little of what the answer needs. `replay/firsttoken.py` shows more drafts
in the first steps (2.71 against 2.36 in the first), but only 10 more experts read where the boot read about 45, because its prompts are made from the answers themselves and leave
memory warmer than real ones. So the reason fits, and is not proven. `2026-12-28-draft-price` has a rule against it, the step log that would show it (`step_log.patch`), and the boots to make.

**Unit tests** (the files for the slot pool and the draft choice, r6 image): r10 992 passed, `a19f111aad0` 991 passed, `5f0283e6fc9` (the same change on the better guesses) 1034 passed, each with the one failure of
`test_verify_and_finish_shard_greedy_stop_pos_steps_guard`, which reads a source file that `unit.sh` did not mount; with it mounted it passes on r10. The first run of both changes failed ten more tests, all of the
price: fixed in `6fdd3e2eee1`.

## Not done

- **The recording** of 64 prompts with the drafter's states and the model's certainty. It decides three things: whether they tell right drafts from wrong ones better, when seven drafts pay,
  and whether the experts of drafts that are not verified can be named well enough to read them a step ahead. About 35 minutes for `record.sh` and 10 for `study.sh`, on one node. Both scripts are written and have never run.
  On a node with 64 KiB pages, from a copy of `setup.sh` of `2026-12-28-draft-price`:

  ```bash
  setup.sh COMMIT exp/2026-12-28-better-draft-choice experiments/2026-12-28-better-draft-choice/record-64k.json
  cd ~/draft-price/repo; E=experiments/2026-12-28-better-draft-choice
  PROFILE=$E/record-64k.json $E/record.sh all-1 all OUTDIR
  IMAGE=spark-ds41f:exp-candidate-91-r10 $E/study.sh all-1 OUTDIR
  ```

- **Two and more Sparks.** Only the first change acts there: +1.05% with one request on two Sparks to +0.3% with eight, in the replay only.

## Recording

`record.sh` with `route_log.patch` (measurement only, not applied on this branch) keeps one token of each step, so every position of a text shows the drafts the
engine would make there. New against the older recording: seven drafts at every position, the drafter's states for the first seven, and the model's last state of
the row that gave the token before them. A draft is run down to a survival of 0.01. 52 prompts of 96 tokens fit, 12 of 256 test (`prompts.json`).

```bash
experiments/2026-12-28-better-draft-choice/record.sh all-1 all OUTDIR
```
