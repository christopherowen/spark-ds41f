# The hold of the step before on rounds four to six, four boots of one Spark

**State: live engine recording passed (`copy-two` saves up to `17.6%` and `12.8%` of reads, `106.8` and `69.8` experts/step, above the `8%` / `50` threshold) and 56 GPU unit tests passed on `dgx1`; ready for the four boots (`base-1 hold-1 hold-2 base-2`).** This branch is for the boots only and is not merged anywhere; the change has its own branch.

## First a recording: what can the hold save?

Three minutes behind a one-Spark start of `691166b5d36`, or of a build with the same package, that runs anyway:

```
experiments/2026-12-29-hold-boots/evictions/record.sh http://127.0.0.1:8000 FOLDER [CONTAINER]
```

It notes for every step how many of the experts it reads it had evicted itself before their layer ran, or the step before had, and how many of those had been used within the last pass over all layers. Those are what the hold keeps.
Groups: eight new questions with code, two pairs of copies, four copies.

**What the replay expects with the price of 0.20, and what decides, written before the recording:**

| Group | Replay | Decision |
|---|---|---|
| `copy-two` | 32 rows and about 640 experts a step; the hold saves 13.7% of them | 8% or more in the last column: the boots run. Below 4%: they are off. Between: only if the drive's reads ahead explain the rest |
| `copy-four` | mostly more than 32 rows, where the prompt's rule holds already: 0.7% | nothing may be lost |
| `eight-code` | 1% while steps read about 350 experts, 2.4% if they drift apart to 550 and more | information only |

**Live `r20` recording (`dgx2`, `089189ffbb9`, `runs/hold-evictions.txt`, `adaptive_verification_row_cost = 0.20`, `prefill_protect_rows = 32`):**

- `copy-two`, pair 1 (34 steps, 27.5 rows/step, 607 experts read/step): **the hold saves up to `17.6%` (`106.8` experts/step: `45.5` evicted by the step before + `61.3` evicted earlier in the same step)**.
- `copy-two`, pair 2 (33 steps, 27.5 rows/step, 546 experts read/step): **the hold saves up to `12.8%` (`69.8` experts/step: `37.9` + `31.9`)**.
- `copy-four` (30 steps, 51.1 rows/step, 907 experts read/step): up to `23.8%` (`216.2` experts/step).
- `eight-code` (85 steps, 21.9 rows/step, 435 experts read/step): up to `6.6%` (`28.8` experts/step).
- Both `copy-two` pairs exceed the `8%` / `50` experts-a-step threshold, and 56 GPU unit tests of `exp/2026-12-29-hold-last-step-for-candidate-91` (`91e6ca79e9a`) passed on `dgx1`, so the four boots run next.

**Why the first estimate for eight questions (+2.2 to +3.0%) was too high.** What a step evicts before its own layers run depends on the experts it reads, not on its rows. At equal reads the replay and the engine agree (recording of `2026-12-29-gap-to-the-candidate`, former price):

| Experts read in the step | below 200 | 200 to 300 | 300 to 400 | 400 to 500 | 500 to 600 |
|---|---:|---:|---:|---:|---:|
| Engine | 1.9 | 7.4 | 11.8 | 15.6 | 42.8 (4 steps) |
| Replay | 2.6 | 7.0 | 10.7 | 15.8 | 24.5 |

Of the engine's 104 steps 5 read 500 or more, of the replay's 16% (23% with 0.20): its answers drift apart towards their end. In two other recorded boots no step of the group of eight had 26 to 32 rows, and the hold changed the reads by 0.0 and -0.2%.

**What the 15.7% for two copies rest on:** each copy brings 15 drafts and all are right, so every step has exactly 32 rows. That is the widest step that still runs under the answer's rule on one Spark (`prefill_protect_rows` 32), with 644 experts: the worst case for today's choice. Two texts have to start together and
stay in step; with a third request the steps are wider and the prompt's rule holds already. Replay only: three orders of three recorded copies, without the reading ahead of copied text.

## The boots

| Arm | Package | What it changes |
|---|---|---|
| `base` | `691166b5d36`, rounds four to six | - |
| `hold` | `14f628b43bd`, `exp/2026-12-29-hold-last-step-for-candidate-91` | What the step before has used is evicted last. Record: `2026-12-29-hold-last-step-for-candidate-91` |

Everything else is the same: profile, 5,869 slots, image r12, the two tokenizer files of vLLM patch 0061, client.

## Commands

On one node without a container, with an own hold, in a clean checkout of this branch at `~/projects/draft-price`:

```
PLAN=1 experiments/2026-12-29-hold-boots/boots.sh ~/hold-out HOLDER END base-1    # what the first start would do
experiments/2026-12-29-hold-boots/boots.sh ~/hold-out HOLDER END
```

Order `base-1 hold-1 hold-2 base-2`, about twenty minutes a boot. `client.py` asks, all at temperature 0:

| Group | Requests |
|---|---|
| `one-prose`, `one-code` | four each, 256 tokens, after four to warm up |
| `four-prose`, `four-code` | one group of four each |
| `eight-code`, `eight-prose` | three and two groups of eight, all of different questions |
| `copy-two`, `copy-one`, `copy-four` | two pairs, one, four; texts of 1,000 to 1,500 tokens |
| `long`, `after-long-prose`, `after-long-code` | two prompts of about 27,000 tokens, a short question right after each |
| `long-beside` | such a prompt beside three answers |

Three groups with code, because the gain depends on the questions.

## Limits, written before the first boot

1. All answers are the same in all four boots.
2. `copy-two`, both pairs together: at least +5%, and both boots with the hold faster than both without. (Until the recording was planned this read: `eight-code` at least +1.5%. No boot had run.)
3. No other group is slower in both boots with the hold than in both without, by more than 0.6% of the mean. That is how far the groups of repeated starts were apart in `2026-12-29-gap-to-the-candidate`. Without a size this rule would fail by chance:
   of 2 + 2 equal boots one in six shows such an order in a given group, and there are twelve.
4. The first token of `long`, `after-long-*` and `long-beside` is not later, by the same measure.
5. The lowest free memory while serving is within 0.3 GiB.

It goes into the candidate if all five hold. If only 3 or 4 fails, after long prompts, the next form ends the hold at a prompt's step (`4114a289bc9` on `exp/2026-12-29-one-eviction-rule` does that).

**Expected:** `copy-two` up to +15%, `eight-code` 0 to +2%, all other groups level, the 24 steps after a long prompt beside answers up to 3% more reads.

## Cluster shapes

The boots are of one Spark. What the change does on other shapes is in its own record.
