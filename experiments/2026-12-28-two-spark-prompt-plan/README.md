# Long prompts: plan the expert slots for the layers that run

- **Date:** 2026-12-28
- **Status:** rule, check of the two ranks, both changes, profiles and scripts written; no test and no boot has run yet. Waits for dgx1 and dgx2.
- **Base commit:** `df4128d1feb` (candidate-91 r12). Written on r10 (`3110838d417`); r12 was merged before the first run. What it changed, the
  transport under the exchanges and the guesses of decode, leaves the check of the two ranks and the plan's code as they are.
- **Where:** `tp2-direct` on two neighbours of the dgx ring (dgx1 and dgx2, which have the two-Spark expert files), 64 KiB pages. Planned for `tp2-switched` on Spaceport, which is no
  longer available; nothing ran there.
- **One variable:** `expert_offload.prefill_next_use` in the two-Spark profiles, off (`off.json`) and on (`on.json`).

## Question

All chunks of a long prompt but the last run the layers 0 to 19 only. These have 7,680 experts, and a rank of two Sparks has 10,240
slots. r10 still divides the slots by 40 layers there (`_run_prefill`: `fair_share`, `retain_cap`). A layer keeps about 256 of its 384
experts from one chunk to the next, and the rest is read again for every chunk.

One Spark already has a plan for this, `prefill_next_use` (`2026-12-26-expert-read-options`, which did not run it on two Sparks). While it is on,

- the slots are divided by the 20 layers that run, so nothing of them is put on probation;
- the slots of layers 20 to 39 go first, those least used in decode before the others (`_next_use_order`);
- the experts of layers 0 to 19 stay, because other slots always suffice;
- it ends with the last chunk, or as soon as somebody decodes.

So the idea can be tested without new code for the plan itself. Once the 20 layers are in memory there is nothing left to read ahead.

## Can the two ranks take different paths?

Yes, and by the source it is harmless. This was read, not run; the boots below test it.

- **What can differ.** The plan's read-ahead goes by the time the drive takes, so the ranks can hold different experts, and one rank can run a
  layer in one wave while the other needs several. r10 also has reads that depend on time (`prefetch_next_target_hotlist_for_prefill`).
- **Where the ranks meet.** Several times a layer, not once: before attention, after it, for the rows and routes before the experts, and for the
  experts' sum. All of these go by row counts, which are the same on both ranks. The sum is exchanged once, after the last wave of a rank. The one
  exchange whose pattern followed the waves (banded) has been off for experts read from the drive since `7e677527325`. So no rank can
  wait for an exchange that the other does not make.
- **When the plan starts and ends.** By the scheduler's output and the row counts, so in the same step on both ranks.
- **The sum itself.** One wave and several add a row's experts in the same order. `test_the_ranks_need_not_hold_the_same_experts` compares the bits.
- `worker/mixin.py` and `2026-12-28-idle-expert-loads` say that all ranks must hold the same experts. The source gives no reason for that any more.

**One fault found, and fixed for both arms.** Where a layer runs in one wave, the sum was launched before anything waited for the
second half of the shared expert's rows, which another stream computes. It is in r10 too, but the plan makes one wave the normal case.
The other stream has a long head start, so a wrong sum was never seen; nothing guaranteed it. `_run_stripped` now waits first. Both arms run
with the fix, so the option stays the only variable, and "without" is r10 plus this wait.

## What to expect

Calculated, not measured:

| | A 16K chunk, each rank |
|---|---|
| Time today (source text, 30K to 120K tokens, `2026-12-26-resident-experts-gpu-memory`) | about 2.6 s |
| Read today, if 350 to 365 of a layer's experts are used and 256 stay | 17 to 19 GB, 1.5 to 1.8 s of the drive |
| Read with the plan, once the layers are in memory | nothing |
| GPU work, as half of a one-Spark chunk (4.0 to 4.6 s) | 2.0 to 2.3 s |

A chunk can therefore become about 0.3 to 0.6 s shorter, 12 to 23%, not by the share of the reads.

**The price:** the last chunk also runs layers 20 to 39 and finds about 2,560 of their experts in memory instead of up to 5,120. That is up to
23 GB more to read once, about 2 s. By these figures a prompt gains from about 70K to 110K tokens on, and shorter ones can lose. The
plan starts today when 4,096 tokens follow the chunk (`PLAN_MIN_TOKENS_LEFT`), which was chosen for one Spark.

## Steps

1. **The option as it is.** Two boots with it and two without, in the order without, with, with, without.
2. **Only if shorter prompts lose:** start the plan when it pays. The pool knows what a chunk reads again, how many chunks follow and how many
   experts of the later layers it would give up, so no new setting is needed.
3. **Only if the last chunk is much slower:** in the last chunk a layer's slots are free as soon as the layer is done. Read the likeliest experts of
   layers 20 to 39 into them while layers 0 to 19 still run.

Steps 2 and 3 are changes of their own, each with its own two boots.

### The last chunk (step 3), written before the first run

Two nodes are free together only for one window, so this change was written before step 1 was measured, as a commit of its own, and
gets its own arm (`last.json`) in the same window.

- **What the source shows.** r10 spares every expert that the prompt used within the last 40 layer calls when it looks for a slot. In the last chunk
  those are the experts of layers 0 to 19, which are done by then. So the misses of layers 20 to 39 take their slots from the layers right
  after them, and a prompt that ran with the plan reads far more than the 2,560 experts it gave up.
- **The change.** In the last chunk of a planned prompt the layers that are done give up their slots first, the experts least used in decode before the
  others. And while layers 0 to 19 of that chunk run, the drive reads the experts of layers 20 to 39 that decode used most.
- **A small model** with made-up routes (about 380 of a layer's experts used in a whole chunk, 200 to 230 in the last 128 rows) gives the experts
  that layers 20 to 39 wait for: 1,000 to 1,800 as r10 is, 3,100 to 3,800 with the plan alone, 1,900 to 2,500 when finished
  layers go first, and 700 to 1,700 with 60 to 120 experts a layer read back meanwhile.
- **Later simulation, before any run (29 December):** with routes recorded on one Spark and 10,240 slots, this order lets the answer after the prompt miss
  about half as many experts again in each step (87 against 59 over the next 40 steps). The order of `exp/2026-12-28-prompt-victims`, together with this
  plan's reading ahead, waits for as few experts (964 against 994) and the answer misses hardly more than today (60). So that pair replaces the `last`
  arm. The two are not joined in code yet; the numbers are in that branch's record.

## Rule, written before any run

Source text, one prompt at a time from an empty KV cache, of about 8K, 30K, 60K, 120K and 260K tokens. After the 120K prompt, 256 tokens
of answer. Prose and code with one and four requests, before and after the long prompts.

Keep a step if

- in both boots with it the 120K and 260K prompts start sooner than in both without it,
- no shorter prompt starts later, and no answer decodes slower, by more than the spread of the two boots without it,
- all answers at temperature 0 are the same, and `MemAvailable` stays above the profile's floor.

The bytes each rank read per prompt are recorded, but they do not decide.

**Changed on the same day, still before any run:** the first line asked for at least 5%. There is no minimum any more; gains are stacked in one
build later. If long prompts gain and shorter ones lose, the plan is not dropped: find where the loss comes from, and use the plan only
where it wins (step 2) or shape the last chunk so that it does not lose (step 3).

## One Spark: the same saving with less memory

Several chunks can pass through a layer before the next layer starts, so that its experts are read once for all of them. `one_spark_groups.py` counts
the loads for the best possible eviction, 365 (384) experts used in a layer and chunk, and 5,114 slots less 133 for each chunk
that is held (1.57 GiB of state and 0.64 GiB of window records):

| Chunks before the last | Today | 2 at a time | 4 at a time | 8 at a time, layer by layer | 8 at a time, three layers each |
|---:|---:|---:|---:|---:|---:|
| 3 (about 128K tokens) | 11,674 | -16% (-19%) | -35% (-40%) | | |
| 15 (512K) | 37,909 | -34% (-39%) | -57% (-62%) | -71% (-74%) | -71% (-74%) |
| 31 (1M) | 72,896 | -37% (-42%) | -61% (-66%) | -75% (-79%) | -75% (-78%) |
| Memory held | | 2.2 GiB | 6.6 GiB | 15.5 GiB | 15.5 GiB |

Two at a time already save more than 30% of the reads from 512K tokens on. Bands of three layers gain nothing over single layers.

**In time it is worth far less.** In a steady chunk of 9.7 to 10.1 s the GPU waits 1.1 to 1.3 s, about 12% (`2026-12-27-one-spark-limits`). That
is the most that any saving of reads can give. In the same record a 60K chunk read 24% less a token and was 8% faster. It
is built in groups of two on `exp/2026-12-28-two-chunks-a-layer`.

## How to run

On dgx1, when `~/spark-hold.json` names this work on dgx1 and dgx2 and no engine runs there, from a folder with `window.sh`, `setup.sh`
and `node_map.py`:

```
bash window.sh COMMIT [FIX...]
```

It checks the two nodes and their expert files, runs `setup.sh` on both, then the tests, then the arms, and prints the comparison. By hand, in the
checkout on dgx1:

```
PKG=last experiments/2026-12-28-two-spark-prompt-plan/unit.sh OUT/unit.txt tests/kernels/moe/test_expert_pool_prefill_plan.py
experiments/2026-12-28-two-spark-prompt-plan/all.sh OUT off-1 on-1 on-2 off-2 last-1 last-2
experiments/2026-12-28-two-spark-prompt-plan/compare.py OUT off-1 off-2 on-1 on-2 last-1 last-2
```

The plan alone goes first, in the order without, with, with, without, because the window may end early. An arm takes about 12 minutes.
