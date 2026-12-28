# Long prompts: plan the expert slots for the layers that run

- **Date:** 2026-12-28
- **Status:** rule written, nothing run yet.
- **Base commit:** `3110838d417` (candidate-91 r10)
- **One variable:** `expert_offload.prefill_next_use` in the two-Spark profiles, off (r10) and on.

## Question

All chunks of a long prompt but the last run the layers 0 to 19 only. These have 7,680 experts, and a rank of two Sparks has 10,240
slots. r10 still divides the slots by 40 layers there (`_run_prefill`: `fair_share`, `retain_cap`). A layer keeps about 256 of its 384
experts from one chunk to the next, and the rest is read again for every chunk.

One Spark already has a plan for this, `prefill_next_use` (`2026-12-26-expert-read-options`, which did not run it on two Sparks). While it is on,

- the slots are divided by the 20 layers that run, so nothing of them is put on probation;
- the slots of layers 20 to 39 go first, those least used in decode before the others (`_next_use_order`);
- the experts of layers 0 to 19 stay, because other slots always suffice;
- it ends with the last chunk, or as soon as somebody decodes.

So no new code is needed to test the idea. The plan's read-ahead goes by the time the drive takes, so the two ranks can hold different
experts for a while. That is already so in r10 (`prefetch_next_target_hotlist_for_prefill`), each rank's waves are its own, and the ranks
meet once a layer, when the sums are combined. Once the 20 layers are in memory there is nothing left to read ahead.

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

## Rule, written before any run

Source text, one prompt at a time from an empty KV cache, of about 8K, 30K, 60K, 120K and 260K tokens. After the 120K prompt, 256 tokens
of answer. Prose and code with one and four requests, before and after the long prompts.

Keep a step if

- in both boots with it the 120K and 260K prompts start at least 5% sooner than in both without it,
- no shorter prompt starts later, and no answer decodes slower, by more than the spread of the two boots without it,
- all answers at temperature 0 are the same, and `MemAvailable` stays above the profile's floor.

The bytes each rank read per prompt are recorded, but they do not decide.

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
is the most that any saving of reads can give. In the same record a 60K chunk read 24% less a token and was 8% faster. So
grouping comes after the work on decode, in groups of two, and only for prompts well above 100K tokens.
