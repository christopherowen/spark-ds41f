# Reads in idle times: for a short question, from the moment the last answer ends

- **Date:** 2026-12-29
- **Status:** written, unit tests passed; the list is not chosen yet, boots still to come
- **Base commit:** `8705c124767` (`exp/2026-12-29-rounds-four-to-six`), merged with its tip `fc2d1255d47` in `caf79abd130`; written on `306854ebea5`
- **Builds on:** `2026-12-28-idle-expert-loads` (the reads themselves), `2026-12-29-short-question-two-sparks` (the question and the replays)

## Why

An answer pushes out experts that nearly every short question needs first. One Spark reads the commonest of them back, but only after a second without a step, and at most 16 a layer. Two Sparks do not read any.
A bonus for these experts while the answer runs costs more in the later steps than it saves in the first one (replays in `2026-12-29-short-question-two-sparks`). In an idle time the drive has nothing else to do.

## What changes

- **When:** at once. After the last answer the engine makes one more step without tokens, which takes the request out; the reads begin at the end of it. Before, a thread looked every quarter of a second whether a second had passed.
- **Which:** the experts that a short question likely needs, the likeliest first and at most 64 a layer. How likely is the mean of two numbers: the chance that a prompt of 20 rows names the expert, by its rate in the rows of the recent prompts, and the share of
  the recent prompt steps that used it. It reads from 0.3 on, never in place of one with 0.2. The chance alone cost four copying requests 7% more experts in their first step; the mean saves 3% there.
  Before: those that half of the recent prompt steps used, at most 16 a layer. Short prompts now count in these rates too, which also choose what a long prompt evicts (`exp/2026-12-28-prompt-victims`); the replays of that change already had them in.
- **How long a request waits:** for 4 experts at most, before for 16. The log has one line for each idle time: experts read, the time to choose them, and what the next step waited.
- **What a short pause costs:** an expert loses its slot only when the read into it begins. Before, all planned slots were emptied at the start, and a request after 50 ms would have lost several hundred experts for nothing.
- **Who chooses the slots:** the thread that runs the steps. Before, the polling thread did, and used the pool's reader for it, whose ring takes reads only from the thread that made it ("File exists").
  `exp/2026-12-29-idle-thread-error-on-proven` logs when that thread ends; with this change there is no such thread, and a fault in the choice ends the engine as any other fault in a step does.

## Several nodes

The first record says that all nodes must hold the same experts "because the waves of a prompt are the same on all". The code does not need that. Every place where a node waits for another inside a step:

| where | how often | decided by |
| --- | --- | --- |
| a layer's sum over the nodes (`model/moe.py`), also when the kernel sends it itself (`direct_roce`) | once a layer, after the node's last wave | rows |
| the exchange of a prompt spread over the nodes (`model/sp_prefill.py`) | once a layer, in slices | rows |
| the same exchange in bands | off whenever experts are read from the drive (`tilelang/moe_experts.py`), because there the number would depend on the experts a node holds | - |
| chunks and pauses of a prompt between two layers | - | the scheduler, on the first node for all |
| sampling, drafts, Engram | once a step | rows |

`plan_prefill`, the choice of victims, the waves and the memory lent to prompts stay on their node and wait for nobody. So the nodes may hold different experts; a node then only reads for a different time.

**Proof from an engine.** Two Sparks have run with unequal experts, and no answer changed. The ten boots of `2026-12-29-two-spark-window` (branch `exp/2026-12-29-two-spark-test-build`) logged the pool's counters on both nodes, 121 lines of
256 steps each. Both nodes run the same rows and each holds its half of the same experts, so equal tables would give equal counters:

- The number of missing experts differs in 93 of the 121 lines, by 3 to 5.5 experts a line on average and up to 20 (of 8,600 to 11,900).
- The reads cancelled and the guesses differ in all 121 lines.
- All 109 answers of the eight boots that were compared are the same, and so are those of the other two.

So the nodes did hold different experts in the same steps. The counters do not say in how many steps or layers. The likely cause, not checked: a guess that arrives in time on one node and is cancelled on the other. The reads in a pause make the
nodes differ more than that, so the first boot on two Sparks still compares every answer.

## Expected, written before any boot

By the replays, against no reads in idle times on two Sparks and against today's reads on one:

- to be written before the first boot, when the list is chosen

**Replays so far** (simulated, `runs/`, `replay/short10.py`; recorded order; prompts of up to 2,100 rows and one of 110,000 before them). Missing experts in the first step / in each later step. "Mean" is the list in the code, "share" the share of the
recent prompt steps alone; both read from 0.3, keep from 0.2 and take 64 a layer.

| | one question | four at once | about a text | copying | all missing experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| one Spark, mean | -35.8 / +1.3% | -10.1 / 0.0% | +0.8 / +0.1% | -5.3 / -0.2% | -1.8% |
| one Spark, share | -23.7 / -0.1% | -3.9 / 0.0% | -1.8 / +0.2% | -4.2 / -0.2% | -1.6% |
| two Sparks, mean | -29.0 / +1.8% | -31.1 / -0.6% | +0.4 / +0.9% | -3.3 / +0.1% | -2.9% |
| two Sparks, share | -23.8 / +5.4% | -15.2 / -0.6% | -2.9 / +0.1% | -19.5 / +0.9% | -2.8% |

One Spark is `rec-base` with 5,640 slots, against today's reads before the groups of four; two Sparks are `rec-a2` with 10,240 slots, against no reads. So far the share loses nothing in the answers on one Spark, and the mean loses less on two.
A pause that is over after 32, 64 or 128 reads, by calculation 0.05, 0.1 and 0.2 s, still saves 2.9, 5.7 and 10.8% of the first step's misses for one question on one Spark. Runs with shuffled groups and five other lists were not finished.

## Cluster shapes

One and two Sparks, where experts are read from the drive. Three and four Sparks hold all experts, and nothing of this runs there.

## Unit tests

On dgx2 on 29 December, 07:16 to 07:19 UTC, `8aacca26a6b`, nine files (the pool's, the reads in idle times, copied text and prompt memory): 108 passed, 1 skipped.

## Together with the return of PyTorch's cache

`exp/2026-12-29-cache-back-with-round-seven` watches the available memory in the thread that this change removes. The joined form is `exp/2026-12-29-idle-reads-with-cache-back`, `b38ffc5f96a`: the watch has a thread of its own, four times a second and
never during a step. Its unit tests have not run.
