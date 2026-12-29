# Reads in idle times: for a short question, from the moment the last answer ends

- **Date:** 2026-12-29
- **Status:** written; unit tests and boots still to come
- **Base commit:** `306854ebea5` (`exp/2026-12-29-prompt-plan-for-candidate-91`); moves to the tip of round six when that is there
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

- to be filled in from `short10` before the first boot

## Cluster shapes

One and two Sparks, where experts are read from the drive. Three and four Sparks hold all experts, and nothing of this runs there.
