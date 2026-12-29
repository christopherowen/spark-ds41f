# Reads in idle times: for a short question, from the moment the last answer ends

- **Date:** 2026-12-29
- **Status:** unfinished. The choice of the experts was made simpler (the share alone, from 0.4); its unit tests have not run, its replay on one Spark is still running, and there was no boot yet. What to do next: `HANDOFF.md` in `experiments/2026-12-29-copied-text-by-time` on `exp/2026-12-29-copied-text-by-time`
- **Base commit:** `8705c124767` (`exp/2026-12-29-rounds-four-to-six`), merged with its tip `fc2d1255d47` in `caf79abd130`; written on `306854ebea5`
- **Builds on:** `2026-12-28-idle-expert-loads` (the reads themselves), `2026-12-29-short-question-two-sparks` (the question and the replays)

## Why

An answer pushes out experts that nearly every short question needs first. One Spark reads the commonest of them back, but only after a second without a step, and at most 16 a layer. Two Sparks do not read any.
A bonus for these experts while the answer runs costs more in the later steps than it saves in the first one (replays in `2026-12-29-short-question-two-sparks`). In an idle time the drive has nothing else to do.

## What changes

- **When:** at once. After the last answer the engine makes one more step without tokens, which takes the request out; the reads begin at the end of it. Before, a thread looked every quarter of a second whether a second had passed.
- **Which:** the experts that at least 40% of the recent prompt steps used (steps of up to 4,096 rows, a step's weight is one in eight), the commonest first and at most 64 a layer; never in place of one that 20% used, and nothing before four prompt steps.
  Before: from 50%, at most 16 a layer, never in place of one with 25%. The first form of this change (`8aacca26a6b`) took the mean of this share and of the chance by the expert's rate in the prompts' rows, from 0.3. It is replaced, see the replays.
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

- to be written before the first boot, when the replay on one Spark is there

**Replays** (simulated, `runs/short10-*.txt`, `replay/short10.py`; recorded order; prompts of up to 2,100 rows and one of 110,000 before them). Missing experts in the first step / in each later step, against no reads in idle times on two Sparks (10,240 slots,
`rec-base` and `rec-a2`) and against today's reads before the groups of four on one (5,640 slots, `rec-base`). All lists keep from 0.2 and take 64 a layer.

| | one question | four at once | about a text | copying | all missing experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| two Sparks, mean from 0.3 | -28.9 / +1.5%, -29.0 / +1.8% | -31.2, -31.1 | +0.5, +0.4 | -3.4, -3.3 | -3.0, -2.9% |
| two Sparks, share from 0.3 | -23.8 / +5.0%, -23.8 / +5.4% | -15.5, -15.2 | -2.8, -2.9 | -19.3, -19.5 | -2.9, -2.8% |
| **two Sparks, share from 0.4** | -20.9 / +2.2%, -20.8 / +2.6% | -15.8, -15.5 | -1.8, -1.9 | -10.1, -9.8 | -2.5, -2.3% |
| two Sparks, mean from 0.4 | -18.8 / +0.5%, -18.2 / +0.8% | -19.7, -19.2 | 0.0, +0.1 | -0.3, -0.3 | -1.9, -1.8% |
| two Sparks, root of chance x share, from 0.3 | -26.2 / +0.9%, -26.1 / +1.3% | -26.7, -26.2 | +0.6, +0.5 | +1.2, +1.4 | -2.4, -2.2% |
| two Sparks, the smaller of both, from 0.3 | -18.2 / +0.2%, -18.2 / +0.5% | -16.2, -15.9 | -0.1, -0.1 | +2.3, +2.2 | -1.6, -1.5% |
| one Spark, mean from 0.3 | -35.8 / +1.3% | -10.1 | +0.8 | -5.3 | -1.8% |
| one Spark, share from 0.3 | -23.7 / -0.1% | -3.9 | -1.8 | -4.2 | -1.6% |
| one Spark, mean from 0.4 | -30.2 / +0.6% | -5.3 | -0.4 | -4.6 | -1.5% |
| one Spark, share from 0.4; root from 0.3 | running | | | | |

A second recording, short prompts of about 20 tokens with answers of about 95, one request, replayed elsewhere. Tokens a second in the answer / with the prompts' reads at 1.44 ms each, against no reads:

| | one Spark, recorded order | shuffled | two Sparks, recorded order |
| --- | ---: | ---: | ---: |
| share from 0.3 | -0.8 / +2.5% | -0.6 / +2.1% | -0.10 / +0.40% |
| **share from 0.4** | -0.4 / +1.9% | -0.3 / +1.7% | -0.06 / +0.29% |
| mean from 0.3 | -2.2 / +2.0% | -1.9 / +1.4% | -0.28 / +0.46% |
| mean from 0.4 | -1.2 / +2.1% | -1.0 / +1.5% | -0.12 / +0.35% |

- **Chosen, if the last replay agrees: the share from 0.4 for both shapes.** The share costs the answers least on short prompts on both shapes. From 0.3 it costs a single question 5% in the later steps on two Sparks, so its gain is gone after about 105 to 115 steps; from 0.4 after about 190 to 230.
- The root is the best for single questions on two Sparks, but it makes copies worse and needs a second count.
- A pause that is over after 32, 64 or 128 reads, by calculation 0.05, 0.1 and 0.2 s, still saves 2.9, 5.7 and 10.8% of the first step's misses for one question on one Spark (mean from 0.3).
- Still running when this was written: `replay/r9.txt`, one Spark, both recordings (`replay/short10d.sh`).

## Cluster shapes

One and two Sparks, where experts are read from the drive. Three and four Sparks hold all experts, and nothing of this runs there.

## Unit tests

On dgx2 on 29 December, 07:16 to 07:19 UTC, `8aacca26a6b`, nine files (the pool's, the reads in idle times, copied text and prompt memory): 108 passed, 1 skipped. **The simpler choice after it has not been tested.**

## Together with the return of PyTorch's cache

`exp/2026-12-29-cache-back-with-round-seven` watches the available memory in the thread that this change removes. The joined form of the first choice is
`exp/2026-12-29-idle-reads-with-cache-back`, `b38ffc5f96a`: the watch has a thread of its own, four times a second and never during a step. Its tests passed (140 on dgx4, 91 more without a GPU). It is replaced too: the next joined form belongs on
`exp/2026-12-29-one-spark-memory` (`4da892fabea`).
