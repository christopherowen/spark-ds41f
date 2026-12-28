# One Spark: the price of a verified draft

- **Date:** 2026-12-28
- **Status:** written, not run
- **Base:** `9e6aa4fc667`: the combined decode build of `2026-12-28-one-spark-decode`, on candidate-91 r10 and its image
- **Variable:** the price of a verified draft (`a06dd4cce53`, four commits), shape `tp1` with 64 KiB pages and 5,640 slots

## Question

One Spark verifies a draft if the chance that it is right is worth its price. The price in use counts all of the time by which steps with more rows are longer, and so all
reads of the row's experts. But most of these experts are used again before they leave memory: a right draft's in the next step, and many of a wrong one's soon after.
`2026-12-28-better-draft-choice` found the best price in a replay by counting only the reads that are lost, which the slot pool measures while serving. One boot on r10 there,
on top of the kept experts of rejected drafts (spark-0013, 4 KiB pages):

| | Kept experts, two boots | and the price, one boot |
|---|---:|---:|
| One request, tok/s | 19.370, 19.330 | 19.641 (+1.5%) |
| Whole answer of 256 tokens, prose and code | 16.30 s, 13.45 s (first boot) | 16.16 s, 13.35 s |
| Four requests, tok/s | 26.789, 26.506 | 26.893 (+0.9%) |
| First token, prompts of about 20 tokens | 1.712, 1.712 s | **1.772 s** |
| First token, 400 to 3,000 tokens | 7.675, 7.726 s | 7.708 s |
| First token, 28,000 tokens | 14.242, 14.221 s | **14.448 s** |

Answers were the same in all boots. Does the price gain on top of the read-ahead too, and is the first token as early as before with the rule below?

## Why the first token came later

An answer's first token is sent after the next step has checked it. That step runs when memory holds little of what the answer needs, so each draft row it verifies reads
about 45 experts, and the lower price verifies more rows. The extra reads before the first token, 0.2 to 1.45 GB by prompt, are those of half a row to two rows. So far this is an
explanation that fits the sizes, not a measurement: the boots did not log single steps.

`a06dd4cce53` therefore counts every read in the step that a first token waits for, for there a read delays the token whether its expert is needed later or not. That gives about the old price
in this one step (0.38 against 0.18 in a test with made-up steps). A replay (`2026-12-28-better-draft-choice/replay/firsttoken.py`, 5,212 slots, the first
48 tokens of an answer standing for its prompt) has 2.36 drafts and 71 missing experts in that step without the price, 2.71 and 77 with it, and 2.04 and 63 with the rule; the rule costs 0.1% of
decode there (+3.1% against r10 instead of +3.2%). For prompts of 28,000 tokens the extra reads (1.3 and 5.5 GB) are more than a few rows', so another reason may exist there.

## Rule, written before any run

On one node, in the order base, price, price, base. The price is kept if

- both boots with it beat both without it with one request, prose and code together, and whole answers are not slower,
- the first token of no kind of prompt, and decode with four requests, is slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in all four boots.

If the first token is still later, two short boots with `STEPLOG=1` (base and price, groups `straight,long`) show which step the time is in. They are not for timing.
A boot in which the drive's heat counters move is kept, named and repeated. Numbers from here are not compared with those of other nodes.

## For an integrator

`exp/2026-12-28-draft-price-r12` has the same four commits on candidate-91 r12 with the combined build merged in (`c55785fab2b`); the lines added and removed in `spark_ds41` are the same. Its tests have not run yet, nor have those of
`a06dd4cce53`: only the commits before the rule for the first token's step were tested, on r10 (`2026-12-28-better-draft-choice`).

## Commands

About 70 minutes on one node: 10 for the checkout and the tests, four boots of 12 to 15 minutes. It needs the r10 image and the experts prepared for one Spark
(`cache/ds41_expert_slots`, 392 GB on spark-0013) in the main checkout's cache.

One command does the whole turn, from a copy of this folder on the node, with the node's hold already written and its heartbeat kept by somebody else. COMMIT is the head of
`exp/2026-12-28-draft-price`. It stops at the first test or boot that fails. It has not run on a node yet.

```bash
./node.sh COMMIT            # results in ~/draft-price/out: node.log, compare.txt, and a folder for each boot
```

It runs `setup.sh` (a checkout in `~/draft-price/repo`; the main checkout is not changed, only fetched into), `unit.sh`, `arm.sh` for 1-base, 2-price, 3-price and 4-base, then `compare.py` of
`2026-12-28-send-guesses-well` and `by_prompt.py`, which has the first token and the whole answer of each kind of prompt. Only if the first token is still later, in `~/draft-price/repo`:

```bash
E=experiments/2026-12-28-draft-price
STEPLOG=1 $E/arm.sh 5-base-steps base straight,long ~/draft-price/out
STEPLOG=1 $E/arm.sh 6-price-steps price straight,long ~/draft-price/out
```

To clean up: save `~/draft-price/out`, then delete `~/draft-price`. Some files in its `cache` belong to root.
