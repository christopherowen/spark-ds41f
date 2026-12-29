# One Spark: know the next step's experts and tokens beforehand

- **Date:** 2026-12-29
- **Status:** open; recorded, the fits run
- **Base commit:** `46bd4894738` (`exp/2026-12-28-better-draft-choice`, for its replays); the recording runs candidate-91 r10 (`3110838d417`), shape `tp1`, 64 KiB pages, one request at a time
- **Builds on:** `2026-12-28-better-draft-choice` (what a better choice of drafts would give, and what serving alone cannot learn), `2026-12-28-read-two-layers-ahead` (reads ahead within a step),
  `2026-12-28-send-guesses-well` (the read-ahead that is built), `2026-12-28-experts-of-unverified-drafts` (the question for the next step's reads)

## Question

One Spark holds about a third of the experts and waits for about 50 missing ones in every decode step. How much of that can be avoided by knowing beforehand which drafts are right and which experts the
next rows use, with small models that are fitted offline on the drafter's and the model's hidden states? Four uses of the same knowledge:

- a) a better chance for each draft, so that fewer wrong ones are verified; and, new, a row that stops partway through the step once the model's own middle layers show that its draft is wrong,
- b) the experts of the next step's rows, read in the drive's idle time,
- c) the same names in the choice of what leaves memory,
- d) all of it together, because the gains overlap.

The drafter is neither trained nor changed, and no answer changes: a guess decides only what is read, kept or verified. **Whatever is fitted here is fitted offline**, and has to be fitted again for another checkpoint.

## Rule, written before any fit

- Every number of a fit is for prompts that the fit has not seen: three folds by prompt, prose and code apart, so a third is always held back.
- Limits of a policy are chosen on fold 0 and judged on folds 1 and 2.
- A change is judged by the replayed tokens per second against the engine as it is (its own confidence, its own look-ahead), over four first positions of each answer. There is no least gain: what gains by more than its error is worth a boot.
- What is built gets boots in the order without, with, with, without on one node, and is kept if both boots with it beat both without in decode with one request, nothing else gets slower beyond the spread, and every answer at temperature 0 is the same.
- A stopped row counts as rejected. A right row that is stopped by mistake costs speed only.

## Recording

`record.sh` starts r10 with `route_log.patch` in a container of its own and runs `client.py`. One token of each step is kept, so every position of a text shows the seven drafts that the engine would make there.
For every position: the drafts and their confidences, the drafter's state behind each, the model's last state, the routes of all 40 layers for each row that runs (a draft runs down to a survival of 0.01), the missing experts, and, new,
**the router inputs of all 40 layers** for each row. 3.3 MB a position. The patch only measures; it is not applied on this branch.

```bash
experiments/2026-12-29-know-the-next-step/record.sh all-1 ~/know-the-next-step-out 52
```

Runs:

- `failed-1`, 00:02 UTC: the engine stopped during its start. The recorder took the layer's input in its packed form. Fixed, and tested since with `test_route_log.py` before a boot.
- `all-1`, 00:04 UTC: the recording. All 64 planned prompts and 4 of the 84 extra ones, 8,459 positions. It ended early, at 00:32 instead of 00:57 UTC: a trial of the fit scripts on the same node took 1.4 GB while the
  engine left 4.4 GB free, 2.8 GB were free when the engine stopped, and its memory guard acts at 3 GiB. The guard kept no evidence, so this cause is inferred from the times. The unfinished 69th answer is left out.

## The replay

`sim.py` joins the two replays of 2026-12-28: the slot pool with its real scores and victims, and the drive and layer times of the look-ahead's replay with the constants fitted there on r10. New in it: a named expert takes a slot when its
read is queued, names can come from before the step and be meant for the next one, a row can stop after any layer, and expected uses can count in the choice of victims. The experts of rejected drafts stay in memory, as in the present stack.
`walk.py` takes an answer through it. A step whose drafts are cut at a survival of 0.3 and that has no reads ahead is the plainest case.

## Commands

On the node, in the image, without network (`DATA` is the folder of the unpacked recording, `MODEL` the checkpoint):

```bash
python3 unpack.py all.pkl all.inputs client.json $MODEL $DATA && python3 layers.py all.inputs $DATA && python3 held.py
python3 ceiling.py; python3 belady.py                       # what perfect knowledge would give
python3 right.py right.npz                                  # a) before the step and seen from each layer
python3 names.py names; python3 soon.py names               # b) and c)
python3 gains.py base|chance|stop|names|all right.npz names # the replays
```

## Cluster shapes

- **Acts on:** shapes whose experts do not all fit in memory: `tp1`, and to a smaller degree `tp2`.
- **Measured on:** `tp1` only, in replays of a recording on one node.
- **To test on the others:** `tp2`: the ranks must agree on which rows stop and on what leaves memory, so the names and the chance have to come from the same numbers on both. On three and four Sparks all experts are in memory; there a stopped
  row could save its row time only.
