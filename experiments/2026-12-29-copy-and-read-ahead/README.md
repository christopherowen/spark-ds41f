# One engine for three changes: rows written in place, experts read ahead, and a smaller scratch

Status: prepared, not run. This branch is for tests only and is not for merging: it holds the changes and the two measurement patches.

| Change | Branch | State in this engine |
|---|---|---|
| A. The down kernel writes a wave's rows in place, without a copy | `exp/2026-12-29-experts-without-the-copy`, `ab0c8a5fe0b` | `/tmp/copy`: `in place` or `copied` |
| B. Up to 128 of the next layer's experts are read during its attention | `exp/2026-12-29-read-ahead-in-attention-for-candidate-91`, `f2bd0c3ccc9`, with rounds four and five (`ccfd78ff9b5`) | `/tmp/ahead`: `128` or `0` |
| C. The scratch of a prompt step without the plan's own output, which A leaves unused: 2,454 MiB for 3,415, so 219 slots are lent for 304 | `exp/2026-12-29-prompt-scratch-once`, `0d8b724cafa` | `/tmp/copy`: `once`, which is A and C |

The marks of the L2 cache are taken off inside the stream in all states. That is a change of its own on the second branch, and it is measured there.

## Question

The copy took 1.56 s of GPU time in one prompt of 120,000 tokens. While a pass waits for the drive, only a small part of that shows in the time to the first token (0.21 s, calculated). Change B takes
waits for the drive away. Does more of A's 1.56 s show with B than without it? And do the 85 slots that C gives back to the experts show beside both?

## What is expected, written before the run

For the prompt of 138,400 tokens, five chunks:

- A alone: the first token comes 0.2 to 0.5 s sooner.
- A on top of B: sooner by more than A alone, at most by about 1.8 s (1.56 s for 120,000 tokens, scaled by the tokens).
- For 41,400 tokens: 0.05 to 0.4 s, less than two rounds may differ. A difference there counts only if both rounds agree.
- C on top of A and B: about 0.15 s for each full chunk of 32,768 tokens, 0.5 to 0.7 s for the long prompt (calculated from the reads that 85 slots save).

The first boot of B (one Spark, 2026-12-29) changes one of these guesses. With it, the drive reads 40 GB during a full chunk's attention, and a first chunk finds only about 110 of its
384 experts a layer missing when the routes are known. So less waiting hides the GPU's work, and there are fewer waves whose rows are copied. The first raises what A shows, the second lowers it.

## Rule

- Every answer is the same in all states and rounds. Otherwise neither change goes in before the cause is known.
- A goes in if the first token of the longest prompt comes no later than without it, in both rounds and with and without B. Its own kernel timing (`expert_kernels.py copy`) counts as well.
- C goes in if the first token of the long prompt comes no later than with A and B alone, in both rounds.
- B is judged by its own boot, not here. This engine shows only what the two do together.

## When it runs

Directly after the second pair of boots of the read-ahead (about 10:00 UTC on 2026-12-29), on the same node, and only if

- the unit tests of A have passed: the order of launches, and equal bits in two and three waves (done);
- those of C have passed (planned for 08:05 UTC). If not, the state `once` is taken out of `both.py`, and the other four run;
- B has had its first boot (done).

The boots of the candidate come first. If those need all four nodes, this one moves back as a whole.

## How to run it

    HOLDER=<name in the hold file> experiments/2026-12-29-copy-and-read-ahead/boot.sh OUT HHMM

One engine, about 20 minutes. `both.py` sends two prompts of two and five chunks a round, 48 tokens each, temperature 0. It runs the five states forwards and then backwards. The first round after
the start is recorded and not counted. `layers.py` of the second branch then gives the drive's rest and the waits by layer. The state is the last field of each line there.

`copied.patch` goes on top of that branch's `variants.patch`. It brings back the old launches: the down kernel writes into the plan's buffer and `copy_valid_routes` copies the rows. Without `once` it also brings back the larger scratch. Every prompt ends with answer steps, which
give the lent slots back, so each state lends its own number.

## Merge

Without conflicts, also on rounds four and five. A is in `tilelang/moe.py`, C there and in two functions at the top of `expert_slots/cache.py`, B in `expert_slots/cache.py`, `tilelang/mhc.py` and the reader. The merged wave loop was read against A's order of launches, since the copy no longer ends each
wave:

- **Which slots B writes:** those of waves that are done. It waits for the event of the wave before (`prev_ev_box`) and leaves the slots of the running wave alone (`protected_slots`). The event is recorded
  behind the wave's last launch and is reached when everything before it has ended, with or without the copy.
- **What is taken over from the read-ahead** (`claim_read_ahead`) becomes the layer's next wave and is waited for like its other misses, before that wave's gate and up kernel.
- **Between two waves** the masks of the next one are still computed by a PyTorch kernel, which starts only when the last down kernel has ended.
- **Slots for the next wave or for the read-ahead** are chosen before the running wave's down kernels are launched. The event covers the wave before, `protected_slots` the running one.
- **Between the last down kernel and the join** there can be the shared experts, if none of the layer's experts was in memory, and the wait for shared rows. Both are as before.
- **The strips** lie in memory lent by the slots (`borrow_scratch`). Those slots are lent for the whole prompt step in both branches.

## Cluster shapes

| Shape | |
|---|---|
| One Spark | both act; this is the shape that is measured |
| Two Sparks | A acts where a layer reads experts, B on the first chunk only; not measured |
| Three, four and more Sparks | neither acts |
