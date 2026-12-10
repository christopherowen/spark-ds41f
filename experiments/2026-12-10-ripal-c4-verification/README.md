# RealMark RIPAL at C=4 on tp4-ring 1209: which verification path truncates submissions

## Question

RIPAL's "major word corruption" flags on 1209 (`experiments/2026-12-10-ripal-copy-drafts`) are
submissions that stop early: the payload streams correctly, then a stray token lands inside a word
(`gOoS E?` for `GoOsE`), and the model closes the call well short of its 256 words. The report's
examples are the same kind (`rcketr?`, `elknfa? no.`).

Across the nine runs at the recipe's temperature (1.0, top-p 1.0) the flags fall 13 at C=4, 2 at
C=2 and 1 at C=1, with 16 tasks a level. At C=4 each lane holds about 82K tokens of context and
runs its first four tasks; at C=1 one lane runs sixteen tasks up to 104K. A model losing track of
its task should fail more at the deeper context, not less, and should not care how many other
requests share its steps. The one run at temperature 0 had no flag at C=4 (and one at C=1, a
different kind: the lane drifted into another task's rule, dropping vowels while reversing words).
What C=4 at temperature 1 adds is the probabilistic verification of drafts across a batch of
requests: block verification (`rejection_sample_method: block`) of DSpark and copy drafts, which
greedy decoding bypasses.

## Variable

The verification path, one arm each, everything else as released (tp4-ring, 1209):

- `tp4-1209.json` (`released`): block verification, as released.
- `tp4-1209-standard-rejection.json` (`standard`): per-token rejection sampling in its place.
- `tp4-1209-no-spec.json` (`no-spec`): no speculative decoding at all, so every token is sampled
  from the target's own logits; the reference for what the model does at this temperature.

The two changed arms name a verbatim copy of the release's lock, so doctor does not refuse the
deliberate difference as drift.

## Workload

RIPAL as `experiments/2026-12-10-ripal-copy-drafts` ran it (realmark `bf2ea3a`, seed 42, 40,000-word
history, max_tokens 2048, thinking off, tool choice auto), at C=4 only (`--lanes 4 --task-schedule
4:4`, added to `ripal_arm.py`): three runs at the recipe's temperature and one at 0 on each arm's
boot. Expected under the released arm at C=4: about 2.2 flags a run (13 in 6 runs).

## Commands

```sh
ssh dgx1 'cd ~/projects/spark-ds41f && setsid -f scripts/lab.py run --keep-open \
  experiments/2026-12-10-ripal-c4-verification/ripal-c4-verification.json \
  > results/private/lab/ripal-c4-verification.log 2>&1 < /dev/null'
```

## Runs

Pending.
