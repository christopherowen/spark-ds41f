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

Inside lab window `dgx1-1796939447` on 2026-12-10, nodes at `54ef3181c40`, image
`spark-ds41f:1209`, one boot per arm (the released arm ready in 73 s, no kernels compiled), runs
in the order below. Each lane at C=4 runs four tasks and each task issues one `read_file`; a
mangled path fails and the model retries it, so a run with mangled paths makes more calls.
Results under `results/private/realmark/ripal-c4-verification/`; flags are counted from every
footnote of the run card, mangled paths by `read_file` paths that are not
`/workspace/session-N/file-M.jsonl`.

| Run | Temperature | C=4 decode, t/s (per stream) | Match | Word flags | Mangled `read_file` paths |
|---|---|---|---|---|---|
| `released-1` | 1.0 | 209.0 (52.2) | 97.1% | 0 | 2 of 18 |
| `released-2` | 1.0 | 202.8 (50.7) | 93.3% | 2 (L1/T2, L4/T4) | 1 of 17 |
| `released-3` | 1.0 | 204.5 (51.1) | 86.4% | 2 (L3/T3, L3/T4) | 3 of 19 |
| `released-t0` | 0 | 214.9 (53.7) | 97.3% | 0 | 1 of 17 |
| `standard-1` | 1.0 | 207.9 (52.0) | 84.2% | 2 (L1/T4, L3/T4) | 2 of 18 |
| `standard-2` | 1.0 | 213.3 (53.3) | 92.8% | 1 (L4/T4) | 3 of 19 |
| `standard-3` | 1.0 | 200.9 (50.2) | 86.4% | 3 (L3/T3, L4/T3, L4/T4) | 3 of 19 |
| `standard-t0` | 0 | 214.9 (53.7) | 97.6% | 0 | 1 of 17 |
| `no-spec-1` | 1.0 | 155.1 (38.8) | 84.1% | 3 (L2/T3, L3/T3, L3/T4) | 0 of 16 |
| `no-spec-2` | 1.0 | 159.7 (39.9) | 96.9% | 0 | 0 of 16 |
| `no-spec-3` | 1.0 | 159.9 (40.0) | 96.9% | 0 | 0 of 16 |
| `no-spec-t0` | 0 | 160.2 (40.0) | 97.5% | 0 | 0 of 16 |

## Conclusion

1. **The word flags do not need speculation.** At the recipe's temperature the no-spec arm
   flagged 3 submissions in its three runs, block verification 4 and per-token rejection 6;
   at temperature 0 no arm flagged any. Every arm flags the same tasks, the lanes' third and
   fourth (pig latin, reverse words) at about 82K tokens, so they are the model's own
   temperature-1 early closes on its hardest tasks, not a fault of either verification path.
   The no-spec flags have the speculative ones' form: a `?` inside a word, then a short close
   (`rcket? nope -> rOcKeT` on L3/T4, the report's `rcketr?` task).
   The counts are too few to rank the arms. The released arm's expected 2.2 a run did not
   recur (1.3).
2. **Mangled `read_file` paths do need speculation**, and either verification path mangles
   them: none of 64 calls without it, 7 of 71 with block verification and 9 of 73 with
   per-token rejection, one at temperature 0 in each. That is the target's own wrong
   prediction, not a rejected draft. `experiments/2026-12-11-copy-path-band` replays one
   such request and finds the cause: above 32K tokens each TP rank built its copy-draft hash
   index in a different order, so the ranks verified different copy drafts in the same step
   and the vocabulary-parallel embedding summed different tokens. Candidate-82 r12
   (`473ae68a30d`) builds the index the same on every rank; its six RIPAL runs mangled none of
   192 calls.
