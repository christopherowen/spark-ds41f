# The hold of the step before on rounds four to six, four boots of one Spark

**State: prepared, not run.** This branch is for the boots only and is not merged anywhere; the change has its own branch.

| Arm | Package | What it changes |
|---|---|---|
| `base` | `691166b5d36`, rounds four to six | - |
| `hold` | `14f628b43bd`, `exp/2026-12-29-hold-last-step-for-candidate-91` | What the step before has used is evicted last. Record: `2026-12-29-hold-last-step-for-candidate-91` |

Everything else is the same: profile, 5,869 slots, image r12, the two tokenizer files of vLLM patch 0061, client.

## Commands

On one node without a container, with an own hold, in a clean checkout of this branch at `~/projects/draft-price`:

```
PLAN=1 experiments/2026-12-29-hold-boots/boots.sh ~/hold-out HOLDER END base-1    # what the first start would do
experiments/2026-12-29-hold-boots/boots.sh ~/hold-out HOLDER END
```

Order `base-1 hold-1 hold-2 base-2`, about twenty minutes a boot. `client.py` asks, all at temperature 0:

| Group | Requests |
|---|---|
| `one-prose`, `one-code` | four each, 256 tokens, after four to warm up |
| `four-prose`, `four-code` | one group of four each |
| `eight-code`, `eight-prose` | three and two groups of eight, all of different questions |
| `copy-two`, `copy-one`, `copy-four` | two pairs, one, four; texts of 1,000 to 1,500 tokens |
| `long`, `after-long-prose`, `after-long-code` | two prompts of about 27,000 tokens, a short question right after each |
| `long-beside` | such a prompt beside three answers |

Three groups with code, because the gain depends on the questions: +0.5 to +4.8% by group in the replay.

## Limits, written before the first boot

1. All answers are the same in all four boots.
2. `eight-code`, the three groups together: at least +1.5%, and both boots with the hold faster than both without.
3. No other group is slower in both boots with the hold than in both without, by more than 0.6% of the mean. That is how far the groups of repeated starts were apart in `2026-12-29-gap-to-the-candidate`. Without a size this rule would fail by chance:
   of 2 + 2 equal boots one in six shows such an order in a given group, and there are twelve.
4. The first token of `long`, `after-long-*` and `long-beside` is not later, by the same measure.
5. The lowest free memory while serving is within 0.3 GiB.

It goes into the candidate if all five hold. If only 3 or 4 fails, after long prompts, the next form ends the hold at a prompt's step (`4114a289bc9` on `exp/2026-12-29-one-eviction-rule` does that).

**Expected:** `eight-code` +2 to +3%, `copy-two` up to +15% (less if copied text read ahead already has a part of it), all other groups level, the 24 steps after a long prompt beside answers up to 3% more reads.

## Cluster shapes

The boots are of one Spark. What the change does on other shapes is in its own record.
