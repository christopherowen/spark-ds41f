# The later pair counts on round six, four boots of one Spark

**State: prepared, not run.** This branch is for the boots only and is not merged anywhere; the change has its own branch.

| Arm | Package | What it changes | Its branch and record |
|---|---|---|---|
| `base` | `4c8425c8c75`, rounds four to six (`8705c124767`) | - | `exp/2026-12-29-rounds-four-to-six` |
| `counts` | `cb050333893` | The expert pairs are counted behind the layer's launch, in steps of answers and of prompts. Each layer evicts the same experts as before | `exp/2026-12-29-pair-counts-on-round-six`, `9a99713388c`; record `2026-12-29-pair-counts-after-launch` |

Both have one more line of times, for these boots only: `before_launch` in `[expert_pool_timing]`, the time from a layer's routes to its first kernel without waits for the drive. Everything else is the same: profile, image r12, the two tokenizer files of vLLM patch 0061, client.
An earlier plan on round five also had an arm for the head in two passes; the head is in round six now.

## Commands

On one node without a container, with an own hold, in a clean checkout of this branch at `~/projects/draft-price`:

```
PLAN=1 experiments/2026-12-29-pair-count-boots/boots.sh ~/pair-count-out HOLDER END base-1    # what the first start would do
experiments/2026-12-29-pair-count-boots/boots.sh ~/pair-count-out HOLDER END
```

Order `base-1 counts-1 counts-2 base-2`, about ten minutes a boot. Each asks four questions to warm up, 16 single ones (8 of prose, 8 of code, 256 tokens each) and four groups of four, all at temperature 0.

## Expected, and the rule

With one request about 0.45 ms less of a step of about 105 ms (0.4%), with four 0.4 to 0.5 ms less (0.3%).

1. All 32 answers are the same in all boots. The choice of experts is the same by construction, so experts read, drafts and steps must agree too, within what late reads change. If they do not, the cause is found before anything else.
2. It goes in if `before_launch` in `pool-times.txt` is lower in both boots and no group's tokens a second fall beyond the spread of `base`. The gain is smaller than two boots can show in tokens a second, so the pool's own time decides. `host_route_evict` does not help here: it includes the counting
   wherever it runs, and may rise by 0.1 to 0.2 ms for the second call.

## Cluster shapes

The boots are of one Spark. What the change does on other shapes is in its own record.
