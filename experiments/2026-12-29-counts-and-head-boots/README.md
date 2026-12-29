# Two changes on round four, six boots of one Spark

**State: prepared, not run.** This branch is for the boots only and is not merged anywhere; each change has its own branch.

Two changes wait for the same proof, two boots with and two without. With one common base that takes six boots instead of eight.

| Arm | Package | What it changes | Its branch and record |
|---|---|---|---|
| `base` | `5f7a1a93e8c`, round four | - | `exp/2026-12-29-round-four` |
| `counts` | `750a782df1a` | The expert pairs are counted behind the layer's launch, in steps of answers and of prompts. Each layer evicts the same experts as before | `exp/2026-12-29-pair-counts-after-launch`, `7e24ce8cc8f` |
| `head` | `c008935c319` | The best token of a row is found in two passes over 4 bits instead of one over 8, and a step keeps one candidate a row | `exp/2026-12-29-two-pass-head-for-candidate-91`, `c1da1687bb8` |

Both arms are merges of the branch into round four. Git merged the packages without a conflict. Everything else is the same: profile, image r12, the two tokenizer files of vLLM patch 0061, client.

## Commands

On one node without a container, with an own hold, in a clean checkout of this branch at `~/projects/draft-price`:

```
PLAN=1 experiments/2026-12-29-counts-and-head-boots/boots.sh ~/counts-head-out HOLDER END base-1    # what the first start would do
experiments/2026-12-29-counts-and-head-boots/boots.sh ~/counts-head-out HOLDER END
```

Order `base-1 counts-1 head-1 head-2 counts-2 base-2`, about ten minutes a boot, one hour in all. If time runs out, the last boots are left out and can follow with their names as arguments; two boots of `base` are needed for either arm.

Each boot asks four questions to warm up, 16 single ones (8 of prose, 8 of code, 256 tokens each) and four groups of four, all at temperature 0.

## Expected, and the rule

| | `counts` | `head` |
|---|---|---|
| Time of a step with one request, of about 105 ms | about 0.45 ms less, 0.4% | about 1.3 ms less, 1.2%, by the GPU's marks on an older build |
| With four requests | 0.4 to 0.5 ms less, 0.3% | less in steps of 5 to 8 rows, nothing in wider ones |

1. All 32 answers are the same in all boots. The choice of experts and of tokens is the same by construction, so experts read, drafts and steps must agree too, within what late reads change. If they do not, the cause is found before anything else.
2. `counts` goes in if `host_route_evict` in `pool-times.txt` falls in both boots and no group's tokens a second fall beyond the spread of `base`. The gain is smaller than two boots can show in tokens a second, so the pool's own times decide. They end at the launch: the counting itself then no longer shows in them, and the
   tokens a second have to show that it does no harm there.
3. `head` goes in only with a gain in tokens a second beyond the spread of `base`, in both boots. If it does not show, it stays on its branch with its numbers.

## Cluster shapes

The boots are of one Spark. What each change does on other shapes is in its own record.
