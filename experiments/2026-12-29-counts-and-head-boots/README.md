# Two changes on round five, six boots of one Spark

**State: replaced, never run.** The head is in round six; the counts have four boots of their own on round six: `exp/2026-12-29-pair-count-boots`. This branch is for the boots only and is not merged anywhere; each change has its own branch.

Two changes wait for the same proof, two boots with and two without. With one common base that takes six boots instead of eight.

| Arm | Package | What it changes | Its branch and record |
|---|---|---|---|
| `base` | `8a2a5628e02`, round five (`306854ebea5`) | - | `exp/2026-12-29-prompt-plan-for-candidate-91` |
| `counts` | `8fe62c7d3ce` | The expert pairs are counted behind the layer's launch, in steps of answers and of prompts. Each layer evicts the same experts as before | `exp/2026-12-29-pair-counts-after-launch`, `7e24ce8cc8f` |
| `head` | `c5f3cc340af` | The best token of a row is found in two passes over 4 bits instead of one over 8, and a step keeps one candidate a row | `exp/2026-12-29-two-pass-head-on-round-five`, `ea89c50ac1e` |

`counts` is a merge of its branch into round five, without a conflict in the package; `head` stands on round five. All three have one more line of times, for these boots only: `before_launch` in `[expert_pool_timing]`, the time from a layer's routes to its first kernel without waits for the drive. Everything else is the same: profile, image r12, the two tokenizer files of vLLM patch 0061, client.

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
2. `counts` goes in if `before_launch` in `pool-times.txt` is lower in both boots and no group's tokens a second fall beyond the spread of `base`. The gain is smaller than two boots can show in tokens a second, so the pool's own time decides. `host_route_evict` does not help here: it includes the counting
   wherever it runs, and may rise by 0.1 to 0.2 ms for the second call.
3. `head` goes in only with a gain in tokens a second beyond the spread of `base`, in both boots. If it does not show, it stays on its branch with its numbers.

## Cluster shapes

The boots are of one Spark. What each change does on other shapes is in its own record.
