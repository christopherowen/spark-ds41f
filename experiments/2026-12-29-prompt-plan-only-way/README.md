# The plan for long prompts is the only way

**State: proven on two Sparks, ready to merge.** The plan brings the first token 3.6% sooner at 40,000 tokens and 4.0% at 100,000 (`no-pairs` against `proven`). Round four and the plan together bring it 8.4 and 7.1% sooner (`plan` against `proven`). Nothing is slower, all answers are the same.

`expert_offload.prefill_next_use` was a setting: off in the code, on only in one Spark's profile. With it, a long prompt's slots serve only the layers that its next chunks run, and the next layer's experts are
read ahead. If that is better on both shapes that have slots, it has to be the only way. So this change removes the setting, and with it long prompts without a plan.

- **Base commit:** `0201bfbb1b5` (`exp/2026-12-29-round-four`): candidate-91 r18 with the draft price and the earlier rounds. First written on the joint eviction rules (`79fbd19cd5a` on `exp/2026-12-29-prompt-plan-only-way`, for the window's arms); this branch has
  only the plan, without those rules and without pair eviction on two Sparks.
- **Where it acts:** wherever experts live in slots, which is on one and two Sparks. For one Spark nothing changes.

## What goes and what stays

| | Now |
|---|---|
| The setting in `ExpertOffloadConfig`, in the pool, in `scripts/recipe.py` and in `tp1.json` | gone. An engine that is given `false` refuses to start, as with other former settings |
| When a plan starts and ends | as before: at least 4,096 tokens must follow the chunk (`PLAN_MIN_TOKENS_LEFT`), and nobody may decode. A shorter prompt, the last chunk and a prompt beside answers go by the prompts' order, which stays |

Profiles of earlier experiments that name the setting can be read only at their own commit. The other way round, `tp1.json` without the line needs an image with this change: an earlier one would run without
the plan and say nothing. So the merge and the new image belong together.

## Rule, set before the window

The branch is merged if `all`, which runs with the plan, is level or better on two Sparks than `base` in every group. If a group loses, the cause is found and repaired instead of keeping two ways. The setting
comes back only if one and two Sparks really need different behaviour, with the number that shows it.

The group to watch is a prompt of 40,000 tokens. The last chunk has to read the later layers' experts again, and only a few chunks come before it to make up for that. If it loses there and wins at 100,000
tokens, the repair is `PLAN_MIN_TOKENS_LEFT`: the plan then starts only when enough chunks follow. The window measures from which number on.

## Results on two Sparks

dgx1 and dgx2 on 29 December, 64 KiB pages. Record with every boot: `experiments/2026-12-29-two-spark-window` on `exp/2026-12-29-two-spark-test-build`. `base` is r15, `proven` round one of the proven changes (`537981faad1`), both without the plan. `no-pairs` is the
window's test build with the plan, `plan` this branch's package (`263b46c2805`).

| | `base`, 3 boots | `proven`, 2 | `no-pairs`, 1 | `plan`, 1 |
|---|---:|---:|---:|---:|
| First token, 40,000 tokens (s) | 9.02 | 8.72 | 8.40 | 7.98 |
| First token, 100,000 tokens (s) | 17.26 | 17.40 | 16.71 | 16.16 |
| Experts read before it, 40,000 tokens | 4,970 | 5,107 | 3,851 | 3,858 |
| Experts read before it, 100,000 tokens | 5,021 | 5,992 | 3,785 | 3,837 |
| First token, 16,000 tokens: one chunk, no plan (s) | 3.54 | 3.35 | 3.37 | 3.34 |
| Decode, one request, prose and code (tok/s) | 41.7, 58.5 | 43.9, 61.5 | 43.8, 61.4 | 43.8, 61.3 |
| Decode, four, prose and code | 76.0, 99.3 | 78.5, 102.2 | 78.5, 102.6 | 78.5, 102.3 |

| First token sooner by | Compared | 40,000 tokens | 100,000 tokens |
|---|---|---:|---:|
| The plan | `no-pairs` against `proven`, both without round four | 3.6% | 4.0% |
| Round four and the plan together | `plan` against `proven` | 8.4% | 7.1% |

Round four without the plan has not run on two Sparks, so no boot shows the plan's share on top of round four. `no-pairs` also has the eviction rules of the window's test build; in answers it misses the same experts as `proven`, so they do not act there.

- The plan wins from three chunks of 16,384 on, the shortest length that was measured. The last chunk was expected to cost up to 2 s at 40,000 tokens; it does not, so `PLAN_MIN_TOKENS_LEFT` stays as it is.
- The order of a prompt's victims without a plan (`proven`) reads more experts at 100,000 tokens than r15 did. With the plan that loss is gone.
- `plan` is 3 to 5% faster than `no-pairs` with the same experts read. What round four has beside the plan makes the difference, for one the routes that are counted once and the layers that start with the experts they have.
- 109 of 109 answers are the same in all ten boots. The two `proven` boots differ by at most 0.3% at both lengths, the three `base` boots by 0.3%.

## Tests

- In the image of r12 on dgx1 and dgx2 at `263b46c2805`: the expert pool, the plan, the prompts' victims, the slots, the fast decode path, the idle reads, the first fill, the reader's failures, the start without reading, `tests/test_cluster_features.py`, attention,
  Engram, layer segments, the scheduler's two tests of paused and mid-size prompts, the contiguous pool and the position table: 434 passed, 1 skipped, none failed.
- `tests/test_recipe.py` on a machine without a GPU: 62 passed.
- New: `false` is refused. The test that compares reads with and without a plan now leaves out the call that starts one.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, its profile had the setting on | `2026-12-26-expert-read-options` | nothing |
| Two | yes, on prompts with at least 4,096 tokens after a chunk of 16,384 | above | lengths between 20,000 and 40,000 tokens; `tp2-switched`, which has the same slots |
| Three and more | no, no slots | - | nothing |
