# The plan for long prompts is the only way

**State: this branch only joins the two changes for the arm `all` of the two-Spark window; do not merge it.** The state of this change is in the same file on `exp/2026-12-29-prompt-plan-for-candidate-91`.

`expert_offload.prefill_next_use` was a setting: off in the code, on only in one Spark's profile. With it, a long prompt's slots serve only the layers that its next chunks run, and the next layer's experts are
read ahead. If that is better on both shapes that have slots, it has to be the only way. So this change removes the setting, and with it long prompts without a plan.

- **Base commit:** `f015b1dd696` (`exp/2026-12-29-wide-steps-by-answer-rule`): the eviction rules and the prompts' order come first.
- **With the other setting:** `exp/2026-12-29-pair-eviction-only-way` changes neighbouring lines. `exp/2026-12-29-expert-slots-one-way` is both, merged; its code is the sum of the two and nothing else.
- **Where it acts:** wherever experts live in slots, which is on one and two Sparks. For one Spark nothing changes.

## What goes and what stays

| | Now |
|---|---|
| The setting in `ExpertOffloadConfig`, in the pool, in `scripts/recipe.py` and in `tp1.json` | gone. An engine that is given `false` refuses to start, as with other former settings |
| When a plan starts and ends | as before: at least 4,096 tokens must follow the chunk (`PLAN_MIN_TOKENS_LEFT`), and nobody may decode. A shorter prompt, the last chunk and a prompt beside answers go by the prompts' order, which stays |

Profiles of earlier experiments that name the setting can be read only at their own commit.

**An older image is refused.** One from before this change would read `tp1.json` without the line as "off", run without the plan and say nothing. The start compares the image's label
`spark_ds41.tree` with the profile's, but that alone does not help: the profile still named the package of r14, and an image with r14's labels was taken. So `tp1.json` now names this
branch's own package. Checked with `local_image` of `spark_ds41f/cluster.py` and docker's answer put in: r14's labels are refused, this branch's are taken. After a merge the package is another
one again; `bin/spark build prepare --lock`, which the next image needs anyway, writes the new label. A test profile that extends `tp1.json` and mounts the package over an older image has to
name that image's label itself.

## Rule, set before the window

The branch is merged if `all`, which runs with the plan, is level or better on two Sparks than `base` in every group. If a group loses, the cause is found and repaired instead of keeping two ways. The setting
comes back only if one and two Sparks really need different behaviour, with the number that shows it.

The group to watch is a prompt of 40,000 tokens. The last chunk has to read the later layers' experts again, and only a few chunks come before it to make up for that. If it loses there and wins at 100,000
tokens, the repair is `PLAN_MIN_TOKENS_LEFT`: the plan then starts only when enough chunks follow. The window measures from which number on.

## Tests

To run in the image before the merge: `tests/test_cluster_features.py`, `tests/kernels/moe/` and the repository's `tests/test_recipe.py`. New: `false` is refused. The test that compares reads with and without a
plan now leaves out the call that starts one.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, its profile had the setting on | `2026-12-26-expert-read-options` | nothing |
| Two | yes, on prompts with at least 4,096 tokens after a chunk of 16,384 | no | the window's arms `all` and `no-plan`, at 40,000 and 100,000 tokens |
| Three and more | no, no slots | - | nothing |
