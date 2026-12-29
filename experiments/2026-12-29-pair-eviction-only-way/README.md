# Eviction by expert pairs is the only way

**State: this branch only joins the two changes for the arm `all` of the two-Spark window; do not merge it.** The state of this change is in the same file on `exp/2026-12-29-pair-eviction-only-way`.

`expert_offload.pair_eviction` was a setting: off in the code, on only in one Spark's profile, and there is no record of a run on two Sparks. A better way to evict has to be the only one. So this change
removes the setting, and with it the order by use counts alone.

- **Base commit:** `f015b1dd696` (`exp/2026-12-29-wide-steps-by-answer-rule`): the eviction rules and the prompts' order come first.
- **With the other setting:** `exp/2026-12-29-prompt-plan-only-way` changes neighbouring lines. `exp/2026-12-29-expert-slots-one-way` is both, merged; its code is the sum of the two and nothing else.
- **Where it acts:** wherever experts live in slots, which is on one and two Sparks. For one Spark nothing changes.

## What goes and what stays

| | Now |
|---|---|
| The setting in `ExpertOffloadConfig`, in the pool, in `scripts/recipe.py` and in `tp1.json` | gone. An engine that is given `false` refuses to start, as with other former settings |
| Eviction without weights in steps of answers | gone, in Python and in C |
| More than 1,024 experts a layer, more than 16 experts a row, a layer with more experts than the pool's others | an error. Before, the first turned the weights off without a word, and the other two left the layer out |
| Steps that run a prompt | their own order, as before; they never used the weights |

Profiles of earlier experiments that name the setting can be read only at their own commit.

**An older image is refused.** One from before this change would read `tp1.json` without the line as "off", run without the weights and say nothing. The start compares the image's label
`spark_ds41.tree` with the profile's, but that alone does not help: the profile still named the package of r14, and an image with r14's labels was taken. So `tp1.json` now names this
branch's own package. Checked with `local_image` of `spark_ds41f/cluster.py` and docker's answer put in: r14's labels are refused, this branch's are taken. After a merge the package is another
one again; `bin/spark build prepare --lock`, which the next image needs anyway, writes the new label. A test profile that extends `tp1.json` and mounts the package over an older image has to
name that image's label itself.

## Rule, set before the window

The branch is merged if `all`, which runs with the weights, is level or better on two Sparks than `base` in every group. If a group loses, the cause is found and repaired instead of keeping two ways. The
setting comes back only if one and two Sparks really need different behaviour, with the number that shows it.

The group to watch is four short code questions at once: in a simulation of the pair counts their first step misses more experts on two Sparks.

## Tests

To run in the image before the merge: `tests/test_cluster_features.py`, `tests/kernels/moe/` and the repository's `tests/test_recipe.py`. New ones: every pool has weights; 1,025 experts, a wider layer and 17
experts a row are refused; `false` is refused. The two tests of the old limits are gone.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, its profile had the setting on | - | nothing |
| Two | yes | replays: 5 to 12% fewer missing experts in every group (`2026-12-29-pair-weights-by-rows`); no boot | the window's arms `all` and `no-pairs` |
| Three and more | no, no slots | - | nothing |
