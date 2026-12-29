# Eviction by expert pairs is the only way

**State: written on the newest round, no test and no boot on this code. Waits for a repair.** An earlier form ran in the two-Spark window and lost in one group, see below. The repair follows as its own commit; then unit tests and two boots on two Sparks.

`expert_offload.pair_eviction` was a setting: off in the code, on only in one Spark's profile. A better way to evict has to be the only one. So this change removes the setting, and with it the order by use counts alone.

- **Base commit:** `306854ebea5` (`exp/2026-12-29-prompt-plan-for-candidate-91`: round four and the prompt plan), with `7e24ce8cc8f` (`exp/2026-12-29-pair-counts-after-launch`) merged. The later counts belong before it: on two Sparks the counting would otherwise cost more with one
  request than the saved reads give back.
- **Earlier form:** `exp/2026-12-29-pair-eviction-only-way`, for the window's test build. It also had the eviction rules of `2026-12-29-one-eviction-rule`, which are not here.
- **Where it acts:** wherever experts live in slots, which is on one and two Sparks. For one Spark nothing changes.

## What goes and what stays

| | Now |
|---|---|
| The setting in `ExpertOffloadConfig`, in the pool, in `scripts/recipe.py` and in `tp1.json` | gone. An engine that is given `false` refuses to start, as with other former settings |
| Eviction without weights in steps of answers | gone, in Python and in C |
| More than 1,024 experts a layer, more than 16 experts a row, a layer with more experts than the pool's others | an error. Before, the first turned the weights off without a word, and the other two left the layer out |
| Steps that run a prompt | their own order, as before; they never used the weights |

Profiles of earlier experiments that name the setting can be read only at their own commit.

**`tp1.json` no longer names the setting, so an older image would run one Spark without the weights and say nothing. The merge and the new image belong together.** This branch leaves the image's name and its package label alone; whoever builds the image writes them.

## What two Sparks showed

The window's arm `all` (`2026-12-29-two-spark-window` on `exp/2026-12-29-two-spark-test-build`) against `proven`, two boots each, 109 of 109 answers the same. `all` also has the prompt plan and the other eviction rules; the plan alone (`no-pairs`) is level with `proven` in every row of this table.

| | `proven` | `all` | |
|---|---:|---:|---:|
| Decode, four, code (tok/s) | 102.2 | 106.2 | +3.9% |
| Decode, two copies beside two answers | 140.7 | 147.8 | +5.0% |
| Decode, four, prose; eight | 78.5; 105.9 | 79.3; 107.2 | +1.0%; +1.3% |
| Decode, one request, prose; code | 43.9; 61.5 | 43.4; 61.1 | -1.2%; -0.6% |
| Experts read for 1,000 tokens, four, prose; code | 6,140; 6,905 | 4,700; 4,710 | -23%; -32% |
| First token, four short code questions at once (s) | 0.335 | 0.232 | -31% |
| First token, four prose questions at once (s) | 0.713 | **0.819** | **+15%** |

- **One request:** the counting costs 0.8 to 1.0 ms of host time a step, more than the drive gives back. The merged change moves most of it behind the layer's launch.
- **Four prose questions** came right after answers in code. While code is written, the pairs evict prose's experts more thoroughly, and the next prose prompt reads 868 instead of 738 of them. Before a first token an expert costs about 0.8 ms on two Sparks, in answers 0.2 to 0.4 ms. The weights
  were tuned with both at the same price. The repair is a lowest weight, or a larger share of prompts' experts that is held, chosen by a replay with these prices for both shapes.

## Rule

Set before the window: it is merged if it is level or better on two Sparks in every group. If a group loses, the cause is found and repaired instead of keeping two ways. So with the repair, in two boots against round four with the plan:

1. Four prose questions after code get their first token no later than without pairs, beyond the spread of the boots.
2. One request is not slower in either text.
3. The gains with four requests and with copies stay.

## Tests

To run in the image before the boots: `tests/test_cluster_features.py`, `tests/kernels/moe/` and the repository's `tests/test_recipe.py`. New ones: every pool has weights; 1,025 experts, a wider layer and 17 experts a row are refused; `false` is refused. The two tests of the old limits are gone.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, its profile had the setting on | - | nothing for the setting; the repair acts there too |
| Two | yes | above, in its earlier form | this code with the repair |
| Three and more | no, no slots | - | nothing |
