# Eviction by expert pairs is the only way

**State: written on round seven, unit tests passed; two boots on two Sparks are open.** An earlier form ran in the two-Spark window: a net gain with one and with several requests, one group slower. It goes in with that loss, which has a repair of its own.

**The known loss:** four prose questions at once, right after answers in code, get their first token 13 to 15% later on two Sparks (0.82 instead of 0.71 s). No constant repairs it, see "The loss and its repair".

`expert_offload.pair_eviction` was a setting: off in the code, on only in one Spark's profile. A better way to evict has to be the only one. So this change removes the setting, and with it the order by use counts alone.

- **Base commit:** `9a99713388c` (`exp/2026-12-29-pair-counts-on-round-six`: rounds four to six and the later pair counts). The later counts belong before it: on two Sparks the counting would otherwise cost more with one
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
- **Four prose questions** came right after answers in code. While code is written, the pairs evict prose's experts more thoroughly, and the next prose prompt reads 868 instead of 738 of them.

## The loss and its repair

Before a first token a missing expert costs about 0.8 ms on two Sparks, in answers 0.4 ms with one request and 0.2 ms with four. The weights were tuned with both at the same price. A replay of the recorded boots with these prices (`2026-12-29-know-the-next-step`, `runs/replays/other-price.txt` and
`other-pairs.txt`, 10,240 slots) tried eleven combinations of the share of a prompt's experts that is held and their lowest weight:

- **None repairs the four prose questions.** What saves reads before the first token costs more in the same group's answers. The closest one (held from 50% on) closes less than half of the gap, adds 14% to the reads in that group's answers, and loses on one Spark.
- **Without pair weights** the drive's time is 5.4% higher with one request and 8 to 9% higher with several. So the weights stay a gain, and the constants stay as they are.
- **The repair is to read in the pause before a question** (`exp/2026-12-29-idle-reads-for-short-questions`): in its replay the first step of four questions reads 14 to 32% fewer experts, 8 to 15% are needed. It acts only when there is a pause, and on two Sparks both nodes first have to agree on the reads.

These are counts of a replay times measured prices, not times of an engine.

## Rule

Set before the window: it is merged if it is level or better on two Sparks in every group. Changed on 29 December after the replay: it goes in as a net gain, with the loss written down. Two boots with it against the same base without it have to show that

1. all answers are the same;
2. one request is not slower in either text, now that the counts run behind the launch;
3. the gains with four requests and with copies stay;
4. the first token of the four prose questions is not later than the 15% above.

## Tests

To run in the image before the boots: `tests/test_cluster_features.py`, `tests/kernels/moe/` and the repository's `tests/test_recipe.py`. New ones: every pool has weights; 1,025 experts, a wider layer and 17 experts a row are refused; `false` is refused. The two tests of the old limits are gone.

**Run on dgx2 on 29 December at `7d9c84a3869`, image r12: 154 passed, none failed,** in 13 files of `tests/kernels/moe/` and beside it that touch the slot pool (pool, copied text, prompt plan, victims, idle reads, first fill, slots, reader failures) and in
`test_cluster_features.py`. `tests/test_recipe.py` and `test_image_code.py` passed on another machine: 76. The other files of `tests/kernels/moe/` have not run on this branch.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, its profile had the setting on | - | nothing |
| Two | yes | above, in its earlier form | this code: two boots with it and two without |
| Three and more | no, no slots | - | nothing |
