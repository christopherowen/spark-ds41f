# The experts of the step before leave the slots last

**State: on rounds four to six (`691166b5d36`), alone. Unit tests and boots open.** The boots are on `exp/2026-12-29-hold-boots`.

| Commit | What |
|---|---|
| `db852127452` | The rule (`c0c41aece75` of `exp/2026-12-28-hold-last-step`) |
| `14f628b43bd` | Its repair (`d62773ca095`): a layer's first run holds what this step has used, not everything that was ever used |

Left out of this branch: the newer half of the slots kept only while steps are narrow (`c6dd16df650`) and each request's own use counts, which are to stand on this change.

## What it does

A decode step with missing experts takes slots from others. It protected the newer half of the slots and chose among the rest by value. A step of 28 to 32 rows uses 3,000 to 3,300 experts, more than half of the slots of one Spark. So it evicted experts
that the step before had used, and the next step read them again.

Now what has been used since the running layer ran the last time is evicted after everything else, in steps of answers and of prompts. The time is the layer's own and not a number of ticks, because the drafter's layers count as well.
No answer changes, only which experts stay in memory. No setting, nothing fitted.

## What replays say

28 recorded answers of 29 December's stack, in groups as the boots ask them, 5,609 slots for the model. Tokens a second with the hold against without, at the same draft price of 0.20:

| Group | Change |
|---|---:|
| Eight with code, six groups in three orders | +2.4 ±0.4%, **an upper value; about 1% is likely** |
| Eight with prose | 0.0% |
| One, two and four requests, prose or code | 0.0% |
| Two that copy (32 rows in every step) | +15.7 ±0.1%, replay only |
| Four that copy | +0.7 ±0.1% |

The time of a step is that of 332 steps recorded in the engine (58 ms + 1.44 an expert read on demand + 0.77 an expert read ahead; `experiments/2026-12-29-draft-price-for-candidate-91`, section "Other prices").

- **Why 2.4% is too high.** Most of it comes from steps that read 500 experts and more. In the engine 5 of 104 steps of eight code requests were that wide, in the replay 23%. At equal reads a step both evict about the same. With the engine's share of wide steps
  about 1% is left.
- **What the 15.7% rests on.** Two copies run in steps of exactly 32 rows, the widest that the rule for answers takes, and miss 644 experts a step without the hold and 553 with it. No boot has shown it. Copied text read ahead (in round six) is not in the
  replay and may take a part of it.
- **Four copies gain little,** because their steps of 33 rows and more go by the rule for prompts, which already keeps what the step before used. A replay that applies the rule for answers up to 64 rows shows +11.6% here; that is the limit of two Sparks, not of one.
- **The gain depends on the questions,** so the boots ask three groups of eight.

**What decides:** a recording in the engine first (`evictions/` on `exp/2026-12-29-hold-boots`), then the boots. The limits are written there.

**A known price:** after a long prompt beside running answers the hold also keeps the prompt's last chunk. In replays of prompts of 30,000 and 120,000 tokens the next 24 decode steps missed 3% more experts.

## Tests

- `test_a_wide_step_keeps_the_experts_of_the_step_before`: more experts held than the protected half has, in C and in Python, in decode and prompt steps.
- `test_fast_host_route_and_victim_select_bit_exact_with_python_path`: the time of the last run is the layer's own, whatever else ticks in between.
- `test_pool_prefill_current_chunk_recency_prevents_cross_layer_ping_pong` fails without the repair.

## Cluster shapes

| | One Spark | Two | Three and four |
|---|---|---|---|
| Acts | yes | yes, but 32 rows use less than half of the slots | no, all experts are in memory |
| Measured | replays | a replay shows no change in any group | nothing to measure |
| Left to test | unit tests, two boots with it and two without | that no group is slower, with the next boots of two Sparks | nothing |
