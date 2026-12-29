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
| One, two and four requests, prose or code | 0.0% |
| Eight with prose | 0.0% |
| Eight with code, six groups | +0.5 to +4.8%, mean +2.2 ±0.7% |
| Two that copy (32 rows in every step) | +15% |

- **Rows and reads are those of the engine.** The six code groups check 18.9 rows and read 363 experts a step with the price of 0.20, and 17.3 and 330 with the former price, counted as `2026-12-29-gap-to-the-candidate` counts them. The engine had 18.9 and 363, and 17.3 and 330.
- **The step time is not.** The engine's steps with 320 to 360 missing experts take 1.6 ms for each more, those with 200 to 230 take 1.4 and those with 45 to 77 take 1.2; the replay had 1.46 from 117 on. With a curve through these points the hold gives +3.0 ±0.9%.
- **The gain depends on the questions.** One group of eight can show +0.5% or +4.8%, so the boots ask three.
- Copied text read ahead (in round six) is not in the replay. It may take a part of the gain with two copies.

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
