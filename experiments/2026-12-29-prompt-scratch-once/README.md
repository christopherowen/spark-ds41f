# A prompt step's scratch holds the experts' result rows once

**Status:** written on 29 December 2026, no test has run yet. Not merged.

**Base:** `ab0c8a5fe0b` (`exp/2026-12-29-experts-without-the-copy`), which it needs. **One variable:** the size of the scratch that a prompt step borrows from the expert slots.

## Why

On one Spark a prompt step from 2,048 rows on borrows its scratch from the last expert slots. Those slots lose their experts for the length of the prompt, and the drive has to read them again. The scratch held a layer's result rows twice:
once as the plan's own output, half the columns wide, and once in full, where a wave's rows wait for the join. Since the 96-row tiles write a wave's rows straight to the second place, nothing uses the first in a layer that is computed in waves.
A layer in a single wave uses the first and not the second. So one place serves both.

## Change

- `tilelang/moe.py`, `routes_offset`: where the result rows can begin. For tiles that write in place that is the plan's own output, the last part of its scratch; for all others it is behind the plan's scratch, as before.
- `expert_slots/cache.py`: `prefill_scratch_bytes` and `_split_prefill_workspace` use it. No setting, no switch.

| One Spark, 32,816 rows | Before | After |
|---|---:|---:|
| Scratch, MiB | 3,415 | 2,454 |
| Slots lent (11.25 MiB each, the gate and up part of a slot) | 304 | 219 |

**Calculated, not measured:** 85 more slots keep their experts during a prompt, about 2.9% of the 2,970 experts that one full pass reads, about 0.15 s a pass. A prompt of 120,000 tokens has four passes and took 38.2 s to its first token.
After the prompt fewer slots are empty, so the first answer steps read a little less too.

## Tests

- `test_a_waves_rows_take_the_place_of_the_plans_own_output`: one and two Sparks, 600 to 32,816 rows. The result rows touch no other part of the scratch; where tiles do not write in place, sizes and places are the old ones. No GPU needed.
- `test_tall_tiles_write_each_wave_in_place`: two and three waves, every second turn in the engine's one scratch. The same bits as one kernel at a time with buffers of their own, and rows of no wave keep the pattern they were filled with.

## Cluster shapes

| Shape | Acts |
|---|---|
| One Spark | prompt steps from 2,048 rows on (1,280 with `exp/2026-12-29-kernels-for-the-ring`) |
| Two Sparks | steps with 96-row tiles in strips, where the pool lends its slots; not looked at how many slots that is |
| Three, four and more Sparks | never: no slots |

## To do

1. The unit tests of `test_tilelang_moe_column_strips.py` and of the expert slots.
2. One boot on one Spark with a prompt of 120,000 tokens, after the boot of its base: first token, experts read, slots lent, answers byte for byte.
