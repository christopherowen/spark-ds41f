# One Spark: the late first token right after long prompts

Base: candidate 92 with image r11j (`fdfe60bce68`), on top of `exp/2027-01-02-slot-reserve`. Status: cause found, fix written; the runs with the fix are still to come.

## What was seen

A single short prompt that follows at once after long ones gets its first token later than with revision 9 of the candidate. Three seconds later both are equal. `after.py`, one Spark: eight
prompts of 4,000 tokens with 16 answer tokens, then one of 55 tokens, at once or after 3 s, eight times each. Mean first token in ms, without the first of the eight:

| | At once | After 3 s |
|---|---:|---:|
| r11j (dgx3, dgx4) | 715.8, 713.2 | 428.9, 434.5 |
| revision 9 (dgx4, dgx3) | 685.4, 696.2 | 424.9, 418.2 |
| r11j, all memory back before the fourth step (dgx3) | 685.1 | 424.5 |

## Cause

`diagnosis.txt` writes one line for each step of the engine. Prompts borrow 9 GiB from the expert slots on one Spark (563 of 6,003 slots), and the slots get it back in parts of 256 MiB, 37 in all, beside
the small steps after the prompt. **r11j returned one part a step**, so the next short prompt came while 26 parts were still out. Its step then missed about 340 experts instead of
325 and took 597 ms instead of 573.

How many parts fit beside a step follows from the time of the last small step. But each step that runs the model is followed by a second one that only samples, 2 ms long, and `step()` timed
that one too. So the time was always about 2 ms, in which no part fits, and the least is one. This is a fault of r11i and r11j, whose purpose was to return more at once.

Ruled out by the same lines: writes of saved conversations to the drive (7 MiB or less), and slots without memory (see `exp/2027-01-02-slot-reserve`). About 7 ms that are left outside the prompt's step are the Rust
server's wait for requests that belong together.

## Fix

`GlobalExpertSlotPool.step()` takes the time only of a step that prepared memory, which is what a step of the model does and the sampling does not. `test_only_small_steps_say_how_long_a_step_is` now has the sampling
step after each step. To run: that test with the fix, and with the old file, where it has to fail.

To run: `tp1-steps-paced.json` and `tp1-paced.json` (`after.py`, and `pause.py` for the time that decoding stands still after a long prompt), and two Sparks with the same change.
