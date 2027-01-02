# The 0.3 GiB that PyTorch neither uses nor gives back

Base: candidate 92 with image r11j (`fdfe60bce68`), one Spark. Status: cause found, fix written and unit-tested; not yet measured in the engine.

## What holds it

`tp1-gap.json` adds a diagnosis over `expert_slots/cache.py` (`overlay/`): after each return of the slots' memory it writes down every segment of PyTorch's, its blocks, and where they were allocated.
On 2 January, after the start and prompts of several lengths, 9,973 MiB were allocated and 10,268 reserved. Of the 295 MiB between them:

| MiB | In | Held by |
|---:|---|---|
| 110 | a segment of 112 | one table of 1.59 MiB, `make_slot_mappings` in `DFlash.set_attn` |
| 68 | a segment of 128 | the buffer of top-k (24 MiB) and the kept prompt rows (20 and 8) |
| 90 | the recorded graphs' own pool | nothing at that moment, but the graphs use these addresses when they run: it has to stay |
| 27 | small remainders | |

The rounding inside blocks is another 25 MiB. It did not grow over six looks.

A small buffer that stays takes its memory from an unused block if one is large enough. That segment can then never go back.

## Fix

`before_lasting_buffer()` (`worker/mem_utils.py`) gives PyTorch's unused blocks back right before these three are made, so that each gets a segment of its own size. Some 10 ms, once each.
Expected: up to 180 MiB, about 11 experts on one Spark.

`tests/test_lasting_buffers.py` shows both sides on a Spark: without the call 1.6 and 24 MiB keep a segment of 112, with it at most their own. The tests of the touched files pass
(100: top-k, the kept prompt rows, the drafter's inputs).

Next: `tp1-gap-fixed.json`, the same diagnosis with the fix.
