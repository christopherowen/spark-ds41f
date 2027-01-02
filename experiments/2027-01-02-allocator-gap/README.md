# The 0.3 GiB that PyTorch neither uses nor gives back

Base: candidate 92 with image r11j (`fdfe60bce68`), one Spark. Status: cause found; the first fix had no effect, the second is still to run.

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

## First try: no effect

`before_lasting_buffer()` gave PyTorch's unused blocks back right before these buffers were made (`1c803b05daf`). Its test passed, and in the engine nothing changed: still
295 MiB, the same two segments with the same owners (2 January, dgx3, `results/48`). At that moment another buffer uses a part of the 112 MiB, so the block cannot go back, and the small
table gets what is left of it. The test had looked only at a block that was wholly unused.

## Fix

These buffers get memory of their own from `cudaMalloc` (`alloc_device_aligned`, which the expert slots use already): the drafter's slot table, the buffer of top-k and the kept prompt rows.
Expected: up to 180 MiB, about 11 experts on one Spark. `tests/test_lasting_buffers.py` now makes the block partly used first.

Next: the tests and `tp1-gap-fixed.json` once more.
