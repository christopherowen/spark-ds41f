# Expert slots laid out by memory half, once, at the start

**Status: open.**

- Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
  (`experiments/2026-12-27-candidate-91/tp1-4k.json`, 5,472 expert slots in GPU memory).
- One variable: which physical memory the engine's slot pool puts behind its addresses. No arithmetic, no address of a tensor and no choice
  of a victim changes.

## Where the question comes from

A Spark's memory is two halves of 64 GiB with the border at `0x1080000000`, and the GPU reads memory that lies in one of them 7 to 9% faster than
memory that mixes both (`exp/2026-12-27-page-kind-sort`). `exp/2026-12-28-layer-experts-in-one-half` timed the engine's expert kernels with a
layer's experts in chosen slots: a step of 40 layers was 0.88 to 0.93 ms shorter with W1/W3 in one half and W2 in the other at 3 live rows, 1.1 to
1.2 ms at 4. It was not built, because it wanted to steer which slot an expert gets, at every eviction.

If instead all W1/W3 parts of all slots lie in one half and all W2 parts in the other, every expert of every layer has the good layout, whatever is
evicted. Nothing has to be done while serving.

## Questions

1. Do the sizes allow it? W1/W3 of 5,472 slots are 60.1 GiB, W2 30.1. Free memory after the clean-up of `cluster start`: about 54 GiB in the upper
   half and 52 in the lower in blocks of 2 MiB and more, and about 9 GiB in smaller pieces from both.
2. What is it worth in the engine's kernels, and why was the upper half better than the lower? Candidates: the kernels' other buffers lay in the upper
   half too; the slots of the lower half were made of smaller pages; something else uses the lower half.
3. Can the engine find the half of its memory by itself, without root, in a few seconds at the start?
4. Does the memory come back to the same half after a long prompt had it (`prepare_memory`)?
5. What does it give the engine in decode and in prompts?

## What counts as a gain, written before the first run

- Kernel timing: a layout is better if every round's saving has the same sign.
- Engine: two boots with and two without, in the order without, with, with, without, on one node. A gain counts if both boots with it beat both
  without it. There is no smallest gain. Nothing else may be slower on both boots by more than the two boots without it differ.
- All answers at temperature 0 are the same bytes. Lowest `MemAvailable` is not lower than without it beyond the spread.

## Plan

1. `halves_probe.cu`: plain reads from sets of pieces with known physical addresses. The rate against the share in the upper half, with a little other
   traffic in either half, with small pages; the cost of memory in handles of 2 to 32 MiB; how well timing alone tells the halves.
2. `placed_experts.py`: the engine's expert kernels over 40 layers with W1/W3, W2 and the small buffers each in a chosen half.
3. The layout in `expert_slots/cache.py`, tests, four boots.

