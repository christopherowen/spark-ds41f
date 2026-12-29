# Lent slots come back sooner: count the free memory on the other CPUs' lists

Status: code and a unit test, not run in an engine. Base: `1e6f109fa1a`, the common tip of the proven changes. One variable: `_take_memory_back` in `expert_slots/cache.py`.

## The fault

On one Spark the last 563 expert slots lend their memory to a prompt of 4,096 tokens and more, and get it back four small steps after it, if 3 GiB stay available then. Otherwise they ask again 256 small steps later.
Until then the engine serves with 563 slots fewer.

In the boot of the common tip with 5,869 slots (`experiments/2026-12-29-window-blocks-and-freed-memory`) this happened after a prompt of nearly the full context and after the prompts of 41,400 and 138,400 tokens:

    563 expert slots stay without memory: 10.17 GiB is available and they need 7.22 (0.11 more waits on the lists of other CPUs)

2.95 GiB would have stayed available instead of 3.00. The message names the missing part: free memory that waits on the lists of the CPUs the engine's thread does not run on. `MemAvailable` leaves it out and the memory guard does not see it.
The slots came back at 03:31:29, 107 s after the full prompt's first refusal at 03:29:42, once Linux had returned enough of it by itself.

The margin is about 1 GiB smaller after a prompt of nearly the full context than before it: with all slots back, 2.96 GiB available against 3.97. 0.44 GiB of that are position tables that only a full context needs.
Where the rest goes is open; the boot of round four takes the memory of each process.

## The change

If the memory on the other CPUs' lists decides, it is brought back first (`empty_cpu_lists`, 14 to 50 ms, already used during the start), and the slots ask with the new number. The limit of 3 GiB stays, and so does the memory guard.
Where it is not enough, or not needed, nothing changes.

## Tests

`test_the_slots_bring_other_cpus_lists_back_if_that_decides` in `packages/spark_ds41/tests/test_prompt_memory.py`: too little on the lists, enough on them, and enough without them.

To see in an engine: `boot.sh` of the folder named above, with this commit. No line "stay without memory" may appear after the full prompt.

## Cluster shapes

- **Acts on:** one Spark (`prefill_memory_slots`). The other shapes lend no slots.
- **Measured on:** nothing yet.
- **To test on the others:** nothing.
