# Memory of prompts just under 4,096 tokens on one Spark

Status: point 2 is written with its tests, nothing has run yet. Point 1 waits for a recording of one prompt of 4,040 tokens.

Base: `8090b70965a` (candidate-91 r14 with its fixes). Branch: `exp/2026-12-29-memory-of-middle-prompts`. One Spark (`tp1`), 64 KiB
pages, 5,640 slots of 15.4 MiB, of which the last 526 lend their memory to prompt steps of 4,096 rows and more.

## The problem

Measured on dgx2 with the image of r12 (`shared-kv-blocks`, boot `base-1`), each prompt new to the engine:

| prompt, tokens | lowest available memory, GiB |
|---:|---:|
| 787 | 2.94 |
| 1,875 | 2.62 |
| 4,044 | 2.32 |
| 5,774 (the slots make room) | 3.15 |

The memory guard stops the engine at 2 GiB. Steps of 1,024 to 4,095 rows run beside all the slots, so this is the tightest
point while serving, and it limits the number of slots.

In the same boot, after a prompt of 4,105 tokens: "526 expert slots stay without memory: 9.63 GiB is available and they need
6.66". That was 0.03 GiB too little to leave 3 GiB, and all 526 slots stayed away for 256 steps, about 80 seconds.

## 1. Less memory at the peak of a step of 1,024 to 4,095 rows

Open. First the split between what PyTorch really uses and what lies on the CPUs' lists: the boots of
`2026-12-29-memory-on-one-cpu` end with two such prompts, each right after one of 30,000 tokens, and record both.

## 2. As many slots as fit come back, and the others soon

**Would counting this CPU's list have been enough?** r12 did not count it; the base of this branch does. The engine emptied
PyTorch's cache right before it looked, so part of that memory lay on this CPU's list. 31 MiB there would have been enough, and
recordings of serving on dgx4 show 115 to 294 MiB on the lists at such points. So very probably yes, but `base-1` recorded no
lists, and the next shortage can be larger. The rule itself was the fault: all slots or none, then a long wait.

**The change** (`expert_slots/cache.py`):

- `_take_memory_back` gives memory to as many slots as leave `MEMORY_BACK_MIN_AVAILABLE` (3 GiB, as before) available. The prompt
  buffers' memory counts as room, because it is freed first. If not even one slot fits, nothing moves.
- The others look again every 16 small steps instead of after 256. A look reads two files under `/proc` and does not stop the
  GPU. Only if 8 more slots fit, or all that are missing, the memory moves.
- `_MappedDeviceArray.map_tail(nbytes)` maps a part of the tail; `unmap_tail` frees all parts.
- A long prompt that starts while some slots are still without memory takes back exactly what the others got.

With enough memory for all slots nothing changes: the same calls in the same order.

**Tests.** `test_as_many_slots_as_fit_get_their_memory_back` (real GPU memory; too little for all, no stop of the GPU while nothing
fits, then all) and a part of `test_a_planned_prompt_reads_less_and_computes_the_same` (real experts: outputs equal the reference
while half of the lent slots have memory). `test_memory_goes_and_comes_back` follows the new interval.

## Results

None yet.
