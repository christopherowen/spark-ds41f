# Memory of prompts just under 4,096 tokens on one Spark

Status: both parts are written, and their unit tests pass on a GPU. No engine has run with them yet: `visit.sh` needs a node for about 20 minutes.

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

**What takes the memory.** Recorded on dgx4 in boot `old-1` of `2026-12-29-memory-on-one-cpu`: `8090b70965a`, 5,640 slots, each prompt
new to the engine. PyTorch's numbers were read in the engine before and after each step.

| rows of the step | before it | taken from the driver | in use at the peak | available before | after | on this CPU's list |
|---:|---|---:|---:|---:|---:|---|
| 2,000 | with the cache of a step of 4,040 | 516 MiB | 358 MiB | 3,256 MiB | 3,521 | 21, then 16 MiB |
| 2,499 | after a long prompt | 506 MiB | 343 MiB | 3,903 MiB | 3,569 | 26, then 3 MiB |
| 4,040 | after a long prompt | 820 MiB | 554 MiB | 4,078 MiB | 3,256 | 18, then 21 MiB |
| 4,070 | with the cache of a step of 2,499 | 826 MiB | 557 MiB | 3,569 MiB | 3,239 | 3, then 23 MiB |

So the drop is PyTorch's own memory, not memory on lists. The largest pieces at the peak of 4,041 rows are the product of the first
Engram layer (197 MiB), its prepared rows (158), the hidden state of four streams (158) and a matrix product (40). Another 270 MiB
are gaps between blocks. PyTorch keeps all of it until the next step of such a size.

**Another way that gives less.** The two Engram pieces could use the slots' memory that the experts' scratch borrows in the same step. Replaying the
recorded allocations of `new-1` without them, the peak falls only from 553 to 472 MiB, because the attention's output comes next (416 without that
as well). Lending slots covers the whole step.

**The change** (`expert_slots/cache.py`): before such a step the last slots lend 900 MiB (59 of 5,640 slots), if all or some of the
526 have their memory. PyTorch's cache is emptied first, as before. After four small steps they get it back, together with what PyTorch
has cached. The last slots are mapped as a part of their own, so nothing else moves. The most valuable of their experts move to other
slots, as before a long prompt. Steps below 1,024 rows change nothing: they take up to 0.4 GiB beside the slots.

What it costs is one more stop of the GPU before the step and one after it, about 30 ms together (calculated from the 535 ms that a
long prompt's 8 GiB need), and 1% of the slots for one step. A prompt of 4,040 tokens takes 10 seconds until its first token.

**Test.** `test_a_step_below_the_body_after_a_long_prompt_uses_slots_memory` (real GPU memory, 1,024 and 4,000 rows, two prompts in a
row, then a long one). `test_a_planned_prompt_reads_less_and_computes_the_same` computes such a step with real experts.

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

## A wrong count after a failed move

Found by the first run of these tests: if the prompt buffers cannot get the memory, `mapped_slots` still counted the slots that had
just lost it. That is older than this branch: it is in candidate-91 since `ce02c24c12e` (2026-12-26). What a user sees is the failed
move itself: it raises an error in the middle of a step, vLLM ends the engine, and all open requests fail. The wrong count adds
nothing to that, because no step follows, and the slots were emptied and marked as unusable before. The correction has a branch of
its own, `exp/2026-12-29-slot-count-of-a-failed-move` (`b76f61c2829`), and is part of this one as well.

## Cluster shapes

- **Acts on:** one Spark (`tp1`), the only shape with `prefill_memory_slots`. Two Sparks have expert slots but lend none; three and
  four have no slots. Without that option `prepare_memory` returns at its first line.
- **Measured on:** see the results.
- **To test on others:** nothing, until another shape lends slots. Then: this `visit.sh` with that shape's profile, and
  `STEP_MEMORY` from the `memory_marks` lines, because the hidden states of a step do not get smaller with more Sparks.

## Merging

Clean with `exp/2026-12-28-one-spark-gains-64k` and with `exp/2026-12-29-drop-buffers-when-idle`. It conflicts with `2026-12-29-memory-on-one-cpu` and with
`2026-12-29-slot-count-of-a-failed-move`, because all three change the same function. `exp/2026-12-29-memory-fixes-together` has all four merged, for tests only;
its unit tests are part of `visit.sh`.

## Commands

```
experiments/2026-12-29-memory-of-middle-prompts/visit.sh HOLDER     # all of it, about 20 minutes; the start command is in its first lines
experiments/2026-12-29-memory-of-middle-prompts/table.py ~/middle-prompts/runs
```

`visit.sh` runs the unit tests, then boots `new-1 old-1 old-2 new-2`. `client.py` sends 13 prompts at temperature 0: a short one, then twice 30,000,
4,040, 4,041, short, 2,000 and 1,000 tokens. `marks.py` writes PyTorch's numbers into the log of both arms.

## Results

**Unit tests** (dgx4, 2026-12-29, image of r12, 64 KiB pages):

| Tests | with the change | `8090b70965a` |
|---|---|---|
| `tests/test_prompt_memory.py` | 14 passed, twice (`2cc93392d0c`) | the two new ones fail: a step of 1,024 and of 4,000 rows takes its memory beside the slots, and no slot comes back when five do not fit |
| `tests/kernels/moe/test_expert_pool_prefill_plan.py` | 16 passed, 1 skipped (`34fffdcc535`, same engine code) | not run |

Three earlier runs failed, all through the tests themselves: a buffer was unmapped during its first fill, the stand-in pool had another layout than the
real one, and `free()` read a number that the same test replaces. The first of these led to a fault in the engine: a dropped prompt buffer
gave its memory back while kernels still used it. It is corrected on `exp/2026-12-29-drop-buffers-when-idle` (`b1d67e59724`).

**Engine:** not run yet.
