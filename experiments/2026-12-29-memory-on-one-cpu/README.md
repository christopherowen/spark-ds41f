# Free memory on the CPUs' lists, solved in code

**Status: code and tests written, not yet run on a node.** Base commit: `8090b70965a` (`exp/2026-12-28-candidate-91-fixes`).
The one variable: `spark_ds41` of that commit against this branch's. No setting under `/proc` or `/sys` is changed. The kernel
limit of `2026-12-28-freed-pages-on-cpu-lists` is not used: the owner decided on 2026-12-29 that a change in our code comes
before extra Linux tuning.

## The problem that was left

What a thread frees in blocks of up to eight pages waits on a list of the CPU it runs on. With 64 KiB pages that is all GPU
memory; with any page size it is also all memory of a process that ends. A list holds up to 788 MiB, and `MemAvailable` leaves
it out. The recordings of 2026-12-28 (dgx4, two one-Spark starts, 30 minutes of serving) show when that matters:

| | Lowest `MemAvailable` | On the lists then | Guard stops the engine below |
|---|---:|---:|---:|
| Start | 3,605 and 3,668 MiB | 1,083 and 961 MiB | 3 GiB |
| Serving | 3,431, 3,645 and 3,552 MiB | 115, 199 and 294 MiB | 2 GiB |

So the start is what comes closest to the guard, and a quarter of what it is short of is free memory.

## Every place that frees or takes much GPU memory

**While the engine serves, one thread does all of it, and it is already kept on one CPU.** `worker/cpu_affinity.py` puts the
main thread of the process that runs the model on one CPU at the end of the kernel preparation, before the KV cache is
allocated: CPU 19 on one Spark, CPU 18 on several. This has been so since 2026-12-10. The calls are in the vLLM patches
(`0006`, `0008`), which the record of 2026-12-28 had not looked at. The recordings agree: in the 20 seconds of serving in which
more than 2 GiB came free (94 GiB in all), the list of CPU 19 grew and none of the others by more than 15 MiB.
The two cases that record lists as open are therefore closed in the engine:

| Place | When |
|---|---|
| `GlobalExpertSlotPool._release_memory`, `_take_memory_back` | a long prompt starts, and four small steps after it |
| PyTorch, for the hidden states of a long prompt | after `_release_memory` |
| `prepare_memory`: `empty_cache` | before a step of 1,024 to 4,095 rows |
| `_spark_post_prefill_flush` (`runner/mixin.py`): `reclaim_uma_memory` | after a long prompt |
| PyTorch's own collection (`garbage_collection_threshold:0.6`) | in any allocation |
| `compute_prompt_logprobs_with_chunking` | prompt log-probabilities with less than 8 GiB available |
| `vision_offload.materialize` | a request with an image |

**During the start** the main thread may run on eight or nine CPUs, because it loads and compiles there, and it has company:

| Place | Thread | Later readers of the memory |
|---|---|---|
| the loader's spare blocks (`_soak_buddy_sponge`, `_trim_sponge_for_post_load`), `bind_weight_arena`, `reclaim_uma_memory` after the weights | main | the loader's own headroom |
| the contiguous pool (`_allocate_soaked_contiguous_pool`, several Sparks) | main | the pool's own headroom |
| `process_weights_after_loading`, `trim_padded_moe`, `_trim_padded_groups`, the carve-out's `compact`, vision offload | main | |
| the expert slots, 85 GiB (`finalize_allocation`) | main | |
| **compile processes that end** (9 to 13, each with up to 1.5 GiB of host memory) | on their own CPUs | the number of compile processes; the guard |
| `release_host_memory`, three times in the kernel preparation | main | the KV cache, the guard |
| profile runs, workspaces, graph capture | main, on its one CPU by then | the guard |

At the lowest point of both starts the lists were long on the CPUs of the compile processes (5 to 9, 15, 16). Keeping our thread
on one CPU cannot help there.

Other threads of the process (saved conversations, disk writer, idle reads, carve-out check, output copies) free no large
memory while the engine serves.

## The change

`spark_ds41/cpu_lists.py`:

- `empty_cpu_lists()`: for each list of at least 32 MiB, the thread goes to that CPU, takes the memory from the list in steps of
  64 MiB, and frees it on the CPU whose list may keep the least, which passes it on to the shared free memory. A list keeps
  the pages of processes apart from those of the driver and gives each only its own kind, so it takes one kind until the list
  stops getting shorter, then the other. Afterwards the thread has its CPUs back.
- It runs in two places, both in the start and both before somebody reads the memory:
  1. `_prepare_misses_in_processes`, when memory is short and before the number of compile processes is chosen. One Spark
     compiles with 5 processes where 9 could run, because `(available - 8 GiB) / 1.5 GiB` allows no more.
  2. `release_host_memory`, when the compile processes have ended, before the KV cache is allocated.
- `cpu_list_bytes` and `on_one_cpu` moved there from `expert_slots/cache.py`, unchanged in what they do.

It does not run while the engine serves: what the one thread has freed is best left on its CPU, where its next allocation
takes it from.

**What the memory guard may count: `MemAvailable`, and nothing more.** Linux may end a process for want of memory before it
empties the lists, so memory on a list is not a reserve for everybody. Only the engine's own check in `_take_memory_back` may add
the list of the CPU it is held on, because its next allocation takes exactly that memory first.

**Not changed, and why:** the size of the Engram row cache also comes from a reading in the start. On four Sparks it has 3 GiB
more than the largest size needs, on three it gets the smallest size with or without the lists, so nothing would change.

## Commands

```
experiments/2026-12-29-memory-on-one-cpu/visit.sh HOLDER     # all of it, about 20 minutes; the start command is in its first lines
experiments/2026-12-29-memory-on-one-cpu/table.py ~/memory-one-cpu/runs
```

`visit.sh` runs the unit tests (the new ones three times), then boots `old-1 new-1 new-2 old-2`, each with an empty kernel cache, and
records the lists ten times a second. `client.py` sends 13 prompts of up to 30,000 tokens at temperature 0 and keeps a hash of
every answer; the last ones are prompts of 4,040 and 2,000 tokens after one of 30,000, for the record on middle prompts.
`marks.py` adds the same log lines to both arms: what PyTorch holds before and after every step of 1,000 rows or more. `threads.py` writes down on which CPUs the engine's threads may run, after the start and at the end.

## Results

None yet.
