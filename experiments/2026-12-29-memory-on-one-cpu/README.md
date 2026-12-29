# Free memory on the CPUs' lists, solved in code

**Status: measured on one Spark, ready to merge. The lowest free memory of a start rises by 0.6 to 1.0 GiB, and a first start is 62 seconds shorter.** Base commit: `8090b70965a` (`exp/2026-12-28-candidate-91-fixes`).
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

dgx4, 2026-12-29, 00:03 to 00:37 UTC, 64 KiB pages, 5,640 slots, empty kernel cache at every start.

**Free memory during the start**

| Start | Kernel cache | Lowest `MemAvailable` | On the lists then | Above the guard's 3 GiB |
|---|---|---:|---:|---:|
| old, recorded on 2026-12-28 (r13), 1 | mostly filled | 3,605 MiB | 1,083 MiB | 533 MiB |
| old, recorded on 2026-12-28 (r13), 2 | mostly filled | 3,668 MiB | 961 MiB | 596 MiB |
| `old-1` | empty | 3,328 MiB | 1,297 MiB | 256 MiB |
| `new-1` | empty | **4,359 MiB** | 190 MiB | 1,287 MiB |
| `new-2` | empty | **4,236 MiB** | 323 MiB | 1,164 MiB |

The lowest point is the same in all of them: the last seconds before the engine is ready. In `old-1` 1.2 GiB lay on CPUs 5 to 9, 15 and
16, where the compile processes had run. In the new starts no list is longer than 42 MiB then.

In slots of 15.4 MiB: the lower new start against the lowest old one gives 908 MiB or **58 slots**, against the best old one 568 MiB or 36.

**Time of a first start**

| | `old-1` | `new-1` | `new-2` |
|---|---:|---:|---:|
| from the first log line to ready, s | 408 | 345 | 346 |
| the 378 kernels of the model, s (processes) | 221 (4) | 177 (6, then 5) | 177 (6, then 5) |
| the 247 kernels of the engine, s (processes) | 111 (5, then 4) | 92 (6, then 5) | 93 (6, then 5) |

With a filled cache there is nothing to compile and nothing to gain here. The lists were emptied 25 and 23 times in a start, 0.15 to 2.4 GiB
at a time, in 9 to 124 ms, 2 seconds in all, which the times above contain.

**While serving nothing changes**, as intended. All 13 answers have the same hash in all three boots. First tokens differ by less than
1%. The speeds of the answers differ by up to 1.2%, but for one of 48 tokens that was 3.0% slower in `new-2` and 0.4% in `new-1`. The two answers
after a prompt of 4,040 tokens were 0.9 to 1.2% slower in both new boots, the two after 2,000 and 2,499 tokens 0.2 to 0.8% faster. The code that serves is the same,
and with one old boot this cannot be told from the difference between boots. The lowest point there is a prompt of 4,040 tokens: 3,256 and 3,249 MiB in the new boots, and 3,256 after
that step in `old-1` (from the engine's marks; its recording of the lists ended after 8 minutes, before that prompt). That is PyTorch's
own memory, see `2026-12-29-memory-of-middle-prompts`.

**The thread that serves** may run on CPU 19 only, and none of the engine's other 58 threads may run there (`results/new-2/threads-serving.txt`,
read from `/proc` 5 seconds after the engine was ready). During the start it may use 5 to 9, 15 to 17 and 19.

**Unit tests:** the eight tests of the lists passed three times out of three: 773 to 784 MiB on the list of CPU 19, then 1 to 11, for both
kinds of memory. In the other files 46 passed and one failed, `test_worker_helper_threads_run_on_efficiency_cores`. It fails on the base as well: it
expects a CPU for the network proxy, which `partition_cpu_affinity` plans only where `SPARKNET_ROCE_TOPOLOGY` or a world size is set, and the test
sets neither.

**What went wrong in the visit:** `new-2` first refused to start, because `boot.sh` had been replaced in its checkout and a start needs a clean one. It
ran after a clean checkout of `9fb8e9b23e8`, which has the same engine code. The second old boot was left out: a first start took 7 minutes instead
of the expected 4, and another run waited for the node. `threads.py` printed nothing in the boots, because Linux cuts the process name to 15
characters; it is corrected.

## Another node: without it a first start did not come up

dgx1, 29 December, 02:09 to 02:30 UTC, 5,640 slots, a screen connected. "Without" is `33c4fb8b685`, the proven changes on candidate-91 r16. "With" is
`cf5b716ca9b`, which has this change and also the display's reserve in pieces and the order of victims.

| Start | Kernel cache | Result | Available at graph 32 of 52 | Lowest before ready | Compile time |
|---|---|---|---:|---:|---:|
| without | empty, 633 kernels | **stopped by the guard at 2.98 GiB, graph 32 of 52** | 2.98 GiB | | 90.5 s |
| without, again | filled | stopped at 2.99 GiB, last group of graphs | about 4.1 GiB | 2.99 GiB | |
| with | empty, 633 kernels | ready after 115 s | about 5.2 GiB | 3.72 GiB | 52.2 s |
| with, again | filled | ready | | 3.75 GiB | |

The figures with "about" are read from samples every half second and the counter of the graphs, plus or minus 0.2 GiB. The lists gave back 1.22 GiB from 8 CPUs, 1.33 from 5, 0.24
from 1, 1.28 from 5 and 0.03 from 1.

**The parts:** 0.51 GiB of the gain is the display's reserve (weights 9.44 to 8.93 GiB), on this node only, because of its screen. Between the two starts with an empty cache the
difference at the same graph is about 2.2 GiB, so about 1.7 are left for the lists. No start had this change alone.

On dgx2 (no screen) the first start of `f56dd19caed`, with an empty cache and without this change, was stopped too: 2.98 GiB, after about 50 of 52 graphs. With the kernels built it came up,
lowest 3.90 GiB.

## Cluster shapes

- **Acts on:** all shapes. The compile processes and `release_host_memory` are the same everywhere. What it can give elsewhere depends on how
  much lies on the lists when a start is at its lowest point, and on what the profile does with it: slots on one and two Sparks, the KV cache on
  three and four. Both have a fixed size in the profile and have to be raised by hand.
- **Measured on:** one Spark, on two nodes.
- **To test on two, three and four:** the lowest free memory of a start, before and after, with an empty kernel cache:

  ```
  experiments/2026-12-29-memory-on-one-cpu/start_memory.sh ~/start-memory/new "dgx1 dgx2 dgx3 dgx4" \
      bin/spark --cluster-config PROFILE cluster start --apply --replace
  ```

  It reads every node through ssh while the given command starts the engine, then prints one line a node: the lowest `MemAvailable`, what lay on
  the lists then, and on which CPUs. For two Sparks name their two nodes and their profile. If the lists hold less than 0.2 GiB at the lowest
  point of the old start, there is nothing to gain on that shape. The script has not run on several nodes yet.

## Worth trying next

**More compile processes.** Even with the lists emptied, the rule `(available - 8 GiB) / 1.5 GiB` allows 6 of 9 processes. Two more processes took 1.8 to 2.1 GiB
of the lowest free memory during the first compile phase (12.4 GiB with 4, 10.3 and 10.5 with 6), so one needs about 1 GiB, not 1.5. Nine would
leave about 7 GiB. If the time falls as it did from 4 to 6, a first start gets about another minute shorter (calculated).
