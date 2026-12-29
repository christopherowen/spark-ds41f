# Freed GPU memory that `MemAvailable` does not show

**Status: cause found, no memory is lost. Change 1, for the engine and its tests, is tested and taken. Change 2, a kernel setting for the nodes, works but is not taken: the owner decided on 2026-12-29 that a change in code goes before extra Linux tuning. It is set on no node.** With 64 KiB pages, Linux keeps up to 788 MiB
of freed GPU memory on a list of the CPU that freed it. `MemFree`, `MemAvailable` and CUDA's own free number leave these lists out. The memory
is free and the next allocation on that CPU takes it. Base commit: `f952a8872d0`.

## Question

Three tests of `tests/test_prompt_memory.py` fail on `dgx2` and `dgx3` and passed on `sp6`. They check how much memory is free after a buffer is
given back. The note so far was that the driver keeps some of it. How much, where, does it come back, and does it add up with every long prompt?

## Cause

- NVIDIA driver 580.196.07 has no pool of its own for system memory. It allocates a 64 KiB block with `get_order(64 KiB)` and returns it to Linux with
  `free_pages` (`nv-vm.c`).
- Linux 7.0 keeps freed blocks of up to 8 pages (and huge pages) on a list per CPU (`pcp_allowed_order`, `mm/page_alloc.c`). With 64 KiB pages the driver's
  block is 1 page and goes there. With 4 KiB pages it is 16 pages and does not, which is why `sp6` passed.
- A list may grow to an eighth of the zone divided by the number of CPUs (`zone_highsize`): 788 MiB on a Spark. It shrinks once a second by at most 96
  pages, 6 MiB, down to 8.4 MiB (`decay_pcp_high`).
- `si_mem_available` starts from the free pages of the zones, so it leaves the lists out.

## Program

`lists.py` uses the standard library and `libcuda` only. One process takes and frees memory with the calls that `expert_slots/cache.py` makes, another one
that never opens CUDA reads `/proc/zoneinfo` and `/proc/meminfo`. It changes no setting.

```bash
./run.sh OUTDIR HOLDER              # sizes, decay and long prompts, about 4 minutes, no engine
./units.sh OUTDIR HOLDER OLD NEW    # test_prompt_memory.py on the old and the new code, then long prompts
python3 watch.py OUT.jsonl MINUTES  # beside a running engine: free memory and the lists once a second
```

## Results on `dgx4` (64 KiB pages, kernel `7.0.0-1027-nvidia-64k`, driver 580.196.07, 20 CPUs)

All runs: `runs/dgx4/`. The first run stopped in its third part because a block size was not a multiple of 2 MiB (`visit.txt`); that part ran again as
`prompts/` and `prompts-2/`.

**What a free returns at once**, in MiB (`lists.txt`):

| given back | `MemFree` | on the CPU's list | difference |
|---:|---:|---:|---:|
| 2 | 0.0 | 1.9 | 0.1 |
| 64 | 0.0 | 64.9 | -0.9 |
| 282 | 111.4 | 172.4 | -1.8 |
| 640 | 107.6 | 534.3 | -1.9 |
| 2,048 | 1,381.1 | 673.6 | -6.6 |
| 8,192 | 7,525.4 | 717.8 | -51.1 |

The difference is below 5 MiB up to 640 MiB, in the repeats and with `cuMemAlloc` too. For larger blocks more comes back than the block held. CUDA's own free
number equals the change of `MemFree`. The columns "after 1.5 s" in `lists.txt` are disturbed: something else on the node filled the page cache at about 36 MiB/s,
also while nothing of this experiment ran (`control.txt`).

**How long it stays.** After 8 GiB were freed: 786 MiB on the list of an idle CPU, 509 after 60 s, 322 after 100 s; on a busy CPU 788, 424 and 184. When the
process has ended, its pages stay just the same: 790, 480 and 380.

**It does not add up.** 60 simulated long prompts in a row (8.7 GiB from the slots to the prompt and back): `MemFree` + lists + page cache + slab was 122,876 MiB
before and 122,870 after (`control.txt`).

**A move to another CPU leaves memory behind.** While the thread stays on one CPU, the next allocation empties the list again. In `prompts-2` the
scheduler moved it once in 20 prompts between freeing and taking. 0.67 GiB stayed on the old CPU's list, and 17 prompts later 0.44 GiB was still there.
`prompts` had no such case in 20.

**The worst case** (`dgx2`, `runs/dgx2/`, the thread frees where it took the memory and takes on another CPU, every time): after 10 prompts 13.7 GiB were on the lists and
`MemAvailable` read 13.7 GiB too low. Over 80 simulated prompts there, `MemFree` and the lists together never missed more than 18 MiB.

## What this means for the engine

**Corrected on 2026-12-29: in the real engine the thread that moves this memory does not change CPUs while it serves.** `worker/cpu_affinity.py` keeps the main
thread on one CPU (19 on one Spark, 18 on several) from the end of the start on, since 2026-12-10. The calls are in the vLLM patches, which this record
had not looked at. Read from `/proc` of three running engines: CPU 19 only. The moves between CPUs described here happen in the test programs, which
do not have that rule, and in the engine only during its start. There the lists do matter: up to 1.3 GiB at the lowest point of free memory
(`2026-12-29-memory-on-one-cpu`). What follows is the text of 2026-12-28.

One Spark gives the memory of its last 526 expert slots to a long prompt and takes it back after it. Before that it checks `MemAvailable`, which has to stay above
3 GiB. The memory guard stops the engine below 2 GiB. With 64 KiB pages the lowest `MemAvailable` in earlier boots was 3.13 to 3.27 GiB
(`experiments/2026-12-28-tp1-64k-slots`), so 0.7 GiB on another CPU's list is enough for a refusal, and two such moves within some minutes could make the guard stop
a healthy engine. Neither was seen: the 14 complete engine logs of this day that were at hand have no refusal. This follows from the thresholds and
the program.

**The guard must not simply count the lists.** When an allocation fails, Linux first tries to free other memory and empties the lists only if that brought
something (`__alloc_pages_direct_reclaim`). If nothing else can be freed it goes on to kill a process, with the lists still full.

## Beside an engine

`watch.py` ran for 30 minutes on `dgx4` beside three boots of one Spark (64 KiB pages, 5,640 slots, prompts of 2K to 350K tokens, one and four requests), one reading a second:
`runs/dgx4-engine/lists.jsonl.gz`. "Limited" adds what lay above 8.2 MiB on each CPU's list to `MemAvailable`, as the limit of change 2 would.

| boot | UTC | lists, MiB: median | 95% below | highest | lowest `MemAvailable`, MiB | the same, limited |
|---|---|---:|---:|---:|---:|---:|
| 1, serving | 22:16:14 to 22:27:57 | 130 | 273 | 408 | 3,431 | 3,431 |
| 2, start | 22:28:01 to 22:29:50 | 676 | 1,501 | 1,931 | 5,308 | 6,154 |
| 2, serving | 22:30:20 to 22:41:29 | 162 | 198 | 516 | 3,645 | 3,679 |
| 3, start | 22:41:33 to 22:43:30 | 714 | 1,208 | 1,740 | 3,668 | 4,480 |
| 3, serving, first 2 min | 22:43:50 to 22:45:40 | 249 | 690 | 764 | 3,552 | 3,688 |

- While the engine serves, no CPU held 300 MiB for 5 seconds or longer. The case in which a move leaves memory behind did not happen in these 25 minutes.
- At the lowest points of serving the limit would show 0 to 136 MiB more. That is less than 9 slots of 16.8 MiB, so it makes no room for more slots.
- While the engine starts, up to 1.9 GiB lie on the lists, and the lowest reading of a start is 0.8 GiB too low.

**Old numbers.** The slot count of one Spark with 64 KiB pages (5,640) was chosen by the lowest `MemAvailable`. By these readings that number was right to within 136 MiB. Counts for 4 KiB pages are not affected.

## Change 1: the engine and its tests

Branch `exp/2026-12-28-memory-on-cpu-lists`, two commits on the base (on candidate-91 r14: `exp/2026-12-28-fix-memory-count`):

- `738fd74789b`: the tests count the lists as free.
- `40fcae348ac`: the thread stays on the CPU it is on while memory moves between the slots and the prompt, and gets exactly its own CPUs back, also after an error. The
  check counts the list of that CPU, because the slots get those pages first. The refusal's log line says how much waits on other CPUs.

`test_prompt_memory.py`:

| code | tests | node | result |
|---|---|---|---|
| base | its own | `dgx4` | 3 fail, 4 pass |
| `738fd74789b` | its own | `dgx2` | 7 pass |
| `738fd74789b` | those of the fix | `dgx2` | the 4 new ones fail, 7 pass |
| first form of the fix | its own | `dgx2`, and three times `dgx1` | 1 fails each time, 10 pass |
| `40fcae348ac` | its own | `dgx1`, five times | 11 pass each time |

The failure in between was in the test: its reading before the moves left out what PyTorch still held from earlier tests, and the first move gives that back. The test now
empties PyTorch's cache first. Two earlier forms of the change, which passed on `dgx4`, are in the history of this branch (`b45bd65e9fc`, `4919afb64c4`).

Not covered: PyTorch takes its part of a long prompt's memory after the thread is free again, and `prepare_memory` empties PyTorch's cache before steps of 1,024 to
4,095 rows. If the thread changes CPUs there, a list can still hide up to 788 MiB. (2026-12-29: it does not, see the correction above. The memory
that such a step takes is PyTorch's own, see `2026-12-29-memory-of-middle-prompts`.)

## Change 2: a limit for the lists (not taken)

**Decision of the owner, 2026-12-29:** where a change in code is possible, it is taken instead of extra Linux tuning. `vm.percpu_pagelist_high_fraction` stays at its default on every node, and
neither branch below is merged. They stay as a record. What change 1 leaves open is closed in code instead, on `exp/2026-12-29-memory-on-one-cpu`.

Branch `exp/2026-12-28-cpu-list-limit`, one commit on the base, `4bd9acbf7fd` (the same change on candidate-91 r14: `exp/2026-12-28-fix-cpu-list-limit`, `fa8bc0e2d73`): the memory service of the 64 KiB kernel sets `vm.percpu_pagelist_high_fraction=768`
at boot, and the doctor checks it (`tests/test_kernel_readiness.py`: 34 pass). It is set on no node. By calculation from the source:

| value | most per CPU | most on 20 CPUs | can stay for good | trips to the shared lists: free 8.7 GiB | take 8.7 GiB |
|---:|---:|---:|---:|---:|---:|
| 0 (default) | 788 MiB | 15.4 GiB | 168 MiB | 43,318 | 1,353 |
| 128 | 49.2 MiB | 984 MiB | 984 MiB | 47,257 | 1,476 |
| 512 | 12.2 MiB | 245 MiB | 245 MiB | 47,454 | 1,482 |
| **768** | 8.2 MiB | 164 MiB | 164 MiB | 47,476 | 1,483 |
| 1,024 | 6.1 MiB | 122 MiB | 122 MiB | 47,487 | 1,499 |

A fixed value switches the slow shrinking off (`high_min` equals `high_max`), so pages below the limit can stay for good. That speaks against 128. From about
1,000 on the kernel can no longer take 96 pages at a time.

**Measured on `dgx1`** (`runs/dgx1/`), without an engine, each value twice, in the order 0, 128, 768, 768, 128, 0. The owner agreed to this test on this node, and the setting was 0 again at
the end.

| | 0 | 128 | 768 |
|---|---:|---:|---:|
| worst case, 20 prompts: `MemAvailable` too low by at most, MiB | 8,836 / 14,065 | 419 / 736 | -3 / 9 |
| on all lists after every CPU freed 1 GiB, MiB | 14,906 / 14,765 | 926 / 932 | 119 / 98 |
| 60 s later | 10,429 / 9,776 | 880 / 864 | 118 / 109 |
| all four moves of a long prompt, one CPU, ms | 532 / 504 | 518 / 516 | 535 / 514 |
| all four moves, the thread changes CPUs, ms | 562 / 565 | 563 / 562 | 562 / 561 |
| all four moves beside 8 busy processes, ms | 518 / 517 | 538 / 541 | 540 / 543 |
| the 8 processes alone, GiB/s | 73.6 / 75.5 | 74.1 / 74.2 | 73.9 / 74.4 |
| the 8 processes beside the moves, GiB/s | 73.0 / 75.4 | 74.0 / 73.9 | 73.9 / 74.0 |

The four moves are: the slots free 8.7 GiB, the prompt takes 7.7, frees it, and the slots take theirs (sums of the medians). With one busy thread the setting costs nothing that shows.
Beside eight processes that do nothing but take and free memory, a long prompt loses about 24 ms with either limit. On one Spark the first token of a prompt of 30K tokens takes about 16 s.

In `limit.py` the row "another CPU" is not the worst case: there the thread frees on CPUs that never took memory, and their lists stay short. `PART=worst` measures it.

```bash
NODE_OWNER_AGREED=yes ./limits.sh OUTDIR HOLDER 0 128 768 768 128 0              # about 10 minutes, changes the setting and puts it back
PART=worst NODE_OWNER_AGREED=yes ./limits.sh OUTDIR HOLDER 0 128 768 768 128 0   # about 90 seconds
```

**How it would be set for good** (not done, see the decision above), on every node: `sudo scripts/configure-swap`, then restart `spark-ds41f-kernel-memory.service` or reboot. The doctor warns where it is missing and reports nodes that
differ. Writing 0 to the setting undoes it at once.

## Open

- The moments that change 1 does not cover: `exp/2026-12-29-memory-on-one-cpu`.
- What fills the page cache on `dgx4` at 36 MiB/s.
