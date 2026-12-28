# Freed GPU memory that `MemAvailable` does not show

**Status: cause found, no memory is lost. Fix and limit written, @@STATUS@@.** With 64 KiB pages, Linux keeps up to 788 MiB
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

## What this means for the engine

One Spark gives the memory of its last 526 expert slots to a long prompt and takes it back after it. Before that it checks `MemAvailable`, which has to stay above
3 GiB. The memory guard stops the engine below 2 GiB. With 64 KiB pages the lowest `MemAvailable` in earlier boots was 3.13 to 3.27 GiB
(`experiments/2026-12-28-tp1-64k-slots`), so 0.7 GiB on another CPU's list is enough for a refusal, and two such moves within some minutes could make the guard stop
a healthy engine. Neither was seen: the 14 complete engine logs of this day that were at hand have no refusal. This follows from the thresholds and
the program.

**The guard must not simply count the lists.** When an allocation fails, Linux first tries to free other memory and empties the lists only if that brought
something (`__alloc_pages_direct_reclaim`). If nothing else can be freed it goes on to kill a process, with the lists still full.

**Old numbers.** The slot count of one Spark with 64 KiB pages (5,640) was chosen by such a reading. Counts for 4 KiB pages are not affected.

## Change 1: the engine and its tests

Branch `exp/2026-12-28-memory-on-cpu-lists`, two commits on the base:

- `738fd74789b`: the tests count the lists as free.
- `6eb2002558c`: the thread stays on the CPU it is on while memory moves between the slots and the prompt, and gets exactly its own CPUs back, also after an error. The
  check counts the list of that CPU, because the slots get those pages first. The refusal's log line says how much waits on other CPUs.

@@UNITS@@

Not covered: PyTorch takes its part of a long prompt's memory after the thread is free again, and `prepare_memory` empties PyTorch's cache before steps of 1,024 to
4,095 rows. If the thread changes CPUs there, a list can still hide up to 788 MiB. That is what change 2 is for.

## Change 2: a limit for the lists

Branch `exp/2026-12-28-cpu-list-limit`, one commit on the base, `4bd9acbf7fd`: the memory service of the 64 KiB kernel sets `vm.percpu_pagelist_high_fraction=768`
at boot, and the doctor checks it. **Not run and set on no node.** By calculation from the source:

| value | most per CPU | most on 20 CPUs | can stay for good | trips to the shared lists: free 8.7 GiB | take 8.7 GiB |
|---:|---:|---:|---:|---:|---:|
| 0 (default) | 788 MiB | 15.4 GiB | 168 MiB | 43,318 | 1,353 |
| 128 | 49.2 MiB | 984 MiB | 984 MiB | 47,257 | 1,476 |
| 512 | 12.2 MiB | 245 MiB | 245 MiB | 47,454 | 1,482 |
| **768** | 8.2 MiB | 164 MiB | 164 MiB | 47,476 | 1,483 |
| 1,024 | 6.1 MiB | 122 MiB | 122 MiB | 47,487 | 1,499 |

A fixed value switches the slow shrinking off (`high_min` equals `high_max`), so pages below the limit can stay for good. That speaks against 128. From about
1,000 on the kernel can no longer take 96 pages at a time.

`limits.sh` measures both settings: the time of every step, what `MemAvailable` misses, the same beside 8 busy processes, and what is left after a minute. It changes the
setting of the node and needs the owner's yes. It puts the old value back at the end.

```bash
NODE_OWNER_AGREED=yes ./limits.sh OUTDIR HOLDER 0 128 768 768 128 0   # about 12 minutes, no engine
```

## Open

- How much lies on the lists while an engine serves (`watch.py` beside a boot).
- The measurement of the limit.
- What fills the page cache on `dgx4` at 36 MiB/s.
