# Memory management on DGX Spark

What we know about the memory of a DGX Spark and how the engine uses it, as of 2026-12-29, 01:00 UTC.
It collects results from many experiment records, listed at the end. Sizes per shape and KV capacity
are in [memory-profiles.md](memory-profiles.md).

Unless a section says otherwise, measurements are from our nodes with NVIDIA driver 580.196.07
and Linux 7.0.0-1027, either with 64 KiB pages (`dgx1` to `dgx4`) or with 4 KiB pages (`sp1` to
`sp8`). Several records are on branches that are not merged; [Sources](#sources) lists them.

## The short version

1. **CPU and GPU share one memory.** Whatever the host uses is gone for the model, and the
   reverse. On one Spark spare memory is worth most as expert slots: 1 GiB is about 60 slots.
2. **Where memory comes from decides how fast the GPU reads it.** Only memory that the GPU's L2
   can cache is fast when it is read more than once. See [Kinds of memory](#kinds-of-memory).
3. **A GPU kernel may read host memory only if CUDA allocated it, or if it is private memory that
   is locked and then registered.** Mapped files, shared memory and ordinary memory can stop
   the GPU or give it wrong words. Copies are safe from the wrong words. See
   [Host memory that kernels read](#host-memory-that-kernels-read).
4. **`MemAvailable` can read too low.** With 64 KiB pages Linux keeps up to 788 MiB of freed GPU
   memory on a list of the CPU that freed it, and does not count it. The memory is not lost. See
   [Freed memory that Linux does not count](#freed-memory-that-linux-does-not-count).
5. **Much of the engine's memory is only needed now and then.** Lending it to expert slots in
   between is the largest source of extra slots so far. See [Memory that is lent](#memory-that-is-lent).
6. **Running out of memory can take the node down**, not just the engine. That is why the guards
   act early and why a start waits until the old engine's memory is back.
7. **We solve this in code where we can.** An extra Linux setting is the last choice, because
   everybody who runs a release would have to install it. See
   [Code or Linux setting](#code-or-linux-setting).

## What a Spark has

- 128 GiB of LPDDR5X in one address space for CPU and GPU, about 273 GB/s in theory. Linux
  reports 123.2 GiB (`MemTotal`). With the engine stopped about 118 GiB are available.
- About 2 GiB (2,032 MiB) are set aside by the firmware for the display. Linux does not count
  them, but the engine can use most of it: see [Display memory](#display-memory).
- The GPU has 24 MiB of L2 cache. There is no separate GPU memory.
- `nvidia-smi` and CUDA's free number do not see everything. Page cache, the per-CPU lists and
  memory that is still being given back all matter.

One Spark while serving (`tp1`, 4 KiB pages, candidate-91 r10, 5,472 expert slots):

| Owner | GiB |
|---|---:|
| Expert slots | 91 |
| Other weights | 11.4 |
| KV cache | 2.56 |
| CUDA graphs | 1.5 |
| Engine workspace | 0.7 |
| Engine process, host memory | 3.4 |
| API server, host memory | 1.0 |
| Left available | about 4.5 |

One of two Sparks while serving (`tp2`, 64 KiB pages, candidate 92 with the Rust server, 11,050 slots
of half an expert), measured on 2027-01-01:

| Owner | GiB |
|---|---:|
| Expert slots | 91.8 |
| Other weights, 3.2 of them the drafter's experts | 7.3 |
| KV cache | 2.3 |
| CUDA graphs, workspaces and prompt buffers | about 6 |
| Engine processes, host memory | 3.4 |
| API server, host memory | 0.2 |
| Shared memory | 0.5 |
| Left available after the start | 7.6 |
| Left available once PyTorch has its blocks | 3.6 |

**What the system takes before an engine runs** is 5 to 6 GiB of the 123.8 that Linux reports. On a
64 KiB kernel these parts are large, because every small buffer takes a whole page:

| Part | MiB |
|---|---:|
| Receive buffers of the four ConnectX network ports, 20 queues each (`netdev` page pools) | 1,292 |
| Coherent buffers of the drivers, 6,328 of 128 KiB | 791 |
| The NVIDIA driver's own host memory | 481 |
| Lists of the CPUs, idle | 193 |

The engine sends expert and row data over RoCE, which does not use those receive buffers. Fewer queues
(`ethtool -L`) would give most of the 1.3 GiB back, but that is a setting on the host, so it is not
done (see [Code or Linux setting](#code-or-linux-setting)).

## Kinds of memory

Bandwidth in GB/s as the GPU sees it. The two columns come from different programs and page
sizes, so compare within a column.

| Memory | 4 KiB pages: one pass / again from L2 / each piece four times | 64 KiB pages: 256 MiB, one pass / 8 MiB again from L2 | Can the drive write into it? |
|---|---|---|---|
| `cudaMalloc` | 240 / 1,920 / 683 | | no |
| `cudaHostAlloc` ("pinned") | 223 / 222 / 214 | 261 / 254 | yes |
| Mapped or managed | 163 / 1,859 to 1,904 / 385 to 414 | | yes |
| Private memory, registered | | 166 / 1,990 | yes |
| Private memory, locked and registered | | 166 / 1,970 | yes |

What follows from it:

- **The L2 does not cache `cudaHostAlloc` memory.** An audit of 2026-12-08 said the opposite by
  argument only; the measurement of 2026-12-26 showed it was wrong. Pinned memory is right for
  data that is read once and for staging, and wrong for data that kernels read repeatedly.
- **For repeated reads, registered memory is about eight times as fast as `cudaHostAlloc`.** For
  one pass `cudaHostAlloc` is about 1.6 times as fast as registered memory.
- **The lock costs nothing.** Locked and registered memory reads as fast as registered memory.
- **The drive cannot write into `cudaMalloc` memory.** That needs DMA-BUF, and the driver says the
  GB10 does not support it. Such reads go through a pinned staging buffer and a copy.
- **2 MiB huge pages work both ways.** A slot can be made of huge pages the drive writes and the
  GPU maps. This is measured in small programs (`2026-12-28-copies-during-prompts`), and no
  engine has run it.

### Which one to take

| Use | Memory |
|---|---|
| Weights, expert slots, anything a kernel reads more than once | `cudaMalloc` |
| Staging for the drive, control words, rows a kernel reads once | `cudaHostAlloc` |
| Host memory that kernels read repeatedly and the CPU or network card writes | private memory, `mlock`, then `cudaHostRegister` |
| Data that is only copied to or from the GPU | any private memory |
| Mapped file, shared memory (`/dev/shm`) | never read by a kernel; let the CPU copy it out first |

### Copies

- The copy engine moves 48 to 50 GB/s while the GPU is idle, but only 10 to 12 GB/s beside kernels
  that read memory. That is no faster than the drive (12.5 GB/s).
- The same copy done by a kernel reaches 100 GB/s alone and 24 to 27 GB/s beside such kernels,
  but slows those kernels more.
- Every expert copied from staging is a second pass over it: with copies running at 12 GB/s, the
  GPU's own reads fell from 242 to 218 GB/s.

### What the slots' memory is worth

Moving the slots from `cudaHostAlloc` to `cudaMalloc`, two boots per arm, candidate-90:

| Shape | Prompts | Decode |
|---|---|---|
| Two Sparks, switched | 13 to 25% faster at 29K to 121K tokens | steps 0.3 to 0.8% shorter, code with one request unchanged |
| One Spark | unchanged | steps 1.6 to 2.0% longer |

One Spark lost because most of its experts come from the drive and then need a copy. With prompt
chunks of 16K tokens, which read much less, `cudaMalloc` won there too: prompts of 112K to 117K
tokens started 10 to 12% sooner. Candidate-91 uses it on both shapes
(`expert_offload.slot_memory: "device"`).

On one Spark 50 more experts in memory, 0.8 GiB, make everything about 1% faster (candidate 92, two
nodes). Use that to weigh a saving: 16.4 MiB are one expert.

## Two halves of the memory

The 128 GiB are two halves of 64 GiB, with the border at physical address `0x1080000000`. They
probably are two ranks of the same memory channels; that is inferred from timings.

- Reading memory that lies in one half is 7 to 9% faster than reading memory mixed from both.
- A little of the other half already costs a lot: with 6% of it, 3.8 of the 8.8% are gone.
- A copy is fastest from one half to the other: 232 GB/s, against 223 within a half and 215 mixed.
- Free memory gets mixed as a node is used, and dropping caches and compacting do not undo it.
  `cluster start` now also puts free memory in order (`spark_ds41f/free_memory.py`), which takes
  about 2 s.

What the sort gives the engine, two boots per arm:

| Shape | Decode, one request | Long prompts |
|---|---|---|
| Four Sparks | 0.6 to 1.0% faster | 0.6 to 1.8% faster |
| Three Sparks | 0.7 to 1.3% faster | 0.7 to 0.9% **slower** |
| Two Sparks | 0.4 to 0.7% faster (step time) | about 0.5% faster |
| One Spark | no change (0.06% ± 0.16%) | no clear change |

The loss on three Sparks is probably real, and its cause is open. An untested explanation: a
prompt writes much more than a decode step, and memory loses time when a read follows a write in
the same rank.

Placing each layer's experts in chosen halves was built twice. The kernels alone gain 1.3 ms a
step, but the engine shows nothing: 0 to 0.4% on three Sparks and no gain beyond the spread on one.

## Page size

With 64 KiB pages the driver spends a whole page on each small GPU page table. That cost
3.25 GiB instead of 0.20 GiB in a boot of 2026-10-02. The memory saver packs these tables; with it,
64 KiB pages leave 1.78 to 1.86 GiB more usable memory per node than 4 KiB pages. The page size
alone gave no clear speedup.

The page size also changes everything below: the wrong words and the endless faults were
seen on 64 KiB pages, and so was the freed memory that Linux does not count.

## Display memory

The engine takes up to 1,968 MiB of the display's reservation and puts weights there, so that
ordinary memory is free for something else. It asks the driver for it directly, and such memory
reads as fast as `cudaMalloc`: 251 to 257 GB/s in sequence and 231 to 234 GB/s at random. The
older way, through `/dev/dri/card0`, reached 10 GB/s at random. One arrangement on `sp8` freed
869 MiB of ordinary memory. A desktop on the node uses the same reservation, which is one reason
why the nodes boot without one.

**A connected screen.** Its console needs only 2 MiB, but that block lies inside the reservation,
and the driver gives out contiguous blocks only. A table that had to be one block then no longer
fitted: on `dgx1`, the one node with a screen, 0.5 GiB of weights went to ordinary memory, and the
log did not say how much. In `exp/2026-12-29-display-reserve-in-pieces` a table may consist of several
blocks behind one address, 64 MiB stay free for the screen, and only what does not fit goes to
ordinary memory. Beside the real screen all tables then fit.

**A screen that is used does not write into the tables.** With the tables' memory held on `dgx1`,
the console was filled, switched off and on, and pictures of 3840x2160 were shown; no word of 2 GB
changed. When the reservation is full the driver refuses the screen's next picture. It takes
nothing back from the engine.

## Host memory that kernels read

The GPU reads memory that CUDA did not allocate through the page table of the process. On 64 KiB
pages two things can go wrong. Both were found on `dgx3` on 2026-12-28, after a boot of an
unmerged change stood still for 19 s.

### The GPU can hang on a file or shared memory

If a page of a mapped file or of shared memory is not in the process's page table when a kernel
reads it, the driver maps it, but the GPU keeps faulting on it, about 65,000 times a second. This
ends only when something flushes the process's translations, for example memory compaction or a
`fork()`. Registering the memory does not prevent it. Private memory does not hang: 21 ms at most.

A copy out of a mapped checkpoint file can hang the same way. It happened in a model test on
2026-10-15 for 37 minutes, and vLLM patch 0147 has copied such pages to ordinary memory first since
2026-10-16. Our weight loader reads with `O_DIRECT` and maps no file.

### The GPU can read wrong words

After a fault on private memory, a kernel sometimes gets a word from the first 4 KiB of the same
64 KiB page. The CPU sees the right word, and so does the GPU microseconds later. Such faults come
when Linux ages the memory, that is, clears the "used" marks of its pages to find out what it can
page out.

| Memory a kernel reads | Marks cleared by hand | Linux's own ageing, with swap |
|---|---:|---:|
| Private | 20 of 399 rounds wrong | 17 of 1,444 |
| Registered | 34 of 200 | 66 of 7,215 |
| **Locked, then registered** | cannot be cleared | **0 of 6,194** |
| Locked only | cannot be cleared | 0 of 2,092 |
| `cudaHostAlloc` | 0 of 835 | 0 of 2,380 |

Registered memory without the lock had no wrong round when it was left alone (0 of 756).

**Copies are not affected.** None of 5.5 million copies was wrong, with 15.7 million GPU page faults
on the way. They were 8 bytes to 64 MiB long, went in both directions, and used private memory,
registered memory and memory the CPU had never touched.

### Was serving affected?

Not in any way we found.

- Containers started by `bin/spark` may not swap (`--memory` equals `--memory-swap`), and Linux
  then does not age private memory. Tested side by side for 160 s: 0 wrong rounds of 8,313 without
  swap, 7 of 8,290 with it.
- One place depended on that: SparkNet's exchange region for prompts on two or more Sparks,
  registered but not locked, in `spark-ds41f-1221` and the pre-releases candidate-89 and -90.
  `spark-ds41f-1214` does not have it. Anyone who starts the image with other memory flags is
  exposed.
- On one Spark, a traced boot of candidate-91 r13 showed GPU faults on ordinary memory only for
  copies from the GPU to the host: 18 trace lines during the start and 42 during prompts. None was
  a kernel's read.
- Not covered by the trace: other shapes, pictures and LoRA requests.

### Cause and repair

**Most likely cause:** after a read fault the driver flushes the GPU's translations only on hosts
with 4 KiB pages (`uvm_ats_faults.c`, line 564), because it expects the GPU to fetch the entry again
on larger ones. The newest public driver we looked at, 621.73.07, has the same line.

- For it: the endless faults end with a flush; wrong words always come from the first 4 KiB
  of the right page; and more GPU cores on one page give more of them.
- Not explained by it: which part of the page is touched first makes no difference.
- Proof would need a driver with the flush. We have not built one.

**Repair, in code:** lock the memory with `mlock` and then register it. That keeps today's speed.
`cudaHostAlloc` would be right too, but eight times slower where kernels read repeatedly. The
change for SparkNet is written and has not been built or run yet.

**What does not help:** the driver option `uvm_ats_mode=0` (no CUDA program starts), Linux's
`lru_gen` set to 1 (25 of 3,692 rounds wrong), or registering without the lock.

## Freed memory that Linux does not count

With 64 KiB pages the driver frees GPU memory in single pages, and Linux keeps freed single pages
on a list of the CPU that freed them. With 4 KiB pages the driver's blocks are larger and never go
there.

- One list can hold up to 788 MiB. It shrinks slowly: about 500 MiB are left after a minute.
- `MemFree`, `MemAvailable` and CUDA's free number leave these lists out.
- **Nothing is lost.** The next allocation on the same CPU takes the pages. 60 simulated long
  prompts in a row changed the total by 6 MiB.
- The problem starts when a thread frees on one CPU and takes on another. In the worst case, forced on
  every move in a test program, 13.7 GiB were on the lists after ten prompts.
- **While the engine serves, this does not happen.** One thread moves all the GPU memory, and since
  2026-12-10 it is kept on one CPU: 19 on one Spark, 18 on several (`worker/cpu_affinity.py`;
  checked in two running engines). The lists held 130 to 249 MiB in the median, and the lowest
  reading was at most 136 MiB too low.
- **While the engine starts, it does.** Up to 1.9 GiB lie on the lists, and the lowest reading is 0.8
  GiB too low. Most of it is on the CPUs of the processes that compile kernels, probably memory they
  freed when they ended.

**Why it matters.** The guard stops a start below 3 GiB on one and two Sparks, and the number of
compile processes is chosen by the same reading. While serving, the engine checks that 3 GiB stay
available before it takes memory back from a long prompt, and the guard acts below 2 GiB. One Spark
with 64 KiB pages comes close to both lines (next section).

**The guard must not simply add the lists.** If nothing else can be freed, Linux can kill a process
while the lists are still full.

**What the code does** (`exp/2026-12-28-fix-memory-count`, part of the fixes for candidate-91): the
engine's check counts the list of its own CPU, whose pages the slots get first. It also keeps the
thread on one CPU while memory moves, which only matters where nothing else does, as in tests.

**The start empties the lists in code** (`spark_ds41/cpu_lists.py`, `exp/2026-12-29-memory-on-one-cpu`):
before the number of compile processes is chosen, and before the KV cache is allocated. For each
long list the thread goes to that CPU, takes the memory from the list and frees it on the CPU whose
list may keep the least. One Spark, 64 KiB pages, first starts with nothing compiled yet, on `dgx4`:

| | Before | With the change, two starts |
|---|---:|---:|
| Lowest `MemAvailable` of the start | 3,328 MiB | 4,359 and 4,236 MiB |
| On the lists at that moment | 1,297 MiB | 190 and 323 MiB |
| Processes that compile the model's kernels | 4 | 6, then 5 |
| From the first log line to ready | 408 s | 345 and 346 s |

- Two older starts without the change, with most kernels compiled, had 3,605 and 3,668 MiB at the
  lowest point. So the change leaves 568 to 908 MiB more, room for 36 to 58 expert slots. No
  profile uses that room yet.
- Emptying the lists took 2 s of a first start, in 23 to 25 calls. A start with all kernels
  compiled does not get shorter.
- A compile process needs 0.7 GiB most of the time and up to 0.96 GiB.
- The Linux setting `vm.percpu_pagelist_high_fraction=768` would cover the start too. It was tested
  on `dgx1` and works, but we decided on 2026-12-29 not to require it.

## Memory that is lent

A long prompt needs large buffers, and a decode step uses the first few rows of them. On one Spark the
rest holds expert slots between long prompts:

- 526 of the 5,640 slots (about 8.6 GiB) have memory only between long prompts
  (`prefill_memory_slots`). Before a prompt step of 4,096 rows or more they give it up. They get it
  back from the fourth small step on, or in the next idle time, 0.25 s without a step.
- It comes back in parts of 256 MiB, one beside each step, from another thread. Until 2027-01-01 it
  came at once, and every answer to a prompt of 4,000 tokens or more stood still for 0.14 to 0.2 s at
  its fourth token ([measured on two Sparks](../experiments/2027-01-01-two-spark-lending/README.md)).
  A part takes 6 to 7 ms, and a step beside it gets 1 ms longer.
- The thread that frees the buffers leaves up to 0.8 GiB on the list of its CPU. Only a thread on
  that CPU gets this memory, so the first parts are taken there, before the step.
- Two Sparks do the same since 2027-01-01: 400 of 11,650 slots of half an expert lend 3.3 GiB. Images
  borrow there too: one takes 2.97 GiB, 361 of these slots.
  With all 11,650 the heaviest load leaves 2.72 and 4.08 GiB available; with 11,700 it left 2.47.
- The addresses never change, only the memory behind them, so captured CUDA graphs stay valid.
- All four moves of a long prompt together take about 0.5 s for 8.7 GiB with 64 KiB pages.
- If too little is available afterwards, the slots stay without memory and the engine logs it. So
  always time decode again **after** long prompts. It happened once in a boot on `dgx2`: 0.03 GiB
  were missing, and all 526 slots stayed away for about 80 s.

**The tightest point is a prompt just under 4,096 tokens.** Up to there the slots keep their memory,
and PyTorch takes the step's memory on top. One Spark, 64 KiB pages, 5,640 slots, new prompts after
long ones; the guard's line is 2 GiB:

| Prompt, tokens | Lowest `MemAvailable` |
|---:|---:|
| 787 | 2.94 GiB |
| 1,875 | 2.62 GiB |
| 4,044 | 2.32 GiB |
| 5,774, the slots make room | 3.15 GiB |
| 1,046,941, the slots make room | 2.92 GiB |

The slot count had been chosen with long prompts, where 3.1 to 3.3 GiB were left. Size it with prompts
of about 4,000 tokens after a long one. A change that lends such a step 900 MiB of the slots is written
and has passed its unit tests, but no engine has run it (`exp/2026-12-29-memory-of-middle-prompts`).

| Step | Slots | Decode |
|---|---|---|
| Prompt scratch lent (2026-12-26) | 5,320 to 5,520 | 1.7 to 6.5% faster |
| All prompt buffers lent (2026-12-28) | 5,346 to 5,472 | 1.0 to 3.9% faster |
| Room of the 64 KiB kernel with the memory saver | 5,472 to 5,640 | 0.9 to 4.0% faster |

The rows are separate comparisons on different builds; their percentages do not add up.

## Memory that PyTorch keeps

PyTorch does not give freed GPU memory back to the system. It keeps the blocks for the next request of
the same size. Every length of a prompt chunk leaves blocks of its own, so the pile grows with prompts
of different lengths, most when several long ones run side by side. To Linux and to the guard this
memory is gone.

- On two Sparks the pile grew from 106.6 to 112.2 GiB in one load, 5.6 GiB, and the guard stopped the
  engine in the next short prompt.
- One Spark always gave the blocks back, because its slots need that memory again. The code for it
  ran only where slots have such memory (`prefill_memory_slots`), so not on two Sparks.
- Now every shape with an expert pool checks before each step whether the step could bring
  `MemAvailable` near the guard's line. Only then do the blocks go back: eight times in 13 minutes of
  the heaviest load, 14 to 23 ms each time. The lowest point rose from 1.97 to 4.07 GiB, and speed
  stayed the same.
- An image needs 2.97 GiB for about a second on each of two Sparks, more than any prompt step. The
  same check runs before the vision tower is read.
- **A step takes more from the driver than it uses.** On two Sparks a prompt step of 16,384 rows has
  1.75 GiB in use at most, but the blocks that are free do not fit its sizes: PyTorch takes 2.7 to
  3.1 GiB for it. The check asked only for the 1.75, so the lowest point was 2.30 GiB in one run with
  11,050 slots, after 2.77 and 3.30 in two others. Ask for what the driver gives, not for what
  PyTorch says it uses.
- **A small buffer that lasts can hold a large block.** A table of 1.6 MiB kept 112 MiB on one Spark,
  and three buffers of 52 MiB together kept 128, because each was made while the block had room and
  then stayed. Allocate such buffers with `alloc_device_aligned`, which is memory of their own: unused
  memory fell from 295 to 105 MiB. Giving the blocks back before the buffer is made does not help, since
  another buffer uses a part of the block at that moment.
- PyTorch's allocator settings bring nothing here, and a split limit does harm
  ([record](../experiments/2027-01-02-engine-settings/README.md)).

## Memory that was freed

Parts of one Spark's memory that turned out not to be needed, measured with 4 KiB pages:

| Part | Freed | State |
|---|---:|---|
| Token rows read from the checkpoint file | 0.92 GiB | taken out: kernels read a mapped file |
| Host copies of compiled GPU programs, moved to a file | 0.83 GiB | works; the GPU does not read them. Only those with pages of their own: others lie between data that is in use ([start fault](../experiments/2027-01-01-program-copies/README.md)) |
| Unused ends of two packed vocabulary tables | 0.62 GiB | works; only where the tables lie in ordinary memory, as with 4 KiB pages |
| Row readers' host memory, lent between long prompts | 0.62 GiB | rewritten with locked memory |
| Position tables, only the rows in use | 0.44 GiB | rewritten with locked memory |
| Row reader's cache rows kept in its early buffers | 0.37 GiB | works |
| One set of secondary graphs, 28 captures instead of 52 | 0.21 GiB | works |
| Five smaller parts | 0.50 GiB | work |

All parts together gave 258 more slots: decode with one request 2.1% (prose) and 3.3% (code) faster,
with four requests 4.6% and 6.3%, and the first token up to 6.5% sooner, with the same answers. That
was before two parts were rewritten and one was taken out. The current set has not been timed.

Other finds:

- **Expert scales as 4-bit and later 2-bit codes** freed about 2.1 GiB per Spark. That paid for a
  context of a million tokens on three Sparks.
- **The picture encoder split across the ranks** saves 0.68 GiB per rank on four Sparks and 0.59 on
  three.
- **Extra NCCL communicators** took 0.9 GiB per rank on three Sparks (candidate-55). Candidate-91
  has no NCCL any more.
- **The idle launcher** on every node but the head held 0.98 GiB in candidate-12. A probe was
  written, its result was never recorded, and nobody has looked again since.
- **A leak in the scratch of one kernel:** 32 MiB per layer, kept from the layer's first use. All
  layers now share 1 MiB.
- **Tensors held twice:** none. The engine's tensors add up to what PyTorch has allocated.

## Memory that a kernel still uses

The CPU runs ahead of the GPU by up to two steps. Memory must not change or go away until the last
kernel that uses it is done. Three places got this wrong; all were found on 2026-12-29:

- **A slot that moves.** A move and the read of a new expert into the freed slot run on two GPU
  streams. The read could finish first, and the late move then overwrote the new expert. In the
  candidate from 26 December to r16, on one Spark. The copy stream now waits for the move.
- **A prompt buffer that is dropped.** Its memory went while kernels still wrote to it: an illegal
  address, and the engine stops. It now waits for the GPU first.
- **Sampling settings in host memory.** Two buffers were used in turn, but the drafter of the step
  before last can still read one when the CPU writes it. By reading, no answer could change. Three
  buffers rule it out.

The first and the third cost no waiting on the CPU: a stream waits for an event, or there is one
buffer more. A test finds such faults only when the GPU is kept busy, because on an idle GPU the
kernels are done in time.

## KV cache

Most of one Spark's KV pool was not for conversations. Of 12,076 blocks, 7,680 were window blocks
for two prompt chunks in flight, one set for each group of layers. Layers run one after another, so
they can take turns with one set:

- A full context of 1,048,576 tokens then runs in 5,040 blocks. The other 7,036 (1.49 GiB) are 88
  more expert slots.
- A smaller pool alone would lose ended conversations. So the last blocks of a finished request,
  about 7 MB, are also written to the drive.
- One pair of boots with 4 KiB pages: decode 1.1 to 2.7% faster. After somebody else's prompt of
  1,047,000 tokens, the next turn of a short conversation starts after 0.6 s instead of 4.5 s. The
  tokens after that first one take 12% longer. The pair with 64 KiB pages is not finished yet.
- Other shapes gain room for conversations while a prompt is read, by arithmetic: 0.84 GiB per
  node on four Sparks, 0.70 on two and 0.61 on three.

## Starting and stopping safely

- **A stopped engine returns its memory over seconds.** `cluster start` waits until `MemAvailable`
  stops rising. Scripts written by hand must wait too, until about 110 GiB are available.
- **Too little memory can restart the node.** On 2026-12-28 a start seconds after a killed engine
  probably took `sp8` down, and a test program that took the slots' memory twice did the same to
  another node. No crash dump exists for `sp8`, so that cause is not proven.
- **The guards** stop the engine's container on the first reading below the line: 5 GiB while
  starting and 3 GiB while serving, or 3 and 2 GiB on one and two Sparks. They save the evidence to
  `/var/log/spark-memguard`.
- **`cluster start` cleans up first:** it drops caches, compacts memory and puts it in order. This
  changes no permanent setting.
- **The loader uses up small free pieces first**, before it places the weights. So they lie in
  blocks of 2 MiB or more even on a node that has been in use for long.

## Code or Linux setting

| Need | How it is met | Can code replace it? |
|---|---|---|
| Kernels read correct host memory | Locked and registered in code (in work) | yes |
| Per-CPU lists | Serving: the main thread stays on one CPU. Start: the lists are emptied in code | yes |
| Memory in order at the start | `cluster start` | already code |
| No swap, unlimited locked memory | Container flags that `bin/spark` sets | already ours |
| 64 KiB pages and the memory saver | Kernel and driver module on the host | no; without them the 4 KiB profiles run with fewer slots |
| On 64 KiB pages: huge pages off, 45,166 KiB reserve, own swap file | Boot service on the host, as today | not examined |
| Unused network ports hold about 1.8 GiB | Nothing is done | no: fewer receive queues should free about 1.2 GiB, but that is a host setting; never tried |

## How to measure memory without fooling yourself

- **Count the per-CPU lists** when you compare free memory before and after on 64 KiB pages. Three
  tests failed because they did not. Under load too: one image seemed to leave 0.27 GiB less than
  another on one and on two Sparks, and with the lists both left the same to 0.04 GiB. The guard does
  not count them, so its margin is the smaller number.
- **Be alone on the node.** On 2026-12-28 another container ran for five seconds in the middle of a
  memory test, and the test missed 226 MiB.
- **Watch the lowest point, not the end.** Look at least every second, through the start and
  the longest prompt.
- **Do not look with a tool that copies.** Reading a copy of the engine's heap used enough memory
  for the guard to stop the engine.
- **Check the state of the node.** A fresh boot reads 249 to 254 GB/s, a used node 229 to 237.
- **Do not measure right after writing many files.** The drive stays slow for a while.
- **Beware of the L2 in bandwidth tests.** A piece read twice in a row comes from the cache.
- **Time decode again after long prompts.** That is when lent memory may not have come back.

## Open questions

1. What emptying the per-CPU lists gives the start of two, three and four Sparks. Only one Spark has
   been measured.
2. Building and testing the locked memory in SparkNet, then a run on several Sparks.
3. A trace of GPU faults on two to four Sparks, with pictures and with LoRA.
4. The timed boots of the current set of freed memory, and the KV pair with 64 KiB pages.
5. The 947 MiB of token rows: a way to free them without a kernel reading a file.
6. Why long prompts lose 0.7 to 0.9% on three Sparks when memory is in order.
7. Lending the KV blocks that only a very long context needs: 52 more slots, written, never run.
8. Slots the drive writes directly, without staging: built, never run in an engine.
9. Proof of the driver fault, and whether to report it to NVIDIA.
10. Prompts just under 4,096 tokens leave one Spark only 0.32 GiB above the guard's line.

## Sources

Folders are under `experiments/`. "On main's line" means the record is in candidate-91's branch.

| Topic | Record | Branch |
|---|---|---|
| Hang and wrong words | `2026-12-28-one-spark-gains` | `exp/2026-12-28-one-spark-gains-64k` |
| Exposure of the releases, SparkNet's repair | `2026-12-28-fix-gpu-host-reads` | `exp/2026-12-28-fix-gpu-host-reads` |
| Per-CPU lists | `2026-12-28-freed-pages-on-cpu-lists` | `exp/2026-12-28-freed-pages-on-cpu-lists` |
| Per-CPU lists during the start | `2026-12-29-memory-on-one-cpu` | `exp/2026-12-29-memory-on-one-cpu` |
| Size of a compile process | `2026-12-29-compile-process-memory` | `exp/2026-12-29-compile-process-memory` |
| Prompts just under 4,096 tokens | `2026-12-29-memory-of-middle-prompts` | `exp/2026-12-29-memory-of-middle-prompts` |
| Freed memory | `2026-12-28-memory-for-experts` | `exp/2026-12-28-one-spark-gains-64k` |
| Memory that PyTorch keeps | `2027-01-01-two-spark-prompt-cache` | `exp/2027-01-01-two-spark-prompt-cache` |
| Small lasting buffers, allocator settings | `2027-01-02-allocator-gap`, `2027-01-02-engine-settings` | branches of the same names |
| What the slots leave to others, worth of 50 experts | `2027-01-02-slot-reserve` | `exp/2027-01-02-slot-reserve` |
| Lent memory | `2026-12-26-prompt-memory-slots`, `2026-12-28-prompt-buffers`, `2026-12-28-tp1-64k-slots` | on main's line |
| KV pool, tightest point | `2026-12-28-kv-memory-for-experts`, `2026-12-28-shared-kv-blocks` | `exp/2026-12-28-kv-memory-for-experts`, `exp/2026-12-28-shared-kv-blocks-no-memory` |
| Kinds of memory, slots | `2026-12-26-resident-experts-gpu-memory`, `2026-12-26-expert-read-options` | on main's line |
| Copies, drive-written slots | `2026-12-28-copies-during-prompts` | `exp/2026-12-28-copies-during-prompts` |
| Memory halves | `2026-12-27-page-kind-sort` | on main's line |
| Layouts by half | `2026-12-28-slots-in-the-fast-half`, `2026-12-28-layer-experts-in-one-half`, `2026-12-27-layer-memory-layout` | branches of the same names |
| Sort on one Spark, prompt loss on three | `2026-12-28-sorted-memory-one-spark`, `2026-12-28-sort-and-long-prompts` | `exp/2026-12-28-sorted-memory-one-spark`, `exp/2026-12-28-freed-pages-on-cpu-lists` |
| Encoder split, idle launcher | `TODO.md`, `2026-10-29-headless-memory` | on main's line |
| State of a node's memory | [doctor.md](doctor.md#memory) | on main's line |
| Page tables, memory saver | `2026-10-02-kernel-64k/memory-profile`, `2026-10-02-kernel-64k/uvm-pool` | on main's line |
| NCCL's memory | `2026-10-26-spark-ds41f-candidate/candidate-55/boot-memory` | on main's line |
| Display memory | `TODO.md`, "Display reserve" | on main's line |
| Display memory beside a screen | `2026-12-29-display-reserve-in-pieces` | `exp/2026-12-29-display-reserve-in-pieces` |
| Memory still in use | `2026-12-29-reads-after-moves`, `2026-12-29-settings-buffers` | on main's line since r17; `exp/2026-12-29-settings-buffers` |
| Dropped buffers | tests in `tests/test_prompt_memory.py` | `exp/2026-12-29-proven-second-tip` |
