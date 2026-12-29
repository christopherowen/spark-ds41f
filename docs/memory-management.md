# Memory management on DGX Spark

What we know about the memory of a DGX Spark and how the engine uses it, as of 2026-12-29, 11:00 UTC.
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
8. **How large the free blocks are hardly matters on one Spark.** After a restart of the node almost
   all slots lay in whole blocks of 512 MiB, and the engine was not measurably faster. For three
   and four Sparks it is open. See [Block size](#block-size).

## What a Spark has

- 128 GiB of LPDDR5X in one address space for CPU and GPU, about 273 GB/s in theory. Linux
  reports 123.2 GiB (`MemTotal`). With the engine stopped about 118 GiB are available.
- About 2 GiB (2,032 MiB) are set aside by the firmware for the display. Linux does not count
  them, but the engine can use most of it: see [Display memory](#display-memory).
- The GPU has 24 MiB of L2 cache. There is no separate GPU memory.
- `nvidia-smi` and CUDA's free number do not see everything. Page cache, the per-CPU lists and
  memory that is still being given back all matter.

One Spark while serving (`tp1`, 64 KiB pages, candidate-91 r20, 5,927 expert slots):

| Owner | GiB |
|---|---:|
| Expert slots (`5,927`, `563` lent to `>= 4,096`-row prompts, `59` to `1,024..4,095`) | 98.8 |
| Other weights (vocabulary tables in display memory) | 10.9 |
| KV cache (`5,040` shared window blocks; `128 GiB` ring + ends on drive) | 1.07 |
| CUDA graphs (`28` captures, `[0, 3]` secondary) | 1.3 |
| Engine workspace | 0.7 |
| Engine process, host memory (duplicate CUDA ELFs paged to file) | 2.2 to 2.8 |
| API server, host memory | 1.0 to 1.4 |
| Left available (screen connected: `>= 3.02`) | 3.2 to 4.5 |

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

## Block size

The driver takes GPU memory page by page from Linux's free lists, so an allocation is only as
contiguous as the free memory is. With 64 KiB pages the largest block is 512 MiB.

**A node in use has no free block of 512 MiB, and only a restart gives them back.** Small objects of
the kernel lie in all of them: on `dgx3` 246 of 260 held slab pages and 240 other pages of the kernel
or a driver. They cannot be moved, and only a small part of the slab can be dropped. The tidying in
`cluster start` already reaches the most there is, at every size:

| Blocks of | Free on a used node | At best | Just after a restart |
|---|---|---|---|
| 2 MiB and more | 112.9 GiB | 113.4 | 118.1 |
| 32 MiB and more | 72.0 GiB | 72.1 | 117.9 |
| 128 MiB and more | 22.0 GiB | 22.1 | 117.5 |
| 512 MiB | 0 | 0 | 116.5 |

**A restart is a snapshot.** Of its 233 whole blocks 187 were left after one engine, 164 after two.

**It does not make one Spark faster.** With 84.5 of the slots' 87.5 GiB in whole blocks, against none
before, the same build was 0.18% faster in the first start and 0.39% in the second; the rule set
before the test asked for 0.8%. A few tenths may be real, but there was one start to compare with.
So large blocks are no reason to restart a node that serves with one Spark.

### Linux moves memory every 32 seconds

Linux compacts memory by itself (`vm.compaction_proactiveness`, 20 by default). Every half second its
thread `kcompactd` looks whether at least 10% of the free memory lies in blocks of the largest huge
page. If not, it moves programs' memory and page cache about to make some, and if that brings
nothing, it tries again 32 seconds later. On a used node with 64 KiB pages it can never succeed, so
it goes on for ever.

- **It breaks up blocks while the engine starts.** Measured on `dgx4`: 4.5 s on a whole core, 4.8 GiB
  moved, and the free pieces below 2 MiB grew from 0.9 to 4.9 GiB. No allocation asked for it.
- **Our tidying sets the timer.** It wakes the thread, so one run comes at once and the next 32 s
  later. On one Spark the slots are taken 45 to 47 s after the tidying, so one run always comes
  before them, and they get 3 to 4 GiB of small pieces. As the restart shows, that costs next to
  nothing.
- **While the engine serves the runs are short:** up to 70 ms every 32 s on a restarted node, and
  less than 0.25 s on a used one. Measured across 1,467 decode steps and 6 `kcompactd` runs on
  `dgx4`, steps during a run were not slower than 8 to 24 s later (`-57 ms` across `173 s`, `-0.03%`).
- **On a restarted node** it does not run as long as enough whole blocks are free.

Two ways would keep a run from coming before the large memory is taken: take that memory first, or
let the tidying pause the timer. Neither is built. On one Spark there is next to nothing to win, and
on three and four Sparks the times are not measured.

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
older way, through `/dev/dri/card0`, reached 10 GB/s at random. Since candidate-91 r18
(`2026-12-29-display-reserve-in-pieces`) vocabulary tables may span several free pieces of the
reservation, so all three tables fit beside a real connected screen on `dgx1` (saving 0.51 GiB of
ordinary memory without altering the display). A desktop on the node uses more of the reservation,
which is one reason why the nodes boot without one.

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

**Repair, in code:** lock the memory with `mlock` and then register it (`lock_for_kernels` in Python,
`LockedHostMemory` in SparkNet). That keeps today's speed. `cudaHostAlloc` would be right too, but
eight times slower where kernels read repeatedly. SparkNet's locked exchange region (patches 0015 to
0017) is built into candidate-91 from r19 on and verified across two, three and four Sparks (within
0.4% of unlocked speed, 0 errors).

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

**What the start and slot reclaim do** (`2026-12-29-memory-on-one-cpu`, `2026-12-29-slots-back-with-all-lists`,
in candidate-91 r18 and r19): the start drains all CPUs' lists before choosing the number of compile
processes (`1.0 GiB` counted per process in r20) and before measuring KV memory (+0.55 to 1.0 GiB at
the lowest point, first start 62 s shorter), and `_take_memory_back` drains other CPUs' lists whenever
they let more lent slots return (0.03 s after a full context instead of up to 107 s). The Linux setting
`vm.percpu_pagelist_high_fraction=768` was tested on `dgx1` and works, and we do not require it.

## Memory that is lent

A long prompt needs large buffers, and a decode step uses the first few rows of them. On one Spark the
rest holds expert slots between long prompts:

- 563 of the 5,927 slots (about 8.6 GiB) have memory only between long prompts
  (`prefill_memory_slots`). Before a prompt step of 4,096 rows or more they give it up; before a
  middle prompt step of 1,024 to 4,095 rows the last 59 slots (`900 MiB`) give theirs up; and four
  small steps after the prompt as many slots as fit get their memory back (retrying every 16 small
  steps if any remain out).
- During startup (`pool.starting`), the lent tail slots stay unmapped until `resume_first_fill()` so
  graph capture and API startup stay well above the 3 GiB startup guard even with a screen connected.
- `memory_beside_slots` reserves `3.5 GiB` above the slots (`2,048 MiB` guard + `620 MiB` short-prompt
  blocks + `480 MiB` `/tokenize` of 1M tokens + `440 MiB` margin, plus `440 MiB` until both processes
  have grown), and `_watch_cache` returns PyTorch's unused block cache before steps and four times a
  second while idle whenever `MemAvailable` approaches that line.
- Requests with `prompt_logprobs` compute scores in pieces of 256 rows instead of 1,024
  (`2026-12-29-prompt-scores-in-pieces`), removing a 4.7 GiB retention growth across rising lengths,
  and the API server middleware (`2026-12-29-api-memory-back`, vLLM patch 0062) trims glibc's heap and
  drains its CPUs' lists after requests of 256 KiB or more.
- Verified on freshly rebooted screen-connected `dgx1` (`new-3`, candidate-91 r20, 62 requests
  including `1,046,941`-token full context, 35 rising short prompts with scores, and repeated `1M`
  `/tokenize` counts): `MemAvailable` stayed at **`>= 3.02 GiB`** at every moment (`3.14 to 3.21 GiB`
  on `/tokenize` counts, against `2.31 GiB` before).

| Step | Slots | Decode |
|---|---|---|
| Prompt scratch lent (2026-12-26) | 5,320 to 5,520 | 1.7 to 6.5% faster |
| All prompt buffers lent (2026-12-28) | 5,346 to 5,472 | 1.0 to 3.9% faster |
| Room of the 64 KiB kernel with the memory saver | 5,472 to 5,640 | 0.9 to 4.0% faster |

The rows are separate comparisons on different builds; their percentages do not add up.

## Memory that PyTorch keeps

A prompt step runs outside the captured graphs and asks PyTorch for some hundred buffers whose sizes
go by its rows. PyTorch keeps every block it once got from the driver and uses it again only for a
request that fits. So prompts that are each longer than all before them take new blocks beside the
old ones. How far that goes depends on the shape:

- **One Spark: bounded.** The engine empties PyTorch's cache before every step of 1,024 to 4,095
  rows, and longer steps use the memory of the slots. 18 rising lengths from 50 to 4,095 tokens took
  0.83 GiB with 5,781 slots, and 3.84 GiB were left (available memory plus the per-CPU lists).
- **Two to four Sparks: not measured yet.** From the code, nothing empties the cache for steps of up
  to 4,096 rows there. PyTorch's allocator alone, replayed with the requests of one recorded step of
  one Spark, keeps 3.0 GiB after 28 rising lengths and 9.8 after 102, where the largest step needs
  0.55. A client for two Sparks is on `exp/2026-12-29-memory-of-many-lengths`.
- **Prompts with scores (`prompt_logprobs`): a real loss on one Spark**, and by the code on every
  shape. The logits of up to 1,024 rows were made at once, up to 505 MiB in one block of the
  prompt's own size. Three prompts of 330, 560 and 800 tokens took 0.77 GiB, and 14 of 100 to 787
  tokens 4.7. `exp/2026-12-29-prompt-scores-in-pieces` makes them in pieces of 256 rows, always the
  same 126 MiB. Its unit tests pass; no engine has run it yet.

One block for the memory of all prompt steps was tried on one Spark. It keeps the level constant, but
it takes 0.7 GiB from the start to save 0.83 at most, so one Spark does not use it.

`expandable_segments` is not a way out: it builds memory from pieces of 2 MiB whose page tables Linux
cannot move, which broke up the free blocks of 512 MiB and cost 1.2% decode speed
(`2026-11-21-boot-variance-contiguous-pool`).

## Memory that was freed

Parts of one Spark's memory that turned out not to be needed, measured with 4 KiB pages:

| Part | Freed | State |
|---|---:|---|
| Token rows read from the checkpoint file | 0.92 GiB | taken out: kernels read a mapped file |
| Host copies of compiled GPU programs, moved to a file | 0.83 GiB | works; the GPU does not read them |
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
- **`cluster start` cleans up first:** it drops caches, compacts memory and puts it in order
  (`free_memory.py`). If ordering reaches its 50 s deadline or the 60 s SSH limit, the worker unmaps
  its huge pages before zeroing `nr_hugepages`, `cluster start` terminates any lingering worker and
  verifies `HugePages_Total == 0`, and the start refuses to launch containers if huge pages may still
  be held (`fix/2026-12-29-start-memory-order-guard`).
- **Contiguous 512 MiB blocks on used nodes (`2026-12-29-contiguous-memory`):** Linux's compaction runs
  every 32 s and breaks 512 MiB blocks into pieces while leaving 112 of 115 GiB in `>= 2 MiB` blocks.
  On one Spark, rebooting `dgx3` so 60 to 80% of engine memory lay in 512 MiB blocks changed speed by
  only 0.18 to 0.39% across seven groups.
- **The loader uses up small free pieces first**, before it places the weights. So they lie in
  blocks of 2 MiB or more even on a node that has been in use for long. The expert slots of one
  Spark come later and still get 3 to 4 GiB of smaller pieces
  ([why](#linux-moves-memory-every-32-seconds)).

## Code or Linux setting

| Need | How it is met | Can code replace it? |
|---|---|---|
| Kernels read correct host memory | Locked and registered in code (in candidate-91 r19; bounce rings locked on `fix/2026-12-29-lock-bounce-rings`; tool mapped-file copies closed on `fix/2026-12-29-mapped-file-gpu-copies`) | yes |
| Per-CPU lists | Serving: the main thread stays on one CPU; API server trims heap and CPU lists after long texts (`exp/2026-12-29-api-memory-back`). Start: `memory-on-one-cpu` in r18 | yes |
| Memory in order at the start | `cluster start` (with huge-page timeout abort guard on `fix/2026-12-29-start-memory-order-guard`) | already code |
| Linux compacts memory before the large memory is taken | Nothing is done; costs next to nothing on one Spark | probably: take the large memory within 32 s of the tidying |
| No swap, unlimited locked memory | Container flags that `bin/spark` sets | already ours |
| 64 KiB pages and the memory saver | Kernel and driver module on the host | no; without them the 4 KiB profiles run with fewer slots |
| On 64 KiB pages: huge pages off, 45,166 KiB reserve, own swap file | Boot service on the host, as today | not examined |
| Unused network ports hold about 1.8 GiB | Nothing is done | no: fewer receive queues should free about 1.2 GiB, but that is a host setting; never tried |

## How to measure memory without fooling yourself

- **Count the per-CPU lists** when you compare free memory before and after on 64 KiB pages. Three
  tests failed because they did not.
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

1. PyTorch's retained blocks across many rising prompt lengths up to 4,096 rows on three and four
   Sparks (two Sparks passed 40 rising lengths without sinking, and `2026-12-29-two-spark-memory-to-slots`
   qualified 10,900 half-expert slots in six boots on `dgx1` and `dgx2` with `+2.0` to `+8.4%` decode,
   `-2.3` to `-25.2%` first token, and `MemAvailable >= 3.25 GiB` head / `5.70 GiB` peer across full 1M
   context, three 1M `/tokenize` counts, and `TinyERC5` `ultra` LoRA).
2. Extending file-backed `PositionTable`, host CUDA ELF paging (`move_program_copies`), and `[0, 3]`
   secondary graphs to profile configuration for `tp3-triangle-4k` and recalculating `tp1-4k` slots.
3. A trace of GPU faults on two to four Sparks, with pictures and with LoRA.
4. Timed speed boots of the KV pair with 64 KiB pages on three and four Sparks.
5. The 947 MiB of token rows: reading missing rows on demand from the drive without a kernel reading a
   mapped file (`token-rows-on-demand`).
6. Why long prompts lose 0.7 to 0.9% on three Sparks when memory is in order.
7. Lending the KV blocks that only a very long context needs: 52 more slots, written, never run.
8. Proof of the driver fault (`uvm_ats_faults.c`), and whether to report it to NVIDIA.
9. What 512 MiB block size is worth on three and four Sparks, where all experts are in memory and
   broken-up blocks once cost 1.2% decode speed before free memory was put in order by halves.

## Sources

Folders are under `experiments/`. "On main's line" means the record is in candidate-91's branch.

| Topic | Record | Branch |
|---|---|---|
| Hang and wrong words | `2026-12-28-one-spark-gains` | `exp/2026-12-28-one-spark-gains-64k` |
| Exposure of the releases, SparkNet's repair | `2026-12-28-fix-gpu-host-reads` | `exp/2026-12-28-fix-gpu-host-reads` |
| Per-CPU lists | `2026-12-28-freed-pages-on-cpu-lists` | `exp/2026-12-28-freed-pages-on-cpu-lists` |
| Freed memory | `2026-12-28-memory-for-experts` | `exp/2026-12-28-one-spark-gains-64k` |
| Lent memory | `2026-12-26-prompt-memory-slots`, `2026-12-28-prompt-buffers`, `2026-12-28-tp1-64k-slots` | on main's line |
| Memory PyTorch keeps | `2026-12-29-memory-of-many-lengths`, `2026-12-29-prompt-scores-in-pieces` | branches of the same names |
| KV pool, tightest point | `2026-12-28-kv-memory-for-experts`, `2026-12-28-shared-kv-blocks` | `exp/2026-12-28-kv-memory-for-experts`, `exp/2026-12-28-shared-kv-blocks-no-memory` |
| Kinds of memory, slots | `2026-12-26-resident-experts-gpu-memory`, `2026-12-26-expert-read-options` | on main's line |
| Copies, drive-written slots | `2026-12-28-copies-during-prompts` | `exp/2026-12-28-copies-during-prompts` |
| Memory halves | `2026-12-27-page-kind-sort` | on main's line |
| Block size, Linux's compaction | `2026-12-29-contiguous-memory`; the speeds: `2026-12-29-gap-to-the-candidate` | branches of the same names |
| Layouts by half | `2026-12-28-slots-in-the-fast-half`, `2026-12-28-layer-experts-in-one-half`, `2026-12-27-layer-memory-layout` | branches of the same names |
| Sort on one Spark, prompt loss on three | `2026-12-28-sorted-memory-one-spark`, `2026-12-28-sort-and-long-prompts` | `exp/2026-12-28-sorted-memory-one-spark`, `exp/2026-12-28-freed-pages-on-cpu-lists` |
| Encoder split, idle launcher | `TODO.md`, `2026-10-29-headless-memory` | on main's line |
| State of a node's memory | [doctor.md](doctor.md#memory) | on main's line |
| Page tables, memory saver | `2026-10-02-kernel-64k/memory-profile`, `2026-10-02-kernel-64k/uvm-pool` | on main's line |
| NCCL's memory | `2026-10-26-spark-ds41f-candidate/candidate-55/boot-memory` | on main's line |
| Display memory | `TODO.md`, "Display reserve" | on main's line |
