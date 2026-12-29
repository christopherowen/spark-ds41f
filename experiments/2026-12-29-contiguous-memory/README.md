# Memory as contiguous as possible

**Status (29 December, 08:25 UTC): closed for one Spark, nothing from here goes into the candidate.** Open for three and four Sparks.

- **What contiguity is worth on one Spark: next to nothing.** dgx3 before and after a restart, same build: no slot lay in a whole 512 MiB block before, 84.5 of 87.5 GiB did after. The speeds were 0.18% and 0.39% higher, below the 0.8% that was set as the rule before the test.
- **Where the small pieces come from:** the kernel's own compaction, every 32 seconds. Our tidying sets that timer, and one run falls between the tidying and the slots.
- **What tidying can reach:** it already reaches the limit. Whole blocks of 512 MiB come back only with a restart of the node, and of those 233 blocks 46 were gone after one engine and 23 more after two.
- **Booted, not to be merged:** allocating the slots while the loader still holds the "small" free pieces (`exp/2026-12-29-slots-before-scraps`, 504e5f5dfac). It is safe and changes no answer and no speed, but the loader does not hold the small pieces at that moment.
- **Parked:** the handles of the lent slot memory; a pool that takes the large blocks there are; the large memory before the compaction, for three and four Sparks. No code.
- **Dropped before it ran:** the kernel test of block sizes (`block_size.py`).

Base: candidate-91, `ae5f6e51511` (r15) for this record, `3e4970b73d0` (r16) for the change.

## What the engine allocates

By reading the code and earlier records; sizes with 64 KiB pages.

| What | Size | Call | When | Given back and taken again |
|---|---|---|---|---|
| Expert slots, one Spark | 5,640 of 16.78 MiB, 92 GiB; 526 of them (8.6 GiB) are lent | one `cuMemCreate` per role for the kept part, one per role for the lent part | start, after the weights | the lent part, around long prompts |
| Expert slots, two Sparks | 10,240 on each node | one `cudaMalloc` per role | start | no |
| Prompt buffers, one Spark | about 2.6 GiB | `cuMemCreate`, kept part and tail; the kept part grows in small extra pieces | start; tails with long prompts | yes, opposite to the slots |
| Hidden states of a long prompt, one Spark | the rest of the 8.6 GiB | PyTorch, `cudaMalloc` | each long prompt | yes |
| Weights and drafter | one Spark 9.4 GiB; three Sparks 96.5 GiB pool in November | one arena, or the pool (three and four Sparks) | start | no |
| KV cache | one Spark 2.56, three 4.91, four 16.5 GiB | one `torch.zeros` | start | no |
| CUDA graphs | one Spark 1.6 GiB | driver | start | no |
| Staging, row readers, ring of the KV drive | small; ring 32 MiB | `cudaHostAlloc`, or registered | start | no |

Not read: SparkNet's region, display memory, LoRA, pictures.

The driver (source of 580.196.07) takes system memory one 64 KiB page at a time from the kernel's free lists. So one large call is only as contiguous as the free memory was. `expandable_segments` is not set in any serving profile.

## Which kernel objects hold the 512 MiB blocks

**Method.** `free_blocks_logger.py` notes the free blocks of every size each 30 s on `dgx1` to `dgx4` since 01:41 UTC. `who_holds_blocks.py` read the flags of every page on `dgx3` and `dgx4` while no engine held the memory: three readings on `dgx3` (01:51:26 to 01:51:36) and six on `dgx4` (01:51:28 to 01:52:31). The table takes the reading with the most free memory on each node. Whether the start's clean-up had already run at that moment was not recorded.

| 250 blocks of 512 MiB with RAM | dgx3, 114.7 GiB free | dgx4, 117.8 GiB free |
|---|---:|---:|
| completely free | 0 | 0 |
| only movable pages in the way (compaction could free it) | 0 | 0 |
| with slab pages | 240 | 246 |
| with kernel or driver pages that carry no mark | 238 | 235 |
| with page tables | 29 | 49 |
| **blocks to win if every slab page and page table were gone and the movable pages were moved** | **12** | **15** |

- 9 blocks on each node are mostly full of unmarked pages (3.6 GiB). They are packed together and do no harm.
- **The harm comes from 0.8 to 1.0 GiB of small kernel objects spread over the other 241 blocks:** 481 MiB of slab and 364 MiB of unmarked pages on `dgx4`, 564 and 432 MiB on `dgx3`. Per block that is 1.8 MiB (`dgx4`) and 1.25 MiB (`dgx3`) in the median.
- **Slab that can be dropped is small:** 135 of 978 MiB on `dgx4` and 201 of 1,055 MiB on `dgx3` count as reclaimable (`SReclaimable`). The rest is in use by the kernel: buffers of 4 to 128 KiB, `task_struct`, `kernfs`, `trace_event_file`, the driver's own objects.
- **The page tables of the IOMMU are not the main cause**, unlike the record of 7 December says: 45 MiB in all, so at most 717 of the 5,818 unmarked pages that are spread out on `dgx4`.
- What the unmarked pages are is inferred, not shown: `vmalloc` memory with the kernel stacks (215 MiB), per-CPU data (20 MiB) and the IOMMU's tables (45 MiB) add up to 280 MiB, against 364 MiB spread out on `dgx4`.

**Why they are everywhere.** While an engine runs, 232 to 234 of the 252 blocks the kernel counts are marked unmovable, because the driver's memory fills them. Whatever the kernel allocates in those hours goes into gaps between the driver's pages, in any block, and stays when the engine ends. That is by the logger's block types and by reading the kernel's allocator (mainline 7.0). It fits the records: 233 free blocks after a restart of the node, then 202, 169 to 202 after a few engine starts (6 December), 38 to 79 GiB after a day (7 December), 1 to 67 blocks on 27 December, none now.

**Answer: they cannot be dropped before a start.** The reset already drops what can be dropped (`drop_caches` 3). More passes could win at most the reclaimable part, and 235 to 238 blocks would still hold other pages. Only restarting the node gives the large blocks back, for a few engine starts.

**What a used node does have:** with 115 GiB free, 112 GiB lie in blocks of 2 MiB or more and 66 to 75 GiB in blocks of 32 MiB or more (`dgx4` 01:46, `dgx3` 01:51).

**Is it worth more work?** Probably not. On 27 December the nodes had 3, 1, 67 and 12 free blocks of 512 MiB after the reset, and read at 252 to 253, 253 to 254, 247 to 248 and 247 to 248 GB/s: the node with the most large blocks was not faster (`../2026-12-27-page-kind-sort/`). The 1.3 to 1.6% that decode lost on three Sparks after engine starts (6 and 7 December) was measured before free memory was sorted by halves. That sort later gave 0.7 to 1.3% decode on three Sparks, so the halves may explain most of it. This comparison is across nodes and has not been tested directly.

**Proposal**
1. Leave the reset as it is, and stop trying to win back 512 MiB blocks.
2. Do not merge the change below: it does not keep the pieces below 2 MiB out of the slots.
3. The pool of three and four Sparks needs 64 free blocks of 512 MiB and skips without a log line. On nodes like these it is off, and the arena behind the sponge does the work. Whether to remove the pool, so that all shapes start one way, can be decided when three or four Sparks are booted anyway: no extra boot for it.

## Change: slots before the small free pieces (not to be merged)

**Idea.** The loader takes free pieces out of the way ("sponge") so that the weights lie in larger blocks, and releases them just before the expert slots are allocated. The change releases them after the slots have their memory, so that the slots come from the larger blocks. If less than 8 GiB would stay available meanwhile, part of them is released before. It acts on one and two Sparks, only during the start.

**Boot.** `slots-first-1` on `dgx4`, 07:40 to 07:47 UTC, `boot.sh` on `exp/2026-12-29-slots-before-scraps-boot`: r16 with the freed memory plus this change, 5,781 slots of which 563 are lent. Its counterpart `freed-1` is the same without the change, on the same node at 02:18 UTC (`../2026-12-29-memory-of-many-lengths/`). One boot each.

| | without (`freed-1`) | with (`slots-first-1`) |
|---|---:|---:|
| start | 123 s | 122 s |
| lowest `MemAvailable` during the start | 3.60 GiB | 3.75 GiB |
| lowest with the same 11 prompts | 3.81 GiB | 3.71 GiB |
| answers as recorded | 11 of 11 | 11 of 11 |
| decode of the four short prompts, tokens/s | 16.49, 21.78, 17.92, 25.06 | 16.55, 21.79, 17.95, 25.08 |
| first token of the two prompts of 138,000 tokens | 47.4 and 46.3 s | 47.5 and 46.2 s |

Decode differs by 0.2% and the first token by 0.3% at most, in both directions: no difference that two single boots could show. While the slots were allocated, `MemAvailable` fell to 11.7 GiB, so the 8 GiB rule did not act.

**What the slots really got**, by the free lists four times a second (`runs/slots-first-1/slots-got.txt`, `free-blocks.jsonl.gz`):

| Free GiB in pieces of | below 2 MiB | 2 to 16 MiB | 32 to 256 MiB | 512 MiB |
|---|---:|---:|---:|---:|
| 2.5 s before the slots were ready | 4.2 | 40.7 | 52.0 | 0 |
| slots ready | 0.35 | 4.4 | 5.2 | 0 |
| after the held 4.75 GiB were released | 0.8 | 7.9 | 5.8 | 0 |

- **The slots took 3.9 GiB of pieces below 2 MiB**, about 4.5% of their 86.9 GiB. The change was meant to prevent exactly that.
- **The loader held 4.75 GiB, but mostly in pieces of 2 to 16 MiB:** that size grew by 3.5 GiB on the release, the pieces below 2 MiB by 0.5 GiB. So the new line in the log, "4.8 GiB of small free pieces", is wrong.
- **Only the drafter's pieces are still held at that point.** The loader had taken 4.0 GiB for the target and 4.75 GiB for the drafter. The first part, also mostly pieces of 2 to 16 MiB, was free again 13.5 s before the slots were ready. So the "10.6 GiB" and "8.75 GiB" of the reports before the boot were too much.
- **Why.** On these nodes the loader's limit is 128 MiB: it takes whatever comes first below that size until larger blocks would be touched. It does not look for pieces below 2 MiB. By the free lists, those appear while the drafter's pieces are taken: from 1.1 to 5.1 GiB within a second. What puts them there is not known.

**What it would take.** Hold the pieces below 2 MiB themselves, right before the slots. That needs the cause of the last point first, and nothing shows a gain: the slots take 4.5% of their memory from such pieces, and what they cost there was never measured. Proposal: leave it.

| Check | Result |
|---|---|
| `tests/v1/worker/test_contiguous_cuda_pool.py`, r12 image, `dgx2`, 01:56 UTC | 27 passed in 10 s; other containers ran beside it (`runs/unit-slots-before-scraps/`). They check the order of the calls, not which pieces are held |
| Two Sparks | not run, and no longer needed |

## Mistakes and side effects

- 01:48:05 to 01:49:45 UTC: a `du` over `~/spark-lab` on `dgx1` ran beside a timed boot. That boot does not count.
- 01:51:36 UTC: the third page-flag reading on `dgx3` fell into the start of another boot (0.3 s on one CPU). The reader was stopped on all nodes at 01:52:36.
- 07:43:28 to 07:43:34 UTC: another script ran a `git fetch` on `dgx4` beside `slots-first-1`, and renamed the hold for half a minute. No container started.
- `boot.txt` has a traceback of `same.py` after the boot: the many-lengths client writes another format. The comparison of the answers uses `freed.json` and ran.
- The first version of the change conflicted with three other memory branches over one constant. It was moved.

## Files

- `free_blocks_logger.py`: free blocks, memory figures and the kernel's counters. It ran on all four nodes from 01:41 UTC and was stopped at 08:16 to 08:18 UTC; the logs of dgx1, dgx2 and dgx4 are still in `~/contiguous-memory` there.
- `log_one_start.sh`, `what_moved.py`: the logger beside one start of somebody else's engine, and its log as a table.
- `slow_steps.py`: whether steps take longer while the kernel compacts, from the logger's file and a client's token times.
- `free_map.py`, `best_possible.py`: a copy of `/proc/kpageflags` by memory half and block size, and what could be reached at best.
- `who_holds_blocks.py`: what lies in every 512 MiB block; stopped.
- `block_size.py`, `block_size.sh`: the kernel test that was dropped before it ran.
- `unit.sh`, `boot.sh`, `slots_got.py`: the tests and the boot of the change.

## Where the small pieces come from: the kernel's own timer (measured, 08:04 to 08:07 UTC)

`log_one_start.sh` logged one start of somebody else's engine on dgx4 (`names-1`, 5,869 slots, a node in use for a day): the free lists four
times a second beside the counters of `/proc/vmstat` and the processor time of the kernel's threads (`runs/names-1/`, read with `what_moved.py`).

| `kcompactd` runs | processor time | moved | pause since the last run ended |
|---|---|---|---|
| 08:04:54.6 to 54.9 | 120 ms | 433 MiB | (just after the start's own tidying) |
| **08:05:26.9 to 31.4** | **4,500 ms, a whole core** | **4,803 MiB** | **32.1 s** |
| 08:06:03.7 to 04.2 | 180 ms | 2,193 MiB | 32.3 s |

During the second run, free pieces below 2 MiB grew from 0.9 to 4.86 GiB, and free blocks of 32 MiB and more shrank by 3 GiB. Nothing else
happened in those seconds: about 10 MiB taken per reading, no page cache dropped, no process ended.

**Cause.** Linux compacts memory by itself (`vm.compaction_proactiveness`, 20 by default). Every 500 ms `kcompactd` asks how much of the free
memory is not in blocks of the largest huge page, here 512 MiB; above 90% it moves programs' memory and page cache together to make such
blocks. If that brings nothing, it waits 64 times as long: **32 seconds**. On a node in use no block of 512 MiB can be made (0 of 250 have
only movable pages, see above), so it tries again every 32 seconds for ever, and leaves the places it moved memory out of and into as small
pieces. No allocation asks for it: the counter for that (`compact_daemon_wake`) did not change during any of these runs, and no allocation
stalled. So it is neither the loader nor the driver, and asking for memory in another order does not prevent the run itself.

**Why it hits the slots.** The start's own tidying sets the timer: taking all free memory as huge pages wakes `kcompactd` (counted once, at
08:04:54.2), a wake sets its pause back to half a second, the run follows at 08:04:54.6, and the next one comes 32 seconds after that. The slots
are allocated 45 to 47 seconds after the tidying (08:05:40), so one run always falls in between. At that moment the programs' memory and page
cache are 6 GiB; right after the tidying they were 0.9, which is why the first run is short and the second long.
In `slots-first-1` the runs lie on the same beat (07:41:07, 07:41:39, 07:42:11, 07:42:44, 07:43:48, 07:44:20): the first of these is the second in
which the drafter loads, and that is why the drafter looked guilty. That boot has no counters, so there the runs are read from the free lists
alone; its first run took one second instead of 4.5, and I have not explained that difference.

**While the engine serves** the runs go on, every 32 seconds, and they are short:

| node | how measured | one run |
|---|---|---|
| dgx3, restarted, two engines, 11 minutes in all | counters | 0 to 70 ms of processor time, 1 to 167 MiB moved; 0.5 s in all |
| dgx4, in use, `slots-first-1`, 07:42 to 07:46 | free lists only | shorter than one reading (0.25 s), 0 to 0.4 GiB of blocks changed |

So at most 0.25 of 32 seconds on a used node, 0.8%, and it is one core and some memory traffic, not a stop of the GPU. Whether single steps get
slower is not measured: that boot has no times per step, and neither has `base-1` of the series on dgx4. `base-2` of that series will have both;
its owner has the logger (which now notes the core, too) and `slow_steps.py`, which compares the steps during a run with those 8, 16 and 24
seconds later. It was tried on made-up data only: it finds a slowdown of 10% during the runs, and none where there is none.

**What would prevent it.** Neither is built, because on one Spark there is next to nothing to win (next section).

| | slots before the weights, in code | the tidying pauses the timer |
|---|---|---|
| what changes | the loader's order on one and two Sparks: the slot table is allocated as soon as the engine has the GPU, 18 to 21 s after the tidying | two writes to `/proc/sys/vm/compaction_proactiveness` in `cluster start`: 0 before the launch, the old value once the engine answers |
| effect on the slots (read from the log) | 1.5 GiB of small pieces are left at that moment instead of 3.7, and no run comes before | the 4 GiB of new pieces do not arise; what is left at 08:05:27 is 0.7 GiB |
| margin | 11 to 14 s to the next run; a slow start (cold drive, first compile) can use it up | none needed |
| memory while loading (calculated) | lowest available 99.3 GiB before the slots, so 14 GiB with them in place; the guard stops at 3 to 5 | unchanged |
| what can go wrong | a change in the most delicate part of the start | an aborted start leaves the host with the timer off until the next start; harmless for the engine, but it is host state |

The pause is less code and does more. It is also a Linux setting, and the owner prefers code.

## Before and after a restart of the node (measured on dgx3, 07:57 to 08:17 UTC)

The owner asked for this test. The boots and their speeds are the work of `../2026-12-29-gap-to-the-candidate/` (branch of that name, `round6`);
the free memory is read here from its copies of the page flags and from `free_blocks_logger.py` (`runs/after-restart/`).

| free memory in GiB, no engine running | all | 512 MiB | 128 to 256 | 32 to 64 | 2 to 16 | below 2 MiB |
|---|---:|---:|---:|---:|---:|---:|
| before the restart, up for a day and a half | 118.1 | 0 | 22.0 | 50.0 | 40.9 | 5.2 |
| just after it | 118.1 | 116.5 (233 blocks) | 1.0 | 0.4 | 0.2 | 0.02 |
| after one start and stop | 119.2 | 93.5 (187) | 9.6 | 9.4 | 5.9 | 0.8 |
| after two | 119.3 | 82.0 (164) | 15.6 | 12.6 | 7.8 | 1.3 |

By half, whole blocks: lower 107, 88, 85; upper 126, 99, 79. The tidying before the second start won 2 blocks back (187 to 189).

What the slots got, in GiB:

| | below 2 MiB | 2 to 16 | 32 to 64 | 128 to 256 | 512 MiB |
|---|---:|---:|---:|---:|---:|
| dgx4, in use (`names-1`) | 3.1 | 34.2 | 38.1 | 9.6 | 0 |
| dgx3, first start after the restart | 0.1 | 0.9 | 1.8 | 0.3 | **84.5** |
| dgx3, second start | 0 | 0 | 1.5 | 3.3 | **81.0** |

The second start's row is the difference of two readings while other memory was being freed, so its small numbers are uncertain by about 0.3. By memory half this cannot be told for the slots alone. Of all the engine's GPU memory, 80% in the lower and 76% in the
upper half lay in whole blocks in the first start, 71 and 60% in the second.

**Speed**, against the start of the same build at 06:25 UTC that morning: +0.18% in the first start and +0.39% in the second, mean of seven groups
of prompts, six of the seven faster in each. The rule written before the test asked for +0.8% in both starts, so by it the restart does not make
one Spark faster. A few tenths of a percent may be real; with one start to compare with, that is not proven.

**So a restart is a snapshot, not a remedy.** On one Spark it brings no speed that can be shown, and 46 and then 23 of the
233 blocks were gone after two starts. In the records of 7 and 27 December a node had 38 to 79 GiB of them after a day and 1 to 67 blocks later.

**What is possible without a restart** (`best_possible.py`: a block counts if all of its pages are free or can be moved; an upper limit):

| blocks of | free on the used dgx3 | at best |
|---|---:|---:|
| 2 MiB | 112.9 GiB | 113.4 |
| 32 MiB | 72.0 | 72.1 |
| 128 MiB | 22.0 | 22.1 |
| 256 MiB | 2.8 | 2.8 |
| 512 MiB | 0 | 0 |

The tidying already reaches the limit at every size. Of the 260 blocks of 512 MiB, 246 hold slab pages, 240 other pages of the kernel or a
driver, 29 page tables. Page cache and programs' memory, locked or not, stand in the way of next to nothing.

## Plan: does the size of the blocks alone change speed? (written 29 December, 08:05 UTC; never run)

**Dropped at 08:16 UTC**, because the start after the restart answered the question on the full slot table. `block_size.py` and `block_size.sh` have
never run on a GPU. The plan stays here as it was written.

**Question.** Reads within one memory half are 7 to 9% faster than mixed reads; that is known. Not known is whether the size of the
physical blocks matters by itself, for the expert kernels, for plain reads and for copies.

**Test.** `block_size.py`, no engine, one process on one free GPU. It takes nearly all free memory in single 64 KiB pages, reads their
physical addresses and gives back the same amount from the same stretch of **one** memory half in three ways: whole blocks of 512 MiB,
every second 2 MiB, every second page of 64 KiB. The slot table (up to 24 GiB) is allocated the way the engine does it and filled with the
same random bytes. Timed on random slots: 40 layers of the decode expert kernel at 1, 4 and 8 rows, the prompt kernel at 2,048 rows, plain
reads, copies from host memory. Five turns, the order of the three changes every turn. Same data, so the sums of the output bits must agree.

**Where.** It needs about 50 whole blocks of 512 MiB in one half. A node that has run engines has none; dgx3 has them since its restart at
08:00 UTC. So it runs there, after the two timed starts, if enough blocks are left.

**Time.** 12 minutes at most (the script stops itself): start and holding the memory 1.5, fifteen turns of about 20 seconds 5, one repeat if
something in the script has to be corrected.

**Rule.**

1. A difference counts if it has the same sign in all five turns and is larger than the spread of the same arm between turns.
   The test must be able to see 0.5%; if the spread is larger than that, the answer is "not measured", not "no difference".
2. A turn counts only if at least 85% of its table lies in the pages that were given back (`share`) and the output bits agree.
3. 512 MiB against 2 MiB says what whole blocks could still win: 95.5% of the engine's slots lie in blocks of 2 MiB and more already.
   No difference: contiguity above 2 MiB is closed with that number, and a restart of a node does not help through its blocks.
4. 64 KiB against 2 MiB, times the 4.5% of the slots that lie in smaller pieces, is what the pieces cost today. No difference: the source of
   the small pieces does not matter for speed either.
5. A difference that counts is turned into milliseconds of a step with the measured share of the expert kernels, and stays open work
   whatever its size.

**What it cannot say.** The table is at most 24 GiB and the engine's is 87. If the GPU's address translation covers 24 GiB of 2 MiB blocks
but not 87, the loss with 2 MiB blocks is larger in the engine than here. The run on dgx3 before and after its restart covers that case.

## Step times during `kcompactd` runs on dgx4 (`runs/blocks/base-2-slow-steps.txt`)

Recorded at the end of `base-2` on dgx4 across `1,467` decode steps and `6` `kcompactd` runs (`360 ms` total CPU time on core 9): the normalized step-time median during a `kcompactd` run was `1.074` (mean `1.140`) versus `1.149`, `1.163`, and `1.168` at `8 s`, `16 s`, and `24 s` later (`-57 ms` across `173 s`, `-0.03%`). Background compaction causes no measurable decode slowdown on one Spark.
