# Memory as contiguous as possible

**Status (29 December, 02:50 UTC): one change is ready for its boot, two are parked, and one question is answered.** Nothing here shows a speed gain yet.

- **Ready for a boot:** the expert slots are allocated while the loader still holds the small free pieces (`exp/2026-12-29-slots-before-scraps`, 504e5f5dfac on candidate-91 r16). Its test file passes. It has not started an engine: its boot is on `dgx4` after about 06:05 UTC.
- **Answered:** free blocks of 512 MiB cannot be brought back before a start on a node that has been in use. Small kernel objects lie in all of them, and at most a fifth of the slab memory can be dropped.
- **Parked:** keeping the handles of the lent slot memory, and a pool that takes the large blocks there are. No code, no measured gain.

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
2. Keep the pieces below 2 MiB out of the slots: the change below.
3. The pool of three and four Sparks needs 64 free blocks of 512 MiB and skips without a log line. On nodes like these it is off, and the arena behind the sponge does the work. Whether to remove the pool, so that all shapes start one way, can be decided when three or four Sparks are booted anyway: no extra boot for it.

## Change: slots before the small free pieces

The loader soaks up the small free pieces ("sponge") so that the weights lie in larger blocks. Until now it released them just before the expert slots were allocated, 10.6 GiB in `dgx1`'s start of 01:32 UTC (5.6 for the target, 5.0 for the drafter), so the slots could take them. Now they are released after the slots have their memory, and go to the lent slots, the KV cache and the graphs. If less than 8 GiB would stay available meanwhile, the largest pieces are released before, as far as needed. The start says it in one line: `Allocated the expert slots, … GiB, while the loader held … GiB of small free pieces`.

It acts on one and two Sparks, only during the start.

| Check | Result |
|---|---|
| `tests/v1/worker/test_contiguous_cuda_pool.py`, r12 image, `dgx2`, 01:56 UTC | 27 passed in 10 s; other containers ran beside it (`runs/unit-slots-before-scraps/`) |
| Merges with candidate-91 r16, the proven branch and the other memory branches | clean |
| One Spark: start, lowest memory during the start | not run |
| Two Sparks | not run |

**One Spark.** `boot.sh` on `exp/2026-12-29-slots-before-scraps-boot` is one boot of about 11 minutes (estimated) on `dgx4`. It is r16 with the freed memory plus this change, 5,781 slots of which 563 are lent. Its counterpart is `freed-1` of `../2026-12-29-memory-of-many-lengths/`: the same without this change. From `~/one-spark-gains/repo` on the node, at that branch:

```
experiments/2026-12-29-contiguous-memory/boot.sh HOLDER
```

`freed-1` ran at 02:18 UTC (copied from `dgx4:~/many-lengths/out`, `runs/freed-1/`). It started in 123 s, its answers are the recorded ones (11 of 11), and the loader had soaked up 8.75 GiB (4.0 and 4.75), all released before the slots.

| `freed-1` | MemAvailable |
|---|---:|
| right after the slots were allocated (02:19:16) | 15.9 GiB |
| lowest during the start (02:20:19, a minute after the slots) | 3.60 GiB, with 1.63 GiB more on the CPUs' lists |
| lowest while serving | 3.03 GiB |

So with the change about 7.1 GiB would be left during the slots if all pieces were held, and the 8 GiB rule releases about 0.9 GiB of them early (calculated). The start's lowest point comes later, when all pieces are released in both builds, so it should stay near 3.6 GiB (expected, not measured). That is only 0.6 GiB above the guard's line, with or without the change.

It passes if the start succeeds, the lowest `MemAvailable` during the start stays above the guard's 3 GiB, the answers are the recorded ones, and the new line shows that the pieces were held.

**Two Sparks.** No boot of its own: take `3e4970b73d0..504e5f5dfac` into the package of the next `tp2-direct` boot (`../2026-12-27-candidate-91/tp2-direct.json`). To look at on both nodes: the start succeeds, the lowest `MemAvailable` during it, the new line, and the usual answers and speeds. The slots there are plain `cudaMalloc`, so the partial release is the part to watch.

## Mistakes and side effects

- 01:48:05 to 01:49:45 UTC: a `du` over `~/spark-lab` on `dgx1` ran beside a timed boot. That boot does not count.
- 01:51:36 UTC: the third page-flag reading on `dgx3` fell into the start of another boot (0.3 s on one CPU). The reader was stopped on all nodes at 01:52:36.
- The first version of the change conflicted with three other memory branches over one constant. It was moved.

## Files

- `free_blocks_logger.py`: free blocks and memory figures, every 30 s, on all four nodes since 01:41 UTC; it ends by itself after 30 h.
- `who_holds_blocks.py`: what lies in every 512 MiB block; stopped.
- `unit.sh`, `boot.sh`, `slots_got.py`: the tests and the boot of the change.
