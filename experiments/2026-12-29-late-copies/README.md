# One Spark: why the copies of experts read ahead finish late

- **Date:** 2026-12-29
- **Status:** cause found on 2026-12-29 at 03:09 UTC: mHC resets the whole L2 cache at the end of an entry, and what other streams get after that call waits for all kernels queued before it ("Third record"). The cure is a change of
  its own, `exp/2026-12-29-l2-marks-in-stream`
- **Base commit:** `exp/2026-12-28-prompt-gaps-r13` (9898f30a6fa), candidate-91 r13 with that day's decode changes, the 96-row prompt kernels, even misses and prompt gaps
- **One variable:** what a poll during attention does besides collecting reads.

## Question

A steady 32K chunk takes 7.7 s (`2026-12-28-prompt-gaps/runs/marks-gaps`). In 3.4 s of it, the attention of its 20 layers, the drive delivers 4 GB and could deliver 43. Each layer reads 210 MB ahead,
one filling of the 192 MiB of staging. The staging does not empty until attention is over, although the CPU collects reads every 50 us and the copies to the slots run on a stream of their own.

`2026-12-26-expert-read-options` ("Open: copies that finish late") and `2026-12-28-copies-during-prompts` saw the same. Ruled out there: the order of the copy engine, the speed of copies beside
kernels (10 to 12 GB/s, enough for 100 experts), other streams, stream priority.

## Four possible causes, and what the record shows for each (written before the run)

A piece goes: read sent (S), arrived (A), copy issued (C), marked (M), copy done on the GPU (F, the GPU's clock), seen by the CPU (F, the CPU's clock). Then its staging is free for the next read.

| Cause | What the record shows | Which variant is faster |
|---|---|---|
| **The CPU does not issue it.** Each poll that finds copies tells the main stream to wait for them (`cudaStreamWaitEvent`). All of attention's kernels are queued there. If that queue is full, the call returns only when the GPU has made room | few polls during attention, single calls of W, M, C or D that take tens of ms, reads that arrive long before their copy is issued | 1: polls that leave out the stream's wait |
| **The GPU does not start or finish it.** Copies are issued in time but are done only when attention's kernels are. A fence after a copy waits for all writes in flight in its memory domain | many polls of 50 us, all calls short, issue to done tens of ms and ending together | 2: copies in a memory domain of their own. If not, the copies wait for something else and the time of the first kernel's end shows for what |
| **The CPU does not notice it.** The copy is done, but its event is not asked for, or no read is sent into the free staging | issue to done short, done to seen long; or staging free and no S | none: the fault is in the reader's polling |

| **A few small copies hold up all.** Each expert has, besides its 18 pieces, its codes and bases: two or three copies of 4 to 100 KB a role on the same stream. If the driver does not give those to the copy engine but to the one that starts kernels, each waits for a gap between attention's kernels, and all pieces issued later wait behind it | pieces issued before the first small copy are done at once, those after it late | 4: the small copies wait until attention is over |

The probe of `2026-12-28-copies-during-prompts` (`copy_queue.cu`) found no late copy, but the experts' copies in it were pieces of 1 MiB only, so it says nothing about the fourth.

I expected the first before I read the reader for the fourth; now one of the two. `2026-12-28-copies-during-prompts` found copies at 10 to 12 GB/s beside kernels, which speaks against the second, and the reader asks for finished copies in every poll, which speaks against the third.

If the cause is found and goes, the drive can deliver up to 40 GB in the attention of a steady chunk, and the chunk reads 53. Then the GPU's waits for experts, about 1 s of 7.7, can go, if what is read ahead is
right: the 14 a layer were right in 280 of 280, for 100 a layer that is unknown.

## First record: none of the four

`runs/pieces-1/pieces.txt`, dgx4, 01:35 UTC. In all five variants the pieces arrive, their copies are issued within the first milliseconds of attention, and **not one is done before attention's last kernel**:
issue to done is as long as attention, 110 to 310 ms, for the first piece as for the last, and all end together. Calls are short, except that a poll waits on the CPU once all 64 marks are taken. Without the small copies (4, 7),
in another memory domain (2, 7) and without the main stream's wait (1, 7) it is the same.

So the copy stream itself stands behind the compute stream. Nothing in the reader tells it to. Three causes were left that no probe has had:

- **It is not a stream of its own.** `torch.cuda.Stream()` hands out 32 streams a priority in turn. The engine makes one for each layer's sparse attention and one for each indexer, so it goes round more than once, and the copies'
  stream is also some layer's side stream, which waits for the compute stream. Variants 8 and 16: a stream that only the reader has. The log counts the engine's streams.
- **It shares a hardware queue** with such a stream (32 queues, `CUDA_DEVICE_MAX_CONNECTIONS`). Then 8 changes nothing and 16, whose priority has queues of its own, may.
- **Kernels chained by programmatic launch** keep other streams out. `chain_queue.cu` has such kernels, many short ones, and many streams that wait.

## Second record: not the stream either

`runs/pieces-2`, dgx4, 01:51 UTC, variants 0, 8, 16, 8, 0. A stream of the reader's own (8) and one with the highest priority (16) change nothing: every piece is still done when attention ends, 160 to 280 ms after its issue.
The same prompt of 104,059 tokens started after 36.55 s with 8 and 36.56 s with 1. The count of the engine's streams failed: the engine freezes its objects at the start, and the collector does not list those.

| Asked | Answer |
|---|---|
| Does the main stream's wait hold them up? | no (1) |
| The small copies? | no (4) |
| The memory domain? | no (2) |
| A stream shared with others, or its priority? | no (8, 16) |

## Third record: the reset of the L2 cache

dgx4, 03:00 to 03:10 UTC, no engine. Every probe queues about 150 ms of kernels and then gives another stream 96 copies of 1 MiB. "Last" is when the last one is done, after the last launch.

| Among or after the kernels | Last copy done | File |
|---|---:|---|
| nothing | 1.8 ms | `runs/l2-reset-1.txt` |
| kernels chained by programmatic launch, 1,600 short kernels, 32 streams that wait, slots in mapped memory | 1.8 to 3.1 ms | `runs/chain-queue-1.txt` |
| 1 to 200 copies or memsets on the compute stream | 1.8 to 2.1 ms | `runs/chain-queue-1.txt` |
| copies or memsets on 1 to 20 streams that wait for each other | 1.8 to 5.9 ms | `runs/side-copies-1.txt` |
| a cache window set on the compute stream and taken off | 1.8 ms | `runs/l2-reset-1.txt` |
| **`cudaCtxResetPersistingL2Cache` after kernel 1, 20, 40 of 40** | **5, 74, 146 ms** | `runs/l2-reset-1.txt` |
| `cudaDeviceSetLimit` for the L2 cache after kernel 1, 20, 40 | 1.8 ms, but the call holds the CPU for 4, 72, 145 ms | `runs/l2-reset-1.txt` |

The reset returns at once, and the copies wait for all kernels queued before it. mHC (`_mhc_pre`) makes this call at the end of each entry with 512 rows or more, when the layer's attention is queued. That fits everything seen
above: only attention does it, all pieces end together with its last kernel, and no property of the copies or of their stream matters. The unit test of the cure shows the same with the engine's own mHC entry.

`l2_demote.cu` asked how else a mark goes away: when the line is read under a window with the normal property. That is what the cure does.

Two things seen beside it and not followed: the same kernels took up to four times as long when 4 to 20 other streams copied among them (`runs/side-copies-1.txt`, "work"), and that table was made once only.

**Only attention does it** (`runs/when.txt`, made with `when.py` from the first prompts of both boots): copies issued while the experts' kernels run are done after 4 ms (nine of ten within 10 ms, all within 17), those issued
in attention after 161 ms. That is what led to mHC. The records themselves (about 160 MB) were not kept.

What it is worth: the read-ahead (`exp/2026-12-29-read-ahead-in-attention`) reads more than 11 experts in an attention only if copies are done during it.

## Staging in huge pages: closed for 64 KiB pages

`runs/huge-pages.txt`, dgx4 (`reads.py` of 2026-12-28, the change is bf2cd6c9bce). Transparent huge pages are off on these nodes, so the staging gets none (0 kB), and nothing changes: one missing expert is in its slot after
1,574 us without the change and 1,572 and 1,581 us with it, five after 7,419, 7,430 and 7,425. With 4 KiB pages it stays open.

## Counted before the run: is a guess needed, and where would the experts go

**Share of a layer's 384 experts that a chunk uses**, layers 0 to 19. Source text: recorded chunks, only the sum over the layers (`2026-12-26-expert-read-options/runs/traces/*.chunks.txt`). Mixed, prose and
code: recorded answers put together (`usage.py`, `runs/usage.txt`), which reach only 6,630 rows; mean and smallest layer. More rows never use fewer experts.

| Rows | Source text, mean | Mixed | Prose | Code |
|---:|---:|---:|---:|---:|
| 2,040 to 2,125 | 81.7% | 87.9%, 304 | 78.9%, 259 | 79.6%, 249 |
| 3,060 to 4,000 | not recorded | 93.5%, 337 | 85.1%, 283 | 83.6%, 268 |
| 6,630 | not recorded | 95.9%, 351 | | |
| 9,752 to 14,056 | 88.1 to 91.6% | | | |
| 16,392 | 90.1 to 93.6% | | | |
| 26,144 to 28,714 | 93.5 to 94.9% | | | |
| 32,776 | 94.7 to 95.5% | | | |

Not recorded: prose or mixed text at 32K rows, and the single layers of source text at any size.

**What counts is how many of the absent experts are needed.** The marks have that for each layer of source text (`2026-12-28-prompt-gaps/runs/marks-gaps`, layers 1 to 18, taking that no layer loses experts
between the start of the chunk and its turn):

| Chunk | Needed of the absent | Lowest and highest layer | Read a layer |
|---|---:|---:|---:|
| steady, 32,768 rows, four chunks | 93 to 94% | 83 and 98% | 147 to 149 |
| last, 4,000 rows | 81% | 61% and about all | 128 |

So in a steady chunk of source text no guess is needed: reading all absent experts is right about 93 times in 100, and the most used first should do better.

**Slots.** With a plan, layers 20 to 39 hold none in a steady chunk, and 304 more are lent to the scratch: neither has any to give. None are needed. The reads for layer L+1 start when the last wave of layer L has its
experts. Layer L then holds what it used, about 150 more than its share of 230, and the GPU has finished with all but its last wave. Those go, as today for the 14.

**How many.** An attention of 182 ms is worth 128 experts of the drive, the kernels of the experts in memory another 89. A layer needs about 149, so 60 read ahead would do for a steady chunk, and 128 keep the
drive busy through all of attention. What limits it is the staging: 192 MiB is 11 experts and has to empty about 12 times in an attention. If it cannot, 60 take 1 GiB of staging and 128 take 2.1. That memory is
worth 60 and 128 slots, 1.1 and 2.3% of all, and costs about 56 and 120 more reads in a steady chunk, 0.08 and 0.17 s of the drive.

**Order.** Whole experts, the most used first, and no wait for the rest when attention ends: what has not arrived is the layer's next wave.

**What it can bring at most, calculated:** 1 s of a steady chunk of 7.7. In the first chunk a layer reads 223 to 242 and the drive could bring 198 beside attention and the kernels in memory: up to about 3 s of 10 to
10.5. In a prompt of one chunk of 27,600 tokens its attention, 2.8 s of 15.3. In the last chunk of 4,000 rows attention is 23 ms a layer, 16 experts, so next to nothing: there only fewer reads help.

## Measurement

`pieces.patch` notes for every piece when its read is sent, when it has arrived, when its copy is issued, when the GPU has finished it, and when the CPU sees that, and how long each CUDA call held the CPU.
`boot.sh` starts one engine and sends six prompts of 110K tokens, each with another variant: 0 as today, 1 polls do not make the main stream wait, 4 the small copies wait until attention is over, 2 the copies in a memory domain of their own,
7 all three, 0 again.

```bash
experiments/2026-12-29-late-copies/boot.sh pieces-1     # on a dgx node whose hold names this work
```

## Cluster shapes

- **Acts on:** shapes whose experts go through slots and staging: one Spark, and two Sparks in the first chunk of a planned prompt and in prompts without a plan. Three and four Sparks hold all experts.
- **Measured on:** one Spark (dgx4, 64 KiB pages).
- **To test on two Sparks:** after the prompt plan, how much of the first chunk is waiting. A slot holds half an expert there, so 192 MiB of staging are 22.
