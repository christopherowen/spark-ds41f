# One Spark: why the copies of experts read ahead finish late

- **Date:** 2026-12-29
- **Status:** measurement written, not run
- **Base commit:** `exp/2026-12-28-prompt-gaps-r13` (9898f30a6fa), candidate-91 r13 with that day's decode changes, the 96-row prompt kernels, even misses and prompt gaps
- **One variable:** what a poll during attention does besides collecting reads.

## Question

A steady 32K chunk takes 7.7 s (`2026-12-28-prompt-gaps/runs/marks-gaps`). In 3.4 s of it, the attention of its 20 layers, the drive delivers 4 GB and could deliver 43. Each layer reads 210 MB ahead,
one filling of the 192 MiB of staging. The staging does not empty until attention is over, although the CPU collects reads every 50 us and the copies to the slots run on a stream of their own.

`2026-12-26-expert-read-options` ("Open: copies that finish late") and `2026-12-28-copies-during-prompts` saw the same. Ruled out there: the order of the copy engine, the speed of copies beside
kernels (10 to 12 GB/s, enough for 100 experts), other streams, stream priority.

## Three possible causes, and what the record shows for each (written before the run)

A piece goes: read sent (S), arrived (A), copy issued (C), marked (M), copy done on the GPU (F, the GPU's clock), seen by the CPU (F, the CPU's clock). Then its staging is free for the next read.

| Cause | What the record shows | Which variant is faster |
|---|---|---|
| **The CPU does not issue it.** Each poll that finds copies tells the main stream to wait for them (`cudaStreamWaitEvent`). All of attention's kernels are queued there. If that queue is full, the call returns only when the GPU has made room | few polls during attention, single calls of W, M, C or D that take tens of ms, reads that arrive long before their copy is issued | 1: polls that leave out the stream's wait |
| **The GPU does not start or finish it.** Copies are issued in time but are done only when attention's kernels are. A fence after a copy waits for all writes in flight in its memory domain | many polls of 50 us, all calls short, issue to done tens of ms and ending together | 2: copies in a memory domain of their own. If not, the copies wait for something else and the time of the first kernel's end shows for what |
| **The CPU does not notice it.** The copy is done, but its event is not asked for, or no read is sent into the free staging | issue to done short, done to seen long; or staging free and no S | none: the fault is in the reader's polling |

I expect the first. `2026-12-28-copies-during-prompts` found copies at 10 to 12 GB/s beside kernels, which speaks against the second, and the reader asks for finished copies in every poll, which speaks against the third.

If the cause is found and goes, the drive can deliver up to 40 GB in the attention of a steady chunk, and the chunk reads 53. Then the GPU's waits for experts, about 1 s of 7.7, can go, if what is read ahead is
right: the 14 a layer were right in 280 of 280, for 100 a layer that is unknown.

## Measurement

`pieces.patch` notes for every piece when its read is sent, when it has arrived, when its copy is issued, when the GPU has finished it, and when the CPU sees that, and how long each CUDA call held the CPU.
`boot.sh` starts one engine and sends five prompts of 110K tokens, each with another variant: 0 as today, 1 polls do not make the main stream wait, 2 the copies in a memory domain of their own, 3 both, 0 again.

```bash
experiments/2026-12-29-late-copies/boot.sh pieces-1     # on a dgx node whose hold names this work
```
