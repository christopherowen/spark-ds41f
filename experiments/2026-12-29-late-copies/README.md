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

## Two guesses

1. **The CPU is held.** Each poll that finds new copies tells the main stream to wait for them (`cudaStreamWaitEvent`). All of attention's kernels are queued there. If that queue is full, the call returns only
   when the GPU has made room, and until then no read is collected and no copy issued. The wait is needed only once, before the kernels that read the experts.
2. **The GPU's fence waits.** A copy is done when a fence after it completes, and a fence waits for all writes in flight in its memory domain, attention's too. A copy stream in a domain of its own would not.

## Measurement

`pieces.patch` notes for every piece when its read is sent, when it has arrived, when its copy is issued, when the GPU has finished it, and when the CPU sees that, and how long each CUDA call held the CPU.
`boot.sh` starts one engine and sends five prompts of 110K tokens, each with another variant: 0 as today, 1 polls do not make the main stream wait, 2 the copies in a memory domain of their own, 3 both, 0 again.

```bash
experiments/2026-12-29-late-copies/boot.sh pieces-1     # on a dgx node whose hold names this work
```
