# One Spark: experts that wait for their copy while a prompt runs

- **Date:** 2026-12-28
- **Status:** open, nothing run yet
- **Base commit:** `3110838d417` (candidate-91 r10)
- **One variable:** how an expert read from the drive gets from the staging buffer to its slot while a prompt runs.

## Question

A 32K chunk of a long prompt keeps the GPU waiting for experts for about 1.5 s of 9.7 s, and a 60K chunk for 2.6 s of 16.9 s
(`2026-12-27-one-spark-limits/runs/gpu-marks-2` and `gpu-marks-64k-2`). The first chunk takes 13.9 s for about the same GPU work. What does
the GPU wait for?

Not for the drive's speed alone. A chunk reads 50 to 57 GB, 4 to 6 s for a drive of 10 to 13 GB/s, while the GPU has 8 s of work:

- The experts a chunk misses lie in about ten of the twenty layers. The other ten have all of theirs.
- In those ten layers about 230 experts are read while the layer's own experts run, in about 0.4 s. There the drive is at its limit.
- During attention, about 0.2 s a layer, only 14 experts are read ahead. The engine sets that number by what was read in time, and it stays at 14.

The staging buffer has 192 pieces of 1 MiB, room for about ten experts. A piece is free again when its copy to the slot has finished. During
attention the CPU looks after the reads every 50 us, so a buffer that emptied would let the drive read about 100 experts, not 14.
**So the copies issued during attention do not finish until attention is over.** `2026-12-26-expert-read-options` saw the same ("Open: copies
that finish late", up to 310 ms) and found no cause. A larger buffer let the drive read 55 experts ahead there, and the CPU's wait fell by
1.2 s a chunk, but the GPU's time by 0.1 s only: the copies were still late.

## Idea

The GPU's copy engine may take copies in the order they are issued, whichever stream they are on. Then one small copy that the engine's
main stream has queued behind attention's kernels holds up every expert copy issued after it. That would explain why a program with the same
kernels and buffer, but without such a copy, did not show the delay. vLLM patch 0048 describes the same for copies to the CPU.

If so, there are three ways out, each to be measured: expert copies that do not use the copy engine (a kernel; it was also faster in
`2026-12-26-resident-experts-gpu-memory/runs/memory-types.txt`, 84 against 50 GB/s for pieces of 1 MiB), a hint to the driver, or no queued
copies in attention.

## Steps

1. `run.sh OUTFILE`: `copy_queue.cu` queues 200 ms of kernels with one other operation in the middle, then issues expert copies on a second
   stream, and prints when they arrive. No engine.
2. `trace.sh base 3110838d417 OUTDIR`: a trace of prompts in the engine. `copies.py` names what each late expert copy was behind.
3. The change, then more read ahead, if the copies then finish during attention.

## Commands

On one Spark, at one pushed commit, with Sonar's checkout (`config/sonar.json`'s revision) for the prompts' text:

```bash
D=experiments/2026-12-28-copies-during-prompts
$D/run.sh ~/copies-runs/copy-queue.txt                                    # step 1
SONAR=... $D/trace.sh base 3110838d417 ~/copies-runs                      # step 2
$D/unit.sh ~/copies-runs/unit.txt                                         # unit tests of the checkout
SONAR=... $D/arm.sh base-1 3110838d417 prompts,small,c1,c4 ~/copies-runs  # one boot of that commit's spark_ds41
SONAR=... MARKS=1 $D/arm.sh marks-1 here prompts ~/copies-runs            # the GPU's waits in each chunk (slower: not for timing)
$D/compare.py ~/copies-runs base-1,base-2 change-1,change-2
```

## Rule, written before any run

Two boots with the change and two without, alternating, on one node, with the requests of `client.py`. Keep it if

- in both boots with it prompts of some length start sooner than in both without it,
- nothing else (shorter and longer prompts, decode with one and four requests, the lowest memory available) is worse by more than the spread of
  the two boots without it,
- every answer at temperature 0 is the same in all boots.

There is no smallest gain. The change is separate from the branch
`exp/2026-12-28-two-chunks-a-layer`, which runs two chunks through each layer, and can be merged without it.
