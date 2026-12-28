# One Spark: experts that wait for their copy while a prompt runs

- **Date:** 2026-12-28
- **Status:** open. The first idea is refuted, the copy rates are measured, and slots that the drive writes are built. No engine has run them.
- **Base commit:** `3110838d417` (candidate-91 r10), and `exp/2026-12-28-tall-prompt-kernels` since `7b3e05540a3`
- **One variable:** how an expert read from the drive gets to its slot while a prompt runs.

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

**Result of step 1: refuted.** `runs/copy-queue-1.txt` and `-2.txt`, sp5, 2026-12-28 (the probe as of `5ed93e390c1`, with a name that did not
compile put right by hand; `copy-queue-failed-to-compile.txt` is the run before that). Whatever is queued on the compute stream, the first piece
is there after 0.2 ms and all 96 after 10.3 ms, long before the compute stream's middle at 107 ms. The hint to the driver changes nothing. The
part with "4 kernels" says nothing: those kernels were as short as the others.

**What it shows instead:** 96 MiB in 10.3 ms are 10 GB/s, a fifth of what the copy engine does on an idle GPU (50 GB/s,
`2026-12-26-resident-experts-gpu-memory/runs/memory-types.txt`). As a kernel the same copies take 5.2 ms. A layer that misses experts needs
4 to 5 GB within 0.4 s, so the copies may be what the GPU waits for there, and not the drive.

## Second idea

Copies get only what the kernels leave of the memory. `copy_rate.cu` measures how much that is beside different kernels, short and long, for the
copy engine and for a kernel, and what the copies cost the kernels.

The first run of `copy_rate.cu` did not compile (`copy-queue-3.txt`: its kernel asked for 64 KiB of shared memory, 48 is the limit). The rest of
that run, with long kernels that are long and with copies of a third stream that wait for the compute stream, shows no late copy either.

**Result** (`runs/copy-rate-2.txt`, sp6): what matters is whether the kernels beside the copies read memory.

| Kernels beside the copies | Copy engine | Copies by a kernel |
|---|---:|---:|
| none | 47.9 GB/s | 100.4 GB/s |
| that only compute | 48 to 49 GB/s | 73 to 76 GB/s |
| that read memory, or read and write it | 10 to 12 GB/s | 24 to 27 GB/s |

- Beside kernels that read memory the copy engine is no faster than the drive (12.5 GB/s). A second stream does not change that.
- A copy kernel is more than twice as fast there, but slows the kernels beside it more: from 211 to 281 ms against 233 ms with the copy engine, for bulk reads.
- 10 GB/s would still move about 100 experts during attention. So this does not explain why only 14 are read ahead; that stays open.

The copy kernel (`3a775cc76bd`) was taken out of this branch because it was not measured here, not because it lost. `exp/2026-12-28-send-guesses-copy-kernel`
(`fc0faffed7c`) carries it and measures it in decode, where a first short screen gained 0.5% (20.111 against 20.019 tok/s, one run each). For prompts it stays open: the reads of a layer whose
routes are known still go through copies.

## Third idea: no copy

Sized with the marks of steady 32K chunks (`gpu-marks-2`, the two of the 110K prompt): the GPU waits 1.47 and 1.77 s a chunk, all of it in the
13 layers that miss experts. Those layers read 4.4 GB each and take 0.35 s for it, 12.5 GB/s, the drive's limit. So a missing expert that is usable the moment its
read ends does not help by itself: while a layer's experts run, the GPU waits for the drive and not for copies. The time is in attention, 0.18 s a layer,
where the drive could read 100 experts and reads 14. Reads that need no staging do not depend on copies that finish late, whatever their cause:

- 100 experts read during attention instead of 14 are 1.6 GB, 130 ms less waiting a layer, and the wait is 113 to 136 ms. So nearly all of it can go: 1.3 to
  1.5 s of 9.7 to 9.9 s.
- The slots for them are free: experts of the layer just computed are the ones needed last, so its slots serve the next layer. About 250 slots that the drive can write, reused layer
  after layer, hold what a chunk reads, and the experts that stay are in the other slots.
- The first chunk of a prompt (13.8 s, 107 GB) and the last read more and read almost nothing ahead, so they have more to gain.
- The cost: the L2 does not keep pinned memory, and a tile of 96 rows reads an expert's weights once, so an expert with 500 rows is read six times. `prompt_weights.py`
  measures the kernels with each kind of memory, for much used and little used experts.
- One range of addresses has to hold both kinds of slots, since kernels find an expert by its slot's number. `slot_memory.cu` tries two ways.

**Both ways work** (`runs/slot-memory-1.txt`, `-2.txt`, sp6). In each the GPU's sum across the border is right, io_uring registers the memory, and of 20 direct reads by the
drive into bytes that the L2 held before, none left an old one:

| Slots that the drive can write | GPU reads, once | Pieces of 12 MiB, four times |
|---|---:|---:|
| CUDA's memory of the host's node, access granted to the CPU | 207 to 212 GB/s | 236 GB/s: the L2 does not keep it |
| huge pages of the process, right before GPU memory | 159 GB/s | 429 GB/s: the L2 keeps it |
| for comparison, GPU memory | 217 GB/s | 695 GB/s |

The prompt kernels, 32K rows, one Spark's sizes, 96 rows a tile, both kernels of a layer together (`runs/prompt-weights-96-1.txt`; 64 rows a tile in `-1.txt`):

| Experts | GPU memory | Huge pages | Host's node | Pinned |
|---|---:|---:|---:|---:|
| 96 most used (13.8 reads of each) | 79.7 ms | 80.0 | 123.6 | 124.1 |
| 96 at random (5.1) | 30.2 | 31.6 | 45.9 | 46.3 |
| 96 least used (1.5) | 11.4 | 15.7 | 14.0 | 14.7 |
| all 384 (5.8) | 132.4 | 137.5 | 203.8 | 204.7 |

- Huge pages cost 1.4 ms for 96 experts, and copying those 96 by a kernel takes 16. So they stay where the drive wrote them, whatever their rows.
- Experts with few rows pay more in huge pages, since they are read about once and the memory itself is slower that way (159 against 217 GB/s). That is why not all slots are made of them:
  decode reads every expert once. How much of a cold read in decode this is worth has not been measured.
- The same probe showed that one Spark did not have the 96-row kernels at all. That became a change of its own, `exp/2026-12-28-tall-prompt-kernels`.

## The change

`expert_offload.drive_slots` (256 in `drive.json`): so many of the first slots are huge pages. Only what is read ahead goes there, straight from the drive, and takes the place of what was
read ahead for the layers before. A layer's reads after its routes are known, and all of decode's, use the slots as before. The number read ahead still follows what the drive gets done, up to
160 a layer. Every chunk of 1,024 rows and more reads ahead, also in a prompt without a plan and in the last chunk. The last chunk has fewer rows for layers 21 to 39: how many of its guesses are right is
counted first (`MARKS=1`, `right=` in the log), before it reads as far ahead as the others.

## Steps

1. `run.sh OUTFILE`: `copy_queue.cu` queues 200 ms of kernels with one other operation in the middle, then issues expert copies on a second
   stream, and prints when they arrive. No engine.
2. `trace.sh base 3110838d417 OUTDIR`: a trace of prompts in the engine. `copies.py` names what each late expert copy was behind.
3. The change, then more read ahead, if the copies then finish during attention.

## Commands

On one Spark, at one pushed commit, with Sonar's checkout (`config/sonar.json`'s revision) for the prompts' text:

```bash
D=experiments/2026-12-28-copies-during-prompts
$D/run.sh ~/copies-runs/probes.txt                                       # the probes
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
