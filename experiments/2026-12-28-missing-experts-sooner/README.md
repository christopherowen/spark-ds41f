# One Spark: start on a missing expert as soon as it arrives

- **Date:** 2026-12-28
- **Status:** closed. Nothing done after an expert's arrival makes a layer shorter: the drive sets the pace. Starting the drive earlier does, and
  `exp/2026-12-28-start-kernels-before-reads` has that change. Left from here: staging in huge pages, `exp/2026-12-28-staging-in-huge-pages`, still to be
  tested and timed in the engine.
- **Base commit:** `5f9dd17ffcd` (`exp/2026-12-28-start-kernels-before-reads`: candidate-91 r10, `3110838d417`, with the experts in memory launched before most reads)
- **One variable:** `packages/spark_ds41` with and without the change.

## Question

On one Spark (`tp1`), 20 to 25 of the 40 layers of a decode step miss one or more experts. In a trace of r10 with one request, the first two matrices of a
missing expert (W1 and W3, read together) are there 1.01 ms after the router's result, and the first kernel that uses them starts 0.44 ms later. Where do
the 0.44 ms go, and how much of a step do they cost?

`tp1` keeps its expert slots in GPU memory (`expert_offload.slot_memory` is `"device"` in `experiments/2026-12-27-candidate-91/tp1.json`, which `tp1-4k.json`
extends). The drive cannot write there: each piece of a read, up to 1 MiB, lands in pinned staging and is copied to its slot.

## Rule, written before any run

Two boots with the change and two without, alternating, on one node with the same slots, and one pair of r10 boots as a reference. Keep the change if

- both boots with it beat both without it in decode with one request (prose and code together),
- nothing else (four requests, time to first token, a prompt of 30,000 tokens) is slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in all boots.

There is no smallest gain: a change that gains in both boots and costs nothing elsewhere stays, however little it gives. Each change is a commit of its own
that can be merged without the others. A mixed result is a question, not an answer: at how many missing experts or rows does the change win, what makes it
lose, and can the code act only where it wins?

Each step on the way is measured alone with `layer_bench.py`, which runs one expert layer with real reads.

## Commands

```bash
# Copies and waits on the GPU, on an idle node, in the image
docker run --rm --gpus all --ulimit memlock=-1 --security-opt seccomp=unconfined -v $PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro \
  -v $PWD/experiments/2026-12-28-missing-experts-sooner:/b:ro --entrypoint python3 spark-ds41f:exp-candidate-91-r6 /b/gpu_waits.py

# One layer with real reads: OUTDIR, rounds, turns, versions
EXPERTS=... experiments/2026-12-28-missing-experts-sooner/bench.sh OUTDIR 12 3 base=5f9dd17ffcd change=here

# The gap in a trace of the engine
python3 experiments/2026-12-28-missing-experts-sooner/arrival.py TRACE.sqlite...
```

```bash
# What the CPU does in each expert layer of the running engine, and the time from one router's result to the next
experiments/2026-12-28-missing-experts-sooner/host_times.sh OUTDIR base=5f9dd17ffcd change=here

# Reads into staging pieces and into whole-expert frames, without kernels
SCRIPT=reads.py EXPERTS=... experiments/2026-12-28-missing-experts-sooner/bench.sh OUTDIR 150 1 frames=1f89ebc8f

# The same with staging or frames in huge pages: a copy of the package, changed by huge.py, instead of a commit
python3 experiments/2026-12-28-missing-experts-sooner/huge.py COPY/expert_slots/cache.py ring|frames|both
SCRIPT=reads.py EXPERTS=... experiments/2026-12-28-missing-experts-sooner/bench.sh OUTDIR 150 1 now=here huge=/COPY
```

All runs were on one node on 2026-12-28 and all of them are in `runs/`: `bench.txt`, `reads.txt`, `host-times-*.txt`, `trace-*.txt`, `copies-1.txt`,
`gpu-waits-1.txt`, `unit-tests.txt`.

## Where the 0.44 ms go

Trace of the starting commit (`runs/trace-base.txt`), one request, 4,800 slots, medians for prose / code, one missing expert:

| From the last piece of W1 and W3 to the first kernel | us |
|---|---:|
| waiting behind the copies ahead of it | 240 / 257 |
| its own copy | 10 / 10 |
| copy done to first kernel begins | 67 / 117 |
| all, from its hand-over | 456 / 505 |

The copies queue up because the copy engine moves only about 8 GB/s beside the kernels of the experts in memory, less than the drive delivers
(`runs/copies-1.txt`). But the GPU loses little in that time: it still works on those experts, and has nothing to do for 7 us (median; mean 86)
before the first kernel. With two or more missing experts the GPU waits for the drive anyway, and the gap is 75 to 85 us.

**What costs time is the drive, and it starts late.** In the engine (`runs/host-times-base-1.txt`, `runs/host-times-base-2.txt`) the first read is
handed to the drive 145 us after the router's result, median of 1,162 layers with one expert to read. From then on it reads without a pause, 17 MiB in
1.5 ms, and the layer ends with the last piece. Before the first read the CPU copies the state that a rejected draft restores (17 us, mean 28), counts the
routes for later choices (12 us), chooses a slot among 5,472 (64 us) and prepares the call.

## What was tried after the arrival, and left out

Medians of one layer alone, us, over all runs of each version (`runs/bench.txt`):

| Change | Commits | 1 missing | 2 | 3 | 5 | 8 |
|---|---|---:|---:|---:|---:|---:|
| starting commit, 16 runs | `5f9dd17ffcd` | 1612-1637 | 3103-3132 | 4551-4598 | 7392-7455 | 11689-11782 |
| 1. first kernel's lists built before the wait | `f6c394e3f9c` | 1625-1633 | 3094-3096 | 4574-4586 | 7441-7442 | 11735-11739 |
| 2. poll for reads instead of sleeping | `e8818bccabf` | 1620-1629 | 3123-3127 | 4567-4581 | 7409-7433 | 11732-11740 |
| 3. kernels launched behind a wait on the GPU, for W1/W3 and for W2 | `203a4b16acb` to `00da50490da` | 1622-1631 | 3111-3132 | 4560-4568 | 7412-7438 | 11718-11748 |
| 4. kernels read whole experts in staging ("frames"), copies to the slots later | `b8a02c9adf6`, `1f89ebc8fa6` | 1613-1629 | 3120-3127 | 4547-4559 | 7416-7426 | 11709-11736 |
| the same, frames in huge pages | `huge.py` | 1605-1630 | 3108-3131 | 4568-4583 | 7455-7498 | 11756-11821 |

In the engine, one trace each, ms a step for prose / code: starting commit 105.1 / 132.9, waits on the GPU 106.6 / 134.4, frames 106.8 / 130.3. The traces hold
23 to 24 and 18 to 20 steps, and differ by more than these changes do. All outputs were the same everywhere.

**Why none of them helps.** Each one removes time between a piece's arrival and the kernel that uses it. With one missing expert the GPU has other work in
that time. With more, the kernels are done long before the drive delivers the next expert. In both cases the layer ends when the last piece of W2 has come,
and that moment depends only on when the first read started and how much is read. For the same reason a faster copy gives little: copied by a kernel instead of
the copy engine, a layer with two or more missing experts is about 45 us shorter, one with a single missing expert is not.

Frames in more detail:

- They were first slower by 50 us a layer. Reading an expert's metadata before its tiles caused all of it (`runs/reads.txt`); read last, frames are as fast as pieces.
- They act in 57% of the layers with a miss for prose and 43% for code. Elsewhere a guessed expert is still on its way to its slot, and a kernel takes all its
  experts from one set of arrays.
- With the time from one router's result to the next, which is less noisy than a trace (one boot each, `runs/host-times-*.txt`), a layer is 8 us shorter on average,
  0.3 ms in 40 layers. Where frames act most, with two experts to read and no guess under way, it is 36 us. Decode went from 17.41 to 17.45 tok/s for prose and from
  21.10 to 21.05 for code: no gain that one boot can show. They take 146 MiB of memory. Not kept, and not refuted for layers with two or three missing experts.
- Huge pages, which the GPU's L2 keeps, do not make the frames faster than pinned memory: a missing expert is read once, by few rows.

## What was tried before the first read

| | first read after the router's result, 1 to read | one layer alone, 1 / 2 / 3 / 5 / 8 missing |
|---|---:|---|
| starting commit | 145 us | 1612-1637 / 3103-3132 / 4551-4598 / 7392-7455 / 11689-11782 |
| routes counted after the launch, `840e2156a2e` | not measured alone | 1614-1615 / 3112-3115 / 4548-4577 / 7431-7432 / 11732-11740 (the bench has no history to count) |
| and 2 MiB of the first expert asked for before its slot is chosen, `88bf2f79ab7` | 21 us | 1562-1575 / 3056-3069 / 4490-4533 / 7347-7396 / 11649-11674 |

In the engine, one boot each with `host_times.py`, which notes every call and so is not a timing of record: from one router's result to the next, a layer without a
miss is 42 us shorter, with one expert to read 68, with two 116, with three 74 (means of the middle 80%, no guess under way). Over all layers it is 46 us, 1.8 ms in 40
layers, 1.6%. Decode went from 17.41 to 17.67 tok/s for prose, faster in all 8 requests, and from 21.10 to 21.18 for code, where not every request was faster.
Time to first token was the same (1.830 and 1.832 s, 1.550 and 1.544 s), and so were all 20 answers.

`exp/2026-12-28-start-kernels-before-reads` had built both changes earlier: `c0cc62e8990` starts the first read before the slots are chosen and counts the routes later,
`00551075fe3` copies the state before the step while the GPU still computes the routes. It measures them in full boots. Its versions are used, the ones here are taken out. The
two first reads do the same: that one asks for all of W1 and W3 of one expert, this one for 2 MiB and the rest after the choice; both have 10 to 11 MiB on their way
before the first kernels, and neither was timed against the other.

## Staging in huge pages

A read of 1 MiB into pinned memory is hundreds of pieces of memory for the kernel, into a huge page one or two. With the 192 MiB of staging in huge pages, handing 8 MiB
of reads to the drive takes the CPU 49 us instead of 92 (`runs/reads.txt`). The reads end at the same time. In one layer alone, on top of the earlier first read, nothing changes:
1560-1569 / 3060-3066 / 4495-4506 / 7355-7367 / 11649-11678 us. In the engine the call takes longer, 160 us, and the kernels of the experts in memory start after it, so
they should start earlier; that is not measured.

`bf2cd6c9bce` on `exp/2026-12-28-staging-in-huge-pages` has it as one commit on the newest state of `exp/2026-12-28-start-kernels-before-reads`. **In this form neither its unit test nor the engine
has run**: the numbers are from the first version in `huge.py`. It acts where the slots are in GPU memory (`tp1`, `tp2`).

```bash
experiments/2026-12-28-missing-experts-sooner/unit.sh OUT.txt tests/kernels/moe/test_deepseek_v41_expert_slots.py tests/test_native_reader_failures.py tests/kernels/moe/test_expert_pool_fast_decode.py
```

## Unit tests

`runs/unit-tests.txt`. The first run failed nine tests, eight of them because a new test used a roll of 16-bit values, which the GPU does not have, and one in the test of late copies; all pass
from the second run on. The full default set passed on `693247be5c8` (464 passed, 1 skipped), which has the two changes that are now
taken from the other branch. The merged state of this branch has not been tested.

## Conclusion

- Do not look for time between the arrival of a missing expert and its first kernel. Four changes there made no difference that could be shown, because the drive sets the pace.
- What counts is when the first read starts, and how many experts are read. The CPU's 145 us before the first read were the loss.
- The rule above was not applied: the timed boots, two of each version, were not made here, because the change that gains is measured in the other branch.
- Open: the two boots of staging in huge pages; choosing a victim among 5,472 slots still takes 50 us, now after the first read but before the kernels of the experts in memory.
