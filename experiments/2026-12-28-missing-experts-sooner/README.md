# One Spark: start on a missing expert as soon as it arrives

- **Date:** 2026-12-28
- **Status:** open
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
```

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

**What costs time is the drive, and it starts late.** In the engine (`runs/host-times-base.txt`, `runs/host-base.txt`) the first read is
handed to the drive 145 us after the router's result, median of 1,162 layers with one expert to read. From then on it reads without a pause, 17 MiB in
1.5 ms, and the layer ends with the last piece. Before the first read the CPU copies the state that a rejected draft restores (17 us, mean 28), counts the
routes for later choices (12 us), chooses a slot among 5,472 (64 us) and prepares the call.

## What was tried after the arrival, and left out

| Change | Commits | One layer alone (1 / 2 / 3 / 5 / 8 missing, us) | Engine |
|---|---|---|---|
| starting commit | `5f9dd17ffcd` | 1625 / 3115 / 4570 / 7430 / 11740 | |
| first kernel's lists built before the wait | `f6c394e3f9c` | no difference | |
| poll for reads instead of sleeping | `e8818bccabf` | no difference | |
| kernels launched behind a wait on the GPU, W1/W3 and W2 | `203a4b16acb` to `00da50490da` | no difference | trace: 106.6 against 105.1 ms a step (prose), 134.4 against 132.9 (code) |
| kernels read staging frames, copies later | `b8a02c9adf6`, `1f89ebc8fa6` | 1613 / 3127 / 4555 / 7426 / 11715 | trace: 106.8 (prose), 130.3 (code) |

All outputs were the same, in the bench and in the traces. The steps of the traces differ by more than these changes do: 23 to 24 (prose) and 18 to 20 (code) steps each.

- Frames were first slower by 50 us a layer. Reading an expert's metadata before its tiles caused all of it (`runs/reads-*.txt`); read last, frames are as fast as pieces.
- Frames act in 57% of the layers with a miss for prose and 43% for code: elsewhere a guessed expert is still on its way to its slot, and a kernel takes all its
  experts from one set of arrays. Where they act, the kernels read pinned memory, which the GPU does not cache, and the end of the layer does not move.
