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
