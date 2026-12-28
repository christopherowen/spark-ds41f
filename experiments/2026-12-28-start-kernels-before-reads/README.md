# One Spark: do not hold up the GPU while reads are handed to the drive

- **Date:** 2026-12-28
- **Status:** open
- **Base commit:** `3110838d417` (candidate-91 r10)
- **One variable:** `spark_ds41` with and without the change (`change.json`, `base.json`).

## Why

`2026-12-28-one-spark-step-time` (branch `exp/2026-12-28-one-spark-step-time`) traced decode steps on one Spark. In a step of
114 ms the GPU has nothing to do for 13.2 ms between the router and the first expert kernel in layers with a missing expert, and
for 4.2 ms in the others. `submit_pool_reads` takes 0.23 ms per expert, and the experts that are in memory start only after it.

The same kind of call sits in two more places of a layer:

- **Guesses for the next layer** (`enqueue_pool_bg_reads`) are handed out before the kernels in a layer without a miss.
- **In a layer with a miss they wait** until the W13 halves are there. `wait_role` then submits them before it returns, so the
  missing experts, which have just arrived, start later by that time.

## Rule, written before any run

Two boots with the change and two without, in the order without, with, with, without, on one node. Keep it if

- both boots with it beat both without it in decode with one request (prose and code together),
- the first token of a long prompt and decode with four requests are not slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in all four boots.

## Where the 0.2 ms goes

`submit_cost/bench.py` reads real experts on an idle node and times the call. Of 199 us for one expert, 188 are
`io_uring_submit` itself: the kernel splits each piece of 1 MiB into requests of 128 KiB and starts them on the calling
thread. Building the entries takes about 10 us. The guesses for the next layer cost the same, 0.2 ms, wherever they are
submitted.

## Designs compared

Microseconds, medians of 25 (`runs/submit/`). The thread is busy for 150 us after the call, as when it launches kernels.
"Call" is the time before a kernel can start, "W13" when the wait for those halves returns, "W2" the same for the rest.

| | 1 expert: call | W13 | W2 | 3 experts: call | W13 | W2 | 1 expert and 2 guesses: W13 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| today | 207 | 1,091 | 1,527 | 559 | 2,939 | 4,390 | 1,279 |
| a kernel thread that polls for reads (`IORING_SETUP_SQPOLL`) | 6 | 1,073 | 1,503 | 12 | 2,949 | 4,438 | 1,064 |
| two of the ring's worker threads (`IOSQE_ASYNC`), on the best cores | 25 | 1,296 | 1,742 | 36 | 3,189 | 4,559 | 1,277 |
| the same, but the thread starts the first four pieces itself | 78 | 1,105 | 1,546 | 92 | 3,005 | 4,441 | 1,116 |
| **the first W13 half before the launch, the rest after it** | 151 | 1,086 | 1,509 | 129 | 2,929 | 4,369 | 1,091 |

(The row of two workers is from `3-first-reads-on-the-thread.txt`, the others from `4-spread.txt`.)

- **Launch first, then submit** delays every read by the launch, about 0.1 ms. Most layers with a miss wait for the drive, so
  that would cost as much as it gains. Not built.
- **Workers** wake up too late: W13 comes 0.1 to 0.2 ms later, and up to 0.6 ms later when they run on slow cores or share the
  thread's core.
- **The polling thread** is as fast as the chosen design in the last column and faster in the call, but keeps one of the ten
  fast cores busy during all of decoding, needs its own core chosen per shape, and changes how the reader counts its reads.
- **Chosen:** the drive needs about 0.9 ms for one W13 half. That is enough time to launch the experts that are in memory and
  then, in a wait that would do nothing else, to start the other reads. No new thread, and the reads arrive as early as today.

## What changed

A decode layer now goes:

1. Read the routes, pick and evict slots (as before).
2. Start the first missing expert's W13 half (`READS_BEFORE_LAUNCH_BYTES`; before, everything).
3. Launch the experts that are in memory and the shared expert.
4. Choose the guesses for the next layer; they stay queued.
5. Wait for W13: starts the other W13 halves, then the W2 halves, then waits. It no longer starts the guesses.
6. Launch the W13 part of the missing experts.
7. Wait for W2: starts the guesses, then waits. It no longer starts any at its end.
8. Launch the rest, then start what is left of the guesses (`poll_completed_bg`).

A layer without a miss launches everything first and then chooses and starts the guesses.

The reader's queue for large bursts already worked like steps 2, 5 and 7. `submit_pool_reads` now uses it whenever the caller
gives a cap that the reads exceed; prompts give none, or 960 MiB for their reads ahead, and keep their order.

### Why the order is safe

- **Slots before kernels.** Slots are still chosen, evicted and written to the tables in step 1, before any kernel of the layer
  is launched and after the stream was synchronized, so no kernel under way can read a slot that a read will fill. The slots of
  this layer's experts in memory are protected from that choice.
- **Later reads only move away from that point.** A read that starts after the launch writes to staging, and the copy from there
  goes to a slot chosen in step 1.
- **Guesses after the launch** take slots while this layer's kernels run. They cannot take one that these kernels read: every
  expert the routes name is in the protected set. Layers with a miss already worked this way.
- **Kernels after copies.** The kernels of the missing experts still start only after `wait_role`, which orders the stream
  behind the copies.
- **Nothing is left behind.** A wait returns only when no read it waits for is queued or under way. If the kernel refuses a
  read, the error now shows in the wait instead of the call; closing the reader waits for the reads the kernel took and drops
  the others.

### For work on reads further ahead

New reads for later layers belong in step 7 or 8, or after the launch in a layer without a miss: starting one takes 0.2 ms of
the thread that also launches kernels. Before step 5 they would delay the reads the layer waits for.

## Commands

```bash
# What a submission costs, on an idle node, in the image
docker run --rm --gpus all --security-opt seccomp=unconfined --ulimit memlock=-1 --cpuset-cpus 0-9,15-19 \
  -v $PWD/experiments/2026-12-28-start-kernels-before-reads:/e -v PACKS:/packs:ro \
  --entrypoint python3 spark-ds41f:exp-candidate-91-r6 /e/submit_cost/bench.py /packs /e/submit_cost/RESULT.json

# One boot
experiments/2026-12-28-start-kernels-before-reads/arm.sh NAME base|change straight,four,mid,long OUTDIR
```
