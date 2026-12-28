# One Spark: do not hold up the GPU while reads are handed to the drive

- **Date:** 2026-12-28
- **Status:** the first and the second step meet their rules. Merge `00551075fe3`, which holds both on candidate-91 r10; the code commits are `36ea7f81485`,
  then `c0cc62e8990` and `00551075fe3`. The third step, everything behind `00551075fe3` in `packages/`, is slower and stays out. Its second version has never run.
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

## Result

**The rule is met.** With one request the engine decodes 1.3% faster. Prompts, four requests, memory and answers stay as they were.

`spark-0013`, 4 KiB pages, 5,472 slots, driver 580.196.07, in the order base-1, change-1, change-2, base-2 (`runs/boots.txt`).

| | base-1 | base-2 | change-1 | change-2 | mean |
| --- | --- | --- | --- | --- | --- |
| decode, one request (tok/s) | 18.889 | 18.931 | 19.173 | 19.155 | **+1.3%** |
| prose | 17.206 | 17.286 | 17.530 | 17.466 | +1.5% |
| code | 20.937 | 20.921 | 21.155 | 21.205 | +1.2% |
| decode, four requests | 26.798 | 26.627 | 26.923 | 26.659 | +0.3%, within the spread |
| decode after a prompt of middle length | 17.577 | 17.450 | 17.690 | 17.905 | +1.6% |
| decode after the long prompt | 15.090 | 15.291 | 15.142 | 15.092 | -0.5%, within the spread |
| first token, one request (s) | 1.696 | 1.694 | 1.691 | 1.693 | -0.2% |
| first token, four requests | 3.394 | 3.370 | 3.383 | 3.403 | +0.3%, within the spread |
| first token, middle length | 7.729 | 7.724 | 7.719 | 7.714 | -0.1% |
| first token, long prompt | 14.201 | 14.229 | 14.180 | 14.178 | -0.3% |
| lowest free memory (GiB) | 3.86 | 3.91 | 3.93 | 3.84 | |
| read while decoding one request (GB) | 1,739.8 | 1,742.1 | 1,739.4 | 1,738.5 | |

All 44 answers are the same in the four boots.

### Idle time in a trace

One boot each under the tracer, 4,800 slots, two prose answers, 45 whole steps each (`runs/trace-base`, `runs/trace-change`). Milliseconds a step:

| the GPU has nothing to do | before | after |
| --- | --- | --- |
| between router and first expert kernel, layers with a miss | 12.71 | 8.88 |
| the same, layers without a miss | 4.14 | 2.29 |
| inside the experts, waiting for the drive | 19.42 | 24.34 |
| in all | 37.87 | 37.02 |

So 5.7 of the 16.9 ms before the first expert kernel are gone, but 4.9 of them came back as a longer wait for the drive.

By missing experts (`runs/by-missing.txt`), router to the first expert kernel and to the end of the layer, in ms:

| missing in the layer | layers a step | first kernel, before | after | end of the layer, before | after |
| --- | --- | --- | --- | --- | --- |
| 0 | 17.6 / 16.9 | 0.235 | 0.135 | 0.992 (median 0.898) | 0.903 (0.702) |
| 1 | 10.7 / 10.8 | 0.400 | 0.339 | 1.601 (1.711) | 1.604 (1.708) |
| 2 | 6.4 / 6.8 | 0.543 | 0.407 | 2.397 (2.100) | 2.413 (2.097) |
| 3 | 3.1 / 3.2 | 0.770 | 0.436 | 3.698 (3.411) | 3.732 (3.448) |
| 4 and more | 2.2 / 2.3 | 1.169 | 0.464 | 5.900 (5.743) | 5.925 (5.757) |

- **The whole gain is in layers without a miss**, 0.09 ms in each, 1.6 ms a step. That is the 1.3% of the timed boots.
- **A layer with a miss is not shorter at all**, not even with one missing expert. Its end is set by the drive, and the reads leave at the same
  moment as before.
- Of the layers without a miss 16% still start later than 0.25 ms, before 40%. Most of them were launched in time, but a guess that has
  just arrived is still being copied to its slot, and the stream waits for that copy (2.0 layers a step, 0.28 ms each).

### Tests

On `spark-0013` at `36ea7f81485`: `tests/kernels/moe` and `tests/test_native_reader_failures.py` of the package 458 passed, 1 skipped; the repository's own tests 1,373
passed, 2 skipped. The new tests of the order and of refused reads fail against the reader of the base commit.

## Second step: the first read right after the routes

A layer with a missing expert lasts until the drive has delivered it, so what counts there is how soon the first read leaves. After the
first step the thread still does its bookkeeping between the routes and that read.

**Base commit:** `36ea7f81485` (the first step). **One variable:** `spark_ds41` with and without the second step.

### Rule, written before any boot

Two boots without and two with it on one node, in an order that is the same backwards. Keep it if

- both boots with it beat both without it in decode with one request,
- the first token of a long prompt and decode with four requests are not slower by more than the spread of the two boots without it,
- every answer at temperature 0 is the same in these boots,
- and `host_path.py` chooses the same slots, for reads and for guesses, in every layer of the recording.

### Where the time goes

`host_path.py` runs the real pool, reader and decode path over the recorded steps of `2026-12-28-draft-price-by-experts`, with tiny experts and
without kernels. From the routes to the first read, in a layer with one missing expert, median: 82 us. Of these the choice of the victims takes 34, the
state of the experts before the step (for drafts that are rejected later) 11, the pair weights 3.5, and the rest is Python: counters, the outcome of the
guesses, sets of slots, views of tensors.

Two more pieces are not in that number. Guesses that have arrived are copied to their slots right after the routes, 19 copies of 2.5 us each per expert, and
the first layer of a step takes back the counts of rejected drafts.

### What changed

- **The first read needs no slot.** The drive reads into staging, and only the copy from there needs to know where the expert goes. `start_first_half`
  starts the first missing expert's W13 tiles right after the routes are split; `submit_pool_reads` names the slot later. A piece that has arrived before that stays in
  staging and is copied then. Without staging, or without room in it, the function does nothing and the read goes as before.
- **Before the routes**, while the GPU computes them: land the guesses that have arrived, take back the counts of rejected drafts and copy the state before the step. If a guess lands
  after that, the state is copied again. The thread then waits for an
  event recorded behind the routes and not for the stream, because the stream may now wait for copies.
- **After the read and the launch:** hit counters, the count for prompts, the outcome of the guesses. They still run before the next guesses are chosen, which use them.
- That state is kept as arrays, not as a dictionary built expert by expert.
- The two copies of the code that picks slots and submits are one function, `_read_missing`.

### Why the order is safe

- Slots are chosen as before: after the routes, with this layer's experts in memory protected, and before any kernel of the layer is launched.
- The early read writes only to staging that nobody else holds. Nothing is copied to a slot before the slot is chosen.
- Reading the first experts after a start is paused before a layer comes to this code, as before, so nobody else uses the reader.
- A guess that lands before the routes are there goes to a slot that was chosen in an earlier layer, after that layer's experts were protected. The end of a layer already
  landed guesses while kernels ran.

### On the recording

All 2,689 steps, 58,833 layers with reads, 130,171 experts read and 116,173 guessed (`runs/host-path.txt`). Both versions choose the same experts and slots for every
read and every guess, and all tables of the pool are equal after every step, bit for bit.

| missing in the layer | routes to the first read, median, first step | second step |
| --- | --- | --- |
| 1 | 94.5 us | 13.4 us |
| 2 | 102.3 | 13.5 |
| 3 | 107.5 | 13.6 |
| 4 and more | 115.7 | 13.7 |
| only guesses that are still on their way | 44.2 | 27.1 |

(Unit tests ran beside the full replay. On the quiet node 200 steps gave 81 and 12 us with one missing expert.) What is left is mostly the copy of the state before the step, 11 us.

### Tests

- `c0cc62e8990`: `tests/kernels/moe` and `tests/test_native_reader_failures.py` of the package 462 passed, 1 skipped. New are
  `test_a_read_starts_before_its_slot_is_chosen` and `test_a_read_without_room_waits_for_its_slot` (the reader, two cases each) and
  `test_the_first_read_leaves_before_the_slots_are_chosen` (the decode path).
- `0f10e47038a`, the same code: the repository's own tests 1,373 passed, 2 skipped.
- `00551075fe3`, which changes only when the state before the step is copied, had no full run by itself. The third step's first version (`f734f7318f0`), which contains it, passed the
  84 tests of the reader, of the fast decode path and of the expert slots on `spark-0015`, and `00551075fe3` ran the replay above and two boots.

### Result: the rule is met

Six boots on `spark-0015`, in the order first, second, third, third, second, first step, 12 minutes each (`runs/boots-second-third.txt`). All 44 answers are the same in all six.

| tok/s while decoding | first step | second step | change |
| --- | --- | --- | --- |
| one request, prose and code | 19.065, 19.155 | 19.430, 19.481 | **+1.8%** |
| one request, prose | 17.398, 17.518 | 17.791, 17.808 | +2.0% |
| one request, code | 21.086, 21.130 | 21.403, 21.502 | +1.6% |
| four requests | 26.637, 26.781 | 26.794, 27.095 | +0.9% |
| prompts of 400 to 3,500 tokens | 17.693, 17.672 | 18.131, 17.918 | +1.9% |
| prompts of about 30,000 tokens | 15.107, 15.436 | 15.337, 15.673 | +1.5% |

| first token, s | first step | second step |
| --- | --- | --- |
| one request | 1.689, 1.690 | 1.675, 1.678 |
| four requests | 3.390, 3.370 | 3.376, 3.387 |
| prompts of 400 to 3,500 tokens | 7.713, 7.722 | 7.697, 7.714 |
| prompts of about 30,000 tokens | 14.261, 14.212 | 14.218, 14.235 |

Lowest free memory 3.87 to 3.92 GiB with and without it. No trace was taken of this step, so how the time without work on the GPU changes is not measured.

## Third step: the experts before the routes are known

**Base commit:** `00551075fe3` (the second step). **One variable:** `spark_ds41` with and without the third step.

### Why

A layer whose experts are all in memory still waits: the thread learns the routes 7 us after the router, and the first expert kernel starts 80 us after that. In the traces of the
first step the thread is far ahead of the GPU when it starts to wait for the routes: 0.80 ms in the median, 0.43 ms in the shortest tenth of these layers. So the first expert
kernels can be queued before the routes are known, and the GPU goes from the router to the experts without a pause.

### What changed

- `start_decode` launches the first two kernels of such a layer, the layout of the routes and the W13 half, while the GPU is still computing the routes. The layout kernel reads the
  map from experts to slots and leaves out an expert that has none.
- When the thread knows the routes it compares them with the map as it was at the launch. If every routed expert had a slot, `finish_decode` launches the rest: the same kernels on the
  same inputs as before, so the same bits.
- If one had none, the layer is computed as before, and the W13 half that was started is thrown away. That costs the GPU about 0.3 ms in a layer that waits longer than that for the drive.
- The routes count as known only behind the layout kernel. So nobody changes the map while the GPU reads it, and no slot is given away before the thread has seen the routes.

### Rule, written before any boot

Six boots on one node, in the order first, second, third, third, second, first step. The third step is kept if both of its boots beat both boots of the second step in decode with one
request, the first token of a long prompt and decode with four requests are not slower by more than the spread of the second step's two boots, and every answer at temperature 0 is the
same in all six boots. If layers with missing experts lose time, the trace has to show why. The rule of the second step is read from the same six boots, against the first step.

### Result: slower, not kept

`three-1` and `three-2` of the six boots, first version (`f734f7318f0`):

| tok/s while decoding | first step | second step | third step | against the second |
| --- | --- | --- | --- | --- |
| one request, prose and code | 19.065, 19.155 | 19.430, 19.481 | 19.078, 19.076 | **-1.9%** |
| one request, prose | 17.398, 17.518 | 17.791, 17.808 | 17.550, 17.562 | -1.4% |
| one request, code | 21.086, 21.130 | 21.403, 21.502 | 20.896, 20.876 | -2.6% |
| four requests | 26.637, 26.781 | 26.794, 27.095 | 25.733, 25.702 | **-4.6%** |

Prompts are not slower. What the engine counts every 256 steps (`runs/counters-second-third.txt`) shows where the time goes, in ms a step, both boots:

| | second step | third step |
| --- | --- | --- |
| one request: waiting for the routes, so for the GPU | 41.5, 41.8 | 44.8, 44.8 |
| one request: waiting for the W13 halves, so for the drive | 31.7, 34.2 | 30.3, 33.0 |
| four requests, first 256 steps: for the GPU | 45.4, 45.3 | 57.1, 57.8 |
| four requests, next 256 steps: for the GPU | 49.8, 49.5 | 64.6, 64.7 |
| four requests, for the drive (W13) | 62.4 and 61.5, 67.0 and 66.8 | 61.6 and 62.7, 66.2 and 68.5 |

So the loss is on the GPU, 3 ms a step with one request and 12 to 15 with four, and not at the drive. The only work this step adds there is the layout and the W13 half of a layer that turns
out to have a missing expert, which are thrown away and done again. That fits who loses: the recording has reads in 22 of 40 layers of a step with one request. Code has 4.1 rows a step
and prose 2.8, so more of its layers miss an expert and each throws away more. Four requests have the most rows. This is concluded from the counters; no trace was taken of it.

### Second version: in two passes, written but never run


Written at 18:38 UTC, after the first boot of this step (`f734f7318f0`) had lost: 1.8% with one request and 4.0% with four against the second step's first boot. The thread waited
3.3 ms a step longer for the routes. The likely cause is the W13 half that is thrown away: the experts in memory of a layer with a missing one start behind it.

The kernel of the W2 half already sums a row only when the last of its routes is there, and it counts them. So nothing has to be thrown away:

- A new variant of the layout kernel keeps the place of a route whose expert has no slot, and leaves only its tiles empty. The layout is then the same whichever experts are in memory.
- The first pass computes the experts in memory, from before the routes are known. It sums the rows whose experts are all there.
- The second pass computes the experts that were not, when the drive has delivered them, over the same buffers, and with it the other rows. A guess that lands behind the launch belongs to it too.
- Both passes use the fused kernels. In the first two steps, a layer with a missing expert took the plain ones, copied its routes together and summed them with one more kernel: 0.76 ms in the
  traces above for the experts in memory, against 0.47 for a whole layer with the fused ones.

It stays off where a layer sends its sum to another node by itself (two Sparks), because that count is made for one pass.

**Rule:** the same as above, with two boots of this version on one node with two of the second step.

**State:** `0b43d2d065e`, `9efb14c779b` and `5d9cc412feb`. Nothing of it has been compiled for the GPU, tested or booted: the node went to other work. Its test is
`test_a_layer_starts_before_its_routes_are_known`.

## Merging with `exp/2026-12-28-send-guesses-well`

That branch builds on the first step. Tried at its `70ac82563d7` with `git merge-tree`, for the second step (`00551075fe3`). The two do not contradict each other. Four files conflict:

- `_native.py`, `_reader.c`: only `ABI_VERSION`, 10 here and 12 there. Take 13.
- `test_native_reader_failures.py`: both add tests at the same place. Keep both.
- `cache.py`, `_run_resident_first_decode_fast`:
  1. The wait for the routes. Here an event is recorded, the guesses that have arrived are landed, and then the thread waits for the event. There `p.wait_stream()` records an event of its
     own and collects reads while it waits. Take both, but the event of `wait_stream` has to be recorded where `_routes_event` is, before the landing, or the thread also waits for the
     copies of what landed. So split `wait_stream` into a call that records and one that waits. With the third step, `dispatched` is the call that records.
  2. The poll behind the routes: `if p.poll_completed_bg(send=False): before = None`. The early poll, before the routes, also with `send=False`: these guesses may be of this layer.
  3. `learn_guess` goes to the start of `count_routes`. That still runs before the next layer's guesses are chosen.
  4. Two calls of `_submit_pre_synced_lookahead`: without `behind_demand`, as there. The protected slots are the same set.

After the merge `host_path.py` has to choose the same as that branch alone, because landing is the only thing whose time changes.

Staging in huge pages is one more commit for the same code (`bf2cd6c9bce`, `exp/2026-12-28-staging-in-huge-pages`, on `51b6e00999b`). It halves the time the CPU takes to hand reads to
the drive, from 92 to 49 us for 8 MiB. It was not timed here, and its unit test has not run on that base.

## Commands

The boots of the second and third step run from a checkout of their own, `~/start-kernels/repo`, with a node map for one Spark (`config/nodes-tp1.local.json`).

```bash
# What a submission costs, on an idle node, in the image. OLD holds _reader.c of the base commit, PACKS the expert packs.
docker run --rm --gpus all --security-opt seccomp=unconfined --ulimit memlock=-1 --cpuset-cpus 0-9,15-19 \
  -v $PWD/experiments/2026-12-28-start-kernels-before-reads:/e:ro -v OLD:/old:ro -e BASE_READER=/old/_reader.c -v PACKS:/packs:ro -v OUT:/out \
  -v $PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro \
  --entrypoint python3 spark-ds41f:exp-candidate-91-r6 /e/submit_cost/bench.py /packs /out/RESULT.json ROUNDS 150

# One boot
experiments/2026-12-28-start-kernels-before-reads/arm.sh NAME base|change straight,four,mid,long OUTDIR
experiments/2026-12-28-start-kernels-before-reads/compare.py RUNS base-1 change-1 change-2 base-2

# The six boots of the second and third step side by side, and the counters in their engine logs (the logs are not kept here)
experiments/2026-12-28-start-kernels-before-reads/counters.py RUNS one-1 one-2 two-1 two-2 three-1 three-2

# One trace of each, then the layers by missing experts (needs steps.py of 2026-12-28-one-spark-step-time beside it)
experiments/2026-12-28-start-kernels-before-reads/trace.sh base|change OUTDIR
by_missing.py base=base-1.sqlite,base-2.sqlite change=change-1.sqlite,change-2.sqlite

# Second and third step: the host's part alone, with each version of spark_ds41 mounted in the image (RECORDING is `natural.pkl`), and a boot without the step
host_path.py RECORDING OUT.json
# of the first (36ea7f81485) or second step (00551075fe3); `change` is the third
BASE=COMMIT experiments/2026-12-28-start-kernels-before-reads/arm.sh NAME base straight,four,mid,long OUTDIR
```
