# Where a decode step on one Spark spends its time

**Result.** In a mean step of 114 ms the GPU works for 76 ms and has nothing to do for 38 ms. While it works it reads memory at about 82% of what the
node can do, so better kernels could win about 12 ms at most. Of the idle time 17 ms lie between the router and the first expert kernel, where the host
picks slots and hands reads to the drive, and 20 ms are waits for experts from the drive. Layers that miss nothing cost only 4 ms of idle time.
Nothing in `packages/` changes.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages (`experiments/2026-12-27-candidate-91/tp1-4k.json`),
node `spark-0015`, driver 580.196.07. The image is r7's with `spark_ds41` of this checkout mounted over it, which is all that r8 to r10 changed in it.

## The question

The recordings of `exp/2026-12-28-draft-price-by-experts` (one request, 2,689 decode steps, 24 prompts) fit

    ms per step = 47.4 + 7.6 per live row + 1.12 per missing expert + 0.47 per layer without a missing expert     (R2 0.99)

With the averages of those steps, 2.95 live rows, 52.3 missing experts and 15.3 layers without one, that is 136 ms: 58.6 for the missing
experts and 77 for everything else. How much of the 77 is the GPU reading memory as fast as it can, how much is the GPU waiting for the host, and
which kernels read at less than 85% of the memory rate?

## Runs

| run | what | result |
|---|---|---|
| `trace.sh`, `runs/trace` | the engine under `nsys` 2025.3.2 (`nsys-vllm`), 14 warm-up requests, then 2.6 s of two prose answers | 44 whole steps |
| `control.sh`, `runs/control` | the same requests without `nsys`, with the host's times in each layer (`layer_log.py`) | 276 steps, 48 of them in the traced stretch |

Both use 4,800 expert slots in place of 5,472, because an earlier traced run ended with exit 137, probably for memory. That raises the missing experts, so
the idle time that has nothing to do with the drive is read from layers without a miss. Lowest free memory: 14.4 GiB traced, 15.0 GiB without.

The trace does not slow the engine: the two traced answers ran at 15.70 and 17.00 tok/s, and at 15.74 and 17.07 without `nsys`; the ten requests before them
at 17.61 and 17.57. All 16 answers are the same in both runs.

The traced steps are lighter than the average of the recordings: 1.9 live rows, 370 experts and 38 of them missing (from the control run at the same
place of the same answers). The formula gives 113 ms for them, measured are 112 and 114.

## Where the time goes

`steps.py` over both traces (`runs/trace/steps.txt`). A moment with several kernels belongs to the one that started first, because a kernel launched early waits
for the one before it. Memory limit: 252 GB/s, measured on this node after the runs (`runs/memory-rate.txt`, 251 to 254 for large weights).
Bytes are the sizes of the weights in the checkpoint; for the experts, 370 of 17 MiB.

| kernels | ms a step | GB read | GB/s | of the limit | ms above the limit's time |
|---|---:|---:|---:|---:|---:|
| experts | 31.0 | 6.60 | 213 | 84% | 4.8 |
| attention `wq_b` | 7.2 | 1.68 | 234 | 93% | 0.5 |
| attention `wo_b` | 6.9 | 1.68 | 245 | 97% | 0.2 |
| rest of attention: `wqa_wkv`, `wo_a`, attention itself, index, norms | 10.0 | 1.74 | 173 | 69% | 3.1 |
| shared expert, router, mHC | 9.9 | 1.74 | 175 | 70% | 3.0 |
| Engram | 1.4 | 0.31 | 229 | 91% | 0.1 |
| head (8-bit screening) | 3.1 | 0.66 | 212 | 84% | 0.5 |
| **model, together** | **69.5** | **14.4** | **207** | **82%** | **12.2** |
| drafter | 6.3 | not known | | | |
| between steps | 0.1 | | | | |
| **GPU idle** | **38.2** | | | | |
| router to first expert kernel, layers with a miss (22.5) | 13.2 | | | | 10.5 |
| router to first expert kernel, layers without a miss (17.5) | 4.2 | | | | 2.3 |
| inside the experts, waiting for the drive | 19.7 | | | | |
| elsewhere | 1.2 | | | | |

The attention and shared-expert rows are grouped because `l2_prefetch_kernel` loads part of `wo_a` and of the shared expert while the kernels before them run; taken alone
`wo_a` would seem to read at 348 GB/s. For the two idle rows the last column is the time above the median gap of a layer without a miss, 0.117 ms.

- **Below 85% of the limit:** the experts and the head, both by a hair, and the small kernels between the large weights (attention itself, index, norms, router,
  mHC), which read little. No single kernel hides a large loss.
- **Idle without a miss:** 0.24 ms a layer on average, 0.117 ms in the median, 4.2 ms a step.
- **Idle with a miss:** 0.59 ms a layer before the first expert kernel. The misses are known 0.1 ms after the routes are on the CPU, but the kernels for the
  experts that are in memory start only after `submit_pool_reads` returns, and that call takes 0.23 ms per expert: 5.8 ms a step
  (`runs/control/demand.txt`).
- How much of those 10.5 ms a step would get back is not measured. If the kernels started earlier and no expert came sooner, 1.8 ms (`gaps.py`): in 18 of the 22.5
  layers the GPU then waits for the drive anyway. All 10.5 ms only if the experts came earlier by the same amount.
- During 13.4 of the 38.2 idle ms a copy from staging memory to a slot runs. The copies move 0.80 GB a step at 30 GB/s.

The log's `host_route_evict` (31 ms a step) is not idle time: on some paths it includes launching the kernels.

## cuda-xray

`aktor-lab/cuda-xray` at `17c1d2f59b19a9f619870bf24dce3a005f3b74bb`, only `next` on the exported trace, in a container without network. It ranks the
kernels by name, says the largest are bound by memory, and corrects for kernels launched early, as `steps.py` does. Its idle share, 21.9%, agrees with
ours once copies count as work (21.8%). It does not know layers, bytes or misses, and puts all uses of one kernel in one row, so it added nothing to
the table beyond that check.

## Two ideas ruled out by rough replays

Quick scripts over the recordings, without a simulated slot pool, so rough. `exp/2026-12-28-draft-price-by-experts` has the full replay.

- **Read experts ahead from the token.** The experts of a token's earlier appearances name 10 to 18% of its missing experts, depending on the layer.
  Guesses from its last three appearances are right 23% of the time at 8% of the missing experts, and 15% at 13%.
- **Price drafts by the experts they add.** A draft adds 12.3 missing experts on average (10/50/90%: 3, 10, 25). Tokens per second on answers the rule was not
  fitted on: 18.53 with one cutoff, 18.94 (+2.2%) if the true cost were known before the step, 18.59 (+0.3%) when a draft is dropped partway through the
  layers once it turns out expensive.

## What went wrong, and what is not covered

- The checkout on the node has a site file for another cabling, so the start refused the master address. The runs used a checkout of their own.
- `nsys export --quiet` in `trace.sh` wrote nothing; the traces were exported by hand without that option. The first try of `control.sh` failed because the file was not
  executable; it did nothing.
- The GPU has no counter for memory traffic in `nsys` on this chip. All rates come from weight sizes and time.
- The drafter's bytes are not counted: the experts of its three layers were not recorded.
- `layer_log.py` does not see the reads ahead for the next layer. The code hands them out before the launch, which may explain the slow tenth
  of layers without a miss (0.46 ms); that is not tested.
- Two prose answers only: no code, no parallel requests, no long prompt.
- A comparison of sorted with unsorted memory was planned here and never run. It moved to `exp/2026-12-28-sorted-memory-one-spark`; its script and profile are in
  this branch's history (`f5044ee009d`). The sort itself is part of the base since r6, so both runs here had it.

The traces (`step-1.nsys-rep`, `step-2.nsys-rep`), engine logs and the full layer log are on `spark-0015` in `~/step-time/keep`.
