# Two-step decode all-reduce with direct writes and early sends

**Status: not compiled, not built, not run on a cluster.** Base: `e37152afc90` (`experiments/2026-12-23-bypassed-fast-paths`), on candidate-88 (`c3c070846af`).

A wide decode step sums the attention and expert outputs across the nodes about 80 times. Three things make that cheaper, and until now a step could not have all three:

- **Two steps.** Each node sums one block of columns, then shares it. A cable carries 2/N of what one step sends over it.
- **Direct writes.** The kernel writes its output into the network buffer, and the next kernel reads the sum from there.
- **Early sends.** A block goes out as soon as it is final, while the kernel computes the rest.

The existing two-step path gives up direct writes. This experiment does all three with one design for every cluster size.

## Where it applies

One rule decides: at least 17 rows, and at least 512 KiB saved on the busiest cable (21 us at 200 Gb/s), which has to pay for the extra kernel and network trip.

| Shape | From rows | 143-row step, one step | Two steps |
|---|---:|---:|---:|
| `tp3-triangle` | 154 | 4.7 ms | stays on one step |
| `tp3-switched` | 77 | 9.4 ms | 6.2 ms |
| `tp4` (ring) | 52 | 9.4 ms | 4.7 ms |
| `tp4-switched` | 35 | 14.1 ms | 7.0 ms |
| `tp5-switched` | 22 | 18.7 ms | 7.5 ms |
| `tp6-switched` | 17 | 23.4 ms | 7.8 ms |
| `tp7-switched` | 17 | 28.1 ms | 8.0 ms |
| `tp8-switched` | 17 | 32.8 ms | 8.2 ms |

The times are cable time per decode step by arithmetic at 200 Gb/s, not measured. They count neither the extra kernel nor what early sends hide. On five to eight nodes a step of more than 102 rows already takes two steps, without direct writes, so there this saves less than the table shows. Two nodes never use it. The pipeline shapes follow the size of one stage.

## Changes

One commit each. `direct_roce` in a profile selects how much is on.

| Commit | `direct_roce` | What it does |
|---|---|---|
| Network worker | | SparkNet patch 0006. A new doorbell rings when the first peer's block is staged. The GPU then marks each block as it completes, and the worker sends it, still relaying on the ring. |
| Two steps | `"two-step"` | Producers stage their rows in blocks. A new kernel sums this node's block straight into the next send buffer. The mHC projection reads the shared blocks. |
| Early sends | `true` (default) | The fused expert kernel works through the blocks one at a time, the next node's first and its own last, and marks each one as it completes. |

`"one-step"` is the control: direct writes as before.

- **Attention outputs of 129 to 192 rows** had no direct send at all. In two steps they get one.
- **Only the fused expert kernel sends early.** The attention kernel and the general expert combine fit on the GPU in about one wave, so their blocks finish together.
- **Output should not change.** The sum is the same 32-bit sum in the same node order with one rounding, on the same inputs. The bytes of an early-sent block are those of a plain one, so the network ABI version stays the same.

## Measure

Prepare the lock on a build host from the pushed commit, which also fills in the blank vLLM labels:

```bash
bin/spark --cluster-config experiments/2026-12-23-two-step-sliced-send/tp4.json build prepare --lock
```

All arms use one image:

| Arm | Profile |
|---|---|
| Control | `tp4-one-step.json` |
| Two steps | `tp4-two-step.json` |
| Two steps and early sends | `tp4.json` |

`tp8-switched` has the same three. For each arm: 32 identical code streams and 32 prose streams, two boots each. Record step time by row count, output hashes, and free memory. Then one stream, which should not change.

**Pass:**

- Output hashes match the control. If they do not, stop: this is a bug, not drift.
- Steps from the shape's first row count up are faster than the control, and narrower steps are level.
- Each addition beats the arm before it. If early sends do not beat plain two steps, drop that commit.

**Watch:**

- The expert kernel's new order may work against the weight prefetch, which was tuned for the old order.
- The 512 KiB threshold is an estimate. If the narrowest two-step sizes are slower, raise it.
- A "sliced exchange timed out" error means a block was never marked complete.

## Checks

**Done, on a CPU:**

- The network worker passes its simulator on three nodes, the four-node ring and four switched nodes, with blocks staged at random times and in random order, across counter wrap, and with a block that never arrives. Five to eight nodes run the switched code, but the simulator does not cover those sizes.
- `tests/test_two_step_sends.py` compiles the block layout for the CPU and runs both steps for three to eight nodes. Every node ends with the full sum of every element. The test uses integers in place of BF16 values, so it checks where data goes, not the rounding. It also checks the row counts above, the block order, and that a block is marked only when all of it is staged.
- The six SparkNet patches apply in order, and every profile here resolves.

**Not done:** compiling any of the changed kernels, the image build, every GPU test, and every measurement.
