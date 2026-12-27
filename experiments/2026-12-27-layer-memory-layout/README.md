# Each layer's dense weights near its experts

**Status: measured, not adopted.** With a layer's dense weights near its experts, decode on three Sparks gains 0 to 0.4% over the sort alone, which is within the spread of the boots, and prefill nothing. Base commit: `3f2a389ebd7` (`exp/2026-12-27-page-kind-sort`).

## Hypothesis

`exp/2026-12-27-page-kind-sort` hands a Spark's free memory out one 64 GiB half at a time, because the GPU reads one half 7 to 9% faster than both mixed. The loader then puts the dense weights of all layers in one piece at the front of the memory pool and the experts behind them in layer order. So the later layers have their dense weights in one half and their experts in the other, and the shared expert, which is a dense weight, is read while the routed experts are. If a layer's dense weights lie near its experts, the sort keeps the whole layer in one half and a step gets shorter.

## Intended delta

`bind_weight_arena` (`packages/spark_ds41/spark_ds41/direct_io/direct_loader.py`) splits the one dense arena. What belongs to no MoE layer stays at the front. The dense weights of every five consecutive layers lie in front of the experts of these five layers. The loader needs no physical address for this: only blocks of layers in which the memory changes halves can have both.

Five layers and not one, because the experts shrink when they are repacked after loading, and what they free stays behind as a hole in front of the next dense arena. One hole per layer would be too small to be used again.

It acts only where the engine takes one contiguous memory pool: three or more nodes with the memory saver. Nothing in the arithmetic changes.

## Quality and safety gates

- Greedy outputs identical between the arms: only addresses differ.
- Lowest `MemAvailable` no lower than the base arm's beyond the boot-to-boot spread.
- Tests: `packages/spark_ds41/tests/v1/worker/test_contiguous_cuda_pool.py`.

## Workloads

`tp3-switched` on `sp1`, `sp2` and `sp7`, kernel `7.0.0-1027-nvidia` (4 KiB pages), image `spark-ds41f:exp-vllm-0-36-0-r6`. Every arm starts from memory that `sort_free_memory.py --order mixed` has scrambled, then runs the cleanup that `cluster start` had before.

| arm | free memory | loader |
|---|---|---|
| `today` | cleanup only | the image's |
| `halves` | cleanup and sort | the image's |
| `layers` | cleanup and sort | this branch's |

The timed boots ran commit `212e45c3292`. Six boots in the order layers, halves, today, today, halves, layers:

```bash
BENCH="--suites decode,prefill --concurrency 1,8 --prefill-sizes 32768,131072 --prefill-repeats 3" \
  tools/ab_driver.sh <output> <other nodes> layers halves today today halves layers
```

These Sparks do not have the memory saver, and without it the engine takes its memory in 20 MiB segments instead of the pool that this change is about. All arms therefore mount a worker file that takes the memory saver for loaded (`overlay/worker`), so that they use the pool as the production nodes do. Every timed phase starts when all three nodes are below 62 C: `sp7` cools to 57 C, the limit of the earlier experiment, only after five minutes. A first series was stopped in its first boot for that reason.

All arms also log the position of every weight (`tools/make_overlays.py` writes the overlays, `tools/layout_table.py` reads the logs).

The physical check is one more boot per arm, without timing (commit `6e0b7ef68d9`). The loader saves 32 bytes of every 2 MiB of the weights, `tools/find_samples.c` finds them in the physical memory of the running node, and `tools/physical_table.py` says which half each layer's weights are in:

```bash
tools/physical_check.sh <output> <other nodes> halves layers today
```

## Acceptance criteria

`layers` better than both `halves` boots on both `layers` boots in one-stream decode, prose and code, and no workload worse on both boots by more than the `halves` boots differ.

## Results

### Timings, `tp3-switched`

Six boots, image and requests identical, no failed request, no swap growth, no thermal slowdown. Every run: `runs/tp3-switched/`, side by side in `table.txt`.

| tok/s | today, boots 3 and 4 | halves, boots 2 and 5 | layers, boots 1 and 6 | sort | layout |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream | 68.75 / 69.08 | 69.15 / 69.66 | 69.32 / 70.08 | +0.7% | +0.4% |
| code, 1 stream | 97.12 / 96.78 | 97.48 / 98.26 | 97.50 / 98.35 | +0.9% | +0.1% |
| prose, 8 streams | 436.7 / 435.3 | 440.7 / 441.3 | 441.3 / 441.2 | +1.1% | +0.1% |
| code, 8 streams | 591.0 / 590.0 | 597.1 / 599.4 | 598.0 / 598.2 | +1.3% | 0.0% |
| prefill, 32K prompt | 11,160 / 11,166 | 11,098 / 11,041 | 11,049 / 11,083 | -0.8% | 0.0% |
| prefill, 131K prompt | 11,440 / 11,394 | 11,354 / 11,329 | 11,350 / 11,327 | -0.7% | 0.0% |

| step (ms) | today | halves | layers |
|---|---:|---:|---:|
| prose, 1 stream | 34.00 / 33.83 | 33.80 / 33.55 | 33.72 / 33.35 |
| code, 1 stream | 40.26 / 40.43 | 40.15 / 39.84 | 40.14 / 39.79 |
| prose, 8 streams | 37.13 / 37.25 | 36.79 / 36.73 | 36.74 / 36.75 |
| code, 8 streams | 44.53 / 44.55 | 44.05 / 43.90 | 44.00 / 43.98 |

"Sort" compares the means of `halves` and `today`, "layout" those of `layers` and `halves`.

Answers and draft acceptance are identical in all six boots. Lowest `MemAvailable` is 5.9 to 6.0 GiB on `sp1`, 7.5 on `sp2` and 6.4 to 6.5 on `sp7` in every arm.

The sort makes decode faster in both boots at every point, as on `tp4-ring`. Prefill is 0.7 to 0.8% slower with it, in both boots at both sizes, while it was 0.6 to 1.8% faster on `tp4-ring`. The reason is not known. The two setups differ in the number of nodes, the page size and the network.

### Where the weights lie

One boot per arm, over 99% of the samples found at exactly one address. All layers of all nodes: `runs/physical.txt`. Ranges are over the three nodes.

| | today | halves | layers |
|---|---:|---:|---:|
| a layer's experts in one half | 54 to 55% | 95 to 97% | 96 to 97% |
| a dense and an expert page of one layer in different halves | 49 to 50% | 46 to 54% | 25 to 29% |

50% is chance in the second row and in the first.

- The sort does its work in a running engine: nearly all experts of a layer are in one half.
- The hypothesis was wrong about the order. The pool is not one half and then the other. The halves alternate in stretches of 8 to 28 GiB, probably because the kernel keeps a list of free blocks for every block size and each list was sorted on its own. So with the sort alone a layer's dense weights are in the other half as often as not, in all layers and not only in the later ones.
- The new layout halves that share. It does not remove it, because a block of five layers is 11 GiB and often contains a change of halves.
- The dense weights of a layer are about 70 MiB on three Sparks and its experts 2.1 GiB.

### What follows

Bringing the dense weights nearer moved the share of split pages from about 50% to 27% and the speed by 0 to 0.4%. A perfect layout could hardly add more than that again.

The whole way from mixed memory (54% in one half) to nearly sorted memory (96%) is worth 0.7 to 1.3% of decode here, although the memory timings of the earlier experiment gain 7 to 9% on the same kind of node. So only about an eighth of a step seems to wait for the bandwidth of the memory. That is an estimate from these two numbers, not a measurement.
