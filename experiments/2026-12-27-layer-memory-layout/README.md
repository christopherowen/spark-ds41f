# Each layer's dense weights near its experts

**Status: measuring.** Base commit: `3f2a389ebd7` (`exp/2026-12-27-page-kind-sort`).

## Hypothesis

`exp/2026-12-27-page-kind-sort` hands a Spark's free memory out one 64 GiB half at a time, because the GPU reads one half 7 to 9% faster than both mixed. The loader then puts the dense weights of all layers in one piece at the front of the memory pool and the experts behind them in layer order. So the later layers have their dense weights in one half and their experts in the other, and the shared expert, which is a dense weight, is read while the routed experts are. If a layer's dense weights lie near its experts, the sort keeps the whole layer in one half and a step gets shorter.

## Intended delta

`bind_weight_arena` (`packages/spark_ds41/spark_ds41/direct_io/direct_loader.py`) splits the one dense arena. What belongs to no MoE layer stays at the front. The dense weights of every five consecutive layers lie in front of the experts of these five layers. The loader needs no physical address for this: only the block of layers on the border can have both halves.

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

Six boots in the order layers, halves, today, today, halves, layers:

```bash
BENCH="--suites decode,prefill --concurrency 1,8 --prefill-sizes 32768,131072 --prefill-repeats 3" \
  tools/ab_driver.sh <output> <other nodes> layers halves today today halves layers
```

These Sparks do not have the memory saver, and without it the engine takes its memory in 20 MiB segments instead of the pool that this change is about. All arms therefore mount a worker file that takes the memory saver for loaded (`overlay/worker`), so that they use the pool as the production nodes do. Every timed phase starts when all three nodes are below 62 C: `sp7` cools to 57 C, the limit of the earlier experiment, only after five minutes. A first series was stopped in its first boot for that reason.

All arms also log the position of every weight (`tools/make_overlays.py` writes the overlays, `tools/layout_table.py` reads the logs).

## Acceptance criteria

`layers` better than both `halves` boots on both `layers` boots in one-stream decode, prose and code, and no workload worse on both boots by more than the `halves` boots differ.
