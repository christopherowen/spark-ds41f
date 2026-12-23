# Two-step all-reduce without PyNCCL

**Status: not built, not run on a cluster.** Base commit: `c3c070846af` (`exp/2026-12-22-candidate-88-performance`). Needs eight nodes to measure.

**One variable:** how `tp8-switched` adds a decode step of 103 to 192 rows across the nodes. Today one all-reduce sends every row to all seven peers. Here a reduce-scatter and an all-gather do it. PyNCCL stays off.

## Why

1214 set `SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=1048576` (102 rows) on `tp8-switched`, from an external site's measurements (pull request 1336). Above that size an all-reduce ran in two steps.

1221 turned PyNCCL off. In that mode `CudaCommunicator.all_reduce` raised for anything above the cutoff inside a CUDA graph, so the cutoff went to 4 MiB to let the larger graphs capture. That moved the 103 to 192 row steps onto the single all-reduce.

The two steps do not need PyNCCL. sparknet's one-shot runtime has both, up to 4 MiB, inside a graph too. Only the raise stood in the way.

| 155 rows, sent per node and call | One all-reduce | Two steps |
|---|---:|---:|
| 4 nodes | 4.8 MB | 2.4 MB |
| 8 nodes | 11.1 MB | 2.9 MB |

At 200 Gb/s and about 80 calls per step, the eight-node difference is about 26 ms per step (an estimate).

## Change

- vLLM patch `0048` drops the raise, so the RoCE-only policy reaches `all_reduce_rank_order`.
- `all_reduce_rank_order` accepts no PyNCCL communicator. It refuses a size the RoCE runtime cannot take, so the policy still never falls back.
- `tp8-switched.json` sets the cutoff to 1 MiB. The registered capacity stays at 4 MiB, so the sequence-parallel prefill threshold does not move.

No new kernel, and nothing in the code depends on the number of nodes. The other shapes keep their cutoff, so nothing changes for them. Five to seven nodes should gain too, by less.

Outside a graph, an all-reduce above the cutoff goes to DirectMesh, which also works in two steps.

## Checks

On a Mac, without `torch`: the real `CudaCommunicator.all_reduce`, sparknet v0.9.4's real size rules and the real `all_reduce_rank_order`, over a simulated fabric with BF16 inputs and FP32 sums. 2 to 8 nodes, 16 row counts from 1 to 192, cutoff 1 MiB, inside a graph:

| | Up to 102 rows | 103 to 192 rows |
|---|---|---|
| candidate-88 | one all-reduce, 35 of 35 | refused, 77 of 77 |
| this branch | one all-reduce, 35 of 35 | two steps, 77 of 77 |

Every result equals the single all-reduce's bit for bit.

New cases in `packages/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_collectives.py` cover the same with `torch`. They have not run yet.

The host test suite: 1,186 tests, no failures.

## To run

The lock leaves vLLM's patch head and tree empty until the series is replayed:

```bash
bin/spark --cluster-config experiments/2026-12-23-two-step-all-reduce/tp8-switched.json build prepare --lock
```

In the built image:

```bash
python3 -m pytest packages/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_collectives.py
```

On eight nodes, boot candidate-88's `tp8-switched.json` and this one, twice each, then:

- 32 identical code streams: step time by row count.
- The batch-invariance sweep at temperature 0. Steps outside a graph with 103 or more rows now use DirectMesh, so include long prompts arriving during decode.

`scripts/probe_collectives.py` cannot check this first: it refuses to run without PyNCCL.

**Pass:** every graph captures at start-up, the 103 to 192 row steps are faster, smaller steps are level, and each prompt has one result at every batch size.
