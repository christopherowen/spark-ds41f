# Fast paths that candidate-88 skips

**Status: not built, not run on a cluster.** Base: `c3c070846af` (`exp/2026-12-22-candidate-88-performance`), then `experiments/2026-12-23-two-step-all-reduce`.

Each section is one commit and one variable. To measure a fix, build its commit and compare it with the commit before.

## 1. Two-step all-reduce on five to seven nodes

**Variable:** `SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES`, 4 MiB to 1 MiB, on `tp5-switched`, `tp6-switched` and `tp7-switched`.

`2026-12-23-two-step-all-reduce` lowers the cutoff on eight nodes only. The same applies from five: a decode step of 103 to 192 rows sends every row to every peer, about 80 times per step.

| 155-row step | 5 nodes | 6 nodes | 7 nodes |
|---|---:|---:|---:|
| Saved by two steps (arithmetic at 200 Gb/s, not measured) | 12 ms | 17 ms | 21 ms |

Four nodes keep 4 MiB. There the single all-reduce is fused with the kernels around it, so two steps could cost more than they save.

**Measure:** 32 identical code streams on each shape, two boots each, step time by row count.
**Pass:** steps of 103 to 192 rows are faster and smaller steps are level.

## 2. Sampling split with the sink detector on

**Variable:** `runner/mixin.py` in `packages/spark_ds41`.

When one request in a step uses top_p, top_k, min_p, a penalty, a logit bias, banned words or a thinking budget, every request in that step gathers the full vocabulary. The code to gather it for those requests alone exists, but it refused to run while the sink detector was rejecting drafts or adaptive verification was trimming them. Both are on in every shape, so it never ran.

The step now samples every request from its vocabulary shard, then samples the requests with controls again from full logits and puts those results in place of the first ones. It finds their rows on the GPU, so trimmed drafts no longer matter, and it passes the sink detector's flags to both passes.

The step stays on the full path when:

- the requests with controls hold more than half of the rows
- it has a grammar, logprobs or masked token ids

**Checked:** the row arithmetic, on 1,026,804 random batches against a direct listing. The new tests in `test_gpu_sampler_extensions.py` need a GPU and have not run.

**Measure:** the new tests, then 32 streams with one in eight using `top_p`, two boots each, step time and output hashes.
**Pass:** the tests pass, streams without controls keep their output, and mixed steps are faster. The first estimate for three and four nodes was 1.5 to 2.5 ms per mixed step.
