# Fast paths that candidate-88 skips

**Status: not built, not run on a cluster.** Base: `c3c070846af` (`exp/2026-12-22-candidate-88-performance`), then `experiments/2026-12-23-two-step-all-reduce`.

Each section is one commit and one variable. To measure a fix, build its commit and compare it with the commit before.

## 1. Two-step all-reduce on five to seven nodes

**Variable:** `SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES`, 4 MiB to 1 MiB, on `tp5-switched`, `tp6-switched` and `tp7-switched`.

`2026-12-23-two-step-all-reduce` lowers the cutoff on eight nodes only. The same applies from five: a decode step of 103 to 192 rows sends every row to every peer, about 80 times per step.

| 155-row step | 5 nodes | 6 nodes | 7 nodes |
|---|---:|---:|---:|
| Saved by two steps (arithmetic at 200 Gb/s, not measured) | 12 ms | 17 ms | 21 ms |

**Correction:** the single all-reduce is fused with the kernels around it on five to seven nodes too, not only on four. Above the cutoff that fusion is lost, which could take up to about 3 ms per step off these savings. `2026-12-23-two-step-sliced-send` keeps both.

Four nodes keep 4 MiB. Two steps save less there, so losing the fusion could cost more than they save.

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

## 3. Split prefill from 205 tokens

**Variable:** `SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES`, 4 MiB to 2 MiB, on every networked shape except `tp8-switched`. The one-shot cutoff follows it down to 2 MiB; on `tp5` to `tp7-switched` it stays at 1 MiB.

Prefill splits its rows across the nodes only above the size of the all-reduce buffer. A 2 MiB buffer holds 204 rows and a 4 MiB one holds 409, so prompts of 205 to 409 tokens now run in full on every node. The 4 MiB size was set for 64 streams; these shapes serve 32 or fewer, whose verification steps need at most 192 rows.

- **Cost:** a step of 205 to 217 rows, which only copy drafts can reach, no longer has a CUDA graph.
- **Left alone:** `tp8-switched` keeps 4 MiB until candidate-88 drops its eight-node attention kernel. A profile for 64 streams must also keep 4 MiB.
- **Earlier evidence:** `2026-09-28-prefill-sp-always` measured 1.3 to 1.4% faster first tokens at 251 and 478 tokens on three nodes. That was an older build.

**Measure:** time to first token at 210, 256, 320 and 400 tokens, then 32 streams with copy drafts, two boots each.
**Pass:** first tokens are faster at all four lengths and 32 streams are level.

## 4. Full compressor weights on five to eight nodes (deferred until >4-node hardware is online)

**Variable:** `model/compressor.py` in `packages/spark_ds41` (`db27344bc71` on `fix/2026-12-23-bypassed-fast-paths`, held out of `candidate-88` until `tp5-switched` and `tp8-switched` can be timed).

Up to four nodes, every rank holds the four compressor layers in full (35 MiB), so decode projects them without the network. Above four, each rank holds a slice and gathers the results four times per step. Holding the full weights above four nodes reads about 32 MiB more on every node (`~0.12 ms` by arithmetic) to save four small gathers (`~0.1 ms` gain at best, with L2 displacement risk), so it stays out until measured on 5- and 8-node hardware.

## 5. No PyNCCL on the pipeline shapes

**Variable:** `VLLM_DISABLE_PYNCCL` 0 to 1 on the four `pp2-*` shapes, with `SPARKNET_ROCE_DIRECT_MESH_MB` turned back on, which it needs.

These four are the only networked shapes that still start PyNCCL. The recorded reason (`2026-12-18-tilelang-prefill`) is the hand-off between stages, but that uses SparkNet P2P on all four: activations, tokens, drafts and confidences. vLLM creates its PyNCCL transport only when P2P is off. What is left is each stage's own collectives, which the other shapes already run on DirectMesh.

| Shape | DirectMesh | Before 21 December | Full step |
|---|---:|---:|---:|
| `pp2-tp2-ring`, `pp2-tp2-switched` | 416 MiB | 320 MiB | 16,576 rows |
| `pp2-tp3-switched` | 608 MiB | 480 MiB | 24,768 rows |
| `pp2-tp4-switched` | 800 MiB | 640 MiB | 32,960 rows |

The earlier sizes were too small for the banded expert exchange, which needs 388, 580 and 772 MiB for a full step. The new ones match other shapes with the same step size.

**Not known:** commit `1143a38bb7c` turned PyNCCL back on as a "pp2-* fix" without naming a failure. If there was one, it may come back.

**Risk to watch:** the first stage ends prefill with a gather of all four hidden streams, 1.3 GB on `pp2-tp4-switched`. DirectMesh sends it in pieces. No other shape gathers that much at once.

**Measure:** a boot of each shape, 128K prefill, 32 streams, and output hashes against candidate-88, two boots each. Record free memory.
**Pass:** all four boot with no PyNCCL communicator in the log, output is unchanged, and prefill and decode are no slower.

## Build and checks

The vLLM tree labels are blank until the lock is prepared on a build host from the pushed commit:

```bash
bin/spark --cluster-config experiments/2026-12-23-bypassed-fast-paths/tp4.json build prepare --lock
```

**Done:** the host test suite (1,186 tests, no failures), and every profile here resolves to the settings above.
**Not done:** the image build, every test that needs a GPU, and every measurement.

## Left out

- **Two prefill overlaps that need PyNCCL**, the two-slice Engram exchange and the phased exchange on the four-node ring. They need new networking code for at most 0.3% of a 32K prefill.
- **The combined sink kernel**, which the second sink threshold turns off. A new kernel would save about 4 microseconds per step.
- **DirectMesh on two, five and seven nodes.** The banded expert exchange needs 386, 772 and 773 MiB for a full step there, and the buffers are 320, 640 and 704 MiB, so prefill uses the slower exchange. A larger buffer costs 66 to 132 MiB per node, which two nodes may not have to spare.
