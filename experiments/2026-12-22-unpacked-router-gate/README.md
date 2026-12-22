# Keep the router gate unpacked

- Base commit: `1f6f773900f` (candidate-88, image `r6`).
- One variable: `gate.pack_bf16 = False` in `TileLangGateRouter.__init__`.
- Status: **not run.** It needs an image build and a kernel test on a Spark.

## Why

Every layer's router gate is stored in 12 bits and unpacked by the kernel that reads it. That was
tried once before and removed. `6643393299d` (2026-12-01) reverted the packed gate together with
its cooperative `route_partials` kernel after an A/B on the live three-node cluster:

- alone on a cold cache, packing saved 0.20 ms a step;
- live, it cost 0.38 to 0.54 ms, because the L2 prefetch already warms the gate
  (`experiments/2026-12-01-canonical-vllm-opt/README.md`).

`fbc159eb618` (2026-12-18, "TileLang r10") brought packing back inside a large bundle. No
isolated measurement of it was found.

The kernel has changed since (16-row tiles, 256 threads, exceptions handled first), so the old loss
may not carry over in full. Estimate: 0 to 0.5 ms of a 25 ms step, at any node count, since every
node holds the whole gate.

## Cost

3.93 MB a layer in place of 2.95 MB: about 42 MB more memory a node, and 1 MB more of each
layer's prefetch window. The values are the same bits, so the output cannot change.

## Checks to run

1. `pytest packages/spark_ds41/tests/kernels/moe/test_deepseek_v41_tilelang_router.py`. The new
   test fails on the base. The existing check in `test_deepseek_v41_tilelang_linear.py` could not
   see this: its stand-in gate has no router, and such a gate was never packed.
2. An image with this commit against `r6`, two boots each: `step_ms` at 1, 8 and 16 streams, and
   prefill at 32K and 128K. Judge it on serving, not on a cold-cache kernel benchmark. That
   benchmark is what misled the first attempt.
3. The determinism gate: output identical to `r6`.

**Pass:** the step is shorter at one stream by more than the spread between boots, and nothing is
slower elsewhere, prefill included.
