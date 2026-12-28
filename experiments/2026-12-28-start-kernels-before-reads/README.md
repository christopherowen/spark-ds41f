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

## Commands

```bash
# What a submission costs, on an idle node, in the image
docker run --rm --gpus all --security-opt seccomp=unconfined --ulimit memlock=-1 --cpuset-cpus 0-9,15-19 \
  -v $PWD/experiments/2026-12-28-start-kernels-before-reads:/e -v PACKS:/packs:ro \
  --entrypoint python3 spark-ds41f:exp-candidate-91-r6 /e/submit_cost/bench.py /packs /e/submit_cost/RESULT.json

# One boot
experiments/2026-12-28-start-kernels-before-reads/arm.sh NAME base|change straight,four,mid,long OUTDIR
```
