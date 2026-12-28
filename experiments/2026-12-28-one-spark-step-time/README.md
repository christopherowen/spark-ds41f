# Where a decode step on one Spark spends its time, and what sorted memory gives it

**Status: rule written, not run yet.** Nothing in `packages/` changes.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages (`experiments/2026-12-27-candidate-91/tp1-4k.json`),
node `spark-0015`. The image is r7's with `spark_ds41` of this checkout mounted over it, which is all that r8 to r10 changed in it.

## Where the question comes from

The recordings of `exp/2026-12-28-draft-price-by-experts` (one request, 2,689 decode steps, 24 prompts) fit

    ms per step = 47.4 + 7.6 per live row + 1.12 per missing expert + 0.47 per layer without a missing expert     (R2 0.99)

With the averages of those steps, 2.95 live rows, 52.3 missing experts and 15.3 layers without one, that is 136 ms: 58.6 for the missing
experts and 77 for everything else.

## Part A: a GPU trace of decode steps

Of those 77 ms, how much is the GPU reading memory as fast as it can, how much is the GPU waiting for the host, and which kernels read
at less than 85% of the memory rate?

`trace.sh` starts the engine under `nsys` with 4,800 slots, because an earlier traced run ran out of memory, and records 2.5 s of
two answers. Fewer slots mean more missing experts than usual, so the time the GPU waits for the host is read from layers without a miss only.

## Part B: free memory sorted by DRAM half

`cluster start` has put free memory in order by DRAM half since `exp/2026-12-27-page-kind-sort`, which is part of the base. It was
measured on `tp4-ring`, `tp3-triangle` and `tp2-switched`, never on `tp1`. So this measures what the base already does, against a start without it.

One variable: whether `spark_ds41f/free_memory.py` runs after the clean-up. Both arms shuffle free memory first, as a node in use would
have it, and run the same clean-up (`arm.sh`; `host.defragment_before_start` is off in the profile so that the start does not do it again).

```sh
experiments/2026-12-28-one-spark-step-time/arm.sh mixed-1 mixed c1,c4,long OUTDIR     # then halves-1, halves-2, mixed-2
```

Rule, written before the runs. The sort stays on `tp1` if

- decode with one request, prose and code together, gains at least 2% on the mean of both boots,
- no group is slower by more than the two `mixed` boots differ,
- the 25K-token prompts do not take more than 1% longer, and
- all answers are the same in the four boots.
