# What sorted free memory gives one Spark

**Status: rule and scripts written, not run yet.** Nothing in `packages/` or `spark_ds41f/` changes.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`, 5,472 expert slots in GPU memory). Node: `spark-0013`. Image: r6's, with
`spark_ds41` of this checkout mounted over it, which is all that r7 to r10 changed in it.

## Question

`cluster start` hands free memory out one 64 GiB half of the DRAM after the other since
`experiments/2026-12-27-page-kind-sort`, which is part of the base. It was timed on `tp4-ring`, `tp3-triangle` and
`tp2-switched`, not on one Spark. There the engine takes about 110 GiB, so its memory must span both halves whatever the
order is, and since 2026-12-26 the slots are GPU memory, which has the larger gain in the memory timings.

1. Does a normal `cluster start` on one Spark sort, and do the big pools still lie in order when the engine serves?
2. What does the order give, and does it cost anything?

## The one variable

Whether `spark_ds41f/free_memory.py` runs after the clean-up and before the engine starts. Both arms shuffle free memory
first, as a node in use may have it, and run the same clean-up.

## Commands

On the node, in a clean checkout of this branch:

```sh
export EXPERTS=DIRECTORY_OF_layer_NNN.bin
experiments/2026-12-28-sorted-memory-one-spark/arm.sh normal normal OUTDIR        # cluster start as it is, no timing
experiments/2026-12-28-sorted-memory-one-spark/arm.sh without-1 without OUTDIR    # then with-1, with-2, without-2
python3 experiments/2026-12-28-sorted-memory-one-spark/compare.py OUTDIR
```

- `client.py`: eight prose and eight code prompts one at a time, two groups of four of each at once, two prompts of about 25K
  tokens and two of about 100K. Temperature 0, the same order in every boot. Decode speed is counted from the first token.
- `where_experts.c`, after the client: compares the first 16 bytes of every 64 KiB of RAM (`/proc/kcore`, read only) with the
  first 16 bytes of every MiB of the experts in the prepared files. So it finds the physical address of the slots without a
  change to the engine. `where_table.py` sums it up.

## Rule, written before the runs

- A gain counts if both boots with the sort beat both boots without it.
- The sort stays on by default if decode with one request is not slower (both boots with it slower than both without),
  and the first token of the long prompts comes not more than 1% later on the means.
- All answers must be the same in the four boots.

It already is the default, so the runs say what it gives and whether it costs anything here.
