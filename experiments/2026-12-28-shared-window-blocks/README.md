# Shared window blocks alone, without the ends on the drive

- **Date:** 2026-12-28
- **Status:** held in reserve for `exp/2026-12-28-shared-kv-blocks-no-memory`, in case saving the ends of finished requests on the drive has to wait. Neither the tests nor the simulation have run on this branch
- **Base commit:** `f952a8872d0` (`exp/2026-12-28-one-spark-gains-no-memory`)
- **One variable:** the groups of window layers take turns with one set of blocks (`model/shared_window.py`). No code that reads or writes the drive changes

## What it does and what it costs

The change is step 1 of `experiments/2026-12-28-shared-kv-blocks`. One request at the full context then runs in 5,040 blocks of the KV pool instead of 12,076.

A pool of 5,040 blocks keeps fewer ended conversations. An earlier simulation (`exp/2026-12-28-kv-memory-for-experts`) had this: of 60 next turns with 60 other conversations in between, 46 go on from
memory today and none with 5,040 blocks; with 20 in between, all 60 do in both cases.

So the size of the pool is a choice here: each 80 blocks fewer are one expert slot more. `keep.py` runs the same simulation for pools between the two, and for the unchanged pool, which keeps more
conversations than today and gives no slot. The size to take is the smallest that loses no next turn that goes on today.

```bash
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41:/b:/opt/spark-ds41f/candidate/vllm -v $PWD/scripts/release_tests:/b:ro \
    -v $PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro -v $PWD/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro \
    -v $PWD/experiments/2026-12-28-shared-window-blocks/keep.py:/keep.py:ro -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 spark-ds41f:exp-candidate-91-r12 /keep.py
```
