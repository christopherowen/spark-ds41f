# Shared window blocks alone, without the ends on the drive

- **Date:** 2026-12-28
- **Status:** held in reserve for `exp/2026-12-28-shared-kv-blocks-no-memory`, in case saving the ends of finished requests on the drive has to wait. The unit tests pass and the simulation has run; no server was started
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

## Results

dgx2, 2026-12-28 22:30 to 22:32 UTC. Unit tests: 391 passed, 1 skipped. The simulation (`results/dgx2/keep.txt`), of 60 next turns how many go on from memory:

| Pool | Expert slots | 10 others in between | 20 | 40 | 60 | 80 | 120 | 5 others, then a prompt of 100,000 tokens | 20 others, then that prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12,076 blocks, before the change | 0 | 60 | 60 | 60 | 46 | 33 | 0 | 3 | 2 |
| 5,040 | +88 | 60 | 60 | 17 | 0 | 0 | 0 | 3 | 2 |
| 6,000 | +76 | 60 | 60 | 32 | 2 | 0 | 0 | 4 | 3 |
| 7,000 | +63 | 60 | 60 | 60 | 15 | 0 | 0 | 5 | 4 |
| 8,000 | +51 | 60 | 60 | 60 | 29 | 0 | 0 | 60 | 4 |
| 9,000 | +38 | 60 | 60 | 60 | 45 | 14 | 0 | 60 | 5 |
| 12,076 | 0 | 60 | 60 | 60 | 46 | 32 | 0 | 60 | 8 |

- No smaller pool keeps every next turn that goes on today. 9,000 blocks lose 1 of 46 with 60 others in between and 19 of 33 with 80.
- From 8,000 blocks on, a prompt of 100,000 tokens no longer pushes out a conversation that had only 5 others behind it: 60 of 60 go on instead of 3.

These are the counts of a simulation with one made-up order of requests, not of a server.
