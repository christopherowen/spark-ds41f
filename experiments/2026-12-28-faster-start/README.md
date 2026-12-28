# A faster start on one Spark

**Status: built, not measured.** Base commit: `b4cd13b7a3b` (`exp/2026-12-28-start-check-copy`, on candidate-91 r5). Shape: `tp1`.

## Where a warm start spends its time

`copy-2` of `experiments/2026-12-28-start-check-copy`: 86.6 s on a node with 4 KB pages, kernels ready.

| Part | Seconds |
| --- | ---: |
| checks before anything is touched, among them the doctor twice, one after the other | 16.4 |
| old engine's guard, memory put in order, container started, vLLM imported | 12 to 13 |
| configuration and the engine process | 10.5 |
| the model without weights | 7.5 |
| the prepared experts' check and the other weights | 5.7 |
| the draft model | 2.5 |
| **memory for the expert slots, and the first 4,800 experts read into them (82 GB)** | **10.8** |
| kernels, prefetch plans, workspaces | 11 |
| CUDA graphs | 6 |
| server | 3 |

## The changes

1. **The first experts are read beside other work, until a request comes** (`expert_slots/cache.py`). `finalize_allocation` gives every first expert its slot as before and then hands the reads to a thread with a reader of its own, each layer's most used experts first. Whatever uses the slots or the staging ends the fill after the batch it is reading (64 experts, about 1 GB), and the experts not yet read give their slots up (`pause_first_fill`). A step of the start itself or graph capture only pauses it: it goes on when the start is over (`resume_first_fill`). A request ends it for good, because the request's own experts are the better guess, and they go into the free slots. It applies wherever experts are offloaded (`tp1` and `tp2-*`).
2. **The checks before a start run beside each other** (`spark_ds41f/cluster.py`): this checkout's, the kernels' and the nodes', and on each node the doctor beside the other questions. The findings and their order are the same, and every one of them still comes before the start touches a node.

The two act on different parts of a start, and `start.txt` and the engine's log time each part, so one pair of boots measures both.

## Commands

```
experiments/2026-12-28-faster-start/arm.sh NAME start warm,c1 OUTDIR
```

The base arm is the same profile at the commit before the changes. `SONAR` names a Sonar checkout. `start.txt` has the time of every line.
