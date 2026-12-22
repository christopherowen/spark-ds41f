# Correct Engram rows with the tables in memory

- Base commit: `6e0558747e1` (candidate-88, image `r6`).
- Shapes: `tp6-switched`, `tp7-switched` and `tp8-switched`, the ones that keep the Engram tables in
  GPU memory (`engram_on_disk: false`).
- Status: **not built and not run on a GPU.** The unit tests below pass on a CPU.

Two bugs give wrong Engram rows on these shapes. Both leave finite values and raise no error.

## 1. A resumed prefill keeps the decode step's row count

A prefill of 4,096 tokens or more pauses between layer segments, and decode steps run in between.
Layer 14 starts a later segment and gets its saved n-gram hashes back. The row count beside them
still belonged to the last decode step, and the lookup writes zeros past it.

The repository's own resume code on stand-in tensors, 5,000 prefill rows:

| Decode rows between segments | Wrong layer 14 rows, before | After |
|---:|---:|---:|
| none | 0 | 0 |
| 1 | 4,999 | 0 |
| 16 | 4,984 | 0 |
| 96 | 4,904 | 0 |

Fix: `packages/spark_ds41/spark_ds41/model/model.py` resets the count with the hashes, as the disk path
does. Test: `test_resident_engram_rows_survive_a_decode_between_segments`.

## 2. A split gather can overwrite itself

These shapes add up whole table rows across the nodes. SparkNet's `all_gather_into` sends a large
result in chunks of up to half its arena. Unless the first chunk starts at 0 or at exactly half, the
next one lands on it, and a node that is ahead can overwrite rows another node is still copying out.
Steps this large are split:

| Shape | Prefill step above about |
|---|---:|
| `tp6-switched` | 13,000 tokens |
| `tp7-switched` | 2,100 tokens (7 does not divide most row counts, so every node's full copy is gathered) |
| `tp8-switched` | 17,000 tokens |

Fix: `sparknet/0006` limits a chunk to a quarter of the arena. Share of starting points at which blocks
overlap, from SparkNet's own allocator (3,320 cases on 4, 6, 7 and 8 nodes):

| Rule | A chunk on the chunk before | First chunk on the block before |
|---|---:|---:|
| Half the arena (now) | 36.9% | 23.1% |
| Half, always starting at 0 | 0% | 73.5% |
| A third | 0% | 3.4% |
| A quarter (this patch) | 0% | 0% |

An overlap is the opening for the race, not a wrong row each time: a node also has to run ahead. A
large gather takes about twice as many chunks. The time that costs has not been measured. The same
function serves large gathers on every multi-node shape, so check `tp4-ring` prefill too.

Not changed: `can_allgather_many` admits gathers of up to half the arena, and two of those in a row can
still overlap. Whether two that large ever follow each other in a step has not been checked.

## Build

`tp6-switched.json`, `tp7-switched.json`, `tp8-switched.json` and `tp4.json` are candidate-88's `r6` arms
with this folder's lock: the package with the first fix, and SparkNet with `0006`. Everything else is
`r6`.

```bash
CFG=experiments/2026-12-22-resident-engram-rows/tp8-switched.json
bin/spark --cluster-config "$CFG" build prepare
bin/spark --cluster-config "$CFG" build image --apply
```

## Checks to run

1. `pytest packages/spark_ds41/tests/models/test_deepseek_v4_1_layer_segments.py`. Run in the `r6` image
   without a GPU, with the device queries stubbed: 50 passed and 2 GPU tests were skipped. Without the
   fix, only the new test fails. Still to run with a GPU.
2. SparkNet `tests/test_direct_mesh.py`: 6 passed on a CPU, and the new test fails with the old limit.
   `tests/gpu/test_direct_mesh_4node.py` still has to run.
3. On `tp8-switched`, a fixed prompt of 5,000 tokens alone, then again while other streams decode. Both
   greedy outputs should be identical. On the base, the second should differ.
4. The same with a 32,000-token prompt, repeated, for the gather.
5. `tp4-ring` prefill at 32K and 128K against `r6`: no slower than the spread between boots.
