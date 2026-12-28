# Start without reading the prepared experts

**Status: tests pass and two boots are measured. Keep. Not promoted.** Base commit: `0bf3e1ad14b` (`exp/2026-12-27-candidate-91`, r3).

On one Spark every start read the whole checkpoint, 300 GB, although the prepared files of all 40 layers were already on the drive. The load compared four experts a layer with the file and dropped the rest.

**The one variable:** before the main load, the engine now checks all 40 prepared files. It reads only the four compared experts of each layer (experts 0 and 1, the last one and a random one), prepares them on the GPU and compares them with the file, as the load did before. If all 40 files pass, the checkpoint's experts are left unread. If any file is missing, belongs to another checkpoint or differs, none is used: the normal load runs, reads everything and rebuilds what is bad. The random expert is drawn once a start, so a file that fails here meets the same comparison in the normal load.

Nothing changes on two and more Sparks unless they offload experts, nor in the engine once it runs.

## Tests

On one Spark, in the r1 image, one container per file: 26 test files of the loader, the expert slots, the MoE kernels and the quantization: 950 passed, 18 skipped, none failed. New: `tests/kernels/moe/test_expert_start_without_reading.py` (first start, second start, a changed byte, the drawn expert, a missing file, another checkpoint, a missing tensor name) and `test_a_model_with_prepared_experts_leaves_their_tensors_unread` in `tests/model_executor/model_loader/test_direct_loader.py`.

## Boots

`skip.json` against `base.json` in `experiments/2026-12-27-one-spark-limits` (its `block.sh` holds the commands), on sp5, a Spaceport node with 4 KiB pages. "Start" is the whole `cluster start`, from the command to the ready engine. `copy30` differs from the base only in a setting of the running engine, so its starts count here as well.

| Boot | Kernels compiled at the start | Start | Weights | Draft model's weights |
| --- | --- | ---: | ---: | ---: |
| `base-1` | all | 183.1 s | 56.8 s | 2.1 s |
| `skip-1` | all | 147.2 s | 14.0 s | 1.2 s |
| `copy30-1` | 36 | 160.0 s | | |
| `copy30-2` | none | 140.3 s | | |
| `base-2` | none | 139.1 s | 56.2 s | 2.2 s |
| `skip-2` | none | **94.3 s** | 12.6 s | 1.0 s |

With warm kernels a start takes 45 s less, a third. The load reads 13.8 GB in place of 299.6 GB.

The engine that then runs is the same: all 12 answers of the boots (four each of the warm-up, prose and code, at temperature 0) equal the base's, alone and with four requests at once. Speeds, tok/s:

| | `base-1`, `base-2` | `skip-1`, `skip-2` |
| --- | ---: | ---: |
| prose, 1 stream | 16.93, 16.85 | 17.09, 17.10 |
| code, 1 stream | 21.03, 21.14 | 21.24, 21.29 |
| prose, 4 streams | 25.20, 25.34 | 26.02, 25.77 |
| code, 4 streams | 26.37, 25.95 | 28.76, 28.56 |

The differences are not a gain of this change. The base boots copied long texts before these groups and the skip boots did not, which leaves other experts in memory.

## Open

About 11 of the 12.6 s go to the check of the 40 layers, 0.28 s a layer, although it reads only about 3 GB. `start-marks.json` in `experiments/2026-12-27-one-spark-limits` profiles it.
