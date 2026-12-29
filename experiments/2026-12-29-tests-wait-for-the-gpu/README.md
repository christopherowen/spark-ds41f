# Tests that let go of memory while the GPU still reads or writes it

Base: `ae5f6e51511` (candidate-91 r15). Runs on dgx2, 29 December 2026, 01:17 to 01:36 UTC, image `spark-ds41f:exp-candidate-91-r12`, 64 KiB pages.
Other containers ran on the node all the time. "Load" is one more: matrix products and copies from two processes (`repeat.py`).

## Cause

- `test_gpu_shard_grammar.py` builds a runner for each rank and drops it after the step. Kernels read the sampling settings and the grammar's bitmask
  directly from the runner's pinned host buffers. PyTorch's host allocator hands a dropped buffer to the next runner at once, and its values then stand
  under a kernel that has not run yet.
- `test_prompt_memory.py` takes memory away from buffers whose fill is still queued: an illegal memory access. The engine waits for the GPU before
  both of its moves, so this is the test's fault as well.

An engine keeps its runner and these buffers as long as it runs.

## Runs

`test_refusals_inside_a_draft`, 18 cases a turn, `./repeat.sh NAME COMMIT cold|warm TURNS [load] [VARIANT]`:

| Code | Conditions | Failed |
| --- | --- | --- |
| `f0d1bb0ce24` (proven branch) | empty kernel cache | 2 of 36 |
| `f0d1bb0ce24` | no load | 0 of 360 |
| `f0d1bb0ce24` | load | 48 of 54 |
| `ae5f6e51511` (r15) | empty kernel cache; the load of another run beside it | 32 of 36 |
| `f0d1bb0ce24` | load, wait after a runner is set up | 48 of 54 |
| `f0d1bb0ce24` | load, wait before a runner is dropped | 0 of 54 |
| `f0d1bb0ce24` | load, no wait, but every runner is kept | 0 of 54 |
| `4f74fddee2c` (this change) | load | 0 of 216 |

The whole file beside the load failed 42 of 50 tests at `f0d1bb0ce24` and 21 of 50 at `ae5f6e51511`; all 50 pass with this change (two runs). The
variant with a wait after every kernel did not start (`ImportError`), and a first run beside the load ended without a result because its script was
changed while it ran.

`test_prompt_memory.py` had no illegal access any more. Two of its tests still failed in both runs (`test_a_dropped_buffer_frees_its_memory`,
`test_long_prompts_leave_no_memory_on_other_cpus`): they compare the free memory of the whole node and need a node without other containers. On the empty dgx4 the file passed,
12 of 12 (`5275374613e`, 02:16 UTC) and 14 of 14 (`9aada036532`, 02:47 UTC).

**A skip with a reason** (`e5db10e087c`, `exp/2026-12-29-memory-tests-beside-others`): if one of the four tests that compare the free memory fails, it watches that memory for two seconds. If it
moves by 8 MiB or more without the test, the test is skipped and says by how much; if not, it fails as before. Three runs on dgx1 beside three other containers: 12, 13 and 13 passed, 2, 1 and
1 skipped, with 653 to 1,932 MiB moved by others. So a skip there means: run the file alone. It does not mean that it passed.

## Change

- The tests wait for the GPU before a runner or a buffer goes.
- `prompt_memory.unmap_tails` waits by itself. The engine has already waited there, so the second wait finds nothing to do.

## Cluster shapes

- Acts on: the tests, on every shape. `unmap_tails` runs only with `prefill_memory_slots`, on one Spark.
- Measured on: no engine boot; the change to the served code is the one wait above.
- To test on the others: nothing.
