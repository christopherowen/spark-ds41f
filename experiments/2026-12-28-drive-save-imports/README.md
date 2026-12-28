# A save of the Python drive engine imports packages on its own thread

- **Date:** 2026-12-28
- **Status:** cause read from the code, fix and test written, nothing has run yet
- **Base commit:** `9f61dd05632` (`exp/2026-12-27-candidate-91`, r14)
- **One variable:** `_default_expert_io_busy` and `_default_cotenant_active` (`kv_offload/worker.py`) look at the two packages only if something has imported them

## What was seen

`test_blocks_come_back_as_they_were` of `exp/2026-12-28-shared-kv-blocks` took 235.85 s on dgx1 at 21:39 UTC instead of a fraction of a second, and then passed. The main thread polled without a pause
and used 207 s of processor time in the first 208 s; the whole process had used 210 s. A debug script was attached to the process seconds before the test ended, so that run alone does not say whether
it would have ended by itself. `sar -B` shows no flood of page faults on the node in the ten minutes that end at 21:40 (6,756 a second).

## The cause, as the code reads

The Python engine (`_PortableRingEngine`) writes a save on a pool thread. Before each write it asks whether experts or Engram rows are being read, and both questions began with an import of
`spark_ds41.expert_slots.cache` and `spark_ds41.engram_rows.rows`. If nothing had imported them yet, the whole import ran on the pool thread. An import gives up the interpreter's lock at every file it touches. A
main thread that polls without a pause gives the lock back only when it is asked to, after a switch interval of 5 ms. So the import takes about 5 ms for each of its file calls: 236 s would be about
47,000 of them. This is a guess until `spin.py` has run.

In the other groups of tests something else had imported the packages first. The drive tests ran in a process of their own for the first time.

## Can a server meet it?

Read, not run:

- A server's KV pool is on the GPU, and then the engine is always the native one (`_kv_uring.c`); a native engine that cannot be built is an error, not a reason to take the Python one.
- The native engine's thread is C and never takes the interpreter's lock. The two questions are asked on the caller's thread when the engine is made and before each save, and the engine's thread reads two flags instead.
- No completion can be lost there: a job's completion record is allocated when the job is accepted, it is handed over under the mutex, and `wait_jobs` looks at its condition again under the same
  mutex after every wake-up, without the interpreter's lock. A save that has to give way to reads writes at least one block every 50 ms.
- What it does wait for without a limit is the GPU: the stream that wrote the blocks, and its own copies. If the GPU stands still, so does the save, as everything else does.

## The fix

A package that nobody imported has no reads under way, so the questions look into `sys.modules` and import nothing. If the packages are there the answers are the same as before.
`tests/v1/worker/test_drive_save_imports.py` makes a save in a fresh process and fails if that imported one of them.

## The run, written before it

`run.sh IMAGE OUT 9f61dd05632 FIX` on one node without a GPU, about five minutes. What has to come out if the cause is right:

| Case, code before the fix | Expected |
|---|---|
| `plain`, `again`: the caller polls without a pause | minutes, ends by itself, and every stack of the save's thread is inside an import |
| `short`: the same with a switch interval of 0.5 ms | about a tenth |
| `imported`: both packages imported before the save | well under a second |
| `paused`: the caller sleeps 1 ms between polls | the seconds an import takes |
| the fix, `plain` | well under a second, no module imported |
| the new test | fails before the fix, passes with it |

If `plain` is fast, or `short` is as slow as `plain`, the cause is another one.
