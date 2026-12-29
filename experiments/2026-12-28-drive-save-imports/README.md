# A save of the Python drive engine imports packages on its own thread

- **Date:** 2026-12-28
- **Status:** cause proven and fixed; unit tests and the native engine alone, no server was started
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
47,000 of them. `spin.py` counted 66,851 waits of 4.03 ms (below).

In the other groups of tests something else had imported the packages first. The drive tests ran in a process of their own for the first time.

## Can a server meet it?

Read from the code; the native engine's part also by a run (below):

- A server's KV pool is on the GPU, and then the engine is always the native one (`_kv_uring.c`); a native engine that cannot be built is an error, not a reason to take the Python one.
- The native engine's thread is C and never takes the interpreter's lock. The two questions are asked on the caller's thread when the engine is made and before each save, and the engine's thread reads two flags instead.
- No completion can be lost there: a job's completion record is allocated when the job is accepted, it is handed over under the mutex, and `wait_jobs` looks at its condition again under the same
  mutex after every wake-up, without the interpreter's lock. A save that has to give way to reads writes at least one block every 50 ms.
- What it does wait for without a limit is the GPU: the stream that wrote the blocks, and its own copies. If the GPU stands still, so does the save, as everything else does.

## Where else

- The package starts seven more threads in Python (writing expert files, the first fill of the expert slots, idle reads, the record of saved slots, the check of the display memory, two watchers, the
  start's heartbeat). Three of them import one small module when they begin (`worker/cpu_affinity.py`: `expert_slots/cache.py` `_worker_loop`, `worker/display_carveout.py` `_run`, `worker/mixin.py`
  `_watch_loop`).
- 734 imports stand inside functions, many of them on the path of a step. Which of them the first requests run was measured on 2026-12-28 in the four one-Spark boots of
  `exp/2026-12-28-shared-kv-blocks-no-memory`, which log every import: after the server was ready 7 modules were imported, 5.8 to 7.2 ms together, six of them with the first request and `zmq.utils.garbage`
  after about 465 s. None is imported by the save path.

## The fix

A package that nobody imported has no reads under way, so the questions look into `sys.modules` and import nothing. If the packages are there the answers are the same as before.
`tests/v1/worker/test_drive_save_imports.py` makes a save in a fresh process and fails if that imported one of them.

## The run, written before it

`run.sh IMAGE OUT 9f61dd05632 FIX READ_FILE` on one node, about seven minutes. What has to come out if the cause is right:

| Case, code before the fix | Expected |
|---|---|
| `plain`, `again`: the caller polls without a pause | minutes, ends by itself, and every stack of the save's thread is inside an import |
| `short`: the same with a switch interval of 0.5 ms | about a tenth |
| `imported`: both packages imported before the save | well under a second |
| `paused`: the caller sleeps 1 ms between polls | the seconds an import takes |
| the fix, `plain` | well under a second, no module imported |
| the new test | fails before the fix, passes with it |

The native engine (`native.py`, code before the fix): every save and load ends and every block comes back as it was, alone in a few milliseconds, and also while its flag says that experts are read. With
the flag set all the time a save has to give way for at most 50 ms before each block it writes, so at most 32 x 50 ms = 1.6 s.

If `plain` is fast, or `short` is as slow as `plain`, the cause is another one.

## What came out

dgx2 (`7.0.0-1027-nvidia-64k`), 2026-12-28 22:29 to 22:35 UTC, image `exp-candidate-91-r12` with the `spark_ds41` of each commit over it. `results/dgx2/`.

| Case, code before the fix | Save done after | Waits of the save's thread | Modules it imported |
|---|---:|---:|---:|
| `plain` | 269.1 s | 66,851 of 4.03 ms | 902 |
| `again` | 271.6 s | 63,947 of 4.25 ms | 902 |
| `short` | 15.9 s | 31,973 of 0.50 ms | 902 |
| `imported` | 0.161 s | 41 of 3.94 ms | 1 |
| `paused` | 0.383 s | 168 of 2.28 ms | 902 |
| **the fix**, `plain` | **0.016 s** | 6 of 2.68 ms | 0 |

- Both long runs ended by themselves. In all 107 samples of their stacks the save's thread stands inside an import.
- The new test fails before the fix and passes with it.
- `test_blocks_come_back_as_they_were` took 224 s again on dgx2, in a process that nothing was attached to, with the code before the fix. So the debug script on dgx1 had not ended the first run.
- `short` took a seventeenth, not a tenth: the thread also waited half as often. The other cases came out as written before.

The six cases ran beside each other and beside the unit tests, so their times are not exact. In the first run `spin.py` was an empty file, because `run.sh` took it from the commit of the fix, which is older;
the six cases ran a second time with the file of the checkout, and `run.sh` now does the same. `run.sh` itself has not run again since.

**The native engine** (code before the fix, no other work on the node, both packages imported by the engine itself when it is made, in 0.4 s): 96 rounds of 32 blocks, none came back wrong, all ended.

| Reads of another process | Save, median and longest | Load, median and longest |
|---|---:|---:|
| none | 0.8 and 2.5 ms | 0.7 and 1.0 ms |
| 11.4 GiB/s, the flag for them going on and off | 1.2 and 2.4 ms | 0.9 and 1.2 ms |
| 7.6 GiB/s, the flag always on | 1,604 and 1,608 ms | 1.0 and 1.2 ms |

The flag and the reads are simulated; no expert pool ran.

## Cluster shapes

- **Acts on:** the Python drive engine only, which the tests use. Every served shape uses the native engine, and there the two questions give the same answers as before.
- **Measured on:** one Spark (the native engine alone, and the four boots above).
- **To test on the others:** nothing of its own.

## Conclusion

The fault was in the code before the ends of conversations were kept on the drive: a question about reads that imported 902 modules on a thread that has to share the interpreter's lock. It costs minutes in
tests that use the Python engine in a fresh process. A server uses the native engine and does not meet it.
