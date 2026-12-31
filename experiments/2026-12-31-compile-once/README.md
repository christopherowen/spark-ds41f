# Ranks with cold caches compile each kernel once between them

- **Date:** 2026-12-31
- **Base commit:** `180101ae` (candidate-92 revision 7)
- **Shape:** `tp4-ring`, `experiments/2026-12-29-candidate-92/tp4.json`
- **Status:** measured on four Sparks. Preparing kernels 220 to 222 s without, 113 s with. Two of the planned gates were replaced or not run, see *Quality and safety gates*.

## Hypothesis

On a cold start every rank compiles nearly the same kernels. If the four ranks divide them, preparing the kernels takes at least 60 s less, and every rank still loads only files of the cache key it computed itself.

## Intended delta

One variable: `TILELANG_SHARE_COMPILES`, `0` against unset, in the same image. It is not part of the prepare index's provenance, so both arms use the same index and the same cache keys.

| File | Change |
| --- | --- |
| `spark_ds41/tilelang/kernel_share.py` | new: claims, packing, installing |
| `spark_ds41/tilelang/prepare.py` | the compile pool claims a call before it submits it |
| `spark_ds41/worker/mixin.py` | on with the startup heartbeat's store; published files are deleted after the next rendezvous |
| `tests/kernels/test_kernel_share.py`, `config/release-tests.json` | the tests and their line in the gate |

How it works:

1. A rank claims a call with `store.add(...) == 1` just before it submits it to its compile pool. If another rank was first, it takes the next call.
2. When a claimed kernel is loaded, its rank publishes the cache entry (tar, gzip) in the store.
3. The other ranks unpack the entry beside its place in their own cache and rename it. Then they submit the call to their own compile process as before. That process traces the call, computes the key and looks it up.

What keeps the ranks' kernels right:

| Case | What happens |
| --- | --- |
| File locks | There are none. A claim lives in the store of one start, so a crash leaves no lock |
| Half-written entry | gzip's checksum is checked before unpacking; the entry appears by one rename |
| A rank dies | The others compile its calls after 60 s in which nothing finished or arrived. As before, the rendezvous then reports the dead rank |
| A compile fails | The rank releases its claims at once and falls back to threads as before |
| Caches not shared between nodes | The normal case: each rank fills its own cache |
| One cache directory for all ranks | The first rename wins and the entry stays |
| Another compiler or TileLang build on one node | Its key differs, so the sent files are not found and the kernel is compiled there |
| A kernel that depends on its rank unseen | The same: another key, compiled there, and counted in the log as "differed here" |

## Runs

All on x86 with Python 3.10, with stand-ins for Torch, vLLM and TileLang. No run is left out.

**Unit tests:** the 14 new cases passed in five rounds. The 11 tests of `test_prepare_memory_awareness.py` that the stand-ins allow passed.

**Four processes, first run: void.** Each rank was a real process with its own compile pool and a store over TCP. Every rank fell back to threads, so nothing was exchanged, although the script reported success. Python 3.10 has no `max_tasks_per_child`. The harness now leaves that argument out there and counts any fallback as a failure.

**Four processes, second run:** three rounds, no fallback, no half-written entry, and every surviving rank loaded the right kernels. Each rank has 84 calls, 80 of them common to all; the stall limit was 4 s instead of 60.

| Scenario | Different kernels | Compiles, three rounds |
| --- | ---: | --- |
| switched off | 96 | 336, 336, 336 |
| four cold ranks | 96 | 96, 96, 96 |
| the warm start after it | 0 | 0, 0, 0 |
| rank 2 killed while compiling | 92 | 105, 105, 105 |
| rank 1 killed while installing | 92 | 109, 110, 109 |
| rank 3 with another compiler | 176 | 204, 208, 216 |
| eight kernels depend on the rank unseen | 128 | 128, 128, 128 |
| one cache directory for all | 96 | 96, 96, 96 |
| the store dies | 96 | 312, 334, 332 |

Two unfavourable results:

- A rank that was killed can leave a staging directory `.peer-*` in its cache: in all three rounds when killed while installing, in one of three when killed while compiling. No lookup finds it, but only `cache clear` removes it.
- After a rank was killed, its next start compiled 67 to 83 kernels alone, because warm ranks send nothing.

**Simulated time**, not measured. The model is scaled to the 201 to 204 s that candidate-90 took for 674 kernels on `tp4-switched`; five draws a row, 30 rows.

| Ranks begin | Without | With | Mean saving of a row |
| --- | ---: | ---: | ---: |
| together | 202 to 203 s | 74 to 118 s | 85 to 124 s |
| 0, 5, 10 and 20 s apart | 222 to 223 s | 83 to 114 s | 111 to 135 s |

Assumed, not known: 0.1 to 1 s to trace a kernel, 5 or 15 s to start a pool, 40 or 100 kernels that differ by rank, 0.03 or 0.10 s to pack and 0.015 or 0.05 s to install, and no network time.

After a change of the Python sources with all kernels on disk, the model gives the same time with and without: 15, 37 or 63 s by trace time.

## Quality and safety gates

- Temperature-0 digests equal between the arms. Planned with `sonar_determinism.py --wide`; **not run**. Six fixed questions were compared instead: equal in all six starts.
- No "fell back to threads": held. That nothing compiled after preparation was not checked separately.
- Lowest `MemAvailable` at most 1 GiB below the `0` arm on any rank, and above the 5 GiB startup guard. Rank 0 holds what all ranks publish, limited to 256 MiB a rank. Held: at most 0.3 GiB lower than the `0` arm.

## Workloads

Two cold starts an arm, alternating `0`, shared, `0`, shared. Before each, with the engine stopped:

```sh
bin/spark --cluster-config <arm>.json cache clear --apply
bin/spark --cluster-config <arm>.json cluster start --empty-kv-cache --apply
```

Then one warm start an arm. After a shared cold start and a `0` cold start:

```sh
python3 scripts/sonar_determinism.py http://<head>:8000 --tokens 192 --long-lines 700 --wide
python3 scripts/sonar_determinism.py http://<head>:8000 --tokens 192 --long-lines 700 --wide --no-logprobs
```

What was run instead: the changed files mounted over revision 7's image, a new empty folder mounted as the JIT cache for each cold start, and the warm start on the folder of the cold start before it. The KV cache was empty. `MemAvailable` was read every 0.5 s on each node.

| Start | Preparing, slowest rank | API ready | From other ranks, of 684 calls | Differed | Published, all ranks | Lowest `MemAvailable`, ranks 0 to 3, MiB |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `0`, cold 1 | 220.3 s | 351 s | - | - | - | 8044, 10829, 10942, 11016 |
| shared, cold 1 | 112.5 s | 240 s | 498, 487, 484, 472 | 0 | 40.6 MiB | 8189, 10548, 10819, 10935 |
| `0`, cold 2 | 222.0 s | 351 s | - | - | - | 8301, 10732, 10717, 11003 |
| shared, cold 2 | 113.4 s | 236 s | 482, 487, 481, 491 | 0 | 40.6 MiB | 8420, 10817, 10948, 11055 |
| `0`, warm | 5.3 s | 83 s | - | - | - | 8159, 10455, 11250, 11124 |
| shared, warm | 5.1 s | 83 s | - | - | - | 8078, 10691, 11207, 10943 |

Six answers at temperature 0 were the same in all six starts. No rank fell back to threads.

### The kernels on disk

After every cold start each rank had 732 TileLang kernels, 687 of them under a key that all four ranks have. Their sources were compared on all ranks:

| | Same key, other source between the ranks |
| --- | ---: |
| `0`, cold 1 | 3 |
| shared, cold 1 | 0 |
| `0`, cold 2 | 3 |
| shared, cold 2 | 0 |

So the key does not fix the source completely, with or without this change. Over the four starts five kernels came out in two forms. In all five, two shared-memory buffers of equal use trade places (`workspace` and `workspace_1`, or `k_sum_shared` and `k_sum_shared_1`); nothing else differs. With the change every rank has the form of the rank that compiled it.

The cache folder is smaller with the change, 191 MB instead of 244 on rank 0. The difference is `cuda-binaries`, the compiler's own cache of intermediate files (237 and 252 entries instead of 729). Only `kernels` is sent. A rank that later has to compile a received kernel anew cannot reuse that intermediate file.

## Acceptance criteria

Both shared cold starts prepare at least 60 s faster than both `0` starts, the warm starts do not differ beyond their usual spread, and every gate above holds. Otherwise the change is dropped.

Result: 108 and 109 s less for preparing in the two pairs and 111 and 115 s less until the API is ready; warm starts equal.

## Not tested

- `sonar_determinism.py`, 64 KiB pages, the memory saver, and any rank failing on a real cluster; failures were only played with stand-ins.
- `test_prepare_memory_awareness.py` and the other test files that need Torch and vLLM, in the image.
- The message limit of TCPStore. Entries above 4 MiB packed are not sent, chosen from memory of an 8 MiB limit.
- A power loss just after an entry is installed. The files are not fsynced.

## Close records

- `2026-12-24-candidate-90`: more compile processes on each node. This divides the work between nodes and keeps that pool.
- `2026-11-21-boot-prepare-warm-index`: call signature to cache key on one node. The claims use the same signature.
- `2026-11-15-sink-wq-screen`: JIT caches copied between nodes by hand.
- `2026-10-17-r6u`: one cold rank took 282 s, all cold 283 s. One cold rank beside warm ones does not get faster here.
- `2026-12-29-compile-process-memory`: memory of a compile process; not changed here.

## Cluster shapes

- **Acts on:** every shape with two or more ranks, at a start with at least four missing kernels.
- **Measured on:** `tp4-ring`.
- **To test on the others:** a cold start on two and three Sparks.
