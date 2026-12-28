# Host memory that kernels read must not be aged

**Status: repair written, not built or run yet.** Base commit: `9f61dd05632` (candidate-91 r14).

**One variable:** how SparkNet takes the host memory that kernels read: private memory registered with CUDA (r14), or the same memory locked with `mlock` first.

## The fault

SparkNet's DirectMesh keeps the exchange region of a prompt (192 to 800 MB, `sparknet/oneshot/mesh.py:293`) in private `mmap` memory registered with `cudaHostRegister`. Kernels read the other nodes' hidden states there. The GPU reads this memory through the host's page tables, so its L2 caches it.

Linux clears the accessed bits of such pages when it ages them. The GPU's next read is then a fault, and a kernel can get wrong words. Measured on dgx3 with 256 MiB taken as SparkNet takes it (test and runs: `experiments/2026-12-28-one-spark-gains/` on `exp/2026-12-28-one-spark-gains-64k`):

| Memory | Condition | Wrong rounds |
|---|---|---:|
| registered | left alone | 0 of 756 |
| registered | accessed bits cleared by hand | 34 of 200 |
| registered | Linux's own ageing, container with swap | 7 of 1,424 |
| registered | same pressure, second run | 66 of 7,215 |
| locked, then registered | same pressure, second run | 0 of 6,194 |
| `cudaHostAlloc` | accessed bits cleared by hand | 0 of 835 |

The likely cause is in NVIDIA's driver. After a read fault `uvm_ats_faults.c` (580.196.07, line 564) flushes the GPU's TLB only where the host has 4 KiB pages; its comment expects the GPU to fetch the entry again with larger pages. The nodes have 64 KiB pages.

## Where it has been in use

- SparkNet has the region in registered memory since 0.9.3 (17 December 2026).
- First release: `spark-ds41f-1221` (SparkNet 0.9.4), on every shape with two or more Sparks. The public pre-releases candidate-89 and candidate-90 have it too. 1214 and the `candidate-87` tag have SparkNet 0.6.0, without it.

## How exposed serving has been

By the Linux 7.0 source, not by a run: our engine containers were not exposed to this ageing.

- `docker_run_args` sets `--memory=112g --memory-swap=112g` for every shape, in 1214, 1221, candidate-89, candidate-90 and r14. That allows no swap; containers of this kind on the nodes show `memory.swap.max` = 0.
- `get_swappiness` (`mm/vmscan.c:2730`) returns 0 for a container that may not swap, and `should_skip_vma` (`:3325`) then skips anonymous memory. The nodes have one memory node, so moving pages to another one does not apply either.
- The test containers above did allow swap.
- Exposed is whoever starts the image with other memory flags, for example without `--memory-swap`.

So the lock removes a dependence on a container flag. It does not explain a wrong answer from an engine started with our flags.

## Change

- `sparknet/oneshot/host_memory.py` is the one place that takes host memory for kernels: map, set to 0, lock, check the lock in `/proc/self/smaps`, register. Without the lock or the registration the start stops with the reason. There is no fallback to `cudaHostAlloc`, which the GPU's L2 does not cache.
- DirectMesh's region and the trace file (a `/dev/shm` file, only with tracing on) use it.
- `DirectMesh.close()` now also releases the region when the setup fails; before, it returned early.
- Locked memory is unlimited in the container for every shape (`--ulimit=memlock=-1:-1`, `--cap-add=IPC_LOCK`).

`held/sparknet-locked-host-memory.diff` is against SparkNet `6838c9b796f3`. It becomes patch 0006 of `experiments/2026-12-18-tilelang-prefill/sparknet/series` once a node has applied it on the five patches.

## Other host memory in r14

- **Read by kernels:** everything in our package and the rest of SparkNet comes from `cudaHostAlloc`, which showed no wrong words. Not changed.
- **Registered, copies only:** the ring for saved conversations (`kv_offload/_kv_uring.c:1529`) and the weight loader's ring (`direct_io/_bounce.c:143`). The loader has no checksum. Copies from registered memory are not tested yet.
- **Copies from ordinary memory:** 0 wrong copies in about 9 million page faults with 1 MiB copies, so none of these is changed. Copies under 64 KiB are not tested yet. The places: `expert_slots/cache.py:5138`, `model/engram.py:437`, `worker/mixin.py:949, 957`, `direct_io/direct_loader.py:1091, 1120, 1144`, `direct_io/weight_transfer.py:67`, `model/lora.py:809, 813`, `kv_offload/sparse_pool.py:336, 339`, `spec_decode/dflash.py:433-457`, `sampling/thinking_budget.py:75-81`, `sampling/tilelang_inputs.py:432`, `tilelang/engram_hash.py:319`, `spec_decode/acceptance_estimator.py:277`, `model/dspark.py:769`.
- **Checkpoint files:** the loader reads with `O_DIRECT` and maps no weights, so the GPU reads no file.

## Tests

- `tests/test_host_memory.py` (SparkNet): the range is locked when it is registered, a failed lock or registration stops, only one file registers memory.
- `tests/gpu/test_host_memory_speed.py` (SparkNet): one pass, repeated and scattered reads, against registered memory without the lock.
- `packages/spark_ds41/tests/test_host_memory_for_kernels.py`: every way our package takes host memory for kernels gives memory that Linux does not age; a new place that registers memory fails the test.

None of them has run yet.
