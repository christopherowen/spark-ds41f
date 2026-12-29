# Host memory that kernels read must not be aged

**Status: ready to merge into candidate-91; it needs a new image.** Base commit: `9f61dd05632` (candidate-91 r14). The candidate at `50d5ef3e3d9` (r17) is merged in on `exp/2026-12-29-locked-host-memory-r16`, which differs from it only by this change.

| Question | Answer |
|---|---|
| What is proven | On one node: kernels read wrong words from memory that is only registered, and none from locked memory (table below). The new code's own tests and SparkNet's CPU tests pass, except for the limit in the last row. Reading is as fast as before, 0 to 1% slower for scattered rows |
| What is not proven | No engine and no cluster has run it. Prompts, answers and first token on two or more Sparks are open (see "Cluster shapes") |
| What it needs | A new image. SparkNet and the package are both in it, and the r17 image has neither change. The profiles are left as the candidate has them, see "For the integrator". A start from this branch is refused until that is done, because the image has another package than the checkout |
| Which test fails | None that is known. One limit in SparkNet's simulation failed now and then on slow cores, with and without this change (see "The simulation that failed"); patch 0017 replaces it by a count that does not depend on the core |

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

Speed measured on dgx3 in the same work, GB/s: repeated reads that fit the L2 1,990 registered, 1,970 locked, 254 `cudaHostAlloc`; one pass over 256 MiB 167, 170, 261. The
lock costs nothing; `cudaHostAlloc` is faster only for memory that is read once.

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

r14 is built with the 14 patches of `experiments/2026-12-27-candidate-91/sparknet-r12/series`, not with the five of the root `upstreams.lock.json`. The two changes are
two patches after them, in `experiments/2026-12-27-candidate-91/sparknet-locked-host-memory/`: 0015 (`close()`) and 0016 (the locked memory). `changes/` holds the first drafts against
plain SparkNet 0.9.4; `tree.py` prepares the 14-patch tree. That tree equals the locked one (`d069462c32be`).

Since r11 the torch backend for CUDA groups (`sparknet/distributed/torch_backend.py`) also takes a DirectMesh region for each group. The engine's groups use Gloo; the
trainer uses the backend, in a container with the same flags. All of them take their memory from the one place.

## Other host memory in r14

- **Read by kernels:** everything in our package and the rest of SparkNet comes from `cudaHostAlloc`, which showed no wrong words. Not changed.
- **Registered, copies only:** the ring for saved conversations (`kv_offload/_kv_uring.c:1529`) and the weight loader's ring (`direct_io/_bounce.c:143`). The loader has no checksum. Copies from registered memory are not tested yet; if they fail, the loader's ring needs one `mlock` before line 143.
- **Copies from ordinary memory:** 0 wrong copies in about 9 million page faults with 1 MiB copies, so none of these is changed. Copies under 64 KiB are not tested yet. The places: `expert_slots/cache.py:5138`, `model/engram.py:437`, `worker/mixin.py:949, 957`, `direct_io/direct_loader.py:1091, 1120, 1144`, `direct_io/weight_transfer.py:67`, `model/lora.py:809, 813`, `kv_offload/sparse_pool.py:336, 339`, `spec_decode/dflash.py:433-457`, `sampling/thinking_budget.py:75-81`, `sampling/tilelang_inputs.py:432`, `tilelang/engram_hash.py:319`, `spec_decode/acceptance_estimator.py:277`, `model/dspark.py:769`.
- **Checkpoint files:** the loader reads with `O_DIRECT` and maps no weights, so the GPU reads no file.

## Has a start hung on file pages before?

Asked because a copy from file pages that were not mapped yet stopped a timing tool on dgx1 for good. Read from the starts recorded on this branch; logs that are only on
a node are not in it.

- 312 starts have a launch and a ready time. Launch to ready: median 110 s.
- 8 starts took 170 to 193 s. All lost the minute before the container was launched (+68 to +70 s instead of +2 to +13 s); the engine's own time was normal. What that
  step waited for is not recorded.
- 10 starts took 192 to 1,356 s after the launch: first boots of an image or of a changed set of kernels. Two of the ring boots logged thousands of new kernel files; on
  sp1 to sp8 the count reads 0 even then, so compiling is an inference there.
- The full engine logs show no silent gap of 25 s or more while loading, but for one of 65 s while the output head was packed.
- One real case: on 2026-10-15 a model test hung for 37 minutes in a copy from checkpoint pages (`experiments/2026-10-15-r6n`). vLLM patch 0147 has copied such pages
  to ordinary memory first since 2026-10-16.

## For the integrator

The branch leaves out everything that each new build writes anyway, so that it merges with every new tip of the candidate: the image's name, the package's label, and the SparkNet label in the profiles,
which is on the line below the package's. What it changes in `experiments/2026-12-27-candidate-91/`:

| File | Now |
|---|---|
| `sparknet-locked-host-memory/series` | includes `../sparknet-r12/series`, then 0015, 0016 and 0017 (0017 changes only a test) |
| `upstreams.lock.json`, `sources.sparknet` | that series, 17 patches, tree `1a74aef1ff11`, head `7af4d9de99a3` |
| `source-manifest.json`, `sparknet` | the same values, and `tree` and the text by hand |

To do after the merge, all in the commit of the next build:

1. The SparkNet label in the 12 profiles. Nothing else writes it, and with the old one every start of the new image is refused:
   `sed -i s/d069462c32beb17aef9c4e9435336cd219b5f257/1a74aef1ff113c746332d0c2a9833f4f11a7f36d/ experiments/2026-12-27-candidate-91/tp*.json`
2. The package's label in the lock and the profiles, as for every build. This branch adds a test to the package, so the label changes.
3. The image under a new tag, and `container.image` in the profiles.
4. If the SparkNet series changes again: `bin/spark --cluster-config experiments/2026-12-27-candidate-91/tp4.json build prepare --only sparknet --lock`. That command does not write `patch_count` in the
   lock, `tree` in the manifest, and the number of patches in both texts. They are right on this branch.

To take only 0015, stop at commit `e44b615f4cf`.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no: it has no exchange region. Only a trace file, with tracing on | - | nothing |
| Two | the exchange region of long prompts | the memory's speed and the tests, on one node | the pair: a prompt above 2,048 tokens against r14, answers and first token |
| Three | the same | the same | as two |
| Four | the same | the same | **the ring first:** boots without, with, with, without; prompts of about 3,000 and 20,000 tokens, answers and first token |
| Six and more | the same code | nothing | as four |

The expert-to-slot table of one and two Sparks is not part of this branch. It lies in `cudaHostAlloc` memory, which is safe. Locked memory for it was timed on
`exp/2026-12-28-kernel-limits-next`: about 10 us of a decode step, not built.

## Tests

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, with `tests.sh`:

| Test | Result |
|---|---|
| SparkNet's CPU tests, r14's tree | 125 passed |
| SparkNet's CPU tests, with both patches | 132 of 133 passed; the C simulation of the exchange has not passed in one piece, see below |
| That simulation in two parts, on the fast cores | every check passed, the last ones three times |
| `test_host_memory.py` and `test_direct_mesh.py` with an unlimited lock | 7 and 11 passed |
| 0015 alone: `test_direct_mesh.py` | 11 passed; its new test fails on r14's code, where the memory stays registered |
| `packages/spark_ds41/tests/test_host_memory_for_kernels.py` | 5 passed |

Speed of 256 MiB taken by the new code against memory that is only registered, on dgx1, three runs of eight rounds each (`runs/speed-*.txt`). Medians in GB/s:

| How a kernel reads | Registered (r14) | Locked and registered | Locked / registered, three runs | GPU memory |
|---|---:|---:|---|---:|
| One pass over 256 MiB | 161.6 | 161.6 | 1.003, 1.001, 1.000 | 238.7 |
| 4 MiB again and again | 489.3 | 494.0 | 1.016, 0.995, 1.003 | 488.5 |
| Scattered rows | 108.7 | 108.0 | 0.990, 0.996, 0.998 | 109.9 |

The lock costs nothing in the first two; scattered rows read 0.2 to 1.0% slower.

### The simulation that failed

`test_simulated_collectives_pass_under_sanitizers` compiles and runs C files that both patches leave alone; they are the same bytes in both trees. It passed on r14's tree.

- First run with the patches, beside nine other test runs: over its own limit of 600 s.
- Second run, alone: `mesh_idle_relay_cpu_test` stopped it. Four idle relays used 0.11 s of CPU time in 2 s, and 0.10 s are allowed.

Cause: the limit counts CPU seconds, and a Spark has ten fast and ten slow cores. The same check alone, 20 times on each (`idle-relays.sh`, `runs/idle-relays.txt`, r14's tree):

| Cores | CPU time, s | Over 0.10 s |
|---|---:|---:|
| ten slow (0-4, 10-14) | 0.067 to 0.181 | 18 of 20 |
| ten fast (5-9, 15-19) | 0.047 to 0.093 | 0 of 20 |
| any | 0.050 to 0.120 | 3 of 20 |

So the test fails now and then on every tree, depending on where Linux puts the relays. The relays do not misbehave. Patch 0017 repairs the check: it counts how often a relay looks
for work instead of its seconds. The runs below are from before it.

Third run, on the fast cores without CPU 0: it passed everything up to the check of the thread placement, which needs CPU 0. The checks from the idle relays to the end then passed
three times on the fast cores and CPU 0 (`last-checks.sh`). So with the patches every check has passed, but never all in one run. Run this file with
`--cpuset-cpus 0,5-9,15-19`.

What the tests found in the patches themselves, both repaired:

- Memory dropped without `close()` was unmapped while still registered. CUDA then refused the next buffer at that address (error 712). The memory now unregisters itself.
- The package test took `cudaHostAlloc` memory for memory that Linux never ages. On the nodes it is shared memory without the lock flag, or a device file for small and
  write-combined buffers. The test now accepts memory that is locked or that CUDA mapped. That CUDA's memory is safe rests on the 835 rounds above, not on a flag.
