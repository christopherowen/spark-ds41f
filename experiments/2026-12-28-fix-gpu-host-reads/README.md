# Host memory that kernels read must not be aged

**Status: ready for the candidate. An engine on two Sparks has run three boots with it and one without: the same answers, and no cost beyond 0.4% in decode. Three and four Sparks have not run it.** It needs a new image. Base commit: `9f61dd05632`
(candidate-91 r14). This branch, `exp/2026-12-29-locked-host-memory-r16`, has the candidate at `50d5ef3e3d9` (r17) merged in and differs from it only by this change.

| Question | Answer | On which code |
|---|---|---|
| Is the fault real, and does the lock stop it? | Kernels read wrong words from memory that is only registered, and none from locked memory (table below) | a test program on one node, no engine |
| Do the tests pass? | The new code's own tests and all 133 of SparkNet's CPU tests, in the built image. One limit in SparkNet's simulation failed now and then on slow cores, with and without this change; patch 0017 repairs it (see "The simulation that failed") | r15 with this change, `5a3b86bea1e` |
| Does an engine start and serve with it? | Yes, on two Sparks, three boots: no error and no hang, 109 of 109 answers the same in all three and in the boot without it, the memory really locked on both nodes, no memory used up by the prompts (see "Two Sparks") | r15 with this change, image `spark-ds41f:exp-candidate-91-r15-locked` |
| What does it cost? | Reading is as fast as before, 0 to 1% slower for scattered rows. On two Sparks the first token is level, and decode is 0.2 to 0.6% behind the one boot without the lock; the boots with it differ by 0.1 to 0.7% | a test program on one node; four boots on r15's code (see "With and without the lock") |
| What is open? | Any run on three or four Sparks, and any run on r18's code | SparkNet is the same there, tree `1a74aef1ff11`; vLLM and our package differ from r15 |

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
two patches after them, in `experiments/2026-12-27-candidate-91/sparknet-locked-host-memory/`: 0015 (`close()`) and 0016 (the locked memory). A third, 0017, changes only a test. `changes/` holds the first drafts against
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

1. `bin/spark --cluster-config experiments/2026-12-27-candidate-91/tp4.json build prepare --only sparknet --lock` writes both labels, SparkNet's and the package's, into the lock and all 12 profiles. Run
   on this branch on 29 December: it prepared the 17 patches to the tree `1a74aef1ff11` and changed nothing else. With the old SparkNet label every start of the new image would be refused.
2. The image under a new tag, and `container.image` in the profiles.

The command does not write `patch_count` in the lock, `tree` in the manifest, and the number of patches in both texts. They are right on this branch, and only another change of the series changes them.

To take only 0015, stop at commit `e44b615f4cf`.

## The image

`spark-ds41f:exp-candidate-91-r15-locked`, ID `sha256:aceac8a38dfca37eef334df892b2d8db85545999cb7c6f442f45c708b53f7037`, built on dgx2 from `5a3b86bea1e` (candidate-91 r15 with this change, on `exp/2026-12-28-fix-gpu-host-reads`) in 1,004 s with five compile
jobs beside other work; the least memory available was 56.2 GiB. The build's own checks passed: GPU, TileLang, SparkNet, `torch.distributed`.

Tests inside it (`image-tests.sh`, `runs/image-tests/`), 28 and 29 December:

| Test | Result |
|---|---|
| SparkNet and the package in the image against the sources | the same files |
| Exchange region of 64 MiB (`region.py`) | locked; released after a failed setup |
| The same in the r12 image, which has the fault | not locked; still registered after a failed setup |
| SparkNet's memory and mesh tests | 18 passed |
| `test_host_memory_for_kernels.py`, `test_prompt_memory.py` | 16 passed |
| All of SparkNet's CPU tests, twelve cores, with the whole simulation | 133 passed in 270 s |

`memory-old.txt` proves nothing about the fault: the r12 image fails there because it lacks the new module.

## Two Sparks

Two boots on dgx1 and dgx2 on 29 December 2026, 03:50 to 04:10 UTC, with this image. They were the first runs of the two-Spark window, which reported these numbers; its records are in `~/two-spark-out/base-1` and `base-2` on dgx1 and are committed after
the window.

| | Result |
|---|---|
| Starts | two of two on both nodes: the first compiled 250 kernels and was ready after 139 s, the second after about a minute |
| Errors and hangs | none in 218 requests, nor in 46 prompts of rising length up to 6,000 tokens. Longest wait for a first token: 19.3 s, a prompt of 100,000 tokens |
| Lowest free memory, start included | dgx1 6.42 and 6.99 GiB, dgx2 8.41 and 8.91 GiB |
| Answers at temperature 0 | 109 of 109 the same in both boots; four questions asked again at the end of each boot had the same answers |
| Really locked | 342,294,528 bytes on each node in both boots, in 7 mappings: one of 335,609,856, two of 3,211,264, four small ones |
| Memory before and after the prompts of rising length | 7.42 GiB on dgx1 and 9.37 GiB on dgx2, the same before and after |
| Decode between the two boots | 0.1 to 0.7% apart |
| Pinned for the network card and the drive (Linux's `VmPin`) | 1,238,892,544 bytes; 1,239,023,616 on dgx2 in the first boot. Linux does not list what CUDA registers. That the memory is registered follows only from the starts: the engine does not start if a registration of memory that kernels read fails |

So the lock holds in an engine and does not get in the way of a start.

### With and without the lock

A third boot with the lock (`base-3`) and one without (`no-lock-1`, 05:23 to 05:31 UTC), same nodes, package `5a3b86bea1e` and settings. Without the lock the engine ran in `spark-ds41f:exp-candidate-91-r12`, whose
SparkNet has the 14 patches of the candidate; vLLM and TileLang are the same trees in both images. In that boot 6,684,672 bytes were locked on each node: the region of 335,609,856 bytes was only registered.

| tok/s | With the lock, three boots | Without, one boot | Without, against the mean with it |
|---|---:|---:|---:|
| One request, prose | 41.65, 41.73, 41.80 | 41.86 | +0.3% |
| One request, code | 58.21, 58.61, 58.61 | 58.74 | +0.4% |
| Four, prose | 76.10, 76.05, 75.85 | 76.31 | +0.4% |
| Four, code | 98.95, 99.49, 99.47 | 99.58 | +0.3% |
| Eight | 102.87, 103.14, 103.19 | 103.65 | +0.6% |
| Two copies beside two answers | 137.21, 137.77, 137.41 | 137.96 | +0.4% |
| Asked again, prose | 42.18, 42.35, 42.33 | 42.37 | +0.2% |
| Asked again, code | 55.39, 55.41, 55.38 | 55.64 | +0.4% |

- **Answers:** 109 of 109 the same in all four boots.
- **First token:** level from 300 to 100,000 tokens: 9.02, 9.01, 9.02 s with the lock and 9.01 s without at 40,000 tokens; 17.23, 17.26, 17.29 and 17.25 s at 100,000. These prompts are what uses the region.
- **Decode:** the boot without the lock is the fastest in all eight groups, by 0.05 to 0.45% against the fastest boot with it. The region serves prompts, and no way is known in which the lock would act on
  decode. One boot cannot tell a cost of up to about 0.4% from the difference between two starts. The limit for a second boot was 1%, so there was none.
- **Log:** no errors, as many warnings as with the lock.

They ran on r15. SparkNet with this change is the same tree on r15, r17 and r18, `1a74aef1ff11`; vLLM and our package have changed since.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no: it has no exchange region. Only a trace file, with tracing on | - | nothing |
| Two | the exchange region of long prompts | the memory's speed and the tests, on one node; three boots of the pair with it and one without, prompts of up to 100,000 tokens: same answers, first token level | nothing |
| Three | the same | the memory's speed and the tests, on one node | prompts above 2,048 tokens with and without it, answers and first token |
| Four | the same | as three | **the ring first:** boots without, with, with, without; prompts of about 3,000 and 20,000 tokens, answers and first token |
| Six and more | the same code | nothing | as four |

The expert-to-slot table of one and two Sparks is not part of this branch. It lies in `cudaHostAlloc` memory, which is safe. Locked memory for it was timed on
`exp/2026-12-28-kernel-limits-next`: about 10 us of a decode step, not built.

## Tests

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, with `tests.sh`:

| Test | Result |
|---|---|
| SparkNet's CPU tests, r14's tree | 125 passed |
| SparkNet's CPU tests, with both patches | 132 of 133 passed; the C simulation of the exchange stopped at a limit of the test, see below. With that repaired all 133 pass, see "The image" |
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

So the test failed now and then on every tree, depending on where Linux put the relays. The relays did not misbehave.

**Repair (patch 0017, the test only):** the simulation counts how often each relay checks for work. A parked relay checks once per wait of 3 ms, a spinning one once per 64 empty passes.
Allowed is twice the number of 3 ms waits that fit the time; no check at all is refused too, because such a relay would not see a late node's data. On dgx2, beside other work
(`relay-checks.sh`, `runs/relay-checks.txt`):

| Relays | Cores | Checks a relay in 2 s, 1 to 1,334 allowed | Result |
|---|---|---:|---|
| as they are | ten slow (0-4, 10-14) | 576 to 647 | 20 of 20 pass |
| as they are | two fast (18, 19) | 629 to 654 | 20 of 20 pass |
| as they are | these twelve | 620 to 654 | 20 of 20 pass |
| broken on purpose: spin again after every wait | slow, fast | 147,711; 103,700 | refused |
| broken on purpose: wait without an end | slow, fast | 0; 0 | refused |

The whole simulation in one piece: passed on the ten slow cores in 6 min 52 s and on all twelve in 3 min 52 s. On cores 0, 18 and 19 alone the script's limit of 10 minutes ended it before it had
finished. That is no pass and no failed check: three cores are too few for its threads in that time.

Before the repair, on 29 December: third run, on the fast cores without CPU 0: it passed everything up to the check of the thread placement, which needs CPU 0. The checks from the idle relays to the end then passed
three times on the fast cores and CPU 0 (`last-checks.sh`).

What the tests found in the patches themselves, both repaired:

- Memory dropped without `close()` was unmapped while still registered. CUDA then refused the next buffer at that address (error 712). The memory now unregisters itself.
- The package test took `cudaHostAlloc` memory for memory that Linux never ages. On the nodes it is shared memory without the lock flag, or a device file for small and
  write-combined buffers. The test now accepts memory that is locked or that CUDA mapped. That CUDA's memory is safe rests on the 835 rounds above, not on a flag.
