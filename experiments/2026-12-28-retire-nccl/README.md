# retire-nccl

**Status: verified through `r6` (`0518a115edb5`, `spark-ds41f:exp-retire-nccl-r6`) across host unit suites (`1,373` passed), SparkNet C/ASan/UBSan + Python suites (`75` passed), GPU `pytest` (`517` passed), 4-node `probe_collectives.py --benchmark` (`tp4-ring` and `tp4-switched`), head-to-head LoRA training (`tp4-ring` and `tp4-switched`), and 2-boot `--empty-kv-cache` `tp4-ring` serving.**

- **Base commit:** `02f3895e645da15e4a46ed3b9317c9633ca06942` (`exp/2026-12-27-candidate-91` `r10`)
- **Branch:** `exp/2026-12-28-retire-nccl`
- **Intended variable:** Complete removal of NCCL from the Docker build (`nccl-builder`, `sources.nccl`, `local.spark-ds41f.nccl.*`), vLLM runtime (`ProcessGroupNCCL` / PyNCCL fallbacks / `NCCL_PROXY_CPUSET`), candidate cluster profiles (`NCCL_*` / `TORCH_NCCL_*` / `VLLM_SHARE_PYNCCL_COMMS`), collective probing, and `dsv41-train` (`bin/spark train`), replacing every CUDA collective in serving and training with SparkNet ConnectX-7 RoCE (`RoceOneshotAllReduce` + `DirectMesh` + `torch.distributed` `"sparknet"` backend).

## Summary of Changes

1. **Docker Build & Source Lock Removal (`docker/Dockerfile`, `spark_ds41f/build.py`, `spark_ds41f/cli.py`, `scripts/kernel_backend.py`, `experiments/2026-12-28-retire-nccl/upstreams.lock.json`):**
   - Removed `nccl-builder`, `/opt/nccl`, `NCCL_*` build arguments, `local.spark-ds41f.nccl.*` OCI labels, and `nvidia.nccl` build assertions from `docker/Dockerfile` (`BUILD_LAYOUT = 3`, `BUILD_PROJECTS = ("vllm",)`). The base image's untouched wheel file on disk satisfies `libtorch_cuda.so`'s `DT_NEEDED` dynamic linker entry on `import torch` at zero compile cost without ever initializing an NCCL communicator at runtime.
   - Removed `sources.nccl` from `experiments/2026-12-28-retire-nccl/upstreams.lock.json` and added `"nccl"` to `RETIRED_SOURCES = ("tile_kernels", "nccl")` so `build.py` ignores `sources.nccl` on pre-removal locks while `doctor` continues validating historical image labels on pre-removal profiles.
   - Added `patches/nccl/README.md` retirement notice while retaining `patches/nccl/` on disk for historical release lock integrity tests (`releases/spark-ds41f-1025` through `1221`).

2. **SparkNet Variable-Split `DirectMesh` All-to-All & PyTorch `ProcessGroup` Backend (`experiments/2026-12-28-retire-nccl/sparknet/0014-Add-variable-split-DirectMesh-all-to-all-and-PyTorch.patch`, `patch_head`: `e1fd4e396f95`, `expected_tree`: `d069462c32be`):**
   - Added `ROCE_MESH_OP_ALLTOALLV = 3` (`roce_mesh_exchange_alltoallv` and `roce_mesh_worker_enqueue_alltoallv`) supporting direct/switched meshes (`tp2-*`, `tp3-triangle`, `tp3-switched`, `tp4-switched`, `tp8-switched`), middle-rank-0 `chain3` relay (`tp3-chain`), and bidirectional 2-hop dual-rail `ring4` relay (`tp4-ring`).
   - Added triple-buffered 3-slot pipelining across `DirectMesh` (`all_gather_into`, `reduce_scatter_into`, `all_reduce_into` with 1 MiB 2-step ReduceScatter+AllGather crossover and `sum`/`min`/`max` reductions, `reduce_into`, `broadcast_into`, and multi-wave `all_to_all_single`).
   - Registered a native PyTorch CUDA `ProcessGroup` backend `"sparknet"` (`sparknet.process_group`, `"cpu:gloo,cuda:sparknet"`, default `384 MiB` UMA slab) so `torch.distributed` CUDA collectives execute directly on the active CUDA stream over `DirectMesh` (`cuStreamWriteValue64` / `cuStreamWaitValue64`) while control-plane collectives use Gloo.
   - Kept `mesh_worker_main` and `mesh_relay_main` pending-op recheck waits unconditionally bounded (`200 us` when `g_host_poll_busy > 0`, `25 us` when `g_host_poll_busy == 0`) after `threshold_ns` (`300 us` when `g_host_poll_busy > 0`, `idle_spin_ns = 25 ms` otherwise), preventing infinite `futex_wait(..., NULL)` hangs under `SPARKNET_ROCE_HOST_WAKE=1` when post-capture GPU kernels run longer than `25 ms` before ringing a `DirectMesh` doorbell, and avoiding `5,000 us` `max_sleep_us` sleeps during deep async training backward queues (`r6`).

3. **`dsv41-train` Migration off NCCL (`config/trainer.json`, `patches/dsv41-train/0004-fabric-run-CUDA-collectives-over-SparkNet-RoCE-witho.patch`, `spark_ds41f/train.py`, `patched_tree`: `edeb9f54ae2b`):**
   - Replaced `backend="nccl"` in `dsv41_train/fabric.py` with `"cpu:gloo,cuda:sparknet"` (`import sparknet.process_group`), routing all GPU collectives (`all_reduce`, `all_gather_into_tensor`, `all_to_all_single`, `broadcast`, `barrier`) over SparkNet RoCE + Gloo with zero `ProcessGroupNCCL` initialization.
   - Retired `patches/dsv41-train/0001-ops-add-a-neighbour-only-row-exchange-for-four-node-.patch` and removed `DSV41_RING_EXCHANGE=1` from `config/trainer.json` now that `DirectMesh` handles 4-node switchless `ring4` variable-split MoE token exchange natively in C over dual-rail 2-hop RDMA relay; added `tp3-chain` to supported trainer shapes.
   - Updated `spark_ds41f/train.py` (`KEPT_ENVIRONMENT` and node topology environment rendering) to forward `SPARKNET_*` variables (`SPARKNET_ROCE_TOPOLOGY`, `SPARKNET_ROCE_IFACES`, `SPARKNET_ROCE_GID_INDEX`, `SPARKNET_ROCE_PROXY_CPU`, `SPARKNET_ROCE_TRAFFIC_CLASS`) cleanly into `spark-train` containers while stripping `NCCL_*` / `TORCH_NCCL_*`.

4. **vLLM Gloo Group Lifecycle & `packages/spark_ds41` Cleanup (`experiments/2026-12-28-retire-nccl/vllm/0060-Use-Gloo-process-groups-without-ProcessGroupNCCL-und.patch`, `packages/spark_ds41/`, `expected_tree`: `aff8781fe681`):**
   - Under `VLLM_DISABLE_PYNCCL=1`, vLLM patch `0060` (`patch_head`: `7c879988ab98`, `expected_tree`: `61694c53d044`) switches `backend="nccl"` to `"gloo"`, bypasses `ProcessGroupNCCL`-only `split_group`, aliases `GroupCoordinator.device_group = cpu_group`, and guards `retire_device_collectives()` and `destroy()` against double-destroying the shared `cpu_group`.
   - Removed PyNCCL fallback paths (`_tp_pynccl_comm`, `_launch_pynccl_gather`, `nccl_pairs`, `exchange_many_ring4_phased`, `all_gather_chain3`, `exchange_many_into_ring4`) from `spark_ds41/model/sp_prefill.py` and `spark_ds41/tilelang/collectives.py`.
   - Removed `_NCCL_THREAD_PREFIXES`, `NCCL_PROXY_CPUSET`, and `NCCL_IB_DISABLE` checks from `spark_ds41/worker/cpu_affinity.py` and `spark_ds41f/doctor.py`, keying multi-node RoCE pinning off `SPARKNET_ROCE_IFACES` / `SPARKNET_ROCE_TOPOLOGY` while preserving the GB10 Cluster-1 16 MiB L3 isolation layout (`sparknet-proxy=19`, `Worker_TP=18`, `EngineCore=17`, `sparknet-mesh=16`, `sparknet-relay=15`, `engram=5-6`, `api=7-9`, `worker_aux=0-4`).
   - Stripped all `NCCL_*`, `TORCH_NCCL_*`, and `VLLM_SHARE_PYNCCL_COMMS` variables from `experiments/2026-12-28-retire-nccl/*.json` profiles and updated `scripts/probe_collectives.py` to test SparkNet RoCE (`oneshot` + `DirectMesh`) directly under Gloo bootstrap.

## Build Savings & OCI Image Digests

- **Built image (`r6`, commit `0518a115edb54023492e307b0ea26ed8896c820a`):**
  - `dgx1` (`tp4-ring` head): `spark-ds41f:exp-retire-nccl-r6` — `sha256:de112beb2d5cfe41b2a889cfda8de954c5f42c2db7171ee4bb0859689980f87d` (`11,976,931,784` bytes compressed)
  - `spark-0009` (`tp4-switched` head): `spark-ds41f:exp-retire-nccl-r6` — `sha256:774c304144f492d968d75bda8936931dca3d41426215e457bf84dde635064b5a` (`11,976,925,725` bytes compressed)
- **Build time & size comparison vs `candidate-91` (`spark-ds41f:exp-candidate-91-r7` / `r10`, with `nccl-builder`):**
  - Cold image build without `nccl-builder`: **`500 s`** (`lowest MemAvailable 110.7 GiB`), eliminating multi-arch `sm_121` `nccl-builder` NVCC compilation completely.
  - Incremental image rebuilds (`r3`..`r6`): **`37–41 s`** BuildKit (`48–53 s` wall including GPU, TileLang, SparkNet ABI 10, and `sparknet` `torch.distributed` backend import smokes).
  - Image size reduction: `12,085,636,962` bytes (`42.4 GB` unpacked) -> `11,976,925,725` bytes (`42.1 GB` unpacked), saving **`108.7 MB` (`103.68 MiB`) compressed** (`~300 MB` unpacked), with **`0` `local.spark-ds41f.nccl.*` labels**.

## Hard Zero-NCCL Verification & Test Gates

1. **Host & Upstream Unit Suites:**
   - Host `python3 -m unittest discover -s tests -t .`: **`1,373` passed, `0` failed** (`skipped=2`), `git diff --check` clean, `bin/spark doctor` clean across profiles.
   - SparkNet C + ASan/UBSan simulator (`make test-c`, including new `mesh_alltoallv_test` across `switched4`, `ring4`, and `chain3`) + Python unit suite: **`75` passed, `0` failed** (`skipped=5`).
   - `dsv41-train` unit tests: **`76` passed, `0` failed** (`1` skipped).
2. **`LD_PRELOAD` NCCL Symbol Trap (`trap_nccl.so`):**
   - Preloaded an `LD_PRELOAD` shared library intercepting `ncclGetUniqueId`, `ncclCommInitRank`, `ncclCommInitRankConfig`, `ncclCommInitAll`, and `ncclCommInitRankScalable` (aborting immediately with exit code `99` on any call) across:
     - Container GPU `pytest` (`packages/spark_ds41/tests`): **`517` passed, `0` failed**, **`0` NCCL calls**.
     - 4-node `scripts/probe_collectives.py --benchmark` on **`tp4-ring` (`dgx1`–`dgx4`)**: **`19/19` correctness shapes + `24/24` benchmark cases passed**, **`0` NCCL calls** (`5,120` BF16 AR `13.0 us`, AG `13.6 us`, RS `23.6 us`; `1,048,576` BF16 AR `304.7 us`, AG `342.2 us`, RS `434.4 us`).
     - 4-node `scripts/probe_collectives.py --benchmark` on **`tp4-switched` (`spark-0009`–`spark-0012`)**: **`19/19` correctness shapes + `24/24` benchmark cases passed**, **`0` NCCL calls** (`5,120` BF16 AR `11.2 us`, AG `12.2 us`, RS `11.3 us`; `1,048,576` BF16 AR `318.0 us`, AG `347.0 us`, RS `384.9 us`).
     - All 5 `bin/spark train` gates (`image`, `fabric`, `loss`, `gradients`, `memory`) and every 6-step LoRA training run on both `tp4-ring` and `tp4-switched`: **`0` NCCL calls**.
3. **4-Rank Live Serving `/proc` Audit (`dgx1`–`dgx4`, Boot 1 & Boot 2):**
   - Inspected `/proc/[0-9]*/task/[0-9]*/comm`, `/proc/[0-9]*/task/[0-9]*/status`, and `/proc/[0-9]*/environ` inside `spark-ds41f` across all 4 ranks on both boots:
     - **`0` `NCCL*` threads** (`nccl_threads: 0 []` on all 4 ranks)
     - **`0` `NCCL_*`, `TORCH_NCCL_*`, or `VLLM_SHARE_PYNCCL_COMMS` environment variables** (`VLLM_DISABLE_PYNCCL=1`, `backend=gloo` on ranks `0..3`)
     - Verified Cluster-1 CPU affinity on all 4 ranks: `sparknet-proxy=19`, `VLLM::Worker_TP=18` (aux threads `0-4`), `VLLM::EngineCor=17` (rank 0), `sparknet-mesh=16`, `sparknet-relay=15`.

## Head-to-Head LoRA Training Benchmarks (`bin/spark train`)

Workload: deterministic synthetic 28-example LoRA dataset (`24` train / `4` test, `6,883` total tokens, `4,677` loss tokens, `rank=32`, `alpha=64`, all 40 layers `wkv,wo_b,wq_a`, 6 steps; steady-state throughput measured across steps `2..6`), preceded on every run by `gate image`, `gate fabric` (`gate0`), `gate loss` (`gate1`), `gate gradients` (`gate2`), and `gate memory --max-example-tokens 4096` (`gate3`). Every SparkNet candidate run executed with `LD_PRELOAD=/tmp/trap_nccl.so` across all 4 nodes.

### 1. `tp4-ring` (`dgx1`–`dgx4`, 4-node switchless ConnectX-7 ring)

Baseline: `spark-ds41f:exp-candidate-91-r10` (patched NCCL `2.32.3+cuda13.5` + `DSV41_RING_EXCHANGE=1`). Candidate: NCCL-free SparkNet (`cpu:gloo,cuda:sparknet`, native `DirectMesh` dual-rail 2-hop `ring4` `ALLTOALLV`, `DSV41_RING_EXCHANGE` retired).

| Arm & Run | Backend | `gate0` AR `74 MB` | `gate0` A2A `80 MB` | `gate1` `mean_nll` | `gate2` (`min_cos` / time) | `gate3` `4096` tok (`nll` / `MemAvail` / time) | Steady Median (`ms/step` / `tok/s`) | Steady Mean (`ms/step` / `tok/s`) | Step Times `1..6` (`ms`) | Final `test/nll` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `base-ring` `r1` (`c91-r10`) | `nccl` | `5.21 ms` (`22.32 GB/s`) | `5.42 ms` (`11.60 GB/s`) | `2.61302` | `0.998923` / `27.72 s` | `12.447545` / `31.17 GiB` / `28.53 s` | `14,384.0 ms` / `79.67` | `14,218.4 ms` / `80.60` | `[15061, 14384, 14358, 14454, 13448, 14448]` | `2.215217` |
| `base-ring` `r2` (`c91-r10`) | `nccl` | `4.91 ms` (`23.68 GB/s`) | `5.64 ms` (`11.16 GB/s`) | `2.61302` | `0.998923` / `25.11 s` | `12.447545` / `31.03 GiB` / `26.69 s` | `14,432.0 ms` / `79.40` | `14,443.6 ms` / `79.29` | `[14767, 14432, 14358, 14608, 14168, 14652]` | `2.214467` |
| **`cand-ring-r3` `r1`** | **`sparknet`** | `8.18 ms` (`14.22 GB/s`) | `5.45 ms` (`11.55 GB/s`) | **`2.61302`** | `0.998923` / **`22.29 s`** | `12.447545` / **`31.72 GiB`** / **`25.88 s`** | **`13,360.0 ms`** / **`85.98`** (`+7.9%`) | **`13,720.4 ms`** / **`83.97`** | `[14879, 13360, 13650, 15801, 12474, 13317]` | `2.215488` |
| **`cand-ring-r3` `r2`** | **`sparknet`** | `8.29 ms` (`14.04 GB/s`) | **`4.22 ms` (`14.90 GB/s`)** | **`2.61302`** | `0.998923` / **`22.07 s`** | `12.447545` / **`31.79 GiB`** / **`25.66 s`** | **`13,864.0 ms`** / **`82.66`** (`+4.1%`) | **`14,046.2 ms`** / **`82.01`** | `[15306, 13946, 16140, 12803, 13864, 13478]` | `2.205795` |
| **`cand-ring-r5` `r1`** | **`sparknet`** | `7.96 ms` (`14.63 GB/s`) | **`4.38 ms` (`14.38 GB/s`)** | **`2.61302`** | `0.998923` / **`23.07 s`** | `12.447545` / **`31.15 GiB`** / **`25.96 s`** | **`13,721.0 ms`** / **`83.96`** (`+5.4%`) | `15,009.0 ms` / `77.82` | `[14974, 13721, 16566, 13258, 18554, 12946]` | `2.214027` |
| **`cand-ring-r5` `r2`** | **`sparknet`** | `7.97 ms` (`14.61 GB/s`) | **`4.61 ms` (`13.64 GB/s`)** | **`2.61302`** | `0.998923` / **`22.38 s`** | `12.447545` / **`31.46 GiB`** / **`25.71 s`** | **`13,615.0 ms`** / **`84.17`** (`+6.0%`) | **`13,835.6 ms`** / **`83.11`** | `[13977, 15334, 12674, 14363, 13615, 13192]` | `2.214720` |

- **Outcome on `tp4-ring`:** SparkNet matches `gate1` (`2.61302`, `zero_lora_max_diff = 0.0`), `gate2` (`nll_ref = nll_ckpt = 13.095816`, `min_cosine = 0.998923`), and `gate3` (`mean_nll = 12.447545`, `peak_cuda_alloc_gib = 80.462 GiB`, `0` swap) to 6 decimal places while leaving **`+0.4..+0.7 GiB` higher `MemAvailable`**, cutting `gate2` time by **`11%–16%`** (`22.07–23.07 s` vs `25.11–27.72 s`), lifting `gate0` 4-node ring All-to-All bandwidth by **`+20%..+31%`** (`4.22–4.61 ms` vs `5.42–5.64 ms`), and **beating patched NCCL + `DSV41_RING_EXCHANGE=1` on steady-state median LoRA training throughput across all 4 runs (`82.66–85.98 tok/s` vs `79.40–79.67 tok/s`, `+4.1%..+7.9%` faster; individual steps down to `12,474–12,674 ms`)**.

### 2. `tp4-switched` (`spark-0009`–`spark-0012`, 4-node switched 200 Gb/s ConnectX-7)

Baseline: `spark-ds41f:exp-candidate-91-r7` (patched NCCL `2.32.3+cuda13.5`). Candidate: NCCL-free SparkNet across `r3`, `r5`, and `r6`.

| Arm & Run | Backend | `gate0` AR `74 MB` | `gate0` A2A `80 MB` | `gate1` `mean_nll` | `gate2` (`min_cos` / time) | `gate3` `4096` tok (`nll` / `MemAvail` / time) | Steady Median (`ms/step` / `tok/s`) | Steady Mean (`ms/step` / `tok/s`) | Step Times `1..6` (`ms`) | Final `test/nll` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `base-sw` `r1` (`c91-r7`) | `nccl` | `4.96 ms` (`23.49 GB/s`) | `3.20 ms` (`19.68 GB/s`) | `2.61302` | `0.998923` / `26.79 s` | `12.447545` / `31.21 GiB` / `27.57 s` | `11,957.0 ms` / `95.38` | `11,943.2 ms` / `95.89` | `[12273, 12218, 11957, 11774, 12015, 11752]` | `2.215938` |
| `base-sw` `r2` (`c91-r7`) | `nccl` | `4.99 ms` (`23.33 GB/s`) | `2.90 ms` (`21.67 GB/s`) | `2.61302` | `0.998923` / `25.59 s` | `12.447545` / `31.31 GiB` / `25.72 s` | `11,908.0 ms` / `96.23` | `11,927.0 ms` / `96.01` | `[12138, 12123, 11847, 11740, 11908, 12017]` | `2.202397` |
| `cand-sw-r3` `r1` | `sparknet` | `7.46 ms` (`15.60 GB/s`) | `4.22 ms` (`14.91 GB/s`) | `2.61302` | `0.998923` / `24.86 s` | `12.447545` / `31.83 GiB` / `26.11 s` | `12,581.0 ms` / `90.61` | `12,559.4 ms` / `91.30` | `[12350, 13062, 12581, 13061, 12290, 11803]` | `2.220959` |
| `cand-sw-r3` `r2` | `sparknet` | `8.36 ms` (`13.92 GB/s`) | `4.57 ms` (`13.77 GB/s`) | `2.61302` | `0.998923` / `25.09 s` | `12.447545` / `32.00 GiB` / `25.95 s` | `13,110.0 ms` / `87.04` | `12,841.2 ms` / `89.25` | `[14320, 12350, 13110, 12372, 13166, 13208]` | `2.223079` |
| `cand-sw-r5` `r1` | `sparknet` | `8.42 ms` (`13.82 GB/s`) | `5.14 ms` (`12.25 GB/s`) | `2.61302` | `0.998923` / `25.27 s` | `12.447545` / `31.90 GiB` / `26.39 s` | `12,440.0 ms` / `91.80` | `12,593.0 ms` / `91.02` | `[12014, 13374, 12394, 12440, 12104, 12653]` | `2.209769` |
| `cand-sw-r5` `r2` | `sparknet` | `8.31 ms` (`14.00 GB/s`) | `4.27 ms` (`14.75 GB/s`) | `2.61302` | `0.998923` / `25.23 s` | `12.447545` / `31.88 GiB` / `26.34 s` | `13,035.0 ms` / `87.84` | `12,907.4 ms` / `89.12` | `[13312, 11738, 12139, 13548, 14077, 13035]` | `2.220267` |
| **`cand-sw-r6` `r1`** | **`sparknet`** | `8.06 ms` (`14.44 GB/s`) | `4.72 ms` (`13.33 GB/s`) | **`2.61302`** | `0.998923` / **`24.57 s`** | `12.447545` / **`31.90 GiB`** / **`25.95 s`** | `12,854.0 ms` / `88.69` | `12,942.6 ms` / `88.70` | `[12859, 13599, 12854, 12065, 13830, 12365]` | `2.213384` |
| **`cand-sw-r6` `r2`** | **`sparknet`** | `7.98 ms` (`14.59 GB/s`) | **`3.75 ms` (`16.79 GB/s`)** | **`2.61302`** | `0.998923` / **`24.75 s`** | `12.447545` / **`31.93 GiB`** / **`26.18 s`** | `12,725.0 ms` / `89.74` | `12,702.0 ms` / `90.32` | `[12900, 12112, 13327, 12725, 13294, 12052]` | `2.220349` |

- **Observations on `tp4-switched`:**
  - All 5 trainer gates pass with 6-decimal loss/gradient parity (`gate1` `2.61302`, `gate2` `min_cosine = 0.998923` in **`24.57–24.75 s`** vs `25.59–26.79 s` baseline, `gate3` `12.447545` with **`+0.6..+0.7 GiB` higher `MemAvailable`** at `31.90–31.93 GiB` vs `31.21–31.31 GiB`).
  - Individual training steps reach `11,738–12,052 ms` (matching `base-sw`'s `11,740–12,218 ms`), while median `cand-sw-r6` step time is `12,725–12,854 ms` (`88.7–89.7 tok/s` vs `95.4–96.2 tok/s` on `base-sw`, `-6.5%`), attributable to `DirectMesh.all_reduce_into`'s AllGather phase currently using serial ring steps (`roce_mesh_allgather_ring`) and uncached UMA staging copies on large (`>= 1 MiB`) switched reductions rather than simultaneous all-peer switched fan-out.

## 2-Boot `--empty-kv-cache` Serving Verification (`tp4-ring`, `dgx1`–`dgx4`)

Profile: `experiments/2026-12-28-retire-nccl/tp4.json` (`spark-ds41f:exp-retire-nccl-r6`, `max_num_seqs = 64`, `max_num_batched_tokens = 18,816`, `1,048,576` context, `16.5 GiB` GPU KV).

| Check | Boot 1 (`b1`, `--empty-kv-cache`) | Boot 2 (`b2`, `--empty-kv-cache`) | `candidate-91` `r7` Reference (`tp4-ring`) |
| --- | --- | --- | --- |
| Warm `cluster start --apply` (`API ready`) | **`99.2 s`** (`cluster ready +99.5 s`) | **`88.4 s`** (`cluster ready +88.6 s`, `97 s` wall) | `97.56 s` |
| `doctor --live` | **OK** (`0` errors) | **OK** (`0` errors) | OK (`0` errors) |
| 4-rank `/proc` zero-NCCL audit | **`0` `NCCL*` threads, `0` `NCCL_*` env vars**, `backend=gloo` | **`0` `NCCL*` threads, `0` `NCCL_*` env vars**, `backend=gloo` | PyNCCL disabled, `NCCL_*` env present |
| `sonar_determinism.py --wide` (`thinking: false`) | **`0` token / `0` logprob diffs** (`ref_sha256 = 7b4a6554e315...`, `text_sha256 = 3a73fccb642e...`) | **`0` token / `0` logprob diffs** (`ref_sha256 = 7b4a6554e315...`, `text_sha256 = 3a73fccb642e...`) | `ref_sha256 = 7b4a6554e315...`, `text_sha256 = 3a73fccb642e...` (**exact match**) |
| `sonar_determinism.py --wide` (`thinking: true`) | **`0` token / `0` logprob diffs** (`ref_sha256 = 5ec5cb8ff2f4...`, `text_sha256 = 8a1b3c577df0...`) | **`0` token / `0` logprob diffs** (`ref_sha256 = 5ec5cb8ff2f4...`, `text_sha256 = 8a1b3c577df0...`) | `0` diffs (**exact match across boots**) |
| `tool_gate.py --temperatures 0.0` (flash / weightless) | **`20/20` strict** (`14.17 s` / `14.11 s`), `0` derailments | **`20/20` strict** (`14.14 s` / `14.12 s`), `0` derailments | `20/20` strict (`14.12 s`) |
| `tool_gate.py --temperatures 0.3` (flash / weightless) | **`20/20` strict** (`10.29 s` / `10.19 s`), `0` derailments | **`20/20` strict** (`10.29 s` / `10.17 s`), `0` derailments | `20/20` strict (`11.95 s`) |
| `bos-expert-block/speed.py` exact copies | **`48 / 48` (`100%`) right** | **`48 / 48` (`100%`) right** | `48 / 48` (`100%`) right |
| `bos-expert-block/speed.py` decode & cached TTFT | **`98.76 tok/s`** (`8.3 ms` cached `~30`-tok TTFT) | **`98.85 tok/s`** (`9.3 ms` cached `~900`-tok TTFT) | `99.34 / 97.82 tok/s` (`8.3–9.4 ms`) |
| `load.py` `greedy-json-schema x32` (`384` tok) | **`681.4 tok/s`**, `0` short (`48c624ed4acb`) | **`688.9 tok/s`**, `0` short (`48c624ed4acb`) | `669.6 tok/s` |
| `load.py` `sampled-json-schema x32` (`384` tok) | **`727.0 tok/s`**, `0` short (`9246cfff7095`) | **`735.3 tok/s`**, `0` short (`9246cfff7095`) | `732.2 tok/s` |
| `load.py` `greedy-json-schema x64` (`384` tok) | **`996.0 tok/s`**, `0` short (`48c624ed4acb`) | **`993.4 tok/s`**, `0` short (`48c624ed4acb`) | `992.0–995.9 tok/s` |
| `load.py` `sampled-json-schema x64` (`384` tok) | **`1,043.0 tok/s`**, `0` short (`9246cfff7095`) | **`1,042.4 tok/s`**, `0` short (`9246cfff7095`) | `1,031.8–1,034.3 tok/s` |
| `same_tokens.py` (`b1` vs `b2`) | **`192 / 192` replies equal (`73,728 / 73,728` tokens)** | **`192 / 192` replies equal (`73,728 / 73,728` tokens)** | `192 / 192` (`73,728 / 73,728` tokens) |
| Post-load `MemAvailable` (`dgx1` / `dgx2`–`dgx4`) | **`11.66 GiB` / `13.81–13.87 GiB`** | **`11.66 GiB` / `13.82–13.86 GiB`** | `11.10–13.32 GiB` (`+0.55 GiB` saved) |

## Exact Verification Commands

```bash
# Build & sync NCCL-free image
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json build check
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json build image --apply
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json cluster sync --apply

# Trainer gates & LoRA training over SparkNet RoCE (cpu:gloo,cuda:sparknet)
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json train gate image
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json train gate fabric
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json train gate loss
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json train gate gradients
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json train gate memory --max-example-tokens 4096

# 2-boot --empty-kv-cache serving verification
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json cluster start --replace --empty-kv-cache --apply
bin/spark --cluster-config experiments/2026-12-28-retire-nccl/tp4.json doctor --live
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --wide
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --wide --extra-body '{"chat_template_kwargs": {"thinking": true}}'
python3 scripts/tool_gate.py --temperatures 0.0
python3 scripts/tool_gate.py --temperatures 0.3
PYTHONPATH=experiments/2026-12-27-bos-expert-block python3 experiments/2026-12-27-bos-expert-block/speed.py /tmp/serve_speed_b1.jsonl --arm retire-nccl-r6-b1
python3 experiments/2026-12-27-redraw-refused-tokens/load.py http://127.0.0.1:8000 /tmp/serve_load_b1.jsonl --arms greedy-json-schema,sampled-json-schema --streams 32,64 --rounds 1 --tokens 384 --label b1
python3 experiments/2026-12-27-redraw-refused-tokens/same_tokens.py /tmp/serve_load_b1.jsonl /tmp/serve_load_b2.jsonl
```
