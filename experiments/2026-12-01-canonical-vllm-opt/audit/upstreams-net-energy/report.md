# Audit: New Upstreams, Network Transfer Wastage & Energy Wastage (`canonical-vllm-de7cf7f8-r55`)

- **Date:** 2026-12-01
- **Target image:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`sha256:986a0699d03df63f667c6905744a07c21b60bcdf159cbca8955835001b978b4a`)
- **Prepared sources audited on `dgx4`:** `~/projects/spark-ds41f/.work/build/vllm-de7cf7f8cb5d-f06bba15/src/{vllm,nccl,tilelang,tile_kernels,sparknet}` + `/Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41` + `experiments/2026-11-28-canonical-vllm-rebase/vllm/0001..0009`
- **Hardware:** `dgx4` exclusively (NVIDIA GB10 SM121, 20-core Grace CPU: 10× Cortex-A725 + 10× Cortex-X925, 4× ConnectX-7 RoCE HCAs, Linux `7.0.0-1019-nvidia-64k`, NVIDIA driver `580.178.04`). Zero commands touched `dgx1..dgx3`.

---

## Executive Summary: Ranked Actionable Opportunities

| Rank | Area | Opportunity | Estimated / Measured Impact | Effort / Risk | Exact Source Locations |
|---:|---|---|---|---|---|
| **1** | **Energy / CPU** | **`sparknet` `_roce_proxy.c` progressive idle backoff + skip idle `drain_cq`** (`1–2 ms` spin → `20 µs` to `50 ms` → `200 µs` to `250 ms` → `3–5 ms` deep idle, skip `ibv_poll_cq` when `outstanding == 0`) | **Measured on `dgx4`:** restores Cortex-X925 `LPI-3` deep sleep **`0.0% → 92.2–94.8%`** (5-core cluster `LPI-3`: **`77.8% → 95.7–98.8%`**), cuts proxy wakeups **`48×–76×`** (`13,958/s → 183–288/s`), eliminates **`218/s`** idle `ibv_poll_cq` calls; active burst latency unchanged (`0.54–0.86 µs`), cold first-doorbell wakeup `1.0–1.3 ms` p50 (`<1.2%` of 110 ms TTFT). | **Low** (`sparknet` C patch, ~35 LOC) | `src/sparknet/sparknet/oneshot/_roce_proxy.c:80,1155-1170` |
| **2** | **Network (`sparknet`)** | **Enable `IBV_SEND_INLINE` up to `512 B` for `data_wr` + single-lane small-message fast path + selective CQ signaling in `_roce_proxy.c`** | **Probed on `dgx4`:** ConnectX-7 (`rocep1s0f0`) supports **`max_inline_data = 572 B`**, yet `_roce_proxy.c:570` hardcodes **`max_inline_data = 16`** and never sets `IBV_SEND_INLINE` on `data_wr` (line 937). Enabling inline `data_wr <= 512 B` + skipping 0-byte stripe flag WRs + selective CQ signaling (`1/16`) removes host-memory PCIe DMA read roundtrips and halves WQE/flag count on **all 6–7 tiny vocab/sampler `all_gather`s/step** (`16–256 B`) plus `c1` `1x1`/`1x2` small `fused_wqa_wkv` shards. Est. **`-100 to -250 µs/step`** on decode (`c1`/`c8`). | **Medium** (`sparknet` C + `_device.py` single-lane flag) | `src/sparknet/sparknet/oneshot/_roce_proxy.c:570,916-945,968-980` |
| **3** | **Network (`vllm` IPC)** | **Port `PR #795` (`commit_write` skipping ZMQ IPC `notify()` while local readers are spinning) to `shm_broadcast.py`** | Confirmed **missing** in `vllm 0.34.1`: `MessageQueue.enqueue()` line 1041 calls `self._spin_condition.notify()` (`zmq.PUB.send(b"\x00")`) unconditionally on **every decode step**, adding a ZMQ IPC syscall + libzmq command-queue growth (requiring periodic drain every 2 s) even while rank-0's worker is actively busy-spinning in its 2 ms `SpinCondition` window. Est. **`-15 to -40 µs/step`** host gap jitter reduction on `dgx1`. | **Low** (10–20 LOC in `0002` `shm_broadcast.py`) | `src/vllm/vllm/distributed/device_communicators/shm_broadcast.py:78,1041` |
| **4** | **Network (`fused_wqa_wkv`)** | **Lower `_PaddedMergedColumnParallelLinear` sharded `all_gather` row threshold (`DECODE_ROWS = 64 → 32` or `48`)** | At `M = 48–64` (`8x6`, `16x4`), `fused_wqa_wkv` still executes **40 synchronous RoCE `all_gather`s/step** (`2.24 MiB/step` on TP4, `3.04 MiB/step` on TP3 = **`~1.0–1.2 ms/step`**), while projecting the extra 6.1–6.9 MiB of replicated FP8 weight locally at 230 GB/s costs only **`~26.6–29.9 µs/L`** (roughly break-even or faster at `M=48..64`, and eliminates 40× TP3 non-contiguous `[:1792]` slice views!). Worth an isolated `c8`/`c16` screen. | **Low** (1-line threshold change + screen) | `packages/spark_ds41/spark_ds41/model/attention.py:373-385` |
| **5** | **Upstreams (`PyTorch 2.16` / `CUDA 13.5`)** | **CUDA Graph Conditional Nodes (`CUDAGraph.begin_capture_to_if_node` / `begin_capture_to_while_node`) for DSpark 1..5 Markov early-exit** | **Verified available in PyTorch 2.16.0+cu135!** Unlike the rejected `+2,045`-LOC flat-graph `step_gate` prototype (`TODO.md` line 71), hardware `cudaGraphAddConditionalNode` (`IF`/`WHILE`) skips dead Markov tail steps *and* their RoCE `all_gather`s cleanly inside a single captured DSpark graph with zero extra code duplication and zero `ALL-ALIVE` regression. Est. **`-120 to -250 µs/step`** at `c1` when survival drops below `tau` at pos 1–2. | **Medium–High** (new capture wrapper in `spec_decode/dspark.py`) | `torch.cuda.CUDAGraph.{begin_capture_to_if_node,begin_capture_to_while_node}` |
| **6** | **Upstreams (`NCCL 2.32.3` / `vLLM 0.34.1`)** | **Re-screen `VLLM_SHARE_PYNCCL_COMMS=1` (and test `VLLM_DISTRIBUTED_USE_SPLIT_GROUP=1`) on `NCCL 2.32.3` for `dgx1` memory headroom & startup** | **Audited exact communicator count:** every TP3/TP4 boot creates **2 `PyNcclCommunicator`s** (`_TP` and completely idle `_EP`, plus 3 lazy `torch.distributed` NCCL PGs: `world`, `tp`, `ep`) before CUDA graph capture (`VLLM_SHARE_PYNCCL_COMMS` defaults to `False`). On `1126` (NCCL `2.30.7`), sharing was grid-neutral (`-0.043%`), **but on `NCCL 2.32.3`**, eliminating the idle `_EP` communicator directly recovers NCCL channel buffer + QP memory on tight `dgx1` (`4.62 GiB` trough) and cuts startup rendezvous time. | **Trivial** (env toggle A/B) | `src/vllm/vllm/distributed/parallel_state.py:2271,2471`, `cuda_communicator.py:36-71` |
| **7** | **Upstreams (`PyTorch 2.16` `CUDAGraph`)** | **Avoid double `cudaGraphExec_t` instantiation in `spark_ds41/runner/cudagraph.py`** | `instantiate_priority_graph()` calls `cudaGraphInstantiateWithFlags(USE_NODE_PRIORITY)` *after* PyTorch's `CUDAGraph.capture_end()` already instantiated its default `cudaGraphExec_t`, keeping **two** `cudaGraphExec_t` instances alive per captured graph (14+ target + drafter graphs). Using PyTorch 2.16's `keep_graph=True` with deferred/replaced exec or freeing the default exec saves device/host graph metadata on `dgx1`. | **Low** (`cudagraph.py` + `cudagraph_utils.py`) | `packages/spark_ds41/spark_ds41/runner/cudagraph.py:88-105` |
| **8** | **Energy / Host** | **Host idle power root causes: open CUDA ctx (`+6.3 W/node` GPU) & `nv-cpu-governor` (`performance` 3.9 GHz lock)** | **Measured on `dgx4`:** (a) Holding an open idle CUDA context *itself* locks GB10 at `P0, 2411 MHz, 10.63 W` vs `P8, 208 MHz, 4.34 W` (`+6.3 W/node` = `+25.2 W` on 4 nodes), independent of `sparknet-proxy`; (b) `nv-cpu-governor.service` locks all 20 cores to `performance` (`2.808 / 3.900 GHz`). Owner-level decision: evaluate `schedutil` on E-cores `0-4,10-14` (outside container `--cpuset-cpus=5-9,15-19`) and idle GPU clock floor / vLLM sleep mode if idle power matters. | **Host / Owner policy** | `nv-cpu-governor.service`, NVIDIA driver `580.178.04` |

---

## Section 1: New Dependencies & Upstreams Audit (`spark-ds41f:canonical-vllm-de7cf7f8-r55`)

### 1.1 Exact Installed Versions (Verified inside Container on `dgx4`)

| Component | `spark-ds41f:1126` | `canonical-vllm-de7cf7f8-r55` | Notable Delta |
|---|---|---|---|
| **Python** | 3.12 | **3.14.10** (GCC 13.3.0) | Faster interpreter; free-threading capable (standard GIL build) |
| **CUDA / `nvcc` / `ptxas`** | 13.5.37 | **13.5.37** (`cuda_13.5.r13.5/compiler.39125733_0`) | Full `sm_121a` / `sm_121f` / PTX 9.x support |
| **PyTorch** | 2.13.0+cu130 | **2.16.0.dev20261116+cu135** | Native `cu135`, `CUDAGraph` conditional nodes (`IF`/`WHILE`), `GreenContext`, `LocalizedAllocator`, `raw_cuda_graph_exec`; ships arches `['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120', 'compute_120']` |
| **vLLM** | `sgl-project/vllm` (744 patches) | **0.34.1rc1.dev254+gde7cf7f8c** (9 seam patches) | Canonical V2 runner, `enable_shm_tensor_arena`, `VLLM_USE_SPINLOOP_EXT`, `VLLM_DISTRIBUTED_USE_SPLIT_GROUP`, `VLLM_ENABLE_CUDAGRAPH_GC` |
| **TileLang** | 0.1.15+snapshot (`2123e412`) | **0.1.16+snapshot.571c406f** (`640fdcae` + 13 patches) | Default-ON `TL_ENABLE_FP32X2_REDUCTION`, `TL_ENABLE_AUTO_WARP_SPECIALIZATION`, `TL_ENABLE_LOWER_LDGSTG`, `TL_LAYOUT_COST_MODEL="io-aware"`, `TL_CUDA_COMPILER="nvrtc"`, `T.pdl_trigger`/`T.pdl_sync`, `T.copy(..., eviction_policy=...)`, `T.annotate_l2_hit_ratio` |
| **NCCL** | 2.30.7-1 | **2.32.3-1** (`12df1a11` + 4 patches) | GIN (`ncclGinPlugin_v14`, `ncclDevCommCreate`), RMA proxy, symmetric windows, `ncclCommSplit` |
| **CUTLASS DSL** | — | **4.8.0** (`nvidia_cutlass_dsl`) | Available |
| **FlashInfer** | — | **0.7.4** | Available (`--no-enable-flashinfer-autotune` active) |
| **Triton** | 3.6 | **3.9.0** | Native in PyTorch 2.16 |
| **`sparknet`** | 0.6.0 | **0.6.0** (`b01f350d`, 0 local patches) | Same version |

### 1.2 TileLang `0.1.16` Deep Audit & Empirical Cold-L2 Benchmarks on `dgx4`

**1. Target architecture & compiler command (Verified via subprocess spy on `dgx4`):**
TileLang `0.1.16` (`TVMFFIKernelAdapter`) already compiles for native **`sm_121a`**:
```text
/usr/local/cuda/bin/nvcc -ccbin=/usr/bin/g++ --cubin -O3 -lineinfo -arch=sm_121a -std=c++20 ...
```
No SM121a ISA features or PTX 9.x capabilities are missed by TileLang's default compilation flags.

**2. `spark_ds41/tilelang/` `PassConfigKey` inventory:**
Across all 30 TileLang modules in `packages/spark_ds41/spark_ds41/tilelang/`:
- **27/30 modules** explicitly set `TL_DISABLE_WARP_SPECIALIZED: True`.
- **`mhc.py`** sets `TL_DISABLE_VECTORIZE_256: True`.
- **`quant_common.py`** is the only module setting `TL_ENABLE_LOWER_LDGSTG_PREDICATED: True`.
- **`moe.py`** is the only module setting `eviction_policy="evict_first"` (when `swizzle_panel <= 0`).
- **Zero modules** set `TL_ENABLE_LOWER_LDGSTG`, `TL_LAYOUT_COST_MODEL="io-aware"`, `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE`, `TL_PTXAS_REGISTER_USAGE_LEVEL`, `TL_ENABLE_AUTO_WARP_SPECIALIZATION`, or `TL_CUDA_COMPILER="nvrtc"`.

**3. Empirical Cold-L2 & Bit-Exactness Benchmark #1 — Decode MXFP8 GEMM (`M=6, K=5120, N=2048`, 8 rotating weight buffers = 84 MiB > 24 MiB L2, `TILELANG_DISABLE_CACHE=1`):**

| TileLang `0.1.16` Variant | Cold Compile (s) | Cold-L2 Median (µs) | Min..Max (µs) | Delta vs Baseline | Numerics |
|---|---:|---:|---:|---:|---|
| **Baseline (`TL_DISABLE_WARP_SPECIALIZED=True`)** | `1.30 s` | **`47.37 µs`** | `46.45..47.58` | REF | REF |
| `WS=True` (`0.1.16` default) | `0.94 s` | `48.05 µs` | `46.92..48.32` | **`+1.44%` (worse)** | BIT-EXACT |
| `TL_ENABLE_AUTO_WARP_SPECIALIZATION="role_based"` | `0.93 s` | `49.09 µs` | `47.82..49.17` | **`+3.63%` (worse)** | BIT-EXACT |
| `TL_ENABLE_LOWER_LDGSTG + PREDICATED` | `1.31 s` | `47.20 µs` | `45.99..47.24` | `-0.36%` (noise) | BIT-EXACT |
| `TL_LAYOUT_COST_MODEL="io-aware"` | `1.24 s` | `47.34 µs` | `46.21..47.58` | `-0.06%` (neutral) | BIT-EXACT |
| `TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE=True` | `1.26 s` | `47.13 µs` | `46.02..47.18` | `-0.51%` (noise) | BIT-EXACT |
| `TL_PTXAS_REGISTER_USAGE_LEVEL=10` | `1.24 s` | `46.97 µs` | `46.12..47.13` | `-0.84%` (re-tested below) | BIT-EXACT |
| `TL_PTXAS_REGISTER_USAGE_LEVEL=0` | `1.21 s` | `47.35 µs` | `46.35..47.46` | `-0.04%` (neutral) | BIT-EXACT |
| `TL_CUDA_COMPILER="nvrtc"` | `1.45 s` | `46.99 µs` | `46.12..47.23` | `-0.80%` (slower compile!) | BIT-EXACT |

**4. Empirical Benchmark #2 — Prefill MXFP8 GEMM (`M=512, K=5120, N=2048`, `block_M=64, block_N=64, block_K=128`, 6 rotating copies = 63 MiB):**
- Baseline (`WS=False`): **`123.13 µs`** (`122.86..144.00`)
- `WS=True`: `124.55 µs` (**`+1.15%` worse**, BIT-EXACT)
- `auto_WS="role_based"`: `126.42 µs` (**`+2.67%` worse**, BIT-EXACT)
- `lower_ldgstg+pred`: `122.73 µs` (`-0.32%`, BIT-EXACT)
- `reg_usage_level=10`: `122.93 µs` (`-0.16%`, BIT-EXACT)

**5. Empirical Benchmark #3 — Strictly Disjoint Cold-L2 Follow-Up (`>110 MiB` rotating pools across 3 DS4.1-Flash shapes) & `eviction_policy` Codegen Inspection:**

| Shape (Pool Size) | Baseline | `evict_first` | `reg_usage_level=10` | `evict_first + reg10` | Achieved DRAM BW |
|---|---:|---:|---:|---:|---:|
| `wq_b TP4` (`6×1536×8192`, `125.8 MB`) | **`56.43 µs`** | `56.82 µs` | `56.55 µs` | `56.45 µs` | `223.0 GB/s` |
| `shared_up TP4` (`6×5120×1536`, `110.1 MB`) | **`35.97 µs`** | `35.99 µs` | `36.31 µs` | `36.00 µs` | `218.6 GB/s` |
| `wo_b/dense` (`6×5120×4096`, `146.8 MB`) | **`90.59 µs`** | `91.12 µs` | `91.03 µs` | `90.73 µs` | `231.5 GB/s` |

- **Critical codegen finding on `eviction_policy`:** Inspecting `get_kernel_source()` confirmed that `T.copy(B[...], B_shared, eviction_policy="evict_first")` emits **zero** `tma_load` and **zero** `L2::evict_first` cache hints when `TL_DISABLE_WARP_SPECIALIZED=True` lowers `T.copy` to `cp.async` instead of TMA! Therefore, `eviction_policy="evict_first"` is a **no-op on `cp.async`-lowered GEMMs** (it only takes effect on TMA-lowered copies such as `moe.py`'s explicit TMA path).

**6. Empirical Benchmark #4 — `mhc.project_streams` (`M=6, H=5120, post_pre, world=1`, 20 rotating copies, executed 86×/step):**

| Variant | Median (µs) | Min..Max (µs) | Delta vs Baseline | Numerics |
|---|---:|---:|---:|---|
| **Baseline (`no_vec256`, `fp32x2=True` default in 0.1.16)** | **`13.98 µs`** | `13.95..14.15` | REF | REF |
| `TL_DISABLE_VECTORIZE_256=False` (`allow_vec256`) | `15.11 µs` | `14.42..15.23` | **`+8.08%` (`+1.13 µs`, worse)** | BIT-EXACT |
| `no_vec256 + TL_ENABLE_LOWER_LDGSTG=True` | `14.11 µs` | `14.06..14.20` | `+0.93%` (worse) | BIT-EXACT |
| `allow_vec256 + TL_ENABLE_LOWER_LDGSTG=True` | `14.08 µs` | `14.03..14.19` | `+0.72%` (worse) | BIT-EXACT |
| `TL_ENABLE_FP32X2_REDUCTION=False` *(pre-0.1.16 behavior)* | `15.33 µs` | `14.78..16.00` | **`+9.66%` (`+1.35 µs`, worse)** | BIT-EXACT |
| `TL_PTXAS_REGISTER_USAGE_LEVEL=10` | `13.97 µs` | `13.93..14.10` | `-0.07%` (neutral) | BIT-EXACT |

**TileLang `0.1.16` Verdict:**
1. **`TL_DISABLE_WARP_SPECIALIZED=True` is NOT an obsolete workaround** — it is still essential on SM121 warp-level `mma.sync` kernels (`+1.15%..+3.63%` regression if removed on decode or prefill).
2. **`mhc.py`'s `TL_DISABLE_VECTORIZE_256=True` is STILL essential** (`+8.1%` regression / `+97 µs/step` if removed).
3. **TileLang `0.1.16`'s default-ON `TL_ENABLE_FP32X2_REDUCTION` (`fadd2`) is ALREADY delivering a verified `-1.35 µs/call` (`~-116 µs/step` across 86 calls), 100% bit-exact win** in `mhc.project_streams` (explaining a major chunk of `-r55`'s `-0.191 ms` `forward_ms` gain over `1126`!).
4. `TL_CUDA_COMPILER="nvrtc"` compiled slightly *slower* (`1.45 s` vs `1.30 s`) for our kernel, so keeping `nvcc` is optimal.

### 1.3 PyTorch `2.16` / CUDA `13.5.37` Audit
- **Verified new APIs in PyTorch `2.16.0.dev20261116+cu135`:**
  - **CUDA Graph Conditional Nodes:** `torch.cuda.CUDAGraph.begin_capture_to_if_node`, `begin_capture_to_while_node`, `end_capture_to_conditional_node`, `set_conditional_handle_for_current_node`. This unlocks a clean hardware-supported early-exit `WHILE`/`IF` loop for DSpark's 5-step Markov drafter (skipping dead tail steps AND their RoCE `all_gather`s inside one captured graph) without the rejected `+2,045`-LOC flat-graph `step_gate` hack (`TODO.md` line 71).
  - **Double `cudaGraphExec_t` instantiation in `spark_ds41/runner/cudagraph.py`:** `instantiate_priority_graph()` calls `cudaGraphInstantiateWithFlags(USE_NODE_PRIORITY)` on `graph.raw_cuda_graph()` *after* PyTorch's `CUDAGraph.capture_end()` already instantiated its own `cudaGraphExec_t`, retaining both exec objects in memory for every captured graph. PyTorch 2.16 exposes `raw_cuda_graph_exec()` and `register_post_instantiate_hook()` — worth auditing memory savings on tight `dgx1`.
  - **`torch.cuda.GreenContext` / `LocalizedAllocator`:** Available in PyTorch 2.16, though GB10 already uses a single contiguous O13 pool (`o13_pool`) + high-priority `aux_stream` (`priority=-3`) + `USE_NODE_PRIORITY`, so SM partitioning via `GreenContext` would statically carve SMs away from MoE/GEMM waves (not recommended for decode).
  - **PyTorch wheel arch list:** `['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120', 'compute_120']` — runs native SM120 SASS on SM121 (zero JIT stalls for ATen ops); TileLang compiles directly to `sm_121a`.

### 1.4 vLLM `0.34.1` Audit (`0001..0009` vs Canonical Features)
- **`VLLM_USE_SPINLOOP_EXT` (`vllm/csrc/spinloop.cpp`) — DO NOT ENABLE on ARM64:** Inspected `csrc/spinloop.cpp`: hardware `monitorx`/`mwaitx` is x86 AMD-only (`#if defined(__i386__) || defined(__x86_64__)`). On `__aarch64__`, `spinloop()` falls back to a **100 ms tight Python-callback busy-spin** (`PyObject_CallNoArgs(callback)` + `yield` for `SPINLOOP_TIMEOUT_SECONDS = 0.1`), which would pin a core at 100% CPU for 100 ms on every idle gap. Leaving `VLLM_USE_SPINLOOP_EXT=0` is correct.
- **`enable_shm_tensor_arena` (`ParallelConfig`):** Only activates when `n_remote_reader == 0` (`shm_broadcast.py:565`), so it is a no-op on multi-node `tp3-triangle` / `tp4-ring` (relevant only for single-node TP).
- **`shm_broadcast.py` missing `PR #795` (`commit_write` notify skip):** Verified in `shm_broadcast.py:1041` — `enqueue()` unconditionally calls `self._spin_condition.notify()` (`zmq.PUB.send(b"\x00")`) on every single decode step even while local readers are spinning inside `SHM_SPIN_BUSY_LOOP_S = 0.002`. See Section 2.4.
- **`VLLM_DISTRIBUTED_USE_SPLIT_GROUP`:** New in `0.34.1` (`parallel_state.py:511`); uses `torch.distributed.split_group` (`ncclCommSplit`) instead of `new_group`. Worth checking alongside `VLLM_SHARE_PYNCCL_COMMS=1` below.
- **No accidental overrides of faster upstream code in `0001..0009`:** The `-r53 → -r55` CUPTI audit already resolved the three canonical-rebase regressions (spurious `reclaim_uma_memory` on piecewise steps, dummy `num_reqs` over-padding, and `aux_stream` priority 0); `-r55` already beats `1126` by `-2.76%` geomean on the 15-shape decode grid and `-36.8%` on warm startup (`64.6 s` vs `102.2 s`).

### 1.5 NCCL `2.32.3` Audit & Exact Communicator Count Before CUDA Graph Capture

**Exact count of communicators created during TP3/TP4 startup (`parallel_state.py` + `cuda_communicator.py`):**

| Group | Ranks (`TP=3` / `TP=4`) | `torch.distributed` PG (`nccl` + `gloo`) | `PyNcclCommunicator` (`ncclCommInitRank`) | `SparknetOneShotAllReduce` | Active during Serving? |
|---|---|---:|---:|---:|---|
| `_WORLD` (`world`) | `[0..TP-1]` | 1 (`nccl` lazy) + 1 `gloo` | **0** (`use_device_communicator=False`) | **0** | Gloo rendezvous only |
| `_TP` (`tp`) | `[0..TP-1]` | 1 (`nccl` lazy) + 1 `gloo` | **1** (eager + 1-elem warmup AR) | **1** (`unique_name == "tp"`) | **YES** (SP prefill NCCL + decode `sparknet`) |
| `_ETP` (`etp`) | aliases `_TP` | 0 | **0** (reuses `_TP`) | **0** | Reuses `_TP` |
| `_ENGRAM_DP`, `_DCP`, `_PCP`, `_PP`, `_DP` | `[rank]` (`world=1`) | 1-rank PGs (no comm) | **0** (`world_size == 1`) | **0** | No-op |
| **`_EP` (`ep`, created because `is_moe=True`)** | **`[0..TP-1]`** | **1 (`nccl` lazy) + 1 `gloo`** | **1 (2nd eager `PyNcclCommunicator`!)** | **0** (`unique_name != "tp"`) | **COMPLETELY IDLE** (`enable_expert_parallel=False`) |
| **TOTAL before CUDA graph capture** | — | **3 lazy `ProcessGroupNCCL`** | **2 eager `PyNcclCommunicator`** | **1 `sparknet` runtime** | **1 of 2 `PyNccl` comms is 100% idle!** |

- **Why `VLLM_SHARE_PYNCCL_COMMS=1` deserves re-screening on `NCCL 2.32.3`:**
  - `VLLM_SHARE_PYNCCL_COMMS` defaults to `False` (`envs.py:407`), so `_EP` still allocates a completely unused **2nd `PyNcclCommunicator`** (`ncclCommInitRank` + warmup `all_reduce` + `NCCL_BUFFSIZE=4 MiB` channel rings + IB QPs) over the exact same `[0..TP-1]` ranks before CUDA graph capture!
  - Although `experiments/2026-11-21-share-pynccl-comms` measured grid-neutral (`-0.043%`) on `1126` (`NCCL 2.30.7`), `NCCL 2.32.3` allocates larger per-communicator metadata (which previously contributed to `tp3-switched` hitting memory floors in `TODO.md` line 260) and `dgx1` currently sits at `4.62 GiB` `MemAvailable` trough. Enabling `VLLM_SHARE_PYNCCL_COMMS=1` eliminates the 2nd eager NCCL communicator cleanly with zero code changes (`cuda_communicator.py:36-71` already supports it).
- **NCCL `2.32.3` GIN / LSA / Symmetric Memory applicability:**
  - `tp3.json` explicitly disables `NCCL_GIN_ENABLE=0`, `NCCL_MNNVL_ENABLE=0`, `NCCL_RMA_DISABLE=1`, `NCCL_COLLNET_ENABLE=0`, `NCCL_PAT_ENABLE=0`.
  - **GIN (`ncclGinPlugin_v14`) / RMA:** GB10 + ConnectX-7 has no GPU-direct NIC doorbell bypass over NVLink (UMA integrated GPU with PCIe-attached CX-7); `sparknet`'s host-proxy one-shot RoCE runtime already handles sub-2 MiB decode collectives with deterministic rank-order FP32 reduction, whereas NCCL GIN is aimed at multi-node NVLink/InfiniBand GPUDirect Async (`mlx5dv` GPU-posted WQEs) and does not guarantee rank-ordered BF16→FP32 single-round reduction.
  - **LSA (`VLLM_DS41_LSA`):** Already audited and kept opt-in (`TODO.md` line 62).

---

## Section 2: Network Transfer Wastage Audit (`sparknet 0.6.0` + `0002` + `spark_ds41`)

### 2.1 Complete Byte-Level Accounting of Every Decode Collective per Step (`DeepSeek-V4.1-Flash`: 40 Target Layers + 3 DSpark Layers)

Notation: `M` = verified rows (`1x6 → 6`, `8x6 → 48`, `16x6 → 96`), `R` = active requests (`1`, `8`, `16`). `DECODE_ROWS = 64` (`gemm.py:2627`). Every listed collective below runs through **`sparknet 0.6.0` one-shot RoCE** (`<= 2 MiB`).

| Collective Site | Op | Calls / Step | Per-Rank Payload Shape & Dtype | Bytes / Rank / Call (`TP4` / `TP3`) | TP3 Zero-Pad Waste | `1x6` Total Sent / Rank (`TP4` / `TP3`) | `8x6` Total Sent / Rank (`TP4` / `TP3`) |
|---|---|---:|---|---|---|---|---|
| **Target Attention `wo_b`** (`attention.py:2747`) | `oneshot_allreduce` | **40** | `[M, 5120]` BF16 | `10,240 * M` B (both) | `0%` *(zero-padded heads already reduced locally in `wo_b`)* | `2,457.6 KB` / `2,457.6 KB` | `19,660.8 KB` / `19,660.8 KB` |
| **Target FFN / MoE** (`moe.py`) | `oneshot_allreduce` | **40** | `[M, 5120]` BF16 | `10,240 * M` B (both) | `0%` | `2,457.6 KB` / `2,457.6 KB` | `19,660.8 KB` / `19,660.8 KB` |
| **Target `embed_tokens`** (`model.py:1003`) | `oneshot_allreduce` | **1** | `[M, 5120]` BF16 | `10,240 * M` B (both) | `0%` | `61.4 KB` / `61.4 KB` | `491.5 KB` / `491.5 KB` |
| **Target `fused_wqa_wkv`** (`attention.py:383`, **`M <= 64`**) | `oneshot_allgather` | **40** *(0 if `M>64`)* | TP4: `[M, 448]` BF16<br>TP3: `[M, 608]` BF16 | `896 * M` B / `1,216 * M` B | **`+1.79%`** (`1792→1824`, +32 cols) + non-contig slice | `215.0 KB` / `291.8 KB` | **`1,720.3 KB` / `2,334.7 KB`** |
| **Engram `interleaved_rows`** (`engram.py:466`, L1 & L14) | `oneshot_allgather` | **2** | TP4: `[M, 1536]` BF16<br>TP3: `[M, 2048]` BF16 | `3,072 * M` B / `4,096 * M` B | `0%` (`24` divides both 3 and 4) | `36.9 KB` / `49.2 KB` | `294.9 KB` / `393.2 KB` |
| **Engram `wkv`** (`engram.py:1217`, L1 & L14) | `oneshot_allgather` | **2** | TP4: `[M, 6400]` BF16<br>TP3: `[M, 8544]` BF16 | `12,800 * M` B / `17,088 * M` B | **`+0.125%`** (`25600→25632`, +32 cols) | `153.6 KB` / `205.1 KB` | `1,228.8 KB` / `1,640.4 KB` |
| **Compressor (L2, L8, L14, L20)** (`compressor.py:246`) | *(replicated BF16)* | **0** (`TP<=4`) | — | `0 B` | `0%` | `0 B` | `0 B` |
| **Target Verify / Sampler** (`greedy_verification.py:118`) | `oneshot_allgather` | **1** *(greedy)* / **2** *(temp)* | `[M, 4]` FP32 (`PAIR_WIDTH=4`, 16 B/row) | `16 * M` B | `0%` | **`96 B`** | **`768 B`** |
| **DSpark `main_proj`** (`dspark.py:335`) | `oneshot_allgather` | **1** | TP4: `[R, 1280]` BF16<br>TP3: `[R, 1728]` BF16 | `2,560 * R` B / `3,456 * R` B | **`+1.25%`** (`5120→5184`, +64 cols) | `2.6 KB` / `3.5 KB` | `20.5 KB` / `27.6 KB` |
| **DSpark 3 Layers (`wo_b` + `ffn`)** (`dspark.py:350`) | `oneshot_allreduce` | **6** *(3 attn + 3 MoE)* | `[R, 5120]` BF16 *(anchor rows)* | `10,240 * R` B | `0%` | `61.4 KB` / `61.4 KB` | `491.5 KB` / `491.5 KB` |
| **DSpark 3 Layers `fused_wqa_wkv`** (`attention.py:569`) | *(replicated)* | **0** (`disable_tp=is_draft`) | — | `0 B` | `0%` | `0 B` | `0 B` |
| **DSpark 5× Markov Greedy Steps** (`dspark.py:786`) | `oneshot_allgather` | **5** | `[R, 4]` FP32 (`16 B/req`) | `16 * R` B | `0%` | **`80 B`** (`5 × 16 B`) | **`640 B`** (`5 × 128 B`) |
| **Adaptive Verification Confidence** (`adaptive_verification.py:358`) | *(ELIDED!)* | **0** | — | **`0 B`** | `0%` | **`0 B`** | **`0 B`** |
| **TOTAL per Decode Step (`M <= 64`)** | **87 AR + 51 AG = 138 ops** | **138** *(139 sampled)* | — | — | **Negligible (`<0.2%` of total bytes)** | **`5.45 MB` (TP4) / `5.59 MB` (TP3)** | **`43.57 MB` (TP4) / `44.70 MB` (TP3)** |

*(At `M = 96` (`16x6`), `fused_wqa_wkv` exceeds `DECODE_ROWS = 64` and switches to local replicated projection, dropping total collectives from **138 → 98 ops/step** (`87 AR + 11 AG`).)*

### 2.2 Key Findings from the Collective Byte Accounting
1. **`TODO.md` Decode #12 (`adaptive_verification` NCCL confidence broadcast) IS ALREADY RESOLVED in `-r55`:**
   - Verified across `tilelang/confidence.py:399` (`TileLangConfidenceHead.tp_invariant = True`), `spec_decode/acceptance_estimator.py:471` (`tp_invariant = True`), `spec_decode/dspark.py:472`, and `0002` `cuda_communicator.py:156` (`rank_order_reduce_scatter = self._roce_policy = True`): the guard in `adaptive_verification.py:350-358` **completely elides the broadcast on every decode step (`0` bytes, `0` µs)**!
   - Even when `tp_invariant=False` (fallback paths), `0002` already routed `CudaCommunicator.broadcast()` to `_broadcast_one_shot()` (`sparknet`), not NCCL.
2. **TP3 zero-padded channels over RoCE are negligible (`<0.2%` of total wire bytes):**
   - TP3's attention head padding (`64 → 72` heads, `8 → 9` groups) is **NOT transmitted over RoCE** — `wo_b` already projects locally back to `hidden_size = 5120` before `all_reduce`.
   - The only TP3 padded columns sent over RoCE are `fused_wqa_wkv` (`+32` cols = `+1.79%`, `+76.8 KB/step` at `1x6`, `+614 KB/step` at `8x6`), `engram.wkv` (`+32` cols = `+0.125%`, `+51.5 KB` total TP3 vs TP4 ratio diff, only `0.4 KB` actual pad at `1x6`), and `dspark.main_proj` (`+64` cols = `+1.25%`). Not worth complex asymmetric TP3 gather code.
3. **The real network bottleneck in decode is PER-OP LATENCY across 138 synchronous RoCE collectives/step — especially the 40× `fused_wqa_wkv` `all_gather`s at `M=48..64` and the 6–7 tiny (`16–256 B`) vocab/Markov `all_gather`s:**
   - At `M = 64` (`16x4`) or `M = 48` (`8x6`), `fused_wqa_wkv` pays **40 synchronous RoCE `all_gather`s** (`56 KiB` TP4 / `76 KiB` TP3 each = `~1.0–1.2 ms/step`), right at or above the break-even cost of projecting the extra 6.1–6.9 MiB of local FP8 weights (`~26.6–29.9 µs/layer` at `230 GB/s`) with zero network sync and zero TP3 non-contiguous `[:1792]` slice copies. Lowering `fused_wqa_wkv`'s sharding threshold from `DECODE_ROWS = 64` to `32` (or `16–32`) is a clean, 1-line A/B lever for `c8`/`c16`.
4. **SP Prefill collectives (`sp_prefill.py`):** Already highly optimized (MXFP8 `q` + 528B SWA gather, `WO-A` MXFP8 local exchange overlapped with `WO-B`, unreduced `RankOrderParts` folded directly into `mhc.post_pre`, and `interleaved_sp_rows` all-to-all for disk Engram). No major byte wastage found on SP prefill.

### 2.3 `sparknet 0.6.0` `_roce_proxy.c` & `_device.py` Micro-Audit (Concrete Latency Wins!)

Inspecting `src/sparknet/sparknet/oneshot/{_roce_proxy.c,_device.py,_oneshot_tilelang.py,runtime.py}` revealed **four concrete inefficiencies**:

1. **`max_inline_data = 16` and `data_wr.send_flags = 0` (`_roce_proxy.c:570,937`):**
   - Empirically probed on `dgx4` (`rocep1s0f0`): ConnectX-7 supports **`max_inline_data = 572 bytes`**.
   - Currently `_roce_proxy.c` caps `max_inline_data = 16` and ONLY sets `IBV_SEND_INLINE` on the 4-byte `flag_wr`, NEVER on `data_wr`!
   - Every tiny `all_gather` (target greedy pairs `16–96 B`, sampled verification stats/pairs `16–256 B`, 5× DSpark Markov greedy pairs `16–256 B`, `gpu_sink` alternates `16–256 B`, and `c1` 1-row `fused_wqa_wkv` stripe fragments `448 B`) forces ConnectX-7 to perform an extra PCIe DMA read from host RAM instead of embedding the payload directly in the BlueFlame WQE!
   - **Fix:** Request `max_inline_data = 512` (clamped to queried QP cap) and set `data_wr.send_flags = IBV_SEND_INLINE` whenever `stripe_bytes <= hca->max_inline_data`.
2. **Zero-byte stripe fragments still post full RDMA `flag_wr`s (`_roce_proxy.c:927,968-980,1044`):**
   - For a 16-byte `all_gather` (`1x` DSpark Markov step, 5×/step!), `stripe_range(16, width=2)` gives lane 0 `16 B` and lane 1 **`0 B`** — yet `post_fragment()` STILL posts a separate 4-byte `flag_wr` on lane 1 (and on `tp4-ring`, splits a 16 B message into **4 separate flag writes + 4 relay fragments**!), and the GPU waits for all lanes' flags!
   - **Fix:** For small messages (`nbytes <= 512` or `nbytes < width * 64`), route on a single lane (or encode `single_lane` in a high bit of `ctrl[4 + slot]`) so tiny collectives post 1 inline WQE instead of 2–4.
3. **100% `IBV_SEND_SIGNALED` + unconditional `drain_cq` on every op (`_roce_proxy.c:916,1135-1140`):**
   - Every single `flag_wr` on every peer and every stripe sets `IBV_SEND_SIGNALED` (causing the NIC to DMA-write a 64-byte CQE over PCIe for every fragment), and `post_op()` calls `drain_cq()` on every HCA after every collective.
   - Signaling only every `K`-th fragment per QP (e.g. `K = 16`, since `ROCE_SEND_DEPTH = 256` and `outstanding` cap is `64`) eliminates **93.75% of PCIe CQE traffic** and `ibv_poll_cq` overhead on the hot path!
4. **Device-side `_device.py` / `_oneshot_tilelang.py` check:**
   - Protocol is already lean (`roce_fence_sc_sys`, `roce_wait_peers` with only block 0 polling sys flags while other blocks poll GPU-scope `arrival`, `annotate_min_blocks_per_sm(3)` keeping 40 regs/thread, 16-byte aligned `PAIR_WIDTH = 4` taking `_direct_gather_layout` with zero scratch copy).
   - One subtle note: `roce_tail` (`_device.py:345`) does `roce_fence_sc_gpu()` AFTER `_oneshot_tilelang.py` already called `roce_fence_sc_gpu()` before `T.sync_threads()` — one redundant `fence.sc.gpu` per collective (minor, ~0.2 µs).

### 2.4 `shm_broadcast.py` Audit (`PR #795` Status)
- **Confirmed MISSING in `vllm 0.34.1`:** `src/vllm/vllm/distributed/device_communicators/shm_broadcast.py:1041` unconditionally executes `self._spin_condition.notify()` (`local_notify_socket.send(b"\x00")`) on every `MessageQueue.enqueue()` call, even when rank-0's local reader is actively polling within `SHM_SPIN_BUSY_LOOP_S = 0.002` (2 ms).
- **Fix:** Add an atomic/shared-memory `reader_parked` byte (one per local reader in `ShmRingBuffer` metadata) set right before `self.poller.poll()` and cleared on wakeup; skip `self._spin_condition.notify()` in `enqueue()` when no local reader is parked (with full memory fence between `metadata_buffer[0] = 1` and checking `reader_parked` to guarantee zero lost wakeups).

---

## Section 3: Energy & Power Wastage Audit (Live Measurements on `dgx4`)

### 3.1 `dgx4` Hardware Idle Profile (Measured Directly)
- **CPU:** 20 cores (`cpu0..4, 10..14` Cortex-A725 @ `2.808 GHz`; `cpu5..9, 15..19` Cortex-X925 @ `3.900 GHz`).
- **Governor:** `nv-cpu-governor.service` sets **`performance`** across all 20 cores (`scaling_available_governors`: `conservative ondemand userspace powersave performance schedutil`).
- **`cpuidle` LPI states (critical discovery!):**
  - `state0` (`LPI-0`): latency `0 µs`, target residency **`0 µs`** (shallow WFI, no power gating)
  - `state1` (`LPI-1`): latency `42 µs`, target residency **`1,930 µs` (`1.93 ms`)**
  - `state2` (`LPI-2`): latency `231 µs`, target residency **`2,542 µs` (`2.54 ms`)**
  - `state3` (`LPI-3`): latency `433 µs`, target residency **`2,542 µs` (`2.54 ms`)** *(deep core/cluster power-gating)*
- **NVMe APST:** `default_ps_max_latency_us = 100000` (100 ms, APST active).
- **Fan controller:** `dgx-fan-control.service` polls every `2.0 s` (`0.0%` CPU).

### 3.2 Empirical GPU Power, CPU Wakeups, `LPI-3` Residency & First-Doorbell Latency on `dgx4`

Measured with a clean C + `libibverbs` + PyTorch CUDA harness replicating `sparknet 0.6.0`'s exact pinned GPU-mapped doorbell (`ctrl[0]`) + IB CQ polling on Cortex-X925 `cpu5` (10 s settle + 8 s measurement window per state, plus an independent 30 s silent CUDA-context decay test with zero `nvidia-smi` polling):

| State on `dgx4` | GPU P-State / Clock / Power | `cpu5` `LPI-0` | `cpu5` `LPI-3` (Deep Sleep) | Cluster `cpu5..9` Avg `LPI-3` | Proxy `vol_ctx/s` (`sleeps/s`) | Proxy `ibv_poll_cq/s` | Active Burst Lat (p50) | 10 ms Idle Lat (p50) | 100 ms Idle Lat (p50) | 600 ms Idle Lat (p50 / max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **State 0: Bare idle host (no CUDA ctx)** | **`P8` / `208 MHz` / `4.30 W`** | `1.4%` | **`96.5%`** | `~99%` | — | — | — | — | — | — |
| **State 1: Idle CUDA ctx + pinned `ctrl` (NO proxy)** | **`P0` / `2,411 MHz` / `10.65 W`** *(also `10.63 W` after 20 s silent idle)* | `0.2%` | **`90.9%`** | `96.5%` | — | — | — | — | — | — |
| **State 2: Stock `sparknet 0.6.0`** (`20M` spins → `20 µs` nap + `cq_poll` / 64) | `P0` / `2,411 MHz` / `10.68 W` | **`96.7%`** | **`0.0%`** | **`77.8%`** | **`13,958/s`** *(~71 µs w/ 50 µs slack)* | **`218/s`** | `0.66 µs` | `0.6 µs` *(still 100% spin!)* | `24.8 µs` | `22.7 / 68.8 µs` |
| **State 3: Progressive Backoff A** (`1 ms` spin → `20 µs` to `50 ms` → `200 µs` to `250 ms` → **`3 ms`**, no idle `cq_poll`) | `P0` / `2,411 MHz` / `10.71 W` | **`2.3%`** | **`92.2%`** | **`95.7%`** | **`288/s`** (**`-97.9%` / `48×` less**) | **`0/s`** | `0.86 µs` | `19.5 µs` | `103.9 µs` | `1.33 / 3.07 ms` |
| **State 4: Progressive Backoff B** (`1 ms` spin → `20 µs` to `50 ms` → `200 µs` to `250 ms` → **`5 ms`**, no idle `cq_poll`) | `P0` / `2,411 MHz` / `10.67 W` | **`1.9%`** | **`94.8%`** | **`98.8%`** | **`183/s`** (**`-98.7%` / `76×` less**) | **`0/s`** | **`0.54 µs`** | `36.7 µs` | `104.1 µs` | `1.00 / 4.72 ms` |

### 3.3 Exact Energy & Idle-Burn Attribution (Every Subsystem Checked)

1. **`sparknet` `_roce_proxy.c` (`20 µs` `nanosleep` + `ROCE_IDLE_SPINS = 20,000,000`):** **#1 FIXABLE IDLE CPU/ENERGY BUG.**
   - `20 µs` (`~71 µs` with default 50 µs kernel timer slack) is **36× shorter** than GB10's `LPI-3` target residency (`2,542 µs`), so stock `sparknet 0.6.0` **permanently blocks `LPI-1`/`LPI-2`/`LPI-3` (`0.0% LPI-3`)** on a 3.90 GHz Cortex-X925 core and prevents cluster-level deep sleep (`77.8%` vs `98.8%`).
   - Additionally, `ROCE_IDLE_SPINS = 20,000,000` burns 100% of a 3.90 GHz X925 core for ~80–120 ms after every burst, and `idle % 64 == 0` polls `ibv_poll_cq()` **218 times/s forever** even when `outstanding == 0`.
   - **Recommended fix in `_roce_proxy.c`:**
     - Replace iteration-counted `ROCE_IDLE_SPINS` with wall-clock `CLOCK_MONOTONIC_RAW` progressive backoff:
       - `0 .. 2 ms` idle: tight spin (`yield`) — covers every intra-step collective gap at `0.5–0.8 µs` latency.
       - `2 ms .. 50 ms` idle: `nanosleep(20 µs)` — covers back-to-back steps / short turns with `~20–35 µs` wakeup.
       - `50 ms .. 250 ms` idle: `nanosleep(200 µs)` — `~104 µs` wakeup.
       - `> 250 ms` idle: `nanosleep(3–5 ms)` (optionally `10 ms` after `5 s`) — exceeds GB10's `2.542 ms` `LPI-3` residency threshold, restoring **`92–95%+ LPI-3`** and cutting wakeups **`48×–76×`**, at a one-time cold-burst cost of `1.0–1.3 ms` p50 (`<1.2%` of 110 ms TTFT; `0 µs` on all subsequent collectives).
     - Gate `drain_cq(c, h)` in the idle branch on `total_outstanding > 0` (`0/s` idle `ibv_poll_cq`).
2. **GPU `P0` (`10.63 W` @ `2,411 MHz`) vs `P8` (`4.34 W` @ `208 MHz`):** **PROVED TO BE THE OPEN CUDA CONTEXT ITSELF, NOT `sparknet-proxy`.**
   - In our silent 30-second test (`task-200`) with zero `nvidia-smi` polling and zero proxy thread, simply opening a CUDA context (`torch.zeros(16, device="cuda")`) locked GB10 at `P0, 2,411 MHz, 10.63 W` indefinitely until process exit (when it returned immediately to `P8, 208 MHz, 4.34 W`).
   - Reclaiming this `+6.3 W/node` (`+25.2 W` on 4 nodes) during idle periods requires either NVIDIA driver fix / idle clock-limit policy or vLLM sleep/context-release, not proxy changes.
3. **`engram_rows/_reader.c`:** **CLEAN WHEN IDLE.**
   - Verified lines 776 & 375–399: idle worker threads block cleanly on `pthread_cond_wait(&queue.wake, &queue.mutex)` (**0 wakeups/s when idle**). Its `PR_SET_TIMERSLACK=1` + `10 µs` `nanosleep` loop only runs *during an active step* waiting on GPU token hashes.
4. **`shm_broadcast.py` `SpinCondition`:** **CLEAN WHEN IDLE.**
   - Spins for `2 ms` after a read, then parks on `zmq.Poller.poll(timeout=5000)` (**0.2 wakeups/s when idle**). Only active-path improvement is skipping `notify()` while readers spin (`PR #795`, Section 2.4).
5. **`scripts/memguard.sh` & `scripts/memguard-start.sh`:** **ALREADY FIXED ON THIS BRANCH (`dfly2`).**
   - `memguard.sh` already caches `container_pid` + `starttime` and reads `/proc/<pid>/stat` and `/proc/meminfo` via pure bash builtins with **zero forks** per 2 s poll; `memguard-start.sh` already pins it to efficiency cores **`AllowedCPUs=0-4`** (Cortex-A725). (`TODO.md` line 431's note that `#1134` part 3 was uncarried is now out of date on `dfly2`.)
6. **`vllm` `EngineCore` idle loop (`v1/engine/core.py:2027-2045`):** **CLEAN WHEN IDLE.**
   - With `DP=1` (`process_input_queue_block=True`), `EngineCore` blocks cleanly on `self.input_queue.get(block=True)` with **0 wakeups/s** when idle.
7. **`nv-cpu-governor.service`:** Locks all 20 cores to `performance` (`2.808 / 3.900 GHz`). Because container serving is pinned to P-cores `--cpuset-cpus=5-9,15-19`, E-cores `0-4,10-14` run at max 2.808 GHz unnecessarily; switching E-cores (or idle policy) to `schedutil` is a host-level owner decision.
