# DGX2 Verification Report: L2 Prefetch Persistence/Pacing, Single `cudaGraphExec_t` (`0x08`), and GLP-27 CUDA 13.5 `IF` Nodes

- **Host:** `dgx2` exclusively (`NVIDIA GB10`, 48 SMs, `24.00 MiB` L2, `18.00 MiB` max persisting L2, **`4.50 MiB` driver default persisting L2**)
- **Image:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`PyTorch 2.16.0.dev20261116+cu135`, `CUDA 13.5`, driver `580.178.04`)
- **Methodology:** 60-iteration alternating interleaved paired A/B (`AB / BA`) with explicit L2 flush + `cuCtxResetPersistingL2Cache()` between samples; isolated clean subprocesses for GPU/RSS memory accounting.
- **Artifacts & Receipts (this directory):**
  - Scripts: `bench_l2_prefetch.py`, `bench_single_exec.py`, `bench_glp_if.py`, `bench_verify_extra.py`
  - JSON receipts: `l2_prefetch_results.json`, `single_exec_results.json`, `glp_if_results.json`, `verify_extra_results.json`
- **Cleanup:** Temporary container `graph-glp-l2-dgx2` and `/tmp/graph-glp-l2` removed on `dgx2` (`nvidia-smi` idle, zero stray containers/files); zero edits made inside `packages/spark_ds41/`.

---

## Executive Summary & Verdicts

| # | Proposal | Measured Result on GB10 (`dgx2`) | Verdict |
|---:|---|---|---|
| **1a** | **`CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 12 MB` + `cuCtxResetPersistingL2Cache()` at prefill entry** | Decode 40L (`wo200`): **`-204.8` to `-402.2 µs/40L`** vs `0 MB` (**`-177` to `-283 µs/40L`** vs GB10's `4.5 MB` driver default) across all `M=6/32`, short & long ctx. **CRITICAL:** without `cuCtxResetPersistingL2Cache()` before prefill, stale `evict_last` lines cause **`+23.1%` (at shipped `4.5 MB` default!) to `+35.5%` (at `12 MB`)** regression on `M=512, K=5120, N=4096` MXFP8 prefill GEMMs; calling `cuCtxResetPersistingL2Cache()` (`1.97 µs`, non-blocking) **eliminates 100% of prefill regression** (`-0.76%` vs `0 MB`!). | **PROMOTE** *(MUST pair with `cuCtxResetPersistingL2Cache()` on prefill entry!)* |
| **1b** | **Slowing `WO`/`COMP` pacing to `400–600 ns`** | Long-ctx (`sparse_mla=45 µs`): `400 ns` gains `-93..-174 µs/40L`, `600 ns` regresses `+240..+519 µs`. **Short-ctx (`sparse_mla=10 µs`, `c1` servebench): `400 ns` regresses `+903..+1,083 µs/40L (+7.3%..+8.3%)`, `600 ns` regresses `+1,916..+2,879 µs/40L (+15.4%..+22.4%)`!** Slow `WO` overflows `sparse_mla + wo_a` and stalls `FFN` behind it on the single FIFO `pf_stream`. | **REJECT** *(keep `200 ns` default)* |
| **1c** | **`VLLM_L2_PREFETCH_GRID=2` in `config/cluster.json`** | Completely dead (`l2_prefetch_kernel.py:84` hardcodes `T.Kernel(1, threads=32)` and `blockIdx.x != 0` return). Wiring 2 CTAs previously regressed live TP4 decode by `+1.43 ms/40L` (`c61-r14`). | **PROMOTE (cleanup): REMOVE** dead env from `cluster.json` |
| **2a** | **Drop-in `PriorityCUDAGraph(keep_graph=False)` (`0x08`, 1 exec, 0 template)** | PyTorch 2.16 `keep_graph=True` already defers PyTorch's `cudaGraphExec_t` (`_has_graph_exec=False`), **but retaining `cudaGraph_t` wastes `+111.0 MiB` GPU (`+1.370 MiB/graph`) and `+108.0 MiB` RSS across `81 × 1,200`-node graphs** (`~201–256 MiB` across `147–187` FULL graphs!). Overriding `CUDAGraph.instantiate()` with `keep_graph=False` creates **1 `cudaGraphExec_t (0x08)`**, destroys `cudaGraph_t` via `capture_end_post()`, passes 81-graph pool/reset/re-capture stress tests with `resv 6.00 -> 2.00 MiB` and zero corruption. | **PROMOTE** *(1-line drop-in for all 4 graph wrappers)* |
| **2b** | **CUDA 13.5 Conditional `IF` Nodes for GLP-27 (`54` sites)** | `cudaGraphInstantiateWithFlags(..., 0x08)` **succeeds** and is **100% bit-exact** (`torch.equal`). **HOWEVER:** 54 baseline PDL-chained no-op GLP launches (`rows==0`) cost only **`28.4–37.4 µs`** (`0.53–0.69 µs/launch`), whereas 54 PyTorch `begin_capture_to_if_node` nodes cost **`+348.7..+376.8 µs` SLOWER** when `cond=0` (and **`+504..+552 µs` slower** when `cond=1`)! Even a raw CUDA 13.5 single-setter kernel (`1` launch setting all 54 handles) still costs **`+268.0..+292.5 µs` SLOWER** (`5.5–6.1 µs` hardware floor per skipped `IF` node — **~10× worse than baseline**). | **REJECT** *(hard reject; gate `wait_sinkhorn` by `idx in self.glp.layers` in `model.py:1226-1228` instead)* |

---

## 1. L2 Prefetch Persistence (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`) & Pacing Audit

### 1.1 Hardware Discovery on GB10 (Driver 580.178.04 / CUDA 13.5)
- `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 25,165,824 B` (**`24.00 MiB`**)
- `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 18,874,368 B` (**`18.00 MiB`**)
- **Driver default `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` = `4,718,592 B` (`4.50 MiB`), NOT `0 MB`!**
  - This corrects the assumption in `l2_prefetch_base.py:39` and explains why shipped production already has a `4.50 MiB` set-aside active (and why an un-reset prefill step right after decode *already* pays a `+23%` L2 starvation penalty on `N=4096` GEMMs!).

### 1.2 Multi-Layer Decode Pipeline Simulation (60-iter alternating A/B, 4 cold-L2 layers × 10 = 40L)

Pipeline per layer (4 rotating cold-L2 weight sets = `164 MB >> 24 MiB L2`, captured with `0x08` priority):
`q_a_kv (608,5120)` → `q_b (3072,2048)` → **[issue `WO` `15 MB` @ `200/400/600 ns`]** → `sparse_mla` (`short`: `10 µs + 1.5 MB KV`; `long`: `45 µs + 12 MB KV`) → `wo_a (1024,4096,g=2)` → `wo_b (5120,2048)` → **[issue `FFN` `12 MB` @ `200 ns`]** → `RoCE allreduce (35 µs)` + `mHC (4 µs)` → `router (bf16_gemm_partials + route_partials)` → `shared_mlp` (`aux_stream -3`) overlapping `routed_moe (22 MB DRAM)` → **[issue `NEXT` `12 MB` @ `200 ns`]** → `RoCE allreduce (35 µs)` + `mHC (4 µs)`.

#### A. Persistence Sweep (`WO = 200 ns`, 40-Layer Scaled Net Wall-Time Delta vs `0 MB`)

| Regime | `no_pf (0 MB)` → `wo200 (0 MB)` | `0 → 4 MB` | `0 → 4.5 MB` *(driver default)* | `0 → 8 MB` | **`0 → 12 MB`** | **`12 MB` vs `4.5 MB` default** |
|---|---:|---:|---:|---:|---:|---:|
| **`M=6`, short ctx (`10 µs` sMLA)** | `-3,046.6 µs` | `-11.0 µs` (`-0.09%`) | `-28.2 µs` (`-0.23%`) | `-127.2 µs` (`-1.02%`) | **`-204.8 µs` (`-1.65%`, ±15.6)** | **`-176.6 µs`** |
| **`M=6`, long ctx (`45 µs` sMLA)** | `-2,621.9 µs` | `-81.9 µs` (`-0.57%`) | `-78.7 µs` (`-0.54%`) | `-252.6 µs` (`-1.74%`) | **`-357.6 µs` (`-2.47%`, ±85.1)** | **`-278.9 µs`** |
| **`M=32`, short ctx (`10 µs` sMLA)** | `-2,877.4 µs` | `-77.1 µs` (`-0.59%`) | `-66.2 µs` (`-0.51%`) | `-165.4 µs` (`-1.27%`) | **`-226.7 µs` (`-1.73%`, ±15.0)** | **`-160.5 µs`** |
| **`M=32`, long ctx (`45 µs` sMLA)** | `-2,455.7 µs` | `-129.4 µs` (`-0.85%`) | `-118.9 µs` (`-0.78%`) | `-300.6 µs` (`-1.98%`) | **`-402.2 µs` (`-2.65%`, ±80.2)** | **`-283.3 µs`** |

**Conclusion:** `PERSIST_L2 = 12 MB` wins **monotonically in all 4 decode regimes** (`-161` to `-283 µs/40L` over shipped `4.5 MB` default; `-205` to `-402 µs/40L` over `0 MB`), protecting `evict_last` lines for `wo_b`, `shared_mlp`, and `next.q_a_kv/q_b` from eviction by intervening `sparse_mla` KV reads and `22 MB` routed MoE streams.

#### B. `WO` Window Pacing Sweep (`200 ns` vs `400 ns` vs `600 ns`, 40-Layer Scaled Delta)

| Regime | `wo200 → wo400` @ `4.5 MB` | `wo200 → wo400` @ `12 MB` | `wo200 → wo600` @ `4.5 MB` | `wo200 → wo600` @ `12 MB` |
|---|---:|---:|---:|---:|
| **`M=6`, short ctx (`10 µs` sMLA)** | **`+1,020.8 µs (+8.23%)`** | **`+915.5 µs (+7.48%)`** | **`+1,926.2 µs (+15.54%)`** | **`+2,375.7 µs (+19.44%)`** |
| **`M=32`, short ctx (`10 µs` sMLA)** | **`+1,083.2 µs (+8.33%)`** | **`+1,023.2 µs (+7.96%)`** | **`+2,532.8 µs (+19.46%)`** | **`+2,879.2 µs (+22.41%)`** |
| **`M=6`, long ctx (`45 µs` sMLA)** | `-124.2 µs (-0.86%)` | `-125.8 µs (-0.89%)` | `+412.0 µs (+2.86%)` | `+518.9 µs (+3.68%)` |
| **`M=32`, long ctx (`45 µs` sMLA)** | `-130.1 µs (-0.86%)` | `-130.4 µs (-0.88%)` | `+153.8 µs (+1.02%)` | `+259.4 µs (+1.76%)` |

**Why `400–600 ns` fails catastrophically on short context:** At `15 MB`, `400 ns` takes `109 µs` and `600 ns` takes `152 µs`, far exceeding `sparse_mla (10 µs) + wo_a (30 µs)`. As a result: (1) `wo_a`/`wo_b` miss L2, and (2) `WO` blocks the single FIFO `pf_stream`, delaying `FFN` past the attention all-reduce! Because captured FULL decode graphs are shared across all context lengths (`1K..1M`), `400–600 ns` would severely regress short-context `c1`/`c16` serving. **Keep `200 ns` default.**

### 1.3 Prefill MXFP8 GEMM Safety Check (`M=512, K=5120, N=4096` and `N=2048`, Synchronized L2 Flush)

Production `gemm.fp8_prefill_config` (`block_M=128, block_N=128, block_K=128, num_stages=2`), 60-iter alternating A/B (40-iter for 4 consecutive GEMMs) comparing `0 MB` vs `4 / 4.5 / 8 / 12 MB`:

| Shape & L2 State | `0 MB → 4 MB` | `0 MB → 4.5 MB` *(driver default)* | `0 MB → 8 MB` | `0 MB → 12 MB` |
|---|---:|---:|---:|---:|
| **`N=4096` (`20.97 MB` W) — `clean_sync`** | `+0.30 µs (+0.11%)` | `-1.10 µs (-0.41%)` | `-5.14 µs (-1.92%)` | **`-9.70 µs (-3.64%)`** |
| **`N=4096` — `dirty_no_reset` (1 GEMM after decode pf)** | **`+53.57 µs (+20.0%)`** | **`+54.45 µs (+20.3%)`** | **`+79.17 µs (+29.7%)`** | **`+84.08 µs (+31.5%)`** |
| **`N=4096` — `dirty_with_reset` (`cuCtxResetPersistingL2Cache`)** | `+0.00 µs (+0.00%)` | `-1.07 µs (-0.43%)` | `-6.00 µs (-2.42%)` | **`-7.63 µs (-3.08%)`** |
| **`N=4096` — `4gemms_dirty_no_reset` (4× consecutive GEMMs)** | **`+223.5 µs (+23.0%)`** | **`+224.2 µs (+23.1%)`** | **`+329.4 µs (+33.8%)`** | **`+345.7 µs (+35.5%)`** |
| **`N=4096` — `4gemms_dirty_with_reset`** | `-0.67 µs (-0.07%)` | `-0.69 µs (-0.08%)` | `-5.42 µs (-0.61%)` | **`-6.78 µs (-0.76%)`** |
| **`N=2048` (`10.49 MB` W) — `clean_sync`** | `+0.77 µs (+0.46%)` | `+0.08 µs (+0.05%)` | `-11.23 µs (-6.73%)` | **`-19.15 µs (-11.5%)`** |
| **`N=2048` — `4gemms_dirty_no_reset`** | `+8.13 µs (+1.82%)` | `+7.90 µs (+1.77%)` | `+8.16 µs (+1.82%)` | `+7.60 µs (+1.70%)` |
| **`N=2048` — `4gemms_dirty_with_reset`** | `+1.58 µs (+0.36%)` | `+0.40 µs (+0.09%)` | `-5.42 µs (-1.23%)` | **`-5.50 µs (-1.24%)`** |

- **`cuCtxResetPersistingL2Cache()` latency:** **`1.97 µs`** idle (`~319 µs` when `19.8 ms` of GEMMs are in flight — **non-blocking**, does NOT drain the GPU queue!).
- **Critical Production Takeaway:** Calling `cuCtxResetPersistingL2Cache()` once at prefill entry (when `num_tokens > _MAX_TOKENS` and a prior decode step issued prefetches) not only makes `PERSIST_L2 = 12 MB` **100% prefill-safe**, it also **fixes a pre-existing `+23.1%` prefill GEMM penalty** on `N=4096` GEMMs caused by GB10's `4.5 MB` driver default!

### 1.4 Clean Wiring & Dead Config Cleanup
1. **Remove `"VLLM_L2_PREFETCH_GRID": "2"`** from `config/cluster.json:117` (dead env; 2-CTA launch previously caused `+1.43 ms/40L` collision regression in `c61-r14`).
2. **Wire `PERSIST_L2 = 12 MB` + `reset_persisting_l2()` on prefill entry** in `spark_ds41/tilelang/l2_prefetch_base.py` / `spark_ds41/model/l2_prefetch.py`:
   ```python
   # l2_prefetch_base.py: default to "12" on SM121 (GB10), "0" elsewhere
   def _persisting_l2_env_request() -> str:
       raw = os.getenv("VLLM_DS41_L2_PREFETCH_PERSIST_MB") or os.getenv("VLLM_GLM53_L2_PREFETCH_PERSIST_MB")
       if raw is not None:
           return raw
       if torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1):
           return "12"
       return "0"

   # Track whether decode prefetches dirtied persisting L2; reset once on transition to prefill
   def maybe_reset_persisting_l2_for_prefill(self, num_tokens: int) -> None:
       if num_tokens > _MAX_TOKENS and self._dirty_persist and self.persisting_l2_bytes > 0:
           from cuda.bindings import driver as cu
           cu.cuCtxResetPersistingL2Cache()
           self._dirty_persist = False
   ```
3. **Per-window `delay_ns`:** Easily supported if ever needed (`l2_prefetch_kernel(chunk, burst, delay_ns)` compiles in `~1 s` per `delay_ns`, and `L2PrefetchPlan` can carry `delay_ns: int = 200`), **but keep `delay_ns=200` for all windows by default** based on §1.2B.

---

## 2. Single `cudaGraphExec_t` + `UseNodePriority (0x08)` + Zero-Template Retention (`cudagraph.py`)

### 2.1 Root-Cause Clarification in PyTorch 2.16
Inspecting `torch/cuda/graphs.py:694-698` and probing live on `dgx2`:
- With `keep_graph=True`, PyTorch 2.16 does **NOT** instantiate a second `cudaGraphExec_t` during `capture_end()` (`graph._has_graph_exec == False`). A second `cudaGraphExec_t` is only created if `.instantiate()` or `.replay()` is subsequently called on the underlying `CUDAGraph`.
- **HOWEVER**, `keep_graph=True` retains the full **`cudaGraph_t` template** for the lifetime of every captured graph, wasting **`+1.37 MiB/graph`** on 1,200-node graphs (`~201–256 MiB` across `147–187` FULL graphs!).
- **Clean Solution (`PriorityCUDAGraph` subclass with `keep_graph=False`):**
  In PyTorch 2.16, `CUDAGraph.capture_end()` executes:
  `capture_end_pre()` → capture-end hooks → `if not self._keep_graph: self.instantiate()` → `capture_end_post()` (which destroys `cudaGraph_t` without requiring `_has_graph_exec == True`!).
  By overriding `instantiate()` in a `torch.cuda.CUDAGraph` subclass to call `cudaGraphInstantiateWithFlags(&exec, self.raw_cuda_graph(), 0x08)`, we get:
  - **1 `cudaGraphExec_t` (`0x08`)**, **0 PyTorch `cudaGraphExec_t`**, **0 retained `cudaGraph_t` template**,
  - **100% intact PyTorch allocator pool ownership & `reset()` lifecycle**,
  - **1-line drop-in** for `CudaGraphManager`, `BreakableCUDAGraphWrapper`, `CUDAGraphWrapper`, and `EncoderCudaGraphManager` (no changes to `with torch.cuda.graph(...)` blocks!).

### 2.2 Isolated Subprocess Memory & Pool Integrity Measurements (81 Graphs, Shared Pool)

| Mode (`81` graphs) | `torch_exec` | `prio_exec (0x08)` | `cudaGraph_t` tmpl | GPU Delta (`MiB`) | GPU/graph (`MiB`) | Host RSS (`MiB`) | Pool `resv` (`cap → reset`) | Replay / Re-capture Max Err |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **250 nodes/graph:** | | | | | | | | |
| `plain_keep_false` (`0x00`) | True | False | False | `104.06` | `1.285` | `72.06` | `6.00 → 2.00` | `1.4e-4 / 4.5e-5` |
| `shipped_keep_true_0x08` | False | True | **True** | `124.88` | `1.542` | `95.69` | `6.00 → 2.00` | `1.4e-4 / 4.5e-5` |
| `double_exec_keep_true` | True | True | True | `228.94` | `2.826` | `167.50` | `6.00 → 2.00` | `1.4e-4 / 4.5e-5` |
| **`priority_graph_0x08` (NEW)** | **False** | **True** | **False** | **`97.12`** | **`1.199`** | **`72.75`** | **`6.00 → 2.00`** | **`1.4e-4 / 4.5e-5`** |
| **1,200 nodes/graph (40L scale):** | | | | | | | | |
| `plain_keep_false` (`0x00`) | True | False | False | `504.69` | `6.231` | `328.50` | `6.00 → 2.00` | `3.0e-3 / 5.0e-4` |
| `shipped_keep_true_0x08` | False | True | **True** | `624.38` | `7.708` | `437.19` | `6.00 → 2.00` | `3.0e-3 / 5.0e-4` |
| `double_exec_keep_true` | True | True | True | `1,088.62` | `13.440` | `767.62` | `6.00 → 2.00` | `3.0e-3 / 5.0e-4` |
| **`priority_graph_0x08` (NEW)** | **False** | **True** | **False** | **`513.38`** | **`6.338`** | **`329.19`** | **`6.00 → 2.00`** | **`3.0e-3 / 5.0e-4`** |

- **Memory saved vs shipped `keep_graph=True`:** **`-27.76 MiB` (`-0.343 MiB/graph`)** at 250 nodes and **`-111.00 MiB` GPU / `-108.00 MiB` RSS (`-1.370 MiB/graph`)** at 1,200 nodes — scaling to **`~201–256 MiB` saved** across `147–187` FULL graphs (and eliminates any risk of `+464 MiB` accidental double-exec).
- **Pool safety & `reset()` verified:** All 81 graphs allocated intermediate pool tensors, survived `torch.cuda.empty_cache()` + `32 MiB` external churn + 3×81 replays, released pool memory cleanly on `.reset()` (`torch.cuda.memory_reserved(): 6.00 → 2.00 MiB`), and re-captured & replayed 10 fresh graphs into a new pool with zero corruption.

### 2.3 Exact Drop-In Implementation (`spark_ds41/runner/cudagraph.py`)
```python
class PriorityCUDAGraph(torch.cuda.CUDAGraph):
    """Single cudaGraphExec_t (UseNodePriority 0x08) with zero cudaGraph_t template retention."""

    def __new__(cls, keep_graph: bool = False, num_rng_states: int = 8):
        instance = super().__new__(cls, keep_graph=keep_graph, num_rng_states=num_rng_states)
        instance._priority_exec = ctypes.c_void_p()
        instance._priority_lib = None
        return instance

    def instantiate(self) -> None:
        raw = self.raw_cuda_graph()
        if not raw:
            super().instantiate()
            return
        lib = _get_cudart()
        exec_ptr = ctypes.c_void_p()
        rc = lib.cudaGraphInstantiateWithFlags(
            ctypes.byref(exec_ptr),
            ctypes.c_void_p(raw),
            ctypes.c_uint64(_CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY),
        )
        if rc != 0 or not exec_ptr.value:
            super().instantiate()
            return
        if self._priority_exec and self._priority_exec.value:
            lib.cudaGraphExecDestroy(self._priority_exec)
        self._priority_exec = exec_ptr
        self._priority_lib = lib

    def replay(self) -> None:
        if self._priority_exec and self._priority_exec.value:
            stream = torch.cuda.current_stream(self._capture_device).cuda_stream
            rc = self._priority_lib.cudaGraphLaunch(self._priority_exec, ctypes.c_void_p(stream))
            if rc != 0:
                raise RuntimeError(f"cudaGraphLaunch failed with error {rc}")
            return
        super().replay()

    def _destroy_priority_exec(self) -> None:
        exec_ptr = getattr(self, "_priority_exec", None)
        lib = getattr(self, "_priority_lib", None)
        if exec_ptr and exec_ptr.value and lib is not None:
            lib.cudaGraphExecDestroy(exec_ptr)
            self._priority_exec = ctypes.c_void_p()

    def reset(self) -> None:
        self._destroy_priority_exec()
        super().reset()

    def __del__(self) -> None:
        try:
            self._destroy_priority_exec()
        except Exception:
            pass
        super().__del__()
```
*(Verdict: **PROMOTE** — replace `torch.cuda.CUDAGraph(keep_graph=True)` + `instantiate_priority_graph(g)` in `cudagraph_utils.py`, and replace `torch.cuda.CUDAGraph()` in `BreakableCUDAGraphWrapper`, `CUDAGraphWrapper`, and `EncoderCudaGraphManager` with `PriorityCUDAGraph(keep_graph=False)`.)*

---

## 3. CUDA 13.5 Conditional `IF` Node for GLP-27 (`27 × (glp_steer_write + glp_steer)`)

### 3.1 Compatibility & Correctness Verification
- **API findings on PyTorch 2.16 / CUDA 13.5:**
  - `CUDAGraph.begin_capture_to_if_node(pred)` requires a 0-D `torch.bool` CUDA tensor (`int32` raises `RuntimeError: expected scalar type Bool`).
  - Calling `begin_capture_to_if_node(pred)` `54` times emits **`54` separate `set_conditional` kernels + `54` `IF` conditional nodes** (`108` top-level nodes).
  - Raw CUDA 13.5 enforces a **1:1 handle-to-node rule** (`shared_1_handle` fails at node #2 with `cudaErrorInvalidValue`), **but a single 64-thread setter kernel at graph entry** (`multi_54_handles_1_setter`) can update all 54 handles in 1 launch.
- **`UseNodePriority (0x08)` compatibility:** **`cudaGraphInstantiateWithFlags(..., 0x08)` SUCCEEDED** on both `pytorch_if_54` and `single_setter_if_54`!
- **Bit-exactness (`torch.equal`):** Both `pytorch_if_54` and `single_setter_if_54` matched baseline **bit-for-bit** across all 4 transitions (`unsteered_0 → steered_mixed_1 → unsteered_0_again → steered_all_1`) at both `M=6` and `M=48`.

### 3.2 40-Layer Wall-Time Benchmark (60-iter alternating A/B, `0x08` priority, real TileLang GLP kernels)

| Comparison (`40` layers, `54` GLP sites on layers `11..37`) | `M=6` (`µs`) | `M=6` Delta (`±ci95`) | `M=48` (`µs`) | `M=48` Delta (`±ci95`) | Per-Site Overhead (`÷54`) |
|---|---:|---:|---:|---:|---:|
| **`no_glp` → `baseline_54_noop` (`rows=0`)** | `95.30 → 132.74` | **`+37.44 µs` (±0.19)** | `144.54 → 173.12` | **`+28.40 µs` (±0.19)** | **`+0.53..+0.69 µs`** |
| **Unsteered (`cond=0`): `baseline` → `pytorch_if_54`** | `132.56 → 480.88` | **`+348.66 µs` (±8.23)** | `172.96 → 549.78` | **`+376.78 µs` (±6.00)** | **`+7.09..+7.50 µs` (over `no_glp`)** |
| **Unsteered (`cond=0`): `baseline` → `single_setter_if_54`** | `132.16 → 424.70` | **`+292.51 µs` (±9.23)** | `172.93 → 440.98` | **`+268.03 µs` (±0.15)** | **`+5.48..+6.10 µs` (over `no_glp`)** |
| **Steered (`cond=1`, 1 row): `baseline` → `pytorch_if_54`** | `234.38 → 758.10` | **`+523.71 µs` (±0.99)** | `274.42 → 826.08` | **`+552.13 µs` (±0.39)** | `+9.70..+10.22 µs` |
| **Steered (`cond=1`, 1 row): `baseline` → `single_setter_if_54`** | `234.50 → 701.22` | **`+466.67 µs` (±0.21)** | `274.40 → 717.54` | **`+442.70 µs` (±0.34)** | `+8.20..+8.64 µs` |
| **Steered (`cond=1`, all rows): `baseline` → `single_setter_if_54`** | `254.72 → 701.18` | **`+446.69 µs` (±0.48)** | `357.14 → 805.63` | **`+448.59 µs` (±10.24)** | `+8.27..+8.31 µs` |

### 3.3 Verdict & Alternative Recommendation
- **HARD REJECT** per-layer CUDA 13.5 `IF` conditional nodes for GLP-27. On GB10 CUDA 13.5, every conditional `IF` node incurs a **`5.48–6.10 µs`** GPU command-processor evaluation stall when `cond=0` (and **`8.2–8.6 µs`** when `cond=1`), even after collapsing all 54 handle setters into a single 64-thread kernel. That is **~10× slower** than the existing `0.53–0.69 µs` PDL-chained `if rows[t] == 0: T.thread_return()` early exit!
- **Recommended GLP optimization instead:**
  1. **PROMOTE (trivial bugfix):** Gate `kernels.wait_sinkhorn(residual.device)` in `spark_ds41/model/model.py:1226-1228` by `if idx in self.glp.layers:` to immediately eliminate 13 spurious cross-stream barriers on unsteered layers (`0..10, 38..39`) at zero cost.
  2. If the remaining `28–37 µs/step` unsteered overhead is later targeted, fuse `glp_steer` into `mhc_project_streams` (zero extra kernel launches, zero conditional node stalls) rather than using per-layer `IF` nodes.
