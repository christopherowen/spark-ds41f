# Microkernel, Memory-Sync, Early-Exit & CUDA-Graph Audit (`canonical-vllm-de7cf7f8-r55`)

- **Target image:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`986a0699d03d`, PyTorch `2.16.0.dev20261116+cu135`, CUDA `13.5`)
- **Live GPU host:** `dgx3` (`NVIDIA GB10`, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X, stream priority range `(0, -3)`)
- **Codebase audited:** `/opt/spark-ds41f/candidate/vllm` (canonical vLLM + patches `0001..0009`) and `/opt/spark-ds41f/candidate/spark_ds41/spark_ds41/` (matching `worktrees/dfly2`)
- **Date:** 2026-12-01

---

## Executive Summary & Ranked Opportunities

| Rank | Category | Finding / Opportunity | Measured / Bounded Impact | Effort |
|---:|---|---|---|---|
| **1** | Compute / Microkernels (`Decode #15`) | **Router Cold-L2 efficiency & 2-launch split:** Replicated BF16 `GateLinear (384, 5120)` (`3.93 MB/L`) runs `gemm_bf16_partials` at only **`148.4–150.8 GB/s`** (`26.1–26.5 µs/L = 1.05 ms/40L`, 55% of GB10 peak because `6 N-tiles × 8 K-shards = 48 CTAs = 1 CTA/SM`) + separate `route_partials` (`4.9–5.3 µs/L = 0.20–0.21 ms/40L`) = **`1.24–1.26 ms/step`** total (`4.5%` of a `c1` step!). Fusing `gate + route` (1 launch) and increasing CTA occupancy (`block_N=32`, `shards=16` -> `192` CTAs) targets `~230–245 GB/s`. | **`-450 to -620 µs/step`** (`-0.45 to -0.62 ms/step`, ~`+1.6–2.2%` `c1`) | Medium |
| **2** | CUDA Graphs (**BUG** + Perf) | **`VLLM_USE_BREAKABLE_CUDAGRAPH=0` disables ALL CUDA graphs on `tp1`/`tp2-*` and disables PIECEWISE mixed/short-prefill graphs on `tp3`/`tp4`:** `DeepseekV4Model` is not `@support_torch_compile`, so `piecewise_capture_available=False`. Live `-r55` resolution turns `PIECEWISE` (`tp1`, `tp2-direct`, `tp2-switched`) into **`CUDAGraphMode.NONE`** (zero CUDA graphs!), and downgrades `FULL_AND_PIECEWISE` (`tp3`, `tp4..8`) to **`FULL_DECODE_ONLY`** (`mixed=NONE`), forcing every mixed prefill+decode and short prefill step (`1..128` and `129..1024`) to run **100% EAGER**. | **`-1,500 to -2,500 µs/step`** on short prefills & mixed steps (`+450 µs` bare launch floor for 41 CED layers alone); restores CUDA graphs on `tp1`/`tp2-*` | Low–Medium |
| **3** | CUDA Graphs (`0x08` Priority) | **`UseNodePriority (0x08)` preserved in `CudaGraphManager` (FULL), DROPPED in `BreakableCUDAGraphWrapper`, `CUDAGraphWrapper`, and `EncoderCudaGraphManager`:** Live Cold-L2 `Shared + Routed MoE` on `dgx3` (`H=5120, I=576, E=384, M=6`) proves `pm3(0x08)` beats `pm3(0x00)` by **`-17.9 µs/L (-715 µs/40L)`** at `live=2` and **`-12.0 µs/L (-478 µs/40L)`** at `live=4`. Without `0x08`, `PIECEWISE` graphs completely lose `aux_stream` priority `-3`. | **`-478 to -715 µs/step`** whenever `PIECEWISE` / `BreakableCUDAGraphWrapper` runs (e.g. `tp1`/`tp2`, mixed batches, CED tail) | Low (10 lines) |
| **4** | Early-Exit / Vocab (`Decode #4`) | **Sampled (`temp=1.0` default!) vocab head epilogue:** Measured Cold-L2 TP4 (`V_shard=32320, H=5120`) on `dgx3`: `dense_head + sampled_verify` takes **`1,089.4 / 1,198.9 / 1,299.8 µs`** vs `greedy_epilogue` **`708.4 / 862.6 / 1,197.4 µs`** at `M=6/48/96` (`+380.9 / +336.4 / +102.4 µs` gap, even larger with `VLLM_DS41_HEAD_DTYPE=float32`). Fusing per-tile `(max, lse, draft_logit, gumbel_max)` into `packed_vocab_projection` eliminates the `[M, V]` write + `local_stats_shard`/`resample_shard` scans. Also skip dead rows (`is_padding`) in `vocab.py`. | **`-60 to -150 µs/step`** dense epilogue (up to **`-350 µs/step`** with screened/top-k sampled epilogue) | Medium–High |
| **5** | CUDA Graphs (CED 128-row Tail) | **Wire canonical `DecoderReplayCudaGraphManager` (`decoder_replay_cudagraph.py`) for 128-row CED decoder tail (`Layers 20..60`) on short prefills (`129..1024` tok):** Canonical `vllm 0.34.1` already ships `decoder_replay_layers.py` + `nvidia/decoder_replay_cudagraph.py` (`decoder_replay_trim_threshold=768`), but `spark_ds41` sets `max_cudagraph_query_len=128` and forces `need_eager=True` for all `q > 128` and all `compacts_short_queries`, running all 41 compacted `<=128`-row decoder layers eagerly. | **`-450 µs` bare launch floor** (`~-1.5 to -2.5 ms` total Python+CUDA dispatch per `129..1024`-token prefill) | Medium |
| **6** | Microkernels + Memory Syncs | **Pack per-step H2D (`async_tensor_h2d` × 4–6) & D2H (`async_copy_to_np` × 4–6) into preallocated pinned buffers + drop redundant `write_slot.gpu.copy_`:** Live `dgx3` steady-state CPU enqueue: `4× async_tensor_h2d = 36.4 µs` vs `1× packed = 3.8 µs` (`-32.6 µs`); `4× async_copy_to_np = 23.7 µs` (`400 µs` cold!) vs `1× packed = 3.3 µs` (`-20.4 µs`); plus `adaptive_verification.py:360` does a redundant GPU→GPU copy (`write_slot.gpu.copy_(self._planned_probs)`) before D2H (already avoided in `apply_pp_confidences:440`). Also merge `AsyncOutput.get_output()`'s two sequential event syncs (`copy_event` + `copy_draft_alloc_event`). | **`-53 µs/step` CPU critical path** + **`-3 to -5 µs/step` GPU** (eliminates 6–8 `CachingHostAllocator` allocs/step) | Low |
| **7** | Microkernels (Mixed Sampling) | **Fuse `_sample_split_from_shards` glue (`runner/mixin.py:1659-1815`):** On mixed batches (default + controlled request), launches **6 `async_tensor_h2d` + 10–14 ATen `index_select` kernels = `53.9 µs` GPU (`54` CUPTI ops/step)**. Replace with 1 packed H2D + 1 fused TileLang split kernel. | **`-42 to -45 µs/step`** on mixed sampling steps | Low–Medium |
| **8** | Microkernels + Syncs (GLP) | **GLP-27 no-op overhead & 13 spurious `wait_sinkhorn` barriers (`model.py:1226-1228`):** With `GLP-27-L11-37` loaded for alias serving, **every** unsteered FULL decode graph launches `54` no-op GLP kernels (`27 × glp_steer_write` + `27 × glp_steer` with `rows==0`), measured at **`27.7 µs/step`** (`0.51 µs/launch`) + breaks `allreduce → mhc_project_streams` PDL edge on 27 layers. Worse, `model.py:1226-1228` calls `kernels.wait_sinkhorn()` on **all 40 layers** instead of checking `if idx in self.glp.layers` (13 spurious cross-stream waits!). Gate `wait_sinkhorn` immediately; evaluate CUDA 13.5 conditional graph nodes (`cudaGraphConditionalHandleCreate`) for the 54 no-op GLP launches. | **`-28 to -45 µs/step`** on all unsteered default traffic (`deepseek-v4.1-flash`) | Trivial (`wait_sinkhorn` bug) / Medium (cond nodes) |
| **9** | CUDA Graphs (Memory & Boot) | **Eliminate 31 duplicate `num_reqs` FULL graphs & double `cudaGraphExec_t` instantiation:** `dense_varlen_decode_shapes` captures **81** (`tp3`) / **93** (`tp4`) target FULL graphs, of which **31** duplicate existing `num_tokens` solely for different `num_reqs` — even though `num_reqs` is NEVER read by any target attention/MoE/GEMM/mHC kernel (only 1-CTA `tl_metadata.builder` & `ced_kernels.requests`). Plus `keep_graph=True` + `instantiate_priority_graph` holds **two** `cudaGraphExec_t` per graph (`+0.514 MiB/graph` measured isolated on `dgx3`, `~75–95 MiB` across `147–187` FULL graphs). | **`~200–250 MiB` GPU memory saved** + **`~35%` faster graph capture boot** (no decode throughput loss) | Low–Medium |
| **10** | Hardcoded Constants & Alignment | **Prefill chunk alignment (`6048` / `16192`), `prefill_yield` TP3-hardcoded model, dead code & `assign_draft_budget` ThreadSync race:** `6048` (`tp3`) and `16192` (`tp4`) are misaligned to `block_size=256`, `CED_WINDOW=128`, and (`6048`) even `prefill_block_M=64` (`6048 % 64 = 32`); `scheduler/mixin.py:52-54,182` hardcodes TP3-fitted `0.1517 / 1.969e-4 / 2.044e-9 / 6096.0` for TP4/TP8 too; `assign_draft_budget_kernel` emits a TileLang `[ThreadSync]` race warning; `_c1_calibrated_row_cost` is dead code; `c2..c32` still intersects stale host confidences with device `DeadRows` (`p_k^2`). | Prefill KV/tile efficiency + correctness hardening (`ThreadSync` fix) + `c2..c16` draft survival accuracy | Low |

---

## 1. CUDA Graph Audit (High Priority)

### 1.1 `_PriorityCUDAGraphExec` / `cudaGraphInstantiateFlagUseNodePriority (0x08)`

**Status in `-r55`:**
- **PRESERVED** for `CudaGraphManager` FULL graphs: `vllm/v1/worker/gpu/cudagraph_utils.py:697,727-729` creates `torch.cuda.CUDAGraph(keep_graph=True)` and replaces `self.graphs[desc]` with `spark_ds41.runner.cudagraph.instantiate_priority_graph(graph)` (`cudaGraphInstantiateWithFlags(..., 0x08)`).
- `vllm/utils/torch_utils.py:850-863` initializes `aux_stream()` at `high_priority = -3` (live verified on `dgx3`: `priority_range = (0, -3)`, `aux_stream().priority == -3`, `raw_cuda_graph()` returns valid handle, `instantiate_priority_graph` returns `_PriorityCUDAGraphExec`).
- **DROPPED** in three other graph wrappers:
  1. `vllm/compilation/breakable_cudagraph.py:200` (`BreakableCUDAGraphWrapper`): uses `g = torch.cuda.CUDAGraph()` (no `keep_graph=True`, no `0x08`).
  2. `vllm/compilation/cuda_graph.py:299` (`CUDAGraphWrapper`): uses `torch.cuda.CUDAGraph()` (no `0x08`).
  3. `vllm/v1/worker/encoder_cudagraph.py:469` (`EncoderCudaGraphManager`): uses `torch.cuda.CUDAGraph()` (no `0x08`).

**Live `dgx3` Cold-L2 Measurement (`Shared + Routed MoE`, TP4 `H=5120, I=576, E=384, topk=6, M=6`, 8 rotating weight copies > 1.8 GiB + 40 MiB L2 flush, median of 12 rounds × 8 copies):**

| `live_rows` (`M=6`) | `p0` (`0x00`) | `pm3` (`0x00`, no `UseNodePriority`) | `pm3` (`0x08`, `_PriorityCUDAGraphExec`) | `0x08` vs `0x00` | `× 40 layers` |
|---:|---:|---:|---:|---:|---:|
| `live=1` | `182.4 µs` | `182.6 µs` | `183.8 µs` | `+1.2 µs/L` | `+0.049 ms` |
| **`live=2`** | `295.7 µs` | `295.6 µs` | **`277.7 µs`** | **`-17.9 µs/L`** | **`-0.715 ms`** |
| `live=3` | `377.1 µs` | `378.6 µs` | `378.4 µs` | `-0.2 µs/L` | `-0.008 ms` |
| **`live=4`** | `482.7 µs` | `495.0 µs` | **`483.0 µs`** | **`-12.0 µs/L`** | **`-0.478 ms`** |
| `live=6` | `660.6 µs` | `660.8 µs` | `660.8 µs` | `-0.0 µs/L` | `0.000 ms` |

**Conclusion:** Without `0x08`, CUDA graph replay completely ignores `aux_stream`'s `-3` priority (`pm3(0x00)` matches or trails `p0`). Adding `instantiate_priority_graph` to `BreakableCUDAGraphWrapper` and `CUDAGraphWrapper` is essential before enabling PIECEWISE graphs on `tp1`/`tp2` or mixed batches.

### 1.2 Double `cudaGraphExec_t` Instantiation Memory Waste

In `cudagraph_utils.py:697-729`, `with torch.cuda.graph(graph, pool, stream=...):` calls PyTorch's `capture_end()` which calls `cudaGraphInstantiate` (flags=`0x00`), allocating a full `cudaGraphExec_t` inside `graph`. Then `instantiate_priority_graph(graph)` calls `cudaGraphInstantiateWithFlags(..., 0x08)`, creating a **second** `cudaGraphExec_t`, while `_PriorityCUDAGraphExec` keeps `self._graph = graph` alive (so PyTorch's never-replayed `cudaGraphExec_t` stays resident until `reset()`).

- **Live `dgx3` isolated measurement** (two clean subprocesses, `81` graphs × `250` nodes = `tp3-triangle` target FULL count):
  - Plain 1× `cudaGraphExec_t`: **`263.62 MiB`** (`3.255 MiB/graph`)
  - `keep_graph=True` + `_PriorityCUDAGraphExec` (2× `cudaGraphExec_t`): **`305.25 MiB`** (`3.769 MiB/graph`)
  - **Wasted overhead: `+41.63 MiB` (`+0.514 MiB/graph`)** — across `147` FULL graphs (`tp3-triangle`) to `187` FULL graphs (`tp4-ring`), this wastes **`~75–96 MiB`** of unified memory (and extra instantiation CPU time at boot).
- **Fix:** Capture with `cudaStreamBeginCapture` / `cudaStreamEndCapture` (or PyTorch's `instantiate_graph=False` if exposed, else call `libcudart` `cudaStreamEndCapture` directly) so only **one** `cudaGraphExec_t` (`0x08`) is instantiated per graph.

### 1.3 `VLLM_USE_BREAKABLE_CUDAGRAPH=0` Disables `PIECEWISE` Graphs Completely (CRITICAL BUG on `tp1`/`tp2-*`)

Live verification in `-r55` (`vllm/v1/worker/gpu/model_runner.py:956-973` + `vllm/config/compilation.py:1678-1690` + `spark_ds41/spec_decode/adaptive_verification.py:91-99`):
- `config/cluster.json:123` sets `"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"` globally, and `0001` (`VllmConfig._uses_breakable_cudagraph`) also returns `False` for `DeepseekV41ForCausalLM` on SM120.
- `DeepseekV4Model` is **not** decorated with `@support_torch_compile`, so `has_compiled_submodule(self.model) == False` -> **`piecewise_capture_available = False`**.
- Measured mode resolution in `-r55`:
  - `FULL_AND_PIECEWISE` (`tp3-triangle`, `tp4-ring`, `tp4..8-switched`, `pp2-*`) -> silently overridden to **`FULL_DECODE_ONLY`** (`decode=FULL, mixed=NONE`). Every mixed prefill+decode step and every short prefill step (`1..128` and `129..1024`) runs **100% EAGER**.
  - **`PIECEWISE` (`tp1`, `tp2-direct`, `tp2-switched` in `config/cluster.json:463,545`) -> `without_piecewise()` silently overrides to `CUDAGraphMode.NONE`!** These three shapes run with **ZERO CUDA GRAPHS** on `-r55` unless `VLLM_USE_BREAKABLE_CUDAGRAPH=1` is enabled for them or they switch to `FULL_DECODE_ONLY`!

### 1.4 Graph Capture Bucket Bloat (`dense_varlen_decode_shapes` + CopyDrafter `107`/`203`)

Live `-r55` computation of `CudaGraphManager._init_candidates()` (`cudagraph_utils.py:397-445, 1543-1596`) with CopyDrafter (`decode_query_len=16`, `uniform_query_len=6`):

| Shape | `max_reqs` | `max_cap` | Target FULL graphs | `DSparkContext` FULL graphs | `DFlash` Query FULL graphs | **Total FULL graphs** | Duplicate-`num_tokens` target graphs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tp3-triangle` | 16 | 107 | **81** (50 unique `num_tokens`) | **50** | **16** | **147** | **31** (`25` token sizes captured 2–3×) |
| `tp4-ring` | 32 | 203 | **93** (62 unique `num_tokens`) | **62** | **32** | **187** | **31** (`25` token sizes captured 2–3×) |

**Two concrete sources of waste in `dense_varlen_decode_shapes`:**
1. **31 duplicate `num_tokens` graphs that differ ONLY in `num_reqs`:** e.g. `num_tokens=3` is captured 3× for `num_reqs ∈ {1, 2, 3}`, `num_tokens=16` is captured 3× for `{1, 2, 16}`, and `48, 64, 80, 96` are each captured twice (`{3,16}, {4,16}, {5,16}, {6,16}`). Source audit of `spark_ds41/model/{model,attention,sparse_mla}.py` confirms **`num_reqs` is NEVER read by any target attention, MoE, GEMM, or mHC kernel** — only by the 1-CTA integer kernels `tl_metadata.builder` and `ced_kernels.requests` (`< 2 µs` whether `num_reqs=1` or `16`). Deduplicating by `num_tokens` (using `num_reqs = min(num_tokens, max_num_reqs)`) cuts target FULL graphs from `81 → 50` (`tp3`, `-38%`) and `93 → 62` (`tp4`, `-33%`), saving `~115 MiB` GPU memory and ~35% of graph capture boot time.
2. **Impossible `num_reqs=2, num_tokens=23..32` shapes (10 graphs):** `CopyDrafter` widens at most **one** request's budget (`max_decode_rows = max_num_seqs * 6 + 11`), so `num_reqs=2` has at most `16 + 6 = 22` tokens — capturing `num_tokens = 23..32` at `num_reqs=2` is unreachable unless two requests simultaneously receive 16-row budgets.

### 1.5 `captures_full_attn_metadata` & CED 128-Row Decoder Tail (`Layers 20..60`)

- **`captures_full_attn_metadata`:** **Verified ACTIVE and working** on both Target (`DeepseekV41ModelState.supports_captured_full_attn_metadata = True`, `DFlashSpeculator.uses_target_attn_metadata = False`) and DSpark Query (`_full_cg_needs_attn_metadata_build = False`). On target FULL replay, `model_runner.py:2537-2556` skips host `prepare_attn`, calls only `stage_full_cudagraph_attn` (which no-ops when `floors` are unchanged!), and refreshes metadata inside the graph via `CEDState.prepare_cudagraph_replay` + `DeepseekV41MetadataBuilder.prepare_cudagraph_replay`.
- **CED 128-row decoder tail (`Layers 20..60`) on short prefills (`128..1024` tokens):**
  - `spark_ds41/model/model_state.py:70` hard-sets `self.max_cudagraph_query_len = CED_WINDOW = 128`.
  - `model_runner.py:2362-2380` sets `exceeds_cudagraph_query_len = True` whenever `raw_max_query_len > 128` **or** `compacts_short_queries(batch)` is True, forcing `need_eager = True` for the **entire 61-layer forward**.
  - Meanwhile, canonical `vllm 0.34.1` already includes `vllm/models/deepseek_v41/decoder_replay_layers.py` and `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` (`DecoderReplayCudaGraphManager`, keyed by `decoder_replay_trim_threshold=768`), specifically designed to run the compacted `<=128`-row decoder tail (`Layers 20..60`) inside a captured CUDA graph!
  - `single_request_prefill_cudagraph_tokens` (`model_state.py:109-117`) is dead in production (`requires is_breakable_cudagraph_enabled() and max_num_tokens == 4096`, neither of which holds on `tp3-triangle` `6144` or `tp4-ring` `16384`).
  - **Live `dgx3` measurement:** Even 450 minimal `torch.add` launches (41 decoder layers' bare launch count floor) incur **`+0.45 ms`** eager vs CUDA graph (`1.57 ms` vs `1.12 ms`); with full Python wrapper dispatch across 41 layers (`attention`, `mhc`, `router`, `moe`, `glp`), short prefills (`129..1024` tok) pay `~1.5–2.5 ms` of avoidable CPU dispatch overhead per step.

---

## 2. Microkernel Inventory (Live `dgx3` CUPTI/Kineto + Code Audit)

### 2.1 Inside Target / Draft Forward Graphs

| Microkernel / Group | Launches / Step | Measured Time on `dgx3` | Location | Actionable Fix |
|---|---:|---:|---|---|
| **`route_partials`** (separate from `gemm_bf16_partials`) | **40** (target) + 3 (draft) | **`4.92–5.34 µs/L`** (**`200–214 µs/step`**) | `spark_ds41/tilelang/router.py:1307-1355` | Fuse `gemm_bf16_partials` (`26.3 µs/L` @ `149 GB/s`) + `route_partials` into 1 launch + raise CTA occupancy (`block_N=32`, `shards=16`) -> **`-450 to -620 µs/step`** |
| **GLP no-op `glp_steer_write` + `glp_steer`** (`rows == 0`, default unsteered alias!) | **54** (`27 × 2`) | **`27.7 µs/step`** (`0.51 µs/launch`, `M=6..48`) + breaks 27 PDL edges | `spark_ds41/model/model.py:1226-1231`, `model/glp.py:444,492` | Gate `wait_sinkhorn` by `idx in self.glp.layers` (removes 13 spurious barriers immediately); use CUDA 13.5 conditional graph nodes (`cudaGraphConditionalHandleCreate`) to skip all 54 launches when `not step_active` |
| **Separate KV-RoPE launches** (`Decode #8`) | **61** | `~1.5–2.5 µs/L` (`~100–150 µs/step` est.) | `spark_ds41/model/attention.py` | Piggyback KV-RoPE onto `wq_b` tail CTAs |
| **mHC `mhc_finalize_norm` + `mhc_finalize_sinkhorn`** | **80** (`40 × 2`) | `~1.9 µs` critical path (`aux_stream` hides sinkhorn except where `model.py:1228` calls `wait_sinkhorn`!) | `spark_ds41/tilelang/mhc.py:1300-1425`, `model/model.py:1228` | Fix `model.py:1226-1228` so `wait_sinkhorn` only runs on layers in `glp.layers` when `glp` is active |
| **Target `tl_metadata.builder` + `ced_kernels.requests`** (inside FULL graph) | **2** | `~2–3 µs/step` | `sparse_mla.py:140`, `ced.py:358` | Necessary for `captures_full_attn_metadata`; cheap (`< 3 µs`) |

### 2.2 Outside CUDA Graphs (Decode Input Prep, Sampling, Verification, Spec-Decode)

Live `dgx3` CUPTI/Kineto trace (`8x6` decode step glue + H2D/D2H, 30-iter mean):

| Microkernel / Op | Count / Step | GPU Time (`µs`) | Host Enqueue (`µs`) | Location | Actionable Fix |
|---|---:|---:|---:|---|---|
| `async_tensor_h2d` (`idx_mapping`, `qsl` / `scheduled_drafts`, `non_draft_tokens`, `match_idx_mapping`) | **3–5** | `0.8 µs` (`4× H2D`) | **`36.4 µs`** (steady) | `model_runner.py:1775,1856,3011`, `adaptive_verification.py:897,908` | Pack into 1 preallocated pinned `CpuGpuBuffer` -> **`3.8 µs` CPU (`-32.6 µs`)** |
| `async_copy_to_np` (`sampled`, `num_sampled`, `num_drafted`, `num_verified`, `sink_events`, `num_nans`) | **4–6** | `2.35 µs` (`4× D2H`) | **`23.7 µs`** (steady; **`400 µs`** cold!) | `vllm/v1/worker/gpu/async_utils.py:171-198` | Preallocated ring `CpuGpuBuffer` (like `CopyDrafter._alloc_buffers`) -> **`3.3 µs` CPU (`-20.4 µs`)** |
| `dspark_context.context_inputs` | **1** | `0.92 µs` (`1x6`) / `2.24 µs` (`8x6`) / `4.04 µs` (`16x6`) | `~5 µs` | `spark_ds41/model/dspark.py:246` | Could be captured inside `DSparkContextCudaGraphs` by reading live aux buffers directly if addresses are static (`_graph_outputs`!) |
| `adaptive_offsets` | **1** | `1.60–1.72 µs` | `~5 µs` | `adaptive_verification.py:911` | Could fuse with `assign_draft_budget` (1 launch instead of 2) |
| `assign_draft_budget` | **1** | `1.53–1.76 µs` | `~5 µs` | `adaptive_verification.py:899` | **Fix `[ThreadSync]` compiler warning** (`tilelang_inputs.py:1149`); fuse into `adaptive_offsets` |
| `gather_lookback` | **1** | `1.10–1.17 µs` | `~5 µs` | `model_state.py:453` | Keep (runs early to overlap NVMe Engram) |
| `padding_rows` (target + DSpark) | **1–2** | `0.73–0.77 µs` | `~5 µs` | `model_runner.py:1765`, `dflash.py:945` | Target `padding_rows` redundant when `DeadRows` overwrites `is_padding` in `combine_draft_tokens`; DSpark already caches `_padding_live` |
| `scatter_rows` (`confidence_probs`, `planned_probs`, `draft_tokens`) | **2–3** | `0.96–1.01 µs` each (`2–3 µs`) | `~10–15 µs` | `adaptive_verification.py:318,323`, `model_runner.py:3078` | Fuse `confidence_probs` + `planned_probs` scatter into 1 launch (both share `idx_mapping`!) |
| `write_slot.gpu.copy_(self._planned_probs)` | **1** | `~1.0 µs` | `~5 µs` | `adaptive_verification.py:360` | **DELETE** — copy directly from `self._planned_probs` to `write_slot.cpu` on `_copy_stream` (just like `apply_pp_confidences:440`!) |
| `CopyDrafter` (`copy_match` + `copy_alloc` + `copy_apply`) | **3** | **`26.7–27.9 µs`** (random `4K..1M`), **`42–79 µs`** (1M boilerplate) | `~15 µs` | `copy_drafts.py:171,179,233` | `copy_match` (`9.5–22 µs` random / `26–62.5 µs` boilerplate) is already bounded (`_DENSE_SCAN_LIMIT=32768`); `copy_alloc` + `copy_apply` (`~16 µs`) could drop 1 launch when no request matched |
| `torch.ones(num_reqs, ...)` on non-draft sampled steps | **1** | `~1.5 µs` | `~6 µs` | `runner/mixin.py:1573,1757` | Use preallocated `input_buffers.ones_int32[:num_reqs]` |
| **Mixed-sampling split glue** (`6× async_tensor_h2d` + `10–14× index_select`) | **16–20** (`54` CUPTI ops) | **`53.9 µs`** (`8x6` 1/8 ctrl) | `~65 µs` | `runner/mixin.py:1659-1815` | Replace 6 H2D + 14 `index_select` with 1 packed H2D + 1 TileLang partition kernel (**`-45 µs/step`** on mixed sampling steps) |
| `truncated_graph` tail `.fill_(-1)` + `.zero_()` | **2** | `~2.0 µs` | `~8 µs` | `dflash.py:967-974` | Fuse into `prepare_dflash_inputs` (`active_spec` arg) |
| `ced.py:299-315,350-351` per-step `torch.tensor([...])` + `copy_` | **2** (prefill) | `~0.8 µs` | `~15 µs` | `spark_ds41/model/ced.py:299,313,350` | Write directly into pinned numpy view `self._limits_host_ring[slot].numpy()[:nr] = ...` (zero temporary tensor allocation!) |
| `sampled_rejection_sample_from_shards` (5 kernels: `local_stats`, `verify`, `resample`, `resample_pair`, `insert`) | **5** | **`15.2 µs`** (`1x6`), **`29.6 µs`** (`8x6`), **`45.9 µs`** (`16x6`) | `~25 µs` | `sampling/greedy_verification.py`, `tilelang_rejection.py` | Fuse `local_stats_shard` + `resample_shard` into `vocab.py` epilogue (`Decode #4`) |

---

## 3. Memory Syncs & Cross GPU/CPU Barriers Audit

Full grep + control-flow trace across `0007`, `0008`, `vllm/v1/worker/gpu/{model_runner,async_utils,input_batch,states,block_table,buffer_utils,dp_utils}.py` and `spark_ds41/{runner,spec_decode,sampling,model}/`:

### 3.1 Pure Text Decode Hot Path (Async Scheduling Enabled)
- **No new hard CPU/GPU syncs introduced by canonical `vllm 0.34.1` vs `1126`.** The decode loop (`_prepare_inputs` -> `run_fullgraph` -> `_sample` -> `AsyncOutput` -> `postprocess_sampled` -> `CopyDrafter` -> `DSpark.propose` -> `record_confidences`) remains asynchronous until the scheduler consumes the previous step's `AsyncOutput.get_output()`.
- **Verified `async_copy_to_np` (`async_utils.py:374`):** `x.to("cpu", non_blocking=True, copy=True)` returns `is_pinned=True` in PyTorch 2.16 on GB10 (does **not** force a synchronous GPU flush), **but** pays `400 µs` on cold `CachingHostAllocator` allocation and `23.7 µs` steady-state across 4 calls vs `3.3 µs` for a preallocated pinned ring buffer.
- **Double blocking event sync in `AsyncOutput.get_output()` (`async_utils.py:249, 270`):** Calls `self.copy_event.synchronize()` AND THEN `self.copy_draft_alloc_event.synchronize()`. Both events are recorded on the same `output_copy_stream` (with `copy_draft_alloc_event` strictly later). When `copy_draft_alloc_event is not None`, synchronizing only `copy_draft_alloc_event` guarantees `copy_event` is already complete and removes one driver wait.
- **`adaptive_verification.py:308` (`self._copy_events[ready_idx].synchronize()`):** Double-buffered (`ready_idx = _stale_idx ^ 1`), waits for step `t-2`'s D2H copy. Zero stall in 1-step-ahead async steady state, but stalls if GPU falls 2 steps behind CPU.
- **Adaptive verification TP broadcast (`adaptive_verification.py:349-358`, `Decode #12`):** **ALREADY BYPASSED** on GB10 RoCE shapes (`tp4-ring`, `tp3-triangle`, `tp2-*`, `tp4..8-switched`): `TileLangConfidenceHead.tp_invariant = True` (`confidence.py:399`) AND `CudaCommunicator.rank_order_reduce_scatter = True` (`0002:156`), so `tp_group.broadcast` does NOT execute! (And when fallback is hit on non-invariant heads, `0002:176` already routes broadcast over `sparknet` one-shot `all_gather`.)
- **Redundant cross-stream `wait_sinkhorn` (`model.py:1226-1228`):** Calls `kernels.wait_sinkhorn(residual.device)` on **all 40 layers** whenever `self.glp is not None` — even on the 13 layers (`0..10, 38..39`) not in `GLP-27-L11-37`!

### 3.2 Latent / Non-Decode Syncs Found
1. **Multimodal prefill hard syncs (`spark_ds41/model/vl_model.py:169, 186, 212, 260`):** Calls `.tolist()` 4 times on device/input tensors, including **`mask.nonzero().flatten().tolist()` (line 260)** — a **hard GPU→CPU barrier** in the middle of multimodal embedding overlay, followed by 3 `async_tensor_h2d` round-trips (`lines 227, 233, 276`). Replacing `mask.nonzero().flatten().tolist()` with a device scatter kernel eliminates a full pipeline stall on every image prefill.
2. **DCP latent `.item()` (`dflash.py:407, 787`):** `block_tables.dcp_sharded[gid].item()` is guarded by `cp_size > 1` (inactive on GB10 `cp_size=1`, and cached via `draft_cp_rank` after `set_attn`).
3. **PP-only `.item()` / `.cpu()` (`adaptive_verification.py:434, 448`):** Line 434 runs once (`_pp_calibrated_override is None`); line 448 only runs if `not idx_mapping.is_cuda`.

---

## 4. Compute Wastage, Early Exit & Hardcoded Values Audit

### 4.1 `dead_row_cut` / `is_padding` Propagation Matrix

| Component | Respects `is_padding` / `dead_row_cut`? | Notes / Waste |
|---|---|---|
| **Attention (`indexer_score_v41`, `sparse_mla_fwd_v41`)** | **YES** (`attention.py:2036, 2373-2384`, `metadata.py:163, 353, 500`) | Zeroes `cache_lengths` & skips inactive split rows (`skip_inactive=True`) for dead/padding rows. |
| **Router (`route_partials`)** | **PARTIAL** (`router.py:1314-1352`) | `route_partials` masks `is_padding` rows to `-1` so routed MoE skips them; `gemm_bf16_partials` still computes all `M` rows (negligible at `M <= 16`, weight-BW bound). |
| **Routed MoE (`MoeExpertsV41Plan`)** | **YES** (`moe.py`) | Skips all `-1` expert IDs (`live=1..6` scales linearly from `183 µs` to `661 µs` on `dgx3`). |
| **Shared Expert (`DeepseekV4MLP`)** | **NO** | Runs on all `M` rows (weight-BW bound at `M <= 16`, overlapped with Routed MoE on `aux_stream`). |
| **mHC (`mhc_project_streams`, `mhc_finalize_*`)** | **NO** | Runs on all `M` rows (minimal at `M=6`: `~2 µs/L`; at `M=48..96` dead rows still compute 4-stream folds). |
| **Dense projections (`wq_a/wkv`, `wq_b`, `wo_a`, `wo_b`)** | **NO** | Weight-BW bound for `M <= 16`; at `M > 16` dead rows waste Tensor Core tiles. |
| **GLP (`glp_steer`, `glp_steer_write`)** | **NO (`rows[t]` only)** | Checks `rows[t] == 0`, not `is_padding`; on steered requests (`rows[t] == 1`), dead verification rows are still steered unnecessarily. |
| **Target Vocab Head (`vocab.py`)** | **NO** | Computes full `V_shard=32320` logits (and `sampled_rejection_sample` scans!) for dead verification rows too! Passing `is_padding` to `vocab.py` (`project_head` & `project_head_greedy_pairs`) skips dead rows at `M > 16` and skips dead-row `local_stats_shard`/`verify_shard` work. |
| **Rejection Sampler & Postprocess** | **YES** (`mixin.py:1366, 1493`, `tilelang_resampled.py:49`) | Caps committed tokens at `dead_row_cut + 1`. |
| **DSpark Query (`dflash.py:942-948`)** | **YES (batch padding only)** | Marks rows past `num_query_tokens` as padding; active query rows are always `num_reqs * 5`. |

### 4.2 Router Share (`TODO.md` Decode #15 — Measured on `dgx3`)

Live Cold-L2 measurement (`10` rotating copies of `(384, 5120)` BF16 = `39.3 MB > 24 MB L2` + `40 MB` flush, inside CUDA graphs):

| `M` | `gemm_bf16_partials` (split-K=8) | Achieved BW | `route_partials` | **Total / Layer** | **× 40 Layers** |
|---:|---:|---:|---:|---:|---:|
| `1` | `26.07 µs` | `150.8 GB/s` (55.2%) | `4.92 µs` | `31.00 µs` | **`1.240 ms`** |
| `3` | `26.41 µs` | `148.9 GB/s` (54.5%) | `5.00 µs` | `31.41 µs` | **`1.256 ms`** |
| `6` | `26.27 µs` | `149.7 GB/s` (54.8%) | `5.34 µs` | `31.61 µs` | **`1.264 ms`** |
| `16` | `26.49 µs` | `148.4 GB/s` (54.4%) | `5.02 µs` | `31.51 µs` | **`1.261 ms`** |
| `48` | `26.29 µs` | `149.6 GB/s` (54.8%) | `5.12 µs` | `31.41 µs` | **`1.256 ms`** |

- **Key insight:** The gate is **replicated** across all ranks (`3.93 MB/layer`). Sharding across TP4 (`0.98 MB/rank`) would require a `~16 µs` RoCE all-gather (net negative vs local `14.4 µs` theoretical floor at 273 GB/s). Instead, the huge win is **fixing the 55% bandwidth utilization + fusing the 2 launches**: `384 / 64 = 6 N-tiles × 8 K-shards = 48 CTAs` puts only 1 CTA/SM on GB10! Switching to `block_N=32, shards=16` (`192` CTAs = 4 CTAs/SM) or a single-launch fused `gate_and_route` kernel (atomic/CTA reduction + top-6 selection, eliminating `route_partials`'s `205 µs/40L` and `[8, M, 384]` DRAM round-trip) has a **`-450 to -620 µs/step`** ceiling!

### 4.3 Vocab Head Sampled Epilogue (`TODO.md` Decode #4 — Measured on `dgx3`)

Live Cold-L2 TP4 measurement (`V_shard=32320, H=5120`, 2 packed copies = `496 MB`, BF16 logits out):

| Shape | `greedy_epilogue` (`W_q` 2-pass) | `dense_head` (BF16 out) | `sampled_scan_alone` (5 kernels) | `dense + sampled` | **Sampled gap vs Greedy** |
|---|---:|---:|---:|---:|---:|
| `M=6 (1x6)` | `708.4 µs` | `1,091.1 µs` | `15.2 µs` | `1,089.4 µs` | **`+380.9 µs`** |
| `M=48 (8x6)` | `862.6 µs` | `1,176.4 µs` | `29.6 µs` | `1,198.9 µs` | **`+336.4 µs`** |
| `M=96 (16x6)` | `1,197.4 µs` | `1,261.3 µs` | `45.9 µs` | `1,299.8 µs` | **`+102.4 µs`** |

Note: Production sets `VLLM_DS41_HEAD_DTYPE=float32`, which doubles `dense_head`'s output write (`[96, 32320]` FP32 = `12.4 MB` written + re-read!) making the live gap even larger at `M=48/96`.

### 4.4 `CopyDrafter` Scan Overhead (`tilelang_copy.py`)

- **Outdated `TODO.md` assumption corrected:** `tilelang_copy.py:99-101` ALREADY implements the bounded two-tier scan (`_DENSE_SCAN_LIMIT = 32768`, `_RECENT_WINDOW = 16384`, sparse 256-stride over first quarter, `_PREFIX_WINDOW = 16384`).
- **Live `dgx3` measurements:**
  - Random history (`4K` to `1M` context): `copy_match` = **`9.5–22.0 µs`** (`nr=1..16`), total (`match + alloc + apply`) = **`26.6–27.9 µs`**.
  - Worst-case 16-token repeating boilerplate (`1M` context, never hits 256-token early exit): `copy_match` = **`26.3 µs` (`nr=1`) / `42.0 µs` (`nr=8`) / `62.5 µs` (`nr=16`)**.
  - Still open from `TODO.md`: forward-locality cursor (`last_src`) for consecutive copy hits and tail-slot short-suffix splice, though raw scan overhead is already `< 0.08 ms/step` even in worst-case 1M boilerplate.

### 4.5 Questioning Hardcoded Constants & Dead Code

1. **`adaptive_verification.py` constants & config mismatch:**
   - `config/cluster.json` sets `tp3-triangle` overrides: `row_cost=0.049`, `single_req_row_cost_scale=1.55`, `high_row_cost_scale=0.75`, `wide_row_cost_knee=24`, `wide_row_cost_scale=0.78`, `DEAD_ROWS_TAU=0.2` — while `tp4-ring` uses `row_cost=0.035` and **code defaults** (`SINGLE_REQ_CALIBRATED_ROW_COST_SCALE=2.5`, `CALIBRATED_HIGH_ROW_COST_SCALE=0.65`, `WIDE_ROW_COST_KNEE=32`, `CALIBRATED_WIDE_ROW_COST_SCALE=0.50`, `DEAD_ROWS_TAU=0.2`).
   - Check effective `c1` `tau` (`effective_dead_rows_tau(1)` = `min(0.2, 2*rc / (1 + 3*rc))`):
     - `tp4-ring`: `eff_rc = 0.035 * 2.5 = 0.0875` -> **`tau_c1 = 0.1386`** (well below the `0.2` ceiling!).
     - `tp3-triangle`: `eff_rc = 0.049 * 1.55 = 0.07595` -> **`tau_c1 = 0.1237`** (actually *lower* than `tp4-ring` even though `tp3` has 1.33× more routed-MoE weight bytes per rank!). Question `1.55` vs `2.0–2.5` on `tp3-triangle` — `tp3`'s higher per-rank MoE weight read (`768` vs `576` cols) should have a *higher* marginal `c1` row cost than `tp4`, not lower!
   - **Coverage squaring (`p_k^2`) still active at `c2..c32`:** `adaptive_verification.py:670-681` bypasses 1-step-stale host pruning ONLY for `num_reqs == 1`; for `num_reqs >= 2` (lines 714-717), host STILL filters `valid &= survival_probability >= tau` using 1-step-stale confidences AND then device `DeadRows` prunes again using current confidences!
   - **Dead code:** `_c1_calibrated_row_cost` (`adaptive_verification.py:486-488`) has zero callers outside itself/tests and simply forwards to `_calibrated_row_cost`.
   - **TileLang `[ThreadSync]` compiler warning:** `assign_draft_budget_kernel` (`tilelang_inputs.py:1149`) logs `[ThreadSync] Hoisting sync out of an if whose condition is not safe for an in-if sync (Condition: chunk * 256 + tx < num_reqs * 5)` — potential race when `num_reqs * 5` is not a multiple of 256!
2. **`decoder_replay_trim_threshold = 768`:** Present in canonical `vllm/config/compilation.py:711` and `vllm/models/deepseek_v41/decoder_replay_layers.py:97`, completely **unused** by `spark_ds41/model/model_state.py` (which hard-cuts at `CED_WINDOW = 128`).
3. **`prefill_yield` & `long_prefill_token_threshold = 6048` (`tp3`) / `16192` (`tp4`):**
   - `scripts/recipe.py:575` computes `long_prefill_token_threshold = max_num_batched_tokens - max_num_seqs * 6` -> **`6048`** (`tp3`) and **`16192`** (`tp4`).
   - `6048 % 256 = 160`, `6048 % 128 = 32`, **`6048 % 64 = 32`** (misaligned to KV block size `256`, `CED_WINDOW=128`, AND MoE `prefill_block_M=64`, wasting a half-empty MoE tile and splitting a KV block on every single prefill chunk!). Similarly `16192 % 256 = 64`, `16192 % 128 = 64`. Aligning `threshold` to a multiple of `256` (e.g. `6144` with widened `max_num_batched_tokens = 6144 + 107 = 6251` on `tp3`, `16384` with `16384 + 203 = 16587` on `tp4`) eliminates misaligned chunk tails completely!
   - `spark_ds41/scheduler/mixin.py:52-55, 182` hardcodes TP3-fitted prefill timing coefficients (`0.1517 s`, `1.969e-4 s/tok`, `2.044e-9 s/tok²`, and legacy `6096.0`) identically across `tp4-ring` (`~1.6×` faster prefill!) and `tp8-switched` (`~3×` faster prefill), causing premature `K=2` decode interleave on TP4..TP8.
