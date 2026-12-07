# TP1 global expert slot pool, cross-shape memory reclamation, and uneven-TP thermal/shard efficiency

- **Date:** 2026-12-07
- **Base commit:** `efd4a34cac0` (`candidate-79` base) / published `spark-ds41f-1126`
- **Implementation commits:** `195a01af4ab` .. `48f7a5fdce2` (`spark-ds41f:candidate-80-r23`)
- **Test node:** `dgx3` (single GB10 128 GiB UMA node for `tp1` benchmarks and SM121 GPU unit tests)
- **Affected shapes:**
  - Cross-shape memory reclamation (`WorkspaceManager` route staging, RoPE table trim, contiguous pool slack): all 16 shapes
  - `GlobalExpertSlotPool` + DSpark offload + breakable PIECEWISE / FULL draft graphs: `tp1`, `tp2-direct`, `tp2-switched`
  - Uneven-TP zero-shard/tail trimming, `0`-head attention skip, and per-layer water-filling shard placement: `tp3`, `tp3-triangle-4k`, `tp3-switched`, `pp2-tp3-switched`, `tp5-switched`, `tp6-switched`, `tp7-switched`, `tp8-switched`
  - Cluster-0 Cortex-X925 thermal core parking: `tp3*`, `tp4*`, `tp5-switched`, `tp6-switched`, `tp7-switched`, `tp8-switched`, `pp2-tp2-ring`, `pp2-tp2/3/4-switched`

---

## Part 1: `TP1` + Cross-Shape Memory Reclamation and `GlobalExpertSlotPool`

### Causal levers and memory reclamation (`0-ULP` lossless)

To maximize resident MoE expert capacity on `tp1` under a `2 GiB` host memory guard (`--kv-cache-memory-bytes=3221225472`, `2,986,465` SWA/indexed tokens = `11.39x` full `262,144` context) without degrading prefill (`max_num_batched_tokens = 8,192`) or breaching `bench.py`'s `3.00 GiB` `MemoryWatch` floor:

1. **Cross-shape workspace & allocator reclamation (`-2.95 GiB` PyTorch footprint on `tp1`, available to all shapes):**
   - **MoE prefill route staging in `WorkspaceManager` (`-1.45 GiB`, `2.50 -> 1.05 GiB` workspace):** Replaced persistent per-layer prefill MoE buffers and oversized multi-pass staging with shared `WorkspaceManager` borrows and single-pass pooled prefill up to `48` cold experts per chunk (`packages/spark_ds41/spark_ds41/expert_slots/cache.py`, `tilelang/moe.py`).
   - **Bounded meta-device expert weight staging (`-0.74 GiB`):** Streamed offloaded target (`40` layers) and DSpark (`3` layers) expert packs directly to NVMe cache packs during load without materializing full resident expert tensors (`packages/spark_ds41/spark_ds41/model/model.py`, `dspark.py`).
   - **RoPE `cos_sin_cache` trim to `max(4096, max_model_len + 1024)` (`-0.41 GiB` on `262K` shapes):** Avoided allocating `1M`-position RoPE tables on `262K`-context shapes (`packages/spark_ds41/spark_ds41/model/attention.py`).
   - **Contiguous CUDA pool slack tightening (`-0.35 GiB`, `torch_allocator_slack = 0.26 GiB`):** Sized the post-evacuation contiguous pool tightly to resident weights (`packages/spark_ds41/spark_ds41/worker/mixin.py`).
2. **Unified `GlobalExpertSlotPool` + graphed offload execution (`tp1`, `tp2-direct`, `tp2-switched`):**
   - Shared a single cross-layer `GlobalExpertSlotPool` across all `40` target MoE layers (`384` experts/layer) — plus `3` DSpark draft MoE layers (`128` experts/layer, `nowait_decode=True` background promotion) on single-rank `tp1` — with LRU-windowed decayed-LFU eviction (`VLLM_DS41_EXPERT_LRU_WINDOW_FRAC=0.50`, `HALF_LIFE=32`, `STATIC_SLOTS=0`), allowing high-entropy layers to grow dynamically (`89..203` slots/layer on `tp1`) within a fixed `5,400`-slot (`tp1`) or `11,000`-slot (`tp2-direct` / `tp2-switched`, keeping all `384` DSpark experts `100%` resident in lockstep across both TP ranks) budget.
   - Enabled breakable PIECEWISE CUDA graphs on the target model alongside FULL CUDA graphs on DSpark draft and 33-shape context KV prep (`cudagraph = 0.08–0.29 GiB`).
   - Overlapped behind-demand Triton router lookahead (`VLLM_DS41_EXPERT_LOOKAHEAD=1`, `CAP=2`, `TOPK=6`) with resident GEMMs.
   - **Current-chunk prefill recency protection (`-r20`):** Protected slots loaded during the current prefill forward (`(tick - slot_last_call) < n_target`) from cross-layer eviction before their `score` reaches `1.0`, eliminating cold-repeat prefill ping-pong.

### Exact benchmark command (`dgx3`)

```bash
docker run --rm --name "c80-${NAME}" \
  --network=host --ipc=host --gpus=all --cap-add=IPC_LOCK \
  --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --ulimit=core=0 \
  --security-opt=seccomp=unconfined --security-opt=label=disable \
  --shm-size=16g --memory=118g --memory-swap=118g --cpuset-cpus=5-9,15-19 \
  -v "$HOME/.cache/huggingface/hub:/hub:ro" \
  -v "$HOME/projects/spark-ds41f/cache:/cache:rw" \
  ... \
  spark-ds41f:candidate-80-r20 \
  /tmp/c80_tp1_eval_r19.py --mode all --kv-bytes 3221225472 --num-spec "$NSPEC"
```

Every arm ran after `drop_caches=3` and `compact_memory=1` across 4 cold `1,024`-token `c=1` prompts (`c-hashtable`, `py-lru`, `en-story`, `zh-essay`), 2 warm `512`-token `c=1` telemetry passes, 4 concurrent `c=4` `2,048`-token suites (`code-c4-same`, `prose-c4-same`, `code-c4-multi`, `prose-c4-multi`), `3 x 32K` filler prefill, `3 x 262K` filler prefill, and `1 x 32K` source prefill.

### All runs recorded (including unfavorable arms)

| Revision / Arm | Slots | Drafts | `c-hashtable` dec tok/s | `py-lru` dec tok/s | `en-story` dec tok/s | `zh-essay` dec tok/s | `code-c4-same` tok/s | `prose-c4-same` tok/s | `filler 32K` mean tok/s | `filler 262K` mean tok/s | `min MemAvail` GiB | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r14` (`5480-d5`) | `5,480` | `5` | `24.81` | `20.22` | `14.55` | `15.61` | `85.10` | `52.90` | `2,495.0` (cold) | `2,742.0` | **`2.84`** | **Rejected:** breached `3.00 GiB` `MemoryWatch` floor during `262K` prefill |
| `r18` (`5440-d5`) | `5,440` | `5` | `24.70` | `20.05` | `14.48` | `15.54` | `84.65` | `52.40` | `1,910.2` (post-`c4`) | `2,705.1` | **`2.94`** | **Rejected:** `0.06 GiB` below `3.00 GiB` floor + post-`c4` `32K` prefill eviction |
| `r19-b1` (`5400-d5`) | `5,400` | `5` | `24.64` | `20.09` | `14.41` | `15.72` | `84.55` | `53.10` | `1,988.4` (`r1=1,648.7`) | `2,711.8` | `3.19` | Memory safe (`>3.00 GiB`), but `32K` `r1` showed cross-layer slot ping-pong |
| **`r20-b1` (`5400-d5`)** | **`5,400`** | **`5`** | **`24.68`** | **`20.14`** | **`14.44`** | **`15.86`** | **`84.49`** | **`54.12`** | **`2,210.4`** (`r3=2,383.5`) | **`2,716.5`** | **`3.23`** | **Accepted (Boot 1):** bit-exact, `>3.00 GiB` floor, `+30%` `32K` `r1` recovery |
| **`r20-b2` (`5400-d5`)** | **`5,400`** | **`5`** | **`24.62`** | **`19.77`** | **`14.81`** | **`15.25`** | **`84.71`** | **`51.37`** | **`2,192.6`** (`r3=2,368.6`) | **`2,698.4`** | **`3.06`** | **Accepted (Boot 2):** bit-identical `sha256` on all 4 cases, `>3.00 GiB` floor |
| `r20-d7` (`5400-d7`) | `5,400` | `7` | `25.28` | `20.14` | `14.90` | `15.67` | **`76.62`** | **`48.79`** | `2,198.2` (`r3=2,344.0`) | `2,703.3` | **`2.79`** | **Rejected:** `-9.4%` `code-c4-same` (`5.55` vs `4.47` misses/tok) and `2.79 GiB` `< 3.00 GiB` from 40-row graphs |

### 2-Boot `r20` (`5,400` slots, `drafts = 5`) summary and memory breakdown

- **Steady-state PyTorch & UMA memory (`r20-b1` / `r20-b2`):**
  - `weights = 11.59 GiB`, `kv_cache = 3.00 GiB`, `workspace = 1.05 GiB`, `other_torch_allocated = 0.61 GiB`, `torch_allocated = 16.25 GiB`, `torch_reserved = 16.51 GiB` (`torch_allocator_slack = 0.26 GiB`), `cudagraph = 0.08–0.29 GiB`.
  - `min_mem_avail_gib` across full decode + `3 x 262K` prefill: **`3.23 GiB` (Boot 1) / `3.06 GiB` (Boot 2)**, `end_mem_avail_gib = 3.41 / 3.47 GiB`, swap growth `0.0 GiB`.
- **2-boot means (`95%` half-width across boots):**
  - `c-hashtable` (`c=1` decode): **`24.65 ± 0.03 tok/s`** (`23.20` total tok/s, `5.27 tok/step`, `sha256: 7c6b27302cda458b`)
  - `py-lru` (`c=1` decode): **`19.96 ± 0.19 tok/s`** (`18.90` total tok/s, `4.35 tok/step`, `sha256: 244761a515436419`)
  - `en-story` (`c=1` decode): **`14.63 ± 0.19 tok/s`** (`14.00` total tok/s, `1.78 tok/step`, `sha256: 1e1e2bf737b648a7`)
  - `zh-essay` (`c=1` decode): **`15.56 ± 0.31 tok/s`** (`14.71` total tok/s, `1.72 tok/step`, `sha256: bf7b7589a1bfca67`)
  - `code-c4-same`: **`84.60 ± 0.11 tok/s`** (`+53.5%` over `r27-rc25` `55.1` decode tok/s; `+128%` over `spark-ds41f-1126` `37.1` decode tok/s)
  - `prose-c4-same`: **`52.75 ± 1.38 tok/s`** (`+33.2%` over `spark-ds41f-1126` `39.6` decode tok/s)
  - `code-c4-multi` / `prose-c4-multi` (8 distinct domains exceeding pool size): **`22.88 ± 0.11 tok/s`** / **`22.08 ± 0.20 tok/s`**
  - `filler 262K` prefill (measured immediately after 8-domain `c4-multi` saturation): **`2,707.5 ± 9.1 tok/s`** (`source 32K`: **`887.8 ± 24.8 tok/s`**).
- **Conclusion (Part 1):**
  - **`tp1`:** Keep `drafts = 5`, `memguard_gib = 2` (`startup_memguard_gib = 4`), `--memory=118g`, `--renderer-num-workers = 2`, `--kv-cache-memory-bytes = 3221225472` (`2.99M` tokens = `11.39x` `256K`), `VLLM_DS41_OFFLOAD_DSPARK = 1`, and `VLLM_DS41_EXPERT_GLOBAL_SLOTS = 5400`.
  - **`tp2-direct` & `tp2-switched` translation:** Translate `memguard_gib = 2` (`startup_memguard_gib = 4`), `--memory=118g`, `--renderer-num-workers = 2`, and `--kv-cache-memory-bytes = 3221225472` (`3.0 GiB/rank` = `3.22M` tokens = `12.29x` `256K`), while intentionally keeping `VLLM_DS41_OFFLOAD_DSPARK = 0` (`384` DSpark experts `100%` resident at `2.69 GiB/rank` so asynchronous local NVMe `nowait_decode` completions never drift `GlobalExpertSlotPool` eviction scores across TP ranks). Calibrated against `2026-11-26-spark-ds41f-1126-direct2.json` (`9,600` slots -> `dgx1` Rank-`0` `min_available_gib = 9.82 GiB`) and our `1126-tp1 -> c80-tp1` hardware delta, this raises `VLLM_DS41_EXPERT_GLOBAL_SLOTS` to **`11,000` target slots (`71.6%` target + `100%` DSpark = `72.3%` total expert residency, `+1,400` slots over `spark-ds41f-1126`)** with `~3.5–3.7 GiB` Rank-`0` `min MemAvailable` (`> 3.00 GiB` `MemoryWatch` floor).

---

## Part 2: Uneven-TP Zero-Shard / Zero-Tail Elimination, Water-Filling Shard Placement, and Cluster-0 CPU Parking (`candidate-80-r23`)

### Root causes of thermal and memory wastage on `TP7` and uneven/multi-node shapes

1. **Zero-padded MoE shards (`moe_intermediate_size = 2,304` padded to `tp_size * 64`):**
   - `tp7-switched` (`2,304 -> 2,688`, `384/rank`): one logical shard (`s = 6`) has **`0` real columns** (`100%` all-zero weights across all `384` routed + `1` shared expert on all `43` target + draft layers), yet previously stored `~3.4 GiB` of zero weights, `~0.5 GiB` of MoE workspace, and launched full gate, router, shared-expert, and grouped-GEMM kernels every step.
   - `tp5-switched` (`2,304 -> 2,560`, `512/rank`): trailing shard (`s = 4`) has `256` real + `256` zero columns (`50%` waste).
   - `tp8-switched` (`2,304 -> 2,560`, `320/rank`): trailing shard (`s = 7`) has `64` real + `256` zero columns (`80%` waste).
2. **Dead `0`-head attention work (`o_groups = 8` padded to `tp_size`):**
   - On `0`-head logical shards (`1` on `TP5`, `2` on `TP6`, `3` on `TP7`), `_trim_padded_groups` zeroed `n_local_heads`, yet pure-SWA layers (`32` target + `3` draft) still executed `_front` / `kv_norm` / SWA KV DRAM writes (`660 MiB` per `32K` SP prefill chunk per rank), local-only `fused_wqa_wkv` GEMMs on DSpark draft layers and `rows > 64`, `DSpark` `precompute_and_store_context_kv`, and dead L2 prefetch windows.
3. **Static left-packed rank placement (`rank 0` hotspot + stranded trailing-rank RAM):**
   - Assigning shard `s = r` on all `43` layers stacked `100%` of full attention and full MoE shards onto Rank `0` (already running `APIServer` and `EngineCore`), stranding up to `4.9 GiB` of unusable free RAM on the last rank while `num_gpu_blocks` is capped by `min_r(free_memory)`.
4. **Idle GB10 Cluster-0 Cortex-X925 (`CPUs 5..9`) wakeups:**
   - Periodic background polling threads (`gloo_tcp_loop`, `pt_nccl_watchdg`, `cuda-EvtHandlr`) ran on Cluster-0 Cortex-X925 (`5..9`) across multi-node shapes even when no multi-threaded NVMe expert pool was active, and `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` silently fell back to `5..9` whenever `NCCL_PROXY_CPUSET=0-4` matched the container's efficiency cpuset (`--cpuset-cpus=0-9,15-19`).

### `0-ULP` optimizations implemented in `spark-ds41f:candidate-80-r23`

1. **Zero-shard FFN fast-skip & partial zero-tail trimming (`tilelang/moe_experts.py`, `tilelang/linear.py`, `model/moe.py`):**
   - `real_inter == 0` (`TP7`): empties routed and shared expert weights/workspaces (`~3.9 GiB` saved on that shard), compiles only `zero_packs_kernel`, skips `gate`, `router`, `shared_experts`, and `TileLangExperts` on non-SP forwards (and skips `shared_experts` + `TileLangExperts` on SP prefill after `route_local`), while preserving L2 hooks and TP `all_reduce` / `reduce_scatter` collectives.
   - `0 < real_inter < padded_inter`: trims `routed_experts` to `max(128, ceil(real, 64))` (`TP5`: `512 -> 256`, `-50%`; `TP8`: `320 -> 128`, `-60%`, removing the 64-col `cp.async` tail) and trims `shared_experts` to exact `real` (`TP5`: `512 -> 256`, `-50%`; `TP8`: `320 -> 64`, `-80%`) with `_tilelang_split_override = {}` for `0-ULP` single-loop K-reduction identity.
2. **Dead `0`-head attention & L2-prefetch elimination (`model/attention.py`, `model/dspark.py`, `model/model.py`):**
   - Pure-SWA `0`-head layers run `fused_wqa_wkv` only when its TP `all_gather` collective is active (`tp_size > 1` and `rows <= 64`), skipping `fused_wqa_wkv` completely on all 3 DSpark draft layers and at `rows > 64`, and skipping `_front`, `q_norm`, `kv_norm`, and SWA KV cache writes at all row counts (including SP prefill `_sp_front`).
   - `DSparkDeepseekV4ForCausalLM` skips `_context_kv_projections`, disables `main_norm.with_cast`, and makes `precompute_and_store_context_kv` a 0-launch no-op whenever a rank's 3 draft layers have `n_local_heads == 0`.
   - `build_l2_prefetch` omits `gate`/`shared_experts` on `_zero_ffn_shard` layers and omits `wqa_wkv`/`wq_b` when skipped by `nxt.attn`.
3. **Deterministic per-layer water-filling shard placement (`model/placement.py`):**
   - Rotates logical attention (`o_groups`) and MoE shards across physical TP ranks per layer (preserving monotonic physical-rank order among equal-width nonzero shards and sharing one common draft-attention permutation across DSpark layers `40..42` so active draft ranks retain the fused 3-layer context-KV path).
   - Peak per-rank shardable weight RAM reduction (`spread <= 90 MiB` across ranks; identity on `TP1`, `TP2`, `TP4`, `PP2-TP2`, `PP2-TP4`):
     - `tp7-switched`: **`4.81 -> 3.79 GiB/rank` (`-1.02 GiB/rank`)**
     - `tp5-switched`: **`5.99 -> 5.27 GiB/rank` (`-0.72 GiB/rank`)**
     - `tp6-switched`: **`4.81 -> 4.43 GiB/rank` (`-0.38 GiB/rank`)**
     - `tp8-switched`: **`3.59 -> 3.30 GiB/rank` (`-0.29 GiB/rank`)**
     - `tp3*` / `pp2-tp3-switched`: **`8.98 -> 8.79 GiB/rank` (`-0.19 GiB/rank`)**
4. **Universal Cluster-0 Cortex-X925 core parking (`worker/cpu_affinity.py`, `tp6/7/8-switched.json`):**
   - Fixed `aux_efficiency_cpus` selection so `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` uses `A725 (0..4)` (`excluding` hot Cluster-1 L3 siblings `10..14`) even when `NCCL_PROXY_CPUSET=0-4`.
   - Across all 13 non-expert-offload multi-node shapes (`VLLM_DS41_EXPERT_SLOTS == 0` with `--cpuset-cpus=0-9,15-19`): parks background polling threads on `A725 (0..4)` (`5/5` Cluster-0 X925 cores `5..9` thread-free on `tp6/7/8-switched` and Stage 1 of `pp2-tp2/3/4`; `4/5` cores `6..9` thread-free with dedicated X925 core `5` for the single `engram-reader` thread on `tp3/4/5` and Stage 0 of `pp2-tp2/3/4`), while keeping all 5 cores `5..9` active for the multi-threaded NVMe `pread` pool on `tp1` and `tp2-*`.
