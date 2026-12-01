# DeepSeek-V4.1 Router Kernel Optimization Report (`dgx3` / NVIDIA GB10 SM121)

- **Host / GPU:** `dgx3`, `NVIDIA GB10` (SM121, 48 SMs, 24 MiB L2, 222.9 GB/s sustained 128 MiB D2D memcpy R+W, 206.9 GB/s Cold-L2 3.93 MiB streaming read ceiling)
- **Container / Stack:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`PyTorch 2.16.0.dev20261116+cu135`, `TileLang 0.1.16`, `CUDA 13.5`)
- **Methodology:** Cold-L2 CUDA graphs (`12` rotating weight copies for `384×5120` = `47.2 MB > 24 MiB L2`; `36` rotating weight copies for `128×5120` = `47.2 MB > 24 MiB L2`) + explicit `40 MiB` L2 flush before every timed replay, `5` warmups, `25` timed rounds (median reported).
- **Prototype files:** `router_opt_proto.py`, `bench_baseline_and_sweep_a.py`, `bench_sweep_a2_and_bw.py`, `bench_sm121_loads.py`, `bench_sweep_b_fused.py`, `bench_isolate.py`, `bench_next_gen.py`, `bench_final_and_verify.py`, `run_patched_pytest.py`, `sanitizer_target.py`.

---

## 1. Executive Summary

We uncovered **three concrete GB10 (SM121) microarchitecture findings** that overturn the initial occupancy/single-launch assumptions and yield a **100% bit-for-bit exact** (`0` ULP difference vs baseline AND prefill `bf16_gemm`) speedup of **`-27.7%`** (`-7.42 µs/L` = **`-0.297 ms/step`** across 40 target layers + **`-0.005 ms`** across 3 DSpark draft layers = **`-0.302 ms/step` total** at `M=6`, plus **`40.3 MiB/rank`** GPU memory saved):

1. **The `166 GB/s` wall was NOT low CTA count — it was `cp.async` lacking L2 evict-first hints on GB10!**
   - Sweeping TileLang's `bf16_gemm_partials` from `48` CTAs (`block_N=64, shards=8`) up to `384` CTAs (`block_N=16, shards=16`) changed GEMM latency by `< 0.4 µs` (`23.44 → 23.03 µs`, stuck at `166–171 GB/s`).
   - Micro-probing SM121 load instructions directly proved why: `cp.async.ca`, `cp.async.cg`, and `cp.async.cg.L2::256B` ALL saturate at **`165.9 GB/s` (`23.70 µs`)**, and default `ld.global` hits **`179.5 GB/s` (`21.91 µs`)** — whereas **`ld.global.cs.v4.u32`** hits **`202.4–204.1 GB/s` (`19.26 µs`)** and Blackwell's 256-bit **`ld.global.L1::no_allocate.L2::evict_first.v8.u32`** hits **`206.9 GB/s` (`19.01 µs`)**, a **`+24.7%`** Cold-L2 DRAM bandwidth jump over `cp.async`!
   - Replacing `cp.async` with `ld.global.L1::no_allocate.L2::evict_first.v8.u32` + direct `mma.sync.aligned.m16n8k16` (1-warp/CTA `block_N=8` with **zero `__syncthreads()`** for `M<=16`, `block_N=32` for `M=32..64`) + cooperative multi-warp `route_partials_coop` (`warps=6`, `float2` vectorized loads) drops unpacked BF16 router time from **`26.77 → 22.94 µs`** at `M=6` (**`-3.83 µs/L` = `-0.153 ms/40L`**), 100% bit-exact.

2. **12-bit LOSSLESS Packed BF16 (`pack_bf16_weight`, already in `spark_ds41/tilelang/vocab.py`) + `ld.global.cs` breaks straight through the 16-bit BF16 DRAM wall — with ZERO quantization loss and 100% bit-exactness!**
   - Unpacked 16-bit BF16 (`3.932 MB`) hits an absolute GB10 Cold-L2 hardware floor of `19.01 µs` (`206.9 GB/s`).
   - Losslessly packing the router weights into 12-bit storage (`2.949 MB`, `-25%` bytes, identical format to `TileLangSplitLinearMethod`'s `pack_bf16_layer`) lowers the Cold-L2 read floor to **`14.99 µs`** (`196.7 GB/s` physical = `262.2 GB/s` BF16-equivalent).
   - Our `packed_bf16_gemm_partials_evict` (`ld.global.cs.v4.u32` + in-register 12-bit unpack + exact exception restoration + `mma.sync.m16n8k16`, zero-barrier 1-warp `block_N=8` for `M<=16`) + `route_partials_coop(warps=6)` achieves **`19.18–19.35 µs`** at `M=1..6` (**`203–205 GB/s` BF16-equiv end-to-end**, **`-7.26 to -7.43 µs/L` = `-0.290 to -0.297 ms/40L`**) and **`19.69–21.05 µs`** at `M=16..64` (**`-0.248 to -0.276 ms/40L`**) — **100% bit-for-bit identical** to baseline and prefill `bf16_gemm`.

3. **2-kernel PDL (`evict-GEMM` + `route_partials_coop`) strictly beats single-launch atomic last-CTA fusion at EVERY `M` (even `M=1`!)**
   - Inlining `route` into the GEMM kernel inflates register pressure across all 96–384 GEMM CTAs (`+1.5–2.0 µs` GEMM regression) AND serializes `M` rows onto 1 SM in the last CTA (`+2.0–3.1 µs` per row-round: `M=1: 20.32 µs`, `M=3: 24.56 µs`, `M=6: 30.48 µs`, `M=16: 50.41 µs`).
   - By contrast, keeping `route_partials_coop` as a separate PDL-chained launch lets `M` CTAs run in parallel across `M` SMs with `6` warps (`192` threads = `2` experts/thread, `float2` loads) in **`2.37 µs`** (`M=6`) to **`3.00 µs`** (`M=48`), beating single-launch fusion by **`-0.63 µs` at `M=1`**, **`-4.8 µs` at `M=3`**, **`-11.1 µs` at `M=6`**, and **`-30.6 µs` at `M=16`**.

---

## 2. GB10 Cold-L2 Hardware Ceiling & Load Instruction Probe

Reference 128 MiB D2D memcpy (`R+W`): `1204.4 µs` → **`222.9 GB/s`**.
Cold-L2 read-only sweep on `3.932 MB × 12 copies = 47.2 MB` (and `2.949 MB × 12` for 12-bit packed):

| Instruction / Access Pattern | Bytes / Call | Cold-L2 Time | Physical BW | BF16-Equiv BW |
|---|---:|---:|---:|---:|
| `cp.async.ca.shared.global` (TileLang baseline GEMM path) | 3.932 MB | `23.70 µs` | `165.9 GB/s` | `165.9 GB/s` |
| `cp.async.cg.shared.global` / `.L2::256B` | 3.932 MB | `23.70 µs` | `165.9 GB/s` | `165.9 GB/s` |
| `ld.global.v4.u32` (default `ca` / `cg`) | 3.932 MB | `21.91 µs` | `179.5 GB/s` | `179.5 GB/s` |
| `ld.global.v8.u32` (256-bit default) | 3.932 MB | `21.57 µs` | `182.3 GB/s` | `182.3 GB/s` |
| `ld.global.cs.v4.u32` / `L1::evict_first.L2::256B` / `ld.global.lu` | 3.932 MB | `19.26–19.43 µs` | `202.4–204.1 GB/s` | `202.4–204.1 GB/s` |
| **`ld.global.L1::no_allocate.L2::evict_first.v8.u32` (256-bit)** | **3.932 MB** | **`19.01 µs`** | **`206.9 GB/s`** | **`206.9 GB/s`** |
| **12-bit packed `ld.global.L1::no_allocate.L2::evict_first.v8.u32`** | **2.949 MB** | **`14.99 µs`** | **`196.7 GB/s`** | **`262.2 GB/s`** |
| cuBLAS (`torch.matmul` BF16→BF16, GEMM only) | 3.932 MB | `21.00 µs` (`M=1`) / `25.15 µs` (`M=6`) / `24.47 µs` (`M=48`) | `156–187 GB/s` | `156–187 GB/s` |

---

## 3. Sweep A & Sweep B Summary (Target `384 × 5120`, `top_k=6`)

### 3.1 Sweep A1: Tuned TileLang MMA (`cp.async`) + `route_partials`
All 23 valid TileLang MMA configurations (`block_N ∈ {16,32,64}`, `block_K ∈ {32,64,128}`, `shards ∈ {8,10,16,20,32}`, `stages ∈ {2,3}`, `threads ∈ {64,128}`, `48..384` CTAs) remained pinned by GB10's `cp.async` ceiling:
- Baseline `(bN=64, bK=64, sh=8, st=3, th=128, chain, 48 CTAs)`: GEMM `23.37 µs`, Total `26.86 µs` (`M=6`) / `27.32 µs` (`M=48`).
- Best TileLang `cp.async` MMA `(bN=16, bK=128, sh=10, st=2, th=64, chain, 240 CTAs)`: GEMM `23.04 µs`, Total `26.69 µs` (`M=6`) / `27.79 µs` (`M=48`) — only `-0.17 µs`!
- PDL impact verified (`bN=32, bK=64, sh=16`): `pdl.chain()` (`27.12 µs`) beats `late` trigger (`27.54 µs`) and `none` (`27.97 µs`) by **`-0.85 µs`**.

### 3.2 Sweep A2: Direct BF16 Vec-Dot (`uint4` FMA) + `route_partials`
- Replacing `cp.async` with `ld.global.cs.v4.u32` immediately dropped GEMM latency from `23.27 µs` (`cs=0`) to **`20.20 µs` (`M=1`) / `20.63 µs` (`M=6`)** (`190.6 GB/s`, `-2.64 µs`), total `23.27 / 23.82 µs` with stock `route_partials`.
- However, scalar FMA loses batch-invariance vs prefill `bf16_gemm` (different FP32 reduction order → `max |Δw| = 8.94e-8`, occasional 1-rank tie flip) and degrades sharply for `M >= 16` (`25.6–34.8 µs` at `M=16`, `49–58 µs` at `M=48`).
- Our `mma.sync.m16n8k16` + `v8.u32 evict_first` kernel (`bf16_gemm_partials_evict`) matches Vec-Dot's speed at `M=1..6`, dominates at `M=16..64`, **and stays 100% bit-for-bit identical to prefill `bf16_gemm`!**

### 3.3 Sweep B: Single-Launch Fused `gate_and_route` (Atomic Last-CTA)
Tested both 1-warp/row (`B2`, `B3`, `B4`) and lightweight 3-reg/thread 4-warp cooperative routing (`B4-LightFused`) in the last CTA:

| Variant (`sh=8`, bit-exact except B2) | `M=1` | `M=3` | `M=6` | `M=16` | `M=48` | `M=64` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `B2` Vec-Dot Fused (`sh=1, r=6, w=4`) | `23.95 µs` | `25.40 µs` | `30.64 µs` | `32.15 µs` | — | — | Slower (reg spill + serial route) |
| `B3` Unpacked MMA Fused (`bN=32, w=4`) | `24.72 µs` | `24.97 µs` | `28.06 µs` | `34.37 µs` | `60.92 µs` | `73.81 µs` | Slower (reg bloat + 1-CTA serial) |
| `B4` Packed12 MMA Fused (`bN=32, w=4`) | `22.50 µs` | `22.76 µs` | `26.00 µs` | `33.00 µs` | `59.20 µs` | `71.34 µs` | Slower (reg bloat + 1-CTA serial) |
| `B4-LightFused` (3-reg coop 4w in last CTA) | `20.32 µs` | `24.56 µs` | `30.48 µs` | `50.41 µs` | — | — | Slower even at `M=1`! |
| **Winner B: 2-Kernel PDL (`Packed12-Evict` + `route_coop w=6`)** | **`19.18 µs`** | **`19.26 µs`** | **`19.35 µs`** | **`19.81 µs`** | **`20.65 µs`** | **`21.05 µs`** | **FASTEST AT EVERY `M`!** |

Note on 12-bit packed weight layout: Group-interleaved `[N, K/128, 192]` (`17.13 µs` GEMM) was slightly slower than existing `pack_bf16_weight` `[N, K + K/2]` (`16.97 µs` GEMM), so **no new weight packing layout is needed** — the existing `pack_bf16_layer` format in `spark_ds41/tilelang/linear.py` is already optimal.

---

## 4. Final Head-to-Head Cold-L2 Results (100% Bit-Exact)

### 4.1 Standalone `route_partials_coop` Warp Sweep
- **Target `(384, top_k=6, shards=8)`:**
  - Stock `route_partials` (1 warp/row, 2 warps/CTA): `3.73 µs` (`M=1`) / `3.93 µs` (`M=6`) / `4.41 µs` (`M=48`) / `4.61 µs` (`M=64`)
  - `route_partials_coop(warps=3, 96 th, float4)`: `2.53 µs` (`M=6`) / `3.22 µs` (`M=48`)
  - `route_partials_coop(warps=4, 128 th, scalar)`: `2.71 µs` (`M=6`) / `3.22 µs` (`M=48`)
  - **`route_partials_coop(warps=6, 192 th, float2)`**: **`2.37 µs`** (`M=6`, `-1.56 µs/L`) / **`3.00 µs`** (`M=48`, `-1.41 µs/L`)
- **DSpark Draft `(128, top_k=3, shards=20)`:**
  - `route_partials_coop(warps=1, 32 th, float4)`: `1.65 µs` (`M=6`) / `1.93 µs` (`M=48`)
  - **`route_partials_coop(warps=2, 64 th, float2)`**: **`1.48 µs`** (`M=6`) / **`1.76 µs`** (`M=48`)

### 4.2 Target MoE Gate: `(N=384, K=5120, top_k=6, shards=8)` — `× 40 Layers`
Optimal warp schedules:
- **Winner A (`Unpacked-Evict` + `route_coop w=6`):** `warps=1` (`bN=8`, zero `__syncthreads()`) for `block_M=16`; `warps=4` (`bN=32`) for `block_M ∈ {32, 48, 64}`.
- **Winner B (`Packed12-Evict` + `route_coop w=6`):** `warps=1` (`bN=8`, zero `__syncthreads()`) for `block_M=16`; `warps=4` (`bN=32`) for `block_M ∈ {32, 64}`; `warps=2` (`bN=16`) for `block_M=48`.

| `M` | Baseline (`µs`) | Base BW | Winner A: Unpacked-Evict (`µs`) | Δ vs Base | Save ×40L | Winner B: Packed12-Evict (`µs`) | BF16-Eq BW | Δ vs Base | **Save ×40L** | Bit-Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1` | `26.43` | `148.8 GB/s` | `22.50` | `-3.93 µs` | `-0.157 ms` | **`19.18`** | `205.1 GB/s` | **`-7.26 µs` (-27.5%)** | **`-0.290 ms`** | **EXACT** |
| `3` | `26.69` | `147.3 GB/s` | `22.60` | `-4.09 µs` | `-0.164 ms` | **`19.26`** | `204.2 GB/s` | **`-7.43 µs` (-27.8%)** | **`-0.297 ms`** | **EXACT** |
| `6` | `26.77` | `146.9 GB/s` | `22.94` | `-3.83 µs` | `-0.153 ms` | **`19.35`** | `203.2 GB/s` | **`-7.42 µs` (-27.7%)** | **`-0.297 ms`** | **EXACT** |
| `16` | `26.60` | `147.8 GB/s` | `23.01` | `-3.59 µs` | `-0.144 ms` | **`19.81`** | `198.5 GB/s` | **`-6.79 µs` (-25.5%)** | **`-0.272 ms`** | **EXACT** |
| `32` | `26.60` | `147.8 GB/s` | `24.30` | `-2.30 µs` | `-0.092 ms` | **`19.69`** | `199.7 GB/s` | **`-6.91 µs` (-26.0%)** | **`-0.276 ms`** | **EXACT** |
| `48` | `26.94` | `146.0 GB/s` | `23.78` | `-3.15 µs` | `-0.126 ms` | **`20.65`** | `190.4 GB/s` | **`-6.29 µs` (-23.3%)** | **`-0.252 ms`** | **EXACT** |
| `64` | `27.29` | `144.1 GB/s` | `24.13` | `-3.17 µs` | `-0.127 ms` | **`21.05`** | `186.8 GB/s` | **`-6.24 µs` (-22.9%)** | **`-0.250 ms`** | **EXACT** |

*(Note: Winner B also reduces resident gate weight memory by `25%` = **`39.3 MiB/rank`** across the 40 target MoE layers.)*

### 4.3 DSpark Draft MoE Gate: `(N=128, K=5120, top_k=3, shards=20)` — `× 3 Layers`
DSpark's 3 draft MoE layers use `(E=128, H=5120, top_k=3)` BF16 (`1.311 MB/L` unpacked, `0.983 MB/L` 12-bit packed) with query batch sizes `num_reqs × 5` (`5, 10, 15, ...`). Optimal schedule: `warps=1` (`block_M <= 32`), `warps=2` (`block_M >= 48`), `route_partials_coop(warps=2)`.

| `M` | Baseline (`µs`) | Winner A: Unpacked-Evict (`µs`) | Δ vs Base | Winner B: Packed12-Evict (`µs`) | BF16-Eq BW | Δ vs Base | Save ×3L | Bit-Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1` | `9.58` | `8.70` | `-0.88 µs` | **`7.98`** | `164.2 GB/s` | **`-1.59 µs` (-16.6%)** | `-0.005 ms` | **EXACT** |
| `3` | `9.72` | `8.65` | `-1.07 µs` | **`7.99`** | `164.0 GB/s` | **`-1.73 µs` (-17.8%)** | `-0.005 ms` | **EXACT** |
| `5` | `9.69` | `8.70` | `-0.99 µs` | **`7.99`** | `164.1 GB/s` | **`-1.70 µs` (-17.5%)** | `-0.005 ms` | **EXACT** |
| `6` | `9.69` | `8.67` | `-1.03 µs` | **`8.04`** | `163.0 GB/s` | **`-1.65 µs` (-17.0%)** | `-0.005 ms` | **EXACT** |
| `10` | `9.72` | `8.71` | `-1.01 µs` | **`8.10`** | `161.9 GB/s` | **`-1.62 µs` (-16.7%)** | `-0.005 ms` | **EXACT** |
| `16` | `9.75` | `8.75` | `-1.00 µs` | **`8.24`** | `159.1 GB/s` | **`-1.51 µs` (-15.5%)** | `-0.005 ms` | **EXACT** |
| `48` | `10.32` | `9.20` | `-1.11 µs` | **`9.21`** | `142.3 GB/s` | **`-1.11 µs` (-10.8%)** | `-0.003 ms` | **EXACT** |

---

## 5. Accuracy, Test Suite & `compute-sanitizer` Verification

1. **Exhaustive Bit-Exactness (`bench_final_and_verify.py`):**
   - Verified `0` ULP difference (`torch.equal(ids, ref_ids)` and `torch.equal(wts.view(int32), ref_wts.view(int32))`) for BOTH Winner A (`Unpacked-Evict`) and Winner B (`Packed12-Evict`, with injected outlier exceptions `42.0`, `-128.0`, `1e-6`) against prefill `bf16_gemm(..., shards=S)` + `TileKernelsRouter` across:
     - `(384, 5120, top_k=6, shards=8)` and `(128, 5120, top_k=3, shards=20)`
     - Input scales `{0.01, 1.0, 10.0}` and `M ∈ {1, 3, 6, 16, 17, 48, 64, 65, 158, 256}`
     - Exact all-zero ties (verifies deterministic lowest-expert-id tie-breaking `[0..top_k-1]`)
     - Vision `image_mask` (`bool`, `int32` `input_ids`, `int64` `input_ids`, `image_lo=129264, image_count=5`)
     - Padding mask (`padding=True`) and CED decoder routing mask (`padding=False`) with **NaN** in `X` on skipped rows (`ids == -1`, `weights == 0.0`, no `device_assert` fired).

2. **Official Router Test Suite (`test_deepseek_v41_tilelang_router.py`, monkeypatched without modifying `packages/spark_ds41/`):**
   - `MODE=unpacked`: **`97 passed, 0 failed`** (`9.29s`)
   - `MODE=packed12`: **`97 passed, 0 failed`** (`3.24s`)

3. **NVIDIA `compute-sanitizer` (`2025.3.1.0`) across all winning kernels (`bf16_gemm_partials_evict` w=1/2/4, `packed_bf16_gemm_partials_evict` w=1/2/4, `route_partials_coop` w=6/2, target + draft, vision + padding + CED + NaN pad rows + outlier exceptions):**
   - `--tool memcheck`: **`0 errors`**
   - `--tool initcheck`: **`0 errors`**
   - `--tool racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`**
   - `--tool synccheck`: **`0 errors`**

---

## 6. Clean Integration Sketch for `spark_ds41/tilelang/{gemm,linear,router}.py`

### 6.1 `spark_ds41/tilelang/gemm.py`
Add `bf16_gemm_partials_evict` and `packed_bf16_gemm_partials_evict` (from `router_opt_proto.py`, ~230 lines of self-contained inline PTX/CUDA via `T.import_source`, wrapped with `@tilelang.jit(pass_configs={TL_DISABLE_WARP_SPECIALIZED: True})`). Keep `bf16_shards` unchanged (`8` for `(384, 5120)`, `20` for `(128, 5120)`) so every decode and prefill path remains **100% bit-for-bit identical** and batch-invariant.

```python
ROUTER_EVICT_WARPS = {
    (384, 5120, True):  {16: 1, 32: 4, 48: 2, 64: 4},  # packed12
    (384, 5120, False): {16: 1, 32: 4, 48: 4, 64: 4},  # unpacked fallback
    (128, 5120, True):  {16: 1, 32: 1, 48: 2, 64: 2},  # draft packed12
    (128, 5120, False): {16: 1, 32: 2, 48: 2, 64: 2},  # draft unpacked
}
```

### 6.2 `spark_ds41/tilelang/linear.py`
1. For router gates (`getattr(layer, "tilelang_router", None) is not None`, or via a dedicated `pack_bf16 = True` flag on `TileLangLinearMethod`):
   - In `process_weights_after_loading(layer)`: call `pack_bf16_layer(layer, shards)` (already implemented at `linear.py:1108`!) when `n in (384, 128)` and `k % 128 == 0` and `(k // 128) % shards == 0`.
   - In `_bf16_kernels(layer)`:
     - Use `packed_bf16_gemm_partials_evict(n, k, shards, layer.packed_bf16_exponent_base, block_M=bm, warps=...)` for decode `partials` when packed (or `bf16_gemm_partials_evict` when unpacked!).
     - For prefill (`rows > tilelang_split_rows = 256`) when packed: declare `kernels["unpack"] = prepare.call(packed_bf16_unpack, n, k, layer.packed_bf16_exponent_base)` and unpack into workspace scratch before calling `bf16_gemm(..., shards=shards)` (exact same pattern `TileLangSplitLinearMethod._split_bf16` already uses at `linear.py:1329-1337`! Unpacking `3.93 MB` takes `< 20 µs`, completely negligible on `>256`-token prefills; and `get_workspace_size` accounts for `(n, k)` BF16 when `num_tokens > split_rows`).
     - In `partials_kernel(layer, rows)`: dispatch `(x, layer.weight, layer.weight_exception_entries, layer.weight_row_offsets, partials)` when `hasattr(layer, "packed_bf16_exponent_base")`.
   - **Zero-risk staged rollout option:** Ship Winner A (`bf16_gemm_partials_evict` + `route_partials_coop`, zero weight format change, `-0.153 ms/step`) or go straight to Winner B (`packed_bf16_gemm_partials_evict` + `route_partials_coop`, `-0.302 ms/step` + `40.3 MiB` saved, reusing existing `pack_bf16_layer` + `packed_bf16_unpack`).

### 6.3 `spark_ds41/tilelang/router.py`
Add `route_partials_coop` (from `router_opt_proto.py`) and select `warps = 6 if num_experts == 384 else (2 if num_experts == 128 else None)` inside `TileLangGateRouter._partials_kernels` (falling back to existing `route_partials` for any non-divisible `num_experts`). Note: `warp_key` and `warp_idx` MUST remain direct `__shared__` arrays inside `route_partials_coop_impl` (never `__restrict__` pointer args) to guarantee `nvcc` reloads them after `__syncthreads()`.
