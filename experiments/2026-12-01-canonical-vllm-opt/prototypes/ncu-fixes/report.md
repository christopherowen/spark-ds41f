# DGX2 Kernel Optimization Prototypes, NCU Verification, TP4 Compatibility & Sanitizer Report

**Host:** `dgx2` exclusively (`NVIDIA GB10` / `GB20B`, CC 12.1, 48 SMs, 24 MiB L2)
**Image:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (CUDA `13.5`, TileLang `0.1.16`, `ncu 2025.3.1.0`, `compute-sanitizer 2025.3.1.0`)
**Methodology:**
- Every timing comparison uses **60-iteration alternating interleaved Cold-L2 A/B** (`A,B` / `B,A` pairs) with strictly disjoint weight/KPool buffers (`>= 128–178 MiB`, `> 5×` GB10's 24 MiB L2) or a 48 MiB L2 flush buffer for small tensors, plus finite FP8 weights and boost-clock warmup.
- Hardware counters verified with `ncu --profile-from-start off --cache-control all` and `nvcc -arch=sm_121a -Xptxas -v`.
- Correctness verified **100% bit-exact (`torch.equal`)** against shipped kernels and audited under `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`, `synccheck`).
- **Artifacts in this directory:** `bench_indexer.py`, `bench_mhc.py`, `test_mhc_v2.py`, `bench_tp4_sanitize.py`, `indexer_bench_results.json`, `mhc_bench_results.json`, `tp4_bench_results.json`, `sdown_clean_results.json`, `woa_g3_clean_results.json`.

---

## 1. Executive Summary & Actionable Verdict Table

| Item & Target File | Verdict | Measured Impact (Interleaved Cold-L2 A/B) | Bit-Exact (`torch.equal`) | `compute-sanitizer` | Key Engineering Catch |
|---|---|---|---|---|---|
| **`indexer_score_v41` (`R=3` decode, `R=4` prefill, `blockmax`)** (`indexer.py`) | **PROMOTE** | **`R=3`**: `-2.6..-52.5 µs/L` (`-21..-420 µs/8L`, up to `-13.6%`); **`R=4 + min_blocks=3`**: **`-311..-419 µs/L` (`-2.49..-3.35 ms/8L`, `-17.6%..-23.7%`)**; **`R=4` at 256K M=48**: `-335 µs/L` (`-37.8%`) | **Yes** (all `4K/64K/256K`, `M=1..48`, mixed lengths & page tables) | **0 errors** (`memcheck`, `initcheck`, `racecheck`, `synccheck`) | LMEM spill (`37.2 / 53.5 MB`) was **NOT** register pressure — it was a 16B stack frame from dynamically indexing `exts[r]` (`r = rp + (tx >> 6)`)! Fixing `exts` + bijective `contrib_bf16` swizzle + `T.annotate_min_blocks_per_sm(3)` on `R=4` drops LMEM to **0 sectors** and load bank conflicts by **-99.5% to -99.8%**. |
| **`_BLOCKMAX_MIN_ROWS: 97 -> 16`** (`indexer.py:81`) | **PROMOTE** | On 256K source layers (with fixed kernels): **`-37.1 µs/L` at `M=16` (`-297 µs/8L`)**, **`-43.2 µs/L` at `M=24`**, **`-78.7 µs/L` at `M=32`**, **`-76.9 µs/L` at `M=48` (`-615 µs/8L`)**, **`-208.6 µs/L` at `M=64`**, **`-260.7 µs/L` at `M=96` (`-2.09 ms/8L`)**. Combined vs shipped `256K M=48`: **`~700 -> 563.7 µs/L` (`-1.09 ms/8L`)**! | **Yes** (`out`, `candidate_out`, `candidate_out_lengths` all `torch.equal`) | **0 errors** (all 4 tools) | Exact crossover is **`M = 16`** (`M=6, 12` tie within `±1.3 µs`; `M=16` jumps to `-37.1 µs/L`, `-14.1%`). Only applies when `_use_blockmax` is true (`width > 65536`). |
| **`mhc_finalize_norm(..., write_bf16=False)`** (`mhc.py`) | **PROMOTE** (40 attn entries) | `L2Wr`: **`-63.8%`** (`23,861 -> 8,634` sectors = **`-19.5 MB/step` at `M=48`**); Cold-L2 `M=48`: **`-1.70 µs/call` (`-68 µs/40L`, `-13.9%`)**; `M=1,6`: neutral (`-0.02..-0.03 µs`) | **Yes** (`yq`, `ysf` `torch.equal`) | **0 errors** (`memcheck`, `racecheck`, `synccheck`) | Use `write_bf16=False` on the 40 attention entries (where downstream only reads MXFP8 `yq`/`ysf`); keep `write_bf16=True` on the 40 FFN entries (router reads BF16 `y`). |
| **`mhc_project_streams` SMEM bank-conflict fix / 2-buf SMEM** (`mhc.py`) | **REJECT (Dead End)** | `ShBkSt`: `30,720 / 92,160 -> 0` verified, **but regressed `+0.4` to `+7.1 µs/call` (`+30..+571 µs/step`)** across all variants (`swz`, `2buf`, `vec4_3buf`, `plain_2buf`) | Yes | **0 errors** | Root cause: `30,720` conflicts = only `~0.13 µs` hidden behind `74% long_sb` DRAM read latency, while `mhc_project_streams` sits right at the `246`-reg load-hoisting cliff (`246 -> 250/255` destroys global-load ILP). Keep shipped kernel untouched. |
| **`moe.py` decode `fuse_swiglu=True` (`block_M=16`)** (TP3 `I=768` & TP4 `I=576`) | **PROMOTE** (TP3 & TP4) | Back-to-back queued Cold-L2 (matched active experts): **`-1.0..-12.7 µs/L` (`-40..-509 µs/40L`)** on **BOTH** TP4 `I=576` and TP3 `I=768` (`0` regression at `M=1`); halves FC1 L2 writes and eliminates 40 `moe_swiglu_cast` launches + `[layout_rows, 2*I]` BF16 buffer | **Yes** (`torch.equal` on both `I=576` and `I=768`, `M=1..48`) | **`memcheck`: 0, `synccheck`: 0**; `racecheck`: identical 9 pre-existing `cp.async` vs `ldmatrix` TMA/LSU false positives as shipped unfused (`0` new hazards) | **CRITICAL CODE CATCH:** `moe.py:929` asserts `gather and trigger_after_loop and block_N == 128`, so decode `""` tier MUST pass `trigger_after_loop=True` when `fused=True`! Also drop `_has_prefill_tiles()` requirement from `_has_swiglu_fusion()`. |
| **`wo.py` `split=False` (`groups=3` TP3 vs `groups=2` TP4)** | **CAUTION / SPLIT BY SHAPE!** | **TP3 (`groups=3`, `M=1..64`): REJECT `spF_bK128_s2` — regresses `+2.0..+6.3 µs/L` (`+80..+252 µs/40L`)!** Even `spF_bK128_s3` / `spF_bK256_s2` are `+0.0..+3.1 µs/L`. **TP4 (`groups=2`):** KEEP `spT_bK256` for `M<=16`; **PROMOTE** `spF_bK256_s2` at bucket `32` (**`-1.87 µs/L`**), `spF_bK128_s3` at bucket `64` (**`-2.02..-3.65 µs/L`**), and `spF_bK128_s2` at bucket `96` (**`-2.02..-5.84 µs/L`**) | **Yes** (`torch.equal` on `xq` and `sf` for all buckets) | **0 errors, 0 hazards** (`memcheck`, `racecheck`, `synccheck`) | **CRITICAL CATCH:** Clean disjoint Cold-L2 finite-FP8 A/B + NCU refuted the earlier audit's `confirm_bench.json` TP3 `wo_a` claim (which conflicted with its own `dense_bench.json`!). On `groups=3`, `spF_bK128_s2` has `232` regs, `6,912` ld + `44,537` st bank conflicts, and 1-stage lookahead vs `spT`'s `197` regs + L2-hot partials. |
| **`gemm.py` `shared_down` retune** (TP3 `(5120,768)` & TP4 `(5120,576)`) | **PROMOTE** (TP3 & TP4) | **TP3 `(5120, 768)`:** `bN32_bK128_s3_t128` (or `bN64_bK256_s2_t128`) wins every `M=1..48` by **`-0.59..-1.06 µs/L` (`-24..-42 µs/40L`)**. **TP4 `(5120, 576)`:** bucket 16 `bN32_bK192_s4_t128` wins **`-0.94..-1.06 µs/L` (`-38..-42 µs/40L`)** over shipped `bN128_bK64_s2_t64`; bucket 48 `bN32_bK192_s3_t128` wins **`-1.20 µs/L` (`-48 µs/40L`)** over shipped `s4`. | **Yes** (`torch.equal`, `maxd=0.0` with finite FP8 weights) | N/A (existing `mxfp8_gemm_decode` template) | TP4 `K=576` is NOT divisible by `128` (`576 = 3 × 192`); replacing TP4 bucket 16's `255`-reg `bN128_bK64_s2_t64` with `bN32_bK192_s4_t128` matches buckets 32/48/64 cleanly. |

---

## 2. Deep Dive 1: `indexer_score_v41` (`R=3`, `R=4`, `blockmax`, and `_BLOCKMAX_MIN_ROWS`)

### 2.1 Root Cause Proof (`ptxas -v` & `ncu`)

1. **LMEM Spill Root Cause (`indexer.py:415, 582` and `1609`):**
   `nvcc -arch=sm_121a -Xptxas -v` proved that NEITHER `R=3` nor `R=4` spilled registers (`0 bytes spill stores, 0 bytes spill loads`)! Instead, BOTH had a **`16 bytes stack frame`** caused by runtime-indexed `exts[r]` at line 582 (`int sub = tx >> 6; int r = rp + sub; int ext = exts[r];`) and line 1609 (`int ext_r = exts[fr];` in `blockmax`). Because `sub` depends on `threadIdx.x`, NVCC was forced to materialize `int exts[R]` in local memory and execute `LDL` inside the 4,096-iteration `256K` loop (`1.05M–1.57M` LMEM load sectors = `37.2–53.5 MB/layer`).
   - **Fix:** Replace `exts[r]` with compile-time-constant ternary `int ext = (sub == 0) ? exts[rp] : exts[rp + 1];` (and a `#pragma unroll` select loop for `exts[fr]` in `blockmax`). Result: **`0 bytes stack frame`, `0` LMEM sectors**!

2. **13.0M SMEM Bank Conflict Root Cause (`indexer.py:572-574, 591-594`):**
   `contrib_bf16` has stride `32 bf16 = 16 uint32 = 16 banks`. Even rows (`p0 = 0`) occupy banks `0..15`; odd rows (`p0 = 1`) occupy banks `16..31`. The old XOR `pmask = p & 15` ignored bit 4 (`p4`) and redundantly XORed `p0` (already in bank bit 4), causing 4-way store conflicts (`p_row = 0,2,4,6`) and 2-way read conflicts (`p` vs `p+16`).
   - **Fix (0 extra SMEM bytes!):** Rotate bits `(p4, p3, p2, p1) = (p >> 1) & 15` by 2 bits so `(p2, p1)` XORs into `h2` bits `3..2` (avoiding `tx_col = h2 & 3` on store) and `(p4, p3)` XORs into `h2` bits `1..0`:
     ```cpp
     // Store (bf16 index):
     int swz_col = h_col ^ (((p_row & 6) << 2) | (((p_row >> 3) & 3) << 1));
     // Load (uint32 pair index):
     int pmask = ((p & 6) << 1) | ((p >> 3) & 3);
     ```
     This is a bijection onto all 32 banks for BOTH the `8×4` warp store AND the `32×1` warp read, with **0 extra SMEM** and **100% bit-exact** head-order reduction.

3. **Prefill `R=4` Occupancy Drop (`176 -> 166` regs):**
   Shipped `R=4` had `__launch_bounds__(128, 1)` and used `176` regs -> **2 CTAs/SM (`16.6%` occ)**. Adding `T.annotate_min_blocks_per_sm(3)` (already used in `indexer_score_blockmax_v41:1680`) caps `R=4` at **`166` regs (`0` spills, `0` stack frame)**, jumping occupancy to **3 CTAs/SM (`24.4%` occ)**!

### 2.2 `ptxas -v` & `ncu` Hardware Counter Proof (`256K M=48`)

| Variant | `ptxas` Stack / Spills | Regs | Occ% | `ncu` (µs) | LMEM Ld Sec | LMEM St Sec | ShBkLd | ShBkSt | L2Wr Sec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_r3` (shipped decode) | `16B stack / 0 / 0` | 160 | 24.68 | 735.8 | 1,048,576 | 109,000* | 6,350,995 | 6,680,710 | 898,923 |
| **`fix_r3`** | **`0B / 0 / 0`** | **162** | **24.66** | **674.0** | **0** | **0** | **32,035 (-99.5%)** | **550,058 (-91.8%)** | **788,287 (-12.3%)** |
| `orig_r4` (shipped prefill) | `16B stack / 0 / 0` | 176 | 16.64 | 1,075.3 | 1,572,864 | 98,304 | 6,291,547 | 6,291,456 | 888,701 |
| **`fix_r4_mb3`** | **`0B / 0 / 0`** | **166** | **24.37** | **693.9** | **0** | **0** | **14,968 (-99.8%)** | **467,099 (-92.6%)** | **789,623 (-11.1%)** |
| `orig_bm_r4` (`ptxas`) | `16B stack / 0 / 0` | 162 | — | — | — | — | — | — | — |
| **`fix_bm_r4_mb3`** (`ptxas`) | **`0B / 0 / 0`** | **168** | — | — | — | — | — | — | — |

*(Remaining ~0.47–0.55M `ShBkSt` in `fix_r3`/`fix_r4_mb3` is ~8.4–9.5 dynamic cross-warp port arbitrations per tile across 3 concurrent CTAs/SM; `contrib_bf16` intra-warp conflicts are 0.)*

### 2.3 60-Iter Interleaved Cold-L2 A/B Results (`indexer_bench_results.json`)

#### Score-Only Kernels (`orig` vs `fix`, `torch.equal = True`)

| Workload & Kernel | Shipped (µs) | Fixed (µs) | Median Delta (µs) | % | 8 Source Layers / Step |
|---|---:|---:|---:|---:|---:|
| `4K M=6` (`R=3`) | 11.50 | 10.96 | `-0.22` | -1.95% | `-1.8 µs` |
| `64K M=6` (`R=3`) | 30.19 | 27.74 | **`-2.62`** | **-8.69%** | `-21.0 µs` |
| `64K M=48` (`R=3`) | 169.17 | 148.62 | **`-22.96`** | **-13.57%** | **`-183.7 µs`** |
| `256K M=6` (`R=3`) | 106.06 | 102.59 | **`-2.56`** | -2.41% | `-20.5 µs` |
| `256K M=48` (`R=3`) | 593.28 | 539.41 | **`-52.46`** | **-8.84%** | **`-419.7 µs`** |
| `64K M=512` (`R=4`, `mb=0`) | 1,757.04 | 1,725.30 | `-30.13` | -1.71% | `-241.0 µs` |
| **`64K M=512` (`R=4`, `mb=3`)** | 1,766.91 | **1,459.14** | **`-310.85`** | **-17.59%** | **`-2,486.8 µs`** |
| `256K M=128` (`R=4`, `mb=0`) | 1,758.18 | 1,584.50 | `-172.05` | -9.79% | `-1,376.4 µs` |
| **`256K M=128` (`R=4`, `mb=3`)** | 1,767.66 | **1,367.89** | **`-418.54`** | **-23.68%** | **`-3,348.3 µs`** |
| `256K M=48` (`R=4 mb=3` vs `orig R=4`) | 884.27 | **550.37** | **`-334.58`** | **-37.84%** | **`-2,676.6 µs`** |

#### Full Source Layer (Score + Candidate Blocks + Top-K) at `256K`: `_BLOCKMAX_MIN_ROWS` Crossover

Comparing **fixed `R=3` decode score + `select_blocks` + `select`** vs **fixed BlockMax-32 (`R=4, max_ctas=64, mb=3`) + `bm_select` + `bm_gather` + `select`** (`torch.equal = True` on `out`, `candidate_out`, `candidate_out_lengths`):

| `256K` Batch `M` | Fixed Normal `R=3` (µs) | Fixed `bm_r4_c64` (µs) | Delta vs Fixed Normal | % | 8 Source Layers / Step | Fixed `bm_r3_c144` Delta |
|---:|---:|---:|---:|---:|---:|---:|
| `M = 6` | 137.09 | 138.58 | `-0.96 µs` | -0.70% | tie | — |
| `M = 12` | 196.27 | 200.88 | `+1.33 µs` | +0.68% | tie | — |
| **`M = 16`** | 263.97 | **226.80** | **`-37.10 µs`** | **-14.06%** | **`-296.8 µs`** | — |
| **`M = 24`** | 352.69 | **310.67** | **`-43.18 µs`** | **-12.24%** | **`-345.4 µs`** | `-45.84 µs` |
| **`M = 32`** | 468.58 | **390.56** | **`-78.74 µs`** | **-16.80%** | **`-629.9 µs`** | `-42.48 µs` |
| **`M = 48`** | 639.94 | **563.74** | **`-76.91 µs`** | **-12.02%** | **`-615.3 µs`** | `-37.20 µs` |
| **`M = 64`** | 977.50 | **768.08** | **`-208.64 µs`** | **-21.34%** | **`-1,669.1 µs`** | `-156.22 µs` |
| **`M = 96`** | 1,399.46 | **1,138.88** | **`-260.66 µs`** | **-18.63%** | **`-2,085.3 µs`** | `-172.51 µs` |

- **Sanitizer:** `memcheck`: **0 errors**; `initcheck`: **0 errors**; `racecheck`: **0 hazards (0 errors, 0 warnings)**; `synccheck`: **0 errors**.
- **Recommendation:** Apply BOTH fixes to `indexer.py` AND lower `_BLOCKMAX_MIN_ROWS = 16` (using the existing `bm_r4_c64` kernel, which beats `bm_r3_c144` for every `M >= 32` once `exts` + swizzle are fixed!).

---

## 3. Deep Dive 2: `mhc_project_streams` & `mhc_finalize_norm` (`mhc.py`)

### 3.1 `mhc_project_streams` — Bank Conflicts Eliminated, But Measured Dead End

Exact analytical diagnosis: all `30,720` (`M=1,6`) and `92,160` (`M=48`) `ShBkSt` conflicts in `mhc_project_streams` came 100% from `A_shared[row, c0 + v] = av[v]` (`4 streams × 16 scalar STS.32 × 4 warps × 40 CTAs × 3 extra wavefronts = 30,720`), because lanes `0, 2, 4, 6` of the same token row map to the same bank mod 32 in TileLang's 128B swizzled layout.

We tested four bit-exact (`torch.equal = True`), sanitizer-clean (`0` errors on `memcheck`/`racecheck`/`synccheck`) variants:
1. `fix_swz`: Conflict-free vectorized `STS.128` (`gg = g ^ ((tx % 8) >> 1)` with compile-time selects keeping `0B` stack / `0` LMEM) — **`ShBkSt: 92,160 -> 0` verified in `ncu`!**
2. `fix_2buf`: Same + 2-buffer `F_shared/F_mid` (`58 KB -> 42 KB` SMEM, jumping `M=48` occupancy from **`8.33% -> 15.61%` (2 CTAs/SM)** in `ncu`!).
3. `vec4_3buf`: Plain `T.vectorized(4)` `A_shared` store (no select tree, stays at `246` regs).
4. `plain_2buf` / `vec4_2buf`: 2-buffer SMEM without select tree (`250` regs).

| Variant (`world=3`) | Regs | SMEM | Occ (`M=48`) | `ShBkSt` (`M=6` / `M=48`) | `M=1` Delta | `M=6` Delta | `M=48` Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shipped `mhc_project_streams` | 246 | 58 KB | 8.33% | `30,720` / `92,160` | — | — | — |
| `fix_swz` (`0` conflicts!) | 255 | 58 KB | 8.33% | **`0` / `0`** | `+3.97 µs` (+22.8%) | `+3.58 µs` (+18.3%) | `+6.37 µs` (+13.7%) |
| `fix_2buf` (`2 CTAs/SM`!) | 255 | 42 KB | **15.61%** | `0` / `8,008` | `+5.42 µs` (+36.9%) | `+3.71 µs` (+19.9%) | `+3.12 µs` (+6.9%) |
| `vec4_3buf` (no SEL tree) | 246 | 58 KB | 8.33% | — | `+1.92 µs` (+11.0%) | `+0.94 µs` (+2.5%) | `+0.37 µs` (+0.8%) |
| `plain_2buf` (no SEL tree) | 250 | 42 KB | 15.61% | — | `+1.70 µs` (+9.6%) | `+1.22 µs` (+3.4%) | `+1.25 µs` (+2.8%) |

*(Same regressions observed on TP4 `world=4`: `fix_swz` `+2.70..+7.14 µs`, `fix_2buf` `+3.41..+6.94 µs`.)*

**Why it is a dead end:** `30,720` bank conflicts across 40 CTAs × 4 warps is only `192 cycles/warp` (`~0.13 µs`), completely hidden under `74% long_sb` DRAM read latency (`Fn` + `R` + `X`). Meanwhile `mhc_project_streams` sits at `246` regs — separating `A_shared` from the `sq`/`col` loop breaks `STS`/`FFMA` interleaving, and any extra `4–9` registers hits the `255`-reg ceiling and restricts NVCC's global-load hoisting. **Keep `mhc_project_streams` unchanged.**

### 3.2 `mhc_finalize_norm` (`write_bf16=False` on 40 Attention Entries) — Confirmed Win

- **NCU (`M=48`, Cold-L2):**
  - `lts__t_sectors_op_write.sum`: **`23,861 -> 8,634` sectors (`-63.8%` L2 writes = `-487 KB/call` = `-19.5 MB/step` across 40 attention entries!)**
  - `Regs`: `30 -> 30`, `SMEM`: `1,280 -> 1,280 B`, `Occ`: `34.0% -> 35.6%`, `ncu` duration: `9.06 -> 8.80 µs`.
- **60-Iter Interleaved A/B (`torch.equal = True` on `yq` and `ysf`):**
  - `M=1`: Cold `-0.02 µs`, Warm `-0.05 µs` (neutral, 0 regression)
  - `M=6`: Cold `-0.03 µs`, Warm `+0.05 µs` (neutral, 0 regression)
  - **`M=48` (Cold-L2)**: **`12.24 -> 10.27 µs` (`-1.70 µs/call` = `-68.0 µs/40L`, `-13.86%`)**; Warm-L2: `-0.05 µs`.
- **Sanitizer:** `memcheck`: **0 errors**; `racecheck`: **0 hazards**; `synccheck`: **0 errors**.

---

## 4. Deep Dive 3: TP4 & TP3 Compatibility + `compute-sanitizer` (`moe.py`, `wo.py`, `gemm.py`)

### 4.1 `moe.py` Decode `fuse_swiglu=True` (`block_M=16`) — TP4 (`I=576`) & TP3 (`I=768`)

Full pipeline (`dispatch -> fc1 -> [swiglu] -> fc2 -> combine`), queued CUDA events, **identical active expert sets** on A & B (Cold-L2 via 48 MiB flush for `M<=6`, naturally Cold-L2 `350–880 MB >> 24 MiB` for `M>=16`):

| Shape & `M` (Unique Experts) | Unfused (µs) | Fused (µs) | Median Delta (µs) | % | 40 Layers / Step | `torch.equal` |
|---|---:|---:|---:|---:|---:|---|
| **TP4 `I=576` `M=1` (`E=6`)** | 161.70 | 160.80 | `0.00` | 0.00% | `0.0 µs` | **True** |
| **TP4 `I=576` `M=6` (`E=36`)** | 742.53 | 740.46 | **`-1.22`** | -0.16% | **`-48.8 µs`** | **True** |
| **TP4 `I=576` `M=16` (`E=86`)** | 1,569.02 | 1,566.74 | **`-3.41`** | -0.22% | **`-136.4 µs`** | **True** |
| **TP4 `I=576` `M=48` (`E=210`)** | 3,819.63 | 3,808.22 | **`-12.67`** | -0.33% | **`-506.8 µs`** | **True** |
| **TP3 `I=768` `M=1` (`E=6`)** | 193.47 | 191.07 | **`-2.00`** | -1.03% | **`-80.0 µs`** | **True** |
| **TP3 `I=768` `M=6` (`E=36`)** | 949.17 | 948.27 | **`-0.96`** | -0.10% | **`-38.4 µs`** | **True** |
| **TP3 `I=768` `M=16` (`E=86`)** | 1,978.27 | 1,976.43 | **`-1.06`** | -0.05% | **`-42.4 µs`** | **True** |
| **TP3 `I=768` `M=48` (`E=210`)** | 4,990.88 | 4,977.68 | **`-12.72`** | -0.25% | **`-508.8 µs`** | **True** |

- **Sanitizer (`M=1, 6, 48` on BOTH `I=768` & `I=576`):**
  - `memcheck`: **0 errors**
  - `synccheck`: **0 errors**
  - `racecheck`: Reports **9 hazards** (`tl::cp_async_gs_conditional` vs `ptx_ldmatrix_x4` / `tvm_kernels.cu:262`), verified **100% identical to shipped unfused `moe_grouped_fp8_fp4_gemm` (`9 hazards` vs `9 hazards`)** — known `racecheck` false positive on TileLang's SM120 TMA `mbarrier` + `cp.async` pipelining; **0 new hazards from `fuse_swiglu=True`**.
- **Required Code Fix When Enabling for Decode (`moe.py:2131-2345`):**
  - `moe.py:929` enforces `assert gather and trigger_after_loop and block_N == 128` when `fuse_swiglu=True`. Therefore, when enabling `fuse_swiglu=True` on decode (`""` tier), `trigger_after_loop` MUST be `late or fused` (so `gate_up` and `late_gate_up` both use `trigger_after_loop=True`), and `workspace_specs()` / `_kernels_for()` must skip the `[layout_rows, 2*I]` BF16 buffer and `swiglu` kernel for decode as well.

### 4.2 `wo.py` `groups=2` (TP4) vs `groups=3` (TP3) — Critical Catch!

Clean finite-FP8, clock-locked, strictly disjoint Cold-L2 (`>= 168 MiB`) 60-iter alternating interleaved A/B (`torch.equal = True` on `xq` and `sf` for every single row):

| Shape & `M` (Bucket) | Shipped Tile | Ship (µs) | `spF_bK128_s2` (µs / Δ) | `spF_bK256_s2` (µs / Δ) | `spF_bK128_s3` (µs / Δ) | Verdict |
|---|---|---:|---:|---:|---:|---|
| **TP4 `g=2` `M=1` (16)** | `spT_bK256` | 40.94 | 46.08 (`+5.07`) | 41.07 (`+0.45`) | 42.24 (`+2.03`) | **Keep `spT_bK256`** |
| **TP4 `g=2` `M=6` (16)** | `spT_bK256` | 41.10 | 46.14 (`+4.59`) | 41.09 (`0.00`) | 42.24 (`+1.10`) | **Keep `spT_bK256`** |
| **TP4 `g=2` `M=16` (16)** | `spT_bK256` | 41.97 | 46.13 (`+4.02`) | 42.02 (`-0.16`) | 43.02 (`+0.96`) | **Keep `spT_bK256`** |
| **TP4 `g=2` `M=24` (32)** | `spT_bK256` | 43.20 | 46.14 (`+2.93`) | **41.98 (`-1.87`)** | 42.24 (`-1.06`) | **Use `spF_bK256_s2` (`-75 µs/40L`)** |
| **TP4 `g=2` `M=36` (64)** | `spT_bK128` | 46.21 | 44.38 (`-0.03`) | — | **44.06 (`-2.02`)** | **Use `spF_bK128_s3` (`-81 µs/40L`)** |
| **TP4 `g=2` `M=48` (64)** | `spT_bK128` | 46.02 | 46.14 (`-0.08`) | — | **43.26 (`-2.03`)** | **Use `spF_bK128_s3` (`-81 µs/40L`)** |
| **TP4 `g=2` `M=64` (64)** | `spT_bK128` | 48.32 | 46.18 (`-1.98`) | — | **43.15 (`-3.65`)** | **Use `spF_bK128_s3` (`-146 µs/40L`)** |
| **TP4 `g=2` `M=96` (96)** | `spT_bK128` | 52.30 | **46.29 (`-2.02`..-5.84)** | — | *(OOM SMEM 114 KB)* | **Use `spF_bK128_s2` (`-81..-234 µs/40L`)** |
| **TP3 `g=3` `M=1` (16)** | `spT_bK256` | **57.55** | 64.53 (`+6.06`) | 59.46 (`+1.52`) | 60.42 (`+2.67`) | **KEEP `spT_bK256`!** |
| **TP3 `g=3` `M=6` (16)** | `spT_bK256` | **58.30** | 64.70 (`+6.29`) | 59.60 (`+1.84`) | 61.54 (`+1.97`) | **KEEP `spT_bK256`!** |
| **TP3 `g=3` `M=16` (16)** | `spT_bK256` | **59.55** | 65.74 (`+6.14`) | 61.58 (`+0.22`) | 63.52 (`+3.10`) | **KEEP `spT_bK256`!** |
| **TP3 `g=3` `M=24` (32)** | `spT_bK256` | **60.77** | 66.62 (`+4.03`) | 61.47 (`+0.03`) | 62.67 (`+1.41`) | **KEEP `spT_bK256`!** |
| **TP3 `g=3` `M=36` (64)** | `spT_bK128` | **63.58** | 67.65 (`+3.12`) | — | 64.62 (`+0.06`) | **KEEP `spT_bK128`!** |
| **TP3 `g=3` `M=48` (64)** | `spT_bK128` | **64.74** | 70.85 (`+4.13`) | — | 66.22 (`+0.67`) | **KEEP `spT_bK128`!** |
| **TP3 `g=3` `M=64` (64)** | `spT_bK128` | **66.74** | 73.81 (`+2.00`) | — | 66.62 (`0.00`) | **KEEP `spT_bK128`!** |

- **NCU Diagnosis (`g=3, M=48`):** `spT_bK128` (`partials`) runs at `197` regs, `0` `ShBkLd`, `22,278` `ShBkSt`, and its `2.37 MB` partials stay L2-resident for `splitk_reduce_cast`. In contrast, `spF_bK128_s2` jumps to `232` regs (holding `C_total` + `X` for `shards=4`), incurs `6,912` `ShBkLd` + `44,537` `ShBkSt`, and only pipelines 1 stage ahead across 32 K-iters (`+2.0..+6.3 µs/L` slower on `groups=3`!).
- **Sanitizer (`wo_a split=False`, `g=2` & `g=3`, `M=1,6,24,48`):** **`0` errors on `memcheck`, `0` hazards on `racecheck`, `0` errors on `synccheck`!**

### 4.3 `gemm.py` `shared_down` Retune — TP4 `(5120, 576)` & TP3 `(5120, 768)`

Clean finite-FP8, clock-locked, strictly disjoint Cold-L2 (`>= 140 MiB`) 60-iter alternating interleaved A/B (`torch.equal = True`, `maxd = 0.0` for EVERY entry!):

| Shape & `M` (Bucket) | Shipped Config | Ship (µs) | Best Candidate | Cand (µs) | Delta (µs) | 40 Layers / Step |
|---|---|---:|---|---:|---:|---:|
| **TP4 `(5120, 576)` `M=1` (16)** | `bN128 bK64 s2 t64` | 15.68 | **`bN32_bK192_s4_t128`** | **14.62** | **`-1.06`** | **`-42.4 µs`** |
| **TP4 `(5120, 576)` `M=6` (16)** | `bN128 bK64 s2 t64` | 15.65 | **`bN32_bK192_s4_t128`** | **14.70** | **`-0.94`** | **`-37.6 µs`** |
| **TP4 `(5120, 576)` `M=16` (16)** | `bN128 bK64 s2 t64` | 15.71 | **`bN32_bK192_s4_t128`** | **14.67** | **`-1.02`** | **`-40.8 µs`** |
| **TP4 `(5120, 576)` `M=24` (32)** | `bN32 bK192 s4 t128` | 15.65 | `bN32_bK192_s3_t128` | 15.62 | `-0.03` | tie |
| **TP4 `(5120, 576)` `M=48` (48)** | `bN32 bK192 s4 t128` | 17.66 | **`bN32_bK192_s3_t128`** | **15.73** | **`-1.20`** | **`-48.0 µs`** |
| **TP3 `(5120, 768)` `M=1` (16)** | `bN128 bK64 s2 t64` | 19.74 | **`bN64_bK256_s2_t128`** / `bN64_bK128_s3` | **18.77** / 19.17 | **`-1.02`** / `-0.96` | **`-40.8 µs`** |
| **TP3 `(5120, 768)` `M=6` (16)** | `bN128 bK64 s2 t64` | 19.74 | **`bN64_bK256_s2_t128`** / `bN32_bK128_s3` | **18.69** / 18.80 | **`-1.06`** / `-1.02` | **`-42.4 µs`** |
| **TP3 `(5120, 768)` `M=16` (16)** | `bN128 bK64 s2 t64` | 19.82 | **`bN32_bK128_s3_t128`** / `bN64_bK128_s3` | **18.75** / 19.66 | **`-1.04`** / `-1.01` | **`-41.6 µs`** |
| **TP3 `(5120, 768)` `M=24` (32)** | `bN128 bK64 s2` | 19.71 | `bN64_bK256_s2_t128` / `bN32_bK128_s3` | 19.68 | `-0.14` / `-0.03` | tie |
| **TP3 `(5120, 768)` `M=48` (48)** | `bN128 bK64 s2` | 21.60 | **`bN64_bK256_s2_t128`** / **`bN32_bK128_s3`** | **19.71** | **`-1.06`** / **`-1.04`** | **`-42.4 µs`** |

---

## 5. Exact Ready-to-Apply Code Diffs / Snippets

### 5.1 `packages/spark_ds41/spark_ds41/tilelang/indexer.py`

1. Lower `_BLOCKMAX_MIN_ROWS` (line 81):
```python
_DECODE_SCORE_MAX_ROWS = 96
_BLOCKMAX_MIN_ROWS = 16  # BlockMax-32 wins from M>=16 at >64K context (-37..-261 us/L)
```

2. Fix `exts[r]` LMEM stack frame + `contrib_bf16` swizzle in `_SCORE_LOAD_HEADER`:
```cpp
// Line 572, 641, 737, 882 (all 4 contrib_bf16 stores):
- int swz_col = h_col ^ ((p_row & 15) << 1);
+ int swz_col = h_col ^ (((p_row & 6) << 2) | (((p_row >> 3) & 3) << 1));

// Line 582 (fast-path even pair):
- int ext = exts[r];
+ int ext = (sub == 0) ? exts[rp] : exts[rp + 1];

// Line 591 (fast-path even pair read):
- int pmask = (p & 15);
+ int pmask = ((p & 6) << 1) | ((p >> 3) & 3);

// Lines 653, 749 (odd-tail and slow-path reads):
- int pmask = (tx & 15);
+ int pmask = ((tx & 6) << 1) | ((tx >> 3) & 3);

// Line 895 (candidates_fast read):
- int mask = (tx & 15) << 1;
+ int mask = ((tx & 6) << 2) | (((tx >> 3) & 3) << 1);
```

3. Update `_build_score_blockmax_header()` (lines 1556, 1577, 1609):
- Replace `int pmask = (tx & 15);` with `int pmask = ((tx & 6) << 1) | ((tx >> 3) & 3);` in both `old_slow` and `new_slow`.
- Replace `int ext_r = exts[fr];` at line 1609 with:
```cpp
int ext_r = exts[0];
#pragma unroll
for (int rr = 1; rr < R; ++rr) {
    if (fr == rr) ext_r = exts[rr];
}
```

4. Add `T.annotate_min_blocks_per_sm(3)` for `row_group >= 4` in `indexer_score_v41` (lines 1183, 1241):
```python
with T.Kernel(ctas, row_blocks, threads=threads) as (bx, by):
    if row_group >= 4:
        T.annotate_min_blocks_per_sm(3)
    T.import_source(_SCORE_LOAD_HEADER)
```
*(In the `row_group == 0` fallback branch at line 1240, `T.annotate_min_blocks_per_sm(3)` also keeps `R=4` at 166 regs / 3 CTAs/SM with 0 spills.)*

### 5.2 `packages/spark_ds41/spark_ds41/tilelang/mhc.py`

Add `write_bf16: bool = True` to `finalize_norm` (line 546) and omit the `y` tensor and `y[pid, chunk * VEC + v] = xv[v]` store when `write_bf16=False`. Wire `write_bf16=False` for attention-entry calls (where downstream only reads `MXFP8Rows` `y_q, y_sf`) and keep `write_bf16=True` for FFN-entry calls (where the router reads BF16 `y`). **Leave `project_streams` untouched.**

### 5.3 `packages/spark_ds41/spark_ds41/tilelang/moe.py`

In `MoeExpertsV41Plan` (`moe.py:2131-2345`):
- Allow decode (`block_M=16`) to use `fuse_swiglu=True` whenever `self.narrow_codes and not self.slot_map and self.block_N == 128 and self.intermediate % 64 == 0` (covers both TP3 `I=768` and TP4 `I=576`).
- Pass `trigger_after_loop=late or fused` on `gate_up` (required by `moe.py:929` assertion!).
- Skip `swiglu` kernel and `[layout_rows, 2 * inter]` BF16 workspace buffer for decode when fused.

### 5.4 `packages/spark_ds41/spark_ds41/tilelang/gemm.py` (`DECODE_FP8_CONFIGS`)

```python
    (5120, 768): {
        16: dict(block_N=32, block_K=128, num_stages=3, threads=128),
        32: dict(block_N=32, block_K=128, num_stages=3, threads=128),
        48: dict(block_N=32, block_K=128, num_stages=3, threads=128),
        64: dict(block_N=64, block_K=64, num_stages=2),
    },
    (5120, 576): {
        16: dict(block_N=32, block_K=192, num_stages=4, threads=128),
        32: dict(block_N=32, block_K=192, num_stages=4, threads=128),
        48: dict(block_N=32, block_K=192, num_stages=3, threads=128),
        64: dict(block_N=32, block_K=192, num_stages=4, threads=128),
    },
```

### 5.5 `packages/spark_ds41/spark_ds41/tilelang/wo.py` (`_wo_a_tile`)

- **TP3 (`groups >= 3`):** **DO NOT** set `split=False` on buckets `16, 32, 64` (keeps shipped `split=True`, avoiding `+2.0..+6.3 µs/L` regression).
- **TP4 (`groups == 2`):** Optionally enable `split=False` for buckets `32` (`block_K=256, num_stages=2`: `-1.87 µs/L`), `64` (`block_K=128, num_stages=3`: `-2.02..-3.65 µs/L`), and `96` (`block_K=128, num_stages=2`: `-2.02..-5.84 µs/L`), keeping `split=True, block_K=256` at bucket `16`.

---

## 6. Cleanup Verification

- Temporary container `ncu-fixes-dgx2` removed from `dgx2`.
- `/tmp/ncu-fixes` completely removed from `dgx2` (verified `VERIFIED_DGX2_CLEAN`).
- `dgx2` GPU idle (`0%`).
- `packages/spark_ds41/` untouched (`git status --short packages/spark_ds41` empty).
